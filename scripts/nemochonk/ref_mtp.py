#!/usr/bin/env python3
"""A PyTorch forward of the NemoChonk draft layer (params.json's `mtp` block), in float32, written from the lab's
vLLM fork (`mistral/Mistral5-NemoChonk-Preview` @ 16916ca8): `vllm/models/mistral/mistral_large5/nvidia/mtp.py`
(MistralLarge5MTPModel.forward, MistralLarge5MTPDecoderLayer.forward), its draft configuration
(`vllm/transformers_utils/configs/mistral.py`, get_mistral_large_5_mtp_config) and the drafting loop
(`vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py`). It is the independent side of the draft layer's
check, beside ref_forward.py for the text path, whose plain-torch functions it uses.

    ref_mtp.py CKPT_DIR IDS_JSON OUT_DIR [--variant-negative NAME]

For each prompt of IDS_JSON ({"id", "ids", "chain"}): the text model's hidden state h (the head's input, what the
target hands the drafter: target_activation_layers -1), then the draft layer over every position as the drafter's
prefill reads it (the id at i + 1 with h at i), written to OUT_DIR/<id>.prefill/, then one draft step a "chain" id,
each fed the previous step's output as its hidden state (the first the target's last), with the attention over every
row before it, written to OUT_DIR/<id>.step<k>/ (the step's own row). The names are the fork's (check_tiny.py).
--variant-negative runs a deliberately wrong draft layer: `concat_order` ([h ; e] into mtp_linear) or
`shortcut_from_ffn_norm` (the routed experts read the FFN's norm although the layer has a shortcut norm).
"""

import argparse
import json
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ref_forward as rf  # noqa: E402

torch.set_grad_enabled(False)


def draft_layer(ck: rf.Checkpoint, ids: list[int], h: torch.Tensor, negative=None) -> dict:
    """MistralLarge5MTPModel.forward on rows (ids[r], h[r]), causal over the rows: every intermediate, all rows."""
    p = ck.p
    eps = p["norm_eps"]
    mtp, moe = p["mtp"], p["moe"]
    mdsa = mtp["dsa"]
    clamp = p["squared_relu_tanh_clamp_scale"]
    il = sum(1 for s in p["hybrid_layer_pattern"] if s in "M*")
    T = len(ids)
    d = {}

    def put(name, t):
        d[f"{name}-{il}"] = t

    # norm_strategy megatron: norm_e on the embedding, norm_h on the hidden state, then eagle_linear on [e ; h]
    e = rf.rms_norm(ck.w("tok_embeddings.weight")[torch.tensor(ids)], ck.w("mtp_norm_e.weight"), eps)
    hn = rf.rms_norm(h, ck.w("mtp_norm_h.weight"), eps)
    put("mtp_enorm", e)
    put("mtp_hnorm", hn)
    cat = torch.cat((hn, e) if negative == "concat_order" else (e, hn), dim=-1)
    x = cat @ ck.w("mtp_linear.weight").T
    put("mtp_eh_proj", x)

    # MistralLarge5MTPDecoderLayer: residual None, so input_layernorm(x) with residual = x
    L = "mtp_layers.0."
    a = rf.rms_norm(x, ck.w(L + "attention_norm.weight"), eps)
    put("attn_norm", a)

    # MistralSparseMQAAttention(has_indexer=True): the indexer reads the normed input, as the text path's
    nh, hd = p["n_heads"], p["head_dim"]
    q = (a @ ck.w(L + "attention.wq.weight").T).view(T, nh, hd)
    k = a @ ck.w(L + "attention.wk.weight").T
    v = a @ ck.w(L + "attention.wv.weight").T
    if mdsa.get("fp8_kv_cache", False):
        k, v = rf.fp8_round(k, 128, 0.0), rf.fp8_round(v, 128, 0.0)
    put("Qcur", q)
    put("Kcur", k.view(T, 1, hd))
    put("Vcur", v.view(T, 1, hd))
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool))
    ih, idim, topk = mdsa["n_heads"], mdsa["head_dim"], mdsa["topk"]
    ieps = mdsa.get("norm_eps", 1e-6)
    fp8i = mdsa.get("fp8_indexer", True)
    qi = rf.layer_norm(a, ck.w(L + "attention.indexer.q_input_norm.weight"), ck.w(L + "attention.indexer.q_input_norm.bias"), ieps)
    qi = qi @ ck.w(L + "attention.indexer.wq_b.weight").T
    qi = (rf.fp8_round(qi, idim, 1e-10) if fp8i else qi).view(T, ih, idim)
    ki = a @ ck.w(L + "attention.indexer.wk.weight").T
    ki = rf.layer_norm(ki, ck.w(L + "attention.indexer.k_norm.weight"), ck.w(L + "attention.indexer.k_norm.bias"), ieps)
    ki = rf.fp8_round(ki, idim, 1e-10) if fp8i else ki
    wi = a @ ck.w(L + "attention.indexer.weights_proj.weight").T
    put("indexer_q", qi)
    put("indexer_k", ki.view(T, 1, idim))
    score = torch.einsum("th,ths->ts", wi * (idim ** -0.5 * ih ** -0.5), torch.relu(torch.einsum("thd,sd->ths", qi, ki)))
    score = score.masked_fill(~causal, float("-inf"))
    put("indexer_score", score)
    top = torch.topk(score, min(T, topk), dim=-1).indices
    sel = torch.zeros(T, T, dtype=torch.bool)
    sel.scatter_(1, top, True)
    sel = sel & causal
    att = torch.einsum("thd,sd->ths", q, k) * hd ** -0.5
    att = att.masked_fill(~sel[:, None, :], float("-inf"))
    o = torch.einsum("ths,sd->thd", torch.softmax(att, -1), v).reshape(T, nh * hd)
    put("kqv_out", o)
    m = o @ ck.w(L + "attention.wo.weight").T
    put("mixer_out", m)

    # post_attention_layernorm(attn_out, residual): residual = attn_out + x, normed_ffn = RMSNorm(residual)
    r = m + x
    put("mtp_attn_residual", r)
    y = rf.rms_norm(r, ck.w(L + "ffn_norm.weight"), eps)
    put("ffn_norm", y)

    # MistralLatentMoE(normed_ffn, routed_in, routed_in): routed_in = shortcut_norm(the layer's input) with
    # latent_moe_shortcut (mtp.shortcut_moe), else normed_ffn
    if ck.has(L + "shortcut_moe_pre_norm.weight") and negative != "shortcut_from_ffn_norm":
        sc = rf.rms_norm(x, ck.w(L + "shortcut_moe_pre_norm.weight"), eps)
        put("shortcut_norm", sc)
    else:
        sc = y
    logits = sc @ ck.w(L + "gate.weight").T
    put("ffn_moe_logits", logits)
    weights, sel_e = rf.sigmoid_bias_routing(logits, ck.raw(L + "router_biases"), moe["num_experts_per_tok"],
                                             moe["routed_scale"], moe.get("router_bias_space", "logit"))
    lat = sc @ ck.w(L + "routed_expert_down_proj.weight").T
    put("ffn_routed_in", lat)
    routed = torch.zeros_like(lat)
    for t in range(T):
        for j in range(sel_e.shape[1]):
            E = f"{L}experts.{int(sel_e[t, j])}."
            w1 = rf.dequantize_mxfp4_e8m0(ck.raw(E + "w1.weight"), ck.raw(E + "w1.weight_scale"))
            w2 = rf.dequantize_mxfp4_e8m0(ck.raw(E + "w2.weight"), ck.raw(E + "w2.weight_scale"))
            routed[t] += weights[t, j] * (rf.clamped_relu2(lat[t] @ w1.T, clamp) @ w2.T)
    put("ffn_moe_out", routed)
    routed = rf.rms_norm(routed, ck.w(L + "routed_expert_norm.weight"), eps) @ ck.w(L + "routed_expert_up_proj.weight").T
    put("ffn_routed_out", routed)
    shared = rf.clamped_relu2(y @ ck.w(L + "shared_experts.w1.weight").T, clamp) @ ck.w(L + "shared_experts.w2.weight").T
    put("ffn_shexp", shared)
    u = routed + shared
    put("ffn_out", u)

    # the final norm with the residual: norm(ffn_out + residual); both the head's input and the next step's h
    out = u + r
    put("l_out", out)
    hout = rf.rms_norm(out, ck.w("mtp_norm.weight"), eps)
    d["result_norm"] = hout
    # the draft's head is the target's (has_own_lm_head False)
    d["result_output"] = hout @ ck.w("output.weight").T
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("ckpt", type=pathlib.Path)
    ap.add_argument("ids", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--variant-negative", default=None, choices=(None, "concat_order", "shortcut_from_ffn_norm"))
    a = ap.parse_args()
    ck = rf.Checkpoint(a.ckpt)
    if "mtp" not in ck.p:
        raise SystemExit("the checkpoint has no mtp block")
    for prompt in json.loads(a.ids.read_text())["prompts"]:
        ids, chain = prompt["ids"], prompt.get("chain", [])
        n = len(ids)
        h = rf.forward(ck, ids)["result_norm"]

        # the drafter's prefill: the id at i + 1 with the target's h at i
        rows_ids, rows_h = list(ids[1:]), [h[i] for i in range(n - 1)]
        d = draft_layer(ck, rows_ids, torch.stack(rows_h), a.variant_negative)
        out = a.out / f"{prompt['id']}.prefill"
        out.mkdir(parents=True, exist_ok=True)
        for name, t in d.items():
            np.save(out / f"{name}.npy", t.float().numpy())

        # the draft steps: each row appended to the cache, its h the previous step's output
        h_prev = h[n - 1]
        for k, tok in enumerate(chain):
            rows_ids.append(tok)
            rows_h.append(h_prev)
            d = draft_layer(ck, rows_ids, torch.stack(rows_h), a.variant_negative)
            out = a.out / f"{prompt['id']}.step{k + 1}"
            out.mkdir(parents=True, exist_ok=True)
            for name, t in d.items():
                np.save(out / f"{name}.npy", t[-1:].float().numpy())
            h_prev = d["result_norm"][-1]
        print(prompt["id"], n, "positions,", len(chain), "draft steps")


if __name__ == "__main__":
    main()
