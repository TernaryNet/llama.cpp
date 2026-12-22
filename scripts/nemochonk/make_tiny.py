#!/usr/bin/env python3
"""A tiny random Mistral Large 5 checkpoint in the lab's own layout (params.json, consolidated safetensors with
its index, tekken.json), with every kind of tensor the NemoChonk previews store: BF16 matrices, BF16 matrices with
an FP32 power-of-two `qscale_weight` per block of 32 (the MXFP8 modules), U8 MXFP4 experts with U8 E8M0 scales,
and a few vision tensors that the converter must leave out.

    make_tiny.py OUT_DIR --tekken TEKKEN_JSON [--variant nano|flash] [--seed N] [--draft] [--experts N]

--draft adds params.json's `mtp` block and the draft layer's tensors (`mtp_*`, as the previews store them: a sparse
attention with its own indexer and a latent MoE on one residual stream, Nano's with a shortcut norm, Flash's
without); without it two stray draft tensors stand in, which the converter leaves out (no `mtp` block).
--draft-copy (a fixture for the speculative decoding test, not a preview's shape) makes the draft layer guess well:
every block's output projections scaled by 1/32, so that the target's next token follows mostly from its last one,
the final norms one, and mtp_linear passing the embedding's half through, so that the draft layer makes that guess
from the token it reads. Drafts are then often accepted and sometimes not.

`nano` follows Nano's params.json (score-space router bias, no decay bound, MXFP8 modules); `flash` follows
Flash's (logit-space bias, a decay lower bound, no quantization block, so no qscale_weight). Key and value heads of
the delta rule differ (as in both previews), the sparse attention keeps K and V of 256 and indexer heads of 128
(the sizes the lab's kernels take), and the indexer's top-k is small so that test sequences are longer than it.
"""

import argparse
import json
import pathlib
import shutil

import numpy as np
import torch
from safetensors.torch import save_file

PATTERN = "M-M*EMEM*E*-M"
# the sparse blocks are full, shared, full: the second reuses the first's selection
SHARING = ["off", "off", "off", "full", "off", "off", "off", "off", "shared", "off", "full", "off", "off"]


def params(variant: str, fp8: bool = True, all_experts: bool = False, topk: int | None = None, draft: bool = False,
           experts: int | None = None, draft_fp8_kv: bool = False) -> dict:
    p = {
        "dim": 64,
        "n_layers": len(PATTERN),
        "head_dim": 256,
        "hidden_dim": 96,
        "n_heads": 2,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-05,
        "vocab_size": 262144,
        "tied_embeddings": False,
        "max_position_embeddings": 4096,
        "nope": "nope",
        "dsa": {
            "topk": 8,
            # 16 heads (Nano has 4): with few heads an all-zero score (every head's ReLU at 0) is common, and the
            # order among tied keys at the top-k's edge is no property of either engine
            "n_heads": 16,
            "head_dim": 128,
            "rope_head_dim": 0,
            "match_nope": True,
            "ssmax_scaling": False,
            "norm_eps": 1e-06,
            "sharing": ",".join(SHARING),
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "moe": {
            "expert_parallel": 1,
            "route_every_n": 1,
            "first_k_dense_replace": 0,
            "num_experts": 8,
            "num_experts_per_tok": 3,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "routed_scale": 3.16,
            "expert_hidden_dim": 64,
            "num_shared_experts": 1,
            "expert_latent_dim": 32,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": "score",
        },
        "hybrid_layer_pattern": PATTERN,
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 1.5,
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": 4,
            "n_v_heads": 4,
            "qk_head_dim": 16,
            "v_head_dim": 8,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": None},
            "num_householder": 3,
        },
        "residual": {
            "residual_discount": None,
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": False,
                "write_init_scale": 0.01,
                "retention": {"init": 0.999, "max_forget": 0.1},
            },
        },
        "quantization": {
            "qscheme_act": "BLOCK",
            "qformat_weight": "fp8_e4m3",
            "qdynamic_act": True,
            "qscheme_weight": "BLOCK",
            "use_ue8m0_for_qscales": True,
            "block_size_out": 1,
            "block_size_in": 32,
            "quantize_kv_a": False,
            "qformat_act": "fp8_e4m3",
            "quantize_attn_projections": True,
            "quantize_indexer_q_projection": True,
        },
        "converted": {"PackMxfp4RoutedExperts": True},
    }
    if experts is not None:
        # fewer experts: the router still picks among them (half of them active, at least one)
        p["moe"]["num_experts"] = experts
        p["moe"]["num_experts_per_tok"] = max(1, experts // 2)
    if all_experts:
        # every expert active, so that no near tie of the router picks another expert on another backend
        p["moe"]["num_experts_per_tok"] = p["moe"]["num_experts"]
    if topk is not None:
        p["dsa"]["topk"] = topk
    if not fp8:
        p["dsa"]["fp8_indexer"] = False
        p["dsa"]["fp8_kv_cache"] = False
    if variant == "flash":
        # Flash has 8 indexer heads, which the CUDA indexer takes padded to 16
        p["dsa"]["n_heads"] = 8
        p["moe"]["router_bias_space"] = "logit"
        p["gdp"]["decay"]["lower_bound"] = -0.5
        del p["quantization"]
    if draft:
        # the previews' block: one draft layer applied `depth` times, its own indexer of the text path's geometry,
        # K and V not rounded (mtp.dsa.fp8_kv_cache false in both); Nano's with the shortcut MoE, Flash's without
        mdsa = {k: v for k, v in p["dsa"].items() if k != "sharing"}
        mdsa["sharing"] = None
        mdsa["fp8_kv_cache"] = draft_fp8_kv
        p["mtp"] = {
            "n_layers": 1,
            "depth": 3,
            "ragged_attention": None,
            "target_activation_layers": "-1",
            "norm_strategy": "megatron",
            "dspark": None,
            "is_moe": True,
            "nope": "nope",
            "dsa": mdsa,
        }
        if variant == "nano":
            p["mtp"]["shortcut_moe"] = True
    return p


def make(out: pathlib.Path, tekken: pathlib.Path, variant: str, seed: int, fp8: bool, all_experts: bool = False,
         topk: int | None = None, draft: bool = False, experts: int | None = None, draft_fp8_kv: bool = False,
         draft_copy: bool = False) -> None:
    g = torch.Generator().manual_seed(seed)
    p = params(variant, fp8, all_experts, topk, draft, experts, draft_fp8_kv)
    d, hd, nh, nkv = p["dim"], p["head_dim"], p["n_heads"], p["n_kv_heads"]
    gdp, moe, dsa = p["gdp"], p["moe"], p["dsa"]
    quantized = "quantization" in p
    t: dict[str, torch.Tensor] = {}

    def rnd(*shape, scale=1.0):
        return (torch.randn(*shape, generator=g) * scale).to(torch.bfloat16)

    def mat(name, rows, cols, scale=None, mxfp8=False):
        scale = scale if scale is not None else cols ** -0.5
        w = rnd(rows, cols, scale=scale)
        t[name + ".weight"] = w
        if mxfp8 and quantized:
            # a power of two a block of 32, from the block's amax as a quantiser would make it, half the time one
            # binade up so that the e4m3 grid is coarse and the BF16 weights are not on it
            blocks = w.float().abs().view(rows, cols // 32, 32).amax(-1)
            exp = torch.ceil(torch.log2(blocks / 448.0)) + torch.randint(0, 2, blocks.shape, generator=g)
            t[name + ".qscale_weight"] = torch.pow(2.0, exp).float()

    t["tok_embeddings.weight"] = rnd(p["vocab_size"], d)
    t["output.weight"] = rnd(p["vocab_size"], d, scale=d ** -0.5)
    t["norm.weight"] = (1.0 + rnd(d, scale=0.1).float()).to(torch.bfloat16)
    t["wide_residual_readout.read_logit"] = rnd(3, scale=1.0)

    hk, dk, dv, hh = gdp["n_qk_heads"], gdp["qk_head_dim"], gdp["v_head_dim"], gdp["num_householder"]
    for sub, sym in enumerate(PATTERN):
        pre = f"layers.{sub}."
        if sym in "M*":
            t[pre + "attention_norm.weight"] = (1.0 + rnd(d, scale=0.1).float()).to(torch.bfloat16)
            for k in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"):
                t[pre + "attention_connection." + k] = rnd(3, scale=1.0)
        if sym == "M":
            mat(pre + "attention.wq", hk * dk, d)
            mat(pre + "attention.wk", hk * hh * dk, d)
            mat(pre + "attention.wv", hk * hh * dv, d)
            mat(pre + "attention.wo_gate", hk * dv, d)
            mat(pre + "attention.w_decay", hk, d)
            mat(pre + "attention.w_beta", hk * hh, d)
            mat(pre + "attention.wo", d, hk * dv)
            t[pre + "attention.q_conv1d.weight"] = rnd(hk * dk, 4, scale=0.5)
            t[pre + "attention.k_conv1d.weight"] = rnd(hk * hh * dk, 4, scale=0.5)
            t[pre + "attention.v_conv1d.weight"] = rnd(hk * hh * dv, 4, scale=0.5)
            t[pre + "attention.decay.A_log"] = rnd(hk, scale=0.5)
            t[pre + "attention.decay.dt_bias"] = rnd(hk, scale=0.5)
            t[pre + "attention.o_norm.weight"] = (1.0 + rnd(hk * dv, scale=0.1).float()).to(torch.bfloat16)
        elif sym == "*":
            mat(pre + "attention.wq", nh * hd, d, mxfp8=True)
            mat(pre + "attention.wk", nkv * hd, d, mxfp8=True)
            mat(pre + "attention.wv", nkv * hd, d, mxfp8=True)
            mat(pre + "attention.wo", d, nh * hd, mxfp8=True)
            if SHARING[sub] == "full":
                ih, idim = dsa["n_heads"], dsa["head_dim"]
                t[pre + "attention.indexer.q_input_norm.weight"] = (1.0 + rnd(d, scale=0.1).float()).to(torch.bfloat16)
                t[pre + "attention.indexer.q_input_norm.bias"] = rnd(d, scale=0.1)
                mat(pre + "attention.indexer.wq_b", ih * idim, d, mxfp8=True)
                mat(pre + "attention.indexer.wk", idim, d)
                t[pre + "attention.indexer.k_norm.weight"] = (1.0 + rnd(idim, scale=0.1).float()).to(torch.bfloat16)
                t[pre + "attention.indexer.k_norm.bias"] = rnd(idim, scale=0.1)
                mat(pre + "attention.indexer.weights_proj", ih, d)
        elif sym in "-E":
            # as the previews store it: a latent MoE under the id of the mixer before it, a dense FFN under its own
            if sym == "E":
                pre = f"layers.{sub - 1}."
            t[pre + "ffn_norm.weight"] = (1.0 + rnd(d, scale=0.1).float()).to(torch.bfloat16)
            for k in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"):
                t[pre + "ffn_connection." + k] = rnd(3, scale=1.0)
            if sym == "-":
                mat(pre + "ffn.ffn.w1", p["hidden_dim"], d, scale=2.0 * d ** -0.5, mxfp8=True)
                mat(pre + "ffn.ffn.w2", d, p["hidden_dim"], mxfp8=True)
            else:
                ne, nf, lat = moe["num_experts"], moe["expert_hidden_dim"], moe["expert_latent_dim"]
                t[pre + "shortcut_moe_pre_norm.weight"] = (1.0 + rnd(d, scale=0.1).float()).to(torch.bfloat16)
                t[pre + "shortcut_moe_reader.read_logit"] = rnd(3, scale=1.0)
                mat(pre + "gate", ne, d)
                t[pre + "router_biases"] = (torch.randn(ne, generator=g) * 0.3).float()
                mat(pre + "routed_expert_down_proj", lat, d)
                mat(pre + "routed_expert_up_proj", d, lat)
                t[pre + "routed_expert_norm.weight"] = (1.0 + rnd(lat, scale=0.1).float()).to(torch.bfloat16)
                mat(pre + "shared_experts.w1", nf, d, scale=2.0 * d ** -0.5, mxfp8=True)
                mat(pre + "shared_experts.w2", d, nf, mxfp8=True)
                for e in range(ne):
                    for w, rows, cols in (("w1", nf, lat), ("w2", lat, nf)):
                        name = f"{pre}experts.{e}.{w}"
                        t[name + ".weight"] = torch.randint(0, 256, (rows, cols // 2), generator=g, dtype=torch.int32).to(torch.uint8)
                        # E8M0 around 2^-3, so the codes (up to 6) give values of the size of a projection
                        t[name + ".weight_scale"] = torch.randint(122, 126, (rows, cols // 32), generator=g, dtype=torch.int32).to(torch.uint8)

    if "mtp" in p:
        # the draft layer as the previews store it (mtp.py, map_ml5_mtp_weight_name)
        mat("mtp_linear", d, 2 * d, mxfp8=True)
        for n in ("mtp_norm_e", "mtp_norm_h", "mtp_norm"):
            t[n + ".weight"] = (1.0 + rnd(d, scale=0.1).float()).to(torch.bfloat16)
        pre = "mtp_layers.0."
        t[pre + "attention_norm.weight"] = (1.0 + rnd(d, scale=0.1).float()).to(torch.bfloat16)
        mat(pre + "attention.wq", nh * hd, d, mxfp8=True)
        mat(pre + "attention.wk", nkv * hd, d, mxfp8=True)
        mat(pre + "attention.wv", nkv * hd, d, mxfp8=True)
        mat(pre + "attention.wo", d, nh * hd, mxfp8=True)
        ih, idim = p["mtp"]["dsa"]["n_heads"], p["mtp"]["dsa"]["head_dim"]
        t[pre + "attention.indexer.q_input_norm.weight"] = (1.0 + rnd(d, scale=0.1).float()).to(torch.bfloat16)
        t[pre + "attention.indexer.q_input_norm.bias"] = rnd(d, scale=0.1)
        mat(pre + "attention.indexer.wq_b", ih * idim, d, mxfp8=True)
        mat(pre + "attention.indexer.wk", idim, d)
        t[pre + "attention.indexer.k_norm.weight"] = (1.0 + rnd(idim, scale=0.1).float()).to(torch.bfloat16)
        t[pre + "attention.indexer.k_norm.bias"] = rnd(idim, scale=0.1)
        mat(pre + "attention.indexer.weights_proj", ih, d)
        t[pre + "ffn_norm.weight"] = (1.0 + rnd(d, scale=0.1).float()).to(torch.bfloat16)
        if p["mtp"].get("shortcut_moe", False):
            t[pre + "shortcut_moe_pre_norm.weight"] = (1.0 + rnd(d, scale=0.1).float()).to(torch.bfloat16)
        ne, nf, lat = moe["num_experts"], moe["expert_hidden_dim"], moe["expert_latent_dim"]
        mat(pre + "gate", ne, d)
        t[pre + "router_biases"] = (torch.randn(ne, generator=g) * 0.3).float()
        mat(pre + "routed_expert_down_proj", lat, d)
        mat(pre + "routed_expert_up_proj", d, lat)
        t[pre + "routed_expert_norm.weight"] = (1.0 + rnd(lat, scale=0.1).float()).to(torch.bfloat16)
        mat(pre + "shared_experts.w1", nf, d, scale=2.0 * d ** -0.5, mxfp8=True)
        mat(pre + "shared_experts.w2", d, nf, mxfp8=True)
        for e in range(ne):
            for w, rows, cols in (("w1", nf, lat), ("w2", lat, nf)):
                name = f"{pre}experts.{e}.{w}"
                t[name + ".weight"] = torch.randint(0, 256, (rows, cols // 2), generator=g, dtype=torch.int32).to(torch.uint8)
                t[name + ".weight_scale"] = torch.randint(122, 126, (rows, cols // 32), generator=g, dtype=torch.int32).to(torch.uint8)
    else:
        # left out by the converter: no mtp block
        t["mtp_linear.weight"] = rnd(d, 2 * d)
        t["mtp_norm.weight"] = rnd(d)
    if draft_copy:
        # a power of two, so that the MXFP8 modules keep their e4m3 codes with their scales scaled alike
        small = 1.0 / 32
        for name in list(t):
            if name.endswith(("attention.wo.weight", "ffn.ffn.w2.weight", "shared_experts.w2.weight",
                              "routed_expert_up_proj.weight")):
                t[name] = (t[name].float() * small).to(torch.bfloat16)
                qs = name.removesuffix(".weight") + ".qscale_weight"
                if qs in t:
                    t[qs] = t[qs] * small
        for name in ("norm.weight", "mtp_norm_e.weight", "mtp_norm_h.weight", "mtp_norm.weight"):
            t[name] = torch.ones(d, dtype=torch.bfloat16)
        eye = torch.zeros(d, 2 * d)
        eye[:, :d] = torch.eye(d)
        t["mtp_linear.weight"] = eye.to(torch.bfloat16)
        if "mtp_linear.qscale_weight" in t:
            t["mtp_linear.qscale_weight"] = torch.full_like(t["mtp_linear.qscale_weight"], 2.0 ** -7)
    # left out by the converter
    t["vision_encoder.ln_pre.weight"] = rnd(16)
    t["patch_merger.merging_layer.weight"] = rnd(16, 16)

    out.mkdir(parents=True, exist_ok=True)
    names = sorted(t)
    half = len(names) // 2
    files = {"consolidated-00001-of-00002.safetensors": names[:half], "consolidated-00002-of-00002.safetensors": names[half:]}
    weight_map = {}
    for fname, part in files.items():
        save_file({n: t[n].contiguous() for n in part}, str(out / fname))
        weight_map.update({n: fname for n in part})
    total = sum(v.numel() * v.element_size() for v in t.values())
    (out / "consolidated.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=1))
    (out / "params.json").write_text(json.dumps(p, indent=2))
    shutil.copyfile(tekken, out / "tekken.json")
    print(f"{out}: {len(t)} tensors, {total} bytes, variant {variant}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--tekken", type=pathlib.Path, required=True)
    ap.add_argument("--variant", choices=("nano", "flash"), default="nano")
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--no-fp8", action="store_true", help="dsa.fp8_kv_cache and dsa.fp8_indexer false")
    ap.add_argument("--all-experts", action="store_true", help="every expert active (no router near ties)")
    ap.add_argument("--topk", type=int, default=None, help="the indexer's top-k (default 8)")
    ap.add_argument("--draft", action="store_true", help="the mtp block and the draft layer")
    ap.add_argument("--draft-fp8-kv", action="store_true", help="the draft layer's mtp.dsa.fp8_kv_cache true")
    ap.add_argument("--experts", type=int, default=None, help="routed experts (default 8), half of them active")
    ap.add_argument("--draft-copy", action="store_true", help="a draft layer that guesses well (a decoding test fixture)")
    a = ap.parse_args()
    np.random.seed(a.seed)
    if a.draft_copy and not a.draft:
        ap.error("--draft-copy goes with --draft")
    make(a.out, a.tekken, a.variant, a.seed, not a.no_fp8, a.all_experts, a.topk, a.draft, a.experts, a.draft_fp8_kv,
         a.draft_copy)


if __name__ == "__main__":
    main()
