#!/usr/bin/env python3
"""A PyTorch forward of the Mistral Large 5 text model (the NemoChonk previews), in float32, written from the lab's
vLLM fork (`mistral/Mistral5-NemoChonk-Preview` @ 16916ca8, `vllm/models/mistral/`), reading the lab's own
layout. It is the independent side of `check_tiny.py`: where the lab's source has a plain torch form, the code below
is that form (the function's name and file are given), not a reading of it.

    ref_forward.py CKPT_DIR IDS_JSON OUT_DIR [--variant-negative NAME]

writes OUT_DIR/<prompt id>/<name>-<block>.npy for the intermediates the fork's graph names (see check_tiny.py) and
the logits. --variant-negative runs a deliberately wrong mixer, for the negative control: `decay_every_step` (the
delta rule's decay at every Householder step) or `attention_scale` (the sparse attention's scores scaled by 1/d).
"""

import argparse
import json
import pathlib

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

torch.set_grad_enabled(False)
DT = torch.float32


# --- the lab's plain-torch functions ---------------------------------------------------------------------------

# mistral_large5/nvidia/gdp.py
def compute_log_decay(a_log, decay, dt_bias, lower_bound):
    log_decay = -a_log.float().exp() * F.softplus(decay.float() + dt_bias)
    if lower_bound is not None:
        log_decay = log_decay.clamp_min(lower_bound)
    return log_decay


# mistral_large5/nvidia/gdp.py
def _expand_householder_updates(q, k, v, g, beta):
    num_tokens, _, num_householder, _ = k.shape
    expanded_q = q.new_zeros(num_tokens, num_householder, *q.shape[1:])
    expanded_q[:, -1] = q
    expanded_g = g.new_zeros(num_tokens, num_householder, g.shape[1])
    expanded_g[:, 0] = g
    return (
        expanded_q.flatten(0, 1).unsqueeze(0),
        k.transpose(1, 2).flatten(0, 1).unsqueeze(0),
        v.transpose(1, 2).flatten(0, 1).unsqueeze(0),
        expanded_g.flatten(0, 1).unsqueeze(0),
        beta.transpose(1, 2).flatten(0, 1).unsqueeze(0),
    )


# the recurrence FLA's chunk_gated_delta_rule computes (its naive reference, fla/ops/gated_delta_rule/naive.py),
# with use_qk_l2norm_in_kernel and the default scale K^-0.5
def l2norm(x, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def gated_delta_rule(q, k, v, g, beta, negative=None):
    # q, k [1, T, H, K]; v [1, T, H, V]; g, beta [1, T, H]
    q, k = l2norm(q), l2norm(k)
    _, T, H, K = q.shape
    V = v.shape[-1]
    scale = K ** -0.5
    S = torch.zeros(H, V, K, dtype=DT)
    out = torch.zeros(T, H, V, dtype=DT)
    for t in range(T):
        S = S * torch.exp(g[0, t])[:, None, None]
        kt, vt, bt = k[0, t], v[0, t], beta[0, t]
        pred = torch.einsum("hvk,hk->hv", S, kt)
        S = S + torch.einsum("hv,hk->hvk", bt[:, None] * (vt - pred), kt)
        out[t] = torch.einsum("hvk,hk->hv", S, q[0, t]) * scale
    return out


# mistral_large5/nvidia/gdp.py, gated_delta_net_prefill (the recurrence above in place of the chunked kernel)
def gated_delta_net_prefill(q, k, v, g, beta, negative=None):
    num_householder = k.shape[2]
    if negative == "decay_every_step":
        g = g[:, None, :].expand(-1, num_householder, -1)
        eq, ek, ev, _, eb = _expand_householder_updates(q, k, v, g[:, 0], beta)
        eg = g.flatten(0, 1).unsqueeze(0)
    else:
        eq, ek, ev, eg, eb = _expand_householder_updates(q, k, v, g, beta)
    output = gated_delta_rule(eq, ek, ev, eg, eb)
    return output.unflatten(0, (-1, num_householder))[:, -1]


# model_executor/layers/layernorm.py, RMSNormGated.forward_static (no rearrange: the groups are a reshape)
def rms_norm_gated(x, weight, z, eps, group_size, norm_before_gate=False):
    if z is not None and not norm_before_gate:
        x = x * F.silu(z)
    xg = x.view(*x.shape[:-1], -1, group_size)
    variance = xg.pow(2).mean(dim=-1, keepdim=True)
    xg = xg * torch.rsqrt(variance + eps)
    x = xg.view(*x.shape) * weight
    if z is not None and norm_before_gate:
        x = x * F.silu(z)
    return x


# mistral_large5/nvidia/wide_residual.py, WideResidualReadout.read and WideResidualConnection.write
def wide_read(streams, read_logit):
    factors = torch.sigmoid(read_logit.float())
    return torch.matmul(factors.to(streams.dtype), streams)


def wide_write(streams, update, write_logit, retention_logit, max_forget):
    shape = (1,) * (streams.ndim - 2) + (streams.shape[-2], 1)
    write = (2 * torch.sigmoid(write_logit.float())).to(streams.dtype).view(shape)
    retention = (1 - max_forget * torch.sigmoid(-retention_logit.float())).to(streams.dtype).view(shape)
    return torch.addcmul(streams * retention, update.to(streams.dtype).unsqueeze(-2), write)


# mistral_large5/nvidia/mlp.py (the kernel's formula, in float32)
def clamped_relu2(x, c):
    return torch.relu(c * torch.tanh(x / c)).square()


# mistral_large5/nvidia/moe.py, sigmoid_bias_routing (its CPU branch)
def sigmoid_bias_routing(logits, router_biases, topk, routed_scale, bias_space):
    logits = logits.float()
    scores = torch.sigmoid(logits)
    bias = router_biases.float()
    keys = logits + bias if bias_space == "logit" else scores + bias
    topk_ids = torch.topk(keys, k=topk, dim=-1).indices
    topk_weights = scores.gather(1, topk_ids)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True) * routed_scale
    return topk_weights, topk_ids


# model_executor/layers/quantization/utils/mxfp4_utils.py, dequantize_mxfp4_e8m0
_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def dequantize_mxfp4_e8m0(weight, scale, out_dtype=torch.float32):
    raw = weight.view(torch.uint8)
    lut = torch.tensor(_E2M1_VALUES, dtype=torch.float32)
    values = torch.stack((lut[(raw & 0xF).int()], lut[(raw >> 4).int()]), dim=-1).view(*scale.shape, 32)
    values *= scale.view(torch.float8_e8m0fnu).float().unsqueeze(-1)
    return values.view(*raw.shape[:-1], -1).to(out_dtype)


# mistral_large5/nvidia/model.py, quantize_weight_to_mxfp8 then dequantize_fp8_weight_to_bf16's product (float32)
def mxfp8_round(weight, scale):
    m, n = scale.shape
    bm, bn = weight.shape[0] // m, weight.shape[1] // n
    scaled = (weight.view(m, bm, n, bn) / scale.view(m, 1, n, 1)).reshape_as(weight)
    q = scaled.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float().view(m, bm, n, bn) * scale.view(m, 1, n, 1)).reshape_as(weight)


# mistral_large5/nvidia/sparse_mqa_fp8_cache.py and indexer.py (_ue8m0_scale_from_amax): a power-of-two scale on the
# float32 bits, e4m3 of x/s (round to nearest even, saturating), read back as q*s
def fp8_round(x, group, amax_floor):
    shape = x.shape
    xg = x.reshape(-1, group).float()
    amax = xg.abs().amax(-1).clamp_min(amax_floor)
    scale = (amax / 448.0).contiguous()
    bits = scale.view(torch.int32).to(torch.int64)
    bits = (bits + 0x7FFFFF) & 0x7F800000
    scale = bits.to(torch.int32).view(torch.float32)
    inv = torch.where(scale == 0, torch.zeros_like(scale), 1.0 / scale)
    q = (xg * inv[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (q * scale[:, None]).reshape(shape)


# --- the model ----------------------------------------------------------------------------------------------------

def rms_norm(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def layer_norm(x, w, b, eps):
    return F.layer_norm(x, (x.shape[-1],), w, b, eps)


class Checkpoint:
    def __init__(self, path: pathlib.Path):
        self.path = path
        self.p = json.loads((path / "params.json").read_text())
        index = json.loads((path / "consolidated.safetensors.index.json").read_text())["weight_map"]
        self.where = index
        self.files = {}

    def has(self, name):
        return name in self.where

    def at(self, ids, rest):
        """`layers.<id>.<rest>` under whichever of a block's ids holds it (a latent MoE is under its mixer's id)."""
        found = [f"layers.{i}.{rest}" for i in ids if f"layers.{i}.{rest}" in self.where]
        if len(found) != 1:
            raise KeyError(f"{rest} is under {len(found)} of the ids {ids}")
        return found[0]

    def raw(self, name):
        f = self.where[name]
        if f not in self.files:
            self.files[f] = safe_open(str(self.path / f), framework="pt")
        return self.files[f].get_tensor(name)

    def w(self, name):
        """A weight as the lab's engine uses it, float32: MXFP8-rounded when it has a qscale_weight."""
        t = self.raw(name)
        scale_name = name.removesuffix(".weight") + ".qscale_weight"
        if name.endswith(".weight") and self.has(scale_name):
            return mxfp8_round(t.float(), self.raw(scale_name).float())
        return t.float()


def forward(ck: Checkpoint, ids: list[int], negative=None):
    p = ck.p
    eps = p["norm_eps"]
    pattern = p["hybrid_layer_pattern"]
    gdp, moe, dsa = p["gdp"], p["moe"], p.get("dsa") or {}
    wres = p["residual"]["wide_residual"]
    R, max_forget = wres["num_residuals"], wres["retention"]["max_forget"]
    clamp = p["squared_relu_tanh_clamp_scale"]
    T = len(ids)
    dumps = {}

    # blocks: (mixer symbol index, ffn symbol index or None)
    blocks = []
    for at, sym in enumerate(pattern):
        if sym in "M*":
            blocks.append([at, None])
        else:
            blocks[-1][1] = at
    sharing = (dsa.get("sharing") or "full").split(",")

    x0 = ck.w("tok_embeddings.weight")[torch.tensor(ids)]
    dumps["inp_embd"] = x0
    S = x0[:, None, :].repeat(1, R, 1)  # [T, R, D]

    def read(S, logit_name, norm_name):
        return rms_norm(wide_read(S, ck.w(logit_name)), ck.w(norm_name), eps)

    def write(S, u, pre):
        return wide_write(S, u, ck.w(pre + "write_logit"), ck.w(pre + "discount.retention_logit"), max_forget)

    prev_sel = None
    for il, (m, f) in enumerate(blocks):
        L = f"layers.{m}."
        x = read(S, L + "attention_connection.reader.read_logit", L + "attention_norm.weight")
        dumps[f"attn_norm-{il}"] = x
        ids = [m] if f is None else [m, f]

        def ffn(rest, ids=ids):
            return ck.at(ids, rest)

        sc = None
        if f is not None and pattern[f] == "E":
            sc = read(S, ffn("shortcut_moe_reader.read_logit"), ffn("shortcut_moe_pre_norm.weight"))
            dumps[f"shortcut_norm-{il}"] = sc

        if pattern[m] == "M":
            H, dk, dv, hh = gdp["n_qk_heads"], gdp["qk_head_dim"], gdp["v_head_dim"], gdp["num_householder"]
            q = x @ ck.w(L + "attention.wq.weight").T
            k = x @ ck.w(L + "attention.wk.weight").T
            v = x @ ck.w(L + "attention.wv.weight").T
            z = x @ ck.w(L + "attention.wo_gate.weight").T
            decay = x @ ck.w(L + "attention.w_decay.weight").T
            beta = x @ ck.w(L + "attention.w_beta.weight").T
            qkv = torch.cat([q, k, v], -1)  # [T, C]
            wc = torch.cat([ck.w(L + f"attention.{n}_conv1d.weight") for n in "qkv"], 0)  # [C, 4]
            W = wc.shape[1]
            pad = torch.cat([torch.zeros(W - 1, qkv.shape[1]), qkv], 0)
            conv = sum(pad[i:i + T] * wc[:, i] for i in range(W))
            conv = F.silu(conv)
            dumps[f"gdp_conv-{il}"] = conv
            qc, kc, vc = conv.split([H * dk, H * hh * dk, H * hh * dv], -1)
            qc = qc.view(T, H, dk)
            kc = kc.view(T, H, hh, dk)
            vc = vc.view(T, H, hh, dv)
            dumps[f"gdp_q-{il}"] = l2norm(qc)
            dumps[f"gdp_k-{il}"] = l2norm(kc)
            g = compute_log_decay(ck.w(L + "attention.decay.A_log"), decay, ck.w(L + "attention.decay.dt_bias"),
                                  (gdp.get("decay") or {}).get("lower_bound"))
            dumps[f"gdp_g-{il}"] = g
            b = torch.sigmoid(beta.float()).view(T, H, hh)
            dumps[f"gdp_beta-{il}"] = b.view(T, H * hh)
            o = gated_delta_net_prefill(qc, kc, vc, g, b, negative=negative)  # [T, H, dv]
            dumps[f"gdp_o-{il}"] = o
            dumps[f"gdp_z-{il}"] = z
            on = rms_norm_gated(o.reshape(T, H * dv), ck.w(L + "attention.o_norm.weight"), z, eps, dv)
            dumps[f"gdp_o_norm-{il}"] = on
            out = on @ ck.w(L + "attention.wo.weight").T
        else:
            nh, hd = p["n_heads"], p["head_dim"]
            q = (x @ ck.w(L + "attention.wq.weight").T).view(T, nh, hd)
            k = x @ ck.w(L + "attention.wk.weight").T
            v = x @ ck.w(L + "attention.wv.weight").T
            if dsa.get("fp8_kv_cache", False):
                k, v = fp8_round(k, 128, 0.0), fp8_round(v, 128, 0.0)
            dumps[f"Qcur-{il}"] = q
            dumps[f"Kcur-{il}"] = k.view(T, 1, hd)
            dumps[f"Vcur-{il}"] = v.view(T, 1, hd)
            causal = torch.tril(torch.ones(T, T, dtype=torch.bool))
            if sharing[m] == "full":
                ih, idim, topk = dsa["n_heads"], dsa["head_dim"], dsa["topk"]
                ieps = dsa.get("norm_eps", 1e-6)
                qi = layer_norm(x, ck.w(L + "attention.indexer.q_input_norm.weight"),
                                ck.w(L + "attention.indexer.q_input_norm.bias"), ieps)
                fp8i = dsa.get("fp8_indexer", True)
                qi = qi @ ck.w(L + "attention.indexer.wq_b.weight").T
                qi = (fp8_round(qi, idim, 1e-10) if fp8i else qi).view(T, ih, idim)
                ki = x @ ck.w(L + "attention.indexer.wk.weight").T
                ki = layer_norm(ki, ck.w(L + "attention.indexer.k_norm.weight"), ck.w(L + "attention.indexer.k_norm.bias"), ieps)
                ki = fp8_round(ki, idim, 1e-10) if fp8i else ki
                wi = x @ ck.w(L + "attention.indexer.weights_proj.weight").T
                dumps[f"indexer_q-{il}"] = qi
                dumps[f"indexer_k-{il}"] = ki.view(T, 1, idim)
                score = torch.einsum("th,ths->ts", wi * (idim ** -0.5 * ih ** -0.5),
                                     torch.relu(torch.einsum("thd,sd->ths", qi, ki)))
                score = score.masked_fill(~causal, float("-inf"))
                dumps[f"indexer_score-{il}"] = score
                n_top = min(T, topk)
                top = torch.topk(score, n_top, dim=-1).indices
                sel = torch.zeros(T, T, dtype=torch.bool)
                sel.scatter_(1, top, True)
                prev_sel = sel & causal
            sel = prev_sel if prev_sel is not None else causal
            # negative control of the sparse mixer: the scores scaled by the head size, not its square root
            att = torch.einsum("thd,sd->ths", q, k) * (hd ** -1.0 if negative == "attention_scale" else hd ** -0.5)
            att = att.masked_fill(~sel[:, None, :], float("-inf"))
            o = torch.einsum("ths,sd->thd", torch.softmax(att, -1), v)
            dumps[f"kqv_out-{il}"] = o.reshape(T, nh * hd)
            out = o.reshape(T, nh * hd) @ ck.w(L + "attention.wo.weight").T
        dumps[f"mixer_out-{il}"] = out
        S = write(S, out, L + "attention_connection.writer.")
        dumps[f"streams_mixer-{il}"] = S

        if f is not None:
            y = read(S, ffn("ffn_connection.reader.read_logit"), ffn("ffn_norm.weight"))
            dumps[f"ffn_norm-{il}"] = y
            if pattern[f] == "-":
                u = clamped_relu2(y @ ck.w(ffn("ffn.ffn.w1.weight")).T, clamp) @ ck.w(ffn("ffn.ffn.w2.weight")).T
            else:
                logits = sc @ ck.w(ffn("gate.weight")).T
                dumps[f"ffn_moe_logits-{il}"] = logits
                weights, top = sigmoid_bias_routing(logits, ck.raw(ffn("router_biases")), moe["num_experts_per_tok"],
                                                    moe["routed_scale"], moe.get("router_bias_space", "logit"))
                lat = sc @ ck.w(ffn("routed_expert_down_proj.weight")).T
                dumps[f"ffn_routed_in-{il}"] = lat
                routed = torch.zeros_like(lat)
                for t in range(T):
                    for j in range(top.shape[1]):
                        e = int(top[t, j])
                        E = f"experts.{e}."
                        w1 = dequantize_mxfp4_e8m0(ck.raw(ffn(E + "w1.weight")), ck.raw(ffn(E + "w1.weight_scale")))
                        w2 = dequantize_mxfp4_e8m0(ck.raw(ffn(E + "w2.weight")), ck.raw(ffn(E + "w2.weight_scale")))
                        routed[t] += weights[t, j] * (clamped_relu2(lat[t] @ w1.T, clamp) @ w2.T)
                dumps[f"ffn_moe_out-{il}"] = routed
                routed = rms_norm(routed, ck.w(ffn("routed_expert_norm.weight")), eps) @ ck.w(ffn("routed_expert_up_proj.weight")).T
                dumps[f"ffn_routed_out-{il}"] = routed
                shared = clamped_relu2(y @ ck.w(ffn("shared_experts.w1.weight")).T, clamp) @ ck.w(ffn("shared_experts.w2.weight")).T
                dumps[f"ffn_shexp-{il}"] = shared
                u = routed + shared
            dumps[f"ffn_out-{il}"] = u
            S = wide_write(S, u, ck.w(ffn("ffn_connection.writer.write_logit")),
                           ck.w(ffn("ffn_connection.writer.discount.retention_logit")), max_forget)
        dumps[f"l_out-{il}"] = S

    h = rms_norm(wide_read(S, ck.w("wide_residual_readout.read_logit")), ck.w("norm.weight"), eps)
    dumps["result_norm"] = h
    dumps["result_output"] = h @ ck.w("output.weight").T
    return dumps


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("ckpt", type=pathlib.Path)
    ap.add_argument("ids", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--variant-negative", default=None, choices=(None, "decay_every_step", "attention_scale"))
    a = ap.parse_args()
    ck = Checkpoint(a.ckpt)
    for prompt in json.loads(a.ids.read_text())["prompts"]:
        d = forward(ck, prompt["ids"], negative=a.variant_negative)
        out = a.out / prompt["id"]
        out.mkdir(parents=True, exist_ok=True)
        for name, t in d.items():
            np.save(out / f"{name}.npy", t.float().numpy())
        print(prompt["id"], len(prompt["ids"]), "positions,", len(d), "tensors")


if __name__ == "__main__":
    main()
