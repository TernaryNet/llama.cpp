#!/usr/bin/env python3
"""The converter's placement of every tensor of a real checkpoint, from its names and shapes alone (no weights):
the index, and each part's safetensors header (a ranged read of the part's first bytes), run through the converter's
own `modify_tensors` and `generate_extra_tensors` on shape-only tensors, against the tensors the graph loads, each
with its shape, computed here from params.json by the rules of `load_arch_tensors` (src/models/mistral-large5.cpp).
Ends with 0 only when every checkpoint tensor is placed or left out by name, every tensor the graph loads is made
exactly once, and every shape matches.

    check_index.py MODEL_DIR HEADER_JSON...

MODEL_DIR holds params.json and consolidated.safetensors.index.json; each HEADER_JSON is the JSON header of one
part (the bytes after its first 8), or the part itself (`.safetensors`, of which only the header is read). The MXFP8 rounding needs values, so it is not run here (NEMOCHONK_NO_MXFP8).
"""

import json
import os
import pathlib
import struct
import sys

import torch

root = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / "gguf-py"))
os.environ["NEMOCHONK_NO_MXFP8"] = "1"

import gguf  # noqa: E402
from conversion import mistral5  # noqa: E402

DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8, "F16": torch.float16}


class Writer:
    def __init__(self):
        self.made = {}

    def add_tensor(self, name, data, raw_dtype=None):
        shape = tuple(int(x) for x in data.shape)
        if raw_dtype == gguf.GGMLQuantizationType.MXFP4:
            # stored as bytes: [n_expert, rows, blocks*17] -> [n_expert, rows, cols]
            shape = shape[:-1] + (shape[-1] // 17 * 32,)
        self.made.setdefault(name, []).append(shape)


def expected(p: dict) -> dict:
    """Every tensor the graph loads, name -> shape in the checkpoint's order (ggml's ne reversed)."""
    mixer, ffn = [], []
    for s in p["hybrid_layer_pattern"]:
        if s in "M*":
            mixer.append(s)
            ffn.append("")
        else:
            ffn[-1] = s
    d, gdp, moe, dsa = p["dim"], p["gdp"], p["moe"], p.get("dsa") or {}
    r = p["residual"]["wide_residual"]["num_residuals"]
    hk, dk, dv, hh = gdp["n_qk_heads"], gdp["qk_head_dim"], gdp["v_head_dim"], gdp.get("num_householder", 1)
    key_dim, value_dim = hk * dk, gdp["n_v_heads"] * dv
    conv_dim = key_dim + hh * (key_dim + value_dim)
    nh, hd, nkv = p["n_heads"], p["head_dim"], p["n_kv_heads"]
    lat, nf, ne = moe["expert_latent_dim"], moe["expert_hidden_dim"], moe["num_experts"]
    sharing = (dsa.get("sharing") or "full").split(",")
    mode = [m for m, s in zip(sharing, p["hybrid_layer_pattern"]) if s in "M*"]
    v = p["vocab_size"]
    e = {"token_embd.weight": (v, d), "output.weight": (v, d), "output_norm.weight": (d,), "output_wres_read.weight": (r,)}
    for i, (m, f) in enumerate(zip(mixer, ffn)):
        b = f"blk.{i}."
        e.update({b + "attn_norm.weight": (d,), b + "wres_attn_read.weight": (r,), b + "wres_attn_write.weight": (r,),
                  b + "wres_attn_retain.weight": (r,)})
        if m == "M":
            e.update({b + "attn_q.weight": (key_dim, d), b + "attn_k.weight": (hh * key_dim, d),
                      b + "attn_v.weight": (hh * value_dim, d), b + "attn_gate.weight": (value_dim, d),
                      b + "ssm_alpha.weight": (gdp["n_v_heads"], d), b + "ssm_beta.weight": (gdp["n_v_heads"] * hh, d),
                      b + "ssm_dt.bias": (gdp["n_v_heads"],), b + "ssm_a": (gdp["n_v_heads"],),
                      b + "ssm_conv1d.weight": (conv_dim, gdp["conv_kernel_size"]), b + "ssm_norm.weight": (value_dim,),
                      b + "attn_output.weight": (d, value_dim)})
        else:
            e.update({b + "attn_q.weight": (nh * hd, d), b + "attn_k.weight": (nkv * hd, d),
                      b + "attn_v.weight": (nkv * hd, d), b + "attn_output.weight": (d, nh * hd)})
            if dsa.get("topk") and mode[i] == "full":
                ih, idim = dsa["n_heads"], dsa["head_dim"]
                e.update({b + "indexer.q_norm.weight": (d,), b + "indexer.q_norm.bias": (d,),
                          b + "indexer.attn_q_b.weight": (ih * idim, d), b + "indexer.attn_k.weight": (idim, d),
                          b + "indexer.k_norm.weight": (idim,), b + "indexer.k_norm.bias": (idim,),
                          b + "indexer.proj.weight": (ih, d)})
        if not f:
            continue
        e.update({b + "ffn_norm.weight": (d,), b + "wres_ffn_read.weight": (r,), b + "wres_ffn_write.weight": (r,),
                  b + "wres_ffn_retain.weight": (r,)})
        if f == "-":
            e.update({b + "ffn_up.weight": (p["hidden_dim"], d), b + "ffn_down.weight": (d, p["hidden_dim"])})
        else:
            nsh = nf * moe.get("num_shared_experts", 1)
            e.update({b + "wres_shortcut_read.weight": (r,), b + "ffn_shortcut_norm.weight": (d,),
                      b + "ffn_gate_inp.weight": (ne, d), b + "exp_probs_b.bias": (ne,),
                      b + "ffn_routed_down.weight": (lat, d), b + "ffn_routed_up.weight": (d, lat),
                      b + "ffn_routed_norm.weight": (lat,), b + "ffn_up_exps.weight": (ne, nf, lat),
                      b + "ffn_down_exps.weight": (ne, lat, nf), b + "ffn_up_shexp.weight": (nsh, d),
                      b + "ffn_down_shexp.weight": (d, nsh)})
    # the draft layers after the trunk (params.json's mtp block): a sparse attention with its own indexer and a latent
    # MoE, one residual stream, the shortcut norm where mtp.shortcut_moe
    mtp = p.get("mtp") or {}
    for j in range(int(mtp.get("n_layers", 0))):
        b = f"blk.{len(mixer) + j}."
        mdsa = mtp["dsa"]
        ih, idim = mdsa["n_heads"], mdsa["head_dim"]
        nsh = nf * moe.get("num_shared_experts", 1)
        e.update({b + "nextn.eh_proj.weight": (d, 2 * d), b + "nextn.enorm.weight": (d,), b + "nextn.hnorm.weight": (d,),
                  b + "nextn.shared_head_norm.weight": (d,), b + "attn_norm.weight": (d,),
                  b + "attn_q.weight": (nh * hd, d), b + "attn_k.weight": (nkv * hd, d),
                  b + "attn_v.weight": (nkv * hd, d), b + "attn_output.weight": (d, nh * hd),
                  b + "indexer.q_norm.weight": (d,), b + "indexer.q_norm.bias": (d,),
                  b + "indexer.attn_q_b.weight": (ih * idim, d), b + "indexer.attn_k.weight": (idim, d),
                  b + "indexer.k_norm.weight": (idim,), b + "indexer.k_norm.bias": (idim,),
                  b + "indexer.proj.weight": (ih, d), b + "ffn_norm.weight": (d,),
                  b + "ffn_gate_inp.weight": (ne, d), b + "exp_probs_b.bias": (ne,),
                  b + "ffn_routed_down.weight": (lat, d), b + "ffn_routed_up.weight": (d, lat),
                  b + "ffn_routed_norm.weight": (lat,), b + "ffn_up_exps.weight": (ne, nf, lat),
                  b + "ffn_down_exps.weight": (ne, lat, nf), b + "ffn_up_shexp.weight": (nsh, d),
                  b + "ffn_down_shexp.weight": (d, nsh)})
        if mtp.get("shortcut_moe", False):
            e[b + "ffn_shortcut_norm.weight"] = (d,)
    return e


def main() -> int:
    model = pathlib.Path(sys.argv[1])
    p = json.loads((model / "params.json").read_text())
    names = json.loads((model / "consolidated.safetensors.index.json").read_text())["weight_map"]
    shapes = {}
    for h in sys.argv[2:]:
        path = pathlib.Path(h)
        if path.suffix == ".safetensors":
            # the part itself: its header only
            with path.open("rb") as f:
                header = f.read(struct.unpack("<Q", f.read(8))[0])
        else:
            header = path.read_bytes()
        for k, info in json.loads(header).items():
            if k != "__metadata__":
                shapes[k] = (DTYPES[info["dtype"]], tuple(info["shape"]))
    missing = sorted(set(names) - set(shapes))
    if missing:
        print(f"{len(missing)} names of the index have no header entry, e.g. {missing[:3]}")
        return 1

    conv = object.__new__(mistral5.MistralLarge5Model)
    conv.hparams = p
    conv.model_arch = gguf.MODEL_ARCH.MISTRAL_LARGE5
    conv.gguf_writer = Writer()
    conv.left_out = {}
    conv.n_mxfp8 = conv.n_mxfp8_changed = 0

    def meta(name):
        dtype, shape = shapes[name]
        return lambda: torch.empty(shape, dtype=dtype, device="meta")

    conv.model_tensors = {n: meta(n) for n in names}
    # the converter's own reading of the pattern and the sharing (its __init__ after the base class)
    pattern = p["hybrid_layer_pattern"]
    conv.pattern = pattern
    conv.sub_block, conv.block_mixer, conv.block_ffn = [], [], []
    for sym in pattern:
        if sym in "M*":
            conv.block_mixer.append(sym)
            conv.block_ffn.append("")
        else:
            conv.block_ffn[-1] = sym
        conv.sub_block.append(len(conv.block_mixer) - 1)
    conv.n_block = len(conv.block_mixer)
    conv.no_mtp = conv.mtp_only = False
    conv.mtp = conv._draft_config(p, p.get("dsa") or {})
    conv.n_draft = int(conv.mtp["n_layers"]) if conv.mtp is not None else 0
    conv.block_count = conv.n_block + conv.n_draft
    conv.tensor_map = gguf.get_tensor_name_map(conv.model_arch, conv.block_count)

    made = conv.gguf_writer.made
    errors = []
    for name in sorted(names):
        bid = next((int(x) for x in name.split(".") if x.isdecimal()), None)
        try:
            for out, t in conv.modify_tensors(conv.model_tensors[name](), name, bid):
                made.setdefault(out, []).append(tuple(t.shape))
        except (ValueError, KeyError) as error:
            errors.append(f"{name}: {error}")
    try:
        for out, t in conv.generate_extra_tensors():
            made.setdefault(out, []).append(tuple(t.shape))
    except (ValueError, KeyError) as error:
        errors.append(f"generate_extra_tensors: {error}")

    want = expected(p)
    twice = sorted(k for k, v in made.items() if len(v) > 1)
    extra = sorted(set(made) - set(want))
    absent = sorted(set(want) - set(made))
    wrong = sorted(k for k in set(made) & set(want) if made[k][0] != want[k])
    reasons = {}
    for why in conv.left_out.values():
        reasons[why] = reasons.get(why, 0) + 1
    consumed = sum(1 for n in names if n not in conv.left_out and (n.endswith(".qscale_weight") or ".experts." in n or "_conv1d." in n))
    print(json.dumps({
        "checkpoint_tensors": len(names), "gguf_tensors_made": len(made), "gguf_tensors_the_graph_loads": len(want),
        "left_out": reasons, "consumed_into_others": consumed,
        "errors": errors[:10], "made_twice": twice[:10], "made_but_not_loaded": extra[:10],
        "loaded_but_not_made": absent[:10], "wrong_shape": [(k, made[k][0], want[k]) for k in wrong[:10]],
    }, indent=1))
    ok = not (errors or twice or extra or absent or wrong)
    placed = len(names) - sum(reasons.values())
    print(f"{'OK' if ok else 'FAIL'}: {placed} tensors placed (with {consumed} folded into others), "
          f"{sum(reasons.values())} left out by name; {len(made)} GGUF tensors, all the graph loads, shapes matching"
          if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
