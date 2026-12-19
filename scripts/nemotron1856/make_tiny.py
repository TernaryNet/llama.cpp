#!/usr/bin/env python3
"""A tiny random nemotron_h checkpoint whose routed experts are rows of 1,856, stored in our ternary formats.

    make_tiny.py OUT_DIR [--seed 1856] [--top-k 8] [--u9-experts 2]

Writes, in the Hugging Face layout the fork's converter reads (config.json, model.safetensors):
- the text model of nvidia/Nemotron-Labs-Cascade-3-30B-A3B's family at a small width: 5 layers by the pattern MEM*E
  (state-space mixers, a mixture of experts, attention), hidden size 640, a vocabulary of 512, 8 routed experts and a
  shared expert, the routed experts' moe_intermediate_size 1,856 as the real model's: up [1856, 640], down [640, 1856];
- tight.npz: every routed expert matrix in the stored form (tight layout, as gguf-py/gguf/tight.py reads it): codes,
  k (one per row and group of 128, the down projection's last group short: 64 inputs) and r per row; the experts
  0 .. 8 - u9 in T3G128S8, the last u9 in U9G128S8 (two tiers);
- the checkpoint's routed experts are those stored values decoded, fp32(fp32(2^(-k/16)) * r) * t in F32, so the
  checkpoint in F32 and the packed file hold the same weights (up to that rounding of a U9 code of 3).
Every other tensor is random F32. top-k defaults to every expert, so that a router's near tie cannot pick different
experts on two backends: what is compared is the products.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
from gguf import tight  # noqa: E402

HIDDEN = 640
VOCAB = 512
PATTERN = "MEM*E"
N_EXPERT = 8
FF_EXP = 1856
FF_SHEXP = 512
HEADS, KV_HEADS, HEAD_DIM = 4, 2, 64
M_HEADS, M_HEAD_DIM, D_STATE, N_GROUPS, D_CONV = 8, 64, 16, 2, 4


def config(top_k: int) -> dict:
    return {
        "architectures": ["NemotronHForCausalLM"],
        "model_type": "nemotron_h",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "chunk_size": 128,
        "conv_kernel": D_CONV,
        "expand": 2,
        "head_dim": HEAD_DIM,
        "hidden_dropout": 0.0,
        "hidden_size": HIDDEN,
        "hybrid_override_pattern": PATTERN,
        "initializer_range": 0.02,
        "intermediate_size": FF_EXP,
        "layer_norm_epsilon": 1e-05,
        "mamba_head_dim": M_HEAD_DIM,
        "mamba_hidden_act": "silu",
        "mamba_num_heads": M_HEADS,
        "mamba_proj_bias": False,
        "max_position_embeddings": 4096,
        "mlp_bias": False,
        "mlp_hidden_act": "relu2",
        "moe_intermediate_size": FF_EXP,
        "moe_shared_expert_intermediate_size": FF_SHEXP,
        "n_group": 1,
        "n_groups": N_GROUPS,
        "n_routed_experts": N_EXPERT,
        "n_shared_experts": 1,
        "norm_eps": 1e-05,
        "norm_topk_prob": True,
        "num_attention_heads": HEADS,
        "num_experts_per_tok": top_k,
        "num_hidden_layers": len(PATTERN),
        "num_key_value_heads": KV_HEADS,
        "num_logits_to_keep": 1,
        "partial_rotary_factor": 1.0,
        "rescale_prenorm_residual": True,
        "residual_in_fp32": False,
        "rope_theta": 10000,
        "routed_scaling_factor": 2.5,
        "sliding_window": None,
        "ssm_state_size": D_STATE,
        "tie_word_embeddings": False,
        "time_step_floor": 0.0001,
        "time_step_max": 0.1,
        "time_step_min": 0.001,
        "topk_group": 1,
        "torch_dtype": "float32",
        "use_bias": False,
        "use_cache": True,
        "use_conv_bias": True,
        "use_mamba_kernels": False,
        "vocab_size": VOCAB,
    }


def stored_matrix(rng: np.random.Generator, rows: int, cols: int, fmt: str, scale: float) -> dict:
    """A random matrix in a stored format: codes (uniform over the levels), k (a row's k within a span of 12, i.e. its
    scales within about 2^-0.75 of each other), r (a row reference near `scale`)."""
    lim = 1 if fmt == "T3G128S8" else 4
    t = rng.integers(-lim, lim + 1, size=(rows, cols))
    g = (cols + 127) // 128
    k = 40 + rng.integers(0, 12, size=(rows, 1)) + rng.integers(0, 12, size=(rows, g))
    # a code's magnitude is about lim / 2 on average: r * 2^(-k/16) * lim / 2 ~ scale
    r = (scale * 2.0 / lim * np.exp2(rng.uniform(2.5, 3.5, size=rows))).astype(np.float16)
    raw = tight.pack_codes(t, tight.DIGITS[fmt])
    return {"codes": raw, "k": k.astype(np.uint8), "ref": r, "format": fmt, "columns": cols}


def stored_values(m: dict) -> np.ndarray:
    """fp32(fp32(2^(-k/16)) * r) * t in F32: the weights of a stored matrix, as the F32 checkpoint holds them."""
    t = tight.unpack_codes(m["codes"], tight.DIGITS[m["format"]], m["columns"]).astype(np.float32)
    g = np.arange(m["columns"]) // 128
    s = (np.exp2(-m["k"].astype(np.float64) / 16).astype(np.float32) * m["ref"].astype(np.float32)[:, None]).astype(np.float32)
    return (s[:, g] * t).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--seed", type=int, default=1856)
    ap.add_argument("--top-k", type=int, default=N_EXPERT)
    ap.add_argument("--u9-experts", type=int, default=2, help="the last N experts in U9G128S8 (0: all T3G128S8)")
    a = ap.parse_args()

    from safetensors.numpy import save_file

    rng = np.random.default_rng(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)

    def w(*shape, std=0.02):
        return (rng.standard_normal(shape) * std).astype(np.float32)

    t: dict[str, np.ndarray] = {}
    stored: dict[str, np.ndarray] = {}
    t["backbone.embeddings.weight"] = w(VOCAB, HIDDEN, std=1.0)
    t["backbone.norm_f.weight"] = (1.0 + 0.1 * rng.standard_normal(HIDDEN)).astype(np.float32)
    t["lm_head.weight"] = w(VOCAB, HIDDEN, std=0.05)
    d_inner = M_HEADS * M_HEAD_DIM
    conv_dim = d_inner + 2 * N_GROUPS * D_STATE
    for i, kind in enumerate(PATTERN):
        p = f"backbone.layers.{i}."
        t[p + "norm.weight"] = (1.0 + 0.1 * rng.standard_normal(HIDDEN)).astype(np.float32)
        if kind == "M":
            t[p + "mixer.in_proj.weight"] = w(2 * d_inner + 2 * N_GROUPS * D_STATE + M_HEADS, HIDDEN)
            t[p + "mixer.conv1d.weight"] = w(conv_dim, 1, D_CONV, std=0.3)
            t[p + "mixer.conv1d.bias"] = w(conv_dim, std=0.1)
            t[p + "mixer.A_log"] = np.log(rng.uniform(1, 16, M_HEADS)).astype(np.float32)
            t[p + "mixer.D"] = rng.uniform(0.5, 1.5, M_HEADS).astype(np.float32)
            t[p + "mixer.dt_bias"] = np.log(np.expm1(rng.uniform(1e-3, 0.1, M_HEADS))).astype(np.float32)
            t[p + "mixer.norm.weight"] = (1.0 + 0.1 * rng.standard_normal(d_inner)).astype(np.float32)
            t[p + "mixer.out_proj.weight"] = w(HIDDEN, d_inner)
        elif kind == "*":
            t[p + "mixer.q_proj.weight"] = w(HEADS * HEAD_DIM, HIDDEN)
            t[p + "mixer.k_proj.weight"] = w(KV_HEADS * HEAD_DIM, HIDDEN)
            t[p + "mixer.v_proj.weight"] = w(KV_HEADS * HEAD_DIM, HIDDEN)
            t[p + "mixer.o_proj.weight"] = w(HIDDEN, HEADS * HEAD_DIM)
        elif kind == "E":
            t[p + "mixer.gate.weight"] = w(N_EXPERT, HIDDEN, std=0.05)
            t[p + "mixer.gate.e_score_correction_bias"] = w(N_EXPERT, std=0.01)
            t[p + "mixer.shared_experts.up_proj.weight"] = w(FF_SHEXP, HIDDEN)
            t[p + "mixer.shared_experts.down_proj.weight"] = w(HIDDEN, FF_SHEXP)
            for e in range(N_EXPERT):
                fmt = "U9G128S8" if e >= N_EXPERT - a.u9_experts else "T3G128S8"
                for proj, rows, cols, scale in (("up_proj", FF_EXP, HIDDEN, 0.04), ("down_proj", HIDDEN, FF_EXP, 0.02)):
                    name = p + f"mixer.experts.{e}.{proj}.weight"
                    m = stored_matrix(rng, rows, cols, fmt, scale)
                    t[name] = stored_values(m)
                    for key in ("codes", "k", "ref"):
                        stored[f"{name}:{key}"] = m[key]
                    stored[f"{name}:format"] = np.array(fmt)
        else:
            raise ValueError(kind)

    save_file(t, str(a.out / "model.safetensors"), metadata={"format": "pt"})
    np.savez(a.out / "tight.npz", **stored)
    (a.out / "config.json").write_text(json.dumps(config(a.top_k), indent=1))
    n = sum(v.size for v in t.values())
    print(json.dumps({"tensors": len(t), "weights": int(n), "stored_matrices": len(stored) // 4,
                      "u9_experts": a.u9_experts, "top_k": a.top_k}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
