#!/usr/bin/env python3
"""Every metadata key of a converted Mistral Large 5 GGUF against what the checkpoint's params.json says, as a gate:
each key the converter writes from params.json is recomputed here from params.json by its own rule and compared,
and a key of the GGUF that this table does not know is reported too. Ends with 0 only when every key matches and
none is unknown. A params.json with an `mtp` block expects the draft layer as the block after the trunk's (the
converter's default); --no-mtp expects the file the converter writes with --no-mtp.

    kv_diff.py PARAMS_JSON GGUF [--no-mtp]
"""

import json
import math
import pathlib
import sys

root = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "gguf-py"))
import gguf  # noqa: E402

A = "mistral-large5"


def blocks(pattern: str):
    mixer, ffn = [], []
    for sym in pattern:
        if sym in "M*":
            mixer.append(sym)
            ffn.append("")
        else:
            ffn[-1] = sym
    return mixer, ffn


def expected(p: dict, draft: bool = True) -> dict:
    """The value of each key, from params.json alone, with the field it comes from."""
    pattern = p["hybrid_layer_pattern"]
    mixer, ffn = blocks(pattern)
    mtp = p.get("mtp") if draft else None
    # the draft layers after the trunk: a sparse attention with its own indexer and a latent MoE each
    n_draft = int(mtp["n_layers"]) if mtp else 0
    mixer_all, ffn_all = mixer + ["*"] * n_draft, ffn + ["E"] * n_draft
    moe, gdp, dsa = p["moe"], p["gdp"], p.get("dsa") or {}
    wres = p["residual"]["wide_residual"]
    sharing = (dsa.get("sharing") or "full").split(",")
    mode = [m for m, s in zip(sharing, pattern) if s in "M*"]
    lower = (gdp.get("decay") or {}).get("lower_bound")
    e = {
        "general.architecture": ("-", A),
        f"{A}.block_count": ("hybrid_layer_pattern (mixers) + mtp.n_layers", len(mixer) + n_draft),
        f"{A}.context_length": ("max_position_embeddings", p.get("max_position_embeddings") or p.get("max_seq_len")),
        f"{A}.embedding_length": ("dim", p["dim"]),
        f"{A}.feed_forward_length": ("hidden_dim / moe.expert_hidden_dim x num_shared_experts, per block",
                                     [p["hidden_dim"] if f == "-" else (moe["expert_hidden_dim"] * moe.get("num_shared_experts", 1) if f == "E" else 0) for f in ffn_all]),
        f"{A}.attention.head_count": ("n_heads", p["n_heads"]),
        f"{A}.attention.head_count_kv": ("n_kv_heads on * blocks and draft layers, 0 on M", [p["n_kv_heads"] if s == "*" else 0 for s in mixer_all]),
        f"{A}.attention.key_length": ("head_dim", p["head_dim"]),
        f"{A}.attention.value_length": ("v_head_dim or head_dim", p.get("v_head_dim") or p["head_dim"]),
        f"{A}.attention.layer_norm_rms_epsilon": ("norm_eps", p["norm_eps"]),
        f"{A}.vocab_size": ("vocab_size", p["vocab_size"]),
        f"{A}.hybrid_layer_pattern": ("hybrid_layer_pattern", pattern),
        f"{A}.wide_residual.count": ("residual.wide_residual.num_residuals", wres["num_residuals"]),
        f"{A}.wide_residual.max_forget": ("residual.wide_residual.retention.max_forget", wres["retention"]["max_forget"]),
        f"{A}.activation_tanh_clamp": ("squared_relu_tanh_clamp_scale", p["squared_relu_tanh_clamp_scale"]),
        f"{A}.ssm.conv_kernel": ("gdp.conv_kernel_size", gdp["conv_kernel_size"]),
        f"{A}.ssm.state_size": ("gdp.qk_head_dim", gdp["qk_head_dim"]),
        f"{A}.ssm.group_count": ("gdp.n_qk_heads", gdp["n_qk_heads"]),
        f"{A}.ssm.time_step_rank": ("gdp.n_v_heads", gdp["n_v_heads"]),
        f"{A}.ssm.inner_size": ("gdp.n_v_heads x gdp.v_head_dim", gdp["n_v_heads"] * gdp["v_head_dim"]),
        f"{A}.ssm.householder_count": ("gdp.num_householder", gdp.get("num_householder", 1)),
        f"{A}.expert_count": ("moe.num_experts", moe["num_experts"]),
        f"{A}.expert_used_count": ("moe.num_experts_per_tok", moe["num_experts_per_tok"]),
        f"{A}.expert_feed_forward_length": ("moe.expert_hidden_dim", moe["expert_hidden_dim"]),
        f"{A}.expert_shared_count": ("moe.num_shared_experts", moe.get("num_shared_experts", 1)),
        f"{A}.expert_weights_scale": ("moe.routed_scale", moe.get("routed_scale", 1.0)),
        f"{A}.expert_weights_norm": ("moe.renorm_strategy NORMALIZED_SIGMOID", moe.get("renorm_strategy", "NORMALIZED_SIGMOID") == "NORMALIZED_SIGMOID"),
        f"{A}.expert_gating_func": ("moe.renorm_strategy NORMALIZED_SIGMOID (sigmoid = 2)", 2),
        f"{A}.expert_latent_length": ("moe.expert_latent_dim", moe["expert_latent_dim"]),
        f"{A}.expert_bias_on_logits": ("moe.router_bias_space == logit", moe.get("router_bias_space", "logit") == "logit"),
    }
    if lower is not None:
        e[f"{A}.ssm.decay_lower_bound"] = ("gdp.decay.lower_bound", lower)
    if dsa.get("topk"):
        e.update({
            f"{A}.attention.indexer.head_count": ("dsa.n_heads", dsa["n_heads"]),
            f"{A}.attention.indexer.key_length": ("dsa.head_dim", dsa["head_dim"]),
            f"{A}.attention.indexer.top_k": ("dsa.topk", dsa["topk"]),
            f"{A}.attention.indexer.types": ("dsa.sharing on the mixers (full), a draft layer's own",
                                             [s == "*" and m == "full" for s, m in zip(mixer, mode)] + [True] * n_draft),
            f"{A}.attention.layer_norm_epsilon": ("dsa.norm_eps", dsa.get("norm_eps", 1e-6)),
            f"{A}.fp8_kv_cache": ("dsa.fp8_kv_cache", bool(dsa.get("fp8_kv_cache", False))),
            f"{A}.fp8_indexer": ("dsa.fp8_indexer", bool(dsa.get("fp8_indexer", True))),
        })
    if mtp:
        e.update({
            f"{A}.nextn_predict_layers": ("mtp.n_layers", n_draft),
            f"{A}.nextn_predict_depth": ("mtp.depth", mtp["depth"]),
            f"{A}.nextn.fp8_kv_cache": ("mtp.dsa.fp8_kv_cache", bool((mtp.get("dsa") or {}).get("fp8_kv_cache", False))),
        })
    return e


# keys that do not come from params.json: the tokenizer's (from tekken.json) and the writer's own
OTHER_PREFIXES = ("GGUF.", "general.", "tokenizer.")


def same(a, b) -> bool:
    if isinstance(b, bool) or isinstance(a, bool):
        return bool(a) == bool(b) and type(a) in (bool, int) and type(b) in (bool, int)
    if isinstance(b, float) or isinstance(a, float):
        return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=0.0)
    if isinstance(b, list):
        return isinstance(a, list) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def main() -> int:
    args = [a for a in sys.argv[1:] if a != "--no-mtp"]
    p = json.loads(pathlib.Path(args[0]).read_text())
    r = gguf.GGUFReader(args[1])
    got = {k: f.contents() for k, f in r.fields.items()}
    want = expected(p, draft="--no-mtp" not in sys.argv[1:])
    bad = 0
    rows = []
    for k, (src, v) in want.items():
        g = got.get(k, "<absent>")
        ok = same(g, v)
        bad += not ok
        rows.append((k, src, v, g, ok))
    unknown = [k for k in got if k not in want and not k.startswith(OTHER_PREFIXES)]
    for k, src, v, g, ok in rows:
        print(f"{'ok  ' if ok else 'DIFF'} {k} = {json.dumps(g, default=str)[:80]}   (params.json {src}: {json.dumps(v)[:80]})")
    for k in unknown:
        print(f"UNKNOWN {k} = {json.dumps(got[k], default=str)[:80]}")
    print(f"{len(rows)} keys from params.json, {bad} differing, {len(unknown)} unknown; "
          f"tokenizer.ggml.pre = {got.get('tokenizer.ggml.pre')}, general.architecture = {got.get('general.architecture')}")
    return 0 if bad == 0 and not unknown else 1


if __name__ == "__main__":
    sys.exit(main())
