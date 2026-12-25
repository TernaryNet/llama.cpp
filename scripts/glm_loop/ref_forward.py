#!/usr/bin/env python3
"""The reference reading of a tiny GLM-5.4 checkpoint (make_tiny.py): Transformers' own GlmLoopForConditionalGeneration
on the CPU in float32, every sequence alone and whole, with no cache.

    ref_forward.py CKPT IDS_JSON OUT_DIR [--top 20] [--negative no_damp|full_window|gate_swap|no_topk]

IDS is {"prompts": [{"id", "ids"}, ...]}. OUT_DIR gets, a prompt each, <id>/logits.npy (T x vocab, float32, row i
the logits after ids[0..i]) and readback.json in llama-readback's format (top[0] null, top[i] the `top` likeliest
next ids after ids[0..i-1] as [id, log-probability]).

Before reading, the loaded model is checked against the checkpoint: every text tensor is found under the name the
reference gives it (the loop gates, the merged experts) with the same values, nothing is missing, and the only
tensors left over are the draft layer's. An FP8 checkpoint (quant_method mxfp8) is read dequantised: weight times
2^(scale - 127) a block of 1 x 32, in float32.

--negative reads with a deliberately wrong model, the controls of the comparison: no_damp makes both loop gates 1
(each cycle's output taken whole), full_window gives the second cycle a causal mask with no window, gate_swap gives
each cycle the other cycle's gate, no_topk lets every indexer keep every key (dense attention). Each must fail the
comparison: the last shows that the sequences are long enough for the indexer's selection to matter.
"""

import argparse
import json
import pathlib
import re
import shutil
import sys

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file


def read_checkpoint(ckpt: pathlib.Path) -> dict[str, torch.Tensor]:
    index = json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"]
    out = {}
    for fname in sorted(set(index.values())):
        with safe_open(str(ckpt / fname), framework="pt") as f:
            for k in f.keys():
                out[k] = f.get_tensor(k)
    return out


def dequantised_copy(ckpt: pathlib.Path, out: pathlib.Path) -> pathlib.Path:
    cfg = json.loads((ckpt / "config.json").read_text())
    qc = cfg.pop("quantization_config")
    assert qc["quant_method"] == "mxfp8" and qc["weight_block_size"] == [1, 32], qc
    t = read_checkpoint(ckpt)
    plain = {}
    for k, v in t.items():
        if k.endswith(".weight_scale_inv"):
            continue
        s = t.get(k.removesuffix(".weight") + ".weight_scale_inv") if k.endswith(".weight") else None
        if s is not None:
            scale = torch.pow(2.0, s.float() - 127.0).repeat_interleave(32, 1)
            plain[k] = v.float() * scale
        else:
            plain[k] = v.float()
    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in plain.items()}, str(out / "model.safetensors"), metadata={"format": "pt"})
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    for f in ckpt.iterdir():
        if f.name.startswith("tokenizer") or f.name in ("chat_template.jinja", "generation_config.json"):
            shutil.copy(f, out / f.name)
    return out


def loaded_name(name: str) -> str | None:
    """The name the reference gives a checkpoint tensor (None: kept as experts merged into one tensor)."""
    m = re.match(r"^loop_region_gate_1_(\d+)\.(weight|bias)$", name)
    if m:
        return f"model.language_model.loop_damp_gates.{m.group(1)}.{m.group(2)}"
    if re.search(r"\.mlp\.experts\.\d+\.", name):
        return None
    return name


def check_loaded(model, t: dict[str, torch.Tensor], n_layers: int) -> None:
    sd = model.state_dict()
    used = set()
    for name, v in t.items():
        if name.startswith("model.visual.") or name.endswith(".weight_scale_inv"):
            continue
        if re.match(rf"^model\.language_model\.layers\.{n_layers}\.", name):
            continue
        ln = loaded_name(name)
        if ln is None:
            m = re.match(r"^(.*\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$", name)
            assert m is not None, name
            base, e, kind = m.group(1), int(m.group(2)), m.group(3)
            if kind == "down_proj":
                got = sd[base + ".down_proj"][e]
                used.add(base + ".down_proj")
            else:
                gu = sd[base + ".gate_up_proj"][e]
                half = gu.shape[0] // 2
                got = gu[:half] if kind == "gate_proj" else gu[half:]
                used.add(base + ".gate_up_proj")
        else:
            got = sd[ln]
            used.add(ln)
        if not torch.equal(got.float(), v.float()):
            raise SystemExit(f"loaded tensor for {name} differs from the checkpoint")
    text_params = {k for k in sd if not k.startswith("model.visual.") and k != "lm_head.weight"}
    text_params.add("lm_head.weight")
    missing = sorted(k for k in text_params if k not in used and "rotary" not in k and "mrope" not in k)
    if missing:
        raise SystemExit(f"text tensors of the reference not in the checkpoint: {missing[:8]}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("ckpt", type=pathlib.Path)
    ap.add_argument("ids", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--negative", choices=["no_damp", "full_window", "gate_swap", "no_topk"])
    a = ap.parse_args()

    from transformers import GlmLoopForConditionalGeneration  # ty: ignore[import-not-found]

    torch.manual_seed(0)
    cfg = json.loads((a.ckpt / "config.json").read_text())
    src = a.ckpt
    if "quantization_config" in cfg:
        src = dequantised_copy(a.ckpt, a.out / "dequantised")
    t = read_checkpoint(a.ckpt) if src == a.ckpt else dict(_read_single(src))
    n_layers = cfg["text_config"]["num_hidden_layers"]

    model, info = GlmLoopForConditionalGeneration.from_pretrained(
        str(src), dtype=torch.float32, attn_implementation="eager", output_loading_info=True
    )
    model.eval()
    unexpected = [k for k in info["unexpected_keys"] if not re.search(rf"layers\.{n_layers}\.", k)]
    if info["missing_keys"] or unexpected or info.get("mismatched_keys"):
        raise SystemExit(f"loading: missing {info['missing_keys']}, unexpected {unexpected}, mismatched {info.get('mismatched_keys')}")
    check_loaded(model, t, n_layers)

    lm = model.model.language_model
    if a.negative == "no_damp":
        with torch.no_grad():
            for g in lm.loop_damp_gates:
                g.weight.zero_()
                g.bias.fill_(60.0)
    if a.negative == "gate_swap":
        with torch.no_grad():
            g0, g1 = lm.loop_damp_gates[0], lm.loop_damp_gates[1]
            w0, b0 = g0.weight.clone(), g0.bias.clone()
            g0.weight.copy_(g1.weight)
            g0.bias.copy_(g1.bias)
            g1.weight.copy_(w0)
            g1.bias.copy_(b0)

    if a.negative == "no_topk":
        from transformers.models.glm_loop.modeling_glm_loop import GlmLoopIndexer  # pyright: ignore[reportMissingImports]  # ty: ignore[import-not-found]

        for m in lm.modules():
            if isinstance(m, GlmLoopIndexer):
                m.index_topk = 1 << 30

    a.out.mkdir(parents=True, exist_ok=True)
    out_prompts = []
    for p in json.loads(a.ids.read_text())["prompts"]:
        ids = torch.tensor([p["ids"]], dtype=torch.long)
        n = ids.shape[1]
        kwargs = {}
        if a.negative == "full_window":
            causal = torch.ones(n, n, dtype=torch.bool).tril()[None, None]
            kwargs["attention_mask"] = {"indexed_attention": causal, "sliding_attention": causal}
        with torch.no_grad():
            logits = model(input_ids=ids, use_cache=False, **kwargs).logits[0].float()
        d = a.out / p["id"]
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "logits.npy", logits.numpy())
        lp = torch.log_softmax(logits.double(), -1)
        tops = [None]
        for i in range(1, n):
            v, k = torch.sort(lp[i - 1], descending=True, stable=True)
            tops.append([[int(k[r]), float(v[r])] for r in range(a.top)])
        out_prompts.append({"id": p["id"], "ids": p["ids"], "top": tops})
        print(json.dumps({"id": p["id"], "positions": n - 1}))  # noqa: NP100
    (a.out / "readback.json").write_text(json.dumps({"prompts": out_prompts}))
    return 0


def _read_single(src: pathlib.Path):
    with safe_open(str(src / "model.safetensors"), framework="pt") as f:
        for k in f.keys():
            yield k, f.get_tensor(k)


if __name__ == "__main__":
    sys.exit(main())
