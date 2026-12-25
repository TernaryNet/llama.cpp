#!/usr/bin/env python3
"""The routed experts of a converted GGUF against the checkpoint, value for value: every expert tensor of the
chosen MoE symbols decoded from the GGUF (gguf-py's MXFP4 dequantiser, ggml's block layout) and from the
checkpoint by the lab's own decoder (ref_forward.dequantize_mxfp4_e8m0), compared bit for bit.

    check_experts.py CKPT_DIR GGUF [--blocks 0,1 | --all]

Blocks are the GGUF's (a mixer and its FFN); the default is the first two blocks with a latent MoE.
"""

import argparse
import json
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ref_forward  # noqa: E402

root = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "gguf-py"))
import gguf  # noqa: E402
from gguf import quants  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("ckpt", type=pathlib.Path)
    ap.add_argument("gguf", type=pathlib.Path)
    ap.add_argument("--blocks", default=None)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()

    ck = ref_forward.Checkpoint(a.ckpt)
    pattern = ck.p["hybrid_layer_pattern"]
    n_expert = ck.p["moe"]["num_experts"]
    # each MoE block's experts, under whichever of its ids holds them (the previews: the mixer's)
    moe_blocks = {}
    blk = -1
    ids = {}
    for sub, sym in enumerate(pattern):
        if sym in "M*":
            blk += 1
        ids.setdefault(blk, []).append(sub)
        if sym == "E":
            moe_blocks[blk] = None
    for b in moe_blocks:
        moe_blocks[b] = next(i for i in ids[b] if ck.has(f"layers.{i}.experts.0.w1.weight"))
    if a.all:
        chosen = sorted(moe_blocks)
    elif a.blocks:
        chosen = [int(b) for b in a.blocks.split(",")]
    else:
        chosen = sorted(moe_blocks)[:2]

    reader = gguf.GGUFReader(str(a.gguf))
    tensors = {t.name: t for t in reader.tensors}
    total, differ, n_tensors = 0, 0, 0
    for b in chosen:
        sub = moe_blocks[b]
        for proj, name in (("w1", f"blk.{b}.ffn_up_exps.weight"), ("w2", f"blk.{b}.ffn_down_exps.weight")):
            t = tensors[name]
            if t.tensor_type != gguf.GGMLQuantizationType.MXFP4:
                raise SystemExit(f"{name} is {t.tensor_type.name}, not MXFP4")
            got = quants.dequantize(np.asarray(t.data), t.tensor_type)  # [n_expert, rows, cols]
            for e in range(n_expert):
                pre = f"layers.{sub}.experts.{e}.{proj}"
                want = ref_forward.dequantize_mxfp4_e8m0(ck.raw(pre + ".weight"), ck.raw(pre + ".weight_scale")).numpy()
                g = got[e].astype(np.float32)
                # bit for bit, but for the sign of zero: the E2M1 code 8 is -0 in the lab's table and +0 in ggml's
                # (both multiply to a zero)
                d = int(((g.view(np.uint32) != want.view(np.uint32)) & ~((g == 0) & (want == 0))).sum())
                total += want.size
                differ += d
                n_tensors += 1
            print(f"block {b} (symbol {sub}) {proj}: {n_expert} experts, {got.shape[1]}x{got.shape[2]} each")
    print(json.dumps({"blocks": chosen, "expert_tensors": n_tensors, "values": total, "values_differing": differ}))
    return 0 if differ == 0 and n_tensors > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
