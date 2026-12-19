#!/usr/bin/env python3
"""Convert the tiny checkpoint of make_tiny.py with the fork's converter: in F32, or with its routed experts packed.

    convert_tiny.py CKPT_DIR OUT.gguf [--packed] [--report report.json]

Both runs are the fork's own NemotronHModel (convert_hf_to_gguf.py's class for NemotronHForCausalLM) with one change:
the vocabulary is the dummy one of test-llama-archs (tokenizer model "test", tok_0 .. tok_511), since the tiny model has
no tokenizer and the checks feed token ids. With --packed, each routed expert stack the converter writes
(blk.N.ffn_up_exps.weight, blk.N.ffn_down_exps.weight, F32 [n_expert, rows, cols]) is replaced by its stored form
packed by gguf-py's tight.py (the converter's packing for our formats): the T3G128S8 experts in the plain stack, the
U9G128S8 experts in the rich stack (_hi), with the tier maps, and one F32 row factor per row and expert (.scale). The
packing checks, per expert, that the converter's F32 weights are the stored values bit for bit (in F32,
fp32(D[k'] * f) * code against make_tiny.py's fp32(fp32(2^(-k/16)) * r) * t).
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gguf-py"))
sys.path.insert(0, str(ROOT))

import gguf  # noqa: E402
from gguf import tight  # noqa: E402


def stored_of(npz, name: str) -> dict:
    return {key: npz[f"{name}:{key}"] for key in ("codes", "k", "ref")} | {"format": str(npz[f"{name}:format"])}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--packed", action="store_true")
    ap.add_argument("--report", type=Path)
    ap.add_argument("--corrupt", action="store_true",
                    help="the negative control: one grid code of the first packed stack changed (its first row's last block, at "
                         "a width of 1,856 the short last group); a block check must find it")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    import torch
    import convert_hf_to_gguf as conv

    hparams = conv.ModelBase.load_hparams(a.ckpt, False)
    arch = conv.get_model_architecture(hparams, conv.ModelType.TEXT)
    base = conv.get_model_class(arch, mmproj=False)
    vocab = int(hparams["vocab_size"])

    class Tiny(base):
        model_arch = base.model_arch

        def set_vocab(self):
            # test-llama-archs' dummy tokenizer: the checks feed token ids
            self.gguf_writer.add_tokenizer_model("test")
            self.gguf_writer.add_token_list([f"tok_{i}" for i in range(vocab)])
            self.gguf_writer.add_token_scores([0.0] * vocab)

    report: dict = {"packed": a.packed, "stacks": []}
    model = Tiny(a.ckpt, gguf.LlamaFileType.ALL_F32, a.out, eager=True)
    if a.packed:
        npz = np.load(a.ckpt / "tight.npz")
        add = model.gguf_writer.add_tensor
        pat = re.compile(r"^blk\.(\d+)\.ffn_(up|down)_exps\.weight$")
        proj_of = {"up": "up_proj", "down": "down_proj"}

        def add_tensor(name, tensor, raw_shape=None, raw_dtype=None, tensor_endianess=None):
            m = pat.match(name)
            if m is None:
                return add(name, tensor, raw_shape=raw_shape, raw_dtype=raw_dtype, tensor_endianess=tensor_endianess)
            bid, which = int(m.group(1)), m.group(2)
            dense = np.asarray(tensor, dtype=np.float32)
            n_expert, rows, cols = dense.shape
            mats = [stored_of(npz, f"backbone.layers.{bid}.mixer.experts.{e}.{proj_of[which]}.weight") for e in range(n_expert)]
            tiers = {"T3G128S8": [e for e in range(n_expert) if mats[e]["format"] == "T3G128S8"],
                     "U9G128S8": [e for e in range(n_expert) if mats[e]["format"] == "U9G128S8"]}
            if not tiers["T3G128S8"]:
                raise ValueError(f"{name}: no ternary expert for the plain stack")
            stacks = [("T3G128S8", name)]
            if tiers["U9G128S8"]:
                stacks.append(("U9G128S8", name.replace("_exps.weight", "_exps_hi.weight")))
            for fmt, sname in stacks:
                blocks, factors, qt = [], [], None
                for e in tiers[fmt]:
                    mt = mats[e]
                    qt, b, f = tight.pack(mt["codes"], mt["k"], mt["ref"], fmt, cols)
                    # the converter's F32 weights are the stored values
                    codes, kw = tight.unpack_blocks(b, qt, cols)
                    # (in F32: fp32(D[k'] * f) is fp32(fp32(2^(-k/16)) * r) bit for bit, times the code)
                    s32 = (gguf.quants.T3_2._GRID[kw.astype(np.intp)] * f[:, None]).astype(np.float32)
                    vals = (s32 * codes.astype(np.float32)).astype(np.float32)
                    if not np.array_equal(vals.view(np.uint32), dense[e].view(np.uint32)):
                        bad = int((vals.view(np.uint32) != dense[e].view(np.uint32)).sum())
                        raise ValueError(f"{name} expert {e}: {bad} weights of the checkpoint differ from its stored form")
                    blocks.append(b)
                    factors.append(f)
                stack = np.stack(blocks)
                if a.corrupt and not report["stacks"]:
                    # byte 0 of a 64-weight block is its grid code: its scale moves by 2^(1/32) per step
                    nbytes = gguf.GGML_QUANT_SIZES[qt][1]
                    stack[0, 0, -nbytes] = (int(stack[0, 0, -nbytes]) + 16) % 256
                    report["corrupted"] = {"name": sname, "expert": tiers[fmt][0], "row": 0, "block": "last"}
                add(sname, stack, raw_dtype=qt)
                add(sname.replace(".weight", ".scale"), np.stack(factors).astype(np.float32))
                report["stacks"].append({"name": sname, "type": qt.name, "experts": tiers[fmt], "rows": rows, "columns": cols,
                                         "bytes": int(sum(x.nbytes for x in blocks)),
                                         "bpw_with_row_factor": 8 * (blocks[0].shape[1] + 4) / cols})
            if len(stacks) == 2:
                for tier, key in (("lo", "T3G128S8"), ("hi", "U9G128S8")):
                    row = np.full((n_expert, 1), -1.0, np.float32)
                    for i, e in enumerate(tiers[key]):
                        row[e, 0] = i
                    add(f"blk.{bid}.ffn_{which}_map_{tier}.weight", row)
            return None

        model.gguf_writer.add_tensor = add_tensor
    with torch.inference_mode():
        model.write()
    report["out"] = str(a.out.name)
    if a.report:
        a.report.write_text(json.dumps(report, indent=1))
    print(json.dumps({"out": a.out.name, "packed": a.packed, "stacks": len(report["stacks"])}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
