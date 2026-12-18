#!/usr/bin/env python3
"""GGML_OP_FP8_ROUND against the lab's rounding, exactly: for every pair the fork dumped (X_pre_fp8 and X, by
llama-readback --dump), the lab's FP8 cache writer / indexer quantiser (ref_forward.fp8_round, torch's e4m3 cast)
applied to the fork's own input must give the fork's output bit for bit.

    check_fp8.py FORK_DUMP_DIR
"""

import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import check_tiny  # noqa: E402
import ref_forward  # noqa: E402

PAIRS = (("Kcur_pre_fp8", "Kcur", 128, 0.0), ("Vcur_pre_fp8", "Vcur", 128, 0.0),
         ("indexer_q_pre_fp8", "indexer_q", 128, 1e-10), ("indexer_k_pre_fp8", "indexer_k", 128, 1e-10))


def main() -> int:
    root = pathlib.Path(sys.argv[1])
    n, bad, values = 0, 0, 0
    for pre in sorted(root.glob("*/*_pre_fp8-*.bin")):
        base, il = pre.stem.rsplit("-", 1)
        for pre_name, out_name, group, floor in PAIRS:
            if base != pre_name:
                continue
            out = pre.parent / f"{out_name}-{il}.bin"
            x = torch.from_numpy(check_tiny.load_fork(pre).copy())
            y = check_tiny.load_fork(out).reshape(-1)
            want = ref_forward.fp8_round(x, group, floor).numpy().reshape(-1)
            diff = int((want.view(np.uint32) != y.view(np.uint32)).sum())
            n += 1
            values += y.size
            bad += int(diff > 0)
            print(f"{pre.parent.name} {out_name}-{il}: {y.size} values, {diff} differ in their bits")
    print(f"{n} tensors, {values} values, {bad} tensors with a difference")
    return 0 if n > 0 and bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
