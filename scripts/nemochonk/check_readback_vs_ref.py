#!/usr/bin/env python3
"""A read-back of the fork (llama-readback) against the PyTorch forward's logits (ref_forward.py's result_output) on
the same ids: for every position and every token the fork names, the log-probability by the fork and by PyTorch.
Prints the largest difference and ends with 0 when it is under --tol (default 1e-4).

    check_readback_vs_ref.py READBACK REF_DIR [--tol 1e-4]
"""

import argparse
import json
import pathlib
import sys

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("readback", type=pathlib.Path)
    ap.add_argument("ref", type=pathlib.Path)
    ap.add_argument("--tol", type=float, default=1e-4)
    a = ap.parse_args()
    worst = 0.0
    n = 0
    for p in json.loads(a.readback.read_text())["prompts"]:
        logits = np.load(a.ref / p["id"] / "result_output.npy").astype(np.float64)
        lse = logits.max(-1, keepdims=True) + np.log(np.exp(logits - logits.max(-1, keepdims=True)).sum(-1, keepdims=True))
        lp = logits - lse
        for i in range(1, len(p["ids"])):
            for tok, val in p["top"][i]:
                worst = max(worst, abs(val - lp[i - 1, tok]))
                n += 1
    print(json.dumps({"values": n, "max_abs_logprob_diff": worst, "tol": a.tol}))
    return 0 if worst < a.tol else 1


if __name__ == "__main__":
    sys.exit(main())
