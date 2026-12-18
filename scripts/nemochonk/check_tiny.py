#!/usr/bin/env python3
"""Every block's intermediates of the fork (llama-readback --dump) against the PyTorch forward (ref_forward.py), on
a tiny random model in F32.

    check_tiny.py FORK_DUMP_DIR REF_DIR [--tol 1e-5] [--tol-for PREFIX=TOL ...] [--expect-fail]

For each prompt and each name both sides wrote, the largest absolute difference over the largest absolute value
of the reference (the error relative to the tensor's scale), and the count of elements whose difference is over
the tolerance relative to that scale. Positions of the indexer's score where the reference is -inf are compared as
masked on both sides. Prints a line a tensor and a summary; ends with 0 when every tensor is within the tolerance
(with --expect-fail: when at least one is not, the negative control).
"""

import argparse
import pathlib
import sys

import numpy as np


def load_fork(path: pathlib.Path) -> np.ndarray:
    raw = path.read_bytes()
    ne = np.frombuffer(raw[:32], dtype=np.int64)
    data = np.frombuffer(raw[32:], dtype=np.float32)
    # ggml ne[0] is the fastest: numpy shape (ne3, ne2, ne1, ne0)
    return data.reshape(int(ne[3]), int(ne[2]), int(ne[1]), int(ne[0]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("fork", type=pathlib.Path)
    ap.add_argument("ref", type=pathlib.Path)
    ap.add_argument("--tol", type=float, default=1e-5)
    ap.add_argument("--expect-fail", action="store_true")
    ap.add_argument(
        "--tol-for",
        action="append",
        default=[],
        metavar="PREFIX=TOL",
        help="the tolerance for the tensors whose name starts with PREFIX (a kernel of known lower precision)",
    )
    a = ap.parse_args()

    tol_for = [(k, float(v)) for k, v in (x.split("=", 1) for x in a.tol_for)]
    worst = 0.0
    n_cmp = 0
    n_bad = 0
    for pdir in sorted(p for p in a.ref.iterdir() if p.is_dir()):
        for rfile in sorted(pdir.glob("*.npy")):
            name = rfile.stem
            ffile = a.fork / pdir.name / f"{name}.bin"
            if not ffile.is_file():
                print(f"{pdir.name:4s} {name:22s} not in the fork's dump")
                continue
            ref = np.load(rfile).astype(np.float64)
            got = load_fork(ffile).astype(np.float64)
            if name.startswith("indexer_score") and got.size != ref.size:
                # the fork scores every cell of its cache: the first T are the sequence's
                got = got.reshape(-1, got.shape[-1])[:, : ref.shape[-1]]
            if got.size != ref.size:
                print(f"{pdir.name:4s} {name:22s} size {got.size} != {ref.size}")
                n_bad += 1
                continue
            got = got.reshape(ref.shape)
            masked = ~np.isfinite(ref)
            if masked.any():
                if not np.array_equal(masked, ~np.isfinite(got)):
                    print(f"{pdir.name:4s} {name:22s} masked cells differ")
                    n_bad += 1
                    continue
                ref = np.where(masked, 0.0, ref)
                got = np.where(masked, 0.0, got)
            scale = max(np.abs(ref).max(), 1e-30)
            diff = np.abs(got - ref)
            rel = diff.max() / scale
            tol = next((t for k, t in tol_for if name.startswith(k)), a.tol)
            over = int((diff > tol * scale).sum())
            worst = max(worst, rel)
            n_cmp += 1
            bad = rel > tol
            n_bad += int(bad)
            print(f"{pdir.name:4s} {name:22s} {str(ref.shape):18s} max|d|/max|ref| {rel:.2e}  over tol {over:5d}  {'FAIL' if bad else 'ok'}")
    print(f"{n_cmp} tensors compared, {n_bad} over {a.tol:g} relative to their scale, worst {worst:.2e}")
    if a.expect_fail:
        return 0 if n_bad > 0 else 1
    return 0 if n_bad == 0 and n_cmp > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
