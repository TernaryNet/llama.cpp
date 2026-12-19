#!/usr/bin/env python3
"""Two block dumps of llama-block-dump, tensor by tensor (the form of the nemochonk port's check_tiny.py).

    compare_blocks.py REF_DIR GOT_DIR [--tol 3e-4] [--json OUT] [--expect-fail]

For every tensor both dumps hold (and logits.bin), the largest absolute difference over the largest absolute value of
the reference (the rows of the selected experts put in the order of the experts' ids, from both sides' ffn_moe_topk) (the error relative to the tensor's scale), and how many elements are over the tolerance relative to that
scale. Prints a line a tensor and a summary line of JSON; ends with 0 when every tensor is within the tolerance and at
least one was compared (with --expect-fail: when at least one is not, the form of a negative control).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import re

import numpy as np

# the tensors with one row a selected expert, [n, n_used, n_tokens]: ffn_moe_up-12 and the like (not their views)
SLOTTED = re.compile(r"^ffn_moe_(?:up|relu_sqr|down|weighted|gate)-(\d+)$")


def load(path: pathlib.Path) -> np.ndarray:
    raw = path.read_bytes()
    ne = np.frombuffer(raw[:32], dtype=np.int64)
    return np.frombuffer(raw[32:], dtype=np.float32).reshape(int(ne[3]), int(ne[2]), int(ne[1]), int(ne[0]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("ref", type=pathlib.Path)
    ap.add_argument("got", type=pathlib.Path)
    ap.add_argument("--tol", type=float, default=3e-4)
    ap.add_argument("--json", type=pathlib.Path)
    ap.add_argument("--expect-fail", action="store_true")
    a = ap.parse_args()

    rows = []
    for rfile in sorted(a.ref.glob("*.bin")):
        gfile = a.got / rfile.name
        if not gfile.is_file():
            print(f"{rfile.stem:34s} not in {a.got.name}")
            continue
        ref = load(rfile).astype(np.float64)
        got = load(gfile).astype(np.float64)
        if rfile.stem.startswith("ffn_moe_topk"):
            continue
        m = SLOTTED.match(rfile.stem)
        if m and ref.ndim == 4 and ref.shape[0] == 1:
            # one row a selected expert: put both in the order of the experts' ids, so that two near-equal
            # probabilities ranked differently on the two sides compare the same expert's rows
            ids = [a.ref / f"ffn_moe_topk-{m.group(1)}.bin", a.got / f"ffn_moe_topk-{m.group(1)}.bin"]
            if all(p.is_file() for p in ids):
                ti, tg = (load(p)[0, 0].astype(np.int64) for p in ids)
                if ti.shape == ref.shape[1:3]:
                    if not np.array_equal(np.sort(ti, axis=1), np.sort(tg, axis=1)):
                        rows.append({"name": rfile.stem, "fail": "different experts selected"})
                        print(f"{rfile.stem:34s} different experts selected  FAIL")
                        continue
                    oi, og = np.argsort(ti, axis=1), np.argsort(tg, axis=1)
                    ref = np.take_along_axis(ref[0], oi[:, :, None], axis=1)[None]
                    got = np.take_along_axis(got[0], og[:, :, None], axis=1)[None]
        if ref.shape != got.shape:
            rows.append({"name": rfile.stem, "fail": f"shape {got.shape} != {ref.shape}"})
            print(f"{rfile.stem:34s} shape {got.shape} != {ref.shape}  FAIL")
            continue
        finite = bool(np.isfinite(got).all())
        scale = max(float(np.abs(ref).max()), 1e-30)
        diff = np.abs(got - ref)
        rel = float(diff.max() / scale) if finite else float("inf")
        over = int((diff > a.tol * scale).sum())
        ok = finite and rel <= a.tol
        rows.append({"name": rfile.stem, "shape": list(ref.shape), "rel": rel, "over": over, "ok": ok})
        print(f"{rfile.stem:34s} {str(ref.shape):22s} max|d|/max|ref| {rel:.2e}  over tol {over:6d}  {'ok' if ok else 'FAIL'}")
    n_bad = sum(not r.get("ok", False) for r in rows)
    worst = max((r.get("rel", float("inf")) for r in rows), default=None)
    worst_name = max(rows, key=lambda r: r.get("rel", float("inf")))["name"] if rows else None
    summary = {"ref": a.ref.name, "got": a.got.name, "tol": a.tol, "compared": len(rows), "over_tol": n_bad,
               "worst": worst, "worst_tensor": worst_name}
    print(json.dumps(summary))
    if a.json:
        a.json.write_text(json.dumps(summary | {"tensors": rows}, indent=1))
    if a.expect_fail:
        return 0 if n_bad > 0 else 1
    return 0 if n_bad == 0 and rows else 1


if __name__ == "__main__":
    sys.exit(main())
