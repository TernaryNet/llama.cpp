#!/usr/bin/env python3
"""The fork's reading of the tiny GLM-5.4 model against the reference's (ref_forward.py), position by position.

    check_tiny.py REF_DIR (--dump FORK_DUMP_DIR | --readback FORK_READBACK) [--kl-tol 1e-6] [--min-same-top 1]
                  [--expect-fail]

--dump: the fork's whole logits (llama-readback --dump with result_output, the sequence in one ubatch) against the
reference's whole logits: the divergence KL(reference || fork) over the full vocabulary at every position, the
share of positions with the same likeliest token, the largest difference of a log-probability.

--readback: a read-back of the fork (its `top` likeliest tokens a position, any ubatch) against the reference's
whole logits: the divergence over the tokens the fork names and the rest of the vocabulary as one outcome (a lower
bound of the full divergence, close to it when the named tokens hold most of the mass), the same top token, and the
largest difference of a named token's log-probability.

Prints one JSON line and ends with 0 when the mean divergence is under --kl-tol and the share of positions with
the same likeliest token is at least --min-same-top (default every position; with --expect-fail: when it is not, the
negative control).
"""

import argparse
import json
import math
import pathlib
import sys

import numpy as np


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    m = x.max(-1, keepdims=True)
    return x - (m + np.log(np.exp(x - m).sum(-1, keepdims=True)))


def load_fork(path: pathlib.Path) -> np.ndarray:
    raw = path.read_bytes()
    ne = np.frombuffer(raw[:32], dtype=np.int64)
    data = np.frombuffer(raw[32:], dtype=np.float32)
    return data.reshape(int(ne[3]), int(ne[2]), int(ne[1]), int(ne[0]))[0, 0]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("ref", type=pathlib.Path)
    ap.add_argument("--dump", type=pathlib.Path)
    ap.add_argument("--readback", type=pathlib.Path)
    ap.add_argument("--kl-tol", type=float, default=1e-6)
    ap.add_argument("--min-same-top", type=float, default=1.0)
    ap.add_argument("--expect-fail", action="store_true")
    a = ap.parse_args()
    if (a.dump is None) == (a.readback is None):
        ap.error("one of --dump and --readback")

    ref_prompts = json.loads((a.ref / "readback.json").read_text())["prompts"]
    kls, same, worst_lp, n_pos = [], 0, 0.0, 0
    per_prompt = {}
    if a.dump is not None:
        for p in ref_prompts:
            ref_all = np.load(a.ref / p["id"] / "logits.npy", mmap_mode="r")
            got_all = load_fork(a.dump / p["id"] / "result_output.bin")
            if got_all.shape != ref_all.shape:
                raise SystemExit(f"{p['id']}: shape {got_all.shape} != {ref_all.shape}")
            # a position at a time (the vocabulary is wide); positions 0..T-2 predict ids 1..T-1, as a read-back
            # names them, the last position as well
            kl_p, same_p = [], 0
            for i in range(ref_all.shape[0]):
                ref = log_softmax(ref_all[i])
                got = log_softmax(got_all[i])
                kl_p.append(float((np.exp(ref) * (ref - got)).sum()))
                same_p += int(ref.argmax() == got.argmax())
                worst_lp = max(worst_lp, float(np.abs(ref - got).max()))
            kls += kl_p
            same += same_p
            n_pos += len(kl_p)
            per_prompt[p["id"]] = {"positions": len(kl_p), "kl_max": max(kl_p), "same_top": same_p}
    else:
        fork = {p["id"]: p for p in json.loads(a.readback.read_text())["prompts"]}
        for p in ref_prompts:
            q = fork[p["id"]]
            if q["ids"] != p["ids"]:
                raise SystemExit(f"{p['id']}: not the same ids")
            ref_all = np.load(a.ref / p["id"] / "logits.npy", mmap_mode="r")
            kl_p, same_p = [], 0
            for i in range(1, len(p["ids"])):
                ref = log_softmax(ref_all[i - 1])
                named = q["top"][i]
                toks = [t for t, _ in named]
                lf = np.array([v for _, v in named])
                lr = ref[toks]
                rest_f = max(1.0 - math.fsum(np.exp(lf)), 0.0)
                rest_r = max(1.0 - math.fsum(np.exp(lr)), 0.0)
                d = float((np.exp(lr) * (lr - lf)).sum())
                if rest_r > 0.0:
                    d += rest_r * (math.log(rest_r) - math.log(max(rest_f, 1e-300)))
                kl_p.append(max(d, 0.0))
                same_p += int(toks[0] == int(ref.argmax()))
                worst_lp = max(worst_lp, float(np.abs(lr - lf).max()))
            kls += kl_p
            same += same_p
            n_pos += len(kl_p)
            per_prompt[p["id"]] = {"positions": len(kl_p), "kl_max": max(kl_p), "same_top": same_p}
    kl_mean = sum(kls) / len(kls)
    ok = kl_mean < a.kl_tol and same >= a.min_same_top * n_pos
    print(json.dumps({  # noqa: NP100
        "mode": "dump" if a.dump is not None else "readback",
        "positions": n_pos,
        "kl_mean": kl_mean,
        "kl_max": max(kls),
        "same_top": same / n_pos,
        "max_abs_logprob_diff": worst_lp,
        "prompts": per_prompt,
        "pass": ok,
    }))
    if a.expect_fail:
        return 0 if not ok else 1
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
