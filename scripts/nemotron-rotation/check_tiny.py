#!/usr/bin/env python3
"""The tiny rotated nemotron_h_moe model (rot_tiny.py tiny --controls) read back by llama-readback on the CPU and,
with --cuda, on a CUDA device: every file's logits at every position of ids.json, compared. The same check as
scripts/muse-glimmer/check_tiny.py on the branch glimmer-rotation-1, with the kinds read from the tiny model's
manifest.json.

  check_tiny.py BIN_DIR TINY_DIR OUT_DIR [--cuda]

BIN_DIR holds llama-readback. Each file is read back as `llama-readback --readback ids.json --dump`, which writes the
logits of every position (result_output); the CPU runs with no device (-dev none), the CUDA runs with every layer on
CUDA0. Every run keeps the attention in F32 (-ctk f32 -ctv f32 -fa off): an F16 cache, or the CPU's flash attention
(which reads the queries in F16), moves the logits of two files that differ by rounding alone by an nmse of ~2e-8 at
this geometry, above the CPU's bound, where with the attention in F32 the folded file stands at ~1e-12.
nmse(a, b) = sum (b - a)^2 / sum a^2, as test-llama-archs computes it.

Gates, per device (the bounds of test-llama-archs --hadamard, whose fixture these files repeat at the real blocks):
  folded      folded-f32 against plain-f32: <= 1e-8 on the CPU; on CUDA <= max(1e-6, 4 x the device's floor, the
              plain file on CUDA against the plain file on the CPU)
  packed      folded-packed against folded-f32: <= max(the bound above, 4 x the packed floor), the packed floor being
              latent-packed against latent-f32 on the same device (the same values unrotated: what the packed types'
              products alone change, their activations rounded to 8 bits)
  controls    on the CPU, every kind left out of the keys in turn moves the logits: controls/<kind>-f32.gguf from
              plain-f32 by more than 1000 x the folded nmse, controls/<kind>-packed.gguf from folded-f32 by more
              than 4 x the packed bound's larger term; on CUDA the controls are reported (a device's floor leaves
              too small a margin to gate on, as in test-llama-archs)
  read-back   the top-20 lists of folded-f32 and folded-packed beside plain-f32's: the share of positions whose first
              token agrees, and the largest difference of a log-probability of plain-f32's top 20 (reported)
Writes OUT_DIR/report.json and the read-backs; exits 1 if a gate fails, 2 if a read-back could not run.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

CPU_MAX = 1e-8
DEV_MAX = 1e-6


def read_dump(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    ne = np.frombuffer(raw[:32], dtype=np.int64)
    return np.frombuffer(raw[32:], dtype=np.float32).reshape(int(ne[1]), int(ne[0]))


class Runner:
    def __init__(self, bin_dir: Path, tiny: Path, out: Path):
        self.exe = bin_dir / "llama-readback"
        self.tiny = tiny
        self.out = out
        self.prompts = [p["id"] for p in json.loads((tiny / "ids.json").read_text())["prompts"]]
        # the folded kinds, each with its controls
        self.kinds = json.loads((tiny / "manifest.json").read_text())["kinds"]
        self.runs: dict[str, dict] = {}
        # the CPU's logits of folded-packed, for the device's to be measured against
        self.cpu_packed: dict[str, np.ndarray] | None = None

    def run(self, rel: str, dev: str) -> dict[str, np.ndarray]:
        tag = f"{rel.replace('/', '_').removesuffix('.gguf')}.{dev}"
        dump = self.out / "dumps" / tag
        args = [str(self.exe), "-m", str(self.tiny / rel), "--readback", str(self.tiny / "ids.json"),
                "-o", str(self.out / "readbacks" / f"{tag}.json"), "--top", "20", "--dump", str(dump),
                "--dump-names", "result_output", "-c", "512", "-t", "8", "-ctk", "f32", "-ctv", "f32", "-fa", "off"]
        args += ["-dev", "none"] if dev == "cpu" else ["-dev", "CUDA0", "-ngl", "99"]
        t0 = time.time()
        log = self.out / "logs" / f"{tag}.log"
        with open(log, "w") as f:
            rc = subprocess.run(args, stdout=f, stderr=subprocess.STDOUT, timeout=600).returncode
        self.runs[tag] = {"exit": rc, "seconds": round(time.time() - t0, 2)}
        if rc != 0:
            raise RuntimeError(f"llama-readback exit {rc} on {rel} ({dev}), see {log}")
        return {p: read_dump(dump / p / "result_output.bin") for p in self.prompts}

    def top(self, rel: str, dev: str) -> list[dict]:
        tag = f"{rel.replace('/', '_').removesuffix('.gguf')}.{dev}"
        return json.loads((self.out / "readbacks" / f"{tag}.json").read_text())["prompts"]


def nmse(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> float:
    num = sum(float(np.sum((b[p].astype(np.float64) - a[p]) ** 2)) for p in a)
    den = sum(float(np.sum(a[p].astype(np.float64) ** 2)) for p in a)
    return num / den


def top_agreement(ref: list[dict], other: list[dict]) -> dict:
    n = agree = 0
    worst = 0.0
    if [p["ids"] for p in ref] != [p["ids"] for p in other]:
        raise RuntimeError("two read-backs of different ids")
    for pr, po in zip(ref, other):
        for tr, to in zip(pr["top"][1:], po["top"][1:]):
            n += 1
            agree += int(tr[0][0] == to[0][0])
            lp = {i: v for i, v in to}
            for i, v in tr:
                if i in lp:
                    worst = max(worst, abs(lp[i] - v))
    return {"positions": n, "first_token_agrees": agree / n, "max_abs_dlogprob_in_both_top20": worst}


def check_device(r: Runner, dev: str, cpu_plain: dict | None) -> dict:
    res: dict = {"device": dev, "gates": {}, "reported": {}}
    plain = r.run("plain-f32.gguf", dev)
    folded = r.run("folded-f32.gguf", dev)
    packed = r.run("folded-packed.gguf", dev)
    lat_f = r.run("latent-f32.gguf", dev)
    lat_p = r.run("latent-packed.gguf", dev)
    floor_dev = 0.0 if dev == "cpu" else nmse(cpu_plain, plain)
    base_max = CPU_MAX if dev == "cpu" else max(DEV_MAX, 4 * floor_dev)
    d_fold = nmse(plain, folded)
    floor_pk = nmse(lat_f, lat_p)
    d_pack = nmse(folded, packed)
    pack_max = max(base_max, 4 * floor_pk)
    res["gates"]["folded"] = {"nmse": d_fold, "max": base_max, "ok": d_fold <= base_max}
    res["gates"]["packed"] = {"nmse": d_pack, "max": pack_max, "packed_floor": floor_pk, "ok": d_pack <= pack_max}
    if dev != "cpu":
        res["reported"]["device_floor_plain_vs_cpu"] = floor_dev
    ctrl_f, ctrl_p = {}, {}
    for kind in r.kinds:
        ctrl_f[kind] = nmse(plain, r.run(f"controls/{kind}-f32.gguf", dev))
        ctrl_p[kind] = nmse(folded, r.run(f"controls/{kind}-packed.gguf", dev))
    f_min = max(1e3 * d_fold, 1e-12) if dev == "cpu" else 4 * max(d_fold, floor_dev)
    p_min = 4 * max(d_pack, floor_pk)
    ctrl = {"f32": {"nmse": ctrl_f, "min": f_min, "below": [k for k, v in ctrl_f.items() if not v > f_min]},
            "packed": {"nmse": ctrl_p, "min": p_min, "below": [k for k, v in ctrl_p.items() if not v > p_min]}}
    if dev == "cpu":
        res["gates"]["controls_f32"] = {**ctrl["f32"], "ok": not ctrl["f32"]["below"]}
        res["gates"]["controls_packed"] = {**ctrl["packed"], "ok": not ctrl["packed"]["below"]}
    else:
        res["reported"]["controls"] = ctrl
    ref = r.top("plain-f32.gguf", dev)
    res["reported"]["readback_top20"] = {
        "folded-f32": top_agreement(ref, r.top("folded-f32.gguf", dev)),
        "folded-packed": top_agreement(ref, r.top("folded-packed.gguf", dev)),
    }
    if dev != "cpu":
        res["reported"]["folded_packed_vs_cpu"] = nmse(r.cpu_packed, packed)
    else:
        r.cpu_packed = packed
    res["plain"] = plain
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("bin_dir", type=Path)
    ap.add_argument("tiny", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--cuda", action="store_true")
    a = ap.parse_args()
    for d in ("dumps", "readbacks", "logs"):
        (a.out / d).mkdir(parents=True, exist_ok=True)
    r = Runner(a.bin_dir, a.tiny, a.out)
    report: dict = {"tiny_manifest": json.loads((a.tiny / "manifest.json").read_text())["files"], "devices": []}
    rc = 0
    try:
        cpu = check_device(r, "cpu", None)
        devices = [cpu]
        if a.cuda:
            devices.append(check_device(r, "cuda", cpu["plain"]))
        for d in devices:
            d.pop("plain")
            report["devices"].append(d)
            if not all(g["ok"] for g in d["gates"].values()):
                rc = 1
    except (RuntimeError, subprocess.TimeoutExpired) as e:
        report["error"] = str(e)
        rc = 2
    report["runs"] = r.runs
    report["ok"] = rc == 0
    (a.out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    summary = {d["device"]: {k: g["ok"] for k, g in d["gates"].items()} for d in report["devices"]}
    sys.stdout.write(json.dumps({"ok": rc == 0, "gates": summary, "error": report.get("error")}) + "\n")
    return rc


if __name__ == "__main__":
    sys.exit(main())
