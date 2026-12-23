#!/usr/bin/env bash
# Two kernel checks on a box with one CUDA card, in one pass of about an hour. Each step is logged, timed and
# limited, and records its exit, seconds and limit in summary.json as it ends; a step that fails is recorded and the
# independent steps after it still run. The script ends 0 once it has written its summary.
#
#   cuda_check.sh FORK_DIR OUT_DIR WORK_DIR
#
#   FORK_DIR  this repository, checked out at the commit under test
#   OUT_DIR   what is kept: summary.json, logs/<step>.log, the checks' results (JSON) and their logs
#   WORK_DIR  the inputs (below), each under its name; the build, the Python environment and the tiny models are
#             made here too
#
# 1. The vision encoders (mmproj) on the card: llama-mtmd-embd reads each image through each tiny mmproj on the CPU
#    and on the card (-fa auto: flash attention where the backend has a kernel for it; and -fa off), with
#    GGML_SCHED_DEBUG=2, which logs the backend the scheduler gave every node of the encoder's graph.
#    - placement: every node of the encode's graph on the card (results: the nodes off the card, by op and name, and
#      the count of each op on each backend; mtmd's own list of the ops the card does not support is kept, unjudged)
#    - embeddings: the card's against the CPU's, the same mode, per image the smallest cosine and the largest
#      relative error over the image's tokens; the rule: the token counts equal, no token with an inf or a NaN, and
#      the smallest cosine >= 0.999
#    - test-backend-ops IM2COL / IM2COL_3D on the card, among them the kernel given as a zero-stride view (the Pixtral
#      patch merger's unfold)
# 2. NemoChonk's draft layer on the card (scripts/nemochonk): run_tiny_mtp.sh for nano and flash, every block of the
#    text path and of the draft layer against the PyTorch forwards, the products in F32; and check_mtp_greedy.py,
#    greedy decoding with draft-mtp against without, on llama-server.
#
# Inputs, in WORK_DIR:
#   glimmer_tiny.gguf        a tiny Muse Glimmer mmproj (BF16): two vision blocks, windowed and global, heads of 16
#   glimmer_tiny_d96.gguf    the same with heads of 96 (the real model's: 1536 / 16)
#   pixtral_tiny.gguf        a tiny Pixtral mmproj of NemoChonk's vision block (BF16), heads of 16
#   pixtral_tiny_d128.gguf   the same with heads of 128 (the real model's: 2048 / 16)
#   enc-<w>x<h>.png          the images (any number, at least one)
#   tekken.json              NemoChonk's tokenizer
# The CUDA flash-attention kernels have no head of 16: with -fa auto the two tiny models of heads of 16 run without
# flash attention on the card, the two others with it.
#
# Results, in OUT_DIR: results.json (both checks' verdicts), vision.json and vision_<mmproj>.json,
# backend_ops_im2col.json, mtp.json, mtp_tiny_<variant>.json, mtp_greedy_<variant>.json and _result.json, inputs.json.
#
# Environment:
#   DEADLINE_S       seconds from the start after which no step starts and a running one is cut (default 4500)
#   JOBS             build parallelism (default nproc)
#   CUDA_ARCH        CMAKE_CUDA_ARCHITECTURES (default: the first card's compute capability, else 120)
#   NVCC             the CUDA compiler (default /usr/local/cuda/bin/nvcc, else the one on PATH)
#   KCHECK_CPU_ONLY=1  a try on a machine without a card: the build is for the CPU, the encoders' card runs are made
#                    on the CPU (their comparison passes trivially and the placement is not judged), test-backend-ops
#                    is skipped; the draft-layer steps run as they are, on the CPU
#   KCHECK_PYTHON    a Python that has the packages of scripts/nemochonk/requirements.txt, used in place of the
#                    environment the step `python` makes
set -uo pipefail
fork=$(cd "${1:?fork dir}" && pwd); out=${2:?out dir}; work=${3:?work dir}
mkdir -p "$out/logs" "$work"
out=$(cd "$out" && pwd); work=$(cd "$work" && pwd)
jobs=${JOBS:-$(nproc)}
threads=$(( jobs < 16 ? jobs : 16 ))
cpu_only=${KCHECK_CPU_ONLY:-0}
start=$(date +%s)
deadline=$(( start + ${DEADLINE_S:-4500} ))
summary="$out/summary.json"
echo '{}' > "$summary"
here="$fork/scripts/nemochonk"
kpy="$work/kcheck.py"
models="glimmer_tiny glimmer_tiny_d96 pixtral_tiny pixtral_tiny_d128"
variants="nano flash"

note() { # key value(json)
    python3 - "$summary" "$1" "$2" <<'EOF'
import json, sys
p, k, v = sys.argv[1:4]
d = json.load(open(p))
try:
    d[k] = json.loads(v)
except ValueError:
    d[k] = v
json.dump(d, open(p, "w"), indent=1)
EOF
}

# step NAME LIMIT_S command...: the command's output to logs/NAME.log, cut at LIMIT_S or at the deadline
step() {
    local name=$1 limit=$2; shift 2
    local now; now=$(date +%s)
    local left=$(( deadline - now ))
    if [ "$left" -le 30 ]; then
        note "step.$name" '{"exit": "skipped: the deadline"}'
        echo "=== $name: skipped, the deadline" >&2
        return 99
    fi
    [ "$limit" -gt "$left" ] && limit=$left
    echo "=== $name (limit ${limit} s): $*" >&2
    # in a bash of its own, so that the functions of this script (exported) run under the limit as programs do
    timeout --kill-after=30 "$limit" bash -c '"$@"' "$name" "$@" > "$out/logs/$name.log" 2>&1
    local rc=$?
    local t1; t1=$(date +%s)
    note "step.$name" "{\"exit\": $rc, \"seconds\": $((t1 - now)), \"limit\": $limit}"
    echo "=== $name: exit $rc in $((t1 - now)) s" >&2
    return $rc
}

# skip NAME WHY: a step that is not run, recorded as such
skip() {
    note "step.$1" "{\"exit\": \"skipped: $2\"}"
    echo "=== $1: skipped, $2" >&2
}

# --- the results' reader and judge: standard library only -----------------------------------------------------------
cat > "$kpy" <<'EOF'
"""The kernel checks' readings, written as JSON under OUT_DIR. Standard library only.

    kcheck.py inputs WORK OUT NAME...
    kcheck.py vision MODEL WORK OUT CPU_ONLY       (after the runs of vision_run)
    kcheck.py vision_all OUT CPU_ONLY MODEL...
    kcheck.py backend_ops LOG OUT
    kcheck.py mtp_tiny VARIANT LOG CHECK_TXT OUT
    kcheck.py mtp_greedy VARIANT LOG OUT
    kcheck.py mtp_all OUT VARIANT...
    kcheck.py results OUT
"""

import array
import hashlib
import json
import math
import pathlib
import re
import sys

COSINE_AT_LEAST = 0.999
# the pairs compared: the card's run against the CPU's, the same flash-attention mode
PAIRS = (("cuda_auto", "cpu_auto"), ("cuda_off", "cpu_off"))
RUNS = ("cpu_auto", "cpu_off", "cuda_auto", "cuda_off")
NODE = re.compile(r"^node #\s*(\d+) \((.{10})\): (.{20}) \((.{5})\) \[(.{5}) (.{8})\]")
UNSUPPORTED = re.compile(r"^warmup:\s+([A-Z0-9_]+): type = (\S+), ne = \[([^\]]*)\]")
FLASH = re.compile(r"warmup: flash attention is (enabled|disabled)")
FA_TRIED = re.compile(r"WARNING: flash attention not supported by \S+")
FA_FALLBACK = re.compile(r"flash attention is not supported by the current backend")
SPLITS = re.compile(r"reserve_compute_meta: graph splits = (\d+), nodes = (\d+)")
BACKEND = re.compile(r"mtmd_backends: using (\S+) backend")


def dump(path: pathlib.Path, value) -> None:
    path.write_text(json.dumps(value, indent=1) + "\n")


def load(path: pathlib.Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def inputs(work: pathlib.Path, out: pathlib.Path, names: list) -> int:
    found, missing = {}, []
    for name in names:
        path = work / name
        if not path.is_file():
            missing.append(name)
            continue
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(1 << 22):
                digest.update(chunk)
        found[name] = {"sha256": digest.hexdigest(), "bytes": path.stat().st_size}
    images = sorted(p.name for p in work.glob("enc-*.png"))
    dump(out / "inputs.json", {"inputs": found, "missing": missing, "images": images})
    for name in missing:
        print(f"missing input: {name}")
    if not images:
        print("no image (enc-*.png)")
    return 1 if missing or not images else 0


def placement(log: pathlib.Path) -> dict:
    """What the scheduler's debug log (GGML_SCHED_DEBUG=2) and mtmd's own lines say of one run.

    The scheduler prints its assignment of every node (views aside) each time it splits a graph: at mtmd's warmup
    (one reservation, or two where -fa auto tried flash attention and the card's backend had no kernel for it) and
    at the encode. The placement judged is the encode's: the graphs split after mtmd's line "warmup: flash attention
    is ...". mtmd's own list of the ops the card's backend does not support is kept beside it, unjudged: under -fa
    auto it is read from the first reservation, the one with flash attention, even when that was then turned off.
    """
    by_backend, off, off_warmup, unsupported = {}, {}, {}, []
    seen = {
        "backend": None, "flash_attn": None, "fa_tried_unsupported": False, "fa_fallback_to_cpu": False,
        "graph_splits": None, "graph_nodes": None, "graphs_warmup": 0, "graphs_encode": 0, "splits_encode": 0,
    }  # fmt: skip
    try:
        lines = log.read_text(errors="replace").splitlines()
    except OSError:
        lines = []
    encode = False
    for line in lines:
        m = NODE.match(line)
        if m:
            op, name, backend = m.group(2).strip(), m.group(3).strip(), m.group(5).strip()
            node = {"op": op, "name": name, "backend": backend}
            if not encode:
                if not backend.startswith("CUDA"):
                    off_warmup.setdefault(f"{op} {name} [{backend}]", node)
                continue
            by_backend.setdefault(backend, {}).setdefault(op, 0)
            by_backend[backend][op] += 1
            if not backend.startswith("CUDA"):
                off.setdefault(f"{op} {name} [{backend}]", node)
            continue
        if line.startswith("## SPLIT #"):
            if line.startswith("## SPLIT #0:"):
                seen["graphs_encode" if encode else "graphs_warmup"] += 1
            if encode:
                seen["splits_encode"] += 1
            continue
        m = UNSUPPORTED.match(line)
        if m:
            unsupported.append({"op": m.group(1), "type": m.group(2), "ne": m.group(3)})
            continue
        if m := FLASH.search(line):
            seen["flash_attn"] = m.group(1)
            encode = True
        if FA_TRIED.search(line):
            seen["fa_tried_unsupported"] = True
        if FA_FALLBACK.search(line):
            seen["fa_fallback_to_cpu"] = True
        if m := SPLITS.search(line):
            seen["graph_splits"], seen["graph_nodes"] = int(m.group(1)), int(m.group(2))
        if m := BACKEND.search(line):
            seen["backend"] = m.group(1)
    return {
        **seen,
        "nodes_by_backend": {b: sum(ops.values()) for b, ops in sorted(by_backend.items())},
        "ops_by_backend": {b: dict(sorted(ops.items())) for b, ops in sorted(by_backend.items())},
        "off_card": list(off.values()),
        "off_card_warmup": list(off_warmup.values()),
        "mtmd_unsupported_list": unsupported,
    }


def floats(path: pathlib.Path) -> array.array:
    a = array.array("f")
    a.frombytes(path.read_bytes())
    if sys.byteorder != "little":
        a.byteswap()
    return a


def compare(run_a: pathlib.Path, run_b: pathlib.Path) -> dict:
    """Per token: cosine and relative error (|a - b| / |b|) of run a's embedding against run b's."""
    meta_a, meta_b = load(run_a / "embd.json"), load(run_b / "embd.json")
    if meta_a is None or meta_b is None:
        return {"error": "a run wrote no embd.json"}
    got = {"tokens": meta_a["n_tokens"], "tokens_ref": meta_b["n_tokens"], "n_embd": meta_a["n_embd"]}
    got["pixels_identical"] = (run_a / "pixels.f32").read_bytes() == (run_b / "pixels.f32").read_bytes()
    if (meta_a["n_tokens"], meta_a["n_embd"]) != (meta_b["n_tokens"], meta_b["n_embd"]):
        return got
    a, b, n = floats(run_a / "embd.f32"), floats(run_b / "embd.f32"), meta_a["n_embd"]
    cosines, rels, bad = [], [], 0
    for t in range(meta_a["n_tokens"]):
        x, y = a[t * n : (t + 1) * n], b[t * n : (t + 1) * n]
        if not (all(map(math.isfinite, x)) and all(map(math.isfinite, y))):
            # a token with an inf or a NaN is as far as a token can be
            bad += 1
            cosines.append(-1.0)
            rels.append(math.inf)
            continue
        dot = math.fsum(p * q for p, q in zip(x, y))
        nx, ny = math.sqrt(math.fsum(p * p for p in x)), math.sqrt(math.fsum(q * q for q in y))
        diff = math.sqrt(math.fsum((p - q) * (p - q) for p, q in zip(x, y)))
        cosines.append(dot / max(nx * ny, 1e-300))
        rels.append(diff / max(ny, 1e-300))
    got.update(
        non_finite_tokens=bad,
        min_cosine=min(cosines) if cosines else None,
        mean_cosine=math.fsum(cosines) / len(cosines) if cosines else None,
        max_relative_error=max(rels) if rels else None,
    )
    return got


def passes(c: dict) -> bool:
    return (
        "error" not in c
        and c["tokens"] == c["tokens_ref"]
        and c.get("non_finite_tokens") == 0
        and c.get("min_cosine") is not None
        and c["min_cosine"] >= COSINE_AT_LEAST
    )


def vision(model: str, work: pathlib.Path, out: pathlib.Path, cpu_only: bool) -> int:
    runs_dir = work / "vision" / model
    logs = out / "logs" / f"vision_{model}"
    images = sorted(p.name[: -len(".png")] for p in work.glob("enc-*.png"))
    result = {
        "mmproj": f"{model}.gguf",
        "rule": f"per image, the card's run against the CPU's in the same flash-attention mode: equal token counts, "
        f"no token with an inf or a NaN, smallest cosine >= {COSINE_AT_LEAST}; every node of the encode's "
        f"graph on the card (the scheduler's assignment)",
        "cpu_only": cpu_only,
        "images": {},
    }
    if not (work / f"{model}.gguf").is_file():
        result.update({"error": f"missing input {model}.gguf", "pass": False})
        dump(out / f"vision_{model}.json", result)
        return 2
    if not images:
        result.update({"error": "no image", "pass": False})
        dump(out / f"vision_{model}.json", result)
        return 2
    embeddings_ok, placement_ok, off_all, unsupported_all, fa = True, True, {}, {}, {}
    for image in images:
        row = {"runs": {}, "pairs": {}}
        for run in RUNS:
            d = runs_dir / image / run
            status = (d / "status").read_text().strip() if (d / "status").is_file() else "not run"
            got = {"exit": status}
            p = placement(logs / f"{image}.{run}.log")
            got["placement"] = p
            if run.startswith("cuda"):
                fa.setdefault(run, set()).add(p["flash_attn"])
                # judged: the encode's graph, every node on the card
                if not cpu_only:
                    if status != "0" or not p["nodes_by_backend"] or p["off_card"]:
                        placement_ok = False
                    for o in p["off_card"]:
                        off_all.setdefault(f"{o['op']} {o['name']} [{o['backend']}]", o)
                    for u in p["mtmd_unsupported_list"]:
                        unsupported_all.setdefault(u["op"], u)
            row["runs"][run] = got
        for card, cpu in PAIRS:
            key = f"{card}_vs_{cpu}"
            if row["runs"][card]["exit"] != "0" or row["runs"][cpu]["exit"] != "0":
                c = {"error": "a run failed"}
            else:
                c = compare(runs_dir / image / card, runs_dir / image / cpu)
            c["pass"] = passes(c)
            embeddings_ok &= c["pass"]
            row["pairs"][key] = c
        result["images"][image] = row
    cosines = [c["min_cosine"] for r in result["images"].values() for c in r["pairs"].values() if c.get("min_cosine") is not None]
    rels = [c["max_relative_error"] for r in result["images"].values() for c in r["pairs"].values() if c.get("max_relative_error") is not None]
    result.update(
        min_cosine=min(cosines) if cosines else None,
        max_relative_error=max(rels) if rels else None,
        embeddings_pass=embeddings_ok,
        # on a machine without a card there is no placement to judge
        placement_pass=None if cpu_only else placement_ok,
        off_card=list(off_all.values()),
        mtmd_unsupported_list=list(unsupported_all.values()),
        flash_attn_on_card={run: sorted(str(v) for v in values) for run, values in fa.items()},
    )
    result["pass"] = embeddings_ok and (cpu_only or placement_ok)
    dump(out / f"vision_{model}.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "images"}, indent=1))
    return 0 if result["pass"] else 1


def vision_all(out: pathlib.Path, cpu_only: bool, models: list) -> int:
    per = {}
    for model in models:
        r = load(out / f"vision_{model}.json") or {"error": "no result"}
        per[model] = {
            k: r.get(k)
            for k in (
                "pass", "embeddings_pass", "placement_pass", "min_cosine", "max_relative_error", "off_card",
                "mtmd_unsupported_list", "flash_attn_on_card", "error",
            )
        }  # fmt: skip
        per[model]["pass"] = r.get("pass") is True
    im2col_off = [o for m in models if m.startswith("pixtral") for o in (per[m]["off_card"] or []) if o["op"] == "IM2COL"]
    result = {
        "cosine_at_least": COSINE_AT_LEAST,
        "cpu_only": cpu_only,
        "models": per,
        "pixtral_im2col_off_card": None if cpu_only else im2col_off,
        "pass": all(p["pass"] for p in per.values()),
    }
    dump(out / "vision.json", result)
    print(json.dumps(result, indent=1))
    return 0 if result["pass"] else 1


def backend_ops(log: pathlib.Path, out: pathlib.Path) -> int:
    cases, counts = [], {}
    case = re.compile(r"^\s+(IM2COL(?:_3D)?)\((.*)\): (.*)$")
    text = log.read_text(errors="replace") if log.is_file() else ""
    for line in text.splitlines():
        m = case.match(re.sub(r"\x1b\[[0-9;]*m", "", line).rstrip())
        if m:
            said = m.group(3)
            status = (
                "not supported" if said.startswith("not supported")
                else "skipped" if said.startswith("skipping")
                else "OK" if said.endswith("OK")
                else "FAIL"
            )  # fmt: skip
            counts[status] = counts.get(status, 0) + 1
            cases.append({"op": m.group(1), "vars": m.group(2), "status": status, "said": said})
    view = [c for c in cases if "kernel=zero_stride_view" in c["vars"]]
    result = {
        "counts": counts,
        "kernel_view_cases": view,
        "failed": [c for c in cases if c["status"] == "FAIL"],
        "pass": bool(view) and all(c["status"] == "OK" for c in view) and "FAIL" not in counts,
    }
    dump(out / "backend_ops_im2col.json", result)
    print(json.dumps(result, indent=1))
    return 0 if result["pass"] else 1


def mtp_tiny(variant: str, log: pathlib.Path, check: pathlib.Path, out: pathlib.Path) -> int:
    text = log.read_text(errors="replace") if log.is_file() else ""
    lines = check.read_text(errors="replace").splitlines() if check.is_file() else []
    over = [l.strip() for l in lines if l.rstrip().endswith("FAIL") or "differ" in l or " size " in l]
    last = re.search(r"(\d+) tensors compared, (\d+) over (\S+) relative to their scale, worst (\S+)", lines[-1]) if lines else None
    negatives = [l.strip() for l in text.splitlines() if l.startswith("negative control")]
    result = {
        "variant": variant,
        "tensors_compared": int(last.group(1)) if last else None,
        "tensors_over": int(last.group(2)) if last else None,
        "tolerance": float(last.group(3)) if last else None,
        "worst": float(last.group(4)) if last else None,
        "over": over,
        "negative_controls": negatives,
        "negative_controls_pass": bool(negatives) and all("fails as it must" in l for l in negatives),
    }
    result["pass"] = bool(last) and result["tensors_over"] == 0 and result["tensors_compared"] > 0 and result["negative_controls_pass"]
    dump(out / f"mtp_tiny_{variant}.json", result)
    print(json.dumps(result, indent=1))
    return 0 if result["pass"] else 1


def mtp_greedy(variant: str, log: pathlib.Path, out: pathlib.Path) -> int:
    text = log.read_text(errors="replace") if log.is_file() else ""
    m = re.search(r"(\d+)/(\d+) prompts equal with draft-mtp \(n_max (\d+)\); drafted (\d+), accepted (\d+), acceptance (\S+)", text)
    rows = [l.strip() for l in text.splitlines() if re.match(r"^p\d+\s", l)]
    result = {"variant": variant, "prompts": rows}
    if m:
        result.update(
            equal=int(m.group(1)), of=int(m.group(2)), draft_n_max=int(m.group(3)), drafted=int(m.group(4)),
            accepted=int(m.group(5)), acceptance=float(m.group(6)),
        )  # fmt: skip
    result["pass"] = bool(m) and result["equal"] == result["of"] and result["drafted"] > 0
    dump(out / f"mtp_greedy_{variant}_result.json", result)
    print(json.dumps(result, indent=1))
    return 0 if result["pass"] else 1


def mtp_all(out: pathlib.Path, variants: list) -> int:
    per = {}
    for v in variants:
        for kind in ("tiny", "greedy"):
            name = f"mtp_{kind}_{v}" + ("_result" if kind == "greedy" else "")
            r = load(out / f"{name}.json") or {"error": "no result"}
            per[f"{kind}_{v}"] = {**r, "pass": r.get("pass") is True}
    result = {"checks": per, "pass": all(p["pass"] for p in per.values())}
    dump(out / "mtp.json", result)
    print(json.dumps({k: {"pass": v["pass"]} for k, v in per.items()}, indent=1))
    return 0 if result["pass"] else 1


def results(out: pathlib.Path) -> int:
    summary = load(out / "summary.json") or {}
    vision_r = load(out / "vision.json") or {}
    ops = load(out / "backend_ops_im2col.json") or {}
    mtp = load(out / "mtp.json") or {}
    result = {
        "fork_commit": summary.get("fork_commit"),
        "cards": summary.get("cards"),
        "cpu_only": summary.get("cpu_only"),
        "vision": {
            "pass": vision_r.get("pass") is True,
            "models": {m: {k: r.get(k) for k in ("pass", "embeddings_pass", "placement_pass", "min_cosine", "max_relative_error")}
                       for m, r in (vision_r.get("models") or {}).items()},
            "pixtral_im2col_off_card": vision_r.get("pixtral_im2col_off_card"),
            "backend_ops_im2col_pass": ops.get("pass"),
        },
        "draft_layer": {
            "pass": mtp.get("pass") is True,
            "checks": {k: v.get("pass") for k, v in (mtp.get("checks") or {}).items()},
        },
        "steps_failed": sorted(k[5:] for k, v in summary.items() if k.startswith("step.") and (not isinstance(v, dict) or v.get("exit") != 0)),
    }
    dump(out / "results.json", result)
    print(json.dumps(result, indent=1))
    return 0


def main() -> int:
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "inputs":
        return inputs(pathlib.Path(args[0]), pathlib.Path(args[1]), args[2:])
    if cmd == "vision":
        return vision(args[0], pathlib.Path(args[1]), pathlib.Path(args[2]), args[3] == "1")
    if cmd == "vision_all":
        return vision_all(pathlib.Path(args[0]), args[1] == "1", args[2:])
    if cmd == "backend_ops":
        return backend_ops(pathlib.Path(args[0]), pathlib.Path(args[1]))
    if cmd == "mtp_tiny":
        return mtp_tiny(args[0], pathlib.Path(args[1]), pathlib.Path(args[2]), pathlib.Path(args[3]))
    if cmd == "mtp_greedy":
        return mtp_greedy(args[0], pathlib.Path(args[1]), pathlib.Path(args[2]))
    if cmd == "mtp_all":
        return mtp_all(pathlib.Path(args[0]), args[1:])
    if cmd == "results":
        return results(pathlib.Path(args[0]))
    raise SystemExit(f"no command {cmd}")


if __name__ == "__main__":
    sys.exit(main())
EOF

note fork_commit "\"$(git -C "$fork" rev-parse HEAD 2>/dev/null || echo unknown)\""
note cpu_only "$([ "$cpu_only" = 1 ] && echo true || echo false)"
if [ "$cpu_only" = 1 ]; then
    note cards '[]'
    note nvcc '"none: KCHECK_CPU_ONLY"'
    arch=none
else
    nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader > "$out/logs/cards.txt" 2>&1
    note cards "$(python3 -c 'import json,sys; print(json.dumps([l.strip() for l in open(sys.argv[1]) if l.strip()]))' "$out/logs/cards.txt")"
    nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
    [ -x "$nvcc" ] || nvcc=$(command -v nvcc || echo nvcc)
    note nvcc "\"$("$nvcc" --version 2>/dev/null | tail -1)\""
    cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' .')
    arch=${CUDA_ARCH:-${cap:-120}}
fi
note cuda_arch "\"$arch\""
GEN=""; command -v ninja > /dev/null && GEN="Ninja"
bin="$work/build/bin"

# --- the inputs, by name, with their sha256 -----------------------------------------------------------------------
step inputs 120 python3 "$kpy" inputs "$work" "$out" \
    glimmer_tiny.gguf glimmer_tiny_d96.gguf pixtral_tiny.gguf pixtral_tiny_d128.gguf tekken.json

# --- the build: the encoder's tool, the read-back, the server, test-backend-ops ------------------------------------
build() {
    local cuda=(-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$arch" -DCMAKE_CUDA_COMPILER="$nvcc")
    [ "$cpu_only" = 1 ] && cuda=(-DGGML_CUDA=OFF)
    # Ninja where there is one, unless a build directory left by an earlier run already has its generator
    local gen=(); [ -n "$GEN" ] && [ ! -f "$work/build/CMakeCache.txt" ] && gen=(-G "$GEN")
    cmake -S "$fork" -B "$work/build" "${gen[@]}" -DCMAKE_BUILD_TYPE=Release "${cuda[@]}" \
        -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=ON &&
    cmake --build "$work/build" -j "$jobs" --target llama-mtmd-embd llama-readback llama-server test-backend-ops
}
export fork out work jobs threads cpu_only summary kpy here bin arch GEN
export nvcc=${nvcc:-}
export -f note build
if ! step build 2400 build; then
    note done '"no build"'
    step results 60 python3 "$kpy" results "$out"
    cat "$summary"
    exit 0
fi

# --- 1. the vision encoders ---------------------------------------------------------------------------------------
# test-backend-ops: IM2COL and IM2COL_3D on the card against the CPU, the zero-stride kernel view among them
if [ "$cpu_only" = 1 ]; then
    skip backend_ops "KCHECK_CPU_ONLY"
else
    ops_run() {
        "$bin/test-backend-ops" -b CUDA0 -o IM2COL,IM2COL_3D > "$out/logs/backend_ops_cases.log" 2>&1
        local rc=$?
        tail -5 "$out/logs/backend_ops_cases.log"
        # the cases' reading fails the step too (no zero-stride case run, or one not OK)
        python3 "$kpy" backend_ops "$out/logs/backend_ops_cases.log" "$out" || { [ "$rc" -eq 0 ] && rc=1; }
        return "$rc"
    }
    export -f ops_run
    step backend_ops 600 ops_run
fi

# vision_run MODEL: each image through the mmproj, on the CPU and on the card, flash attention auto and off; then
# the readings. The scheduler's debug log of every run is kept (logs/vision_<model>/<image>.<run>.log)
vision_run() {
    local model=$1 mmproj="$work/$1.gguf" img image run d gpu fa
    if [ ! -f "$mmproj" ]; then
        python3 "$kpy" vision "$model" "$work" "$out" "$cpu_only"
        return 2
    fi
    mkdir -p "$out/logs/vision_$model"
    for img in "$work"/enc-*.png; do
        [ -f "$img" ] || continue
        image=$(basename "$img" .png)
        for run in cpu_auto cpu_off cuda_auto cuda_off; do
            d="$work/vision/$model/$image/$run"
            rm -rf "$d"; mkdir -p "$d"
            gpu=(); [ "${run%%_*}" = cuda ] && [ "$cpu_only" != 1 ] && gpu=(--gpu)
            fa=${run#*_}
            GGML_SCHED_DEBUG=2 "$bin/llama-mtmd-embd" --mmproj "$mmproj" --image "$img" --out "$d" -t "$threads" \
                -fa "$fa" "${gpu[@]}" > "$out/logs/vision_$model/$image.$run.log" 2>&1
            echo $? > "$d/status"
            echo "$image $run: exit $(cat "$d/status")"
        done
    done
    python3 "$kpy" vision "$model" "$work" "$out" "$cpu_only"
}
export -f vision_run
for m in $models; do
    step "vision_$m" 600 vision_run "$m"
done
step vision 60 python3 "$kpy" vision_all "$out" "$cpu_only" $models

# --- 2. NemoChonk's draft layer -----------------------------------------------------------------------------------
py="$work/venv/bin/python"
setup_py() {
    python3 -m venv "$work/venv" &&
    "$py" -m pip install -q --upgrade pip &&
    "$py" -m pip install -q --extra-index-url https://download.pytorch.org/whl/cpu -r "$here/requirements.txt"
}
check_py() {
    "$py" -c 'import torch, safetensors, mistral_common, transformers, numpy; print(torch.__version__, transformers.__version__)'
}
export -f setup_py check_py
if [ -n "${KCHECK_PYTHON:-}" ]; then
    py=$KCHECK_PYTHON
    export py
    step python 120 check_py
else
    export py
    step python 900 setup_py
fi
python_ok=$?

# every block of the text path and of the draft layer against the PyTorch forwards: every expert active and a top-k
# over the whole sequence (no router or indexer near tie), the F32 products in F32 (GGML_CUDA_NO_TF32), the
# indexer's scores at 3e-3 (the CUDA lightning indexer multiplies q and k in F16)
mtp_tiny_run() {
    local v=$1 d="$work/mtp/$1-nofp8-mtp" rc
    env PYTHON="$py" TOL=3e-4 GGML_CUDA_NO_TF32=1 TOL_FOR="--tol-for indexer_score=3e-3" \
        TINY_ARGS="--experts 2 --all-experts --topk 64" \
        "$here/run_tiny_mtp.sh" "$work/mtp" "$work/tekken.json" "$bin" "$v" nofp8 -ngl 99 -ctk f32 -ctv f32 -fa off
    rc=$?
    mkdir -p "$out/mtp_tiny_$v"
    cp "$d"/*.log "$d"/*.txt "$d"/*.json "$out/mtp_tiny_$v/" 2>/dev/null
    python3 "$kpy" mtp_tiny "$v" "$out/logs/mtp_tiny_$v.log" "$d/check.txt" "$out" > "$out/mtp_tiny_$v/reading.txt" ||
        { [ "$rc" -eq 0 ] && rc=1; }
    return "$rc"
}
# greedy decoding with draft-mtp against without, on llama-server: a draft layer that guesses well (--draft-copy), so
# that drafts are both accepted and rejected
mtp_greedy_run() {
    local v=$1 d="$work/mtp_greedy/$1"
    rm -rf "$d"; mkdir -p "$d" "$out/logs/mtp_greedy_$v"
    "$py" "$here/make_tiny.py" "$d/ckpt" --tekken "$work/tekken.json" --variant "$v" --draft --experts 2 --draft-copy &&
    PYTHONPATH="$fork/gguf-py" "$py" "$fork/convert_hf_to_gguf.py" --mistral-format --outtype bf16 \
        --outfile "$d/bf16.gguf" "$d/ckpt" > "$out/logs/mtp_greedy_$v/convert.log" 2>&1 &&
    python3 "$here/check_mtp_greedy.py" --server "$bin/llama-server" --model "$d/bf16.gguf" --n-predict 64 \
        --log-prefix "$out/logs/mtp_greedy_$v/server" --save "$out/mtp_greedy_$v.json" -- -ngl 99
}
export -f mtp_tiny_run mtp_greedy_run
for v in $variants; do
    if [ "$python_ok" -ne 0 ]; then
        skip "mtp_tiny_$v" "no python"
        continue
    fi
    step "mtp_tiny_$v" 900 mtp_tiny_run "$v"
done
for v in $variants; do
    if [ "$python_ok" -ne 0 ]; then
        skip "mtp_greedy_$v" "no python"
        continue
    fi
    step "mtp_greedy_$v" 900 mtp_greedy_run "$v"
done
# the greedy steps' readings, from their own logs once they are closed
for v in $variants; do
    python3 "$kpy" mtp_greedy "$v" "$out/logs/mtp_greedy_$v.log" "$out" > /dev/null 2>&1
done
step mtp 60 python3 "$kpy" mtp_all "$out" $variants

[ "$cpu_only" = 1 ] || nvidia-smi > "$out/logs/cards_after.txt" 2>&1
step results 60 python3 "$kpy" results "$out"
note done "true"
cat "$summary"
exit 0
