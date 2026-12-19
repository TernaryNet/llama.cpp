#!/usr/bin/env bash
# A public 'nemochonk' file read on a card by upstream llama.cpp's engine and by this fork, in one pass (the check of
# check_upstream_file.sh at the file's native types). Each step is logged, timed and limited, and records its exit and
# seconds in summary.json as it ends; the script ends 0 once it has written its summary.
#
#   upstream_trial.sh FORK_DIR OUT_DIR WORK_DIR
#
#   FORK_DIR   this repository, checked out at the commit under test
#   OUT_DIR    what is kept: kl.json, check/ (both engines' logs, summary.txt), logs/, summary.json
#   WORK_DIR   scratch: both builds and the file (about 27 GB)
#
# What is read: NemoChonk Nano's UD-IQ2_XXS quant, as published (unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF at
# 165c61b8, one file of 26.76 GB, made for upstream's 'nemochonk'), held to the Hub's sha256 of it; the text is
# docs/build.md of this repository. Upstream is ggml-org/llama.cpp at 3ea58b1 (the commit those files were made for),
# built with this fork's options. Upstream's engine writes the base logits; this fork reads against them with the
# FP8 rounding of K, V and the indexer off (upstream applies none), and once more with it on, as this fork serves the
# file (that read is information, not a check). Both engines run with GGML_CUDA_MMQ_PREC=q8, the serving setting,
# which upstream does not read.
#
# Environment: DEADLINE_S (seconds from the start after which no step starts, default 6900), JOBS (default nproc),
# CUDA_ARCH (default 120, the RTX PRO 6000), NVCC (default /usr/local/cuda/bin/nvcc, else the one on PATH). To try the
# script on a machine without a card: GGML_CUDA=OFF builds for the CPU, and TRIAL_MODEL=<a local nemochonk GGUF> reads
# that file in place of the download.
set -uo pipefail
TRIAL_MODEL=${TRIAL_MODEL:-}; GGML_CUDA=${GGML_CUDA:-ON}
fork=$(cd "${1:?fork dir}" && pwd); out=${2:?out dir}; work=${3:?work dir}
mkdir -p "$out/logs" "$work"
out=$(cd "$out" && pwd); work=$(cd "$work" && pwd)
jobs=${JOBS:-$(nproc)}
start=$(date +%s)
deadline=$(( start + ${DEADLINE_S:-6900} ))
summary="$out/summary.json"
echo '{}' > "$summary"
here="$fork/scripts/nemochonk"

UPSTREAM_REPO=https://github.com/ggml-org/llama.cpp
UPSTREAM_COMMIT=3ea58b123c87a5a9f414fd9cd7476092655e6b8f
HF_REPO=unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF
HF_REVISION=165c61b8bdc765783d26dd2f4b9f93697c8f1b2a
HF_FILE=NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf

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
    timeout --kill-after=30 "$limit" bash -c '"$@"' "$name" "$@" > "$out/logs/$name.log" 2>&1
    local rc=$?
    local t1; t1=$(date +%s)
    note "step.$name" "{\"exit\": $rc, \"seconds\": $((t1 - now)), \"limit\": $limit}"
    echo "=== $name: exit $rc in $((t1 - now)) s" >&2
    return $rc
}

note fork_commit "\"$(git -C "$fork" rev-parse HEAD)\""
note upstream_commit "\"$UPSTREAM_COMMIT\""
note file "\"$HF_REPO@$HF_REVISION/$HF_FILE\""
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader > "$out/logs/cards.txt" 2>&1
note cards "$(python3 -c 'import json,sys; print(json.dumps([l.strip() for l in open(sys.argv[1]) if l.strip()]))' "$out/logs/cards.txt")"
nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
[ -x "$nvcc" ] || nvcc=$(command -v nvcc || echo nvcc)
note nvcc "\"$("$nvcc" --version 2>/dev/null | tail -1)\""
GEN=""; command -v ninja > /dev/null && GEN="Ninja"

# the options the flow's engine stage builds this fork with
build() { # source dir targets
    local src=$1 dir=$2 targets=$3
    local gen=(); [ -n "$GEN" ] && gen=(-G "$GEN")
    local cuda=(-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-120}" -DCMAKE_CUDA_COMPILER="$nvcc")
    [ "${GGML_CUDA:-ON}" = OFF ] && cuda=(-DGGML_CUDA=OFF)
    cmake -S "$src" -B "$dir" "${gen[@]}" -DCMAKE_BUILD_TYPE=Release "${cuda[@]}" -DLLAMA_CURL=OFF &&
    # shellcheck disable=SC2086
    cmake --build "$dir" -j "$jobs" --target $targets
}

fetch_upstream() {
    rm -rf "$work/upstream" && mkdir -p "$work/upstream" && cd "$work/upstream" &&
    git init -q && git remote add origin "$UPSTREAM_REPO" &&
    git fetch -q --depth 1 origin "$UPSTREAM_COMMIT" && git checkout -q FETCH_HEAD &&
    [ "$(git rev-parse HEAD)" = "$UPSTREAM_COMMIT" ]
}

# the file, held to the sha256 the Hub gives for it (its LFS object id)
download() {
    if [ -n "${TRIAL_MODEL:-}" ]; then
        ln -sf "$(readlink -f "$TRIAL_MODEL")" "$work/model.gguf" && echo "a local file: $TRIAL_MODEL"
        return
    fi
    local url="https://huggingface.co/$HF_REPO/resolve/$HF_REVISION/$HF_FILE"
    local want
    want=$(curl -sIL "$url" | tr -d '\r' | awk -F': ' 'tolower($1)=="x-linked-etag" {gsub(/"/, "", $2); print $2}' | tail -1)
    echo "the Hub's sha256: $want"
    [ ${#want} -eq 64 ] || { echo "no sha256 from the Hub"; return 3; }
    curl -fL --retry 5 --retry-delay 10 -o "$work/model.gguf" "$url" || return 4
    local got; got=$(sha256sum "$work/model.gguf" | cut -d' ' -f1)
    echo "the file's sha256: $got"
    [ "$got" = "$want" ]
}

check() { # out-subdir [extra ours args...]
    bash "$here/check_upstream_file.sh" --model "$work/model.gguf" --text "$fork/docs/build.md" \
        --ours "$work/build-ours/bin" --upstream "$work/build-upstream/bin" --out "$out/$1" \
        --ctx "${TRIAL_CTX:-512}" --chunks 16 --ngl 999 --env GGML_CUDA_MMQ_PREC=q8
}

# the same base, this fork with the FP8 rounding on, as it serves the file (information)
served() {
    env GGML_CUDA_MMQ_PREC=q8 LD_LIBRARY_PATH="$work/build-ours/bin" "$work/build-ours/bin/llama-perplexity" \
        -m "$work/model.gguf" -f "$fork/docs/build.md" -c "${TRIAL_CTX:-512}" --chunks 16 -ngl 999 \
        --kl-divergence-base "$out/check/base.kld" --kl-divergence > "$out/served.log" 2>&1
}

export fork out work jobs here summary nvcc GEN TRIAL_MODEL GGML_CUDA UPSTREAM_REPO UPSTREAM_COMMIT HF_REPO HF_REVISION HF_FILE
export -f note build fetch_upstream download check served

step build_ours 2400 build "$fork" "$work/build-ours" llama-perplexity || { note done '"no build of ours"'; cat "$summary"; exit 0; }
step fetch_upstream 600 fetch_upstream || { note done '"no upstream source"'; cat "$summary"; exit 0; }
step build_upstream 2400 build "$work/upstream" "$work/build-upstream" llama-perplexity || { note done '"no build of upstream"'; cat "$summary"; exit 0; }
step download 2400 download || { note done '"no file"'; cat "$summary"; exit 0; }
step check 1800 check check || { note done '"no check"'; cat "$summary"; exit 0; }
step served 900 served

# the numbers, as JSON
python3 - "$out" > "$out/kl.json" <<'EOF'
import json, re, sys, pathlib
out = pathlib.Path(sys.argv[1])

def stats(log: pathlib.Path) -> dict:
    if not log.is_file():
        return {}
    text = log.read_text(errors="replace")
    found = {}
    for name in ("Mean", "Maximum", "99.9%", "99.0%", "Median"):
        m = re.search(rf"^{re.escape(name)}\s+KLD:\s+(-?[0-9.]+)", text, re.M)
        if m:
            found[f"kld_{name.lower().rstrip('%').replace('.', '_')}"] = float(m.group(1))
    m = re.search(r"Same top p:\s+([0-9.]+)", text)
    if m:
        found["same_top_percent"] = float(m.group(1))
    m = re.search(r"Final estimate: PPL = ([0-9.]+)", text)
    if m:
        found["ppl"] = float(m.group(1))
    return found

print(json.dumps({
    "fp8_off_against_upstream": stats(out / "check" / "ours.log"),
    "upstream": stats(out / "check" / "upstream.log"),
    "served_fp8_on_against_upstream": stats(out / "served.log"),
}, indent=1))
EOF
note kl "$(cat "$out/kl.json")"
note done "true"
cat "$summary"
exit 0
