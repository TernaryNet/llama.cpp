#!/usr/bin/env bash
# The signed-code mat-vec products of T3_1, T3_2 and U9_1 on a card, against this branch's kernels with the test alone
# (BEFORE): MUL_MAT_EXACT on both, the three types' MUL_MAT and MUL_MAT_ID cases on this one, their mat-vec timings
# on both, and llama-batched-bench on the public T-Qwen4-35B-A3B file (its 8.9 GB variant, two parts), rounds BEFORE,
# AFTER, BEFORE, AFTER (512-token prompts, 256 generated, 1, 4 and 16 sequences). The numbers are in the logs, bench/
# and summary.json; the trial judges nothing.
#
#   t3_qwen4_card_check.sh FORK_DIR OUT_DIR WORK_DIR
#
# Environment: DEADLINE_S (default 6000), JOBS, CUDA_ARCH, NVCC; BEFORE, the commit compared against; MODEL_REV, the
# model repository's revision. For a dry run on a desk with no card: GGML_CUDA=OFF, TRIAL_BACKEND=CPU and TRIAL_MODEL,
# a small file in place of the download.
set -uo pipefail
TRIAL_MODEL=${TRIAL_MODEL:-}
fork=$(cd "${1:?fork dir}" && pwd); out=${2:?out dir}; work=${3:?work dir}
mkdir -p "$out/logs" "$out/bench" "$work"
out=$(cd "$out" && pwd); work=$(cd "$work" && pwd)
jobs=${JOBS:-$(nproc)}
start=$(date +%s)
deadline=$(( start + ${DEADLINE_S:-6000} ))
summary="$out/summary.json"
echo '{}' > "$summary"
GGML_CUDA=${GGML_CUDA:-ON}
backend=${TRIAL_BACKEND:-CUDA0}
BEFORE=${BEFORE:-be6d1041e76c18fdb6f20613782dc4c6804ecff4}
FORK_REPO=https://github.com/TernaryNet/llama.cpp
MODEL_REPO=TernaryNet/T-Qwen4-35B-A3B-GGUF
MODEL_REV=${MODEL_REV:-8e622521d9a5180b811e8959fa3c8837ea97c434}
PART1=T-Qwen4-35B-A3B-8.9GB-00001-of-00002.gguf
PART1_SHA256=14bb9f07d171db6ae2983e81f4b262194f87594a486b5092d62fbcb2ec6a60bc
PART2=T-Qwen4-35B-A3B-8.9GB-00002-of-00002.gguf
PART2_SHA256=01c2943116acf0c179a65b781fd56832534a88a1e9333120d0d8e4fda12a3719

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

# a Release build of the targets, with CUDA unless GGML_CUDA=OFF
build() { # source dir targets
    local src=$1 dir=$2 targets=$3
    local gen=(); [ -n "$GEN" ] && gen=(-G "$GEN")
    local cuda=(-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-120}" -DCMAKE_CUDA_COMPILER="$nvcc")
    [ "${GGML_CUDA:-ON}" = OFF ] && cuda=(-DGGML_CUDA=OFF)
    cmake -S "$src" -B "$dir" "${gen[@]}" -DCMAKE_BUILD_TYPE=Release "${cuda[@]}" -DLLAMA_CURL=OFF &&
    # shellcheck disable=SC2086
    cmake --build "$dir" -j "$jobs" --target $targets
}


note fork_commit "\"$(git -C "$fork" rev-parse HEAD)\""
note before_commit "\"$BEFORE\""
note model "\"$MODEL_REPO@$MODEL_REV/$PART1\""
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader > "$out/logs/cards.txt" 2>&1
note cards "$(python3 -c 'import json,sys; print(json.dumps([l.strip() for l in open(sys.argv[1]) if l.strip()]))' "$out/logs/cards.txt")"
nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
[ -x "$nvcc" ] || nvcc=$(command -v nvcc || echo nvcc)
note nvcc "\"$("$nvcc" --version 2>/dev/null | tail -1)\""
GEN=""; command -v ninja > /dev/null && GEN="Ninja"

fetch() { # dir sha: the fork at one commit
    rm -rf "$work/$1" && mkdir -p "$work/$1" && cd "$work/$1" &&
    git init -q && git remote add origin "$FORK_REPO" &&
    git fetch -q --depth 1 origin "$2" && git checkout -q FETCH_HEAD &&
    [ "$(git rev-parse HEAD)" = "$2" ]
}

download() { # the public file's two parts, each held to its sha256 (TRIAL_MODEL: a local file, a desk's)
    if [ -n "${TRIAL_MODEL:-}" ]; then
        ln -sf "$(readlink -f "$TRIAL_MODEL")" "$work/$PART1" && echo "a local file: $TRIAL_MODEL"
        return
    fi
    for p in "$PART1:$PART1_SHA256" "$PART2:$PART2_SHA256"; do
        local name=${p%%:*} sha=${p##*:}
        curl -sfL --retry 3 -o "$work/$name" "https://huggingface.co/$MODEL_REPO/resolve/$MODEL_REV/$name" &&
        echo "$sha  $work/$name" | sha256sum -c - || return 1
    done
}

bench() { # bin: llama-batched-bench, one card
    "$1/llama-batched-bench" -m "$work/$PART1" -ngl 999 -fit off -c 32768 -npp 512 -ntg 256 -npl 1,4,16 \
        --output-format jsonl
}

export fork out work jobs summary nvcc GEN GGML_CUDA BEFORE FORK_REPO MODEL_REPO MODEL_REV PART1 PART1_SHA256 PART2 \
    PART2_SHA256 TRIAL_MODEL backend
export -f note build fetch download bench

A=$work/build-after/bin
P=$work/build-before/bin
export A P

step build_after 2700 build "$fork" "$work/build-after" "test-backend-ops llama-batched-bench" ||
    { note done '"no build of the fix"'; cat "$summary"; exit 0; }
step fetch_before 600 fetch before "$BEFORE"
step build_before 2700 build "$work/before" "$work/build-before" "test-backend-ops llama-batched-bench"

types='type_a=(t3_1|t3_2|u9_1),'
step exact_after 900 "$A/test-backend-ops" test -b "$backend" -o MUL_MAT_EXACT
step exact_before 900 "$P/test-backend-ops" test -b "$backend" -o MUL_MAT_EXACT
step mul_mat_after 1800 "$A/test-backend-ops" test -b "$backend" -o MUL_MAT -p "$types"
step mul_mat_id_after 1800 "$A/test-backend-ops" test -b "$backend" -o MUL_MAT_ID -p "$types"
for b in after before; do
    bin=$A; [ "$b" = before ] && bin=$P
    step "perf_mul_mat_$b" 900 "$bin/test-backend-ops" perf -b "$backend" -o MUL_MAT -p "${types}type_b=f32,m=[0-9]+,n=(1|2|4|8),"
    step "perf_mul_mat_id_$b" 900 "$bin/test-backend-ops" perf -b "$backend" -o MUL_MAT_ID -p "$types"
done

step download 1800 download || { note done '"no model"'; cat "$summary"; exit 0; }
for r in 1 2; do
    for b in before after; do
        bin=$A; [ "$b" = before ] && bin=$P
        step "bench_${b}_r$r" 1200 bench "$bin"
        grep '^{' "$out/logs/bench_${b}_r$r.log" > "$out/bench/${b}_r$r.jsonl" 2> /dev/null
    done
done

note done "true"
cat "$summary"
exit 0
