#!/usr/bin/env bash
# One card, two questions, before either goes into a release:
#
# 1. The signed-code mat-vec products (this commit) against the commit that adds MUL_MAT_EXACT alone (BEFORE, the
#    release parent's kernels): MUL_MAT_EXACT on both, the five types' MUL_MAT and MUL_MAT_ID cases on this one, their
#    mat-vec timings on both, and llama-batched-bench on the public NemoChonk Nano file, rounds BEFORE, AFTER, BEFORE,
#    AFTER (512-token prompts, 256 generated, 1, 4 and 16 sequences).
# 2. The graph-speed branch (SPEED) against BEFORE on the same file, as read-backs compared with compare_readbacks.py:
#    with the file's FP8 rounding of K, V and the indexer off in both (what the arithmetic alone moves), and BEFORE at
#    -ub 128 against BEFORE at its default (a change of tiling only, with the FP8 rounding on: the floor), beside the
#    served read (FP8 on, SPEED against BEFORE). The prompts are run B's: this tree's README.md and docs/build.md cut
#    at 1,200 and 16,000 characters.
#
# The numbers are in the logs, bench/, readback/ and summary.json; the trial judges nothing.
#
#   t3_nano_card_check.sh FORK_DIR OUT_DIR WORK_DIR
#
#   FORK_DIR   this repository, checked out at the commit under test
#   OUT_DIR    what is kept: logs/, bench/, readback/, summary.json
#   WORK_DIR   scratch: three builds and the model (about 25 GB)
#
# Environment: DEADLINE_S (default 8100), JOBS, CUDA_ARCH, NVCC; BEFORE and SPEED, the commits compared; NANO_REV, the
# model repository's revision. For a dry run on a desk with no card: GGML_CUDA=OFF, TRIAL_BACKEND=CPU and TRIAL_MODEL, a
# small file of the model's architecture in place of the download.
set -uo pipefail
TRIAL_MODEL=${TRIAL_MODEL:-}
fork=$(cd "${1:?fork dir}" && pwd); out=${2:?out dir}; work=${3:?work dir}
mkdir -p "$out/logs" "$out/bench" "$out/readback" "$work"
out=$(cd "$out" && pwd); work=$(cd "$work" && pwd)
jobs=${JOBS:-$(nproc)}
start=$(date +%s)
deadline=$(( start + ${DEADLINE_S:-8100} ))
summary="$out/summary.json"
echo '{}' > "$summary"
GGML_CUDA=${GGML_CUDA:-ON}
backend=${TRIAL_BACKEND:-CUDA0}
BEFORE=${BEFORE:-da6fca9feb36de0cbfe13db3061b0eac1a3e8e22}
FORK_REPO=https://github.com/TernaryNet/llama.cpp
SPEED=${SPEED:-cdf0c52b5b167b27c998255f26769968af851d75}
NANO_REPO=TernaryNet/T-NemoChonk-Nano-95B-A7B-Preview-GGUF
NANO_REV=${NANO_REV:-e72519a16a94f41ed21225b1cbada5585e9bb15b}
NANO_FILE=T-NemoChonk-Nano-95B-A7B-Preview.gguf
NANO_SHA256=c9cc5a5d2c4d3ff366c9c482178865ee42f93b6b5b9ffff237deca77d204bbd1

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
note speed_commit "\"$SPEED\""
note model "\"$NANO_REPO@$NANO_REV/$NANO_FILE\""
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

download() { # the public file, held to the sha256 its card and SHA256SUMS give (TRIAL_MODEL: a local file, a desk's)
    if [ -n "${TRIAL_MODEL:-}" ]; then
        ln -sf "$(readlink -f "$TRIAL_MODEL")" "$work/nano.gguf" && echo "a local file: $TRIAL_MODEL"
        return
    fi
    curl -sfL --retry 3 -o "$work/nano.gguf" "https://huggingface.co/$NANO_REPO/resolve/$NANO_REV/$NANO_FILE" &&
    echo "$NANO_SHA256  $work/nano.gguf" | sha256sum -c -
}

bench() { # bin: llama-batched-bench at run B's shape, one card
    "$1/llama-batched-bench" -m "$work/nano.gguf" -ngl 999 -fit off -c 32768 -npp 512 -ntg 256 -npl 1,4,16 \
        --output-format jsonl
}

prompts() { # run B's two prompts, tokenized by BEFORE's reader
    python3 - "$work/speed" "$work/rb_prompts.json" << 'EOF'
import json, sys
src, out = sys.argv[1], sys.argv[2]
text = open(src + "/README.md", errors="replace").read() + "\n" + open(src + "/docs/build.md", errors="replace").read()
json.dump({"prompts": [{"id": "short", "text": text[:1200]}, {"id": "long", "text": text[:16000]}]}, open(out, "w"))
EOF
    "$P/llama-readback" -m "$work/nano.gguf" -ngl 999 -fit off --tokenize "$work/rb_prompts.json" -o "$work/rb_ids.json" &&
    python3 -c 'import json,sys; print([(p["id"], len(p["ids"])) for p in json.load(open(sys.argv[1]))["prompts"]])' \
        "$work/rb_ids.json"
}

readback() { # name bin [more args]: a read-back of run B's prompts, the top 20 a position
    local name=$1 bin=$2; shift 2
    "$bin/llama-readback" -m "$work/nano.gguf" -ngl 999 -fit off --readback "$work/rb_ids.json" \
        -o "$out/readback/$name.json" --top 20 "$@"
}

FP8_OFF=(--override-kv mistral-large5.fp8_kv_cache=bool:false --override-kv mistral-large5.fp8_indexer=bool:false)

export fork out work jobs summary nvcc GEN GGML_CUDA BEFORE SPEED FORK_REPO NANO_REPO NANO_REV NANO_FILE NANO_SHA256 TRIAL_MODEL backend
export -f note build fetch download bench prompts readback

A=$work/build-after/bin
P=$work/build-before/bin
S=$work/build-speed/bin
export A P S

step build_after 2700 build "$fork" "$work/build-after" "test-backend-ops llama-batched-bench" ||
    { note done '"no build of the fix"'; cat "$summary"; exit 0; }
step fetch_before 600 fetch before "$BEFORE"
step build_before 2700 build "$work/before" "$work/build-before" "test-backend-ops llama-batched-bench llama-readback"
step fetch_speed 600 fetch speed "$SPEED"
step build_speed 2700 build "$work/speed" "$work/build-speed" "llama-readback"

# 1. the signed codes: exactness, the five types' cases, the timings
types='type_a=(t3_1|t3_2|t3_4|u9_1|u9_2),'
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

# 2. the graph-speed branch's read-backs
if step prompts 600 prompts; then
    step rb_old 900 readback old "$P"
    step rb_new 900 readback new "$S"
    step rb_old_fp8off 900 readback old_fp8off "$P" "${FP8_OFF[@]}"
    step rb_new_fp8off 900 readback new_fp8off "$S" "${FP8_OFF[@]}"
    step rb_old_ub128 900 readback old_ub128 "$P" -ub 128
    cmp=$fork/scripts/nemochonk/compare_readbacks.py
    rb=$out/readback
    step cmp_served 300 python3 "$cmp" "$rb/new.json" "$rb/old.json"
    step cmp_fp8off 300 python3 "$cmp" "$rb/new_fp8off.json" "$rb/old_fp8off.json"
    step cmp_floor_ub128 300 python3 "$cmp" "$rb/old_ub128.json" "$rb/old.json"
fi

note done "true"
cat "$summary"
exit 0
