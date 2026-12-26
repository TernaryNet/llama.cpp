#!/usr/bin/env bash
# The graph-speed branch on a card, against its parent: the ops it touches by test-backend-ops, and the tiny random
# models' blocks against the PyTorch forward with every layer on the card, built from both trees. The tiny models are
# read with the indexer's top-k under the prompts' length (the indexer selects) and over it (the indexer is skipped),
# and the two builds' read-backs are compared. The numbers are in the logs and summary.json; the trial judges nothing.
#
#   speed_trial.sh FORK_DIR OUT_DIR WORK_DIR
#
#   FORK_DIR   this repository, checked out at the commit under test
#   OUT_DIR    what is kept: logs/, tiny/ (each run's check and read-back), summary.json
#   WORK_DIR   scratch, the directory the script is started in: both builds, the Python environment, the tiny models;
#              it holds tekken.json, the tokenizer the tiny models are made with
#
# Environment: DEADLINE_S (default 5400), JOBS, CUDA_ARCH, NVCC; PARENT, the commit compared against (default the
# branch's base); GGML_CUDA=OFF and TRIAL_BACKEND=CPU for a dry run on a desk with no card.
set -uo pipefail
fork=$(cd "${1:?fork dir}" && pwd); out=${2:?out dir}; work=${3:?work dir}
mkdir -p "$out/logs" "$out/tiny" "$work"
out=$(cd "$out" && pwd); work=$(cd "$work" && pwd)
jobs=${JOBS:-$(nproc)}
start=$(date +%s)
deadline=$(( start + ${DEADLINE_S:-5400} ))
summary="$out/summary.json"
echo '{}' > "$summary"
here="$fork/scripts/nemochonk"
GGML_CUDA=${GGML_CUDA:-ON}
backend=${TRIAL_BACKEND:-CUDA0}
PARENT=${PARENT:-c159c08ecfc78f6491be70c690df4a89e149dcd1}
FORK_REPO=https://github.com/TernaryNet/llama.cpp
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
note parent_commit "\"$PARENT\""
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader > "$out/logs/cards.txt" 2>&1
note cards "$(python3 -c 'import json,sys; print(json.dumps([l.strip() for l in open(sys.argv[1]) if l.strip()]))' "$out/logs/cards.txt")"
nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
[ -x "$nvcc" ] || nvcc=$(command -v nvcc || echo nvcc)
note nvcc "\"$("$nvcc" --version 2>/dev/null | tail -1)\""
GEN=""; command -v ninja > /dev/null && GEN="Ninja"

fetch_parent() {
    rm -rf "$work/parent" && mkdir -p "$work/parent" && cd "$work/parent" &&
    git init -q && git remote add origin "$FORK_REPO" &&
    git fetch -q --depth 1 origin "$PARENT" && git checkout -q FETCH_HEAD &&
    [ "$(git rev-parse HEAD)" = "$PARENT" ]
}

venv() {
    python3 -m venv "$work/venv" &&
    "$work/venv/bin/python" -m pip install -q --upgrade pip &&
    "$work/venv/bin/python" -m pip install -q --extra-index-url https://download.pytorch.org/whl/cpu \
        -r "$here/requirements.txt"
}

export fork out work jobs here summary nvcc GEN GGML_CUDA PARENT FORK_REPO
export -f note build fetch_parent venv

targets="llama-readback test-backend-ops"
step build_branch 2700 build "$fork" "$work/build-branch" "$targets" || { note done '"no build of the branch"'; cat "$summary"; exit 0; }
step fetch_parent 600 fetch_parent
step build_parent 2700 build "$work/parent" "$work/build-parent" "$targets"
step venv 900 venv

B=$work/build-branch/bin
P=$work/build-parent/bin
tbo() { # step name, then test-backend-ops arguments: the branch's test against the CPU
    local name=$1; shift
    step "$name" 900 "$B/test-backend-ops" "$@"
}
# the ops the branch touches, each against the CPU
tbo ops_small_k test -b "$backend" -o MUL_MAT \
    -p 'type_a=(f32|f16|bf16),type_b=f32,m=(1|3|16|17),n=(1|7|3072|100003|4096),k=(1|2|3|5|8|9),'
tbo ops_gdp_views test -b "$backend" -o GDP_INPUT_VIEWS
for op in RMS_NORM PAD MUL ADD SCALE TOP_K GATED_DELTA_NET; do
    tbo "ops_$op" test -b "$backend" -o "$op"
done
tbo perf_small_k perf -b "$backend" -o MUL_MAT \
    -p 'type_a=f32,type_b=f32,m=(1|3),n=(3072|5632|1572864|2883584),k=(3|1),'

# the tiny models with every layer on the card: F32 caches, flash attention off, TF32 off, the port's tolerances
tiny() { # tag bin variant topk
    local tag=$1 bin=$2 v=$3 k=$4
    env PYTHON="$work/venv/bin/python" TOL=3e-4 GGML_CUDA_NO_TF32=1 TOL_FOR="--tol-for indexer_score=3e-3" \
        TINY_ARGS="--all-experts --topk $k" "$here/run_tiny.sh" "$work/tiny_$tag" "$work/tekken.json" "$bin" "$v" nofp8 \
        -ngl 99 -ctk f32 -ctv f32 -fa off
    local rc=$?
    mkdir -p "$out/tiny/$tag"
    cp "$work/tiny_$tag/$v-nofp8"/{check.txt,readback.json,readback.log} "$out/tiny/$tag/" 2> /dev/null
    return $rc
}
export -f tiny
export backend B P
for v in nano flash; do
    # top-k 8: the 21- and 41-token prompts are past it (the indexer selects); 64: every prompt is under it (skipped)
    for k in 8 64; do
        step "tiny_branch_${v}_k$k" 900 tiny "branch_${v}_k$k" "$B" "$v" "$k"
        step "tiny_parent_${v}_k$k" 900 tiny "parent_${v}_k$k" "$P" "$v" "$k"
        if [ -f "$out/tiny/branch_${v}_k$k/readback.json" ] && [ -f "$out/tiny/parent_${v}_k$k/readback.json" ]; then
            step "cmp_${v}_k$k" 300 "$work/venv/bin/python" "$here/compare_readbacks.py" \
                "$out/tiny/parent_${v}_k$k/readback.json" "$out/tiny/branch_${v}_k$k/readback.json"
        fi
        # the run's own models are scratch: keep only the checks and read-backs
        rm -rf "$work/tiny_branch_${v}_k$k" "$work/tiny_parent_${v}_k$k"
    done
done

note done "true"
cat "$summary"
exit 0
