#!/usr/bin/env bash
# The fork's ternary and nine-level mat-vec products on a card, before and after their dot products moved to the signed
# codes: MUL_MAT_EXACT (CUDA against the CPU at an NMSE of 1e-10) on the commit that adds the test alone and on this
# one, the existing MUL_MAT and MUL_MAT_ID cases of the five types on this one, and the mat-vec timings on both. The
# numbers are in the logs and summary.json; the trial judges nothing.
#
#   t3_exact_check.sh FORK_DIR OUT_DIR WORK_DIR
#
#   FORK_DIR   this repository, checked out at the commit under test
#   OUT_DIR    what is kept: logs/, summary.json
#   WORK_DIR   scratch: both builds
#
# Environment: DEADLINE_S (default 4200), JOBS, CUDA_ARCH, NVCC; BEFORE, the commit compared against (default the
# release parent's kernels with this branch's MUL_MAT_EXACT, branch t3-mmvq-signed-1-before); GGML_CUDA=OFF and
# TRIAL_BACKEND=CPU for a dry run on a desk with no card.
set -uo pipefail
fork=$(cd "${1:?fork dir}" && pwd); out=${2:?out dir}; work=${3:?work dir}
mkdir -p "$out/logs" "$work"
out=$(cd "$out" && pwd); work=$(cd "$work" && pwd)
jobs=${JOBS:-$(nproc)}
start=$(date +%s)
deadline=$(( start + ${DEADLINE_S:-4200} ))
summary="$out/summary.json"
echo '{}' > "$summary"
GGML_CUDA=${GGML_CUDA:-ON}
backend=${TRIAL_BACKEND:-CUDA0}
BEFORE=${BEFORE:-ddc056892b3e8221fbada78519d04e0d2f8e17ca}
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
note before_commit "\"$BEFORE\""
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader > "$out/logs/cards.txt" 2>&1
note cards "$(python3 -c 'import json,sys; print(json.dumps([l.strip() for l in open(sys.argv[1]) if l.strip()]))' "$out/logs/cards.txt")"
nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
[ -x "$nvcc" ] || nvcc=$(command -v nvcc || echo nvcc)
note nvcc "\"$("$nvcc" --version 2>/dev/null | tail -1)\""
GEN=""; command -v ninja > /dev/null && GEN="Ninja"

fetch_before() {
    rm -rf "$work/before" && mkdir -p "$work/before" && cd "$work/before" &&
    git init -q && git remote add origin "$FORK_REPO" &&
    git fetch -q --depth 1 origin "$BEFORE" && git checkout -q FETCH_HEAD &&
    [ "$(git rev-parse HEAD)" = "$BEFORE" ]
}

export fork out work jobs summary nvcc GEN GGML_CUDA BEFORE FORK_REPO
export -f note build fetch_before

step build_after 2700 build "$fork" "$work/build-after" test-backend-ops || { note done '"no build of the fix"'; cat "$summary"; exit 0; }
step fetch_before 600 fetch_before
step build_before 2700 build "$work/before" "$work/build-before" test-backend-ops

A=$work/build-after/bin
P=$work/build-before/bin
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

note done "true"
cat "$summary"
exit 0
