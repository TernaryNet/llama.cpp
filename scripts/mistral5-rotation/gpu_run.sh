#!/usr/bin/env bash
# The rotated mistral-large5 checks on a box with a CUDA card, in one pass, with no input but this repository. Each step
# is logged, timed and limited, and records its exit and seconds in summary.json as it ends; a step that fails is
# recorded and the independent steps after it still run.
#
#   gpu_run.sh FORK_DIR OUT_DIR WORK_DIR
#
#   FORK_DIR   this repository, checked out at the commit under test
#   OUT_DIR    what is kept: summary.json, logs/, the tiny model's report and read-backs, the keys of a rotated file of
#              the tiny model and the folded widths of NemoChonk Nano and Flash as rot_tiny.py writes them
#   WORK_DIR   scratch: the build, the Python environment (torch and mistral_common for the converter), the tiny
#              model's files (about 0.5 GB)
#
# Steps: python (scripts/mistral5-rotation/requirements.txt, pinned); build (CUDA, the targets below); tiny_make and
# tiny_check (the tiny model in the lab's layout, converted by the fork's own converter, its folded kinds drawn on their
# packed types, read back by llama-readback on the CPU and on CUDA0, check_tiny.py's gates); keys (rot_tiny.py keys of
# the tiny model's converted file and of the previews' widths, and their check); archs_cpu and archs_cuda
# (test-llama-archs --hadamard on the CPU and on CUDA0: the folded fixtures of every audited arch, mistral-large5 among
# them, and the two refusals); backend_ops (test-backend-ops on CUDA0 against the CPU: MUL_MAT_ID of T3_2, T3_4 and U9_2
# on a folded input at the previews' expert widths 768, 1536, 2048, 4096 and 7168).
#
# Environment:
#   DEADLINE_S  seconds from the start after which no step starts and a running one is cut (default 3000): the caller
#               sets it well under the box's run limit. The steps' own limits sum to 5,400 s; on an RTX PRO 6000 box the
#               whole pass should take 10 to 20 minutes, most of it the build and the converter's environment
#   JOBS        build parallelism (default nproc)
#   CUDA_ARCH   CMAKE_CUDA_ARCHITECTURES (default 120, the RTX PRO 6000); NVCC the compiler (default
#               /usr/local/cuda/bin/nvcc, else the one on PATH)
#   GGML_CUDA=OFF  a CPU build and the CPU steps only, to try this script on a machine without a card
# the step functions run in a bash of their own (step), which shellcheck does not follow
# shellcheck disable=SC2329
set -uo pipefail
fork=$(cd "${1:?fork dir}" && pwd); out=${2:?out dir}; work=${3:?work dir}
mkdir -p "$out/logs" "$work"
out=$(cd "$out" && pwd); work=$(cd "$work" && pwd)
jobs=${JOBS:-$(nproc)}
start=$(date +%s)
deadline=$(( start + ${DEADLINE_S:-3000} ))
summary="$out/summary.json"
echo '{}' > "$summary"
here="$fork/scripts/mistral5-rotation"
cuda_on=${GGML_CUDA:-ON}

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

note fork_commit "\"$(git -C "$fork" rev-parse HEAD 2>/dev/null || echo unknown)\""
note deadline_s "${DEADLINE_S:-3000}"
nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
[ -x "$nvcc" ] || nvcc=$(command -v nvcc || echo nvcc)
if [ "$cuda_on" != OFF ]; then
    nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader > "$out/logs/cards.txt" 2>&1
    note cards "$(python3 -c 'import json,sys; print(json.dumps([l.strip() for l in open(sys.argv[1]) if l.strip()]))' "$out/logs/cards.txt")"
    note nvcc "\"$("$nvcc" --version 2>/dev/null | tail -1)\""
fi
GEN=""; command -v ninja > /dev/null && GEN="Ninja"

py="$work/venv/bin/python"
setup_py() {
    python3 -m venv "$work/venv" &&
    "$py" -m pip install -q --upgrade pip &&
    "$py" -m pip install -q --extra-index-url https://download.pytorch.org/whl/cpu -r "$here/requirements.txt"
}

build() { # dir targets
    local dir=$1 targets=$2
    local cuda=(-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-120}" -DCMAKE_CUDA_COMPILER="$nvcc")
    [ "$cuda_on" = OFF ] && cuda=(-DGGML_CUDA=OFF)
    local gen=(); [ -n "$GEN" ] && gen=(-G "$GEN")
    local tg; read -r -a tg <<< "$targets"
    cmake -S "$fork" -B "$dir" "${gen[@]}" -DCMAKE_BUILD_TYPE=Release "${cuda[@]}" \
        -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=ON &&
    cmake --build "$dir" -j "$jobs" --target "${tg[@]}"
}

# the new test-backend-ops cases (tests/test-backend-ops/gemm.cpp, test_mul_mat_id_folded)
backend_ops() {
    "$A/test-backend-ops" -b CUDA0 -o MUL_MAT_ID -p 'type_a=(t3_2|t3_4|u9_2),n_mats=8,n_used=2,m=[0-9]+,n=[0-9]+,k=[0-9]+,blk='
}

# the keys of a rotated file of the tiny model's converted tensors (the packer's form), and the previews' widths
keys() {
    "$py" "$here/rot_tiny.py" keys --from "$work/tiny/latent-f32.gguf" > "$out/keys_tiny.json" &&
    "$py" "$here/rot_tiny.py" keys --geometry nano > "$out/keys_nano_widths.json" &&
    "$py" "$here/rot_tiny.py" keys --geometry flash > "$out/keys_flash_widths.json" &&
    "$py" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["problems"]); sys.exit(1 if d["problems"] else 0)' \
        "$out/keys_tiny.json"
}

tiny_make() {
    rm -rf "$work/tiny" &&
    "$py" "$here/rot_tiny.py" tiny "$work/tiny" --controls &&
    cp "$work/tiny/manifest.json" "$out/tiny_manifest.json" &&
    "$py" "$here/rot_tiny.py" show "$work/tiny/folded-packed.gguf" > "$out/tiny_keys_shown.json"
}

tiny_check() {
    local cuda=(--cuda); [ "$cuda_on" = OFF ] && cuda=()
    "$py" "$here/check_tiny.py" "$A" "$work/tiny" "$out/tiny" "${cuda[@]}"
}

export fork out work jobs here summary nvcc GEN py cuda_on
export -f note setup_py build backend_ops keys tiny_make tiny_check

step python 900 setup_py || { note "done" '"no python"'; cat "$summary"; exit 0; }
step build 1800 build "$work/build" "llama-readback test-llama-archs test-backend-ops" ||
    { note "done" '"no build"'; cat "$summary"; exit 0; }
A="$work/build/bin"
export A

step tiny_make 600 tiny_make
step keys 60 keys
step tiny_check 900 tiny_check
step archs_cpu 600 "$A/test-llama-archs" --hadamard -s 1
[ "$cuda_on" != OFF ] && step archs_cuda 600 "$A/test-llama-archs" --hadamard -s 1 -b CUDA0
[ "$cuda_on" != OFF ] && step backend_ops 900 backend_ops

[ "$cuda_on" != OFF ] && nvidia-smi > "$out/logs/cards_after.txt" 2>&1
note seconds "$(( $(date +%s) - start ))"
note "done" "true"
cat "$summary"
exit 0
