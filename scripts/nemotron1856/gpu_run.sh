#!/usr/bin/env bash
# The 64-weight block types T3_6 / U9_3 (our stored formats at a row width of 1,856) on a box with a CUDA card, in one
# pass. Each step is logged, timed and limited, and records its exit and seconds in summary.json as it ends; a step that
# fails is recorded and the independent steps after it still run. The script exits 0 whenever it has written
# summary.json. It reads nothing but this repository: no model, no inputs (pip fetches the Python packages).
#
#   gpu_run.sh FORK_DIR OUT_DIR WORK_DIR
#
#   FORK_DIR   this repository, checked out at the commit under test
#   OUT_DIR    what is kept: summary.json, logs/<step>.log, and the results named below
#   WORK_DIR   scratch: two builds, the Python environment, the tiny model (under 10 GB)
#
# Results (each written as its step ends):
#   exact.json                    tests/test_tight_exact.py: stored rows of 1,856 / 2,688 / 2,304 / 5,120 packed and
#                                 decoded exactly (gguf-py and this build's libggml-base)
#   backend_ops_*.txt             test-backend-ops on the card against the CPU: the new types' cases (default build and
#                                 the cuBLAS build), and the fork's other trit types' as a regression
#   tiny/*.json                   the tiny nemotron_h model (experts of 1,856 in T3_6 / U9_3, two tiers) block by block:
#                                 tiny_blocks_cuda.json is the check at the tolerance of the nemochonk port's
#                                 tiny_blocks_cuda (3e-4 of a tensor's scale, the card's F32 products held to F32), the
#                                 packed file on the card's cuBLAS route against the F32 checkpoint on the CPU;
#                                 negative.json its negative control (a corrupted grid code must fail); the other files
#                                 the measured error of the paths that take 8-bit activations (no bound)
#   perf_cuda.json, perf_cpu.json the products at the routed experts' shapes: [2688, 1856] in T3_6 / U9_3 against
#                                 [2688, 1920] in T3_1 / U9_1 (and [2688, 2048] in T3_4), and the expert stacks
#
# Environment:
#   DEADLINE_S   seconds from the start after which no step starts and a running one is cut (default 5100); the steps'
#                own limits sum to 4,630 s
#   JOBS         build parallelism (default nproc)
#   CUDA_ARCH    CMAKE_CUDA_ARCHITECTURES (default 120, the RTX PRO 6000); NVCC the compiler (default
#                /usr/local/cuda/bin/nvcc, else the one on PATH)
#   GGML_CUDA=OFF  builds for the CPU, to try the script on a machine without a card (the card's steps then fail)
set -uo pipefail
fork=$(cd "${1:?fork dir}" && pwd); out=${2:?out dir}; work=${3:?work dir}
mkdir -p "$out/logs" "$out/tiny" "$work"
out=$(cd "$out" && pwd); work=$(cd "$work" && pwd)
jobs=${JOBS:-$(nproc)}
start=$(date +%s)
deadline=$(( start + ${DEADLINE_S:-5100} ))
summary="$out/summary.json"
echo '{}' > "$summary"
here="$fork/scripts/nemotron1856"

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

note fork_commit "\"$(git -C "$fork" rev-parse HEAD)\""
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader > "$out/logs/cards.txt" 2>&1
note cards "$(python3 -c 'import json,sys; print(json.dumps([l.strip() for l in open(sys.argv[1]) if l.strip()]))' "$out/logs/cards.txt")"
note cpu "\"$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ *//') x $(nproc)\""
nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
[ -x "$nvcc" ] || nvcc=$(command -v nvcc || echo nvcc)
note nvcc "\"$("$nvcc" --version 2>/dev/null | tail -1)\""
GEN=""; command -v ninja > /dev/null && GEN="Ninja"

# --- python: the tiny model's packages, pinned (scripts/nemotron1856/requirements.txt) -------------------------------
py="$work/venv/bin/python"
setup_py() {
    python3 -m venv "$work/venv" &&
    "$py" -m pip install -q --upgrade pip &&
    "$py" -m pip install -q -r "$here/requirements.txt"
}

# --- builds, with the options the flow's engine stage builds this fork with ----------------------------------------
build() { # dir targets extra-cmake-args...
    local dir=$1 targets=$2; shift 2
    local cuda=(-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-120}" -DCMAKE_CUDA_COMPILER="$nvcc")
    [ "${GGML_CUDA:-ON}" = OFF ] && cuda=(-DGGML_CUDA=OFF)
    local gen=(); [ -n "$GEN" ] && gen=(-G "$GEN")
    cmake -S "$fork" -B "$dir" "${gen[@]}" -DCMAKE_BUILD_TYPE=Release "${cuda[@]}" \
        -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=ON "$@" &&
    # shellcheck disable=SC2086
    cmake --build "$dir" -j "$jobs" --target $targets
}

# test-backend-ops perf lines -> JSON rows
perf_json() { # log out.json
    "$py" - "$1" "$2" <<'EOF'
import json, re, sys
rows = []
for line in open(sys.argv[1], errors="replace"):
    m = re.match(r"\s*(MUL_MAT(?:_ID)?)\((.*)\):\s+(\d+) runs - +([0-9.]+) us/run - +([0-9.]+) ([KMGT]?)FLOP/run - +.*?([0-9.]+) ([KMGT]?)FLOPS", line)
    if m:
        p = dict(kv.split("=", 1) for kv in re.findall(r"[a-z_0-9]+=[^,=]+(?:\[[^\]]*\])?", m.group(2)))
        rows.append({"op": m.group(1), "type_a": p.get("type_a"), "m": p.get("m"), "n": p.get("n"), "k": p.get("k"),
                     "n_mats": p.get("n_mats"), "n_used": p.get("n_used"), "runs": int(m.group(3)),
                     "us_per_run": float(m.group(4)), "flops": m.group(7) + " " + m.group(8) + "FLOPS", "params": m.group(2)})
json.dump({"rows": rows}, open(sys.argv[2], "w"), indent=1)
print(len(rows), "rows")
EOF
}

export fork out work jobs here summary nvcc GEN py
export -f note setup_py build perf_json

step python 450 setup_py || { note done '"no python"'; cat "$summary"; exit 0; }
step build_default 600 build "$work/build-default" "test-backend-ops llama-block-dump test-fork-vec-dot test-quantize-fns ggml-base" ||
    { note done '"no build"'; cat "$summary"; exit 0; }
A="$work/build-default/bin"; B="$work/build-cublas/bin"
export A B

# --- point 2: exactness, on this build's library -----------------------------------------------------------------------
step exact 120 "$py" "$fork/tests/test_tight_exact.py" --lib "$A/libggml-base.so" --json "$out/exact.json"

# --- point 3: the new types' cases on the card against the CPU ---------------------------------------------------------
NEW='(type_a|type|type_src)=(t3_6|u9_3),'
export NEW
step backend_ops_new 600 "$A/test-backend-ops" -b CUDA0 -o MUL_MAT,MUL_MAT_ID,GET_ROWS,CPY -p "$NEW"
cp "$out/logs/backend_ops_new.log" "$out/backend_ops_new.txt" 2>/dev/null

# --- point 4: the tiny model ------------------------------------------------------------------------------------------
tiny="$work/tiny"
export tiny
tiny_make() {
    rm -rf "$tiny" && mkdir -p "$tiny" &&
    "$py" "$here/make_tiny.py" "$tiny/ckpt" &&
    "$py" "$here/convert_tiny.py" "$tiny/ckpt" "$tiny/f32.gguf" &&
    "$py" "$here/convert_tiny.py" "$tiny/ckpt" "$tiny/packed.gguf" --packed --report "$out/tiny/packed_report.json" &&
    "$py" "$here/convert_tiny.py" "$tiny/ckpt" "$tiny/corrupt.gguf" --packed --corrupt --report "$out/tiny/corrupt_report.json"
}
dump() { # bin model n_ids outdir extra...
    local bin=$1 m=$2 n=$3 o=$4; shift 4
    "$bin/llama-block-dump" -m "$tiny/$m.gguf" --n-ids "$n" --out "$tiny/$o" -t 8 -fa off -ctk f32 -ctv f32 "$@"
}
cmp_blocks() { # ref got json [extra...]
    local r=$1 g=$2 j=$3; shift 3
    "$py" "$here/compare_blocks.py" "$tiny/$r" "$tiny/$g" --json "$out/tiny/$j" "$@"
}
export -f tiny_make dump cmp_blocks
step tiny_make 180 tiny_make
# the reference: the F32 checkpoint on the CPU, 41 positions (MMQ / cuBLAS sizes) and 8 (the mat-vec kernels' sizes)
step tiny_ref 120 bash -c 'dump "$A" f32 41 ref41 --device none -ngl 0 && dump "$A" f32 8 ref8 --device none -ngl 0'
# the check: the packed file on the card's cuBLAS route (dequantized weights, F32 products in F32) against it, at 3e-4
step build_cublas 600 build "$work/build-cublas" "llama-block-dump test-backend-ops" -DGGML_CUDA_FORCE_CUBLAS=ON
step tiny_blocks_cuda 120 env GGML_CUDA_NO_TF32=1 GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32 bash -c \
    'dump "$B" packed 41 cublas41 -ngl 99 && cmp_blocks ref41 cublas41 tiny_blocks_cuda.json --tol 3e-4'
# its negative control: one grid code of the first packed stack changed, which the same check must find
step tiny_negative 120 env GGML_CUDA_NO_TF32=1 GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32 bash -c \
    'dump "$B" corrupt 41 corrupt41 -ngl 99 && cmp_blocks ref41 corrupt41 negative.json --tol 3e-4 --expect-fail'
# measured, no bound: the default build on the card (MMQ at 41 positions, MMVQ at 8: 8-bit activations) against the
# reference and against the same packed file on the CPU (which takes 8-bit activations too)
step tiny_default 120 bash -c 'dump "$A" packed 41 default41 -ngl 99 && dump "$A" packed 8 default8 -ngl 99 &&
    dump "$A" packed 41 cpu41 --device none -ngl 0 && dump "$A" packed 8 cpu8 --device none -ngl 0 &&
    { cmp_blocks ref41 default41 default41_vs_f32.json --tol 3e-4; cmp_blocks ref8 default8 default8_vs_f32.json --tol 3e-4;
      cmp_blocks cpu41 default41 default41_vs_cpu.json --tol 3e-4; cmp_blocks cpu8 default8 default8_vs_cpu.json --tol 3e-4;
      cmp_blocks ref41 cpu41 cpu41_vs_f32.json --tol 3e-4; true; }'

# --- point 5: speed (reported, no threshold) ------------------------------------------------------------------------
PERF='type_a=(t3_6|t3_1|t3_4|u9_3|u9_1),type_b=f32,(m=2688,n=[0-9]+,k=(1856|1920|2048)|n_mats=128,n_used=6,b=0,m=(2688|1856))'
export PERF
step perf_cuda 420 bash -c '"$A/test-backend-ops" perf -b CUDA0 -o MUL_MAT,MUL_MAT_ID -p "$PERF" > "$out/perf_cuda.txt" 2>&1;
    rc=$?; perf_json "$out/perf_cuda.txt" "$out/perf_cuda.json"; exit $rc'

# --- the rest of point 3, and the CPU's tests on this box -----------------------------------------------------------
step backend_ops_new_cublas 300 "$B/test-backend-ops" -b CUDA0 -o MUL_MAT,MUL_MAT_ID -p 'type_a=(t3_6|u9_3),'
cp "$out/logs/backend_ops_new_cublas.log" "$out/backend_ops_new_cublas.txt" 2>/dev/null
step cpu_tests 180 bash -c '"$A/test-fork-vec-dot" && "$A/test-quantize-fns"'
step backend_ops_fork 300 "$A/test-backend-ops" -b CUDA0 -o MUL_MAT,MUL_MAT_ID,GET_ROWS -p '(type_a|type)=(t3_1|u9_1|t3_4|u9_2|t3_2),'
cp "$out/logs/backend_ops_fork.log" "$out/backend_ops_fork.txt" 2>/dev/null
step perf_cpu 300 bash -c 'TEST_ARG_HARDWARE_CONCURRENCY=$(( $(nproc) / 2 )) "$A/test-backend-ops" perf -b CPU -o MUL_MAT,MUL_MAT_ID -p "$PERF" > "$out/perf_cpu.txt" 2>&1;
    rc=$?; perf_json "$out/perf_cpu.txt" "$out/perf_cpu.json"; exit $rc'

nvidia-smi > "$out/logs/cards_after.txt" 2>&1
note done "true"
cat "$summary"
exit 0
