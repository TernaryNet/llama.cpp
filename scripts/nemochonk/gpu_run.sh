#!/usr/bin/env bash
# The NemoChonk port on a box with a CUDA card, in one pass. Each step is logged, timed and limited, and records its
# exit and seconds in summary.json as it ends; a step that fails is recorded and the independent steps after it
# still run. The order puts the read-back the acceptance is asked on as early as its inputs allow.
#
#   gpu_run.sh FORK_DIR MODEL_DIR READBACK_JSON PROMPTS_JSON OUT_DIR WORK_DIR
#
#   FORK_DIR       this repository, checked out at the commit under test
#   MODEL_DIR      the checkpoint in the lab's layout (params.json, consolidated-*.safetensors and index, tekken.json)
#   READBACK_JSON  a read-back of the reference: {"prompts": [{"id", "ids", "read", ...}]}; only the ids are read
#                  ("-" in answer mode)
#   PROMPTS_JSON   the prompts the reference read, {"prompts": [{"id", "text"} | {"id", "messages"}]}
#   OUT_DIR        what is kept: the port's read-backs, the checks' outputs, logs and summary.json
#   WORK_DIR       scratch: builds, the Python environment, the GGUFs (about 2x the checkpoint's size)
#
# Environment:
#   DEADLINE_S     seconds from the start after which no step starts and a running one is cut (default 19800): the
#                  caller sets it well under the box's run limit, so that the outputs are uploaded. The steps' own
#                  limits sum to 28,200 s in the reference mode and 17,100 s in the answer mode
#   JOBS           build parallelism (default nproc)
#   CUDA_ARCH      CMAKE_CUDA_ARCHITECTURES (default 120, the RTX PRO 6000); NVCC the compiler (default
#                  /usr/local/cuda/bin/nvcc, else the one on PATH)
#   MODE=answer    a model with no reference (Flash): one build, the converter, the prompts' ids and a greedy answer
#                  to each prompt over every card; ANSWER_ARGS the placement (tried in turn: "$ANSWER_ARGS", then
#                  "-ncmoe 24", then "-cmoe")
#   SKIP_BF16_STORED=1  no read-back of the weights as stored (otherwise made only when the MXFP8 rounding changed a
#                  weight)
set -uo pipefail
fork=$(cd "${1:?fork dir}" && pwd); model=$(cd "${2:?model dir}" && pwd); refrb=${3:?readback.json}
prompts=${4:?prompts.json}; out=${5:?out dir}; work=${6:?work dir}
mkdir -p "$out/logs" "$work"
out=$(cd "$out" && pwd); work=$(cd "$work" && pwd)
jobs=${JOBS:-$(nproc)}
mode=${MODE:-reference}
start=$(date +%s)
deadline=$(( start + ${DEADLINE_S:-19800} ))
summary="$out/summary.json"
echo '{}' > "$summary"
here="$fork/scripts/nemochonk"
# A model's size sets the time its conversion and each read of it take: the limits of the steps that touch the model
# are scaled by its checkpoint's size in units of 100 GB (Nano 1, Flash 3), and a model over 150 GB is read back at
# the settings that serve it only (the default build with 8-bit products, the cuBLAS build in BF16, and the first
# two), not the diagnostics and the benches, which a model of Nano's size has already answered.
size_gb=$(( $(du -sbL "$model" | cut -f1) / 1000000000 ))
scale=$(( (size_gb + 99) / 100 )); [ "$scale" -lt 1 ] && scale=1
large=0; [ "$size_gb" -gt 150 ] && large=1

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
    case "$name" in
        index|convert|tokenizer|experts|kv_diff|readback_*|bench_*|batched_*|answer_*) limit=$(( limit * scale )) ;;
    esac
    if [ "$large" = 1 ]; then
        case "$name" in
            readback_cublas_dense|readback_cublas_ub8192|readback_cublas_nofa|readback_cublas_bf16_ub8|readback_default_mmq_q8_ub8|bench_*|batched_*)
                note "step.$name" '{"exit": 0, "seconds": 0, "limit": 0, "skipped": "a model over 150 GB: the serving settings only"}'
                echo "=== $name: skipped, a model over 150 GB" >&2
                return 0 ;;
        esac
    fi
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

note mode "\"$mode\""
note model_gb "$size_gb"
note limit_scale "$scale"
note fork_commit "\"$(git -C "$fork" rev-parse HEAD)\""
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader > "$out/logs/cards.txt" 2>&1
note cards "$(python3 -c 'import json,sys; print(json.dumps([l.strip() for l in open(sys.argv[1]) if l.strip()]))' "$out/logs/cards.txt")"
nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
[ -x "$nvcc" ] || nvcc=$(command -v nvcc || echo nvcc)
note nvcc "\"$("$nvcc" --version 2>/dev/null | tail -1)\""
GEN=""; command -v ninja > /dev/null && GEN="Ninja"

# --- python: the converter's and the checks' packages, pinned (scripts/nemochonk/requirements.txt) ----------------
py="$work/venv/bin/python"
setup_py() {
    python3 -m venv "$work/venv" &&
    "$py" -m pip install -q --upgrade pip &&
    "$py" -m pip install -q --extra-index-url https://download.pytorch.org/whl/cpu -r "$here/requirements.txt"
}

# --- builds, with the options the flow's engine stage builds this fork with ----------------------------------------
build() { # dir targets extra-cmake-args...
    local dir=$1 targets=$2; shift 2
    local cuda=(-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-120}" -DCMAKE_CUDA_COMPILER="$nvcc")
    # GGML_CUDA=OFF builds for the CPU, to try this script on a machine without a card
    [ "${GGML_CUDA:-ON}" = OFF ] && cuda=(-DGGML_CUDA=OFF)
    local gen=(); [ -n "$GEN" ] && gen=(-G "$GEN")
    cmake -S "$fork" -B "$dir" "${gen[@]}" -DCMAKE_BUILD_TYPE=Release "${cuda[@]}" \
        -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=ON "$@" &&
    # shellcheck disable=SC2086
    cmake --build "$dir" -j "$jobs" --target $targets
}

convert() { # out.gguf report.json [env...]
    local o=$1 rep=$2; shift 2
    env "$@" NEMOCHONK_REPORT="$rep" PYTHONPATH="$fork/gguf-py" \
        "$py" "$fork/convert_hf_to_gguf.py" --mistral-format --outtype bf16 --outfile "$o" "$model"
}

# what the steps' own bash needs
export fork model refrb prompts out work jobs here summary nvcc GEN py
export -f note setup_py build convert

if [ "$mode" = answer ]; then
    step python 600 setup_py || { note done '"no python"'; cat "$summary"; exit 0; }
    step build_default 1800 build "$work/build-default" llama-readback || { note done '"no build"'; cat "$summary"; exit 0; }
    A="$work/build-default/bin"
    gguf="$work/model-bf16.gguf"
    export A gguf
    step convert 9000 convert "$gguf" "$out/convert_report.json" || { note done '"no gguf"'; cat "$summary"; exit 0; }
    ls -l "$gguf" > "$out/logs/gguf_size.txt" 2>&1
    step tokenize 300 "$A/llama-readback" -m "$gguf" --tokenize "$prompts" -o "$out/fork_prompt_ids.json"
    n=0
    for args in "${ANSWER_ARGS:--fit on}" "-ncmoe 24" "-cmoe"; do
        n=$((n + 1))
        # shellcheck disable=SC2086
        if step "answer_$n" 1800 "$A/llama-readback" -m "$gguf" --answer "$prompts" -o "$out/answers.json" -n 256 -ngl 99 -c 8192 $args; then
            note answer_args "\"$args\""
            break
        fi
    done
    nvidia-smi > "$out/logs/cards_after.txt" 2>&1
    note done "true"
    cat "$summary"
    exit 0
fi

step python 600 setup_py || { note done '"no python"'; cat "$summary"; exit 0; }
step build_default 1800 build "$work/build-default" "llama-readback test-backend-ops test-llama-archs llama-bench llama-batched-bench" ||
    { note done '"no build"'; cat "$summary"; exit 0; }
A="$work/build-default/bin"; B="$work/build-cublas/bin"
# without the cuBLAS build the read-backs it would make are made by the default one, and summary.json says so
step build_cublas  1500 build "$work/build-cublas" "llama-readback llama-bench llama-batched-bench" -DGGML_CUDA_FORCE_CUBLAS=ON ||
    { B=$A; note cublas_build_missing true; }
export A B

# --- the tiny random model: the card against the CPU, several batches against one, the MXFP4 experts -------------
tiny="$work/tiny"
export tiny
tiny_run() {
    rm -rf "$tiny" && mkdir -p "$tiny" &&
    "$py" "$here/make_tiny.py" "$tiny/ckpt" --tekken "$model/tekken.json" &&
    PYTHONPATH="$fork/gguf-py" "$py" "$fork/convert_hf_to_gguf.py" --mistral-format --outtype bf16 \
        --outfile "$tiny/bf16.gguf" "$tiny/ckpt" &&
    "$py" -c "
import json
ids=[1]+[(i*7919)%5000+1000 for i in range(60)]
json.dump({'prompts':[{'id':'a','ids':ids[:9]},{'id':'b','ids':ids}]}, open('$tiny/ids.json','w'))" &&
    "$A/llama-readback" -m "$tiny/bf16.gguf" --readback "$tiny/ids.json" -o "$out/tiny_cpu.json" -ngl 0 --device none &&
    "$A/llama-readback" -m "$tiny/bf16.gguf" --readback "$tiny/ids.json" -o "$out/tiny_cuda.json" -ngl 99 &&
    "$A/llama-readback" -m "$tiny/bf16.gguf" --readback "$tiny/ids.json" -o "$out/tiny_cuda_ub16.json" -ngl 99 -ub 16 &&
    "$B/llama-readback" -m "$tiny/bf16.gguf" --readback "$tiny/ids.json" -o "$out/tiny_cuda_cublas.json" -ngl 99 &&
    "$A/llama-readback" -m "$tiny/bf16.gguf" --readback "$tiny/ids.json" -o "$out/tiny_cuda_c8192.json" -ngl 99 -c 8192 &&
    "$A/llama-readback" -m "$tiny/bf16.gguf" --readback "$tiny/ids.json" -o "$out/tiny_cuda_nofa.json" -ngl 99 -fa off &&
    for v in cuda cuda_ub16 cuda_cublas cuda_c8192 cuda_nofa; do
        "$py" "$here/compare_readbacks.py" "$out/tiny_cpu.json" "$out/tiny_$v.json" > "$out/tiny_cpu_vs_$v.json"
    done
}
export -f tiny_run
step tiny 600 tiny_run

# --- the converter on the real checkpoint, and the read-back the acceptance is asked on -------------------------
gguf="$work/nano-bf16.gguf"
export gguf
step index 300 env PYTHONPATH="$fork/gguf-py" "$py" "$here/check_index.py" "$model" "$model"/consolidated-*.safetensors
step convert 3000 convert "$gguf" "$out/convert_report.json"
ls -l "$gguf" > "$out/logs/gguf_size.txt" 2>&1

tok_check() {
    "$A/llama-readback" -m "$gguf" --tokenize "$prompts" -o "$out/fork_prompt_ids.json" &&
    "$py" - "$refrb" "$out/fork_prompt_ids.json" > "$out/tokenizer.json" <<'EOF'
import json, sys
ref = {p["id"]: p["ids"][: p["read"]] for p in json.load(open(sys.argv[1]))["prompts"]}
fork = {p["id"]: p["ids"] for p in json.load(open(sys.argv[2]))["prompts"]}
rows = []
for pid, ids in ref.items():
    got = fork.get(pid)
    first = next((i for i, (a, b) in enumerate(zip(ids, got or [])) if a != b), None) if got else None
    rows.append({"id": pid, "reference_ids": len(ids), "fork_ids": len(got) if got else None,
                 "identical": got == ids, "first_difference": first})
print(json.dumps({"prompts": len(rows), "identical": sum(r["identical"] for r in rows), "rows": rows}, indent=1))
EOF
}
export -f tok_check
step tokenizer 300 tok_check

rb() { # bin out extra...
    local bin=$1 o=$2; shift 2
    "$bin/llama-readback" -m "$gguf" --readback "$refrb" -o "$o" -ngl 99 -c 8192 -b 8192 -ub 2048 "$@"
}
export -f rb
step readback_cublas  900 rb "$B" "$out/readback_cublas.json"
step readback_default 900 rb "$A" "$out/readback_default.json"

# --- the checks of the conversion and the fork's tests on the card ------------------------------------------------
step experts 600 "$py" "$here/check_experts.py" "$model" "$gguf"
tail -1 "$out/logs/experts.log" > "$out/experts.json" 2>/dev/null
step kv_diff 300 env PYTHONPATH="$fork/gguf-py" "$py" "$here/kv_diff.py" "$model/params.json" "$gguf"
step backend_ops 1200 "$A/test-backend-ops" -b CUDA0 -o FP8_ROUND,GATED_DELTA_NET,LIGHTNING_INDEXER,TOP_K_MASK,TOP_K,SSM_CONV,MUL_MAT_ID,SOFTPLUS,PAD,CONCAT,RMS_NORM,NORM,SET_ROWS,GET_ROWS
step archs 300 "$A/test-llama-archs" -a mistral-large5
# the same with the F32 products in F32 and the delta rule on its step-by-step F32 kernel: separates the card's TF32 and
# MMA arithmetic from the graph's
step archs_f32 300 env GGML_CUDA_NO_TF32=1 GGML_CUDA_NO_GDN_MMA=1 "$A/test-llama-archs" -a mistral-large5
# every expert active and a top-k over the whole sequence, so that the card's arithmetic is compared and not a router's
# or an indexer's near tie (the selection itself is held on the CPU to 1e-5); the F32 products in F32
# (GGML_CUDA_NO_TF32: ggml-cuda's cuBLAS handle is otherwise in TF32 tensor-op mode, and its F32 MMA kernel is TF32),
# so that the card is held to F32 as the CPU is; the indexer's scores alone at 3e-3, as the CUDA lightning indexer
# multiplies q and k in F16
step tiny_blocks_cuda 600 env PYTHON="$py" TOL=3e-4 GGML_CUDA_NO_TF32=1 TOL_FOR="--tol-for indexer_score=3e-3" TINY_ARGS="--all-experts --topk 64" "$here/run_tiny.sh" "$work/tiny_f32" "$model/tekken.json" "$A" nano nofp8 -ngl 99 -ctk f32 -ctv f32 -fa off
# its own logs, kept
mkdir -p "$out/logs/tiny_blocks_cuda" && cp "$work"/tiny_f32/nano-nofp8/*.log "$work"/tiny_f32/nano-nofp8/*.txt "$out/logs/tiny_blocks_cuda/" 2>/dev/null
# the same with the card's default arithmetic (TF32 products): its error is measured (r3: worst 2.97e-2), the bound is
# no claim
step tiny_blocks_cuda_tf32 600 env PYTHON="$py" TOL=1e-1 TINY_ARGS="--all-experts --topk 64" "$here/run_tiny.sh" "$work/tiny_tf32" "$model/tekken.json" "$A" nano nofp8 -ngl 99 -ctk f32 -ctv f32 -fa off
mkdir -p "$out/logs/tiny_blocks_cuda_tf32" && cp "$work"/tiny_tf32/nano-nofp8/*.log "$work"/tiny_tf32/nano-nofp8/*.txt "$out/logs/tiny_blocks_cuda_tf32/" 2>/dev/null

# --- the other read-backs: how the result moves with the indexer, the batch, flash attention ----------------------
step readback_cublas_dense  600 rb "$B" "$out/readback_cublas_dense.json" --override-kv mistral-large5.attention.indexer.top_k=int:0
step readback_cublas_ub8192 600 rb "$B" "$out/readback_cublas_ub8192.json" -ub 8192
step readback_cublas_nofa   600 rb "$B" "$out/readback_cublas_nofa.json" -fa off
# the cuBLAS path takes BF16 activations with F32 accumulation for the experts on cards ggml-cuda marks prefer_fp32_acc
# (a Quadro / RTX brand by NVML), F16 with F16 accumulation on others; the compute type named, to see which the first
# read-back had (the same values: BF16)
rb_ct() { # compute-type bin out extra...
    local ct=$1; shift
    GGML_CUDA_CUBLAS_COMPUTE_TYPE=$ct rb "$@"
}
export -f rb_ct
step readback_cublas_bf16   600 rb_ct bf16 "$B" "$out/readback_cublas_bf16.json"
# the same in micro-batches of 8 (the read-back keeps -b at the longest prompt), as a generated token is decoded: the MXFP4 experts then take the vector kernels (MMVQ),
# which quantise their activations to 8 bits on every build, and the router and the BF16 matrices the vector F32 ones
step readback_cublas_bf16_ub8 1200 rb_ct bf16 "$B" "$out/readback_cublas_bf16_ub8.json" -ub 8
"$py" "$here/compare_readbacks.py" "$out/readback_cublas_bf16_ub8.json" "$out/readback_cublas_bf16.json" > "$out/cublas_bf16_ub8_vs_bf16.json" 2>/dev/null
# the default build with MMQ held to 8-bit activations (on Blackwell it takes FP4 activations for MXFP4 by itself, the
# default read-back's failure), whole batches and micro-batches of 8 (where MMQ is not used: the default build's decode)
rb_mmq() { # mmq-prec bin out extra...
    local p=$1; shift
    GGML_CUDA_MMQ_PREC=$p rb "$@"
}
export -f rb_mmq
step readback_default_mmq_q8     600 rb_mmq q8 "$A" "$out/readback_default_mmq_q8.json"
step readback_default_mmq_q8_ub8 1200 rb_mmq q8 "$A" "$out/readback_default_mmq_q8_ub8.json" -ub 8

# --- speed: prompt reading and decoding on the two settings that pass, and the default build as it is ------------
# llama-bench: one sequence, pp 512 and 2048 in batches of 2048, tg 128, 3 repetitions, JSON in the step's log;
# batched-bench: 512-token prompts and 128 tokens written by 1, 4 and 16 sequences at once, JSONL in the step's log
lb() { # bin extra...
    local bin=$1; shift
    "$bin/llama-bench" -m "$gguf" -ngl 99 -fa 1 -b 2048 -ub 2048 -p 512,2048 -n 128 -r 3 -o json "$@"
}
bb() { # bin extra...
    local bin=$1; shift
    "$bin/llama-batched-bench" -m "$gguf" -ngl 99 -fa on -c 12288 -b 2048 -ub 2048 -npp 512 -ntg 128 -npl 1,4,16 \
        --output-format jsonl "$@"
}
export -f lb bb
step bench_cublas_bf16      900 env GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16 bash -c 'lb "$B"'
step bench_default_mmq_q8   900 env GGML_CUDA_MMQ_PREC=q8 bash -c 'lb "$A"'
step bench_default          900 bash -c 'lb "$A"'
step batched_cublas_bf16    900 env GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16 bash -c 'bb "$B"'
step batched_default_mmq_q8 900 env GGML_CUDA_MMQ_PREC=q8 bash -c 'bb "$A"'
"$py" "$here/compare_readbacks.py" "$out/readback_cublas_bf16.json" "$out/readback_cublas.json" > "$out/cublas_bf16_vs_cublas.json" 2>/dev/null
step answer                 600 "$B/llama-readback" -m "$gguf" --answer "$prompts" -o "$out/answers.json" -n 256 -ngl 99 -c 8192

# the weights as stored, without the lab's MXFP8 rounding: only where the rounding changed a weight
changed=$("$py" -c "import json; print(json.load(open('$out/convert_report.json'))['mxfp8_values_changed'])" 2>/dev/null || echo unknown)
note mxfp8_values_changed "\"$changed\""
if [ "$changed" != "0" ] && [ "$changed" != "unknown" ] && [ "${SKIP_BF16_STORED:-0}" != "1" ]; then
    rm -f "$gguf"
    gguf="$work/nano-bf16-stored.gguf"
    export gguf
    step convert_stored 3000 convert "$gguf" "$out/convert_report_stored.json" NEMOCHONK_NO_MXFP8=1 &&
        step readback_cublas_stored 900 rb "$B" "$out/readback_cublas_stored.json"
fi

note done "true"
cat "$summary"
