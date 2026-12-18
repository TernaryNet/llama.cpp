#!/usr/bin/env bash
# The NemoChonk port on a box with a CUDA card, everything in one pass, each step logged and timed, the cheap steps
# first. A step that fails is recorded and the independent steps after it still run.
#
#   gpu_run.sh FORK_DIR MODEL_DIR READBACK_JSON PROMPTS_JSON OUT_DIR WORK_DIR
#
#   FORK_DIR       this repository, checked out at the commit under test
#   MODEL_DIR      the checkpoint in the lab's layout (params.json, consolidated-*.safetensors and index, tekken.json)
#   READBACK_JSON  a read-back of the reference: {"prompts": [{"id", "ids", "read", ...}]}; only the ids are read
#   PROMPTS_JSON   the prompts the reference read, {"prompts": [{"id", "text"} | {"id", "messages"}]}
#   OUT_DIR        what is kept: the port's read-backs, the checks' outputs, logs and summary.json
#   WORK_DIR       scratch: builds, the Python environment, the GGUFs (about 2x the checkpoint's size)
#
# Environment: JOBS (build parallelism, default nproc), SKIP_BF16_STORED=1 to skip the read-back of the weights as
# stored (only made when the MXFP8 rounding changed any weight), MODE=answer for a model with no reference (Flash):
# one build, the converter, the GGUF's metadata, the prompts' ids and a greedy answer to each prompt, over every card
# (READBACK_JSON is then not read), with ANSWER_ARGS for placement (default "-fit on").
set -uo pipefail
fork=$(cd "${1:?fork dir}" && pwd); model=$(cd "${2:?model dir}" && pwd); refrb=${3:?readback.json}
prompts=${4:?prompts.json}; out=${5:?out dir}; work=${6:?work dir}
mkdir -p "$out/logs" "$work"
out=$(cd "$out" && pwd); work=$(cd "$work" && pwd)
jobs=${JOBS:-$(nproc)}
summary="$out/summary.json"
echo '{}' > "$summary"
here="$fork/scripts/nemochonk"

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

step() { # name command...
    local name=$1; shift
    local t0=$(date +%s)
    echo "=== $name: $*" >&2
    "$@" > "$out/logs/$name.log" 2>&1
    local rc=$?
    local t1=$(date +%s)
    note "step.$name" "{\"exit\": $rc, \"seconds\": $((t1 - t0))}"
    echo "=== $name: exit $rc in $((t1 - t0)) s" >&2
    return $rc
}

note fork_commit "\"$(git -C "$fork" rev-parse HEAD)\""
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader > "$out/logs/cards.txt" 2>&1
note cards "\"$(head -1 "$out/logs/cards.txt")\""
note nvcc "\"$(nvcc --version 2>/dev/null | tail -1)\""

# --- python: the converter's and the checks' packages, pinned ---------------------------------------------------
py="$work/venv/bin/python"
setup_py() {
    python3 -m venv "$work/venv" &&
    "$py" -m pip install -q --upgrade pip &&
    "$py" -m pip install -q --index-url https://download.pytorch.org/whl/cpu "torch==2.10.0" &&
    "$py" -m pip install -q "numpy==2.3.5" "safetensors==0.7.0" "sentencepiece==0.2.1" "mistral_common==2.0.0rc1" \
        "transformers==5.27.1" "pyyaml" "tqdm" "requests"
}
step python setup_py

mode=${MODE:-reference}
note mode "\"$mode\""

if [ "$mode" = answer ]; then
    build() {
        cmake -S "$fork" -B "$work/build-default" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native \
            -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF &&
        cmake --build "$work/build-default" -j "$jobs" --target llama-readback
    }
    step build_default build
    A="$work/build-default/bin"
    gguf="$work/model-bf16.gguf"
    step convert env NEMOCHONK_REPORT="$out/convert_report.json" PYTHONPATH="$fork/gguf-py" \
        "$py" "$fork/convert_hf_to_gguf.py" --mistral-format --outtype bf16 --outfile "$gguf" "$model"
    ls -l "$gguf" > "$out/logs/gguf_size.txt" 2>&1
    step tokenize "$A/llama-readback" -m "$gguf" --tokenize "$prompts" -o "$out/fork_prompt_ids.json"
    # shellcheck disable=SC2086
    step answer "$A/llama-readback" -m "$gguf" --answer "$prompts" -o "$out/answers.json" -n 256 -ngl 99 -c 8192 ${ANSWER_ARGS:--fit on}
    nvidia-smi > "$out/logs/cards_after.txt" 2>&1
    note done "true"
    cat "$summary"
    exit 0
fi

# --- builds: the default CUDA path, and one that never takes the 8-bit-activation kernels (cuBLAS, F16) ---------
build() { # dir extra-cmake-args...
    local dir=$1; shift
    cmake -S "$fork" -B "$dir" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native \
        -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=ON "$@" &&
    cmake --build "$dir" -j "$jobs" --target llama-readback test-backend-ops test-llama-archs
}
step build_default build "$work/build-default"
step build_cublas  build "$work/build-cublas" -DGGML_CUDA_FORCE_CUBLAS=ON
A="$work/build-default/bin"; B="$work/build-cublas/bin"

# --- the fork's tests on the card against the CPU ---------------------------------------------------------------
for op in FP8_ROUND GATED_DELTA_NET LIGHTNING_INDEXER TOP_K_MASK TOP_K ARGSORT SSM_CONV MUL_MAT_ID SOFTPLUS PAD CONCAT RMS_NORM NORM SET_ROWS GET_ROWS; do
    step "backend_ops_$op" "$A/test-backend-ops" -b CUDA0 -o "$op"
done
step archs "$A/test-llama-archs" -a mistral-large5

# --- the tiny random model: every block against PyTorch on the card, and the card against the CPU --------------
tiny="$work/tiny"
tiny_run() {
    rm -rf "$tiny" && mkdir -p "$tiny" &&
    "$py" "$here/make_tiny.py" "$tiny/ckpt" --tekken "$model/tekken.json" &&
    PYTHONPATH="$fork/gguf-py" "$py" "$fork/convert_hf_to_gguf.py" --mistral-format --outtype bf16 \
        --outfile "$tiny/bf16.gguf" "$tiny/ckpt" &&
    "$py" -c "
import json
ids=[1]+[(i*7919)%5000+1000 for i in range(60)]
json.dump({'prompts':[{'id':'a','ids':ids[:9]},{'id':'b','ids':ids}]}, open('$tiny/ids.json','w'))" &&
    "$A/llama-readback" -m "$tiny/bf16.gguf" --readback "$tiny/ids.json" -o "$out/tiny_cuda.json" -ngl 99 &&
    "$A/llama-readback" -m "$tiny/bf16.gguf" --readback "$tiny/ids.json" -o "$out/tiny_cpu.json" -ngl 0 --device none &&
    "$B/llama-readback" -m "$tiny/bf16.gguf" --readback "$tiny/ids.json" -o "$out/tiny_cuda_cublas.json" -ngl 99 &&
    "$A/llama-readback" -m "$tiny/bf16.gguf" --readback "$tiny/ids.json" -o "$out/tiny_cuda_c8192.json" -ngl 99 -c 8192 &&
    "$A/llama-readback" -m "$tiny/bf16.gguf" --readback "$tiny/ids.json" -o "$out/tiny_cuda_nofa.json" -ngl 99 -fa off &&
    for v in cuda cuda_cublas cuda_c8192 cuda_nofa; do
        "$py" "$here/compare_readbacks.py" "$out/tiny_cpu.json" "$out/tiny_$v.json" > "$out/tiny_cpu_vs_$v.json"
    done
}
step tiny tiny_run
step tiny_f32_blocks env PYTHON="$py" TOL=3e-3 "$here/run_tiny.sh" "$work/tiny_f32" "$model/tekken.json" "$A" nano fp8 -ngl 99

# --- the converter on the real checkpoint -----------------------------------------------------------------------
gguf="$work/nano-bf16.gguf"
step convert env NEMOCHONK_REPORT="$out/convert_report.json" PYTHONPATH="$fork/gguf-py" \
    "$py" "$fork/convert_hf_to_gguf.py" --mistral-format --outtype bf16 --outfile "$gguf" "$model"
ls -l "$gguf" > "$out/logs/gguf_size.txt" 2>&1
step experts "$py" "$here/check_experts.py" "$model" "$gguf"
tail -1 "$out/logs/experts.log" > "$out/experts.json" 2>/dev/null

# the metadata of the GGUF beside params.json
step gguf_kv env PYTHONPATH="$fork/gguf-py" "$py" -c "
import json, gguf
r = gguf.GGUFReader('$gguf')
kv = {}
for k, f in r.fields.items():
    if k.startswith('tokenizer.ggml.') and k not in ('tokenizer.ggml.pre', 'tokenizer.ggml.model', 'tokenizer.ggml.bos_token_id', 'tokenizer.ggml.eos_token_id'):
        continue
    v = f.contents()
    kv[k] = v if not isinstance(v, (bytes, bytearray)) else str(v)
json.dump(kv, open('$out/gguf_kv.json', 'w'), indent=1, default=str)
print(len(kv), 'keys;', len(r.tensors), 'tensors')
"

# --- the tokenizer: the reference's prompts to ids, against the ids the reference read --------------------------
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
step tokenizer tok_check

# --- the read-backs of the reference's sequences ----------------------------------------------------------------
rb() { # bin out extra...
    local bin=$1 o=$2; shift 2
    "$bin/llama-readback" -m "$gguf" --readback "$refrb" -o "$o" -ngl 99 -c 8192 -b 8192 -ub 2048 "$@"
}
step readback_cublas         rb "$B" "$out/readback_cublas.json"
step readback_default        rb "$A" "$out/readback_default.json"
step readback_cublas_dense   rb "$B" "$out/readback_cublas_dense.json" --override-kv mistral-large5.attention.indexer.top_k=int:0
step readback_cublas_ub8192  rb "$B" "$out/readback_cublas_ub8192.json" -ub 8192
step readback_cublas_nofa    rb "$B" "$out/readback_cublas_nofa.json" -fa off
step answer "$B/llama-readback" -m "$gguf" --answer "$prompts" -o "$out/answers.json" -n 256 -ngl 99 -c 8192

# the weights as stored, without the lab's MXFP8 rounding: only where the rounding changed a weight
changed=$("$py" -c "import json; print(json.load(open('$out/convert_report.json'))['mxfp8_values_changed'])" 2>/dev/null || echo unknown)
note mxfp8_values_changed "\"$changed\""
if [ "$changed" != "0" ] && [ "${SKIP_BF16_STORED:-0}" != "1" ]; then
    gguf2="$work/nano-bf16-stored.gguf"
    rm -f "$gguf"
    step convert_stored env NEMOCHONK_NO_MXFP8=1 NEMOCHONK_REPORT="$out/convert_report_stored.json" PYTHONPATH="$fork/gguf-py" \
        "$py" "$fork/convert_hf_to_gguf.py" --mistral-format --outtype bf16 --outfile "$gguf2" "$model"
    gguf=$gguf2
    step readback_cublas_stored rb "$B" "$out/readback_cublas_stored.json"
fi

note done "true"
cat "$summary"
