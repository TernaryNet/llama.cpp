#!/usr/bin/env bash
# The glm-loop port on a box with one CUDA card, before a GLM-5.4 run pays for calibration and packing: the build,
# the archs test and the backend tests of the ops the GLM-5.4 graph leans on, then a tiny random GLM-5.4 read on the
# card against Transformers' own forward on the CPU, and the fork's ternary types in its experts. Each step is
# logged, timed and limited, and records its exit, seconds and limit in summary.json as it ends; a step that fails
# is recorded and the independent steps after it still run.
#
#   card_check.sh FORK_DIR OUT_DIR WORK_DIR
#
#   FORK_DIR  this repository, checked out at the commit under test
#   OUT_DIR   what is kept: summary.json, logs/<step>.log, the checks' JSON under tiny/ and types/
#   WORK_DIR  scratch: the build, the Python environment, the tiny models (a few GB)
#
# Environment:
#   DEADLINE_S     seconds from the start after which no step starts and a running one is cut (default 3600)
#   JOBS           build parallelism (default nproc)
#   CUDA_ARCH      CMAKE_CUDA_ARCHITECTURES (default 120, the RTX PRO 6000); NVCC the compiler (default
#                  /usr/local/cuda/bin/nvcc, else the one on PATH)
#   TOKENIZER_DIR  the published tokenizer files (tokenizer.json, tokenizer_config.json, chat_template.jinja,
#                  generation_config.json); otherwise fetched from the Hub at the revision below
#   GGML_CUDA=OFF  builds for the CPU and reads and tests there (-b CPU for CUDA0): this script tried on a
#                  machine without a card
#   CARD_SKIP      a regex: the steps whose name it matches are not run (recorded as skipped); a skipped build,
#                  python, tokenizer or tiny_prepare step reuses WORK_DIR's, so that later steps can be run again
#
# The tiny model has the published attention and indexer widths (make_tiny.py --card-shapes: flash attention's 576 /
# 512 case, the CUDA indexer's 128-wide heads), all of it on the card (-ngl 999). Its readings, a step each and for
# the BF16 checkpoint and the MXFP8 one (the published format), are held to these bounds (KL(reference || card) mean
# over the vocabulary, share of positions with the same top token):
#   f32_dense       F32 products (GGML_CUDA_NO_TF32), F32 cache, flash attention off, the indexer's top-k over the
#                   whole sequence: 1e-6, every top. The card's arithmetic of the whole graph, both loop cycles.
#   f32             the same with the converted top-k (8, under the sequences), whole and in ubatches of 64, 7, 1:
#                   1e-6, every top. The CUDA indexer multiplies q and k in F16, so on random weights a failure here
#                   with f32_dense passing is a near tie of the indexer's scores moving a choice, not the graph.
#   fa_dense        f32_dense with flash attention on (F16 inside): 1e-4, 97 % of tops (the CPU's flash attention
#                   reads 1e-6 here).
#   fa              recorded only: with the top-k, near ties move.
#   default_dense   the card as users have it (TF32 products, F16 cache, flash attention on), top-k over the
#                   sequence: 1e-4, 97 % of tops.
#   default         recorded only.
# summary.json's "kl.<variant>_<reading>" holds every comparison's numbers.
set -uo pipefail
fork=$(cd "${1:?fork dir}" && pwd); out=${2:?out dir}; work=${3:?work dir}
mkdir -p "$out/logs" "$work"
out=$(cd "$out" && pwd); work=$(cd "$work" && pwd)
jobs=${JOBS:-$(nproc)}
start=$(date +%s)
deadline=$(( start + ${DEADLINE_S:-3600} ))
summary="$out/summary.json"
echo '{}' > "$summary"
here="$fork/scripts/glm_loop"
dev=CUDA0
[ "${GGML_CUDA:-ON}" = OFF ] && dev=CPU

# Transformers' glm_loop: the pull request that adds GLM-5.4 to Transformers, at the commit the port was checked on
TRANSFORMERS_REPO=https://github.com/huggingface/transformers
TRANSFORMERS_PR=52355
TRANSFORMERS_COMMIT=253bd4a79290501c0b8872347e2ce5a15a237566
# the published tokenizer
GLM_REPO=zai-org/GLM-5.4
GLM_REVISION=e123c583d8cea643b7fec941d9b4b925a4ca4c2b
TOKENIZER_FILES="tokenizer.json tokenizer_config.json chat_template.jinja generation_config.json"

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
    if [ -n "${CARD_SKIP:-}" ] && [[ $name =~ $CARD_SKIP ]]; then
        note "step.$name" '{"exit": "skipped: CARD_SKIP"}'
        echo "=== $name: skipped, CARD_SKIP" >&2
        return 98
    fi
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
note transformers "\"$TRANSFORMERS_REPO pull $TRANSFORMERS_PR at $TRANSFORMERS_COMMIT\""
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader > "$out/logs/cards.txt" 2>/dev/null
note cards "$(python3 -c 'import json,sys; print(json.dumps([l.strip() for l in open(sys.argv[1]) if l.strip()]))' "$out/logs/cards.txt")"
nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
[ -x "$nvcc" ] || nvcc=$(command -v nvcc || echo nvcc)
note nvcc "\"$("$nvcc" --version 2>/dev/null | tail -1)\""
note backend "\"$dev\""
GEN=""; command -v ninja > /dev/null && GEN="Ninja"

# --- the build, with the options the flow's engine stage builds this fork with ----------------------------------
build() { # dir targets
    local dir=$1 targets=$2
    local cuda=(-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-120}" -DCMAKE_CUDA_COMPILER="$nvcc")
    [ "${GGML_CUDA:-ON}" = OFF ] && cuda=(-DGGML_CUDA=OFF)
    local gen=(); [ -n "$GEN" ] && gen=(-G "$GEN")
    cmake -S "$fork" -B "$dir" "${gen[@]}" -DCMAKE_BUILD_TYPE=Release "${cuda[@]}" \
        -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=ON &&
    # shellcheck disable=SC2086
    cmake --build "$dir" -j "$jobs" --target $targets
}

# --- python: the pinned packages (requirements.txt), Transformers from its pull request at the pinned commit -------
py="$work/venv/bin/python"
setup_py() {
    rm -rf "$work/venv" "$work/transformers" &&
    python3 -m venv "$work/venv" &&
    "$py" -m pip install -q --upgrade pip &&
    "$py" -m pip install -q --extra-index-url https://download.pytorch.org/whl/cpu -r "$here/requirements.txt" &&
    mkdir -p "$work/transformers" && cd "$work/transformers" &&
    git init -q && git remote add origin "$TRANSFORMERS_REPO" &&
    { git fetch -q --depth 1 origin "$TRANSFORMERS_COMMIT" ||
      git fetch -q --depth 1 origin "pull/$TRANSFORMERS_PR/head"; } &&
    git checkout -q FETCH_HEAD &&
    [ "$(git rev-parse HEAD)" = "$TRANSFORMERS_COMMIT" ] &&
    "$py" -m pip install -q "$work/transformers" &&
    "$py" -c "import torch, transformers; from transformers import GlmLoopForConditionalGeneration; print(torch.__version__, transformers.__version__)"
}

# --- the published tokenizer files: TOKENIZER_DIR, or the Hub at the pinned revision ------------------------------
tok="$work/tokenizer"
fetch_tokenizer() {
    rm -rf "$tok" && mkdir -p "$tok" || return 1
    for f in $TOKENIZER_FILES; do
        if [ -n "${TOKENIZER_DIR:-}" ]; then
            cp "$TOKENIZER_DIR/$f" "$tok/$f" || return 1
        else
            curl -fsSL --retry 3 --retry-delay 5 -o "$tok/$f" "https://huggingface.co/$GLM_REPO/resolve/$GLM_REVISION/$f" ||
                return 1
        fi
    done
    (cd "$tok" && sha256sum $TOKENIZER_FILES)
}

# --- the tiny model --------------------------------------------------------------------------------------------
# (python as exported text: an exported function cannot hold a here-document followed by more of its list)
# the ids: three short prompts and one of 400, from one seed
IDS_PY='
import json, random, sys
d = sys.argv[1]
r = random.Random(7)
ids = [154822, 154824] + [r.randrange(1000, 150000) for _ in range(398)]
json.dump({"prompts": [{"id": "a", "ids": ids[:6]}, {"id": "b", "ids": ids[:21]}, {"id": "c", "ids": ids[:52]}]},
          open(f"{d}/ids.json", "w"))
json.dump({"prompts": [{"id": "d", "ids": ids}]}, open(f"{d}/ids_long.json", "w"))
'
# one reading's checks, the numbers of each, as one JSON object
KL_PY='
import json, pathlib, sys
o, gate = pathlib.Path(sys.argv[1]), sys.argv[2] == "1"
res = {"gated": gate}
for f in sorted(o.glob("*.json")):
    try:
        d = json.loads(f.read_text())
    except ValueError:
        continue
    res[f.stem] = {k: d.get(k) for k in ("positions", "kl_mean", "kl_max", "same_top", "max_abs_logprob_diff", "pass")}
print(json.dumps(res))
'
# tiny_prepare VARIANT (bf16 | fp8): the checkpoint, its F32 GGUF, the ids (prompts of 6, 21, 52 ids and one of 400,
# past the window cache's 256 cells) and Transformers' readings, with the indexer's top-k and over the whole sequence
tiny_prepare() {
    local v=$1 d="$work/tiny/$1"
    rm -rf "$d" && mkdir -p "$d" &&
    "$py" "$here/make_tiny.py" "$d/ckpt" --tokenizer-dir "$tok" --card-shapes $([ "$v" = fp8 ] && echo --fp8) &&
    PYTHONPATH="$fork/gguf-py" "$py" "$fork/convert_hf_to_gguf.py" --outtype f32 --outfile "$d/f32.gguf" "$d/ckpt" &&
    "$py" -c "$IDS_PY" "$d" &&
    "$py" "$here/ref_forward.py" "$d/ckpt" "$d/ids.json" "$d/ref" &&
    "$py" "$here/ref_forward.py" "$d/ckpt" "$d/ids_long.json" "$d/ref_long" &&
    "$py" "$here/ref_forward.py" "$d/ckpt" "$d/ids.json" "$d/ref_dense" --negative no_topk &&
    "$py" "$here/ref_forward.py" "$d/ckpt" "$d/ids_long.json" "$d/ref_long_dense" --negative no_topk
}

# tiny_read VARIANT NAME TOL MIN_SAME [VAR=VALUE ...] -- [llama-readback args ...]: one reading of the tiny model, its
# checks as OUT_DIR/tiny/VARIANT_NAME/*.json and their numbers as kl.VARIANT_NAME in summary.json. NAME ending in
# _dense: the indexer's top-k over the whole sequence, the short and the long prompts whole; otherwise the converted
# top-k, both whole and the long prompt in ubatches of 64, 7 and 1 (its top 50 and the rest). TOL "record": the
# numbers kept, the exit only for a reading that did not run.
tiny_read() {
    local v=$1 name=$2 tol=$3 same=$4; shift 4
    local envs=()
    while [ $# -gt 0 ] && [ "$1" != -- ]; do envs+=("$1"); shift; done
    [ "${1:-}" = -- ] && shift
    local d="$work/tiny/$v" o="$out/tiny/${v}_$name" r="$work/tiny/$v/read_$name"
    local gate=1
    [ "$tol" = record ] && { gate=0; tol=1e-6; same=1; }
    rm -rf "$o" "$r" && mkdir -p "$o" "$r"
    local common=(-c 1024 -b 512 -ngl 999 -ctk f32 -ctv f32 -fa off)
    local sfx="" topk=()
    case $name in *_dense) sfx=_dense; topk=(--override-kv glm-loop.attention.indexer.top_k=int:1024) ;; esac
    local rc=0 c
    for p in ids ids_long; do
        local ref="$d/ref$sfx"; [ $p = ids_long ] && ref="$d/ref_long$sfx"
        env "${envs[@]}" "$A/llama-readback" -m "$d/f32.gguf" --readback "$d/$p.json" -o "$r/$p.json" "${common[@]}" \
            -ub 512 "${topk[@]}" "$@" --dump "$r/$p" --dump-names result_output > "$r/$p.log" 2>&1 ||
            { echo "the read of $p failed: $(tail -3 "$r/$p.log")"; rc=1; continue; }
        "$py" "$here/check_tiny.py" "$ref" --dump "$r/$p" --kl-tol "$tol" --min-same-top "$same" > "$o/$p.json"
        c=$?; [ $c -ne 0 ] && [ $gate = 1 ] && rc=1
        # the logits are a vocabulary wide: not kept
        rm -rf "${r:?}/$p"
        echo "$p: $(cut -c1-200 "$o/$p.json")"
    done
    if [ -z "$sfx" ]; then
        for ub in 64 7 1; do
            env "${envs[@]}" "$A/llama-readback" -m "$d/f32.gguf" --readback "$d/ids_long.json" -o "$r/ub$ub.json" \
                "${common[@]}" -ub $ub --top 50 "$@" > "$r/ub$ub.log" 2>&1 ||
                { echo "the read in ubatches of $ub failed: $(tail -3 "$r/ub$ub.log")"; rc=1; continue; }
            "$py" "$here/check_tiny.py" "$d/ref_long" --readback "$r/ub$ub.json" --kl-tol "$tol" --min-same-top "$same" \
                > "$o/ids_long_ub$ub.json"
            c=$?; [ $c -ne 0 ] && [ $gate = 1 ] && rc=1
            echo "ub $ub: $(cut -c1-200 "$o/ids_long_ub$ub.json")"
        done
    fi
    note "kl.${v}_$name" "$("$py" -c "$KL_PY" "$o" "$gate")"
    return $rc
}

# what the steps' own bash needs
export fork out work jobs here summary nvcc GEN py tok dev
export TRANSFORMERS_REPO TRANSFORMERS_PR TRANSFORMERS_COMMIT GLM_REPO GLM_REVISION TOKENIZER_FILES IDS_PY KL_PY
export -f note build setup_py fetch_tokenizer tiny_prepare tiny_read

# --- 1. the build --------------------------------------------------------------------------------------------------
step build 2400 build "$work/build" "llama-readback llama-quantize test-llama-archs test-backend-ops" ||
    { [ $? = 98 ] && [ -x "$work/build/bin/llama-readback" ]; } || { note done '"no build"'; cat "$summary"; exit 0; }
A="$work/build/bin"
export A

# --- 2. the archs test and the backend tests of the GLM-5.4 graph's own ops ----------------------------------------
step archs 1200 "$A/test-llama-archs"
step ops_top_k 600 "$A/test-backend-ops" test -b "$dev" -o TOP_K,ARGSORT,TOP_K_MASK
step ops_indexer 600 "$A/test-backend-ops" test -b "$dev" -o LIGHTNING_INDEXER
step ops_rows 600 "$A/test-backend-ops" test -b "$dev" -o GET_ROWS,SET_ROWS,CONCAT,SOFT_MAX
# the fork's ternary types in the experts' product
step ops_mul_mat_id 900 "$A/test-backend-ops" test -b "$dev" -o MUL_MAT_ID -p 'type_a=(t3_1|t3_2|t3_3|t3_4|u9_1|u9_2|u27_1|q8_0|f32|bf16),'
# the latent attention's 576 / 512 case, the second loop cycle's flash attention
step ops_flash_attn 900 "$A/test-backend-ops" test -b "$dev" -o FLASH_ATTN_EXT -p 'hsk=576'

# --- 3. python and the tokenizer -----------------------------------------------------------------------------------
step python 900 setup_py || { [ $? = 98 ] && [ -x "$py" ]; } || { note done '"no python"'; cat "$summary"; exit 0; }
step tokenizer 300 fetch_tokenizer || { [ $? = 98 ] && [ -s "$tok/tokenizer.json" ]; } ||
    { note done '"no tokenizer"'; cat "$summary"; exit 0; }

# --- 4. the tiny model on the card against Transformers ------------------------------------------------------------
for v in bf16 fp8; do
    step "tiny_prepare_$v" 900 tiny_prepare "$v" ||
        { [ $? = 98 ] && [ -s "$work/tiny/$v/ref_long_dense/readback.json" ]; } || continue
    step "tiny_${v}_f32_dense"     600 tiny_read "$v" f32_dense     1e-6   1    GGML_CUDA_NO_TF32=1 --
    step "tiny_${v}_f32"           600 tiny_read "$v" f32           1e-6   1    GGML_CUDA_NO_TF32=1 --
    step "tiny_${v}_fa_dense"      600 tiny_read "$v" fa_dense      1e-4   0.97 GGML_CUDA_NO_TF32=1 -- -fa on
    step "tiny_${v}_fa"            600 tiny_read "$v" fa            record 0    GGML_CUDA_NO_TF32=1 -- -fa on
    step "tiny_${v}_default_dense" 600 tiny_read "$v" default_dense 1e-4   0.97 -- -ctk f16 -ctv f16 -fa on
    step "tiny_${v}_default"       600 tiny_read "$v" default       record 0    -- -ctk f16 -ctv f16 -fa on
done

# --- 5. the fork's ternary types in the experts, on the card (run_types.sh) ------------------------------------------
step types 1200 env PYTHON="$py" RB_ARGS="-ngl 999" GGML_CUDA_NO_TF32=1 "$here/run_types.sh" "$work" "$tok" "$A"
if mkdir -p "$out/types" && cp "$work"/types/check_*.json "$out/types/" 2>/dev/null; then
    note types "$(python3 - "$out/types" <<'EOF'
import json, pathlib, sys
res = {}
for f in sorted(pathlib.Path(sys.argv[1]).glob("check_*.json")):
    try:
        d = json.loads(f.read_text())
    except ValueError:
        continue
    res[f.stem.removeprefix("check_")] = {k: d.get(k) for k in ("kl_mean", "kl_max", "same_top")}
print(json.dumps(res))
EOF
)"
fi

note done "true"
cat "$summary"
