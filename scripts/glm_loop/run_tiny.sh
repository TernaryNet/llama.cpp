#!/usr/bin/env bash
# The tiny random GLM-5.4 model, end to end: make it in the lab's layout, convert it, read it with the fork and with
# Transformers' own forward, compare every position. Usage:
#   run_tiny.sh WORK_DIR TOKENIZER_DIR BUILD_BIN_DIR [bf16|fp8]
# TOKENIZER_DIR holds the published tokenizer.json, tokenizer_config.json, chat_template.jinja and
# generation_config.json. Needs python with torch, safetensors, numpy, tokenizers and a transformers with glm_loop
# (at the time of writing only in the pull request that adds GLM-5.4 to Transformers, #52355), as PYTHON (default
# python3).
#
# The fork reads with an F32 cache and flash attention off, the reference's precision: with an F16 cache, or with
# the CPU's flash attention, the attention's output is rounded to about 1e-4 of its scale, and on random weights that
# moves a few of the indexer's choices at near ties.
set -euo pipefail
work=${1:?work dir}; tok=${2:?tokenizer dir}; bin=${3:?build bin dir}
variant=${4:-bf16}
py=${PYTHON:-python3}
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
d="$work/$variant"
rm -rf "$d"; mkdir -p "$d"
trap 'for f in "$d"/*.log; do echo "== $f"; tail -20 "$f"; done' ERR

"$py" "$here/make_tiny.py" "$d/ckpt" --tokenizer-dir "$tok" $([ "$variant" = fp8 ] && echo --fp8)
PYTHONPATH="$root/gguf-py" "$py" "$root/convert_hf_to_gguf.py" --outtype f32 --outfile "$d/f32.gguf" "$d/ckpt" \
    > "$d/convert.log" 2>&1

# three short prompts (shorter than the window, than the top-k, and longer than both) and one of 400 ids, past the
# window cache's 256 cells, read in ubatches of 1, 7 and 64 as well as whole
"$py" - "$d" <<'EOF'
import json, random, sys
d = sys.argv[1]
r = random.Random(7)
ids = [154822, 154824] + [r.randrange(1000, 150000) for _ in range(398)]
json.dump({"prompts": [{"id": "a", "ids": ids[:6]}, {"id": "b", "ids": ids[:21]}, {"id": "c", "ids": ids[:52]}]},
          open(f"{d}/ids.json", "w"))
json.dump({"prompts": [{"id": "d", "ids": ids}]}, open(f"{d}/ids_long.json", "w"))
EOF

common=(-t 8 -c 1024 -b 512 -ctk f32 -ctv f32 -fa off)
"$bin/llama-readback" -m "$d/f32.gguf" --readback "$d/ids.json" -o "$d/fork.json" "${common[@]}" -ub 512 \
    --dump "$d/fork" --dump-names result_output > "$d/fork.log" 2>&1
"$bin/llama-readback" -m "$d/f32.gguf" --readback "$d/ids_long.json" -o "$d/fork_long.json" "${common[@]}" -ub 512 \
    --dump "$d/fork_long" --dump-names result_output > "$d/fork_long.log" 2>&1
for ub in 64 7 1; do
    "$bin/llama-readback" -m "$d/f32.gguf" --readback "$d/ids_long.json" -o "$d/fork_long_ub$ub.json" --top 50 \
        "${common[@]}" -ub $ub > "$d/fork_long_ub$ub.log" 2>&1
done

"$py" "$here/ref_forward.py" "$d/ckpt" "$d/ids.json" "$d/ref" > "$d/ref.log" 2>&1
"$py" "$here/ref_forward.py" "$d/ckpt" "$d/ids_long.json" "$d/ref_long" > "$d/ref_long.log" 2>&1

rc=0
check() { "$py" "$here/check_tiny.py" "$@" || rc=1; }
check "$d/ref" --dump "$d/fork" | tee "$d/check.txt"
check "$d/ref_long" --dump "$d/fork_long" | tee -a "$d/check.txt"
for ub in 64 7 1; do
    check "$d/ref_long" --readback "$d/fork_long_ub$ub.json" | tee -a "$d/check.txt"
done

# the negative controls: each wrong variant of the reference must fail
for neg in no_damp full_window gate_swap no_topk; do
    "$py" "$here/ref_forward.py" "$d/ckpt" "$d/ids.json" "$d/ref_$neg" --negative "$neg" > "$d/ref_$neg.log" 2>&1
    if "$py" "$here/check_tiny.py" "$d/ref_$neg" --dump "$d/fork" --expect-fail > "$d/check_$neg.txt"; then
        echo "negative control $neg: fails as it must ($(cut -c1-120 "$d/check_$neg.txt"))"
    else
        echo "negative control $neg: PASSED, which it must not"; rc=1
    fi
done
exit $rc
