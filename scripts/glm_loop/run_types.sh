#!/usr/bin/env bash
# The fork's ternary types in a GLM-5.4 graph on the CPU: a wide tiny model whose routed experts are ternary (a scale
# a block of 128 times -1, 0 or 1), its experts quantised by llama-quantize to each type (everything else F32), each
# file read back against Transformers' forward. Usage:
#   run_types.sh WORK_DIR TOKENIZER_DIR BUILD_BIN_DIR [types...]
# Needs the same python as run_tiny.sh, as PYTHON. T3_2 takes rows of 512 and the wide model's experts are 256 wide.
# RB_ARGS: more llama-readback arguments, after this script's own (-ngl 999 to read on a card). Each check's JSON
# line is kept as WORK_DIR/types/check_<type>.json and check_dense_<type>.json.
#
# The exact types (T3_1, T3_3, U9_1, U27_1) hold these experts without loss and T3_4 and U9_2 on their fixed scale
# grid; the CPU kernels quantise the activations to 8 bits, so the experts' output differs from the F32 file's by about
# 1e-2 of its scale, which the tiny random model amplifies: the read-backs are not expected to pass check_tiny's
# tolerance, the F32 file's is. With the indexer's top-k over the whole sequence (the second reading) the indexer's
# choices are out of it.
set -euo pipefail
work=${1:?work dir}; tok=${2:?tokenizer dir}; bin=${3:?build bin dir}
shift 3
types=("$@"); [ ${#types[@]} -gt 0 ] || types=(t3_1 t3_3 t3_4 u9_1 u9_2 u27_1)
py=${PYTHON:-python3}
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
d="$work/types"
rm -rf "$d"; mkdir -p "$d"

"$py" "$here/make_tiny.py" "$d/ckpt" --tokenizer-dir "$tok" --wide --ternary-experts
PYTHONPATH="$root/gguf-py" "$py" "$root/convert_hf_to_gguf.py" --outtype f32 --outfile "$d/f32.gguf" "$d/ckpt" \
    > "$d/convert.log" 2>&1
"$py" - "$d" <<'EOF'
import json, random, sys
r = random.Random(7)
ids = [154822, 154824] + [r.randrange(1000, 150000) for _ in range(50)]
json.dump({"prompts": [{"id": "a", "ids": ids[:6]}, {"id": "b", "ids": ids[:21]}, {"id": "c", "ids": ids}]},
          open(f"{sys.argv[1]}/ids.json", "w"))
EOF
"$py" "$here/ref_forward.py" "$d/ckpt" "$d/ids.json" "$d/ref" > "$d/ref.log" 2>&1
"$py" "$here/ref_forward.py" "$d/ckpt" "$d/ids.json" "$d/ref_dense" --negative no_topk > "$d/ref_dense.log" 2>&1

for ty in "${types[@]}"; do
    "$bin/llama-quantize" --tensor-type "ffn_(gate|up|down)_exps=$ty" \
        --tensor-type "attn|ffn_(gate|up|down)(_shexp)?\.|ffn_gate_inp|indexer=f32" \
        --output-tensor-type f32 --token-embedding-type f32 "$d/f32.gguf" "$d/$ty.gguf" Q8_0 8 > "$d/quantize_$ty.log" 2>&1
done
# shellcheck disable=SC2206
common=(-t 8 -c 1024 -b 512 -ub 512 -ctk f32 -ctv f32 -fa off ${RB_ARGS:-})
for g in f32 "${types[@]}"; do
    "$bin/llama-readback" -m "$d/$g.gguf" --readback "$d/ids.json" -o "$d/fork_$g.json" "${common[@]}" \
        --dump "$d/fork_$g" --dump-names result_output > "$d/fork_$g.log" 2>&1
    "$bin/llama-readback" -m "$d/$g.gguf" --readback "$d/ids.json" -o "$d/fork_dense_$g.json" "${common[@]}" \
        --override-kv glm-loop.attention.indexer.top_k=int:1024 \
        --dump "$d/fork_dense_$g" --dump-names result_output > "$d/fork_dense_$g.log" 2>&1
    "$py" "$here/check_tiny.py" "$d/ref" --dump "$d/fork_$g" > "$d/check_$g.json" || true
    "$py" "$here/check_tiny.py" "$d/ref_dense" --dump "$d/fork_dense_$g" > "$d/check_dense_$g.json" || true
    rm -rf "${d:?}/fork_$g" "${d:?}/fork_dense_$g"
    echo "$g: $(cut -c1-160 "$d/check_$g.json")"
    echo "$g, no top-k: $(cut -c1-160 "$d/check_dense_$g.json")"
done
