#!/usr/bin/env bash
# The tiny random model, end to end: make it in the lab's layout, convert it, read it with the fork and with the
# PyTorch forward, compare every block. Usage:
#   run_tiny.sh WORK_DIR TEKKEN_JSON BUILD_BIN_DIR [variant] [fp8|nofp8] [extra llama-readback args...]
# Needs python with torch, safetensors, mistral_common, transformers and numpy, as PYTHON (default python3).
set -euo pipefail
work=${1:?work dir}; tekken=${2:?tekken.json}; bin=${3:?build bin dir}
variant=${4:-nano}; fp8=${5:-nofp8}; shift $(( $# < 5 ? $# : 5 )) || true
py=${PYTHON:-python3}
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
names=Kcur_pre_fp8,Vcur_pre_fp8,indexer_q_pre_fp8,indexer_k_pre_fp8,attn_norm,shortcut_norm,mixer_out,streams_mixer,ffn_norm,ffn_out,l_out,gdp_q,gdp_k,gdp_conv,gdp_g,gdp_beta,gdp_o,gdp_o_norm,gdp_z,Qcur,Kcur,Vcur,indexer_q,indexer_k,indexer_score,kqv_out,ffn_moe_logits,ffn_routed_in,ffn_moe_out,ffn_routed_out,ffn_shexp,result_norm,result_output,inp_embd
d="$work/$variant-$fp8"
rm -rf "$d"; mkdir -p "$d"
# on a failure, the last lines of every log of this run
trap 'for f in "$d"/*.log; do echo "== $f"; tail -20 "$f"; done' ERR
# shellcheck disable=SC2086
"$py" "$here/make_tiny.py" "$d/ckpt" --tekken "$tekken" --variant "$variant" $([ "$fp8" = nofp8 ] && echo --no-fp8) ${TINY_ARGS:-}
NEMOCHONK_EXPERTS_F32=1 PYTHONPATH="$root/gguf-py" "$py" "$root/convert_hf_to_gguf.py" --mistral-format --mistral-large5 --outtype f32 \
    --outfile "$d/f32.gguf" "$d/ckpt" > "$d/convert.log" 2>&1
"$py" -c "
import json
ids=[1]+[(i*7919)%5000+1000 for i in range(40)]
json.dump({'prompts':[{'id':'a','ids':ids[:6]},{'id':'b','ids':ids[:21]},{'id':'c','ids':ids}]}, open('$d/ids.json','w'))
"
"$bin/llama-readback" -m "$d/f32.gguf" --readback "$d/ids.json" -o "$d/readback.json" -t 8 \
    --dump "$d/fork" --dump-names "$names" "$@" > "$d/readback.log" 2>&1
"$py" "$here/ref_forward.py" "$d/ckpt" "$d/ids.json" "$d/ref" > "$d/ref.log"
# shellcheck disable=SC2086
"$py" "$here/check_tiny.py" "$d/fork" "$d/ref" ${TOL:+--tol $TOL} ${TOL_FOR:-} > "$d/check.txt"; rc=$?
tail -1 "$d/check.txt"
# the negative controls, one a mixer: each wrong variant of the PyTorch side must fail
for neg in decay_every_step attention_scale; do
    "$py" "$here/ref_forward.py" "$d/ckpt" "$d/ids.json" "$d/ref_$neg" --variant-negative "$neg" > /dev/null &&
    "$py" "$here/check_tiny.py" "$d/fork" "$d/ref_$neg" ${TOL:+--tol $TOL} --expect-fail > "$d/check_$neg.txt" &&
        echo "negative control $neg: fails as it must ($(tail -1 "$d/check_$neg.txt"))" ||
        { echo "negative control $neg: PASSED, which it must not"; rc=1; }
done
exit $rc
