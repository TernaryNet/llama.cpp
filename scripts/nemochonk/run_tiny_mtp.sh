#!/usr/bin/env bash
# The tiny random model with its draft layer, end to end: make it in the lab's layout with the mtp block, convert it,
# read it with the fork (the text path and the draft layer: its catch-up over every position and three draft steps)
# and with the PyTorch forwards (ref_forward.py, ref_mtp.py), compare every block of both. Usage:
#   run_tiny_mtp.sh WORK_DIR TEKKEN_JSON BUILD_BIN_DIR [variant] [fp8|nofp8] [extra llama-readback args...]
# Needs python with torch, safetensors, mistral_common, transformers and numpy, as PYTHON (default python3).
# TINY_ARGS go to make_tiny.py (e.g. "--experts 2"), TOL / TOL_FOR to check_tiny.py.
set -euo pipefail
work=${1:?work dir}; tekken=${2:?tekken.json}; bin=${3:?build bin dir}
variant=${4:-nano}; fp8=${5:-nofp8}; shift $(( $# < 5 ? $# : 5 )) || true
py=${PYTHON:-python3}
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
names=Kcur_pre_fp8,Vcur_pre_fp8,indexer_q_pre_fp8,indexer_k_pre_fp8,attn_norm,shortcut_norm,mixer_out,streams_mixer,ffn_norm,ffn_out,l_out,gdp_q,gdp_k,gdp_conv,gdp_g,gdp_beta,gdp_o,gdp_o_norm,gdp_z,Qcur,Kcur,Vcur,indexer_q,indexer_k,indexer_score,kqv_out,ffn_moe_logits,ffn_routed_in,ffn_moe_out,ffn_routed_out,ffn_shexp,result_norm,result_output,inp_embd,mtp_enorm,mtp_hnorm,mtp_eh_proj,mtp_attn_residual
d="$work/$variant-$fp8-mtp"
rm -rf "$d"; mkdir -p "$d"
# on a failure, the last lines of every log of this run
trap 'for f in "$d"/*.log; do echo "== $f"; tail -20 "$f"; done' ERR
# shellcheck disable=SC2086
"$py" "$here/make_tiny.py" "$d/ckpt" --tekken "$tekken" --variant "$variant" --draft $([ "$fp8" = nofp8 ] && echo --no-fp8) ${TINY_ARGS:-}
NEMOCHONK_EXPERTS_F32=1 NEMOCHONK_REPORT="$d/convert_report.json" PYTHONPATH="$root/gguf-py" "$py" "$root/convert_hf_to_gguf.py" \
    --mistral-format --outtype f32 --outfile "$d/f32.gguf" "$d/ckpt" > "$d/convert.log" 2>&1
# three prompts longer than the indexer's top-k, each with three draft ids
"$py" -c "
import json
ids=[1]+[(i*7919)%5000+1000 for i in range(40)]
ch=lambda n: [(n*131+j*977)%5000+1000 for j in range(3)]
json.dump({'prompts':[{'id':'a','ids':ids[:6],'chain':ch(6)},{'id':'b','ids':ids[:21],'chain':ch(21)},
                      {'id':'c','ids':ids,'chain':ch(41)}]}, open('$d/ids.json','w'))
"
"$bin/llama-readback" -m "$d/f32.gguf" --readback "$d/ids.json" -o "$d/readback.json" --mtp 3 -t 8 \
    --dump "$d/fork" --dump-names "$names" "$@" > "$d/readback.log" 2>&1
"$py" "$here/ref_forward.py" "$d/ckpt" "$d/ids.json" "$d/ref" > "$d/ref.log"
"$py" "$here/ref_mtp.py" "$d/ckpt" "$d/ids.json" "$d/ref" >> "$d/ref.log"
rc=0
# shellcheck disable=SC2086
"$py" "$here/check_tiny.py" "$d/fork" "$d/ref" ${TOL:+--tol $TOL} ${TOL_FOR:-} > "$d/check.txt" || rc=$?
grep -c ' ok$' "$d/check.txt" | sed 's/^/tensors within the tolerance: /'
grep -E 'FAIL|not in|differ|size' "$d/check.txt" || true
tail -1 "$d/check.txt"
# the negative controls of the draft layer: each wrong variant of the PyTorch side must fail
negs="concat_order"
grep -q '"shortcut_moe": true' "$d/ckpt/params.json" && negs="$negs shortcut_from_ffn_norm"
for neg in $negs; do
    rm -rf "$d/ref_$neg"; mkdir -p "$d/ref_$neg"
    "$py" "$here/ref_mtp.py" "$d/ckpt" "$d/ids.json" "$d/ref_$neg" --variant-negative "$neg" > /dev/null &&
    "$py" "$here/check_tiny.py" "$d/fork" "$d/ref_$neg" ${TOL:+--tol $TOL} --expect-fail > "$d/check_$neg.txt" &&
        echo "negative control $neg: fails as it must ($(tail -1 "$d/check_$neg.txt"))" ||
        { echo "negative control $neg: PASSED, which it must not"; rc=1; }
done
exit $rc
