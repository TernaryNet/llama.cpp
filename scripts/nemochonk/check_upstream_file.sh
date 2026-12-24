#!/usr/bin/env bash
# Read one of upstream llama.cpp's 'nemochonk' files (a public quant of NemoChonk Nano or Flash) through upstream's own
# engine and through this fork, on the same text, and compare: the fork loads such a file onto its mistral-large5
# graph (src/models/mistral-large5.cpp, ml5_upstream_hparams), and should read it as upstream does where both compute
# the same function. Upstream applies none of the lab's FP8 rounding of K, V and the indexer, so the fork's read is
# made with it off (--override-kv); served, the fork applies it, as for the build's own file.
#
#   check_upstream_file.sh --model FILE.gguf --text TEXT.txt --ours OURS_BIN --upstream UPSTREAM_BIN [--out DIR]
#                          [--ctx 512] [--chunks 16] [--ngl 999] [--env NAME=VALUE ...]
#
# OURS_BIN and UPSTREAM_BIN are the bin directories of the two builds (upstream at ggml-org 3ea58b123, the commit the
# previews' public files were made for). Each --env is put in both engines' environment (the serving setting, e.g.
# GGML_CUDA_MMQ_PREC=q8, which upstream ignores and the fork reads). The first engine writes its logits as the base
# (llama-perplexity --kl-divergence-base); the second is read against them (--kl-divergence). The summary is
# DIR/summary.txt: the KL statistics and the share of positions with the same top token.
set -euo pipefail

model= text= ours= upstream= out=check_upstream ctx=512 chunks=16 ngl=999
envs=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) model=$2; shift 2 ;;
        --text) text=$2; shift 2 ;;
        --ours) ours=$2; shift 2 ;;
        --upstream) upstream=$2; shift 2 ;;
        --out) out=$2; shift 2 ;;
        --ctx) ctx=$2; shift 2 ;;
        --chunks) chunks=$2; shift 2 ;;
        --ngl) ngl=$2; shift 2 ;;
        --env) envs+=("$2"); shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
for v in model text ours upstream; do
    if [[ -z ${!v} ]]; then echo "--$v is required" >&2; exit 2; fi
done
mkdir -p "$out"
common=(-m "$model" -f "$text" -c "$ctx" --chunks "$chunks" -ngl "$ngl")

env "${envs[@]}" LD_LIBRARY_PATH="$upstream" "$upstream/llama-perplexity" "${common[@]}" \
    --kl-divergence-base "$out/base.kld" > "$out/upstream.log" 2>&1
env "${envs[@]}" LD_LIBRARY_PATH="$ours" "$ours/llama-perplexity" "${common[@]}" \
    --kl-divergence-base "$out/base.kld" --kl-divergence \
    --override-kv nemochonk.fp8_kv_cache=bool:false --override-kv nemochonk.fp8_indexer=bool:false \
    > "$out/ours.log" 2>&1

{
    echo "file: $model"
    echo "upstream: $(grep -a 'Final estimate' "$out/upstream.log" || true)"
    grep -a -A14 'KL divergence statistics' "$out/ours.log" || true
    grep -a 'Same top p' "$out/ours.log" || true
} > "$out/summary.txt"
cat "$out/summary.txt"
