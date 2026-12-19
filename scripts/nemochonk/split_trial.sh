#!/usr/bin/env bash
# Where the gap between this fork and upstream llama.cpp on a public 'nemochonk' file comes from. upstream_trial.sh read
# the file on a card with both engines: this fork, FP8 rounding off, against upstream's base gave a mean KLD of 2.6e-3
# and the same top token at 97.9 % of positions. A graph that computes upstream's function would be expected at a few
# 1e-4 and 99 % or better. Same file, text, builds and settings; every read is llama-perplexity's KL divergence
# against a base:
#
#   graph   this fork on the CPU against upstream on the CPU. For every type in the file, the two trees' CPU dot
#           products and activation quantisers are the same code (--no-repack keeps the CPU on them), so what is
#           left is the graph.
#   floor   upstream on the card against upstream on the CPU: what upstream's own card kernels move.
#   card    this fork on the card against upstream on the CPU, as served; with every fusion switch of this fork off
#           (plain); with the chunked delta-rule MMA kernel off; with the expert stacks' tiered launches off.
#   r1      this fork on the card against upstream on the card (upstream_trial.sh's read, at this trial's chunks), as
#           served and plain.
#
# Each at ctx 512, 4 chunks, where the indexer (top 2048 tokens) keeps every token. The graph, floor and served card
# reads are repeated at ctx 4096, 2 chunks: the scored positions, 2048-4095, are where the indexer drops tokens.
# This fork reads with its FP8 rounding of K, V and the indexer off (upstream applies none). The numbers are in
# kl.json; the trial judges nothing.
#
#   split_trial.sh FORK_DIR OUT_DIR WORK_DIR
#
#   FORK_DIR   this repository, checked out at the commit under test
#   OUT_DIR    what is kept: kl.json, reads/ (each read's log), logs/, summary.json
#   WORK_DIR   scratch: both builds, the file (about 27 GB) and the bases
#
# Environment: as upstream_trial.sh (DEADLINE_S, default 10800 here; JOBS, CUDA_ARCH, NVCC, GGML_CUDA, TRIAL_MODEL,
# TRIAL_HF_FILE, TRIAL_HF_REVISION), and TRIAL_CTX / TRIAL_LONG_CTX in place of 512 / 4096 for a small model on a desk.
set -uo pipefail
TRIAL_MODEL=${TRIAL_MODEL:-}; GGML_CUDA=${GGML_CUDA:-ON}
fork=$(cd "${1:?fork dir}" && pwd); out=${2:?out dir}; work=${3:?work dir}
mkdir -p "$out/logs" "$out/reads" "$work/bases"
out=$(cd "$out" && pwd); work=$(cd "$work" && pwd)
jobs=${JOBS:-$(nproc)}
start=$(date +%s)
deadline=$(( start + ${DEADLINE_S:-10800} ))
summary="$out/summary.json"
echo '{}' > "$summary"
here="$fork/scripts/nemochonk"
# shellcheck source=trial_common.sh
. "$here/trial_common.sh"
trial_header

short=${TRIAL_CTX:-512}
long=${TRIAL_LONG_CTX:-4096}
# every switch of this fork's own CUDA kernels and fusions, off (GGML_CUDA_TIER=0: the expert stacks' separate
# launches). TF32 stays as it is: upstream's cuBLAS handles use it too.
PLAIN="GGML_CUDA_NO_CONCAT_GATHER0=1 GGML_CUDA_NO_CONV_REPLAY=1 GGML_CUDA_NO_CONV_STEP=1 GGML_CUDA_NO_CONV_STEP_NORM=1
GGML_CUDA_NO_FWHT_IN_PLACE=1 GGML_CUDA_NO_GDN_GATES=1 GGML_CUDA_NO_GDN_MMA=1 GGML_CUDA_NO_GDN_MMA_HOPPER=1
GGML_CUDA_NO_GET_ROWS3=1 GGML_CUDA_NO_HC_MIX=1 GGML_CUDA_NO_HC_MIX_ROT=1 GGML_CUDA_NO_HC_POST_NORM=1
GGML_CUDA_NO_MMVQ_ONE_PASS=1 GGML_CUDA_NO_MMVQ_ROWS=1 GGML_CUDA_NO_MMVQ_ROWS_COLS=1 GGML_CUDA_NO_MMVQ_ROWS_MOE=1
GGML_CUDA_NO_Q8_1_CACHE=1 GGML_CUDA_NO_REDUCTION_TAIL=1 GGML_CUDA_NO_RMS_MUL_SILU=1 GGML_CUDA_NO_RMS_MUL_SILU_FWHT=1
GGML_CUDA_NO_SHEXP_TAIL=1 GGML_CUDA_NO_SIDE_STREAM=1 GGML_CUDA_NO_TIER_GEN=1 GGML_CUDA_NO_TIER_SINGLE=1 GGML_CUDA_TIER=0"

# read ENGINE WHERE CTX CHUNKS BASE MODE [NAME=VALUE ...]: one llama-perplexity run of ENGINE (ours, upstream) on the
# CPU or the card, writing the base logits (MODE base) or reading against them (MODE read)
read_kl() {
    local engine=$1 where=$2 ctx=$3 chunks=$4 base=$5 mode=$6; shift 6
    local bin="$work/build-$engine/bin"
    local args=(-m "$work/model.gguf" -f "$fork/docs/build.md" -c "$ctx" --chunks "$chunks" --kl-divergence-base "$base")
    [ "$mode" = read ] && args+=(--kl-divergence)
    if [ "$where" = cpu ]; then
        args+=(--device none -ngl 0 --no-op-offload --no-repack)
    else
        args+=(-ngl 999)
    fi
    [ "$engine" = ours ] && args+=(--override-kv nemochonk.fp8_kv_cache=bool:false,nemochonk.fp8_indexer=bool:false)
    env GGML_CUDA_MMQ_PREC=q8 "$@" LD_LIBRARY_PATH="$bin" "$bin/llama-perplexity" "${args[@]}"
}

# arm NAME LIMIT ENGINE WHERE CTX CHUNKS BASE MODE [NAME=VALUE ...]: a read as a step, its log kept in reads/
arm() {
    local name=$1 limit=$2; shift 2
    step "$name" "$limit" read_kl "$@"
    local rc=$?
    cp "$out/logs/$name.log" "$out/reads/$name.log" 2> /dev/null
    return $rc
}

export fork out work jobs here summary nvcc GEN TRIAL_MODEL GGML_CUDA UPSTREAM_REPO UPSTREAM_COMMIT HF_REPO HF_REVISION HF_FILE
export -f note build fetch_upstream download read_kl

step build_ours 2400 build "$fork" "$work/build-ours" llama-perplexity || { note done '"no build of ours"'; cat "$summary"; exit 0; }
step fetch_upstream 600 fetch_upstream || { note done '"no upstream source"'; cat "$summary"; exit 0; }
step build_upstream 2400 build "$work/upstream" "$work/build-upstream" llama-perplexity || { note done '"no build of upstream"'; cat "$summary"; exit 0; }
step download 2400 download || { note done '"no file"'; cat "$summary"; exit 0; }

b=$work/bases
# ctx 512: upstream on the CPU is the base of every read but r1's
if arm s_upstream_cpu 2400 upstream cpu "$short" 4 "$b/s_cpu.kld" base; then
    arm s_graph 2400 ours cpu "$short" 4 "$b/s_cpu.kld" read
    arm s_floor 900 upstream card "$short" 4 "$b/s_cpu.kld" read
    arm s_card 900 ours card "$short" 4 "$b/s_cpu.kld" read
    # shellcheck disable=SC2086
    arm s_card_plain 900 ours card "$short" 4 "$b/s_cpu.kld" read $PLAIN
    arm s_card_no_gdn_mma 900 ours card "$short" 4 "$b/s_cpu.kld" read GGML_CUDA_NO_GDN_MMA=1
    arm s_card_tier0 900 ours card "$short" 4 "$b/s_cpu.kld" read GGML_CUDA_TIER=0
fi
# r1's read at these chunks: upstream on the card is the base
if arm s_upstream_card 900 upstream card "$short" 4 "$b/s_card.kld" base; then
    arm s_r1 900 ours card "$short" 4 "$b/s_card.kld" read
    # shellcheck disable=SC2086
    arm s_r1_plain 900 ours card "$short" 4 "$b/s_card.kld" read $PLAIN
fi
# ctx 4096: the indexer drops tokens
if arm l_upstream_cpu 3600 upstream cpu "$long" 2 "$b/l_cpu.kld" base; then
    arm l_graph 3600 ours cpu "$long" 2 "$b/l_cpu.kld" read
    arm l_floor 900 upstream card "$long" 2 "$b/l_cpu.kld" read
    arm l_card 900 ours card "$long" 2 "$b/l_cpu.kld" read
fi

r=$out/reads
kl_stats s_upstream_cpu="$r/s_upstream_cpu.log" s_graph="$r/s_graph.log" s_floor="$r/s_floor.log" \
    s_card="$r/s_card.log" s_card_plain="$r/s_card_plain.log" s_card_no_gdn_mma="$r/s_card_no_gdn_mma.log" \
    s_card_tier0="$r/s_card_tier0.log" s_upstream_card="$r/s_upstream_card.log" s_r1="$r/s_r1.log" \
    s_r1_plain="$r/s_r1_plain.log" l_upstream_cpu="$r/l_upstream_cpu.log" l_graph="$r/l_graph.log" \
    l_floor="$r/l_floor.log" l_card="$r/l_card.log" > "$out/kl.json"
note kl "$(cat "$out/kl.json")"
note done "true"
cat "$summary"
exit 0
