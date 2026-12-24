#!/usr/bin/env bash
# The acceptance read of a public quant served by this fork: NemoChonk Flash's IQ1_M (Xylolabs, 3 shards, 104.62 GB),
# read by upstream llama.cpp's engine and by this fork, on the CPU and on the cards (more than one: the file is
# larger than a card). The reads, each llama-perplexity's KL divergence against a base:
#
#   floor   upstream on the cards against upstream on the CPU: what upstream's own card kernels move
#   card    this fork on the cards against upstream on the CPU, as served
#   graph   this fork on the CPU against upstream on the CPU (information: rounding in other orders of the same
#           operations may turn into other choices of experts)
#   r1      this fork on the cards against upstream on the cards, with the PPL ratio (a bias would show there)
#   layers  the sums of the first blocks' outputs by both engines on the CPU (llama-debug)
#
# floor, card and graph at ctx 512 (4 chunks) and at ctx 4096 (2 chunks: the scored positions 2048-4095, where the
# indexer drops tokens); r1 at ctx 512. Every read on the cards has -fit off, as the file's notes ask, so that
# neither engine moves what it was told to place. This fork reads with its FP8 rounding of K, V and the indexer off
# (upstream applies none). The numbers are in kl.json and layer_sums.json; the trial judges nothing.
#
#   iq1m_trial.sh FORK_DIR OUT_DIR WORK_DIR
#
#   WORK_DIR   scratch: both builds and the three shards (104.62 GB): the disk must hold about 110 GB more
#
# Environment: DEADLINE_S (default 14400), JOBS, CUDA_ARCH, NVCC as upstream_trial.sh. On a desk: GGML_CUDA=OFF,
# TRIAL_MODEL=<the first shard of a local split file> in place of the download, TRIAL_CTX / TRIAL_LONG_CTX.
set -uo pipefail
TRIAL_MODEL=${TRIAL_MODEL:-}; GGML_CUDA=${GGML_CUDA:-ON}
fork=$(cd "${1:?fork dir}" && pwd); out=${2:?out dir}; work=${3:?work dir}
mkdir -p "$out/logs" "$out/reads" "$work/bases" "$work/shards"
out=$(cd "$out" && pwd); work=$(cd "$work" && pwd)
jobs=${JOBS:-$(nproc)}
start=$(date +%s)
deadline=$(( start + ${DEADLINE_S:-14400} ))
summary="$out/summary.json"
echo '{}' > "$summary"
here="$fork/scripts/nemochonk"
# shellcheck source=trial_common.sh
. "$here/trial_common.sh"
# the file: the repo's own MANIFEST and the Hub's LFS ids give these sha256
HF_REPO=Xylolabs/NemoChonk-Flash-422B-A24B-Preview-GGUF
HF_REVISION=6f2fe695bd807a00a1459a2858bb93d19f4b13ce
HF_FILE=IQ1_M/NemoChonk-Flash-422B-A24B-Preview-IQ1_M-00001-of-00003.gguf
SHARDS="178fc9d64e6aa21cfc693483b7780fa2ed9c5d564137408770bf553f961c3fcc IQ1_M/NemoChonk-Flash-422B-A24B-Preview-IQ1_M-00001-of-00003.gguf
1f8b3d6a7fffba4e78581ef2ecfa0a036eee9674870faf6be7050940e222f754 IQ1_M/NemoChonk-Flash-422B-A24B-Preview-IQ1_M-00002-of-00003.gguf
4b4e437e3b4d5e1fe79481b780392c0baf583723e2811b7163089308d90a2ec8 IQ1_M/NemoChonk-Flash-422B-A24B-Preview-IQ1_M-00003-of-00003.gguf"
trial_header

short=${TRIAL_CTX:-512}
layers=0-4
long=${TRIAL_LONG_CTX:-4096}
if [ -n "$TRIAL_MODEL" ]; then
    gguf=$(readlink -f "$TRIAL_MODEL")
else
    gguf="$work/shards/$(basename "$HF_FILE")"
fi

# each shard, held to its sha256; a shard already there and whole is kept
download_shards() {
    local sha path name got
    while read -r sha path; do
        name="$work/shards/$(basename "$path")"
        if [ -f "$name" ] && [ "$(sha256sum "$name" | cut -d' ' -f1)" = "$sha" ]; then
            echo "$path: already here"
            continue
        fi
        curl -fsSL --retry 5 --retry-delay 10 -o "$name" \
            "https://huggingface.co/$HF_REPO/resolve/$HF_REVISION/$path" || return 4
        got=$(sha256sum "$name" | cut -d' ' -f1)
        echo "$path: sha256 $got"
        [ "$got" = "$sha" ] || { echo "$path: the sha256 is not the repo's $sha"; return 5; }
    done <<< "$SHARDS"
}

# arm NAME LIMIT ENGINE WHERE CTX CHUNKS BASE MODE [NAME=VALUE ...] [-- ARG ...]: a read as a step, kept in reads/
arm() {
    local name=$1 limit=$2; shift 2
    step "$name" "$limit" read_kl "$@"
    local rc=$?
    cp "$out/logs/$name.log" "$out/reads/$name.log" 2> /dev/null
    return $rc
}

export fork out work jobs here summary nvcc GEN TRIAL_MODEL GGML_CUDA UPSTREAM_REPO UPSTREAM_COMMIT HF_REPO HF_REVISION HF_FILE SHARDS gguf layers
export -f note build fetch_upstream download_shards read_kl sums

tools="llama-perplexity llama-debug"
step build_ours 2400 build "$fork" "$work/build-ours" "$tools" || { note done '"no build of ours"'; cat "$summary"; exit 0; }
step fetch_upstream 600 fetch_upstream || { note done '"no upstream source"'; cat "$summary"; exit 0; }
step build_upstream 2400 build "$work/upstream" "$work/build-upstream" "$tools" || { note done '"no build of upstream"'; cat "$summary"; exit 0; }
if [ -z "$TRIAL_MODEL" ]; then
    step download 5400 download_shards || { note done '"no file"'; cat "$summary"; exit 0; }
fi

step sums_upstream 1800 sums upstream
step sums_ours 1800 sums ours

b=$work/bases
if arm s_upstream_cpu 3600 upstream cpu "$short" 4 "$b/s_cpu.kld" base; then
    arm s_floor 1800 upstream card "$short" 4 "$b/s_cpu.kld" read -- -fit off
    arm s_card 1800 ours card "$short" 4 "$b/s_cpu.kld" read -- -fit off
    arm s_graph 3600 ours cpu "$short" 4 "$b/s_cpu.kld" read
fi
if arm s_upstream_card 1800 upstream card "$short" 4 "$b/s_card.kld" base -- -fit off; then
    arm s_r1 1800 ours card "$short" 4 "$b/s_card.kld" read -- -fit off
fi
if arm l_upstream_cpu 5400 upstream cpu "$long" 2 "$b/l_cpu.kld" base; then
    arm l_floor 1800 upstream card "$long" 2 "$b/l_cpu.kld" read -- -fit off
    arm l_card 1800 ours card "$long" 2 "$b/l_cpu.kld" read -- -fit off
    arm l_graph 5400 ours cpu "$long" 2 "$b/l_cpu.kld" read
fi

r=$out/reads
names="s_upstream_cpu s_floor s_card s_graph s_upstream_card s_r1 l_upstream_cpu l_floor l_card l_graph"
# shellcheck disable=SC2046
kl_stats $(for n in $names; do echo "$n=$r/$n.log"; done) > "$out/kl.json"
layer_sums "$out/logs/sums_upstream.log" "$out/logs/sums_ours.log" > "$out/layer_sums.json"
note kl "$(cat "$out/kl.json")"
note layer_sums "$(cat "$out/layer_sums.json")"
note done "true"
cat "$summary"
exit 0
