#!/usr/bin/env bash
# A public 'nemochonk' file read on a card by upstream llama.cpp's engine and by this fork, in one pass (the check of
# check_upstream_file.sh at the file's native types). Each step is logged, timed and limited, and records its exit and
# seconds in summary.json as it ends; the script ends 0 once it has written its summary.
#
#   upstream_trial.sh FORK_DIR OUT_DIR WORK_DIR
#
#   FORK_DIR   this repository, checked out at the commit under test
#   OUT_DIR    what is kept: kl.json, check/ (both engines' logs, summary.txt), logs/, summary.json
#   WORK_DIR   scratch: both builds and the file (about 27 GB)
#
# What is read: NemoChonk Nano's UD-IQ2_XXS quant, as published (unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF at
# 165c61b8, one file of 26.76 GB, made for upstream's 'nemochonk'), held to the Hub's sha256 of it; the text is
# docs/build.md of this repository. Upstream is ggml-org/llama.cpp at 3ea58b1 (the commit those files were made for),
# built with this fork's options. Upstream's engine writes the base logits; this fork reads against them with the
# FP8 rounding of K, V and the indexer off (upstream applies none), and once more with it on, as this fork serves the
# file (that read is information, not a check). Both engines run with GGML_CUDA_MMQ_PREC=q8, the serving setting
# (upstream reads it too, with the same meaning).
#
# Environment: DEADLINE_S (seconds from the start after which no step starts, default 6900), JOBS (default nproc),
# CUDA_ARCH (default 120, the RTX PRO 6000), NVCC (default /usr/local/cuda/bin/nvcc, else the one on PATH). To try the
# script on a machine without a card: GGML_CUDA=OFF builds for the CPU, and TRIAL_MODEL=<a local nemochonk GGUF> reads
# that file in place of the download. TRIAL_HF_FILE (and TRIAL_HF_REVISION) name another file of the repo to download.
set -uo pipefail
TRIAL_MODEL=${TRIAL_MODEL:-}; GGML_CUDA=${GGML_CUDA:-ON}
fork=$(cd "${1:?fork dir}" && pwd); out=${2:?out dir}; work=${3:?work dir}
mkdir -p "$out/logs" "$work"
out=$(cd "$out" && pwd); work=$(cd "$work" && pwd)
jobs=${JOBS:-$(nproc)}
start=$(date +%s)
deadline=$(( start + ${DEADLINE_S:-6900} ))
summary="$out/summary.json"
echo '{}' > "$summary"
here="$fork/scripts/nemochonk"
# shellcheck source=trial_common.sh
. "$here/trial_common.sh"
trial_header

check() { # out-subdir [extra ours args...]
    bash "$here/check_upstream_file.sh" --model "$work/model.gguf" --text "$fork/docs/build.md" \
        --ours "$work/build-ours/bin" --upstream "$work/build-upstream/bin" --out "$out/$1" \
        --ctx "${TRIAL_CTX:-512}" --chunks 16 --ngl 999 --env GGML_CUDA_MMQ_PREC=q8
}

# the same base, this fork with the FP8 rounding on, as it serves the file (information)
served() {
    env GGML_CUDA_MMQ_PREC=q8 LD_LIBRARY_PATH="$work/build-ours/bin" "$work/build-ours/bin/llama-perplexity" \
        -m "$work/model.gguf" -f "$fork/docs/build.md" -c "${TRIAL_CTX:-512}" --chunks 16 -ngl 999 \
        --kl-divergence-base "$out/check/base.kld" --kl-divergence > "$out/served.log" 2>&1
}

export fork out work jobs here summary nvcc GEN TRIAL_MODEL GGML_CUDA UPSTREAM_REPO UPSTREAM_COMMIT HF_REPO HF_REVISION HF_FILE
export -f note build fetch_upstream download check served

step build_ours 2400 build "$fork" "$work/build-ours" llama-perplexity || { note done '"no build of ours"'; cat "$summary"; exit 0; }
step fetch_upstream 600 fetch_upstream || { note done '"no upstream source"'; cat "$summary"; exit 0; }
step build_upstream 2400 build "$work/upstream" "$work/build-upstream" llama-perplexity || { note done '"no build of upstream"'; cat "$summary"; exit 0; }
step download 2400 download || { note done '"no file"'; cat "$summary"; exit 0; }
step check 1800 check check || { note done '"no check"'; cat "$summary"; exit 0; }
step served 900 served

# the numbers, as JSON
kl_stats fp8_off_against_upstream="$out/check/ours.log" upstream="$out/check/upstream.log" \
    served_fp8_on_against_upstream="$out/served.log" > "$out/kl.json"
note kl "$(cat "$out/kl.json")"
note done "true"
cat "$summary"
exit 0
