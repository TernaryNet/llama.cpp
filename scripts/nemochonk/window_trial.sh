#!/usr/bin/env bash
# Per-window perplexity of a set of token windows by upstream llama.cpp's own engine and by this fork, on a public
# near-reference quant of NemoChonk Nano (Unsloth's UD-Q8_K_XL, 2 shards, 58.0 GB): an independent read of the same
# windows a quantiser's reference forward reads, to set beside its numbers.
#
#   window_trial.sh FORK_DIR OUT_DIR WORK_DIR [WINDOWS]
#
#   WINDOWS    {"prompts": [{"id", "ids"}]}, the windows as token ids (default WORK_DIR/windows.json). They are not
#              part of this repository: the run that owns them puts them there.
#   OUT_DIR    what is kept: windows.json (each window's mean NLL by each read), summary.json, reads/, logs/
#
# The reads, each `llama-readback --readback` on the cards (-ngl 999, -fit off), every position's next-token
# log-probability, its mean over a window's positions:
#   upstream     upstream's engine at 3ea58b1. Upstream has no read-back tool: this fork's (tools/readback) is built
#                in upstream's tree, with nothing of upstream changed but the tool's own two lines that name this
#                fork's API.
#   ours         this fork, its FP8 rounding of K, V and the indexer off (upstream applies none)
#   ours_fp8     this fork as it serves the lab's files, the rounding on
# The window's ids must be this file's vocabulary's (the tokenizer the windows were made with must be the file's):
# ids outside it fail the read, and other ids of the same range read as a perplexity in the hundreds.
#
# Environment: DEADLINE_S (default 7200), JOBS, CUDA_ARCH, NVCC as upstream_trial.sh. On a desk: GGML_CUDA=OFF and
# TRIAL_MODEL=<a local GGUF> in place of the download.
set -uo pipefail
TRIAL_MODEL=${TRIAL_MODEL:-}; GGML_CUDA=${GGML_CUDA:-ON}
fork=$(cd "${1:?fork dir}" && pwd); out=${2:?out dir}; work=${3:?work dir}
mkdir -p "$out/logs" "$out/reads" "$work/shards"
out=$(cd "$out" && pwd); work=$(cd "$work" && pwd)
windows=$(readlink -f "${4:-$work/windows.json}")
jobs=${JOBS:-$(nproc)}
start=$(date +%s)
deadline=$(( start + ${DEADLINE_S:-7200} ))
summary="$out/summary.json"
echo '{}' > "$summary"
here="$fork/scripts/nemochonk"
# shellcheck source=trial_common.sh
. "$here/trial_common.sh"
# the file: the Hub's LFS ids give these sha256
HF_REPO=unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF
HF_REVISION=165c61b8bdc765783d26dd2f4b9f93697c8f1b2a
HF_FILE=UD-Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf
SHARDS="6ec65a7884ab65aa334d30bdfd8f918a779ee9d35745221f1950abf883701392 UD-Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf
9186494fce5b6b12c1dd8a3dfc8ce05d28cc10bd8b6d5e82c95be21d1b286c26 UD-Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00002-of-00002.gguf"
trial_header
if [ -n "$TRIAL_MODEL" ]; then
    gguf=$(readlink -f "$TRIAL_MODEL")
else
    gguf="$work/shards/$(basename "$HF_FILE")"
fi

if [ ! -f "$windows" ]; then
    note done '"no windows: WORK_DIR/windows.json or a fourth argument"'
    cat "$summary"
    exit 0
fi
note windows "\"$(sha256sum "$windows" | cut -d' ' -f1)\""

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

# this fork's read-back tool in upstream's tree: the tool alone, its two lines of this fork's API made upstream's
add_readback() {
    local tool="$work/upstream/tools/readback"
    rm -rf "$tool" && cp -r "$fork/tools/readback" "$tool" || return 1
    sed -i 's/!common_chat_bos_from_template()/true/; s/!part\.is_input)/!part.is_input())/' "$tool/readback.cpp" || return 1
    if ! grep -q 'add_subdirectory(readback)' "$work/upstream/tools/CMakeLists.txt"; then
        printf '\nadd_subdirectory(readback)\n' >> "$work/upstream/tools/CMakeLists.txt"
    fi
}

# read ENGINE NAME [ARG ...]: llama-readback of the windows on the cards (on the CPU with GGML_CUDA=OFF)
read_windows() {
    local engine=$1 name=$2; shift 2
    local bin="$work/build-$engine/bin"
    LD_LIBRARY_PATH="$bin" "$bin/llama-readback" -m "$gguf" --readback "$windows" -o "$out/reads/$name.json" \
        --top 1 -ngl 999 -fit off "$@"
}

export fork out work jobs here summary nvcc GEN TRIAL_MODEL GGML_CUDA UPSTREAM_REPO UPSTREAM_COMMIT HF_REPO HF_REVISION HF_FILE SHARDS gguf windows
export -f note build fetch_upstream download_shards add_readback read_windows

step build_ours 2400 build "$fork" "$work/build-ours" llama-readback || { note done '"no build of ours"'; cat "$summary"; exit 0; }
step fetch_upstream 600 fetch_upstream || { note done '"no upstream source"'; cat "$summary"; exit 0; }
step add_readback 60 add_readback || { note done '"no read-back tool in the upstream tree"'; cat "$summary"; exit 0; }
step build_upstream 2400 build "$work/upstream" "$work/build-upstream" llama-readback || { note done '"no build of upstream"'; cat "$summary"; exit 0; }
if [ -z "$TRIAL_MODEL" ]; then
    step download 3600 download_shards || { note done '"no file"'; cat "$summary"; exit 0; }
fi

off=(--override-kv nemochonk.fp8_kv_cache=bool:false,nemochonk.fp8_indexer=bool:false)
step upstream 1800 read_windows upstream upstream
step ours 1800 read_windows ours ours "${off[@]}"
step ours_fp8 1800 read_windows ours ours_fp8

# each window's mean NLL by each read (the read-back's log says it), and the perplexity of each read over them all
python3 - "$out/logs" "$out/windows.json" <<'EOF' > "$out/kl.json"
import json, math, pathlib, re, sys
logs, path = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
line = re.compile(r"(\S+): (\d+) positions, mean log-probability of the next id (-?[0-9.]+)")
reads, summary = {}, {}
for name in ("upstream", "ours", "ours_fp8"):
    log = logs / f"{name}.log"
    found = {}
    if log.is_file():
        for m in line.finditer(log.read_text(errors="replace")):
            found[m.group(1)] = {"positions": int(m.group(2)), "nll": -float(m.group(3))}
    # the read-back's own line over every window ("all") is not a window
    whole = found.pop("all", None)
    reads[name] = found
    if found:
        n = sum(w["positions"] for w in found.values())
        nll = sum(w["nll"] * w["positions"] for w in found.values()) / n
        summary[name] = {"windows": len(found), "positions": n, "nll": round(nll, 6), "ppl": round(math.exp(nll), 4),
                         "readback_all_nll": whole and whole["nll"]}
ids = sorted(set().union(*[set(r) for r in reads.values()]))
path.write_text(json.dumps({"windows": {i: {k: reads[k].get(i, {}).get("nll") for k in reads} for i in ids}},
                           indent=1) + "\n")
print(json.dumps(summary, indent=1))
EOF
note reads "$(cat "$out/kl.json")"
note done "true"
cat "$summary"
exit 0
