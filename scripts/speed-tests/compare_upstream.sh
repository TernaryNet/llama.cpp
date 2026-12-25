#!/bin/bash
# compare_upstream.sh WORK [MERGED]: our branch against upstream on one card, with the same stock file, to see which of our
# features are worth keeping when we take upstream's newest state.
#
#   ours     branch q4-kv-in-ram: qwen4, and a K/V cache in system memory that the card reads by itself (--no-kv-offload)
#   master   upstream's current state: --kv-offload-dir keeps that cache in a mapped file, the processor gathers the rows
#   pinned   upstream's pull request 35384: the same switch with pinned memory, the card gathers the rows
#   merged   MERGED, a branch or a full commit of this repository that holds both, in place of "pinned"
#
# One chat with prompts of 512 to 131072 tokens and 128 answer tokens each time, in two rounds: the cache on the card and in
# system memory, with 16, 8 and 4 bits; then larger batches at 32768 tokens and four chats at once. Wants Linux, CUDA's compiler, a card with 16 GB or more and 70 GB of disk; about 90
# minutes. Everything it fetches is public. The same line again goes on where it stopped.
set -uo pipefail
[ $# -eq 1 ] || [ $# -eq 2 ] || { echo "usage: compare_upstream.sh WORK [MERGED]" >&2; exit 2; }
MERGED=${2:-}
mkdir -p "$1/out/logs" "$1/models" "$1/src" "$1/kv" && cd "$1" || exit 2
T0=$(date +%s); BAD=0; OUT=out/compare.jsonl; touch $OUT
say() { echo "[$((($(date +%s) - T0) / 60)) min] $*" | tee -a out/logs/compare.txt; }
bad() { BAD=$((BAD + 1)); say "!! $*"; }
command -v nvcc > /dev/null || [ -x /usr/local/cuda/bin/nvcc ] || { echo "no CUDA compiler: choose a -devel image" >&2; exit 3; }
export PATH=/usr/local/cuda/bin:$PATH HF_HOME=$PWD/hfhome HF_XET_HIGH_PERFORMANCE=1 HF_HUB_DISABLE_TELEMETRY=1
SUDO=; [ "$(id -u)" = 0 ] || SUDO=sudo
{ $SUDO apt-get update -qq && $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git cmake ninja-build g++ python3-venv; } > out/logs/apt.txt 2>&1 || bad "apt"
[ -x hfv/bin/hf ] || { python3 -m venv hfv && hfv/bin/pip -q install "huggingface_hub[hf_xet]"; } > out/logs/pip.txt 2>&1 || bad "hf"
export PATH=$PWD/hfv/bin:$PATH
{ hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ1_S/*" --local-dir models/stock && hf download TernaryNet/T-Qwen4-35B-A3B-GGUF --include "T-Qwen4-35B-A3B-8.9GB-*" --local-dir models/qwen4; } > out/logs/fetch.txt 2>&1 & FETCH=$!

tree() {  # tree NAME ADDRESS REF: fetches one commit and builds it
  [ ! -x "src/$1/build/bin/llama-batched-bench" ] || return 0
  { mkdir -p "src/$1" && git -C "src/$1" init -q && git -C "src/$1" fetch -q --depth 1 "$2" "$3" && git -C "src/$1" checkout -q FETCH_HEAD &&
    cmake -S "src/$1" -B "src/$1/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_CUDA_CCCL_VERSION=v3.4.3 -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF &&
    ninja -C "src/$1/build" llama-batched-bench; } > "out/logs/build_$1.txt" 2>&1 || { bad "build of $1"; tail -n 12 "out/logs/build_$1.txt"; return 1; }
  say "built $1 at $(git -C "src/$1" rev-parse --short=9 HEAD)"
}
say "$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader), $(grep -m 1 'model name' /proc/cpuinfo | cut -d: -f2-), $(free -g | awk 'NR == 2 {print $2}') GB"
UP=https://github.com/ggml-org/llama.cpp
tree ours https://github.com/TernaryNet/llama.cpp q4-kv-in-ram; tree master $UP master
if [ -n "$MERGED" ]; then tree merged https://github.com/TernaryNet/llama.cpp "$MERGED"; else tree pinned $UP pull/35384/head; fi
wait $FETCH || { bad "download"; tail -n 3 out/logs/fetch.txt; exit 1; }
STOCK=$(find models/stock -name '*-00001-of-*.gguf' | head -n 1); OURS=$(find models/qwen4 -name '*-00001-of-*.gguf' | head -n 1)
cores=$(lscpu -p=CORE,SOCKET | grep -v '^#' | sort -u | wc -l)

run() {  # run ROUND NAME TREE FILE OPTIONS
  local round=$1 name=$2 b=$3 f=$4; shift 4
  [ -x "src/$b/build/bin/llama-batched-bench" ] || return
  grep -q "\"run\": \"$name\", \"round\": $round," $OUT && return
  # shellcheck disable=SC2086
  timeout 1500 "src/$b/build/bin/llama-batched-bench" -m "$f" -ngl 999 -fa on -ot per_layer_token_embd=CPU -t "$cores" -b 2048 $SHAPE -ntg 128 --output-format jsonl "$@" > "out/logs/$name.$round.out" 2> "out/logs/$name.$round.err" < /dev/null
  local code=$?
  python3 -I - "$name" "$round" "$b" "out/logs/$name.$round.out" >> $OUT <<'PY'
import json, sys
name, r, tree, path = sys.argv[1:]
for line in open(path, encoding="utf-8", errors="replace"):
    if line.startswith("{"):
        d = json.loads(line)
        print(json.dumps({"run": name, "round": int(r), "tree": tree, "prompt": d["pp"], "chats": d["pl"], "prompt_tps": round(d["speed_pp"], 1), "answer_tps": round(d["speed_tg"], 2)}))
PY
  say "$name, round $round: exit $code, answers $(grep "\"run\": \"$name\", \"round\": $round," $OUT | grep -oE '"answer_tps": [0-9.]+' | cut -d' ' -f2 | tr '\n' ' ')"
}
ONE="-c 131584 -ub 512 -npp 512,8192,32768,131072 -npl 1"; SHAPE=$ONE
WIDE="-c 33280 -ub 2048 -npp 32768 -npl 1"; FOUR="-c 34816 -ub 512 -npp 512,8192 -npl 4"
for round in 1 2; do
  run $round ours-file-card ours "$OURS"
  run $round merged-file-card merged "$OURS"
  run $round ours-card-f16 ours "$STOCK"
  run $round master-card-f16 master "$STOCK"
  run $round merged-card-f16 merged "$STOCK"
  for kv in q8_0 q4_0; do
    run $round ours-card-$kv ours "$STOCK" -ctk $kv -ctv $kv
    run $round master-card-$kv master "$STOCK" -ctk $kv -ctv $kv
    run $round merged-card-$kv merged "$STOCK" -ctk $kv -ctv $kv
  done
  for kv in f16 q8_0; do
    run $round ours-ram-$kv ours "$STOCK" -ctk $kv -ctv $kv --no-kv-offload
    run $round master-ram-$kv master "$STOCK" -ctk $kv -ctv $kv --kv-offload-dir "$PWD/kv"
    for b in pinned merged; do LLAMA_KV_OFFLOAD_PINNED=1 run $round $b-ram-$kv $b "$STOCK" -ctk $kv -ctv $kv --kv-offload-dir "$PWD/kv"; done
  done
  for b in ours master merged; do
    SHAPE=$WIDE run $round $b-ub2048 $b "$STOCK"
    SHAPE=$FOUR run $round $b-four-chats $b "$STOCK"
  done
done
python3 -I - $OUT <<'PY' | tee out/compare.txt
import collections, json, sys
best = collections.defaultdict(dict)
for d in map(json.loads, open(sys.argv[1])):
    for k in ("answer_tps", "prompt_tps"):
        x = best[d["run"], k]
        x[d["prompt"]] = max(x.get(d["prompt"], 0), d[k])
print("the better of two rounds, tokens per second; answers after a prompt of so many tokens, then the prompts themselves")
print("rows named four-chats: all four together")
print("%-18s" % "" + "".join("%8d" % n for n in (512, 8192, 32768, 131072)) + "   |" + "".join("%8d" % n for n in (512, 8192, 32768, 131072)))
for run in dict.fromkeys(k[0] for k in best):
    print("%-18s" % run + "".join("%8.1f" % best[run, "answer_tps"].get(n, 0) for n in (512, 8192, 32768, 131072)) + "   |" + "".join("%8.0f" % best[run, "prompt_tps"].get(n, 0) for n in (512, 8192, 32768, 131072)))
PY
tar -czf results.tar.gz -C out . && say "PC_DONE, $(grep -c '' $OUT) figures, $BAD problems"
exit $((BAD > 0))
