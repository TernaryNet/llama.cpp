#!/bin/bash
# drive_pc.sh WORK "RAM:MIB [RAM:MIB...]" [PART...]: experts on the drive, on one home PC with an NVIDIA card of 12 GB or more.
#
#   RAM:MIB  the memory that the PC is to have, in GB, and how much of it the experts get, for example "32:21000" or
#            "64:52000 32:21000"
#   PART     in this order when none is named: arrive, compare, prompts, base, topics, guess, maps, kernels
#   WORK     a directory on the SSD with 270 GB of room
#
# T-DeepSeek-V4.1-Flash with the switches of the branch experts-tier-trial, an experiment (scripts/experts-tier/README.md there).
#   arrive   how long the missing parts of an expert take to arrive from this drive, without a model
#   compare  the switches against each other, or only the sets in COMPARE_SETS, for example "share"
#   prompts  one answer and a long prompt in parts of 4,096 tokens, which the card computes: the sets in PROMPT_SETS ("mapped,guess,ram")
#   base     the same questions with the release: experts in the mapped file
#   topics   six questions of different kinds, 300 tokens each: the first answer after a change of topic
#   guess    how many missing experts of a layer the router names one layer earlier; no speeds
#   maps     T-Qwen4, experts in RAM: -cmoe against the look-up tables in RAM as well
#   kernels  T-Qwen4 on the processor: STEPS of scripts/cpu-speed/pc.sh at the commit KERNELS of this repository, if it is set
# Wants Linux and CUDA's compiler, for example the image nvidia/cuda:13.2.1-devel-ubuntu24.04. Everything it fetches is public. It
# goes on after a failure. Results are in WORK/out_page, and in WORK/results.tar.gz at the end.
set -uo pipefail
[ $# -ge 2 ] || { echo 'usage: drive_pc.sh WORK "RAM:MIB..." [PART...]' >&2; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd); W=$1; read -ra SIZES <<< "$2"; shift 2; [ $# -gt 0 ] || set -- arrive compare prompts base topics guess maps kernels
mkdir -p "$W/out_page/logs" "$W/models" "$W/page/deepseek" "$W/page/qwen4" && cd "$W" || exit 2
W=$PWD; T0=$(date +%s); BAD=0; L=out_page/logs
say() { echo "[$((($(date +%s) - T0) / 60)) min] $*" | tee -a $L/host.txt; }
bad() { BAD=$((BAD + 1)); say "!! $*"; }
want() { case " $PARTS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
PARTS="$*"

command -v nvcc > /dev/null || [ -x /usr/local/cuda/bin/nvcc ] || { echo "no CUDA compiler: choose a -devel image" >&2; exit 3; }
export PATH=/usr/local/cuda/bin:$PATH HF_HOME=$W/hfhome HF_XET_HIGH_PERFORMANCE=1 HF_HUB_DISABLE_TELEMETRY=1
SUDO=; [ "$(id -u)" = 0 ] || SUDO=sudo
{ $SUDO apt-get update -qq && $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git cmake ninja-build g++ python3-venv; } > $L/apt.txt 2>&1 || bad "apt, see apt.txt"
[ -x hfv/bin/hf ] || { python3 -m venv hfv && hfv/bin/pip -q install "huggingface_hub[hf_xet]"; } > $L/pip.txt 2>&1 || bad "hf, see pip.txt"
export PATH=$W/hfv/bin:$PATH
{ nvidia-smi; lscpu; free -g; df -h "$W"; uname -r; cat /sys/fs/cgroup/memory.max /sys/fs/cgroup/cpu.max
  for d in /sys/block/nvme* /sys/block/sd*; do [ -e "$d" ] && echo "${d##*/} $(cat "$d/device/model" 2> /dev/null) $(cat "$d/queue/max_sectors_kb") $(cat "$d/device/device/current_link_speed" "$d/device/device/current_link_width" 2> /dev/null | tr '\n' ' ')"; done; } > $L/machine.txt 2>&1
say "$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader), $(grep -m 1 'model name' /proc/cpuinfo | cut -d: -f2-), $(nproc) threads, $(free -g | awk 'NR == 2 {print $2}') GB"
say "drives: $(grep -E '^(nvme|sd)' $L/machine.txt | tr -s ' ' | tr '\n' ';')"

# one thread for each core, no more than the container's share of the processor's time
cores=$(lscpu -p=CORE | grep -v '^#' | sort -u | wc -l)
if [ -r /sys/fs/cgroup/cpu.max ]; then read -r share period < /sys/fs/cgroup/cpu.max; [ "$share" = max ] || [ $((share / period)) -ge "$cores" ] || cores=$((share / period)); fi
[ "$cores" -le 16 ] || cores=16
say "$cores threads"

fetch() {  # fetch DIRECTORY REPOSITORY PATTERN: three tries, then with the plain protocol
  local i
  for i in 1 2 3 4; do
    [ $i -lt 4 ] || export HF_HUB_DISABLE_XET=1
    hf download "TernaryNet/$2" --include "$3" --local-dir "models/$1" >> "$L/fetch_$1.txt" 2>&1 && return 0
    sleep 20
  done
  return 1
}
clone() {  # clone DIRECTORY BRANCH: five tries, a half clone does not stay
  local i
  for i in 1 2 3 4 5; do
    [ ! -e "$1/CMakeLists.txt" ] || return 0
    rm -rf "$1"; git clone -q --depth 1 -b "$2" https://github.com/TernaryNet/llama.cpp "$1" >> "$L/clone_$1.txt" 2>&1 && return 0
    sleep $((10 * i))
  done
  return 1
}
tree() {  # tree DIRECTORY BRANCH TARGET...
  local d=$1 b=$2; shift 2
  clone "$d" "$b" &&
    cmake -S "$d" -B "$d/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_CUDA_CCCL_VERSION=v3.4.3 > "$L/build_$d.txt" 2>&1 && ninja -C "$d/build" "$@" >> "$L/build_$d.txt" 2>&1 &&
    say "$d at $(git -C "$d" rev-parse --short=9 HEAD)" || { bad "build of $d"; tail -n 8 "$L/build_$d.txt"; return 1; }
}

# without the program, or with one that fails its test, nothing else is worth its time
stop() { bad "$1"; tar -czf results.tar.gz -C out_page .; say "PC_DONE, $BAD problems, stopped"; exit 1; }
clone trial experts-tier-trial || stop "no clone of the program"
fetch deepseek T-DeepSeek-V4.1-Flash-1214-GGUF "T-DeepSeek-V4.1-Flash-1214-0000*" & FETCH=$!
tree trial experts-tier-trial llama-server test-experts-tier experts-guess || { kill $FETCH; stop "no program"; }
trial/build/bin/test-experts-tier > $L/test.txt 2>&1 && say "the test of the products: $(tail -n 1 $L/test.txt)" || { kill $FETCH; stop "the test of the products failed, see test.txt"; }
wait $FETCH && say "T-DeepSeek is here" || stop "download of T-DeepSeek"
M=T-DeepSeek-V4.1-Flash-1214-00001-of-00005.gguf
for f in models/deepseek/T-DeepSeek-*.gguf; do ln -sfn "$W/$f" "page/deepseek/${f##*/}"; done; ln -sfn "$W/trial/build" page/deepseek/build
PLACES='-ngl 999 -ot "per_layer_token_embd=CPU" -ot "ffn_.*_(exps|map)=CPU"'
RUN="./build/bin/llama-server -m $M $PLACES --threads $cores -c 32768 -np 1 -b 2048 -ub 2048 -fa on --cache-ram 1024 --jinja --temp 1.0 --top-p 1.0"

if want arrive; then
  g++ -O2 -std=c++17 -pthread trial/scripts/experts-tier/arrive.cpp -o arrive 2> $L/arrive_build.txt && timeout 900 ./arrive models/deepseek/$M > out_page/arrive.txt 2>&1 && say "arrive: $(wc -l < out_page/arrive.txt) lines" || bad "arrive"
  gcc -O2 -march=native -pthread "$HERE/cache_test.c" -o cache_test 2> $L/cache_build.txt && ./cache_test 8 "$cores" 3,0 models/deepseek/T-DeepSeek-*-0000[123]-*.gguf > out_page/cache_test.txt 2>&1 && say "$(head -n 1 out_page/cache_test.txt)" || bad "cache_test"
fi
sets() {  # sets NAME COMMAND OPTIONS: the switches of the branch with this command, for all sizes; its table goes to the log
  local n=$1 c=$2; shift 2
  python3 trial/scripts/experts-tier/compare.py "$HERE/drive.py" "$W" deepseek "$c --no-host --no-warmup" "${SIZES[@]}" "$@" > "out_page/$n.txt" 2>&1 || bad "$n"
  mkdir -p "$L/$n" && mv out_page/tier_*.log "$L/$n/" 2> /dev/null
  sed -n '/^[0-9]* GB, /,$p' "out_page/$n.txt" | while IFS= read -r l; do [ -z "$l" ] || say "$l"; done
}
want compare && sets compare "$RUN" ${COMPARE_SETS:+--sets "$COMPARE_SETS"}
want prompts && sets prompts "${RUN/-b 2048 -ub 2048/-b 4096 -ub 4096}" --answers 1 --sets "${PROMPT_SETS:-mapped,guess,ram}"
base() {  # base NAME VARIABLES OPTIONS: drive.py's own options
  local n=$1 v=$2; shift 2
  timeout 3000 python3 "$HERE/drive.py" "$W" deepseek "$v" "$@" > "out_page/$n.txt" 2>&1 || bad "$n"
  mv "out_page/drive_${2}_0.log" "out_page/$n.log" 2> /dev/null
  say "$n: $(grep '^{"answer"' "out_page/$n.txt" | grep -o '"tps": [0-9.]*' | cut -d' ' -f2 | tr '\n' ' '), $(grep '^{"ram"' "out_page/$n.txt")"
}
for s in "${SIZES[@]}"; do
  ram=${s%:*}; mib=${s#*:}
  want base && base "base_$ram" "$RUN --no-repack" --ram "$ram" --answers 4
  want topics && base "topics_$ram" "GGML_EXPERTS_TIER_MIB=$mib GGML_EXPERTS_TIER_IO=16 $RUN --no-host --no-warmup" --ram "$ram" --mixed
done
if want guess; then
  { head -c 7000 trial/docs/build.md; head -c 7000 trial/src/llama-graph.cpp; } > text.txt; s=${SIZES[0]}
  # shellcheck disable=SC2086
  (cd page/deepseek && eval "GGML_EXPERTS_TIER_MIB=${s#*:} timeout 2400 ./build/bin/experts-guess -m $M -f ../../text.txt -c 4096 -b 512 -ub 512 $PLACES --no-host -t $cores") > out_page/guess.txt 2>&1 && say "guess: $(grep -c '' out_page/guess.txt) lines" || bad "guess"
fi
if want maps; then
  rm -rf models/deepseek
  fetch qwen4 T-Qwen4-35B-A3B-GGUF "T-Qwen4-35B-A3B-8.9GB-*" && tree qwen4 qwen4 llama-bench && for turn in 1 2 3; do for host in 0 1; do for way in cmoe maps; do
    # one -ot for all patterns: more of them would be more tests
    case $way in cmoe) set -- -ncmoe 99 -ot "per_layer_token_embd=CPU" ;; maps) set -- -ot "ffn_.*_(exps|map)=CPU;per_layer_token_embd=CPU" ;; esac
    qwen4/build/bin/llama-bench -m models/qwen4/T-Qwen4-35B-A3B-8.9GB-00001-of-00002.gguf -ngl 999 "$@" --no-host $host -t "$cores" -fa 1 -p 512 -n 128 -r 2 -o jsonl 2>> $L/maps.txt | sed "s/^{/{\"way\": \"$way\", \"turn\": $turn, /" >> out_page/maps.jsonl
  done; done; done
  say "maps: $(grep -c '' out_page/maps.jsonl) figures"
fi
if want kernels && [ -n "${KERNELS:-}" ]; then
  [ -e models/qwen4/T-Qwen4-35B-A3B-8.9GB-00002-of-00002.gguf ] || fetch qwen4 T-Qwen4-35B-A3B-GGUF "T-Qwen4-35B-A3B-8.9GB-*"
  git init -q kernels && git -C kernels fetch -q --depth 1 https://github.com/TernaryNet/llama.cpp "$KERNELS" && git -C kernels checkout -q FETCH_HEAD && mkdir -p out_page/kernels &&
    (cd out_page/kernels && GOMP_SPINCOUNT=300000 STEPS="${STEPS:-R}" MODEL="$W/models/qwen4/T-Qwen4-35B-A3B-8.9GB-00001-of-00002.gguf" PLE="$W/models/qwen4/T-Qwen4-35B-A3B-8.9GB-00002-of-00002.gguf" WORK="$W/cpu_trees" \
      timeout 2700 bash "$W/kernels/scripts/cpu-speed/pc.sh" > run.log 2>&1; tail -n 1 cpu_speed_pc.txt) | while IFS= read -r l; do say "kernels: $l"; done || bad "kernels"
fi
cp out_page/experts_tier.jsonl out_page/compare.jsonl 2> /dev/null
tar -czf results.tar.gz -C out_page . || bad "no results to pack"
say "PC_DONE, $BAD problems"
exit $((BAD > 0))
