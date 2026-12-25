#!/bin/bash
# home_pc.sh WORK [MODEL...]: the short list of speed tests on one home PC with an NVIDIA card.
#
#   MODEL  qwen4 (default), inkling, nano, qwen38 or flash
#   WORK   a directory on the SSD with room for the largest of them and 10 GB more
#
# The first model takes about 40 minutes: one build, a download of 32 GB, then ten to fifteen minutes of tests. Wants Linux
# and CUDA's compiler, for example the image nvidia/cuda:13.2.1-devel-ubuntu24.04. Everything it fetches is public: no key,
# no login. It goes on after a failure, and the same line again goes on where it stopped. Results are in WORK/out from the
# first test on, and in WORK/results.tar.gz at the end.
set -uo pipefail
[ $# -ge 1 ] || { echo "usage: home_pc.sh WORK [MODEL...]" >&2; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd); W=$1; shift; [ $# -gt 0 ] || set -- qwen4
mkdir -p "$W/out/logs" "$W/bin" "$W/models" "$W/src" && cd "$W" || exit 2
T0=$(date +%s); BAD=0
minutes() { echo $((($(date +%s) - T0) / 60)); }
say() { echo "[$(minutes) min] $*" | tee -a out/logs/host.txt; }
bad() { BAD=$((BAD + 1)); say "!! $*"; }

# branch or tag here, repository there, its files (names with commas, or one pattern), the first file, a table of its own,
# GB, more for run_corners.py
about() {
  case $1 in
    qwen4)   echo "q4-kv-in-ram T-Qwen4-35B-A3B-GGUF T-Qwen4-35B-A3B-8.9GB-* T-Qwen4-35B-A3B-8.9GB-00001-of-00002.gguf - 32 --cache-in-ram" ;;
    inkling) echo "inkling-v1.2-c653d2e T-Inkling2-Mini-GGUF T-Inkling2-Mini.gguf T-Inkling2-Mini.gguf - 8" ;;
    nano)    echo "t-nemochonk-v1.0-ce0c72e T-NemoChonk-Nano-95B-A7B-Preview-GGUF T-NemoChonk-Nano-95B-A7B-Preview.gguf T-NemoChonk-Nano-95B-A7B-Preview.gguf - 25" ;;
    qwen38)  echo "t-qwen3.8-v2-4fa92f1 T-Qwen3.8-Flash-Next-GGUF T-Qwen3.8-Flash-Next.gguf,T-Qwen3.8-Flash-Next-ngram-IQ4_NL.gguf_file T-Qwen3.8-Flash-Next.gguf T-Qwen3.8-Flash-Next-ngram-IQ4_NL.gguf_file 67" ;;
    flash)   echo "t-nemochonk-v1.0-ce0c72e T-NemoChonk-Flash-422B-A24B-Preview-GGUF T-NemoChonk-Flash-422B-A24B-Preview-* T-NemoChonk-Flash-422B-A24B-Preview-00001-of-00003.gguf - 106" ;;
    *)       return 1 ;;
  esac
}
for m; do about "$m" > /dev/null || { echo "unknown model $m" >&2; exit 2; }; done

command -v nvcc > /dev/null || [ -x /usr/local/cuda/bin/nvcc ] || { echo "no CUDA compiler: choose a -devel image" >&2; exit 3; }
export PATH=/usr/local/cuda/bin:$PATH HF_HOME=$PWD/hfhome HF_XET_HIGH_PERFORMANCE=1 HF_HUB_DISABLE_TELEMETRY=1
SUDO=; [ "$(id -u)" = 0 ] || SUDO=sudo
{ $SUDO apt-get update -qq && $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git cmake ninja-build g++ python3-venv pciutils; } > out/logs/apt.txt 2>&1 || bad "apt, see out/logs/apt.txt"
[ -x hfv/bin/hf ] || { python3 -m venv hfv && hfv/bin/pip -q install "huggingface_hub[hf_xet]"; } > out/logs/pip.txt 2>&1 || bad "hf, see out/logs/pip.txt"
export PATH=$PWD/hfv/bin:$PATH
{ nvidia-smi; nvidia-smi --query-gpu=name,memory.total,driver_version,pcie.link.gen.max,pcie.link.gen.gpumax,pcie.link.width.max,power.limit --format=csv; lscpu; free -g; df -h .; cmake --version; nvcc --version; } > out/logs/machine.txt 2>&1
say "$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader), $(grep -m 1 'model name' /proc/cpuinfo | cut -d: -f2-), $(nproc) threads, $(free -g | awk 'NR == 2 {print $2}') GB"

# Inkling keeps the experts of a layer in one stack, so the expert cache of llama.cpp takes them (docs/moe-cache.md). Real
# text, since the cache lives from the habits of a text: whole layers on the card against a cache of the same size.
expert_cache() {  # expert_cache TAG MODEL
  local b="src/$1/build" model=$2 vram room k text
  ninja -C "$b" llama-completion >> "out/logs/build_$1.txt" 2>&1 || { bad "llama-completion"; return; }
  vram=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1); text=out/logs/prose.txt
  room=$((vram - 905 - 3000)); [ $room -lt 6000 ] || room=6000  # what the experts may take beside the rest of the model
  k=$((24 - room / 259)); [ $k -gt 0 ] || k=1
  one() {  # one NAME OPTIONS
    local name=$1 log; shift; log="out/logs/cache_${name//[^a-z0-9]/_}.txt"
    timeout 600 "$b/bin/llama-completion" -m "$model" -ngl 999 -c 8192 -f $text -n 384 --ignore-eos -no-cnv --no-display-prompt --seed 7 "$@" > "$log" 2>&1 < /dev/null
    say "expert cache, $name: $(grep -E ' eval time' "$log" | grep -oE '[0-9.]+ tokens per second' | tr '\n' ' ')"
  }
  one "none, $k layers in RAM" -ncmoe $k --no-host
  one "all experts in RAM" -cmoe --no-host
  one "$room MiB" -cmoe -lm none --moe-cache-mib $room
  one "$((room / 2)) MiB" -cmoe -lm none --moe-cache-mib $((room / 2))
  one "$room MiB, half of the misses on the processor" -cmoe -lm none --moe-cache-mib $room --moe-cache-cpu-share 0.5
}

for m; do
  read -r tag repo files first table gb more <<< "$(set -f; about "$m")"
  free=$(($(df --output=avail -B1000000000 . | tail -n 1))); have=$(($(du -sB1000000000 "models/$m" 2> /dev/null | cut -f1) + 0))
  [ $((free + have)) -gt $((gb + 4)) ] || { bad "$m needs $gb GB, the drive has $free"; continue; }
  s=$(date +%s)
  case $files in *"*"*) set_of=(--include "$files") ;; *) IFS=, read -ra set_of <<< "$files" ;; esac
  hf download "TernaryNet/$repo" "${set_of[@]}" --local-dir "models/$m" > "out/logs/fetch_$m.txt" 2>&1 & FETCH=$!
  if [ ! -x "bin/$tag/llama-batched-bench" ]; then
    # a newer CCCL than the toolkit's own: its top-k picks the largest values without sorting all of them
    { [ -d "src/$tag" ] || git clone -q --depth 1 -b "$tag" https://github.com/TernaryNet/llama.cpp "src/$tag"; } > "out/logs/build_$tag.txt" 2>&1 &&
      cmake -S "src/$tag" -B "src/$tag/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_CUDA_CCCL_VERSION=v3.4.3 -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF >> "out/logs/build_$tag.txt" 2>&1 &&
      ninja -C "src/$tag/build" llama-bench llama-batched-bench >> "out/logs/build_$tag.txt" 2>&1 &&
      ln -sfn "$PWD/src/$tag/build/bin" "bin/$tag" && say "built $tag in $(($(date +%s) - s)) s" || { kill $FETCH; bad "build of $tag"; tail -n 15 "out/logs/build_$tag.txt"; continue; }
  fi
  wait $FETCH || { bad "download of $m"; tail -n 3 "out/logs/fetch_$m.txt"; continue; }
  say "$m is here after $(($(date +%s) - s)) s"
  [ "$table" = - ] || more="$more --table models/$m/$table"
  # shellcheck disable=SC2086
  python3 "$HERE/run_corners.py" out --new "models/$m/$first" --id "$m" --tag "$tag" --tools bin --short $more --source "rented home PC" || bad "$m: not every test has a full result"
  [ "$m" != inkling ] || expert_cache "$tag" "models/$m/$first"
  [ $# -eq 1 ] || rm -rf "models/${m:?}"
done
tar -czf results.tar.gz -C out measured.jsonl machines.json state.jsonl logs 2> /dev/null || bad "no results to pack"
say "PC_DONE, $(grep -c '' out/measured.jsonl 2> /dev/null || echo 0) figures, $BAD problems"
exit $((BAD > 0))
