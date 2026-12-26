#!/bin/bash
# mac_drives.sh WORK NAME [FOLDER]: models that are larger than the Mac's memory, with their experts on a drive, today's releases.
#
#   WORK     the folder of mac_host.sh, with the programs in bin/ and the models in models/, on a fast drive
#   NAME     what the results call the drive
#   FOLDER   on another drive: each model is copied there, runs from there, and its copy is deleted before the next one.
#            The tables of T-DeepSeek stay in WORK: 111 GB of which an answer reads little
#   MODELS   which ones, for example "nano qwen38"; the default is all four, and qwen4 for a FOLDER
#   BUILD    release (default: the tags that the model cards name) or branch (the heads of the release branches, built if they are missing)
#   WAYS     cpu (default: the processor alone) and metal (everything but the routed experts on the graphics part), or both: "cpu metal"
#
# Written for the bash 3.2 that macOS brings.
set -uo pipefail
[ $# -ge 2 ] || { echo "usage: mac_drives.sh WORK NAME [FOLDER]" >&2; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd); cd "$1" && W=$(pwd -P) || exit 2
NAME=$2; TO=${3:-}; BAD=0; T0=$(date +%s)
[ -z "$TO" ] || { [ -w "$TO" ] && TO=$(cd "$TO" && pwd -P)/speed_tests && mkdir -p "$TO"; } || { echo "no folder to write in" >&2; exit 2; }
say() { echo "[$((($(date +%s) - T0) / 60)) min] $NAME: $*" | tee -a out/logs/drives.txt; }
bad() { BAD=$((BAD + 1)); say "!! $*"; }
caffeinate -dims -w $$ &
[ -d trial ] || git clone -q --depth 1 -b experts-tier-trial https://github.com/TernaryNet/llama.cpp trial || { echo "no clone of the counters" >&2; exit 3; }
CORES=$(sysctl -n hw.perflevel0.physicalcpu)
[ ! -d tools/bin ] || export PATH=$W/tools/bin:$PATH
for m in ${MODELS:-nano qwen38 flash deepseek ${TO:+qwen4}}; do
  chars=4000; answers=4; more="--jinja --temp 1.0 --top-p 1.0"
  case $m in
    qwen4) tag=qwen4; run="-m T-Qwen4-35B-A3B-8.9GB-00001-of-00002.gguf --ple T-Qwen4-35B-A3B-8.9GB-00002-of-00002.gguf"; answers=8; chars=16000 ;;
    nano) tag=t-nemochonk-v1.0-ce0c72e; run="-m T-NemoChonk-Nano-95B-A7B-Preview.gguf"; answers=8 ;;
    qwen38) tag=t-qwen3.8-v2-4fa92f1; run="-m T-Qwen3.8-Flash-Next.gguf --ple T-Qwen3.8-Flash-Next-ngram-IQ4_NL.gguf_file"; answers=8 ;;
    flash) tag=t-nemochonk-v1.0-ce0c72e; run="-m T-NemoChonk-Flash-422B-A24B-Preview-00001-of-00003.gguf" ;;
    deepseek) tag=t-ds4.1-v1.1-e527761; run="-m T-DeepSeek-V4.1-Flash-1214-00001-of-00005.gguf" ;;
    *) bad "no model $m"; continue ;;
  esac
  if [ "${BUILD:-release}" = branch ]; then
    case $m in qwen4*) tag=qwen4 ;; nano|flash) tag=nemochonk-upstream-1 ;; qwen38) tag=qwen38 ;; deepseek) tag=deepseek ;; esac
    if [ ! -x "bin/$tag/llama-server" ]; then
      { [ -d "src/$tag" ] || git clone -q --depth 1 -b "$tag" https://github.com/TernaryNet/llama.cpp "src/$tag"; } &&
        cmake -S "src/$tag" -B "src/$tag/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF > "out/logs/build_$tag.txt" 2>&1 &&
        ninja -C "src/$tag/build" llama-bench llama-batched-bench llama-completion llama-server >> "out/logs/build_$tag.txt" 2>&1 && ln -sfn "$PWD/src/$tag/build/bin" "bin/$tag" || bad "build of $tag"
    fi
  fi
  [ -x "bin/$tag/llama-server" ] || { bad "$m: no program bin/$tag"; continue; }
  say "$m with $tag at $(git -C "src/$tag" rev-parse --short=9 HEAD)"
  P=page/$m; rm -rf "$P"; mkdir -p "$P"; ln -s "$(dirname "$(cd "bin/$tag" && pwd -P)")" "$P/build"
  ok=1
  for f in "models/$m"/*.gguf*; do
    n=${f##*/}; from=$W/$f
    case $n in mmproj*|mtp-*|dspark-*) continue ;; esac
    if [ -n "$TO" ] && [ "$n" != T-DeepSeek-V4.1-Flash-1214-00004-of-00005.gguf ]; then
      cp "$f" "$TO/$n" || { ok=0; break; }
      from=$TO/$n
    fi
    ln -s "$from" "$P/$n"
  done
  [ $ok = 1 ] && { sync; sleep 20; } || bad "$m: the copy failed"
  if [ $ok = 1 ]; then
    for w in ${WAYS:-cpu}; do
      case $w-$m in
        *-qwen4) way="-ngl 999 -ot per_layer_token_embd=CPU -fa on" ;;
        metal-*) way="-ngl 999 -ot per_layer_token_embd=CPU -ot 'ffn_.*_(exps|map)=CPU' -fa on --no-repack --threads ${THREADS:-$CORES}" ;;
        *) way="-ngl 0 -dev none --no-repack --threads ${THREADS:-$CORES}" ;;
      esac
      l=out/logs/drives_${NAME}_${m}_${w}_${BUILD:-release}.txt
      python3 "$HERE/drive_models_mac.py" trial . "$m" "$NAME-$w-${BUILD:-release}" "$answers" "$chars" "./build/bin/llama-server $run $way -c 16384 -np 1 --cache-ram 512 $more" > "$l" 2>&1 &&
        say "$(tail -n 1 "$l")" || bad "$m $w: $(tail -n 1 "$l")"
    done
  fi
  [ -z "$TO" ] || rm -f "$TO"/*.gguf "$TO"/*.gguf_file
done
say "DRIVES_DONE, $BAD problems"
exit $((BAD > 0))
