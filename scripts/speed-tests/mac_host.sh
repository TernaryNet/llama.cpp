#!/bin/bash
# mac_host.sh WORK: the calculator's part of one day on a rented Mac (Apple silicon, 24 or 32 GB). For each model: build its
# release with Metal, fetch the file, run its corners, then a real chat with and without the draft model. Goes on after a
# failure; the same line again goes on where it stopped. No administrator rights. Everything it fetches is public.
# Written for the bash 3.2 that macOS brings.
set -uo pipefail
[ $# -eq 1 ] || { echo "usage: mac_host.sh WORK" >&2; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd); mkdir -p "$1/out/logs" "$1/bin" "$1/models" "$1/src" && cd "$1" || exit 2
T0=$(date +%s); BAD=0
minutes() { echo $((($(date +%s) - T0) / 60)); }
say() { echo "[$(minutes) min] $*" | tee -a out/logs/host.txt; }
bad() { BAD=$((BAD + 1)); say "!! $*"; }
[ "$(uname -s)" = Darwin ] || { echo "this script is for a Mac" >&2; exit 2; }
xcode-select -p > /dev/null 2>&1 || { echo "the command line tools of Xcode are missing: xcode-select --install" >&2; exit 3; }
caffeinate -dims -w $$ &  # no sleep while this script runs
[ -x tools/bin/hf ] || { python3 -m venv tools && tools/bin/pip -q install --upgrade pip && tools/bin/pip -q install cmake ninja "huggingface_hub[hf_xet]"; } > out/logs/pip.txt 2>&1 || bad "tools, see out/logs/pip.txt"
export PATH=$PWD/tools/bin:$PATH HF_HOME=$PWD/hfhome HF_XET_HIGH_PERFORMANCE=1 HF_HUB_DISABLE_TELEMETRY=1
{ sw_vers; sysctl -n machdep.cpu.brand_string hw.memsize hw.perflevel0.physicalcpu hw.perflevel1.physicalcpu; sysctl iogpu.wired_limit_mb; sysctl hw.optional.arm | grep -i sme; system_profiler SPDisplaysDataType; xcodebuild -version; df -h .; } > out/logs/machine.txt 2>&1
say "$(sysctl -n machdep.cpu.brand_string), $(($(sysctl -n hw.memsize) / 1073741824)) GB, macOS $(sw_vers -productVersion)"
ask() { python3 -I - "$HERE/corners_mac.json" "$@" <<'PY'
import json, re, sys
d, what, m = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
x = d["models"][m]
many = re.sub(r"00001-of-\d+\.gguf$", "", x["file"])
print({"tag": x["tag"], "repo": x["repo"], "file": x["file"], "files": "--include " + many + "*" if many != x["file"] else " ".join(filter(None, (x["file"], x["table"])))}[what])
PY
}
for m in ${MODELS:-qwen4 inkling qwen4-98 nano qwen38}; do
  tag=$(ask tag "$m")
  if [ ! -x "bin/$tag/llama-server" ]; then
    { [ -d "src/$tag" ] || git clone -q --depth 1 -b "$tag" https://github.com/TernaryNet/llama.cpp "src/$tag"; } &&
      cmake -S "src/$tag" -B "src/$tag/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_CURL=OFF > "out/logs/build_$tag.txt" 2>&1 &&
      ninja -C "src/$tag/build" llama-bench llama-batched-bench llama-completion llama-server >> "out/logs/build_$tag.txt" 2>&1 &&
      ln -sfn "$PWD/src/$tag/build/bin" "bin/$tag" && say "built $tag" || { bad "build of $tag, see out/logs/build_$tag.txt"; continue; }
  fi
  s=$(date +%s); set -f  # the pattern is for hf, not for the shell
  # shellcheck disable=SC2046
  hf download "$(ask repo "$m")" $(ask files "$m") --local-dir "models/$m" > "out/logs/fetch_$m.txt" 2>&1 || { set +f; bad "download of $m"; continue; }
  set +f; say "$m fetched in $(($(date +%s) - s)) s"
  python3 "$HERE/run_corners.py" out --corners "$HERE/corners_mac.json" --on m4 --model "$m" --tools bin --models "models/$m" --source "rented Mac mini M4" || bad "$m: not every corner has a full result"
  # a real chat, with the commands that the page hands out
  B=bin/$tag/llama-server; D=models/$m
  case $m in
    qwen4)
      set -- "$B" -m $D/T-Qwen4-35B-A3B-8.9GB-00001-of-00002.gguf --ple $D/T-Qwen4-35B-A3B-8.9GB-00002-of-00002.gguf -ot per_layer_token_embd=CPU -ngl 999 -c 16384 -np 1 -fa on --jinja
      python3 "$HERE/serve_test.py" out/chat.jsonl "$m-plain" -- "$@" || bad "$m chat"
      python3 "$HERE/serve_test.py" out/chat.jsonl "$m-draft" -- "$@" --spec-type draft-mtp --spec-draft-n-max 1 || bad "$m chat with the draft model" ;;
    inkling)
      hf download "$(ask repo "$m")" inkling2mini_dspark_q8_0.gguf --local-dir "$D" >> "out/logs/fetch_$m.txt" 2>&1 || bad "download of the draft model"
      set -- "$B" -m $D/T-Inkling2-Mini.gguf -ngl 999 -c 16384 -np 1 -fa on
      python3 "$HERE/serve_test.py" out/chat.jsonl "$m-plain" -- "$@" || bad "$m chat"
      python3 "$HERE/serve_test.py" out/chat.jsonl "$m-draft" -- "$@" -md "$D/inkling2mini_dspark_q8_0.gguf" -ngld 999 --spec-type draft-dspark --spec-draft-n-max 4 --spec-draft-n-ubatch 64 || bad "$m chat with the draft model" ;;
  esac
done
# how fast this Mac's drive hands over random pieces of experts, through the mapped file and around the file cache
if cc -O2 -pthread "$HERE/drive_test.c" -o drive_test 2> out/logs/drive_test.txt; then
  find models -name '*.gguf*' -size +1000000k -exec ./drive_test -t "${DRIVE_S:-8}" -r 1,2,4,8,16 -m macdq {} + > out/drive_test.txt 2>&1 || bad "drive test"
  tail -n +2 out/drive_test.txt | while read -r line; do say "$line"; done
else
  bad "drive_test.c does not build"
fi
tar -czf results_mac.tar.gz out && say "MAC_DONE, $(grep -c '' out/measured.jsonl 2> /dev/null || echo 0) figures, $BAD problems: copy results_mac.tar.gz"
exit $((BAD > 0))
