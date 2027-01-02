#!/bin/bash
# survey.sh WORK COMMIT PART...: the speed tests of one PC, from nothing to a packed result. Everything it fetches is public.
#
#   WORK     a directory on the SSD
#   COMMIT   of this repository, 40 digits: what is built for all models but those that name a branch of their own below
#   PART     MODEL        the short list of run_corners.py: on the card, with the experts in RAM, on the processor alone
#            drive:MODEL:MIB[,MIB...]   experts_drive.py with these sizes; also auto, all, mapped (see there)
#            alone:MODEL:MIB[,MIB...]   the same without the card
#            same:MODEL:MIB,mapped      are the answers the same as from the mapped file? Two questions and a long text
#            users:MODEL  several chats at once on the card
#            agent:MODEL:EFFORT[,EFFORT]   agent_tasks.py: a few everyday jobs with tools, written down step by step, with the model on the card
#            drafts:MODEL:MIB[,MIB...]   text_drafts.py: guesses from the text itself, with and without, on four texts
#            page:MODEL:PC   the calculator's own commands for PC, word for word (page_commands.json)
#            whole:MODEL:SIZES:LAYERS[:WORDS]   whole_model.py, for a model without experts: its files of these sizes (M,S), all on the card
#                         and with so many layers there (40,26; d30: beside the draft model); words: alone,only
#            test         the tests of the experts and of the card's products that come with the build
#
# MODEL is a name from `about` below, or REPOSITORY/FIRST-FILE for one that is not there. Models are fetched one after the other,
# beside the build but never beside a test, and removed when no later part needs them. With BUDGET=MINUTES nothing new starts after that.
# Wants Linux and CUDA's compiler, for example the image nvidia/cuda:13.2.1-devel-ubuntu24.04. It goes on after a failure, and the
# same line again goes on where it stopped. WORK/results.tar.gz is written anew after each part; the last line says PC_DONE.
set -uo pipefail
[ $# -ge 3 ] || { sed -n '2,19p' "$0" >&2; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd); W=$1; COMMIT=$2; shift 2
[[ $COMMIT =~ ^[0-9a-f]{40}$ ]] || { echo "COMMIT has 40 digits" >&2; exit 2; }
mkdir -p "$W/out/logs" "$W/models" "$W/src" && cd "$W" || exit 2
W=$PWD; T0=$(date +%s); BAD=0; L=out/logs; BUDGET=${BUDGET:-100000}
minutes() { echo $((($(date +%s) - T0) / 60)); }
say() { echo "[$(minutes) min] $*" | tee -a out/survey.txt; }
bad() { BAD=$((BAD + 1)); say "!! $*"; }
pack() { tar -czf results.new -C . --exclude='*.gguf*' out 2> /dev/null && mv results.new results.tar.gz; }

# repository, its files (names with commas, or one pattern), the first file, a table of its own, GB, branch or tag if not COMMIT, flags of the table
about() {
  case $1 in
    qwen4)    echo "T-Qwen4-35B-A3B-GGUF T-Qwen4-35B-A3B-8.9GB-* T-Qwen4-35B-A3B-8.9GB-00001-of-00002.gguf - 32 - table" ;;
    inkling)  echo "T-Inkling2-Mini-GGUF T-Inkling2-Mini.gguf T-Inkling2-Mini.gguf - 8 inkling-v1.4-e36e5bd -" ;;
    nano)     echo "T-NemoChonk-Nano-95B-A7B-Preview-GGUF T-NemoChonk-Nano-95B-A7B-Preview.gguf T-NemoChonk-Nano-95B-A7B-Preview.gguf - 25 - -" ;;
    qwen38)   echo "T-Qwen3.8-Flash-Next-GGUF T-Qwen3.8-Flash-Next.gguf,T-Qwen3.8-Flash-Next-ngram-IQ4_NL.gguf_file,mtp-T-Qwen3.8-Flash-Next-Q8_0.gguf T-Qwen3.8-Flash-Next.gguf T-Qwen3.8-Flash-Next-ngram-IQ4_NL.gguf_file 71 - -" ;;
    flash)    echo "T-NemoChonk-Flash-422B-A24B-Preview-GGUF T-NemoChonk-Flash-422B-A24B-Preview-0* T-NemoChonk-Flash-422B-A24B-Preview-00001-of-00003.gguf - 106 - -" ;;
    deepseek) echo "T-DeepSeek-V4.1-Flash-1214-GGUF T-DeepSeek-V4.1-Flash-1214-0* T-DeepSeek-V4.1-Flash-1214-00001-of-00005.gguf - 242 - table" ;;
    glimmer)  echo "T-Muse-Glimmer-1.5-30B-GGUF T-Muse-Glimmer-1.5-30B-TNQ2_0_M.gguf,T-Muse-Glimmer-1.5-30B-TNQ2_0_S.gguf,dflash-T-Muse-Glimmer-1.5-30B.gguf,mmproj-T-Muse-Glimmer-1.5-30B.gguf T-Muse-Glimmer-1.5-30B-TNQ2_0_M.gguf - 23 - -" ;;
    glimmer-l) echo "T-Muse-Glimmer-1.5-30B-GGUF T-Muse-Glimmer-1.5-30B-TNQ2_0_L.gguf,dflash-T-Muse-Glimmer-1.5-30B.gguf,mmproj-T-Muse-Glimmer-1.5-30B.gguf T-Muse-Glimmer-1.5-30B-TNQ2_0_L.gguf - 17 - -" ;;
    glm)      echo "T-GLM-5.4-GGUF T-GLM-5.4-TNQ2_0_S-0* T-GLM-5.4-TNQ2_0_S-00001-of-00005.gguf - 182 - -" ;;
    */*.gguf) local f=${1#*/}; echo "${1%%/*} ${f/00001-of-/*} $f - ${GB:-100} - -" ;;
    *)        return 1 ;;
  esac
}
model_of() { case $1 in test) ;; drive:* | alone:* | same:* | users:* | agent:* | page:* | drafts:* | whole:*) local x=${1#*:}; echo "${x%%:*}" ;; *) echo "$1" ;; esac; }
for p; do m=$(model_of "$p"); [ -z "$m" ] || about "$m" > /dev/null || { echo "unknown model in $p" >&2; exit 2; }; done

command -v nvcc > /dev/null || [ -x /usr/local/cuda/bin/nvcc ] || { echo "no CUDA compiler: choose a -devel image" >&2; exit 3; }
export PATH=/usr/local/cuda/bin:$PATH HF_HOME=$W/hfhome HF_XET_HIGH_PERFORMANCE=1 HF_HUB_DISABLE_TELEMETRY=1 DEBIAN_FRONTEND=noninteractive GOMP_SPINCOUNT=300000
SUDO=; [ "$(id -u)" = 0 ] || SUDO=sudo
{ $SUDO apt-get update -qq && $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git cmake ninja-build g++ python3-venv pciutils; } > $L/apt.txt 2>&1 || bad "apt, see apt.txt"
[ -x hfv/bin/hf ] || { python3 -m venv hfv && hfv/bin/pip -q install "huggingface_hub[hf_xet]"; } > $L/pip.txt 2>&1 || bad "hf, see pip.txt"
export PATH=$W/hfv/bin:$PATH
ahead() { cat "/sys/class/block/$(basename "$(findmnt -no SOURCE -T "$W" | sed 's/\[.*//')")/queue/read_ahead_kb" 2> /dev/null || cat /sys/block/nvme0n1/queue/read_ahead_kb 2> /dev/null || echo unknown; }
{ nvidia-smi; lscpu; free -g; df -h "$W"; uname -r; g++ --version | head -n 1; echo "read-ahead of the drive: $(ahead) KB"; cat /proc/swaps; cat /sys/fs/cgroup/memory.max /sys/fs/cgroup/cpu.max
  for d in /sys/block/nvme*; do [ -e "$d" ] && echo "${d##*/} $(cat "$d/device/model" 2> /dev/null) $(cat "$d/device/device/current_link_speed" "$d/device/device/current_link_width" 2> /dev/null | tr '\n' ' ')"; done; } > $L/machine.txt 2>&1
say "$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader), $(grep -m 1 'model name' /proc/cpuinfo | cut -d: -f2-), $(nproc) threads, $(free -g | awk 'NR == 2 {print $2}') GB, $(df --output=avail -B1000000000 . | tail -n 1 | tr -d ' ') GB free on the drive, read-ahead $(ahead) KB"
# threads of the whole machine that are busy while we do nothing: other tenants and the host count as well
busy() { local a b; a=$(awk '/^cpu /{print $2+$3+$4+$7+$8+$9}' /proc/stat); sleep 10; b=$(awk '/^cpu /{print $2+$3+$4+$7+$8+$9}' /proc/stat); awk -v d=$((b - a)) 'BEGIN{printf "%.1f", d/1000}'; }
B=$(busy); say "busy threads beside us: $B of $(grep -c ^processor /proc/cpuinfo)"
awk -v b="$B" -v n="$(grep -c ^processor /proc/cpuinfo)" 'BEGIN{exit !(b > 0.06*n + 0.3)}' && { bad "NOT QUIET, nothing is measured here"; pack; say "PC_DONE, $BAD problems"; exit 1; }

tree() {  # tree NAME REF: fetched and built; REF is a commit, a branch or a tag
  local d=src/$1 i
  [ ! -x "$d/build/bin/llama-server" ] || { touch models/configured; return 0; }
  for i in 1 2 3 4 5; do
    rm -rf "$d"; git init -q "$d" && git -C "$d" fetch -q --depth 1 https://github.com/TernaryNet/llama.cpp "$2" > "$L/clone_$1.txt" 2>&1 && git -C "$d" checkout -q FETCH_HEAD && break
    sleep $((10 * i))
  done
  [ -e "$d/CMakeLists.txt" ] || { bad "no clone of $2"; return 1; }
  local t=ON tests=(test-cpu-experts test-experts-file)
  [ -e "$d/tests/test-cpu-experts.cpp" ] || { t=OFF; tests=(); }
  # for this card only: all generations take three times as long
  local cc; cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '. ')
  # (this step fetches a library from GitHub, which a busy line or a lost name server can break)
  for i in 1 2 3; do
    cmake -S "$d" -B "$d/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON ${cc:+-DCMAKE_CUDA_ARCHITECTURES=$cc} -DGGML_CUDA_CCCL_VERSION=v3.4.3 -DLLAMA_BUILD_TESTS=$t -DLLAMA_BUILD_EXAMPLES=OFF > "$L/build_$1.txt" 2>&1 && break
    rm -rf "$d/build"; sleep $((20 * i))
  done
  touch models/configured
  [ -e "$d/build/build.ninja" ] && ninja -C "$d/build" llama-bench llama-batched-bench llama-server "${tests[@]}" >> "$L/build_$1.txt" 2>&1 &&
    say "built $1 at $(git -C "$d" rev-parse --short=9 HEAD)" || { bad "build of $1: $(grep -m 1 -iE 'error|failed' "$L/build_$1.txt" | cut -c1-150)"; return 1; }
}
tree_of() { local r repo files first table gb ref rest; r=$(set -f; about "$1"); read -r repo files first table gb ref rest <<< "$r"; [ "$ref" = - ] && echo "main $COMMIT" || echo "$1 $ref"; }

fetch() {  # fetch MODEL: waits for room, then tries three times, the last time with the plain protocol
  local m=$1 repo files first table gb ref rest i set_of; read -r repo files first table gb ref rest <<< "$(set -f; about "$m")"
  local d=models/${m//\//_}
  [ ! -e "$d/done" ] || return 0
  for i in $(seq 240); do
    [ $(($(df --output=avail -B1000000000 . | tail -n 1) + $(du -sB1000000000 "$d" 2> /dev/null | cut -f1) + 0)) -lt $((gb + 6)) ] || break
    [ "$i" -lt 240 ] || return 1
    sleep 30
  done
  case $files in *"*"*) set_of=(--include "$files") ;; *) IFS=, read -ra set_of <<< "$files" ;; esac
  for i in 1 2 3; do
    [ "$i" -lt 3 ] || export HF_HUB_DISABLE_XET=1
    flock models/line hf download "TernaryNet/$repo" "${set_of[@]}" --local-dir "$d" >> "$L/fetch_${m//\//_}.txt" 2>&1 && touch "$d/done" && return 0
    sleep 20
  done
  return 1
}

measure() {  # measure PART
  local p=$1 m name size repo files first table gb ref rest tree
  m=$(model_of "$p"); read -r repo files first table gb ref rest <<< "$(set -f; about "$m")"
  read -r tree ref <<< "$(tree_of "$m")"; name=${m##*/}; name=${name%-00001*}
  local d=$W/models/${m//\//_} bin=$W/src/$tree/build/bin more=() tag; tag=$(git -C "src/$tree" rev-parse --short=9 HEAD)
  case $p in
    drive:* | alone:* | same:*)
      size=${p##*:}; [ "$table" = - ] || more+=(--ple "$d/$table"); [ "$rest" != table ] || more+=(--table); [[ $p != alone:* ]] || more+=(--alone); [[ $p != same:* ]] || more+=(--same --answers 2 --prompts 4000)
      [ -x drive_test ] || gcc -O2 -pthread "$HERE/drive_test.c" -o drive_test 2> $L/drive_build.txt || bad "drive_test"
      [ -e "$L/drive_$tree-$name.txt" ] || { ./drive_test -t 4 -p 256 -c 256 -r 1,4,8,12,16 -m dq "$d"/*.gguf > "$L/drive_$tree-$name.txt" 2>&1; cp "$L/drive_$tree-$name.txt" "out/drive_$name.txt"; say "drive: $(grep 'mode d, 12' "out/drive_$name.txt" | tr -s ' ')"; }
      python3 "$HERE/experts_drive.py" out "$name" --server "$bin/llama-server" --model "$d/$first" --ram "$size" --tag "$tag" "${more[@]}" > "$L/$(echo "$p" | tr ':/,' '___').txt" 2>&1 || bad "$p"
      while IFS= read -r l; do say "$l"; done < <(grep -v '^Traceback' "$L/$(echo "$p" | tr ':/,' '___').txt" | tail -n 12) ;;
    agent:*)
      command -v node > /dev/null || { $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq nodejs; } > $L/apt_node.txt 2>&1 || bad "node"
      [ "$table" = - ] || more+=(--ple "$d/$table")
      python3 "$HERE/agent_tasks.py" out --server "$bin/llama-server" --model "$d/$first" --name "$name" --tag "$tag" --effort "${p##*:}" --flags "-ngl 999 -fit off -fa on$([ "$rest" = table ] || [ "$table" != - ] && echo ' -ot per_layer_token_embd=CPU')" "${more[@]}" > "$L/agent_$name.txt" 2>&1 || bad "$p: not every job passed"
      while IFS= read -r l; do say "agent, $l"; done < <(grep -v '^Traceback' "$L/agent_$name.txt" | tail -n 14) ;;
    drafts:*)
      [ "$table" = - ] || more+=(--ple "$d/$table"); [ "$rest" != table ] || more+=(--table)
      local own; own=$(ls "$d"/mtp-*.gguf 2> /dev/null | head -n 1); [ -z "$own" ] || more+=(--drafter "$own")
      python3 "$HERE/text_drafts.py" out "$name" --server "$bin/llama-server" --model "$d/$first" --ram "${p##*:}" --tag "$tag" "${more[@]}" > "$L/drafts_$name.txt" 2>&1 || bad "$p"
      while IFS= read -r l; do say "$l"; done < <(grep -v '^Traceback' "$L/drafts_$name.txt" | cut -c1-420 | tail -n 12) ;;
    whole:*)  # whole:MODEL:SIZES:LAYERS[:WORDS], for models without experts
      local sizes parts words f; IFS=: read -r _ _ sizes parts words <<< "$p"
      for size in ${sizes//,/ }; do
        f=$(ls "$d"/T-*"_$size.gguf"); more=(--drafter "$(ls "$d"/dflash-*.gguf)" --vision "$(ls "$d"/mmproj-*.gguf)"); [[ $words != *alone* ]] || more+=(--alone); [[ $words != *only* ]] || more+=(--only)
        python3 "$HERE/whole_model.py" out "${m%-l}-${size,,}" --server "$bin/llama-server" --model "$f" --parts "$parts" --tag "$tag" --draft-flags "--spec-type draft-dflash2 --spec-draft-n-max 3" --sampling '{"temperature": 1.0, "top_p": 0.95, "top_k": 64}' "${more[@]}" > "$L/whole_$size.txt" 2>&1 || bad "$p $size"
        while IFS= read -r l; do say "$l"; done < <(grep -v '^Traceback' "$L/whole_$size.txt" | cut -c1-400 | tail -n 12)
      done ;;
    page:*)
      python3 "$HERE/page_commands.py" "$W" "$HERE/page_commands.json" "${p##*:}" --only "$m " --tree "$tree" --out out/page > "$L/page_$name.txt" 2>&1 || bad "$p"
      while IFS= read -r l; do say "page, $l"; done < <(grep -v '^Traceback' "$L/page_$name.txt" | cut -c1-330 | tail -n 9) ;;
    users:*)
      python3 "$HERE/run_corners.py" out --new "$d/$first" --id "$name" --tag "$tag" --tools "$bin" --short --users --source "rented home PC" || bad "$p" ;;
    *)
      [ "$table" = - ] || more+=(--table "$d/$table")
      ! "$bin/llama-bench" --help 2>&1 | grep -q -- --experts-ram || more+=(--in-file)
      python3 "$HERE/run_corners.py" out --new "$d/$first" --id "$name" --tag "$tag" --tools "$bin" --short --cache-in-ram "${more[@]}" --source "rented home PC" | tee -a $L/corners.txt | grep -E "ok,|failed|timeout|cores" || bad "$p: not every test has a full result" ;;
  esac
}

# what is needed, in order
rm -f models/configured; tree main "$COMMIT" & BUILD=$!
PARTS=("$@"); ORDER=(); for p in "${PARTS[@]}"; do m=$(model_of "$p"); [ -z "$m" ] || [[ " ${ORDER[*]} " == *" $m "* ]] || ORDER+=("$m"); done
# the models take the whole line, so they wait until the build has what it needs
( for i in $(seq 60); do [ ! -e models/configured ] || break; sleep 5; done; for m in "${ORDER[@]}"; do fetch "$m" && echo "$m" >> models/here || echo "$m" >> models/failed; done ) & FETCHER=$!
touch models/here models/failed; exec 9> models/line
wait $BUILD || { [ "${#ORDER[@]}" -gt 1 ] || { kill $FETCHER; pack; say "PC_DONE, $BAD problems, nothing was built"; exit 1; }; }
for i in "${!PARTS[@]}"; do
  p=${PARTS[$i]}
  [ "$(minutes)" -lt "$BUDGET" ] || { bad "$p: no time left"; continue; }
  if [ "$p" = test ]; then
    b=src/main/build/bin; $b/test-cpu-experts > $L/test_cpu.txt 2>&1; say "test-cpu-experts: exit $?, $(tail -n 1 $L/test_cpu.txt | cut -c1-120)"
    (cd /tmp && "$W/$b/test-experts-file") > $L/test_file.txt 2>&1; say "test-experts-file: exit $?, $(tail -n 1 $L/test_file.txt | cut -c1-120)"; continue
  fi
  m=$(model_of "$p"); read -r t ref <<< "$(tree_of "$m")"
  [ -x "src/$t/build/bin/llama-server" ] || tree "$t" "$ref" || continue
  while ! grep -qxF "$m" models/here && ! grep -qxF "$m" models/failed; do sleep 5; done
  grep -qxF "$m" models/here || { bad "$p: no model"; continue; }
  # a download takes cores, memory and the drive: it and a test take turns
  flock 9; say "$p starts"; measure "$p"; flock -u 9
  later=0; for q in "${PARTS[@]:$((i + 1))}"; do [ "$(model_of "$q")" != "$m" ] || later=1; done
  [ $later = 1 ] || rm -rf "models/${m//\//_}"
  pack
done
wait $FETCHER 2> /dev/null
say "busy threads beside us: $(busy)"; say "PC_DONE, $(cat out/measured.jsonl out/experts_drive.jsonl 2> /dev/null | grep -c '') figures, $BAD problems"; pack
exit $((BAD > 0))
