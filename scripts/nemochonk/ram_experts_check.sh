#!/usr/bin/env bash
# NemoChonk Nano and Flash on one card with the routed experts in system RAM, as the release serves them, and the same
# with the experts' map tables in system RAM too. Two ways of putting the experts on the CPU are compared:
#
#   EXPS  -ot "ffn_.*_exps=CPU"          the cards' command (3b)
#   MAPS  -ot "ffn_.*_(exps|map)=CPU"    the ffn_*_map_lo / _hi tables as well, so a layer's expert work does not
#                                        come back to the card for them
#
# For each model and each form: llama-server's own load with the card's command (GPU memory from nvidia-smi, the
# server's resident memory, anonymous and file-backed, from /proc), llama-batched-bench as the cards' speed table
# measures (a 512-token prompt, 256 generated, one request; rounds EXPS, MAPS, EXPS, MAPS) and llama-bench
# (-p 512 -n 64 --no-host 1, the same rounds). Then, for each model, MAPS with the weights loaded into memory rather
# than mapped from the file (-lm none, which the loader suggests when tensors are put on the CPU): two batched-bench
# rounds and the server's load. Nano also: a read-back of a short text under both forms, which should
# agree to the bit; its card's "One GPU, everything on the GPU" memory row; and last, CPU only with the card hidden
# (its card's "CPU only" speed and memory rows). Each run's graph splits are kept from its log.
# The numbers are in logs/, bench/, mem/, readback/ and summary.json; the trial judges nothing.
#
#   ram_experts_check.sh FORK_DIR OUT_DIR WORK_DIR
#
#   FORK_DIR   this repository, checked out at the commit under test
#   OUT_DIR    what is kept: logs/, bench/, mem/, readback/, summary.json
#   WORK_DIR   scratch: the build and both models (about 135 GB)
#
# Environment: DEADLINE_S (default 8400), JOBS, CUDA_ARCH, NVCC, TRIAL_PORT (the server's, default 8089). For a dry run
# on a desk with no card: GGML_CUDA=OFF and TRIAL_MODEL, a small file of the models' architecture in place of both
# downloads.
set -uo pipefail
TRIAL_MODEL=${TRIAL_MODEL:-}
fork=$(cd "${1:?fork dir}" && pwd); out=${2:?out dir}; work=${3:?work dir}
mkdir -p "$out/logs" "$out/bench" "$out/mem" "$out/readback" "$work"
out=$(cd "$out" && pwd); work=$(cd "$work" && pwd)
jobs=${JOBS:-$(nproc)}
start=$(date +%s)
deadline=$(( start + ${DEADLINE_S:-8400} ))
summary="$out/summary.json"
echo '{}' > "$summary"
GGML_CUDA=${GGML_CUDA:-ON}
here="$fork/scripts/nemochonk"
# shellcheck source=trial_common.sh
. "$here/trial_common.sh"

NANO_URL=https://huggingface.co/TernaryNet/T-NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/e72519a16a94f41ed21225b1cbada5585e9bb15b
NANO="T-NemoChonk-Nano-95B-A7B-Preview.gguf:c9cc5a5d2c4d3ff366c9c482178865ee42f93b6b5b9ffff237deca77d204bbd1"
FLASH_URL=https://huggingface.co/TernaryNet/T-NemoChonk-Flash-422B-A24B-Preview-GGUF/resolve/8c2ad4eb65d6aed0b90abc96814e6b61a231029e
FLASH="T-NemoChonk-Flash-422B-A24B-Preview-00001-of-00003.gguf:a05875a5a216c9cd6f1df086b0f47b1d17700385a8b348c7939335cd56aa8706
T-NemoChonk-Flash-422B-A24B-Preview-00002-of-00003.gguf:8073b27004a5fe24925b2a1b6c80181645d5b351ba54bcc4c68133933e7038eb
T-NemoChonk-Flash-422B-A24B-Preview-00003-of-00003.gguf:cb9e8c45e8abbd57aad934846b2139e3f84fd04c26d04569bd2d99bb4cbfa7b7"
EXPS='ffn_.*_exps=CPU'
MAPS='ffn_.*_(exps|map)=CPU'
PORT=${TRIAL_PORT:-8089}
B=$work/build/bin

note fork_commit "\"$(git -C "$fork" rev-parse HEAD)\""
note forms "$(python3 -c 'import json,sys; print(json.dumps({"EXPS": sys.argv[1], "MAPS": sys.argv[2]}))' "$EXPS" "$MAPS")"
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader > "$out/logs/cards.txt" 2>&1
note cards "$(python3 -c 'import json,sys; print(json.dumps([l.strip() for l in open(sys.argv[1]) if l.strip()]))' "$out/logs/cards.txt")"
note ram_gb "$(awk '/MemTotal/ {printf "%.1f", $2 / 1048576}' /proc/meminfo)"
lscpu > "$out/logs/lscpu.txt" 2>&1
cores=$(lscpu -p=CORE,SOCKET 2> /dev/null | grep -v '^#' | sort -u | wc -l)
[ "$cores" -gt 0 ] || cores=$(nproc)
note physical_cores "$cores"
nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
[ -x "$nvcc" ] || nvcc=$(command -v nvcc || echo nvcc)
note nvcc "\"$("$nvcc" --version 2>/dev/null | tail -1)\""
GEN=""; command -v ninja > /dev/null && GEN="Ninja"

fetch() { # dir url "name:sha256" lines: each part, held to its sha256 (TRIAL_MODEL: a local file, a desk's)
    local dir=$1 url=$2 parts=$3
    mkdir -p "$work/$dir"
    while IFS= read -r p; do
        [ -n "$p" ] || continue
        local name=${p%%:*} sha=${p##*:}
        if [ -n "$TRIAL_MODEL" ]; then
            ln -sf "$(readlink -f "$TRIAL_MODEL")" "$work/$dir/$name" && echo "a local file: $TRIAL_MODEL"
            return
        fi
        echo "$name"
        curl -fL --retry 5 --retry-delay 10 -o "$work/$dir/$name" "$url/$name" || return 4
        echo "$sha  $work/$dir/$name" | sha256sum -c - || return 5
    done <<< "$parts"
}

bb() { # model -ot [args...]: one request, as the cards' speed table (flash attention and KV cache at their defaults);
    # -lv 4 logs the graph's splits once, at its reserve, and nothing a token
    "$B/llama-batched-bench" -m "$1" -ngl 999 -ot "$2" "${@:3}" -c 4096 -npp 512 -ntg 256 -npl 1 -t "$cores" \
        --output-format jsonl -lv 4
}

bb_cpu() { # model: the same with no card (the card hidden from the build)
    CUDA_VISIBLE_DEVICES="" "$B/llama-batched-bench" -m "$1" -ngl 0 -c 4096 -npp 512 -ntg 256 -npl 1 -t "$cores" \
        --output-format jsonl
}

lb() { # model -ot: llama-bench, as the check was asked for
    "$B/llama-bench" -m "$1" -ngl 999 -ot "$2" --no-host 1 -p 512 -n 64 -t "$cores" -o jsonl
}

mem() { # name model server-args...: the server's own load; GPU memory used (all cards) and its resident memory
    local name=$1 model=$2; shift 2
    local pidfile="$work/server.pid"
    [ -s "$pidfile" ] && kill "$(cat "$pidfile")" 2> /dev/null && sleep 5
    local idle; idle=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2> /dev/null | paste -sd+ | bc 2> /dev/null)
    "$B/llama-server" -m "$model" --port "$PORT" "$@" > "$out/mem/$name.server.log" 2>&1 &
    local pid=$!
    echo "$pid" > "$pidfile"
    trap 'kill $pid 2> /dev/null; exit 143' TERM INT
    local up=0
    for _ in $(seq 360); do
        curl -sf "http://127.0.0.1:$PORT/health" > /dev/null 2>&1 && { up=1; break; }
        kill -0 "$pid" 2> /dev/null || break
        sleep 5
    done
    sleep 5
    local gpu; gpu=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2> /dev/null | paste -sd+ | bc 2> /dev/null)
    grep -E '^(VmRSS|VmHWM|RssAnon|RssFile|RssShmem)' "/proc/$pid/status" > "$out/mem/$name.status" 2> /dev/null
    grep -E '^(MemTotal|MemAvailable|Cached)' /proc/meminfo > "$out/mem/$name.meminfo"
    kill "$pid" 2> /dev/null; wait "$pid" 2> /dev/null; : > "$pidfile"
    python3 - "$out/mem/$name.json" "$up" "${idle:-}" "${gpu:-}" "$out/mem/$name.status" "$*" << 'EOF'
import json, sys
path, up, idle, gpu, status, args = sys.argv[1:7]
num = lambda s: float(s) if s.strip() else None
kib = {}
for line in open(status):
    key, value = line.split(":", 1)
    kib[key + "_kib"] = float(value.split()[0])
json.dump({"up": up == "1", "gpu_idle_mib": num(idle), "gpu_used_mib": num(gpu), **kib, "args": args},
          open(path, "w"), indent=1)
EOF
    [ "$up" = 1 ]
}

ids() { # the text a read-back reads: this tree's README cut at 1,200 characters, tokenized by the model's reader
    python3 - "$fork/README.md" "$work/rb_prompts.json" << 'EOF'
import json, sys
text = open(sys.argv[1], errors="replace").read()[:1200]
json.dump({"prompts": [{"id": "short", "text": text}]}, open(sys.argv[2], "w"))
EOF
    "$B/llama-readback" -m "$1" -ngl 999 --tokenize "$work/rb_prompts.json" -o "$work/rb_ids.json"
}

rb() { # model -ot name: a read-back of the short text, the top 20 a position
    "$B/llama-readback" -m "$1" -ngl 999 -ot "$2" --readback "$work/rb_ids.json" -o "$out/readback/$3.json" --top 20 \
        -lv 4
}

splits() { # the scheduler's graph lines (nodes, splits) each run's log holds, into the summary
    python3 - "$summary" "$out/logs" << 'EOF'
import json, pathlib, re, sys
summary, *dirs = sys.argv[1:]
found = {}
for d in dirs:
    for log in sorted(pathlib.Path(d).glob("*.log")):
        hits = re.findall(r"(graph[^\n]*splits = \d+[^\n]*)", log.read_text(errors="replace"))
        if hits:
            found[log.stem] = hits
s = json.load(open(summary))
s["graph_splits"] = found
json.dump(s, open(summary, "w"), indent=1)
EOF
}

rounds() { # tag model: batched-bench and llama-bench, rounds EXPS, MAPS, EXPS, MAPS
    local tag=$1 model=$2 r form ot
    for r in 1 2; do
        for form in EXPS MAPS; do
            ot=$EXPS; [ "$form" = MAPS ] && ot=$MAPS
            step "bb_${tag}_${form}_r$r" 1800 bb "$model" "$ot"
            grep '^{' "$out/logs/bb_${tag}_${form}_r$r.log" > "$out/bench/bb_${tag}_${form}_r$r.jsonl" 2> /dev/null
        done
    done
    for r in 1 2; do
        for form in EXPS MAPS; do
            ot=$EXPS; [ "$form" = MAPS ] && ot=$MAPS
            step "lb_${tag}_${form}_r$r" 1800 lb "$model" "$ot"
            grep '^{' "$out/logs/lb_${tag}_${form}_r$r.log" > "$out/bench/lb_${tag}_${form}_r$r.jsonl" 2> /dev/null
        done
    done
}

export fork out work jobs summary nvcc GEN GGML_CUDA TRIAL_MODEL cores PORT B EXPS MAPS
export -f note build fetch bb bb_cpu lb mem ids rb

step build 2700 build "$fork" "$work/build" "llama-batched-bench llama-bench llama-server llama-readback" ||
    { note done '"no build"'; cat "$summary"; exit 0; }
step fetch_nano 1800 fetch nano "$NANO_URL" "$NANO" || { note done '"no Nano"'; cat "$summary"; exit 0; }
nano="$work/nano/${NANO%%:*}"
flash=""

# Nano: the read-back under both forms first (the check that the two agree), then the memory rows, then speed
if step ids 600 ids "$nano"; then
    step rb_nano_EXPS 900 rb "$nano" "$EXPS" nano_EXPS
    step rb_nano_MAPS 900 rb "$nano" "$MAPS" nano_MAPS
    step rb_same 60 cmp "$out/readback/nano_EXPS.json" "$out/readback/nano_MAPS.json"
    step rb_cmp 120 python3 "$here/compare_readbacks.py" "$out/readback/nano_MAPS.json" "$out/readback/nano_EXPS.json"
fi
step mem_nano_gpu 1800 mem nano_gpu "$nano" -ngl 999 -c 131072 -np 1 -t "$cores"
step mem_nano_EXPS 1800 mem nano_EXPS "$nano" -ngl 999 -ot "$EXPS" -c 32768 -np 1 -t "$cores"
step mem_nano_MAPS 1800 mem nano_MAPS "$nano" -ngl 999 -ot "$MAPS" -c 32768 -np 1 -t "$cores"
rounds nano "$nano"

# Flash: three parts, llama.cpp finds the others from the first
if step fetch_flash 3600 fetch flash "$FLASH_URL" "$FLASH"; then
    flash="$work/flash/$(head -1 <<< "$FLASH" | cut -d: -f1)"
    step mem_flash_EXPS 2400 mem flash_EXPS "$flash" -ngl 999 -ot "$EXPS" -c 32768 -np 1 -t "$cores"
    step mem_flash_MAPS 2400 mem flash_MAPS "$flash" -ngl 999 -ot "$MAPS" -c 32768 -np 1 -t "$cores"
    rounds flash "$flash"
fi

# then MAPS with the weights loaded rather than mapped: speed and the server's load, Nano and Flash
for tag in nano flash; do
    model=$nano; [ "$tag" = flash ] && model=${flash:-}
    [ -n "$model" ] || continue
    for r in 1 2; do
        step "bb_${tag}_LOAD_r$r" 1800 bb "$model" "$MAPS" -lm none
        grep '^{' "$out/logs/bb_${tag}_LOAD_r$r.log" > "$out/bench/bb_${tag}_LOAD_r$r.jsonl" 2> /dev/null
    done
    step "mem_${tag}_LOAD" 2400 mem "${tag}_LOAD" "$model" -ngl 999 -ot "$MAPS" -lm none -c 32768 -np 1 -t "$cores"
done

# last, and only if time is left: Nano on the CPU alone (the card hidden), two rounds, and its memory
for r in 1 2; do
    step "bb_nano_cpu_r$r" 1200 bb_cpu "$nano"
    grep '^{' "$out/logs/bb_nano_cpu_r$r.log" > "$out/bench/bb_nano_cpu_r$r.jsonl" 2> /dev/null
done
CUDA_VISIBLE_DEVICES="" step mem_nano_cpu 1200 mem nano_cpu "$nano" -ngl 0 -c 32768 -np 1 -t "$cores"

splits
note done "true"
note seconds "$(( $(date +%s) - start ))"
cat "$summary"
exit 0
