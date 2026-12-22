#!/usr/bin/env bash
# A throughput sweep of llama-server settings on a machine with CUDA cards. The script builds llama-server from
# this checkout and hands the binary to a driver that the caller supplies: the driver fetches the model, starts
# the servers with the settings it is given and measures them. Each step is logged, timed and limited, and
# records its exit, seconds and limit in summary.json as it ends.
#
#   serve-sweep.sh FORK_DIR OUT_DIR WORK_DIR
#
#   FORK_DIR   this repository, checked out at the commit under test
#   OUT_DIR    what is kept: summary.json, logs/<step>.log, and what the driver writes there
#   WORK_DIR   scratch, holding the caller's two inputs: serve_sweep.py (the driver, Python 3, standard
#              library only) and sweep.json (what it is to measure). The build goes to WORK_DIR/build; the
#              driver keeps its own files under WORK_DIR
#
# Steps:
#   build   configure and build the llama-server target: Release, CUDA, Ninja where it is installed
#   sweep   python3 WORK_DIR/serve_sweep.py <llama-server> OUT_DIR WORK_DIR, its own DEADLINE_S being what
#           is left of this script's less a margin, so that it ends and writes its results before the step
#           is cut
#
# Environment:
#   DEADLINE_S            seconds from the start after which no step starts and a running one is cut
#                         (default 14400)
#   JOBS                  build parallelism (default nproc)
#   CUDA_ARCH             CMAKE_CUDA_ARCHITECTURES (default 120)
#   NVCC                  the CUDA compiler (default /usr/local/cuda/bin/nvcc, else the one on PATH)
#   CUDA_VISIBLE_DEVICES  the cards the driver may use
# the step functions run in a bash of their own (step), which shellcheck does not follow
# shellcheck disable=SC2329
set -uo pipefail
fork=$(cd "${1:?fork dir}" && pwd); out=${2:?out dir}; work=${3:?work dir}
mkdir -p "$out/logs" "$work"
out=$(cd "$out" && pwd); work=$(cd "$work" && pwd)
jobs=${JOBS:-$(nproc)}
arch=${CUDA_ARCH:-120}
start=$(date +%s)
deadline=$(( start + ${DEADLINE_S:-14400} ))
summary="$out/summary.json"
echo '{}' > "$summary"
# What the driver is given of the deadline is this much under what is left when its step starts.
margin=90

note() { # key value(json)
    python3 - "$summary" "$1" "$2" <<'EOF'
import json, sys
p, k, v = sys.argv[1:4]
d = json.load(open(p))
try:
    d[k] = json.loads(v)
except ValueError:
    d[k] = v
json.dump(d, open(p, "w"), indent=1)
EOF
}

# step NAME LIMIT_S command...: the command's output to logs/NAME.log, cut at LIMIT_S or at the deadline
step() {
    local name=$1 limit=$2; shift 2
    local now; now=$(date +%s)
    local left=$(( deadline - now ))
    if [ "$left" -le 30 ]; then
        note "step.$name" '{"exit": "skipped: the deadline"}'
        echo "=== $name: skipped, the deadline" >&2
        return 99
    fi
    [ "$limit" -gt "$left" ] && limit=$left
    echo "=== $name (limit ${limit} s): $*" >&2
    # in a bash of its own, so that the functions of this script (exported) run under the limit as programs do
    timeout --kill-after=30 "$limit" bash -c '"$@"' "$name" "$@" > "$out/logs/$name.log" 2>&1
    local rc=$?
    local t1; t1=$(date +%s)
    note "step.$name" "{\"exit\": $rc, \"seconds\": $((t1 - now)), \"limit\": $limit}"
    echo "=== $name: exit $rc in $((t1 - now)) s" >&2
    return $rc
}

note fork_commit "\"$(git -C "$fork" rev-parse HEAD 2>/dev/null || echo unknown)\""
note deadline_s "${DEADLINE_S:-14400}"
nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
[ -x "$nvcc" ] || nvcc=$(command -v nvcc || echo nvcc)
nvidia-smi --query-gpu=index,name,driver_version,memory.total,compute_cap --format=csv,noheader \
    > "$out/logs/cards.txt" 2>&1
note cards "$(python3 -c 'import json,sys; print(json.dumps([l.strip() for l in open(sys.argv[1]) if l.strip()]))' "$out/logs/cards.txt")"
note nvcc "\"$("$nvcc" --version 2>/dev/null | tail -1)\""
note cuda_arch "\"$arch\""
note cuda_visible_devices "\"${CUDA_VISIBLE_DEVICES:-}\""
for input in serve_sweep.py sweep.json; do
    if [ -f "$work/$input" ]; then
        note "input.$input" "\"$(sha256sum "$work/$input" | cut -d' ' -f1)\""
    fi
done
GEN=""; command -v ninja > /dev/null && GEN="Ninja"
bin="$work/build/bin/llama-server"

build() {
    local gen=(); [ -n "$GEN" ] && gen=(-G "$GEN")
    cmake -S "$fork" -B "$work/build" "${gen[@]}" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
        -DCMAKE_CUDA_COMPILER="$nvcc" -DLLAMA_CURL=OFF -DCMAKE_CUDA_ARCHITECTURES="$arch" || return
    cmake --build "$work/build" -j "$jobs" --target llama-server || return
    [ -x "$bin" ] || { echo "no program at $bin"; return 1; }
}

sweep() {
    local driver="$work/serve_sweep.py"
    [ -f "$driver" ] || { echo "no driver: the caller puts serve_sweep.py in WORK_DIR"; return 3; }
    [ -f "$work/sweep.json" ] || { echo "no sweep.json in WORK_DIR"; return 3; }
    local left=$(( deadline - $(date +%s) - margin ))
    [ "$left" -gt 0 ] || { echo "no time left for the sweep"; return 4; }
    echo "the driver's deadline: $left s"
    DEADLINE_S=$left python3 -u "$driver" "$bin" "$out" "$work"
}

export fork out work jobs arch nvcc GEN bin deadline margin summary
export -f note build sweep

step build 2400 build || { note done '"no build"'; cat "$summary"; exit 0; }
step sweep "$(( deadline - $(date +%s) ))" sweep

nvidia-smi > "$out/logs/cards_after.txt" 2>&1
note seconds "$(( $(date +%s) - start ))"
note done "true"
cat "$summary"
exit 0
