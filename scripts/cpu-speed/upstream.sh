#!/bin/bash
# upstream.sh: the CPU backend of this repository against the one of ggml-org/llama.cpp with models that both can load, on an x86 processor without a graphics card
#   Needs: git, cmake, g++, python3; prof.patch beside it.
#   Run:   STOCK=<a Qwen4 file in ordinary types> MODEL_8=<Qwen3-4B Q8_0> MODEL_5=<Qwen3-4B Q5_0> WORK=<a directory for the trees> bash scripts/cpu-speed/upstream.sh
#          about 30 minutes, alone on the machine; after 50 minutes it starts nothing new, and it ends within 55
#   Keeps: cpu_upstream.txt (the report; its last line starts with "cpu_upstream: done") and logs/ in the directory where it is started; the trees stay in WORK (the same WORK as pc.sh will do)
#   env: STEPS ("M P Q"), STOCK_ARGS (more arguments for the stock file), LARGE, CORES, NP (found by themselves), QUICK=1, FAKE_BENCH=<program> (a rehearsal without a model), CMAKE_MORE
# Libraries (Release, for this processor), each with prof.patch, which prints the time of every operation if GGML_FORK_PROF is set:
#   up     ggml-org/llama.cpp 237d04487 (24 December), with its own tools
#   base   qwen4 05390988c, with its own tools
#   all    cpu-fuse-expert-block ded779658: every kernel branch that waits (base's tools)
#   q8     cpu-repack-q8-q5 4e575c48e: Q8_0 and Q5_0 weights with the repack's kernels (base's tools)
# Steps:
#   M. the stock model: up, base, all: a prompt of 512 tokens and 32 generated ones, one thread a core and all hardware threads
#   P. the stock model, up and all: the time of each operation, prompt and generation, one thread a core
#   Q. Qwen3-4B in Q8_0 and in Q5_0: up, base, q8
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${REPO:-https://github.com/TernaryNet/llama.cpp}
UPSTREAM=${UPSTREAM:-https://github.com/ggml-org/llama.cpp}
SHA_up=237d04487aef89b40e1b564bda5843308ac71b48
SHA_base=05390988ca02784af6a4b252f19313c97701fc9d
SHA_all=ded7796581e40260c7506dbc4fcd5b266abdcbaf
SHA_q8=4e575c48ed5049df9506e1c85fa5f25cdb75c727
STEPS=${STEPS:-"M P Q"}
STOCK=${STOCK:-} STOCK_ARGS=${STOCK_ARGS:-} MODEL_8=${MODEL_8:-} MODEL_5=${MODEL_5:-} QUICK=${QUICK:-0} FAKE_BENCH=${FAKE_BENCH:-}
OUT=$PWD T=$PWD/cpu_upstream.txt
mkdir -p "$OUT/logs"
: > "$T"
log() { echo "$*" | tee -a "$T"; }
N_BAD=0
bad() { N_BAD=$((N_BAD + 1)); log "!! $*"; }
LATE=0
late() { [ $SECONDS -lt 3000 ] && return 1; [ $LATE = 1 ] || bad "50 minutes are over: what is left is left out"; LATE=1; return 0; }
has() { case " $STEPS " in *" $1 "*) return 0 ;; esac; return 1; }
finish() { log "cpu_upstream: done $(date -u +%FT%TZ), $((SECONDS/60)) minutes, $N_BAD failed checks"; [ $N_BAD = 0 ] && exit 0; exit 1; }
W=${WORK:?a directory for the trees}/upstream; mkdir -p "$W"; W=$(cd "$W" && pwd)
[ -r "$HERE/prof.patch" ] || { bad "no prof.patch beside the script"; finish; }
for f in "$STOCK" "$MODEL_8" "$MODEL_5"; do [ -z "$f" ] || [ -r "$f" ] || { bad "$f is not readable"; finish; }; done
NP=${NP:-$(nproc)}
# the cores that this process may use, and how many of them are large ones where a processor has two kinds (0: all are alike)
read -r CORES_HERE LARGE_HERE < <(CPU_CORE=${CPU_CORE:-/sys/devices/cpu_core/cpus} python3 -c 'import os, subprocess
def cpus(t):
    r = set()
    for p in filter(None, t.split(",")):
        a, _, b = p.partition("-"); r |= set(range(int(a), int(b or a) + 1))
    return r
try: large = cpus(open(os.environ["CPU_CORE"]).read().strip())
except OSError: large = set()
core = {}
for l in subprocess.run(["lscpu", "-p=CPU,CORE,SOCKET"], capture_output=True, text=True).stdout.splitlines():
    if not l.startswith("#"): c, *k = l.split(","); core[int(c)] = tuple(k)
mine = set(os.sched_getaffinity(0)) & set(core)
n, m = len({core[c] for c in mine}), len({core[c] for c in mine & large})
print(n or 1, m if m < n else 0)')
CORES=${CORES:-$CORES_HERE}; [ "$CORES" -gt "$NP" ] && CORES=$NP
LARGE=${LARGE:-$LARGE_HERE}; [ "$LARGE" -ge "$CORES" ] && LARGE=0
# the numbers of threads: the large cores if there are two kinds, all cores, all hardware threads
TWO=$( { [ "$LARGE" -gt 0 ] && echo "$LARGE"; echo "$CORES"; echo "$NP"; } | sort -un | paste -sd,)
ONE=${TWO%%,*}
log "== cpu_upstream $(date -u +%FT%TZ): $NP hardware threads on $CORES cores$([ "$LARGE" -gt 0 ] && echo ", $LARGE of them large"); steps $STEPS; models ${STOCK##*/}, ${MODEL_8##*/}, ${MODEL_5##*/}"
lscpu | grep -E 'Model name|L2|L3' | tr -s ' ' | tee -a "$T"; uptime | tee -a "$T"

# ---- trees and builds
log ""; log "== trees and builds"
[ -d "$W/repo" ] || git init -q "$W/repo"
want=""
if [ -n "$STOCK" ]; then { has M || has P; } && want="up base all"; fi
if [ -n "$MODEL_8$MODEL_5" ] && has Q; then want="$want up base q8"; fi
[ -n "$want" ] || want="up base all q8"
for n in $(echo "$want" | tr ' ' '\n' | awk '!s[$0]++'); do
    v=SHA_$n; sha=${!v}; r=$REPO; [ $n = up ] && r=$UPSTREAM
    if [ ! -e "$W/$n/CMakeLists.txt" ]; then
        { git -C "$W/repo" fetch -q --depth 1 "$r" "$sha" && git -C "$W/repo" worktree add -q --detach "$W/$n" "$sha" && git -C "$W/$n" apply "$HERE/prof.patch"; } 2>> "$OUT/logs/trees.txt" || { bad "no tree $n: $(tail -n 1 "$OUT/logs/trees.txt")"; finish; }
    fi
    t="ggml"; [ -z "$FAKE_BENCH" ] && case $n in up|base) t="ggml llama-bench" ;; esac
    # shellcheck disable=SC2086
    { cmake -S "$W/$n" -B "$W/$n/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_EXAMPLES=OFF ${CMAKE_MORE:-} && timeout 1200 cmake --build "$W/$n/build" -j "$NP" --target $t; } > "$OUT/logs/up_build_$n.log" 2>&1 ||
        { bad "build of $n: $(grep -m 1 'error' "$OUT/logs/up_build_$n.log" | cut -c1-200)"; finish; }
    log "built $n ${sha:0:9} $(date -u +%T)"
done
bench() { if [ -n "$FAKE_BENCH" ]; then echo "$FAKE_BENCH"; elif [ "$1" = up ]; then echo "$W/up/build/bin/llama-bench"; else echo "$W/base/build/bin/llama-bench"; fi; }
for n in $(echo "$want" | tr ' ' '\n' | awk '!s[$0]++'); do
    [ -n "$FAKE_BENCH" ] || case "$(LD_LIBRARY_PATH="$W/$n/build/bin" ldd "$(bench $n)" 2>&1)" in *"$W/$n/build/bin/libggml-cpu.so"*) ;; *) bad "llama-bench does not load the library of $n" ;; esac
done

order() { python3 -c 'import sys
r, n = int(sys.argv[1]), sys.argv[2:]
n = n[r//2 % len(n):] + n[:r//2 % len(n)]
print(*(n if r % 2 == 0 else n[::-1]))' "$@"; }
# <step> <round> <name> <threads> <model> <llama-bench arguments>
turn() {
    local s=$1 r=$2 x=$3 th=$4 m=$5; shift 5
    late && return 0
    LD_LIBRARY_PATH="$W/$x/build/bin" timeout 280 "$(bench "$x")" -m "$m" -ngl 0 -t "$th" "$@" -o csv 2> "$OUT/logs/last_up_$s.err" < /dev/null | python3 -c 'import csv, sys
for r in csv.DictReader(sys.stdin): print(sys.argv[1], sys.argv[2], r["n_threads"], "prompt" if int(r["n_prompt"]) else "token", r["avg_ts"])' "$x" "$r" >> "$OUT/logs/turns_up_$s.txt"
    [ "${PIPESTATUS[0]}" = 0 ] || bad "step $s: $x, round $r: $(tail -n 1 "$OUT/logs/last_up_$s.err" | cut -c1-200)"
}
table() {  # <step> <names>: the middle of the rounds, the ratio to the first name (of the middles, and round by round with its standard error), the rounds
    python3 - "$OUT/logs/turns_up_$1.txt" "${@:2}" <<'PY' | tee -a "$T"
import collections, statistics as st, sys
v = collections.defaultdict(dict); names = sys.argv[2:]
for l in open(sys.argv[1]):
    t, r, n, k, x = l.split(); v[k, int(n), t][int(r)] = float(x)
for k, n in sorted({(k, n) for k, n, t in v}):
    print('%s, %d threads' % (k, n))
    for t in names:
        a, b = v.get((k, n, t)), v.get((k, n, names[0]), {})
        if not a: print('  !! no turns of ' + t); continue
        q = [a[r]/b[r] for r in sorted(a) if r in b]
        print('  %-5s middle %8.2f   / %s: of the middles %.4f, round by round %.4f +- %.4f   [%s]' % (t, st.median(a.values()), names[0], st.median(a.values())/st.median(b.values()) if b else 0,
              st.mean(q) if q else 0, st.stdev(q)/len(q)**.5 if len(q) > 1 else 0, ' '.join('%.2f' % a[r] for r in sorted(a))))
sys.exit(0 if v else 1)
PY
    [ "${PIPESTATUS[0]}" = 0 ] || bad "step $1: no turns"
}
rounds() { if [ "$QUICK" = 1 ]; then echo 0; else seq 0 $(($1 - 1)); fi; }
step_M() {
    log ""; log "== M. the stock model, a prompt of 512 tokens and 32 generated ones: tokens a second"
    : > "$OUT/logs/turns_up_M.txt"
    # shellcheck disable=SC2086
    for r in $(rounds 4); do for x in $(order "$r" up base all); do turn M "$r" "$x" $TWO "$STOCK" $STOCK_ARGS -p 512 -n 32 -ub 512 -r 1; done; done
    table M up base all
}
step_P() {
    local x k a
    log ""; log "== P. the stock model: the wall time of each operation, $ONE threads (thread 0's clock: a node and the wait behind it)"
    for x in up all; do for k in prompt token; do
        late && continue
        a="-p 512 -n 0"; [ $k = token ] && a="-p 0 -n 32"
        # shellcheck disable=SC2086
        GGML_FORK_PROF=1 LD_LIBRARY_PATH="$W/$x/build/bin" timeout 280 "$(bench $x)" -m "$STOCK" -ngl 0 -t "$ONE" $STOCK_ARGS $a -ub 512 -r 1 -o csv > /dev/null 2> "$OUT/logs/prof_up_$x.$k.txt" < /dev/null || bad "step P: $x, $k"
        log "$x, $k"; grep FORK_PROF "$OUT/logs/prof_up_$x.$k.txt" | head -n 45 | cut -c1-190 | tee -a "$T"
    done; done
}
step_Q() {
    local q m
    for q in Q8_0 Q5_0; do
        m=$MODEL_8; [ $q = Q5_0 ] && m=$MODEL_5
        [ -n "$m" ] && [ -r "$m" ] || continue
        log ""; log "== Q. Qwen3-4B in $q, a prompt of 256 tokens and 32 generated ones: tokens a second"
        : > "$OUT/logs/turns_up_Q.txt"
        for r in $(rounds 3); do for x in $(order "$r" up base q8); do turn Q "$r" "$x" $TWO "$m" -p 256 -n 32 -ub 512 -r 1; done; done
        table Q up base q8; cp "$OUT/logs/turns_up_Q.txt" "$OUT/logs/turns_up_Q_$q.txt"
    done
}
for s in $STEPS; do
    late && break
    case $s in
        M|P) if [ -n "$STOCK" ]; then step_$s; else log "no STOCK: step $s left out"; fi ;;
        Q) if [ -n "$MODEL_8$MODEL_5" ]; then step_Q; else log "no MODEL_8 or MODEL_5: step Q left out"; fi ;;
        *) bad "no step $s" ;;
    esac
    log "-- step $s ended $(date -u +%T); $(uptime | sed 's/.*load/load/')"
done
finish
