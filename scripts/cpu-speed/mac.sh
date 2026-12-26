#!/bin/bash
# mac.sh: the CPU kernels on an Apple M4 (4 fast cores, 6 slow ones): branches of this repository, the public T-Qwen4, no Metal.
#   Needs: Xcode command line tools, cmake, python3; bench.cpp, encoder.cpp, edit.py and session.py beside it.
#   Run:   MODEL=<T-Qwen4 ...-00001-of-00002.gguf> PLE=<...-00002-of-00002.gguf> bash <this directory>/mac.sh     in an empty directory; about 85 minutes, alone on the machine
#   Keeps: cpu_speed_mac.txt (the report; its last line starts with "cpu_speed_mac: done") and logs/ beside it; the trees are removed. Without MODEL only step A runs.
#   env: STEPS ("A B C D E V F"), QUICK=1 (a few minutes, to see that everything runs), FAKE_BENCH=<program> (a rehearsal without a model), WORK (kept if it is given), LIMIT_S (longest time of one program, 900)
# Builds, all with Release, without Metal, BLAS and OpenMP:
#   base   qwen4 05390988c                  rows   cpu-plain-rows 85edb38b3 (faster NEON kernels, the even shares, products with weights that are not repacked)
#   share  cpu-repack-share-out 88c0b7bee: rows, and a slow thread hands out a part of its share
#   next   cpu-queue-rehearsal e3f423926: everything that waits for qwen4; next_on: with the experts of a layer in one step (off on Arm; GGML_CPU_FUSE_EXPERTS=1 switches it on)
#   each for -mcpu=apple-m2, which is what the owner of an M2 or M3 gets (no SME); base and next also for this machine (name_s: the prompt's products take the SME unit too), in steps B and V
#   rel_s  the release t-qwen4-v1.1, built for this machine
# Steps:
#   A. synthetic products and expert layers, no model, with the fast cores and with all; every output's hash
#   B. T-Qwen4, repacked: a prompt of 512 tokens and 64 generated ones, with the fast cores and with all
#   C. T-Qwen4 with --no-repack: a prompt of 128 tokens and 32 generated ones: base, rows, next
#   D. T-Qwen4, repacked: next with 1 to 10 threads
#   E. T-Qwen4, repacked: next with the file mapped and with --load-mode none
#   V. no model: two layers of T-Qwen4's vision encoder (encoder.cpp): base, next
#   F. T-Qwen4 by llama-server, next: an answer that copies its question but for one name (edit.py): without drafts, with the draft head, with drafts from the text
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${REPO:-https://github.com/TernaryNet/llama.cpp}
SHA_base=05390988ca02784af6a4b252f19313c97701fc9d
SHA_rows=85edb38b3b6ccf6335529fcdcce74cc63c1deff2
SHA_share=88c0b7bee085f1b1cd05d5f31ce6d8e7eac30b9a
SHA_rel=7e927804233956317cd350fb9cc5d4f6e2ee5cb4
SHA_next=e3f423926ed2e5b887ea617b60eacd860e113b29
STEPS=${STEPS:-"A B C D E V F"}
MODEL=${MODEL:-} PLE=${PLE:-} QUICK=${QUICK:-0} LIMIT_S=${LIMIT_S:-900} FAKE_BENCH=${FAKE_BENCH:-}
OUT=$PWD T=$PWD/cpu_speed_mac.txt
mkdir -p "$OUT/logs"
: > "$T"
log() { echo "$*" | tee -a "$T"; }
N_BAD=0
bad() { N_BAD=$((N_BAD + 1)); log "!! $*"; }
if [ -n "${WORK:-}" ]; then mkdir -p "$WORK"; W=$(cd "$WORK" && pwd); else W=$(mktemp -d "${TMPDIR:-/tmp}/cpu_speed.XXXXXX") || exit 1; trap 'rm -rf "${W:?}"' EXIT; fi
limit() { perl -e 'alarm shift; exec @ARGV or exit 127' "$LIMIT_S" "$@"; }
has() { case " $STEPS " in *" $1 "*) return 0 ;; esac; return 1; }
for f in bench.cpp encoder.cpp edit.py session.py; do [ -r "$HERE/$f" ] || { bad "no $f beside the script"; exit 1; }; done
for f in "$MODEL" "$PLE"; do [ -z "$f" ] || [ -r "$f" ] || { bad "$f is not readable"; exit 1; }; done
FAST=${FAST:-$(sysctl -n hw.perflevel0.physicalcpu 2> /dev/null || echo 4)}
ALL=${ALL:-$(sysctl -n hw.physicalcpu 2> /dev/null || echo 8)}
J=${J:-$ALL}
M2=${M2-"-DGGML_NATIVE=OFF -DCMAKE_C_FLAGS=-mcpu=apple-m2 -DCMAKE_CXX_FLAGS=-mcpu=apple-m2"}
MINE=${MINE-"-DGGML_NATIVE=ON"}
log "== cpu_speed_mac $(date -u +%FT%TZ): $FAST fast cores of $ALL; steps $STEPS; model ${MODEL##*/}"
{ sw_vers | tr '\n' ' '; echo; sysctl -n machdep.cpu.brand_string; cc --version | head -n 1; cmake --version | head -n 1
  for c in apple-m2 native; do echo "-mcpu=$c: $(cc -mcpu=$c -dM -E - < /dev/null | grep -oE '__ARM_FEATURE_(SME|MATMUL_INT8|BF16|DOTPROD) ' | sort | tr '\n' ' ')"; done; uptime; } 2>&1 | tee -a "$T"

# ---- trees
log ""; log "== trees and builds"
git init -q "$W/repo"
for t in base rows share next rel; do
    v=SHA_$t; sha=${!v}
    { git -C "$W/repo" fetch -q --depth 1 "$REPO" "$sha" && git -C "$W/repo" worktree add -q --detach "$W/$t" "$sha"; } 2>> "$T" || { bad "no tree $t"; exit 1; }
done
mkdir -p "$W/bench"; cp "$HERE/bench.cpp" "$HERE/encoder.cpp" "$W/bench/"
cat > "$W/bench/CMakeLists.txt" <<'END'
cmake_minimum_required(VERSION 3.14)
project(bench C CXX)
set(CMAKE_CXX_STANDARD 17)
add_subdirectory(${GGML_DIR} ggml)
add_executable(bench bench.cpp)
target_link_libraries(bench PRIVATE ggml)
add_executable(encoder encoder.cpp)
target_link_libraries(encoder PRIVATE ggml)
END
COMMON="-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_ACCELERATE=OFF -DGGML_OPENMP=OFF ${CMAKE_MORE:-}"
build() {  # <name> <tree> <flags>
    local n=$1 t=$2; shift 2
    # shellcheck disable=SC2086
    if [ -n "$MODEL" ] && [ -z "$FAKE_BENCH" ]; then
        { cmake -S "$W/$t" -B "$W/b_$n" $COMMON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF "$@" && cmake --build "$W/b_$n" -j "$J" --target llama-bench; } > "$OUT/logs/build_$n.log" 2>&1 || bad "build of $n: $(grep -m 1 'error' "$OUT/logs/build_$n.log" | cut -c1-200)"
    fi
    # shellcheck disable=SC2086
    if [ -z "${ONLY_MODEL:-}" ] && { has A || has V; }; then { cmake -S "$W/bench" -B "$W/s_$n" $COMMON -DGGML_DIR="$W/$t/ggml" "$@" && cmake --build "$W/s_$n" -j "$J" --target bench encoder; } > "$OUT/logs/bench_$n.log" 2>&1 || bad "build of the synthetic cases, $n: $(grep -m 1 'error' "$OUT/logs/bench_$n.log" | cut -c1-200)"; fi
}
# shellcheck disable=SC2086
for t in base rows share next; do build $t $t $M2; done
# shellcheck disable=SC2086
for t in base next; do build ${t}_s $t $MINE; done
# shellcheck disable=SC2086
if [ -n "$MODEL" ]; then ONLY_MODEL=1 build rel_s rel $MINE; fi
log "built $(date -u +%T); warnings: $(cat "$OUT"/logs/build_*.log 2> /dev/null | grep -c 'warning:')"

# the names of a round: turned by one from round to round, backwards in every second one
order() { python3 -c 'import sys
r, n = int(sys.argv[1]), sys.argv[2:]
n = n[r//2 % len(n):] + n[:r//2 % len(n)]
print(*(n if r % 2 == 0 else n[::-1]))' "$@"; }
# <name>: its build and whether the experts' step is on
pick() { case $1 in next_on) B=next FUSE=1 ;; *) B=$1 FUSE=0 ;; esac; }

ROUNDS=4 MS=150
[ "$QUICK" = 1 ] && ROUNDS=2 MS=20
step_A() {
    log ""; log "== A. synthetic products and layers: microseconds, the least of $ROUNDS rounds"
    local cases="d:t3_2:2048:2048:512 d:t3_2:2048:2048:1 d:u27_1:2048:12288:1 d:u27_1:2048:12288:16 a:t3_2:512:2048:160:8:512 b:t3_2:2048:512:160:8:512 a:t3_2:512:2048:160:8:1 b:t3_2:2048:512:160:8:1 m:512:1 m:1:2 l:q4:512:1 l:q4:128:1 l:q4:16:1 l:q4:1:2"
    : > "$OUT/logs/a.txt"
    for r in $(seq 0 $((ROUNDS - 1))); do for n in $FAST $ALL; do for x in $(order "$r" base rows share next next_on); do
        pick "$x"; exe=$W/s_$B/bench; [ -x "$exe" ] || exe=$W/s_$B/bin/bench
        # shellcheck disable=SC2086
        GGML_CPU_FUSE_EXPERTS=$FUSE limit "$exe" "$x" "$n" "$MS" $cases < /dev/null >> "$OUT/logs/a.txt" 2>&1 || bad "bench fails: $x, $n threads"
    done; done; done
    python3 - "$OUT/logs/a.txt" <<'PY' | tee -a "$T"
import collections, sys
v, h, cases = {}, collections.defaultdict(set), []
for l in open(sys.argv[1]):
    p = l.split()
    if not l.startswith('RESULT'): continue
    k = dict(x.split('=') for x in p[2:7]); c = p[7]; key = (c, int(k['thr']), p[1])
    v[key] = min(v.get(key, 1e30), float(k['min_us']))
    if not p[1].endswith('_s'): h[c].add(k['hash'])
    if c not in cases: cases.append(c)
names = ['base', 'rows', 'share', 'next', 'next_on']
for n in sorted({k[1] for k in v}):
    print('%d threads: microseconds with base, then how many times as fast (base / it)' % n)
    print('  %-28s %11s' % ('', 'base'), ' '.join('%9s' % x for x in names[1:]), '  on / off')
    for c in cases:
        g = [v.get((c, n, x)) for x in names]
        print('  %-28s %11.1f' % (c, g[0] or 0), ' '.join('%9.3f' % (g[0]/x) if x and g[0] else '%9s' % '-' for x in g[1:]), '  %8.3f' % (g[3]/g[4]) if g[3] and g[4] else '')
d = [c for c in cases if len(h[c]) != 1]
print('cases whose output differs between the builds without SME, thread counts or rounds: %d %s (expected: 0)' % (len(d), ' '.join(d)))
sys.exit(0 if v and not d else 1)
PY
    [ "${PIPESTATUS[0]}" = 0 ] || bad "step A: no results, or outputs that differ"
}
# <step> <round> <name> <threads> <llama-bench arguments>
turn() {
    local s=$1 r=$2 x=$3 th=$4; shift 4
    pick "$x"
    GGML_CPU_FUSE_EXPERTS=$FUSE limit "${FAKE_BENCH:-$W/b_$B/bin/llama-bench}" -m "$MODEL" ${PLE:+--ple "$PLE"} -ngl 0 -t "$th" "$@" -o csv 2> "$OUT/logs/last_$s.err" < /dev/null | python3 -c 'import csv, sys
for r in csv.DictReader(sys.stdin): print(sys.argv[1], sys.argv[2], r["n_threads"], "prompt" if int(r["n_prompt"]) else "token", r["avg_ts"])' "$x" "$r" >> "$OUT/logs/turns_$s.txt"
    [ "${PIPESTATUS[0]}" = 0 ] || bad "step $s: $x, round $r: $(tail -n 1 "$OUT/logs/last_$s.err" | cut -c1-200)"
}
table() {  # <step> <names>: the middle, and the ratio to the first name round by round
    python3 - "$OUT/logs/turns_$1.txt" "${@:2}" <<'PY' | tee -a "$T"
import collections, statistics as st, sys
v = collections.defaultdict(dict); names = sys.argv[2:]
for l in open(sys.argv[1]):
    t, r, n, k, x = l.split(); v[k, int(n), t][int(r)] = float(x)
for k, n in sorted({(k, n) for k, n, t in v}):
    print('%s, %d threads' % (k, n))
    for t in names:
        a, b = v.get((k, n, t)), v.get((k, n, names[0]), {})
        if not a: print('  !! no turns of ' + t); continue
        q = [a[r]/b[r] for r in a if r in b]
        print('  %-10s middle %8.2f  best %8.2f  (%d)   / %s %.4f +- %.4f' % (t, st.median(a.values()), max(a.values()), len(a), names[0], st.mean(q) if q else 0, st.stdev(q)/len(q)**.5 if len(q) > 1 else 0))
sys.exit(0 if v else 1)
PY
    [ "${PIPESTATUS[0]}" = 0 ] || bad "step $1: no turns"
}
step_B() {
    local names="base rows share next next_on rel_s base_s next_s"
    log ""; log "== B. T-Qwen4, repacked: tokens a second, $ROUNDS rounds"
    : > "$OUT/logs/turns_B.txt"
    for r in $(seq 0 $((ROUNDS - 1))); do for x in $(order "$r" $names); do turn B "$r" "$x" "$FAST,$ALL" --repack 1 -p 512 -n 64 -ub 512 -r 2; done; done
    # shellcheck disable=SC2086
    table B $names
}
step_C() {
    log ""; log "== C. T-Qwen4 with --no-repack: tokens a second, 3 rounds"
    : > "$OUT/logs/turns_C.txt"
    for r in 0 1 2; do for x in $(order "$r" base rows next); do turn C "$r" "$x" "$FAST,$ALL" --repack 0 -p 128 -n 32 -ub 512 -r 1; done; [ "$QUICK" = 1 ] && break; done
    table C base rows next
}
step_D() {
    log ""; log "== D. T-Qwen4, repacked, 1 to $ALL threads: tokens a second, 2 rounds"
    : > "$OUT/logs/turns_D.txt"
    for r in 0 1; do for x in next; do turn D "$r" "$x" "$(seq -s , 1 "$ALL" | sed 's/,$//')" --repack 1 -p 256 -n 32 -ub 512 -r 1; done; [ "$QUICK" = 1 ] && break; done
    table D next
}
step_E() {
    local t0 lm r
    log ""; log "== E. T-Qwen4, repacked, $FAST threads: the file mapped, and --load-mode none: tokens a second, seconds from the start of the program to its end"
    : > "$OUT/logs/turns_E.txt"; : > "$OUT/logs/times_E.txt"
    for r in 0 1 2; do for lm in $(order "$r" mmap none); do
        t0=$(python3 -c 'import time; print(time.time())')
        limit "${FAKE_BENCH:-$W/b_next/bin/llama-bench}" -m "$MODEL" ${PLE:+--ple "$PLE"} -ngl 0 -t "$FAST" --load-mode "$lm" --repack 1 -p 512 -n 32 -ub 512 -r 1 -o csv 2> "$OUT/logs/last_E.err" < /dev/null | python3 -c 'import csv, sys
for r in csv.DictReader(sys.stdin): print(sys.argv[1], sys.argv[2], r["n_threads"], "prompt" if int(r["n_prompt"]) else "token", r["avg_ts"])' "$lm" "$r" >> "$OUT/logs/turns_E.txt"
        [ "${PIPESTATUS[0]}" = 0 ] || bad "step E: $lm, round $r: $(tail -n 1 "$OUT/logs/last_E.err" | cut -c1-200)"
        python3 -c 'import sys, time; print(sys.argv[1], round(time.time() - float(sys.argv[2]), 1))' "$lm" "$t0" >> "$OUT/logs/times_E.txt"
    done; [ "$QUICK" = 1 ] && break; done
    table E mmap none
    log "seconds: $(sort "$OUT/logs/times_E.txt" | tr '\n' ' ')"
}
step_V() {
    log ""; log "== V. two layers of the vision encoder, 1024 patches: milliseconds a layer, the least of $ROUNDS rounds"
    : > "$OUT/logs/v.txt"
    for r in $(seq 0 $((ROUNDS - 1))); do for n in 1 $FAST $ALL; do for x in $(order "$r" base next base_s next_s); do
        exe=$W/s_$x/encoder; [ -x "$exe" ] || exe=$W/s_$x/bin/encoder
        limit "$exe" "$n" 1024 2 3 2> /dev/null < /dev/null | sed "s/^/$x /" >> "$OUT/logs/v.txt"
        [ "${PIPESTATUS[0]}" = 0 ] || bad "step V: $x, $n threads"
    done; done; done
    python3 - "$OUT/logs/v.txt" <<'PY' | tee -a "$T"
import collections, re, sys
v = collections.defaultdict(list)
for l in open(sys.argv[1]):
    m = re.match(r'(\w+) .*?(\d+) threads.*?: ([\d.]+) ms a layer', l)
    if m: v[int(m[2]), m[1]].append(float(m[3]))
for n in sorted({k[0] for k in v}):
    b = min(v.get((n, 'base'), [0]))
    print('%2d threads: base %.1f' % (n, b), ' '.join('| %s %.1f (%.3f)' % (x, min(v[n, x]), min(v[n, x])/b) for x in ('next', 'base_s', 'next_s') if v.get((n, x)) and b))
sys.exit(0 if v else 1)
PY
    [ "${PIPESTATUS[0]}" = 0 ] || bad "step V: no results"
}
step_F() {
    local r x l
    log ""; log "== F. a file with one name changed, T-Qwen4 by llama-server, $FAST threads: form, round, prompt, answer (tokens a second), tokens, drafted, accepted, right lines"
    cmake --build "$W/b_next" -j "$J" --target llama-server > "$OUT/logs/build_server.log" 2>&1 || { bad "build of the server: $(grep -m 1 'error' "$OUT/logs/build_server.log" | cut -c1-200)"; return; }
    : > "$OUT/logs/f.txt"
    for r in 0 1; do for x in $(order "$r" none mtp ngram); do
        case $x in
            none) l="" ;;
            mtp) l="--spec-type draft-mtp --spec-draft-n-max 1" ;;
            ngram) l="--spec-type ngram-simple --spec-draft-n-max 32 --spec-ngram-simple-size-n 8 --spec-ngram-simple-size-m 32" ;;
        esac
        # shellcheck disable=SC2086
        (cd "$OUT/logs" && limit python3 -B "$HERE/edit.py" "$W/b_next/bin/llama-server" 18094 "$HERE/session.py" 1 -- -m "$MODEL" ${PLE:+--ple "$PLE"} -ngl 0 -t "$FAST" -c 8192 $l) | sed "s/^/$x $r /" | tee -a "$OUT/logs/f.txt"
        [ "${PIPESTATUS[0]}" = 0 ] || bad "step F: $x, round $r: $(tail -n 1 "$OUT/logs/f.txt" | cut -c1-200)"
    done; [ "$QUICK" = 1 ] && break; done
    sed 's/^/  /' "$OUT/logs/f.txt" >> "$T"
}
for s in $STEPS; do
    case $s in
        A|V) step_$s ;;
        B|C|D|E|F) if [ -n "$MODEL" ]; then step_$s; else log "no MODEL: step $s left out"; fi ;;
        *) bad "no step $s" ;;
    esac
    log "-- step $s ended $(date -u +%T); $(uptime | sed 's/.*load/load/')"
done
log "cpu_speed_mac: done $(date -u +%FT%TZ), $N_BAD failed checks"
[ $N_BAD = 0 ]
