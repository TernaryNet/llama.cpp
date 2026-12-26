#!/bin/bash
# sme_speed_mac.sh: the repacked CPU kernels on the matrix unit (SME2) of an Apple M4 or later, against NEON alone; no Metal
#   Needs: Xcode command line tools, cmake, python3, git. It fetches the kernel trees by commit from REPO and copies nothing else.
#   Run:   git clone --depth 1 --branch bench-cpu-ops https://github.com/TernaryNet/llama.cpp.git tools
#          mkdir run && cd run && bash ../tools/bench/mac/sme_speed_mac.sh        alone on the machine: about 35 minutes, no model
#          With MODEL=<T-Qwen4 ...-00001-of-00002.gguf> PLE=<...-00002-of-00002.gguf> also step G, about 15 minutes more.
#   Keeps: sme_speed_mac.txt (the report; its last line starts with "sme_speed_mac: done") and logs/ beside it; the trees are removed.
#   env:   STEPS ("T P A B C D E F G H I"), QUICK=1 (small weights and one round, to see that everything runs), WORK (a directory that is kept), LIMIT_S
#          (longest time of one program, 1500), and to try the script on another machine RUN (what runs a program), M2, MINE, CMAKE_MORE, CXX_MORE,
#          PROBE_FLAGS, PROBE_LINK, PROBE_CXX, TESTS, FAST, ALL, FAKE_BENCH
# Builds, all with Release, without Metal, BLAS and OpenMP:
#   base_m2   qwen4 with -mcpu=apple-m2: what the owner of an M1 to M3 gets        base    the same for this machine: today's kernels, prompts through SME
#   queue_m2  cpu-queue-arm with -mcpu=apple-m2                                    queue   the same for this machine
#   sme2      cpu-repack-sme2: the kernels for SME2. sme_env.patch lets the environment set their constants: FORK_SME=0 switches the unit off
#             (called neon below). A name with "+" is a build and its settings: min64 = the unit from 64 columns on, s5 = it does the work of 5 fast
#             cores, d120 = a group's decoding costs as much as 120 columns, c256 = columns packed at a time, off = without the unit
#   tiles     cpu-repack-neon-tiles: the faster NEON kernels beside the unit's older form. sme_env_tiles.patch does the same for its two constants
#   mmla      sme2 with the int8 matrix multiply in the NEON kernels (Apple builds take the dot product)      nobf   sme2 without the BF16 dot product
# Steps:
#   T. the unit tests of sme2, with the unit and without    P. what the unit's instructions cost
#   A. one thread: weight types by numbers of columns       B. all fast cores, and all cores: products, experts, layers
#   C. dot product against matrix multiply                  D. float weights with and without the BF16 dot product
#   E. single operations, queue against base                F. 1 thread to all of them
#   G. T-Qwen4: a prompt of 512 tokens and 32 generated ones (NAMES_G: other names; ROUNDS_G; TAG=<commit>: a build of an older release, name "tag")
#   H. sme2: from how many columns on, and with which share, the unit pays (NAMES_H)
#   I. tiles: the same for the older form (NAMES_I)
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${REPO:-https://github.com/TernaryNet/llama.cpp.git}
STEPS=${STEPS:-"T P A B C D E F G H I"}
MODEL=${MODEL:-} PLE=${PLE:-} QUICK=${QUICK:-0} LIMIT_S=${LIMIT_S:-1500} FAKE_BENCH=${FAKE_BENCH:-} RUN=${RUN:-}
TESTS=${TESTS:-"test-fork-repack test-fork-vec-dot test-cpu-ops-exact test-mul-mat-float"}
OUT=$PWD R=$PWD/sme_speed_mac.txt
mkdir -p "$OUT/logs"
: > "$R"
log() { echo "$*" | tee -a "$R"; }
N_BAD=0
bad() { N_BAD=$((N_BAD + 1)); log "!! $*"; }
if [ -n "${WORK:-}" ]; then mkdir -p "$WORK"; W=$(cd "$WORK" && pwd); else W=$(mktemp -d "${TMPDIR:-/tmp}/sme_speed.XXXXXX") || exit 1; trap 'rm -rf "${W:?}"' EXIT; fi
limit() { perl -e 'alarm shift; exec @ARGV or exit 127' "$LIMIT_S" "$@"; }
has() { case " $STEPS " in *" $1 "*) return 0 ;; esac; return 1; }
for f in sme_probe.cpp products.cpp sme_env.patch sme_env_tiles.patch ../CMakeLists.txt ../bench-cpu-ops.cpp; do [ -r "$HERE/$f" ] || { bad "no $f beside the script"; exit 1; }; done
for f in "$MODEL" "$PLE"; do [ -z "$f" ] || [ -r "$f" ] || { bad "$f is not readable"; exit 1; }; done
FAST=${FAST:-$(sysctl -n hw.perflevel0.physicalcpu 2> /dev/null || echo 4)}
ALL=${ALL:-$(sysctl -n hw.physicalcpu 2> /dev/null || echo 10)}
J=${J:-$ALL}
QWEN4=05390988ca02784af6a4b252f19313c97701fc9d QUEUE=3a743cb89407e5928f0676c55d6412c65a3b46da SME2=c22913f738951f0ff91e90815a281ee1c257c62e TILES=56dba987998cfcd9d3320f6f661e966a0df6edc5
M2=${M2-"-DGGML_NATIVE=OFF -DCMAKE_C_FLAGS=-mcpu=apple-m2 -DCMAKE_CXX_FLAGS=-mcpu=apple-m2"}
MINE=${MINE-"-DGGML_NATIVE=ON"}
log "== sme_speed_mac $(date -u +%FT%TZ): $FAST fast cores of $ALL; steps $STEPS; model ${MODEL##*/}"
{ sw_vers | tr '\n' ' '; echo; sysctl -n machdep.cpu.brand_string; cc --version | head -n 1; cmake --version | head -n 1
  sysctl hw.optional.arm.FEAT_SME hw.optional.arm.FEAT_SME2 hw.optional.arm.SME_F32F32 hw.optional.arm.SME_BI32I32 hw.optional.arm.SME_I8I32 hw.optional.arm.sme_max_svl_b hw.optional.arm.FEAT_BF16 hw.optional.arm.FEAT_I8MM \
         hw.perflevel0.l2cachesize hw.perflevel1.l2cachesize hw.perflevel0.l1dcachesize hw.perflevel0.cpusperl2 hw.perflevel1.cpusperl2 hw.memsize
  for c in apple-m2 native; do echo "-mcpu=$c: $(cc -mcpu=$c -dM -E - < /dev/null | grep -oE '__ARM_FEATURE_(SME|SME2|MATMUL_INT8|BF16|DOTPROD) ' | sort | tr '\n' ' ')"; done; uptime; } 2>&1 | tee -a "$R"

# ---- trees
log ""; log "== trees and builds"
get() {  # <directory> <commit>
    { git init -q "$W/$1" && git -C "$W/$1" remote add origin "$REPO" && git -C "$W/$1" fetch -q --depth 1 origin "$2" && git -C "$W/$1" checkout -q FETCH_HEAD; } 2>> "$R" || { bad "cannot fetch $2"; exit 1; }
    [ "$(git -C "$W/$1" rev-parse HEAD)" = "$2" ] || { bad "$1 is another commit"; exit 1; }
}
# <directory> <commit> [patch]: fetched if it is not there or of another commit
tree() {
    [ -d "$W/$1" ] && [ "$(git -C "$W/$1" rev-parse HEAD)" != "$2" ] && rm -rf "${W:?}/$1" "${W:?}"/*"_$1"
    [ -d "$W/$1" ] && return
    get "$1" "$2"
    [ -z "${3:-}" ] || git -C "$W/$1" apply "$HERE/$3" 2>> "$R" || { bad "$3 does not apply"; exit 1; }
}
if has A || has B || has C || has D || has E || has F || has G; then tree base $QWEN4; tree queue $QUEUE; fi
if has G && [ -n "${TAG:-}" ]; then tree tag "$TAG"; fi
tree sme2 $SME2 sme_env.patch
if has I; then tree tiles $TILES sme_env_tiles.patch; fi
mkdir -p "$W/bench"; cp "$HERE/products.cpp" "$W/bench/"
cat > "$W/bench/CMakeLists.txt" <<'END'
cmake_minimum_required(VERSION 3.14)
project(bench C CXX)
set(CMAKE_CXX_STANDARD 17)
add_subdirectory(${GGML_DIR} ggml)
add_executable(bench products.cpp)
target_link_libraries(bench PRIVATE ggml)
END
COMMON="-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_ACCELERATE=OFF -DGGML_OPENMP=OFF ${CMAKE_MORE:-}"
# <what: products | ops | tests | model> <name> <tree> <flags>: a program in $W/<what>_<name>
build() {
    local what=$1 n=$2 t=$3 src target; shift 3
    local d=$W/${what}_$n l=$OUT/logs/build_${what}_$n.log more=""
    case $what in
        products) src=$W/bench target=bench more="-DGGML_DIR=$W/$t/ggml" ;;
        ops)      src=$HERE/.. target=bench-cpu-ops more="-DGGML_DIR=$W/$t/ggml" ;;
        tests)    src=$W/$t target=$TESTS more="-DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON" ;;
        model)    src=$W/$t target=llama-bench more="-DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF" ;;
    esac
    # shellcheck disable=SC2086
    { cmake -S "$src" -B "$d" $COMMON $more "$@" && cmake --build "$d" -j "$J" --target $target; } > "$l" 2>&1 || bad "build of $what $n: $(grep -m 1 'error' "$l" | cut -c1-200)"
    log "$(date -u +%T) built $what $n: $(grep -c 'warning:' "$l") warnings, flags $(grep -oE -- '-mcpu=[a-z0-9+-]*|-march=[a-z0-9+.-]*' "$l" | sort -u | tr '\n' ' ')"
}
# the program of a build
exe() { local p; for p in "$W/$1/$2" "$W/$1/bin/$2"; do [ -x "$p" ] && { echo "$p"; return; }; done; echo "$W/$1/$2"; }
# shellcheck disable=SC2086
if has A || has B || has C || has F; then
    build products base_m2 base $M2; build products base base $MINE; build products queue queue $MINE; build products sme2 sme2 $MINE
    build products mmla sme2 $MINE "-DCMAKE_CXX_FLAGS=-DFORK_NEON_MMLA ${CXX_MORE:-}"
fi
# shellcheck disable=SC2086
if has H || has I; then build products sme2 sme2 $MINE; fi
# shellcheck disable=SC2086
if has I; then build products tiles tiles $MINE; fi
# shellcheck disable=SC2086
if has D || has E; then
    build ops base_m2 base $M2; build ops queue_m2 queue $M2; build ops sme2 sme2 $MINE; build ops nobf sme2 $MINE "-DCMAKE_CXX_FLAGS=-DSGEMM_FORK_NO_BFDOT ${CXX_MORE:-}"
fi
# shellcheck disable=SC2086
if has T; then build tests sme2 sme2 $MINE; fi
# shellcheck disable=SC2086
if has G && [ -n "$MODEL" ] && [ -z "$FAKE_BENCH" ]; then build model base_m2 base $M2; build model queue queue $MINE; build model sme2 sme2 $MINE; [ -z "${TAG:-}" ] || build model tag tag $MINE; fi

# <name>: its build and what the environment says
pick() {
    local o
    B=${1%%+*}; unset FORK_SME FORK_SME_SPEED FORK_SME_MIN FORK_SME_COLS FORK_SME_DECODE FORK_SME_SLOW
    case $1 in
        neon) B=sme2; export FORK_SME=0 ;;
        mmla) export FORK_SME=0 ;;
        min[0-9]*) B=sme2; export FORK_SME_MIN=${1#min} ;;
        *+*) for o in $(echo "${1#*+}" | tr '+' ' '); do case $o in
                off) export FORK_SME=0 ;;
                min[0-9]*) export FORK_SME_MIN=${o#min} ;;
                slow[0-9.]*) export FORK_SME_SLOW=${o#slow} ;;
                s[0-9.]*) export FORK_SME_SPEED=${o#s} ;;
                d[0-9]*) export FORK_SME_DECODE=${o#d} ;;
                c[0-9]*) export FORK_SME_COLS=${o#c} ;;
                *) bad "no setting $o" ;;
            esac; done ;;
    esac
}
# the names of a round: turned by one from round to round, backwards in every second one
order() { python3 -c 'import sys
r, n = int(sys.argv[1]), sys.argv[2:]
n = n[r//2 % len(n):] + n[:r//2 % len(n)]
print(*(n if r % 2 == 0 else n[::-1]))' "$@"; }
ROUNDS=8 MS=120
[ "$QUICK" = 1 ] && ROUNDS=1 MS=5
# for QUICK: the same kinds of cases with small weights and fewer columns, each once
small() {
    printf '%s\n' "$@" | sed -E -e 's/^(d:[a-z0-9_]+):2048:[0-9]+:/\1:512:64:/' -e 's/^(d:.*):(128|512)$/\1:64/' -e 's/^([ab]:[a-z0-9_]+):.*/\1:512:64:4:4:40/' \
        -e 's/^([lm]:.*):1$/\1/' -e 's/^l:([a-z0-9]+):[0-9]+/l:\1:8:1/' -e 's/^m:[0-9]+/m:8:1/' | awk '!seen[$0]++'
}
# <step> <rounds> <threads, separated by commas> <names> <cases>
turns() {
    local s=$1 rounds=$2 threads=$3 names=$4 cases=$5 r x e
    # shellcheck disable=SC2086
    [ "$QUICK" = 1 ] && { rounds=1; cases=$(small $cases); }
    for r in $(seq 0 $((rounds - 1))); do for x in $(order "$r" $names); do
        pick "$x"; e=$(exe "products_$B" bench)
        # shellcheck disable=SC2086
        limit $RUN "$e" "$x" "$threads" "$MS" $cases < /dev/null >> "$OUT/logs/$s.txt" 2>&1 || bad "step $s: $x fails"
    done; done
    pick x
}
# <step> <the name that the others are compared with> <names>
table() {
    python3 - "$OUT/logs/$1.txt" "${@:2}" <<'PY' | tee -a "$R"
import collections, math, sys
v, h, cases = {}, collections.defaultdict(set), []
for l in open(sys.argv[1], errors='replace'):
    p = l.split()
    if not l.startswith('RESULT'): continue
    k = dict(x.split('=') for x in p[2:7]); c = ' '.join(p[7:]); key = (c, int(k['thr']), p[1])
    v[key] = min(v.get(key, 1e30), float(k['min_us']))
    h[c, int(k['thr']), p[1]].add(k['hash'])
    if c not in cases: cases.append(c)
first, names = sys.argv[2], sys.argv[3:]
for n in sorted({k[1] for k in v}):
    print('%d threads: microseconds with %s (least of the rounds), then how many times as fast the others are' % (n, first))
    wide = [max(8, len(x)) for x in names]
    print('  %-34s %11s' % ('', first), ' '.join('%*s' % (q, x) for q, x in zip(wide, names)))
    logs = collections.defaultdict(list)
    for c in cases:
        a = v.get((c, n, first)); g = [v.get((c, n, x)) for x in names]
        if not a: continue
        for x, b in zip(names, g):
            if b: logs[x].append(math.log(a/b))
        print('  %-34s %11.1f' % (c, a), ' '.join('%*.3f' % (q, a/x) if x else '%*s' % (q, '-') for q, x in zip(wide, g)))
    print('  %-34s %11s' % ('mean', ''), ' '.join('%*.3f' % (q, math.exp(sum(logs[x])/len(logs[x]))) if logs[x] else '%*s' % (q, '-') for q, x in zip(wide, names)))
d = [k for k in h if len(h[k]) != 1]
print('cases whose output differs from round to round: %d %s (expected: 0)' % (len(d), d[:6]))
sys.exit(0 if v and not d else 1)
PY
    [ "${PIPESTATUS[0]}" = 0 ] || bad "step $1: no results, or outputs that differ"
}

step_T() {
    log ""; log "== T. unit tests of sme2, with the unit and without it"
    local t sme
    for sme in 1 0; do for t in $TESTS; do
        [ $sme = 0 ] && [ $t != test-fork-repack ] && continue
        ( cd "$W/sme2" && FORK_SME=$sme limit $RUN "$W/tests_sme2/bin/$t" ) > "$OUT/logs/$t.$sme.txt" 2>&1 < /dev/null || bad "$t fails (FORK_SME=$sme)"
        log "FORK_SME=$sme $t: $(grep -c FAIL "$OUT/logs/$t.$sme.txt") FAIL lines; $(grep -E 'OK|FAIL|checked' "$OUT/logs/$t.$sme.txt" | tail -n 1 | cut -c1-120)"
    done; done
}
step_P() {
    log ""; log "== P. the unit's instructions: cycles each, and how many a nanosecond"
    # shellcheck disable=SC2086
    ${PROBE_CXX:-c++} -O2 -std=c++17 ${PROBE_FLAGS:--mcpu=native+sme2} "$HERE/sme_probe.cpp" ${PROBE_LINK:-} -o "$W/sme_probe" > "$OUT/logs/build_probe.log" 2>&1 || { bad "build of the probe: $(grep -m 1 error "$OUT/logs/build_probe.log" | cut -c1-200)"; return; }
    [ "$QUICK" = 1 ] && export PROBE_MS=0.05
    limit $RUN "$W/sme_probe" 1 2 "$FAST" "$ALL" < /dev/null 2>&1 | tee -a "$R"
    [ "${PIPESTATUS[0]}" = 0 ] || bad "the probe fails"
}
TYPES="t3_2 t3_3 u27_1 u81_1 u27_2 p5_1"
step_A() {
    log ""; log "== A. one thread: 2048 x 2048 weights, by the number of columns"
    local cases="" t c
    for t in $TYPES; do for c in 1 16 32 48 64 128 512; do cases="$cases d:$t:2048:2048:$c"; done; done
    : > "$OUT/logs/A.txt"
    turns A 4 1 "neon queue sme2 min16" "$cases"
    table A neon queue sme2 min16
    log "fits: time of the unit = a + b x (columns rounded up to 16), of NEON = c x (columns + 8 for every 64 begun); the program assumes c/b = 3.7 and a/b = 84"
    python3 - "$OUT/logs/A.txt" <<'PY' | tee -a "$R"
import math, re, sys
v = {}
for l in open(sys.argv[1], errors='replace'):
    p = l.split()
    if l.startswith('RESULT'):
        t, n = p[7].split(':')[1], int(p[7].split(':')[4]); k = (p[1], t, n); v[k] = min(v.get(k, 1e30), float(p[3].split('=')[1]))
def fit(x, y):  # least squares of the relative errors
    w = [1/b**2 for b in y]; s = sum(w); mx = sum(a*b for a, b in zip(w, x))/s; my = sum(a*b for a, b in zip(w, y))/s
    b = sum(q*(p - mx)*(r - my) for q, p, r in zip(w, x, y))/sum(q*(p - mx)**2 for q, p in zip(w, x)); return my - b*mx, b
for t in sorted({k[1] for k in v}):
    n = sorted(k[2] for k in v if k[0] == 'sme2' and k[1] == t and k[2] >= 32 and ('neon', t, k[2]) in v)
    if len(n) < 3: continue
    a, b = fit([(c + 15)//16*16 for c in n], [v['sme2', t, c] for c in n])
    c1 = math.exp(sum(math.log(v['neon', t, c]/(c + 8*((c + 63)//64))) for c in n)/len(n))
    print('  %-6s a %8.1f us, b %7.3f us, c %7.3f us: c/b = %.2f, a/b = %.1f' % (t, a, b, c1, c1/b, a/b))
PY
}
step_B() {
    log ""; log "== B. $FAST and $ALL threads: products, experts (a: a row a token and expert, b: one a token), a layer of T-Qwen4's experts (l), two dense products (m)"
    : > "$OUT/logs/B.txt"
    local names="neon base_m2 base queue sme2 sme2+c256 sme2+c1024"
    turns B "$ROUNDS" "$FAST,$ALL" "$names" "d:t3_2:2048:2048:32 d:t3_2:2048:2048:128 d:t3_2:2048:2048:512 d:u27_1:2048:12288:32 d:u27_1:2048:12288:512 d:u81_1:2048:2048:512 d:p5_1:2048:2048:512 a:t3_2:512:2048:160:8:512 b:t3_2:2048:512:160:8:512 b:t3_2:2048:512:160:8:2048 l:q4:512:1 m:512:1"
    # shellcheck disable=SC2086
    table B $names
}
step_C() {
    log ""; log "== C. NEON alone: dot product (neon) against the int8 matrix multiply"
    local cases="" t c
    for t in $TYPES; do for c in 1 2 4 8 64 512; do cases="$cases d:$t:2048:2048:$c"; done; done
    : > "$OUT/logs/C.txt"
    turns C 4 "1,$FAST" "neon mmla" "$cases"
    table C neon mmla
}
# <step> <rounds> <names> <cases of QUICK> <arguments of bench-cpu-ops>
ops_turns() {
    local s=$1 rounds=$2 names=$3 quick=$4 r x e; shift 4
    [ "$QUICK" = 1 ] && { rounds=1; set -- --groups "$2" --filter "$quick"; }
    : > "$OUT/logs/$s.txt"
    for r in $(seq 0 $((rounds - 1))); do for x in $(order "$r" $names); do
        e=$(exe "ops_$x" bench-cpu-ops)
        limit $RUN "$e" --label "$x" --threads "1,$FAST" --budget-ms "$MS" "$@" < /dev/null >> "$OUT/logs/$s.txt" 2>&1 || bad "step $s: $x fails"
    done; done
}
step_D() {
    log ""; log "== D. float weights: with the BF16 dot product (sme2) and without it (nobf); base_m2: qwen4 on an M2"
    ops_turns D 4 "sme2 nobf base_m2" "mul_mat bf16 5632x128 tok=1|mul_mat f16 2048x256 tok=1|mul_mat f32 256x64 tok=1" --groups products --filter "mul_mat f16|mul_mat bf16|mul_mat f32"
    table D sme2 nobf base_m2
}
step_E() {
    log ""; log "== E. single operations: cpu-queue-arm against qwen4, both as on an M2"
    ops_turns E 4 "base_m2 queue_m2" "silu 6144|soft_max 6144|mul 2048x8 by 1x8|rms_norm" --groups ops
    table E base_m2 queue_m2
}
step_F() {
    log ""; log "== F. 1 to $ALL threads: a weight of 2048 x 2048, a layer of T-Qwen4's experts and two dense products, 512 tokens"
    local n threads=1
    for n in 2 3 4 5 6 8 10 12; do [ "$n" -le "$ALL" ] && threads="$threads,$n"; done
    : > "$OUT/logs/F.txt"
    turns F 3 "$threads" "neon queue sme2" "d:t3_2:2048:2048:512 l:q4:512:1 m:512:1"
    table F neon queue sme2
}
step_G() {
    [ -n "$MODEL" ] || { log ""; log "no MODEL: step G left out"; return; }
    log ""; log "== G. T-Qwen4, repacked: tokens a second"
    local names=${NAMES_G:-"neon base_m2 queue sme2"} r x rounds=3
    rounds=${ROUNDS_G:-$rounds}; [ "$QUICK" = 1 ] && rounds=1
    : > "$OUT/logs/G.txt"
    for r in $(seq 0 $((rounds - 1))); do for x in $(order "$r" $names); do
        pick "$x"
        limit "${FAKE_BENCH:-$W/model_$B/bin/llama-bench}" -m "$MODEL" ${PLE:+--ple "$PLE"} -ngl 0 --repack 1 -t "$FAST,$ALL" -p 512 -n 32 -ub 512 -r 2 -o csv 2> "$OUT/logs/last_G.err" < /dev/null | python3 -c 'import csv, sys
for q in csv.DictReader(sys.stdin): print(sys.argv[1], sys.argv[2], q["n_threads"], "prompt" if int(q["n_prompt"]) else "token", q["avg_ts"])' "$x" "$r" >> "$OUT/logs/G.txt"
        [ "${PIPESTATUS[0]}" = 0 ] || bad "step G: $x, round $r: $(tail -n 1 "$OUT/logs/last_G.err" | cut -c1-200)"
    done; done
    pick x
    python3 - "$OUT/logs/G.txt" $names <<'PY' | tee -a "$R"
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
        print('  %-10s middle %8.2f  best %8.2f  (%d)   / %s %.4f (%.4f .. %.4f)' % (t, st.median(a.values()), max(a.values()), len(a), names[0], st.mean(q) if q else 0, min(q, default=0), max(q, default=0)))
sys.exit(0 if v else 1)
PY
    [ "${PIPESTATUS[0]}" = 0 ] || bad "step G: no turns"
}
SHARES="d:t3_2:2048:2048:32 d:t3_2:2048:2048:48 d:t3_2:2048:2048:64 d:t3_2:2048:2048:96 d:t3_2:2048:2048:128 d:t3_2:2048:2048:256 d:t3_2:2048:2048:512 d:u27_1:2048:12288:64 d:u27_1:2048:12288:512"
SHARES="$SHARES d:u81_1:2048:2048:512 a:t3_2:512:2048:160:8:512 b:t3_2:2048:512:160:8:512 b:t3_2:2048:512:160:8:2048 m:512:1"
step_H() {
    log ""; log "== H. sme2 with other constants: the unit's least number of columns, its share"
    local names=${NAMES_H:-"neon sme2 sme2+min48 sme2+min64 sme2+min96 sme2+min128 sme2+s3 sme2+s4.5"}
    : > "$OUT/logs/H.txt"
    turns H 5 "$FAST,$ALL" "$names" "$SHARES"
    # shellcheck disable=SC2086
    table H $names
}
step_I() {
    log ""; log "== I. tiles: the older form of the unit's kernels beside the faster NEON ones (neon: sme2 without the unit)"
    local names=${NAMES_I:-"tiles+off neon tiles tiles+s3 tiles+s3+min64 tiles+s3+min128 tiles+s2+min128"}
    : > "$OUT/logs/I.txt"
    turns I 5 "$FAST,$ALL" "$names" "$SHARES"
    # shellcheck disable=SC2086
    table I $names
}
for s in $STEPS; do
    case $s in
        T|P|A|B|C|D|E|F|G|H|I) step_$s ;;
        *) bad "no step $s" ;;
    esac
    log "-- step $s ended $(date -u +%T); $(uptime | sed 's/.*load/load/')"
done
log ""; log "== the figures, question by question"
python3 - "$OUT/logs" "$FAST" "$ALL" <<'PY' | tee -a "$R"
import collections, math, os, sys
d, fast, al = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
def read(s):
    v = {}
    p = os.path.join(d, s + '.txt')
    if not os.path.exists(p): return v
    for l in open(p, errors='replace'):
        if l.startswith('RESULT'):
            q = l.split(); k = (q[1], int(q[2].split('=')[1]), ' '.join(q[7:])); v[k] = min(v.get(k, 1e30), float(q[3].split('=')[1]))
    return v
def mean(v, a, b, th, sel=lambda c: True):
    r = [v[a, th, c]/v[b, th, c] for (x, t, c) in v if x == a and t == th and (b, th, c) in v and sel(c)]
    return (math.exp(sum(map(math.log, r))/len(r)), min(r), max(r), len(r)) if r else None
def say(name, m): print('  %-66s %s' % (name, 'mean %.3f, %.3f .. %.3f, %d cases' % m if m else 'no figures'))
A, B, C, D = read('A'), read('B'), read('C'), read('D')
print('1. the unit: how many times as fast as NEON alone')
for th in (fast, al):
    for x in ('base', 'queue', 'sme2', 'sme2+c256', 'sme2+c1024'): say('%s, %d threads' % (x, th), mean(B, 'neon', x, th))
for s, first in (('H', 'neon'), ('I', 'tiles+off')):
    v = read(s); g = {}
    for x in sorted({k[0] for k in v} - {first}):
        m = [mean(v, first, x, th) for th in (fast, al)]
        if all(m): g[x] = math.sqrt(m[0][0]*m[1][0]); print('2. step %s: %-16s mean %.3f with %d threads (least %.3f), %.3f with %d (least %.3f)' % (s, x, m[0][0], fast, m[0][1], m[1][0], al, m[1][1]))
    if g: print('2. step %s, best over both numbers of threads: %s %.3f' % (s, max(g, key=g.get), max(g.values())))
for c in (16, 32, 48, 64): say('3. the unit against NEON, one thread, %d columns' % c, mean(A, 'neon', 'min16', 1, lambda n: n.endswith(':%d' % c)))
for th in (1, fast): say('4. matrix multiply against dot product, %d threads' % th, mean(C, 'neon', 'mmla', th))
for th in (1, fast): say('5. BF16 weights without the BF16 dot product, %d threads' % th, mean(D, 'sme2', 'nobf', th, lambda n: ' bf16 ' in ' ' + n + ' '))
PY
log "sme_speed_mac: done $(date -u +%FT%TZ), $N_BAD failed checks"
[ $N_BAD = 0 ]
