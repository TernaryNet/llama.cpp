#!/bin/bash
# ops_mac.sh: products, layers and single operations of the CPU backend, today's qwen4 against the branches that wait for it; no Metal, no model
#   Needs: Xcode command line tools, cmake, python3, git. It fetches the trees by commit from REPO and copies nothing else.
#   Run:   git clone --depth 1 --branch bench-cpu-ops https://github.com/TernaryNet/llama.cpp.git tools
#          mkdir ops && cd ops && bash ../tools/bench/mac/ops_mac.sh        alone on the machine: about 45 minutes
#   Keeps: ops_mac.txt (its last line starts with "ops_mac: done"), results.txt, table.md and logs/; the trees are removed.
#   env:   ROUNDS (4), MS (longest time of a case in milliseconds, 150), THREADS ("1,<fast cores>"), GROUPS_OF ("products,layers,ops"),
#          FILTER (cases with one of these texts, separated by |), WORK (a directory that is kept), LIMIT_S (longest time of one program, 1800),
#          STEPS ("tests times"); RUN, M2, MINE, CMAKE_MORE as in sme_speed_mac.sh
# Builds, all with Release, without Metal, BLAS and OpenMP:
#   base   qwen4 for this machine        queue   all branches that wait, merged
#   base_m2, queue_m2   the same two with -mcpu=apple-m2: what the owner of an M2 or M3 gets, and no matrix unit
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${REPO:-https://github.com/TernaryNet/llama.cpp.git}
STEPS=${STEPS:-"tests times"} ROUNDS=${ROUNDS:-4} MS=${MS:-150} LIMIT_S=${LIMIT_S:-1800} RUN=${RUN:-} FILTER=${FILTER:-} GROUPS_OF=${GROUPS_OF:-products,layers,ops}
OUT=$PWD R=$PWD/ops_mac.txt
mkdir -p "$OUT/logs"; : > "$R"
log() { echo "$*" | tee -a "$R"; }
N_BAD=0
bad() { N_BAD=$((N_BAD + 1)); log "!! $*"; }
if [ -n "${WORK:-}" ]; then mkdir -p "$WORK"; W=$(cd "$WORK" && pwd); else W=$(mktemp -d "${TMPDIR:-/tmp}/ops_mac.XXXXXX") || exit 1; trap 'rm -rf "${W:?}"' EXIT; fi
limit() { perl -e 'alarm shift; exec @ARGV or exit 127' "$LIMIT_S" "$@"; }
has() { case " $STEPS " in *" $1 "*) return 0 ;; esac; return 1; }
FAST=${FAST:-$(sysctl -n hw.perflevel0.physicalcpu 2> /dev/null || echo 4)}
ALL=${ALL:-$(sysctl -n hw.physicalcpu 2> /dev/null || echo 10)}
J=${J:-$ALL} THREADS=${THREADS:-1,$FAST}
QWEN4=05390988ca02784af6a4b252f19313c97701fc9d QUEUE=a1206507498adcbebbff8d55c6914b08e49b2f1d
M2=${M2-"-DGGML_NATIVE=OFF -DCMAKE_C_FLAGS=-mcpu=apple-m2 -DCMAKE_CXX_FLAGS=-mcpu=apple-m2"}
MINE=${MINE-"-DGGML_NATIVE=ON"}
log "== ops_mac $(date -u +%FT%TZ): $FAST fast cores of $ALL, threads $THREADS, $ROUNDS rounds"
{ sw_vers | tr '\n' ' '; echo; sysctl -n machdep.cpu.brand_string; cc --version | head -n 1; cmake --version | head -n 1; uptime; } 2>&1 | tee -a "$R"
get() {  # <directory> <commit>
    { git init -q "$W/$1" && git -C "$W/$1" remote add origin "$REPO" && git -C "$W/$1" fetch -q --depth 1 origin "$2" && git -C "$W/$1" checkout -q FETCH_HEAD; } 2>> "$R" || { bad "cannot fetch $2"; exit 1; }
    [ "$(git -C "$W/$1" rev-parse HEAD)" = "$2" ] || { bad "$1 is another commit"; exit 1; }
}
[ -d "$W/base" ] || get base $QWEN4
[ -d "$W/queue" ] || get queue $QUEUE
COMMON="-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_ACCELERATE=OFF -DGGML_OPENMP=OFF ${CMAKE_MORE:-}"
# <name> <source> <targets> <flags>
build() {
    local n=$1 src=$2 target=$3 l=$OUT/logs/build_$1.log; shift 3
    # shellcheck disable=SC2086
    { cmake -S "$src" -B "$W/b_$n" $COMMON "$@" && cmake --build "$W/b_$n" -j "$J" --target $target; } > "$l" 2>&1 || bad "build of $n: $(grep -m 1 'error' "$l" | cut -c1-200)"
    log "$(date -u +%T) built $n: $(grep -c 'warning:' "$l") warnings, flags $(grep -oE -- '-mcpu=[a-z0-9+-]*|-march=[a-z0-9+.-]*' "$l" | sort -u | tr '\n' ' ')"
}
exe() { local p; for p in "$W/b_$1/$2" "$W/b_$1/bin/$2"; do [ -x "$p" ] && { echo "$p"; return; }; done; echo "$W/b_$1/$2"; }
if has tests; then
    log ""; log "== the unit tests of the merged branches, for this machine"
    ALL_TESTS=$(cd "$W/queue/tests" && ls test-fork-*.cpp test-mul-mat-float.cpp test-lightning-indexer.cpp test-cpu-*.cpp test-gated-delta-net*.cpp 2> /dev/null | sed 's/\.cpp$//' | sort -u | tr '\n' ' ')
    # shellcheck disable=SC2086
    build tests "$W/queue" "$ALL_TESTS" -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON $MINE
    for t in $ALL_TESTS; do
        s=$(date +%s)
        ( cd "$W/queue" && limit $RUN "$(exe tests "$t")" ) > "$OUT/logs/$t.txt" 2>&1 < /dev/null; rc=$?
        [ $rc = 0 ] || bad "$t fails, exit $rc"
        log "$t: exit $rc, $(grep -c FAIL "$OUT/logs/$t.txt") FAIL lines, $(($(date +%s) - s)) s; $(tail -n 1 "$OUT/logs/$t.txt" | cut -c1-120)"
    done
fi
if has times; then
    log ""; log "== times"
    # shellcheck disable=SC2086
    { build base "$HERE/.." bench-cpu-ops "-DGGML_DIR=$W/base/ggml" $MINE; build queue "$HERE/.." bench-cpu-ops "-DGGML_DIR=$W/queue/ggml" $MINE
      build base_m2 "$HERE/.." bench-cpu-ops "-DGGML_DIR=$W/base/ggml" $M2; build queue_m2 "$HERE/.." bench-cpu-ops "-DGGML_DIR=$W/queue/ggml" $M2; }
    : > "$OUT/results.txt"
    for r in $(seq 1 "$ROUNDS"); do
        names="base queue base_m2 queue_m2"; [ $((r % 2)) = 0 ] && names="queue_m2 base_m2 queue base"
        for x in $names; do
            set -- --label "$x" --groups "$GROUPS_OF" --threads "$THREADS" --budget-ms "$MS"
            [ -n "$FILTER" ] && set -- "$@" --filter "$FILTER"
            # shellcheck disable=SC2086
            limit $RUN "$(exe "$x" bench-cpu-ops)" "$@" < /dev/null >> "$OUT/results.txt" 2>> "$OUT/logs/times.err" || bad "round $r: $x fails"
            log "$(date -u +%T) round $r: $x; $(uptime | sed 's/.*load/load/')"
        done
    done
    python3 "$HERE/../table.py" "$OUT/results.txt" base queue base_m2 queue_m2 > "$OUT/table.md" 2>&1 || bad "the table"
    log "$(grep -c '^RESULT' "$OUT/results.txt") results"
fi
log "ops_mac: done $(date -u +%FT%TZ), $N_BAD failed checks"
[ $N_BAD = 0 ]
