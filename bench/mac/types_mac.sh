#!/bin/bash
# types_mac.sh: one matrix in every weight type (or another group of cases) with the CPU backends of several commits; no Metal, no model
#   Needs: Xcode command line tools, cmake, python3, git. It fetches the trees by commit from REPO and copies nothing else.
#   Run:   git clone --depth 1 --branch bench-cpu-ops https://github.com/TernaryNet/llama.cpp.git tools
#          mkdir types && cd types && VARIANTS="base=<commit>;queue=<commit>" bash ../tools/bench/mac/types_mac.sh        alone on the machine
#   Keeps: types_mac.txt (its last line starts with "types_mac: done"), results.txt and logs/; the trees are removed unless WORK names a directory.
#   env:   VARIANTS (name=commit[,cmake arguments], separated by ;), ROUNDS (2), MS (longest time of a case in milliseconds, 80), THREADS ("1"),
#          GROUPS_OF ("types"), FILTER (cases with one of these texts, separated by |), WORK, LIMIT_S (longest time of one program, 900),
#          ARGS (cmake arguments of every build; the default builds for this machine)
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${REPO:-https://github.com/TernaryNet/llama.cpp.git}
ROUNDS=${ROUNDS:-2} MS=${MS:-80} LIMIT_S=${LIMIT_S:-900} FILTER=${FILTER:-} GROUPS_OF=${GROUPS_OF:-types} THREADS=${THREADS:-1} ARGS=${ARGS-"-DGGML_NATIVE=ON"}
OUT=$PWD R=$PWD/types_mac.txt
mkdir -p "$OUT/logs"; : > "$R"; : > "$OUT/results.txt"
log() { echo "$*" | tee -a "$R"; }
N_BAD=0
bad() { N_BAD=$((N_BAD + 1)); log "!! $*"; }
[ -n "${VARIANTS:-}" ] || { bad "no VARIANTS"; exit 1; }
if [ -n "${WORK:-}" ]; then mkdir -p "$WORK"; W=$(cd "$WORK" && pwd); else W=$(mktemp -d "${TMPDIR:-/tmp}/types_mac.XXXXXX") || exit 1; trap 'rm -rf "${W:?}"' EXIT; fi
limit() { perl -e 'alarm shift; exec @ARGV or exit 127' "$LIMIT_S" "$@"; }
J=${J:-$(getconf _NPROCESSORS_ONLN)}
log "== types_mac $(date -u +%FT%TZ): groups $GROUPS_OF, threads $THREADS, $ROUNDS rounds"
{ sysctl -n machdep.cpu.brand_string; sysctl hw.optional.arm.FEAT_SME2; cc --version | head -n 1; uptime; } 2>&1 | tee -a "$R"
COMMON="-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_ACCELERATE=OFF -DGGML_OPENMP=OFF"
names=""
IFS=';' read -r -a entries <<< "$VARIANTS"
for e in "${entries[@]}"; do
    n=${e%%=*} rest=${e#*=}; c=${rest%%,*} more=""
    [ "$rest" != "$c" ] && more=${rest#*,}
    t=$W/src_$c
    if [ ! -d "$t" ]; then
        { git init -q "$t" && git -C "$t" fetch -q --depth 1 "$REPO" "$c" && git -C "$t" checkout -q FETCH_HEAD; } 2>> "$R" || { bad "cannot fetch $c"; rm -rf "${t:?}"; continue; }
    fi
    [ "$(git -C "$t" rev-parse HEAD)" = "$c" ] || { bad "$n is another commit"; continue; }
    l=$OUT/logs/build_$n.log
    # shellcheck disable=SC2086
    { cmake -S "$HERE/.." -B "$W/b_$n" $COMMON "-DGGML_DIR=$t/ggml" $ARGS $more && cmake --build "$W/b_$n" -j "$J" --target bench-cpu-ops; } > "$l" 2>&1 || { bad "build of $n: $(grep -m 1 'error' "$l" | cut -c1-200)"; continue; }
    log "$(date -u +%T) built $n: $c, $(grep -c 'warning:' "$l") warnings, flags $(grep -oE -- '-mcpu=[a-z0-9+-]*|-march=[a-z0-9+.-]*' "$l" | sort -u | tr '\n' ' ')"
    names="$names $n"
done
for r in $(seq 1 "$ROUNDS"); do
    turn=$names; [ $((r % 2)) = 0 ] && turn=$(echo "$names" | tr ' ' '\n' | tail -r 2> /dev/null || echo "$names" | tr ' ' '\n' | tac)
    for x in $turn; do
        set -- --label "$x" --groups "$GROUPS_OF" --threads "$THREADS" --budget-ms "$MS"
        [ -n "$FILTER" ] && set -- "$@" --filter "$FILTER"
        limit "$W/b_$x/bench-cpu-ops" "$@" < /dev/null >> "$OUT/results.txt" 2>> "$OUT/logs/times.err" || bad "round $r: $x fails"
    done
    log "$(date -u +%T) round $r; $(uptime | sed 's/.*load/load/')"
done
log "$(grep -c '^RESULT' "$OUT/results.txt") results"
log "types_mac: done $(date -u +%FT%TZ), $N_BAD failed checks"
[ $N_BAD = 0 ]
