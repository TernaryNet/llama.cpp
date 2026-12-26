#!/bin/bash
# model_mac.sh: a whole model with the programs of several commits, on the processor alone (no Metal): tokens a second in turns, and one text
#   Needs: Xcode command line tools, cmake, python3, git and a model file. It fetches the trees by commit from REPO and copies nothing else.
#   Run:   git clone --depth 1 --branch bench-cpu-ops https://github.com/TernaryNet/llama.cpp.git tools
#          mkdir model && cd model && MODEL=<file.gguf> VARIANTS="base=<commit>;new=<commit>" bash ../tools/bench/mac/model_mac.sh   alone on the machine
#   Keeps: model_mac.txt (its last line starts with "model_mac: done"), turns.txt, texts/ and logs/; the trees are removed unless WORK names a directory.
#   env:   VARIANTS (name=commit[,cmake arguments], separated by ;), PLE (the file of the lookup table, if the model has one), ROUNDS (5),
#          THREADS ("<fast cores>,<all cores>"), P (512) and N (128) tokens, BENCH_ARGS (more arguments for llama-bench), TEXT_N (100, 0: no text),
#          WORK, LIMIT_S (longest time of one program, 900), ARGS (cmake arguments of every build; the default builds for this machine)
# Ratios are to the first variant, turn by turn: the middle, the least and the most of them.
set -u
REPO=${REPO:-https://github.com/TernaryNet/llama.cpp.git}
FAST=$(sysctl -n hw.perflevel0.physicalcpu 2> /dev/null || echo 4) ALL=$(sysctl -n hw.physicalcpu 2> /dev/null || getconf _NPROCESSORS_ONLN)
ROUNDS=${ROUNDS:-5} P=${P:-512} N=${N:-128} TEXT_N=${TEXT_N:-100} THREADS=${THREADS:-$FAST,$ALL} LIMIT_S=${LIMIT_S:-900} ARGS=${ARGS-"-DGGML_NATIVE=ON"} BENCH_ARGS=${BENCH_ARGS:-} PLE=${PLE:-}
OUT=$PWD R=$PWD/model_mac.txt
mkdir -p "$OUT/logs" "$OUT/texts"; : > "$R"; : > "$OUT/turns.txt"
log() { echo "$*" | tee -a "$R"; }
N_BAD=0
bad() { N_BAD=$((N_BAD + 1)); log "!! $*"; }
[ -n "${VARIANTS:-}" ] && [ -f "${MODEL:-}" ] || { bad "VARIANTS and MODEL are needed"; exit 1; }
if [ -n "${WORK:-}" ]; then mkdir -p "$WORK"; W=$(cd "$WORK" && pwd); else W=$(mktemp -d "${TMPDIR:-/tmp}/model_mac.XXXXXX") || exit 1; trap 'rm -rf "${W:?}"' EXIT; fi
limit() { perl -e 'alarm shift; exec @ARGV or exit 127' "$LIMIT_S" "$@"; }
J=${J:-$ALL}
log "== model_mac $(date -u +%FT%TZ): $(basename "$MODEL"), threads $THREADS, $ROUNDS rounds, a prompt of $P tokens and $N generated ones"
{ sysctl -n machdep.cpu.brand_string; cc --version | head -n 1; uptime; } 2>&1 | tee -a "$R"
COMMON="-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_ACCELERATE=OFF -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF"
names=""
IFS=';' read -r -a entries <<< "$VARIANTS"
for e in "${entries[@]}"; do
    n=${e%%=*} rest=${e#*=}; c=${rest%%,*} more=""
    [ "$rest" != "$c" ] && more=${rest#*,}
    t=$W/src_$c l=$OUT/logs/build_$n.log
    if [ ! -d "$t" ]; then
        { git init -q "$t" && git -C "$t" fetch -q --depth 1 "$REPO" "$c" && git -C "$t" checkout -q FETCH_HEAD; } 2>> "$R" || { bad "cannot fetch $c"; rm -rf "${t:?}"; continue; }
    fi
    [ "$(git -C "$t" rev-parse HEAD)" = "$c" ] || { bad "$n is another commit"; continue; }
    # shellcheck disable=SC2086
    { cmake -S "$t" -B "$W/m_$n" $COMMON $ARGS $more && cmake --build "$W/m_$n" -j "$J" --target llama-bench llama-completion; } > "$l" 2>&1 || { bad "build of $n: $(grep -m 1 'error' "$l" | cut -c1-200)"; continue; }
    log "$(date -u +%T) built $n: $c, flags $(grep -oE -- '-mcpu=[a-z0-9+-]*|-march=[a-z0-9+.-]*' "$l" | sort -u | tr '\n' ' ')"
    names="$names $n"
done
[ -n "$names" ] || { bad "no build"; exit 1; }
cat "$MODEL" ${PLE:+"$PLE"} > /dev/null
if [ "$TEXT_N" != 0 ]; then
    for x in $names; do
        limit "$W/m_$x/bin/llama-completion" -m "$MODEL" ${PLE:+--ple "$PLE"} -ngl 0 -t "$FAST" --temp 0 -n "$TEXT_N" -no-cnv -c 2048 \
            -p "Write a Python function that merges two sorted lists, then explain in two sentences why it is linear." > "$OUT/texts/$x.txt" 2> "$OUT/logs/text_$x.err" < /dev/null || bad "the text of $x: $(tail -n 1 "$OUT/logs/text_$x.err" | cut -c1-200)"
        log "text of $x: $(wc -c < "$OUT/texts/$x.txt" | tr -d ' ') bytes, hash $(git hash-object "$OUT/texts/$x.txt" | cut -c1-12)"
    done
fi
for r in $(seq 1 "$ROUNDS"); do
    turn=$names; [ $((r % 2)) = 0 ] && turn=$(echo "$names" | tr ' ' '\n' | tail -r 2> /dev/null || echo "$names" | tr ' ' '\n' | tac)
    for x in $turn; do
        # shellcheck disable=SC2086
        limit "$W/m_$x/bin/llama-bench" -m "$MODEL" ${PLE:+--ple "$PLE"} -ngl 0 --repack 1 -t "$THREADS" -p "$P" -n "$N" -ub 512 -r 1 $BENCH_ARGS -o csv 2> "$OUT/logs/last.err" < /dev/null | python3 -c 'import csv, sys
for q in csv.DictReader(sys.stdin): print(sys.argv[1], sys.argv[2], q["n_threads"], "prompt" if int(q["n_prompt"]) else "answer", q["avg_ts"])' "$x" "$r" >> "$OUT/turns.txt"
        [ "${PIPESTATUS[0]}" = 0 ] || bad "$x, round $r: $(tail -n 1 "$OUT/logs/last.err" | cut -c1-200)"
    done
    log "$(date -u +%T) round $r; $(uptime | sed 's/.*load/load/')"
done
# shellcheck disable=SC2086
python3 - "$OUT/turns.txt" $names <<'PY' | tee -a "$R"
import collections, statistics as st, sys
v = collections.defaultdict(dict); names = sys.argv[2:]
for l in open(sys.argv[1]):
    t, r, n, k, x = l.split(); v[k, int(n), t][int(r)] = float(x)
for k, n in sorted({(k, n) for k, n, t in v}):
    print('%s, %d threads' % (k, n))
    for t in names:
        a, b = v.get((k, n, t), {}), v.get((k, n, names[0]), {})
        q = [a[r]/b[r] for r in a if r in b]
        if q: print('  %-10s middle %8.2f  best %8.2f  (%d)   / %s %.3f (%.3f .. %.3f)' % (t, st.median(a.values()), max(a.values()), len(a), names[0], st.median(q), min(q), max(q)))
        else: print('  %-10s no turns' % t)
PY
log "model_mac: done $(date -u +%FT%TZ), $N_BAD failed checks"
[ $N_BAD = 0 ]
