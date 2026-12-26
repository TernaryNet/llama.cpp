#!/usr/bin/env bash
# fork: tests this fork's weight types on a Mac's GPU against the CPU and measures the forms of their kernels.
#
#   git clone --depth 1 -b <this branch> https://github.com/TernaryNet/llama.cpp && llama.cpp/scripts/fork-metal-check.sh
#
# cmake has to be there. Everything it writes is in build-metal/ and results-metal/ of the clone; results-metal/summary.txt has a line for
# each step. The last line of the output starts with "metal: done".
#
#   FORK_MODEL=<gguf>   also measures llama-bench with the kernels as they were and in the forms of FORK_FORMS
#   FORK_FORMS="00 10 20 30 11 21 12"   the forms: the way of rounding, the way of loading (see kernels/dequantize.h)
#   FORK_TYPES, FORK_ONLY=build|test|speed|model
# macOS has bash 3.2 and no timeout.
set -uo pipefail
cd "$(dirname "$0")/.."

FORMS=${FORK_FORMS:-00 10 20 30 11 21 12}
ONLY=${FORK_ONLY:-build test speed model}
DEVICE=${FORK_DEVICE:-MTL0}
OUT=$PWD/results-metal
BIN=$PWD/build-metal/bin
OLD='u27_1|u81_1|t3_2|p5_1|u9_1|t3_1'
if grep -q GGML_TYPE_T3_7 ggml/include/ggml.h; then NEW='p5_0|t3_3|p5_2|p5_4|t3_7'; else NEW='p5_0|t3_3|t3_4|u9_2|t3_6|u9_3'; fi
TYPES=${FORK_TYPES:-$NEW|$OLD}
mkdir -p "$OUT"
steps=0
failed=0

# step <name> <seconds> <command ...>: the output goes to <name>.txt
step() {
    local name=$1 limit=$2 start=$SECONDS code
    shift 2
    perl -e 'alarm shift; exec @ARGV or die' "$limit" "$@" > "$OUT/$name.txt" 2>&1
    code=$?
    steps=$((steps + 1))
    [ $code -eq 0 ] || failed=$((failed + 1))
    printf '%-4s %-24s exit %3d %5d s  %s\n' "$([ $code -eq 0 ] && echo OK || echo FAIL)" "$name" $code $((SECONDS - start)) \
        "$(grep -aE 'tests passed|error:|Assert' "$OUT/$name.txt" | tail -1 | cut -c1-120)" | tee -a "$OUT/summary.txt"
    return $code
}
has() { case " $ONLY " in *" $1 "*) return 0 ;; esac; return 1; }

echo "commit $(git rev-parse --short HEAD), $(sysctl -n machdep.cpu.brand_string), macOS $(sw_vers -productVersion), $(date)" | tee -a "$OUT/summary.txt"

if has build; then
    step configure 600 cmake -B build-metal -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_SERVER=OFF || exit 1
    step build 3600 cmake --build build-metal -j "$(sysctl -n hw.logicalcpu)" --target test-backend-ops llama-bench llama-completion || exit 1
fi

if has test; then
    # every form: all products, rows and copies of the types. A type that the GPU declines is "not supported", not a failure: counted
    for f in $FORMS; do
        step "test.$f" 3600 env GGML_METAL_FORK_ROUND=${f:0:1} GGML_METAL_FORK_LOAD=${f:1:1} GGML_METAL_FORK_ALL=1 \
            "$BIN/test-backend-ops" test -b "$DEVICE" -o MUL_MAT,MUL_MAT_ID,GET_ROWS,CPY -p "type(_a|_src)?=($TYPES)[,)]?"
        for t in $(echo "$TYPES" | tr '|' ' '); do
            printf '  %s %-6s OK %5d  FAIL %3d  not supported %4d\n' "$f" "$t" \
                "$(grep -aE "=$t," "$OUT/test.$f.txt" | grep -ac 'OK')" "$(grep -aE "=$t," "$OUT/test.$f.txt" | grep -ac 'FAIL')" \
                "$(grep -aE "=$t," "$OUT/test.$f.txt" | grep -ac 'not supported')"
        done | tee -a "$OUT/summary.txt"
    done
    if grep -q GGML_OP_FP8_ROUND ggml/include/ggml.h; then
        step test.fp8 600 "$BIN/test-backend-ops" test -b "$DEVICE" -o FP8_ROUND
    fi
    # the types with kernels of their own, as they are without the switch
    step test.own 3600 "$BIN/test-backend-ops" test -b "$DEVICE" -o MUL_MAT,MUL_MAT_ID,GET_ROWS,CPY -p "type(_a|_src)?=($OLD)[,)]?"
fi

if has speed; then
    # twice, the second time in the other order
    order="own $FORMS"
    for r in 1 2; do
        for f in $order; do
            if [ "$f" = own ]; then
                step "speed.own.$r" 3600 env FORK_METAL_SPEED=1 "$BIN/test-backend-ops" perf -b "$DEVICE" -o MUL_MAT,MUL_MAT_ID
            else
                step "speed.$f.$r" 3600 env FORK_METAL_SPEED=1 GGML_METAL_FORK_ROUND=${f:0:1} GGML_METAL_FORK_LOAD=${f:1:1} GGML_METAL_FORK_ALL=1 \
                    "$BIN/test-backend-ops" perf -b "$DEVICE" -o MUL_MAT,MUL_MAT_ID
            fi
        done
        order=$(for f in $order; do echo "$f"; done | tail -r | tr '\n' ' ')
    done
    python3 scripts/fork-metal-read.py "$OUT" | tee "$OUT/table.txt"
fi

if has model && [ -n "${FORK_MODEL:-}" ]; then
    for r in 1 2 3; do
        for f in own $FORMS; do
            if [ "$f" = own ]; then set -- env; else
                set -- env GGML_METAL_FORK_ROUND=${f:0:1} GGML_METAL_FORK_LOAD=${f:1:1} GGML_METAL_FORK_ALL=1; fi
            step "model.$f.$r" 3600 "$@" "$BIN/llama-bench" -m "$FORK_MODEL" -ngl 99 -p 512 -n 64 -r 3 ${FORK_BENCH:-}
            grep -aE 'pp512|tg64' "$OUT/model.$f.$r.txt" | sed "s/^/  $f /" | tee -a "$OUT/summary.txt"
        done
    done
fi

echo "metal: done, $failed of $steps steps failed, $((SECONDS/60)) min, results in $OUT" | tee -a "$OUT/summary.txt"
exit $((failed > 0))
