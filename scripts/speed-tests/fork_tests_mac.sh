#!/bin/bash
# fork_tests_mac.sh: the fork's own tests on an Apple M4, a branch at a time. No model is loaded, nothing is installed.
#   Needs: Xcode command line tools, cmake.  Run: bash fork_tests_mac.sh   in an empty directory. About 2 to 3 hours; at most
#   LIMIT_S seconds a step. Keeps: fork_tests_mac.txt and logs/ beside it; the build trees are removed branch by branch.
# What it answers: do the repacked CPU kernels hold on the SME path (M4 has it, no machine so far had), and do the Metal
# kernels agree with the CPU on every operator and every model graph of each branch.
set -u
REPO=https://github.com/TernaryNet/llama.cpp.git
REFS=${REFS:-"qwen4 cpu-repack-neon-tiles cpu-repack-neon-ahead cpu-arm-float-products cpu-repack-even-shares cpu-plain-rows deepseek cpu-kernels-deepseek nemochonk-upstream-1 cpu-kernels-nemochonk qwen38 cpu-port-qwen38 inkling inkling-cpu-repack inkling-own-ops"}
CMAKE_MORE=${CMAKE_MORE:-}
LIMIT_S=${LIMIT_S:-1500}
OUT=$PWD; T=$OUT/fork_tests_mac.txt; mkdir -p "$OUT/logs"
J=$(sysctl -n hw.ncpu 2> /dev/null || nproc)
W=$(mktemp -d "${TMPDIR:-/tmp}/fork_tests.XXXXXX") || exit 1
trap 'rm -rf "${W:?}"' EXIT
limit() { perl -e 'alarm shift; exec @ARGV or exit 127' "$LIMIT_S" "$@"; }   # macOS has no timeout(1); 142 = cut off
{
    date -u; sw_vers 2> /dev/null | tr '\n' ' '; echo; sysctl -n machdep.cpu.brand_string 2> /dev/null
    sysctl hw.optional.arm.FEAT_SME hw.optional.arm.FEAT_SME2 hw.optional.arm.FEAT_I8MM hw.optional.arm.FEAT_BF16 2> /dev/null
    cc --version 2>&1 | head -n 1; cmake --version | head -n 1
    cc -mcpu=native -dM -E - < /dev/null 2> /dev/null | grep -E "__ARM_FEATURE_(SME|MATMUL_INT8|BF16|DOTPROD) " | tr '\n' ' '; echo
} | tee "$T"
run() {  # <ref> <name> <command...>
    local ref=$1 name=$2 log rc; shift 2; log=$OUT/logs/$ref.$name.log
    limit "$@" > "$log" 2>&1 < /dev/null; rc=$?
    echo "$ref $name rc=$rc :: fails $(grep -c 'FAIL' "$log") :: $(perl -pe 's/\e\[[0-9;]*m//g' "$log" | grep -E 'OK|FAIL|passed|checked|checks' | tail -n 1 | cut -c1-140)" | tee -a "$T"
}
for ref in $REFS; do
    s=$W/src b=$W/build; rm -rf "${s:?}" "${b:?}"
    git clone -q --depth 1 --branch "$ref" "$REPO" "$s" 2>> "$T" || { echo "$ref: clone failed" | tee -a "$T"; continue; }
    echo "== $ref $(git -C "$s" rev-parse --short=9 HEAD)" | tee -a "$T"
    tests=""
    for t in test-fork-repack test-fork-vec-dot test-cpu-ops-exact test-mul-mat-float test-fork-p5-4-t3-7 test-inkling-fuse test-inkling-cpu-ops test-backend-ops test-llama-archs; do
        [ -f "$s/tests/$t.cpp" ] && tests="$tests $t"
    done
    # shellcheck disable=SC2086
    if ! { cmake -S "$s" -B "$b" -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF $CMAKE_MORE && cmake --build "$b" -j "$J" --target $tests; } > "$OUT/logs/$ref.build.log" 2>&1; then
        echo "$ref: BUILD FAILED: $(grep -m 1 'error' "$OUT/logs/$ref.build.log" | cut -c1-200)" | tee -a "$T"; continue
    fi
    echo "$ref warnings $(grep -c 'warning:' "$OUT/logs/$ref.build.log")" | tee -a "$T"
    for t in $tests; do
        case $t in
            test-backend-ops) run "$ref" "$t" "$b/bin/$t" test ;;
            *)                run "$ref" "$t" "$b/bin/$t" ;;
        esac
    done
    [ -x "$b/bin/test-fork-repack" ] && run "$ref" refused-view "$b/bin/test-fork-repack" --refused-view
    # what Metal cannot run yet: the operators and types it hands back
    if [ -f "$OUT/logs/$ref.test-backend-ops.log" ]; then
        perl -pe 's/\e\[[0-9;]*m//g' "$OUT/logs/$ref.test-backend-ops.log" | grep -i 'not supported' | grep -oE '^ *[A-Z_0-9]+\(|type(_a)?=[a-z0-9_]+' | sort | uniq -c | sort -rn | head -n 60 > "$OUT/logs/$ref.not_supported.txt"
    fi
done
echo "ALL DONE $(date -u)" | tee -a "$T"
