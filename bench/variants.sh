#!/bin/bash
# variants.sh <tree> <build>: env CPUS (the processors to use), ONLY (some variants), TESTS, CC_OF_TESTS, CXX_OF_TESTS
# The tests of the CPU kernels with every variant of the CPU backend that a release carries (GGML_CPU_ALL_VARIANTS). The build has the variants as modules
# (cmake -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON), and the project builds no tests then; here each test is linked with one module after the other
set -u
T=$(readlink -f "$1"); B=$(readlink -f "$2"); O=$B/tests_of_variants; mkdir -p "$O"; bad=0
TESTS=${TESTS:-"test-fork-repack test-fork-vec-dot test-cpu-ops-exact test-cpu-fusion test-mul-mat-float test-cpu-conv-step test-cpu-delta-net-cells test-lightning-indexer"}
for t in $TESTS; do
    [ -f "$T/tests/$t.cpp" ] || { echo "$t: this tree has none"; continue; }
    nice -n 7 ${CXX_OF_TESTS:-g++} -std=c++17 -O2 -DGGML_BACKEND_SHARED -DGGML_SHARED -DGGML_USE_CPU -I"$T/ggml/include" -I"$T/tests" -c "$T/tests/$t.cpp" -o "$O/$t.o" || { echo "FAIL $t does not compile"; exit 1; }
done
cat > "$O/score.c" <<'END'
#include <dlfcn.h>
#include <stdio.h>
int main(int argc, char ** argv) {
    void * h = argc > 1 ? dlopen(argv[1], RTLD_NOW) : 0;
    int (*score)(void) = h ? (int (*)(void)) dlsym(h, "ggml_backend_score") : 0;
    if (!score) { printf("%s\n", h ? "no score" : dlerror()); return 2; }
    printf("%d\n", score());
    return 0;
}
END
${CC_OF_TESTS:-gcc} "$O/score.c" -o "$O/score" -ldl || exit 1
for m in "$B"/bin/libggml-cpu-*.so; do
    v=$(basename "$m" .so); v=${v#libggml-cpu-}
    [ -n "${ONLY:-}" ] && case " $ONLY " in *" $v "*) ;; *) continue ;; esac
    p=$(LD_LIBRARY_PATH="$B/bin" "$O/score" "$m") || { echo "FAIL $v: $p"; bad=1; continue; }
    [ "$p" = 0 ] && { echo "skip $v: this processor cannot run it"; continue; }
    for t in $TESTS; do
        [ -f "$O/$t.o" ] || continue
        ${CXX_OF_TESTS:-g++} "$O/$t.o" -o "$O/$t.$v" "$m" "$B"/bin/libggml.so "$B"/bin/libggml-base.so -Wl,-rpath,"$B/bin" -pthread || { echo "FAIL $v, $t: does not link"; bad=1; continue; }
        s=$(date +%s)
        LD_LIBRARY_PATH="$B/bin" nice -n 7 ${CPUS:+taskset -c "$CPUS"} env OMP_WAIT_POLICY=passive timeout 1800 "$O/$t.$v" > "$O/$t.$v.txt" 2>&1; e=$?
        l=$(tail -n 1 "$O/$t.$v.txt" | cut -c1-110)
        [ $e = 0 ] && k=ok || { k=FAIL; bad=1; }
        printf '%-4s %-15s %-26s exit %d, %3d s, %s\n' $k "$v" "$t" $e $(($(date +%s) - s)) "$l"
        rm -f "$O/$t.$v"
    done
done
[ $bad = 0 ] && echo "ALL VARIANTS PASS" || echo "A VARIANT FAILS"
exit $bad
