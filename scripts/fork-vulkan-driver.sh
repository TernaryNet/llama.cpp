#!/usr/bin/env bash
# fork: two questions about a card whose driver has NVIDIA's decode vectors (VK_NV_cooperative_matrix_decode_vector, driver 615).
#
# 1. On such a driver programs ended with "double free or corruption" behind correct results, about every sixth run. Whose is it? The same
#    program runs many times with upstream's master, with the branch qwen4 and with qwen4 and the pull requests 66, 68 and 69.
# 2. Products of this fork's types with KHR matrices (new) or with the NV ones and decode vectors (old): which are faster?
#
#   git clone --depth 1 -b <this branch> https://github.com/TernaryNet/llama.cpp
#   FORK_MODEL=<first file of T-Qwen4, 00001-of-00002> llama.cpp/scripts/fork-vulkan-driver.sh
#
# If scripts/fork-vulkan-card.sh has not run in this clone, it installs the packages and builds the programs first (as root in a container
# with Ubuntu 24.04). Then come three more builds, a model of 2.5 GB from Hugging Face, and the runs; what does not fit into FORK_MINUTES
# (default 65) is left out.
#
# Everything it writes is in vulkan-sdk/, build-vulkan/, trees/, results-vulkan/ and results-driver/ of the clone. The results are text;
# results-driver/summary.txt has a line for each step. The last line of the output starts with "vulkan driver: done".
#
# To try the script itself: FORK_QUICK=1 measures little, FORK_STOCK=<file> downloads no model.
set -uo pipefail
cd "$(dirname "$0")/.."

OUT=$PWD/results-driver
BIN=$PWD/build-vulkan/bin
model=${FORK_MODEL:?the first file of T-Qwen4, 00001-of-00002}
second=${model/00001-of-00002/00002-of-00002}
ls -L "$model" "$second" > /dev/null || exit 1
mkdir -p "$OUT"
: > "$OUT/summary.txt"
left_out=0
start_all=$SECONDS
END=$((SECONDS + 60 * 60))

# step <name> <seconds> <command ...>: the output goes to <name>.txt
step() {
    local name=$1 limit=$2 start=$SECONDS code
    shift 2
    if [ $((END - SECONDS)) -lt 20 ]; then
        left_out=$((left_out + 1))
        echo "no time left for $name" | tee -a "$OUT/summary.txt"
        return 1
    fi
    [ "$limit" -lt $((END - SECONDS)) ] || limit=$((END - SECONDS))
    timeout "$limit" "$@" > "$OUT/$name.txt" 2>&1
    code=$?
    printf '%-4s %-28s exit %3d %5d s  %s\n' "$([ $code -eq 0 ] && echo OK || echo FAIL)" "$name" $code $((SECONDS - start)) \
        "$(grep -aE '^[0-9]+ checks|tests passed' "$OUT/$name.txt" | tail -2 | sed 's/\x1b\[[0-9;]*m//g' | paste -sd ';')" | tee -a "$OUT/summary.txt"
    return $code
}
finish() {
    local steps failed
    steps=$(grep -cE '^(OK|FAIL) ' "$OUT/summary.txt")
    failed=$(grep -c '^FAIL ' "$OUT/summary.txt")
    echo "vulkan driver: done, $failed of $steps steps failed, $left_out left out, $(((SECONDS - start_all) / 60)) min, commit $(git rev-parse --short HEAD), results in $OUT" | tee -a "$OUT/summary.txt"
    exit $((failed > 0))
}

if [ ! -x "$BIN/llama-bench" ]; then
    FORK_ONLY_SETUP=1 scripts/fork-vulkan-card.sh || { step setup 20 false; finish; }
fi
# a container can have NVIDIA's driver without the file that names it to the Vulkan loader
if [ -f vulkan-sdk/nvidia_icd.json ]; then
    export VK_DRIVER_FILES=$PWD/vulkan-sdk/nvidia_icd.json
fi
export FORK_SDK=${FORK_SDK:-$PWD/vulkan-sdk}
{
    grep -m1 "model name" /proc/cpuinfo
    nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.graphics,clocks.max.memory,power.limit --format=csv
} > "$OUT/machine.txt" 2>&1
cat "$OUT/machine.txt"
step build 1200 cmake --build build-vulkan -j "$(nproc)" --target test-fork-decode test-backend-ops fork-model-check llama-bench || finish
END=$((SECONDS + 60 * ${FORK_MINUTES:-65}))

n_prompt=512 n_answer=128 repeat=5 rounds="1 2 3" lengths=16,40,100,200,300,400 times=20
if [ -n "${FORK_QUICK:-}" ]; then
    n_prompt=32 n_answer=2 repeat=1 rounds=1 lengths=16,40 times=2
fi
bench=("$BIN/llama-bench" -m "$model" --ple "$second" -ot per_layer_token_embd=CPU -ngl 99 -fa on)

# all changes of this branch (new, old), or none of them (first-*: the state of the pull request with the types), each with KHR matrices (new)
# and with the NV ones (old)
none=short,skip,subgroup,wide,zeros,idtiles,split,gate,signs,rows,stacks,slots,order,transform,glu,mix,product,inside,scale,sums,pairs,conv,values
declare -A ways=(
    [new]="GGML_VK_FORK_DIRECT=1"
    [old]="GGML_VK_FORK_DIRECT=1 GGML_VK_FORK_OFF=khr"
    [first-new]="GGML_VK_FORK_OFF=$none"
    [first-old]="GGML_VK_FORK_OFF=$none,khr"
)
for name in "${!ways[@]}"; do echo "$name ${ways[$name]}"; done | sort | tee "$OUT/steps.txt"

# ---------------------------------------------------------------------------------------------------------------------------
# 1. whose is the broken heap?

# tree <name> <address> <commit>: builds llama-bench of that commit
tree() {
    local dir=trees/$1
    [ ! -x "$dir/build/bin/llama-bench" ] || return 0
    git init -q "$dir" && git -C "$dir" fetch -q --depth 1 "$2" "$3" && git -C "$dir" checkout -q FETCH_HEAD &&
    cmake -S "$dir" -B "$dir/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-g1 -DGGML_VULKAN=ON \
        -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_OPENSSL=OFF \
        -DVulkan_INCLUDE_DIR="$FORK_SDK/include" -DVulkan_LIBRARY="$(ldconfig -p | awk '/libvulkan.so.1 .*x86-64/ { print $NF; exit }')" \
        -DVulkan_GLSLC_EXECUTABLE="$FORK_SDK/bin/glslc" -DSPIRV-Headers_DIR="$FORK_SDK/share/cmake/SPIRV-Headers" &&
    cmake --build "$dir/build" -j "$(nproc)" --target llama-bench
}
export -f tree
fork=$(git remote get-url origin)
step tree.master 900 bash -c 'tree "$@"' _ master https://github.com/ggml-org/llama.cpp 5595b906da7fe0e9b60bdfa70ad657db6ca9e230
step tree.qwen4 900 bash -c 'tree "$@"' _ qwen4 "$fork" 05390988ca02784af6a4b252f19313c97701fc9d
# qwen4 with the pull requests 66, 68 and 69
step tree.prs 900 bash -c 'tree "$@"' _ prs "$fork" e9da44e45a02bf16548090a770c5e091e59c2a5d

stock=${FORK_STOCK:-$PWD/trees/Qwen3-4B-Q4_K_M.gguf}
download() {
    curl -fsSL --retry 3 -o "$1" https://huggingface.co/ggml-org/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf &&
    echo "ab27b9bfa375a178d6cba48f3ad892b94b7739659dcc7aae8058ce0ffed6b328  $1" | sha256sum -c -
}
export -f download
[ -f "$stock" ] || step stock 900 bash -c 'download "$1"' _ "$stock"

# a library that prints the stack of the thread that a signal stops
cat > trees/stack.c <<'C'
#include <execinfo.h>
#include <signal.h>
#include <string.h>
#include <unistd.h>
static void stopped(int sig) {
    void * at[64];
    const int n = backtrace(at, 64);
    const char head[] = "\nSTACK\n";
    (void) !write(2, head, sizeof(head) - 1);
    backtrace_symbols_fd(at, n, 2);
    signal(sig, SIG_DFL);
    raise(sig);
}
__attribute__((constructor)) static void start(void) {
    void * at[2];
    // the first call loads a library: not with a broken heap
    backtrace(at, 2);
    struct sigaction action;
    memset(&action, 0, sizeof(action));
    action.sa_handler = stopped;
    action.sa_flags = SA_NODEFER;
    sigaction(SIGABRT, &action, 0);
    sigaction(SIGSEGV, &action, 0);
    sigaction(SIGBUS, &action, 0);
}
C
step stack 60 g++ -x c -std=gnu11 -O1 -fPIC -shared -o trees/stack.so trees/stack.c

# once <what>: one run. In every other round the C library checks its memory at each call
model_run=("${bench[@]:1}" -r 1)
stock_run=(-m "$stock" -ngl 99 -fa on -r 1)
tokens=(-p $n_prompt -n $n_answer)
once() {
    local preload=$PWD/trees/stack.so check="" code
    if [ $((round % 2)) -eq 0 ]; then
        preload=libc_malloc_debug.so.0:$preload
        check=MALLOC_CHECK_=3
    fi
    local run=(timeout -s ABRT -k 10 90 env LD_PRELOAD="$preload" $check)
    {
        case $1 in
            master.stock)    "${run[@]}" trees/master/build/bin/llama-bench "${stock_run[@]}" "${tokens[@]}" ;;
            qwen4.stock)     "${run[@]}" trees/qwen4/build/bin/llama-bench "${stock_run[@]}" "${tokens[@]}" ;;
            # the products of this fork's types on the CPU, everything else on the card
            qwen4.model)     "${run[@]}" trees/qwen4/build/bin/llama-bench "${model_run[@]}" -p 64 -n 4 ;;
            prs.model)       "${run[@]}" trees/prs/build/bin/llama-bench "${model_run[@]}" "${tokens[@]}" ;;
            prs.no-vectors)  "${run[@]}" GGML_VK_DISABLE_COOPMAT2_DECODE_VECTOR=1 trees/prs/build/bin/llama-bench "${model_run[@]}" "${tokens[@]}" ;;
            # as in the run that crashed
            branch.old)      "${run[@]}" ${ways[old]} "$BIN/llama-bench" "${model_run[@]}" "${tokens[@]}" ;;
            branch.new)      "${run[@]}" ${ways[new]} "$BIN/llama-bench" "${model_run[@]}" "${tokens[@]}" ;;
        esac
    } > "$OUT/last.txt" 2>&1
    code=$?
    echo "$1 $code $round $((SECONDS - start_all))" >> "$OUT/ends.txt"
    [ $code -eq 0 ] || cp "$OUT/last.txt" "$OUT/end.$1.$round.txt"
}
: > "$OUT/ends.txt"
# no memory images of the size of a model
ulimit -c 0
kinds=(master.stock qwen4.stock qwen4.model prs.model prs.no-vectors branch.old branch.new)
for ((round = 1; round <= times; round++)); do
    # leaves time for the second question
    [ $((END - SECONDS)) -ge 900 ] || break
    for kind in "${kinds[@]}"; do once "$kind"; done
done 2> /dev/null
rm -f "$OUT/last.txt"
for kind in "${kinds[@]}"; do
    awk -v kind="$kind" '$1 == kind { n++; if ($2 == 0) good++; else if ($2 == 124 || $2 == 137) hung++; else if ($2 == 1) wrong++; else crashed++ }
        END { printf "ends %-16s %3d good, %3d crashed, %3d hung, %3d with an error message, of %d\n", kind, good, crashed, hung, wrong, n }' "$OUT/ends.txt"
done | tee -a "$OUT/summary.txt"
# the stacks, with the names of the functions in our libraries
for f in "$OUT"/end.*.txt; do
    [ -f "$f" ] || continue
    echo "== $(basename "$f" .txt): $(grep -aE 'free|corrupt|malloc|munmap|terminate|what' "$f" | head -1 | cut -c1-120)"
    sed -n '/^STACK/,$p' "$f" | sed 1d | grep -E '\[0x' | head -24 | while read -r line; do
        lib=${line%%(*}
        at=$(sed -nE 's/.*\(\+(0x[0-9a-f]+)\).*/\1/p' <<< "$line")
        if [ -n "$at" ] && [[ $lib == */bin/* ]]; then
            echo "    $(basename "$lib") $(addr2line -Cfpe "$lib" "$at" 2> /dev/null | cut -c1-160)"
        else
            echo "    $(c++filt <<< "$(basename "$lib") $(sed -nE 's/.*\(([^)]*)\).*/\1/p' <<< "$line")" | cut -c1-160)"
        fi
    done
done > "$OUT/stacks.txt"
head -60 "$OUT/stacks.txt"

# ---------------------------------------------------------------------------------------------------------------------------
# 2. new or old?
step warm 120 env ${ways[new]} "${bench[@]}" -p $n_prompt -n $n_answer -r $repeat
grep -aE "^ggml_vulkan: 0 = " "$OUT/warm.txt" | tee -a "$OUT/summary.txt"
for round in $rounds; do
    for name in new old first-new first-old; do
        step "bench.both.$name.$round" 120 env ${ways[$name]} "${bench[@]}" -p $n_prompt -n $n_answer -r $repeat
    done
done
for round in 1 2; do
    for name in new old first-new first-old; do
        step "columns.$name.$round" 120 env ${ways[$name]} "${bench[@]}" -p $lengths -n 0 -r 3
    done
done
# with the backend's timers
for name in new old first-new first-old; do
    step "way.prompt.$name" 120 env ${ways[$name]} GGML_VK_PERF_LOGGER=1 FORK_PROMPT=$n_prompt FORK_ANSWER=0 FORK_ROUNDS=3 \
        bash -c 'echo "way: $1"; shift; exec "$@"' _ "${ways[$name]}" "$BIN/fork-model-check" speed "$model" "$second"
done
python3 -I scripts/fork-vulkan-read.py "$OUT" table > "$OUT/table.txt" 2>&1
cat "$OUT/table.txt"

# right? these products have not run on a device with decode vectors yet
step decode 120 env ${ways[new]} "$BIN/test-fork-decode"
if [ -z "${FORK_QUICK:-}" ]; then
    for op in MUL_MAT MUL_MAT_ID; do
        step "ops.$op" 300 env ${ways[new]} "$BIN/test-backend-ops" test -b Vulkan0 -o $op -p "type_a=(u27_1|u81_1|t3_2|p5_1)," &
    done
    wait
fi

finish
