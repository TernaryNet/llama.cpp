#!/usr/bin/env bash
# fork: builds the Vulkan backend on a machine with a GPU, runs the tests of this fork's weight types there and measures
# them. For Ubuntu 24.04, as root in a container (it installs packages). It needs no model: it writes its own.
#
#   git clone --depth 1 -b <this branch> https://github.com/TernaryNet/llama.cpp && llama.cpp/scripts/fork-vulkan-card.sh
#
# Everything it writes is in vulkan-sdk/, build-vulkan/ and results-vulkan/ of the clone. The results are text;
# results-vulkan/summary.txt has a line for each step. The last line of the output starts with "vulkan: done".
#
# To try the script itself: FORK_SDK=<unpacked SDK, x86_64> installs and downloads nothing, FORK_QUICK=1 measures little.
set -uo pipefail
cd "$(dirname "$0")/.."

SDK_VERSION=1.4.370.0
SDK_SHA256=bb620dd5874ca198e07aebaff9a5824af6dc15074927dc93c43dc525bf42fdc4
JOBS=${FORK_JOBS:-$(nproc)}
QUICK=${FORK_QUICK:-}
OUT=$PWD/results-vulkan
BIN=$PWD/build-vulkan/bin
MODELS=$PWD/build-vulkan/models
mkdir -p "$OUT" "$MODELS"
: > "$OUT/summary.txt"
steps=0
failed=0

# step <name> <seconds> <command or function ...>: the output goes to <name>.txt
step() {
    local name=$1 limit=$2 start=$SECONDS code
    shift 2
    if [ "$(type -t "$1")" = function ]; then
        export -f "$1"
        set -- bash -c "$1"
    fi
    timeout "$limit" "$@" > "$OUT/$name.txt" 2>&1
    code=$?
    steps=$((steps + 1))
    [ $code -eq 0 ] || failed=$((failed + 1))
    printf '%-4s %-28s exit %3d %5d s  %s\n' "$([ $code -eq 0 ] && echo OK || echo FAIL)" "$name" $code $((SECONDS - start)) \
        "$(grep -E '^[0-9]+ checks|tests passed|^test-fork-decode|passed$' "$OUT/$name.txt" | tail -1 | sed 's/\x1b\[[0-9;]*m//g')" | tee -a "$OUT/summary.txt"
    return $code
}
finish() {
    rm -rf "$MODELS"
    echo "vulkan: done, $failed of $steps steps failed, $((SECONDS/60)) min, commit $(git rev-parse --short HEAD), results in $OUT" | tee -a "$OUT/summary.txt"
    exit $((failed > 0))
}

packages() {
    export DEBIAN_FRONTEND=noninteractive
    # the X11 and GL libraries are for NVIDIA's Vulkan driver, which links to them
    apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates cmake curl g++ git libegl1 libgl1 libvulkan1 libx11-6 libxext6 ninja-build vulkan-tools xz-utils
}
sdk() {
    # glslc of the distribution is too old for some of the shaders
    mkdir -p vulkan-sdk && cd vulkan-sdk &&
    curl -fsSL --retry 3 -o sdk.tar.xz "https://sdk.lunarg.com/sdk/download/$SDK_VERSION/linux/vulkan_sdk.tar.xz" &&
    echo "$SDK_SHA256  sdk.tar.xz" | sha256sum -c - &&
    tar -xJf sdk.tar.xz --strip-components=2 "$SDK_VERSION/x86_64/bin/glslc" "$SDK_VERSION/x86_64/include" "$SDK_VERSION/x86_64/share/cmake" &&
    rm sdk.tar.xz
}
if [ -z "${FORK_SDK:-}" ]; then
    step packages 900 packages || finish
    export SDK_VERSION SDK_SHA256
    step sdk 2400 sdk || finish
    FORK_SDK=$PWD/vulkan-sdk
fi

# names and versions, nothing that identifies the machine
machine() {
    grep -m1 PRETTY_NAME /etc/os-release
    grep -m1 "model name" /proc/cpuinfo
    echo "threads: $(nproc)"
    nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.graphics,clocks.max.memory,power.limit --format=csv
    vulkaninfo --summary 2> /dev/null | grep -E "Instance Version|deviceName|driverName|driverInfo|apiVersion|deviceType"
}
machine > "$OUT/machine.txt" 2>&1
cat "$OUT/machine.txt"
# without a card every test below would skip
device() {
    vulkaninfo --summary | grep -E "deviceType += PHYSICAL_DEVICE_TYPE_[A-Z]+_GPU"
}
if [ -z "$QUICK" ]; then
    step device 60 device || finish
fi

configure() {
    cmake -S . -B build-vulkan -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DLLAMA_BUILD_TESTS=ON \
        -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_OPENSSL=OFF \
        -DVulkan_INCLUDE_DIR="$FORK_SDK/include" -DVulkan_LIBRARY="$(ldconfig -p | awk '/libvulkan.so.1 .*x86-64/ { print $NF; exit }')" \
        -DVulkan_GLSLC_EXECUTABLE="$FORK_SDK/bin/glslc" -DSPIRV-Headers_DIR="$FORK_SDK/share/cmake/SPIRV-Headers"
}
export FORK_SDK
step configure 300 configure || finish
step build 3000 cmake --build build-vulkan -j "$JOBS" --target \
    test-fork-decode test-fork-repack-gpu test-fork-repack-model test-backend-ops fork-gpu-speed llama-bench || finish

# the ways that the backend can take on one card
declare -A MODES=(
    [default]=""
    [float-vectors]="GGML_VK_DISABLE_MMVQ=1"
    [integer-vectors]="GGML_VK_FORCE_MMVQ=1"
    [no-coopmat2]="GGML_VK_DISABLE_COOPMAT2=1"
    [no-coopmat]="GGML_VK_DISABLE_COOPMAT2=1 GGML_VK_DISABLE_COOPMAT=1"
    [no-integer-dot]="GGML_VK_DISABLE_COOPMAT2=1 GGML_VK_DISABLE_COOPMAT=1 GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1"
    [no-fp16]="GGML_VK_DISABLE_F16=1"
)

# right?
for mode in default float-vectors integer-vectors no-coopmat2 no-coopmat no-integer-dot no-fp16; do
    step "decode.$mode" 300 env ${MODES[$mode]} "$BIN/test-fork-decode"
    step "repack-gpu.$mode" 300 env ${MODES[$mode]} "$BIN/test-fork-repack-gpu"
    # chosen by its number, one card is two devices to this test
    step "repack-model.$mode" 300 env GGML_VK_VISIBLE_DEVICES=0 ${MODES[$mode]} "$BIN/test-fork-repack-model"
done
step ops.get_rows 300 "$BIN/test-backend-ops" test -b Vulkan0 -o GET_ROWS
if [ -z "$QUICK" ]; then
    step ops.mul_mat 900 "$BIN/test-backend-ops" test -b Vulkan0 -o MUL_MAT
    # ids below 0 (pattern 5) are the business of another change
    step ops.mul_mat_id 900 "$BIN/test-backend-ops" test -b Vulkan0 -o MUL_MAT_ID -p '^((?!pattern=5).)*$'
else
    step ops.mul_mat 900 "$BIN/test-backend-ops" test -b Vulkan0 -o MUL_MAT -p 'type_a=u27_1.*m=16,'
    step ops.mul_mat_id 900 "$BIN/test-backend-ops" test -b Vulkan0 -o MUL_MAT_ID -p 'type_a=u27_1.*n=1,.*pattern=0'
fi

# fast?
[ -z "$QUICK" ] || export FORK_GPU_SPEED_QUICK=1
for mode in default float-vectors integer-vectors no-coopmat2 no-coopmat; do
    step "speed.$mode" 600 env ${MODES[$mode]} "$BIN/fork-gpu-speed"
done
bench=(-ngl 99 -p 512 -n 128 -r 5)
[ -z "$QUICK" ] || bench=(-ngl 99 -p 16 -n 2 -r 1)
for type in u27_1 q4_0 q8_0; do
    model=$MODELS/$type.gguf
    step "model.$type" 300 "$BIN/fork-gpu-speed" write $type "$model"
    if [ $type = u27_1 ]; then
        for mode in default float-vectors integer-vectors; do
            # the two take turns three times
            step "bench.$type.$mode" 900 env ${MODES[$mode]} "$BIN/llama-bench" -m "$model" "${bench[@]}" --repack 0,1,0,1,0,1
        done
        for repack in 0 1; do
            step "ops_time.$type.repack$repack" 300 env GGML_VK_PERF_LOGGER=1 "$BIN/llama-bench" -m "$model" -ngl 99 -p 512 -n 8 -r 1 --no-warmup --repack $repack
        done
        step "load.$type" 300 "$BIN/fork-gpu-speed" load "$model"
    else
        step "bench.$type.default" 900 "$BIN/llama-bench" -m "$model" "${bench[@]}"
    fi
    rm -f "$model"
done
cat "$OUT"/speed.default.txt "$OUT"/bench.*.txt
finish
