#!/usr/bin/env bash
# fork: builds the Vulkan backend on a machine with a GPU, runs the tests of this fork's weight types there and measures
# them. For Ubuntu 24.04, as root in a container (it installs packages). It needs no model: it writes its own.
#
#   git clone --depth 1 -b <this branch> https://github.com/TernaryNet/llama.cpp && llama.cpp/scripts/fork-vulkan-card.sh
#
# With FORK_MODEL=<first file of T-Qwen4, 00001-of-00002> it also compares that model on the GPU with the CPU and measures it;
# the second file is expected beside the first one.
#
# Everything it writes is in vulkan-sdk/, build-vulkan/ and results-vulkan/ of the clone. The results are text;
# results-vulkan/summary.txt has a line for each step. The last line of the output starts with "vulkan: done".
#
# FORK_SHORT=<reference> is for a clone that has run the whole script before and then moved to a newer commit: it builds what
# changed, runs what a change of the backend's choice of shaders can alter and compares the model with that reference of the
# CPU. Its results go to results-short/.
#
# To try the script itself: FORK_SDK=<unpacked SDK, x86_64> installs and downloads nothing, FORK_QUICK=1 measures little.
set -uo pipefail
cd "$(dirname "$0")/.."

SDK_VERSION=1.4.370.0
SDK_SHA256=bb620dd5874ca198e07aebaff9a5824af6dc15074927dc93c43dc525bf42fdc4
JOBS=${FORK_JOBS:-$(nproc)}
QUICK=${FORK_QUICK:-}
SHORT=${FORK_SHORT:+$(realpath "$FORK_SHORT")}
OUT=$PWD/results-$([ -n "$SHORT" ] && echo short || echo vulkan)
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
        "$(grep -E '^[0-9]+ checks|tests passed|^OK: |^NOT AS EXPECTED' "$OUT/$name.txt" | tail -1 | sed 's/\x1b\[[0-9;]*m//g')" | tee -a "$OUT/summary.txt"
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

# a container can have NVIDIA's driver without the file that names it to the Vulkan loader
if ! vulkaninfo --summary 2> /dev/null | grep -q "PHYSICAL_DEVICE_TYPE_[A-Z]*_GPU" && ldconfig -p | grep -q libGLX_nvidia.so.0; then
    mkdir -p vulkan-sdk
    echo '{ "file_format_version": "1.0.1", "ICD": { "library_path": "libGLX_nvidia.so.0", "api_version": "1.4.0" } }' > vulkan-sdk/nvidia_icd.json
    export VK_DRIVER_FILES=$PWD/vulkan-sdk/nvidia_icd.json
    echo "named NVIDIA's driver to the loader"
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
    test-fork-decode test-fork-repack-gpu test-fork-repack-model test-backend-ops fork-gpu-speed fork-model-check llama-bench || finish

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

if [ -n "$SHORT" ]; then
    second=${FORK_MODEL/00001-of-00002/00002-of-00002}
    types='type_a=(u27_1|u27_2|u81_1|t3_2|p5_1),'
    # several short rows in a subgroup, beside the ways without them and with other sizes of a workgroup
    declare -A ROWS=(
        [none]="GGML_VK_SHORT_ROWS=0"
        [short]=""
        [short-large4096]="GGML_VK_FORK_LARGE_K=4096"
        [short-nolarge]="GGML_VK_FORK_LARGE_K=1000000"
        [idle]="GGML_VK_SHORT_ROWS=2"
        [idle-nolarge]="GGML_VK_SHORT_ROWS=2 GGML_VK_FORK_LARGE_K=1000000"
    )
    # the tiles of the products with many columns
    declare -A TILES=(
        [large]=""
        [experts-medium]="GGML_VK_ID_TILE=1"
        [experts-small]="GGML_VK_ID_TILE=0"
        [few-medium]="GGML_VK_TILES_M=20"
        [few-small]="GGML_VK_TILES_S=20"
    )
    prompt=(-p 512 -n 0 -r 5)
    answer=(-p 0 -n 128 -r 5)
    timers=(-p 512 -n 4 -r 1 --no-warmup)
    if [ -n "$QUICK" ]; then
        prompt=(-p 64 -n 0 -r 1)
        answer=(-p 0 -n 2 -r 1)
        timers=(-p 64 -n 1 -r 1 --no-warmup)
        export FORK_ANSWER=8 FORK_GPU_SPEED_QUICK=1
    fi
    step decode.default 300 "$BIN/test-fork-decode"
    for round in 1 2; do
        for way in none short short-large4096 short-nolarge idle idle-nolarge; do
            step "rows.$way.$round" 120 env ${ROWS[$way]} GGML_VK_PERF_LOGGER=1 "$BIN/fork-gpu-speed" rows
        done
    done
    run=("$BIN/llama-bench" -m "$FORK_MODEL" --ple "$second" -ot per_layer_token_embd=CPU -ngl 99 -fa on)
    for way in none short short-large4096 short-nolarge idle-nolarge; do
        step "t-qwen4.ops_time.$way" 300 env ${ROWS[$way]} GGML_VK_PERF_LOGGER=1 "${run[@]}" "${timers[@]}" --repack 0
    done
    step t-qwen4.ops_time.none.repack1 300 env ${ROWS[none]} GGML_VK_PERF_LOGGER=1 "${run[@]}" "${timers[@]}" --repack 1
    step t-qwen4.ops_time.short.repack1 300 env GGML_VK_PERF_LOGGER=1 "${run[@]}" "${timers[@]}" --repack 1
    for way in experts-medium experts-small few-medium few-small; do
        step "t-qwen4.ops_time.$way" 300 env ${TILES[$way]} GGML_VK_PERF_LOGGER=1 "${run[@]}" "${timers[@]}" --repack 0
    done
    for round in 1 2; do
        for way in none short short-large4096 short-nolarge; do
            step "t-qwen4.bench.$way.$round" 300 env ${ROWS[$way]} "${run[@]}" "${answer[@]}" --repack 0
        done
        for way in large experts-medium experts-small few-medium few-small; do
            step "t-qwen4.bench.$way.$round" 300 env ${TILES[$way]} "${run[@]}" "${prompt[@]}" --repack 0
        done
    done
    step t-qwen4.bench.none.repack1 300 env ${ROWS[none]} "${run[@]}" "${answer[@]}" --repack 1
    step t-qwen4.bench.short.repack1 300 "${run[@]}" "${answer[@]}" --repack 1
    step t-qwen4.compare.repack0 600 env FORK_REPACK=0 "$BIN/fork-model-check" compare "$SHORT" "$FORK_MODEL" "$second"
    step t-qwen4.compare.small 600 env GGML_VK_ID_TILE=0 GGML_VK_TILES_S=20 FORK_REPACK=0 "$BIN/fork-model-check" compare "$SHORT" "$FORK_MODEL" "$second"
    # one column goes the new way
    step ops.MUL_MAT.one 300 "$BIN/test-backend-ops" test -b Vulkan0 -o MUL_MAT -p "$types.*[,(]n=1,"
    step ops.MUL_MAT_ID.one 300 "$BIN/test-backend-ops" test -b Vulkan0 -o MUL_MAT_ID -p "$types.*[,(]n=1,"
    step ops.MUL_MAT.one.float 300 env GGML_VK_DISABLE_MMVQ=1 "$BIN/test-backend-ops" test -b Vulkan0 -o MUL_MAT -p "$types.*[,(]n=1,"
    step ops.MUL_MAT_ID.one.float 300 env GGML_VK_DISABLE_MMVQ=1 "$BIN/test-backend-ops" test -b Vulkan0 -o MUL_MAT_ID -p "$types.*[,(]n=1,"
    cat "$OUT"/*.bench.*.txt | grep -a "|"
    finish
fi

# right?
for mode in default float-vectors integer-vectors no-coopmat2 no-coopmat no-integer-dot no-fp16; do
    step "decode.$mode" 300 env ${MODES[$mode]} "$BIN/test-fork-decode"
done

# a whole model of T-Qwen4's kind, model <name> <file> <second file> <llama-bench options ...>: the most likely tokens of the CPU
# and of the GPU, then the speed of a prompt and of an answer. repack: 1 with U27_1 and U81_1 repacked at load, 0 without
model() {
    local name=$1 file=$2 second=$3 mode repack
    shift 3
    step "$name.cpu" 900 "$BIN/fork-model-check" save "$OUT/$name.reference" "$file" "$second" || return
    step "$name.compare.repack1" 600 "$BIN/fork-model-check" compare "$OUT/$name.reference" "$file" "$second"
    for mode in default float-vectors integer-vectors no-coopmat2 no-coopmat; do
        step "$name.compare.$mode" 600 env FORK_REPACK=0 ${MODES[$mode]} "$BIN/fork-model-check" compare "$OUT/$name.reference" "$file" "$second"
        [ -z "$QUICK" ] || break
    done
    local run=("$BIN/llama-bench" -m "$file" --ple "$second" -ot per_layer_token_embd=CPU -ngl 99 -fa on)
    # the two take turns three times
    step "$name.bench.default" 900 "${run[@]}" "$@" --repack 0,1,0,1,0,1
    if [ -z "$QUICK" ]; then
        for mode in float-vectors integer-vectors no-coopmat2 no-coopmat; do
            step "$name.bench.$mode" 900 env ${MODES[$mode]} "${run[@]}" "$@" --repack 0,1
        done
        # after 4096 tokens
        step "$name.bench.depth" 900 "${run[@]}" -p 512 -n 64 -d 4096 -r 3 --repack 0
    fi
    for repack in 0 1; do
        step "$name.ops_time.repack$repack" 300 env GGML_VK_PERF_LOGGER=1 "${run[@]}" -p 512 -n 4 -r 1 --no-warmup --repack $repack
    done
}
bench=(-p 512 -n 128 -r 5)
if [ -n "$QUICK" ]; then
    bench=(-p 16 -n 2 -r 1)
    export FORK_ANSWER=8
fi
step small.write 300 "$BIN/fork-model-check" write "$MODELS/small-00001-of-00002.gguf" "$MODELS/small-00002-of-00002.gguf"
QUICK=1 model small "$MODELS/small-00001-of-00002.gguf" "$MODELS/small-00002-of-00002.gguf" -p 64 -n 8 -r 1
if [ -n "${FORK_MODEL:-}" ]; then
    model t-qwen4 "$FORK_MODEL" "${FORK_MODEL/00001-of-00002/00002-of-00002}" "${bench[@]}"
fi

for mode in default float-vectors integer-vectors no-coopmat2 no-coopmat no-integer-dot no-fp16; do
    step "repack-gpu.$mode" 300 env ${MODES[$mode]} "$BIN/test-fork-repack-gpu"
    # chosen by its number, one card is two devices to this test
    step "repack-model.$mode" 300 env GGML_VK_VISIBLE_DEVICES=0 ${MODES[$mode]} "$BIN/test-fork-repack-model"
done
for op in GET_ROWS CONCAT_GATHER0 ADD_ID; do
    step "ops.$op" 300 "$BIN/test-backend-ops" test -b Vulkan0 -o $op
done
if [ -z "$QUICK" ]; then
    step ops.MUL_MAT 900 "$BIN/test-backend-ops" test -b Vulkan0 -o MUL_MAT
    step ops.MUL_MAT_ID 900 "$BIN/test-backend-ops" test -b Vulkan0 -o MUL_MAT_ID
else
    step ops.MUL_MAT 900 "$BIN/test-backend-ops" test -b Vulkan0 -o MUL_MAT -p 'type_a=(u27_1|t3_2).*m=16,'
    step ops.MUL_MAT_ID 900 "$BIN/test-backend-ops" test -b Vulkan0 -o MUL_MAT_ID -p 'type_a=(p5_1|t3_2).*n=1,.*pattern=(0|5)'
fi

# fast?
[ -z "$QUICK" ] || export FORK_GPU_SPEED_QUICK=1
for mode in default float-vectors integer-vectors no-coopmat2 no-coopmat; do
    step "speed.$mode" 600 env ${MODES[$mode]} "$BIN/fork-gpu-speed"
done
for type in u27_1 q4_0 q8_0; do
    model=$MODELS/$type.gguf
    step "model.$type" 300 "$BIN/fork-gpu-speed" write $type "$model"
    if [ $type = u27_1 ]; then
        for mode in default float-vectors integer-vectors; do
            # the two take turns three times
            step "bench.$type.$mode" 900 env ${MODES[$mode]} "$BIN/llama-bench" -m "$model" -ngl 99 "${bench[@]}" --repack 0,1,0,1,0,1
        done
        for repack in 0 1; do
            step "ops_time.$type.repack$repack" 300 env GGML_VK_PERF_LOGGER=1 "$BIN/llama-bench" -m "$model" -ngl 99 -p 512 -n 8 -r 1 --no-warmup --repack $repack
        done
        step "load.$type" 300 "$BIN/fork-gpu-speed" load "$model"
    else
        step "bench.$type.default" 900 "$BIN/llama-bench" -m "$model" -ngl 99 "${bench[@]}"
    fi
    rm -f "$model"
done
cat "$OUT"/speed.default.txt "$OUT"/bench.*.txt "$OUT"/*.bench.*.txt
finish
