#!/usr/bin/env bash
# fork: builds the Vulkan backend on a machine with a GPU, tests this fork's weight types there and measures which shaders, tiles
# and rules are the fastest. For Ubuntu 24.04, as root in a container (it installs packages).
#
#   git clone --depth 1 -b <this branch> https://github.com/TernaryNet/llama.cpp
#   FORK_MODEL=<first file of T-Qwen4, 00001-of-00002> llama.cpp/scripts/fork-vulkan-card.sh
#
# The second file of the model is expected beside the first one. Without FORK_MODEL a small model of random weights takes its place.
#
# Everything it writes is in vulkan-sdk/, build-vulkan/ and results-vulkan/ of the clone. The results are text;
# results-vulkan/summary.txt has a line for each step. The last line of the output starts with "vulkan: done".
#
# To try the script itself: FORK_SDK=<unpacked SDK, x86_64> installs and downloads nothing, FORK_QUICK=1 measures little,
# FORK_AS_DECODE_VECTOR=1 takes the ways of a card with NVIDIA's decode vectors.
set -uo pipefail
cd "$(dirname "$0")/.."

SDK_VERSION=1.4.370.0
SDK_SHA256=bb620dd5874ca198e07aebaff9a5824af6dc15074927dc93c43dc525bf42fdc4
JOBS=${FORK_JOBS:-$(nproc)}
QUICK=${FORK_QUICK:-}
OUT=$PWD/results-vulkan
BIN=$PWD/build-vulkan/bin
mkdir -p "$OUT"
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
        "$(grep -aE '^[0-9]+ checks|tests passed|^OK: |^NOT AS EXPECTED|^speed, ' "$OUT/$name.txt" | tail -2 | sed 's/\x1b\[[0-9;]*m//g; s/^speed, //; s/,[^,]* rounds$//' | paste -sd ';')" | tee -a "$OUT/summary.txt"
    return $code
}
finish() {
    echo "vulkan: done, $failed of $steps steps failed, $((SECONDS/60)) min, commit $(git rev-parse --short HEAD), results in $OUT" | tee -a "$OUT/summary.txt"
    exit $((failed > 0))
}

packages() {
    export DEBIAN_FRONTEND=noninteractive
    # the X11 and GL libraries are for NVIDIA's Vulkan driver, which links to them; Mesa's has AMD's and Intel's cards
    apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates cmake curl g++ git libegl1 libgl1 libvulkan1 libx11-6 libxext6 mesa-vulkan-drivers ninja-build python3 vulkan-tools xz-utils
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
    test-fork-decode test-backend-ops fork-gpu-speed fork-model-check llama-bench || finish
# the scripts beside this one want only the programs
[ -z "${FORK_ONLY_SETUP:-}" ] || finish

model=${FORK_MODEL:-$PWD/build-vulkan/small-00001-of-00002.gguf}
second=${model/00001-of-00002/00002-of-00002}
if [ ! -f "$model" ]; then
    step small.write 300 "$BIN/fork-model-check" write "$model" "$second" || finish
fi
rounds=3 answers=16
if [ -n "$QUICK" ]; then
    rounds=1 answers=2
    export FORK_GPU_SPEED_QUICK=1
fi

# ---------------------------------------------------------------------------------------------------------------------------
# which way is the fastest? The whole model reads a text, with the backend's timers on: for each operation the time, the shader,
# its tile and its split. The first line of each output names the way.

# way <stage> <name> <tokens of the prompt> <tokens of the answer> <variables ...>
way() {
    local stage=$1 name=$2 n_prompt=$3 n_answer=$4
    shift 4
    step "way.$stage.$name" 300 env "$@" GGML_VK_PERF_LOGGER=1 GGML_VK_PIPELINE_STATS=matmul_ FORK_PROMPT="$n_prompt" FORK_ANSWER="$n_answer" \
        FORK_ROUNDS=$rounds bash -c 'echo "way: $1"; shift; exec "$@"' _ "$*" "$BIN/fork-model-check" speed "$model" "$second"
}
# best <group> <stage> [<stage> ...]: the variables of the fastest way of these stages for a group of operations
best() { python3 -I scripts/fork-vulkan-read.py "$OUT" best "$@"; }

# The first test also prints what the card has. One with NVIDIA's decode vectors (RTX 40 and 50) reads this fork's types with them;
# the arithmetic, tiles and splits below belong to the products with KHR matrices, which it takes only without the vectors.
step ops.CONCAT_GATHER0 300 "$BIN/test-backend-ops" test -b Vulkan0 -o CONCAT_GATHER0
grep -aE "^ggml_vulkan: 0 = " "$OUT/ops.CONCAT_GATHER0.txt" | tee -a "$OUT/summary.txt"
khr=""
if grep -qa "matrix cores: NV_coopmat2v" "$OUT/ops.CONCAT_GATHER0.txt" || [ -n "${FORK_AS_DECODE_VECTOR:-}" ]; then
    khr="GGML_VK_DISABLE_COOPMAT2_DECODE_VECTOR=1"
fi

# how many columns an expert gets
step experts 300 "$BIN/fork-model-check" experts "$model" "$second"

# the shaders' arithmetic, with every product read from the packed weights
# (an RTX 4060 Ti takes 275 to 286 ms with all 15 of them, these are the fastest and the default)
forms=("0 0 0" "0 2 0" "1 3 0" "2 3 1")
[ -z "$QUICK" ] || forms=("0 0 0" "2 3 1")
for f in "${forms[@]}"; do
    read -r d h b <<< "$f"
    way forms "d$d.h$h.b$b" 512 0 $khr GGML_VK_FORK_UNPACK=0 GGML_VK_FORK_DECODE=$d GGML_VK_FORK_HALF=$h GGML_VK_FORK_LOAD_B=$b
done
form_id=$(best experts forms)
form=$(best dense forms)
echo "best arithmetic: experts $form_id, dense $form" | tee -a "$OUT/summary.txt"

# the tiles: three for the experts (few, some and many columns), and the largest one of the dense products
declare -A tiles=(
    [rows256]="256,256,32,32,32,32,256,256,64,32,64,32,256,256,128,32,64,64 256,256,128,32,64,64"
    [deep]="128,128,32,64,32,32,128,128,64,64,64,32,128,128,128,64,64,64 128,128,128,64,64,64"
    [deep256]="256,128,32,64,32,16,256,128,64,64,32,32,256,128,128,64,64,32 256,128,128,64,64,32"
    [narrow]="128,128,16,32,32,16,128,128,32,32,32,32,128,128,64,32,64,32 256,128,128,32,64,32"
    [only16]="128,128,16,32,32,16,128,128,16,32,32,16,128,128,16,32,32,16 128,128,256,32,64,128"
    [only32]="128,128,32,32,32,32,128,128,32,32,32,32,128,128,32,32,32,32 256,128,256,32,64,64"
    [only64]="128,128,64,32,64,32,128,128,64,32,64,32,128,128,64,32,64,32 256,128,256,32,32,128"
    [only128]="128,128,128,32,64,64,128,128,128,32,64,64,128,128,128,32,64,64 0,0,0,0,0,0"
)
# the best of these on an RTX 4060 Ti: every expert with 128x64, dense products with 128x256. And others near to them
id64=128,128,64,32,64,32
wide=128,128,256,32,64,128
tiles[wide]="$id64,$id64,$id64 $wide"
tiles[wide.rows]="$id64,$id64,$id64 128,128,256,32,128,64"
tiles[wide.256]="$id64,$id64,$id64 128,256,256,32,128,128"
tiles[wide.256x256]="$id64,$id64,$id64 256,256,256,32,64,128"
tiles[wide.half]="64,128,64,32,64,64,64,128,64,32,64,64,64,128,64,32,64,64 64,128,256,32,128,128"
tiles[wide.64]="64,128,64,32,128,32,64,128,64,32,128,32,64,128,64,32,128,32 64,64,256,32,64,128"
tiles[wide.8]="256,128,64,32,32,32,256,128,64,32,32,32,256,128,64,32,32,32 $wide"
tiles[wide.few]="128,128,32,32,32,32,$id64,$id64 $wide"
names=(deep256 only16 only32 only64 only128 wide wide.rows wide.256 wide.256x256 wide.half wide.64 wide.8 wide.few)
[ -z "$QUICK" ] || names=(wide)
way tiles default 512 0 $form_id
for t in "${names[@]}"; do
    read -r id dense <<< "${tiles[$t]}"
    way tiles "$t" 512 0 $form_id GGML_VK_FORK_ID_TILES=$id GGML_VK_FORK_TILES=0,0,0,0,0,0,0,0,0,0,0,0,$dense
done
tile_id=$(best experts tiles)
echo "best tiles of the experts: $tile_id" | tee -a "$OUT/summary.txt"

# from how many columns on it pays to unpack a dense product to Q8_0 first, also against the packed weights with the wide tile
wide_dense=GGML_VK_FORK_TILES=0,0,0,0,0,0,0,0,0,0,0,0,$wide
[ -z "$khr" ] || form=GGML_VK_FORK_UNPACK=0
for n in 32 64 128 256 512; do
    [ -z "$QUICK" ] || [ $n = 64 ] || continue
    way unpack "never.$n" $n 0 $form
    way unpack "always.$n" $n 0 ${form/FORK_UNPACK=0/FORK_UNPACK=1}
    way unpack "wide.$n" $n 0 $form $wide_dense
done

# the number of parts along K
for s in off 2,8,512; do
    [ -z "$QUICK" ] || [ $s = off ] || continue
    [ $s = off ] && v=GGML_VK_FORK_OFF=split || v=GGML_VK_FORK_SPLIT=$s
    way split "packed.$s" 512 0 $form_id $v
    way split "unpacked.$s" 512 0 $khr GGML_VK_FORK_UNPACK=128 $v
done

# one column
way answer default 32 $answers A=1
small=gate,signs,rows
rules=short,skip,subgroup,zeros,idtiles,split,$small
for v in DIRECT=1 ROWS=2 ROWS=4 DECODE=1 DECODE=2 OFF={short,skip,subgroup,gate,signs,rows}; do
    [ -z "$QUICK" ] || [ $v = DIRECT=1 ] || continue
    way answer $v 32 $answers GGML_VK_FORK_$v
done
if [ -z "$QUICK" ]; then
    way answer before 32 $answers GGML_VK_FORK_OFF=$rules
    way answer float 32 $answers GGML_VK_DISABLE_MMVQ=1
fi
for v in "" GGML_VK_{FORK_ROWS=2,FORK_ROWS=4,FORK_DECODE=1,FORK_DECODE=2,FORK_OFF=subgroup,DISABLE_MMVQ=1}; do
    [ -z "$QUICK" ] || [ -z "$v" ] || continue
    step "rows.${v:-default}" 120 env ${v:-A=1} GGML_VK_PERF_LOGGER=1 "$BIN/fork-gpu-speed" rows
done

# the operand of the next product written by the Hadamard transform
way rules direct 512 0 GGML_VK_FORK_DIRECT=1
# the rules of a prompt left out one by one, all others on
for v in zeros idtiles split gate signs rows; do
    [ -z "$QUICK" ] || [ $v = zeros ] || continue
    u=$khr
    case $v in zeros|gate|signs|rows) u="" ;; esac
    way rules "without.$v" 512 0 $u GGML_VK_FORK_OFF=$v
done

# the ways that the products of a prompt can take on one card, before these changes and with them
before="GGML_VK_FORK_OFF=$rules GGML_VK_FORK_UNPACK=0"
fast_tiles="${tile_id/FORK_UNPACK=0/FORK_UNPACK=128}"
way paths default 512 0 A=1
way paths default.packed 512 0 GGML_VK_FORK_UNPACK=0
way paths default.before 512 0 $before
way paths fast-tiles 512 0 $fast_tiles
if [ -n "$khr" ]; then
    way paths khr 512 0 $khr
    way paths khr.packed 512 0 $khr GGML_VK_FORK_UNPACK=0
    way paths khr.before 512 0 $khr $before
fi
if [ -z "$QUICK" ]; then
    way paths no-coopmat2 512 0 GGML_VK_DISABLE_COOPMAT2=1 GGML_VK_FORK_UNPACK=128
    way paths no-coopmat2.packed 512 0 GGML_VK_DISABLE_COOPMAT2=1 GGML_VK_FORK_UNPACK=0
fi

# ---------------------------------------------------------------------------------------------------------------------------
# the speed without timers, step by step: as in the pull request before these changes; with the rules for one column; also with
# dense products unpacked first; also with the zeros, tiles and parts of the experts; and with the merges of small operations, which is
# the default. Then the default without the parts along K, with the operand of a product written by the transform before it (direct),
# with the wide tiles and packed weights (wide), both together (next), and the fastest ways of a prompt and of an answer
fastest_prompt=$(best all paths)
fastest_answer=$(best vectors answer)
echo "fastest way: prompt $fastest_prompt, answer $fastest_answer" | tee -a "$OUT/summary.txt"
declare -A ways=(
    [before]="$before"
    [step1.rows]="GGML_VK_FORK_OFF=zeros,idtiles,split,$small GGML_VK_FORK_UNPACK=0"
    [step2.unpack]="GGML_VK_FORK_OFF=zeros,idtiles,split,$small"
    [step3.tiles]="GGML_VK_FORK_OFF=$small"
    [default]=""
    [no-split]="GGML_VK_FORK_OFF=split"
    [direct]="GGML_VK_FORK_DIRECT=1"
    [wide]="GGML_VK_FORK_OFF=split GGML_VK_FORK_UNPACK=0 GGML_VK_FORK_ID_TILES=$id64,$id64,$id64 $wide_dense"
    [next]="GGML_VK_FORK_DIRECT=1 GGML_VK_FORK_OFF=split GGML_VK_FORK_UNPACK=0 GGML_VK_FORK_ID_TILES=$id64,$id64,$id64 $wide_dense"
    [khr]="$khr"
    [fast-prompt]="$fastest_prompt"
    [fast-answer]="$fastest_answer"
)
bench=("$BIN/llama-bench" -m "$model" --ple "$second" -ot per_layer_token_embd=CPU -ngl 99 -fa on --repack 0)
prompt=(-p 512 -n 0 -r 5) answer=(-p 0 -n 128 -r 5)
if [ -n "$QUICK" ]; then
    prompt=(-p 64 -n 0 -r 1) answer=(-p 0 -n 2 -r 1)
    export FORK_ANSWER=8
fi
for round in 1 2; do
    for w in before step1.rows step2.unpack step3.tiles default no-split direct wide next ${khr:+khr} fast-prompt fast-answer; do
        step "text.$w.$round" 300 env ${ways[$w]} "$BIN/fork-model-check" speed "$model" "$second"
        [ $w = fast-answer ] || step "bench.prompt.$w.$round" 300 env ${ways[$w]} "${bench[@]}" "${prompt[@]}"
        case $w in fast-prompt|khr|no-split|wide) continue ;; esac
        step "bench.answer.$w.$round" 300 env ${ways[$w]} "${bench[@]}" "${answer[@]}"
    done
done
if [ -z "$QUICK" ]; then
    step bench.depth 600 "${bench[@]}" -p 512 -n 64 -d 4096 -r 3
    step bench.longer 600 "${bench[@]}" -p 2048 -n 0 -r 3
fi

# ---------------------------------------------------------------------------------------------------------------------------
# right?
step cpu 900 "$BIN/fork-model-check" save "$OUT/cpu.reference" "$model" "$second"
for w in default next fast-prompt fast-answer; do
    step "compare.$w" 600 env ${ways[$w]} "$BIN/fork-model-check" compare "$OUT/cpu.reference" "$model" "$second"
    [ -z "$QUICK" ] || break
done
# the ways that the backend can take on one card
declare -A modes=(
    [default]=""
    [next]="${ways[next]}"
    [fast-prompt]="$fastest_prompt"
    [fast-answer]="$fastest_answer"
    [float-vectors]="GGML_VK_DISABLE_MMVQ=1"
    [integer-vectors]="GGML_VK_FORCE_MMVQ=1"
    [no-decode-vector]="GGML_VK_DISABLE_COOPMAT2_DECODE_VECTOR=1"
    [no-decode-vector.packed]="GGML_VK_DISABLE_COOPMAT2_DECODE_VECTOR=1 GGML_VK_FORK_UNPACK=0"
    [no-coopmat2]="GGML_VK_DISABLE_COOPMAT2=1"
    [no-coopmat]="GGML_VK_DISABLE_COOPMAT2=1 GGML_VK_DISABLE_COOPMAT=1"
    [no-integer-dot]="GGML_VK_DISABLE_COOPMAT2=1 GGML_VK_DISABLE_COOPMAT=1 GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1"
    [no-fp16]="GGML_VK_DISABLE_F16=1"
)
for m in default next fast-prompt fast-answer float-vectors integer-vectors no-decode-vector no-coopmat2 no-coopmat no-integer-dot no-fp16; do
    step "decode.$m" 300 env ${modes[$m]} "$BIN/test-fork-decode"
done
for m in default next fast-prompt fast-answer ${khr:+no-decode-vector.packed}; do
    case $m in default) columns="1|16|17|33|64|128|129|200|257" ;; fast-answer) columns=1 ;; *) columns="16|17|33|64|128|129|200|257" ;; esac
    [ -z "$QUICK" ] || [ $m = fast-answer ] || columns=17
    for op in MUL_MAT MUL_MAT_ID; do
        step "ops.$op.$m" 900 env ${modes[$m]} "$BIN/test-backend-ops" test -b Vulkan0 -o $op \
            -p "type_a=(u27_1|u81_1|t3_2|p5_1),.*[,(]n=($columns),"
    done
done
# the merges of small operations. Of the last group most cases have a type that the backend does not support
for op in HADAMARD_INPUT MUL_MAT_HADAMARD QWEN4_GDN_OUT DSV4_HC_POST,QWEN4_SHEXP_TAIL_HC_POST,QWEN4_HC_POST_NORM \
        QWEN4_TIER_GLU,QWEN4_TIER_DOWN_SLOTS,QWEN4_TIER_OVERLAP,TIER_DOWN_SLOTS,TIER_OVERLAP; do
    step "ops.${op%%,*}" 300 "$BIN/test-backend-ops" test -b Vulkan0 -o $op
done
step ops.HADAMARD_INPUT.direct 300 env GGML_VK_FORK_DIRECT=1 "$BIN/test-backend-ops" test -b Vulkan0 -o HADAMARD_INPUT
python3 -I scripts/fork-vulkan-read.py "$OUT" table > "$OUT/table.txt" 2>&1
cat "$OUT/table.txt"
cat "$OUT"/bench.*.txt | grep -a "|"
finish
