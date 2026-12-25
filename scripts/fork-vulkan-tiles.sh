#!/usr/bin/env bash
# fork: the second, short run on a card that scripts/fork-vulkan-card.sh has measured: more tiles near to the fastest ones, then the speed
# of T-Qwen4 step by step with the fastest tiles, and the tests with them. It uses the SDK and the build of the first run and takes less
# than half an hour: what does not fit into FORK_MINUTES (default 27) is left out.
#
#   FORK_MODEL=<first file of T-Qwen4, 00001-of-00002> scripts/fork-vulkan-tiles.sh
#
# Everything it writes is in build-vulkan/ and results-tiles/. The last line of the output starts with "vulkan tiles: done".
set -uo pipefail
cd "$(dirname "$0")/.."

export FORK_SDK=${FORK_SDK:-$PWD/vulkan-sdk}
OUT=$PWD/results-tiles
BIN=$PWD/build-vulkan/bin
END=$((SECONDS + 60 * ${FORK_MINUTES:-27}))
mkdir -p "$OUT"
: > "$OUT/summary.txt"
steps=0
failed=0
left_out=0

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
    steps=$((steps + 1))
    [ $code -eq 0 ] || failed=$((failed + 1))
    printf '%-4s %-28s exit %3d %5d s  %s\n' "$([ $code -eq 0 ] && echo OK || echo FAIL)" "$name" $code $((SECONDS - start)) \
        "$(grep -aE '^[0-9]+ checks|tests passed|^OK: |^NOT AS EXPECTED|^speed, ' "$OUT/$name.txt" | tail -2 | sed 's/\x1b\[[0-9;]*m//g; s/^speed, //; s/,[^,]* rounds$//' | paste -sd ';')" | tee -a "$OUT/summary.txt"
    return $code
}
finish() {
    echo "vulkan tiles: done, $failed of $steps steps failed, $left_out left out, $((SECONDS/60)) min, commit $(git rev-parse --short HEAD), results in $OUT" | tee -a "$OUT/summary.txt"
    exit $((failed > 0))
}

# a container can have NVIDIA's driver without the file that names it to the Vulkan loader
if [ -f vulkan-sdk/nvidia_icd.json ]; then
    export VK_DRIVER_FILES=$PWD/vulkan-sdk/nvidia_icd.json
fi
{
    grep -m1 "model name" /proc/cpuinfo
    nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.graphics,clocks.max.memory,power.limit --format=csv
} > "$OUT/machine.txt" 2>&1
cat "$OUT/machine.txt"

step build 1200 cmake --build build-vulkan -j "$(nproc)" --target test-fork-decode test-backend-ops fork-model-check llama-bench || finish
model=$FORK_MODEL
second=${model/00001-of-00002/00002-of-00002}

# way <stage> <name> <tokens of the prompt> <tokens of the answer> <variables ...>: a text with the backend's timers on
way() {
    local stage=$1 name=$2 n_prompt=$3 n_answer=$4
    shift 4
    step "way.$stage.$name" 120 env "$@" GGML_VK_PERF_LOGGER=1 GGML_VK_PIPELINE_STATS=matmul_ FORK_PROMPT="$n_prompt" FORK_ANSWER="$n_answer" \
        FORK_ROUNDS=3 bash -c 'echo "way: $1"; shift; exec "$@"' _ "$*" "$BIN/fork-model-check" speed "$model" "$second"
}
# best <group> <stage> <variable>: the variable's value in the fastest way of this stage for a group of operations
best() { python3 -I scripts/fork-vulkan-read.py "$OUT" best "$1" "$2" | tr ' ' '\n' | sed -n "s/^$3=//p"; }

# Tiles: invocations, rows and columns of the tile, weights of a step (32, 64 or 128), rows and columns of a subgroup. A line measures one
# tile for all products of the experts and one for the dense products of more than 64 columns.
packed="GGML_VK_FORK_OFF=split GGML_VK_FORK_UNPACK=0"
keep=0,0,0,0,0,0
deep256=256,128,32,64,32,16,256,128,64,64,32,32,256,128,128,64,64,32
wide=128,128,256,32,64,128
tiles=(
    "deep256        $deep256             $wide"
    "x64            256,128,64,64,32,32  128,128,256,32,128,64"
    "x32            256,128,32,64,32,16  256,256,256,32,64,128"
    "x64.512        512,128,64,64,32,16  192,192,256,32,64,128"
    "x32.512        512,128,32,64,16,16  128,64,64,32,32,32"
    "x16.k128       256,128,16,128,16,16 128,128,64,32,64,32"
    "x32.k128       128,128,32,128,32,32 128,256,256,32,128,128"
    "x64.rows       256,128,64,64,64,16  64,64,256,32,64,128"
    "x64.columns    256,128,64,64,16,64  192,128,384,32,64,128"
    "x16            256,128,16,64,16,16  64,128,256,32,128,128"
)
for line in "${tiles[@]}"; do
    read -r name id dense <<< "$line"
    [ "$id" = $deep256 ] || id=$id,$id,$id
    way tiles "$name" 512 0 $packed GGML_VK_FORK_ID_TILES=$id GGML_VK_FORK_TILES=$keep,$keep,$dense
done
id=$(best experts tiles GGML_VK_FORK_ID_TILES)
dense=$(best dense tiles GGML_VK_FORK_TILES)
echo "fastest tiles: experts ${id:=$deep256}, dense ${dense:=$keep,$keep,$wide}" | tee -a "$OUT/summary.txt"
new="GGML_VK_FORK_ID_TILES=$id GGML_VK_FORK_TILES=$dense"

# the shaders' arithmetic with these tiles
for f in "0 0 0" "0 0 1" "0 2 0" "0 1 0" "2 3 1"; do
    read -r d h b <<< "$f"
    way forms "d$d.h$h.b$b" 512 0 $packed $new GGML_VK_FORK_DECODE=$d GGML_VK_FORK_HALF=$h GGML_VK_FORK_LOAD_B=$b
done

# fewer columns: the fastest tiles, deep256, 128x32 and 128x16 for the experts; dense products with 64 or 128 rows below the wide tile
rows128=128,128,32,32,32,32,128,128,64,32,64,32
x32=256,128,32,64,32,16
x16=256,128,16,64,16,16
for n in 32 64 128 256; do
    way columns "$n.fastest" $n 0 $packed $new
    way columns "$n.deep256" $n 0 $packed GGML_VK_FORK_ID_TILES=$deep256 GGML_VK_FORK_TILES=$rows128,$wide
    way columns "$n.x32" $n 0 $packed GGML_VK_FORK_ID_TILES=$x32,$x32,$x32
    way columns "$n.x16" $n 0 $packed GGML_VK_FORK_ID_TILES=$x16,$x16,$x16 GGML_VK_FORK_TILES=$keep,128,128,128,32,64,64,$wide
done

# The speed without timers, step by step: as before these changes; with the rules for one column; also with the wide tile of the dense
# products; also with the zeros and tiles of the experts; also with the merges of small operations; and with the operand of a product
# written by the transform before it. llama-bench reads random tokens, fork-model-check a text.
small=gate,signs,rows
declare -A ways=(
    [before]="GGML_VK_FORK_OFF=short,skip,subgroup,zeros,idtiles,split,$small GGML_VK_FORK_UNPACK=0"
    [step1.rows]="GGML_VK_FORK_OFF=zeros,idtiles,split,$small GGML_VK_FORK_UNPACK=0"
    [step2.wide]="GGML_VK_FORK_OFF=zeros,idtiles,split,$small GGML_VK_FORK_UNPACK=0 GGML_VK_FORK_TILES=$dense"
    [step3.experts]="GGML_VK_FORK_OFF=split,$small GGML_VK_FORK_UNPACK=0 $new"
    [step4.merges]="$packed $new"
    [step5.direct]="$packed $new GGML_VK_FORK_DIRECT=1"
)
bench=("$BIN/llama-bench" -m "$model" --ple "$second" -ot per_layer_token_embd=CPU -ngl 99 -fa on --repack 0 -r 5)
speed() {
    for w in before step1.rows step2.wide step3.experts step4.merges step5.direct; do
        step "text.$w.$1" 120 env ${ways[$w]} "$BIN/fork-model-check" speed "$model" "$second"
        step "bench.prompt.$w.$1" 120 env ${ways[$w]} "${bench[@]}" -p 512 -n 0
        # the tiles are for more than one column
        case $w in step2.wide|step3.experts) continue ;; esac
        step "bench.answer.$w.$1" 120 env ${ways[$w]} "${bench[@]}" -p 0 -n 128
    done
}
speed 1

# right? With the last step, against the CPU and in the tests of single operations
reference=results-vulkan/cpu.reference
if [ ! -f $reference ]; then
    reference=$OUT/cpu.reference
    step cpu 300 "$BIN/fork-model-check" save "$reference" "$model" "$second"
fi
step compare.last 120 env ${ways[step5.direct]} "$BIN/fork-model-check" compare "$reference" "$model" "$second"
step decode.last 120 env ${ways[step5.direct]} "$BIN/test-fork-decode"
for op in MUL_MAT MUL_MAT_ID; do
    step "ops.$op.last" 300 env ${ways[step5.direct]} "$BIN/test-backend-ops" test -b Vulkan0 -o $op \
        -p "type_a=(u27_1|u81_1|t3_2|p5_1),.*[,(]n=(16|17|33|64|128|129|200|257),"
done
step ops.HADAMARD_INPUT.last 120 env ${ways[step5.direct]} "$BIN/test-backend-ops" test -b Vulkan0 -o HADAMARD_INPUT

speed 2

# one column with the timers on, a long prompt, and the speed after 4096 tokens
way answer merges 32 16 $packed $new
way answer direct 32 16 $packed $new GGML_VK_FORK_DIRECT=1
step bench.longer 120 env ${ways[step5.direct]} "${bench[@]}" -p 2048 -n 0
step bench.depth 120 env ${ways[step5.direct]} "${bench[@]}" -p 512 -n 64 -d 4096
python3 -I scripts/fork-vulkan-read.py "$OUT" table > "$OUT/table.txt" 2>&1
cat "$OUT/table.txt"
finish
