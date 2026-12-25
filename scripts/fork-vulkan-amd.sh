#!/usr/bin/env bash
# fork: this fork's weight types on an AMD card: are all ways right, and which is the fastest? The products of a prompt can take matrices
# of 8-bit integers (RDNA3 and RDNA4), matrices of halves, the integer dot product without matrices, or floats.
#
#   git clone --depth 1 -b <this branch> https://github.com/TernaryNet/llama.cpp
#   FORK_MODEL=<first file of T-Qwen4, 00001-of-00002> llama.cpp/scripts/fork-vulkan-amd.sh
#
# T-Qwen4 needs a card with 12 GB. Without FORK_MODEL a small model of random weights takes its place: then the tests and the single
# products count, not the tokens per second.
#
# If scripts/fork-vulkan-card.sh has not run in this clone, it installs the packages and builds the programs first (about ten minutes, as
# root in a container with Ubuntu 24.04 that has the card's /dev/dri). What does not fit into FORK_MINUTES (default 50) is left out.
#
# Everything it writes is in vulkan-sdk/, build-vulkan/, results-vulkan/ and results-amd/ of the clone. The results are text;
# results-amd/summary.txt has a line for each step. The last line of the output starts with "vulkan amd: done".
#
# To try the script itself: FORK_QUICK=1 measures little.
set -uo pipefail
cd "$(dirname "$0")/.."

OUT=$PWD/results-amd
BIN=$PWD/build-vulkan/bin
mkdir -p "$OUT"
: > "$OUT/summary.txt"
steps=0
failed=0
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
    steps=$((steps + 1))
    [ $code -eq 0 ] || failed=$((failed + 1))
    printf '%-4s %-32s exit %3d %5d s  %s\n' "$([ $code -eq 0 ] && echo OK || echo FAIL)" "$name" $code $((SECONDS - start)) \
        "$(grep -aE '^[0-9]+ checks|tests passed|^OK: |^NOT AS EXPECTED|^speed, ' "$OUT/$name.txt" | tail -2 | sed 's/\x1b\[[0-9;]*m//g; s/^speed, //; s/,[^,]* rounds$//' | paste -sd ';')" | tee -a "$OUT/summary.txt"
    return $code
}
finish() {
    echo "vulkan amd: done, $failed of $steps steps failed, $left_out left out, $(((SECONDS - start_all) / 60)) min, commit $(git rev-parse --short HEAD), results in $OUT" | tee -a "$OUT/summary.txt"
    exit $((failed > 0))
}

if [ ! -x "$BIN/llama-bench" ]; then
    FORK_ONLY_SETUP=1 scripts/fork-vulkan-card.sh || { step setup 20 false; finish; }
fi
export FORK_SDK=${FORK_SDK:-$PWD/vulkan-sdk}
step build 1800 cmake --build build-vulkan -j "$(nproc)" --target test-fork-decode test-fork-repack-gpu test-fork-repack-model \
    test-backend-ops fork-gpu-speed fork-model-check llama-bench || finish

# one card, not the graphics of a processor beside it
if [ -z "${GGML_VK_VISIBLE_DEVICES:-}" ]; then
    card=$(vulkaninfo --summary 2> /dev/null | awk '/^GPU[0-9]+:/ { n = substr($1, 4) + 0 } /deviceType.*DISCRETE_GPU/ { print n; exit }')
    export GGML_VK_VISIBLE_DEVICES=${card:-0}
fi
# names and versions, nothing that identifies the machine
{
    grep -m1 "model name" /proc/cpuinfo
    echo "device $GGML_VK_VISIBLE_DEVICES of these:"
    vulkaninfo --summary 2> /dev/null | grep -E "^GPU|Instance Version|deviceName|driverName|driverInfo|apiVersion|deviceType"
    cat /sys/class/drm/card*/device/pp_dpm_sclk /sys/class/drm/card*/device/pp_dpm_mclk 2> /dev/null
} > "$OUT/machine.txt" 2>&1
cat "$OUT/machine.txt"
END=$((SECONDS + 60 * ${FORK_MINUTES:-50}))

model=${FORK_MODEL:-$PWD/build-vulkan/small-00001-of-00002.gguf}
second=${model/00001-of-00002/00002-of-00002}
if [ -z "${FORK_MODEL:-}" ] && [ ! -f "$model" ]; then
    step small.write 300 "$BIN/fork-model-check" write "$model" "$second" || finish
fi
ls -L "$model" "$second" > /dev/null || { step model 20 false; finish; }

# tokens of a prompt and of an answer, repetitions, lengths of short prompts
n_prompt=512 n_answer=128 repeat=5 lengths=16,40,100,200,300,400
types="type_a=(u27_1|u81_1|t3_2|p5_1),"
if [ -n "${FORK_QUICK:-}" ]; then
    n_prompt=32 n_answer=2 repeat=1 lengths=16,40
    types="type_a=(u27_1|t3_2),.*[,(]n=(1|17),"
    export FORK_PROMPT=32 FORK_ANSWER=2 FORK_ROUNDS=1 FORK_GPU_SPEED_QUICK=1
fi

# ---------------------------------------------------------------------------------------------------------------------------
# the ways that this card has
step decode.card 120 "$BIN/test-fork-decode"
grep -aE "^ggml_vulkan: ([0-9]+ = |.*8-bit integer matrices)" "$OUT/decode.card.txt" | tee -a "$OUT/summary.txt"
subgroup=$(sed -nE 's/^ggml_vulkan: [0-9]+ = .* warp size: ([0-9]+) .*/\1/p' "$OUT/decode.card.txt" | head -1)
paths=(dot float) main=(dot)
if grep -qa "matrix cores: KHR" "$OUT/decode.card.txt"; then
    paths=(half dot float) main=(half)
    if grep -qa "^ggml_vulkan: products on 8-bit integer matrices" "$OUT/decode.card.txt"; then
        paths=(ints half dot float) main=(ints half)
    fi
fi
echo "ways: ${paths[*]}; subgroups of $subgroup" | tee -a "$OUT/summary.txt"

# vars <path> [<rules left out>]: the variables that choose a way (see GGML_VK_FORK_OFF in ggml-vulkan.cpp)
vars() {
    local off=${2:-}
    [ "$1" != half ] || off=ints${off:+,$off}
    echo "GGML_VK_FORK_OFF=${off:-none}"
    case $1 in
        dot) echo "GGML_VK_DISABLE_COOPMAT=1" ;;
        float) echo "GGML_VK_DISABLE_COOPMAT=1 GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1" ;;
    esac
}
# the steps in their order, each with the rules that it switches on, with what it changes (prompts, or answers too), and whether it is
# also measured with a text
order=(
    "s00.before     -                    answers text"
    "s01.rows       short,skip           answers -"
    "s02.wide       wide                 prompt  -"
    "s04.experts    zeros,idtiles        prompt  -"
    "s05.merges     gate,signs,rows      answers -"
    "s06.transform  transform            answers -"
    "s07.stacks     stacks,slots         answers -"
    "s08.order      order,inside         answers -"
    "s09.inputs     glu,mix,product      answers -"
    "s10.sums       scale,sums,pairs     answers -"
    "s10b.conv      conv,values          prompt  -"
    "s11.direct     norm                 answers text"
)
declare -A off_at
off=""
for ((i = ${#order[@]} - 1; i >= 0; i--)); do
    read -r name rules _ <<< "${order[i]}"
    off_at[$name]=$off
    [ "$rules" = - ] || off="$rules${off:+,$off}"
done
before=${off_at[s00.before]}
# the last step writes some results directly in the form that the next product reads
direct=GGML_VK_FORK_DIRECT=1

bench=("$BIN/llama-bench" -m "$model" --ple "$second" -ot per_layer_token_embd=CPU -ngl 99 -fa on)
# llama-bench reads random tokens, fork-model-check a text
speed() {
    local path line name length text v
    for path in "${main[@]}"; do
        for line in "${order[@]}"; do
            read -r name _ length text <<< "$line"
            # only the matrices of halves have a wide tile
            [ $name != s02.wide ] || [ $path = half ] || continue
            v=$(vars $path "${off_at[$name]}")
            [ $name != s11.direct ] || v="$v $direct"
            [ "$length" = answers ] && length=$n_answer || length=0
            step "bench.both.$path.$name.$1" 120 env $v "${bench[@]}" --repack 0 -p $n_prompt -n $length -r $repeat
            [ "$text" = - ] || step "text.$path.$name.$1" 120 env $v "$BIN/fork-model-check" speed "$model" "$second"
        done
    done
}
# the clocks and the files of a machine that has done nothing yet
step warm 180 "${bench[@]}" --repack 0 -p $n_prompt -n $n_answer -r $repeat

# ---------------------------------------------------------------------------------------------------------------------------
# right? Every way with everything switched on, in the tests of single operations and against the CPU
reference=$OUT/cpu.reference
step cpu 400 "$BIN/fork-model-check" save "$reference" "$model" "$second"
merges=HADAMARD_INPUT,NORM_PRODUCT,CONV_DW_ROWS,TIER_DOWN_SLOTS,TIER_OVERLAP,QWEN4_TIER_GLU
step compare.before 180 env $(vars ${main[0]} "$before") "$BIN/fork-model-check" compare "$reference" "$model" "$second"
for path in "${paths[@]}"; do
    v="$(vars $path) $direct"
    step "compare.$path" 180 env $v "$BIN/fork-model-check" compare "$reference" "$model" "$second"
    step "decode.$path" 120 env $v "$BIN/test-fork-decode"
    # not the cases with 512 experts: they are for another model, and the processor needs minutes to make their weights
    step "ops.merges.$path" 180 env $v "$BIN/test-backend-ops" test -b Vulkan0 -o $merges -p '^(?!.*n_exp=512)'
    step "ops.MUL_MAT.$path" 300 env $v "$BIN/test-backend-ops" test -b Vulkan0 -o MUL_MAT -p "$types"
    step "ops.MUL_MAT_ID.$path" 300 env $v "$BIN/test-backend-ops" test -b Vulkan0 -o MUL_MAT_ID -p "$types"
    step "repack-gpu.$path" 120 env $v "$BIN/test-fork-repack-gpu"
done
step repack-model 180 env $direct "$BIN/test-fork-repack-model"
step compare.repack 180 env $(vars ${main[0]}) $direct FORK_REPACK=1 "$BIN/fork-model-check" compare "$reference" "$model" "$second"
step decode.no-fp16 120 env GGML_VK_DISABLE_F16=1 "$BIN/test-fork-decode"
step ops.others 180 "$BIN/test-backend-ops" test -b Vulkan0 -o GET_ROWS,CONCAT_GATHER0,ADD_ID

# ---------------------------------------------------------------------------------------------------------------------------
# fast?
speed 1
# with the backend's timers: way <stage> <name> <tokens of the prompt> <tokens of the answer> <variables ...>
way() {
    local stage=$1 name=$2 prompt=$3 answer=$4
    shift 4
    step "way.$stage.$name" 180 env "$@" GGML_VK_PERF_LOGGER=1 GGML_VK_PIPELINE_STATS=matmul_ FORK_PROMPT="$prompt" FORK_ANSWER="$answer" \
        FORK_ROUNDS=3 bash -c 'echo "way: $1"; shift; exec "$@"' _ "$*" "$BIN/fork-model-check" speed "$model" "$second"
}
for path in "${paths[@]}"; do
    way paths $path $n_prompt 0 $(vars $path)
    way paths $path.before $n_prompt 0 $(vars $path "$before")
done

# tiles of the experts: rows, columns and weights a step. Every subgroup has its own part of a tile (the last two numbers)
declare -A tiles
case $subgroup in
    64) tiles=([32x32x32]=64,32,32,32,32,32 [64x32x32]=64,64,32,32,64,32 [128x32x32]=128,128,32,32,64,32 [128x32x64]=256,128,32,64,64,16
               [128x64x32]=128,128,64,32,64,64 [128x64x64]=256,128,64,64,64,32 [128x128x32]=256,128,128,32,64,64) ;;
    32) tiles=([32x32x32]=32,32,32,32,32,32 [64x32x32]=64,64,32,32,32,32 [128x32x32]=128,128,32,32,32,32 [128x32x64]=256,128,32,64,32,16
               [128x64x32]=128,128,64,32,64,32 [128x64x64]=256,128,64,64,32,32 [128x128x32]=128,128,128,32,64,64) ;;
esac
for path in "${main[@]}"; do
    case $path in
        half) for t in "${!tiles[@]}"; do
                  way tiles half.$t $n_prompt 0 $(vars half) GGML_VK_FORK_ID_TILES=${tiles[$t]},${tiles[$t]},${tiles[$t]}
              done
              way tiles half.nowide $n_prompt 0 $(vars half wide) ;;
        ints) for t in 32,32 64,32 128,32 64,64 128,64 128,128; do
                  way tiles ints.${t/,/x} $n_prompt 0 $(vars ints) GGML_VK_FORK_INT_ID_TILES=$t,0
              done ;;
    esac
done
# how the matrices of halves get their values
if [ ${#main[@]} -gt 1 ] || [ ${main[0]} = half ]; then
    for f in "0 0 0" "0 2 0" "1 3 0" "2 3 1"; do
        read -r d h b <<< "$f"
        way forms "d$d.h$h.b$b" $n_prompt 0 $(vars half) GGML_VK_FORK_DECODE=$d GGML_VK_FORK_HALF=$h GGML_VK_FORK_LOAD_B=$b
    done
fi

# one column: floats or integers, the rows of an invocation, the form of the unpacking
one=$(vars ${main[0]})
way answer default 32 16 $one
way answer before 32 16 $(vars ${main[0]} "$before")
way answer direct 32 16 $one $direct
way answer no-short 32 16 $(vars ${main[0]} short)
for v in DISABLE_MMVQ=1 FORCE_MMVQ=1 FORK_ROWS=2 FORK_ROWS=4 FORK_DECODE=1 FORK_DECODE=2; do
    way answer $v 32 16 $one GGML_VK_$v
done
for v in A=1 GGML_VK_DISABLE_MMVQ=1 GGML_VK_FORCE_MMVQ=1; do
    step "rows.$v" 120 env $v GGML_VK_PERF_LOGGER=1 "$BIN/fork-gpu-speed" rows
done

speed 2

# U27_1 and U81_1 repacked at load
for round in 1 2; do
    for path in "${main[@]}"; do
        step "bench.both.$path.repack.$round" 120 env $(vars $path) $direct "${bench[@]}" --repack 1 -p $n_prompt -n $n_answer -r $repeat
    done
done
# short prompts
for round in 1 2; do
    for path in "${paths[@]}"; do
        [ $path = float ] || step "columns.$path.$round" 120 env $(vars $path) $direct "${bench[@]}" --repack 0 -p $lengths -n 0 -r 3
    done
done
# single products beside upstream's types
for path in "${paths[@]}"; do
    step "speed.$path" 200 env $(vars $path) "$BIN/fork-gpu-speed"
done
if [ -z "${FORK_QUICK:-}" ]; then
    step bench.longer 180 env $(vars ${main[0]}) $direct "${bench[@]}" --repack 0 -p 2048 -n 0 -r 5
    step bench.depth 180 env $(vars ${main[0]}) $direct "${bench[@]}" --repack 0 -p 512 -n 64 -d 4096 -r 5
fi

python3 -I scripts/fork-vulkan-read.py "$OUT" table > "$OUT/table.txt" 2>&1
cat "$OUT/table.txt"
finish
