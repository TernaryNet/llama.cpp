#!/usr/bin/env bash
# fork: how much does each step of this branch's changes to the Vulkan backend bring for T-Qwen4? Measured without the backend's timers,
# one step switched on after the other. Then short prompts and larger batches, for the rules that depend on the number of columns, and
# the tests with everything switched on.
#
#   git clone --depth 1 -b <this branch> https://github.com/TernaryNet/llama.cpp
#   FORK_MODEL=<first file of T-Qwen4, 00001-of-00002> llama.cpp/scripts/fork-vulkan-steps.sh
#
# If scripts/fork-vulkan-card.sh has not run in this clone, it installs the packages and builds the programs first (about ten minutes, as
# root in a container with Ubuntu 24.04). The measurements take less than half an hour: what does not fit into FORK_MINUTES (default 28)
# is left out.
#
# Everything it writes is in vulkan-sdk/, build-vulkan/, results-vulkan/ and results-steps/ of the clone. The results are text;
# results-steps/summary.txt has a line for each step. The last line of the output starts with "vulkan steps: done".
#
# To try the script itself: FORK_QUICK=1 measures little.
set -uo pipefail
cd "$(dirname "$0")/.."

OUT=$PWD/results-steps
BIN=$PWD/build-vulkan/bin
model=${FORK_MODEL:?the first file of T-Qwen4, 00001-of-00002}
second=${model/00001-of-00002/00002-of-00002}
ls -L "$model" "$second" > /dev/null || exit 1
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
    printf '%-4s %-28s exit %3d %5d s  %s\n' "$([ $code -eq 0 ] && echo OK || echo FAIL)" "$name" $code $((SECONDS - start)) \
        "$(grep -aE '^[0-9]+ checks|tests passed|^OK: |^NOT AS EXPECTED|^speed, ' "$OUT/$name.txt" | tail -2 | sed 's/\x1b\[[0-9;]*m//g; s/^speed, //; s/,[^,]* rounds$//' | paste -sd ';')" | tee -a "$OUT/summary.txt"
    return $code
}
finish() {
    echo "vulkan steps: done, $failed of $steps steps failed, $left_out left out, $(((SECONDS - start_all) / 60)) min, commit $(git rev-parse --short HEAD), results in $OUT" | tee -a "$OUT/summary.txt"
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
END=$((SECONDS + 60 * ${FORK_MINUTES:-28}))

# tokens of a prompt and of an answer, repetitions; the lengths and the batches of the prompts further below
n_prompt=512 n_answer=128 repeat=5
lengths=16,40,100,200,300,400 batch=2048 ubatch=512,2048
if [ -n "${FORK_QUICK:-}" ]; then
    n_prompt=32 n_answer=2 repeat=1
    lengths=16,40 batch=64 ubatch=32,64
    export FORK_PROMPT=32 FORK_ANSWER=2 FORK_ROUNDS=1
fi

# the steps in their order, each with the rules that it switches on (see GGML_VK_FORK_OFF in ggml-vulkan.cpp), with what it changes
# (prompts, or answers too), and whether it is also measured with a text
order=(
    "s00.before     -                    answers text"
    "s01.rows       short,skip,subgroup  answers -"
    "s02.wide       wide                 prompt  -"
    "s03.split      split                prompt  text"
    "s04.experts    zeros,idtiles        prompt  -"
    "s05.merges     gate,signs,rows      answers -"
    "s06.transform  transform            answers text"
    "s07.stacks     stacks,slots         answers -"
    "s08.order      order,inside         answers -"
    "s09.inputs     glu,mix,product      answers -"
    "s10.sums       scale,sums,pairs     answers -"
    "s10b.conv      conv,values          prompt  -"
    "s11.direct     norm                 answers text"
)
declare -A ways
off=""
for ((i = ${#order[@]} - 1; i >= 0; i--)); do
    read -r name rules _ <<< "${order[i]}"
    ways[$name]="GGML_VK_FORK_OFF=${off:-none}"
    [ "$rules" = - ] || off="$rules${off:+,$off}"
done
# the last step writes some results directly in the form that the next product reads
ways[s11.direct]="GGML_VK_FORK_DIRECT=1"
all=${ways[s11.direct]}
for name in "${!ways[@]}"; do echo "$name ${ways[$name]}"; done | sort | tee "$OUT/steps.txt"

bench=("$BIN/llama-bench" -m "$model" --ple "$second" -ot per_layer_token_embd=CPU -ngl 99 -fa on --repack 0)
# llama-bench reads random tokens, fork-model-check a text
speed() {
    local line name length text
    for line in "${order[@]}"; do
        read -r name _ length text <<< "$line"
        [ "$length" = answers ] && length=$n_answer || length=0
        step "bench.both.$name.$1" 120 env ${ways[$name]} "${bench[@]}" -p $n_prompt -n $length -r $repeat
        [ "$text" = - ] || step "text.$name.$1" 120 env ${ways[$name]} "$BIN/fork-model-check" speed "$model" "$second"
    done
}
# the clocks and the files of a machine that has done nothing yet
step warm 120 env $all "${bench[@]}" -p $n_prompt -n $n_answer -r $repeat
speed 1

# right? Everything switched on, against the CPU and in the tests of single operations. The products have three paths on NVIDIA: for a
# device with coopmat2, with KHR matrices only, and without matrices.
reference=results-vulkan/cpu.reference
if [ ! -f $reference ]; then
    reference=$OUT/cpu.reference
    step cpu 300 "$BIN/fork-model-check" save "$reference" "$model" "$second"
fi
khr=GGML_VK_DISABLE_COOPMAT2=1
int="GGML_VK_DISABLE_COOPMAT2=1 GGML_VK_DISABLE_COOPMAT=1"
merges=HADAMARD_INPUT,NORM_PRODUCT,CONV_DW_ROWS,TIER_DOWN_SLOTS,TIER_OVERLAP,QWEN4_TIER_GLU
step compare.before 120 env ${ways[s00.before]} "$BIN/fork-model-check" compare "$reference" "$model" "$second"
for path in all khr int; do
    vars=$all
    [ $path = all ] || vars="$all ${!path}"
    step "compare.$path" 120 env $vars "$BIN/fork-model-check" compare "$reference" "$model" "$second"
    step "decode.$path" 120 env $vars "$BIN/test-fork-decode"
    step "ops.merges.$path" 120 env $vars "$BIN/test-backend-ops" test -b Vulkan0 -o $merges
done
for op in MUL_MAT MUL_MAT_ID; do
    [ -n "${FORK_QUICK:-}" ] || step "ops.$op.all" 300 env $all "$BIN/test-backend-ops" test -b Vulkan0 -o $op -p "type_a=(u27_1|u81_1|t3_2|p5_1),"
done

speed 2

# Short prompts, whose columns do not fill a tile. A product of few tiles is split along K: by the rule of the other types only where the
# columns fill a tile (stock), with as many parts for any number of columns (full), by this branch's rule. And without the wide tile.
columns() { step "columns.$1" 120 env $all "${@:2}" "${bench[@]}" -p $lengths -n 0 -r 3; }
columns stock.1 GGML_VK_FORK_OFF=split
columns full.1 GGML_VK_FORK_SPLIT=1,1,512
columns rule.1
columns nowide.1 GGML_VK_FORK_OFF=wide
columns rule.2
columns full.2 GGML_VK_FORK_SPLIT=1,1,512
columns stock.2 GGML_VK_FORK_OFF=split

# Tiles of the experts: 32 columns, 64 columns, the rule (32 up to a mean of 256 columns an expert). A batch of 2048 tokens has four times
# the columns.
x32=256,128,32,64,32,16
x64=256,128,64,64,32,32
for round in 1 2; do
    for t in rule x32 x64; do
        tiles=""
        [ $t = rule ] || tiles="GGML_VK_FORK_ID_TILES=${!t},${!t},${!t}"
        step "batch.$t.$round" 120 env $all $tiles "${bench[@]}" -p $batch -n 0 -r 2 -b $batch -ub $ubatch
    done
done

# with the backend's timers: way <stage> <name> <tokens of the prompt> <tokens of the answer> <variables ...>
way() {
    local stage=$1 name=$2 prompt=$3 answer=$4
    shift 4
    step "way.$stage.$name" 120 env "$@" GGML_VK_PERF_LOGGER=1 GGML_VK_PIPELINE_STATS=matmul_ FORK_PROMPT="$prompt" FORK_ANSWER="$answer" \
        FORK_ROUNDS=3 bash -c 'echo "way: $1"; shift; exec "$@"' _ "$*" "$BIN/fork-model-check" speed "$model" "$second"
}
for name in s05.merges s10.sums s11.direct; do
    way answer $name 32 16 ${ways[$name]}
    way prompt $name $n_prompt 0 ${ways[$name]}
done
if [ -z "${FORK_QUICK:-}" ]; then
    step bench.longer 120 env $all "${bench[@]}" -p 2048 -n 0 -r 5
    step bench.depth 120 env $all "${bench[@]}" -p 512 -n 64 -d 4096 -r 5
fi
speed 3

python3 -I scripts/fork-vulkan-read.py "$OUT" table > "$OUT/table.txt" 2>&1
cat "$OUT/table.txt"
finish
