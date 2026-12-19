#!/usr/bin/env bash
# Is this fork's graph upstream's on a public 'nemochonk' file? split_trial.sh read this fork on the CPU at 4.5e-3
# mean KLD from upstream on the CPU, though the two trees' CPU kernels for every type in the file are the same code.
# Upstream's own card read 4.3e-3 from upstream's CPU, and the two engines' cards 2.7e-3 from each other. A model of
# 512 experts with 10 chosen may turn rounding-level differences (another order of the same operations) into other
# choices of experts, and those into divergence. This trial measures that, and reads the graph where it cannot:
#
#   noise   upstream on the CPU against itself: at another thread count (is it deterministic?), with flash
#           attention off, with ubatches of 256 (the same function, other orders of its sums), and with K and V
#           kept in F32 (a known small change of precision): what the function itself moves by.
#   ours    this fork on the CPU, and on the card, against upstream on the CPU (split_trial.sh's reads again);
#           and on the card with TF32 off, a switch that does change the F32 products of a batch of 512 (the
#           router's): it shows that a switch in the environment reaches the process.
#   triangle  this fork on the CPU as the base: itself with flash attention off and with ubatches of 256, this
#           fork on the card, upstream on the card.
#   layers  the sums of each block's output (l_out) for blocks 0-4 by both engines on the CPU (llama-debug),
#           one ubatch of the text: the first blocks route to no expert, so they hold no choice to amplify a
#           difference, and two engines computing the same graph agree on them to rounding.
#
# All at ctx 512, 4 chunks. The numbers are in kl.json (and layer_sums.json); the trial judges nothing.
#
#   noise_trial.sh FORK_DIR OUT_DIR WORK_DIR
#
# Environment: as split_trial.sh (DEADLINE_S, default 10800; JOBS, CUDA_ARCH, NVCC, GGML_CUDA, TRIAL_MODEL,
# TRIAL_HF_FILE, TRIAL_HF_REVISION, TRIAL_CTX), and TRIAL_LAYERS, the blocks whose sums are read (default 0-4).
set -uo pipefail
TRIAL_MODEL=${TRIAL_MODEL:-}; GGML_CUDA=${GGML_CUDA:-ON}
fork=$(cd "${1:?fork dir}" && pwd); out=${2:?out dir}; work=${3:?work dir}
mkdir -p "$out/logs" "$out/reads" "$work/bases"
out=$(cd "$out" && pwd); work=$(cd "$work" && pwd)
jobs=${JOBS:-$(nproc)}
start=$(date +%s)
deadline=$(( start + ${DEADLINE_S:-10800} ))
summary="$out/summary.json"
echo '{}' > "$summary"
here="$fork/scripts/nemochonk"
# shellcheck source=trial_common.sh
. "$here/trial_common.sh"
trial_header

ctx=${TRIAL_CTX:-512}
layers=${TRIAL_LAYERS:-0-4}

# arm NAME LIMIT ENGINE WHERE CTX CHUNKS BASE MODE [NAME=VALUE ...] [-- ARG ...]: a read as a step, kept in reads/
arm() {
    local name=$1 limit=$2; shift 2
    step "$name" "$limit" read_kl "$@"
    local rc=$?
    cp "$out/logs/$name.log" "$out/reads/$name.log" 2> /dev/null
    return $rc
}

# sums ENGINE: llama-debug on the CPU, one ubatch of the text's first 2,000 bytes, printing the blocks' outputs
sums() {
    local engine=$1
    local bin="$work/build-$engine/bin"
    local extra=()
    [ "$engine" = ours ] && extra=(--override-kv nemochonk.fp8_kv_cache=bool:false,nemochonk.fp8_indexer=bool:false)
    head -c 2000 "$fork/docs/build.md" > "$work/prompt.txt"
    LD_LIBRARY_PATH="$bin" "$bin/llama-debug" -m "$work/model.gguf" -f "$work/prompt.txt" \
        -c 1024 -b 1024 -ub 1024 --device none -ngl 0 --no-op-offload --no-repack \
        --tensor-filter "l_out-[$layers]\$" "${extra[@]}"
}

export fork out work jobs here summary nvcc GEN TRIAL_MODEL GGML_CUDA UPSTREAM_REPO UPSTREAM_COMMIT HF_REPO HF_REVISION HF_FILE layers
export -f note build fetch_upstream download read_kl sums

tools="llama-perplexity llama-debug"
step build_ours 2400 build "$fork" "$work/build-ours" "$tools" || { note done '"no build of ours"'; cat "$summary"; exit 0; }
step fetch_upstream 600 fetch_upstream || { note done '"no upstream source"'; cat "$summary"; exit 0; }
step build_upstream 2400 build "$work/upstream" "$work/build-upstream" "$tools" || { note done '"no build of upstream"'; cat "$summary"; exit 0; }
step download 2400 download || { note done '"no file"'; cat "$summary"; exit 0; }

# the blocks first: they need no base and are the sharpest read
step sums_upstream 1200 sums upstream
step sums_ours 1200 sums ours

b=$work/bases
if arm n_upstream_cpu 2400 upstream cpu "$ctx" 4 "$b/u.kld" base; then
    arm n_threads 2400 upstream cpu "$ctx" 4 "$b/u.kld" read -- -t 7
    arm n_fa_off 2400 upstream cpu "$ctx" 4 "$b/u.kld" read -- -fa off
    arm n_ub256 2400 upstream cpu "$ctx" 4 "$b/u.kld" read -- -ub 256
    arm n_kv_f32 2400 upstream cpu "$ctx" 4 "$b/u.kld" read -- -ctk f32 -ctv f32
    arm o_cpu 2400 ours cpu "$ctx" 4 "$b/u.kld" read
    arm o_card 900 ours card "$ctx" 4 "$b/u.kld" read
    arm o_card_no_tf32 900 ours card "$ctx" 4 "$b/u.kld" read GGML_CUDA_NO_TF32=1
    arm u_card 900 upstream card "$ctx" 4 "$b/u.kld" read
fi
if arm t_ours_cpu 2400 ours cpu "$ctx" 4 "$b/o.kld" base; then
    arm t_fa_off 2400 ours cpu "$ctx" 4 "$b/o.kld" read -- -fa off
    arm t_ub256 2400 ours cpu "$ctx" 4 "$b/o.kld" read -- -ub 256
    arm t_o_card 900 ours card "$ctx" 4 "$b/o.kld" read
    arm t_u_card 900 upstream card "$ctx" 4 "$b/o.kld" read
fi

r=$out/reads
names="n_upstream_cpu n_threads n_fa_off n_ub256 n_kv_f32 o_cpu o_card o_card_no_tf32 u_card t_ours_cpu t_fa_off t_ub256 t_o_card t_u_card"
# shellcheck disable=SC2046
kl_stats $(for n in $names; do echo "$n=$r/$n.log"; done) > "$out/kl.json"

# each block's sum by both engines, and their difference
python3 - "$out/logs/sums_upstream.log" "$out/logs/sums_ours.log" > "$out/layer_sums.json" <<'EOF'
import json, re, sys

def sums(path):
    found, name = {}, None
    try:
        text = open(path, errors="replace").read()
    except OSError:
        return found
    for line in text.splitlines():
        m = re.search(r"common_debug_cb_eval:\s+(\S+) = ", line) or re.search(r"ggml_debug:\s+(\S+) = ", line)
        if m:
            name = m.group(1)
            continue
        m = re.search(r"sum = (-?[0-9.]+(?:e[-+]?[0-9]+)?|nan|-?inf)", line)
        if m and name is not None:
            found[name] = float(m.group(1))
            name = None
    return found

up, ours = sums(sys.argv[1]), sums(sys.argv[2])
rows = {}
for name in sorted(set(up) | set(ours), key=lambda n: (len(n), n)):
    a, b = up.get(name), ours.get(name)
    row = {"upstream": a, "ours": b}
    if a is not None and b is not None:
        row["difference"] = b - a
        row["relative"] = abs(b - a) / max(abs(a), abs(b), 1e-30)
    rows[name] = row
print(json.dumps(rows, indent=1))
EOF
note kl "$(cat "$out/kl.json")"
note layer_sums "$(cat "$out/layer_sums.json")"
note done "true"
cat "$summary"
exit 0
