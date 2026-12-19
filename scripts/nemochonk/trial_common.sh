# The parts of the card trials on a public 'nemochonk' file (upstream_trial.sh, split_trial.sh) that are the same in
# each: upstream's commit and the file, the step runner, the builds, the download and the KL numbers. Sourced by a
# trial once fork, out, work, jobs, deadline and summary are set; trial_header then records what the trial runs on.

UPSTREAM_REPO=https://github.com/ggml-org/llama.cpp
UPSTREAM_COMMIT=3ea58b123c87a5a9f414fd9cd7476092655e6b8f
# the file: the UD-IQ2_XXS quant unless TRIAL_HF_FILE (and TRIAL_HF_REVISION) name another file of the repo
HF_REPO=unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF
HF_REVISION=${TRIAL_HF_REVISION:-165c61b8bdc765783d26dd2f4b9f93697c8f1b2a}
HF_FILE=${TRIAL_HF_FILE:-NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf}

note() { # key value(json)
    python3 - "$summary" "$1" "$2" <<'EOF'
import json, sys
p, k, v = sys.argv[1:4]
d = json.load(open(p))
try:
    d[k] = json.loads(v)
except ValueError:
    d[k] = v
json.dump(d, open(p, "w"), indent=1)
EOF
}

# step NAME LIMIT_S command...: the command's output to logs/NAME.log, cut at LIMIT_S or at the deadline
step() {
    local name=$1 limit=$2; shift 2
    local now; now=$(date +%s)
    local left=$(( deadline - now ))
    if [ "$left" -le 30 ]; then
        note "step.$name" '{"exit": "skipped: the deadline"}'
        echo "=== $name: skipped, the deadline" >&2
        return 99
    fi
    [ "$limit" -gt "$left" ] && limit=$left
    echo "=== $name (limit ${limit} s): $*" >&2
    timeout --kill-after=30 "$limit" bash -c '"$@"' "$name" "$@" > "$out/logs/$name.log" 2>&1
    local rc=$?
    local t1; t1=$(date +%s)
    note "step.$name" "{\"exit\": $rc, \"seconds\": $((t1 - now)), \"limit\": $limit}"
    echo "=== $name: exit $rc in $((t1 - now)) s" >&2
    return $rc
}

# what the trial runs on, into the summary; sets nvcc and GEN for build
trial_header() {
    note fork_commit "\"$(git -C "$fork" rev-parse HEAD)\""
    note upstream_commit "\"$UPSTREAM_COMMIT\""
    note file "\"$HF_REPO@$HF_REVISION/$HF_FILE\""
    nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader > "$out/logs/cards.txt" 2>&1
    note cards "$(python3 -c 'import json,sys; print(json.dumps([l.strip() for l in open(sys.argv[1]) if l.strip()]))' "$out/logs/cards.txt")"
    nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
    [ -x "$nvcc" ] || nvcc=$(command -v nvcc || echo nvcc)
    note nvcc "\"$("$nvcc" --version 2>/dev/null | tail -1)\""
    GEN=""; command -v ninja > /dev/null && GEN="Ninja"
}

# the options the flow's engine stage builds this fork with
build() { # source dir targets
    local src=$1 dir=$2 targets=$3
    local gen=(); [ -n "$GEN" ] && gen=(-G "$GEN")
    local cuda=(-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-120}" -DCMAKE_CUDA_COMPILER="$nvcc")
    [ "${GGML_CUDA:-ON}" = OFF ] && cuda=(-DGGML_CUDA=OFF)
    cmake -S "$src" -B "$dir" "${gen[@]}" -DCMAKE_BUILD_TYPE=Release "${cuda[@]}" -DLLAMA_CURL=OFF &&
    # shellcheck disable=SC2086
    cmake --build "$dir" -j "$jobs" --target $targets
}

fetch_upstream() {
    rm -rf "$work/upstream" && mkdir -p "$work/upstream" && cd "$work/upstream" &&
    git init -q && git remote add origin "$UPSTREAM_REPO" &&
    git fetch -q --depth 1 origin "$UPSTREAM_COMMIT" && git checkout -q FETCH_HEAD &&
    [ "$(git rev-parse HEAD)" = "$UPSTREAM_COMMIT" ]
}

# the file, held to the sha256 the Hub gives for it (its LFS object id)
download() {
    if [ -n "${TRIAL_MODEL:-}" ]; then
        ln -sf "$(readlink -f "$TRIAL_MODEL")" "$work/model.gguf" && echo "a local file: $TRIAL_MODEL"
        return
    fi
    local url="https://huggingface.co/$HF_REPO/resolve/$HF_REVISION/$HF_FILE"
    local want
    want=$(curl -sIL "$url" | tr -d '\r' | awk -F': ' 'tolower($1)=="x-linked-etag" {gsub(/"/, "", $2); print $2}' | tail -1)
    echo "the Hub's sha256: $want"
    [ ${#want} -eq 64 ] || { echo "no sha256 from the Hub"; return 3; }
    curl -fL --retry 5 --retry-delay 10 -o "$work/model.gguf" "$url" || return 4
    local got; got=$(sha256sum "$work/model.gguf" | cut -d' ' -f1)
    echo "the file's sha256: $got"
    [ "$got" = "$want" ]
}

# read_kl ENGINE WHERE CTX CHUNKS BASE MODE [NAME=VALUE ...] [-- ARG ...]: one llama-perplexity run of ENGINE
# (ours, upstream: $work/build-ENGINE) on the CPU or the card, on $gguf (default $work/model.gguf; a split file is
# opened by its first shard's own name) and this fork's docs/build.md,
# writing the base logits (MODE base) or reading against them (MODE read); the NAME=VALUE words are put in its
# environment, the words after -- added to its arguments. This fork reads with its FP8 rounding of K, V and the
# indexer off (upstream applies none). On the CPU: no device, no repacking, no offload to a card.
read_kl() {
    local engine=$1 where=$2 ctx=$3 chunks=$4 base=$5 mode=$6; shift 6
    local envs=()
    while [ $# -gt 0 ] && [ "$1" != -- ]; do envs+=("$1"); shift; done
    [ "${1:-}" = -- ] && shift
    local bin="$work/build-$engine/bin"
    local args=(-m "${gguf:-$work/model.gguf}" -f "$fork/docs/build.md" -c "$ctx" --chunks "$chunks"
                --kl-divergence-base "$base")
    [ "$mode" = read ] && args+=(--kl-divergence)
    if [ "$where" = cpu ]; then
        args+=(--device none -ngl 0 --no-op-offload --no-repack)
    else
        args+=(-ngl 999)
    fi
    [ "$engine" = ours ] && args+=(--override-kv nemochonk.fp8_kv_cache=bool:false,nemochonk.fp8_indexer=bool:false)
    env GGML_CUDA_MMQ_PREC=q8 "${envs[@]}" LD_LIBRARY_PATH="$bin" "$bin/llama-perplexity" "${args[@]}" "$@"
}

# sums ENGINE: llama-debug on the CPU, one ubatch of the text's first 2,000 bytes of docs/build.md, printing the
# sum of each output of the blocks $layers (default 0-4: one digit each) of $gguf (default $work/model.gguf)
sums() {
    local engine=$1
    local bin="$work/build-$engine/bin"
    local extra=()
    [ "$engine" = ours ] && extra=(--override-kv nemochonk.fp8_kv_cache=bool:false,nemochonk.fp8_indexer=bool:false)
    head -c 2000 "$fork/docs/build.md" > "$work/prompt.txt"
    LD_LIBRARY_PATH="$bin" "$bin/llama-debug" -m "${gguf:-$work/model.gguf}" -f "$work/prompt.txt" \
        -c 1024 -b 1024 -ub 1024 --device none -ngl 0 --no-op-offload --no-repack \
        --tensor-filter "l_out-[${layers:-0-4}]\$" "${extra[@]}"
}

# layer_sums UPSTREAM_LOG OURS_LOG: the sums two `sums` runs printed, by block, and their difference, as JSON
layer_sums() {
    python3 - "$1" "$2" <<'EOF'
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
}

# kl_stats NAME=LOG ...: llama-perplexity's numbers from each log, as one JSON object (a missing log gives {})
kl_stats() {
    python3 - "$@" <<'EOF'
import json, re, sys, pathlib

def stats(log: pathlib.Path) -> dict:
    if not log.is_file():
        return {}
    text = log.read_text(errors="replace")
    found = {}
    for name in ("Mean", "Maximum", "99.9%", "99.0%", "Median"):
        m = re.search(rf"^{re.escape(name)}\s+KLD:\s+(-?[0-9.]+)", text, re.M)
        if m:
            found[f"kld_{name.lower().rstrip('%').replace('.', '_')}"] = float(m.group(1))
    m = re.search(r"Same top p:\s+([0-9.]+)", text)
    if m:
        found["same_top_percent"] = float(m.group(1))
    m = re.search(r"Final estimate: PPL = ([0-9.]+)", text)
    if m:
        found["ppl"] = float(m.group(1))
    m = re.search(r"^Mean\s+PPL\(Q\)/PPL\(base\)\s*:\s*([0-9.]+)(?:\s*±\s*(-?nan|[0-9.]+))?", text, re.M)
    if m:
        found["ppl_ratio"] = float(m.group(1))
        if m.group(2) and "nan" not in m.group(2):
            found["ppl_ratio_err"] = float(m.group(2))
    return found

print(json.dumps({k: stats(pathlib.Path(v)) for k, v in (a.split("=", 1) for a in sys.argv[1:])}, indent=1))
EOF
}
