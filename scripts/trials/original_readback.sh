#!/usr/bin/env bash
# This fork's read-back of an original model on given token sequences, as the fork serves that model: the model's
# own files from the Hub (each held to the Hub's own hash of it), converted unquantised at BF16 by this tree's
# converter (a draft's layers left out where the converter can leave them out), and read by this tree's
# llama-readback on the cards, every position's top 20.
#
#   original_readback.sh FORK_DIR OUT_DIR WORK_DIR
#
# WORK_DIR holds what the run gives the script:
#   readback.json    {"prompts": [{"id", "ids", ...}]}: the sequences as token ids of the model's own tokenizer, e.g.
#                    another engine's read-back of them, whose own `top` (where each prompt has one) the fork's read is
#                    then set beside
#   source.json      {"repo": "<owner>/<name>", "revision": "<40 hex>"}: the model on the Hub
#   engine_env.json  optional, {"GGML_...": "<value>", ...}: the settings the fork serves the model with
#   readback_args.json  optional, ["-c", "8192", "-b", "8192", "-ub", "2048"]: the read-back's context and batches
#                    (-c, -b, -ub, -fa, each once with its value), for a read made as another one was (the fork's
#                    batching moves its arithmetic)
#
# A checkpoint in the lab's own layout (params.json and no config.json, e.g. Mistral Large 5) is converted with
# --mistral-format, as scripts/nemochonk/gpu_run.sh converts it (the lab's MXFP8 rounding, MXFP4 experts kept), with
# the packages scripts/nemochonk/requirements.txt pins, and its report in OUT_DIR/convert_report.json.
#
# OUT_DIR gets
#   readback_fork_original.json  llama-readback's output: per prompt its id, its ids and the top 20 of every position
#   files.json                   the model's files as downloaded, each with its bytes and hash
#   summary.json                 the steps, the inputs' sha256, the converted file's and the read-back's sha256, and the
#                                read against the given read-back's own top (`against_given`: the positions, the mean
#                                divergence of the given from ours and the share with the same first token)
#   logs/                        each step's output
#
# Environment: DEADLINE_S (default 7200), JOBS, CUDA_ARCH (default 120), NVCC. On a desk: GGML_CUDA=OFF, and
# TRIAL_MODEL_DIR=<the model's files> in place of the download, TRIAL_PYTHON=<a python with the converter's
# packages> in place of the environment the script makes, TRIAL_BIN=<a build's bin> in place of the build, and
# TRIAL_GGUF=<a converted file> in place of the conversion (a tiny model whose tokenizer the converter does not know).
set -uo pipefail
GGML_CUDA=${GGML_CUDA:-ON}
TRIAL_MODEL_DIR=${TRIAL_MODEL_DIR:-}; TRIAL_PYTHON=${TRIAL_PYTHON:-}; TRIAL_BIN=${TRIAL_BIN:-}
TRIAL_GGUF=${TRIAL_GGUF:-}
fork=$(cd "${1:?fork dir}" && pwd); out=${2:?out dir}; work=${3:?work dir}
mkdir -p "$out/logs" "$work"
out=$(cd "$out" && pwd); work=$(cd "$work" && pwd)
jobs=${JOBS:-$(nproc)}
start=$(date +%s)
deadline=$(( start + ${DEADLINE_S:-7200} ))
summary="$out/summary.json"
echo '{}' > "$summary"
sequences="$work/readback.json"
source_file="$work/source.json"
engine_env="$work/engine_env.json"
readback_args="$work/readback_args.json"
model="${TRIAL_MODEL_DIR:-$work/model}"
gguf="$work/original-bf16.gguf"
result="$out/readback_fork_original.json"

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

finish() { # why
    note done "$1"
    cat "$summary"
    exit 0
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

# --- what the script runs on -----------------------------------------------------------------------------------------
note fork_commit "\"$(git -C "$fork" rev-parse HEAD)\""
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader > "$out/logs/cards.txt" 2>&1
note cards "$(python3 -c 'import json,sys; print(json.dumps([l.strip() for l in open(sys.argv[1]) if l.strip()]))' "$out/logs/cards.txt")"
nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
[ -x "$nvcc" ] || nvcc=$(command -v nvcc || echo nvcc)
note nvcc "\"$("$nvcc" --version 2>/dev/null | tail -1)\""
GEN=""; command -v ninja > /dev/null && GEN="Ninja"

# --- the inputs ------------------------------------------------------------------------------------------------------
for given in "$sequences" "$source_file"; do
    [ -f "$given" ] || finish "\"no $(basename "$given") in WORK_DIR: the run gives it (fork_script.inputs)\""
done
note inputs "$(python3 - "$sequences" "$source_file" "$engine_env" <<'EOF'
import hashlib, json, pathlib, sys
print(json.dumps({pathlib.Path(p).name: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
                  for p in sys.argv[1:] if pathlib.Path(p).is_file()}))
EOF
)"
read -r repo revision < <(python3 - "$source_file" <<'EOF'
import json, re, sys
s = json.load(open(sys.argv[1]))
repo, rev = s.get("repo", ""), s.get("revision", "")
ok = re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", repo) and re.fullmatch(r"[0-9a-f]{40}", rev)
print(repo, rev) if ok else print("- -")
EOF
)
[ "$repo" != "-" ] || finish '"source.json is not {repo: <owner>/<name>, revision: <40 hex>}"'
note model "\"$repo@$revision\""
# The engine's settings: names of ggml's or llama.cpp's and short plain values, as the flow registers them.
serve_env=()
if [ -f "$engine_env" ]; then
    mapfile -t serve_env < <(python3 - "$engine_env" <<'EOF'
import json, re, sys
for k, v in json.load(open(sys.argv[1])).items():
    if not (re.fullmatch(r"(GGML|LLAMA)_[A-Z0-9_]{1,60}", k) and re.fullmatch(r"[A-Za-z0-9_.:+-]{1,64}", str(v))):
        sys.exit(f"engine_env.json: {k}={v} is not an engine setting")
    print(f"{k}={v}")
EOF
) || finish '"engine_env.json holds something that is not an engine setting"'
fi
note engine_env "$(printf '%s\n' "${serve_env[@]}" | python3 -c 'import json,sys; print(json.dumps([l for l in sys.stdin.read().splitlines() if l]))')"
# The read-back's context and batches: flag and value pairs, each flag once.
read_args=()
if [ -f "$readback_args" ]; then
    mapfile -t read_args < <(python3 - "$readback_args" <<'ARGS'
import json, sys
args = json.load(open(sys.argv[1]))
kinds = {"-c": "int", "-b": "int", "-ub": "int", "-fa": ("on", "off", "auto")}
ok = isinstance(args, list) and len(args) % 2 == 0 and all(isinstance(a, str) for a in args)
ok = ok and len(set(args[0::2])) == len(args[0::2])
for flag, value in zip(args[0::2], args[1::2]) if ok else []:
    kind = kinds.get(flag)
    if kind is None or (kind == "int" and not (value.isdigit() and int(value) > 0)) or (kind != "int" and value not in kind):
        ok = False
if not ok:
    sys.exit("readback_args.json: flag and value pairs of -c, -b, -ub and -fa, each once")
print("\n".join(args))
ARGS
) || finish '"readback_args.json is not flag and value pairs of -c, -b, -ub and -fa"'
fi
note readback_args "$(printf '%s\n' "${read_args[@]}" | python3 -c 'import json,sys; print(json.dumps([l for l in sys.stdin.read().splitlines() if l]))')"

# --- the steps -------------------------------------------------------------------------------------------------------
# the options the flow's engine stage builds this fork with
build() {
    local gen=(); [ -n "$GEN" ] && gen=(-G "$GEN")
    local cuda=(-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-120}" -DCMAKE_CUDA_COMPILER="$nvcc")
    [ "$GGML_CUDA" = OFF ] && cuda=(-DGGML_CUDA=OFF)
    cmake -S "$fork" -B "$work/build" "${gen[@]}" -DCMAKE_BUILD_TYPE=Release "${cuda[@]}" -DLLAMA_CURL=OFF &&
    cmake --build "$work/build" -j "$jobs" --target llama-readback
}

# the converter's packages, as this tree pins them, in an environment of the script's own (a lab-layout checkpoint's:
# those the port's script pins)
setup_python() {
    local pins="$fork/requirements/requirements-convert_hf_to_gguf.txt" extra=()
    if [ "$lab_layout" = 1 ]; then
        pins="$fork/scripts/nemochonk/requirements.txt"
        extra=(--extra-index-url https://download.pytorch.org/whl/cpu)
    fi
    python3 -m venv "$work/venv" &&
    "$work/venv/bin/python" -m pip install -q --upgrade pip &&
    "$work/venv/bin/python" -m pip install -q "${extra[@]}" -r "$pins"
}

# every file of the model at the revision, each held to the Hub's own hash of it (an LFS file's sha256, another's git
# blob id); a file already here and whole is kept
download() {
    mkdir -p "$model" &&
    python3 - "$repo" "$revision" "$model" "$out/files.json" <<'EOF'
import hashlib, json, pathlib, subprocess, sys, urllib.request

repo, rev, into, listing = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3]), pathlib.Path(sys.argv[4])
api = f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true"
with urllib.request.urlopen(api, timeout=120) as answer:
    tree = json.load(answer)
files = [e for e in tree if e.get("type") == "file"]


def whole(path: pathlib.Path, entry: dict) -> bool:
    if not path.is_file() or path.stat().st_size != entry["size"]:
        return False
    if entry.get("lfs"):
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for piece in iter(lambda: f.read(1 << 24), b""):
                digest.update(piece)
        return digest.hexdigest() == entry["lfs"]["oid"]
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == entry["oid"]


kept = []
for entry in sorted(files, key=lambda e: e["path"]):
    path = into / entry["path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if not whole(path, entry):
        url = f"https://huggingface.co/{repo}/resolve/{rev}/{entry['path']}"
        subprocess.run(["curl", "-fsSL", "--retry", "5", "--retry-delay", "10", "-o", str(path), url], check=True)
        if not whole(path, entry):
            sys.exit(f"{entry['path']}: not the file the Hub names")
    print(f"{entry['path']}: {entry['size']} bytes", flush=True)
    kept.append({"path": entry["path"], "bytes": entry["size"],
                 "sha256" if entry.get("lfs") else "git_blob": (entry.get("lfs") or {}).get("oid") or entry["oid"]})
listing.write_text(json.dumps({"repo": repo, "revision": rev, "files": kept}, indent=1) + "\n")
print(f"{len(kept)} file(s), {sum(f['bytes'] for f in kept)} bytes", flush=True)
EOF
}

# the model at BF16 by this tree's converter, as the flow converts an original for its gates (`--plain --outtype
# bf16`): the text part, a draft's layers left out where the converter writes them
convert() {
    if [ "$lab_layout" = 1 ]; then
        # as scripts/nemochonk/gpu_run.sh converts it: the lab's MXFP8 rounding, MXFP4 experts kept, draft left out
        NEMOCHONK_REPORT="$out/convert_report.json" PYTHONPATH="$fork/gguf-py" \
            "$py" "$fork/convert_hf_to_gguf.py" --mistral-format --outtype bf16 --outfile "$gguf" "$model"
        return
    fi
    local no_draft
    no_draft=$("$py" - "$fork" "$model" <<'EOF'
import pathlib, sys
fork, model = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
sys.path.insert(0, str(fork / "gguf-py"))
sys.path.insert(0, str(fork))
import convert_hf_to_gguf as conv
hparams = conv.ModelBase.load_hparams(model, False)
cls = conv.get_model_class(conv.get_model_architecture(hparams, conv.ModelType.TEXT), mmproj=False)
print("--no-mtp" if getattr(cls, "supports_mtp_export", False) else "")
EOF
) || return 2
    echo "the draft's layers: ${no_draft:-the converter writes none for this model}"
    # shellcheck disable=SC2086
    "$py" "$fork/convert_hf_to_gguf.py" "$model" --outtype bf16 --outfile "$gguf" $no_draft
}

# the read-back, on the cards with the engine's settings (on the CPU with GGML_CUDA=OFF)
read_back() {
    rm -f "$result"
    # (the settings are plain NAME=value words, checked above: a step's shell has no arrays of the script's)
    # shellcheck disable=SC2086
    env $serve_env_words LD_LIBRARY_PATH="$bin" "$bin/llama-readback" -m "$gguf" --readback "$sequences" \
        -o "$result" --top 20 -ngl 999 $read_args_words
}

export fork out work jobs summary nvcc GEN GGML_CUDA model gguf sequences result repo revision lab_layout
export -f note build setup_python download convert read_back

if [ -n "$TRIAL_BIN" ]; then
    bin=$(readlink -f "$TRIAL_BIN")
    note build_from "\"$bin (TRIAL_BIN)\""
else
    step build 2400 build || finish '"no build of llama-readback"'
    bin="$work/build/bin"
fi
export bin
if [ -n "$TRIAL_MODEL_DIR" ]; then
    note model_from "\"$TRIAL_MODEL_DIR (TRIAL_MODEL_DIR)\""
else
    step download 5400 download || finish '"no model"'
fi
# A checkpoint in the lab's own layout (params.json, no config.json) is converted as the port's script converts it.
lab_layout=0
if [ -f "$model/params.json" ] && [ ! -f "$model/config.json" ]; then lab_layout=1; fi
note lab_layout "$lab_layout"
export lab_layout
if [ -n "$TRIAL_PYTHON" ]; then
    py=$TRIAL_PYTHON
else
    step python 1200 setup_python || finish '"no python for the converter"'
    py="$work/venv/bin/python"
fi
export py
if [ -n "$TRIAL_GGUF" ]; then
    gguf=$(readlink -f "$TRIAL_GGUF")
    note gguf_from "\"$gguf (TRIAL_GGUF)\""
    export gguf
else
    step convert 3600 convert || finish '"no conversion"'
fi
note gguf_sha256 "\"$(sha256sum "$gguf" | cut -d' ' -f1)\""
note gguf_bytes "$(stat -c %s "$gguf")"
export serve_env_words="${serve_env[*]}" read_args_words="${read_args[*]}"
step read 3600 read_back || finish '"no read-back"'
note readback_sha256 "\"$(sha256sum "$result" | cut -d' ' -f1)\""

# The read set beside the given read-back's own top, position by position: the same ids, and how far apart (the
# divergence of the given from ours, the flow's measure of two read-backs, and the share with the same first token).
note against_given "$(python3 - "$sequences" "$result" <<'EOF'
import json, math, sys
given = json.load(open(sys.argv[1]))["prompts"]
ours = json.load(open(sys.argv[2]))["prompts"]
REST_LEAST = 1e-9


def apart(first, second):
    a, b = dict(map(tuple, first)), dict(map(tuple, second))
    unnamed = max(1.0 - math.fsum(map(math.exp, b.values())), REST_LEAST)
    most = min(min(b.values()), math.log(unnamed))
    d = math.fsum(math.exp(lp) * (lp - b.get(t, most)) for t, lp in a.items())
    rest = 1.0 - math.fsum(map(math.exp, a.values()))
    if rest > REST_LEAST:
        other = 1.0 - math.fsum(math.exp(b.get(t, most)) for t in a)
        d += rest * (math.log(rest) - math.log(max(other, REST_LEAST)))
    return max(d, 0.0), first[0][0] == second[0][0]


if [(p["id"], p["ids"]) for p in given] != [(p["id"], p["ids"]) for p in ours]:
    print(json.dumps({"same_ids": False}))
    sys.exit(0)
if not all(p.get("top") and len(p["top"]) == len(p["ids"]) for p in given):
    print(json.dumps({"same_ids": True, "given_top": False}))
    sys.exit(0)
each = [apart(g["top"][i], o["top"][i]) for g, o in zip(given, ours) for i in range(1, len(g["ids"]))]
print(json.dumps({"same_ids": True, "positions": len(each), "kl": math.fsum(k for k, _ in each) / len(each),
                  "same_top": sum(1 for _, s in each if s) / len(each)}))
EOF
)"
finish true
