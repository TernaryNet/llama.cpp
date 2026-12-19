#!/usr/bin/env python3
"""A tiny rotated ("Hadamard-folded") nemotron_h_moe model in the files the fork's checks read: the writer's side of the
loader's prism.hadamard format for this architecture.

The rotation. A file stores a matrix W (out x in) folded, W_f = W D H: D is the diagonal of +1/-1 signs of the input
width, H the normalized Sylvester-Walsh-Hadamard matrix of block b applied in blocks along the input (b the largest
power of two dividing the width, at most 1,024). Row by row, w_f = H (D w). The graph computes H (D x) for the input of
every listed weight, so W_f (H (D x)) = W x. The loader holds one sign vector per input width: every listed weight of
one input width shares it.

The keys (prism.hadamard.*), as `finish` writes them:
  version 3, transform "normalized-sylvester-walsh-hadamard", axis "input-last-dimension", block_size (the hidden
  width's block), weight_names (the folded matrices, by their GGUF names), block_sizes (u32, one a name),
  sign_mode "explicit", sign_widths (i32, every input width of a listed weight once, ascending), sign_values (i32,
  each +1 or -1: the sign vectors of sign_widths concatenated in that order, each as long as its width).
For nemotron_h_moe the folded kinds are ssm_in, ssm_out, attn_q, attn_k, attn_v, attn_output, the routed experts
ffn_up_exps and ffn_down_exps with their rich tiers (_hi), and the shared expert ffn_up_shexp and ffn_down_shexp. Not
folded: the routers, the convolution, A, D, dt, the norms, the embedding and the head. Nemotron-Cascade-3's widths
and blocks: the hidden 2,688 (block 128: ssm_in, q, k, v, the experts' up, the shared up), ssm_out's and o's 4,096
(1,024), the shared down's 3,712 (128), the experts' down 1,856 (64).

  rot_tiny.py tiny OUT_DIR [--seed 1856] [--controls]
      the tiny model of scripts/nemotron1856/make_tiny.py (5 layers MEM*E, hidden 640, d_inner 512, attention 4 x 64,
      8 routed experts of 1,856 in T3G128S8 / U9G128S8, the shared expert 512) with every folded kind drawn in the
      rotated basis, so that the stored formats and U27_1 hold the folded values exactly, and the plain model is
      their unfold. Input widths 640, 512, 256 and 1,856: blocks of 128, 512, 256 and 64. It converts the two
      checkpoints with scripts/nemotron1856/convert_tiny.py (the fork's own converter) and writes:
        plain-f32.gguf     the model unrotated, F32, no keys
        folded-f32.gguf    the folded weights in F32, with the keys
        folded-packed.gguf the folded weights packed (the experts in T3_6 / U9_3 by the converter's tight packing,
                           the other kinds in U27_1), with the keys
        latent-f32.gguf, latent-packed.gguf  the folded values read as plain weights (no keys): their difference is
                           what the packed products alone change (the floor)
        controls/<kind>-f32.gguf, controls/<kind>-packed.gguf (--controls): one kind (with its _hi tier) left out
                           of the keys, still stored rotated, so that the logits must change
        ids.json           three sequences of token ids; manifest.json: the kinds, blocks, keys and sha256 of every file
  rot_tiny.py keys [--no-tiers] [--seed N]
      the keys of a rotated Nemotron-Cascade-3 file (52 layers by the pattern of its config), as JSON: the names
      (each E layer's routed stacks with their rich tier _hi, which a layer whose experts are all ternary does not
      have: --no-tiers), their blocks, the sign widths with each sign vector summarised (offset, count of -1), and
      the check of the rules above (problems)
  rot_tiny.py show FILE.gguf
      a file's prism.hadamard keys, summarised the same way, and the check that the file keeps the rules
  rot_tiny.py finish IN.gguf OUT.gguf --signs SIGNS.json [--keys] [--u27] [--leave-out KIND]
      one converted file to one of the above: the keys added (--keys), the non-expert folded kinds packed in U27_1
      from F32 values that type holds exactly (--u27)

Needs numpy, safetensors, torch (the converter) and the fork's gguf-py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gguf-py"))
sys.path.insert(0, str(ROOT / "scripts" / "nemotron1856"))
import gguf  # noqa: E402
from gguf import quants  # noqa: E402

Q = gguf.GGMLQuantizationType
# the folded kinds, by their GGUF name inside a block; the experts' rich tier (_hi) follows its kind
KINDS = ("ssm_in", "ssm_out", "attn_q", "attn_k", "attn_v", "attn_output", "ffn_up_exps", "ffn_down_exps",
         "ffn_up_shexp", "ffn_down_shexp")
EXPERT_KINDS = ("ffn_up_exps", "ffn_down_exps")
# the checkpoint's names of the non-expert folded kinds (backbone.layers.N.mixer.<suffix>)
HF_KIND = {
    "in_proj.weight": "ssm_in", "out_proj.weight": "ssm_out",
    "q_proj.weight": "attn_q", "k_proj.weight": "attn_k", "v_proj.weight": "attn_v", "o_proj.weight": "attn_output",
    "shared_experts.up_proj.weight": "ffn_up_shexp", "shared_experts.down_proj.weight": "ffn_down_shexp",
}
HF_EXPERT = re.compile(r"^backbone\.layers\.\d+\.mixer\.experts\.\d+\.(up|down)_proj\.weight$")
# make_tiny.py draws the attention at a standard deviation of 0.02, where its scores are nearly uniform and its output
# small beside the embedding's: a q or k projection read without its transform then moves the logits less than the
# packed products' own rounding, and its control could not be told from it. Scaled up, every kind reaches the logits.
ATTN_SCALE = {"q_proj.weight": 5.0, "k_proj.weight": 5.0, "v_proj.weight": 3.0, "o_proj.weight": 3.0}


def block_of(width: int) -> int:
    """The largest power of two dividing the width, at most 1,024."""
    return min(width & -width, 1024)


def make_signs(widths: list[int], seed: int) -> dict[int, np.ndarray]:
    """One +1/-1 vector per width. The build's own signs replace these; any vector of +1/-1 is valid."""
    out = {}
    for w in widths:
        rng = np.random.default_rng([seed, w])
        out[w] = np.where(rng.integers(0, 2, size=w) == 1, 1, -1).astype(np.int32)
    return out


def block_wht(x: np.ndarray, b: int) -> np.ndarray:
    """The normalized block Walsh-Hadamard transform of every row of x (float64), blocks of b along the last axis."""
    y = x.astype(np.float64).reshape(*x.shape[:-1], x.shape[-1] // b, b).copy()
    h = 1
    while h < b:
        y = y.reshape(*y.shape[:-1], b // (2 * h), 2, h)
        a, c = y[..., 0, :].copy(), y[..., 1, :].copy()
        y[..., 0, :], y[..., 1, :] = a + c, a - c
        y = y.reshape(*y.shape[:-3], b)
        h *= 2
    return (y / np.sqrt(b)).reshape(x.shape)


def unfold_rows(wf: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """w = D (H w_f), row by row: the plain matrix of a folded one (H is its own inverse)."""
    return (block_wht(wf, block_of(wf.shape[-1])) * signs).astype(np.float32)


def fold_rows(w: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """w_f = H (D w), row by row: what a packer stores."""
    return block_wht(w.astype(np.float64) * signs, block_of(w.shape[-1])).astype(np.float32)


def u27_exact(x: np.ndarray) -> np.ndarray:
    """x moved onto U27_1's values (quantised and decoded), checked to quantise to the same bytes again."""
    q = quants.quantize(x.astype(np.float32), Q.U27_1)
    y = quants.dequantize(q, Q.U27_1).astype(np.float32)
    if not np.array_equal(quants.quantize(y, Q.U27_1), q):
        raise RuntimeError("U27_1 does not hold its own decoded values exactly")
    return y


def kind_of(name: str) -> tuple[str, bool] | None:
    """(kind, is the rich tier) of a GGUF tensor name, or None if it is not a folded kind."""
    m = re.match(r"^blk\.\d+\.([a-z_]+?)(_hi)?\.weight$", name)
    if m is None or m.group(1) not in KINDS:
        return None
    return m.group(1), m.group(2) is not None


def keys_for(tensors: list[tuple[str, int]], signs: dict[int, np.ndarray], hidden: int, leave_out: str = "") -> dict:
    """The prism.hadamard keys of a file holding these tensors ({name, input width}); leave_out names a kind (with its
    rich tier) that stays rotated in the file but is not listed (a control)."""
    names, blocks, widths = [], [], set()
    for name, width in tensors:
        k = kind_of(name)
        if k is None or k[0] == leave_out:
            continue
        names.append(name)
        blocks.append(block_of(width))
        widths.add(width)
    widths = sorted(widths)
    return {
        "prism.hadamard.version": 3,
        "prism.hadamard.transform": "normalized-sylvester-walsh-hadamard",
        "prism.hadamard.axis": "input-last-dimension",
        "prism.hadamard.block_size": block_of(hidden),
        "prism.hadamard.weight_names": names,
        "prism.hadamard.block_sizes": blocks,
        "prism.hadamard.sign_mode": "explicit",
        "prism.hadamard.sign_widths": widths,
        "prism.hadamard.sign_values": np.concatenate([signs[w] for w in widths]).tolist(),
    }


def add_keys(w: gguf.GGUFWriter, keys: dict) -> None:
    T = gguf.GGUFValueType
    for k, v in keys.items():
        if k in ("prism.hadamard.version", "prism.hadamard.block_size"):
            w.add_uint32(k, v)
        elif isinstance(v, str):
            w.add_string(k, v)
        elif k == "prism.hadamard.weight_names":
            w.add_key_value(k, v, T.ARRAY, T.STRING)
        elif k == "prism.hadamard.block_sizes":
            w.add_key_value(k, v, T.ARRAY, T.UINT32)
        else:
            w.add_key_value(k, v, T.ARRAY, T.INT32)


def summarise(keys: dict) -> dict:
    out = {k: v for k, v in keys.items() if k != "prism.hadamard.sign_values"}
    out["prism.hadamard.weight_names"] = len(keys["prism.hadamard.weight_names"])
    off, neg = 0, {}
    for w in keys["prism.hadamard.sign_widths"]:
        neg[str(w)] = int(sum(1 for s in keys["prism.hadamard.sign_values"][off:off + w] if s < 0))
        off += w
    out["negative_signs_by_width"] = neg
    return out


def finish(src: Path, dst: Path, signs: dict[int, np.ndarray], with_keys: bool, u27: bool, leave_out: str) -> dict:
    """A converted file to the file family's form; returns its keys (or {})."""
    r = gguf.GGUFReader(src)
    arch = r.get_field(gguf.Keys.General.ARCHITECTURE).contents()
    hidden = int(r.get_field(f"{arch}.embedding_length").contents())
    w = gguf.GGUFWriter(dst, arch)
    for field in r.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        vt = field.types[0]
        st = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        w.add_key_value(field.name, field.contents(), vt, sub_type=st)
    # the input width of a tensor is its first dimension (ne0)
    widths = [(t.name, int(t.shape[0])) for t in r.tensors]
    keys = keys_for(widths, signs, hidden, leave_out) if with_keys else {}
    if keys:
        add_keys(w, keys)
    for t in r.tensors:
        k = kind_of(t.name)
        if u27 and k is not None and k[0] not in EXPERT_KINDS:
            if t.tensor_type != Q.F32:
                raise RuntimeError(f"{t.name}: expected F32 from the converter, got {t.tensor_type.name}")
            x = np.asarray(t.data, dtype=np.float32)
            q = quants.quantize(x, Q.U27_1)
            if not np.array_equal(quants.dequantize(q, Q.U27_1).astype(np.float32).view(np.uint32), x.view(np.uint32)):
                raise RuntimeError(f"{t.name}: its F32 values are not U27_1 values: the checkpoint was not drawn so")
            w.add_tensor(t.name, q, raw_dtype=Q.U27_1)
        else:
            w.add_tensor(t.name, np.asarray(t.data), raw_dtype=t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return keys


# Nemotron-Cascade-3-30B-A3B (config.json at 69f8b672): the layer pattern, and each folded kind's input width
CASCADE_PATTERN = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
CASCADE_WIDTH = {"ssm_in": 2688, "ssm_out": 4096, "attn_q": 2688, "attn_k": 2688, "attn_v": 2688, "attn_output": 4096,
                 "ffn_up_exps": 2688, "ffn_down_exps": 1856, "ffn_up_shexp": 2688, "ffn_down_shexp": 3712}
LAYER_KINDS = {"M": ("ssm_in", "ssm_out"), "*": ("attn_q", "attn_k", "attn_v", "attn_output"),
               "E": ("ffn_up_exps", "ffn_down_exps", "ffn_up_shexp", "ffn_down_shexp")}


def cascade_tensors(tiers: bool) -> list[tuple[str, int]]:
    """(name, input width) of every folded matrix of a rotated Nemotron-Cascade-3 file, in layer order."""
    out = []
    for il, c in enumerate(CASCADE_PATTERN):
        for kind in LAYER_KINDS[c]:
            out.append((f"blk.{il}.{kind}.weight", CASCADE_WIDTH[kind]))
            if tiers and kind in EXPERT_KINDS:
                out.append((f"blk.{il}.{kind}_hi.weight", CASCADE_WIDTH[kind]))
    return out


def check_keys(keys: dict, widths: dict[str, int]) -> list[str]:
    """The rules of the docstring, on a file's keys and the input widths of its tensors; returns the problems."""
    problems = []
    names = keys.get("prism.hadamard.weight_names", [])
    blocks = keys.get("prism.hadamard.block_sizes", [])
    if keys.get("prism.hadamard.version") != 3:
        problems.append("version is not 3")
    if len(names) != len(blocks):
        problems.append("weight_names and block_sizes differ in length")
    seen = set()
    for name, b in zip(names, blocks):
        if name not in widths:
            problems.append(f"{name}: no such tensor")
            continue
        if kind_of(name) is None:
            problems.append(f"{name}: not a folded kind of nemotron_h_moe")
        if b != block_of(widths[name]):
            problems.append(f"{name}: block {b}, the largest power of two dividing {widths[name]} (at most 1024) is "
                            f"{block_of(widths[name])}")
        seen.add(widths[name])
    sw = keys.get("prism.hadamard.sign_widths", [])
    if sw != sorted(seen):
        problems.append(f"sign_widths {sw} are not the listed input widths {sorted(seen)}")
    sv = keys.get("prism.hadamard.sign_values", [])
    if len(sv) != sum(sw) or any(v not in (1, -1) for v in sv):
        problems.append("sign_values are not one +1/-1 vector per sign width, concatenated")
    return problems


def cmd_keys(tiers: bool, seed: int) -> None:
    tensors = cascade_tensors(tiers)
    signs = make_signs(sorted({w for _, w in tensors}), seed)
    keys = keys_for(tensors, signs, 2688)
    out = summarise(keys)
    out["blocks_by_width"] = {str(w): block_of(w) for w in keys["prism.hadamard.sign_widths"]}
    out["weight_names_list"] = keys["prism.hadamard.weight_names"]
    out["problems"] = check_keys(keys, dict(tensors))
    sys.stdout.write(json.dumps(out, indent=1) + "\n")


def cmd_show(path: Path) -> None:
    r = gguf.GGUFReader(path)
    keys = {f.name: f.contents() for f in r.fields.values() if f.name.startswith("prism.hadamard.")}
    widths = {t.name: int(t.shape[0]) for t in r.tensors}
    out = summarise(keys) if keys else {}
    out["problems"] = check_keys(keys, widths) if keys else ["no prism.hadamard keys"]
    sys.stdout.write(json.dumps(out, indent=1) + "\n")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_checkpoints(out: Path, seed: int) -> dict[int, np.ndarray]:
    """The base checkpoint of make_tiny.py, then its folded (rotated basis) and plain (unfolded) twins."""
    import make_tiny
    from safetensors.numpy import load_file, save_file

    base = out / "ckpt_base"
    argv, sys.argv = sys.argv, ["make_tiny.py", str(base), "--seed", str(seed)]
    try:
        if make_tiny.main() != 0:
            raise RuntimeError("make_tiny.py failed")
    finally:
        sys.argv = argv
    t = load_file(str(base / "model.safetensors"))
    folded, plain = dict(t), dict(t)
    widths = set()
    for name, x in t.items():
        suffix = name.split(".mixer.", 1)[-1] if ".mixer." in name else ""
        if suffix in HF_KIND or HF_EXPERT.match(name):
            widths.add(int(x.shape[-1]))
    signs = make_signs(sorted(widths), seed)
    for name, x in t.items():
        suffix = name.split(".mixer.", 1)[-1] if ".mixer." in name else ""
        if suffix in HF_KIND:
            # the draft moved onto U27_1's values: the folded weight, which the packed file holds exactly
            folded[name] = u27_exact(x * ATTN_SCALE.get(suffix, 1.0))
        elif HF_EXPERT.match(name):
            # the stored values of make_tiny.py (T3G128S8 / U9G128S8) are the folded weights
            folded[name] = x
        else:
            continue
        plain[name] = unfold_rows(folded[name], signs[int(x.shape[-1])])
        back = fold_rows(plain[name], signs[int(x.shape[-1])])
        err = float(np.max(np.abs(back - folded[name])))
        if err > 1e-5 * float(np.max(np.abs(folded[name]))):
            raise RuntimeError(f"{name}: fold(unfold(w)) differs from w by {err}")
    for which, tensors in (("ckpt_folded", folded), ("ckpt_plain", plain)):
        d = out / which
        d.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(d / "model.safetensors"), metadata={"format": "pt"})
        shutil.copy(base / "config.json", d / "config.json")
    # the tight packing reads the stored codes, which are the folded experts'
    shutil.copy(base / "tight.npz", out / "ckpt_folded" / "tight.npz")
    return signs


def cmd_tiny(out: Path, seed: int, controls: bool) -> None:
    out.mkdir(parents=True, exist_ok=True)
    signs = make_checkpoints(out, seed)
    (out / "signs.json").write_text(json.dumps({str(w): s.tolist() for w, s in signs.items()}) + "\n")
    conv = ROOT / "scripts" / "nemotron1856" / "convert_tiny.py"
    raw = out / "converted"
    raw.mkdir(exist_ok=True)
    for name, ckpt, packed in (("plain", "ckpt_plain", False), ("folded", "ckpt_folded", False),
                               ("folded-packed", "ckpt_folded", True)):
        args = [sys.executable, str(conv), str(out / ckpt), str(raw / f"{name}.gguf")]
        if packed:
            args += ["--packed", "--report", str(raw / "packed_report.json")]
        subprocess.run(args, check=True, stdout=subprocess.DEVNULL)
    files = {
        "plain-f32.gguf": ("plain", False, False),
        "folded-f32.gguf": ("folded", True, False),
        "folded-packed.gguf": ("folded-packed", True, True),
        "latent-f32.gguf": ("folded", False, False),
        "latent-packed.gguf": ("folded-packed", False, True),
    }
    if controls:
        (out / "controls").mkdir(exist_ok=True)
        for kind in KINDS:
            files[f"controls/{kind}-f32.gguf"] = ("folded", True, False, kind)
            files[f"controls/{kind}-packed.gguf"] = ("folded-packed", True, True, kind)
    keys = {}
    for rel, spec in files.items():
        src, with_keys, u27 = spec[0], spec[1], spec[2]
        leave_out = spec[3] if len(spec) > 3 else ""
        k = finish(raw / f"{src}.gguf", out / rel, signs, with_keys, u27, leave_out)
        if rel == "folded-packed.gguf":
            keys = k
    rng = np.random.default_rng(seed + 1)
    vocab = 512
    prompts = [{"id": f"s{n}", "ids": rng.integers(0, vocab, size=n).tolist()} for n in (40, 100, 200)]
    (out / "ids.json").write_text(json.dumps({"prompts": prompts}) + "\n")
    manifest = {
        "arch": "nemotron_h_moe",
        "seed": seed,
        "kinds": list(KINDS),
        "blocks": {str(w): block_of(w) for w in signs},
        "keys": summarise(keys),
        "files": {rel: {"keys": spec[1], "packed": spec[2], "sha256": sha256(out / rel)} for rel, spec in files.items()},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    shutil.rmtree(raw)
    sys.stdout.write(json.dumps({"out": str(out), "files": len(files), "names": len(keys["prism.hadamard.weight_names"])}) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("tiny")
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=1856)
    p.add_argument("--controls", action="store_true")
    p = sub.add_parser("keys")
    p.add_argument("--no-tiers", action="store_true")
    p.add_argument("--seed", type=int, default=1856)
    p = sub.add_parser("show")
    p.add_argument("file", type=Path)
    p = sub.add_parser("finish")
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("--signs", type=Path, required=True)
    p.add_argument("--keys", action="store_true")
    p.add_argument("--u27", action="store_true")
    p.add_argument("--leave-out", default="")
    a = ap.parse_args()
    if a.cmd == "tiny":
        cmd_tiny(a.out, a.seed, a.controls)
    elif a.cmd == "keys":
        cmd_keys(not a.no_tiers, a.seed)
    elif a.cmd == "show":
        cmd_show(a.file)
    else:
        signs = {int(w): np.asarray(v, dtype=np.int32) for w, v in json.loads(a.signs.read_text()).items()}
        keys = finish(a.src, a.dst, signs, a.keys, a.u27, a.leave_out)
        sys.stdout.write(json.dumps(summarise(keys) if keys else {}) + "\n")


if __name__ == "__main__":
    main()
