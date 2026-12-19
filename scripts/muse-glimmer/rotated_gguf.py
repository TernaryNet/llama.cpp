#!/usr/bin/env python3
"""Rotated ("Hadamard-folded") muse-glimmer GGUFs: the keys a file of this architecture carries, and the tiny model of
the fork's checks. This script is the writer's side of the loader's prism.hadamard format for muse-glimmer: a packer
writes what `keys` prints, laid out as `write_model` writes it.

The rotation. A file stores a matrix W (out x in) folded, W_f = W D H: D is the diagonal of +1/-1 signs of the input
width, H the normalized Sylvester-Walsh-Hadamard matrix of block b applied in blocks along the input (b the largest
power of two dividing the width, at most 1,024). Row by row, w_f = H (D w): the signs first, then the transform of
each block, scaled by 1/sqrt(b). The graph computes H (D x) for the input of every listed weight, so W_f (H (D x)) =
W x. The token table is stored the same way, row by row (z = H (D e)), and listed as a rotated table: the graph
restores e = D (H z) after the lookup, before its weightless RMS norm. The loader holds one sign vector per input
width: every listed weight and the table of one input width share it.

The keys (prism.hadamard.*), as write_model writes them:
  version               3: a block size per weight
  transform             "normalized-sylvester-walsh-hadamard"
  axis                  "input-last-dimension"
  block_size            the default block, the hidden width's (512 for Muse Glimmer 1.5 30B)
  weight_names          the folded matrices: blk.N.attn_q / attn_k / attn_v / attn_gate / attn_output / ffn_gate /
                        ffn_up / ffn_down .weight for every layer N, then output.weight
  block_sizes           u32, one per weight_names entry: its block, written out (0 would mean block_size)
  inverse_weight_names  ["token_embd.weight"]: the rotated table
  inverse_block_sizes   u32: its block
  sign_mode             "explicit"
  sign_widths           i32: every input width of a listed weight or of the table, once, ascending
  sign_values           i32, each +1 or -1: the sign vectors of sign_widths concatenated in that order, each as long as
                        its width; the build's own signs (they are part of its weights)
Not written: tied_output (version 2 alone, a tied head; this head is untied), gdn_v_grouped (no GDN layers). The
packed types and the stored formats are the build's choice; the loader reads any type. The tiny model stores the
types of the first build: P5_1 for the MLP, T3_2 for attn_q / attn_k / attn_v / attn_gate, U27_1 for attn_output,
the head and the table.

  rotated_gguf.py keys [--geometry glimmer-30b|tiny] [--seed N]
      the keys of a file of that geometry as JSON, the sign vectors summarised (width, offset, count of -1)
  rotated_gguf.py show FILE.gguf
      the prism.hadamard keys of a file, summarised the same way, and the check that the file keeps the rules above
  rotated_gguf.py tiny OUT_DIR [--seed N] [--controls]
      one tiny muse-glimmer model (4 layers, the 4th global and the others windowed with a window of 16, hidden width
      1,536 in blocks of 512, attention width 1,024 in one block of 1,024, MLP width 2,560), its weights drawn in the
      rotated basis and quantized, so that the packed types hold them exactly:
        plain-f32.gguf     the model unrotated, F32 (W = W_f H D, e = D (H z)), no prism.hadamard keys
        folded-f32.gguf    the folded weights and the rotated table as stored, in F32, with the keys
        folded-packed.gguf the same in the packed types, with the keys
        latent-f32.gguf, latent-packed.gguf  the folded values read as plain weights (no keys): a different model,
                           whose two files measure what the packed types' products alone change (the floor)
        controls/<kind>-f32.gguf, controls/<kind>-packed.gguf (--controls): one kind left out of the keys, still
                           stored rotated, so that the logits must change
        ids.json           a read-back input: three sequences of token ids, each longer than the window
        manifest.json      geometry, files, the keys written, sha256 of every file

Needs numpy and the fork's gguf-py (PYTHONPATH=<fork>/gguf-py).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
import gguf  # noqa: E402
from gguf import quants  # noqa: E402

ARCH = "muse-glimmer"
Q = gguf.GGMLQuantizationType


@dataclasses.dataclass(frozen=True)
class Geometry:
    n_vocab: int
    n_ctx: int
    n_embd: int
    n_layer: int
    n_head: int
    n_head_kv: int
    head_dim: int
    n_ff: int
    window: int
    rope_base: float = 50000.0
    rms_eps: float = 1e-6
    softcap: float = 20.0
    logit_scale: float = 0.19612

    def is_swa(self, il: int) -> bool:
        # layers 3, 7, 11, ... global, the others windowed (layer_types of the checkpoint)
        return (il + 1) % 4 != 0


GEOMETRIES = {
    "glimmer-30b": Geometry(n_vocab=202048, n_ctx=262144, n_embd=6656, n_layer=52, n_head=32, n_head_kv=2,
                            head_dim=128, n_ff=19968, window=2048),
    "tiny": Geometry(n_vocab=512, n_ctx=512, n_embd=1536, n_layer=4, n_head=8, n_head_kv=2, head_dim=128,
                     n_ff=2560, window=16),
}

LAYER_KINDS = ("attn_q", "attn_k", "attn_v", "attn_gate", "attn_output", "ffn_gate", "ffn_up", "ffn_down")
KINDS = LAYER_KINDS + ("output", "token_embd")

# the first build's packed type of each kind
PACKED = {
    "attn_q": Q.T3_2, "attn_k": Q.T3_2, "attn_v": Q.T3_2, "attn_gate": Q.T3_2,
    "attn_output": Q.U27_1,
    "ffn_gate": Q.P5_1, "ffn_up": Q.P5_1, "ffn_down": Q.P5_1,
    "output": Q.U27_1, "token_embd": Q.U27_1,
}


def block_of(width: int) -> int:
    """The largest power of two dividing the width, at most 1,024."""
    return min(width & -width, 1024)


def shape_of(g: Geometry, kind: str) -> tuple[int, int]:
    """(out, in) of a kind: rows, then the input width."""
    q = g.n_head * g.head_dim
    kv = g.n_head_kv * g.head_dim
    return {
        "attn_q": (q, g.n_embd), "attn_k": (kv, g.n_embd), "attn_v": (kv, g.n_embd), "attn_gate": (q, g.n_embd),
        "attn_output": (g.n_embd, q),
        "ffn_gate": (g.n_ff, g.n_embd), "ffn_up": (g.n_ff, g.n_embd), "ffn_down": (g.n_embd, g.n_ff),
        "output": (g.n_vocab, g.n_embd), "token_embd": (g.n_vocab, g.n_embd),
    }[kind]


def tensor_name(kind: str, il: int | None) -> str:
    return f"{kind}.weight" if il is None else f"blk.{il}.{kind}.weight"


def folded_tensors(g: Geometry) -> list[tuple[str, str]]:
    """(name, kind) of every rotated tensor, in the order of the keys: the layers' matrices, the head, the table."""
    out = [(tensor_name(k, il), k) for il in range(g.n_layer) for k in LAYER_KINDS]
    return out + [("output.weight", "output"), ("token_embd.weight", "token_embd")]


def make_signs(widths: list[int], seed: int) -> dict[int, np.ndarray]:
    """One +1/-1 vector per width. The build's own signs replace these; any vector of +1/-1 is valid."""
    out = {}
    for w in widths:
        rng = np.random.default_rng([seed, w])
        out[w] = np.where(rng.integers(0, 2, size=w) == 1, 1, -1).astype(np.int32)
    return out


def hadamard_keys(g: Geometry, signs: dict[int, np.ndarray], leave_out: str = "") -> dict:
    """Every prism.hadamard key of a file of geometry g, as write_model writes it. leave_out names a kind that stays
    rotated in the file but is not listed (a control)."""
    names, blocks, inv_names, inv_blocks = [], [], [], []
    for name, kind in folded_tensors(g):
        if kind == leave_out:
            continue
        b = block_of(shape_of(g, kind)[1])
        if kind == "token_embd":
            inv_names.append(name)
            inv_blocks.append(b)
        else:
            names.append(name)
            blocks.append(b)
    widths = sorted({shape_of(g, k)[1] for k in KINDS})
    keys = {
        "prism.hadamard.version": 3,
        "prism.hadamard.transform": "normalized-sylvester-walsh-hadamard",
        "prism.hadamard.axis": "input-last-dimension",
        "prism.hadamard.block_size": block_of(g.n_embd),
        "prism.hadamard.weight_names": names,
        "prism.hadamard.block_sizes": blocks,
        "prism.hadamard.sign_mode": "explicit",
        "prism.hadamard.sign_widths": widths,
        "prism.hadamard.sign_values": np.concatenate([signs[w] for w in widths]).tolist(),
    }
    if inv_names:
        keys["prism.hadamard.inverse_weight_names"] = inv_names
        keys["prism.hadamard.inverse_block_sizes"] = inv_blocks
    return keys


def write_keys(w: gguf.GGUFWriter, keys: dict) -> None:
    T = gguf.GGUFValueType
    for k, v in keys.items():
        if k in ("prism.hadamard.version", "prism.hadamard.block_size"):
            w.add_uint32(k, v)
        elif isinstance(v, str):
            w.add_string(k, v)
        elif k in ("prism.hadamard.weight_names", "prism.hadamard.inverse_weight_names"):
            w.add_key_value(k, v, T.ARRAY, T.STRING)
        elif k in ("prism.hadamard.block_sizes", "prism.hadamard.inverse_block_sizes"):
            w.add_key_value(k, v, T.ARRAY, T.UINT32)
        elif k in ("prism.hadamard.sign_widths", "prism.hadamard.sign_values"):
            w.add_key_value(k, v, T.ARRAY, T.INT32)
        else:
            raise ValueError(k)


def summarise(keys: dict) -> dict:
    """The keys with the sign values replaced by where each width's vector sits and its count of -1."""
    out = {k: v for k, v in keys.items() if k != "prism.hadamard.sign_values"}
    vals = keys.get("prism.hadamard.sign_values", [])
    off, layout = 0, []
    for w in keys.get("prism.hadamard.sign_widths", []):
        v = vals[off:off + w]
        layout.append({"width": w, "offset": off, "count": len(v), "minus_ones": int(sum(1 for x in v if x == -1))})
        off += w
    out["prism.hadamard.sign_values"] = {"total": len(vals), "per_width": layout}
    for k in ("prism.hadamard.weight_names", "prism.hadamard.block_sizes"):
        if k in out and len(out[k]) > 24:
            out[k] = {"count": len(out[k]), "first": out[k][:9], "last": out[k][-9:]}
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


def unfold_rows(zf: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """w = D (H w_f), row by row: the plain matrix (or table row) of a folded one (H is its own inverse)."""
    return (block_wht(zf, block_of(zf.shape[-1])) * signs).astype(np.float32)


def fold_rows(w: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """w_f = H (D w), row by row: what a packer stores."""
    return block_wht(w.astype(np.float64) * signs, block_of(w.shape[-1])).astype(np.float32)


def add_hparams(w: gguf.GGUFWriter, g: Geometry) -> None:
    w.add_context_length(g.n_ctx)
    w.add_embedding_length(g.n_embd)
    w.add_block_count(g.n_layer)
    w.add_feed_forward_length(g.n_ff)
    w.add_head_count(g.n_head)
    w.add_head_count_kv(g.n_head_kv)
    w.add_key_length(g.head_dim)
    w.add_value_length(g.head_dim)
    w.add_rope_freq_base(g.rope_base)
    w.add_layer_norm_rms_eps(g.rms_eps)
    w.add_sliding_window(g.window)
    w.add_sliding_window_pattern([g.is_swa(il) for il in range(g.n_layer)])
    w.add_final_logit_softcapping(g.softcap)
    w.add_logit_scale(g.logit_scale)
    w.add_vocab_size(g.n_vocab)
    # the fork's test tokenizer: ids only (the read-back reads token ids)
    w.add_tokenizer_model("test")
    w.add_token_list([f"tok_{i}" for i in range(g.n_vocab)])
    w.add_token_scores([0.0] * g.n_vocab)


def draw_model(g: Geometry, seed: int) -> dict:
    """The tiny model: every rotated tensor drawn in the rotated basis and quantized to its packed type (bytes and the
    exact values they hold), and the other tensors (norms) in F32."""
    rng = np.random.default_rng(seed)
    m = {"packed": {}, "folded": {}, "plain_other": {}}
    for name, kind in folded_tensors(g):
        rows, cols = shape_of(g, kind)
        # inputs of unit RMS give outputs of unit RMS; the head a little larger, so that the logits are not flat
        std = (4.0 if kind == "output" else 1.0) / np.sqrt(cols)
        if kind == "token_embd":
            std = 1.0
        x = (rng.standard_normal((rows, cols)) * std).astype(np.float32)
        qt = PACKED[kind]
        b = quants.quantize(x, qt)
        v = quants.dequantize(b, qt).astype(np.float32)
        # the type holds the values exactly: they quantize back to the same bytes
        if not np.array_equal(quants.quantize(v, qt), b):
            raise RuntimeError(f"{name}: {qt.name} does not hold its own values")
        m["packed"][name] = (b, qt)
        m["folded"][name] = v
    for il in range(g.n_layer):
        for kind in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"):
            m["plain_other"][f"blk.{il}.{kind}.weight"] = (1.0 + 0.1 * rng.standard_normal(g.n_embd)).astype(np.float32)
        # the converter's q_norm holds qk_scale_factor, k_norm ones
        m["plain_other"][f"blk.{il}.attn_q_norm.weight"] = np.full(g.head_dim, 1.5, dtype=np.float32)
        m["plain_other"][f"blk.{il}.attn_k_norm.weight"] = np.ones(g.head_dim, dtype=np.float32)
    m["plain_other"]["output_norm.weight"] = (1.0 + 0.1 * rng.standard_normal(g.n_embd)).astype(np.float32)
    return m


def write_model(path: Path, g: Geometry, m: dict, signs: dict[int, np.ndarray], mode: str, keys: dict | None) -> None:
    """mode: plain (unrotated F32), f32 (the stored values in F32) or packed (the stored bytes); keys: the
    prism.hadamard keys, or None for a file without them."""
    w = gguf.GGUFWriter(str(path), ARCH)
    add_hparams(w, g)
    if keys is not None:
        write_keys(w, keys)
    for name, kind in folded_tensors(g):
        if mode == "packed":
            b, qt = m["packed"][name]
            w.add_tensor(name, b, raw_dtype=qt)
        elif mode == "f32":
            w.add_tensor(name, m["folded"][name])
        else:
            w.add_tensor(name, unfold_rows(m["folded"][name], signs[shape_of(g, kind)[1]]))
    for name, v in m["plain_other"].items():
        w.add_tensor(name, v)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_tiny(out: Path, seed: int, controls: bool) -> None:
    g = GEOMETRIES["tiny"]
    out.mkdir(parents=True, exist_ok=True)
    widths = sorted({shape_of(g, k)[1] for k in KINDS})
    signs = make_signs(widths, seed)
    m = draw_model(g, seed)
    # the fold and the unfold are inverses (float64): what a packer computes from plain weights
    for name, kind in folded_tensors(g)[:3] + folded_tensors(g)[-2:]:
        s = signs[shape_of(g, kind)[1]]
        back = fold_rows(unfold_rows(m["folded"][name], s), s)
        err = float(np.max(np.abs(back - m["folded"][name])))
        if err > 1e-5 * float(np.max(np.abs(m["folded"][name]))):
            raise RuntimeError(f"{name}: fold(unfold(w)) differs from w by {err}")
    keys = hadamard_keys(g, signs)
    files = {
        "plain-f32.gguf": ("plain", None),
        "folded-f32.gguf": ("f32", keys),
        "folded-packed.gguf": ("packed", keys),
        "latent-f32.gguf": ("f32", None),
        "latent-packed.gguf": ("packed", None),
    }
    if controls:
        (out / "controls").mkdir(exist_ok=True)
        for kind in KINDS:
            files[f"controls/{kind}-f32.gguf"] = ("f32", hadamard_keys(g, signs, leave_out=kind))
            files[f"controls/{kind}-packed.gguf"] = ("packed", hadamard_keys(g, signs, leave_out=kind))
    for rel, (mode, k) in files.items():
        write_model(out / rel, g, m, signs, mode, k)
    # read-back input: sequences longer than the window, ids drawn at random
    rng = np.random.default_rng(seed + 1)
    prompts = [{"id": f"s{n}", "ids": rng.integers(0, g.n_vocab, size=n).tolist()} for n in (40, 100, 200)]
    (out / "ids.json").write_text(json.dumps({"prompts": prompts}) + "\n")
    manifest = {
        "geometry": dataclasses.asdict(g),
        "seed": seed,
        "packed_types": {k: PACKED[k].name for k in KINDS},
        "blocks": {str(w): block_of(w) for w in widths},
        "keys": summarise(keys),
        "files": {rel: {"mode": mode, "keys": k is not None, "sha256": sha256(out / rel)} for rel, (mode, k) in files.items()},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    sys.stdout.write(json.dumps({"out": str(out), "files": len(files)}) + "\n")


def check_keys(keys: dict, tensors: dict[str, tuple[int, ...]]) -> list[str]:
    """The rules of the docstring, on a file's keys and tensor shapes ({name: (in, out)}); returns the problems."""
    bad = []
    need = {
        "prism.hadamard.version": 3, "prism.hadamard.transform": "normalized-sylvester-walsh-hadamard",
        "prism.hadamard.axis": "input-last-dimension", "prism.hadamard.sign_mode": "explicit",
    }
    for k, v in need.items():
        if keys.get(k) != v:
            bad.append(f"{k} is {keys.get(k)!r}, not {v!r}")
    names = keys.get("prism.hadamard.weight_names", [])
    blocks = keys.get("prism.hadamard.block_sizes", [])
    inv = keys.get("prism.hadamard.inverse_weight_names", [])
    inv_blocks = keys.get("prism.hadamard.inverse_block_sizes", [])
    if len(blocks) != len(names) or len(inv_blocks) != len(inv):
        bad.append("a block size list is not as long as its names")
    if inv not in ([], ["token_embd.weight"]):
        bad.append(f"rotated tables {inv}: only token_embd.weight is one")
    widths = keys.get("prism.hadamard.sign_widths", [])
    if sum(widths) != len(keys.get("prism.hadamard.sign_values", [])):
        bad.append("sign_values is not as long as the sign widths together")
    if any(v not in (1, -1) for v in keys.get("prism.hadamard.sign_values", [])):
        bad.append("a sign value is not +1 or -1")
    default = keys.get("prism.hadamard.block_size", 0)
    for name, b in list(zip(names, blocks)) + list(zip(inv, inv_blocks)):
        b = b or default
        if name not in tensors:
            bad.append(f"{name} is listed and not in the file")
            continue
        width = tensors[name][0]
        if b != block_of(width):
            bad.append(f"{name}: block {b}, the width {width} needs {block_of(width)}")
        if width not in widths:
            bad.append(f"{name}: no sign vector for width {width}")
    kinds = set(LAYER_KINDS)
    for name in names:
        kind = name.split(".")[2] if name.startswith("blk.") else name.split(".")[0]
        if kind not in kinds and name != "output.weight":
            bad.append(f"{name}: not a kind this architecture folds")
    return bad


def cmd_show(path: Path) -> None:
    r = gguf.GGUFReader(str(path))
    keys = {}
    for f in r.fields.values():
        if f.name.startswith("prism.hadamard."):
            keys[f.name] = f.contents()
    tensors = {t.name: tuple(int(x) for x in t.shape) for t in r.tensors}
    sys.stdout.write(json.dumps({"keys": summarise(keys), "problems": check_keys(keys, tensors) if keys else []}, indent=1) + "\n")


def cmd_keys(geometry: str, seed: int) -> None:
    g = GEOMETRIES[geometry]
    widths = sorted({shape_of(g, k)[1] for k in KINDS})
    keys = hadamard_keys(g, make_signs(widths, seed))
    tensors = {name: shape_of(g, kind)[::-1] for name, kind in folded_tensors(g)}
    table = [{"kind": k, "shape_out_in": list(shape_of(g, k)), "block": block_of(shape_of(g, k)[1]),
              "packed_type_first_build": PACKED[k].name} for k in KINDS]
    sys.stdout.write(json.dumps({"geometry": geometry, "kinds": table, "keys": summarise(keys),
                                 "problems": check_keys(keys, tensors)}, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("keys")
    a.add_argument("--geometry", choices=sorted(GEOMETRIES), default="glimmer-30b")
    a.add_argument("--seed", type=int, default=0)
    a = sub.add_parser("show")
    a.add_argument("file", type=Path)
    a = sub.add_parser("tiny")
    a.add_argument("out", type=Path)
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--controls", action="store_true")
    args = ap.parse_args()
    if args.cmd == "keys":
        cmd_keys(args.geometry, args.seed)
    elif args.cmd == "show":
        cmd_show(args.file)
    else:
        cmd_tiny(args.out, args.seed, args.controls)


if __name__ == "__main__":
    main()
