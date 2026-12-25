#!/usr/bin/env python3
"""A tiny rotated ("Hadamard-folded") mistral-large5 model in the files the fork's checks read, and the writer's side
of the loader's prism.hadamard format for this architecture.

The rotation. A file stores a matrix W (out x in) folded, W_f = W D H: D is the diagonal of +1/-1 signs of the input
width, H the normalized Sylvester-Walsh-Hadamard matrix of block b applied in blocks along the input (b the largest
power of two dividing the width, at most 1,024). Row by row, w_f = H (D w). The graph computes H (D x) for the input of
every listed weight, so W_f (H (D x)) = W x. The loader holds one sign vector per input width: every listed weight of
one input width shares it.

The keys (prism.hadamard.*): version 3, transform "normalized-sylvester-walsh-hadamard", axis
"input-last-dimension", block_size (the hidden width's block), weight_names (the folded matrices, by their GGUF
names), block_sizes (u32, one a name), sign_mode "explicit", sign_widths (i32, every input width of a listed weight
once, ascending), sign_values (i32, each +1 or -1: the sign vectors of sign_widths concatenated in that order, each as
long as its width).

The folded kinds of mistral-large5 (KINDS): the gated DeltaProduct's attn_q, attn_k, attn_v, attn_gate, ssm_alpha,
ssm_beta and attn_output; the sparse MQA's attn_q, attn_k, attn_v and attn_output; a dense layer's ffn_up and ffn_down;
the latent MoE's ffn_routed_down and ffn_routed_up, the routed experts ffn_up_exps and ffn_down_exps with their rich
tiers (_hi), and the shared expert's ffn_up_shexp and ffn_down_shexp. Not folded: the router, the indexer, the
wide-residual logits, the convolution, the norms, the embedding and the head.

  rot_tiny.py tiny OUT_DIR [--seed N] [--controls]
      a tiny checkpoint in the lab's own layout (params.json, consolidated safetensors), made by
      scripts/nemochonk/make_tiny.py at widths the packed types take: hidden 256, the dense FFN 256, the delta rule's
      key and value heads 32 (its output 128), the sparse MQA 2 heads of 256, a latent of 256 and experts of 512, every
      expert active and the indexer's top-k past the sequences (so that no router or indexer near tie of the random
      model decides a comparison), the FP8 rounding off. It is converted by the fork's converter
      (convert_hf_to_gguf.py's MistralLarge5Model, --mistral-format, the experts decoded to F32), with the test
      tokenizer of test-llama-archs in place of tekken. Every folded kind is then drawn again from the converted
      values, in the rotated basis and on its packed type's values: U27_1 for every kind but the routed experts,
      whose even experts are T3_2 (input widths that are multiples of 512) or T3_4 and odd experts U9_2, the plain
      stack and its rich tier. The plain weights are their unfold. Files:
        plain-f32.gguf     the model unrotated, F32, no keys
        folded-f32.gguf    the folded weights in F32, with the keys
        folded-packed.gguf the folded weights packed, the experts in two tiers with their maps, with the keys
        latent-f32.gguf, latent-packed.gguf  the folded values read as plain weights (no keys): the floor
        controls/<kind>-f32.gguf, controls/<kind>-packed.gguf (--controls): one kind (with its rich tier) left out
                           of the keys, still stored rotated
        ids.json           three sequences of token ids; manifest.json: the kinds, blocks, keys and sha256 of each file
  rot_tiny.py keys --from FILE.gguf [--seed N]
      the keys a rotated file of this architecture carries, for the tensors of a converted (plain) file: names, their
      blocks, the sign widths with each sign vector summarised, and the check of the rules (problems)
  rot_tiny.py keys --geometry nano|flash
      each folded kind's input width and block in NemoChonk Nano or Flash, as their checkpoints' shapes give them
  rot_tiny.py show FILE.gguf
      a file's prism.hadamard keys, summarised the same way, and the check that the file keeps the rules

Needs numpy, torch, mistral_common (the converter) and the fork's gguf-py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gguf-py"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "nemochonk"))
import gguf  # noqa: E402
from gguf import quants  # noqa: E402

Q = gguf.GGMLQuantizationType
KINDS = ("attn_q", "attn_k", "attn_v", "attn_gate", "attn_output", "ssm_alpha", "ssm_beta", "ffn_up", "ffn_down",
         "ffn_routed_down", "ffn_routed_up", "ffn_up_exps", "ffn_down_exps", "ffn_up_shexp", "ffn_down_shexp")
EXPERT_KINDS = ("ffn_up_exps", "ffn_down_exps")
VOCAB = 512
# each folded kind's input width and block in the previews (their checkpoints' shapes, the runs' plans): the hidden
# width, the delta rule's output (n_qk_heads x v_head_dim), the sparse MQA's output (heads x 256), the dense FFN's,
# the latent, the experts' and the shared expert's hidden widths
GEOMETRY = {
    "nano": {"attn_q": 3072, "attn_k": 3072, "attn_v": 3072, "attn_gate": 3072, "ssm_alpha": 3072, "ssm_beta": 3072,
             "attn_output (delta rule)": 1536, "attn_output (sparse MQA)": 4096, "ffn_up": 3072, "ffn_down": 12288,
             "ffn_routed_down": 3072, "ffn_routed_up": 768, "ffn_up_exps": 768, "ffn_down_exps": 4096,
             "ffn_up_shexp": 3072, "ffn_down_shexp": 4096},
    "flash": {"attn_q": 5632, "attn_k": 5632, "attn_v": 5632, "attn_gate": 5632, "ssm_alpha": 5632, "ssm_beta": 5632,
              "attn_output (delta rule)": 2560, "attn_output (sparse MQA)": 8192, "ffn_up": 5632, "ffn_down": 22528,
              "ffn_routed_down": 5632, "ffn_routed_up": 1536, "ffn_up_exps": 1536, "ffn_down_exps": 7168,
              "ffn_up_shexp": 5632, "ffn_down_shexp": 7168},
}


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


def on_type(x: np.ndarray, t: Q) -> np.ndarray:
    """x moved onto a packed type's values (quantised and decoded), checked to quantise to the same bytes again."""
    q = quants.quantize(x.astype(np.float32), t)
    y = quants.dequantize(q, t).astype(np.float32)
    if not np.array_equal(quants.quantize(y, t), q):
        raise RuntimeError(f"{t.name} does not hold its own decoded values exactly")
    return y


def expert_type(e: int, width: int) -> Q:
    """The packed type of routed expert e: odd experts the rich tier, even the plain stack."""
    if e % 2:
        return Q.U9_2
    return Q.T3_2 if width % 512 == 0 else Q.T3_4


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
        "prism.hadamard.sign_values": np.concatenate([signs[w] for w in widths]).tolist() if widths else [],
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
    out["prism.hadamard.weight_names"] = len(keys.get("prism.hadamard.weight_names", []))
    off, neg = 0, {}
    for w in keys.get("prism.hadamard.sign_widths", []):
        neg[str(w)] = int(sum(1 for s in keys["prism.hadamard.sign_values"][off:off + w] if s < 0))
        off += w
    out["negative_signs_by_width"] = neg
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
            problems.append(f"{name}: not a folded kind of mistral-large5")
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


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_checkpoint(out: Path, seed: int) -> None:
    """The port's tiny checkpoint at widths the packed types take (see the docstring)."""
    import make_tiny

    base_params = make_tiny.params

    def params(variant: str, fp8: bool = True, all_experts: bool = False, topk: int | None = None) -> dict:
        p = base_params(variant, fp8, all_experts, topk)
        p.update(dim=256, hidden_dim=256, vocab_size=VOCAB)
        p["gdp"].update(qk_head_dim=32, v_head_dim=32)
        p["moe"].update(expert_latent_dim=256, expert_hidden_dim=512)
        # no MXFP8 modules: the converter would round the folded weights onto e4m3
        p.pop("quantization", None)
        return p

    make_tiny.params = params
    stub = out.parent / "tekken.stub.json"
    # the converter reads the test tokenizer below, never this file
    stub.write_text("{}\n")
    make_tiny.make(out, stub, "nano", seed, fp8=False, all_experts=True, topk=256)


def convert(ckpt: Path, dst: Path) -> None:
    """The fork's converter on the tiny checkpoint, F32, the experts decoded, the test tokenizer's vocabulary."""
    import torch
    from conversion.mistral5 import MistralLarge5Model

    class Tiny(MistralLarge5Model):
        model_arch = gguf.MODEL_ARCH.MISTRAL_LARGE5

        def set_vocab(self):
            # test-llama-archs' dummy tokenizer: the checks feed token ids
            self.gguf_writer.add_tokenizer_model("test")
            self.gguf_writer.add_token_list([f"tok_{i}" for i in range(VOCAB)])
            self.gguf_writer.add_token_scores([0.0] * VOCAB)

    os.environ["NEMOCHONK_EXPERTS_F32"] = "1"
    os.environ["NEMOCHONK_REPORT"] = str(dst.with_suffix(".report.json"))
    model = Tiny(ckpt, gguf.LlamaFileType.ALL_F32, dst, eager=True, disable_mistral_community_chat_template=True)
    with torch.inference_mode():
        model.write()


class Drawn:
    """The converted file's tensors, with every folded kind drawn again on its packed type's values, folded."""

    def __init__(self, src: Path, seed: int):
        self.r = gguf.GGUFReader(src)
        self.arch = self.r.get_field(gguf.Keys.General.ARCHITECTURE).contents()
        self.hidden = int(self.r.get_field(f"{self.arch}.embedding_length").contents())
        self.widths = {t.name: int(t.shape[0]) for t in self.r.tensors if kind_of(t.name)}
        self.signs = make_signs(sorted(set(self.widths.values())), seed)
        self.folded: dict[str, np.ndarray] = {}
        self.plain: dict[str, np.ndarray] = {}
        for t in self.r.tensors:
            k = kind_of(t.name)
            if k is None:
                continue
            x = np.asarray(t.data, dtype=np.float32)
            s = self.signs[x.shape[-1]]
            draft = fold_rows(x, s)
            if k[0] in EXPERT_KINDS:
                wf = np.stack([on_type(draft[e], expert_type(e, x.shape[-1])) for e in range(x.shape[0])])
            else:
                wf = on_type(draft, Q.U27_1)
            self.folded[t.name] = wf
            self.plain[t.name] = unfold_rows(wf, s)
            back = fold_rows(self.plain[t.name], s)
            if float(np.max(np.abs(back - wf))) > 1e-5 * float(np.max(np.abs(wf))):
                raise RuntimeError(f"{t.name}: fold(unfold(w)) differs from w")

    def write(self, dst: Path, mode: str, with_keys: bool, leave_out: str = "") -> dict:
        """mode: plain (unfolded F32), f32 (folded F32), packed (folded, packed types, experts in two tiers)."""
        w = gguf.GGUFWriter(dst, self.arch)
        for field in self.r.fields.values():
            if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
                continue
            vt = field.types[0]
            st = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
            w.add_key_value(field.name, field.contents(), vt, sub_type=st)
        listed: list[tuple[str, int]] = []
        tensors: list[tuple[str, np.ndarray, Q]] = []
        for t in self.r.tensors:
            k = kind_of(t.name)
            if k is None:
                tensors.append((t.name, np.asarray(t.data), t.tensor_type))
                continue
            width = self.widths[t.name]
            if mode == "plain":
                tensors.append((t.name, self.plain[t.name], Q.F32))
            elif mode == "f32":
                tensors.append((t.name, self.folded[t.name], Q.F32))
                listed.append((t.name, width))
            elif k[0] not in EXPERT_KINDS:
                tensors.append((t.name, quants.quantize(self.folded[t.name], Q.U27_1), Q.U27_1))
                listed.append((t.name, width))
            else:
                wf = self.folded[t.name]
                n_expert = wf.shape[0]
                bid, which = re.match(r"^blk\.(\d+)\.ffn_(up|down)_exps\.weight$", t.name).groups()
                for tier, hi in (("lo", False), ("hi", True)):
                    experts = [e for e in range(n_expert) if (e % 2 == 1) == hi]
                    name = t.name.replace("_exps.weight", "_exps_hi.weight") if hi else t.name
                    qt = expert_type(1 if hi else 0, width)
                    tensors.append((name, np.stack([quants.quantize(wf[e], qt) for e in experts]), qt))
                    listed.append((name, width))
                    row = np.full((n_expert, 1), -1.0, np.float32)
                    for i, e in enumerate(experts):
                        row[e, 0] = i
                    tensors.append((f"blk.{bid}.ffn_{which}_map_{tier}.weight", row, Q.F32))
        keys = keys_for(listed, self.signs, self.hidden, leave_out) if with_keys else {}
        if keys:
            add_keys(w, keys)
        for name, data, qt in tensors:
            w.add_tensor(name, data, raw_dtype=qt)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        return keys


def cmd_tiny(out: Path, seed: int, controls: bool) -> None:
    out.mkdir(parents=True, exist_ok=True)
    work = out / "work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    make_checkpoint(work / "ckpt", seed)
    convert(work / "ckpt", work / "converted.gguf")
    d = Drawn(work / "converted.gguf", seed)
    files = {
        "plain-f32.gguf": ("plain", False, ""),
        "folded-f32.gguf": ("f32", True, ""),
        "folded-packed.gguf": ("packed", True, ""),
        "latent-f32.gguf": ("f32", False, ""),
        "latent-packed.gguf": ("packed", False, ""),
    }
    if controls:
        (out / "controls").mkdir(exist_ok=True)
        for kind in KINDS:
            files[f"controls/{kind}-f32.gguf"] = ("f32", True, kind)
            files[f"controls/{kind}-packed.gguf"] = ("packed", True, kind)
    keys = {}
    for rel, (mode, with_keys, leave_out) in files.items():
        k = d.write(out / rel, mode, with_keys, leave_out)
        if rel == "folded-packed.gguf":
            keys = k
    rng = np.random.default_rng(seed + 1)
    prompts = [{"id": f"s{n}", "ids": rng.integers(0, VOCAB, size=n).tolist()} for n in (40, 100, 200)]
    (out / "ids.json").write_text(json.dumps({"prompts": prompts}) + "\n")
    manifest = {
        "arch": d.arch,
        "seed": seed,
        "kinds": list(KINDS),
        "blocks": {str(w): block_of(w) for w in d.signs},
        "keys": summarise(keys),
        "files": {rel: {"mode": spec[0], "keys": spec[1], "sha256": sha256(out / rel)} for rel, spec in files.items()},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    shutil.rmtree(work)
    sys.stdout.write(json.dumps({"out": str(out), "files": len(files), "names": len(keys["prism.hadamard.weight_names"])}) + "\n")


def cmd_keys(src: Path | None, geometry: str | None, seed: int) -> None:
    if geometry:
        out = {kind: {"input": w, "block": block_of(w)} for kind, w in GEOMETRY[geometry].items()}
        widths = sorted(set(GEOMETRY[geometry].values()))
        out["sign_widths"] = widths
        out["sign_values"] = sum(widths)
        sys.stdout.write(json.dumps(out, indent=1) + "\n")
        return
    r = gguf.GGUFReader(src)
    arch = r.get_field(gguf.Keys.General.ARCHITECTURE).contents()
    hidden = int(r.get_field(f"{arch}.embedding_length").contents())
    tensors = []
    for t in r.tensors:
        k = kind_of(t.name)
        if k is None:
            continue
        tensors.append((t.name, int(t.shape[0])))
        if k[0] in EXPERT_KINDS and not k[1]:
            # a packed build splits each routed stack into a plain stack and its rich tier
            tensors.append((t.name.replace("_exps.weight", "_exps_hi.weight"), int(t.shape[0])))
    signs = make_signs(sorted({w for _, w in tensors}), seed)
    keys = keys_for(tensors, signs, hidden)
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("tiny")
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=20261219)
    p.add_argument("--controls", action="store_true")
    p = sub.add_parser("keys")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--from", dest="src", type=Path)
    g.add_argument("--geometry", choices=sorted(GEOMETRY))
    p.add_argument("--seed", type=int, default=20261219)
    p = sub.add_parser("show")
    p.add_argument("file", type=Path)
    a = ap.parse_args()
    if a.cmd == "tiny":
        cmd_tiny(a.out, a.seed, a.controls)
    elif a.cmd == "keys":
        cmd_keys(a.src, a.geometry, a.seed)
    else:
        cmd_show(a.file)


if __name__ == "__main__":
    main()
