#!/usr/bin/env python3
"""Write the DSpark draft of Inkling 2 (Mini) as a separate GGUF for llama.cpp's DFlash/DSpark speculative decoding.

The checkpoint ships the draft in its own file, mtp.safetensors (the main safetensors index does not list it), and
describes it under config.json's mtp_config. The draft shares the target's token embedding, embedding norm and LM head;
llama.cpp reads those from the target model (the draft context's ctx_other), so the target GGUF stays as it is.
The weights that mix the target's features are metadata here (dflash.context_mix), and the graph draws the tokens of a
draft itself (src/models/dspark-inkling2.cpp).

    python convert_inkling2_mtp_to_gguf.py --model HF_DIR --vocab-from TARGET.gguf --outfile draft.gguf

HF_DIR needs config.json and mtp.safetensors. The Markov head's projection through the LM head is folded here, as
vLLM folds it at load (Inkling2MarkovHead.fold: unembed @ hidden_out in float64, kept in bf16), so HF_DIR also needs the
target's unembedding: model.llm.unembed.weight from the checkpoint's safetensors, or --unembed RAW_BF16 [201024, 2304].
The tokenizer metadata is copied from TARGET.gguf so the draft and target vocabularies are identical.

--with-target-tensors also writes the token embedding, its norm and the LM head into the draft (a standalone file,
for tests without the target), from the checkpoint or from raw bf16 copies (--embed / --embed-norm).

Only numpy and gguf-py are needed (no torch).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import struct
import sys
from pathlib import Path

import numpy as np

if "NO_LOCAL_GGUF" not in os.environ:
    sys.path.insert(1, str(Path(__file__).parent / "gguf-py"))
import gguf  # noqa: E402

logger = logging.getLogger("inkling2-mtp")


def bf16_to_f32(raw: np.ndarray) -> np.ndarray:
    return (raw.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(x: np.ndarray) -> np.ndarray:
    """Round to nearest even (as torch and ggml), as uint16 bits."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


class SafeTensors:
    def __init__(self, path: Path):
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(n))
        self.header.pop("__metadata__", None)
        self.base = 8 + n
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")

    def __contains__(self, name: str) -> bool:
        return name in self.header

    def bf16(self, name: str) -> np.ndarray:
        h = self.header[name]
        if h["dtype"] != "BF16":
            raise ValueError(f"{name}: expected BF16, got {h['dtype']}")
        b, e = h["data_offsets"]
        return self.mm[self.base + b:self.base + e].view(np.uint16).reshape(h["shape"])


def checkpoint_tensor(model_dir: Path, name: str) -> np.ndarray:
    """A bf16 tensor of the checkpoint's own safetensors (the shard named by model.safetensors.index.json)."""
    index = model_dir / "model.safetensors.index.json"
    if index.is_file():
        with open(index, encoding="utf-8") as f:
            part = json.load(f)["weight_map"][name]
    else:
        part = "model.safetensors"
    return SafeTensors(model_dir / part).bf16(name)


def read_gguf_kv(path: Path) -> dict:
    """The key/value section of a GGUF (v2/v3), without its tensor infos (the target may use types gguf-py lacks)."""
    scalar = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    kv: dict = {}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        version, = struct.unpack("<I", f.read(4))
        if version < 2:
            raise ValueError(f"{path}: GGUF version {version} is not supported")
        _n_tensors, n_kv = struct.unpack("<QQ", f.read(16))

        def rstr() -> str:
            n, = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8", errors="surrogateescape")

        def rval(t: int):
            if t == 8:
                return rstr()
            if t == 9:
                et, n = struct.unpack("<IQ", f.read(12))
                if et == 8:
                    return (et, [rstr() for _ in range(n)])
                fmt = scalar[et]
                size = struct.calcsize(fmt)
                return (et, list(np.frombuffer(f.read(size * n), dtype=np.dtype(fmt))))
            fmt = scalar[t]
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

        for _ in range(n_kv):
            key = rstr()
            t, = struct.unpack("<I", f.read(4))
            kv[key] = (t, rval(t))
    return kv


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True, help="HF directory with config.json and mtp.safetensors")
    ap.add_argument("--vocab-from", type=Path, required=True, help="the target GGUF, whose tokenizer is copied")
    ap.add_argument("--outfile", type=Path, required=True)
    ap.add_argument("--outtype", choices=["bf16", "q8_0", "f32"], default="bf16",
                    help="type of the draft's matrices (default: bf16, the checkpoint's precision)")
    ap.add_argument("--unembed", type=Path, help="raw bf16 [vocab_padded, hidden] copy of model.llm.unembed.weight")
    ap.add_argument("--with-target-tensors", action="store_true",
                    help="also write token_embd, token_embd_norm and output (a draft usable without the target)")
    ap.add_argument("--embed", type=Path, help="raw bf16 copy of model.llm.embed.weight (default: the checkpoint's)")
    ap.add_argument("--embed-norm", type=Path, help="raw bf16 copy of model.llm.embed_norm.weight (default: the checkpoint's)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)

    with open(args.model / "config.json", encoding="utf-8") as f:
        config = json.load(f)
    text = config.get("text_config", config)
    mtp = config.get("mtp_config")
    if not mtp:
        raise ValueError("config.json has no mtp_config")
    if config.get("model_type") not in ("inkling2", "inkling2_loop"):
        raise ValueError(f"not an Inkling 2 checkpoint: model_type {config.get('model_type')!r}")

    D = int(mtp["hidden_size"])
    n_layer = int(mtp["num_hidden_layers"])
    n_head, n_head_kv, head_dim = int(mtp["num_attention_heads"]), int(mtp["num_key_value_heads"]), int(mtp["head_dim"])
    taps = [int(i) for i in mtp["target_layer_ids"]]
    block = int(mtp["block_size"])
    rank = int(mtp["markov_rank"])
    vocab_padded, vocab = int(text["vocab_size"]), int(text["unpadded_vocab_size"])

    # the reader's checks (vLLM Inkling2DSparkConfig.from_target)
    loop = text.get("loop_config")
    n_visits = text["num_hidden_layers"] + ((loop["num_passes"] - 1) * (loop["core_end"] - loop["core_start"]) if loop else 0)
    if len(taps) < 2 or taps != sorted(set(taps)) or taps[-1] != n_visits:
        raise ValueError(f"target_layer_ids {taps} must be sorted layer visits ending with num_layer_visits {n_visits}")
    if D != text["hidden_size"] or mtp.get("markov_head_type") != "rnn_hidden" or mtp.get("q_bias") or mtp.get("o_bias"):
        raise ValueError("unsupported mtp_config")
    local = set(int(i) for i in mtp.get("local_layer_ids", []))

    st = SafeTensors(args.model / "mtp.safetensors")

    def t(name: str) -> np.ndarray:
        return st.bf16(name)

    # the fold of the Markov head through the LM head, as vLLM's Inkling2MarkovHead.fold()
    def main_tensor(name: str) -> np.ndarray:
        return checkpoint_tensor(args.model, name)

    if args.unembed is not None:
        unembed = np.memmap(args.unembed, dtype=np.uint16, mode="r").reshape(vocab_padded, D)
    else:
        unembed = main_tensor("model.llm.unembed.weight")
    if unembed.shape != (vocab_padded, D):
        raise ValueError(f"unembed shape {unembed.shape} != {(vocab_padded, D)}")
    hout_w = bf16_to_f32(t("markov_head.hidden_out.weight")).astype(np.float64)   # [D, rank]
    hout_b = bf16_to_f32(t("markov_head.hidden_out.bias")).astype(np.float64)     # [D]
    fold_w = np.empty((vocab_padded, rank), dtype=np.float32)
    fold_b = np.empty((vocab_padded,), dtype=np.float32)
    for s in range(0, vocab_padded, 8192):
        h = bf16_to_f32(np.asarray(unembed[s:s + 8192])).astype(np.float64)
        fold_w[s:s + 8192] = h @ hout_w
        fold_b[s:s + 8192] = h @ hout_b
    fold_w_bf16 = f32_to_bf16(fold_w)
    fold_b = bf16_to_f32(f32_to_bf16(fold_b))  # vLLM keeps the folded bias in bf16 too

    # fuse_weight [n_layer + 1, taps]: row l mixes the taps for draft layer l's context K/V, the last row for the
    # recurrent head's f_rnn; vLLM uses softmax(fuse_weight.float()) (refresh_derived_weights)
    fw = bf16_to_f32(t("fuse_weight")).astype(np.float32)
    if fw.shape != (n_layer + 1, len(taps)):
        raise ValueError(f"fuse_weight shape {fw.shape}")
    e = np.exp(fw - fw.max(1, keepdims=True))
    alpha = (e / e.sum(1, keepdims=True)).astype(np.float32)

    w = gguf.GGUFWriter(args.outfile, "dflash")
    arch = gguf.MODEL_ARCH.DFLASH
    w.add_name("Inkling 2 Mini DSpark draft")
    w.add_context_length(int(mtp.get("max_position_embeddings", text.get("model_max_length", 1 << 20))))
    w.add_embedding_length(D)
    w.add_block_count(n_layer)
    w.add_feed_forward_length(int(mtp["intermediate_size"]))
    w.add_head_count(n_head)
    w.add_head_count_kv(n_head_kv)
    w.add_key_length(head_dim)
    w.add_value_length(head_dim)
    w.add_layer_norm_rms_eps(float(mtp["rms_norm_eps"]))
    w.add_rope_freq_base(float(mtp["rope_theta"]))
    w.add_rope_dimension_count(head_dim)
    w.add_sliding_window(int(mtp["sliding_window_size"]))
    w.add_sliding_window_pattern([i in local for i in range(n_layer)])
    w.add_causal_attention(False)
    w.add_block_size(block)
    w.add_target_layers(taps)
    w.add_sample_from_anchor(False)        # the anchor is the bonus token, the masks predict their own positions
    w.add_has_confidence_head(False)
    w.add_final_logit_softcapping(float(text["final_logit_softcapping"]))
    w.add_vocab_size(vocab_padded)
    w.add_vocab_size_unpadded(vocab)
    w.add_context_mix([float(x) for x in alpha.reshape(-1)])

    # tokenizer: copied from the target GGUF; the draft's mask slots use mask_embd, the mask token id only fills the
    # batch (vLLM uses 0)
    kv = read_gguf_kv(args.vocab_from)
    copied = 0
    for key, (vt, val) in kv.items():
        if not key.startswith("tokenizer.") or key == "tokenizer.chat_template":
            continue
        if vt == 9:
            et, items = val
            if et == 8:
                w.add_array(key, items)
            else:
                w.add_key_value(key, [int(x) if et in (0, 1, 2, 3, 4, 5, 10, 11) else float(x) for x in items],
                                gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType(et))
        else:
            w.add_key_value(key, val, gguf.GGUFValueType(vt))
        copied += 1
    if "tokenizer.ggml.tokens" not in kv or len(kv["tokenizer.ggml.tokens"][1][1]) != vocab:
        raise ValueError(f"{args.vocab_from}: expected {vocab} tokens")
    if "tokenizer.ggml.mask_token_id" not in kv:
        w.add_mask_token_id(0)
    logger.info("copied %d tokenizer keys from %s", copied, args.vocab_from)

    qtype = {"bf16": gguf.GGMLQuantizationType.BF16, "q8_0": gguf.GGMLQuantizationType.Q8_0,
             "f32": gguf.GGMLQuantizationType.F32}[args.outtype]

    def put_matrix(name: str, bits: np.ndarray) -> None:
        """bf16 bits [rows, cols] -> the requested type (ggml ne = [cols, rows])."""
        if qtype == gguf.GGMLQuantizationType.BF16:
            w.add_tensor(name, np.ascontiguousarray(bits), raw_dtype=gguf.GGMLQuantizationType.BF16)
        elif qtype == gguf.GGMLQuantizationType.F32:
            w.add_tensor(name, bf16_to_f32(np.asarray(bits)))
        else:
            data = gguf.quants.quantize(bf16_to_f32(np.asarray(bits)), qtype)
            w.add_tensor(name, data, raw_shape=data.shape, raw_dtype=qtype)

    def put_f32(name: str, x: np.ndarray) -> None:
        w.add_tensor(name, np.ascontiguousarray(x, dtype=np.float32))

    for i in range(n_layer):
        p = f"layers.{i}."
        b = f"blk.{i}."
        put_f32(b + "attn_norm.weight", bf16_to_f32(t(p + "input_layernorm.weight")))
        put_f32(b + "ffn_norm.weight", bf16_to_f32(t(p + "post_attention_layernorm.weight")))
        put_f32(b + "ctx_norm.weight", bf16_to_f32(t(p + "dflare_norm.weight")))
        put_f32(b + "attn_q_norm.weight", bf16_to_f32(t(p + "self_attn.q_norm.weight")))
        put_f32(b + "attn_k_norm.weight", bf16_to_f32(t(p + "self_attn.k_norm.weight")))
        put_f32(b + "attn_k_ctx_norm.weight", bf16_to_f32(t(p + "self_attn.k_norm_ctx.weight")))
        for src, dst in (("self_attn.q_proj", "attn_q"), ("self_attn.k_proj", "attn_k"), ("self_attn.v_proj", "attn_v"),
                         ("self_attn.o_proj", "attn_output"), ("self_attn.k_proj_ctx", "attn_k_ctx"),
                         ("self_attn.v_proj_ctx", "attn_v_ctx"), ("mlp.gate_proj", "ffn_gate"),
                         ("mlp.up_proj", "ffn_up"), ("mlp.down_proj", "ffn_down")):
            put_matrix(b + dst + ".weight", t(p + src + ".weight"))
    put_f32("output_norm.weight", bf16_to_f32(t("norm.weight")))
    # one mask embedding for every mask slot: block - 1 rows, as the per-slot mask_embd of other DSpark drafts
    put_f32("mask_embd.weight", np.tile(bf16_to_f32(t("mask_embed"))[None, :], (block - 1, 1)))
    put_f32("markov_norm.weight", bf16_to_f32(t("markov_head.dflare_norm.weight")))
    # markov_w1 is a lookup table (get_rows), keep it in bf16 unless f32 is asked for
    if qtype == gguf.GGMLQuantizationType.F32:
        put_f32("markov_w1.weight", bf16_to_f32(t("markov_head.markov_w1.weight")))
    else:
        w.add_tensor("markov_w1.weight", np.ascontiguousarray(t("markov_head.markov_w1.weight")),
                     raw_dtype=gguf.GGMLQuantizationType.BF16)
    put_matrix("markov_w2.weight", fold_w_bf16)
    put_f32("markov_w2.bias", fold_b)
    # rnn_proj columns: [state (rank), markov_w1[prev] (rank), draft hidden (D), f_rnn (D)] -> [gate | cand | out]
    rnn_w = t("markov_head.rnn_proj.weight")
    if rnn_w.shape != (3 * rank, 2 * rank + 2 * D):
        raise ValueError(f"rnn_proj shape {rnn_w.shape}")
    put_matrix("joint_proj.weight", rnn_w)
    put_f32("joint_proj.bias", bf16_to_f32(t("markov_head.rnn_proj.bias")))

    if args.with_target_tensors:
        if args.embed is not None:
            embed = np.memmap(args.embed, dtype=np.uint16, mode="r").reshape(vocab_padded, D)
        else:
            embed = main_tensor("model.llm.embed.weight")
        if args.embed_norm is not None:
            embed_norm = np.memmap(args.embed_norm, dtype=np.uint16, mode="r")
        else:
            embed_norm = main_tensor("model.llm.embed_norm.weight")
        w.add_tensor("token_embd.weight", np.ascontiguousarray(embed), raw_dtype=gguf.GGMLQuantizationType.BF16)
        put_f32("token_embd_norm.weight", bf16_to_f32(np.asarray(embed_norm)))
        w.add_tensor("output.weight", np.ascontiguousarray(unembed), raw_dtype=gguf.GGMLQuantizationType.BF16)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    logger.info("wrote %s (%s)", args.outfile, args.outtype)


if __name__ == "__main__":
    main()
