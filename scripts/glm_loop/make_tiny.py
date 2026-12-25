#!/usr/bin/env python3
"""A tiny random GLM-5.4 checkpoint in the lab's own layout (config.json with text_config and vision_config,
safetensors shards with their index, the tokenizer files), with every kind of tensor the published checkpoint
stores: the decoder layers under model.language_model, the two loop gates at the top level (loop_region_gate_1_N),
one expert a tensor, indexer weights on the full layers only, the draft layer past num_hidden_layers and a small
vision tower, the last two of which the converter must leave out.

    make_tiny.py OUT_DIR --tokenizer-dir DIR [--seed N] [--topk K] [--window W] [--fp8] [--wide] [--ternary-experts]
                 [--card-shapes]

The structure follows the published config: a prelude, a shared loop region run twice, a coda; full and shared
indexer layers (a full layer opens the loop, the coda opens with a shared layer, so it resumes the first cycle's
chain); a dense first layer and MoE layers with a shared expert after it. The sizes are small, the indexer's top-k
and the loop's window are smaller than the test sequences, and the indexer has 16 heads, so that a key whose every
head's ReLU is zero (a tie no engine orders the same way) is rare. The indexer's head is 64 wide: the engine's
Hadamard rotation of the indexer's keys is at least 64 x 64. RoPE uses a base of 10000, not the published
8e6, so that the rotation is large over a short sequence.

With --fp8 the projections the published checkpoint stores in FP8 are E4M3 with a UE8M0 scale per block of 1 x 32
(weight_scale_inv, quant_method mxfp8), as there; the reference then reads them dequantised (ref_forward.py).

For the fork's ternary types: --wide makes the hidden size and the experts' width 256 (rows of whole 128- and
256-weight blocks), and --ternary-experts makes every routed expert's weight a scale a block of 128 times -1, 0 or 1
(a scale exact in BF16 and F16), which the ternary types hold without loss; the shared expert stays as it is.

--card-shapes gives the attention and the indexer the published widths the CUDA kernels are written for: a latent of
512 with a RoPE part of 64 (flash attention's 576 / 512 case, the published M-RoPE sections), 16 heads, and an
indexer of 16 heads of 128 (the CUDA lightning indexer takes 128-wide heads, 4 to 64 of them).
"""

import argparse
import json
import math
import pathlib
import shutil

import torch
from safetensors.torch import save_file

PRELUDE, LOOP, CODA = 2, 4, 3
N_LAYERS = PRELUDE + LOOP + CODA
INDEXER_TYPES = ["full", "shared", "full", "shared", "full", "shared", "shared", "full", "shared"]

# the tokenizer's own files; the vocabulary of the model is the published one
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"]


def text_config(topk: int, window: int) -> dict:
    return {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "dtype": "bfloat16",
        "eos_token_id": [154820, 154827, 154829],
        "first_k_dense_replace": 1,
        "hidden_act": "silu",
        "hidden_size": 64,
        "index_head_dim": 64,
        "index_n_heads": 16,
        "index_share_for_mtp_iteration": True,
        "index_topk": topk,
        "indexer_rope_interleave": True,
        "indexer_types": INDEXER_TYPES,
        "intermediate_size": 96,
        "kv_lora_rank": 32,
        "layer_types": ["indexed_attention"] * N_LAYERS,
        "loop_coda_layers": CODA,
        "loop_cycles": 2,
        "loop_layers": LOOP,
        "loop_prelude_layers": PRELUDE,
        "loop_swa_window": window,
        "max_position_embeddings": 1048576,
        "mlp_layer_types": ["dense"] + ["sparse"] * (N_LAYERS - 1),
        "model_type": "glm_loop_text",
        "moe_intermediate_size": 32,
        "moe_router_dtype": "float32",
        "n_group": 1,
        "n_routed_experts": 8,
        "n_shared_experts": 1,
        "norm_topk_prob": True,
        "num_attention_heads": 4,
        "num_experts_per_tok": 3,
        "num_hidden_layers": N_LAYERS,
        "num_key_value_heads": 4,
        "num_nextn_predict_layers": 1,
        "pad_token_id": 154820,
        "q_lora_rank": 32,
        "qk_head_dim": 32,
        "qk_nope_head_dim": 16,
        "qk_rope_head_dim": 16,
        "rms_norm_eps": 1e-05,
        "rope_interleave": True,
        "rope_parameters": {
            "mrope_section": [2, 3, 3],
            "partial_rotary_factor": 1.0,
            "rope_theta": 10000,
            "rope_type": "default",
        },
        "routed_scaling_factor": 2.5,
        "scoring_func": "sigmoid",
        "tie_word_embeddings": False,
        "topk_group": 1,
        "topk_method": "noaux_tc",
        "v_head_dim": 16,
        "vocab_size": 154880,
    }


def vision_config() -> dict:
    return {
        "attention_bias": True,
        "attention_dropout": 0.0,
        "depth": 1,
        "hidden_act": "silu",
        "hidden_size": 32,
        "image_size": 448,
        "in_channels": 3,
        "initializer_range": 0.02,
        "intermediate_size": 64,
        "model_type": "glm_loop_vision",
        "num_heads": 2,
        "out_hidden_size": 64,
        "patch_size": 14,
        "projection_intermediate_size": 64,
        "rms_norm_eps": 1e-05,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
    }


def config(topk: int, window: int) -> dict:
    return {
        "architectures": ["GlmLoopForConditionalGeneration"],
        "eos_token_id": [154820, 154827, 154829],
        "image_end_token_id": 154831,
        "image_start_token_id": 154830,
        "image_token_id": 154854,
        "model_type": "glm_loop",
        "text_config": text_config(topk, window),
        "tie_word_embeddings": False,
        "transformers_version": "5.28.0",
        "video_end_token_id": 154833,
        "video_start_token_id": 154832,
        "video_token_id": 154855,
        "vision_config": vision_config(),
    }


def vision_shapes(vc: dict) -> dict[str, tuple[int, ...]]:
    # the names and shapes of the vision tower, as the reference's own module has them
    from transformers.models.glm_loop.configuration_glm_loop import GlmLoopVisionConfig  # pyright: ignore[reportMissingImports]  # ty: ignore[import-not-found]
    from transformers.models.glm_loop.modeling_glm_loop import GlmLoopVisionModel  # pyright: ignore[reportMissingImports]  # ty: ignore[import-not-found]

    with torch.device("meta"):
        m = GlmLoopVisionModel(GlmLoopVisionConfig(**vc))
    return {"model.visual." + k: tuple(v.shape) for k, v in m.state_dict().items()}


def make(out: pathlib.Path, tok_dir: pathlib.Path, seed: int, topk: int, window: int, fp8: bool, wide: bool = False,
         ternary_experts: bool = False, card_shapes: bool = False) -> None:
    g = torch.Generator().manual_seed(seed)
    cfg = config(topk, window)
    tc = cfg["text_config"]
    if wide:
        tc.update({"hidden_size": 256, "moe_intermediate_size": 256, "intermediate_size": 512})
        cfg["vision_config"]["out_hidden_size"] = 256
    if card_shapes:
        tc.update({"kv_lora_rank": 512, "qk_rope_head_dim": 64, "qk_nope_head_dim": 32, "qk_head_dim": 96,
                   "v_head_dim": 32, "num_attention_heads": 16, "num_key_value_heads": 16, "index_head_dim": 128,
                   "index_n_heads": 16})
        tc["rope_parameters"]["mrope_section"] = [8, 12, 12]
    d = tc["hidden_size"]
    nh, nope, rope, vd = tc["num_attention_heads"], tc["qk_nope_head_dim"], tc["qk_rope_head_dim"], tc["v_head_dim"]
    ql, kvl = tc["q_lora_rank"], tc["kv_lora_rank"]
    ih, idim = tc["index_n_heads"], tc["index_head_dim"]
    ne, ffe, ff = tc["n_routed_experts"], tc["moe_intermediate_size"], tc["intermediate_size"]
    t: dict[str, torch.Tensor] = {}
    # the tensors the published checkpoint stores in FP8 (those with a weight_scale_inv in its index)
    fp8_names: list[str] = []

    def rnd(*shape, scale=1.0):
        return (torch.randn(*shape, generator=g) * scale).to(torch.bfloat16)

    def mat(name, rows, cols, scale=None, quantized=False):
        t[name + ".weight"] = rnd(rows, cols, scale=scale if scale is not None else cols**-0.5)
        if quantized:
            fp8_names.append(name + ".weight")

    def ternary(name, rows, cols):
        # a scale a block of 128 (a power of two times 1, 1.25, 1.5 or 1.75) times -1, 0 or 1
        t3 = torch.randint(-1, 2, (rows, cols), generator=g).float()
        e = torch.randint(-1, 2, (rows, cols // 128), generator=g).float() + round(math.log2(cols**-0.5))
        m = 1.0 + torch.randint(0, 4, (rows, cols // 128), generator=g).float() / 4
        t[name + ".weight"] = (t3 * (torch.pow(2.0, e) * m).repeat_interleave(128, 1)).to(torch.bfloat16)
        fp8_names.append(name + ".weight")

    def norm(name, n):
        t[name + ".weight"] = (1.0 + torch.randn(n, generator=g) * 0.1).to(torch.bfloat16)

    def block(i: int, full: bool, dense: bool) -> None:
        p = f"model.language_model.layers.{i}."
        norm(p + "input_layernorm", d)
        norm(p + "post_attention_layernorm", d)
        mat(p + "self_attn.q_a_proj", ql, d, quantized=True)
        norm(p + "self_attn.q_a_layernorm", ql)
        mat(p + "self_attn.q_b_proj", nh * (nope + rope), ql, quantized=True)
        mat(p + "self_attn.kv_a_proj_with_mqa", kvl + rope, d, quantized=True)
        norm(p + "self_attn.kv_a_layernorm", kvl)
        mat(p + "self_attn.kv_b_proj", nh * (nope + vd), kvl, quantized=True)
        mat(p + "self_attn.o_proj", d, nh * vd, quantized=True)
        if full:
            mat(p + "self_attn.indexer.wq_b", ih * idim, ql, quantized=True)
            mat(p + "self_attn.indexer.wk", idim, d, quantized=True)
            norm(p + "self_attn.indexer.k_norm", idim)
            t[p + "self_attn.indexer.k_norm.bias"] = rnd(idim, scale=0.1)
            mat(p + "self_attn.indexer.weights_proj", ih, d)
        if dense:
            mat(p + "mlp.gate_proj", ff, d, quantized=True)
            mat(p + "mlp.up_proj", ff, d, quantized=True)
            mat(p + "mlp.down_proj", d, ff, quantized=True)
        else:
            mat(p + "mlp.gate", ne, d)
            # FP32 as the reference keeps it; spread so that the bias moves the choice of experts
            t[p + "mlp.gate.e_score_correction_bias"] = torch.randn(ne, generator=g) * 0.5
            for e in range(ne):
                if ternary_experts:
                    ternary(p + f"mlp.experts.{e}.gate_proj", ffe, d)
                    ternary(p + f"mlp.experts.{e}.up_proj", ffe, d)
                    ternary(p + f"mlp.experts.{e}.down_proj", d, ffe)
                else:
                    mat(p + f"mlp.experts.{e}.gate_proj", ffe, d, quantized=True)
                    mat(p + f"mlp.experts.{e}.up_proj", ffe, d, quantized=True)
                    mat(p + f"mlp.experts.{e}.down_proj", d, ffe, quantized=True)
            mat(p + "mlp.shared_experts.gate_proj", ffe * tc["n_shared_experts"], d, quantized=True)
            mat(p + "mlp.shared_experts.up_proj", ffe * tc["n_shared_experts"], d, quantized=True)
            mat(p + "mlp.shared_experts.down_proj", d, ffe * tc["n_shared_experts"], quantized=True)

    t["model.language_model.embed_tokens.weight"] = rnd(tc["vocab_size"], d)
    norm("model.language_model.norm", d)
    # logits of a few units, so that the distributions are not flat
    t["lm_head.weight"] = rnd(tc["vocab_size"], d, scale=3.0 * d**-0.5)
    for c in range(tc["loop_cycles"]):
        # a gate a cycle, its bias away from 0 so that the two cycles damp differently
        t[f"loop_region_gate_1_{c}.weight"] = rnd(1, d, scale=d**-0.5)
        t[f"loop_region_gate_1_{c}.bias"] = rnd(1, scale=1.0)
    for i in range(N_LAYERS):
        block(i, INDEXER_TYPES[i] == "full", tc["mlp_layer_types"][i] == "dense")

    # the draft layer, past the decoder layers, which the converter leaves out
    n = N_LAYERS
    block(n, True, False)
    p = f"model.language_model.layers.{n}."
    mat(p + "eh_proj", d, 2 * d, quantized=True)
    norm(p + "enorm", d)
    norm(p + "hnorm", d)
    norm(p + "shared_head.norm", d)

    # the vision tower, which the converter leaves out
    for name, shape in vision_shapes(cfg["vision_config"]).items():
        t[name] = rnd(*shape, scale=0.05)

    if fp8:
        scale_names = []
        for name in fp8_names:
            w = t[name].float()
            rows, cols = w.shape
            blocks = w.abs().view(rows, cols // 32, 32).amax(-1).clamp_min(1e-12)
            # the UE8M0 scale of a block of 32, as an MXFP8 quantiser makes it from the block's amax, one binade up
            # half the time so that the grid is coarse
            exp = torch.ceil(torch.log2(blocks / 448.0)) + torch.randint(0, 2, blocks.shape, generator=g)
            scale = torch.pow(2.0, exp)
            q = (w / scale.repeat_interleave(32, 1)).to(torch.float8_e4m3fn)
            t[name] = q
            t[name.removesuffix(".weight") + ".weight_scale_inv"] = (exp + 127).to(torch.uint8)
            scale_names.append(name)
        cfg["quantization_config"] = {
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "modules_to_not_convert": sorted(
                k.removesuffix(".weight")
                for k in t
                if k.endswith(".weight") and k not in scale_names and not k.startswith("model.visual.")
            ) + ["visual"],
            "quant_method": "mxfp8",
            "scale_fmt": "ue8m0",
            "weight_block_size": [1, 32],
        }

    out.mkdir(parents=True, exist_ok=True)
    # two shards and their index, as the published checkpoint has them
    names = sorted(t)
    half = len(names) // 2
    shards = {"model-00001-of-00002.safetensors": names[:half], "model-00002-of-00002.safetensors": names[half:]}
    weight_map = {}
    for fname, keys in shards.items():
        save_file({k: t[k].contiguous() for k in keys}, str(out / fname), metadata={"format": "pt"})
        weight_map.update({k: fname for k in keys})
    total = sum(v.numel() * v.element_size() for v in t.values())
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2)
    )
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    for f in TOKENIZER_FILES:
        shutil.copy(tok_dir / f, out / f)
    print(json.dumps({"out": str(out), "tensors": len(t), "fp8": fp8, "bytes": total}))  # noqa: NP100


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--tokenizer-dir", type=pathlib.Path, required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--window", type=int, default=6)
    ap.add_argument("--fp8", action="store_true")
    ap.add_argument("--wide", action="store_true")
    ap.add_argument("--ternary-experts", action="store_true")
    ap.add_argument("--card-shapes", action="store_true")
    a = ap.parse_args()
    if a.ternary_experts and not a.wide:
        ap.error("--ternary-experts needs --wide (blocks of 128)")
    make(a.out, a.tokenizer_dir, a.seed, a.topk, a.window, a.fp8, a.wide, a.ternary_experts, a.card_shapes)


if __name__ == "__main__":
    main()
