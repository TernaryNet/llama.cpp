from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Callable, Iterable, TYPE_CHECKING, cast

import numpy as np
import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import LazyTorchTensor, ModelBase, gguf, logger
from .deepseek41 import _StreamedBytes

from .mistral import MistralModel


# Mistral 5 conversations as mistral_common renders them for tokenizer v15 (InstructTokenizerV15): the system
# messages in place, the model settings block before the first user message's [INST] (reasoning_effort, default
# "high", none drops the block), an assistant turn closed by </s>. Text content only: no tools, images or thinking.
ML5_CHAT_TEMPLATE = (
    "{%- set effort = reasoning_effort if reasoning_effort is defined else 'high' -%}"
    "{{- bos_token -}}"
    "{%- set ns = namespace(first_user=true) -%}"
    "{%- for message in messages -%}"
    "{%- set content = message['content'] if message['content'] is string else "
    "message['content'] | selectattr('type', 'equalto', 'text') | map(attribute='text') | join('') -%}"
    "{%- if message['role'] == 'system' -%}"
    "{{- '[SYSTEM_PROMPT]' + content + '[/SYSTEM_PROMPT]' -}}"
    "{%- elif message['role'] == 'user' -%}"
    "{%- if ns.first_user and effort is not none and effort != 'none' -%}"
    "{{- '[MODEL_SETTINGS]{\"reasoning_effort\": \"' + effort + '\"}[/MODEL_SETTINGS]' -}}"
    "{%- endif -%}"
    "{%- set ns.first_user = false -%}"
    "{{- '[INST]' + content + '[/INST]' -}}"
    "{%- elif message['role'] == 'assistant' -%}"
    "{{- content + eos_token -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
)


@ModelBase.register("MistralLarge5ForCausalLM")
class MistralLarge5Model(MistralModel):
    """Mistral Large 5 (NemoChonk previews) from the lab's own layout (params.json, consolidated safetensors,
    tekken.json), text path only.

    The checkpoint's `layers.N` index the symbols of `hybrid_layer_pattern` (a mixer `M` or `*`, or the FFN `-`
    or `E` that follows one), and a GGUF block is one mixer and its FFN; the lab's loader maps a tensor to the block
    of its symbol (`blocks_of_sublayers`). As stored, a latent MoE is under the id of the mixer before it (its own
    `E` id has no tensor) and a dense FFN under its own: so a tensor goes by its name to its block's mixer or FFN,
    whichever id it is under. Weights with a `qscale_weight` beside
    them are quantised to e4m3 with that UE8M0 block scale, as the lab's engine does when it loads them
    (`quantize_weight_to_mxfp8`), and the exact product is written in the output type (BF16 holds it). The
    routed experts are 4-bit codes with E8M0 scales per 32, repacked into GGML_TYPE_MXFP4 bit for bit. Left
    out by name: the vision encoder and adapter.

    The draft layer (`mtp_*`, params.json's `mtp` block) is written as the block after the trunk's, with
    `nextn_predict_layers` 1 and `nextn_predict_depth` the block's `depth`, as the lab's engine builds it
    (`get_mistral_large_5_mtp_config`, `MistralLarge5MTP`): `mtp_linear` -> nextn.eh_proj, `mtp_norm_e` / `mtp_norm_h`
    -> nextn.enorm / nextn.hnorm (norm_strategy megatron), `mtp_norm` -> nextn.shared_head_norm, and the one layer's
    sparse attention with its own indexer and its latent MoE under the text path's names, with no wide residual. The
    embedding and the head are the target's. --no-mtp leaves the draft layer out.
    """
    supports_mtp_export = True
    model_arch = gguf.MODEL_ARCH.MISTRAL_LARGE5
    model_name = "Mistral Large 5"

    # where a checkpoint tensor goes, by the part of its name after `layers.N.`
    MIXER_NAMES = {
        "attention_norm.weight": gguf.MODEL_TENSOR.ATTN_NORM,
        "attention_connection.reader.read_logit": gguf.MODEL_TENSOR.WRES_ATTN_READ,
        "attention_connection.writer.write_logit": gguf.MODEL_TENSOR.WRES_ATTN_WRITE,
        "attention_connection.writer.discount.retention_logit": gguf.MODEL_TENSOR.WRES_ATTN_RETAIN,
        "attention.wq.weight": gguf.MODEL_TENSOR.ATTN_Q,
        "attention.wk.weight": gguf.MODEL_TENSOR.ATTN_K,
        "attention.wv.weight": gguf.MODEL_TENSOR.ATTN_V,
        "attention.wo.weight": gguf.MODEL_TENSOR.ATTN_OUT,
        "attention.wo_gate.weight": gguf.MODEL_TENSOR.ATTN_GATE,
        "attention.w_decay.weight": gguf.MODEL_TENSOR.SSM_ALPHA,
        "attention.w_beta.weight": gguf.MODEL_TENSOR.SSM_BETA,
        "attention.decay.dt_bias": gguf.MODEL_TENSOR.SSM_DT,
        "attention.o_norm.weight": gguf.MODEL_TENSOR.SSM_NORM,
        "attention.indexer.wq_b.weight": gguf.MODEL_TENSOR.INDEXER_ATTN_Q_B,
        "attention.indexer.wk.weight": gguf.MODEL_TENSOR.INDEXER_ATTN_K,
        "attention.indexer.weights_proj.weight": gguf.MODEL_TENSOR.INDEXER_PROJ,
    }
    FFN_NAMES = {
        "ffn_norm.weight": gguf.MODEL_TENSOR.FFN_NORM,
        "ffn_connection.reader.read_logit": gguf.MODEL_TENSOR.WRES_FFN_READ,
        "ffn_connection.writer.write_logit": gguf.MODEL_TENSOR.WRES_FFN_WRITE,
        "ffn_connection.writer.discount.retention_logit": gguf.MODEL_TENSOR.WRES_FFN_RETAIN,
        "shortcut_moe_reader.read_logit": gguf.MODEL_TENSOR.WRES_SHORTCUT_READ,
        "shortcut_moe_pre_norm.weight": gguf.MODEL_TENSOR.FFN_SHORTCUT_NORM,
        "ffn.ffn.w1.weight": gguf.MODEL_TENSOR.FFN_UP,
        "ffn.ffn.w2.weight": gguf.MODEL_TENSOR.FFN_DOWN,
        "gate.weight": gguf.MODEL_TENSOR.FFN_GATE_INP,
        "router_biases": gguf.MODEL_TENSOR.FFN_EXP_PROBS_B,
        "routed_expert_down_proj.weight": gguf.MODEL_TENSOR.FFN_ROUTED_DOWN,
        "routed_expert_up_proj.weight": gguf.MODEL_TENSOR.FFN_ROUTED_UP,
        "routed_expert_norm.weight": gguf.MODEL_TENSOR.FFN_ROUTED_NORM,
        "shared_experts.w1.weight": gguf.MODEL_TENSOR.FFN_UP_SHEXP,
        "shared_experts.w2.weight": gguf.MODEL_TENSOR.FFN_DOWN_SHEXP,
    }
    LEFT_OUT = (
        ("vision_encoder.", "the vision encoder: the text path only"),
        ("vision_language_adapter.", "the vision adapter: the text path only"),
        ("patch_merger.", "the vision patch merger: the text path only"),
        ("pre_mm_projector_norm.", "the vision projector norm: the text path only"),
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # MistralModel falls back to the LLAMA arch for params.json without llama_4_scaling
        self.model_arch = gguf.MODEL_ARCH.MISTRAL_LARGE5
        self.gguf_writer.arch = gguf.MODEL_ARCH_NAMES[self.model_arch]
        self.gguf_writer.add_architecture()

        hp = self.hparams
        self.pattern: str = hp["hybrid_layer_pattern"]
        if len(self.pattern) != hp["n_layers"]:
            raise ValueError(f"hybrid_layer_pattern has {len(self.pattern)} symbols, n_layers is {hp['n_layers']}")
        for name, value, required in (
            ("layer_naming_convention", hp.get("layer_naming_convention"), "megatron"),
            ("ffn_type", hp.get("ffn_type"), "squared_relu"),
            ("nope", hp.get("nope"), "nope"),
            ("moe.shortcut_moe_pos1", hp["moe"].get("shortcut_moe_pos1"), True),
            ("moe.expert_latent_rms_norm", hp["moe"].get("expert_latent_rms_norm"), True),
            ("moe.renorm_strategy", hp["moe"].get("renorm_strategy", "NORMALIZED_SIGMOID"), "NORMALIZED_SIGMOID"),
            ("moe.num_expert_groups", hp["moe"].get("num_expert_groups", 1), 1),
            ("gdp.output_gate", hp["gdp"].get("output_gate"), "mamba2"),
            ("gdp.decay.activation", (hp["gdp"].get("decay") or {}).get("activation", "softplus"), "softplus"),
            ("gdp.n_v_heads", hp["gdp"]["n_v_heads"], hp["gdp"]["n_qk_heads"]),
            ("tied_embeddings", hp.get("tied_embeddings", False), False),
        ):
            if value != required:
                raise ValueError(f"Mistral Large 5 conversion expects {name}={required!r}, got {value!r}")

        # each symbol's block, and each block's mixer and FFN symbols (layer_pattern.py)
        self.sub_block: list[int] = []
        self.block_mixer: list[str] = []
        self.block_ffn: list[str] = []
        for at, sym in enumerate(self.pattern):
            if sym in "M*":
                self.block_mixer.append(sym)
                self.block_ffn.append("")
            elif sym in "-E" and self.block_ffn and self.block_ffn[-1] == "":
                self.block_ffn[-1] = sym
            else:
                raise ValueError(f"unexpected {sym!r} at {at} of hybrid_layer_pattern")
            self.sub_block.append(len(self.block_mixer) - 1)
        self.n_block = len(self.block_mixer)

        # the indexer sharing is one entry a symbol; only the mixers' entries are read (mistral.py)
        dsa = hp.get("dsa") or {}
        sharing = (dsa.get("sharing") or "full").split(",")
        if len(sharing) != len(self.pattern):
            if len(self.pattern) % len(sharing) != 0:
                raise ValueError(f"dsa.sharing of {len(sharing)} entries for a pattern of {len(self.pattern)}")
            sharing = sharing * (len(self.pattern) // len(sharing))
        mode = [m for m, sym in zip(sharing, self.pattern) if sym in "M*"]
        self.block_indexer_full = [s == "*" and m == "full" for s, m in zip(self.block_mixer, mode)]
        self.block_sparse = [s == "*" and m in ("full", "shared") for s, m in zip(self.block_mixer, mode)]
        if any(s == "*" and not sp for s, sp in zip(self.block_mixer, self.block_sparse)):
            raise ValueError("a dense attention block (dsa.sharing 'off' on a '*' symbol) is not supported yet")

        self.mtp = self._draft_config(hp, dsa)
        self.n_draft = int(self.mtp["n_layers"]) if self.mtp is not None else 0

        self.block_count = self.n_block + self.n_draft
        self.tensor_map = gguf.get_tensor_name_map(self.model_arch, self.block_count)
        self.left_out: dict[str, str] = {}
        self.n_mxfp8 = 0
        self.n_mxfp8_changed = 0

    # the keys of params.json's `mtp` block this converter reads, and the values it takes (get_mistral_large_5_mtp_config)
    DRAFT_KEYS = ("n_layers", "depth", "ragged_attention", "target_activation_layers", "norm_strategy", "dspark", "is_moe",
                  "nope", "shortcut_moe", "dsa", "index_share_for_mtp_iteration")
    DRAFT_DSA_SAME = ("topk", "n_heads", "head_dim", "rope_head_dim", "match_nope", "ssmax_scaling", "norm_eps", "fp8_indexer")

    def _draft_config(self, hp: dict, dsa: dict) -> dict | None:
        """params.json's `mtp` block when the draft layer is written, checked against what the graph runs; None when
        the checkpoint has none or --no-mtp leaves it out."""
        mtp = hp.get("mtp") or None
        if mtp is None:
            return None
        if self.mtp_only:
            raise ValueError("Mistral Large 5: the draft layer is written with the text tensors, there is no draft-only "
                             "file (--mtp); --no-mtp leaves it out")
        if self.no_mtp:
            return None
        unknown = sorted(set(mtp) - set(self.DRAFT_KEYS))
        if unknown:
            raise ValueError(f"Mistral Large 5 draft layer: params.json's mtp block has keys this converter does not know: {unknown}")
        mdsa = mtp.get("dsa") or {}
        for name, value, ok in (
            ("mtp.dspark", mtp.get("dspark"), mtp.get("dspark") is None),
            ("mtp.n_layers", mtp.get("n_layers"), mtp.get("n_layers") == 1),
            ("mtp.depth", mtp.get("depth"), isinstance(mtp.get("depth"), int) and mtp["depth"] >= 1),
            ("mtp.norm_strategy", mtp.get("norm_strategy", "eagle"), mtp.get("norm_strategy", "eagle") == "megatron"),
            ("mtp.is_moe", mtp.get("is_moe", False), mtp.get("is_moe", False) is True),
            ("mtp.ragged_attention", mtp.get("ragged_attention"), mtp.get("ragged_attention") is None),
            ("mtp.target_activation_layers", mtp.get("target_activation_layers"),
             mtp.get("target_activation_layers") in (None, "-1")),
            ("mtp.nope", mtp.get("nope", "nope"), mtp.get("nope", "nope") == "nope"),
            ("mtp.index_share_for_mtp_iteration", mtp.get("index_share_for_mtp_iteration"),
             not mtp.get("index_share_for_mtp_iteration", False)),
            ("mtp.dsa.topk", mdsa.get("topk"), bool(mdsa.get("topk")) and bool(dsa.get("topk"))),
            ("mtp.dsa.sharing", mdsa.get("sharing"), mdsa.get("sharing") is None),
        ):
            if not ok:
                raise ValueError(f"Mistral Large 5 draft layer: {name}={value!r} is not supported")
        # one indexer geometry in the GGUF: the draft layer's must be the text path's (it is in both previews)
        for key in self.DRAFT_DSA_SAME:
            if mdsa.get(key) != dsa.get(key):
                raise ValueError(f"Mistral Large 5 draft layer: mtp.dsa.{key}={mdsa.get(key)!r} differs from the text "
                                 f"path's dsa.{key}={dsa.get(key)!r}")
        return mtp

    def set_vocab(self):
        self.disable_mistral_community_chat_template = True
        self._set_vocab_mistral()
        self.gguf_writer.add_chat_template(ML5_CHAT_TEMPLATE)

    def dequant_model(self):
        # the qscale_weight pairs are quantised in modify_tensors, as the lab's loader does
        return

    def set_gguf_parameters(self):
        hp = self.hparams
        gdp, moe, wres = hp["gdp"], hp["moe"], hp["residual"]["wide_residual"]
        dsa = hp.get("dsa") or {}
        w = self.gguf_writer
        arch = w.arch

        w.add_block_count(self.block_count)
        w.add_context_length(hp.get("max_position_embeddings") or hp.get("max_seq_len"))
        w.add_embedding_length(hp["dim"])
        # the draft layer is a sparse attention block with a latent MoE
        ffn_sym = self.block_ffn + ["E"] * self.n_draft
        mixer_sym = self.block_mixer + ["*"] * self.n_draft
        w.add_feed_forward_length([hp["hidden_dim"] if f == "-" else (moe["expert_hidden_dim"] * moe.get("num_shared_experts", 1) if f == "E" else 0) for f in ffn_sym])
        w.add_head_count(hp["n_heads"])
        w.add_head_count_kv([hp["n_kv_heads"] if s == "*" else 0 for s in mixer_sym])
        w.add_key_length(hp["head_dim"])
        w.add_value_length(hp.get("v_head_dim") or hp["head_dim"])
        w.add_layer_norm_rms_eps(hp["norm_eps"])
        w.add_vocab_size(hp["vocab_size"])
        w.add_file_type(self.ftype)

        w.add_string(gguf.Keys.ML5.LAYER_PATTERN.format(arch=arch), self.pattern)
        w.add_uint32(gguf.Keys.ML5.WIDE_RES_COUNT.format(arch=arch), wres["num_residuals"])
        w.add_float32(gguf.Keys.ML5.WIDE_RES_FORGET.format(arch=arch), float(wres["retention"]["max_forget"]))
        w.add_float32(gguf.Keys.ML5.ACT_TANH_CLAMP.format(arch=arch), float(hp["squared_relu_tanh_clamp_scale"]))

        # gated DeltaProduct: the names of qwen3next (state size = key head, groups = key heads, rank = value
        # heads, inner = value heads * value head)
        w.add_ssm_conv_kernel(gdp["conv_kernel_size"])
        w.add_ssm_state_size(gdp["qk_head_dim"])
        w.add_ssm_group_count(gdp["n_qk_heads"])
        w.add_ssm_time_step_rank(gdp["n_v_heads"])
        w.add_ssm_inner_size(gdp["n_v_heads"] * gdp["v_head_dim"])
        w.add_uint32(gguf.Keys.ML5.HOUSEHOLDER_COUNT.format(arch=arch), gdp.get("num_householder", 1))
        lower = (gdp.get("decay") or {}).get("lower_bound", gdp.get("decay_lower_bound"))
        if lower is not None:
            w.add_float32(gguf.Keys.ML5.DECAY_LOWER_BOUND.format(arch=arch), float(lower))

        if dsa.get("topk"):
            w.add_indexer_head_count(dsa["n_heads"])
            w.add_indexer_key_length(dsa["head_dim"])
            w.add_indexer_top_k(dsa["topk"])
            # the draft layer has an indexer of its own (index_topk_pattern ["F"])
            w.add_indexer_types(self.block_indexer_full + [True] * self.n_draft)
            w.add_layer_norm_eps(dsa.get("norm_eps", 1e-6))
            # the lab's engine keeps K and V in an FP8 cache and runs the indexer in FP8 when these say so
            w.add_bool(gguf.Keys.ML5.FP8_KV_CACHE.format(arch=arch), bool(dsa.get("fp8_kv_cache", False)))
            w.add_bool(gguf.Keys.ML5.FP8_INDEXER.format(arch=arch), bool(dsa.get("fp8_indexer", True)))

        w.add_expert_count(moe["num_experts"])
        w.add_expert_used_count(moe["num_experts_per_tok"])
        w.add_expert_feed_forward_length(moe["expert_hidden_dim"])
        w.add_expert_shared_count(moe.get("num_shared_experts", 1))
        w.add_expert_weights_scale(float(moe.get("routed_scale", 1.0)))
        w.add_expert_weights_norm(True)
        w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
        w.add_uint32(gguf.Keys.LLM.EXPERT_LATENT_LENGTH.format(arch=arch), moe["expert_latent_dim"])
        w.add_bool(gguf.Keys.ML5.EXPERT_BIAS_LOGITS.format(arch=arch), moe.get("router_bias_space", "logit") == "logit")
        if not moe.get("use_load_balancing_bias", True):
            raise ValueError("Mistral Large 5 conversion expects use_load_balancing_bias")

        if self.mtp is not None:
            w.add_nextn_predict_layers(self.n_draft)
            w.add_nextn_predict_depth(int(self.mtp["depth"]))
            w.add_bool(gguf.Keys.ML5.NEXTN_FP8_KV_CACHE.format(arch=arch), bool(self.mtp["dsa"].get("fp8_kv_cache", False)))
            # the lab's loader refuses a shortcut tensor without mtp.shortcut_moe; the graph reads the shortcut from the
            # tensor's presence, so the two must agree
            for i in range(self.n_draft):
                has = f"mtp_layers.{i}.shortcut_moe_pre_norm.weight" in self.model_tensors
                if has != bool(self.mtp.get("shortcut_moe", False)):
                    raise ValueError(f"Mistral Large 5 draft layer {i}: mtp.shortcut_moe is "
                                     f"{bool(self.mtp.get('shortcut_moe', False))}, the shortcut norm is "
                                     f"{'present' if has else 'absent'}")

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        # keep the checkpoint's own names: modify_tensors maps them
        return item

    def _left_out(self, name: str) -> str | None:
        for prefix, why in self.LEFT_OUT:
            if name.startswith(prefix):
                return why
        if name.startswith("mtp_") and self.mtp is None:
            return "the draft layer: --no-mtp" if self.no_mtp else "the draft layer: params.json has no mtp block"
        return None

    def _mxfp8(self, name: str, data_torch: Tensor) -> Tensor:
        """A weight with a `qscale_weight` beside it, quantised as the lab's loader does."""
        scale_name = name.removesuffix(".weight") + ".qscale_weight"
        if not name.endswith(".weight") or scale_name not in self.model_tensors or os.environ.get("NEMOCHONK_NO_MXFP8", "0") == "1":
            # NEMOCHONK_NO_MXFP8=1 keeps the weights as stored, for a comparison with the rounded ones
            return data_torch
        scale = LazyTorchTensor.to_eager(self.model_tensors[scale_name]())
        weight = LazyTorchTensor.to_eager(data_torch)
        data_torch = self.e4m3_block_round(weight, scale)
        self.n_mxfp8 += 1
        self.n_mxfp8_changed += int(torch.count_nonzero(data_torch != weight.float()))
        return data_torch

    # what a draft layer has not: wide residual connections, a gated DeltaProduct mixer, a dense FFN
    DRAFT_NOT = (
        gguf.MODEL_TENSOR.WRES_ATTN_READ, gguf.MODEL_TENSOR.WRES_ATTN_WRITE, gguf.MODEL_TENSOR.WRES_ATTN_RETAIN,
        gguf.MODEL_TENSOR.WRES_FFN_READ, gguf.MODEL_TENSOR.WRES_FFN_WRITE, gguf.MODEL_TENSOR.WRES_FFN_RETAIN,
        gguf.MODEL_TENSOR.WRES_SHORTCUT_READ, gguf.MODEL_TENSOR.ATTN_GATE, gguf.MODEL_TENSOR.SSM_ALPHA,
        gguf.MODEL_TENSOR.SSM_BETA, gguf.MODEL_TENSOR.SSM_DT, gguf.MODEL_TENSOR.SSM_NORM, gguf.MODEL_TENSOR.FFN_UP,
        gguf.MODEL_TENSOR.FFN_DOWN,
    )

    # the draft layer's own tensors outside mtp_layers
    DRAFT_TOP = {
        "mtp_linear.weight": gguf.MODEL_TENSOR.NEXTN_EH_PROJ,
        "mtp_norm_e.weight": gguf.MODEL_TENSOR.NEXTN_ENORM,
        "mtp_norm_h.weight": gguf.MODEL_TENSOR.NEXTN_HNORM,
        "mtp_norm.weight": gguf.MODEL_TENSOR.NEXTN_SHARED_HEAD_NORM,
    }

    def _draft_tensor(self, data_torch: Tensor, name: str) -> Iterable[tuple[str, Tensor]]:
        """`mtp_*` (map_ml5_mtp_weight_name): the draft layer N of `mtp_layers.N` is the GGUF block after the trunk."""
        if name in self.DRAFT_TOP:
            yield self.format_tensor_name(self.DRAFT_TOP[name], self.n_block), self._mxfp8(name, data_torch)
            return
        found = re.fullmatch(r"mtp_layers\.(\d+)\.(.+)", name)
        if found is None or int(found.group(1)) >= self.n_draft:
            raise ValueError(f"draft tensor {name!r} has no place in the GGUF")
        blk, rest = self.n_block + int(found.group(1)), found.group(2)
        data_torch = self._mxfp8(name, data_torch)
        if rest in ("attention.indexer.q_input_norm.weight", "attention.indexer.q_input_norm.bias",
                    "attention.indexer.k_norm.weight", "attention.indexer.k_norm.bias"):
            key = gguf.MODEL_TENSOR.INDEXER_Q_NORM if ".q_input_norm." in rest else gguf.MODEL_TENSOR.INDEXER_K_NORM
            yield self.format_tensor_name(key, blk, ".weight" if rest.endswith(".weight") else ".bias"), data_torch
            return
        key = self.MIXER_NAMES.get(rest) or self.FFN_NAMES.get(rest)
        # one residual stream (MistralLarge5MTPDecoderLayer), a sparse attention mixer and a latent MoE
        if key is None or key in self.DRAFT_NOT:
            raise ValueError(f"draft tensor {name!r} ({rest!r}) has no place in the draft layer")
        if key == gguf.MODEL_TENSOR.FFN_EXP_PROBS_B:
            yield self.format_tensor_name(key, blk, ".bias"), data_torch.float()
            return
        yield self.format_tensor_name(key, blk), data_torch

    @staticmethod
    def e4m3_block_round(weight: Tensor, scale: Tensor) -> Tensor:
        """`quantize_weight_to_mxfp8` and back: e4m3(clamp(w / s)) * s, in F32; the product is exact in BF16."""
        m, n = scale.shape
        bm, bn = weight.shape[0] // m, weight.shape[1] // n
        s = scale.float().view(m, 1, n, 1)
        bits = s.contiguous().view(torch.int32)
        if not bool(torch.all((bits & 0x807FFFFF) == 0)):
            raise ValueError("an MXFP8 weight scale is not a positive power of two")
        scaled = (weight.float().view(m, bm, n, bn) / s)
        q = scaled.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
        return (q * s).reshape(weight.shape)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        why = self._left_out(name)
        if why is not None:
            self.left_out[name] = why
            return

        if name.startswith("blk."):
            # made by generate_extra_tensors
            yield name, data_torch
            return
        if name.endswith(".qscale_weight"):
            # used with its weight
            return
        if re.search(r"\.experts\.\d+\.w[12]\.(weight|weight_scale)$", name):
            # written whole a layer by generate_extra_tensors
            return
        if name.startswith("mtp_"):
            yield from self._draft_tensor(data_torch, name)
            return

        if name == "tok_embeddings.weight":
            yield self.format_tensor_name(gguf.MODEL_TENSOR.TOKEN_EMBD), data_torch
            return
        if name == "output.weight":
            yield self.format_tensor_name(gguf.MODEL_TENSOR.OUTPUT), data_torch
            return
        if name == "norm.weight":
            yield self.format_tensor_name(gguf.MODEL_TENSOR.OUTPUT_NORM), data_torch
            return
        if name == "wide_residual_readout.read_logit":
            yield self.format_tensor_name(gguf.MODEL_TENSOR.OUTPUT_WRES_READ), data_torch.float()
            return

        found = re.fullmatch(r"layers\.(\d+)\.(.+)", name)
        if found is None:
            raise ValueError(f"tensor {name!r} has no place in the GGUF")
        sub, rest = int(found.group(1)), found.group(2)
        if sub >= len(self.sub_block):
            raise ValueError(f"tensor {name!r}: id {sub} is past the pattern's {len(self.sub_block)} symbols")
        blk = self.sub_block[sub]
        # the mixer's tensors by their names, the FFN's the rest, whichever id of the block they are under
        is_mixer = rest.startswith(("attention.", "attention_norm.", "attention_connection."))
        sym = self.block_mixer[blk] if is_mixer else self.block_ffn[blk]
        if not sym:
            raise ValueError(f"tensor {name!r}: block {blk} has no FFN for it")

        data_torch = self._mxfp8(name, data_torch)

        if is_mixer:
            if sym != "M" and (rest.startswith("attention.decay.") or "_conv1d." in rest or rest.startswith(
                    ("attention.w_decay.", "attention.w_beta.", "attention.wo_gate.", "attention.o_norm."))):
                raise ValueError(f"tensor {name!r}: a gated DeltaProduct tensor in a sparse attention block")
            if rest == "attention.decay.A_log":
                # ssm_a holds -exp(A_log), as compute_log_decay uses it
                yield self.format_tensor_name(gguf.MODEL_TENSOR.SSM_A, blk, suffix=""), -torch.exp(data_torch.float())
                return
            if rest in ("attention.q_conv1d.weight", "attention.k_conv1d.weight", "attention.v_conv1d.weight"):
                # fused in generate_extra_tensors, q then k then v as the engine stacks them
                return
            if rest in ("attention.indexer.q_input_norm.weight", "attention.indexer.q_input_norm.bias",
                        "attention.indexer.k_norm.weight", "attention.indexer.k_norm.bias"):
                key = gguf.MODEL_TENSOR.INDEXER_Q_NORM if ".q_input_norm." in rest else gguf.MODEL_TENSOR.INDEXER_K_NORM
                suffix = ".weight" if rest.endswith(".weight") else ".bias"
                yield self.format_tensor_name(key, blk, suffix), data_torch
                return
            key = self.MIXER_NAMES.get(rest)
        else:
            key = self.FFN_NAMES.get(rest)
        if key is None:
            raise ValueError(f"tensor {name!r} ({rest!r} of a {sym!r} block) has no place in the GGUF")
        if key in (gguf.MODEL_TENSOR.WRES_ATTN_READ, gguf.MODEL_TENSOR.WRES_ATTN_WRITE, gguf.MODEL_TENSOR.WRES_ATTN_RETAIN,
                   gguf.MODEL_TENSOR.WRES_FFN_READ, gguf.MODEL_TENSOR.WRES_FFN_WRITE, gguf.MODEL_TENSOR.WRES_FFN_RETAIN,
                   gguf.MODEL_TENSOR.WRES_SHORTCUT_READ, gguf.MODEL_TENSOR.SSM_DT, gguf.MODEL_TENSOR.FFN_EXP_PROBS_B):
            data_torch = data_torch.float()
        suffix = ".bias" if key in (gguf.MODEL_TENSOR.FFN_EXP_PROBS_B, gguf.MODEL_TENSOR.SSM_DT) else ".weight"
        yield self.format_tensor_name(key, blk, suffix), data_torch

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        # the router runs in FP32 in the lab's engine (GateLinear, force_fp32_compute)
        if new_name.endswith("ffn_gate_inp.weight"):
            return gguf.GGMLQuantizationType.F32
        return super().tensor_force_quant(name, new_name, bid, n_dims)

    def _block_id_holding(self, blk: int, rest: str) -> int:
        """The id among the block's symbols under which the checkpoint stores `layers.<id>.<rest>`."""
        found = [sub for sub, b in enumerate(self.sub_block) if b == blk and f"layers.{sub}.{rest}" in self.model_tensors]
        if len(found) != 1:
            raise ValueError(f"block {blk}: `{rest}` is under {len(found)} of its ids, expected one")
        return found[0]

    def generate_extra_tensors(self) -> Iterable[tuple[str, Tensor]]:
        # the experts of each MoE symbol, one MXFP4 tensor a projection, streamed an expert at a time; for tests,
        # NEMOCHONK_EXPERTS_F32=1 writes their decoded values as F32 instead (lab: dequantize_mxfp4_e8m0)
        n_expert = self.hparams["moe"]["num_experts"]
        experts_f32 = os.environ.get("NEMOCHONK_EXPERTS_F32", "0") == "1"
        # the trunk's MoE blocks by the id that holds them, then the draft layers'
        prefixes = [(blk, f"layers.{self._block_id_holding(blk, 'experts.0.w1.weight')}.")
                    for blk, ffn in enumerate(self.block_ffn) if ffn == "E"]
        prefixes += [(self.n_block + i, f"mtp_layers.{i}.") for i in range(self.n_draft)]
        for blk, pre in prefixes:
            for proj, key in (("w1", gguf.MODEL_TENSOR.FFN_UP_EXP), ("w2", gguf.MODEL_TENSOR.FFN_DOWN_EXP)):
                names = [f"{pre}experts.{e}.{proj}" for e in range(n_expert)]
                pairs = [(self.model_tensors[n + ".weight"], self.model_tensors[n + ".weight_scale"]) for n in names]
                if experts_f32:
                    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
                    full = []
                    for wt, sc in pairs:
                        raw = LazyTorchTensor.to_eager(wt()).view(torch.uint8)
                        scale = LazyTorchTensor.to_eager(sc()).view(torch.uint8)
                        vals = torch.stack((lut[(raw & 0xF).long()], lut[(raw >> 4).long()]), dim=-1).view(*scale.shape, 32)
                        vals = vals * torch.pow(2.0, scale.float() - 127.0).unsqueeze(-1)
                        full.append(vals.reshape(raw.shape[0], -1))
                    self.gguf_writer.add_tensor(self.format_tensor_name(key, blk), torch.stack(full).numpy(),
                                                raw_dtype=gguf.GGMLQuantizationType.F32)
                    continue
                rows, packed_cols = pairs[0][0]().shape

                def chunks(pairs=pairs) -> Iterable[np.ndarray]:
                    for wt, sc in pairs:
                        yield self.repack_mxfp4_blocks(LazyTorchTensor.to_eager(wt()), LazyTorchTensor.to_eager(sc()))
                data = cast(np.ndarray, _StreamedBytes((len(pairs), rows, packed_cols * 2 // 32 * 17), chunks))
                self.gguf_writer.add_tensor(self.format_tensor_name(key, blk), data, raw_dtype=gguf.GGMLQuantizationType.MXFP4)

        # the convolution of each M symbol: q, k and v stacked, [channels, width] -> ggml {width, channels}
        for blk, mixer in enumerate(self.block_mixer):
            if mixer != "M":
                continue
            sub = self._block_id_holding(blk, "attention.q_conv1d.weight")
            parts = [LazyTorchTensor.to_eager(self.model_tensors[f"layers.{sub}.attention.{p}_conv1d.weight"]()) for p in "qkv"]
            yield self.format_tensor_name(gguf.MODEL_TENSOR.SSM_CONV1D, blk), torch.cat(parts, dim=0).float()

    def prepare_tensors(self):
        super().prepare_tensors()
        logger.info(f"MXFP8 weights quantised as the lab's loader does: {self.n_mxfp8} tensors, "
                    f"{self.n_mxfp8_changed} values changed by the rounding")
        for name, why in sorted(self.left_out.items()):
            logger.debug(f"left out: {name}: {why}")
        counts: dict[str, int] = {}
        for why in self.left_out.values():
            counts[why] = counts.get(why, 0) + 1
        for why, n in counts.items():
            logger.info(f"left out {n} tensors: {why}")
        report = Path(os.environ.get("NEMOCHONK_REPORT", str(self.dir_model / "nemochonk_convert_report.json")))
        try:
            report.write_text(json.dumps({"mxfp8_tensors": self.n_mxfp8, "mxfp8_values_changed": self.n_mxfp8_changed,
                                          "left_out": self.left_out}, indent=1))
        except OSError:
            logger.warning(f"could not write {report}")
