#include "models.h"
#include "../llama-memory-hybrid-iswa.h"

void llama_model_inkling2::load_arch_hparams(llama_model_loader & ml) {
    // a file written by llama-gguf-stack-attn: the stacked weights are in the file (file_stack)
    uint32_t stacked = 0;
    ml.get_key(LLM_KV_ATTN_STACKED, stacked, false);
    attn_stacked_file = stacked != 0;
    stacked = 0;
    ml.get_key(LLM_KV_LOOP_CTRL_STACKED, stacked, false);
    loop_stacked_file = stacked != 0;

    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_QK_CLIP,           hparams.f_qk_clip);
    ml.get_key(LLM_KV_ATTN_RES_BLOCK_SIZE,         hparams.attn_res_block_size);
    ml.get_key(LLM_KV_SHORTCONV_L_CACHE,           hparams.n_shortconv_l_cache);

    // relative-position bias, and the log-scaled positions of the full-attention layers
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_LENGTH, hparams.n_relative);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_EXTENT, hparams.n_relative_extent);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_CLIP,   hparams.f_relative_clip);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_FLOOR, hparams.n_log_scale_floor);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_ALPHA, hparams.f_log_scale_alpha);

    // the embedding and output tensors are padded past the vocabulary
    ml.get_key(LLM_KV_VOCAB_SIZE,          hparams.n_vocab_padded);
    ml.get_key(LLM_KV_VOCAB_SIZE_UNPADDED, hparams.n_vocab_unpadded);

    // MoE
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    ml.get_key(LLM_KV_ACTIVATION_SITU_BETA,        hparams.situ_beta);
    ml.get_key(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, hparams.situ_linear_beta);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale, false);

    hparams.f_final_logit_softcapping = 0.0f;
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING, hparams.f_final_logit_softcapping, false);

    // sliding window
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,         hparams.n_swa);
    ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);

    uint32_t n_pattern = 0;
    ml.get_arr_n(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, n_pattern);

    if (n_pattern != hparams.n_layer() || !hparams.n_relative || !hparams.n_relative_extent || !hparams.n_swa ||
        !hparams.attn_res_block_size || !hparams.n_log_scale_floor || hparams.n_shortconv_l_cache < 2 ||
        hparams.n_shortconv_l_cache > 64 || hparams.n_relative_extent > INT32_MAX || hparams.n_swa > INT32_MAX ||
        !hparams.n_vocab_unpadded || hparams.n_vocab_unpadded > hparams.n_vocab_padded) {
        throw std::runtime_error("inkling2: invalid dimensions, vocabulary, or layer pattern");
    }

    for (float value : {hparams.f_norm_rms_eps, hparams.f_qk_clip, hparams.f_relative_clip, hparams.situ_beta, hparams.situ_linear_beta}) {
        if (!std::isfinite(value) || value <= 0.0f) {
            throw std::runtime_error("inkling2: normalization, clipping and scaling parameters must be finite and positive");
        }
    }

    if (!std::isfinite(hparams.f_log_scale_alpha) || hparams.f_log_scale_alpha < 0.0f) {
        throw std::runtime_error("inkling2: invalid logarithmic scale");
    }

    hparams.swa_type                = LLAMA_SWA_TYPE_STANDARD;
    hparams.expert_router_f32       = true;
    hparams.expert_weights_norm_eps = 1e-20f;

    // no RoPE, the relative-position bias carries the positions
    hparams.rope_pattern.fill(false);

    // the convolution state keeps K, V, the attention output and the FFN output of the widest layer
    uint64_t n_channels_max = 0;

    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (!hparams.n_head_kv(il) || hparams.n_head(il) % hparams.n_head_kv(il) ||
            hparams.n_embd_head_k(il) != hparams.n_embd_head_v(il) || !hparams.n_expert_used(il) ||
            hparams.n_expert_used(il) > hparams.n_expert || !hparams.n_ff_exp(il)) {
            throw std::runtime_error("inkling2: invalid attention or expert dimensions");
        }

        n_channels_max = std::max<uint64_t>(n_channels_max, 2ull * hparams.n_embd_k_gqa(il) + 2ull * hparams.n_embd);
    }

    if (n_channels_max * (hparams.n_shortconv_l_cache - 1) > UINT32_MAX) {
        throw std::runtime_error("inkling2: convolution state is too large");
    }

    hparams.n_sconv_channels = n_channels_max;

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_inkling2::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    // the parts of the stacks of a stacked file are not in the file: views of their stacks' rows, made below
    const int fpart = attn_stacked_file ? TENSOR_NOT_REQUIRED : 0;

    if (hparams.n_vocab_unpadded != vocab.n_tokens()) {
        throw std::runtime_error("inkling2: tokenizer size must equal the unpadded vocabulary size");
    }

    const int64_t n_vocab_padded = hparams.n_vocab_padded;
    const int64_t n_rel          = hparams.n_relative;
    const int64_t n_conv         = hparams.n_shortconv_l_cache;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,      "weight"),    {n_embd, n_vocab_padded}, 0);
    tok_norm = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD_NORM, "weight", 0), {n_embd}, 0);

    // output
    output           = create_tensor(tn(LLM_TENSOR_OUTPUT,           "weight"), {n_embd, n_vocab_padded}, 0);
    prec_policy.set_acc(output, GGML_PREC_F32);
    output_norm      = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,      "weight"), {n_embd}, 0);
    output_res_query = create_tensor(tn(LLM_TENSOR_OUTPUT_RES_QUERY, "weight"), {n_embd}, TENSOR_NO_SCALE);

    for (int i = 0; i < n_layer_phys(); ++i) {
        auto & layer = layers[i];

        const int64_t n_head      = hparams.n_head(i);
        const int64_t n_head_kv   = hparams.n_head_kv(i);
        const int64_t n_embd_head = hparams.n_embd_head_k(i);
        const int64_t n_ff_exp    = hparams.n_ff_exp(i);
        const int64_t n_extent    = hparams.is_swa(i) ? hparams.n_swa : hparams.n_relative_extent;

        // attention
        layer.wq        = create_tensor(tn(LLM_TENSOR_ATTN_Q,    "weight", i), {n_embd, n_embd_head*n_head}, fpart);
        layer.wk        = create_tensor(tn(LLM_TENSOR_ATTN_K,    "weight", i), {n_embd, n_embd_head*n_head_kv}, fpart);
        layer.wv        = create_tensor(tn(LLM_TENSOR_ATTN_V,    "weight", i), {n_embd, n_embd_head*n_head_kv}, fpart);
        layer.wo        = create_tensor(tn(LLM_TENSOR_ATTN_OUT,  "weight", i), {n_embd_head*n_head, n_embd}, 0);
        layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, n_embd_head*n_head}, fpart);

        layer.attn_q_clip    = create_tensor(tn(LLM_TENSOR_ATTN_Q_CLIP,    "weight", i), {n_embd_head, n_head}, 0);
        layer.attn_sink_proj = create_tensor(tn(LLM_TENSOR_ATTN_SINK_PROJ, "weight", i), {n_embd, n_head}, fpart);

        // relative-position bias
        layer.attn_rel      = create_tensor(tn(LLM_TENSOR_ATTN_REL,      "weight", i), {n_embd, n_rel*n_head}, fpart);
        layer.attn_rel_bias = create_tensor(tn(LLM_TENSOR_ATTN_REL_BIAS, "weight", i), {n_rel, n_extent}, fpart | TENSOR_NO_SCALE);
        layer.attn_rel_clip = create_tensor(tn(LLM_TENSOR_ATTN_REL_CLIP, "weight", i), {n_rel, n_head}, 0);

        // short convolutions
        layer.attn_k_conv    = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV,    "weight", i), {n_conv, n_embd_head*n_head_kv}, 0);
        layer.attn_v_conv    = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV,    "weight", i), {n_conv, n_embd_head*n_head_kv}, 0);
        layer.attn_post_conv = create_tensor(tn(LLM_TENSOR_ATTN_POST_CONV, "weight", i), {n_conv, n_embd}, 0);
        layer.ffn_post_conv  = create_tensor(tn(LLM_TENSOR_FFN_POST_CONV,  "weight", i), {n_conv, n_embd}, 0);

        if (hparams.is_swa(i)) {
            layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        } else {
            // full-attention layers: separate Q, K and V input norms, and input-dependent taps for the K and V convolutions
            layer.attn_q_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_Q_INP_NORM,  "weight", i), {n_embd}, fpart);
            layer.attn_k_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_K_INP_NORM,  "weight", i), {n_embd}, fpart);
            layer.attn_v_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_V_INP_NORM,  "weight", i), {n_embd}, fpart);
            layer.attn_k_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV_PROJ, "weight", i), {n_embd, n_conv*n_head_kv}, 0);
            layer.attn_v_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV_PROJ, "weight", i), {n_embd, n_conv*n_head_kv}, 0);
        }

        // block attention residuals
        if (i > 0) {
            layer.attn_res_query = create_tensor(tn(LLM_TENSOR_ATTN_RES_QUERY, "weight", i), {n_embd, hparams.is_swa(i) ? 1 : 3}, TENSOR_NO_SCALE);
        }
        layer.ffn_res_query = create_tensor(tn(LLM_TENSOR_FFN_RES_QUERY, "weight", i), {n_embd}, TENSOR_NO_SCALE);

        // MoE
        layer.ffn_norm         = create_tensor(tn(LLM_TENSOR_FFN_NORM,         "weight", i), {n_embd}, 0);
        layer.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, 0);
        layer.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, TENSOR_NOT_REQUIRED);
        // the merged gate_up stack, or gate and up as stacks of their own where the file splits them over a plain and a rich
        // stack of other formats (tiered expert stacks, see create_tensor)
        if (ml.get_tensor_meta(tn(LLM_TENSOR_FFN_GATE_EXPS_HI, "weight", i).str().c_str())) {
            layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd, n_ff_exp, n_expert}, 0);
            layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd, n_ff_exp, n_expert}, 0);
        } else {
            layer.ffn_gate_up_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", i), {n_embd, 2*n_ff_exp, n_expert}, 0);
        }
        layer.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {n_ff_exp, n_embd, n_expert}, 0);

        // optional: rotated experts. The Hadamard block is the lowest set bit of the width, at most 1024
        auto rot_block = [](int64_t c) { return std::min<int64_t>(c & -c, 1024); };
        const int64_t b_lat = rot_block(n_embd), b_ff = rot_block(n_ff_exp);
        layer.ffn_rot_lat_signs = create_tensor(tn(LLM_TENSOR_FFN_ROT_LAT_SIGNS, "weight", i), {n_embd}, TENSOR_NOT_REQUIRED);
        layer.ffn_rot_lat_had   = create_tensor(tn(LLM_TENSOR_FFN_ROT_LAT_HAD,   "weight", i), {b_lat, b_lat}, TENSOR_NOT_REQUIRED | TENSOR_NO_SCALE);
        layer.ffn_rot_ff_signs  = create_tensor(tn(LLM_TENSOR_FFN_ROT_FF_SIGNS,  "weight", i), {n_ff_exp}, TENSOR_NOT_REQUIRED);
        layer.ffn_rot_ff_had    = create_tensor(tn(LLM_TENSOR_FFN_ROT_FF_HAD,    "weight", i), {b_ff, b_ff}, TENSOR_NOT_REQUIRED | TENSOR_NO_SCALE);
        GGML_ASSERT((layer.ffn_rot_lat_signs == nullptr) == (layer.ffn_rot_lat_had == nullptr));
        GGML_ASSERT((layer.ffn_rot_ff_signs  == nullptr) == (layer.ffn_rot_ff_had  == nullptr));

        if (attn_stacked_file) {
            if (attn_stacks.empty()) {
                attn_stacks.assign(n_layer_phys(), {});
            }
            auto & s = attn_stacks[i];
            const int64_t n_q = n_embd_head*n_head, n_kv = n_embd_head*n_head_kv;
            // [q; gate; k; v], or [q; gate] (k and v then in the file): the file's row count says which
            const ggml_tensor * m = ml.get_tensor_meta(tn(LLM_TENSOR_ATTN_QGKV_STACK, "weight", i).str().c_str());
            const bool four = m && m->ne[1] == 2*n_q + 2*n_kv;
            std::vector<stack_part> qgkv = { { &layer.wq, LLM_TENSOR_ATTN_Q, n_embd, n_q }, { &layer.wqkv_gate, LLM_TENSOR_ATTN_GATE, n_embd, n_q } };
            if (four) {
                qgkv.push_back({ &layer.wk, LLM_TENSOR_ATTN_K, n_embd, n_kv });
                qgkv.push_back({ &layer.wv, LLM_TENSOR_ATTN_V, n_embd, n_kv });
            }
            s.qgkv   = file_stack(ml, LLM_TENSOR_ATTN_QGKV_STACK, i, qgkv, 0);
            s.n_qgkv = s.qgkv ? (four ? 4 : 2) : 0;
            s.rel_sink = file_stack(ml, LLM_TENSOR_ATTN_REL_SINK_STACK, i,
                    { { &layer.attn_rel, LLM_TENSOR_ATTN_REL, n_embd, n_rel*n_head }, { &layer.attn_sink_proj, LLM_TENSOR_ATTN_SINK_PROJ, n_embd, n_head } }, 0);
            if (!hparams.is_swa(i)) {
                s.qkv_norm = file_stack(ml, LLM_TENSOR_ATTN_QKV_INP_NORM_STACK, i,
                        { { &layer.attn_q_inp_norm, LLM_TENSOR_ATTN_Q_INP_NORM, n_embd, 0 }, { &layer.attn_k_inp_norm, LLM_TENSOR_ATTN_K_INP_NORM, n_embd, 0 },
                          { &layer.attn_v_inp_norm, LLM_TENSOR_ATTN_V_INP_NORM, n_embd, 0 } }, 0);
            }
            s.rel_bias_pad = file_stack(ml, LLM_TENSOR_ATTN_REL_BIAS_PAD, i, { { &layer.attn_rel_bias, LLM_TENSOR_ATTN_REL_BIAS, n_rel, n_extent } }, 1);

            // every part now from the file or a view of a stack
            const ggml_tensor * need[] = { layer.wq, layer.wk, layer.wv, layer.wqkv_gate, layer.attn_sink_proj, layer.attn_rel, layer.attn_rel_bias };
            bool ok = true;
            for (const ggml_tensor * t : need) {
                ok = ok && t != nullptr;
            }
            if (!hparams.is_swa(i)) {
                ok = ok && layer.attn_q_inp_norm && layer.attn_k_inp_norm && layer.attn_v_inp_norm;
            }
            if (!ok) {
                throw std::runtime_error(format("inkling2: layer %d of a stacked file: an attention weight is neither in the file nor in a stack", i));
            }
        }
    }
}

ggml_tensor * llama_model_inkling2::file_stack(llama_model_loader & ml, llm_tensor t_stack, int il, const std::vector<stack_part> & parts, int64_t n_zero) {
    const LLM_TN tn(arch);
    const std::string name = tn(t_stack, "weight", il);
    const ggml_tensor * meta = ml.get_tensor_meta(name.c_str());
    if (!meta) {
        return nullptr;
    }
    int64_t rows = n_zero;
    for (const auto & p : parts) {
        rows += p.ne1 ? p.ne1 : 1;
    }
    for (const auto & p : parts) {
        if (*p.dst) {
            throw std::runtime_error(format("%s: %s is in the file and in the stack %s", __func__, tn(p.tensor, "weight", il).str().c_str(), name.c_str()));
        }
    }
    ggml_tensor * stack = create_tensor(tn(t_stack, "weight", il), {parts[0].ne0, rows}, 0);

    if (!stack_views_ctx) {
        ggml_init_params params = {
            /*.mem_size   =*/ ggml_tensor_overhead()*std::max<size_t>(ml.n_tensors*2, 64),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        stack_views_ctx.reset(ggml_init(params));
        if (!stack_views_ctx) {
            throw std::runtime_error("failed to create the context of the stacked weights' views");
        }
    }

    size_t offs = 0;
    for (const auto & p : parts) {
        ggml_tensor * v = p.ne1 ? ggml_view_2d(stack_views_ctx.get(), stack, p.ne0, p.ne1, stack->nb[1], offs)
                                : ggml_view_1d(stack_views_ctx.get(), stack, p.ne0, offs);
        ggml_set_name(v, tn(p.tensor, "weight", il).str().c_str());
        offs += ggml_nbytes(v);
        *p.dst = v;
        stack_views.push_back(v);
        tensors_by_name.emplace_back(ggml_get_name(v), v);
    }
    return stack;
}

// stack the attention weights that read one input (attn_stack): one matmul in place of 2-4 at decode, where the matmuls
// are a launch each (and, quantized, an activation quantization each). Every output row keeps its own dot product.
// LLAMA_STACKED_ATTN_DISABLE=1 at load keeps the weights apart
void llama_model_inkling2::pre_alloc_tensors(llama_model_loader & ml) {
    const char * disable = getenv("LLAMA_STACKED_ATTN_DISABLE");
    const bool   off     = disable && atoi(disable) != 0;

    if (attn_stacked_file) {
        // the stacks are the file's (load_arch_tensors); LLAMA_STACKED_ATTN_DISABLE=1 leaves them unused, the graph
        // then reads the parts (views of the stacks' rows) one matmul each
        if (off) {
            attn_stacks.assign(n_layer_phys(), {});
            LLAMA_LOG_INFO("%s: LLAMA_STACKED_ATTN_DISABLE set, the file's stacked attention weights are read as their parts\n", __func__);
            return;
        }
        int n_qgkv[5] = {}, n_rel_sink = 0, n_pad = 0, n_norm = 0;
        for (const auto & s : attn_stacks) {
            n_qgkv[s.n_qgkv]++;
            n_rel_sink += s.rel_sink != nullptr;
            n_norm     += s.qkv_norm != nullptr;
            n_pad      += s.rel_bias_pad != nullptr;
        }
        LLAMA_LOG_INFO("%s: stacked attention weights of %d layers from the file: [q; gate; k; v] %d, [q; gate] %d, [rel; sink] %d, "
                "q/k/v input norms %d, padded bias table %d\n", __func__, n_layer_phys(), n_qgkv[4], n_qgkv[2], n_rel_sink, n_norm, n_pad);
        return;
    }

    attn_stacks.assign(n_layer_phys(), {});

    if (off) {
        LLAMA_LOG_INFO("%s: LLAMA_STACKED_ATTN_DISABLE set, the attention weights stay apart\n", __func__);
        return;
    }

    int n_qgkv[5] = {}, n_rel_sink = 0, n_pad = 0, n_norm = 0;
    for (int il = 0; il < n_layer_phys(); ++il) {
        auto & l = layers[il];
        auto & s = attn_stacks[il];
        char name[GGML_MAX_NAME];

        snprintf(name, sizeof(name), "blk.%d.attn_qgkv_stack.weight", il);
        s.qgkv   = stack_weights(ml, {l.wq, l.wqkv_gate, l.wk, l.wv}, 0, name);
        s.n_qgkv = s.qgkv ? 4 : 0;
        if (!s.qgkv) {
            s.qgkv   = stack_weights(ml, {l.wq, l.wqkv_gate}, 0, name);
            s.n_qgkv = s.qgkv ? 2 : 0;
        }
        n_qgkv[s.n_qgkv]++;

        snprintf(name, sizeof(name), "blk.%d.attn_rel_sink_stack.weight", il);
        s.rel_sink = stack_weights(ml, {l.attn_rel, l.attn_sink_proj}, 0, name);
        n_rel_sink += s.rel_sink != nullptr;

        if (l.attn_q_inp_norm && l.attn_k_inp_norm && l.attn_v_inp_norm) {
            snprintf(name, sizeof(name), "blk.%d.attn_qkv_inp_norm_stack.weight", il);
            s.qkv_norm = stack_weights(ml, {l.attn_q_inp_norm, l.attn_k_inp_norm, l.attn_v_inp_norm}, 0, name);
            n_norm += s.qkv_norm != nullptr;
        }

        snprintf(name, sizeof(name), "blk.%d.attn_rel_bias_pad.weight", il);
        s.rel_bias_pad = stack_weights(ml, {l.attn_rel_bias}, 1, name);
        n_pad += s.rel_bias_pad != nullptr;
    }

    LLAMA_LOG_INFO("%s: stacked attention weights of %d layers: [q; gate; k; v] %d, [q; gate] %d, [rel; sink] %d, q/k/v "
            "input norms %d, padded bias table %d\n", __func__, n_layer_phys(), n_qgkv[4], n_qgkv[2], n_rel_sink, n_norm, n_pad);
}

// the number of set bits, portable: the GCC and Clang popcount builtin is not in MSVC, and std::popcount is C++20
static int popcount64(uint64_t x) {
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return (int) ((x * 0x0101010101010101ULL) >> 56);
}

// read back every expert rotation block once and check it against the normalized Sylvester Hadamard matrix, entry
// [i][j] = (-1)^popcount(i & j) * (1/sqrtf(n)) exactly, the matrix the backends' Walsh-Hadamard transforms apply (CUDA
// fwht.cu, the CPU and Metal: the input times 1/sqrtf(n), then the butterflies); only then are the rotations hinted
void llama_model_inkling2::post_load_data() {
    // a stacked file: the parts are views of their stacks' rows, which have their data now
    for (ggml_tensor * v : stack_views) {
        if (v->buffer == nullptr && v->view_src && v->view_src->buffer && ggml_backend_view_init(v) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error(format("unable to initialize the view %s", ggml_get_name(v)));
        }
    }

    const char * env = getenv("LLAMA_ROT_FWHT_DISABLE");
    const std::string disable = env ? env : "";
    const bool off_lat = disable == "1" || disable == "all" || disable == "lat";
    const bool off_ff  = disable == "1" || disable == "all" || disable == "ff";

    int n_lat = 0, n_ff = 0, ok_lat = 0, ok_ff = 0;
    int64_t b_lat = 0, b_ff = 0;
    for (int il = 0; il < n_layer_phys(); ++il) {
        for (int w = 0; w < 2; ++w) {
            const ggml_tensor * h = w == 0 ? layers[il].ffn_rot_lat_had : layers[il].ffn_rot_ff_had;
            if (!h) {
                continue;
            }
            (w == 0 ? n_lat : n_ff)++;
            const int64_t n = h->ne[0];
            (w == 0 ? b_lat : b_ff) = n;
            if (h->type != GGML_TYPE_F32 || h->ne[1] != n || (n & (n - 1)) != 0 || !h->buffer) {
                continue;
            }
            std::vector<float> v(n*n);
            ggml_backend_tensor_get(h, v.data(), 0, v.size()*sizeof(float));
            const float s = 1.0f/sqrtf((float) n);
            bool ok = true;
            for (int64_t i = 0; i < n && ok; ++i) {
                for (int64_t j = 0; j < n; ++j) {
                    if (v[i*n + j] != ((popcount64((uint64_t) (i & j)) & 1) ? -s : s)) {
                        ok = false;
                        break;
                    }
                }
            }
            (w == 0 ? ok_lat : ok_ff) += ok;
        }
    }
    rot_lat_fwht = !off_lat && n_lat > 0 && ok_lat == n_lat;
    rot_ff_fwht  = !off_ff  && n_ff  > 0 && ok_ff  == n_ff;

    if (n_lat > 0 || n_ff > 0) {
        LLAMA_LOG_INFO("%s: expert rotations, normalized Sylvester Hadamard blocks: input %d of %d (n = %lld), down %d of %d "
                "(n = %lld); Walsh-Hadamard transform for the input rotation %s, the down rotation %s%s\n", __func__,
                ok_lat, n_lat, (long long) b_lat, ok_ff, n_ff, (long long) b_ff,
                rot_lat_fwht ? "on" : "off", rot_ff_fwht ? "on" : "off", env ? " (LLAMA_ROT_FWHT_DISABLE)" : "");
    }
}

llama_model::memory_layers llama_model_inkling2::get_memory_layers(const llama_memory_params &, const llama_cparams &) const {
    memory_layers res;

    res.attn = [](uint32_t) { return true; };
    res.recr = [](uint32_t) { return true; };

    return res;
}

std::unique_ptr<llm_graph_context> llama_model_inkling2::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// The steps of a layer that have an op of their own take it where the back end of the layer has it (cparams.fused_*, see
// llama_context::resolve_fused_ops), and are the chain of nodes in the second part of their function otherwise. The CUDA back
// end fuses such chains as well, and has an op only where it does more than the fused chain: SHORT_CONV and the loop control are
// one kernel each for a prompt batch too, DEPTH_MIX reads the states where they are and needs no stack of them.

// scale each row down to an L2 norm of at most threshold, after the optional per-channel scale; then the optional post factor
ggml_tensor * llama_model_inkling2::graph::clip(ggml_tensor * cur, ggml_tensor * scale, float threshold, ggml_tensor * post, int il) {
    if (cparams.fused_clip_rows) {
        cur = ggml_clip_rows(ctx0, cur, scale, post, threshold, 1e-6f);
        res->add_fused_node({LLM_FUSED_OP_CLIP_ROWS, cur, il});
        return cur;
    }

    if (scale) {
        cur = ggml_mul(ctx0, cur, scale);
    }

    // x*min(1, t/|x|) = t*x/max(|x|, t), and l2_norm(x, eps) = x/max(|x|, eps)
    cur = ggml_scale(ctx0, ggml_l2_norm(ctx0, cur, threshold), threshold);

    return post ? ggml_mul(ctx0, cur, post) : cur;
}

// the normalized states of list, last first: [norm(l_n-1), ..., norm(l_0)]
// the stacks are kept per graph, so each block is normalized and copied once and not again for every later mix
ggml_tensor * llama_model_inkling2::graph::mix_stack(const std::vector<ggml_tensor *> & list) {
    const auto it = mix_stacks.find(list);
    if (it != mix_stacks.end()) {
        return it->second;
    }

    ggml_tensor * res = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, list.back(), n_embd, 1, n_tokens), 1e-6f);
    if (list.size() > 1) {
        res = ggml_concat(ctx0, res, mix_stack(std::vector<ggml_tensor *>(list.begin(), list.end() - 1)), 1);
    }

    return mix_stacks[list] = res;
}

// attention over the depth: mix the earlier block outputs and cur with learned queries, [n_embd, n_queries, n_tokens]
ggml_tensor * llama_model_inkling2::graph::mix(const std::vector<ggml_tensor *> & blocks, ggml_tensor * cur, ggml_tensor * query, int il) {
    // the states in the order of the concat below: [b_n-1, ..., b_0, cur]
    if (cparams.fused_depth_mix && blocks.size() + 1 <= GGML_MAX_SRC - 1 && query->type == GGML_TYPE_F32) {
        std::vector<ggml_tensor *> states(blocks.rbegin(), blocks.rend());
        states.push_back(cur);

        ggml_tensor * out = ggml_depth_mix(ctx0, states.data(), (int) states.size(), query, 1e-6f, 1.0f/sqrtf(n_embd));
        if (il >= 0) {
            res->add_fused_node({LLM_FUSED_OP_DEPTH_MIX, out, il});
        }
        return out;
    }

    // [norm(b_n-1), ..., norm(b_0), norm(cur)]
    ggml_tensor * states = mix_stack({cur});
    if (!blocks.empty()) {
        states = ggml_concat(ctx0, mix_stack(blocks), states, 1);
    }

    // one token needs no copy of the queries
    ggml_tensor * queries = n_tokens == 1 ? query :
        ggml_repeat(ctx0, query, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, query->ne[1], n_tokens));

    ggml_tensor * scores = ggml_mul_mat(ctx0, states, queries);
    scores = ggml_soft_max_ext(ctx0, scores, nullptr, 1.0f/sqrtf(n_embd), 0.0f);

    // without OUT_PROD, the weighted sum is a mul_mat over a transposed copy of states
    if (!cparams.fused_out_prod) {
        return ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, states)), scores);
    }

    ggml_tensor * mixed = ggml_out_prod(ctx0, states, ggml_transpose(ctx0, scores));
    if (il >= 0) {
        res->add_fused_node({LLM_FUSED_OP_OUT_PROD, mixed, il});
    }
    return mixed;
}

// the output of query q of a mix, [n_embd, n_tokens], a view with the row stride of the mix
ggml_tensor * llama_model_inkling2::graph::mix_query(ggml_tensor * mixed, int q) {
    return ggml_view_2d(ctx0, mixed, n_embd, n_tokens, mixed->nb[2], q*mixed->nb[1]);
}

// a contiguous tensor with the values of a row-strided view
ggml_tensor * llama_model_inkling2::graph::cont(ggml_tensor * t) {
    return ggml_is_contiguous(t) ? t : ggml_cont(ctx0, t);
}

// causal short convolution with a residual; dynamic adds input-dependent taps per head
// the last n_conv - 1 inputs of each sequence live in the recurrent state at channel offset `offset`
ggml_tensor * llama_model_inkling2::graph::convolve(
        ggml_tensor * cur,
        ggml_tensor * weight,
        ggml_tensor * dynamic,
        ggml_tensor * state,
        ggml_tensor * history,
        llm_graph_input_rs * inp,
        int64_t offset,
        int il,
        ggml_tensor * residual) {
    const int64_t n_conv       = hparams.n_shortconv_l_cache;
    const int64_t n_channels   = cur->ne[0];
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    const int64_t n_seqs       = ubatch.n_seqs;

    GGML_ASSERT(!residual || cparams.fused_short_conv);

    // one op: the join with the past, the conv, the taps, the residual of the input and the scale, the residual after;
    // it returns the outputs [n_channels, n_tokens] and then the new state [n_conv - 1, n_channels, n_seqs]
    if (cparams.fused_short_conv) {
        ggml_tensor * past = ggml_view_3d(ctx0, history, n_conv - 1, n_channels, n_seqs, history->nb[1], history->nb[2], offset*history->nb[1]);

        const float scale = 1.0f/sqrtf((dynamic ? 2 : 1)*n_conv + 1);

        ggml_tensor * out = ggml_short_conv(ctx0, past, cur, weight, dynamic, residual, scale);
        res->add_fused_node({LLM_FUSED_OP_SHORT_CONV, out, il});

        // the op goes into the graph before the nodes that store its state, so that they directly follow it: the past may be the
        // cell that they fill, and a back end can write the cache from the op's kernel
        ggml_build_forward_expand(gf, out);

        // the state store reads its last n_conv - 1 columns from the op; the rollback snapshots (n_rs_seq > 0) reach further
        // back, into the join of the past and the input
        ggml_tensor * conv_x;
        if (cparams.n_rs_seq == 0) {
            const size_t es = ggml_element_size(out);
            conv_x = ggml_view_3d(ctx0, out, n_conv - 1, n_channels, n_seqs, (n_conv - 1)*es, (n_conv - 1)*n_channels*es, n_tokens*out->nb[1]);
        } else {
            conv_x = ggml_concat(ctx0, past, ggml_transpose(ctx0, ggml_reshape_3d(ctx0, cont(cur), n_channels, n_seq_tokens, n_seqs)), 0);
        }
        build_conv_state_store(inp, state, conv_x, n_conv - 1, offset*(n_conv - 1)*ggml_element_size(state));

        return ggml_view_2d(ctx0, out, n_channels, n_tokens, out->nb[1], 0);
    }

    cur = cont(cur);

    // add the taps input first and the result right after the state store, so the conv ops are consecutive and backends can fuse them
    if (dynamic) {
        ggml_build_forward_expand(gf, dynamic);
    }

    ggml_tensor * past = ggml_view_3d(ctx0, history, n_conv - 1, n_channels, n_seqs, history->nb[1], history->nb[2], offset*history->nb[1]);

    ggml_tensor * x = ggml_transpose(ctx0, ggml_reshape_3d(ctx0, cur, n_channels, n_seq_tokens, n_seqs));
    x = ggml_concat(ctx0, past, x, 0);

    build_conv_state_store(inp, state, x, n_conv - 1, offset*(n_conv - 1)*ggml_element_size(state));

    ggml_tensor * out = ggml_ssm_conv(ctx0, x, weight);
    out = ggml_reshape_2d(ctx0, out, n_channels, n_tokens);

    if (dynamic) {
        const int64_t n_heads = dynamic->ne[0]/n_conv;

        dynamic = ggml_reshape_3d(ctx0, dynamic, n_conv, n_heads, n_tokens);

        for (int64_t lag = 0; lag < n_conv; ++lag) {
            ggml_tensor * tap    = ggml_view_3d(ctx0, dynamic, 1, n_heads, n_tokens, dynamic->nb[1], dynamic->nb[2], lag*dynamic->nb[0]);
            ggml_tensor * window = ggml_view_3d(ctx0, x, n_seq_tokens, n_channels, n_seqs, x->nb[1], x->nb[2], (n_conv - 1 - lag)*x->nb[0]);

            window = ggml_cont(ctx0, ggml_transpose(ctx0, window));
            window = ggml_reshape_3d(ctx0, window, n_channels/n_heads, n_heads, n_tokens);

            ggml_tensor * term = ggml_reshape_2d(ctx0, ggml_mul(ctx0, window, tap), n_channels, n_tokens);

            out = ggml_add(ctx0, out, term);
        }
    }

    out = ggml_scale(ctx0, ggml_add(ctx0, cur, out), 1.0f/sqrtf((dynamic ? 2 : 1)*n_conv + 1));
    ggml_build_forward_expand(gf, out);

    return out;
}

// mix a cross-pass message into a looped layer input: (1 - forget)*cur + gain*message, both gated on cur and message
ggml_tensor * llama_model_inkling2::graph::control(ggml_tensor * cur, ggml_tensor * message, const loop_layer & loop, int ctrl, int il) {
    // [norm(cur); norm(message)]
    ggml_tensor * gate;
    if (cparams.fused_rms_norm_cat) {
        gate = ggml_rms_norm_cat(ctx0, cur, message, 1e-6f);
        res->add_fused_node({LLM_FUSED_OP_RMS_NORM_CAT, gate, il});
    } else {
        // cur and message may be views with a row stride, so they are viewed as [n_embd, 1, n_tokens] rather than reshaped
        auto rows = [&](ggml_tensor * x) {
            return ggml_view_3d(ctx0, x, n_embd, 1, n_tokens, x->nb[1], x->nb[1], 0);
        };

        // cur and message as two rows of one rms_norm, then side by side
        gate = ggml_concat(ctx0, rows(cur), rows(message), 1);
        gate = ggml_reshape_2d(ctx0, ggml_rms_norm(ctx0, gate, 1e-6f), 2*n_embd, n_tokens);
    }
    gate = build_lora_mm(loop.ctrl_down[ctrl], gate);

    if (cparams.fused_gated_update) {
        ggml_tensor * gain_logits;
        ggml_tensor * forget_logits;
        ggml_tensor * gf_w = loop.gain_forget(ctx0, ctrl);
        if (gf_w && loras->empty()) {
            // both logits from one matmul with the stacked weight (made at load), read as row-strided views
            ggml_tensor * gf = build_lora_mm(gf_w, gate);
            gain_logits   = ggml_view_2d(ctx0, gf, n_embd, gf->ne[1], gf->nb[1], 0);
            forget_logits = ggml_view_2d(ctx0, gf, n_embd, gf->ne[1], gf->nb[1], n_embd*ggml_element_size(gf));
        } else {
            gain_logits   = build_lora_mm(loop.ctrl_gain[ctrl],   gate);
            forget_logits = build_lora_mm(loop.ctrl_forget[ctrl], gate);
        }

        ggml_tensor * out = ggml_gated_update(ctx0, cur, message, forget_logits, gain_logits);
        res->add_fused_node({LLM_FUSED_OP_GATED_UPDATE, out, il});
        return out;
    }

    ggml_tensor * gain   = ggml_tanh(ctx0, build_lora_mm(loop.ctrl_gain[ctrl],   gate));
    ggml_tensor * forget = ggml_tanh(ctx0, build_lora_mm(loop.ctrl_forget[ctrl], gate));

    return ggml_add(ctx0, ggml_sub(ctx0, cur, ggml_mul(ctx0, forget, cur)), ggml_mul(ctx0, gain, message));
}

ggml_tensor * llama_model_inkling2::graph::build_inputs() {
    inp  = build_inp_mem_hybrid_iswa_rel(hparams.n_relative_extent, hparams.n_swa);
    recr = inp->get_recr();

    ggml_tensor * inp_pos = build_inp_pos();
    inp_out_ids = build_inp_out_ids();

    ggml_tensor * cur = build_inp_embd(model.tok_embd);

    // important: do not normalize raw embeddings input (i.e. encoded image embeddings)
    if (ubatch.token) {
        cur = build_norm(cur, model.tok_norm, nullptr, LLM_NORM_RMS, -1);
    }

    // log-scaled positions: 1 + alpha*log(max(1, (pos + 1)/floor)), multiplies q and r of the full-attention layers
    tau = ggml_scale_bias(ctx0, ggml_cast(ctx0, inp_pos, GGML_TYPE_F32), 1.0f, 1.0f);
    tau = ggml_log(ctx0, ggml_clamp(ctx0, ggml_scale(ctx0, tau, 1.0f/hparams.n_log_scale_floor), 1.0f, INFINITY));
    tau = ggml_reshape_3d(ctx0, ggml_scale_bias(ctx0, tau, hparams.f_log_scale_alpha, 1.0f), 1, 1, n_tokens);
    ggml_build_forward_expand(gf, tau);

    return cur;
}

// the largest batch (tokens) of the batched forms in build_layer, the widest one that the back ends' mat-vec kernels take: a
// generated token, or a draft's verify batch
static constexpr int64_t INKLING2_MAX_BATCHED_TOKENS = 8;

ggml_tensor * llama_model_inkling2::graph::build_layer(int il, int ip, ggml_tensor * cur, std::vector<ggml_tensor *> & blocks,
        ggml_tensor * messages, const loop_layer * loop) {
    GGML_ASSERT(!messages == !loop);

    const auto & m     = static_cast<const llama_model_inkling2 &>(model);
    const auto & layer = model.layers[il];

    const bool    is_swa       = hparams.is_swa(il);
    const int64_t n_head       = hparams.n_head(il);
    const int64_t n_head_kv    = hparams.n_head_kv(il);
    const int64_t n_embd_head  = hparams.n_embd_head_k(il);
    const int64_t n_embd_k_gqa = n_embd_head*n_head_kv;

    ggml_tensor * state   = recr->mctx->get_r_l(il);
    ggml_tensor * history = build_rs(recr, state, hparams.n_embd_r(), ubatch.n_seqs);
    history = ggml_reshape_3d(ctx0, history, hparams.n_shortconv_l_cache - 1, hparams.n_sconv_channels, ubatch.n_seqs);

    ggml_tensor * inpSA = cur;

    // the weights stacked at load (attn_stack), for few tokens and without a LoRA adapter (looked up by weight)
    const attn_stack * st = (size_t) ip < m.attn_stacks.size() && n_tokens <= INKLING2_MAX_BATCHED_TOKENS && loras->empty() ? &m.attn_stacks[ip] : nullptr;

    // attention inputs: SWA layers mix one, full-attention layers one each for Q, K and V
    ggml_tensor * inputs[3] = {cur, cur, cur};
    ggml_tensor * mixed = nullptr;
    if (layer.attn_res_query) {
        mixed = mix(blocks, cur, layer.attn_res_query, il);
        for (int j = 0; j < 3; ++j) {
            inputs[j] = is_swa && j > 0 ? inputs[0] : mix_query(mixed, j);
        }
    }

    // the q, k and v controls of a few tokens as one batch (weights stacked at load): one rms norm + concat, one batched matmul
    // each for the down and the gain / forget logits, one gated update (and, in a SWA layer, one norm) in place of three each;
    // bit for bit (row by row the same kernels). The rows are ordered (control, token), so that each control's output is one
    // contiguous [n_embd, n_tokens]; with more than one token two copies put the mixed rows and the messages in that order
    const bool batch_ctrl = messages && n_tokens <= INKLING2_MAX_BATCHED_TOKENS && loras->empty() &&
        loop->ctrl_down_qkv && loop->ctrl_down_qkv->data && loop->ctrl_gf_qkv && loop->ctrl_gf_qkv->data &&
        cparams.fused_rms_norm_cat && cparams.fused_gated_update && mixed;

    ggml_tensor * u3 = nullptr; // the controls' output [n_embd, 3*n_tokens] before the norm
    ggml_tensor * x3 = nullptr; // the three attention inputs, normed, one after the other: [n_embd, 3*n_tokens]
    if (batch_ctrl) {
        ggml_tensor * c3;
        ggml_tensor * m3;
        if (n_tokens == 1) {
            // the three inputs [n_embd, 3]: the SWA layer's one input three times, or the full-attention layer's three mixed rows
            c3 = is_swa ? ggml_repeat_4d(ctx0, inputs[0], n_embd, 3, 1, 1) :
                ggml_view_2d(ctx0, mixed, n_embd, 3, mixed->nb[1], 0);
            // the q, k and v messages, rows 0-2 of the token's [n_embd, LOOP_CTRL_COUNT]
            m3 = ggml_view_2d(ctx0, messages, n_embd, 3, messages->nb[1], LOOP_CTRL_Q*messages->nb[1]);
        } else {
            // [n_embd, n_tokens, 3]: the SWA layer's inputs three times, or the mixed rows [n_embd, 3, n_tokens] reordered
            c3 = is_swa ? ggml_repeat_4d(ctx0, inputs[0], n_embd, n_tokens, 3, 1) :
                ggml_cont(ctx0, ggml_permute(ctx0, mixed, 0, 2, 1, 3));
            m3 = ggml_cont(ctx0, ggml_permute(ctx0, ggml_view_3d(ctx0, messages, n_embd, 3, n_tokens,
                            messages->nb[1], messages->nb[2], LOOP_CTRL_Q*messages->nb[1]), 0, 2, 1, 3));
            c3 = ggml_reshape_2d(ctx0, c3, n_embd, 3*n_tokens);
            m3 = ggml_reshape_2d(ctx0, m3, n_embd, 3*n_tokens);
        }

        ggml_tensor * gate = ggml_rms_norm_cat(ctx0, c3, m3, 1e-6f);                    // [2*n_embd, 3*n_tokens]
        res->add_fused_node({LLM_FUSED_OP_RMS_NORM_CAT, gate, il});

        const int64_t rank = loop->ctrl_down[LOOP_CTRL_Q]->ne[1];
        ggml_tensor * wd = loop->ctrl_down_qkv;
        ggml_tensor * wg = loop->ctrl_gf_qkv;
        // batch b of each matmul: control b's weight [K, M] times its rows [K, n_tokens]
        gate = ggml_mul_mat(ctx0, ggml_view_3d(ctx0, wd, wd->ne[0], rank, 3, wd->nb[1], rank*wd->nb[1], 0),
                ggml_reshape_3d(ctx0, gate, gate->ne[0], n_tokens, 3));                   // [rank, n_tokens, 3]
        ggml_tensor * gf_logits = ggml_mul_mat(ctx0, ggml_view_3d(ctx0, wg, wg->ne[0], 2*n_embd, 3, wg->nb[1], 2*n_embd*wg->nb[1], 0),
                gate);                                                                     // [2*n_embd, n_tokens, 3]

        ggml_tensor * gain_logits   = ggml_view_2d(ctx0, gf_logits, n_embd, 3*n_tokens, gf_logits->nb[1], 0);
        ggml_tensor * forget_logits = ggml_view_2d(ctx0, gf_logits, n_embd, 3*n_tokens, gf_logits->nb[1], n_embd*ggml_element_size(gf_logits));
        u3 = ggml_gated_update(ctx0, c3, m3, forget_logits, gain_logits);                 // [n_embd, 3*n_tokens]
        res->add_fused_node({LLM_FUSED_OP_GATED_UPDATE, u3, il});

        if (is_swa) {
            x3 = build_norm(u3, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        }
        for (int j = 0; j < 3; ++j) {
            inputs[j] = ggml_view_2d(ctx0, x3 ? x3 : u3, n_embd, n_tokens, u3->nb[1], j*n_tokens*u3->nb[1]);
        }
    } else if (messages) {
        // the messages make the Q, K and V inputs of a SWA layer differ
        for (int j = 0; j < 3; ++j) {
            inputs[j] = control(inputs[j], mix_query(messages, LOOP_CTRL_Q + j), *loop, LOOP_CTRL_Q + j, il);
        }
    }

    if (x3) {
        // normed above, all three in one
    } else if (is_swa && messages) {
        for (int j = 0; j < 3; ++j) {
            inputs[j] = build_norm(inputs[j], layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        }
    } else if (is_swa) {
        inputs[0] = build_norm(inputs[0], layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        inputs[1] = inputs[2] = inputs[0];
    } else if (st && st->qkv_norm && st->qkv_norm->data && n_tokens == 1 && (u3 || (mixed && !messages))) {
        // one token: the three rows (the controls' output, or the three mixed rows) normed in one, each by its weight
        x3 = build_norm(u3 ? u3 : ggml_view_2d(ctx0, mixed, n_embd, 3, mixed->nb[1], 0), st->qkv_norm, nullptr, LLM_NORM_RMS, il);
        for (int j = 0; j < 3; ++j) {
            inputs[j] = ggml_view_2d(ctx0, x3, n_embd, 1, x3->nb[1], j*x3->nb[1]);
        }
    } else {
        inputs[0] = build_norm(inputs[0], layer.attn_q_inp_norm, nullptr, LLM_NORM_RMS, il);
        inputs[1] = build_norm(inputs[1], layer.attn_k_inp_norm, nullptr, LLM_NORM_RMS, il);
        inputs[2] = build_norm(inputs[2], layer.attn_v_inp_norm, nullptr, LLM_NORM_RMS, il);
    }

    // The stacked weights: one matmul for the projections of one input, read back as row views (and at one token with three
    // inputs, one matmul with the inputs as three columns, each weight's rows read at its input's column). The range is where
    // the back ends keep each output row's arithmetic whatever the row count (test-inkling-fuse -o ATTN_STACKED): quantized up
    // to 8 tokens; BF16 one token (CUDA picks its kernel by rows x tokens above)
    ggml_tensor * Qproj = nullptr; // inputs[0]: wq, wqkv_gate, attn_rel, attn_sink_proj
    ggml_tensor * Gproj = nullptr;
    ggml_tensor * Kproj = nullptr; // inputs[1]: wk
    ggml_tensor * Vproj = nullptr; // inputs[2]: wv
    ggml_tensor * Rproj = nullptr;
    ggml_tensor * Sproj = nullptr;

    // rows [r0, r0 + n) of every token of a stacked matmul's output (a view; contiguous at one token)
    auto rows = [&](ggml_tensor * out, int64_t r0, int64_t n) {
        return ggml_view_2d(ctx0, out, n, out->ne[1], out->nb[1], r0*ggml_element_size(out));
    };
    // rows [r0, r0 + n) at column j of a one-token, three-column stacked matmul's output [rows, 3]
    auto col = [&](ggml_tensor * out, int64_t r0, int64_t n, int j) {
        return ggml_view_2d(ctx0, out, n, 1, out->nb[1], r0*ggml_element_size(out) + j*out->nb[1]);
    };

    if (st && st->qgkv && st->qgkv->data) {
        ggml_tensor * w = st->qgkv;

        const int64_t nq  = layer.wq->ne[1];
        const int64_t ng  = layer.wqkv_gate->ne[1];
        const int64_t nk  = layer.wk->ne[1];
        const int64_t nv  = layer.wv->ne[1];
        const bool    qkv = st->n_qgkv == 4 && inputs[1] == inputs[0] && inputs[2] == inputs[0];

        if (st->n_qgkv == 4 && x3 && n_tokens == 1) {
            ggml_tensor * out = build_lora_mm(w, x3);                                    // [nq + ng + nk + nv, 3]
            Qproj = col(out, 0, nq, 0);
            Gproj = col(out, nq, ng, 0);
            Kproj = col(out, nq + ng, nk, 1);
            Vproj = col(out, nq + ng + nk, nv, 2);
        } else {
            ggml_tensor * out = build_lora_mm(qkv ? w : ggml_view_2d(ctx0, w, w->ne[0], nq + ng, w->nb[1], 0), inputs[0]);
            Qproj = rows(out, 0, nq);
            Gproj = rows(out, nq, ng);
            if (qkv) {
                Kproj = rows(out, nq + ng, nk);
                Vproj = rows(out, nq + ng + nk, nv);
            } else if (st->n_qgkv == 4 && x3 && nk == nv) {
                // a few tokens whose K and V inputs differ and lie one after the other (x3): wk and wv, neighbours in the stack
                // and of one row count, as the two matrices of one batched matmul, each with its input. One activation
                // quantization and one mat-vec in place of two each; the outputs are contiguous
                ggml_tensor * w2 = ggml_view_3d(ctx0, w, w->ne[0], nk, 2, w->nb[1], nk*w->nb[1], (nq + ng)*w->nb[1]);
                ggml_tensor * i2 = ggml_view_3d(ctx0, x3, n_embd, n_tokens, 2, x3->nb[1], n_tokens*x3->nb[1], n_tokens*x3->nb[1]);
                ggml_tensor * kv = ggml_mul_mat(ctx0, w2, i2);                           // [nk, n_tokens, 2]
                Kproj = ggml_view_2d(ctx0, kv, nk, n_tokens, kv->nb[1], 0);
                Vproj = ggml_view_2d(ctx0, kv, nk, n_tokens, kv->nb[1], kv->nb[2]);
            }
        }
    }
    // BF16 [rel; sink]: one input only (three columns are not bit for bit on the CPU, where BF16 takes another kernel)
    if (st && st->rel_sink && st->rel_sink->data && n_tokens == 1) {
        ggml_tensor * out = build_lora_mm(st->rel_sink, inputs[0]);
        Rproj = rows(out, 0, layer.attn_rel->ne[1]);
        Sproj = rows(out, layer.attn_rel->ne[1], layer.attn_sink_proj->ne[1]);
    }

    // [n0, n1, n_tokens] of a [n0*n1, n_tokens] projection, a view of a strided one: the clip starts with a product by the scale of
    // each channel, which takes any row stride, as the op does
    auto heads = [&](ggml_tensor * t, int64_t n0, int64_t n1) {
        if (ggml_is_contiguous(t)) {
            return ggml_reshape_3d(ctx0, t, n0, n1, n_tokens);
        }
        return ggml_view_3d(ctx0, t, n0, n1, n_tokens, n0*ggml_element_size(t), t->nb[1], 0);
    };

    // self-attention
    {
        if (!Qproj) {
            Qproj = build_lora_mm(layer.wq, inputs[0]);
        }
        ggml_tensor * Kcur = convolve(Kproj ? Kproj : build_lora_mm(layer.wk, inputs[1]), layer.attn_k_conv,
                is_swa ? nullptr : build_lora_mm(layer.attn_k_conv_proj, inputs[1]), state, history, recr, 0, il);
        ggml_tensor * Vcur = convolve(Vproj ? Vproj : build_lora_mm(layer.wv, inputs[2]), layer.attn_v_conv,
                is_swa ? nullptr : build_lora_mm(layer.attn_v_conv_proj, inputs[2]), state, history, recr, n_embd_k_gqa, il);
        if (!Rproj) {
            Rproj = build_lora_mm(layer.attn_rel, inputs[0]);
        }

        // the full-attention layers multiply q and r by tau after the clip
        ggml_tensor * post = is_swa ? nullptr : tau;

        ggml_tensor * Qcur = clip(heads(Qproj, n_embd_head, n_head), layer.attn_q_clip, hparams.f_qk_clip, post, il);
        Kcur = clip(ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens), nullptr,           hparams.f_qk_clip, nullptr, il);
        Vcur = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens), hparams.f_norm_rms_eps);
        ggml_tensor * Rcur = clip(heads(Rproj, hparams.n_relative, n_head), layer.attn_rel_clip, hparams.f_relative_clip, post, il);

        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);
        cb(Rcur, "Rcur", il);

        ggml_tensor * sink_logits = Sproj ? Sproj : build_lora_mm(layer.attn_sink_proj, inputs[0]); // [n_head, n_tokens]
        if (!cparams.fused_rel_bias_sink) {
            sink_logits = ggml_reshape_3d(ctx0, cont(sink_logits), 1, n_head, n_tokens);
        }

        // Rcur and the sinks first, so that the PAD, MUL_MAT and SUB below are consecutive and backends can fuse them
        ggml_build_forward_expand(gf, Rcur);
        ggml_build_forward_expand(gf, sink_logits);

        // the bias of every distance bin, with a zero bin behind them: a zero row of the table, made at load for the op of the mask
        ggml_tensor * table = cparams.fused_rel_bias_mask && (size_t) ip < m.attn_stacks.size() ? m.attn_stacks[ip].rel_bias_pad : nullptr;
        if (!table || !table->data) {
            table = ggml_pad(ctx0, layer.attn_rel_bias, 0, 1, 0, 0);
        }
        ggml_tensor * bias = ggml_mul_mat(ctx0, table, Rcur);
        ggml_mul_mat_set_hint(bias, GGML_HINT_SRC0_SHORT_ROWS);

        // the sink logit t is per query: exp(s - t)/(1 + sum(exp(s - t))) = exp(s)/(exp(t) + sum(exp(s))), with a zero sink
        if (!cparams.fused_rel_bias_sink) {
            bias = ggml_sub(ctx0, bias, sink_logits);
            sink_logits = nullptr;
        }

        // before the KV stores, so the attention stays with its KV cache under partial offload
        ggml_build_forward_expand(gf, bias);

        // one zero tensor per head count for the whole graph
        ggml_tensor *& zero = zero_sinks[n_head];
        if (!zero) {
            zero = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_head), 0.0f);
        }

        cur = build_attn(inp,
                nullptr, nullptr,
                Qcur, Kcur, Vcur, bias, sink_logits, zero, 1.0f/sqrtf(n_embd_head), il);

        cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, Gproj ? cont(Gproj) : build_lora_mm(layer.wqkv_gate, inputs[0])));
        // the op of the conv adds the residual stream as well (not at the start of a block)
        cur = convolve(build_lora_mm(layer.wo, cur), layer.attn_post_conv, nullptr, state, history, recr, 2*n_embd_k_gqa, il,
                cparams.fused_short_conv && ip % hparams.attn_res_block_size != 0 ? inpSA : nullptr);
        cb(cur, "attn_out", il);
    }

    // the first layer of each block starts a new residual stream, the earlier one joins the mixed blocks
    if (ip % hparams.attn_res_block_size == 0) {
        blocks.push_back(inpSA);
    } else if (!cparams.fused_short_conv) {
        cur = ggml_add(ctx0, inpSA, cur);
        ggml_build_forward_expand(gf, cur); // right after the conv, so backends can fuse the add into it
    }

    ggml_tensor * ffn_inp = cur;
    cb(ffn_inp, "ffn_inp", il);

    // MoE
    cur = mix_query(mix(blocks, cur, layer.ffn_res_query, il), 0);
    if (messages) {
        cur = control(cur, mix_query(messages, LOOP_CTRL_FFN), *loop, LOOP_CTRL_FFN, il);
    }
    cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);

    // rotated experts (nullptr elsewhere)
    moe_rot_in   = { layer.ffn_rot_lat_signs, layer.ffn_rot_lat_had, m.rot_lat_fwht };
    moe_rot_down = { layer.ffn_rot_ff_signs,  layer.ffn_rot_ff_had,  m.rot_ff_fwht  };

    cur = build_moe_ffn(cur,
            layer.ffn_gate_inp,
            layer.ffn_up_exps,
            layer.ffn_gate_exps,
            layer.ffn_down_exps,
            layer.ffn_exp_probs_b,
            hparams.n_expert,
            hparams.n_expert_used(il),
            LLM_FFN_SITU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID,
            il,
            nullptr,
            layer.ffn_gate_up_exps);

    moe_rot_in = moe_rot_down = {};

    cur = convolve(cur, layer.ffn_post_conv, nullptr, state, history, recr, 2*n_embd_k_gqa + n_embd, il,
            cparams.fused_short_conv ? ffn_inp : nullptr);
    cb(cur, "ffn_out", il);

    if (!cparams.fused_short_conv) {
        cur = ggml_add(ctx0, ffn_inp, cur);
        ggml_build_forward_expand(gf, cur);
    }
    cb(cur, "l_out", il);

    return cur;
}

ggml_tensor * llama_model_inkling2::graph::build_logits(ggml_tensor * cur, const std::vector<ggml_tensor *> & blocks, const char * branch) {
    cur = mix_query(mix(blocks, cur, model.output_res_query, -1), 0);
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    if (!branch) {
        // DSpark target features: the last one is the final norm output of every token
        res->t_layer_inp[n_visit] = cur;
    }

    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    if (branch) {
        cb(cur, (std::string("result_norm_") + branch).c_str(), -1);
    } else {
        cb(cur, "result_norm", -1);
        res->t_embd = cur;
    }

    // lm_head
    cur = build_lora_mm(model.output, cur);

    if (hparams.f_final_logit_softcapping != 0.0f) {
        const float cap = hparams.f_final_logit_softcapping;

        cur = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f/cap)), cap);
    }

    // drop the padded vocabulary
    return ggml_cont(ctx0, ggml_view_2d(ctx0, cur, hparams.n_vocab_unpadded, cur->ne[1], cur->nb[1], 0));
}

void llama_model_inkling2::graph::build_output(ggml_tensor * cur, const std::vector<ggml_tensor *> & blocks) {
    cur = build_logits(cur, blocks, nullptr);

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

llama_model_inkling2::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    ggml_tensor * cur = build_inputs();

    std::vector<ggml_tensor *> blocks;
    for (int il = 0; il < n_layer; ++il) {
        // DSpark target features: the partial block at the layer input
        res->t_layer_inp[n_visit++] = cur;
        cur = build_layer(il, il, cur, blocks);
    }

    build_output(cur, blocks);
}
