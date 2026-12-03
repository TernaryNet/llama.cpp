#include "models.h"

int llama_model_inkling2_loop::layer_phys(int il) const {
    if (il < n_phys) {
        return il;
    }
    if (il < n_slot_loop) {
        return core_start + (il - n_phys) % (core_end - core_start);
    }
    // LoopCD: the coda again, on the first pass
    return core_end + (il - n_slot_loop);
}

void llama_model_inkling2_loop::load_arch_hparams(llama_model_loader & ml) {
    llama_model_inkling2::load_arch_hparams(ml);

    ml.get_key(LLM_KV_LOOP_START,     core_start);
    ml.get_key(LLM_KV_LOOP_END,       core_end);
    ml.get_key(LLM_KV_LOOP_COUNT,     n_passes);
    ml.get_key(LLM_KV_LOOP_GATE_RANK, gate_rank);
    ml.get_key(LLM_KV_LOOP_VARYING,   varying, false);

    n_phys = hparams.n_layer();
    const uint32_t block = hparams.attn_res_block_size;
    // a fixed loop needs at least 2 passes, a variable loop at least 1
    if (n_passes < (varying ? 1u : 2u) || !gate_rank || !core_start || core_start >= core_end || core_end > (uint32_t) n_phys ||
        core_start % block || core_end % block || hparams.n_layer_nextn) {
        throw std::runtime_error(format("inkling2_loop: invalid loop core [%u, %u) with block size %u, %u passes or gate rank %u for %d layers",
                core_start, core_end, block, n_passes, gate_rank, n_phys));
    }
    n_slot_loop = n_phys + (int) ((n_passes - 1)*(core_end - core_start));

    // LoopCD-Logits: off unless asked for; when on, the coda gets a second set of cache slots
    std::string mode;
    ml.get_key(LLM_KV_LOOPCD_MODE, mode, false);
    if (mode.empty() || mode == "off") {
        loopcd = LOOPCD_OFF;
    } else if (mode == "logits") {
        loopcd = LOOPCD_LOGITS;
    } else if (mode == "adaptive") {
        loopcd = LOOPCD_ADAPTIVE;
    } else if (mode == "z1") {
        loopcd = LOOPCD_Z1;
    } else {
        throw std::runtime_error(format("inkling2_loop: loopcd.mode '%s' is not off, logits, adaptive or z1", mode.c_str()));
    }
    // the campaign's strengths unless given: w = 0.3 fixed, w_max = 0.5 adaptive
    loopcd_w = loopcd == LOOPCD_ADAPTIVE ? 0.5f : 0.3f;
    ml.get_key(LLM_KV_LOOPCD_W, loopcd_w, false);
    if (loopcd != LOOPCD_OFF && (n_passes < 2 || !std::isfinite(loopcd_w))) {
        throw std::runtime_error(format("inkling2_loop: LoopCD needs at least 2 core passes (got %u) and a finite w", n_passes));
    }

    const size_t n_slot = (size_t) n_slot_loop + (loopcd != LOOPCD_OFF ? (size_t) (n_phys - (int) core_end) : 0);
    if (loopcd != LOOPCD_OFF) {
        LLAMA_LOG_INFO("%s: LoopCD %s, w = %g: %d more cache slots for the coda on the first pass\n",
                __func__, mode.c_str(), loopcd_w, n_phys - (int) core_end);
    }
    if (n_slot > LLAMA_MAX_LAYERS) {
        throw std::runtime_error(format("inkling2_loop: %zu cache slots exceed the maximum of %d", n_slot, LLAMA_MAX_LAYERS));
    }

    // expand to the cache slots before load_tensors() allocates the layers and the memory
    hparams.n_layer_all = n_slot;
    for (int il = n_phys; il < (int) n_slot; ++il) {
        const int p = layer_phys(il);
        hparams.n_head_arr[il]        = hparams.n_head_arr[p];
        hparams.n_head_kv_arr[il]     = hparams.n_head_kv_arr[p];
        hparams.n_ff_arr[il]          = hparams.n_ff_arr[p];
        hparams.n_ff_exp_arr[il]      = hparams.n_ff_exp_arr[p];
        hparams.n_expert_used_arr[il] = hparams.n_expert_used_arr[p];
        hparams.is_swa_impl[il]       = hparams.is_swa_impl[p];
        hparams.is_recr_impl[il]      = hparams.is_recr_impl[p];
    }
}

void llama_model_inkling2_loop::load_arch_tensors(llama_model_loader & ml) {
    llama_model_inkling2::load_arch_tensors(ml);

    const int64_t n_embd = hparams.n_embd;
    const int64_t rank   = gate_rank;
    const llm_tensor down[LOOP_CTRL_COUNT]   = { LLM_TENSOR_LOOP_Q_CTRL_DOWN,   LLM_TENSOR_LOOP_K_CTRL_DOWN,   LLM_TENSOR_LOOP_V_CTRL_DOWN,   LLM_TENSOR_LOOP_FFN_CTRL_DOWN   };
    const llm_tensor gain[LOOP_CTRL_COUNT]   = { LLM_TENSOR_LOOP_Q_CTRL_GAIN,   LLM_TENSOR_LOOP_K_CTRL_GAIN,   LLM_TENSOR_LOOP_V_CTRL_GAIN,   LLM_TENSOR_LOOP_FFN_CTRL_GAIN   };
    const llm_tensor forget[LOOP_CTRL_COUNT] = { LLM_TENSOR_LOOP_Q_CTRL_FORGET, LLM_TENSOR_LOOP_K_CTRL_FORGET, LLM_TENSOR_LOOP_V_CTRL_FORGET, LLM_TENSOR_LOOP_FFN_CTRL_FORGET };

    loop_layers.resize(core_end - core_start);
    for (uint32_t il = core_start; il < core_end; ++il) {
        auto & l = loop_layers[il - core_start];
        // the q, k, v and ffn message queries
        l.msg_query = create_tensor(tn(LLM_TENSOR_LOOP_MSG_QUERY, "weight", il), {n_embd, LOOP_CTRL_COUNT}, 0);
        // a stacked file: the parts of the loop control stacks are views of their rows (file_stack), not in the file
        const int fpart = loop_stacked_file ? TENSOR_NOT_REQUIRED : 0;
        for (int c = 0; c < LOOP_CTRL_COUNT; ++c) {
            l.ctrl_down[c]   = create_tensor(tn(down[c],   "weight", il), {2*n_embd, rank}, c == LOOP_CTRL_FFN ? 0 : fpart);
            l.ctrl_gain[c]   = create_tensor(tn(gain[c],   "weight", il), {rank, n_embd}, fpart);
            l.ctrl_forget[c] = create_tensor(tn(forget[c], "weight", il), {rank, n_embd}, fpart);
        }
        if (loop_stacked_file) {
            l.ctrl_down_qkv = file_stack(ml, LLM_TENSOR_LOOP_QKV_CTRL_DOWN_STACK, il, {
                    { &l.ctrl_down[LOOP_CTRL_Q], down[LOOP_CTRL_Q], 2*n_embd, rank }, { &l.ctrl_down[LOOP_CTRL_K], down[LOOP_CTRL_K], 2*n_embd, rank },
                    { &l.ctrl_down[LOOP_CTRL_V], down[LOOP_CTRL_V], 2*n_embd, rank } }, 0);
            l.ctrl_gf_qkv = file_stack(ml, LLM_TENSOR_LOOP_QKV_CTRL_GF_STACK, il, {
                    { &l.ctrl_gain[LOOP_CTRL_Q], gain[LOOP_CTRL_Q], rank, n_embd }, { &l.ctrl_forget[LOOP_CTRL_Q], forget[LOOP_CTRL_Q], rank, n_embd },
                    { &l.ctrl_gain[LOOP_CTRL_K], gain[LOOP_CTRL_K], rank, n_embd }, { &l.ctrl_forget[LOOP_CTRL_K], forget[LOOP_CTRL_K], rank, n_embd },
                    { &l.ctrl_gain[LOOP_CTRL_V], gain[LOOP_CTRL_V], rank, n_embd }, { &l.ctrl_forget[LOOP_CTRL_V], forget[LOOP_CTRL_V], rank, n_embd } }, 0);
            l.ctrl_gf_ffn = file_stack(ml, LLM_TENSOR_LOOP_FFN_CTRL_GF_STACK, il, {
                    { &l.ctrl_gain[LOOP_CTRL_FFN], gain[LOOP_CTRL_FFN], rank, n_embd }, { &l.ctrl_forget[LOOP_CTRL_FFN], forget[LOOP_CTRL_FFN], rank, n_embd } }, 0);
            for (int c = 0; c < LOOP_CTRL_COUNT; ++c) {
                if (!l.ctrl_down[c] || !l.ctrl_gain[c] || !l.ctrl_forget[c]) {
                    throw std::runtime_error(format("inkling2_loop: layer %u of a stacked file: a loop control weight is neither in the file nor in a stack", il));
                }
            }
        }
    }
}

void llama_model_inkling2_loop::post_arch_tensors(llama_model_loader &) {
    // share the physical weights, each cache slot keeps its own KV and conv state
    for (int il = n_phys; il < (int) hparams.n_layer(); ++il) {
        layers[il] = layers[layer_phys(il)];
    }
}

// the loop controls' weights stacked at load (loop_layer::ctrl_down_qkv, ctrl_gf_qkv, ctrl_gf_ffn): the loaded weights
// become views of their rows, so the stacks cost no memory, and they replace the merged gain / forget copies that
// post_load_data makes otherwise. LLAMA_LOOP_CTRL_BATCH_DISABLE=1 (or LLAMA_MERGED_CTRL_DISABLE=1) at load: none
void llama_model_inkling2_loop::pre_alloc_tensors(llama_model_loader & ml) {
    llama_model_inkling2::pre_alloc_tensors(ml);

    const char * disable = getenv("LLAMA_LOOP_CTRL_BATCH_DISABLE");
    const char * merged  = getenv("LLAMA_MERGED_CTRL_DISABLE");
    if (loop_stacked_file) {
        // the stacks are the file's (load_arch_tensors); either switch leaves them unused, the parts (views) are read
        if ((disable && atoi(disable) != 0) || (merged && atoi(merged) != 0)) {
            for (auto & l : loop_layers) {
                l.ctrl_down_qkv = l.ctrl_gf_qkv = l.ctrl_gf_ffn = nullptr;
            }
            LLAMA_LOG_INFO("%s: LLAMA_LOOP_CTRL_BATCH_DISABLE or LLAMA_MERGED_CTRL_DISABLE set, the file's stacked loop control weights are read as their parts\n", __func__);
            return;
        }
        int n_down = 0, n_gf = 0, n_ffn = 0;
        for (const auto & l : loop_layers) {
            n_down += l.ctrl_down_qkv != nullptr;
            n_gf   += l.ctrl_gf_qkv   != nullptr;
            n_ffn  += l.ctrl_gf_ffn   != nullptr;
        }
        LLAMA_LOG_INFO("%s: stacked loop control weights of %zu layers from the file: q/k/v down %d, q/k/v gain+forget %d, ffn gain+forget %d\n",
                __func__, loop_layers.size(), n_down, n_gf, n_ffn);
        return;
    }
    if ((disable && atoi(disable) != 0) || (merged && atoi(merged) != 0)) {
        LLAMA_LOG_INFO("%s: LLAMA_LOOP_CTRL_BATCH_DISABLE or LLAMA_MERGED_CTRL_DISABLE set, the loop control weights stay apart\n", __func__);
        return;
    }

    int n_down = 0, n_gf = 0, n_ffn = 0;
    for (size_t i = 0; i < loop_layers.size(); ++i) {
        auto & l = loop_layers[i];
        char name[GGML_MAX_NAME];

        snprintf(name, sizeof(name), "blk.%zu.loop_qkv_ctrl_down_stack.weight", core_start + i);
        l.ctrl_down_qkv = stack_weights(ml, {l.ctrl_down[LOOP_CTRL_Q], l.ctrl_down[LOOP_CTRL_K], l.ctrl_down[LOOP_CTRL_V]}, 0, name);
        n_down += l.ctrl_down_qkv != nullptr;

        snprintf(name, sizeof(name), "blk.%zu.loop_qkv_ctrl_gf_stack.weight", core_start + i);
        l.ctrl_gf_qkv = stack_weights(ml, {l.ctrl_gain[LOOP_CTRL_Q], l.ctrl_forget[LOOP_CTRL_Q], l.ctrl_gain[LOOP_CTRL_K],
                l.ctrl_forget[LOOP_CTRL_K], l.ctrl_gain[LOOP_CTRL_V], l.ctrl_forget[LOOP_CTRL_V]}, 0, name);
        n_gf += l.ctrl_gf_qkv != nullptr;

        snprintf(name, sizeof(name), "blk.%zu.loop_ffn_ctrl_gf_stack.weight", core_start + i);
        l.ctrl_gf_ffn = stack_weights(ml, {l.ctrl_gain[LOOP_CTRL_FFN], l.ctrl_forget[LOOP_CTRL_FFN]}, 0, name);
        n_ffn += l.ctrl_gf_ffn != nullptr;
    }

    LLAMA_LOG_INFO("%s: stacked loop control weights of %zu layers: q/k/v down %d, q/k/v gain+forget %d, ffn gain+forget %d\n",
            __func__, loop_layers.size(), n_down, n_gf, n_ffn);
}

// one matmul for the gain and forget logits of each loop control: the two [rank, n_embd] weights stacked into one
// [rank, 2*n_embd] tensor (the gain rows, then the forget rows); every output row keeps its own dot product. Plain
// float types only (F32, F16, BF16: no repacked layouts), and only weights without a scale or a Hadamard fold, which
// build_lora_mm would look up by tensor. LLAMA_MERGED_CTRL_DISABLE=1 at load keeps the two matmuls; the graph also
// keeps them when a LoRA adapter is set (adapters are looked up by tensor) or the gated update is not fused
void llama_model_inkling2_loop::post_load_data() {
    llama_model_inkling2::post_load_data();

    const char * disable = getenv("LLAMA_MERGED_CTRL_DISABLE");
    if (disable && atoi(disable) != 0) {
        LLAMA_LOG_INFO("%s: LLAMA_MERGED_CTRL_DISABLE set, the loop controls keep separate gain and forget matmuls\n", __func__);
        return;
    }

    int n_merged = 0, n_kept = 0, n_stacked = 0;
    for (size_t i = 0; i < loop_layers.size(); ++i) {
        auto & l = loop_layers[i];
        for (int c = 0; c < LOOP_CTRL_COUNT; ++c) {
            // already one weight in a stack made at load (pre_alloc_tensors): no copy
            ggml_tensor * st = c == LOOP_CTRL_FFN ? l.ctrl_gf_ffn : l.ctrl_gf_qkv;
            if (st && st->data) {
                ++n_stacked;
                continue;
            }

            const ggml_tensor * g = l.ctrl_gain[c];
            const ggml_tensor * f = l.ctrl_forget[c];

            const bool ok = g && f && g->type == f->type && ggml_blck_size(g->type) == 1 &&
                ggml_are_same_shape(g, f) && ggml_is_contiguous(g) && ggml_is_contiguous(f) &&
                g->buffer && f->buffer && ggml_backend_buffer_get_type(g->buffer) == ggml_backend_buffer_get_type(f->buffer) &&
                !get_w_scale(g) && !get_w_scale(f) && !hdmd.rot.count(g) && !hdmd.rot.count(f);
            if (!ok) {
                ++n_kept;
                continue;
            }

            char name[GGML_MAX_NAME];
            snprintf(name, sizeof(name), "loop.ctrl_gain_forget.%zu.%d", core_start + i, c);

            ggml_tensor * gf = new_derived_weight(g, g->type, g->ne[0], 2*g->ne[1], name);
            if (!gf) {
                ++n_kept;
                continue;
            }

            std::vector<uint8_t> data(ggml_nbytes(g));
            ggml_backend_tensor_get(g, data.data(), 0, data.size());
            ggml_backend_tensor_set(gf, data.data(), 0, data.size());
            ggml_backend_tensor_get(f, data.data(), 0, data.size());
            ggml_backend_tensor_set(gf, data.data(), data.size(), data.size());

            l.ctrl_gain_forget[c] = gf;
            ++n_merged;
        }
    }

    LLAMA_LOG_INFO("%s: merged the gain and forget weights of %d loop controls (%d kept separate, %d in the stacks of pre_alloc_tensors)\n",
            __func__, n_merged, n_kept, n_stacked);
}

std::unique_ptr<llm_graph_context> llama_model_inkling2_loop::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_inkling2_loop::graph::graph(const llm_graph_params & params) : llama_model_inkling2::graph(params, no_build{}) {
    const auto & m = static_cast<const llama_model_inkling2_loop &>(model);
    const int start = m.core_start;
    const int end   = m.core_end;

    auto * cur = build_inputs();
    std::vector<ggml_tensor *> blocks;
    // layer visits in execution order: the prelude, every pass of the core, the coda (the draft taps' numbering)
    int visit = 0;
    for (int il = 0; il < start; ++il) {
        tap(visit++, cur);
        cur = build_layer(il, il, cur, blocks);
    }

    // every pass starts from the prelude output
    auto * prelude = cur;
    const auto prelude_blocks = blocks;
    // LoopCD: the state after the first pass
    ggml_tensor * first = nullptr;
    std::vector<ggml_tensor *> first_blocks;
    for (uint32_t pass = 0; pass < m.n_passes; ++pass) {
        // the bank of the previous pass: its blocks after the first core block, and its output
        std::vector<ggml_tensor *> bank;
        ggml_tensor * bank_out = nullptr;
        if (pass > 0) {
            bank.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
            bank_out = cur;
            cur = prelude;
            blocks = prelude_blocks;
        }
        for (int ip = start; ip < end; ++ip) {
            const int il = pass == 0 ? ip : m.n_phys + (pass - 1)*(end - start) + (ip - start);
            tap(visit++, cur);
            if (pass == 0) {
                cur = build_layer(il, ip, cur, blocks);
                continue;
            }
            const auto & loop = m.loop_layers[ip - start];
            cur = build_layer(il, ip, cur, blocks, mix(bank, bank_out, loop.msg_query, il), &loop);
        }
        if (pass == 0 && m.loopcd != LOOPCD_OFF) {
            first        = cur;
            first_blocks = blocks;
        }
    }

    for (int il = end; il < m.n_phys; ++il) {
        tap(visit++, cur);
        cur = build_layer(il, il, cur, blocks);
    }

    // the final-norm output is the tap after the last visit (z3's under LoopCD; the LoopCD coda is not tapped)
    GGML_ASSERT(visit == m.n_slot_loop);
    n_visit = visit;

    if (m.loopcd == LOOPCD_OFF) {
        build_output(cur, blocks);
        return;
    }

    // LoopCD-Logits: z3 = the model's logits; z1 = the coda, final mix, norm and head on the first pass's state, with
    // the coda in its own cache slots (n_slot_loop..), i.e. the logits of the model with one pass through the core
    ggml_tensor * z3 = build_logits(cur, blocks, nullptr);
    for (int il = end; il < m.n_phys; ++il) {
        first = build_layer(m.n_slot_loop + (il - end), il, first, first_blocks);
    }
    ggml_tensor * z1 = build_logits(first, first_blocks, "z1");
    cb(z3, "result_output_z3", -1);
    cb(z1, "result_output_z1", -1);

    ggml_tensor * out = z1;
    if (m.loopcd == LOOPCD_LOGITS) {
        // z' = z3 + w (z3 - z1)
        out = ggml_add(ctx0, z3, ggml_scale(ctx0, ggml_sub(ctx0, z3, z1), m.loopcd_w));
    } else if (m.loopcd == LOOPCD_ADAPTIVE) {
        // w = w_max (1 - (p3_top1 - p3_top2)) per output, p3 = softmax(z3); top_k returns the two best in no particular
        // order, so the margin is the absolute difference of their probabilities
        const int64_t n_out = z3->ne[1];

        ggml_tensor * p3  = ggml_soft_max(ctx0, z3);
        ggml_tensor * top = ggml_top_k(ctx0, z3, 2);                                               // [2, n_out]
        ggml_tensor * p2  = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, p3, 1, p3->ne[0], n_out), top); // [1, 2, n_out]

        ggml_tensor * pa = ggml_cont(ctx0, ggml_view_2d(ctx0, p2, 1, n_out, p2->nb[2], 0));
        ggml_tensor * pb = ggml_cont(ctx0, ggml_view_2d(ctx0, p2, 1, n_out, p2->nb[2], p2->nb[1]));

        ggml_tensor * w = ggml_scale_bias(ctx0, ggml_abs(ctx0, ggml_sub(ctx0, pa, pb)), -m.loopcd_w, m.loopcd_w); // [1, n_out]
        cb(w, "loopcd_w", -1);

        out = ggml_add(ctx0, z3, ggml_mul(ctx0, ggml_sub(ctx0, z3, z1), w));
    }

    cb(out, "result_output", -1);
    res->t_logits = out;
}
