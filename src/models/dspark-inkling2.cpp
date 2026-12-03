#include "models.h"

#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"

// Inkling2 DSpark: the draft of an Inkling 2 checkpoint (its mtp.safetensors). Reference: vLLM's
// vllm/models/inkling2/nvidia/dspark.py and speculator.py.
//
// The target features of a token are its four taps (see target_layer_ids): the AttnRes partial block at three layer
// visits and the final-norm output. Each draft layer l keeps its own context K/V of a token,
//     x = rms_norm(sum_t mix[l][t] f_t) * ctx_norm,  K = rope(rms_norm(k_ctx x) * k_ctx_norm),  V = v_ctx x,
// and the recurrent Markov head reads f_rnn = rms_norm(sum_t mix[n_layer][t] f_t) * markov_norm of the token before
// the anchor. A draft step is one block per sequence: the anchor (the target's last sampled token, embedded and
// normed with the target's embedding and norm) and block_size - 1 mask slots at the following positions, through
// dense pre-norm layers with bidirectional attention inside the block (local layers see the sliding window before
// the anchor), the final norm, the target's LM head, then a recurrence over the mask slots:
//     joint = [state, markov_w1[prev], hidden_i, f_rnn];  gate | cand | out = joint_proj joint + b
//     state = gate state + (1 - gate) tanh(cand);  logits_i = softcap(base_i + markov_w2 tanh(out) + markov_w2_b)
// with prev the argmax of the previous slot (the anchor for the first). markov_w2 / markov_w2_b are hidden_out folded
// through the LM head, as vLLM folds them at load.

void llama_model_dflash::load_hparams_inkling2(llama_model_loader & ml) {
    // the target's embedding and head are padded past the vocabulary
    ml.get_key(LLM_KV_VOCAB_SIZE,          hparams.n_vocab_padded);
    ml.get_key(LLM_KV_VOCAB_SIZE_UNPADDED, hparams.n_vocab_unpadded);

    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,         hparams.n_swa);
    ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);

    const size_t n_taps = target_layer_ids.size();
    if (variant != VARIANT_DSPARK || hparams.dflash_block_size < 2 || hparams.n_swa == 0 || n_taps == 0 ||
            hparams.n_dflash_ctx_mix != (uint32_t) (hparams.n_layer() + 1) * n_taps ||
            hparams.n_vocab_unpadded == 0 || hparams.n_vocab_unpadded > hparams.n_vocab_padded) {
        throw std::runtime_error("invalid Inkling2 DSpark draft metadata");
    }

    // a local layer sees n_swa positions before the block's anchor: every query of a block uses the anchor's mask row
    // (block_uniform), and that row must reach n_swa positions back
    hparams.n_swa += 1;
    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
    hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;

    // the Markov head reads f_rnn from the state embedding of the block tokens
    hparams.dspark_rnn_ctx = true;

    LLAMA_LOG_INFO("%s: Inkling2 DSpark draft: block %u, window %u, %zu taps\n", __func__,
            hparams.dflash_block_size, hparams.n_swa - 1, n_taps);
}

void llama_model_dflash::load_tensors_inkling2() {
    LLAMA_LOAD_LOCALS;

    const int64_t n_vocab_padded = hparams.n_vocab_padded;
    const int64_t rank = ml->get_tensor_meta("markov_w1.weight")->ne[0];

    // the target's embedding, its norm and LM head are shared through ctx_other; a standalone draft carries copies
    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,      "weight"), { n_embd, n_vocab_padded }, TENSOR_NOT_REQUIRED);
    tok_norm = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD_NORM, "weight", 0), { n_embd },              TENSOR_NOT_REQUIRED);
    output   = create_tensor(tn(LLM_TENSOR_OUTPUT,          "weight"), { n_embd, n_vocab_padded }, TENSOR_NOT_REQUIRED);

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd }, 0);

    dspark_mask_embd   = create_tensor(tn(LLM_TENSOR_DSPARK_MASK_EMBD,   "weight"), { n_embd, hparams.dflash_block_size - 1 }, 0);
    dspark_markov_w1   = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W1,   "weight"), { rank, n_vocab_padded }, 0);
    dspark_markov_w2   = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W2,   "weight"), { rank, n_vocab_padded }, 0);
    dspark_markov_w2_b = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W2,   "bias"),   { n_vocab_padded },       0);
    dspark_joint_proj   = create_tensor(tn(LLM_TENSOR_DSPARK_JOINT_PROJ, "weight"), { 2*rank + 2*n_embd, 3*rank }, 0);
    dspark_joint_proj_b = create_tensor(tn(LLM_TENSOR_DSPARK_JOINT_PROJ, "bias"),   { 3*rank }, 0);
    dspark_markov_norm  = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_NORM, "weight"), { n_embd }, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm   = create_tensor(tn(LLM_TENSOR_ATTN_NORM,   "weight", i), { n_embd }, 0);
        layer.wq          = create_tensor(tn(LLM_TENSOR_ATTN_Q,      "weight", i), { n_embd, n_embd_head_k * n_head }, 0);
        layer.wk          = create_tensor(tn(LLM_TENSOR_ATTN_K,      "weight", i), { n_embd, n_embd_k_gqa }, 0);
        layer.wv          = create_tensor(tn(LLM_TENSOR_ATTN_V,      "weight", i), { n_embd, n_embd_v_gqa }, 0);
        layer.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", i), { n_embd_head_k * n_head, n_embd }, 0);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), { n_embd_head_k }, 0);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), { n_embd_head_k }, 0);

        layer.dflash_wk_ctx     = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_K_CTX,      "weight", i), { n_embd, n_embd_k_gqa }, 0);
        layer.dflash_wv_ctx     = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_V_CTX,      "weight", i), { n_embd, n_embd_v_gqa }, 0);
        layer.dflash_k_ctx_norm = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_K_CTX_NORM, "weight", i), { n_embd_head_k }, 0);
        layer.dflash_ctx_norm   = create_tensor(tn(LLM_TENSOR_DFLASH_CTX_NORM,        "weight", i), { n_embd }, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), { n_embd }, 0);
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), { n_embd, n_ff }, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), { n_ff, n_embd }, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), { n_embd, n_ff }, 0);
    }

    LLAMA_LOG_INFO("%s: Inkling2 DSpark: rnn Markov head (rank = %lld), %s target embedding and head\n", __func__,
            (long long) rank, tok_embd && output ? "own copies of the" : "the");
}

ggml_tensor * llama_model_dflash::graph_inkling2::build_ctx_mix(ggml_tensor * feats, int row, ggml_tensor * norm, int il) {
    const int64_t n_taps = (int64_t) model.target_layer_ids.size();

    ggml_tensor * mixed = nullptr;
    for (int64_t t = 0; t < n_taps; ++t) {
        ggml_tensor * tap = ggml_view_2d(ctx0, feats, n_embd, n_tokens, feats->nb[1], t*n_embd*ggml_element_size(feats));
        tap = ggml_scale(ctx0, ggml_cont(ctx0, tap), hparams.dflash_ctx_mix[row*n_taps + t]);
        mixed = mixed ? ggml_add(ctx0, mixed, tap) : tap;
    }

    return build_norm(mixed, norm, nullptr, LLM_NORM_RMS, il);
}

// injection batch: the context K/V of every layer, and each token's f_rnn as h_nextn
void llama_model_dflash::graph_inkling2::build_inject_ctx() {
    const int64_t n_embd_inp = hparams.n_embd_inp_enc();

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd_inp);
    ggml_tensor * feats = build_inp_target_features(*this, *inp, n_embd_inp);
    cb(feats, "inp_target_features", -1);
    res->add_input(std::move(inp));

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * x = build_ctx_mix(feats, il, layer.dflash_ctx_norm, il);
        cb(x, "ctx_mix", il);

        ggml_tensor * Kcur = ggml_reshape_3d(ctx0, build_lora_mm(layer.dflash_wk_ctx, x), n_embd_head, n_head_kv, n_tokens);
        ggml_tensor * Vcur = ggml_reshape_3d(ctx0, build_lora_mm(layer.dflash_wv_ctx, x), n_embd_head, n_head_kv, n_tokens);

        Kcur = build_norm(Kcur, layer.dflash_k_ctx_norm, nullptr, LLM_NORM_RMS, il);
        Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos, nullptr, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow);
        cb(Kcur, "Kcur_ctx", il);
        cb(Vcur, "Vcur_ctx", il);

        const bool    is_swa = hparams.is_swa(il);
        const auto  * kv     = is_swa ? inp_attn_iswa->mctx->get_swa() : inp_attn_iswa->mctx->get_base();
        ggml_tensor * k_idxs = is_swa ? inp_attn_iswa->get_k_idxs_swa() : inp_attn_iswa->get_k_idxs();
        ggml_tensor * v_idxs = is_swa ? inp_attn_iswa->get_v_idxs_swa() : inp_attn_iswa->get_v_idxs();
        // rotate K/V into the cache's rotated space (quantized caches)
        ggml_tensor * k_rot  = is_swa ? inp_attn_iswa->self_k_rot_swa[il] : inp_attn_iswa->self_k_rot[il];
        ggml_tensor * v_rot  = is_swa ? inp_attn_iswa->self_v_rot_swa[il] : inp_attn_iswa->self_v_rot[il];
        if (k_rot) {
            Kcur = llama_mul_mat_hadamard(ctx0, Kcur, k_rot);
        }
        if (v_rot) {
            Vcur = llama_mul_mat_hadamard(ctx0, Vcur, v_rot);
        }
        ggml_build_forward_expand(gf, kv->cpy_k(ctx0, Kcur, k_idxs, il));
        ggml_build_forward_expand(gf, kv->cpy_v(ctx0, Vcur, v_idxs, il));
    }

    // the Markov head's context of each token, read back by the driver for the token before the next anchor
    ggml_tensor * f_rnn = build_ctx_mix(feats, n_layer, model.dspark_markov_norm, -1);
    cb(f_rnn, "f_rnn", -1);

    res->t_embd    = f_rnn;
    res->t_h_nextn = f_rnn;
    ggml_build_forward_expand(gf, f_rnn);
}

// The drafted slots of a block batch: k when the outputs are exactly mask slots 1..k of every block (what the driver
// asks for: the draft is the first n_max slots), 0 otherwise. With k > 0 the LM head and the Markov chain are computed
// for those slots only: slot i of the chain reads slots 1..i, so the drafts are the same and the head columns and the
// chain steps of the slots nobody reads (block_size - 1 - k of them, each a 201,024 x 256 mat-vec, a top-k and an
// argmax over the vocabulary) are not run. LLAMA_DSPARK_CHAIN_FULL=1: the whole chain, as before.
static int64_t dspark_inkling2_drafted_slots(const llama_ubatch & ubatch, int64_t bs) {
    static const bool full = [] {
        const char * e = getenv("LLAMA_DSPARK_CHAIN_FULL");
        return e != nullptr && atoi(e) != 0;
    }();
    const int64_t n_tokens = ubatch.n_tokens;
    const int64_t n_blocks = ubatch.n_seqs_unq;
    if (full || !ubatch.output || n_blocks <= 0 || n_tokens != bs*n_blocks) {
        return 0;
    }
    int64_t n_out = 0;
    for (int64_t t = 0; t < n_tokens; ++t) {
        n_out += ubatch.output[t] != 0;
    }
    const int64_t k = n_out/n_blocks;
    if (k < 1 || k > bs - 1 || k*n_blocks != n_out) {
        return 0;
    }
    for (int64_t t = 0; t < n_tokens; ++t) {
        const int64_t i = t % bs;
        if ((ubatch.output[t] != 0) != (i >= 1 && i <= k)) {
            return 0;
        }
    }
    return k;
}

// Whether every chain slot of a block batch asks for the greedy token: its sampling row (see build_markov) holds no
// noise and 1/temp = 1, which is what the driver writes unless the draft is probabilistic. The token of such a slot is
// the argmax of its logits: the argmax over the top k_top logits of logit*1 + 0 is the same element, so the top-k, the
// noise mask and the perturbed logits need not be built. LLAMA_DSPARK_GREEDY_TOPK=1: built always, as before.
static bool dspark_inkling2_rows_greedy(const llama_ubatch & ubatch, int64_t bs, int64_t n_embd, int64_t n_chain) {
    static const bool always_topk = [] {
        const char * e = getenv("LLAMA_DSPARK_GREEDY_TOPK");
        return e != nullptr && atoi(e) != 0;
    }();
    if (always_topk || !ubatch.embd_state || ubatch.n_tokens % bs != 0) {
        return false;
    }
    for (int64_t t = 0; t < (int64_t) ubatch.n_tokens; ++t) {
        const int64_t i = t % bs;
        if (i < 1 || i > n_chain) {
            continue;
        }
        const float * row = ubatch.embd_state + (size_t) t*n_embd;
        for (int64_t k = 0; k < LLAMA_DSPARK_DRAFT_TOP_K; ++k) {
            if (row[k] != 0.0f) {
                return false;
            }
        }
        if (row[LLAMA_DSPARK_DRAFT_TOP_K] != 1.0f) {
            return false;
        }
    }
    return true;
}

// the number of chain slots and the kind of draw are part of the block graph's topology
struct llm_graph_input_dspark_chain : public llm_graph_input_i {
    llm_graph_input_dspark_chain(int64_t bs, int64_t n_embd, int64_t k, bool greedy) : bs(bs), n_embd(n_embd), k(k), greedy(greedy) {}

    void set_input(const llama_ubatch * /*ubatch*/) override {}

    bool can_reuse(const llm_graph_params & params) override {
        return dspark_inkling2_drafted_slots(params.ubatch, bs) == k &&
            dspark_inkling2_rows_greedy(params.ubatch, bs, n_embd, k > 0 ? k : bs - 1) == greedy;
    }

    const int64_t bs;
    const int64_t n_embd;
    const int64_t k;
    const bool    greedy;
};

// the recurrent Markov head over the mask slots of every block, a token sampled per slot and the next slot conditioned
// on it (as vLLM's Inkling2DSparkSpeculator._sample_sequential):
//   base   [n_vocab_padded, n_tokens], block-major
//   hidden [n_embd, n_tokens]
//   state  [n_embd, n_tokens], the state embedding of the block tokens: the anchor's row (slot 0) holds f_rnn; the row
//          of mask slot i holds the sampling of slot i: [g_0 .. g_{K-1}, inv_t, ...], K = LLAMA_DSPARK_DRAFT_TOP_K
// The token of slot i is the argmax over the K largest logits of the slot of logit*inv_t + g_k: with g_k Gumbel(0, 1)
// noise it is a sample of softmax(logit/t) over those K logits (the draft sampler's top-k + temperature), with g_k = 0
// and inv_t = 1 the greedy argmax. Returns the logits (cut to the vocabulary); the tokens of the chain (the anchor's
// for slot 0) go to t_h_nextn, element 0 of each row, so the driver reads exactly the tokens the chain conditioned on.
//
// cut (the drafted slots only, see dspark_inkling2_drafted_slots): base is [n_vocab_padded, n_chain*n_blocks], slots
// 1..n_chain of every block, block-major; the chain stops after slot n_chain and the result is the logits of those
// slots, [n_vocab, n_chain*n_blocks] block-major (the batch's outputs in order). The tokens of the later slots read 0.
// whether a CUDA device is registered: there a verify batch of another size costs no graph rebuild (a scheduler per
// token count) and a cut-off pays (RTX PRO 6000 and H100, 12 prompts x 128 tokens: 0.3 on the product is the best of
// 0.1 - 0.7, per slot or on the product, at K = 3, 4 and 6)
static bool dspark_cuda_device() {
    static const bool v = [] {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_dev_get(i));
            if (reg != nullptr && strcmp(ggml_backend_reg_name(reg), "CUDA") == 0) {
                return true;
            }
        }
        return false;
    }();
    return v;
}

// The cut-off of a greedy draft's slot probability (see LLAMA_DSPARK_DRAFT_CONF_MIN); 0: none
float llama_dspark_draft_conf_min() {
    static const float v = [] {
        const char * e = getenv("LLAMA_DSPARK_CONF_MIN");
        const float  f = e != nullptr ? (float) atof(e) : dspark_cuda_device() ? LLAMA_DSPARK_DRAFT_CONF_MIN_CUDA : LLAMA_DSPARK_DRAFT_CONF_MIN;
        return f > 0.0f && f < 1.0f ? f : 0.0f;
    }();
    return v;
}

// whether the cut-off applies to the product of the probabilities of the slots so far (LLAMA_DSPARK_CONF_CUM=1 / 0;
// unset: with a CUDA device)
bool llama_dspark_draft_conf_cum() {
    static const bool v = [] {
        const char * e = getenv("LLAMA_DSPARK_CONF_CUM");
        return e != nullptr ? atoi(e) != 0 : dspark_cuda_device();
    }();
    return v;
}

ggml_tensor * llama_model_dflash::graph_inkling2::build_markov(ggml_tensor * base, ggml_tensor * hidden, ggml_tensor * state, ggml_tensor * tokens,
        int64_t n_chain, bool cut, bool greedy) {
    const int64_t bs       = hparams.dflash_block_size;
    const int64_t n_blocks = n_tokens / bs;
    const int64_t n_vocab  = hparams.n_vocab_unpadded;
    const int64_t rank     = model.dspark_markov_w1->ne[0];
    const int64_t k_top    = LLAMA_DSPARK_DRAFT_TOP_K;
    const float   cap      = hparams.f_final_logit_softcapping;

    GGML_ASSERT(n_embd > k_top && n_vocab >= k_top);

    // [n, n_blocks] view of slot i of every block
    const auto slot = [&](ggml_tensor * t, int64_t i) {
        return ggml_view_2d(ctx0, t, t->ne[0], n_blocks, (size_t) bs*t->nb[1], (size_t) i*t->nb[1]);
    };
    // softcap(x) cut to the vocabulary
    const auto finish = [&](ggml_tensor * x) {
        if (cap != 0.0f) {
            x = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, x, 1.0f/cap)), cap);
        }
        return ggml_cont(ctx0, ggml_view_2d(ctx0, x, n_vocab, x->ne[1], x->nb[1], 0));
    };

    // token ids as floats, for the chain's output
    ggml_tensor * ids = ggml_reshape_2d(ctx0, ggml_arange(ctx0, 0.0f, (float) n_vocab, 1.0f), 1, n_vocab);

    // anchors and their context state
    ggml_tensor * prev = ggml_cont_1d(ctx0, ggml_view_2d(ctx0, tokens, 1, n_blocks, (size_t) bs*tokens->nb[0], 0), n_blocks);
    ggml_tensor * f_rnn = ggml_cont(ctx0, slot(state, 0));

    // [n_vocab_padded, n_blocks] view of the base logits of slot i of every block
    const auto base_slot = [&](int64_t i) {
        return cut
            ? ggml_view_2d(ctx0, base, base->ne[0], n_blocks, (size_t) n_chain*base->nb[1], (size_t) (i - 1)*base->nb[1])
            : slot(base, i);
    };

    // the anchor slot predicts nothing: its logits pass through unbiased (not computed when cut)
    ggml_tensor * cat  = cut ? nullptr : finish(ggml_cont(ctx0, slot(base, 0)));
    ggml_tensor * toks = ggml_get_rows(ctx0, ids, prev);                       // [1, n_blocks]

    ggml_tensor * h = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, rank, n_blocks), 0.0f);

    // greedy chains with a probability cut-off: the sum over the vocabulary of exp(logit - largest logit) of every
    // slot, [1, n_blocks] each (slot 0, the anchor: 1), beside the tokens in h_nextn. Off the chain: the next slot
    // waits for the token only.
    const bool conf = greedy && llama_dspark_draft_conf_min() > 0.0f;
    ggml_tensor * sums = conf ? ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_blocks), 1.0f) : nullptr;
    // [n, n_blocks] -> [1, n_blocks], the sum over dim 0 in stages of 1024 (one block of threads a stage row)
    const auto sum0 = [&](ggml_tensor * t) {
        int64_t n = t->ne[0];
        while (n > 1024) {
            const int64_t m = (n + 1023)/1024;
            if (m*1024 != n) {
                t = ggml_pad(ctx0, t, (int) (m*1024 - n), 0, 0, 0);
            }
            t = ggml_sum_rows(ctx0, ggml_reshape_2d(ctx0, t, 1024, m*n_blocks));
            t = ggml_reshape_2d(ctx0, t, m, n_blocks);
            n = m;
        }
        return ggml_sum_rows(ctx0, t);
    };

    for (int64_t i = 1; i <= n_chain; ++i) {
        ggml_tensor * w1_prev = ggml_get_rows(ctx0, model.dspark_markov_w1, prev); // [rank, n_blocks]

        ggml_tensor * joint = ggml_concat(ctx0, h, w1_prev, 0);
        joint = ggml_concat(ctx0, joint, ggml_cont(ctx0, slot(hidden, i)), 0);
        joint = ggml_concat(ctx0, joint, f_rnn, 0);                            // [2 rank + 2 n_embd, n_blocks]
        joint = ggml_add(ctx0, build_lora_mm(model.dspark_joint_proj, joint), model.dspark_joint_proj_b);
        cb(joint, "markov_joint", (int) i);

        const auto chunk = [&](int64_t k) {
            return ggml_cont(ctx0, ggml_view_2d(ctx0, joint, rank, n_blocks, joint->nb[1], k*rank*ggml_element_size(joint)));
        };
        ggml_tensor * gate = ggml_sigmoid(ctx0, chunk(0));
        ggml_tensor * cand = ggml_tanh(ctx0, chunk(1));

        // h = gate * h + (1 - gate) * cand
        h = ggml_add(ctx0, cand, ggml_mul(ctx0, gate, ggml_sub(ctx0, h, cand)));
        ggml_tensor * latent = ggml_tanh(ctx0, chunk(2));

        // bias = lm_head (hidden_out latent + hidden_out_b), folded
        ggml_tensor * bias = ggml_add(ctx0, build_lora_mm(model.dspark_markov_w2, latent), model.dspark_markov_w2_b);

        ggml_tensor * col = finish(ggml_add(ctx0, base_slot(i), bias));      // [n_vocab, n_blocks]
        cb(col, "markov_logits", (int) i);

        cat = cat ? ggml_concat(ctx0, cat, col, 1) : col;

        if (greedy) {
            // no noise and 1/temp = 1 on every slot (dspark_inkling2_rows_greedy): the token is the argmax
            prev = ggml_argmax(ctx0, col);                                      // I32 [n_blocks]
            if (conf) {
                // the largest logit of every block, [1, n_blocks]
                ggml_tensor * top = nullptr;
                for (int64_t b = 0; b < n_blocks; ++b) {
                    ggml_tensor * colb = ggml_reshape_2d(ctx0, ggml_view_1d(ctx0, col, n_vocab, (size_t) b*col->nb[1]), 1, n_vocab);
                    ggml_tensor * topb = ggml_get_rows(ctx0, colb, n_blocks == 1 ? prev : ggml_view_1d(ctx0, prev, 1, (size_t) b*prev->nb[0]));
                    top = top ? ggml_concat(ctx0, top, topb, 1) : topb;
                }
                ggml_tensor * sum = sum0(ggml_exp(ctx0, ggml_sub(ctx0, col, top)));
                cb(sum, "markov_conf", (int) i);
                sums = ggml_concat(ctx0, sums, sum, 1);
            }
        } else {
            // the slot's sample: argmax over its top k_top logits of logit*inv_t + noise (-inf elsewhere)
            ggml_tensor * samp  = slot(state, i);
            ggml_tensor * noise = ggml_cont(ctx0, ggml_view_2d(ctx0, samp, k_top, n_blocks, samp->nb[1], 0));
            ggml_tensor * inv_t = ggml_cont(ctx0, ggml_view_2d(ctx0, samp, 1, n_blocks, samp->nb[1], k_top*ggml_element_size(samp)));
            ggml_tensor * top   = ggml_top_k(ctx0, col, k_top);                // I32 [k_top, n_blocks]

            ggml_tensor * mask = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_vocab, n_blocks), -INFINITY);
            mask = ggml_set_rows(ctx0, mask, ggml_reshape_3d(ctx0, noise, 1, k_top, n_blocks), top);

            ggml_tensor * pert = ggml_add(ctx0, ggml_mul(ctx0, col, inv_t), ggml_reshape_2d(ctx0, mask, n_vocab, n_blocks));
            prev = ggml_argmax(ctx0, pert);                                     // I32 [n_blocks]
        }
        cb(prev, "markov_token", (int) i);

        toks = ggml_concat(ctx0, toks, ggml_get_rows(ctx0, ids, prev), 1);
    }

    if (sums) {
        // element 1 of every row
        toks = ggml_concat(ctx0, toks, sums, 0);
    }
    const int64_t n_row = toks->ne[0];

    if (n_chain < bs - 1) {
        // the slots after the chain: token 0
        toks = ggml_pad(ctx0, toks, 0, (int) (n_blocks*(bs - 1 - n_chain)), 0, 0);
    }

    // the chain's tokens (and sums), block-major, in element 0 (and 1) of n_embd-wide rows (read as h_nextn)
    toks = ggml_reshape_3d(ctx0, toks, n_row, n_blocks, bs);
    toks = ggml_cont(ctx0, ggml_permute(ctx0, toks, 0, 2, 1, 3));
    toks = ggml_pad(ctx0, ggml_reshape_2d(ctx0, toks, n_row, n_tokens), (int) (n_embd - n_row), 0, 0, 0);
    res->t_h_nextn = toks;
    ggml_build_forward_expand(gf, toks);

    if (cut) {
        // cat is slot-major over the drafted slots; one block: already the outputs in order
        if (n_blocks == 1) {
            return cat;
        }
        ggml_tensor * out = ggml_reshape_3d(ctx0, cat, n_vocab, n_blocks, n_chain);
        out = ggml_cont(ctx0, ggml_permute(ctx0, out, 0, 2, 1, 3));
        return ggml_reshape_2d(ctx0, out, n_vocab, n_chain*n_blocks);
    }

    // cat is slot-major; restore the block-major token order
    ggml_tensor * out = ggml_reshape_3d(ctx0, cat, n_vocab, n_blocks, bs);
    out = ggml_cont(ctx0, ggml_permute(ctx0, out, 0, 2, 1, 3));
    return ggml_reshape_2d(ctx0, out, n_vocab, n_tokens);
}

llama_model_dflash::graph_inkling2::graph_inkling2(const llm_graph_params & params) : graph_base(params) {
    GGML_ASSERT(use_iswa && "the Inkling2 DSpark draft has sliding-window layers");

    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.embd || ubatch.embd_row) {
        build_inject_ctx();
        return;
    }

    const int64_t bs       = hparams.dflash_block_size;
    const int64_t n_blocks = ubatch.n_seqs_unq;
    const float   kq_scale = 1.0f/sqrtf(float(n_embd_head));

    // a draft step: one block of bs tokens per sequence, with state embeddings (f_rnn on the anchor, the sampling of
    // each mask slot on the slot, see build_markov)
    const bool is_block = ubatch.embd_state && n_blocks > 0 && n_tokens == bs*n_blocks;

    // a state embedding outside a draft block (e.g. the zero state of a compatibility probe) is not read
    ggml_tensor * inp_tokens = nullptr;
    ggml_tensor * state      = nullptr;
    if (is_block) {
        auto inp = std::make_unique<llm_graph_input_embd_h>(n_embd, n_embd);
        inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp->tokens);
        inp->h = build_inp_embd_state(inp.get(), n_embd);
        inp_tokens = inp->tokens;
        state      = inp->h;
        res->t_inp_tokens = inp_tokens;
        res->add_input(std::move(inp));
    } else {
        inp_tokens = build_inp_tokens();
    }

    ggml_tensor * tok_embd = get_tok_embd(*this, model);
    ggml_tensor * tok_norm = get_tok_norm(*this, model);

    ggml_tensor * inpL;
    if (is_block) {
        // slot 0: the anchor, embedded and normed as by the target; slot k > 0: mask row k - 1
        ggml_tensor * anchors = ggml_cont_1d(ctx0, ggml_view_2d(ctx0, inp_tokens, 1, n_blocks, (size_t) bs*inp_tokens->nb[0], 0), n_blocks);
        anchors = build_norm(ggml_get_rows(ctx0, tok_embd, anchors), tok_norm, nullptr, LLM_NORM_RMS, -1);
        inpL = ggml_reshape_3d(ctx0, anchors, n_embd, 1, n_blocks);

        ggml_tensor * masks = ggml_view_2d(ctx0, model.dspark_mask_embd, n_embd, bs - 1, model.dspark_mask_embd->nb[1], 0);
        masks = ggml_repeat_4d(ctx0, ggml_cast(ctx0, masks, GGML_TYPE_F32), n_embd, bs - 1, n_blocks, 1);
        inpL = ggml_reshape_2d(ctx0, ggml_concat(ctx0, inpL, masks, 1), n_embd, n_tokens);

        // the whole block shares the mask row of its anchor
        inp_attn_iswa->self_attn_mask_swa.block_uniform = true;
    } else {
        // not a draft block (e.g. graph reserve): every token embedded as an anchor
        inpL = build_norm(ggml_get_rows(ctx0, tok_embd, inp_tokens), tok_norm, nullptr, LLM_NORM_RMS, -1);
    }
    cb(inpL, "inp_block_embd", -1);

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * cur = build_norm(inpL, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        ggml_tensor * Qcur = ggml_reshape_3d(ctx0, build_lora_mm(layer.wq, cur), n_embd_head, n_head,    n_tokens);
        ggml_tensor * Kcur = ggml_reshape_3d(ctx0, build_lora_mm(layer.wk, cur), n_embd_head, n_head_kv, n_tokens);
        ggml_tensor * Vcur = ggml_reshape_3d(ctx0, build_lora_mm(layer.wv, cur), n_embd_head, n_head_kv, n_tokens);

        Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
        Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);

        Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, nullptr, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow);
        Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos, nullptr, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow);
        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);

        // non-causal (the driver turns causal attention off): the block sees itself and its context
        cur = build_attn(inp_attn_iswa, layer.wo, nullptr, nullptr, Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
        cb(cur, "attn_out", il);

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpL);
        cb(ffn_inp, "ffn_inp", il);

        cur = build_norm(ffn_inp, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cur = build_ffn(cur,
                layer.ffn_up,   nullptr, nullptr,
                layer.ffn_gate, nullptr, nullptr,
                layer.ffn_down, nullptr, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        inpL = ggml_add(ctx0, cur, ffn_inp);
        cb(inpL, "l_out", il);
    }

    ggml_tensor * hidden = build_norm(inpL, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(hidden, "result_norm", -1);
    res->t_embd = hidden;

    // the drafted slots of a block batch (0: not the driver's output pattern, the whole chain)
    const int64_t n_drafted = is_block ? dspark_inkling2_drafted_slots(ubatch, bs) : 0;
    const bool    cut       = n_drafted > 0;
    const bool    greedy    = is_block && dspark_inkling2_rows_greedy(ubatch, bs, n_embd, cut ? n_drafted : bs - 1);
    if (is_block) {
        res->add_input(std::make_unique<llm_graph_input_dspark_chain>(bs, n_embd, n_drafted, greedy));
    }

    const auto [output, output_s] = get_lm_head(*this, model);
    ggml_tensor * head_inp = hidden;
    if (cut) {
        // slots 1..n_drafted of every block, block-major
        ggml_tensor * h3 = ggml_view_3d(ctx0, hidden, n_embd, n_drafted, n_blocks, hidden->nb[1], (size_t) bs*hidden->nb[1], hidden->nb[1]);
        head_inp = ggml_reshape_2d(ctx0, ggml_cont(ctx0, h3), n_embd, n_drafted*n_blocks);
    }
    ggml_tensor * base = build_lora_mm(output, head_inp, output_s);
    cb(base, "result_base", -1);

    ggml_tensor * logits;
    if (is_block) {
        logits = build_markov(base, hidden, state, inp_tokens, cut ? n_drafted : bs - 1, cut, greedy);
    } else {
        const float cap = hparams.f_final_logit_softcapping;
        logits = base;
        if (cap != 0.0f) {
            logits = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, logits, 1.0f/cap)), cap);
        }
        logits = ggml_cont(ctx0, ggml_view_2d(ctx0, logits, hparams.n_vocab_unpadded, logits->ne[1], logits->nb[1], 0));
    }

    // Greedy drafts are read from the chain's tokens (h_nextn, built and expanded in build_markov) and nothing reads the
    // logits of the drafted slots: the driver asks for them only to report q of a probabilistic draft. They are not an
    // output then, so neither their join, nor the backend draft sampler's pad and top-k over every one of them (ten
    // kernels a slot at the end of the chain), nor their copies are in the graph.
    // LLAMA_DSPARK_GREEDY_LOGITS=1: the logits stay an output, as before.
    static const bool greedy_logits = [] {
        const char * e = getenv("LLAMA_DSPARK_GREEDY_LOGITS");
        return e != nullptr && atoi(e) != 0;
    }();
    if (is_block && cut && greedy && !greedy_logits) {
        return;
    }

    // a cut chain gives the output rows; otherwise every row is there and the batch's output rows are picked
    if (!cut && n_outputs < n_tokens) {
        logits = ggml_get_rows(ctx0, logits, build_inp_out_ids());
    }

    cb(logits, "result_output", -1);
    res->t_logits = logits;
    ggml_build_forward_expand(gf, logits);
}
