#pragma once

#include "llama.h"

#include <cstdint>
#include <vector>

#define LLAMA_MAX_SEQ 256

struct llama_cparams {
    uint32_t n_ctx;           // context size used during inference
    uint32_t n_ctx_seq;       // context for a single sequence
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_rs_seq;        // number of recurrent-state snapshots per seq for rollback
    uint32_t n_outputs_max;   // max outputs supported by the context
    uint32_t n_outputs_max_per_seq;
    int32_t  n_threads;       // number of threads to use for generation
    int32_t  n_threads_batch; // number of threads to use for batch processing

    int32_t  nextn_layer_offset = 0;

    float rope_freq_base;
    float rope_freq_scale;

    uint32_t n_ctx_orig_yarn;
    // These hyperparameters are not exposed in GGUF, because all
    // existing YaRN models use the same values for them.
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;

    bool embeddings;
    bool embeddings_nextn;        // also extract the hidden state before the final output norm
    bool embeddings_nextn_masked; // extract for only rows where batch.logits != 0
    bool causal_attn;
    bool offload_kqv;
    bool flash_attn;
    bool auto_fa;
    bool fused_dsv4_hc_pre;
    bool fused_dsv4_hc_comb;
    bool fused_dsv4_hc_post;
    bool auto_fhc;
    bool fused_top_k_mask;   // use fused top-k sparse attention mask
    bool auto_ftkm;
    bool fused_rel_bias_mask; // build the per-head relative-bias mask with one op (ggml_rel_bias_mask)
    bool auto_frbm;
    bool fused_rel_bias_sink; // subtract the attention sink logits inside ggml_rel_bias_mask_ext (its sinks input)
    bool auto_frbs;
    bool rel_bias_unpadded;   // with the sinks inside: the unpadded bias table and the op's implicit zero bin (no per-token pad)
    bool fused_mix_views;     // Inkling: read the mix outputs and the loop messages as views (no ggml_cont copy)
    bool shared_zero_sink;    // Inkling: one zero attention sink for all layers (not one ggml_fill per layer)
    bool fused_clip_rows;     // Inkling: the row clip of Q, K and R as one op (ggml_clip_rows)
    bool auto_fclip;
    bool fused_short_conv;    // Inkling: convolve() and the residual add after it as one op (ggml_short_conv)
    bool auto_fsconv;
    bool fused_depth_mix;     // Inkling: mix(), the attention over the depth, as one op (ggml_depth_mix)
    bool auto_fdmix;
    bool fused_situ;          // Inkling: the SITU expert activation and the down rotation's sign flip as one op
    bool auto_fsitu;
    bool fused_rms_norm_cat;  // Inkling: the two rms norms and the concat of the loop control input (ggml_rms_norm_cat)
    bool auto_fnormcat;
    bool fused_gated_update;  // Inkling: the gated update of the loop control (ggml_gated_update)
    bool auto_fgupd;
    bool fused_kv_rows;      // unified cache: attend to the cells of each sequence only (ggml_flash_attn_ext_rows)
    bool auto_fkvr;
    bool no_perf;
    bool op_offload;
    bool kv_unified;
    bool pipeline_parallel;
    bool training;           // set by llama_opt_init()
    bool moe_random_routing; // benchmark only: random expert ids in the MoE GEMMs

    size_t moe_cache_size;
    float  moe_cache_cpu_share;

    std::vector<bool> embeddings_layer_inp; // [n_layer()] extract input embeddings for layer
    bool embeddings_layer_inp_dev; // write enabled layer inputs to a device buffer instead of host
    bool embeddings_nextn_dev;     // write the unmasked h_nextn rows to a device buffer instead of host, see llama_set_embeddings_nextn_dev()

    enum llama_context_type ctx_type;
    enum llama_rope_scaling_type rope_scaling_type;
    enum llama_pooling_type pooling_type;

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;

    llama_context * ctx_other;

    // context whose h_nextn device buffer holds the state rows of a batch, see llama_set_ctx_state_src()
    llama_context * ctx_state_src;
};
