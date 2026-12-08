#include "common.cuh"

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node = nullptr, ggml_tensor * silu_dst = nullptr);

// fork: CONCAT(state, x^T) -> SSM_CONV [-> SILU] at one token with the store of the new state, in one kernel.
// state: [d_conv - 1, d_inner], x_new: [1, d_inner] (a transposed row), w: [d_conv, d_inner], cell: the d_inner *
// (d_conv - 1) values of the new state (the same memory as state, or apart from it), out: [d_inner].
// n_norm (up to 2), norm_rms, norm_scale: RMS_NORM -> SCALE chains on views of out with rows of
// ggml_cuda_ssm_conv_step_norm_cols() values that start at a multiple of that in out; the kernel writes the results of
// the SCALE nodes too (d_inner is then a multiple of the row length, the results are aligned to 16 bytes).
// win_cols (I32 [d_conv - 1]): the replay form of a recurrent rollback (build_conv_state_replay). state: the history
// [d_inner, columns] whose columns win_cols are the window, x_new: [d_inner, n_tok], cell: [d_inner, n_store], the
// first columns of the history, which take the last n_store columns of the window and the new inputs; with SILU.
bool ggml_cuda_ssm_conv_step_supported(int64_t d_conv);
int  ggml_cuda_ssm_conv_step_norm_cols();
int  ggml_cuda_ssm_conv_step_max_tokens();
void ggml_cuda_op_ssm_conv_step(ggml_backend_cuda_context & ctx, const ggml_tensor * state, const ggml_tensor * x_new,
    const ggml_tensor * w, ggml_tensor * cell, ggml_tensor * out, bool apply_silu,
    int n_norm = 0, const ggml_tensor * const * norm_rms = nullptr, ggml_tensor * const * norm_scale = nullptr,
    const ggml_tensor * win_cols = nullptr);
