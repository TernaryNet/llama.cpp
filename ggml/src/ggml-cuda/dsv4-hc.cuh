#include "common-context.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// weights_scale: the SCALE node of a fused MUL -> ADD -> SIGMOID -> SCALE chain feeding src[1]
// dst_q8_1: if not null, the kernel also writes the q8_1 form of dst (F32) there (ggml_cuda_q8_1_cache layout)
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale = nullptr,
        void * dst_q8_1 = nullptr);
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused [SCALE ->] SIGMOID -> SCALE chain feeding src[2]
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr);
// fused MUL(x, scale_in) -> ADD(base) -> SIGMOID -> SCALE, dst is the SCALE node
void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst);

// F32 only: hc_post with the SIGMOID -> SCALE chain of src[2] (gate_scale_out: the SCALE) and a fused SIGMOID -> MUL -> ADD in
// front of src[0], which is then x_add + x_mul*sigmoid(x_gate)
// x_one_block: one thread block reads all inputs before it writes (the inputs may then overlap dst anywhere); for
// at most this many columns (n_embd * n_tokens)
int64_t ggml_cuda_dsv4_hc_post_tail_one_block_max();
void ggml_cuda_op_dsv4_hc_post_tail(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * gate_scale_out,
        const ggml_tensor * x_add, const ggml_tensor * x_mul, const ggml_tensor * x_gate, bool x_one_block);
// F32 only: gated hc_post (SIGMOID -> SCALE -> DSV4_HC_POST, with the x_add/x_mul/x_gate tail or without) -> RMS_NORM -> MUL at a few
// tokens in one kernel; mul_q8_1 as for the fused RMS_NORM -> MUL. red_*: x_add is not read, the kernel makes it as the
// weighted sum of the rows of red_experts (ggml_cuda_op_moe_weighted_reduction). No input may overlap hc_post or mul; hc_post, mul and
// the other operand of mul are aligned to 16 bytes, and so are the inputs with n_embd values a row.
bool ggml_cuda_dsv4_hc_post_norm_supported(int64_t n_embd, int64_t hc);
void ggml_cuda_op_dsv4_hc_post_norm(ggml_backend_cuda_context & ctx, ggml_tensor * hc_post,
        const ggml_tensor * gate_scale_out,
        const ggml_tensor * x_add, const ggml_tensor * x_mul, const ggml_tensor * x_gate,
        const ggml_tensor * rms_norm, ggml_tensor * mul, void * mul_q8_1,
        const ggml_tensor * red_experts = nullptr, const ggml_tensor * red_scale = nullptr, const ggml_tensor * red_weights = nullptr);
