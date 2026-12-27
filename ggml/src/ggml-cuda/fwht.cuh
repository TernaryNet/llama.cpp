#include "common-context.cuh"

bool ggml_cuda_op_mul_mat_use_fwht(const struct ggml_tensor * op);

// Returns whether the Fast Walsh-Hadamard transform could be used.
// signs: the input is multiplied by signs[e % nelements(signs)] first (src is then the input of that MUL, with dst's
// elements in any shape). dst_q8_1: the q8_1 form of dst is written there as well (ggml_cuda_q8_1_cache layout).
bool ggml_cuda_op_fwht(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst,
        const ggml_tensor * signs = nullptr, void * dst_q8_1 = nullptr);

// the transform sizes ggml_cuda_op_fwht has a kernel for
bool ggml_cuda_op_fwht_supported(int64_t n);

// fork: RMS_NORM -> MUL (gamma) -> MUL by silu(z) or sigmoid(z) (ggml_cuda_op_rms_norm_mul_silu) and the rotation of the
// result times signs, in one kernel; rot: the MUL_MAT with the Hadamard hint. The caller has checked the norm with
// ggml_cuda_rms_norm_mul_silu_supported.
bool ggml_cuda_rms_norm_mul_silu_fwht_supported(const ggml_tensor * rms_norm, const ggml_tensor * rot, const ggml_tensor * signs);
void ggml_cuda_op_rms_norm_mul_silu_fwht(ggml_backend_cuda_context & ctx, const ggml_tensor * rms_norm, const ggml_tensor * mul,
        const ggml_tensor * z, ggml_tensor * rot, const ggml_tensor * signs, void * dst_q8_1, bool silu);
