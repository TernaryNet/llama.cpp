#include "common.cuh"

bool ggml_cuda_op_mul_mat_use_fwht(const struct ggml_tensor * op);

// Returns whether the Fast Walsh-Hadamard transform could be used.
bool ggml_cuda_op_fwht(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst);

// whether fwht_quantize_q8_1 has a kernel for transform blocks of n values
bool ggml_cuda_fwht_quantize_q8_1_supported(int n, int warp_size);

// the Walsh-Hadamard transform (blocks of n) of x [n_rows_x rows of ne10], optionally after x * signs (signs [ne10]),
// quantized to the q8_1 blocks of rows of ne10_padded values (quantize_row_q8_1_cuda's layout); bit for bit the result
// of the separate mul, transform and quantization kernels
void ggml_cuda_fwht_quantize_q8_1(const float * x, const float * signs, int n, void * vy, int64_t ne10,
        int64_t ne10_padded, int64_t n_rows_x, cudaStream_t stream);
