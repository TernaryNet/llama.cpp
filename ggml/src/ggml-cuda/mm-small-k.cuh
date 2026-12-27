#pragma once

#include "common-context.cuh"

// matmul with a tiny inner dimension, e.g. the hyper-connection stream mixing of NemoChonk (K = 3)
#define MM_SMALL_K_MAX_K 8
#define MM_SMALL_K_MAX_M 16

bool ggml_cuda_should_use_mm_small_k(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);

void ggml_cuda_mul_mat_small_k(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// fork: an F32 matrix with many rows of K <= 32 values by contiguous columns, for a node with GGML_HINT_SRC0_SHORT_ROWS: one thread
// per output value, the products of a row added in their order. Without it such a product goes to cuBLAS, the vector kernel and
// the tile kernel (which needs K to be a multiple of 32) take only a few columns: two kernels, three when batched, for a few
// thousand sums of 16 products. (Inkling's relative-bias table is one, 1025 rows of 16 by [16, n_head] inputs per token, 48
// times a decode step: 3.9 us each in cuBLAS on an RTX PRO 6000, against 1 to 2 us here.)
// Returns false, and does nothing, for other products and for more than 2^18 output values: cuBLAS is faster for a prompt batch.
// GGML_CUDA_MUL_MAT_SHORT_K=0: always cuBLAS
bool ggml_cuda_mul_mat_short_rows(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
