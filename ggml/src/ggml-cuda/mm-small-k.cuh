#pragma once

#include "common.cuh"

// matmul with a tiny inner dimension, e.g. the residual stream mixing of Mistral Large 5 (K = 3 and 1)
#define MM_SMALL_K_MAX_K 8
#define MM_SMALL_K_MAX_M 16

bool ggml_cuda_should_use_mm_small_k(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);

void ggml_cuda_mul_mat_small_k(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
