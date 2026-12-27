#pragma once

#include "common-context.cuh"

// GGML_OP_REL_BIAS_MASK: the per-head attention mask from a relative-position bias
void ggml_cuda_op_rel_bias_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
