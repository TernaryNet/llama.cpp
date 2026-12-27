#pragma once

#include "common-context.cuh"

// GGML_OP_RMS_NORM_CAT: the rms norms of two row sets side by side, bit for bit with the node chain it replaces
void ggml_cuda_op_rms_norm_cat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
