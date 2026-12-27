#pragma once

#include "common-context.cuh"

// GGML_OP_CLIP_ROWS: Inkling's clip() of Q, K and R (with the tau multiply folded in) in one kernel, bit for bit with
// the CUDA node chain it replaces. See clip-rows.cu.
void ggml_cuda_op_clip_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_clip_rows_supported(const ggml_tensor * op);
