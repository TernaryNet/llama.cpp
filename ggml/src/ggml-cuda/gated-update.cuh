#pragma once

#include "common-context.cuh"

// GGML_OP_GATED_UPDATE: Inkling's gated update of a looped layer input, bit for bit with the node chain it replaces
void ggml_cuda_op_gated_update(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
