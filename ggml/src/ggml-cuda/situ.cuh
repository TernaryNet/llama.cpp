#pragma once

#include "common-context.cuh"

// GGML_OP_SITU: Inkling's activation of the routed experts and the signs of the down rotation, bit for bit with the node
// chain it replaces (the ggml_cuda_op_situ of inkling2.cuh is the fusion of such a chain)
void ggml_cuda_op_situ(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
