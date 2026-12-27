#pragma once

#include "common-context.cuh"

// GGML_OP_DEPTH_MIX (ggml_depth_mix): Inkling's attention over the depth as one kernel (the ggml_cuda_op_depth_mix of
// inkling2.cuh is the fusion of a node chain)
void ggml_cuda_op_depth_mix(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// types, contiguity and the state count only: every shape is handled (unaligned or odd shapes by the scalar kernel)
bool ggml_cuda_depth_mix_supported(const ggml_tensor * op);
