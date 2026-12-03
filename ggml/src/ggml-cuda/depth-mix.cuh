#include "common.cuh"

// GGML_OP_DEPTH_MIX (ggml_depth_mix): Inkling's attention over the depth as one kernel
void ggml_cuda_op_depth_mix(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// types, contiguity and the state count only: every shape is handled (unaligned or odd shapes by the scalar kernel)
bool ggml_cuda_depth_mix_supported(const ggml_tensor * op);
