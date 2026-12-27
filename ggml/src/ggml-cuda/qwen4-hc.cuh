#include "common-context.cuh"

// fused op chains of the qwen4exp hyper-connection mixer (build_hc_mix / build_hc_combine)

// SCALE -> VIEW -> SILU on [ne0, T] columns: scale all of x, SiLU on the rows of each column that the view selects.
// silu_q8_1: if not null, the kernel also writes the q8_1 form of the SiLU output there (ggml_cuda_q8_1_cache layout),
// for which the view has to start at a multiple of 32 rows.
void ggml_cuda_op_scale_silu(ggml_backend_cuda_context & ctx, const ggml_tensor * scale, const ggml_tensor * view, ggml_tensor * silu,
        void * silu_q8_1 = nullptr);

// GET_ROWS (F32 rows picked by I32 ids) -> RESHAPE -> CPY to I32 in one kernel: the tier maps of the tiered expert
// stacks (build_lora_mm_id), cast[e] = (int32_t) src0[ids[e / ne00]][e % ne00].
void ggml_cuda_op_get_rows_cast_i32(ggml_backend_cuda_context & ctx, const ggml_tensor * get_rows, ggml_tensor * cast);
