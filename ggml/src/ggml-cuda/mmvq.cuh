#include "common.cuh"

#define MMVQ_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVQ kernels.

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11);

// Returns the maximum batch size for which MMVQ should be used for MUL_MAT_ID,
// based on the quantization type and GPU architecture (compute capability).
int get_mmvq_mmid_max_batch(ggml_type type, int cc);

void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

// fork: the tiered expert stacks at one token. up_lo / up_hi: the MUL_MAT_ID nodes of the plain and the rich stack on
// the same input (ids -1: the slot is not in the stack), dst = up_lo + up_hi. With gate_lo / gate_hi (the MUL_MAT_ID
// nodes of the gate projection, same ids): dst = silu(gate_lo + gate_hi) * (up_lo + up_hi). One kernel.
bool ggml_cuda_mul_mat_vec_q_tier_supported(const ggml_tensor * up_lo, const ggml_tensor * up_hi,
    const ggml_tensor * gate_lo, const ggml_tensor * gate_hi, const ggml_tensor * dst);
// lookup_lo / lookup_hi: the GET_ROWS node (map by routed ids) that computes the ids of a stack, when the graph's lookup
// was not run: the kernel reads the map itself.
void ggml_cuda_mul_mat_vec_q_tier(ggml_backend_cuda_context & ctx, const ggml_tensor * up_lo, const ggml_tensor * up_hi,
    const ggml_tensor * gate_lo, const ggml_tensor * gate_hi, ggml_tensor * dst,
    const ggml_tensor * lookup_lo = nullptr, const ggml_tensor * lookup_hi = nullptr);

// fork: the mixer of a hyper-connection block at one token in one kernel: scale (SCALE of the down projection), silu
// (SiLU of the first rows of scale), up (MUL_MAT of the up weights and silu) and hc_pre (DSV4_HC_PRE, gated, of the
// normed streams and up). Writes scale and hc_pre, with hc_pre_q8_1 the q8_1 form of hc_pre as well, with write_gate
// the result of up too; the result of silu is not written. Nothing that is written may overlap what is read.
// signs, rot (both or neither): the input of up is the SiLU times signs, through the Hadamard MUL_MAT rot (the rotation
// of the up weights, one transform a token); neither of those two results is written.
bool ggml_cuda_mul_mat_vec_q_hc_mix_supported(ggml_backend_cuda_context & ctx, const ggml_tensor * scale, const ggml_tensor * silu,
    const ggml_tensor * up, const ggml_tensor * hc_pre, const ggml_tensor * signs = nullptr, const ggml_tensor * rot = nullptr);
void ggml_cuda_mul_mat_vec_q_hc_mix(ggml_backend_cuda_context & ctx, const ggml_tensor * scale, const ggml_tensor * silu,
    const ggml_tensor * up, ggml_tensor * hc_pre, void * hc_pre_q8_1, bool write_gate,
    const ggml_tensor * signs = nullptr, const ggml_tensor * rot = nullptr);

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);
