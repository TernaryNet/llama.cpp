#include "common-context.cuh"
#include "mm.cuh"

#define MMVQ_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVQ kernels.
#define MMVQ_MAX_GROUP_SIZE 8 // Max. MUL_MATs per MMVQ group, it sizes the kernel argument arrays that each block searches for its matrix.
#define MMVQ_MAX_GROUP_BATCH_SIZE 4 // Max. src1 columns of an MMVQ group (decode and spec-decode verify), wider batches run each MUL_MAT alone.

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11);

// Returns the maximum batch size for which MMVQ should be used for MUL_MAT_ID,
// based on the quantization type and GPU architecture (compute capability).
int get_mmvq_mmid_max_batch(ggml_type type, int cc);

// fork: the most tokens MMVQ takes for a MUL_MAT_ID, at most MMVQ_MMID_MAX_TOKENS: the type's batch limit, and for
// T3_2 on Blackwell more, run in groups of that limit (see ggml_cuda_mmvq_mmid_max_tokens in mmvq.cu)
#define MMVQ_MMID_MAX_TOKENS 64
int ggml_cuda_mmvq_mmid_max_tokens(ggml_type type, int cc, int64_t ne00);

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

// fork: the same group at one token in the generic layout of mul_mat_vec_q (rows of any length), for a T3_3 or Q2_0 plain
// stack beside a P5_0 or P5_2 rich one: the sums of the separate launches. GGML_CUDA_NO_TIER_GEN=1 turns it off.
bool ggml_cuda_mul_mat_vec_q_tier_gen_supported(const ggml_tensor * up_lo, const ggml_tensor * up_hi,
    const ggml_tensor * gate_lo, const ggml_tensor * gate_hi, const ggml_tensor * dst);
void ggml_cuda_mul_mat_vec_q_tier_gen(ggml_backend_cuda_context & ctx, const ggml_tensor * up_lo, const ggml_tensor * up_hi,
    const ggml_tensor * gate_lo, const ggml_tensor * gate_hi, ggml_tensor * dst,
    const ggml_tensor * lookup_lo = nullptr, const ggml_tensor * lookup_hi = nullptr);
// either tier kernel: the fork's where it applies, else the generic-layout one
bool ggml_cuda_mul_mat_vec_q_tier_any_supported(const ggml_tensor * up_lo, const ggml_tensor * up_hi,
    const ggml_tensor * gate_lo, const ggml_tensor * gate_hi, const ggml_tensor * dst);
void ggml_cuda_mul_mat_vec_q_tier_any(ggml_backend_cuda_context & ctx, const ggml_tensor * up_lo, const ggml_tensor * up_hi,
    const ggml_tensor * gate_lo, const ggml_tensor * gate_hi, ggml_tensor * dst,
    const ggml_tensor * lookup_lo = nullptr, const ggml_tensor * lookup_hi = nullptr);

// fork: the tier paths at 2-8 tokens (mul_mat_vec_q_tier_moe) and in MMQ (mul_mat_q_tier, one pair, 9 tokens and
// more; defined in mmq.cu), the shapes both take, and the call counters (printed at exit with GGML_CUDA_TIER_STATS set).
// GGML_CUDA_NO_TIER_GEN=1 turns the paths off.
bool ggml_cuda_tier_group_shapes_ok(const ggml_tensor * up_lo, const ggml_tensor * up_hi,
    const ggml_tensor * gate_lo, const ggml_tensor * gate_hi, const ggml_tensor * dst);
bool ggml_cuda_tier_maps_exclusive(const ggml_tensor * ids_lo, const ggml_tensor * ids_hi);
void ggml_cuda_tier_maps_forget(const void * base, size_t size); // a freed CUDA buffer's map entries
void ggml_cuda_tier_count(int64_t n_tokens);
void ggml_cuda_tier_count_mmq_split();
bool ggml_cuda_mul_mat_vec_q_tier_moe_supported(const ggml_tensor * up_lo, const ggml_tensor * up_hi,
    const ggml_tensor * gate_lo, const ggml_tensor * gate_hi, const ggml_tensor * dst);
void ggml_cuda_mul_mat_vec_q_tier_moe(ggml_backend_cuda_context & ctx, const ggml_tensor * up_lo, const ggml_tensor * up_hi,
    const ggml_tensor * gate_lo, const ggml_tensor * gate_hi, ggml_tensor * dst,
    const ggml_tensor * lookup_lo = nullptr, const ggml_tensor * lookup_hi = nullptr);
bool ggml_cuda_mul_mat_q_tier_supported(const ggml_tensor * mm_lo, const ggml_tensor * mm_hi, const ggml_tensor * dst);
void ggml_cuda_mul_mat_q_tier(ggml_backend_cuda_context & ctx, const ggml_tensor * mm_lo, const ggml_tensor * mm_hi,
    ggml_tensor * dst, const ggml_tensor * lookup_lo = nullptr, const ggml_tensor * lookup_hi = nullptr);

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

// n MUL_MATs on the same 2D F32 src1, each in the MMVQ path: src1 is quantized at most once and the MUL_MATs of each weight type run in one launch.
void ggml_cuda_mul_mat_vec_q_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n);

// whether ggml_cuda_mul_mat_vec_q_group has a kernel for this weight type
bool ggml_cuda_mul_mat_vec_q_group_supports_type(ggml_type type);

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);
