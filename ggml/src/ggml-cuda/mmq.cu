#include "common-arch.cuh"
#include "common-context.cuh"
#include "mmq.cuh"
#include "quantize.cuh"
#include "mmid.cuh"
#include "mmq-few.cuh"
#include "mmvq.cuh"

#include <algorithm>
#include <climits>
#include <cstdint>

static void ggml_cuda_mul_mat_q_switch_type(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream, const ggml_prec prec_src1) {
    switch (args.type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_q_case<GGML_TYPE_Q1_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_T3_2:
            mul_mat_q_case<GGML_TYPE_T3_2, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_U27_1:
            mul_mat_q_case<GGML_TYPE_U27_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_U27_2:
            mul_mat_q_case<GGML_TYPE_U27_2, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_U81_1:
            mul_mat_q_case<GGML_TYPE_U81_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_U9_1:
            mul_mat_q_case<GGML_TYPE_U9_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_T3_1:
            mul_mat_q_case<GGML_TYPE_T3_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_T3_3:
            mul_mat_q_case<GGML_TYPE_T3_3, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_T3_4:
            mul_mat_q_case<GGML_TYPE_T3_4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_U9_2:
            mul_mat_q_case<GGML_TYPE_U9_2, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_C3_1:
            mul_mat_q_case<GGML_TYPE_C3_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_C5_1:
            mul_mat_q_case<GGML_TYPE_C5_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_C9_1:
            mul_mat_q_case<GGML_TYPE_C9_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_C27_1:
            mul_mat_q_case<GGML_TYPE_C27_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_q_case<GGML_TYPE_Q2_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_P5_0:
            mul_mat_q_case<GGML_TYPE_P5_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_P5_2:
            mul_mat_q_case<GGML_TYPE_P5_2, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_P5_4:
            mul_mat_q_case<GGML_TYPE_P5_4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_T3_7:
            mul_mat_q_case<GGML_TYPE_T3_7, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_P5_1:
            mul_mat_q_case<GGML_TYPE_P5_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_q_case<GGML_TYPE_Q4_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_q_case<GGML_TYPE_Q4_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_q_case<GGML_TYPE_Q5_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_q_case<GGML_TYPE_Q5_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_q_case<GGML_TYPE_Q8_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_TQ1_0:
            mul_mat_q_case<GGML_TYPE_TQ1_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_TQ2_0:
            mul_mat_q_case<GGML_TYPE_TQ2_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_Q2_K:
            mul_mat_q_case<GGML_TYPE_Q2_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_q_case<GGML_TYPE_Q3_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_q_case<GGML_TYPE_Q4_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_q_case<GGML_TYPE_Q5_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_q_case<GGML_TYPE_Q6_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_IQ1_S:
            mul_mat_q_case<GGML_TYPE_IQ1_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_q_case<GGML_TYPE_IQ2_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_q_case<GGML_TYPE_IQ2_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_q_case<GGML_TYPE_IQ2_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_q_case<GGML_TYPE_IQ3_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_q_case<GGML_TYPE_IQ3_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_q_case<GGML_TYPE_IQ4_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_q_case<GGML_TYPE_IQ4_NL, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_MXFP4:
            // src1 at Q4 uses the native FP4 instructions, which are Blackwell-only
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_NVFP4:
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// overrides the src1 precision requested by the graph, "auto" keeps the requested one
static ggml_prec ggml_cuda_mmq_get_prec_env() {
    const char * env_c = getenv("GGML_CUDA_MMQ_PREC");
    if (env_c == nullptr) {
        return GGML_PREC_UNDEFINED;
    }
    std::string env_cpp = env_c;
    for (char & c : env_cpp) {
        c = std::tolower(c);
    }
    if (env_cpp == "q4") {
        return GGML_PREC_Q4;
    }
    if (env_cpp == "q8") {
        return GGML_PREC_Q8;
    }
    if (env_cpp != "auto") {
        GGML_LOG_WARN("%s: Unknown value for GGML_CUDA_MMQ_PREC: '%s'. Available: 'q4', 'q8', 'auto'.\n", __func__, env_cpp.c_str());
    }
    return GGML_PREC_UNDEFINED;
}

// GGML_CUDA_MMQ_PREC if set, else the src1 precision requested by the graph
static ggml_prec ggml_cuda_mmq_get_prec(const ggml_prec prec_requested) {
    static const ggml_prec prec_env = ggml_cuda_mmq_get_prec_env();
    return prec_env != GGML_PREC_UNDEFINED ? prec_env : prec_requested;
}

bool ggml_cuda_mmq_prec_src1_supported(const ggml_prec prec_requested) {
    const ggml_prec prec = ggml_cuda_mmq_get_prec(prec_requested);
    return prec == GGML_PREC_UNDEFINED || prec == GGML_PREC_Q8 || prec == GGML_PREC_Q4;
}

// src1 is quantized to Q8_1 unless the FP4 types can use 4-bit activations, in which case they
// default to the native W4A4 instructions on Blackwell.
ggml_prec ggml_cuda_mmq_get_prec_src1(const ggml_type type, const ggml_prec prec_requested, const int cc) {
    GGML_ASSERT(ggml_cuda_mmq_prec_src1_supported(prec_requested));
    const ggml_prec prec = ggml_cuda_mmq_get_prec(prec_requested);

    // Q4 only for the FP4 types on Blackwell
    const bool can_use_q4 = (type == GGML_TYPE_NVFP4 || type == GGML_TYPE_MXFP4) && blackwell_mma_available(cc);
    if (prec == GGML_PREC_Q8 || !can_use_q4) {
        return GGML_PREC_Q8;
    }
    return GGML_PREC_Q4;
}

// Tile width in ne11 (dense) / ne12 (MoE) direction with the fewest tiles that fits into shared memory, 0 if there is none.
static int ggml_cuda_mmq_get_J_best(
        const ggml_type type, const int64_t ncols, const bool fallback, const int cc, const size_t smpbo, const ggml_prec prec_src1,
        int * nthreads_best = nullptr) {
    int J_best        = 0;
    int ntiles_J_best = INT_MAX;

    for (int J = 8; J <= 128 && ntiles_J_best > 1; J += 8) {
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1);
        if (config.type == GGML_TYPE_COUNT) {
            continue;
        }

        if (mmq_get_nbytes_shared(config, cc) > smpbo) {
            continue;
        }

        const int ntiles_x = (ncols + config.J - 1) / config.J;

        if (ntiles_x < ntiles_J_best) {
            J_best = J;
            if (nthreads_best) {
                *nthreads_best = config.nthreads;
            }
            ntiles_J_best = ntiles_x;
        }
    }
    return J_best;
}

void ggml_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    // Fused gate/up/GLU: src0 is the up weight, dst the GLU output.
    // Fused scale (no gate): dst is the MUL_MAT whose attached weight scale is applied.
    const ggml_tensor * gate = fusion ? fusion->gate : nullptr;
    ggml_cuda_mm_fusion_args_device fusion_device = {};
    if (fusion) {
        GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias);
        // Weight scales (only applied for NVFP4 and the coded types): NVFP4's one value per tensor, or one per expert with ids, the coded
        // types' one per row, without ids.
        for (const ggml_tensor * scale : { fusion->x_scale, fusion->gate_scale }) {
            GGML_ASSERT(!scale || ((src0->type == GGML_TYPE_NVFP4 || (ggml_cuda_is_coded(src0->type) && !ids)) &&
                scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale) && ggml_cuda_scale_fits_fusion(scale, src0, ids != nullptr)));
        }
        if (gate) {
            GGML_ASSERT(!fusion->x_scale == !fusion->gate_scale);
            GGML_ASSERT(gate->type == src0->type && ggml_are_same_shape(gate, src0) && ggml_are_same_stride(gate, src0));
            fusion_device.gate       = gate->data;
            fusion_device.gate_scale = fusion->gate_scale ? fusion->gate_scale->data : nullptr;
            fusion_device.glu_op     = fusion->glu_op;
            fusion_device.glu_limit  = fusion->glu_limit;
        } else {
            GGML_ASSERT(!fusion->gate_scale && fusion->x_scale);
        }
        fusion_device.x_scale = fusion->x_scale ? fusion->x_scale->data : nullptr;
    }

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const int    id    = ggml_cuda_get_device();
    const int    cc    = ggml_cuda_info().devices[id].cc;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    const char  * src0_d = (const char  *) src0->data;
    void        *  dst_d =                  dst->data;

    // If src0 (or the fused gate weight) is a temporary compute buffer, clear any potential padding.
    for (const ggml_tensor * t : { src0, gate }) {
        if (t && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            const size_t size_data  = ggml_nbytes(t);
            const size_t size_alloc = ggml_backend_buffer_get_alloc_size(t->buffer, t);
            if (size_alloc > size_data) {
                GGML_ASSERT(ggml_is_contiguously_allocated(t));
                GGML_ASSERT(!t->view_src);
                CUDA_CHECK(cudaMemsetAsync((char *) t->data + size_data, 0, size_alloc - size_data, stream));
            }
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    // fork: MMQ addresses src0 in units of min(block, MMQ_ITER_K) weights: a 512-weight block (T3_2) is two units
    // (and a 640-weight block (P5_4 / T3_7) is five 128-weight units, as P5_2's / T3_3's blocks)
    const int64_t mmq_units_src0 = ggml_cuda_src0_units(src0->type) > 1 ? ggml_cuda_src0_units(src0->type) :
        (ggml_blck_size(src0->type) > MMQ_ITER_K ? ggml_blck_size(src0->type) / MMQ_ITER_K : 1);
    const int64_t s01 = src0->nb[1] * mmq_units_src0 / ts_src0;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] * mmq_units_src0 / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] * mmq_units_src0 / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const bool fallback = ggml_cuda_mmq_needs_fallback(ne01);

    // With fusion dst can be the GLU output, not a MUL_MAT; the src1 precision requested by the fused MUL_MATs is in the fusion args.
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(src0->type, fusion ? fusion->prec_src1 : ggml_prec_get_src(dst, 1), cc);

    const bool use_native_fp4 = prec_src1 == GGML_PREC_Q4;
    const size_t y_block_size       = use_native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = use_native_fp4 ? QK_FP4_MMQ            : QK8_1_MMQ;

    int J_best        = 0;
    int nthreads_best = 0;
    {
        int64_t ncols_opt = ne11;
        if (ids) {
            const int64_t n_expert_used = ids->ne[0];
            ncols_opt = ne12;

            // Each expert only sees ne12*n_expert_used/ne02 tokens on average.
            ncols_opt = (ne12*n_expert_used + ne02 - 1) / ne02;
            if (cc == GGML_CUDA_CC_BLACKWELL && !fallback && ncols_opt <= 16 &&
                    (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K)) {
                ncols_opt = ncols_opt <= 8 ? 16 : 32;
            }
        }

        J_best = ggml_cuda_mmq_get_J_best(src0->type, ncols_opt, fallback, cc, smpbo, prec_src1, &nthreads_best);
    }
    GGML_ASSERT(J_best > 0);

    // A tile of size J can read in at most J - 1 extra columns.
    // For simplicity, round up the padding of a full tile to a multiple of the number of bytes that nthreads can load in parallel.
    const size_t src1_load_chunk_size = nthreads_best * sizeof(int);
    const size_t src1_q8_1_padding = ((J_best * sizeof(block_q8_1_mmq) + src1_load_chunk_size - 1) / src1_load_chunk_size)
        * src1_load_chunk_size;

    if (!ids) {
        const int ntj = (ne1 + J_best - 1) / J_best;

        const size_t nbytes_src1_q8_1 = ne13*ne12 * ne11*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
        ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);
        ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
        if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
            src1_scale.alloc(ne13*ne12*ne11 + J_best-1); // Needs to be padded for unconditional memory access.
        }

        {
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;
            if (use_native_fp4) {
                static constexpr size_t align_float8 = 32;
                const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
                static_assert(sizeof(block_fp4_mmq) == 4 * sizeof(block_q8_1));
                quantize_mmq_fp4_cuda(src1->data, src1->type, nullptr, src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13, ne10_padded,
                                        ne11, ne12, ne13, stream);

            } else {
                quantize_mmq_q8_1_cuda(src1->data, src1->type, nullptr, src1_q8_1.get(), src0->type, ne10, s11, s12, s13, ne10_padded,
                                       ne11, ne12, ne13, stream);
            }
            CUDA_CHECK(cudaGetLastError());
        }

        // Stride depends on quantization format
        const int64_t s12 = use_native_fp4 ?
                                ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const int64_t s13 = ne12*s12;

        const mmq_args args = {
            src0_d, src0->type, (const int *) src1_q8_1.ptr, nullptr, nullptr, dst_d, dst->type,
            src0->type == GGML_TYPE_NVFP4 && use_native_fp4 ? src1_scale.ptr : nullptr,
            ne00, ne01, ne1, s01, ne11, s1,
            ne02, ne12, s02, s12, s2,
            ne03, ne13, s03, s13, s3,
            ntj, J_best, fusion_device};
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
        return;
    }

    GGML_ASSERT(ne13 == 1);
    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    GGML_ASSERT(ne1 == n_expert_used);

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows + J_best-1); // Needs to be padded for unconditional memory access.

    const int ntj = ggml_cuda_mm_ids_n_tiles(ne02, ne_get_rows, J_best);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);

    // gate/up activations are broadcast across experts (ne11 == 1): quantize each token once and
    // scatter to its slots. ids_src1 then holds the inverse map (token slot -> compact row).
    const bool dedup_bcast = ne11 == 1 && n_expert_used > 1;

    {
        GGML_ASSERT(ids->nb[0] == ggml_element_size(ids));
        const int si1  = ids->nb[1] / ggml_element_size(ids);
        const int sis1 = nb12 / nb11;

        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(),
            ne02, ne12, n_expert_used, ne11, J_best, si1, sis1, /*write_inverse =*/ dedup_bcast, dst_d, ne0, s1, s2, dst->type, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    const size_t nbytes_src1_q8_1 = ne12*n_expert_used*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);
    ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
    if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
        src1_scale.alloc(ne12*n_expert_used + J_best-1); // Needs to be padded for unconditional memory access.
    }

    const int64_t ne11_flat = ne12*n_expert_used;
    const int64_t ne12_flat = 1;
    const int64_t ne13_flat = 1;

    {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;

        if (use_native_fp4) {
            static constexpr size_t align_float8 = 32;
            const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
            if (dedup_bcast) {
                quantize_scatter_mmq_fp4_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10,
                                        /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
            } else {
                quantize_mmq_fp4_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13,
                                        ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
            }
        } else if (dedup_bcast) {
            quantize_scatter_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src0->type, ne10,
                                    /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
        } else {
            quantize_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src0->type, ne10, s11, s12, s13,
                                   ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    static_assert(QK_FP4_MMQ == 8 * QK_MXFP4, "QK_FP4_MMQ needs to be 8 * QK_MXFP4");
    const int64_t s12 = use_native_fp4 ? ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                         ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s13 = ne12*s12;

    // Note that ne02 is used instead of ne12 because the number of y channels determines the z dimension of the CUDA grid.
    const mmq_args args = {
        src0_d, src0->type, (const int *) src1_q8_1.get(), ids_dst.get(), tile_spec.get(), dst_d, dst->type,
        src1_scale.ptr,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, s1,
        ne02,    1, s02, s12, s2,
        ne03, ne13, s03, s13, s3,
        ntj, J_best, fusion_device};

    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
}

bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    return false;
#endif // GGML_CUDA_FORCE_CUBLAS

    bool mmq_supported;

    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_T3_2:
        case GGML_TYPE_U27_1:
        case GGML_TYPE_U27_2:
        case GGML_TYPE_U81_1:
        case GGML_TYPE_U9_1:
        case GGML_TYPE_T3_1:
        case GGML_TYPE_T3_3:
        case GGML_TYPE_T3_4:
        case GGML_TYPE_U9_2:
        case GGML_TYPE_C3_1:
        case GGML_TYPE_C5_1:
        case GGML_TYPE_C9_1:
        case GGML_TYPE_C27_1:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_P5_0:
        case GGML_TYPE_P5_2:
        case GGML_TYPE_P5_4:
        case GGML_TYPE_T3_7:
        case GGML_TYPE_P5_1:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
// -------------------------------------------------
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
// -------------------------------------------------
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
// -------------------------------------------------
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            mmq_supported = true;
            break;
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
            // MMQ configs exist for NVIDIA only.
            mmq_supported = !GGML_CUDA_CC_IS_AMD(cc);
            break;
        default:
            mmq_supported = false;
            break;
    }

    if (!mmq_supported) {
        return false;
    }

    // MMQ tiles require at least 48 KiB per-block shared memory; fall back to BLAS otherwise.
    {
        const int    id    = ggml_cuda_get_device();
        const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
        if (smpbo < 48 * 1024) {
            return false;
        }
    }

    // fork: the coded types stay in MMQ at every batch size: a chunk costs more to decode than a BLAS product gains
    if (ggml_cuda_is_coded(type)) {
        return true;
    }

    // sm_80: MMQ saturates earlier than cuBLAS.
    if (cc == GGML_CUDA_CC_AMPERE && n_experts == 0) {
        switch (type) {
            case GGML_TYPE_IQ2_XS:
            case GGML_TYPE_IQ2_S:
            case GGML_TYPE_TQ1_0:
                return ne11 < 192;
            case GGML_TYPE_Q1_0:
                return ne11 < 512;
            case GGML_TYPE_Q2_0:
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
            case GGML_TYPE_Q5_0:
            case GGML_TYPE_Q5_1:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_IQ1_S:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_IQ4_NL:
            case GGML_TYPE_TQ2_0:
                return ne11 < 384;
            // fork: the packed N-level types stay in MMQ at every batch size, the crossover was not measured for them
            case GGML_TYPE_T3_2:
            case GGML_TYPE_U27_1:
            case GGML_TYPE_U27_2:
            case GGML_TYPE_U81_1:
            case GGML_TYPE_U9_1:
            case GGML_TYPE_T3_1:
            case GGML_TYPE_T3_3:
            case GGML_TYPE_T3_4:
            case GGML_TYPE_U9_2:
            case GGML_TYPE_T3_7:
            case GGML_TYPE_P5_0:
            case GGML_TYPE_P5_2:
            case GGML_TYPE_P5_4:
            case GGML_TYPE_P5_1:
                return true;
            default:
                return ne11 < 256;
        }
    }

    if (turing_mma_available(cc)) {
        return true;
    }

    if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A) {
        // for MoE, mmq is faster even without native dp4a
        // TODO: check if cards older than pascal might benefit from this as well
        return cc >= GGML_CUDA_CC_PASCAL && n_experts > 0;
    }

#ifdef GGML_CUDA_FORCE_MMQ
    return true;
#endif //GGML_CUDA_FORCE_MMQ

    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return !fp16_mma_hardware_available(cc) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE || n_experts > 0;
    }

    if (amd_mfma_available(cc)) {
        // As of ROCM 7.0 rocblas/tensile performs very poorly on CDNA3 and hipblaslt (via ROCBLAS_USE_HIPBLASLT)
        // performs better but is currently suffering from a crash on this architecture.
        // TODO: Revisit when hipblaslt is fixed on CDNA3
        if (GGML_CUDA_CC_IS_CDNA3(cc)) {
            return true;
        }
        if (n_experts > 64 || ne11 <= 128) {
            return true;
        }
        if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1) {
            return true;
        }
        if (ne11 <= 256 && (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S)) {
            return true;
        }
        return false;
    }

    if (amd_wmma_available(cc)) {
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            // High expert counts are almost always better on MMQ due to
            //     the synchronization overhead in the cuBLAS/hipBLAS path:
            // https://github.com/ggml-org/llama.cpp/pull/18202
            if (n_experts >= 64) {
                return true;
            }

            // For some quantization types MMQ can have lower peak TOPS than hipBLAS
            //     so it's only faster for sufficiently small batch sizes:
            switch (type) {
                case GGML_TYPE_Q6_K:
                    return ne11 <= (GGML_CUDA_CC_IS_RDNA3_0(cc) ? 128 : 256);
                case GGML_TYPE_IQ2_XS:
                case GGML_TYPE_IQ2_S:
                    return GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || ne11 <= 128;
                default:
                    return true;
            }
        }

        // For RDNA4 MMQ is consistently faster than dequantization + hipBLAS:
        // https://github.com/ggml-org/llama.cpp/pull/18537#issuecomment-3706422301
        return true;
    }

    // gfx900 (Vega 10), gfx909, and gfx90c lack native dp4a, losing to dequant + hipBLAS
    // for dense matrices; keep MMQ only for MoE, where the
    // hipBLAS path is much slower.
    if (cc == GGML_CUDA_CC_VEGA || GGML_CUDA_CC_IS_GCN_APU(cc)) {
        return n_experts > 0;
    }

    // MUSA: the MMQ kernels compute wrong values on PH1 (MTT S5000).
    if (cc == GGML_CUDA_CC_PH1) {
        return false;
    }

    return (!GGML_CUDA_CC_IS_CDNA(cc)) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
}

bool ggml_cuda_mmq_fusion_is_efficient(
        const ggml_type type, const ggml_prec prec_requested, const int64_t nrows_x, const int64_t ncols, const int64_t nchannels, const int device) {
    const int    cc    = ggml_cuda_info().devices[device].cc;
    const int    nsm   = ggml_cuda_info().devices[device].nsm;
    const size_t smpbo = ggml_cuda_info().devices[device].smpbo;

    // Same tile width as ggml_cuda_mul_mat_q; the fused kernel has no fallback and writes I/2 output rows per tile.
    const bool      fallback  = false;
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(type, prec_requested, cc);
    const int       J_best    = ggml_cuda_mmq_get_J_best(type, ncols, fallback, cc, smpbo, prec_src1);
    if (J_best == 0) {
        return false;
    }
    const int64_t nrows_tile = ggml_cuda_mmq_get_config(type, J_best, fallback, cc, prec_src1).I / 2;
    const int64_t ntiles     = (ncols + J_best - 1)/J_best * ((nrows_x + nrows_tile - 1)/nrows_tile) * nchannels;
    // Same condition as launch_mul_mat_q uses to run the stream-k kernel with one block per tile.
    const int64_t tiles_nwaves             = (ntiles + nsm - 1) / nsm;
    const int64_t tiles_efficiency_percent = 100 * ntiles / (nsm*tiles_nwaves);
    return tiles_efficiency_percent >= 90;
}


// ---- fork: tiered expert stacks in one MMQ launch (mul_mat_q_tier), 9 tokens and more
//
// The separate launches: MUL_MAT_ID (plain stack) + MUL_MAT_ID (rich stack) + ADD, each an MMQ launch of its type over
// its own stack (its -1 slots skipped, their rows zero). Here one launch over both stacks: the slots are grouped by a
// virtual expert id (the row of the plain stack, or n_lo + the row of the rich stack) with one mm_ids_helper and one
// quantisation of the input, and a tile of a plain-stack expert is loaded by the plain type's loader, a tile of a
// rich-stack expert by the rich type's. The two types fill the same tile (the Q8_0 SRAM layout: int8 values and a float
// scale per 32) and share the config, vec_dot and write-back (the rich type's are used for both), so a tile's sums are
// those of its type's own launch wherever that launch runs the tile whole in one block. Every tile runs whole here
// (tiling); the separate launches are stream-k, which runs each tile whole with one tile per column or when the tiles fill
// >= 90 % of the waves (one block a tile), so the support check asks that of both stacks' launches. A slot in neither stack has a zero row, as
// after the ADD; the maps must give no expert a row in both stacks (ggml_cuda_tier_maps_exclusive, else the path
// declines).

// a slot's virtual expert id: the plain-stack row, n_lo + the rich-stack row, or -1
static __global__ void mmq_tier_virtual_ids(
        const int32_t * __restrict__ ids_lo, const int32_t * __restrict__ ids_hi,
        const float * __restrict__ map_lo, const float * __restrict__ map_hi, int32_t * __restrict__ vids,
        const int n_used, const int n_slots, const int si_lo, const int si_hi, const int stride_map_lo, const int stride_map_hi,
        const int n_lo) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n_slots) {
        return;
    }
    const int it  = i / n_used;
    const int iex = i % n_used;
    // with a map, the ids are the routed expert ids (the value the graph's GET_ROWS -> cast to I32 makes)
    const int32_t id_lo  = ids_lo[it*si_lo + iex];
    const int32_t id_hi  = ids_hi[it*si_hi + iex];
    const int32_t row_lo = map_lo ? (int32_t) map_lo[id_lo*stride_map_lo] : id_lo;
    const int32_t row_hi = map_hi ? (int32_t) map_hi[id_hi*stride_map_hi] : id_hi;
    vids[i] = row_lo >= 0 ? row_lo : row_hi >= 0 ? n_lo + row_hi : -1;
}

// the two types' MMQ configs at J (this compilation's arch) are the same
template <ggml_type type_lo, ggml_type type_hi, int J>
static constexpr __device__ bool mmq_tier_configs_match() {
    constexpr ggml_cuda_mmq_config lo = ggml_cuda_mmq_get_config(type_lo, J, false, GGML_PREC_Q8);
    constexpr ggml_cuda_mmq_config hi = ggml_cuda_mmq_get_config(type_hi, J, false, GGML_PREC_Q8);
    return lo.type != GGML_TYPE_COUNT && hi.type != GGML_TYPE_COUNT && lo.nthreads == hi.nthreads &&
        lo.occupancy == hi.occupancy && lo.I == hi.I && lo.J == hi.J && lo.sram_layout == hi.sram_layout &&
        lo.K_vram == hi.K_vram;
}

// mul_mat_q_process_tile (no fixup, no fusion, Q8 src1) with the loader of type_load and K counted in its blocks; the
// rest (warps, tile, vec_dot, write-back) of type_cfg
template <ggml_type type_load, ggml_type type_cfg, int J>
static __device__ __forceinline__ void mul_mat_q_tier_process_tile(
        const char * __restrict__ x, const int offset_x, const int * __restrict__ y, const int * __restrict__ ids_dst,
        float * __restrict__ dst, const int stride_row_x, const int ncols_y, const int stride_col_dst,
        const int tile_x_i_max, const int tile_y_j_sup, const int blocks_per_ne00) {
    constexpr bool      fallback  = false;
    constexpr ggml_prec prec_src1 = GGML_PREC_Q8;

    constexpr int              warp_size  = ggml_cuda_get_physical_warp_size();
    constexpr int              nwarps     = ggml_cuda_mmq_get_nthreads(type_cfg, J, fallback, prec_src1) / warp_size;
    constexpr int              qk         = (ggml_cuda_type_traits<type_load>::qk > MMQ_ITER_K ? MMQ_ITER_K : ggml_cuda_type_traits<type_load>::qk);
    constexpr int              I          = ggml_cuda_mmq_get_I(type_cfg, J, fallback, prec_src1);
    constexpr ggml_cuda_mmq_load_tiles_t load_tiles = ggml_cuda_mmq_get_load_tiles<type_load, J, fallback, prec_src1, false>();
    constexpr ggml_cuda_mmq_vec_dot_t    vec_dot    = ggml_cuda_mmq_get_vec_dot<type_cfg, J, fallback, prec_src1>();

    extern __shared__ int data_mul_mat_q[];
    int * tile_y = data_mul_mat_q + J;
    int * tile_x = tile_y + GGML_PAD(J*MMQ_TILE_Y_K, nwarps*warp_size);

    // the Q8_1 src1 blocks (these types are not FP4)
    constexpr int ne_block = QK8_1_MMQ;

    constexpr int ITER_K          = ggml_cuda_mmq_get_K_vram(type_cfg, J, fallback, prec_src1);
    constexpr int blocks_per_iter = ITER_K / qk;

    float sum[J*I / (nwarps*warp_size)] = {0.0f};

    constexpr int sz = sizeof(block_q8_1_mmq) / sizeof(int);

    for (int kb0 = 0; kb0 < blocks_per_ne00; kb0 += blocks_per_iter) {
        load_tiles(x, nullptr, tile_x, offset_x + kb0, tile_x_i_max, stride_row_x);
        {
            const int * by0 = y + ncols_y * (kb0 * qk / ne_block) * sz;
#pragma unroll
            for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += nwarps * warp_size) {
                int l = l0 + threadIdx.y*warp_size + threadIdx.x;

                tile_y[l] = by0[l];
            }
        }

        __syncthreads();

        vec_dot(tile_x, tile_y, sum, 0);

        __syncthreads();

        {
            const int * by0 = y + ncols_y * ((kb0 * qk / ne_block) * sz + sz);
#pragma unroll
            for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += nwarps * warp_size) {
                int l = l0 + threadIdx.y*warp_size + threadIdx.x;

                tile_y[l] = by0[l];
            }
        }

        __syncthreads();

        vec_dot(tile_x, tile_y, sum, MMQ_TILE_NE_K);

        __syncthreads();
    }

    // the separate launch's write-back arguments: no y scale, the zero fusion args, no weight scales
    ggml_cuda_mmq_write_back<type_cfg, J, fallback, prec_src1, false, GGML_TYPE_F32>(
        sum, ids_dst, dst, nullptr, stride_col_dst, tile_x_i_max, tile_y_j_sup, (ggml_glu_op) 0, 0.0f, nullptr, nullptr);
}

template <ggml_type type_lo, ggml_type type_hi, int J>
__launch_bounds__(ggml_cuda_mmq_get_nthreads(type_hi, J, false, GGML_PREC_Q8), ggml_cuda_mmq_get_occupancy(type_hi, J, false, GGML_PREC_Q8))
static __global__ void mul_mat_q_tier(
        const char * __restrict__ x_lo, const char * __restrict__ x_hi, const int * __restrict__ y,
        const int32_t * __restrict__ ids_dst, const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec, float * __restrict__ dst,
        const int n_lo, const int nrows_x, const int ncols_y, const int stride_col_dst,
        const int stride_row_lo, const int stride_channel_lo, const int blocks_per_ne00_lo,
        const int stride_row_hi, const int stride_channel_hi, const int blocks_per_ne00_hi) {
    if (!mmq_tier_configs_match<type_lo, type_hi, J>()) {
        NO_DEVICE_CODE;
        return;
    }

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type_hi, J, false, GGML_PREC_Q8) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(type_hi, J, false, GGML_PREC_Q8);

    // the tiling path of mul_mat_q with ids: the tile's expert and columns, the columns' rows of dst
    extern __shared__ int ids_dst_shared[];

    const int jt = blockIdx.x;
    const int it = blockIdx.y;

    const ggml_cuda_mm_id_tile_spec tsj = tile_spec[jt];
    if (tsj.col_low == tsj.col_high) {
        return;
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += nwarps*warp_size) {
        const int j = j0 + threadIdx.y*warp_size + threadIdx.x;

        if (j0 + nwarps*warp_size > J && j >= J) {
            break;
        }

        ids_dst_shared[j] = ids_dst[tsj.col_low + j];
    }
    __syncthreads();

    const int * y_tile       = y + tsj.col_low * (sizeof(block_q8_1_mmq)/sizeof(int));
    float     * dst_tile     = dst + it*I;
    const int   tile_x_i_max = nrows_x - it*I - 1;
    const int   tile_y_j_sup = tsj.col_high - tsj.col_low;

    if (tsj.expert < n_lo) {
        mul_mat_q_tier_process_tile<type_lo, type_hi, J>(x_lo, tsj.expert*stride_channel_lo + it*I*stride_row_lo, y_tile,
            ids_dst_shared, dst_tile, stride_row_lo, ncols_y, stride_col_dst, tile_x_i_max, tile_y_j_sup, blocks_per_ne00_lo);
    } else {
        mul_mat_q_tier_process_tile<type_hi, type_hi, J>(x_hi, (tsj.expert - n_lo)*stride_channel_hi + it*I*stride_row_hi, y_tile,
            ids_dst_shared, dst_tile, stride_row_hi, ncols_y, stride_col_dst, tile_x_i_max, tile_y_j_sup, blocks_per_ne00_hi);
    }
}

struct mmq_tier_args {
    const char * x_lo;
    const char * x_hi;
    const int * y;
    const int32_t * ids_dst;
    const ggml_cuda_mm_id_tile_spec * tile_spec;
    float * dst;
    int n_lo;
    int nrows_x;
    int ncols_y;
    int stride_col_dst;
    int stride_row_lo;
    int stride_channel_lo;
    int blocks_per_ne00_lo;
    int stride_row_hi;
    int stride_channel_hi;
    int blocks_per_ne00_hi;
    int ntj;
};

template <ggml_type type_lo, ggml_type type_hi, int J>
static void mul_mat_q_tier_launch(const mmq_tier_args & a, const int cc, cudaStream_t stream) {
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type_hi, J, false, cc, GGML_PREC_Q8);
    const int nbytes_shared = mmq_get_nbytes_shared(config, cc);
    CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q_tier<type_lo, type_hi, J>), nbytes_shared);

    const int  nti = (a.nrows_x + config.I - 1) / config.I;
    const dim3 block_nums(a.ntj, nti, 1);
    const dim3 block_dims(warp_size, config.nthreads / warp_size, 1);
    mul_mat_q_tier<type_lo, type_hi, J><<<block_nums, block_dims, nbytes_shared, stream>>>(
        a.x_lo, a.x_hi, a.y, a.ids_dst, a.tile_spec, a.dst, a.n_lo, a.nrows_x, a.ncols_y, a.stride_col_dst,
        a.stride_row_lo, a.stride_channel_lo, a.blocks_per_ne00_lo, a.stride_row_hi, a.stride_channel_hi, a.blocks_per_ne00_hi);
    CUDA_CHECK(cudaGetLastError());
}

template <ggml_type type_lo, ggml_type type_hi>
static void mul_mat_q_tier_switch_J(const int J, const mmq_tier_args & a, const int cc, cudaStream_t stream) {
    switch (J) {
        case   8: mul_mat_q_tier_launch<type_lo, type_hi,   8>(a, cc, stream); break;
        case  16: mul_mat_q_tier_launch<type_lo, type_hi,  16>(a, cc, stream); break;
        case  24: mul_mat_q_tier_launch<type_lo, type_hi,  24>(a, cc, stream); break;
        case  32: mul_mat_q_tier_launch<type_lo, type_hi,  32>(a, cc, stream); break;
        case  40: mul_mat_q_tier_launch<type_lo, type_hi,  40>(a, cc, stream); break;
        case  48: mul_mat_q_tier_launch<type_lo, type_hi,  48>(a, cc, stream); break;
        case  64: mul_mat_q_tier_launch<type_lo, type_hi,  64>(a, cc, stream); break;
        case  80: mul_mat_q_tier_launch<type_lo, type_hi,  80>(a, cc, stream); break;
        case  96: mul_mat_q_tier_launch<type_lo, type_hi,  96>(a, cc, stream); break;
        case 112: mul_mat_q_tier_launch<type_lo, type_hi, 112>(a, cc, stream); break;
        case 128: mul_mat_q_tier_launch<type_lo, type_hi, 128>(a, cc, stream); break;
        default: GGML_ABORT("mul_mat_q_tier: no instance for J = %d", J);
    }
}

static bool mmq_tier_J_instanced(const int J) {
    return J == 8 || J == 16 || J == 24 || J == 32 || J == 40 || J == 48 || J == 64 || J == 80 || J == 96 || J == 112 || J == 128;
}

// what ggml_cuda_mul_mat_id runs for one stack's product: MMQ (not few-row MMQ, past MMVQ's batch limit, MMQ for the
// type), no fallback tiles, Q8 src1, and every tile whole in one block (no stream-k: tiling; stream-k on NVIDIA: one
// block a tile with one tile per column or at >= 90 % wave efficiency, see launch_mul_mat_q). split: only the last condition failed.
static bool mmq_tier_product_whole_tiles(const ggml_tensor * mm, const int cc, const int nsm, const size_t smpbo, bool & split) {
    split = false;
    const ggml_tensor * w      = mm->src[0];
    const ggml_tensor * x      = mm->src[1];
    const ggml_tensor * ids    = mm->src[2];
    const int64_t       n_tok  = x->ne[2];
    const int64_t       n_used = ids->ne[0];
    if (ggml_cuda_should_use_mmq_few(w, x, ids, mm, cc) ||
            (n_tok <= MMVQ_MAX_BATCH_SIZE && n_tok <= get_mmvq_mmid_max_batch(w->type, cc)) ||
            !ggml_cuda_should_use_mmq(w->type, cc, n_tok, w->ne[2]) || ggml_cuda_mmq_needs_fallback(w->ne[1]) ||
            ggml_cuda_mmq_get_prec_src1(w->type, ggml_prec_get_src(mm, 1), cc) != GGML_PREC_Q8) {
        return false;
    }
    const int J = ggml_cuda_mmq_get_J_best(w->type, (n_tok*n_used + w->ne[2] - 1) / w->ne[2], false, cc, smpbo, GGML_PREC_Q8);
    if (J == 0) {
        return false;
    }
    const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(w->type, J, false, cc, GGML_PREC_Q8);
    if (!config.stream_k) {
        return true;
    }
    const int64_t ntiles = ggml_cuda_mm_ids_n_tiles(w->ne[2], n_tok*n_used, J) * ((w->ne[1] + config.I - 1) / config.I);
    const int64_t nwaves = (ntiles + nsm - 1) / nsm;
    split = !ggml_cuda_mm_ids_tiles_by_col(w->ne[2], n_tok*n_used, J) && 100*ntiles / (nsm*nwaves) < 90;
    return !split;
}

bool ggml_cuda_mul_mat_q_tier_supported(const ggml_tensor * mm_lo, const ggml_tensor * mm_hi, const ggml_tensor * dst) {
    static const bool enabled = getenv("GGML_CUDA_NO_TIER_GEN") == nullptr;
    if (!enabled || dst->ne[2] <= MMVQ_MAX_BATCH_SIZE || !ggml_cuda_tier_group_shapes_ok(mm_lo, mm_hi, nullptr, nullptr, dst)) {
        return false;
    }
    const ggml_tensor * w_lo = mm_lo->src[0];
    const ggml_tensor * w_hi = mm_hi->src[0];
    // MMQ: T3_3 plain stacks beside P5_0 / P5_2, or T3_7 beside P5_4 (the instances compiled)
    if (!((w_lo->type == GGML_TYPE_T3_3 && (w_hi->type == GGML_TYPE_P5_0 || w_hi->type == GGML_TYPE_P5_2)) ||
          (w_lo->type == GGML_TYPE_T3_7 && w_hi->type == GGML_TYPE_P5_4))) {
        return false;
    }
    const int    device = ggml_cuda_get_device();
    const int    cc     = ggml_cuda_info().devices[device].cc;
    const int    nsm    = ggml_cuda_info().devices[device].nsm;
    const size_t smpbo  = ggml_cuda_info().devices[device].smpbo;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return false;
    }

    bool split_lo = false;
    bool split_hi = false;
    const bool whole_lo = mmq_tier_product_whole_tiles(mm_lo, cc, nsm, smpbo, split_lo);
    const bool whole_hi = mmq_tier_product_whole_tiles(mm_hi, cc, nsm, smpbo, split_hi);
    if (!whole_lo || !whole_hi) {
        if ((split_lo || whole_lo) && (split_hi || whole_hi)) {
            ggml_cuda_tier_count_mmq_split();
        }
        return false;
    }

    // the launch over both stacks: the two types' configs the same at its J, the same src1 layout, the grid and offsets
    const int64_t n_slots = dst->ne[1]*dst->ne[2];
    const int64_t n_exp   = w_lo->ne[2] + w_hi->ne[2];
    const int J = ggml_cuda_mmq_get_J_best(w_hi->type, (n_slots + n_exp - 1) / n_exp, false, cc, smpbo, GGML_PREC_Q8);
    if (J == 0 || !mmq_tier_J_instanced(J)) {
        return false;
    }
    const ggml_cuda_mmq_config c_lo = ggml_cuda_mmq_get_config(w_lo->type, J, false, cc, GGML_PREC_Q8);
    const ggml_cuda_mmq_config c_hi = ggml_cuda_mmq_get_config(w_hi->type, J, false, cc, GGML_PREC_Q8);
    if (c_lo.type == GGML_TYPE_COUNT || c_hi.type == GGML_TYPE_COUNT || c_lo.nthreads != c_hi.nthreads ||
            c_lo.occupancy != c_hi.occupancy || c_lo.I != c_hi.I || c_lo.J != c_hi.J || c_lo.sram_layout != c_hi.sram_layout ||
            c_lo.K_vram != c_hi.K_vram || mmq_get_q8_1_ds_layout(w_lo->type) != mmq_get_q8_1_ds_layout(w_hi->type) ||
            mmq_get_nbytes_shared(c_hi, cc) > smpbo) {
        return false;
    }
    if ((dst->ne[0] + c_hi.I - 1) / c_hi.I > 65535 || ggml_cuda_mm_ids_n_tiles(n_exp, n_slots, J) > INT_MAX ||
            ggml_nbytes(w_lo) / ggml_type_size(w_lo->type) * ggml_cuda_src0_units(w_lo->type) > INT_MAX ||
            ggml_nbytes(w_hi) / ggml_type_size(w_hi->type) * ggml_cuda_src0_units(w_hi->type) > INT_MAX) {
        return false;
    }
    return true;
}

void ggml_cuda_mul_mat_q_tier(ggml_backend_cuda_context & ctx, const ggml_tensor * mm_lo, const ggml_tensor * mm_hi,
        ggml_tensor * dst, const ggml_tensor * lookup_lo, const ggml_tensor * lookup_hi) {
    GGML_ASSERT(ggml_cuda_mul_mat_q_tier_supported(mm_lo, mm_hi, dst));

    const ggml_tensor * w_lo   = mm_lo->src[0];
    const ggml_tensor * w_hi   = mm_hi->src[0];
    const ggml_tensor * x      = mm_lo->src[1];
    const ggml_tensor * ids_lo = mm_lo->src[2];
    const ggml_tensor * ids_hi = mm_hi->src[2];

    const int64_t n_used  = dst->ne[1];
    const int64_t n_tok   = dst->ne[2];
    const int64_t n_slots = n_used*n_tok;
    const int     n_lo    = w_lo->ne[2];
    const int     n_exp   = n_lo + w_hi->ne[2];
    ggml_cuda_tier_count(n_tok);

    // a lookup that was not run: the routed ids (src[1] of the GET_ROWS) through the map (src[0])
    for (const ggml_tensor * lookup : { lookup_lo, lookup_hi }) {
        if (lookup != nullptr) {
            const ggml_tensor * map = lookup->src[0];
            const ggml_tensor * raw = lookup->src[1];
            GGML_ASSERT(lookup->op == GGML_OP_GET_ROWS && map->type == GGML_TYPE_F32 && map->ne[0] == 1 &&
                    map->nb[1] % sizeof(float) == 0 && raw->type == GGML_TYPE_I32 && ggml_is_contiguous(raw) &&
                    ggml_nelements(raw) == n_slots);
        }
    }

    cudaStream_t stream = ctx.stream();
    const int    device = ggml_cuda_get_device();
    const int    cc     = ggml_cuda_info().devices[device].cc;
    const size_t smpbo  = ggml_cuda_info().devices[device].smpbo;

    ggml_cuda_pool_alloc<int32_t> vids(ctx.pool(), n_slots);
    {
        const int threads = 256;
        mmq_tier_virtual_ids<<<(n_slots + threads - 1) / threads, threads, 0, stream>>>(
            (const int32_t *) (lookup_lo ? lookup_lo->src[1]->data : ids_lo->data),
            (const int32_t *) (lookup_hi ? lookup_hi->src[1]->data : ids_hi->data),
            lookup_lo ? (const float *) lookup_lo->src[0]->data : nullptr, lookup_hi ? (const float *) lookup_hi->src[0]->data : nullptr,
            vids.get(), n_used, n_slots,
            lookup_lo ? n_used : ids_lo->nb[1] / sizeof(int32_t), lookup_hi ? n_used : ids_hi->nb[1] / sizeof(int32_t),
            lookup_lo ? lookup_lo->src[0]->nb[1] / sizeof(float) : 0, lookup_hi ? lookup_hi->src[0]->nb[1] / sizeof(float) : 0,
            n_lo);
        CUDA_CHECK(cudaGetLastError());
    }

    // ggml_cuda_mul_mat_q's ids path over the n_exp virtual experts
    int nthreads_best = 0;
    const int J = ggml_cuda_mmq_get_J_best(w_hi->type, (n_slots + n_exp - 1) / n_exp, false, cc, smpbo, GGML_PREC_Q8, &nthreads_best);
    GGML_ASSERT(J > 0);
    const size_t src1_load_chunk_size = nthreads_best * sizeof(int);
    const size_t src1_q8_1_padding    = ((J * sizeof(block_q8_1_mmq) + src1_load_chunk_size - 1) / src1_load_chunk_size)
        * src1_load_chunk_size;

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), n_slots);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), n_slots + J-1); // padded for unconditional memory access
    const int ntj = ggml_cuda_mm_ids_n_tiles(n_exp, n_slots, J);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);

    const bool dedup_bcast = x->ne[1] == 1 && n_used > 1;
    float * dst_d = (float *) dst->data;
    // no dst rows here (nrows 0): the skipped slots' zero rows are written after the input is quantised, as the output may
    // take the input's place
    ggml_cuda_launch_mm_ids_helper(vids.get(), ids_src1.get(), ids_dst.get(), tile_spec.get(),
        n_exp, n_tok, n_used, x->ne[1], J, /*si1 =*/ n_used, /*sis1 =*/ x->nb[2] / x->nb[1], /*write_inverse =*/ dedup_bcast,
        dst_d, /*nrows =*/ 0, 0, 0, GGML_TYPE_F32, stream);
    CUDA_CHECK(cudaGetLastError());

    const int64_t ne10        = x->ne[0];
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), n_slots*ne10_padded * sizeof(block_q8_1_mmq)/QK8_1_MMQ + src1_q8_1_padding);
    {
        const int64_t s11 = x->nb[1] / sizeof(float);
        const int64_t s12 = x->nb[2] / sizeof(float);
        const int64_t s13 = x->nb[3] / sizeof(float);
        // the src1 layout of both types (checked the same)
        if (dedup_bcast) {
            quantize_scatter_mmq_q8_1_cuda(x->data, x->type, ids_src1.get(), src1_q8_1.get(), w_hi->type, ne10,
                /*stride_token=*/ s12, ne10_padded, n_tok, n_slots, n_used, stream);
        } else {
            quantize_mmq_q8_1_cuda(x->data, x->type, ids_src1.get(), src1_q8_1.get(), w_hi->type, ne10, s11, s12, s13,
                ne10_padded, n_slots, 1, 1, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    }
    ggml_cuda_mm_ids_zero_skipped(vids.get(), dst_d, dst->ne[0], dst->nb[1] / sizeof(float), dst->nb[2] / sizeof(float),
        n_tok, n_used, /*si1 =*/ n_used, stream);
    CUDA_CHECK(cudaGetLastError());

    // MMQ addresses src0 in blocks (these blocks are not longer than MMQ_ITER_K)
    const size_t ts_lo = ggml_type_size(w_lo->type);
    const size_t ts_hi = ggml_type_size(w_hi->type);
    const int    qk_lo = std::min<int>(ggml_cuda_unit_qk(w_lo->type), MMQ_ITER_K);
    const int    qk_hi = std::min<int>(ggml_cuda_unit_qk(w_hi->type), MMQ_ITER_K);
    GGML_ASSERT(ggml_cuda_unit_qk(w_lo->type) <= MMQ_ITER_K && ggml_cuda_unit_qk(w_hi->type) <= MMQ_ITER_K);
    const int64_t u_lo = ggml_cuda_src0_units(w_lo->type);
    const int64_t u_hi = ggml_cuda_src0_units(w_hi->type);

    mmq_tier_args a;
    a.x_lo               = (const char *) w_lo->data;
    a.x_hi               = (const char *) w_hi->data;
    a.y                  = (const int *) src1_q8_1.get();
    a.ids_dst            = ids_dst.get();
    a.tile_spec          = tile_spec.get();
    a.dst                = dst_d;
    a.n_lo               = n_lo;
    a.nrows_x            = dst->ne[0];
    a.ncols_y            = n_slots;
    a.stride_col_dst     = dst->nb[1] / sizeof(float);
    a.stride_row_lo      = w_lo->nb[1] * u_lo / ts_lo;
    a.stride_channel_lo  = w_lo->nb[2] * u_lo / ts_lo;
    a.blocks_per_ne00_lo = ne10 / qk_lo;
    a.stride_row_hi      = w_hi->nb[1] * u_hi / ts_hi;
    a.stride_channel_hi  = w_hi->nb[2] * u_hi / ts_hi;
    a.blocks_per_ne00_hi = ne10 / qk_hi;
    a.ntj                = ntj;
    if (w_hi->type == GGML_TYPE_P5_4) {
        mul_mat_q_tier_switch_J<GGML_TYPE_T3_7, GGML_TYPE_P5_4>(J, a, cc, stream);
    } else if (w_hi->type == GGML_TYPE_P5_2) {
        mul_mat_q_tier_switch_J<GGML_TYPE_T3_3, GGML_TYPE_P5_2>(J, a, cc, stream);
    } else {
        mul_mat_q_tier_switch_J<GGML_TYPE_T3_3, GGML_TYPE_P5_0>(J, a, cc, stream);
    }
}
