#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "mmvq.cuh"
#include "convert.cuh"
#include "quantize.cuh"
#include "fusion.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"
#include "mmq-few.cuh"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>
#include <type_traits>
#include <vector>

// only enabled on DGX Spark, where it is a gain on every type below. On the higher-bandwidth parts the kernel
// has little exposed latency left to hide and the extra requests cost more than they save.
// For perf data, see https://github.com/ggml-org/llama.cpp/pull/26705#issuecomment-5569335031
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
// returns true only for those quants that benefit from prefetch and false otherwise
static constexpr __host__ __device__ bool mmvq_should_prefetch(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}
#endif

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        case GGML_TYPE_T3_2:    return vec_dot_t3_2_q8_1;
        case GGML_TYPE_U27_1:    return vec_dot_u27_1_q8_1;
        case GGML_TYPE_U27_2:    return vec_dot_u27_2_q8_1;
        case GGML_TYPE_U81_1:    return vec_dot_u81_1_q8_1;
        case GGML_TYPE_U9_1:    return vec_dot_u9_1_q8_1;
        case GGML_TYPE_T3_1:    return vec_dot_t3_1_q8_1;
        case GGML_TYPE_T3_3:    return vec_dot_t3_3_q8_1;
        case GGML_TYPE_T3_4:    return vec_dot_t3_4_q8_1;
        case GGML_TYPE_U9_2:    return vec_dot_u9_2_q8_1;
        case GGML_TYPE_C3_1:    return vec_dot_coded_q8_1<GGML_TYPE_C3_1>;
        case GGML_TYPE_C5_1:    return vec_dot_coded_q8_1<GGML_TYPE_C5_1>;
        case GGML_TYPE_C9_1:    return vec_dot_coded_q8_1<GGML_TYPE_C9_1>;
        case GGML_TYPE_C27_1:   return vec_dot_coded_q8_1<GGML_TYPE_C27_1>;
        case GGML_TYPE_T3_7:    return vec_dot_t3_7_q8_1;
        case GGML_TYPE_P5_0:    return vec_dot_p5_0_q8_1;
        case GGML_TYPE_P5_2:    return vec_dot_p5_2_q8_1;
        case GGML_TYPE_P5_4:    return vec_dot_p5_4_q8_1;
        case GGML_TYPE_P5_1:    return vec_dot_p5_1_q8_1;
        case GGML_TYPE_TQ1_0:   return vec_dot_tq1_0_q8_1;
        case GGML_TYPE_TQ2_0:   return vec_dot_tq2_0_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_T3_2:    return VDR_T3_2_Q8_1_MMVQ;
        case GGML_TYPE_U27_1:    return VDR_U27_1_Q8_1_MMVQ;
        case GGML_TYPE_U27_2:    return VDR_U27_2_Q8_1_MMVQ;
        case GGML_TYPE_U81_1:    return VDR_U81_1_Q8_1_MMVQ;
        case GGML_TYPE_U9_1:    return VDR_U9_1_Q8_1_MMVQ;
        case GGML_TYPE_T3_1:    return VDR_T3_1_Q8_1_MMVQ;
        case GGML_TYPE_T3_3:    return VDR_T3_3_Q8_1_MMVQ;
        case GGML_TYPE_T3_4:    return VDR_T3_4_Q8_1_MMVQ;
        case GGML_TYPE_U9_2:    return VDR_U9_2_Q8_1_MMVQ;
        case GGML_TYPE_C3_1:
        case GGML_TYPE_C5_1:
        case GGML_TYPE_C9_1:
        case GGML_TYPE_C27_1:   return VDR_CODED_Q8_1_MMVQ;
        case GGML_TYPE_T3_7:    return VDR_T3_7_Q8_1_MMVQ;
        case GGML_TYPE_P5_0:    return VDR_P5_0_Q8_1_MMVQ;
        case GGML_TYPE_P5_2:    return VDR_P5_2_Q8_1_MMVQ;
        case GGML_TYPE_P5_4:    return VDR_P5_4_Q8_1_MMVQ;
        case GGML_TYPE_P5_1:    return VDR_P5_1_Q8_1_MMVQ;
        case GGML_TYPE_TQ1_0:   return VDR_TQ1_0_Q8_1_MMVQ;
        case GGML_TYPE_TQ2_0:   return VDR_TQ2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_PASCAL_DP4A,
    MMVQ_PARAMETERS_TURING,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA1,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA3_5, // RDNA3.5 and RDNA4_M: default parameters
    MMVQ_PARAMETERS_RDNA4,
    MMVQ_PARAMETERS_GB10,
    MMVQ_PARAMETERS_ORIN
};

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA1)
    return MMVQ_PARAMETERS_RDNA1;
#elif defined(RDNA2)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(RDNA3_5) || defined(RDNA4_M)
    return MMVQ_PARAMETERS_RDNA3_5;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
    return MMVQ_PARAMETERS_TURING;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    return MMVQ_PARAMETERS_GB10;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_ORIN
    return MMVQ_PARAMETERS_ORIN;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA
    return MMVQ_PARAMETERS_PASCAL_DP4A;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA1(cc)) {
        return MMVQ_PARAMETERS_RDNA1;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
        return MMVQ_PARAMETERS_RDNA3_5;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return MMVQ_PARAMETERS_TURING;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_GB10) {
        return MMVQ_PARAMETERS_GB10;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_ORIN) {
        return MMVQ_PARAMETERS_ORIN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_DP4A && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_VOLTA) {
        return MMVQ_PARAMETERS_PASCAL_DP4A;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_NVFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_NVFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 5;
        case GGML_TYPE_NVFP4:   return 5;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_Q8_0:    return 7;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

// Host function: returns the max batch size for the current arch+type at runtime.
int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    // NVIDIA: P100, Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        cc = ggml_cuda_highest_compiled_arch(cc);
        if (cc == GGML_CUDA_CC_PASCAL || cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

// fork: T3_2 at 9-64 tokens. Most experts see one or two tokens there, so MMQ's tiles run mostly empty; MMVQ's MoE kernel
// reads the rows of each (token, expert) pair on its own, so groups of its batch limit cost no more weight reads than one
// launch, and the q8_1 form of the tokens is made once. Timed on the RTX PRO 6000 with uniform random routing, against MMQ:
//   rows of 6-7 blocks (3072 x 3584, 3584 x 3072, 896 x top-16)    1.80x at 9 tokens, 1.60-1.64x at 16, 1.06-1.11x at 64
//   rows of 10 blocks (DeepSeek V4.1 Flash's 2304 x 5120, 384 x 6) 2.54x at 9 tokens, 2.13x at 16, 1.54x at 64
//   rows of 12 blocks (2048 x 6144, 256 x top-8)                  2.19x at 9 tokens, 2.10x at 16, 1.65x at 32, 1.11x at 64
//   rows of 4 blocks (6144 x 2048, 256 x top-8)                   1.72x at 9 tokens, 1.43x at 16, 1.11x at 32, 0.75x at 64
//                    (512 x 2048, 256 x 8)                         1.77x at 32, 0.67x at 64
// Rows of 1 block lost at 32 (0.95x), so they keep the batch limit, and so do the row lengths not timed. U9_2, at the
// shapes of 256 x top-8, gained 1.18x at 16 tokens and lost at 32, and keeps it too. GGML_CUDA_MMID_MMVQ_TOKENS sets the T3_2 limit for
// every row length (0: the batch limit, as for the other types).
int ggml_cuda_mmvq_mmid_max_tokens(ggml_type type, int cc, int64_t ne00) {
    const int batch = get_mmvq_mmid_max_batch(type, cc);
    if (type != GGML_TYPE_T3_2 || cc != GGML_CUDA_CC_BLACKWELL) {
        return batch;
    }
    static const int forced = [] {
        const char * e = getenv("GGML_CUDA_MMID_MMVQ_TOKENS");
        return e ? atoi(e) : -1;
    }();
    int tokens = batch;
    switch (ne00/QK_T3_2) {
        case 4:
            tokens = 24;
            break;
        case 6:
        case 7:
        case 10:
        case 12:
            tokens = MMVQ_MMID_MAX_TOKENS;
            break;
        default:
            break;
    }
    return std::max(batch, std::min(forced >= 0 ? forced : tokens, MMVQ_MMID_MAX_TOKENS));
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type)) {
        return false;
    }
    // fork: the coded types: a decode is the largest part of a chunk's work, and a tile shares it among more rows and columns
    if (ggml_cuda_is_coded(type)) {
        return ne11 < MMVQ_MAX_BATCH_SIZE;
    }
    // k-quants cost more to decode and mvq redoes that per column, so MMQ wins sooner.
    // Only list quant-types MMQ supports, others would fall back to cuBLAS.
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ADA_LOVELACE) {
        switch (type) { // tuned on RTX 4090
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_BLACKWELL) {
        switch (type) { // tuned on RTX 5090
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        switch (type) { // tuned on DGX Spark GB10
            case GGML_TYPE_Q2_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ORIN) {
        switch (type) { // tuned for Jetson Orin
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
                return ne11 <= 1;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_VOLTA) {
        switch (type) {
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        switch (type) { // tuned on Radeon 8060S (gfx1151)
            case GGML_TYPE_Q8_0:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        switch (type) { // tuned on Radeon RX 6600M (gfx1032)
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q5_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q8_0:
                    return ne11 <= 6;
                case GGML_TYPE_Q2_K:
                    return ne11 <= 4;
                case GGML_TYPE_Q3_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q4_K:
                    return ne11 <= 2;
                case GGML_TYPE_Q5_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q6_K:
                    return ne11 <= 4;
                case GGML_TYPE_IQ1_S:
                    return ne11 <= 5;
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                    return ne11 <= 6;
                default:
                    return ne11 <= MMVQ_MAX_BATCH_SIZE;
            }
        }
        switch (type) { // tuned for CDNA2
            case GGML_TYPE_Q2_K:
                return ne11 <= 5;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 3;
            case GGML_TYPE_Q6_K:
                return ne11 <= 5;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    // VEGA20 devices are the only devices with dense MMQ -> ggml_cuda_should_use_mmq()
    if (cc == GGML_CUDA_CC_VEGA20) {
        switch (type) { // tuned on MI50 (gfx906)
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_Q8_0:
                return ne11 <= 5;
            case GGML_TYPE_NVFP4:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    return ne11 <= MMVQ_MAX_BATCH_SIZE;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3) || defined(RDNA4_M)
    return get_mmvq_mmid_max_batch_rdna3(type);
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif !defined(GGML_USE_MUSA) && (__CUDA_ARCH__ == GGML_CUDA_CC_PASCAL || __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool small_k = false, bool halve_iters = false) {
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A) {
        // Pascal cc 6.1/6.2 decode is bandwidth-bound on small SMs: 2 warps beat 4 for single-token.
        if (table_id == MMVQ_PARAMETERS_PASCAL_DP4A && ncols_dst == 1) {
            return 2;
        }
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
                return 2;
            case 2:
            case 3:
                return type == GGML_TYPE_Q3_K ? 1 : 2;
            case 4:
                return type == GGML_TYPE_Q6_K? 1 : 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                    return 8;
                case GGML_TYPE_Q6_K:
                    return 2;
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                return 1;
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_TQ1_0:
                    return 2;
                default:
                    return 4;
            }
        }
        switch (ncols_dst) {
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GB10) {
        const int generic = calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
        // Only worth the wider block when it actually retires the K loop in half the trips (Observation)
        if (ncols_dst == 1 && !small_k && halve_iters) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 2 * generic;
                default:
                    break;
            }
        }
        return generic;
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        return calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
    }
    return 1;
}

// Low bit types load few weight bytes per thread, a second row per block shares the q8_1 loads and adds memory parallelism.
static constexpr __host__ __device__ bool mmvq_two_rows_ncols1(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_U9_1:
        case GGML_TYPE_T3_1:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
            return true;
        default:
            return false;
    }
}

static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, int table_id, bool small_k = false, int nwarps = 1) {
    // fork: T3_2 at one column and small K (a row fits one pass of the block: the Qwen4 expert shapes). A thread holds
    // one 32-weight chunk of a row and most of the block idles, so the launch is paced by its block count: eight rows a
    // block, as P5_1 below (H100, 8 experts x 2048 rows, K = 512: 11.9 -> 8.5 us; a decode step 6.76 -> 6.52 ms).
    // The row sums are the same sums; the write-back guard bounds the tail rows by the row count.
    // U27_1 stays at one row a block: its chunk decode is the cost, eight rows a thread measured slower at every
    // Qwen4 shape but one (12288 x 2048: 12.5 -> 16.6 us).
    if (type == GGML_TYPE_T3_2 && ncols_dst == 1) {
        return small_k && table_id == MMVQ_PARAMETERS_GENERIC ? 2*nwarps : 1;
    }
    if ((type == GGML_TYPE_U27_1 || type == GGML_TYPE_U27_2 || type == GGML_TYPE_U81_1) && ncols_dst == 1) {
        return 1;
    }
    // fork: the two coded types of the fewest bytes: a second row keeps more weights under way while a chunk is decoded
    // (C9_1 and C27_1 wait for the memory at one row)
    if ((type == GGML_TYPE_C3_1 || type == GGML_TYPE_C5_1) && ncols_dst == 1 && !small_k && table_id == MMVQ_PARAMETERS_GENERIC) {
        return 2;
    }
    // fork: P5_1 reads ~10 bytes a 32-weight chunk; at small K (the Inkling experts) eight rows a block instead of four
    // keep more bytes in flight (L4, batch 1: K=1152 -9 %, K=2304 unchanged)
    if (type == GGML_TYPE_P5_1 && small_k && ncols_dst == 1 && table_id == MMVQ_PARAMETERS_GENERIC) {
        return 2*nwarps;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA2) {
        switch (ncols_dst) { // tuned on Radeon RX 6600M (gfx1032)
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_GCN || table_id == MMVQ_PARAMETERS_TURING || table_id == MMVQ_PARAMETERS_GB10 || table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                if (table_id == MMVQ_PARAMETERS_GB10) {
                    return type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_S ? 2 : 1;
                }
                if (table_id == MMVQ_PARAMETERS_TURING && (type == GGML_TYPE_TQ1_0 || type == GGML_TYPE_TQ2_0)) {
                    return 4;
                }
                return (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_RDNA1) && mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                // One row per warp (more rows per block, more loads in flight) for these types, measured on Jetson Orin Nano.
                // Other types are faster in isolated mat-vec too, but gained at most 2 % end to end.
                switch (type) {
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ4_NL:
                        return nwarps;
                    default:
                        break;
                }
                return mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    return 1;
}

// The weights and outputs of MUL_MATs on one src1; matrix m owns the row blocks [m > 0 ? block_end[m - 1] : 0, block_end[m]).
struct mmvq_group_args {
    const void * x[MMVQ_MAX_GROUP_SIZE];
    float      * dst[MMVQ_MAX_GROUP_SIZE];
    uint32_t     stride_row_x[MMVQ_MAX_GROUP_SIZE];
    uint32_t     stride_col_dst[MMVQ_MAX_GROUP_SIZE]; // The row count dst->ne[0], also the column stride as dst is contiguous.
    uint32_t     block_end[MMVQ_MAX_GROUP_SIZE];
    int          n;
};

// The group args from the parameter pack of a group mul_mat_vec_q.
static __device__ __forceinline__ const mmvq_group_args & mmvq_group(const mmvq_group_args & group) {
    return group;
}

// The type of dst is a runtime value: as a template parameter it would double the number of compiled kernels.
// For a group launch, group holds the mmvq_group_args (one weight type, 2D src1, F32 dst, no fusion, ids, channels or samples), otherwise it is empty.
// split (one column a block, no fusion, no ids, one sample): the columns of a short batch are the z of the grid. For a
// small matrix the launch is paced by the work of a block, not by the blocks, and a block of the kernel for 2 to 4
// columns has the work of all of them. The sums are those of that kernel when it has the same warps (calc_nwarps).
template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false, bool split = false, typename... group_t>
__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, void * dst_ptr,
        const ggml_type type_dst, const uint32_t ncols_x, uint32_t nrows_dst, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride, group_t... group) {
    constexpr bool is_group = sizeof...(group_t) > 0;
    static_assert(sizeof...(group_t) <= 1 && !(is_group && has_fusion), "MMVQ groups take one mmvq_group_args and no fusion");
    static_assert(!split || (ncols_dst == 1 && !has_fusion && !is_group), "mul_mat_vec_q: split");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ == GGML_CUDA_CC_GB10)
    // groups only run with Volta+ device code other than cc 12.1 (ggml_cuda_mul_mat_vec_q_group_supported), so the other archs get a stub
    if constexpr (is_group) {
        NO_DEVICE_CODE;
        return;
    }
#endif // defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ == GGML_CUDA_CC_GB10)

    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    void          * GGML_CUDA_RESTRICT dst = dst_ptr; // of type type_dst

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    constexpr int rows_per_cuda_block = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);
    // the types whose weights' scales the write-back applies: one a tensor or expert, for the coded types one a row
    constexpr bool fused_scale = type == GGML_TYPE_NVFP4 || ggml_cuda_is_coded(type);

    // in a group, find this block's matrix m, its first block and its row stride
    uint32_t block0 = 0;
    [[maybe_unused]] uint32_t group_stride_row_x = 0;
    if constexpr (is_group) {
        const mmvq_group_args & args = mmvq_group(group...);
        int m = 0;
        while (m < args.n - 1 && blockIdx.x >= args.block_end[m]) {
            ++m;
        }
        block0             = m > 0 ? args.block_end[m - 1] : 0;
        vx                 = args.x[m];
        dst                = args.dst[m];
        stride_col_dst     = args.stride_col_dst[m];
        nrows_dst          = args.stride_col_dst[m];
        group_stride_row_x = args.stride_row_x[m];
        ids                = nullptr; // groups have no ids, so the ids branch below compiles out
    }

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = rows_per_cuda_block*(blockIdx.x - block0);
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    // row tail: when nrows_dst is not a multiple of rows_per_cuda_block, the tail rows of the last block load the last
    // row of the matrix instead of rows past it (the next expert's, or past the buffer); the write-back drops them
    int row_offset[rows_per_cuda_block];
#pragma unroll
    for (int i = 0; i < rows_per_cuda_block; ++i) {
        if constexpr (is_group) {
            row_offset[i] = min(row0 + i, int(stride_col_dst) - 1) * int(group_stride_row_x);
        } else {
            row_offset[i] = (rows_per_cuda_block == 1 ? row0 : min(row0 + i, int(nrows_dst) - 1)) * int(stride_row_x);
        }
    }

    // the column of a split launch
    const uint32_t col = split ? blockIdx.z : 0;

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    ggml_cuda_pdl_sync();
    sample_dst = split ? 0 : blockIdx.z;
    if (ncols_dst == 1 && ids) {
        const int32_t id = shared_expert ? 0 : ids[channel_dst];
        if (id < 0) {
            // a negative id skips the expert, its rows of the result are zero
            if (threadIdx.y == 0 && threadIdx.x < rows_per_cuda_block && (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_dst)) {
                const int64_t i_dst = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0 + threadIdx.x;
                switch (type_dst) {
                    case GGML_TYPE_F32:
                        ((float *) dst)[i_dst] = 0.0f;
                        break;
                    case GGML_TYPE_BF16:
                        ((nv_bfloat16 *) dst)[i_dst] = ggml_cuda_cast<nv_bfloat16>(0.0f);
                        break;
                    default:
                        __trap(); // the host code allows F32 and BF16 results only
                }
            }
            return;
        }
        channel_x = id;
        channel_y = fastmodulo(channel_dst, nchannels_y);
    } else {
        channel_x = shared_expert ? 0 : fastdiv(channel_dst, channel_ratio);
        channel_y = channel_dst;
    }
    // zero in a group, so the compiler drops the src1 channel term and the sample terms
    if constexpr (is_group) {
        channel_y  = 0;
        sample_dst = 0;
    }

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op active_glu;
    float glu_limit = 0.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
        if constexpr (fused_scale) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
            x_scale        = (const float *) fusion.x_scale;
            gate_scale     = (const float *) fusion.gate_scale;
        }
    }


    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;
    if constexpr (has_fusion) {
        // 1. Hide latency by prefetching bias, gates and scales here
        // 2. load only on threads that won't die after partial sum calculation
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_dst)) {
            if (use_bias) {
                // an F32 bias, or a BF16 one of a BF16 result
                if (fusion.x_bias_type == GGML_TYPE_BF16) {
                    const nv_bfloat16 * x_bias_bf16 = (const nv_bfloat16 *) fusion.x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        x_biases[j] = ggml_cuda_cast<float>(x_bias_bf16[j * stride_col_dst + threadIdx.x]);
                    }
                } else {
                    x_bias = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        x_biases[j] = x_bias[j * stride_col_dst + threadIdx.x];
                    }
                }
            }
            if (use_gate_bias) {
                gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if constexpr (fused_scale) {
                if (use_scale) {
                    x_scales = x_scale[ggml_cuda_is_coded(type) ? row0 + threadIdx.x : ids ? channel_x : 0];
                }
                if (use_gate_scale) {
                    gate_scales = gate_scale[ggml_cuda_is_coded(type) ? row0 + threadIdx.x : ids ? channel_x : 0];
                }
            }
        }
    }

    // fork: the scales of a coded weight's rows with several columns (fusion proper is for one): loaded by the threads that write the rows
    constexpr bool row_scales = ggml_cuda_is_coded(type) && !has_fusion && !is_group && (ncols_dst > 1 || split);
    [[maybe_unused]] float row_scale = 1.0f;
    if constexpr (row_scales) {
        if (fusion.x_scale != nullptr && threadIdx.y == 0 && threadIdx.x < rows_per_cuda_block &&
                (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_dst)) {
            row_scale = ((const float *) fusion.x_scale)[row0 + threadIdx.x];
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y + col*stride_col_y;
    // zero in a group; row_offset holds the rows
    const int kbx_offset = is_group ? 0 : sample_x*stride_sample_x + channel_x*stride_channel_x;

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
        // start the next iterations' weight loads early
        if constexpr (mmvq_should_prefetch(type)) {
            // loop iterations, not blocks; q3_K and q6_K keep the distance in blocks they had with vdr 1
            constexpr int pf_dist = type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K ? 1 : 2;
            const int kbx_pf = kbx + pf_dist*blocks_per_iter;
            if (kbx_pf < blocks_per_row_x) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    const size_t off = ggml_cuda_unit_offset<type>(kbx_offset + row_offset[i] + kbx_pf);
                    ggml_cuda_prefetch_l2((const char *) vx + off);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_prefetch_l2((const char *) vgate + off);
                        }
                    }
                }
            }
        }
#endif

        // fork: a chunk of a coded type is decoded once for the columns
        if constexpr (ggml_cuda_is_coded(type) && ncols_dst > 1) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                vec_dot_coded_q8_1_cols<type, ncols_dst>(
                    vx, &y[kby], stride_col_y, kbx_offset + row_offset[i] + kbx, kqs, &tmp[0][i], rows_per_cuda_block);
            }
        } else {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp[j][i] += vec_dot_q_cuda(
                        vx, &y[j*stride_col_y + kby], kbx_offset + row_offset[i] + kbx, kqs);
                    if constexpr (has_fusion && !small_k) {
                        if (use_gate) {
                            tmp_gate[j][i] += vec_dot_q_cuda(
                                vgate, &y[j*stride_col_y + kby], kbx_offset + row_offset[i] + kbx, kqs);
                        }
                    }
                }
            }
        }
    }

    // With several rows per block (small_k), it is faster to read the gate weights in a separate loop
    if constexpr (has_fusion && small_k) {
        if (use_gate) {
            for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                const int kby = kbx * (qk/QK8_1);
                const int kqs = vdr * (tid % (qi/vdr));
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                    for (int i = 0; i < rows_per_cuda_block; ++i) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + row_offset[i] + kbx, kqs);
                    }
                }
            }
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && (nwarps-1 > 0)) ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    const int64_t offset_dst = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0 + col*stride_col_dst;

    // sum up partial sums and write back result, dst_row0 is of the type of dst
    const auto write_back = [&](auto * dst_row0) {
        typedef std::remove_pointer_t<decltype(dst_row0)> dst_t;
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
                for (int l = 0; l < nwarps-1; ++l) {
                    tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                        }
                    }
                }

                tmp[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[j][i]) : warp_reduce_sum<warp_size>(tmp[j][i]);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[j][i]) : warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                    }
                }

                if (threadIdx.x == uint32_t(i) && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < nrows_dst)) {
                    float result = tmp[j][i];
                    if constexpr (row_scales) {
                        result *= row_scale;
                    }
                    if constexpr (has_fusion) {
                        if constexpr (fused_scale) {
                            result *= x_scales;
                        }
                        result += x_biases[j];
                        if (use_gate) {
                            float gate_value = tmp_gate[j][i];
                            if constexpr (fused_scale) {
                                gate_value *= gate_scales;
                            }
                            gate_value += gate_biases[j];
                            switch (active_glu) {
                                case GGML_GLU_OP_SWIGLU:
                                    result *= ggml_cuda_op_silu_single(gate_value);
                                    break;
                                case GGML_GLU_OP_GEGLU:
                                    result *= ggml_cuda_op_gelu_single(gate_value);
                                    break;
                                case GGML_GLU_OP_SWIGLU_OAI:
                                    result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                    break;
                                case GGML_GLU_OP_SWIGLU_CLAMP:
                                    result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                    break;
                                default:
                                    result = result * gate_value;
                                    break;
                            }
                        }
                    }
                    dst_row0[j*stride_col_dst + i] = ggml_cuda_cast<dst_t>(result);
                }
            }
        }
    };
    switch (type_dst) {
        case GGML_TYPE_F32:
            write_back((float *) dst + offset_dst);
            break;
        case GGML_TYPE_BF16:
            write_back((nv_bfloat16 *) dst + offset_dst);
            break;
        default:
            __trap(); // the host code allows F32 and BF16 results only
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, tmp_gate);
    }
    if constexpr (!fused_scale) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
// This kernel has few compiled configurations, so the type of dst is a template parameter.
template <ggml_type type, int c_rows_per_block, bool has_fusion, ggml_type type_dst>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        ggml_cuda_float_type_t<type_dst> * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    dst_t         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = (dst_t *) fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    // fuse gate, bias, scales, and glu_op into the up projection
    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            x_scale    = (const float *) fusion.x_scale;
            gate_scale = (const float *) fusion.gate_scale;
        }
    }

    const uint32_t token_idx   = threadIdx.y;
    const int      row0        = c_rows_per_block*blockIdx.x;
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    ggml_cuda_pdl_sync();
    const int32_t id = shared_expert ? 0 : ids[channel_dst + token_idx * ids_stride];
    if (id < 0) {
        // a negative id skips the expert, its rows of the result are zero
        if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = ggml_cuda_cast<dst_t>(0.0f);
        }
        return;
    }
    const uint32_t channel_x = id;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;

    // row tail: the tail rows of the last block load the last row of the matrix, see mul_mat_vec_q
    int row_offset_x[c_rows_per_block];
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        row_offset_x[i] = (c_rows_per_block == 1 ? 0 : min(i, int(nrows_x) - 1 - row0)) * int(stride_row_x);
    }

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + row_offset_x[i] + kbx, kqs);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + row_offset_x[i] + kbx, kqs);
                }
            }
        }
    }

    ggml_cuda_pdl_lc();

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[i]) : warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = tmp[threadIdx.x];
        if constexpr (has_fusion) {
            const uint32_t bias_idx = channel_x*stride_channel_dst + row0 + threadIdx.x;

            if constexpr (type == GGML_TYPE_NVFP4) {
                if (x_scale) {
                    result *= x_scale[channel_x];
                }
            }
            if (x_bias) {
                result += x_bias[bias_idx];
            }
            if (use_gate) {
                float gate_value = tmp_gate[threadIdx.x];
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (gate_scale) {
                        gate_value *= gate_scale[channel_x];
                    }
                }
                if (gate_bias) {
                    gate_value += gate_bias[bias_idx];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = ggml_cuda_cast<dst_t>(result);
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
}

// fork: small K, one column, no fusion: rows side by side in a block.
// When a row needs at most 64 threads (K / 32 chunks of weights for the 32-weight-chunk types), mul_mat_vec_q either
// leaves most of its 128 threads idle (one row a block) or has the few live threads walk several rows one after the
// other (small_k). Here the block's 128 threads are cut into groups of tpr (16, 32 or 64) threads, one row a group, so
// every thread runs one chunk of one row and all the weight loads of 128 / tpr rows go out together. The sum of a row
// is the sum mul_mat_vec_q makes (the same partial per thread, added in the same order: second warp onto the first,
// then the shuffle tree; the lanes mul_mat_vec_q has idle add +0), so the result is the same float.
// Grid: (ceil(nrows_x / (128 / tpr)), nchannels_dst, nsamples_dst), block (warp_size, 4).
static constexpr __host__ __device__ bool mmvq_rows_layout(ggml_type type) {
    switch (type) {
        // measured on the H100 (isolated op, us): 8192 x 256 Q4_K 3.73 -> 1.98, U27_1 8.09 -> 2.54; 8 experts of
        // 2048 x 512 T3_2 11.9 -> 3.1, P5_1 6.3 -> 3.1, Q4_K 6.5 -> 4.8. Not Q8_0: its 32-weight blocks take 4 threads
        // and a light dot, the small_k layout with fewer blocks is faster there (2048 x 512 x 8: 5.5 against 11.7).
        case GGML_TYPE_T3_2:
        case GGML_TYPE_U27_1:
        case GGML_TYPE_U27_2:
        case GGML_TYPE_U81_1:
        case GGML_TYPE_P5_1:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            return true;
        default:
            return false;
    }
}

#define MMVQ_ROWS_NWARPS 4

// the fold of mul_mat_vec_q_rows at tpr threads a row (GGML_CUDA_MMVQ_ROWS_FOLD: three digits for 64, 32, 16)
static int mmvq_rows_fold(const int tpr) {
    static const char * env = getenv("GGML_CUDA_MMVQ_ROWS_FOLD");
    const int i = tpr == 64 ? 0 : tpr == 32 ? 1 : 2;
    if (env != nullptr && strlen(env) == 3 && env[i] >= '0' && env[i] <= '3') {
        return env[i] - '0';
    }
    // H100, U27_1 (decode step of qwen4exp, 12288 x 2048 thirty times a token and the 248320 x 2048 head): 64 threads a
    // row 3.37 ms, fold 1 3.33 ms, fold 2 3.37 ms, fold 3 3.49 ms; no change from a fold at 32 or 16 threads a row
    static constexpr int def[3] = { 1, 0, 0 };
    return def[i];
}

// The types whose chunk of weights costs more to decode than to multiply: at a few columns (a short batch) the rows
// layout decodes a chunk once for all the columns (mul_mat_vec_q decodes it once a column).
static constexpr __host__ __device__ bool mmvq_rows_cols(ggml_type type) {
    return type == GGML_TYPE_U27_1 || type == GGML_TYPE_U27_2 || type == GGML_TYPE_U81_1;
}

#define MMVQ_ROWS_MAX_COLS 4

static bool mmvq_rows_cols_enabled() {
    static const bool enabled = getenv("GGML_CUDA_NO_MMVQ_ROWS_COLS") == nullptr;
    return enabled;
}

// tmp[j] += the dot product of the chunk kqs of the block kbx of weights with that chunk of column j, for ncols columns
// stride_col_y blocks apart: per column the terms and the sum of vec_dot_q_cuda
template <ggml_type type, int ncols>
static __device__ __forceinline__ void mmvq_vec_dot_cols(
        const void * __restrict__ vx, const block_q8_1 * __restrict__ y, const uint32_t stride_col_y, const int kbx, const int kqs,
        float * __restrict__ tmp) {
    if constexpr (mmvq_rows_cols(type) && ncols > 1) {
        using block_t = trit_parts_block_t<type>;
        const block_t * bx = (const block_t *) vx + kbx;
        int v[8];
        const uint32_t w0 = trit_parts_decode_chunk(bx, kqs, v);
        const float d = __half2float(__ushort_as_half((unsigned short) (w0 & 0xFFFFu)));
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            const block_q8_1 * by = y + j*stride_col_y + kqs;
            int sumi = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                sumi = ggml_cuda_dp4a(v[i], get_int_b4(by->qs, i), sumi);
            }
            tmp[j] += d*__low2float(by->ds) * ((float) sumi);
        }
    } else {
        constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            tmp[j] += vec_dot_q_cuda(vx, y + j*stride_col_y, kbx, kqs);
        }
    }
}

// fold: a thread runs 2^fold chunks of its row, those that the first fold levels of that sum add up (the second warp
// onto the first, then the shuffles with the largest offsets), and adds them in that order; tpr >> fold threads a row
// do the rest of the tree. The same float with 2^fold times fewer threads and thread blocks.
// ncols > 1 (no ids, one sample): the columns of a short batch, stride_col_y blocks of the input and stride_col_dst
// floats of the result apart; a thread keeps one sum a column. mul_mat_vec_q at 2 to 4 columns has the warps and so the
// sums of one column (calc_nwarps), so a column of the result is the float it writes.
template <ggml_type type, int tpr, int fold = 0, int ncols = 1>
__launch_bounds__(MMVQ_ROWS_NWARPS*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_rows(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, float * dst_ptr,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y, const uint32_t stride_row_x,
        const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride, const uint32_t stride_col_y, const uint32_t stride_col_dst) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    // written for warps of 32 lanes. A build with wider warps makes the kernel as well, but the callers check the device
    // and do not launch it there.
    constexpr int warp_size = WARP_SIZE;
    if constexpr (ggml_cuda_get_physical_warp_size() != warp_size) {
        NO_DEVICE_CODE;
        return;
    }
    constexpr int nwarps = MMVQ_ROWS_NWARPS;
    constexpr int tw  = tpr >> fold; // threads a row
    constexpr int rows_per_cuda_block = nwarps*warp_size / tw;
    static_assert(tpr == 16 || tpr == 32 || tpr == 64, "mul_mat_vec_q_rows: threads per row");
    static_assert(tpr % (qi/vdr) == 0, "mul_mat_vec_q_rows: a block of weights per thread group");
    static_assert(fold >= 0 && tw >= 8 && (fold == 0 || tw <= warp_size), "mul_mat_vec_q_rows: fold");

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const int tid = warp_size*threadIdx.y + threadIdx.x;
    // row slot of this thread in the block, and its (first) chunk of the row
    const int p  = tid / tw;
    const int ct = tid % tw;
    const uint32_t row = rows_per_cuda_block*blockIdx.x + p;

    const int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * tpr / qi;

    const uint32_t channel_dst = blockIdx.y;
    const uint32_t sample_dst  = blockIdx.z;

    ggml_cuda_pdl_sync();
    // with ids at several tokens (ids_stride > 0) the samples of the grid are the tokens: the ids of a token, its
    // columns of the input and of the result
    const uint32_t channel_x = ids ? ids[channel_dst + sample_dst*ids_stride] : fastdiv(channel_dst, channel_ratio);
    const uint32_t channel_y = ids ? fastmodulo(channel_dst, nchannels_y) : channel_dst;

    dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst;

    // a skipped slot (id < 0) has a zero row in the result and loads nothing
    if (ids && int32_t(channel_x) < 0) {
        if (ct == 0 && row < nrows_x) {
            dst[row] = 0.0f;
        }
        return;
    }

    const uint32_t sample_x = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y = sample_dst;

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    // the row slots past the matrix in the last block load its last row and write nothing
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + min(row, nrows_x - 1)*stride_row_x;

    if constexpr (ncols > 1) {
        static_assert(ncols <= MMVQ_ROWS_MAX_COLS && fold <= 1, "mul_mat_vec_q_rows: columns");
        float part[1 << fold][ncols];
#pragma unroll
        for (int m = 0; m < (1 << fold); ++m) {
            const int cm = ct + m*tw;
            float     tmp[ncols] = { 0.0f };
            for (int kbx = cm / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                const int kby = kbx * (qk/QK8_1);
                const int kqs = vdr * (cm % (qi/vdr));
                mmvq_vec_dot_cols<type, ncols>(vx, &y[kby], stride_col_y, kbx_offset + kbx, kqs, tmp);
            }
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                part[m][j] = tmp[j];
            }
        }
        if constexpr (fold == 1) {
            // the second warp of the layout without fold onto the first
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                part[0][j] = __fadd_rn(part[0][j], part[1][j]);
            }
        } else if constexpr (tpr > warp_size) {
            __shared__ float cols_shared[nwarps/2][ncols][warp_size];
            if (threadIdx.y & 1) {
#pragma unroll
                for (int j = 0; j < ncols; ++j) {
                    cols_shared[threadIdx.y/2][j][threadIdx.x] = part[0][j];
                }
            }
            __syncthreads();
            if (threadIdx.y & 1) {
                return;
            }
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                part[0][j] += cols_shared[threadIdx.y/2][j][threadIdx.x];
            }
        }
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            const float sum = warp_reduce_sum<(tw > warp_size ? warp_size : tw)>(part[0][j]);
            if (ct == 0 && row < nrows_x) {
                dst[j*stride_col_dst + row] = sum;
            }
        }
        return;
    }

    if constexpr (fold > 0) {
        float part[1 << fold];
#pragma unroll
        for (int m = 0; m < (1 << fold); ++m) {
            // the chunk of thread ct + m*tw of the layout without fold
            const int cm = ct + m*tw;
            float     tmp = 0.0f;
            for (int kbx = cm / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                const int kby = kbx * (qk/QK8_1);
                const int kqs = vdr * (cm % (qi/vdr));
                tmp += vec_dot_q_cuda(vx, &y[kby], kbx_offset + kbx, kqs);
            }
            part[m] = tmp;
        }
        // the levels of the sum with offsets tpr/2 .. tw: each sum rounded, as between threads
#pragma unroll
        for (int half = (1 << fold) / 2; half > 0; half /= 2) {
#pragma unroll
            for (int m = 0; m < half; ++m) {
                part[m] = __fadd_rn(part[m], part[m + half]);
            }
        }
        const float tmp = warp_reduce_sum<tw>(part[0]);
        if (ct == 0 && row < nrows_x) {
            dst[row] = tmp;
        }
        return;
    }

    float tmp = 0.0f;
    for (int kbx = ct / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (ct % (qi/vdr));
        tmp += vec_dot_q_cuda(vx, &y[kby], kbx_offset + kbx, kqs);
    }

    if constexpr (tpr > warp_size) {
        // two warps a row: the second hands its partials to the first
        __shared__ float tmp_shared[nwarps/2][warp_size];
        if (threadIdx.y & 1) {
            tmp_shared[threadIdx.y/2][threadIdx.x] = tmp;
        }
        __syncthreads();
        if (threadIdx.y & 1) {
            return;
        }
        tmp += tmp_shared[threadIdx.y/2][threadIdx.x];
        tmp = warp_reduce_sum<warp_size>(tmp);
    } else {
        tmp = warp_reduce_sum<tpr>(tmp);
    }

    if (ct == 0 && row < nrows_x) {
        dst[row] = tmp;
    }
}

// fork: the tiered expert stacks at one column (build_lora_mm_id on a split projection). The expert of a slot lives in
// the plain stack or in the rich one; the stack that does not hold it has id -1 for the slot, a zero row. One launch
// reads the row from the stack that holds it, in the layout of mul_mat_vec_q_rows. With glu: gate and up of both
// stacks and the SwiGLU of the sums, i.e. MUL_MAT_ID x 4, ADD x 2 and GLU in one kernel.
// The arithmetic is that of the separate launches: each stack's row sum, lo + hi (0.0f for a skipped slot), SwiGLU.
// The ids of a stack come as the graph computed them, or (map given) as the routed expert ids with the map from expert
// to row of the stack: then the launch also stands for the lookup of the ids.
// A projection with one stack only (gate, up and SwiGLU of a MUL_MAT_ID pair) runs here too, without the rich stack.
// one 32-weight chunk of a row per thread
template <ggml_type type>
static constexpr bool mmvq_tier_chunk32 = ggml_cuda_type_traits<type>::qk * get_vdr_mmvq(type) == 32 * ggml_cuda_type_traits<type>::qi;

// seq (several tokens): a thread runs the chunks ct, ct + 32, ... of its row one after the other, the sum a thread of
// mul_mat_vec_q_moe makes (the kernel of the separate launches at more than one token)
template <ggml_type type_lo, ggml_type type_hi, int tpr, bool glu, bool seq = false>
__launch_bounds__(MMVQ_ROWS_NWARPS*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_tier(
        const void * up_lo_ptr, const void * up_hi_ptr, const void * gate_lo_ptr, const void * gate_hi_ptr,
        const void * vy_ptr, const int32_t * ids_lo_ptr, const int32_t * ids_hi_ptr, float * dst_ptr,
        const uint32_t ncols_x, const uint32_t nrows_x,
        const uint32_t stride_row_lo, const uint32_t stride_channel_lo,
        const uint32_t stride_row_hi, const uint32_t stride_channel_hi,
        const uint3 nchannels_y, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const float * map_lo_ptr, const float * map_hi_ptr, const uint32_t stride_map_lo, const uint32_t stride_map_hi,
        const uint32_t stride_col_y, const uint32_t stride_col_dst, const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT up_lo   = up_lo_ptr;
    const void    * GGML_CUDA_RESTRICT up_hi   = up_hi_ptr;
    const void    * GGML_CUDA_RESTRICT gate_lo = gate_lo_ptr;
    const void    * GGML_CUDA_RESTRICT gate_hi = gate_hi_ptr;
    const void    * GGML_CUDA_RESTRICT vy      = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids_lo  = ids_lo_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids_hi  = ids_hi_ptr;
    const float   * GGML_CUDA_RESTRICT map_lo  = map_lo_ptr;
    const float   * GGML_CUDA_RESTRICT map_hi  = map_hi_ptr;
    float         * GGML_CUDA_RESTRICT dst     = dst_ptr;

    // written for warps of 32 lanes. A build with wider warps makes the kernel as well, but the callers check the device
    // and do not launch it there.
    constexpr int warp_size = WARP_SIZE;
    if constexpr (ggml_cuda_get_physical_warp_size() != warp_size) {
        NO_DEVICE_CODE;
        return;
    }
    constexpr int nwarps = MMVQ_ROWS_NWARPS;
    constexpr int rows_per_cuda_block = nwarps*warp_size / tpr;
    static_assert(tpr == 16 || tpr == 32 || tpr == 64, "mul_mat_vec_q_tier: threads per row");
    static_assert(mmvq_tier_chunk32<type_lo> && mmvq_tier_chunk32<type_hi>, "mul_mat_vec_q_tier: 32 weights a thread");
    static_assert(!seq || tpr <= warp_size, "mul_mat_vec_q_tier: seq runs a row in one warp");

    constexpr int qk_lo  = ggml_cuda_type_traits<type_lo>::qk;
    constexpr int tpb_lo = ggml_cuda_type_traits<type_lo>::qi / get_vdr_mmvq(type_lo); // threads a block of weights
    constexpr int vdr_lo = get_vdr_mmvq(type_lo);
    constexpr int qk_hi  = ggml_cuda_type_traits<type_hi>::qk;
    constexpr int tpb_hi = ggml_cuda_type_traits<type_hi>::qi / get_vdr_mmvq(type_hi);
    constexpr int vdr_hi = get_vdr_mmvq(type_hi);

    constexpr vec_dot_q_cuda_t vec_dot_lo = get_vec_dot_q_cuda(type_lo);
    constexpr vec_dot_q_cuda_t vec_dot_hi = get_vec_dot_q_cuda(type_hi);

    const int tid = warp_size*threadIdx.y + threadIdx.x;
    const int p   = tid / tpr;
    const int ct  = tid % tpr;
    const uint32_t row = rows_per_cuda_block*blockIdx.x + p;

    // the host launches this only when a row is one pass of a thread group
    const int nchunks = ncols_x / 32;

    const uint32_t channel_dst = blockIdx.y;
    // a token a grid layer: the columns of the separate launches (mul_mat_vec_q_moe)
    const uint32_t col         = blockIdx.z;

    ggml_cuda_pdl_sync();
    // with a map, the ids are the routed expert ids and the row of the stack (or -1) is looked up here: the value the
    // GET_ROWS -> cast to I32 of the graph makes (get_rows_f32_cast_i32)
    const uint32_t slot      = col*ids_stride + channel_dst;
    const int32_t  id_lo     = map_lo ? (int32_t) map_lo[ids_lo[slot]*stride_map_lo] : ids_lo[slot];
    // no rich stack (up_hi null): every slot is in the plain one, the sums of the rich one stay 0.0f
    const int32_t  id_hi     = up_hi == nullptr ? -1 : map_hi ? (int32_t) map_hi[ids_hi[slot]*stride_map_hi] : ids_hi[slot];
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    dst += col*stride_col_dst + channel_dst*stride_channel_dst;

    const block_q8_1 * y = ((const block_q8_1 *) vy) + col*stride_col_y + channel_y*stride_channel_y;
    // the row slots past the matrix in the last block load its last row and write nothing
    const uint32_t row_ld = min(row, nrows_x - 1);

    float sum_up_lo = 0.0f;
    float sum_up_hi = 0.0f;
    [[maybe_unused]] float sum_gate_lo = 0.0f;
    [[maybe_unused]] float sum_gate_hi = 0.0f;

    // one chunk a thread, or (seq) every 32nd chunk from ct on
    const int c_end = seq ? nchunks : min(nchunks, ct + 1);
    if (id_lo >= 0) {
        for (int c = ct; c < c_end; c += 32) {
            const int kbx = c / tpb_lo;
            const int kqs = vdr_lo * (c % tpb_lo);
            const int kby = kbx * (qk_lo/QK8_1);
            const int off = id_lo*stride_channel_lo + row_ld*stride_row_lo + kbx;
            sum_up_lo += vec_dot_lo(up_lo, &y[kby], off, kqs);
            if constexpr (glu) {
                sum_gate_lo += vec_dot_lo(gate_lo, &y[kby], off, kqs);
            }
        }
    }
    if (id_hi >= 0) {
        for (int c = ct; c < c_end; c += 32) {
            const int kbx = c / tpb_hi;
            const int kqs = vdr_hi * (c % tpb_hi);
            const int kby = kbx * (qk_hi/QK8_1);
            const int off = id_hi*stride_channel_hi + row_ld*stride_row_hi + kbx;
            sum_up_hi += vec_dot_hi(up_hi, &y[kby], off, kqs);
            if constexpr (glu) {
                sum_gate_hi += vec_dot_hi(gate_hi, &y[kby], off, kqs);
            }
        }
    }

    if constexpr (tpr > warp_size) {
        // two warps a row: the second hands its partials to the first
        __shared__ float tmp_shared[nwarps/2][glu ? 4 : 2][warp_size];
        if (threadIdx.y & 1) {
            tmp_shared[threadIdx.y/2][0][threadIdx.x] = sum_up_lo;
            tmp_shared[threadIdx.y/2][1][threadIdx.x] = sum_up_hi;
            if constexpr (glu) {
                tmp_shared[threadIdx.y/2][2][threadIdx.x] = sum_gate_lo;
                tmp_shared[threadIdx.y/2][3][threadIdx.x] = sum_gate_hi;
            }
        }
        __syncthreads();
        if (threadIdx.y & 1) {
            return;
        }
        sum_up_lo += tmp_shared[threadIdx.y/2][0][threadIdx.x];
        sum_up_hi += tmp_shared[threadIdx.y/2][1][threadIdx.x];
        sum_up_lo = warp_reduce_sum<warp_size>(sum_up_lo);
        sum_up_hi = warp_reduce_sum<warp_size>(sum_up_hi);
        if constexpr (glu) {
            sum_gate_lo += tmp_shared[threadIdx.y/2][2][threadIdx.x];
            sum_gate_hi += tmp_shared[threadIdx.y/2][3][threadIdx.x];
            sum_gate_lo = warp_reduce_sum<warp_size>(sum_gate_lo);
            sum_gate_hi = warp_reduce_sum<warp_size>(sum_gate_hi);
        }
    } else {
        sum_up_lo = warp_reduce_sum<tpr>(sum_up_lo);
        sum_up_hi = warp_reduce_sum<tpr>(sum_up_hi);
        if constexpr (glu) {
            sum_gate_lo = warp_reduce_sum<tpr>(sum_gate_lo);
            sum_gate_hi = warp_reduce_sum<tpr>(sum_gate_hi);
        }
    }

    if (ct == 0 && row < nrows_x) {
        float result = sum_up_lo + sum_up_hi;
        if constexpr (glu) {
            result = ggml_cuda_op_silu_single(sum_gate_lo + sum_gate_hi) * result;
        }
        dst[row] = result;
    }
}

static bool mmvq_rows_layout_enabled() {
    static const bool enabled = getenv("GGML_CUDA_NO_MMVQ_ROWS") == nullptr;
    return enabled;
}

static bool mmvq_has_fusion(const ggml_cuda_mm_fusion_args_device & fusion) {
    return fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
           fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
}

template <ggml_type type>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream) {

    constexpr int rows_per_block = 2; // 2 gives best perf based on tuning
    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    const dim3 block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr));
    const dim3 block_dims(warp_size, ncols_dst);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

    const bool has_fusion = mmvq_has_fusion(fusion);

    const auto launch = [&](auto kernel, auto * dst_d) {
        ggml_cuda_kernel_launch(kernel, launch_params,
            vx, vy, ids, fusion, dst_d, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
    };

    switch (type_dst) {
        case GGML_TYPE_F32:
            if (has_fusion) {
                launch(mul_mat_vec_q_moe<type, rows_per_block, true,  GGML_TYPE_F32>, (float *) dst);
            } else {
                launch(mul_mat_vec_q_moe<type, rows_per_block, false, GGML_TYPE_F32>, (float *) dst);
            }
            break;
        case GGML_TYPE_BF16:
            if (has_fusion) {
                launch(mul_mat_vec_q_moe<type, rows_per_block, true,  GGML_TYPE_BF16>, (nv_bfloat16 *) dst);
            } else {
                launch(mul_mat_vec_q_moe<type, rows_per_block, false, GGML_TYPE_BF16>, (nv_bfloat16 *) dst);
            }
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// Whether a row is short enough for the rows of small_k: one pass of the block at most.
// fork: the packed N-level types take small_k only below a full pass, the bound their crossovers were measured with.
static bool mmvq_row_is_short(const ggml_type type, const int blocks_per_row_x, const int blocks_per_pass) {
    switch (type) {
        case GGML_TYPE_T3_1:
        case GGML_TYPE_T3_2:
        case GGML_TYPE_T3_3:
        case GGML_TYPE_T3_4:
        case GGML_TYPE_T3_7:
        case GGML_TYPE_U9_1:
        case GGML_TYPE_U9_2:
        case GGML_TYPE_U27_1:
        case GGML_TYPE_C3_1:
        case GGML_TYPE_C5_1:
        case GGML_TYPE_C9_1:
        case GGML_TYPE_C27_1:
        case GGML_TYPE_U27_2:
        case GGML_TYPE_U81_1:
        case GGML_TYPE_P5_0:
        case GGML_TYPE_P5_1:
        case GGML_TYPE_P5_2:
        case GGML_TYPE_P5_4:
            return blocks_per_row_x < blocks_per_pass;
        default:
            return blocks_per_row_x <= blocks_per_pass;
    }
}

// The small_k and halve_iters flags of the ncols_dst == 1 kernel, halve_iters not yet masked by can_halve_iters.
template <ggml_type type>
static std::pair<bool, bool> mmvq_flags_ncols_dst_1(const int cc, const mmvq_parameter_table_id table_id, const int warp_size, const int ncols_x,
        const bool has_ids) {
    // How the K loop divides up at the baseline block width, both decisions below use these.
    constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
    constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr                   = get_vdr_mmvq(type);
    const int     blocks_per_row_x      = ncols_x / qk;
    const int     blocks_per_iter_1warp = vdr * warp_size / qi;

    const auto should_use_small_k = [&] {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration.
        const int  nwarps = calc_nwarps(type, 1, table_id);
        bool       use    = nwarps > 1 && mmvq_row_is_short(type, blocks_per_row_x, nwarps * blocks_per_iter_1warp);

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if (std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end() ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                GGML_CUDA_CC_IS_RDNA(cc)) {
            use = false;
        }

        return use;
    };

    // Whether doubling nwarps pays off on the ncols_dst == 1 path, where K sets the K loop trip count.
    const auto should_halve_iters = [&] {
        if (table_id != MMVQ_PARAMETERS_GB10) {
            return false;
        }

        // Expert rows are gathered per token, so a wider block adds reduction work without reuse.
        if (has_ids) {
            return false;
        }

        const int blocks_per_iter = calc_nwarps(type, 1, table_id) * blocks_per_iter_1warp;
        const int iters           = (blocks_per_row_x + blocks_per_iter - 1) /  blocks_per_iter;
        const int iters_wide      = (blocks_per_row_x + blocks_per_iter * 2 - 1) / (blocks_per_iter * 2);

        // An odd trip count leaves half the wider block idle for its last iteration, that tail is
        // only affordable once the loop is long enough to dilute it to an eighth of the work (observation).
        const int idle = iters_wide * 2 - iters;

        return idle * 8 <= iters_wide * 2;
    };

    const bool small_k = should_use_small_k();
    return {small_k, !small_k && should_halve_iters()};
}

template <ggml_type type>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const int nrows_x, const int ncols_dst, const int nrows_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    GGML_ASSERT(ncols_dst <= (ids ? MMVQ_MMID_MAX_TOKENS : MMVQ_MAX_BATCH_SIZE));

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_ids    = ids != nullptr;
    // fork: with several columns the kernels take the scales of a coded weight's rows, and nothing else, without the fusion's code
    const bool row_scales = ggml_cuda_is_coded(type) && ncols_dst > 1 && fusion.x_scale != nullptr;
    const bool has_fusion = mmvq_has_fusion(fusion) && !row_scales;

    // fork: the rows layout (mul_mat_vec_q_rows) writes F32 results and takes no fusion
    if constexpr (mmvq_rows_layout(type)) {
        constexpr int qk              = ggml_cuda_type_traits<type>::qk;
        constexpr int qi              = ggml_cuda_type_traits<type>::qi;
        constexpr int vdr             = get_vdr_mmvq(type);
        const int     threads_per_row = ncols_x / qk * (qi / vdr);
        const bool    rows_ok         = type_dst == GGML_TYPE_F32 && !has_fusion && table_id == MMVQ_PARAMETERS_GENERIC && warp_size == 32 &&
            mmvq_rows_layout_enabled();

        // several tokens with ids, when a row is one pass of one warp: the sum of a row is the one a warp of
        // mul_mat_vec_q_moe makes. The tokens are the samples of the grid.
        static const bool rows_moe = getenv("GGML_CUDA_NO_MMVQ_ROWS_MOE") == nullptr;
        if (has_ids && ncols_dst > 1 && rows_ok && rows_moe && threads_per_row <= 32 && nsamples_dst == 1) {
            const auto launch_rows = [&](auto tpr_tag) {
                constexpr int c_tpr = decltype(tpr_tag)::value;
                constexpr int rpb   = MMVQ_ROWS_NWARPS*32 / c_tpr;
                const dim3 block_nums((nrows_x + rpb - 1) / rpb, nchannels_dst, ncols_dst);
                const dim3 block_dims(warp_size, MMVQ_ROWS_NWARPS, 1);
                const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
                ggml_cuda_kernel_launch(mul_mat_vec_q_rows<type, c_tpr, 0>, launch_params,
                    vx, vy, ids, (float *) dst, (uint32_t) ncols_x, (uint32_t) nrows_x, nchannels_y_fd, (uint32_t) stride_row_x,
                    channel_ratio_fd, (uint32_t) stride_channel_x, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                    init_fastdiv_values(1), (uint32_t) 0, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                    (uint32_t) ids_stride, (uint32_t) 0, (uint32_t) 0);
            };
            if (threads_per_row <= 16) {
                launch_rows(std::integral_constant<int, 16>{});
            } else {
                launch_rows(std::integral_constant<int, 32>{});
            }
            return;
        }

        const auto launch_rows = [&](auto tpr_tag, auto fold_tag, auto cols_tag) {
            constexpr int c_tpr  = decltype(tpr_tag)::value;
            constexpr int c_fold = decltype(fold_tag)::value;
            constexpr int c_cols = decltype(cols_tag)::value;
            constexpr int rpb    = MMVQ_ROWS_NWARPS*32 / (c_tpr >> c_fold);
            const dim3 block_nums((nrows_x + rpb - 1) / rpb, nchannels_dst, nsamples_dst);
            const dim3 block_dims(warp_size, MMVQ_ROWS_NWARPS, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q_rows<type, c_tpr, c_fold, c_cols>, launch_params,
                vx, vy, ids, (float *) dst, (uint32_t) ncols_x, (uint32_t) nrows_x, nchannels_y_fd, (uint32_t) stride_row_x,
                channel_ratio_fd, (uint32_t) stride_channel_x, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                sample_ratio_fd, (uint32_t) stride_sample_x, (uint32_t) stride_sample_y, (uint32_t) stride_sample_dst,
                (uint32_t) 0, (uint32_t) (c_cols > 1 ? stride_col_y : 0), (uint32_t) (c_cols > 1 ? stride_col_dst : 0));
        };

        // 2 to 4 columns of a type with a costly decode: a chunk decoded once for the columns
        if constexpr (mmvq_rows_cols(type)) {
            if (ncols_dst >= 2 && ncols_dst <= MMVQ_ROWS_MAX_COLS && !has_ids && nsamples_dst == 1 && rows_ok && threads_per_row <= 64 &&
                    calc_nwarps(type, ncols_dst, table_id) == MMVQ_ROWS_NWARPS && mmvq_rows_cols_enabled()) {
                const auto launch_cols = [&](auto tpr_tag, auto fold_tag) {
                    switch (ncols_dst) {
                        case 2:  launch_rows(tpr_tag, fold_tag, std::integral_constant<int, 2>{}); break;
                        case 3:  launch_rows(tpr_tag, fold_tag, std::integral_constant<int, 3>{}); break;
                        default: launch_rows(tpr_tag, fold_tag, std::integral_constant<int, 4>{}); break;
                    }
                };
                static const bool fold64 = getenv("GGML_CUDA_MMVQ_ROWS_COLS_NO_FOLD") == nullptr;
                if (threads_per_row <= 16) {
                    launch_cols(std::integral_constant<int, 16>{}, std::integral_constant<int, 0>{});
                } else if (threads_per_row <= 32) {
                    launch_cols(std::integral_constant<int, 32>{}, std::integral_constant<int, 0>{});
                } else if (fold64) {
                    launch_cols(std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{});
                } else {
                    launch_cols(std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});
                }
                return;
            }
        }

        // one column: rows side by side when a row fits 64 threads
        if (ncols_dst == 1 && rows_ok && threads_per_row <= 64) {
            const std::integral_constant<int, 1> one_col;
            // every type of mmvq_rows_layout has at most 16 threads a block of weights (asserted in the kernel)
            if (threads_per_row <= 16) {
                switch (mmvq_rows_fold(16)) {
                    case 1:  launch_rows(std::integral_constant<int, 16>{}, std::integral_constant<int, 1>{}, one_col); break;
                    default: launch_rows(std::integral_constant<int, 16>{}, std::integral_constant<int, 0>{}, one_col); break;
                }
            } else if (threads_per_row <= 32) {
                switch (mmvq_rows_fold(32)) {
                    case 1:  launch_rows(std::integral_constant<int, 32>{}, std::integral_constant<int, 1>{}, one_col); break;
                    case 2:  launch_rows(std::integral_constant<int, 32>{}, std::integral_constant<int, 2>{}, one_col); break;
                    default: launch_rows(std::integral_constant<int, 32>{}, std::integral_constant<int, 0>{}, one_col); break;
                }
            } else {
                switch (mmvq_rows_fold(64)) {
                    case 1:  launch_rows(std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{}, one_col); break;
                    case 2:  launch_rows(std::integral_constant<int, 64>{}, std::integral_constant<int, 2>{}, one_col); break;
                    case 3:  launch_rows(std::integral_constant<int, 64>{}, std::integral_constant<int, 3>{}, one_col); break;
                    default: launch_rows(std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{}, one_col); break;
                }
            }
            return;
        }
    }

    if (has_ids && ncols_dst > 1) {
        // fork: more tokens than a block of the MoE kernel holds (ggml_cuda_mmvq_mmid_max_tokens): even groups, each a
        // launch over its tokens' ids, q8_1 columns and output columns. No fusion takes this many tokens.
        const int group = get_mmvq_mmid_max_batch(type, cc);
        if (ncols_dst > group) {
            GGML_ASSERT(!has_fusion);
            const int ngroups = (ncols_dst + group - 1) / group;
            const int per     = (ncols_dst + ngroups - 1) / ngroups;
            for (int t0 = 0; t0 < ncols_dst; t0 += per) {
                mul_mat_vec_q_moe_launch<type>(
                    vx, (const block_q8_1 *) vy + (int64_t) t0*stride_col_y, ids + (int64_t) t0*ids_stride, fusion,
                    (char *) dst + (int64_t) t0*stride_col_dst*ggml_type_size(type_dst), type_dst, ncols_x, nchannels_y_fd, nrows_x,
                    stride_row_x, stride_col_y, stride_col_dst,
                    stride_channel_x, stride_channel_y, stride_channel_dst,
                    std::min(per, ncols_dst - t0), ids_stride, warp_size, nchannels_dst, stream);
            }
            return;
        }
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        mul_mat_vec_q_moe_launch<type>(
            vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst, stream);
        return;
    }

    GGML_ASSERT((ncols_dst == 1 || !has_fusion) && "fusion only supported for ncols_dst=1");

    // fork: 2 to 4 columns of a small matrix: a block a column (see mul_mat_vec_q, split). H100, 260 x 8192 Q8_0 at two
    // columns: 5.5 us as 130 blocks of two rows and two columns, 2.9 us at one column.
    {
        static const char * split_env = getenv("GGML_CUDA_MMVQ_SPLIT_COLS");
        static const int    split_max = split_env != nullptr ? atoi(split_env) : 1024;
        const int nwarps_1 = calc_nwarps(type, 1, table_id);
        if (ncols_dst >= 2 && ncols_dst <= 4 && !has_ids && nsamples_dst == 1 && !has_fusion &&
                table_id == MMVQ_PARAMETERS_GENERIC && (int64_t) nrows_x*ncols_dst*nchannels_dst <= split_max &&
                nwarps_1 == calc_nwarps(type, ncols_dst, table_id)) {
            const int  rpb_1 = calc_rows_per_block(type, 1, table_id, /*small_k =*/ false, nwarps_1);
            const dim3 block_nums((int64_t(nrows_x) + rpb_1 - 1) / rpb_1, nchannels_dst, ncols_dst);
            const dim3 block_dims(warp_size, nwarps_1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q<type, 1, false, false, false, true>, launch_params,
                vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
        }
    }

    // Avoid compiling a second GB10 kernel for types whose block width does not change.
    static constexpr bool can_halve_iters =
        calc_nwarps(type, 1, MMVQ_PARAMETERS_GB10, false, true) != calc_nwarps(type, 1, MMVQ_PARAMETERS_GB10);
    const auto flags = ncols_dst == 1 ? mmvq_flags_ncols_dst_1<type>(cc, table_id, warp_size, ncols_x, has_ids) : std::pair<bool, bool>{};
    const bool small_k     = flags.first;
    const bool halve_iters = can_halve_iters && flags.second;

    const int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    const int rpb    = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    const bool shared_expert = ncols_dst == 1 && fusion.shared_up != nullptr;
    const dim3 block_nums((int64_t(nrows_x) + rpb - 1) / rpb, nchannels_dst + shared_expert, nsamples_dst);
    const dim3 block_dims(warp_size, nwarps);
    const ggml_cuda_kernel_launch_params launch_params(block_nums, block_dims, 0, stream);

    const auto launch = [&](auto kernel) {
        ggml_cuda_kernel_launch(kernel, launch_params,
            vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
            channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
            sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
    };

    if (ncols_dst == 1) {
        const auto launch_single = [&](auto fusion_tag) {
            constexpr bool fused = decltype(fusion_tag)::value;
            if (small_k) {
                launch(mul_mat_vec_q<type, 1, fused, true>);
            } else if (halve_iters) {
                launch(mul_mat_vec_q<type, 1, fused, false, can_halve_iters>);
            } else {
                launch(mul_mat_vec_q<type, 1, fused>);
            }
        };
        if (has_fusion) {
            launch_single(std::true_type{});
        } else {
            launch_single(std::false_type{});
        }
        return;
    }

    switch (ncols_dst) {
        case 2: launch(mul_mat_vec_q<type, 2, false>); break;
        case 3: launch(mul_mat_vec_q<type, 3, false>); break;
        case 4: launch(mul_mat_vec_q<type, 4, false>); break;
        case 5: launch(mul_mat_vec_q<type, 5, false>); break;
        case 6: launch(mul_mat_vec_q<type, 6, false>); break;
        case 7: launch(mul_mat_vec_q<type, 7, false>); break;
        case 8: launch(mul_mat_vec_q<type, 8, false>); break;
        default:
            GGML_ABORT("fatal error");
    }
}

static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const int nrows_x, const int ncols_dst, const int nrows_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_TQ1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_TQ1_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_TQ2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_TQ2_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_T3_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_T3_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_T3_2:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_T3_2>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_T3_3:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_T3_3>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_T3_4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_T3_4>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_T3_7:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_T3_7>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_U9_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_U9_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_U9_2:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_U9_2>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_C3_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_C3_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_C5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_C5_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_C9_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_C9_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_C27_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_C27_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_U27_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_U27_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_U27_2:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_U27_2>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_U81_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_U81_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_P5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_P5_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_P5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_P5_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_P5_2:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_P5_2>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_P5_4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_P5_4>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// [TAG_CONVERT_SCRATCH] the q8_1 rows of src1 for MMVQ: the ones its producer or an earlier matvec wrote (the q8_1 cache,
// the convert scratch), else src1 quantized here (and kept in the cache for the next matvec of src1, on a stream in graph
// order only: the streams of a concurrent event are not ordered)
static const void * mmvq_get_src1_q8_1(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_cuda_pool_alloc<char> & src1_q8_1, cudaStream_t stream) {
    const int64_t ncols_y     = src1->ne[1]*src1->ne[2]*src1->ne[3];
    const bool    y_cacheable = ggml_cuda_q8_1_cache_enabled() && src1->type == GGML_TYPE_F32 && ggml_is_contiguous(src1);
    if (y_cacheable) {
        if (const void * src1_q8_1_d = ctx.q8_1_cache.find(src1->data, src1->ne[0], ncols_y)) {
            return src1_q8_1_d;
        }
    }
    if (const void * src1_q8_1_d = ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1)) {
        return src1_q8_1_d;
    }
    const size_t  ts_src1     = ggml_type_size(src1->type);
    const int64_t ne10_padded = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
    void * dst = nullptr;
    if (y_cacheable && ctx.stream_in_order()) {
        dst = ctx.q8_1_cache.add(src1->data, ggml_nbytes(src1), src1->ne[0], ncols_y, /*produced=*/false);
    }
    if (dst == nullptr) {
        dst = src1_q8_1.alloc(ncols_y*ne10_padded * sizeof(block_q8_1)/QK8_1);
    }
    quantize_row_q8_1_cuda(src1->data, src1->type, dst, src1->ne[0], src1->nb[1] / ts_src1, src1->nb[2] / ts_src1, src1->nb[3] / ts_src1,
        ne10_padded, src1->ne[1], src1->ne[2], src1->ne[3], stream);
    return dst;
}

// Grouped MMVQ is only used on NVIDIA GPUs, see ggml_cuda_mul_mat_vec_q_group_supported.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

template <ggml_type type, int c_ncols_dst, bool small_k = false>
static void mul_mat_vec_q_group_launch(
        mmvq_group_args args, const void * vy, const int ncols_x, const int stride_col_y,
        const int warp_size, const mmvq_parameter_table_id table_id, cudaStream_t stream) {
    const int nwarps = calc_nwarps(type, c_ncols_dst, table_id, small_k);
    const int rpb    = calc_rows_per_block(type, c_ncols_dst, table_id, small_k, nwarps);
    uint32_t nblocks = 0;
    for (int m = 0; m < args.n; ++m) {
        nblocks += (args.stride_col_dst[m] + rpb - 1) / rpb;
        args.block_end[m] = nblocks;
    }

    const dim3 block_nums(nblocks, 1, 1);
    const dim3 block_dims(warp_size, nwarps);
    const ggml_cuda_kernel_launch_params launch_params(block_nums, block_dims, 0, stream);
    // x, dst and their strides come from args, a group has no ids, fusion, channels or samples
    const uint3 one = init_fastdiv_values(1);
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, false, false, mmvq_group_args>, launch_params,
        nullptr, vy, nullptr, ggml_cuda_mm_fusion_args_device{}, nullptr, GGML_TYPE_F32, (uint32_t) ncols_x, 0u, one, 0u, (uint32_t) stride_col_y, 0u,
        one, 0u, 0u, 0u, one, 0u, 0u, 0u, 0u, args);
}

template <ggml_type type>
static void mul_mat_vec_q_group_switch_ncols_dst(
        const mmvq_group_args & args, const void * vy, const int ncols_x, const int ncols_dst, const int stride_col_y,
        cudaStream_t stream) {
    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);

    const int                     device    = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int                     warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    static_assert(MMVQ_MAX_GROUP_BATCH_SIZE <= 4, "the switch below handles 1 to 4 src1 columns");
    switch (ncols_dst) {
        case 1:
            // small_k as each MUL_MAT alone gets it, so the outputs match the ungrouped launch; halve_iters needs the cc 12.1 table, which groups never get
            if (mmvq_flags_ncols_dst_1<type>(cc, table_id, warp_size, ncols_x, /*has_ids =*/ false).first) {
                mul_mat_vec_q_group_launch<type, 1, true>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream);
            } else {
                mul_mat_vec_q_group_launch<type, 1>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream);
            }
            break;
        case 2: mul_mat_vec_q_group_launch<type, 2>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream); break;
        case 3: mul_mat_vec_q_group_launch<type, 3>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream); break;
        case 4: mul_mat_vec_q_group_launch<type, 4>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream); break;
        default: GGML_ABORT("fatal error");
    }
}

// Calls f with type as an std::integral_constant if MMVQ groups support it, returns whether they do.
template <typename F>
static bool mul_mat_vec_q_group_switch_type(const ggml_type type, const F & f) {
    switch (type) {
        case GGML_TYPE_Q4_0:    f(std::integral_constant<ggml_type, GGML_TYPE_Q4_0>{});    return true;
        case GGML_TYPE_Q8_0:    f(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});    return true;
        case GGML_TYPE_MXFP4:   f(std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{});   return true;
        case GGML_TYPE_Q2_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q2_K>{});    return true;
        case GGML_TYPE_Q3_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{});    return true;
        case GGML_TYPE_Q4_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});    return true;
        case GGML_TYPE_Q5_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{});    return true;
        case GGML_TYPE_Q6_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{});    return true;
        case GGML_TYPE_IQ2_XXS: f(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XXS>{}); return true;
        case GGML_TYPE_IQ2_XS:  f(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XS>{});  return true;
        case GGML_TYPE_IQ3_XXS: f(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{}); return true;
        case GGML_TYPE_IQ4_NL:  f(std::integral_constant<ggml_type, GGML_TYPE_IQ4_NL>{});  return true;
        case GGML_TYPE_IQ4_XS:  f(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{});  return true;
        case GGML_TYPE_IQ3_S:   f(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{});   return true;
        // a subset of weight types to limit compile time, the others run each MUL_MAT alone; not NVFP4: its MUL_MATs always carry a scale in src[2], which groups do not take
        default:                return false;
    }
}

bool ggml_cuda_mul_mat_vec_q_group_supports_type(const ggml_type type) {
    return mul_mat_vec_q_group_switch_type(type, [](auto) {});
}

void ggml_cuda_mul_mat_vec_q_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, const int n) {
    GGML_ASSERT(n >= 1 && n <= MMVQ_MAX_GROUP_SIZE);

    const ggml_tensor * src1 = dsts[0]->src[1];
    const int64_t       ne10 = src1->ne[0];
    const int64_t       ne11 = src1->ne[1];
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && ggml_is_contiguous(src1));
    GGML_ASSERT(ne11 <= MMVQ_MAX_GROUP_BATCH_SIZE && src1->ne[2] == 1 && src1->ne[3] == 1);

    for (int i = 0; i < n; ++i) {
        const ggml_tensor * src0 = dsts[i]->src[0];
        GGML_ASSERT(dsts[i]->src[1] == src1 && ggml_is_matrix(src0) && src0->nb[0] == ggml_type_size(src0->type));
        // the weight padding is not cleared here, see ggml_cuda_mul_mat_vec_q
        GGML_ASSERT(ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        GGML_ASSERT(dsts[i]->type == GGML_TYPE_F32 && ggml_is_contiguous(dsts[i]) && dsts[i]->ne[0] == src0->ne[1]);
    }

    cudaStream_t stream = ctx.stream();

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    const void * src1_q8_1_d = mmvq_get_src1_q8_1(ctx, src1, src1_q8_1, stream);

    // one launch per weight type, in the order of first appearance
    bool done[MMVQ_MAX_GROUP_SIZE] = {};
    for (int i = 0; i < n; ++i) {
        if (done[i]) {
            continue;
        }
        const ggml_type type = dsts[i]->src[0]->type;

        mmvq_group_args args = {};
        for (int j = i; j < n; ++j) {
            const ggml_tensor * src0 = dsts[j]->src[0];
            if (done[j] || src0->type != type) {
                continue;
            }
            args.x[args.n]              = src0->data;
            args.dst[args.n]            = (float *) dsts[j]->data;
            args.stride_row_x[args.n]   = src0->nb[1] / ggml_type_size(type);
            args.stride_col_dst[args.n] = dsts[j]->ne[0];
            args.n++;
            done[j] = true;
        }

        const bool supported = mul_mat_vec_q_group_switch_type(type, [&](auto type_tag) {
            mul_mat_vec_q_group_switch_ncols_dst<decltype(type_tag)::value>(args, src1_q8_1_d, ne10, ne11, ne10_padded/QK8_1, stream);
        });
        GGML_ASSERT(supported);
    }
}

#else // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

void ggml_cuda_mul_mat_vec_q_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, const int n) {
    GGML_UNUSED_VARS(ctx, dsts, n);
    GGML_ABORT("MMVQ groups are not supported on HIP and MUSA");
}

bool ggml_cuda_mul_mat_vec_q_group_supports_type(const ggml_type type) {
    GGML_UNUSED(type);
    return false;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// ---- tiered expert stacks (see mul_mat_vec_q_tier)

template <ggml_type type_lo, ggml_type type_hi>
static void mul_mat_vec_q_tier_launch(
        const void * up_lo, const void * up_hi, const void * gate_lo, const void * gate_hi,
        const void * vy, const int32_t * ids_lo, const int32_t * ids_hi, float * dst,
        const int64_t ncols_x, const int64_t nrows_x, const int64_t nchannels_dst,
        const int64_t stride_row_lo, const int64_t stride_channel_lo, const int64_t stride_row_hi, const int64_t stride_channel_hi,
        const int64_t nchannels_y, const int64_t stride_channel_y, const int64_t stride_channel_dst,
        const float * map_lo, const float * map_hi, const int64_t stride_map_lo, const int64_t stride_map_hi,
        const int64_t ncols_dst, const int64_t stride_col_y, const int64_t stride_col_dst, const int64_t ids_stride, cudaStream_t stream) {
    const uint3 nchannels_y_fd = init_fastdiv_values(nchannels_y);
    const bool  glu            = gate_lo != nullptr;
    const int   nchunks        = ncols_x / 32;

    const auto launch = [&](auto tpr_tag, auto glu_tag, auto seq_tag) {
        constexpr int  c_tpr = decltype(tpr_tag)::value;
        constexpr bool c_glu = decltype(glu_tag)::value;
        constexpr bool c_seq = decltype(seq_tag)::value;
        constexpr int  rpb   = MMVQ_ROWS_NWARPS*32 / c_tpr;
        const dim3 block_nums((nrows_x + rpb - 1) / rpb, nchannels_dst, ncols_dst);
        const dim3 block_dims(32, MMVQ_ROWS_NWARPS, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        ggml_cuda_kernel_launch(mul_mat_vec_q_tier<type_lo, type_hi, c_tpr, c_glu, c_seq>, launch_params,
            up_lo, up_hi, gate_lo, gate_hi, vy, ids_lo, ids_hi, dst, (uint32_t) ncols_x, (uint32_t) nrows_x,
            (uint32_t) stride_row_lo, (uint32_t) stride_channel_lo, (uint32_t) stride_row_hi, (uint32_t) stride_channel_hi,
            nchannels_y_fd, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
            map_lo, map_hi, (uint32_t) stride_map_lo, (uint32_t) stride_map_hi,
            (uint32_t) stride_col_y, (uint32_t) stride_col_dst, (uint32_t) ids_stride);
    };

    if (ncols_dst > 1) {
        // several tokens: the sums of mul_mat_vec_q_moe, a row in one warp
        if (nchunks <= 16) {
            glu ? launch(std::integral_constant<int, 16>{}, std::true_type{}, std::true_type{})
                : launch(std::integral_constant<int, 16>{}, std::false_type{}, std::true_type{});
        } else {
            glu ? launch(std::integral_constant<int, 32>{}, std::true_type{}, std::true_type{})
                : launch(std::integral_constant<int, 32>{}, std::false_type{}, std::true_type{});
        }
    } else if (nchunks <= 16) {
        glu ? launch(std::integral_constant<int, 16>{}, std::true_type{}, std::false_type{})
            : launch(std::integral_constant<int, 16>{}, std::false_type{}, std::false_type{});
    } else if (nchunks <= 32) {
        glu ? launch(std::integral_constant<int, 32>{}, std::true_type{}, std::false_type{})
            : launch(std::integral_constant<int, 32>{}, std::false_type{}, std::false_type{});
    } else {
        glu ? launch(std::integral_constant<int, 64>{}, std::true_type{}, std::false_type{})
            : launch(std::integral_constant<int, 64>{}, std::false_type{}, std::false_type{});
    }
}

// ---- fork: tiered expert stacks in the generic layout (one token; a T3_3 or Q2_0 plain stack beside a P5_0 rich one)
//
// The separate launches: MUL_MAT_ID (plain) + MUL_MAT_ID (rich) + ADD [and the same for the gate + GLU], each MUL_MAT_ID
// the generic mul_mat_vec_q of its type at one column (small_k as that launch chooses it). Here one launch with that
// kernel's grid and block: a CUDA block runs the slot's expert from the stack that holds it (the other stack's id is -1,
// its rows 0.0f, and x + 0.0f is x) with the type's chunk order, partial sums and reductions, so a slot's sum is the sum
// of its separate launch; with the gate, the GLU op's value silu(gate) * up. Both types must give the generic kernel the
// same warps and rows a block (static_assert), which makes the grid and the reductions those of either launch.
template <ggml_type type, int nwarps, int rows_per_cuda_block, bool glu>
static __device__ __forceinline__ void mmvq_tier_gen_sums(
        const void * GGML_CUDA_RESTRICT vx, const void * GGML_CUDA_RESTRICT vgate, const block_q8_1 * GGML_CUDA_RESTRICT y,
        const int ncols_x, const int kbx_offset, const int * row_offset_x,
        float (&tmp)[rows_per_cuda_block], float (&tmp_gate)[rows_per_cuda_block]) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    // mul_mat_vec_q's K loop at one column
    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (tid % (qi/vdr));
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + row_offset_x[i] + kbx, kqs);
            if constexpr (glu) {
                tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + row_offset_x[i] + kbx, kqs);
            }
        }
    }
}

template <ggml_type type_lo, ggml_type type_hi, bool glu, bool small_k>
__launch_bounds__(calc_nwarps(type_lo, 1, get_device_table_id(), small_k)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_tier_gen(
        const void * up_lo_ptr, const void * up_hi_ptr, const void * gate_lo_ptr, const void * gate_hi_ptr,
        const void * vy_ptr, const int32_t * ids_lo_ptr, const int32_t * ids_hi_ptr, float * dst_ptr,
        const uint32_t ncols_x, const uint32_t nrows_x,
        const uint32_t stride_row_lo, const uint32_t stride_channel_lo,
        const uint32_t stride_row_hi, const uint32_t stride_channel_hi,
        const uint3 nchannels_y, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const float * map_lo_ptr, const float * map_hi_ptr, const uint32_t stride_map_lo, const uint32_t stride_map_hi) {
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = calc_nwarps(type_lo, 1, table_id, small_k);
    constexpr int rows_per_cuda_block = calc_rows_per_block(type_lo, 1, table_id, small_k, nwarps);
    static_assert(nwarps == calc_nwarps(type_hi, 1, table_id, small_k), "mul_mat_vec_q_tier_gen: warps of the two types");
    static_assert(rows_per_cuda_block == calc_rows_per_block(type_hi, 1, table_id, small_k, nwarps),
        "mul_mat_vec_q_tier_gen: rows a block of the two types");
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    const int      row0        = rows_per_cuda_block*blockIdx.x;
    const uint32_t channel_dst = blockIdx.y;

    ggml_cuda_pdl_sync();
    // with a map, the ids are the routed expert ids and the row of each stack (or -1) is looked up here (the value the
    // graph's GET_ROWS -> cast to I32 makes)
    const int32_t row_lo = map_lo_ptr ? (int32_t) map_lo_ptr[ids_lo_ptr[channel_dst]*stride_map_lo] : ids_lo_ptr[channel_dst];
    const int32_t row_hi = map_hi_ptr ? (int32_t) map_hi_ptr[ids_hi_ptr[channel_dst]*stride_map_hi] : ids_hi_ptr[channel_dst];
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);
    float * dst = dst_ptr + channel_dst*stride_channel_dst + row0;

    if (row_lo < 0 && row_hi < 0) {
        // in neither stack (not a routed slot of a well-formed tier map): the zero row of a skipped slot
        if (threadIdx.y == 0 && threadIdx.x < rows_per_cuda_block &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            dst[threadIdx.x] = 0.0f;
        }
        return;
    }

    const block_q8_1 * y = ((const block_q8_1 *) vy_ptr) + channel_y*stride_channel_y;

    float tmp[rows_per_cuda_block]      = {0.0f};
    float tmp_gate[rows_per_cuda_block] = {0.0f};
    int   row_offset_x[rows_per_cuda_block];
    if (row_lo >= 0) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            row_offset_x[i] = (rows_per_cuda_block == 1 ? 0 : min(i, int(nrows_x) - 1 - row0)) * int(stride_row_lo);
        }
        mmvq_tier_gen_sums<type_lo, nwarps, rows_per_cuda_block, glu>(up_lo_ptr, gate_lo_ptr, y, ncols_x,
            row_lo*stride_channel_lo + row0*stride_row_lo, row_offset_x, tmp, tmp_gate);
    } else {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            row_offset_x[i] = (rows_per_cuda_block == 1 ? 0 : min(i, int(nrows_x) - 1 - row0)) * int(stride_row_hi);
        }
        mmvq_tier_gen_sums<type_hi, nwarps, rows_per_cuda_block, glu>(up_hi_ptr, gate_hi_ptr, y, ncols_x,
            row_hi*stride_channel_hi + row0*stride_row_hi, row_offset_x, tmp, tmp_gate);
    }

    // mul_mat_vec_q's reductions: the other warps' partials through shared memory onto warp 0, then the warp sum
    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][rows_per_cuda_block][warp_size];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(glu && (nwarps-1 > 0)) ? nwarps-1 : 1][rows_per_cuda_block][warp_size];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            tmp_shared[threadIdx.y-1][i][threadIdx.x] = tmp[i];
            if constexpr (glu) {
                tmp_shared_gate[threadIdx.y-1][i][threadIdx.x] = tmp_gate[i];
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

#pragma unroll
    for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
        for (int l = 0; l < nwarps-1; ++l) {
            tmp[i] += tmp_shared[l][i][threadIdx.x];
            if constexpr (glu) {
                tmp_gate[i] += tmp_shared_gate[l][i][threadIdx.x];
            }
        }
        tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (glu) {
            tmp_gate[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[i]) : warp_reduce_sum<warp_size>(tmp_gate[i]);
        }
        if (threadIdx.x == i && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < nrows_x)) {
            if constexpr (glu) {
                // the GLU op's expression (unary_gated_op_kernel with op_silu: op(gate) * up)
                dst[i] = ggml_cuda_op_silu_single(tmp_gate[i]) * tmp[i];
            } else {
                dst[i] = tmp[i];
            }
        }
    }
}

// the generic launch's small_k decision at one column (mmvq_flags_ncols_dst_1: should_use_small_k for these
// types, which none of its exception lists name)
static bool mmvq_tier_gen_small_k(const ggml_type type, const int64_t ncols_x, const mmvq_parameter_table_id table_id,
        const int warp_size) {
    const int qk  = ggml_cuda_unit_qk(type);
    int qi  = 0;
    int vdr = 0;
    switch (type) {
        case GGML_TYPE_Q2_0: qi = QI2_0;   vdr = VDR_Q2_0_Q8_1_MMVQ; break;
        case GGML_TYPE_T3_3: qi = QI_T3_3; vdr = VDR_T3_3_Q8_1_MMVQ; break;
        case GGML_TYPE_T3_7: qi = QI_T3_3; vdr = VDR_T3_7_Q8_1_MMVQ; break;
        case GGML_TYPE_P5_0: qi = QI_P5_0; vdr = VDR_P5_0_Q8_1_MMVQ; break;
        case GGML_TYPE_P5_2: qi = QI_P5_2; vdr = VDR_P5_2_Q8_1_MMVQ; break;
        case GGML_TYPE_P5_4: qi = QI_P5_2; vdr = VDR_P5_4_Q8_1_MMVQ; break;
        default: GGML_ABORT("mmvq_tier_gen_small_k: type %s is not a tier path type", ggml_type_name(type));
    }
    const int nwarps = calc_nwarps(type, 1, table_id);
    return nwarps > 1 && mmvq_row_is_short(type, ncols_x / qk, nwarps * (vdr * warp_size / qi));
}

template <ggml_type type_lo, ggml_type type_hi>
static void mul_mat_vec_q_tier_gen_launch(
        const void * up_lo, const void * up_hi, const void * gate_lo, const void * gate_hi,
        const void * vy, const int32_t * ids_lo, const int32_t * ids_hi, float * dst,
        const int64_t ncols_x, const int64_t nrows_x, const int64_t nchannels_dst,
        const int64_t stride_row_lo, const int64_t stride_channel_lo, const int64_t stride_row_hi, const int64_t stride_channel_hi,
        const int64_t nchannels_y, const int64_t stride_channel_y, const int64_t stride_channel_dst,
        const float * map_lo, const float * map_hi, const int64_t stride_map_lo, const int64_t stride_map_hi,
        const bool small_k, cudaStream_t stream) {
    const int device = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id = get_device_table_id(ggml_cuda_info().devices[device].cc);
    const uint3 nchannels_y_fd = init_fastdiv_values(nchannels_y);
    const bool  glu            = gate_lo != nullptr;

    const auto launch = [&](auto glu_tag, auto small_k_tag) {
        constexpr bool c_glu     = decltype(glu_tag)::value;
        constexpr bool c_small_k = decltype(small_k_tag)::value;
        // the grid and the block of the generic launch (mul_mat_vec_q_switch_ncols_dst)
        const int  nwarps = calc_nwarps(type_lo, 1, table_id, c_small_k);
        const int  rpb    = calc_rows_per_block(type_lo, 1, table_id, c_small_k, nwarps);
        const dim3 block_nums((nrows_x + rpb - 1) / rpb, nchannels_dst, 1);
        const dim3 block_dims(warp_size, nwarps, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        ggml_cuda_kernel_launch(mul_mat_vec_q_tier_gen<type_lo, type_hi, c_glu, c_small_k>, launch_params,
            up_lo, up_hi, gate_lo, gate_hi, vy, ids_lo, ids_hi, dst, (uint32_t) ncols_x, (uint32_t) nrows_x,
            (uint32_t) stride_row_lo, (uint32_t) stride_channel_lo, (uint32_t) stride_row_hi, (uint32_t) stride_channel_hi,
            nchannels_y_fd, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
            map_lo, map_hi, (uint32_t) stride_map_lo, (uint32_t) stride_map_hi);
    };
    if (glu) {
        small_k ? launch(std::true_type{}, std::true_type{}) : launch(std::true_type{}, std::false_type{});
    } else {
        small_k ? launch(std::false_type{}, std::true_type{}) : launch(std::false_type{}, std::false_type{});
    }
}

// fork: the mixer of a hyper-connection block at one token, from the scale of its down projection to the mixed stream
// (qwen4exp build_hc_mix): scaled = scale*x + bias; lo = silu(scaled[0 .. n_lo)); gate = W lo, hc*n_embd rows of n_lo
// weights; dst[i] = pre_scale * sum over the hc streams h of xn[h][i] * sigmoid(gate[h*n_embd + i]).
// One CUDA block makes 32 values of dst, one q8_1 block of it:
//   1. every block quantises lo like quantize_q8_1 into shared memory (n_lo values, a warp per q8_1 block); block 0
//      also writes scaled, which has other readers
//   2. the rows of W for its 32 values in all streams, 64 rows at a time, in the layout and with the sums of
//      mul_mat_vec_q_rows at 16 threads a row
//   3. warp 0 gates and sums the streams with the expressions of dsv4_hc_pre_f32 and writes dst and its q8_1 form
// These are the values the three kernels write (scale_silu_f32, mul_mat_vec_q_rows, dsv4_hc_pre_f32).
// rot_n > 0: W takes lo through the rotation of its input (build_hadamard_input: lo times signs, then a Hadamard
// transform of rot_n = n_lo points). Step 1 is then warp 0 alone: it holds the rot_n values in its registers, runs the
// transform with the arithmetic of fwht_cuda and quantises each register, the values fwht_cuda writes with its q8_1
// output after scale_silu_f32.
#define MMVQ_HC_MIX_NWARPS 32
#define MMVQ_HC_MIX_MAX_HC 8

template <ggml_type type, int tpr, int rot_n = 0>
__launch_bounds__(MMVQ_HC_MIX_NWARPS*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_hc_mix(
        const void * vx_ptr, const float * x_ptr, float * scaled_ptr, const float * xn_ptr, float * dst_ptr, block_q8_1 * dst_q8_1,
        float * gate_ptr, const float scale, const float bias, const float pre_scale,
        const int ne0, const int n_lo, const int n_embd, const int hc, const uint32_t stride_row_x,
        const float * signs_ptr, const float rot_scale) {
    // a token a grid row: its columns of the inputs and outputs
    const int64_t tok = blockIdx.y;
    const void  * GGML_CUDA_RESTRICT vx     = vx_ptr;
    const float * GGML_CUDA_RESTRICT x      = x_ptr + tok*ne0;
    float       * GGML_CUDA_RESTRICT scaled = scaled_ptr + tok*ne0;
    const float * GGML_CUDA_RESTRICT xn     = xn_ptr + tok*n_embd*hc;
    float       * GGML_CUDA_RESTRICT dst    = dst_ptr + tok*n_embd;
    if (dst_q8_1 != nullptr) {
        dst_q8_1 += tok*(n_embd / QK8_1);
    }
    if (gate_ptr != nullptr) {
        gate_ptr += tok*n_embd*hc;
    }

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    // written for warps of 32 lanes. A build with wider warps makes the kernel as well, but the callers check the device
    // and do not launch it there.
    constexpr int warp_size = WARP_SIZE;
    if constexpr (ggml_cuda_get_physical_warp_size() != warp_size) {
        NO_DEVICE_CODE;
        return;
    }
    // threads a row: 16 as mul_mat_vec_q_rows has them, or 8 when the upper 8 of those have no weights (their sums are
    // +0 and the first step of its reduction adds them: x + 0)
    constexpr int rows_per_pass    = MMVQ_HC_MIX_NWARPS*warp_size / tpr;
    constexpr int streams_per_pass = rows_per_pass / warp_size;
    static_assert(tpr == 8 || tpr == 16, "mul_mat_vec_q_hc_mix: threads per row");
    static_assert(tpr % (qi/vdr) == 0, "mul_mat_vec_q_hc_mix: a block of weights per thread group");

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    __shared__ block_q8_1 y[MMVQ_HC_MIX_NWARPS];
    __shared__ float      gate_shared[MMVQ_HC_MIX_MAX_HC][warp_size];

    ggml_cuda_pdl_lc();
    const int tid = warp_size*threadIdx.y + threadIdx.x;

    ggml_cuda_pdl_sync();

    // 1.
    if constexpr (rot_n == 0) {
        float v = 0.0f;
        if (tid < ne0) {
            const float s = scale * x[tid] + bias;
            if (blockIdx.x == 0) {
                scaled[tid] = s;
            }
            if (tid < n_lo) {
                v = ggml_cuda_op_silu_single(s);
            }
        }
        if (tid < n_lo) {
            ggml_cuda_q8_1_emit_lane(y, threadIdx.y, threadIdx.x, v);
        }
        GGML_UNUSED_VARS(signs_ptr, rot_scale);
    } else {
        static_assert(rot_n % warp_size == 0 && rot_n / warp_size <= MMVQ_HC_MIX_NWARPS && (rot_n & (rot_n - 1)) == 0,
            "mul_mat_vec_q_hc_mix: the transform in the registers of a warp");
        static_assert(warp_size == QK8_1, "mul_mat_vec_q_hc_mix: a q8_1 block per warp register");
        if (blockIdx.x == 0 && tid < ne0) {
            scaled[tid] = scale * x[tid] + bias;
        }
        if (threadIdx.y == 0) {
            constexpr int el_w = rot_n / warp_size;
            const float * GGML_CUDA_RESTRICT signs = signs_ptr;
            const int lane = threadIdx.x;
            float reg[el_w];
#pragma unroll
            for (int i = 0; i < el_w; ++i) {
                const float s = scale * x[i*warp_size + lane] + bias;
                reg[i] = (ggml_cuda_op_silu_single(s) * signs[i*warp_size + lane]) * rot_scale;
            }
#pragma unroll
            for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
                for (int j = 0; j < el_w; j++) {
                    const float val  = reg[j];
                    const float val2 = ggml_cuda_shfl_xor(val, h, warp_size);

                    reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
                }
            }
#pragma unroll
            for (int h = warp_size; h < rot_n; h *= 2) {
                const int step = h / warp_size;
#pragma unroll
                for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
                    for (int k = 0; k < step; k++) {
                        const float a = reg[j + k];
                        const float b = reg[j + k + step];

                        reg[j + k]        = a + b;
                        reg[j + k + step] = a - b;
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < el_w; ++i) {
                ggml_cuda_q8_1_emit_lane(y, i, lane, reg[i]);
            }
        }
    }
    __syncthreads();

    // 2.
    const int p  = tid / tpr;
    const int ct = tid % tpr;
    const int blocks_per_row_x = n_lo / qk;
    constexpr int blocks_per_iter = vdr * tpr / qi;

    for (int pass = 0; pass < hc/streams_per_pass; ++pass) {
        const int      h   = streams_per_pass*pass + p / warp_size;
        const int      v   = p % warp_size;
        const uint32_t row = h*n_embd + warp_size*blockIdx.x + v;

        const int kbx_offset = row*stride_row_x;

        float tmp = 0.0f;
        for (int kbx = ct / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk/QK8_1);
            const int kqs = vdr * (ct % (qi/vdr));
            tmp += vec_dot_q_cuda(vx, &y[kby], kbx_offset + kbx, kqs);
        }
        if constexpr (tpr == 8) {
            tmp = tmp + 0.0f;
        }
        tmp = warp_reduce_sum<tpr>(tmp);

        if (ct == 0) {
            gate_shared[h][v] = tmp;
            if (gate_ptr != nullptr) {
                gate_ptr[row] = tmp;
            }
        }
    }
    __syncthreads();

    // 3.
    if (threadIdx.y != 0) {
        return;
    }
    const int64_t i0 = (int64_t) warp_size*blockIdx.x + threadIdx.x;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = xn[i0 + ih*n_embd];
        const float wv = 1.0f / (1.0f + expf(-gate_shared[ih][threadIdx.x]));
        sum += xv * wv;
    }

    const float r = pre_scale * sum;
    dst[i0] = r;

    if (dst_q8_1 != nullptr) {
        ggml_cuda_q8_1_emit_lane(dst_q8_1, i0 / QK8_1, i0 % QK8_1, r);
    }
}

template <ggml_type type>
static constexpr bool mmvq_hc_mix_type_fits() {
    return mmvq_rows_layout(type) && 16 % (ggml_cuda_type_traits<type>::qi / get_vdr_mmvq(type)) == 0;
}

template <ggml_type type>
static bool mmvq_hc_mix_launch(ggml_backend_cuda_context & ctx, const bool dry_run, const ggml_tensor * w, const ggml_tensor * x,
        ggml_tensor * scaled, const ggml_tensor * xn, ggml_tensor * dst, void * dst_q8_1, ggml_tensor * gate,
        const float scale, const float bias, const float pre_scale, const ggml_tensor * signs, const ggml_tensor * rot) {
    if constexpr (mmvq_hc_mix_type_fits<type>()) {
        constexpr int qk  = ggml_cuda_type_traits<type>::qk;
        constexpr int qi  = ggml_cuda_type_traits<type>::qi;
        constexpr int vdr = get_vdr_mmvq(type);

        const int64_t n_lo   = w->ne[0];
        const int64_t n_embd = dst->ne[0];
        const int64_t hc     = xn->ne[1];
        // the row layout of mul_mat_vec_q_rows at this width: 16 threads a row
        if (n_lo % qk != 0 || (n_lo / qk) * (qi / vdr) > 16) {
            return false;
        }
        // the rotation: one transform of all of lo, of the size the kernel has registers for
        constexpr int rot_n = 256;
        if (rot != nullptr && (n_lo != rot_n || rot->ne[0] != rot_n)) {
            return false;
        }
        if (dry_run) {
            return true;
        }
        const float * signs_d   = rot ? (const float *) signs->data : nullptr;
        const float   rot_scale = rot ? 1 / sqrtf((int) rot->ne[0]) : 0.0f;
        const dim3 block_nums(n_embd / 32, dst->ne[1], 1);
        const dim3 block_dims(32, MMVQ_HC_MIX_NWARPS, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, ctx.stream());
        const auto launch = [&](auto tpr_tag) {
            constexpr int c_tpr = decltype(tpr_tag)::value;
            if (rot != nullptr) {
                ggml_cuda_kernel_launch(mul_mat_vec_q_hc_mix<type, c_tpr, rot_n>, launch_params,
                    (const void *) w->data, (const float *) x->data, (float *) scaled->data, (const float *) xn->data, (float *) dst->data,
                    (block_q8_1 *) dst_q8_1, gate ? (float *) gate->data : (float *) nullptr, scale, bias, pre_scale,
                    (int) scaled->ne[0], (int) n_lo, (int) n_embd, (int) hc, (uint32_t) (w->nb[1] / ggml_type_size(w->type)),
                    signs_d, rot_scale);
                return;
            }
            ggml_cuda_kernel_launch(mul_mat_vec_q_hc_mix<type, c_tpr>, launch_params,
                (const void *) w->data, (const float *) x->data, (float *) scaled->data, (const float *) xn->data, (float *) dst->data,
                (block_q8_1 *) dst_q8_1, gate ? (float *) gate->data : (float *) nullptr, scale, bias, pre_scale,
                (int) scaled->ne[0], (int) n_lo, (int) n_embd, (int) hc, (uint32_t) (w->nb[1] / ggml_type_size(w->type)),
                signs_d, rot_scale);
        };
        if constexpr (8 % (qi / vdr) == 0) {
            if ((n_lo / qk) * (qi / vdr) <= 8 && hc % 4 == 0) {
                launch(std::integral_constant<int, 8>{});
                return true;
            }
        }
        launch(std::integral_constant<int, 16>{});
        return true;
    } else {
        GGML_UNUSED_VARS(ctx, dry_run, w, x, scaled, xn, dst, dst_q8_1, gate, scale, bias, pre_scale, signs, rot);
        return false;
    }
}

static bool mmvq_hc_mix(ggml_backend_cuda_context & ctx, const bool dry_run, const ggml_tensor * scale, const ggml_tensor * up,
        ggml_tensor * hc_pre, void * hc_pre_q8_1, const bool write_gate, const ggml_tensor * signs, const ggml_tensor * rot) {
    const ggml_tensor * w  = up->src[0];
    const ggml_tensor * x  = scale->src[0];
    const ggml_tensor * xn = hc_pre->src[0];

    ggml_tensor * scaled = const_cast<ggml_tensor *>(scale);
    ggml_tensor * gate   = write_gate ? const_cast<ggml_tensor *>(up) : nullptr;

    const float sc   = ggml_get_op_params_f32(scale, 0);
    const float bias = ggml_get_op_params_f32(scale, 1);
    const float pre  = ggml_get_op_params_f32(hc_pre, 0);

    switch (w->type) {
        case GGML_TYPE_U27_1: return mmvq_hc_mix_launch<GGML_TYPE_U27_1>(ctx, dry_run, w, x, scaled, xn, hc_pre, hc_pre_q8_1, gate, sc, bias, pre, signs, rot);
        case GGML_TYPE_U27_2: return mmvq_hc_mix_launch<GGML_TYPE_U27_2>(ctx, dry_run, w, x, scaled, xn, hc_pre, hc_pre_q8_1, gate, sc, bias, pre, signs, rot);
        case GGML_TYPE_U81_1: return mmvq_hc_mix_launch<GGML_TYPE_U81_1>(ctx, dry_run, w, x, scaled, xn, hc_pre, hc_pre_q8_1, gate, sc, bias, pre, signs, rot);
        case GGML_TYPE_T3_2:  return mmvq_hc_mix_launch<GGML_TYPE_T3_2> (ctx, dry_run, w, x, scaled, xn, hc_pre, hc_pre_q8_1, gate, sc, bias, pre, signs, rot);
        case GGML_TYPE_P5_1:  return mmvq_hc_mix_launch<GGML_TYPE_P5_1> (ctx, dry_run, w, x, scaled, xn, hc_pre, hc_pre_q8_1, gate, sc, bias, pre, signs, rot);
        case GGML_TYPE_Q4_K:  return mmvq_hc_mix_launch<GGML_TYPE_Q4_K> (ctx, dry_run, w, x, scaled, xn, hc_pre, hc_pre_q8_1, gate, sc, bias, pre, signs, rot);
        case GGML_TYPE_Q5_K:  return mmvq_hc_mix_launch<GGML_TYPE_Q5_K> (ctx, dry_run, w, x, scaled, xn, hc_pre, hc_pre_q8_1, gate, sc, bias, pre, signs, rot);
        case GGML_TYPE_Q6_K:  return mmvq_hc_mix_launch<GGML_TYPE_Q6_K> (ctx, dry_run, w, x, scaled, xn, hc_pre, hc_pre_q8_1, gate, sc, bias, pre, signs, rot);
        default:              return false;
    }
}

bool ggml_cuda_mul_mat_vec_q_hc_mix_supported(ggml_backend_cuda_context & ctx, const ggml_tensor * scale, const ggml_tensor * silu,
        const ggml_tensor * up, const ggml_tensor * hc_pre, const ggml_tensor * signs, const ggml_tensor * rot) {
    const int device = ggml_cuda_get_device();
    if (get_device_table_id(ggml_cuda_info().devices[device].cc) != MMVQ_PARAMETERS_GENERIC ||
            ggml_cuda_info().devices[device].warp_size != 32 || !mmvq_rows_layout_enabled()) {
        return false;
    }

    const ggml_tensor * w    = up->src[0];
    const ggml_tensor * x    = scale->src[0];
    const ggml_tensor * xn   = hc_pre->src[0];
    const ggml_tensor * gate = hc_pre->src[1];

    const int64_t ne0    = scale->ne[0];
    const int64_t n_lo   = silu->ne[0];
    const int64_t n_embd = hc_pre->ne[0];
    const int64_t hc     = xn->ne[1];

    // a few tokens, each a column (the separate launches run the projection in mul_mat_vec_q up to MMVQ_MAX_BATCH_SIZE
    // columns: one pass of a thread a row at this width, the same sum at any number of columns); the SiLU rows are the
    // first rows of the scaled ones
    static const int64_t max_tokens = getenv("GGML_CUDA_HC_MIX_MAX_TOKENS") ? atoi(getenv("GGML_CUDA_HC_MIX_MAX_TOKENS")) : MMVQ_MAX_BATCH_SIZE;
    const int64_t nt = hc_pre->ne[1];
    if (x->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 ||
            xn->type != GGML_TYPE_F32 || hc_pre->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(x) || !ggml_is_contiguous(scale) || !ggml_is_contiguous(xn) || !ggml_is_contiguous(gate) ||
            !ggml_is_contiguous(hc_pre) || !ggml_is_contiguous(up) ||
            nt < 1 || nt > max_tokens || nt > MMVQ_MAX_BATCH_SIZE || !ggml_cuda_should_use_mmvq(w->type, ggml_cuda_info().devices[device].cc, nt) ||
            ggml_nelements(scale) != ne0*nt || scale->ne[1] != nt || ggml_nelements(x) != ne0*nt || x->ne[0] != ne0 ||
            ggml_nelements(silu) != n_lo*nt || silu->ne[1] != nt || silu->src[0]->nb[1] != scale->nb[1] ||
            ggml_nelements(hc_pre) != n_embd*nt || ggml_nelements(xn) != n_embd*hc*nt || xn->ne[0] != n_embd ||
            ggml_nelements(up) != n_embd*hc*nt || up->ne[0] != n_embd*hc ||
            gate->ne[0] != n_embd || gate->ne[1] != hc || ggml_nelements(gate) != n_embd*hc*nt || silu->src[0]->data != scale->data) {
        return false;
    }
    if (ne0 > MMVQ_HC_MIX_NWARPS*32 || n_lo > ne0 || n_lo % QK8_1 != 0 || n_embd % MATRIX_ROW_PADDING != 0 ||
            hc < 2 || hc % 2 != 0 || hc > MMVQ_HC_MIX_MAX_HC) {
        return false;
    }
    // sigmoid gate; the weights as the model stores them, without a scale of their own
    if (ggml_get_op_params_i32(hc_pre, 1) == 0 || ggml_get_src_scale(up, 0) != nullptr ||
            w->ne[0] != n_lo || w->ne[1] != n_embd*hc || w->ne[2] != 1 || w->ne[3] != 1 ||
            w->nb[0] != ggml_type_size(w->type) || w->nb[1] % ggml_type_size(w->type) != 0 ||
            ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    // the rotation of the input of up: the signs of one transform over all of the SiLU rows of a token
    if ((signs == nullptr) != (rot == nullptr)) {
        return false;
    }
    if (rot != nullptr && (signs->type != GGML_TYPE_F32 || !ggml_is_contiguous(signs) || !ggml_is_vector(signs) ||
            signs->ne[0] != n_lo || rot->type != GGML_TYPE_F32 || rot->ne[0] != n_lo || ggml_nelements(rot) != n_lo*nt ||
            ggml_nelements(up->src[1]) != n_lo*nt || up->src[1]->ne[0] != n_lo)) {
        return false;
    }
    return mmvq_hc_mix(ctx, /*dry_run=*/true, scale, up, const_cast<ggml_tensor *>(hc_pre), nullptr, false, signs, rot);
}

void ggml_cuda_mul_mat_vec_q_hc_mix(ggml_backend_cuda_context & ctx, const ggml_tensor * scale, const ggml_tensor * silu,
        const ggml_tensor * up, ggml_tensor * hc_pre, void * hc_pre_q8_1, const bool write_gate,
        const ggml_tensor * signs, const ggml_tensor * rot) {
    GGML_ASSERT(ggml_cuda_mul_mat_vec_q_hc_mix_supported(ctx, scale, silu, up, hc_pre, signs, rot));
    const bool ok = mmvq_hc_mix(ctx, /*dry_run=*/false, scale, up, hc_pre, hc_pre_q8_1, write_gate, signs, rot);
    GGML_ASSERT(ok);
}

static bool mmvq_tier_types_supported(const ggml_type type_lo, const ggml_type type_hi) {
    return type_lo == GGML_TYPE_T3_2 && type_hi == GGML_TYPE_P5_1;
}

bool ggml_cuda_mul_mat_vec_q_tier_supported(const ggml_tensor * up_lo, const ggml_tensor * up_hi,
        const ggml_tensor * gate_lo, const ggml_tensor * gate_hi, const ggml_tensor * dst) {
    const int device = ggml_cuda_get_device();
    if (get_device_table_id(ggml_cuda_info().devices[device].cc) != MMVQ_PARAMETERS_GENERIC ||
            ggml_cuda_info().devices[device].warp_size != 32 || !mmvq_rows_layout_enabled()) {
        return false;
    }
    if ((gate_lo == nullptr) != (gate_hi == nullptr)) {
        return false;
    }

    const ggml_tensor * w_lo   = up_lo->src[0];
    const ggml_tensor * w_hi   = up_hi->src[0];
    const ggml_tensor * x      = up_lo->src[1];
    const ggml_tensor * ids_lo = up_lo->src[2];
    const ggml_tensor * ids_hi = up_hi->src[2];

    if (!mmvq_tier_types_supported(w_lo->type, w_hi->type)) {
        return false;
    }
    // a few tokens (GGML_CUDA_TIER_MAX_TOKENS, each a grid layer), the same input for every stack, the weights as the
    // model stores them
    static const int64_t max_tokens = getenv("GGML_CUDA_TIER_MAX_TOKENS") ? atoi(getenv("GGML_CUDA_TIER_MAX_TOKENS")) : MMVQ_MAX_BATCH_SIZE;
    if (up_hi->src[1] != x || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[2] != dst->ne[2] || x->ne[3] != 1 ||
            dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || dst->ne[2] < 1 || dst->ne[2] > max_tokens || dst->ne[3] != 1 ||
            !ggml_are_same_shape(up_lo, dst) || !ggml_are_same_shape(up_hi, dst)) {
        return false;
    }
    const int64_t k = x->ne[0];
    if (k % ggml_blck_size(w_lo->type) != 0 || k % ggml_blck_size(w_hi->type) != 0 || k / 32 > 64 ||
            w_lo->ne[0] != k || w_hi->ne[0] != k || w_lo->ne[1] != dst->ne[0] || w_hi->ne[1] != dst->ne[0] ||
            w_lo->ne[3] != 1 || w_hi->ne[3] != 1 ||
            w_lo->nb[0] != ggml_type_size(w_lo->type) || w_hi->nb[0] != ggml_type_size(w_hi->type) ||
            (x->ne[1] != 1 && x->ne[1] != dst->ne[1])) {
        return false;
    }
    for (const ggml_tensor * ids : { ids_lo, ids_hi }) {
        if (ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(ids) || ids->ne[0] != dst->ne[1] || ids->ne[1] != dst->ne[2] ||
                ids->ne[2] != 1 || ids->ne[3] != 1) {
            return false;
        }
    }
    for (const ggml_tensor * w : { w_lo, w_hi }) {
        if (ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            return false;
        }
    }
    for (const ggml_tensor * node : { up_lo, up_hi, gate_lo, gate_hi }) {
        if (node != nullptr && (node->type != GGML_TYPE_F32 || ggml_get_src_scale(node, 0) != nullptr)) {
            return false;
        }
    }
    if (gate_lo != nullptr) {
        const ggml_tensor * g_lo = gate_lo->src[0];
        const ggml_tensor * g_hi = gate_hi->src[0];
        if (gate_lo->src[1] != x || gate_hi->src[1] != x || gate_lo->src[2] != ids_lo || gate_hi->src[2] != ids_hi ||
                g_lo->type != w_lo->type || g_hi->type != w_hi->type ||
                !ggml_are_same_shape(g_lo, w_lo) || !ggml_are_same_shape(g_hi, w_hi) ||
                !ggml_are_same_stride(g_lo, w_lo) || !ggml_are_same_stride(g_hi, w_hi) ||
                ggml_backend_buffer_get_usage(g_lo->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
                ggml_backend_buffer_get_usage(g_hi->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            return false;
        }
    }
    return true;
}

void ggml_cuda_mul_mat_vec_q_tier(ggml_backend_cuda_context & ctx, const ggml_tensor * up_lo, const ggml_tensor * up_hi,
        const ggml_tensor * gate_lo, const ggml_tensor * gate_hi, ggml_tensor * dst,
        const ggml_tensor * lookup_lo, const ggml_tensor * lookup_hi) {
    GGML_ASSERT(ggml_cuda_mul_mat_vec_q_tier_supported(up_lo, up_hi, gate_lo, gate_hi, dst));

    // a lookup that was not run: the kernel maps the routed ids (src[1] of the GET_ROWS) through the map (src[0])
    for (const ggml_tensor * lookup : { lookup_lo, lookup_hi }) {
        if (lookup != nullptr) {
            const ggml_tensor * map = lookup->src[0];
            const ggml_tensor * raw = lookup->src[1];
            GGML_ASSERT(lookup->op == GGML_OP_GET_ROWS && map->type == GGML_TYPE_F32 && map->ne[0] == 1 &&
                    map->nb[1] % sizeof(float) == 0 && raw->type == GGML_TYPE_I32 && ggml_is_contiguous(raw) &&
                    ggml_nelements(raw) == dst->ne[1]*dst->ne[2]);
        }
    }

    const ggml_tensor * w_lo   = up_lo->src[0];
    const ggml_tensor * w_hi   = up_hi->src[0];
    const ggml_tensor * x      = up_lo->src[1];
    const ggml_tensor * ids_lo = up_lo->src[2];
    const ggml_tensor * ids_hi = up_hi->src[2];

    ggml_cuda_pool_alloc<char> x_q8_1_pool(ctx.pool());
    const void * x_q8_1 = mmvq_get_src1_q8_1(ctx, x, x_q8_1_pool, ctx.stream());

    const size_t ts_lo = ggml_type_size(w_lo->type);
    const size_t ts_hi = ggml_type_size(w_hi->type);

    // as ggml_cuda_mul_mat_vec_q with ids: the slots are the channels of dst, src1 has one column or one per slot; the
    // tokens are the columns
    const int64_t stride_channel_y   = GGML_PAD(x->ne[0], MATRIX_ROW_PADDING) / QK8_1;
    const int64_t stride_channel_dst = dst->nb[1] / sizeof(float);
    const int64_t stride_col_y       = x->ne[1]*stride_channel_y;
    const int64_t stride_col_dst     = dst->nb[2] / sizeof(float);

    GGML_ASSERT(w_lo->type == GGML_TYPE_T3_2 && w_hi->type == GGML_TYPE_P5_1);
    mul_mat_vec_q_tier_launch<GGML_TYPE_T3_2, GGML_TYPE_P5_1>(
        w_lo->data, w_hi->data, gate_lo ? gate_lo->src[0]->data : nullptr, gate_hi ? gate_hi->src[0]->data : nullptr,
        x_q8_1, (const int32_t *) (lookup_lo ? lookup_lo->src[1]->data : ids_lo->data),
        (const int32_t *) (lookup_hi ? lookup_hi->src[1]->data : ids_hi->data), (float *) dst->data,
        x->ne[0], dst->ne[0], dst->ne[1],
        w_lo->nb[1] * ggml_cuda_src0_units(w_lo->type) / ts_lo, w_lo->nb[2] * ggml_cuda_src0_units(w_lo->type) / ts_lo,
            w_hi->nb[1] * ggml_cuda_src0_units(w_hi->type) / ts_hi, w_hi->nb[2] * ggml_cuda_src0_units(w_hi->type) / ts_hi,
        x->ne[1], stride_channel_y, stride_channel_dst,
        lookup_lo ? (const float *) lookup_lo->src[0]->data : nullptr, lookup_hi ? (const float *) lookup_hi->src[0]->data : nullptr,
        lookup_lo ? lookup_lo->src[0]->nb[1] / sizeof(float) : 0, lookup_hi ? lookup_hi->src[0]->nb[1] / sizeof(float) : 0,
        dst->ne[2], stride_col_y, stride_col_dst, dst->ne[1], ctx.stream());
}

// ---- fork: with GGML_CUDA_TIER_STATS set, how often each fused tier path ran, by its token count (host calls: a
// call that a CUDA graph captured counts once; the MMQ declines count support checks, and a group is checked more than
// once), printed to stderr at exit once a path has run or an MMQ check declined
// for a split tile, so that a run that checks a path's exactness shows the path ran. Off (nothing counted or printed) otherwise.
static bool ggml_cuda_tier_stats_enabled() {
    static const bool enabled = getenv("GGML_CUDA_TIER_STATS") != nullptr;
    return enabled;
}

static std::atomic<long long> g_tier_calls[4]; // one token, 2-8 tokens, MMQ 9-64 tokens, MMQ 65+ tokens
static std::atomic<long long> g_tier_mmq_split;

static void ggml_cuda_tier_calls_print() {
    fprintf(stderr, "ggml_cuda tier paths (host calls): one token %lld, 2-8 tokens %lld, MMQ 9-64 tokens %lld, "
        "MMQ 65+ tokens %lld; MMQ support checks declined for a split tile %lld\n", g_tier_calls[0].load(), g_tier_calls[1].load(),
        g_tier_calls[2].load(), g_tier_calls[3].load(), g_tier_mmq_split.load());
}

static void ggml_cuda_tier_calls_register() {
    static std::once_flag once;
    std::call_once(once, [] { atexit(ggml_cuda_tier_calls_print); });
}

void ggml_cuda_tier_count(const int64_t n_tokens) {
    if (!ggml_cuda_tier_stats_enabled()) {
        return;
    }
    ggml_cuda_tier_calls_register();
    g_tier_calls[n_tokens <= 1 ? 0 : n_tokens <= MMVQ_MAX_BATCH_SIZE ? 1 : n_tokens <= 64 ? 2 : 3]++;
}

void ggml_cuda_tier_count_mmq_split() {
    if (!ggml_cuda_tier_stats_enabled()) {
        return;
    }
    ggml_cuda_tier_calls_register();
    g_tier_mmq_split++;
}

// ---- fork: the tiered group at 2 to 8 tokens (mul_mat_vec_q_tier_moe)
//
// The separate launches there are mul_mat_vec_q_moe (two rows a block, a warp a token, each warp its own K loop and warp
// sum; no fusion: the products feed the ADD). Here one launch with that grid and block: the warp of a (slot, token) runs
// the expert from the stack that holds it with that type's K loop and the same warp sum, so its sum is the separate
// launch's sum; the ADD of the other stack's 0.0f is the sum itself; with the gate, the GLU op's value silu(gate) * up.
template <ggml_type type, int rows_per_block, bool glu>
static __device__ __forceinline__ void mmvq_tier_moe_sums(
        const void * GGML_CUDA_RESTRICT vx, const void * GGML_CUDA_RESTRICT vgate, const block_q8_1 * GGML_CUDA_RESTRICT y,
        const int ncols_x, const int kbx_offset, const int * row_offset_x,
        float (&tmp)[rows_per_block], float (&tmp_gate)[rows_per_block]) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter  = vdr * warp_size / qi;

    // mul_mat_vec_q_moe's K loop
    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));
#pragma unroll
        for (int i = 0; i < rows_per_block; ++i) {
            tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + row_offset_x[i] + kbx, kqs);
            if constexpr (glu) {
                tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + row_offset_x[i] + kbx, kqs);
            }
        }
    }
}

template <ggml_type type_lo, ggml_type type_hi, bool glu>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type_lo>()*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_tier_moe(
        const void * up_lo_ptr, const void * up_hi_ptr, const void * gate_lo_ptr, const void * gate_hi_ptr,
        const void * vy_ptr, const int32_t * ids_lo_ptr, const int32_t * ids_hi_ptr, float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_lo, const uint32_t stride_channel_lo,
        const uint32_t stride_row_hi, const uint32_t stride_channel_hi,
        const uint32_t stride_col_y, const uint32_t stride_col_dst, const uint32_t stride_channel_y,
        const uint32_t stride_channel_dst, const uint32_t ncols_dst, const uint32_t ids_stride_lo, const uint32_t ids_stride_hi,
        const float * map_lo_ptr, const float * map_hi_ptr, const uint32_t stride_map_lo, const uint32_t stride_map_hi) {
    constexpr int rows_per_block = 2; // mul_mat_vec_q_moe_launch's
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    const uint32_t token_idx   = threadIdx.y;
    const int      row0        = rows_per_block*blockIdx.x;
    const uint32_t channel_dst = blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    ggml_cuda_pdl_sync();
    // with a map, the ids are the routed expert ids and the row of each stack (or -1) is looked up here (the value the
    // graph's GET_ROWS -> cast to I32 makes)
    const int32_t id_lo  = ids_lo_ptr[channel_dst + token_idx*ids_stride_lo];
    const int32_t id_hi  = ids_hi_ptr[channel_dst + token_idx*ids_stride_hi];
    const int32_t row_lo = map_lo_ptr ? (int32_t) map_lo_ptr[id_lo*stride_map_lo] : id_lo;
    const int32_t row_hi = map_hi_ptr ? (int32_t) map_hi_ptr[id_hi*stride_map_hi] : id_hi;
    float * dst = dst_ptr + channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0;

    if (row_lo < 0 && row_hi < 0) {
        // in neither stack (not a routed slot of a well-formed tier map): the zero row of a skipped slot
        if (threadIdx.x < rows_per_block && uint32_t(row0 + threadIdx.x) < nrows_x) {
            dst[threadIdx.x] = 0.0f;
        }
        return;
    }

    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);
    const block_q8_1 * y = ((const block_q8_1 *) vy_ptr) + channel_y*stride_channel_y + token_idx*stride_col_y;

    float tmp[rows_per_block]      = {0.0f};
    float tmp_gate[rows_per_block] = {0.0f};
    int   row_offset_x[rows_per_block];
    if (row_lo >= 0) {
#pragma unroll
        for (int i = 0; i < rows_per_block; ++i) {
            row_offset_x[i] = min(i, int(nrows_x) - 1 - row0) * int(stride_row_lo);
        }
        mmvq_tier_moe_sums<type_lo, rows_per_block, glu>(up_lo_ptr, gate_lo_ptr, y, ncols_x,
            row_lo*stride_channel_lo + row0*stride_row_lo, row_offset_x, tmp, tmp_gate);
    } else {
#pragma unroll
        for (int i = 0; i < rows_per_block; ++i) {
            row_offset_x[i] = min(i, int(nrows_x) - 1 - row0) * int(stride_row_hi);
        }
        mmvq_tier_moe_sums<type_hi, rows_per_block, glu>(up_hi_ptr, gate_hi_ptr, y, ncols_x,
            row_hi*stride_channel_hi + row0*stride_row_hi, row_offset_x, tmp, tmp_gate);
    }

    ggml_cuda_pdl_lc();

    // mul_mat_vec_q_moe's warp sums
#pragma unroll
    for (int i = 0; i < rows_per_block; ++i) {
        tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (glu) {
            tmp_gate[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[i]) : warp_reduce_sum<warp_size>(tmp_gate[i]);
        }
    }

    if (threadIdx.x < rows_per_block && uint32_t(row0 + threadIdx.x) < nrows_x) {
        if constexpr (glu) {
            // the GLU op's expression (unary_gated_op_kernel with op_silu: op(gate) * up)
            dst[threadIdx.x] = ggml_cuda_op_silu_single(tmp_gate[threadIdx.x]) * tmp[threadIdx.x];
        } else {
            dst[threadIdx.x] = tmp[threadIdx.x];
        }
    }
}

template <ggml_type type_lo, ggml_type type_hi>
static void mul_mat_vec_q_tier_moe_launch(
        const void * up_lo, const void * up_hi, const void * gate_lo, const void * gate_hi,
        const void * vy, const int32_t * ids_lo, const int32_t * ids_hi, float * dst,
        const int64_t ncols_x, const int64_t nrows_x, const int64_t nchannels_dst, const int64_t ncols_dst,
        const int64_t stride_row_lo, const int64_t stride_channel_lo, const int64_t stride_row_hi, const int64_t stride_channel_hi,
        const int64_t nchannels_y, const int64_t stride_col_y, const int64_t stride_channel_y,
        const int64_t stride_col_dst, const int64_t stride_channel_dst, const int64_t ids_stride_lo, const int64_t ids_stride_hi,
        const float * map_lo, const float * map_hi, const int64_t stride_map_lo, const int64_t stride_map_hi,
        cudaStream_t stream) {
    constexpr int rows_per_block = 2;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const dim3 block_nums((nrows_x + rows_per_block - 1) / rows_per_block, nchannels_dst);
    const dim3 block_dims(warp_size, ncols_dst);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
    const uint3 nchannels_y_fd = init_fastdiv_values(nchannels_y);

    const auto launch = [&](auto glu_tag) {
        constexpr bool c_glu = decltype(glu_tag)::value;
        ggml_cuda_kernel_launch(mul_mat_vec_q_tier_moe<type_lo, type_hi, c_glu>, launch_params,
            up_lo, up_hi, gate_lo, gate_hi, vy, ids_lo, ids_hi, dst, (uint32_t) ncols_x, nchannels_y_fd, (uint32_t) nrows_x,
            (uint32_t) stride_row_lo, (uint32_t) stride_channel_lo, (uint32_t) stride_row_hi, (uint32_t) stride_channel_hi,
            (uint32_t) stride_col_y, (uint32_t) stride_col_dst, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
            (uint32_t) ncols_dst, (uint32_t) ids_stride_lo, (uint32_t) ids_stride_hi,
            map_lo, map_hi, (uint32_t) stride_map_lo, (uint32_t) stride_map_hi);
    };
    if (gate_lo != nullptr) {
        launch(std::true_type{});
    } else {
        launch(std::false_type{});
    }
}

// ---- fork: the generic-layout tier path (mul_mat_vec_q_tier_gen) and the dispatch between it and the fork's tier kernel

static bool mmvq_tier_gen_types(const ggml_type type_lo, const ggml_type type_hi) {
    return ((type_lo == GGML_TYPE_T3_3 || type_lo == GGML_TYPE_Q2_0) && (type_hi == GGML_TYPE_P5_0 || type_hi == GGML_TYPE_P5_2)) ||
           (type_lo == GGML_TYPE_T3_7 && type_hi == GGML_TYPE_P5_4);
}

bool ggml_cuda_mul_mat_vec_q_tier_gen_supported(const ggml_tensor * up_lo, const ggml_tensor * up_hi,
        const ggml_tensor * gate_lo, const ggml_tensor * gate_hi, const ggml_tensor * dst) {
    static const bool enabled = getenv("GGML_CUDA_NO_TIER_GEN") == nullptr;
    if (!enabled) {
        return false;
    }
    const int device = ggml_cuda_get_device();
    const mmvq_parameter_table_id table_id = get_device_table_id(ggml_cuda_info().devices[device].cc);
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    if (table_id != MMVQ_PARAMETERS_GENERIC || warp_size != 32 || (gate_lo == nullptr) != (gate_hi == nullptr)) {
        return false;
    }

    const ggml_tensor * w_lo   = up_lo->src[0];
    const ggml_tensor * w_hi   = up_hi->src[0];
    const ggml_tensor * x      = up_lo->src[1];
    const ggml_tensor * ids_lo = up_lo->src[2];
    const ggml_tensor * ids_hi = up_hi->src[2];

    if (!mmvq_tier_gen_types(w_lo->type, w_hi->type)) {
        return false;
    }
    // one token; one input row for every slot (gate / up) or one a slot (down)
    if (up_hi->src[1] != x || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || (x->ne[1] != 1 && x->ne[1] != dst->ne[1]) ||
            x->ne[2] != 1 ||
            x->ne[3] != 1 || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            !ggml_are_same_shape(up_lo, dst) || !ggml_are_same_shape(up_hi, dst)) {
        return false;
    }
    const int64_t k = x->ne[0];
    if (k % ggml_blck_size(w_lo->type) != 0 || k % ggml_blck_size(w_hi->type) != 0 ||
            w_lo->ne[0] != k || w_hi->ne[0] != k || w_lo->ne[1] != dst->ne[0] || w_hi->ne[1] != dst->ne[0] ||
            w_lo->ne[3] != 1 || w_hi->ne[3] != 1 ||
            w_lo->nb[0] != ggml_type_size(w_lo->type) || w_hi->nb[0] != ggml_type_size(w_hi->type)) {
        return false;
    }
    // the two types' generic launches must be the same launch (warps, rows a block, small_k)
    const bool small_k = mmvq_tier_gen_small_k(w_lo->type, k, table_id, warp_size);
    if (small_k != mmvq_tier_gen_small_k(w_hi->type, k, table_id, warp_size) ||
            calc_nwarps(w_lo->type, 1, table_id, small_k) != calc_nwarps(w_hi->type, 1, table_id, small_k) ||
            calc_rows_per_block(w_lo->type, 1, table_id, small_k, calc_nwarps(w_lo->type, 1, table_id, small_k)) !=
            calc_rows_per_block(w_hi->type, 1, table_id, small_k, calc_nwarps(w_hi->type, 1, table_id, small_k))) {
        return false;
    }
    for (const ggml_tensor * ids : { ids_lo, ids_hi }) {
        if (ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(ids) || ids->ne[0] != dst->ne[1] || ids->ne[1] != 1 ||
                ids->ne[2] != 1 || ids->ne[3] != 1) {
            return false;
        }
    }
    for (const ggml_tensor * w : { w_lo, w_hi }) {
        if (ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            return false;
        }
    }
    for (const ggml_tensor * node : { up_lo, up_hi, gate_lo, gate_hi }) {
        if (node != nullptr && (node->type != GGML_TYPE_F32 || ggml_get_src_scale(node, 0) != nullptr)) {
            return false;
        }
    }
    if (gate_lo != nullptr) {
        const ggml_tensor * g_lo = gate_lo->src[0];
        const ggml_tensor * g_hi = gate_hi->src[0];
        if (gate_lo->src[1] != x || gate_hi->src[1] != x || gate_lo->src[2] != ids_lo || gate_hi->src[2] != ids_hi ||
                g_lo->type != w_lo->type || g_hi->type != w_hi->type ||
                !ggml_are_same_shape(g_lo, w_lo) || !ggml_are_same_shape(g_hi, w_hi) ||
                !ggml_are_same_stride(g_lo, w_lo) || !ggml_are_same_stride(g_hi, w_hi) ||
                ggml_backend_buffer_get_usage(g_lo->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
                ggml_backend_buffer_get_usage(g_hi->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            return false;
        }
    }
    // fork: the maps give no expert a row in both stacks (the kernel runs one stack a slot)
    return ggml_cuda_tier_maps_exclusive(ids_lo, ids_hi);
}

void ggml_cuda_mul_mat_vec_q_tier_gen(ggml_backend_cuda_context & ctx, const ggml_tensor * up_lo, const ggml_tensor * up_hi,
        const ggml_tensor * gate_lo, const ggml_tensor * gate_hi, ggml_tensor * dst,
        const ggml_tensor * lookup_lo, const ggml_tensor * lookup_hi) {
    GGML_ASSERT(ggml_cuda_mul_mat_vec_q_tier_gen_supported(up_lo, up_hi, gate_lo, gate_hi, dst));
    // the call counters, so that a run shows the fused path was taken
    ggml_cuda_tier_count(1);

    // a lookup that was not run: the kernel maps the routed ids (src[1] of the GET_ROWS) through the map (src[0])
    for (const ggml_tensor * lookup : { lookup_lo, lookup_hi }) {
        if (lookup != nullptr) {
            const ggml_tensor * map = lookup->src[0];
            const ggml_tensor * raw = lookup->src[1];
            GGML_ASSERT(lookup->op == GGML_OP_GET_ROWS && map->type == GGML_TYPE_F32 && map->ne[0] == 1 &&
                    map->nb[1] % sizeof(float) == 0 && raw->type == GGML_TYPE_I32 && ggml_is_contiguous(raw) &&
                    ggml_nelements(raw) == dst->ne[1]*dst->ne[2]);
        }
    }

    const ggml_tensor * w_lo   = up_lo->src[0];
    const ggml_tensor * w_hi   = up_hi->src[0];
    const ggml_tensor * x      = up_lo->src[1];
    const ggml_tensor * ids_lo = up_lo->src[2];
    const ggml_tensor * ids_hi = up_hi->src[2];

    // the input in the q8_1 form the separate launches read (mmvq_get_src1_q8_1: cached or quantised the same way)
    ggml_cuda_pool_alloc<char> x_q8_1_pool(ctx.pool());
    const void * x_q8_1 = mmvq_get_src1_q8_1(ctx, x, x_q8_1_pool, ctx.stream());

    const size_t ts_lo = ggml_type_size(w_lo->type);
    const size_t ts_hi = ggml_type_size(w_hi->type);
    const int64_t stride_channel_y   = GGML_PAD(x->ne[0], MATRIX_ROW_PADDING) / QK8_1;
    const int64_t stride_channel_dst = dst->nb[1] / sizeof(float);

    const int device = ggml_cuda_get_device();
    const bool small_k = mmvq_tier_gen_small_k(w_lo->type, x->ne[0],
        get_device_table_id(ggml_cuda_info().devices[device].cc), ggml_cuda_info().devices[device].warp_size);

    const auto run = [&](auto lo_tag, auto hi_tag) {
        constexpr ggml_type c_lo = decltype(lo_tag)::value;
        constexpr ggml_type c_hi = decltype(hi_tag)::value;
        mul_mat_vec_q_tier_gen_launch<c_lo, c_hi>(
            w_lo->data, w_hi->data, gate_lo ? gate_lo->src[0]->data : nullptr, gate_hi ? gate_hi->src[0]->data : nullptr,
            x_q8_1, (const int32_t *) (lookup_lo ? lookup_lo->src[1]->data : ids_lo->data),
            (const int32_t *) (lookup_hi ? lookup_hi->src[1]->data : ids_hi->data), (float *) dst->data,
            x->ne[0], dst->ne[0], dst->ne[1],
            w_lo->nb[1] * ggml_cuda_src0_units(w_lo->type) / ts_lo, w_lo->nb[2] * ggml_cuda_src0_units(w_lo->type) / ts_lo,
            w_hi->nb[1] * ggml_cuda_src0_units(w_hi->type) / ts_hi, w_hi->nb[2] * ggml_cuda_src0_units(w_hi->type) / ts_hi,
            x->ne[1], stride_channel_y, stride_channel_dst,
            lookup_lo ? (const float *) lookup_lo->src[0]->data : nullptr, lookup_hi ? (const float *) lookup_hi->src[0]->data : nullptr,
            lookup_lo ? lookup_lo->src[0]->nb[1] / sizeof(float) : 0, lookup_hi ? lookup_hi->src[0]->nb[1] / sizeof(float) : 0,
            small_k, ctx.stream());
    };
    const auto run_lo = [&](auto hi_tag) {
        if (w_lo->type == GGML_TYPE_T3_3) {
            run(std::integral_constant<ggml_type, GGML_TYPE_T3_3>{}, hi_tag);
        } else {
            run(std::integral_constant<ggml_type, GGML_TYPE_Q2_0>{}, hi_tag);
        }
    };
    // the rich stack: P5_0, or P5_2 (P5_0's codes and scales in P5_1's code bytes, the same arithmetic)
    if (w_hi->type == GGML_TYPE_P5_4) {
        run(std::integral_constant<ggml_type, GGML_TYPE_T3_7>{}, std::integral_constant<ggml_type, GGML_TYPE_P5_4>{});
    } else if (w_hi->type == GGML_TYPE_P5_2) {
        run_lo(std::integral_constant<ggml_type, GGML_TYPE_P5_2>{});
    } else {
        run_lo(std::integral_constant<ggml_type, GGML_TYPE_P5_0>{});
    }
}

// ---- fork: the shapes of the tier paths at one token and at 2-8 tokens

// the map a looked-up ids tensor came from (CPY to I32 <- RESHAPE <- GET_ROWS(map, routed ids)), or nullptr
static const ggml_tensor * ggml_cuda_tier_map_of(const ggml_tensor * ids) {
    const ggml_tensor * reshape = ids->op == GGML_OP_CPY ? ids->src[0] : nullptr;
    const ggml_tensor * rows    = reshape != nullptr && reshape->op == GGML_OP_RESHAPE ? reshape->src[0] : nullptr;
    if (rows == nullptr || rows->op != GGML_OP_GET_ROWS) {
        return nullptr;
    }
    const ggml_tensor * map = rows->src[0];
    return map->type == GGML_TYPE_F32 && map->ne[0] == 1 && ggml_is_contiguous(map) && map->buffer != nullptr &&
        ggml_backend_buffer_get_usage(map->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE ? map : nullptr;
}

// The tier kernels run a slot's expert from ONE stack, while the graph adds both
// stacks' products: they are exact only when the two maps give no expert a row in both stacks. Maps in device memory
// are read once a pair (a synchronous copy of the two small maps, model weights) and cached by their addresses and
// size; the entries of a CUDA buffer are dropped when it is freed (ggml_cuda_tier_maps_forget), so another model loaded
// at the same addresses is read afresh. Maps in host memory are read on every check and never cached (nothing tells
// when a host buffer is freed; the read is a small memcpy). Unknown maps or a failed copy: false, the paths decline.
// The device copy can be reached from a fusion check during a CUDA graph capture: if it fails there, the paths decline
// for that graph.
// (never destroyed: a buffer can be freed during exit, after file-scope statics are gone)
static std::mutex & ggml_cuda_tier_maps_mutex() {
    static std::mutex * mutex = new std::mutex();
    return *mutex;
}

static std::map<std::tuple<const void *, const void *, int64_t>, bool> & ggml_cuda_tier_maps_known() {
    static auto * known = new std::map<std::tuple<const void *, const void *, int64_t>, bool>();
    return *known;
}

void ggml_cuda_tier_maps_forget(const void * base, const size_t size) {
    const auto inside = [&](const void * p) {
        return (const char *) p >= (const char *) base && (const char *) p < (const char *) base + size;
    };
    std::lock_guard<std::mutex> lock(ggml_cuda_tier_maps_mutex());
    auto & known = ggml_cuda_tier_maps_known();
    for (auto it = known.begin(); it != known.end();) {
        if (inside(std::get<0>(it->first)) || inside(std::get<1>(it->first))) {
            it = known.erase(it);
        } else {
            ++it;
        }
    }
}

bool ggml_cuda_tier_maps_exclusive(const ggml_tensor * ids_lo, const ggml_tensor * ids_hi) {
    const ggml_tensor * map_lo = ggml_cuda_tier_map_of(ids_lo);
    const ggml_tensor * map_hi = ggml_cuda_tier_map_of(ids_hi);
    if (map_lo == nullptr || map_hi == nullptr || ggml_nelements(map_lo) != ggml_nelements(map_hi)) {
        return false;
    }
    // device maps: the cached verdict; host maps: no cache
    const bool cached = !ggml_backend_buffer_is_host(map_lo->buffer) && !ggml_backend_buffer_is_host(map_hi->buffer);
    std::unique_lock<std::mutex> lock(ggml_cuda_tier_maps_mutex(), std::defer_lock);
    auto & known = ggml_cuda_tier_maps_known();
    const std::tuple<const void *, const void *, int64_t> key(map_lo->data, map_hi->data, ggml_nelements(map_lo));
    if (cached) {
        lock.lock();
        const auto it = known.find(key);
        if (it != known.end()) {
            return it->second;
        }
    }
    const int64_t n = ggml_nelements(map_lo);
    std::vector<float> lo(n);
    std::vector<float> hi(n);
    // a map in host memory (weights kept on the host) is read directly, one in device memory copied
    const auto read = [&](const ggml_tensor * map, std::vector<float> & out) {
        if (ggml_backend_buffer_is_host(map->buffer)) {
            memcpy(out.data(), map->data, n*sizeof(float));
            return true;
        }
        if (cudaMemcpy(out.data(), map->data, n*sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    };
    if (!read(map_lo, lo) || !read(map_hi, hi)) {
        return false;
    }
    bool exclusive = true;
    for (int64_t e = 0; e < n && exclusive; ++e) {
        exclusive = !(lo[e] >= 0.0f && hi[e] >= 0.0f);
    }
    // (host maps are checked on every call: warn once for them)
    static std::atomic<bool> host_warned{false};
    if (!exclusive && (cached || !host_warned.exchange(true))) {
        GGML_LOG_WARN("%s: the tier maps %s / %s give an expert a row in both stacks: the fused tier paths decline them\n",
            __func__, map_lo->name, map_hi->name);
    }
    if (cached) {
        known[key] = exclusive;
    }
    return exclusive;
}

bool ggml_cuda_tier_group_shapes_ok(const ggml_tensor * up_lo, const ggml_tensor * up_hi,
        const ggml_tensor * gate_lo, const ggml_tensor * gate_hi, const ggml_tensor * dst) {
    if ((gate_lo == nullptr) != (gate_hi == nullptr)) {
        return false;
    }
    const ggml_tensor * w_lo   = up_lo->src[0];
    const ggml_tensor * w_hi   = up_hi->src[0];
    const ggml_tensor * x      = up_lo->src[1];
    const ggml_tensor * ids_lo = up_lo->src[2];
    const ggml_tensor * ids_hi = up_hi->src[2];
    if (!mmvq_tier_gen_types(w_lo->type, w_hi->type)) {
        return false;
    }
    const int64_t n_used = dst->ne[1];
    const int64_t n_tok  = dst->ne[2];
    // one input for both products: one row for every slot (gate / up) or one a slot (down)
    if (up_hi->src[1] != x || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || (x->ne[1] != 1 && x->ne[1] != n_used) ||
            x->ne[2] != n_tok || x->ne[3] != 1 || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || dst->ne[3] != 1 ||
            !ggml_are_same_shape(up_lo, dst) || !ggml_are_same_shape(up_hi, dst)) {
        return false;
    }
    const int64_t k = x->ne[0];
    if (k % ggml_blck_size(w_lo->type) != 0 || k % ggml_blck_size(w_hi->type) != 0 ||
            w_lo->ne[0] != k || w_hi->ne[0] != k || w_lo->ne[1] != dst->ne[0] || w_hi->ne[1] != dst->ne[0] ||
            w_lo->ne[3] != 1 || w_hi->ne[3] != 1 ||
            w_lo->nb[0] != ggml_type_size(w_lo->type) || w_hi->nb[0] != ggml_type_size(w_hi->type)) {
        return false;
    }
    for (const ggml_tensor * ids : { ids_lo, ids_hi }) {
        if (ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(ids) || ids->ne[0] != n_used || ids->ne[1] != n_tok ||
                ids->ne[2] != 1 || ids->ne[3] != 1) {
            return false;
        }
    }
    for (const ggml_tensor * w : { w_lo, w_hi }) {
        if (ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            return false;
        }
    }
    for (const ggml_tensor * node : { up_lo, up_hi, gate_lo, gate_hi }) {
        if (node != nullptr && (node->type != GGML_TYPE_F32 || ggml_get_src_scale(node, 0) != nullptr)) {
            return false;
        }
    }
    if (gate_lo != nullptr) {
        const ggml_tensor * g_lo = gate_lo->src[0];
        const ggml_tensor * g_hi = gate_hi->src[0];
        if (gate_lo->src[1] != x || gate_hi->src[1] != x || gate_lo->src[2] != ids_lo || gate_hi->src[2] != ids_hi ||
                g_lo->type != w_lo->type || g_hi->type != w_hi->type ||
                !ggml_are_same_shape(g_lo, w_lo) || !ggml_are_same_shape(g_hi, w_hi) ||
                !ggml_are_same_stride(g_lo, w_lo) || !ggml_are_same_stride(g_hi, w_hi) ||
                ggml_backend_buffer_get_usage(g_lo->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
                ggml_backend_buffer_get_usage(g_hi->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            return false;
        }
    }
    return ggml_cuda_tier_maps_exclusive(ids_lo, ids_hi);
}

// what ggml_cuda_mul_mat_id runs for one product at 2-8 tokens: mul_mat_vec_q_moe (not few-row MMQ, within MMVQ's batch
// limit for the type, not the rows layout)
static bool mmvq_tier_moe_product_ok(const ggml_tensor * mm, const int cc) {
    const ggml_tensor * w     = mm->src[0];
    const int64_t       n_tok = mm->ne[2];
    return !ggml_cuda_should_use_mmq_few(w, mm->src[1], mm->src[2], mm, cc) && n_tok >= 2 && n_tok <= MMVQ_MAX_BATCH_SIZE &&
        n_tok <= get_mmvq_mmid_max_batch(w->type, cc) && !mmvq_rows_layout(w->type);
}

bool ggml_cuda_mul_mat_vec_q_tier_moe_supported(const ggml_tensor * up_lo, const ggml_tensor * up_hi,
        const ggml_tensor * gate_lo, const ggml_tensor * gate_hi, const ggml_tensor * dst) {
    static const bool enabled = getenv("GGML_CUDA_NO_TIER_GEN") == nullptr;
    if (!enabled || dst->ne[2] < 2 || dst->ne[2] > MMVQ_MAX_BATCH_SIZE) {
        return false;
    }
    const int device = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[device].cc;
    if (ggml_cuda_info().devices[device].warp_size != 32 || !ggml_cuda_tier_group_shapes_ok(up_lo, up_hi, gate_lo, gate_hi, dst)) {
        return false;
    }
    for (const ggml_tensor * node : { up_lo, up_hi, gate_lo, gate_hi }) {
        if (node != nullptr && !mmvq_tier_moe_product_ok(node, cc)) {
            return false;
        }
    }
    return true;
}

void ggml_cuda_mul_mat_vec_q_tier_moe(ggml_backend_cuda_context & ctx, const ggml_tensor * up_lo, const ggml_tensor * up_hi,
        const ggml_tensor * gate_lo, const ggml_tensor * gate_hi, ggml_tensor * dst,
        const ggml_tensor * lookup_lo, const ggml_tensor * lookup_hi) {
    GGML_ASSERT(ggml_cuda_mul_mat_vec_q_tier_moe_supported(up_lo, up_hi, gate_lo, gate_hi, dst));
    const int64_t n_used = dst->ne[1];
    const int64_t n_tok  = dst->ne[2];
    ggml_cuda_tier_count(n_tok);

    // a lookup that was not run: the kernel maps the routed ids (src[1] of the GET_ROWS) through the map (src[0])
    for (const ggml_tensor * lookup : { lookup_lo, lookup_hi }) {
        if (lookup != nullptr) {
            const ggml_tensor * map = lookup->src[0];
            const ggml_tensor * raw = lookup->src[1];
            GGML_ASSERT(lookup->op == GGML_OP_GET_ROWS && map->type == GGML_TYPE_F32 && map->ne[0] == 1 &&
                    map->nb[1] % sizeof(float) == 0 && raw->type == GGML_TYPE_I32 && ggml_is_contiguous(raw) &&
                    ggml_nelements(raw) == n_used*n_tok);
        }
    }

    const ggml_tensor * w_lo   = up_lo->src[0];
    const ggml_tensor * w_hi   = up_hi->src[0];
    const ggml_tensor * x      = up_lo->src[1];
    const ggml_tensor * ids_lo = up_lo->src[2];
    const ggml_tensor * ids_hi = up_hi->src[2];

    // the input in the q8_1 form the separate launches read (mmvq_get_src1_q8_1: cached or quantised the same way)
    ggml_cuda_pool_alloc<char> x_q8_1_pool(ctx.pool());
    const void * x_q8_1 = mmvq_get_src1_q8_1(ctx, x, x_q8_1_pool, ctx.stream());

    // ggml_cuda_mul_mat_vec_q's strides with ids
    const int64_t s11 = GGML_PAD(x->ne[0], MATRIX_ROW_PADDING) / QK8_1;
    const size_t  ts_lo = ggml_type_size(w_lo->type);
    const size_t  ts_hi = ggml_type_size(w_hi->type);

    const auto run = [&](auto lo_tag, auto hi_tag) {
        constexpr ggml_type c_lo = decltype(lo_tag)::value;
        constexpr ggml_type c_hi = decltype(hi_tag)::value;
        mul_mat_vec_q_tier_moe_launch<c_lo, c_hi>(
            w_lo->data, w_hi->data, gate_lo ? gate_lo->src[0]->data : nullptr, gate_hi ? gate_hi->src[0]->data : nullptr,
            x_q8_1, (const int32_t *) (lookup_lo ? lookup_lo->src[1]->data : ids_lo->data),
            (const int32_t *) (lookup_hi ? lookup_hi->src[1]->data : ids_hi->data), (float *) dst->data,
            x->ne[0], dst->ne[0], n_used, n_tok,
            w_lo->nb[1] * ggml_cuda_src0_units(w_lo->type) / ts_lo, w_lo->nb[2] * ggml_cuda_src0_units(w_lo->type) / ts_lo,
            w_hi->nb[1] * ggml_cuda_src0_units(w_hi->type) / ts_hi, w_hi->nb[2] * ggml_cuda_src0_units(w_hi->type) / ts_hi,
            x->ne[1], x->ne[1]*s11, s11, dst->nb[2] / sizeof(float), dst->nb[1] / sizeof(float),
            lookup_lo ? n_used : ids_lo->nb[1] / sizeof(int32_t), lookup_hi ? n_used : ids_hi->nb[1] / sizeof(int32_t),
            lookup_lo ? (const float *) lookup_lo->src[0]->data : nullptr, lookup_hi ? (const float *) lookup_hi->src[0]->data : nullptr,
            lookup_lo ? lookup_lo->src[0]->nb[1] / sizeof(float) : 0, lookup_hi ? lookup_hi->src[0]->nb[1] / sizeof(float) : 0,
            ctx.stream());
    };
    const auto run_lo = [&](auto hi_tag) {
        if (w_lo->type == GGML_TYPE_T3_3) {
            run(std::integral_constant<ggml_type, GGML_TYPE_T3_3>{}, hi_tag);
        } else {
            run(std::integral_constant<ggml_type, GGML_TYPE_Q2_0>{}, hi_tag);
        }
    };
    // the rich stack: P5_0, or P5_2 (P5_0's codes and scales in P5_1's code bytes, the same arithmetic)
    if (w_hi->type == GGML_TYPE_P5_4) {
        run(std::integral_constant<ggml_type, GGML_TYPE_T3_7>{}, std::integral_constant<ggml_type, GGML_TYPE_P5_4>{});
    } else if (w_hi->type == GGML_TYPE_P5_2) {
        run_lo(std::integral_constant<ggml_type, GGML_TYPE_P5_2>{});
    } else {
        run_lo(std::integral_constant<ggml_type, GGML_TYPE_P5_0>{});
    }
}

bool ggml_cuda_mul_mat_vec_q_tier_any_supported(const ggml_tensor * up_lo, const ggml_tensor * up_hi,
        const ggml_tensor * gate_lo, const ggml_tensor * gate_hi, const ggml_tensor * dst) {
    // fork: also 2-8 tokens, and MMQ for one pair (the GLU stays its own node there)
    return ggml_cuda_mul_mat_vec_q_tier_supported(up_lo, up_hi, gate_lo, gate_hi, dst) ||
           ggml_cuda_mul_mat_vec_q_tier_gen_supported(up_lo, up_hi, gate_lo, gate_hi, dst) ||
           ggml_cuda_mul_mat_vec_q_tier_moe_supported(up_lo, up_hi, gate_lo, gate_hi, dst) ||
           (gate_lo == nullptr && ggml_cuda_mul_mat_q_tier_supported(up_lo, up_hi, dst));
}

void ggml_cuda_mul_mat_vec_q_tier_any(ggml_backend_cuda_context & ctx, const ggml_tensor * up_lo, const ggml_tensor * up_hi,
        const ggml_tensor * gate_lo, const ggml_tensor * gate_hi, ggml_tensor * dst,
        const ggml_tensor * lookup_lo, const ggml_tensor * lookup_hi) {
    // the fork's kernel wherever it applies (its path is unchanged), the generic-layout one elsewhere
    if (ggml_cuda_mul_mat_vec_q_tier_supported(up_lo, up_hi, gate_lo, gate_hi, dst)) {
        ggml_cuda_mul_mat_vec_q_tier(ctx, up_lo, up_hi, gate_lo, gate_hi, dst, lookup_lo, lookup_hi);
    } else if (ggml_cuda_mul_mat_vec_q_tier_gen_supported(up_lo, up_hi, gate_lo, gate_hi, dst)) {
        ggml_cuda_mul_mat_vec_q_tier_gen(ctx, up_lo, up_hi, gate_lo, gate_hi, dst, lookup_lo, lookup_hi);
    } else if (ggml_cuda_mul_mat_vec_q_tier_moe_supported(up_lo, up_hi, gate_lo, gate_hi, dst)) {
        ggml_cuda_mul_mat_vec_q_tier_moe(ctx, up_lo, up_hi, gate_lo, gate_hi, dst, lookup_lo, lookup_hi);
    } else {
        GGML_ASSERT(gate_lo == nullptr);
        ggml_cuda_mul_mat_q_tier(ctx, up_lo, up_hi, dst, lookup_lo, lookup_hi);
    }
}

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= ggml_cuda_mmvq_mmid_max_tokens(src0->type, ggml_cuda_info().devices[ggml_cuda_get_device()].cc, ne00));

    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    void          *  dst_d =                           dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        GGML_ASSERT( !ids || dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc));
        // several columns: only the scales of a coded weight's rows
        GGML_ASSERT(  ids || dst->ne[1] == 1 || (ggml_cuda_is_coded(src0->type) && fusion->x_scale &&
            !fusion->gate && !fusion->x_bias && !fusion->gate_bias && !fusion->gate_scale && !fusion->shared_up));
        // Scale fusion is only allowed for NVFP4 and the coded types as the cost of checking this at run-time in the prologue is
        // non-negligible for some models such as gpt-oss-20b
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_NVFP4 ||
            (ggml_cuda_is_coded(src0->type) && !ids));

        if (fusion->shared_up) {
            GGML_ASSERT(ids && fusion->gate && fusion->shared_gate && fusion->shared_dst);
            GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
            GGML_ASSERT(ne11 == 1 && ne03 == 1 && ne13 == 1);
            GGML_ASSERT(fusion->shared_up->type == src0->type && fusion->shared_gate->type == src0->type);
            GGML_ASSERT(ggml_are_same_shape(fusion->shared_up, fusion->shared_gate));
            GGML_ASSERT(ggml_is_contiguous(fusion->shared_up) && ggml_is_contiguous(fusion->shared_gate));
            GGML_ASSERT(fusion->shared_up->ne[0] == ne00 && fusion->shared_up->ne[1] == ne01);
            GGML_ASSERT(fusion->shared_up->nb[1] == nb01 && ggml_is_matrix(fusion->shared_up));
            GGML_ASSERT(fusion->shared_dst->type == dst->type && ggml_is_contiguous(fusion->shared_dst));
            GGML_ASSERT(fusion->shared_dst->ne[0] == ne0 && fusion->shared_dst->ne[1] == ne2);
            fusion_local.shared_up   = fusion->shared_up->data;
            fusion_local.shared_gate = fusion->shared_gate->data;
            fusion_local.shared_dst  = fusion->shared_dst->data;
            fusion_local.shared_stride_col_dst = fusion->shared_dst->nb[1] / ts_dst;
        }

        if (fusion->x_bias) {
            // F32, or BF16 for a BF16 result without ids and gate (e.g. the residual of MUL_MAT + ADD)
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32 ||
                (fusion->x_bias->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16 && !ids && !fusion->gate));
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias      = fusion->x_bias->data;
            fusion_local.x_bias_type = fusion->x_bias->type;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_cuda_scale_fits_fusion(fusion->x_scale, src0, ids != nullptr));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_cuda_scale_fits_fusion(fusion->gate_scale, src0, ids != nullptr));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    const void * src1_q8_1_d = mmvq_get_src1_q8_1(ctx, src1, src1_q8_1, stream);

    const int64_t s01 = src0->nb[1] * ggml_cuda_src0_units(src0->type) / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] * ggml_cuda_src0_units(src0->type) / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] * ggml_cuda_src0_units(src0->type) / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    // gate, up and SwiGLU of one expert stack at one token: the row layout of the tiered kernel, with no rich stack
    // (the sums of mul_mat_vec_q for a row, gate + 0.0f and up + 0.0f, SwiGLU)
    {
        static const bool tier_single = getenv("GGML_CUDA_NO_TIER_SINGLE") == nullptr;
        const int device = ggml_cuda_get_device();
        if (tier_single && dst->type == GGML_TYPE_F32 && ids && fusion && fusion->gate && !fusion->shared_up && !fusion->x_bias && !fusion->gate_bias &&
                !fusion->x_scale && !fusion->gate_scale && fusion->glu_op == GGML_GLU_OP_SWIGLU &&
                src0->type == GGML_TYPE_T3_2 && ncols_dst == 1 && ne03 == 1 && ne3 == 1 && ne13 == 1 &&
                (ne11 == 1 || ne11 == ne1) && ne00 % ggml_blck_size(src0->type) == 0 && ne00 / 32 <= 64 &&
                ggml_are_same_shape(fusion->gate, src0) && ids->ne[0] == ne1 && ggml_is_contiguous(ids) &&
                ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                ggml_backend_buffer_get_usage(fusion->gate->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                get_device_table_id(ggml_cuda_info().devices[device].cc) == MMVQ_PARAMETERS_GENERIC &&
                ggml_cuda_info().devices[device].warp_size == 32 && mmvq_rows_layout_enabled()) {
            mul_mat_vec_q_tier_launch<GGML_TYPE_T3_2, GGML_TYPE_P5_1>(
                src0->data, nullptr, fusion->gate->data, nullptr, src1_q8_1_d, ids_d, ids_d, (float *) dst_d,
                ne00, ne01, nchannels_dst, s01, s02, 0, 0,
                nchannels_y, stride_channel_y, stride_channel_dst,
                nullptr, nullptr, 0, 0,
                ncols_dst, stride_col_y, stride_col_dst, ids_stride, stream);
            return;
        }
    }

    mul_mat_vec_q_switch_type(
        src0->data, src0->type, src1_q8_1_d, ids_d, fusion_local, dst_d, dst->type, ne00,
        ne01,              ncols_dst,     ne0, s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_cuda_unit_qk(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, GGML_TYPE_F32, ne00, row_diff, src1_ncols, row_diff, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}
