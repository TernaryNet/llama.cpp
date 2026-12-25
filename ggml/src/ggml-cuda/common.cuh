#pragma once

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-cuda.h"

#include <cstdint>
#include <cstdlib>
#include <memory>

#if defined(GGML_USE_HIP)
#define GGML_COMMON_DECL_HIP
#define GGML_COMMON_IMPL_HIP
#else
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#if defined(GGML_USE_MUSA)
#define GGML_COMMON_DECL_MUSA
#define GGML_COMMON_IMPL_MUSA
#endif
#endif

#include <array>
#include <algorithm>
#include <cassert>
#include <cfloat>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(GGML_USE_HIP)
#include "vendors/hip.h"
#elif defined(GGML_USE_MUSA)
#include "vendors/musa.h"
#else
#include "vendors/cuda.h"
#endif // defined(GGML_USE_HIP)

#include "ggml-common.h"

#define STRINGIZE_IMPL(...) #__VA_ARGS__
#define STRINGIZE(...) STRINGIZE_IMPL(__VA_ARGS__)

#define WARP_SIZE 32
#define CUDART_HMAX   11070 // CUDA 11.7, min. ver. for which __hmax and __hmax2 are known to work (may be higher than needed)
#define CUDART_HMASK  12000 // CUDA 12.0, min. ver. for half2 -> uint mask comparisons

#define GGML_CUDA_CC_PASCAL          600
#define GGML_CUDA_CC_DP4A            610 // minimum compute capability for __dp4a, an intrinsic for byte-wise dot products
#define GGML_CUDA_CC_VOLTA           700
#define GGML_CUDA_CC_TURING          750
#define GGML_CUDA_CC_AMPERE          800
#define GGML_CUDA_CC_AMPERE_GA10X    860
#define GGML_CUDA_CC_ORIN            870
#define GGML_CUDA_CC_ADA_LOVELACE    890
#define GGML_CUDA_CC_HOPPER          900
// While BW spans CC 1000, 1100 & 1200, we are integrating Tensor Core instructions available to 1200 family, see
// https://docs.nvidia.com/cutlass/media/docs/cpp/blackwell_functionality.html#blackwell-sm120-gemms
#define GGML_CUDA_CC_BLACKWELL       1200
#define GGML_CUDA_CC_GB10            1210
#define GGML_CUDA_CC_RUBIN           1300
#define GGML_CUDA_CC_OFFSET_AMD      0x1000000
#define GGML_CUDA_CC_OFFSET_MTHREADS 0x0100000
#define GGML_CUDA_CC_IS_NVIDIA(cc)   (cc < GGML_CUDA_CC_OFFSET_MTHREADS)

// AMD
// GCN/CDNA, wave size is 64
#define GGML_CUDA_CC_GCN4       (GGML_CUDA_CC_OFFSET_AMD + 0x803)  // Tonga, Fiji, Polaris, minimum for fast fp16
#define GGML_CUDA_CC_VEGA       (GGML_CUDA_CC_OFFSET_AMD + 0x900)  // Vega56/64, minimum for fp16 dual issue
#define GGML_CUDA_CC_VEGA20     (GGML_CUDA_CC_OFFSET_AMD + 0x906)  // MI50/Radeon VII, minimum for dp4a
#define GGML_CUDA_CC_GFX909     (GGML_CUDA_CC_OFFSET_AMD + 0x909)  // GCN APU
#define GGML_CUDA_CC_GFX90C     (GGML_CUDA_CC_OFFSET_AMD + 0x90c)  // GCN APU
#define GGML_CUDA_CC_CDNA1      (GGML_CUDA_CC_OFFSET_AMD + 0x908)  // MI100, minimum for MFMA, acc registers
#define GGML_CUDA_CC_CDNA2      (GGML_CUDA_CC_OFFSET_AMD + 0x90a)  // MI210 (gfx90a), minimum acc register renaming
#define GGML_CUDA_CC_CDNA3      (GGML_CUDA_CC_OFFSET_AMD + 0x942)  // MI300
#define GGML_CUDA_CC_CDNA4      (GGML_CUDA_CC_OFFSET_AMD + 0x950)  // MI350X/MI355X

// RDNA removes MFMA, dp4a, xnack, acc registers, wave size is 32
#define GGML_CUDA_CC_RDNA1      (GGML_CUDA_CC_OFFSET_AMD + 0x1010) // RX 5000
#define GGML_CUDA_CC_RDNA2      (GGML_CUDA_CC_OFFSET_AMD + 0x1030) // RX 6000, minimum for dp4a
#define GGML_CUDA_CC_RDNA3      (GGML_CUDA_CC_OFFSET_AMD + 0x1100) // RX 7000, minimum for WMMA
#define GGML_CUDA_CC_RDNA3_5    (GGML_CUDA_CC_OFFSET_AMD + 0x1150) // AI 370, AI Max 395 laptops.
#define GGML_CUDA_CC_RDNA4_M    (GGML_CUDA_CC_OFFSET_AMD + 0x1170) // gfx117X
#define GGML_CUDA_CC_RDNA4      (GGML_CUDA_CC_OFFSET_AMD + 0x1200) // RX 9000

#define GGML_CUDA_CC_IS_AMD(cc)     (cc >= GGML_CUDA_CC_OFFSET_AMD)
#define GGML_CUDA_CC_IS_RDNA(cc)    (cc >= GGML_CUDA_CC_RDNA1)
#define GGML_CUDA_CC_IS_RDNA1(cc)   (cc >= GGML_CUDA_CC_RDNA1 && cc < GGML_CUDA_CC_RDNA2)
#define GGML_CUDA_CC_IS_RDNA2(cc)   (cc >= GGML_CUDA_CC_RDNA2 && cc < GGML_CUDA_CC_RDNA3)
#define GGML_CUDA_CC_IS_RDNA3_0(cc) (cc >= GGML_CUDA_CC_RDNA3 && cc < GGML_CUDA_CC_RDNA3_5)
#define GGML_CUDA_CC_IS_RDNA3_5(cc) (cc >= GGML_CUDA_CC_RDNA3_5 && cc < GGML_CUDA_CC_RDNA4_M)
#define GGML_CUDA_CC_IS_RDNA3(cc)   (GGML_CUDA_CC_IS_RDNA3_0(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc))
#define GGML_CUDA_CC_IS_RDNA4_M(cc) (cc >= GGML_CUDA_CC_RDNA4_M && cc < GGML_CUDA_CC_RDNA4)
#define GGML_CUDA_CC_IS_RDNA4(cc)   (cc >= GGML_CUDA_CC_RDNA4)
#define GGML_CUDA_CC_IS_GCN_APU(cc) ((cc) == GGML_CUDA_CC_GFX909 || (cc) == GGML_CUDA_CC_GFX90C)
#define GGML_CUDA_CC_IS_GCN(cc)     ((cc > GGML_CUDA_CC_OFFSET_AMD && cc < GGML_CUDA_CC_CDNA1) || GGML_CUDA_CC_IS_GCN_APU(cc))
#define GGML_CUDA_CC_IS_CDNA(cc)    (!GGML_CUDA_CC_IS_GCN_APU(cc) && cc >= GGML_CUDA_CC_CDNA1 && cc < GGML_CUDA_CC_RDNA1)
#define GGML_CUDA_CC_IS_CDNA1(cc)   (GGML_CUDA_CC_IS_CDNA(cc) && cc >= GGML_CUDA_CC_CDNA1 && cc < GGML_CUDA_CC_CDNA2)
#define GGML_CUDA_CC_IS_CDNA2(cc)   (GGML_CUDA_CC_IS_CDNA(cc) && cc >= GGML_CUDA_CC_CDNA2 && cc < GGML_CUDA_CC_CDNA3)
#define GGML_CUDA_CC_IS_CDNA3(cc)   (GGML_CUDA_CC_IS_CDNA(cc) && cc >= GGML_CUDA_CC_CDNA3 && cc < GGML_CUDA_CC_CDNA4)
#define GGML_CUDA_CC_IS_CDNA4(cc)   (GGML_CUDA_CC_IS_CDNA(cc) && cc >= GGML_CUDA_CC_CDNA4 && cc < GGML_CUDA_CC_RDNA1)

// Moore Threads
#define MUSART_HMASK 40300 // MUSA rc4.3, min. ver. for half2 -> uint mask comparisons

#define GGML_CUDA_CC_QY1 (GGML_CUDA_CC_OFFSET_MTHREADS + 0x210) // MTT S80, MTT S3000
#define GGML_CUDA_CC_QY2 (GGML_CUDA_CC_OFFSET_MTHREADS + 0x220) // MTT S4000
#define GGML_CUDA_CC_PH1 (GGML_CUDA_CC_OFFSET_MTHREADS + 0x310) // MTT S5000

#define GGML_CUDA_CC_IS_MTHREADS(cc) (cc >= GGML_CUDA_CC_OFFSET_MTHREADS && cc < GGML_CUDA_CC_OFFSET_AMD)
#define GGML_CUDA_CC_IS_QY1(cc)      (cc >= GGML_CUDA_CC_QY1 && cc < GGML_CUDA_CC_QY2)
#define GGML_CUDA_CC_IS_QY2(cc)      (cc >= GGML_CUDA_CC_QY2 && cc < GGML_CUDA_CC_PH1)
#define GGML_CUDA_CC_IS_PH1(cc)      (cc >= GGML_CUDA_CC_PH1)

#if !defined(GGML_USE_HIP) && (defined(GGML_USE_MUSA) || CUDART_VERSION >= 11070)
#    define GGML_CUDA_USE_CUB
#endif  // !defined(GGML_USE_HIP) && (defined(GGML_USE_MUSA) || CUDART_VERSION >= 11070)

// PDL host-side support (cudaLaunchKernelEx) requires CUDART >= 11.8.
// However, this has been bugged in CTK < 12.3 for MSVC builds, see
// https://github.com/ggml-org/llama.cpp/pull/22522#discussion_r3302393293
// __CUDA_ARCH__  is undefined in host passes; GPU arch check happens in device-side code.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && \
    (CUDART_VERSION >= 12030 || (!(defined(_MSC_VER) && !defined(__clang__)) && CUDART_VERSION >= 11080))
#    define GGML_CUDA_USE_PDL
#endif  // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && (CUDART_VERSION >= 12030 || (!(defined(_MSC_VER) && !defined(__clang__)) && CUDART_VERSION >= 11080))

constexpr ggml_cuda_thread_mask_t GGML_CUDA_FULL_THREAD_MASK = (ggml_cuda_thread_mask_t)0xffffffffffffffffULL;

static __device__ __forceinline__ void ggml_cuda_syncwarp() {
#ifndef GGML_USE_HIP
    __syncwarp();
#endif // GGML_USE_HIP
}

static __device__ __forceinline__ void ggml_cuda_prefetch_l2(const void * p) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
#else
    GGML_UNUSED(p);
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}

static __device__ __forceinline__ void ggml_cuda_pdl_sync() {
#if defined(GGML_CUDA_USE_PDL) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
    cudaGridDependencySynchronize();
#endif // defined(GGML_CUDA_USE_PDL) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
}

static __device__ __forceinline__ void ggml_cuda_pdl_lc() {
#if defined(GGML_CUDA_USE_PDL) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
    cudaTriggerProgrammaticLaunchCompletion();
#endif // defined(GGML_CUDA_USE_PDL) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
}

// PDL and __restrict__ need to be mutually exclusive, see https://github.com/ggml-org/llama.cpp/pull/24030
# if (defined(GGML_CUDA_USE_PDL) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER)
# define GGML_CUDA_RESTRICT
# else
# define GGML_CUDA_RESTRICT __restrict__
# endif // defined(GGML_CUDA_USE_PDL) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER

#ifdef __CUDA_ARCH_LIST__
constexpr bool ggml_cuda_has_arch_impl(int) {
    return false;
}

template<class ... Archs>
constexpr bool ggml_cuda_has_arch_impl(const int arch, const int first, Archs... rest) {
    return arch == first || ggml_cuda_has_arch_impl(arch, rest...);
}

constexpr bool ggml_cuda_has_arch(const int arch) {
    return ggml_cuda_has_arch_impl(arch, __CUDA_ARCH_LIST__);
}

constexpr int ggml_cuda_highest_compiled_arch_impl(const int /*arch*/, const int cur) {
    if (cur == 0) {
        return -1;
    }
    return cur;
}

template<class ... Archs>
constexpr int ggml_cuda_highest_compiled_arch_impl(const int arch, const int cur, const int first, Archs... rest) {
    if (first <= arch && first > cur) {
        return ggml_cuda_highest_compiled_arch_impl(arch, first, rest...);
    } else {
        return ggml_cuda_highest_compiled_arch_impl(arch, cur, rest...);
    }
}

constexpr int ggml_cuda_highest_compiled_arch(const int arch) {
    return ggml_cuda_highest_compiled_arch_impl(arch, 0, __CUDA_ARCH_LIST__);
}
#else
static int ggml_cuda_highest_compiled_arch(const int arch) {
    return arch;
}
#endif // __CUDA_ARCH_LIST__

// ---------------------------------------------------------------------------------------------------------

#define MATRIX_ROW_PADDING 512 // last row of quant. matrices is a multiple of this to avoid out-of-bounds memory accesses

#define GGML_CUDA_MAX_STREAMS 8

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg);

#define CUDA_CHECK_GEN(err, success, error_fn)                                      \
     do {                                                                           \
        auto err_ = (err);                                                          \
        if (err_ != (success)) {                                                    \
            ggml_cuda_error(#err, __func__, __FILE__, __LINE__, error_fn(err_));    \
        }                                                                           \
    } while (0)

#define CUDA_CHECK(err) CUDA_CHECK_GEN(err, cudaSuccess, cudaGetErrorString)


#if CUDART_VERSION >= 12000 || defined(GGML_USE_MUSA)
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        return cublasGetStatusString(err);
    }
#else
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        switch (err) {
            case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
            case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
            case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
            case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
            case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
            case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
            case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
            case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
            case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
            default: return "unknown error";
        }
    }
#endif // CUDART_VERSION >= 12000

#define CUBLAS_CHECK(err) CUDA_CHECK_GEN(err, CUBLAS_STATUS_SUCCESS, cublas_get_error_str)

#ifdef GGML_USE_NCCL
#define NCCL_CHECK(err) CUDA_CHECK_GEN(err, ncclSuccess, ncclGetErrorString)
#endif // GGML_USE_NCCL

#if !defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_VMM)
static const char * cu_get_error_str(CUresult err) {
    const char * err_str;
    cuGetErrorString(err, &err_str);
    return err_str;
}
#define CU_CHECK(err) CUDA_CHECK_GEN(err, CUDA_SUCCESS, cu_get_error_str)
#endif

#if !defined(GGML_USE_HIP)
#    define CUDA_SET_SHARED_MEMORY_LIMIT(kernel, nbytes)                                                       \
        do {                                                                                                   \
            static bool shared_memory_limit_raised[GGML_CUDA_MAX_DEVICES] = { false };                         \
            const int   id                                                = ggml_cuda_get_device();            \
            if (!shared_memory_limit_raised[id]) {                                                             \
                CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, nbytes)); \
                shared_memory_limit_raised[id] = true;                                                         \
            }                                                                                                  \
        } while (0)
#else
#    define CUDA_SET_SHARED_MEMORY_LIMIT(kernel, nbytes) \
        do {                                             \
            GGML_UNUSED(nbytes);                         \
        } while (0)
#endif // !defined(GGML_USE_HIP)

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA)
#define GGML_CUDA_ASSUME(x) __builtin_assume(x)
#else
#define GGML_CUDA_ASSUME(x)
#endif // CUDART_VERSION >= 11010

#if (!defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_VMM)) || (defined(GGML_USE_HIP) && !defined(GGML_HIP_NO_VMM))
#define GGML_USE_VMM
#endif // (!defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_VMM)) || (defined(GGML_USE_HIP) && !defined(GGML_HIP_NO_VMM))

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL
#define FP16_AVAILABLE
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL

#if defined(FP16_AVAILABLE) && __CUDA_ARCH__ != 610
#define FAST_FP16_AVAILABLE
#endif // defined(FP16_AVAILABLE) && __CUDA_ARCH__ != 610

#if defined(GGML_USE_HIP) && defined(CDNA) && !defined(GGML_HIP_NO_MMQ_MFMA)
#define AMD_MFMA_AVAILABLE
#endif // defined(GGML_USE_HIP) && defined(CDNA) && !defined(GGML_HIP_NO_MMQ_MFMA)

#if defined(GGML_USE_HIP) && (defined(RDNA4) || defined(RDNA4_M))
#define AMD_WMMA_128B_AVAILABLE
#endif // defined(GGML_USE_HIP) && (defined(RDNA4) || defined(RDNA4_M))

#if defined(GGML_USE_HIP) && defined(RDNA3)
#define AMD_WMMA_256B_AVAILABLE
#endif // defined(GGML_USE_HIP) && defined(RDNA3)

#if defined(AMD_WMMA_128B_AVAILABLE) || defined(AMD_WMMA_256B_AVAILABLE)
#define AMD_WMMA_AVAILABLE
#endif // defined(AMD_WMMA_128B_AVAILABLE) || defined(AMD_WMMA_256B_AVAILABLE)

// The Volta instructions are in principle available on Turing or newer but they are effectively unusable:
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
#define VOLTA_MMA_AVAILABLE
#endif // !defined(GGML_USE_HIP) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
#define TURING_MMA_AVAILABLE
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
#define AMPERE_MMA_AVAILABLE
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE

#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_BLACKWELL && __CUDA_ARCH__ < GGML_CUDA_CC_RUBIN
#    define BLACKWELL_MMA_AVAILABLE
#endif // !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_BLACKWELL

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
#define CP_ASYNC_AVAILABLE
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE

#if !defined(GGML_CUDA_NO_FA) && !(defined(GGML_USE_MUSA) && __MUSA_ARCH__ < 220)
#define FLASH_ATTN_AVAILABLE
#endif // !defined(GGML_CUDA_NO_FA) && !(defined(GGML_USE_MUSA) && __MUSA_ARCH__ < 220)

static bool fp16_available(const int cc) {
    return ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_PASCAL ||
        (GGML_CUDA_CC_IS_MTHREADS(cc) && cc >= GGML_CUDA_CC_PH1);
}

static bool fast_fp16_available(const int cc) {
    return GGML_CUDA_CC_IS_AMD(cc) ||
        (GGML_CUDA_CC_IS_NVIDIA(cc) && fp16_available(cc) && ggml_cuda_highest_compiled_arch(cc) != 610) ||
        (GGML_CUDA_CC_IS_MTHREADS(cc) && fp16_available(cc));
}

// To be used for feature selection of external libraries, e.g. cuBLAS.
static bool fast_fp16_hardware_available(const int cc) {
    return (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_PASCAL && cc != 610) || GGML_CUDA_CC_IS_AMD(cc) ||
        (GGML_CUDA_CC_IS_MTHREADS(cc) && cc >= GGML_CUDA_CC_QY2);
}

// To be used for feature selection of external libraries, e.g. cuBLAS.
static bool fp16_mma_hardware_available(const int cc) {
    return (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_VOLTA) ||
        GGML_CUDA_CC_IS_CDNA(cc) || GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || GGML_CUDA_CC_IS_RDNA4(cc) ||
        (GGML_CUDA_CC_IS_MTHREADS(cc) && cc >= GGML_CUDA_CC_QY2);
}

// To be used for feature selection of external libraries, e.g. cuBLAS.
static bool fast_bf16_hardware_available(const int cc) {
        return (GGML_CUDA_CC_IS_AMD(cc) && (cc >= GGML_CUDA_CC_RDNA3 || GGML_CUDA_CC_IS_CDNA(cc)))
            || (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE);
}

static bool bf16_mma_hardware_available(const int cc) {
    return (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE) ||
        GGML_CUDA_CC_IS_CDNA(cc) || cc >= GGML_CUDA_CC_RDNA3 ||
        (GGML_CUDA_CC_IS_MTHREADS(cc) && cc >= GGML_CUDA_CC_PH1);
}

static bool fp32_mma_hardware_available(const int cc) {
    return GGML_CUDA_CC_IS_CDNA(cc);
}

static bool amd_mfma_available(const int cc) {
#if !defined(GGML_HIP_NO_MMQ_MFMA)
    return GGML_CUDA_CC_IS_CDNA(cc);
#else
    return false;
#endif //!defined(GGML_HIP_NO_MMQ_MFMA)
}

static bool amd_wmma_available(const int cc) {
    return GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || GGML_CUDA_CC_IS_RDNA4(cc);
}

static bool volta_mma_available(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_VOLTA;
}

static bool turing_mma_available(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_TURING;
}

static bool ampere_mma_available(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE;
}

static bool cp_async_available(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE;
}

static bool blackwell_mma_available(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_BLACKWELL &&
           ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_RUBIN;
}

static bool fp8_mma_hardware_available(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_ADA_LOVELACE && cc < GGML_CUDA_CC_RUBIN;
}

// Checks whether the tensor's base data pointer and higher-dimensional strides are byte-aligned to `alignment` bytes.
static bool ggml_cuda_is_aligned(const ggml_tensor * tensor, const size_t alignment) {
    GGML_ASSERT(tensor != nullptr);
    return (reinterpret_cast<uintptr_t>(tensor->data) % alignment) == 0 &&
           tensor->nb[1] % alignment == 0 &&
           tensor->nb[2] % alignment == 0 &&
           tensor->nb[3] % alignment == 0;
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

static constexpr __device__ int ggml_cuda_get_physical_warp_size() {
#if defined(GGML_USE_HIP) && (defined(__GFX9__) || defined(__GFX8__))
    return 64;
#else
    return 32;
#endif // defined(GGML_USE_HIP) && (defined(__GFX9__) || defined(__GFX8__))
}

// Maximum number of bytes that can be copied in a single instruction.
static constexpr __device__ int ggml_cuda_get_max_cpy_bytes() {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return 16;
#else
#if __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    return 16;
#else
    return 8;
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
}

template <typename T>
static __device__ __forceinline__ T ggml_cuda_shfl(T value, int src_lane, int width = ggml_cuda_get_physical_warp_size(), ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __shfl_sync(mask, value, src_lane, width);
}

template <typename T>
static __device__ __forceinline__ T ggml_cuda_shfl_up(T value, unsigned delta, int width = ggml_cuda_get_physical_warp_size(), ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __shfl_up_sync(mask, value, delta, width);
}

template <typename T>
static __device__ __forceinline__ T ggml_cuda_shfl_xor(T value, int lane_mask, int width = ggml_cuda_get_physical_warp_size(), ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __shfl_xor_sync(mask, value, lane_mask, width);
}

static __device__ __forceinline__ ggml_cuda_thread_mask_t ggml_cuda_ballot(int predicate, ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __ballot_sync(mask, predicate);
}

static __device__ __forceinline__ int ggml_cuda_popc(ggml_cuda_thread_mask_t x) {
    static_assert(sizeof(ggml_cuda_thread_mask_t) == 4 || sizeof(ggml_cuda_thread_mask_t) == 8, "unsupported thread mask type");
    if constexpr (sizeof(ggml_cuda_thread_mask_t) == 4) {
        return __popc(x);
    } else {
        return __popcll(x);
    }
}
template<typename T> static __device__ __forceinline__ int ggml_cuda_popc(T x) = delete; // Makes implicit type casts result in an error.

static __device__ __forceinline__ int ggml_cuda_all(int predicate, ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __all_sync(mask, predicate);
}

static __device__ __forceinline__ int ggml_cuda_any(int predicate, ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __any_sync(mask, predicate);
}

[[noreturn]]
static __device__ void no_device_code(
    const char * file_name, const int line, const char * function_name, const int arch, const char * arch_list) {

#if defined(GGML_USE_HIP)
    printf("%s:%d: ERROR: HIP kernel %s has no device code compatible with HIP arch %d.\n",
           file_name, line, function_name, arch);
    GGML_UNUSED(arch_list);
#else
    printf("%s:%d: ERROR: CUDA kernel %s has no device code compatible with CUDA arch %d. ggml-cuda.cu was compiled for: %s\n",
           file_name, line, function_name, arch, arch_list);
#endif // defined(GGML_USE_HIP)
    __trap();

    GGML_UNUSED(no_device_code); // suppress unused function warning
}

#ifdef __CUDA_ARCH__
#define NO_DEVICE_CODE no_device_code(__FILE__, __LINE__, __FUNCTION__, __CUDA_ARCH__, STRINGIZE(__CUDA_ARCH_LIST__))
#else
#define NO_DEVICE_CODE //GGML_ABORT("NO_DEVICE_CODE not valid in host code.")
#endif // __CUDA_ARCH__

// The compiler is always able to unroll loops if they contain continue expressions.
// In such cases loop unrolling can still be achieved via recursion:
template <int n>
struct ggml_cuda_unroll {
    template <typename Func, typename... Args>
    __device__ void operator()(const Func & f, Args... args) const {
        f(n - 1, args...);
        ggml_cuda_unroll<n - 1>{}(f, args...);
    }
};

template <>
struct ggml_cuda_unroll<1> {
    template <typename Func, typename... Args>
    __device__ void operator()(const Func & f, Args... args) const {
        f(0, args...);
    }
};

// If only_lane0_is_used is set to true, then the performance can be better but only lane 0 is guaranteed to have the correct result.
template<typename T, int width, bool only_lane0_is_used = false>
static __device__ __forceinline__ T warp_reduce_sum_impl(T x) {
#if defined(GGML_USE_HIP)
    if constexpr (width <= 64 && width <= ggml_cuda_get_physical_warp_size()) {
        static_assert(width >= 2 && width <= 64 && (width & (width - 1)) == 0, "width must be a power of two between 2 and 64");
        x += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_1032>(x);
        if constexpr (width >= 4) {
            x += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_2301>(x);
        }
        if constexpr (width >= 8) {
            x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_HALF_MIRROR>(x);
        }
        if constexpr (width >= 16) {
            x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_ROR_8>(x);
        }
        if constexpr (width == 64) {
            x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_BCAST_15>(x);
            x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_BCAST_31>(x);
            if constexpr (only_lane0_is_used) {
                return ggml_hip_dpp_update<GGML_HIP_DPP_WAVE_ROR_1>(x);
            } else {
                return ggml_cuda_shfl(x, 63, 64);
            }
        }
        if constexpr (width == 32) {
            return x + ggml_hip_swizzle<GGML_HIP_SWIZZLE_SWAP16>(x);
        }
        return x;
    } else
#endif // defined(GGML_USE_HIP)
    {
#pragma unroll
        for (int offset = width/2; offset > 0; offset >>= 1) {
            x += ggml_cuda_shfl_xor(x, offset, width);
        }
        return x;
    }
}

template<int width = WARP_SIZE, bool only_lane0_is_used = false>
static __device__ __forceinline__ int warp_reduce_sum(int x) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    return __reduce_add_sync(GGML_CUDA_FULL_THREAD_MASK, x);
#else
    return warp_reduce_sum_impl<int, width, only_lane0_is_used>(x);
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
}

template<int width = WARP_SIZE, bool only_lane0_is_used = false>
static __device__ __forceinline__ float warp_reduce_sum(float x) {
    return warp_reduce_sum_impl<float, width, only_lane0_is_used>(x);
}

template<int width = WARP_SIZE, bool only_lane0_is_used = false>
static __device__ __forceinline__ float2 warp_reduce_sum(float2 a) {
    a.x = warp_reduce_sum_impl<float, width, only_lane0_is_used>(a.x);
    a.y = warp_reduce_sum_impl<float, width, only_lane0_is_used>(a.y);
    return a;
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ half2 warp_reduce_sum(half2 a) {
#ifdef FP16_AVAILABLE
#pragma unroll
    for (int offset = width/2; offset > 0; offset >>= 1) {
        a = __hadd2(a, ggml_cuda_shfl_xor(a, offset, width));
    }
    return a;

#else
    NO_DEVICE_CODE;
    return a;
#endif // FP16_AVAILABLE
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ int warp_reduce_all(int x) {
    if (width == ggml_cuda_get_physical_warp_size()) {
        return ggml_cuda_all(x);
    } else {
#pragma unroll
        for (int offset = width/2; offset > 0; offset >>= 1) {
            x = ggml_cuda_shfl_xor(x, offset, width) && x;
        }
        return x;
    }
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ int warp_reduce_any(int x) {
    if (width == ggml_cuda_get_physical_warp_size()) {
        return ggml_cuda_any(x);
    } else {
#pragma unroll
        for (int offset = width/2; offset > 0; offset >>= 1) {
            x = ggml_cuda_shfl_xor(x, offset, width) || x;
        }
        return x;
    }
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ float warp_reduce_max(float x) {
#pragma unroll
    for (int offset = width/2; offset > 0; offset >>= 1) {
        x = fmaxf(x, ggml_cuda_shfl_xor(x, offset, width));
    }
    return x;
}

template<typename T, int width = WARP_SIZE>
static __device__ __forceinline__ T warp_prefix_inclusive_sum(T x) {
    const int lane_id = threadIdx.x % width;
#pragma unroll
    for (int offset = 1; offset < width; offset <<= 1) {
        const T t = ggml_cuda_shfl_up(x, offset, width);
        if (lane_id >= offset) {
            x += t;
        }
    }
    return x;
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ float2 warp_prefix_inclusive_sum(float2 a) {
    const int lane_id = threadIdx.x % width;
#pragma unroll
    for (int offset = 1; offset < width; offset <<= 1) {
        const float t_x = ggml_cuda_shfl_up(a.x, offset, width);
        const float t_y = ggml_cuda_shfl_up(a.y, offset, width);
        if (lane_id >= offset) {
            a.x += t_x;
            a.y += t_y;
        }
    }
    return a;
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ half2 warp_prefix_inclusive_sum(half2 a) {
#ifdef FP16_AVAILABLE
    const int lane_id = threadIdx.x % width;
#pragma unroll
    for (int offset = 1; offset < width; offset <<= 1) {
        const half2 t = ggml_cuda_shfl_up(a, offset, width);
        if (lane_id >= offset) {
            a = __hadd2(a, t);
        }
    }
    return a;

#else
    NO_DEVICE_CODE;
    return a;
#endif // FP16_AVAILABLE
}

enum class block_reduce_method {
    MAX,
    SUM,
};

template<block_reduce_method method_t, typename T>
struct block_reduce_policy;

template <typename T, typename... Ts>
inline constexpr bool is_any = (std::is_same_v<T, Ts> || ...);

template<typename...>
inline constexpr bool ggml_cuda_dependent_false_v = false;

template <typename T> struct block_reduce_policy<block_reduce_method::SUM, T> {
    static __device__ T reduce(T val) {
        if constexpr(is_any<T, float, float2, half2, int>) {
            return warp_reduce_sum(val);
        } else {
            static_assert(ggml_cuda_dependent_false_v<T>, "Unsupported type for block reduce sum");
        }
    }

    static __device__ T sentinel() {
        if constexpr (std::is_same_v<T, float>) {
            return 0.0f;
        } else if constexpr (std::is_same_v<T, float2>) {
            return make_float2(0.0f, 0.0f);
        } else if constexpr (std::is_same_v<T, half2>) {
            return make_half2(0.0f, 0.0f);
        } else if constexpr (std::is_same_v<T, int>) {
            return 0;
        } else {
            static_assert(ggml_cuda_dependent_false_v<T>, "Unsupported type for block reduce sum");
        }
    }
};

template <typename T> struct block_reduce_policy<block_reduce_method::MAX, T> {
    static __device__ T reduce(T val) {
        if constexpr (is_any<T, float, half2>) {
            return warp_reduce_max(val);
        } else {
            static_assert(ggml_cuda_dependent_false_v<T>, "Unsupported type for block reduce max");
        }
    }

    static __device__ T sentinel() {
        if constexpr (std::is_same_v<T, float>) {
            return -INFINITY;
        } else if constexpr (std::is_same_v<T, half2>) {
            return make_half2(-INFINITY, -INFINITY);
        } else {
            static_assert(ggml_cuda_dependent_false_v<T>, "Unsupported type for block reduce max");
        }
    }
};

template <block_reduce_method reduce_method_t, const unsigned int block_size_template = 0, typename T>
static __device__ T block_reduce(T val, [[maybe_unused]] T * shared_vals) {
    // for multi-warp reductions, callers must not reuse shared_vals until all reads from this invocation have completed
    val                           = block_reduce_policy<reduce_method_t, T>::reduce(val);
    const unsigned int block_size = block_size_template == 0 ? blockDim.x : block_size_template;
    if (block_size > WARP_SIZE) {
        assert((block_size <= 1024) && (block_size % WARP_SIZE) == 0);
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            shared_vals[warp_id] = val;
        }
        __syncthreads();
        val = block_reduce_policy<reduce_method_t, T>::sentinel();
        if (lane_id < (static_cast<int>(block_size) / WARP_SIZE)) {
            val = shared_vals[lane_id];
        }
        return block_reduce_policy<reduce_method_t, T>::reduce(val);
    }

    return val;
}

static __device__ __forceinline__ half ggml_cuda_hmax(const half a, const half b) {
#ifdef FP16_AVAILABLE

#if !defined(GGML_USE_HIP) && CUDART_VERSION < CUDART_HMAX
    return __float2half(fmaxf(__half2float(a), __half2float(b)));
#else
    return __hmax(a, b);
#endif // !defined(GGML_USE_HIP) && CUDART_VERSION < CUDART_HMAX

#else
   NO_DEVICE_CODE;
   GGML_UNUSED(b);
   return a;
#endif // FP16_AVAILABLE
}

static __device__ __forceinline__ half2 ggml_cuda_hmax2(const half2 a, const half2 b) {
#if defined(GGML_USE_HIP)
    return half2(__hmax(a.x, b.x), __hmax(a.y, b.y));
#elif CUDART_VERSION >= CUDART_HMAX
    return __hmax2(a, b);
#else
    half2 ret;
    reinterpret_cast<half&>(ret.x) = __float2half(fmaxf( __low2float(a),  __low2float(b)));
    reinterpret_cast<half&>(ret.y) = __float2half(fmaxf(__high2float(a), __high2float(b)));
    return ret;
#endif
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ half2 warp_reduce_max(half2 x) {
#pragma unroll
   for (int offset = width/2; offset > 0; offset >>= 1) {
       x = ggml_cuda_hmax2(x, ggml_cuda_shfl_xor(x, offset, width));
   }
   return x;
}

#if (defined(CUDART_VERSION) && CUDART_VERSION < CUDART_HMASK) || defined(GGML_USE_HIP) || \
    (defined(MUSART_VERSION) && MUSART_VERSION < MUSART_HMASK)
static __device__ __forceinline__ uint32_t __hgt2_mask(const half2 a, const half2 b) {
    const uint32_t mask_low  = 0x0000FFFF * (float( __low2half(a)) > float( __low2half(b)));
    const uint32_t mask_high = 0xFFFF0000 * (float(__high2half(a)) > float(__high2half(b)));
    return mask_low | mask_high;
}
#endif // (defined(CUDART_VERSION) && CUDART_VERSION < CUDART_HMASK) || defined(GGML_USE_HIP) || (defined(MUSART_VERSION) && MUSART_VERSION < MUSART_HMASK)

static __device__ __forceinline__ int ggml_cuda_dp4a(const int a, const int b, int c) {
#if defined(GGML_USE_HIP)
#if defined(CDNA) || defined(RDNA2) || defined(__gfx906__)
    c = __builtin_amdgcn_sdot4(a, b, c, false);
#elif defined(RDNA3) || defined(RDNA4_M) || defined(RDNA4)
    c = __builtin_amdgcn_sudot4( true, a, true, b, c, false);
#elif defined(RDNA1) || defined(__gfx900__)
    int tmp1;
    int tmp2;
    asm("\n \
        v_mul_i32_i24 %1, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0 src1_sel:BYTE_0 \n \
        v_mul_i32_i24 %2, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1 src1_sel:BYTE_1 \n \
        v_add3_u32 %0, %1, %2, %0 \n \
        v_mul_i32_i24 %1, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_2 src1_sel:BYTE_2 \n \
        v_mul_i32_i24 %2, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_3 src1_sel:BYTE_3 \n \
        v_add3_u32 %0, %1, %2, %0 \n \
        "
        : "+v"(c), "=&v"(tmp1), "=&v"(tmp2)
        : "v"(a), "v"(b)
    );
#else
    const int8x4_t va = reinterpret_cast<const int8x4_t&>(a);
    const int8x4_t vb = reinterpret_cast<const int8x4_t&>(b);
    c += va[0] * vb[0] + va[1] * vb[1] + va[2] * vb[2] + va[3] * vb[3];
#endif
    return c;

#else // defined(GGML_USE_HIP)

#if __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A || defined(GGML_USE_MUSA)
    return __dp4a(a, b, c);
#else // __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A || defined(GGML_USE_MUSA)
    const int8_t * a8 = (const int8_t *) &a;
    const int8_t * b8 = (const int8_t *) &b;
    return c + a8[0]*b8[0] + a8[1]*b8[1] + a8[2]*b8[2] + a8[3]*b8[3];
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A || defined(GGML_USE_MUSA)

#endif // defined(GGML_USE_HIP)
}

static __device__ __forceinline__ void ggml_cuda_mad(float & acc, const float v, const float u) {
    acc += v*u;
}

static __device__ __forceinline__ void ggml_cuda_mad(float & acc, const float2 v, const float2 u) {
    acc += v.x*u.x;
    acc += v.y*u.y;
}

#if defined(GGML_USE_HIP) && (defined(RDNA2) || defined(RDNA3) || defined(RDNA4_M) || defined(RDNA4) || defined(__gfx906__) || defined(CDNA))
#define V_DOT2_F32_F16_AVAILABLE
#endif // defined(GGML_USE_HIP) && (defined(RDNA2) || defined(RDNA3) || defined(RDNA4_M) || defined(RDNA4) || defined(__gfx906__) || defined(CDNA))

static __device__ __forceinline__ void ggml_cuda_mad(float & acc, const half2 v, const half2 u) {
#ifdef V_DOT2_F32_F16_AVAILABLE
    asm volatile("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(acc) : "v"(v), "v"(u));
#else
#ifdef FAST_FP16_AVAILABLE
    const float2 tmp = __half22float2(v*u);
    acc += tmp.x + tmp.y;
#else
    const float2 tmpv = __half22float2(v);
    const float2 tmpu = __half22float2(u);
    acc += tmpv.x * tmpu.x;
    acc += tmpv.y * tmpu.y;
#endif // FAST_FP16_AVAILABLE
#endif // V_DOT2_F32_F16_AVAILABLE
}

static __device__ __forceinline__ void ggml_cuda_mad(half2 & acc, const half2 v, const half2 u) {
#ifdef FAST_FP16_AVAILABLE
    acc += v*u;
#else
    const float2 tmpv = __half22float2(v);
    const float2 tmpu = __half22float2(u);
    float2 tmpacc = __half22float2(acc);
    tmpacc.x += tmpv.x * tmpu.x;
    tmpacc.y += tmpv.y * tmpu.y;
    acc = make_half2(tmpacc.x, tmpacc.y);
#endif // FAST_FP16_AVAILABLE
}

// Aligned memory transfers of 8/16 bytes can be faster than 2 transfers with 4 bytes, especially on AMD.
// Important: do not use this function if dst and src both point at registers.
//     Due to the strict aliasing rule the compiler can do incorrect optimizations if src and dst have different types.
//     The function is intended for copies between registers and SRAM/VRAM to make the compiler emit the right instructions.
//     If dst and src point at different address spaces then they are guaranteed to not be aliased.
// With PDL the source may be written by the previous kernel, __restrict__ would let the compiler hoist the load
//     above ggml_cuda_pdl_sync() as a read-only (non-coherent) load, see GGML_CUDA_RESTRICT.
template <int nbytes, int alignment = 0>
static __device__ __forceinline__ void ggml_cuda_memcpy_1(void * GGML_CUDA_RESTRICT dst, const void * GGML_CUDA_RESTRICT src) {
    static_assert(
        nbytes <= ggml_cuda_get_max_cpy_bytes() || alignment == 0,
        "You are misusing the alignment parameter for ggml_cuda_memcpy_1. "
        "The intent is for the parameter is only as a workaround if either one of the pointers is not properly aligned. "
        "If you use it to do more bytes per copy than ggml_cuda_max_cpy_bytes() the reads and writes may not be coalesced. "
        "Call ggml_cuda_memcpy_1 in a loop instead.");
    if constexpr (alignment != 0) {
        static_assert(nbytes % alignment == 0, "bad alignment");
    }
    constexpr int nb_per_cpy = alignment == 0 ? nbytes : alignment;

#pragma unroll
    for (int i = 0; i < nbytes/nb_per_cpy; ++i) {
        if constexpr (nb_per_cpy == 1) {
            ((char *) dst)[i] = ((const char *) src)[i];
        } else if constexpr (nb_per_cpy == 2) {
            ((short *) dst)[i] = ((const short *) src)[i];
        } else if constexpr (nb_per_cpy == 4) {
            ((int *) dst)[i] = ((const int *) src)[i];
        } else if constexpr (nb_per_cpy == 8) {
            ((int2 *) dst)[i] = ((const int2 *) src)[i];
        } else if constexpr (nb_per_cpy == 16) {
            ((int4 *) dst)[i] = ((const int4 *) src)[i];
        } else {
            static_assert(nbytes == 0 && nbytes == -1, "bad nbytes");
        }
    }
}

static __device__ __forceinline__ float ggml_cuda_e8m0_to_fp32(uint8_t x) {
#if CUDART_VERSION >= 12080
    const nv_bfloat16 e = __nv_cvt_e8m0_to_bf16raw(x);
    return (float) e;
#else
    uint32_t bits;
    if (x == 0) {
        bits = 0x00400000;
    } else {
        bits = (uint32_t) x << 23;
    }

    float result;
    memcpy(&result, &bits, sizeof(float));
    return result;
#endif // CUDART_VERSION >= 12050
}

static __device__ __forceinline__ float ggml_cuda_ue4m3_to_fp32(uint8_t x) {
#if defined(GGML_USE_HIP) && defined(CDNA3) && defined(FP8_AVAILABLE)
    // ROCm does not support fp8 in software on devices with fp8 hardware,
    // but CDNA3 supports only e4m3_fnuz (no inf).
    const uint32_t bits = x * (x != 0x7F && x != 0xFF); // Convert NaN to 0.0f to match CPU implementation.
    const __hip_fp8_e4m3_fnuz xf = *reinterpret_cast<const __hip_fp8_e4m3_fnuz *>(&bits);
    return static_cast<float>(xf);
#else
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP)
    const uint32_t bits = x * (x != 0x7F && x != 0xFF); // Convert NaN to 0.0f to match CPU implementation.
    const __nv_fp8_e4m3 xf = *reinterpret_cast<const __nv_fp8_e4m3 *>(&bits);
    return static_cast<float>(xf) / 2;
#else
    if (x == 0 || (x == 0x7F && x != 0xFF)) { // Convert NaN to 0.0f
        return 0.0f;
    }
    const int exp = (x >> 3) & 0xF;
    const int man = x & 0x7;
    float raw;
    if (exp == 0) {
        raw = ldexpf((float) man, -9);
    } else {
        raw = ldexpf(1.0f + (float) man / 8.0f, exp - 7);
    }
    return static_cast<float>(raw / 2);
#endif // defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP)
#endif // defined(GGML_USE_HIP) && defined(CDNA3) && defined(FP8_AVAILABLE) && HIP_VERSION >= 60200000
}

static __host__ __device__ __forceinline__ float ggml_cuda_f8_e4m3_to_fp32(uint8_t x) {
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    __nv_fp8_e4m3 xf;
    xf.__x = x;
    return static_cast<float>(xf);
#else
    const uint8_t magnitude = x & 0x7F;
    if (magnitude == 0x7F) {
        return NAN;
    }

    const int exp = (magnitude >> 3) & 0x0F;
    const int man = magnitude & 0x07;
    float value;
    if (exp == 0) {
        value = ldexpf((float) man, -9);
    } else {
        value = ldexpf(1.0f + (float) man / 8.0f, exp - 7);
    }
    return x & 0x80 ? -value : value;
#endif // defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}

static __host__ __device__ __forceinline__ uint8_t ggml_cuda_fp32_to_f8_e4m3(float x) {
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
#elif !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__MUSA_ARCH__)
    // ggml_cuda_cast also runs on the host, where __float2int_rn is not available.
    return ggml_fp32_to_f8_e4m3(x);
#else
    const uint8_t sign = signbit(x) ? 0x80 : 0;
    x = fabsf(x);

    if (isnan(x)) {
        return sign | 0x7F;
    }
    if (x == 0.0f) {
        return sign;
    }
    if (isinf(x) || x >= 448.0f) {
        return sign | 0x7E;
    }
    if (x < 0.015625f) {
        return sign | (uint8_t) __float2int_rn(x * 512.0f);
    }

    int exp;
    const float mantissa = frexpf(x, &exp) * 2.0f;
    int encoded_exp = exp + 6;
    int encoded_man = __float2int_rn((mantissa - 1.0f) * 8.0f);
    if (encoded_man == 8) {
        encoded_man = 0;
        encoded_exp++;
    }
    if (encoded_exp > 15 || (encoded_exp == 15 && encoded_man > 6)) {
        return sign | 0x7E;
    }
    return sign | (uint8_t) (encoded_exp << 3) | (uint8_t) encoded_man;
#endif // defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}

static __device__ __forceinline__ uint8_t ggml_cuda_fp32_to_ue4m3(float x) {
#if defined(BLACKWELL_MMA_AVAILABLE) // This is used for NVFP4 subblock scale quantizations only
    if (!(x > 0.0f)) {
        return 0;
    }
    const __nv_fp8_e4m3 xf(x);
    return xf.__x;
#else
     GGML_UNUSED(x);
     NO_DEVICE_CODE; // Used only for NVFP4 Scales for Activations, only for Blackwell
#endif // defined(BLACKWELL_MMA_AVAILABLE)
}

__device__ __forceinline__ uint8_t ggml_cuda_float_to_fp4_e2m1(float x, float e) {
    const uint8_t sign_bit = (x < 0.0f) << 3;
    float         ax       = fabsf(x) * e;

    // Positive LUT
    static constexpr float pos_lut[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };

    int   best_i   = 0;
    float best_err = fabsf(ax - pos_lut[0]);

#pragma unroll
    for (int i = 1; i < 8; ++i) {
        const float err = fabsf(ax - pos_lut[i]);
        if (err < best_err) {
            best_err = err;
            best_i   = i;
        }
    }

    return static_cast<uint8_t>(best_i | sign_bit);
}

// See https://gmplib.org/~tege/divcnst-pldi94.pdf figure 4.1.
// Precompute mp (m' in the paper) and L such that division
// can be computed using a multiply (high 32b of 64b result)
// and a shift:
//
// n/d = (mulhi(n, mp) + n) >> L;
static const uint3 init_fastdiv_values(uint64_t d_64) {
    GGML_ASSERT(d_64 != 0);
    GGML_ASSERT(d_64 <= std::numeric_limits<uint32_t>::max());

    uint32_t d = (uint32_t)d_64;

    // compute L = ceil(log2(d));
    uint32_t L = 0;
    while (L < 32 && (uint32_t{ 1 } << L) < d) {
        L++;
        if (L == 32) {
            // Shifting uint32_t by 32 to the right is undefined behavior.
            // On NVIDIA it will produce 0.
            // On AMD the value by which is shifted is masked with & 31 so it is shifting by 0 bits.
            GGML_ABORT("undefined behavior in fastdiv");
        }
    }

    uint32_t mp = (uint32_t) ((uint64_t{ 1 } << 32) * ((uint64_t{ 1 } << L) - d) / d + 1);
    // pack divisor as well to reduce error surface
    return make_uint3(mp, L, d);
}

static __device__ __forceinline__ uint32_t fastdiv(uint32_t n, const uint3 fastdiv_values) {
    // expects fastdiv_values to contain <mp, L, divisor> in <x, y, z>
    // fastdiv_values.z is unused and optimized away by the compiler.
    // Compute high 32 bits of n * mp
    const uint32_t hi = __umulhi(n, fastdiv_values.x);
    // add n, apply bit shift
    return (hi + n) >> fastdiv_values.y;
}

static __device__ __forceinline__ uint32_t fastmodulo(uint32_t n, const uint3 fastdiv_values) {
    // expects  fastdiv_values to contain <mp, L, divisor> in <x, y, z> (see init_fastdiv_values)
    return n - fastdiv(n, fastdiv_values) * fastdiv_values.z;
}

// Calculate both division and modulo at once, returns <n/divisor, n%divisor>
static __device__ __forceinline__ uint2 fast_div_modulo(uint32_t n, const uint3 fastdiv_values) {
    // expects  fastdiv_values to contain <mp, L, divisor> in <x, y, z> (see init_fastdiv_values)
    const uint32_t div_val = fastdiv(n, fastdiv_values);
    const uint32_t mod_val = n - div_val * fastdiv_values.z;
    return make_uint2(div_val, mod_val);
}

typedef void (*dequantize_kernel_t)(const void * vx, const int64_t ib, const int iqs, float2 & v);

template<typename dst_t>
using dequantize_kq_t = void (*)(const void * vx, const int64_t ib, dst_t * y, const int tid);

static __device__ __forceinline__ float get_alibi_slope(
    const float max_bias, const uint32_t h, const uint32_t n_head_log2, const float m0, const float m1
) {
    if (max_bias <= 0.0f) {
        return 1.0f;
    }
    const float base = h < n_head_log2 ? m0 : m1;
    const int   exph = h < n_head_log2 ? h + 1 : 2*(h - n_head_log2) + 1;

    return powf(base, exph);
}

template <ggml_type type>
struct ggml_cuda_type_traits;

template<>
struct ggml_cuda_type_traits<GGML_TYPE_F16> {
    static constexpr int qk = 1;
    static constexpr int qr = 1;
    static constexpr int bs = sizeof(ggml_half);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q1_0> {
    static constexpr int qk = QK1_0;
    static constexpr int qr = QR1_0;
    static constexpr int qi = QI1_0;
    static constexpr int bs = sizeof(block_q1_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_T3_1> {
    static constexpr int qk = QK_T3_1;
    static constexpr int qr = QR_T3_1;
    static constexpr int qi = QI_T3_1;
    static constexpr int bs = sizeof(block_t3_1);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_T3_3> {
    static constexpr int qk = QK_T3_3;
    static constexpr int qr = QR_T3_3;
    static constexpr int qi = QI_T3_3;
    static constexpr int bs = sizeof(block_t3_3);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_U9_1> {
    static constexpr int qk = QK_U9_1;
    static constexpr int qr = QR_U9_1;
    static constexpr int qi = QI_U9_1;
    static constexpr int bs = sizeof(block_u9_1);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_T3_4> {
    static constexpr int qk = QK_T3_4;
    static constexpr int qr = QR_T3_4;
    static constexpr int qi = QI_T3_4;
    static constexpr int bs = sizeof(block_t3_4);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_U9_2> {
    static constexpr int qk = QK_U9_2;
    static constexpr int qr = QR_U9_2;
    static constexpr int qi = QI_U9_2;
    static constexpr int bs = sizeof(block_u9_2);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_U27_1> {
    static constexpr int qk = QK_U27_1;
    static constexpr int qr = QR_U27_1;
    static constexpr int qi = QI_U27_1;
    static constexpr int bs = sizeof(block_u27_1);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_U27_2> {
    static constexpr int qk = QK_U27_2;
    static constexpr int qr = QR_U27_2;
    static constexpr int qi = QI_U27_2;
    static constexpr int bs = sizeof(block_u27_2);
};

// fork: U27_1 with a fourth part
template<>
struct ggml_cuda_type_traits<GGML_TYPE_U81_1> {
    static constexpr int qk = QK_U81_1;
    static constexpr int qr = QR_U81_1;
    static constexpr int qi = QI_U81_1;
    static constexpr int bs = sizeof(block_u81_1);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_T3_2> {
    static constexpr int qk = QK_T3_2;
    static constexpr int qr = QR_T3_2;
    static constexpr int qi = QI_T3_2;
    static constexpr int bs = sizeof(block_t3_2);
};

// T3_2 (fork): the fixed scale grid D[k] = fp32(2^((k - K0) / S)) * 2^-C, D[0] = 0 (S = 32, C = 0, K0 = 328: D[k] = fp32(2^((k - 328) / 32))), generated by
// t3_2_grid.py: the same literals as ggml-quants.c and ggml-cpu/quants.c (bit-identical). Plain device data, as the
// grids of the IQ types: a __constant__ array in this header gives every CUDA file of the backend a constant bank, and
// every kernel of the backend then runs longer, whether it reads the grid or not (H100: about 0.4 us a kernel, 4 % of
// a decode step of 1,300 kernels). Prefill with the MMQ tiles is not slower for it.
[[maybe_unused]] static const __device__ float t3_2_grid[256] = {
    0x0p+0f, 0x1.b7f770p-11f, 0x1.c199bep-11f, 0x1.cb720ep-11f, 0x1.d5818ep-11f, 0x1.dfc974p-11f,
    0x1.ea4afap-11f, 0x1.f50766p-11f, 0x1.000000p-10f, 0x1.059b0ep-10f, 0x1.0b5586p-10f, 0x1.11301ep-10f,
    0x1.172b84p-10f, 0x1.1d4874p-10f, 0x1.2387a6p-10f, 0x1.29e9e0p-10f, 0x1.306fe0p-10f, 0x1.371a74p-10f,
    0x1.3dea64p-10f, 0x1.44e086p-10f, 0x1.4bfdaep-10f, 0x1.5342b6p-10f, 0x1.5ab07ep-10f, 0x1.6247ecp-10f,
    0x1.6a09e6p-10f, 0x1.71f75ep-10f, 0x1.7a1148p-10f, 0x1.82589ap-10f, 0x1.8ace54p-10f, 0x1.93737cp-10f,
    0x1.9c4918p-10f, 0x1.a5503cp-10f, 0x1.ae89fap-10f, 0x1.b7f770p-10f, 0x1.c199bep-10f, 0x1.cb720ep-10f,
    0x1.d5818ep-10f, 0x1.dfc974p-10f, 0x1.ea4afap-10f, 0x1.f50766p-10f, 0x1.000000p-9f, 0x1.059b0ep-9f,
    0x1.0b5586p-9f, 0x1.11301ep-9f, 0x1.172b84p-9f, 0x1.1d4874p-9f, 0x1.2387a6p-9f, 0x1.29e9e0p-9f,
    0x1.306fe0p-9f, 0x1.371a74p-9f, 0x1.3dea64p-9f, 0x1.44e086p-9f, 0x1.4bfdaep-9f, 0x1.5342b6p-9f,
    0x1.5ab07ep-9f, 0x1.6247ecp-9f, 0x1.6a09e6p-9f, 0x1.71f75ep-9f, 0x1.7a1148p-9f, 0x1.82589ap-9f,
    0x1.8ace54p-9f, 0x1.93737cp-9f, 0x1.9c4918p-9f, 0x1.a5503cp-9f, 0x1.ae89fap-9f, 0x1.b7f770p-9f,
    0x1.c199bep-9f, 0x1.cb720ep-9f, 0x1.d5818ep-9f, 0x1.dfc974p-9f, 0x1.ea4afap-9f, 0x1.f50766p-9f,
    0x1.000000p-8f, 0x1.059b0ep-8f, 0x1.0b5586p-8f, 0x1.11301ep-8f, 0x1.172b84p-8f, 0x1.1d4874p-8f,
    0x1.2387a6p-8f, 0x1.29e9e0p-8f, 0x1.306fe0p-8f, 0x1.371a74p-8f, 0x1.3dea64p-8f, 0x1.44e086p-8f,
    0x1.4bfdaep-8f, 0x1.5342b6p-8f, 0x1.5ab07ep-8f, 0x1.6247ecp-8f, 0x1.6a09e6p-8f, 0x1.71f75ep-8f,
    0x1.7a1148p-8f, 0x1.82589ap-8f, 0x1.8ace54p-8f, 0x1.93737cp-8f, 0x1.9c4918p-8f, 0x1.a5503cp-8f,
    0x1.ae89fap-8f, 0x1.b7f770p-8f, 0x1.c199bep-8f, 0x1.cb720ep-8f, 0x1.d5818ep-8f, 0x1.dfc974p-8f,
    0x1.ea4afap-8f, 0x1.f50766p-8f, 0x1.000000p-7f, 0x1.059b0ep-7f, 0x1.0b5586p-7f, 0x1.11301ep-7f,
    0x1.172b84p-7f, 0x1.1d4874p-7f, 0x1.2387a6p-7f, 0x1.29e9e0p-7f, 0x1.306fe0p-7f, 0x1.371a74p-7f,
    0x1.3dea64p-7f, 0x1.44e086p-7f, 0x1.4bfdaep-7f, 0x1.5342b6p-7f, 0x1.5ab07ep-7f, 0x1.6247ecp-7f,
    0x1.6a09e6p-7f, 0x1.71f75ep-7f, 0x1.7a1148p-7f, 0x1.82589ap-7f, 0x1.8ace54p-7f, 0x1.93737cp-7f,
    0x1.9c4918p-7f, 0x1.a5503cp-7f, 0x1.ae89fap-7f, 0x1.b7f770p-7f, 0x1.c199bep-7f, 0x1.cb720ep-7f,
    0x1.d5818ep-7f, 0x1.dfc974p-7f, 0x1.ea4afap-7f, 0x1.f50766p-7f, 0x1.000000p-6f, 0x1.059b0ep-6f,
    0x1.0b5586p-6f, 0x1.11301ep-6f, 0x1.172b84p-6f, 0x1.1d4874p-6f, 0x1.2387a6p-6f, 0x1.29e9e0p-6f,
    0x1.306fe0p-6f, 0x1.371a74p-6f, 0x1.3dea64p-6f, 0x1.44e086p-6f, 0x1.4bfdaep-6f, 0x1.5342b6p-6f,
    0x1.5ab07ep-6f, 0x1.6247ecp-6f, 0x1.6a09e6p-6f, 0x1.71f75ep-6f, 0x1.7a1148p-6f, 0x1.82589ap-6f,
    0x1.8ace54p-6f, 0x1.93737cp-6f, 0x1.9c4918p-6f, 0x1.a5503cp-6f, 0x1.ae89fap-6f, 0x1.b7f770p-6f,
    0x1.c199bep-6f, 0x1.cb720ep-6f, 0x1.d5818ep-6f, 0x1.dfc974p-6f, 0x1.ea4afap-6f, 0x1.f50766p-6f,
    0x1.000000p-5f, 0x1.059b0ep-5f, 0x1.0b5586p-5f, 0x1.11301ep-5f, 0x1.172b84p-5f, 0x1.1d4874p-5f,
    0x1.2387a6p-5f, 0x1.29e9e0p-5f, 0x1.306fe0p-5f, 0x1.371a74p-5f, 0x1.3dea64p-5f, 0x1.44e086p-5f,
    0x1.4bfdaep-5f, 0x1.5342b6p-5f, 0x1.5ab07ep-5f, 0x1.6247ecp-5f, 0x1.6a09e6p-5f, 0x1.71f75ep-5f,
    0x1.7a1148p-5f, 0x1.82589ap-5f, 0x1.8ace54p-5f, 0x1.93737cp-5f, 0x1.9c4918p-5f, 0x1.a5503cp-5f,
    0x1.ae89fap-5f, 0x1.b7f770p-5f, 0x1.c199bep-5f, 0x1.cb720ep-5f, 0x1.d5818ep-5f, 0x1.dfc974p-5f,
    0x1.ea4afap-5f, 0x1.f50766p-5f, 0x1.000000p-4f, 0x1.059b0ep-4f, 0x1.0b5586p-4f, 0x1.11301ep-4f,
    0x1.172b84p-4f, 0x1.1d4874p-4f, 0x1.2387a6p-4f, 0x1.29e9e0p-4f, 0x1.306fe0p-4f, 0x1.371a74p-4f,
    0x1.3dea64p-4f, 0x1.44e086p-4f, 0x1.4bfdaep-4f, 0x1.5342b6p-4f, 0x1.5ab07ep-4f, 0x1.6247ecp-4f,
    0x1.6a09e6p-4f, 0x1.71f75ep-4f, 0x1.7a1148p-4f, 0x1.82589ap-4f, 0x1.8ace54p-4f, 0x1.93737cp-4f,
    0x1.9c4918p-4f, 0x1.a5503cp-4f, 0x1.ae89fap-4f, 0x1.b7f770p-4f, 0x1.c199bep-4f, 0x1.cb720ep-4f,
    0x1.d5818ep-4f, 0x1.dfc974p-4f, 0x1.ea4afap-4f, 0x1.f50766p-4f, 0x1.000000p-3f, 0x1.059b0ep-3f,
    0x1.0b5586p-3f, 0x1.11301ep-3f, 0x1.172b84p-3f, 0x1.1d4874p-3f, 0x1.2387a6p-3f, 0x1.29e9e0p-3f,
    0x1.306fe0p-3f, 0x1.371a74p-3f, 0x1.3dea64p-3f, 0x1.44e086p-3f, 0x1.4bfdaep-3f, 0x1.5342b6p-3f,
    0x1.5ab07ep-3f, 0x1.6247ecp-3f, 0x1.6a09e6p-3f, 0x1.71f75ep-3f, 0x1.7a1148p-3f, 0x1.82589ap-3f,
    0x1.8ace54p-3f, 0x1.93737cp-3f, 0x1.9c4918p-3f, 0x1.a5503cp-3f,
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q2_0> {
    static constexpr int qk = QK2_0;
    static constexpr int qr = QR2_0;
    static constexpr int qi = QI2_0;
    static constexpr int bs = sizeof(block_q2_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_P5_1> {
    static constexpr int qk = QK_P5_1;
    static constexpr int qr = QR_P5_1;
    static constexpr int qi = QI_P5_1;
    static constexpr int bs = sizeof(block_p5_1);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_P5_2> {
    static constexpr int qk = QK_P5_2;
    static constexpr int qr = QR_P5_2;
    static constexpr int qi = QI_P5_2;
    static constexpr int bs = sizeof(block_p5_2);
};

// P5_4 / T3_7 (fork): CUDA runs them in P5_2's / T3_3's 128-weight units (5 to a 640-weight block), with those types'
// traits, so every launch, tile and order is theirs; bs is never used for addressing them (ggml_cuda_unit_offset)
template<>
struct ggml_cuda_type_traits<GGML_TYPE_P5_4> {
    static constexpr int qk = QK_P5_2;
    static constexpr int qr = QR_P5_2;
    static constexpr int qi = QI_P5_2;
    static constexpr int bs = sizeof(block_p5_2);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_T3_7> {
    static constexpr int qk = QK_T3_3;
    static constexpr int qr = QR_T3_3;
    static constexpr int qi = QI_T3_3;
    static constexpr int bs = sizeof(block_t3_3);
};

// src0 strides in blocks -> in CUDA units: 5 units to a P5_4 / T3_7 block, 1 for every other type
static __host__ __device__ __forceinline__ int64_t ggml_cuda_src0_units(const ggml_type type) {
    return type == GGML_TYPE_P5_4 || type == GGML_TYPE_T3_7 ? 5 : 1;
}

// the weights of one CUDA unit (128 for P5_4 / T3_7, the block size otherwise)
static __host__ __forceinline__ int64_t ggml_cuda_unit_qk(const ggml_type type) {
    return ggml_blck_size(type) / ggml_cuda_src0_units(type);
}

// the byte offset of unit u (for P5_4 / T3_7 the start of its 640-weight block)
template <ggml_type type>
static __device__ __forceinline__ size_t ggml_cuda_unit_offset(const int64_t u) {
    if constexpr (type == GGML_TYPE_P5_4) {
        return (size_t) (u / 5) * sizeof(block_p5_4);
    } else if constexpr (type == GGML_TYPE_T3_7) {
        return (size_t) (u / 5) * sizeof(block_t3_7);
    } else {
        return (size_t) u * ggml_cuda_type_traits<type>::bs;
    }
}

// P5_1 (fork): the high bytes of the four 16-bit lanes of te, to as [te.b1, to.b1, te.b3, to.b3] (one PRMT on CUDA;
// HIP / MUSA, untested, get the equivalent shift-and-mask, as stock code keeps __byte_perm off those builds).
static __device__ __forceinline__ uint32_t p5_1_hi_bytes(const uint32_t te, const uint32_t to) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return ((te >> 8) & 0x00FF00FFu) | (to & 0xFF00FF00u);
#else
    return __byte_perm(te, to, 0x7351);
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
}

// P5_1 (fork): the 32 codes of chunk c (0..3) as 8 ints of 4 unsigned digits u = code + 2 (0..4); int k holds chunk
// weights 4k..4k+3 (byte j = weight 4k+j), so it pairs with get_int_b4(q8_1.qs, k). SWAR: two 16-bit lanes a register,
// t = 5*f never carries across a lane, the digit is a lane's high byte. Needs the block 4-byte aligned (40-byte blocks).
static __device__ __forceinline__ void p5_1_unpack_chunk(const block_p5_1 * __restrict__ bp, const int c, int * __restrict__ out) {
    const uint32_t * w = (const uint32_t *) bp;
    const uint32_t ga = w[2*c + 0];
    const uint32_t gb = w[2*c + 1];
    const uint32_t h0 = w[8];
    const uint32_t h1 = w[9]; // bits 16..31 are d

    uint32_t e = ga & 0x00FE00FEu;
    uint32_t o = (ga >> 8) & 0x00FE00FEu;
#pragma unroll
    for (int n = 0; n < 3; ++n) {
        const uint32_t te = 5u*e;
        const uint32_t to = 5u*o;
        out[n] = (int) p5_1_hi_bytes(te, to);
        e = te & 0x00FF00FFu;
        o = to & 0x00FF00FFu;
    }
    e = gb & 0x00FE00FEu;
    o = (gb >> 8) & 0x00FE00FEu;
#pragma unroll
    for (int n = 0; n < 3; ++n) {
        const uint32_t te = 5u*e;
        const uint32_t to = 5u*o;
        out[3 + n] = (int) p5_1_hi_bytes(te, to);
        e = te & 0x00FF00FFu;
        o = to & 0x00FF00FFu;
    }
    // pairs: lane j = P_j << 3, P_j = bit 0 of byte j of A | bit 0 of byte j of B << 1 | 3 bits of H << 2
    const uint32_t hc = (uint32_t) ((((uint64_t) h1 << 32) | h0) >> (12*c));
    e = (((hc & 0x1C7u)*0x8020u) & 0x00E000E0u) | ((ga & 0x00010001u) << 3) | ((gb & 0x00010001u) << 4);
    o = (((hc & 0xE38u)*0x1004u) & 0x00E000E0u) | (((ga >> 8) & 0x00010001u) << 3) | (((gb >> 8) & 0x00010001u) << 4);
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint32_t te = 5u*e;
        const uint32_t to = 5u*o;
        out[6 + n] = (int) p5_1_hi_bytes(te, to);
        e = te & 0x00FF00FFu;
        o = to & 0x00FF00FFu;
    }
}

// P5_1 (fork): the signed code of weight i (0..127) of a block, scalar (dequantize / get_rows).
static __device__ __forceinline__ int p5_1_code(const block_p5_1 * __restrict__ bp, const int i) {
    const uint8_t * b = (const uint8_t *) bp;
    const int c = i / 32;
    const int r = i % 32;
    int f;
    int n;
    if (r < 24) {
        const int g  = r / 12;
        const int rr = r % 12;
        n = rr / 4;
        f = b[8*c + 4*g + rr % 4] & 0xFE;
    } else {
        const int j   = (r - 24) % 4;
        const int bit = 12*c + 3*j;
        const int hb  = (b[32 + bit/8] | (b[32 + bit/8 + 1] << 8)) >> (bit % 8);
        n = (r - 24) / 4;
        f = ((b[8*c + j] & 1) | ((b[8*c + 4 + j] & 1) << 1) | ((hb & 7) << 2)) << 3;
    }
    for (int k = 0; k < n; ++k) {
        f = (5*f) & 0xFF;
    }
    return ((5*f) >> 8) - 2;
}

// P5_2 (fork): P5_1's chunk unpack (the 32 codes of chunk c as 8 ints of 4 digits u = code + 2) on a 42-byte block,
// 2-byte aligned: P5_1's code words read as two 16-bit halves (qs at byte 0, d[0..1] at bytes 38..41). The pair field's
// top 16 bits (bytes 36, 37) are b16[18]; P5_1's h1 >> 16 (its scale) is never read by the pair decode.
static __device__ __forceinline__ void p5_2_unpack_chunk(const block_p5_2 * __restrict__ bp, const int c, int * __restrict__ out) {
    const uint16_t * b16 = (const uint16_t *) bp;
    const uint32_t ga = b16[4*c + 0] | ((uint32_t) b16[4*c + 1] << 16);
    const uint32_t gb = b16[4*c + 2] | ((uint32_t) b16[4*c + 3] << 16);
    const uint32_t h0 = b16[16] | ((uint32_t) b16[17] << 16);
    const uint32_t h1 = b16[18];

    uint32_t e = ga & 0x00FE00FEu;
    uint32_t o = (ga >> 8) & 0x00FE00FEu;
#pragma unroll
    for (int n = 0; n < 3; ++n) {
        const uint32_t te = 5u*e;
        const uint32_t to = 5u*o;
        out[n] = (int) p5_1_hi_bytes(te, to);
        e = te & 0x00FF00FFu;
        o = to & 0x00FF00FFu;
    }
    e = gb & 0x00FE00FEu;
    o = (gb >> 8) & 0x00FE00FEu;
#pragma unroll
    for (int n = 0; n < 3; ++n) {
        const uint32_t te = 5u*e;
        const uint32_t to = 5u*o;
        out[3 + n] = (int) p5_1_hi_bytes(te, to);
        e = te & 0x00FF00FFu;
        o = to & 0x00FF00FFu;
    }
    const uint32_t hc = (uint32_t) ((((uint64_t) h1 << 32) | h0) >> (12*c));
    e = (((hc & 0x1C7u)*0x8020u) & 0x00E000E0u) | ((ga & 0x00010001u) << 3) | ((gb & 0x00010001u) << 4);
    o = (((hc & 0xE38u)*0x1004u) & 0x00E000E0u) | (((ga >> 8) & 0x00010001u) << 3) | (((gb >> 8) & 0x00010001u) << 4);
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint32_t te = 5u*e;
        const uint32_t to = 5u*o;
        out[6 + n] = (int) p5_1_hi_bytes(te, to);
        e = te & 0x00FF00FFu;
        o = to & 0x00FF00FFu;
    }
}

// P5_4 (fork): the 208-byte block of unit u, and P5_2's chunk unpack (8 ints of 4 digits u = code + 2, the same lanes:
// int n holds weights 4n..4n+3) for chunk c (0..19) of a block. Blocks are 4-byte aligned: A, B (at 20 + 8c) and the
// side field (bytes 180..207, words 0..6) are read as aligned words, never past the block.
static __device__ __forceinline__ const uint8_t * p5_4_block(const void * vx, const int64_t u) {
    return (const uint8_t *) vx + (size_t) (u / 5) * sizeof(block_p5_4);
}

static __device__ __forceinline__ void p5_4_unpack_chunk(const uint8_t * __restrict__ b, const int c, int * __restrict__ out) {
    const uint32_t ga = *(const uint32_t *) (b + 20 + 8*c);
    const uint32_t gb = *(const uint32_t *) (b + 24 + 8*c);

    uint32_t e = ga & 0x00FE00FEu;
    uint32_t o = (ga >> 8) & 0x00FE00FEu;
#pragma unroll
    for (int n = 0; n < 3; ++n) {
        const uint32_t te = 5u*e;
        const uint32_t to = 5u*o;
        out[n] = (int) p5_1_hi_bytes(te, to);
        e = te & 0x00FF00FFu;
        o = to & 0x00FF00FFu;
    }
    e = gb & 0x00FE00FEu;
    o = (gb >> 8) & 0x00FE00FEu;
#pragma unroll
    for (int n = 0; n < 3; ++n) {
        const uint32_t te = 5u*e;
        const uint32_t to = 5u*o;
        out[3 + n] = (int) p5_1_hi_bytes(te, to);
        e = te & 0x00FF00FFu;
        o = to & 0x00FF00FFu;
    }
    // X: bit k (k < 8) = bit 0 of byte k of A, B; bits 8..18 = the chunk's 11-bit field at bit 11c of the side area
    const uint32_t * qx = (const uint32_t *) (b + 180);
    const int bit = 11*c;
    const int ow  = bit & 31;
    uint32_t h = qx[bit >> 5] >> ow;
    if (ow > 21) {
        h |= qx[(bit >> 5) + 1] << (32 - ow);
    }
    const uint32_t sp = (ga & 1u) | ((ga >> 7) & 2u) | ((ga >> 14) & 4u) | ((ga >> 21) & 8u) |
                        ((gb & 1u) << 4) | ((gb >> 3) & 0x20u) | ((gb >> 10) & 0x40u) | ((gb >> 17) & 0x80u);
    const uint32_t x = sp | ((h & 0x7FFu) << 8);
    // weights 24..29: digits of the 14-bit fraction S; weights 30, 31: P5_1's pair decode of P
    uint32_t f = x & 0x3FFFu;
    uint32_t d6[6];
#pragma unroll
    for (int n = 0; n < 6; ++n) {
        const uint32_t t = 5u*f;
        d6[n] = t >> 14;
        f = t & 0x3FFFu;
    }
    f = (x >> 14) << 3;
    const uint32_t t0 = 5u*f;
    const uint32_t p0 = t0 >> 8;
    const uint32_t t1 = 5u*(t0 & 0xFFu);
    const uint32_t p1 = t1 >> 8;
    out[6] = (int) (d6[0] | (d6[1] << 8) | (d6[2] << 16) | (d6[3] << 24));
    out[7] = (int) (d6[4] | (d6[5] << 8) | (p0 << 16) | (p1 << 24));
}

// T3_7 (fork): T3_3's chunk decode (the same 8 ints, the same lanes) for chunk c (0..19) of a 148-byte block: the quad
// word at 20 + 4c (4-byte aligned), the pair bytes at 100 + 2c, weights 30, 31 from the side bytes at 140 + (2c+j) / 5
template <bool signed_codes>
static __device__ __forceinline__ void t3_7_decode_chunk(const uint8_t * __restrict__ b, const int c, int * __restrict__ v) {
    const uint32_t W = *(const uint32_t *) (b + 20 + 4*c);
    const uint32_t V = *(const uint16_t *) (b + 100 + 2*c);
    uint32_t dw[8];
    const uint32_t e = W & 0x00FF00FFu;
    const uint32_t o = (W >> 8) & 0x00FF00FFu;
    uint32_t prev = 0;
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        const uint32_t m = i == 0 ? 3u : (i == 1 ? 9u : (i == 2 ? 27u : (i == 3 ? 81u : 243u)));
        const uint32_t p = __byte_perm(e*m, o*m, 0x7351);
        dw[i] = p - 3u*prev;
        prev = p;
    }
    const uint32_t x0 = V & 0xFFu;
    const uint32_t x1 = (V >> 8) & 0xFFu;
    dw[5] = __byte_perm(x0*(3u | (9u << 16)), x0*(27u | (81u << 16)), 0x7531) * 0xFFFFFD01u;
    dw[6] = __byte_perm(x1*(3u | (9u << 16)), x1*(27u | (81u << 16)), 0x7531) * 0xFFFFFD01u;
    // int 7: digit 4 of x0 and x1, then the chunk's two side trits
    const int l0 = 2*c;
    const int l1 = 2*c + 1;
    const uint32_t s0 = b[140 + l0 / 5];
    const uint32_t s1 = b[140 + l1 / 5];
    const uint32_t m0 = l0 % 5 == 0 ? 1u : (l0 % 5 == 1 ? 3u : (l0 % 5 == 2 ? 9u : (l0 % 5 == 3 ? 27u : 81u)));
    const uint32_t m1 = l1 % 5 == 0 ? 1u : (l1 % 5 == 1 ? 3u : (l1 % 5 == 2 ? 9u : (l1 % 5 == 3 ? 27u : 81u)));
    const uint32_t t28 = (((x0*81u) & 0xFFu)*3u) >> 8;
    const uint32_t t29 = (((x1*81u) & 0xFFu)*3u) >> 8;
    const uint32_t t30 = (((s0*m0) & 0xFFu)*3u) >> 8;
    const uint32_t t31 = (((s1*m1) & 0xFFu)*3u) >> 8;
    dw[7] = t28 | (t29 << 8) | (t30 << 16) | (t31 << 24);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = signed_codes ? (int) ((dw[i] + 0x7F7F7F7Fu) ^ 0x80808080u) : (int) dw[i];
    }
}

template<>
struct ggml_cuda_type_traits<GGML_TYPE_P5_0> {
    static constexpr int qk = QK_P5_0;
    static constexpr int qr = QR_P5_0;
    static constexpr int qi = QI_P5_0;
    static constexpr int bs = sizeof(block_p5_0);
};

// P5_0 (fork): digit n of a packed byte b (see ggml-common.h), as a signed weight code -2..2.
static __device__ __forceinline__ int p5_0_code(const int b, const int n) {
    const int m = n == 0 ? 1 : (n == 1 ? 5 : 25);
    return ((((b * m) & 0xFF) * 5) >> 8) - 2;
}

// The 32 codes of one half (11 bytes) as 8 ints of 4 signed bytes each (code j in byte j%4 of int j/4).
static __device__ __forceinline__ void p5_0_unpack_half(const uint8_t * __restrict__ qs, int * __restrict__ out) {
    int c[33];
#pragma unroll
    for (int b = 0; b < P5_0_HALF_BYTES; ++b) {
        const int v = qs[b];
        c[3*b + 0] = p5_0_code(v, 0);
        c[3*b + 1] = p5_0_code(v, 1);
        c[3*b + 2] = p5_0_code(v, 2);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        out[k] = (c[4*k] & 0xFF) | ((c[4*k + 1] & 0xFF) << 8) | ((c[4*k + 2] & 0xFF) << 16) | ((c[4*k + 3] & 0xFF) << 24);
    }
}

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q4_0> {
    static constexpr int qk = QK4_0;
    static constexpr int qr = QR4_0;
    static constexpr int qi = QI4_0;
    static constexpr int bs = sizeof(block_q4_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q4_1> {
    static constexpr int qk = QK4_1;
    static constexpr int qr = QR4_1;
    static constexpr int qi = QI4_1;
    static constexpr int bs = sizeof(block_q4_1);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q5_0> {
    static constexpr int qk = QK5_0;
    static constexpr int qr = QR5_0;
    static constexpr int qi = QI5_0;
    static constexpr int bs = sizeof(block_q5_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q5_1> {
    static constexpr int qk = QK5_1;
    static constexpr int qr = QR5_1;
    static constexpr int qi = QI5_1;
    static constexpr int bs = sizeof(block_q5_1);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q8_0> {
    static constexpr int qk = QK8_0;
    static constexpr int qr = QR8_0;
    static constexpr int qi = QI8_0;
    static constexpr int bs = sizeof(block_q8_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_MXFP4> {
    static constexpr int qk = QK_MXFP4;
    static constexpr int qr = QR_MXFP4;
    static constexpr int qi = QI_MXFP4;
    static constexpr int bs = sizeof(block_mxfp4);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_NVFP4> {
    static constexpr int qk = QK_NVFP4;
    static constexpr int qr = QR_NVFP4;
    static constexpr int qi = QI_NVFP4;
    static constexpr int bs = sizeof(block_nvfp4);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q2_K> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR2_K;
    static constexpr int qi = QI2_K;
    static constexpr int bs = sizeof(block_q2_K);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q3_K> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR3_K;
    static constexpr int qi = QI3_K;
    static constexpr int bs = sizeof(block_q3_K);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q4_K> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR4_K;
    static constexpr int qi = QI4_K;
    static constexpr int bs = sizeof(block_q4_K);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q5_K> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR5_K;
    static constexpr int qi = QI5_K;
    static constexpr int bs = sizeof(block_q5_K);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q6_K> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR6_K;
    static constexpr int qi = QI6_K;
    static constexpr int bs = sizeof(block_q6_K);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ2_XXS> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR2_XXS;
    static constexpr int qi = QI2_XXS;
    static constexpr int bs = sizeof(block_iq2_xxs);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ2_XS> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR2_XS;
    static constexpr int qi = QI2_XS;
    static constexpr int bs = sizeof(block_iq2_xs);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ2_S> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR2_S;
    static constexpr int qi = QI2_S;
    static constexpr int bs = sizeof(block_iq2_s);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ3_XXS> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR3_XXS;
    static constexpr int qi = QI3_XXS;
    static constexpr int bs = sizeof(block_iq3_xxs);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ1_S> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR1_S;
    static constexpr int qi = QI1_S;
    static constexpr int bs = sizeof(block_iq1_s);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ1_M> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR1_M;
    static constexpr int qi = QI1_M;
    static constexpr int bs = sizeof(block_iq1_m);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ4_NL> {
    static constexpr int qk = QK4_NL;
    static constexpr int qr = QR4_NL;
    static constexpr int qi = QI4_NL;
    static constexpr int bs = sizeof(block_iq4_nl);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ4_XS> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR4_XS;
    static constexpr int qi = QI4_XS;
    static constexpr int bs = sizeof(block_iq4_xs);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ3_S> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR3_S;
    static constexpr int qi = QI3_S;
    static constexpr int bs = sizeof(block_iq3_s);
};

//////////////////////

struct ggml_cuda_device_info {
    int device_count;           // number of (possibly virtual) devices exposed to the rest of ggml
    int physical_device_count;  // number of physical CUDA devices actually present

    struct cuda_device_info {
        int     cc;                             // compute capability
        int     nsm;                            // number of streaming multiprocessors
        size_t  smpb;                           // max. shared memory per block
        size_t  smpbo;                          // max. shared memory per block (with opt-in)
        bool    integrated;                     // Device is integrated as opposed to discrete
        enum ggml_backend_dev_type type;        // GPU or IGPU, from cudaDeviceProp::integrated
        bool    vmm;                            // virtual memory support
        size_t  vmm_granularity;                // granularity of virtual memory
        size_t  total_vram;
        int     warp_size;                      // Number of threads in a dispatch
        bool    supports_cooperative_launch;    // whether cooperative launch is supported
        bool    prefer_fp32_acc;                // prefer BF16 inputs with FP32 accumulation for quantized cuBLAS
        int     physical_device;                // backing physical CUDA device for this (virtual) device
        int     physical_share_count;           // number of (virtual) devices sharing this device's physical GPU
        int     virtual_index;                  // index of this (virtual) device among those sharing its physical GPU
    };

    cuda_device_info devices[GGML_CUDA_MAX_DEVICES] = {};

    std::array<float, GGML_CUDA_MAX_DEVICES> default_tensor_split = {};
};

const ggml_cuda_device_info & ggml_cuda_info();

void ggml_cuda_set_device(int device);
int ggml_cuda_get_device();

bool ggml_cuda_pool_debug_enabled();

struct ggml_cuda_pool {
    virtual ~ggml_cuda_pool() = default;

    virtual void * alloc(size_t size, size_t * actual_size) = 0;
    virtual void free(void * ptr, size_t size) = 0;
};

template<typename T>
struct ggml_cuda_pool_alloc {
    ggml_cuda_pool * pool = nullptr;
    T * ptr = nullptr;
    size_t actual_size = 0;

    ggml_cuda_pool_alloc() = default;

    explicit ggml_cuda_pool_alloc(ggml_cuda_pool & pool) : pool(&pool) {
    }

    ggml_cuda_pool_alloc(ggml_cuda_pool & pool, size_t size) : pool(&pool) {
        alloc(size);
    }

    ~ggml_cuda_pool_alloc() {
        if (ptr != nullptr) {
            pool->free(ptr, actual_size);
        }
    }

    // size is in number of elements
    T * alloc(size_t size) {
        GGML_ASSERT(pool != nullptr);
        GGML_ASSERT(ptr == nullptr);
        ptr = (T *) pool->alloc(size * sizeof(T), &this->actual_size);
        return ptr;
    }

    T * alloc(ggml_cuda_pool & pool, size_t size) {
        this->pool = &pool;
        return alloc(size);
    }

    T * get() {
        return ptr;
    }

    ggml_cuda_pool_alloc(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc(ggml_cuda_pool_alloc &&) = delete;
    ggml_cuda_pool_alloc& operator=(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc& operator=(ggml_cuda_pool_alloc &&) = delete;
};


// backend interface

struct ggml_tensor_extra_gpu {
    void * data_device[GGML_CUDA_MAX_DEVICES]; // 1 pointer for each device for split tensors
    cudaEvent_t events[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS]; // events for synchronizing multiple GPUs
};


#if (defined(GGML_CUDA_USE_GRAPHS) || defined(GGML_HIP_GRAPHS)) || defined(GGML_MUSA_GRAPHS)
#define USE_CUDA_GRAPH
#endif

// defined in graph.cuh
struct ggml_cuda_graph;
struct ggml_cuda_stream_context;

// GGML_CUDA_NO_Q8_1_CACHE=1: every quantised matvec quantises its own src1, as before the cache
static inline bool ggml_cuda_q8_1_cache_enabled() {
    static const bool enabled = getenv("GGML_CUDA_NO_Q8_1_CACHE") == nullptr;
    return enabled;
}

// The q8_1 form of float activations within one graph compute. An entry is written by the kernel that produced the
// activation (see qwen4-hc.cuh) or by the first quantised matvec that read it; later matvecs of the same activation take
// it instead of quantising again. An entry dies when a node writes over the activation.
// A few slots only, the least recently used one is replaced. Slot memory is not freed before the context is, as a
// captured CUDA graph holds the pointers.
struct ggml_cuda_q8_1_cache {
    static constexpr int    n_slots  = 4;
    static constexpr size_t max_size = 4u << 20; // bytes of q8_1 per entry

    struct slot {
        const char * src  = nullptr; // the float activation, nullptr: free
        size_t       src_size = 0;
        int64_t      ne0   = 0;      // values per column
        int64_t      ncols = 0;
        bool         produced = false; // written by the kernel that produced src
        int          node = -1;      // graph node that added the entry
        uint64_t     used = 0;
        void *       q8 = nullptr;   // ncols columns of GGML_PAD(ne0, MATRIX_ROW_PADDING) values as block_q8_1
        size_t       capacity = 0;
    };

    // slots[0 .. n_slots) belong to the main stream, the rest to the side stream (side-stream.cuh): the two streams
    // launch at the same time, so one never writes a buffer that the other may read
    slot                slots[2 * n_slots];
    std::vector<void *> retired; // outgrown slot buffers
    uint64_t            clock = 0;
    int                 node  = -1; // graph node being computed
    bool                side  = false; // the node being computed runs on the side stream
    int                 side_fork = -1; // first node of the main stream that runs next to the side stream

    // a region starts at this node: what the side stream wrote earlier is dropped, its buffers are written again
    void side_begin(const int fork_node) {
        for (int i = n_slots; i < 2 * n_slots; ++i) {
            slots[i].src = nullptr;
        }
        side      = false;
        side_fork = fork_node;
    }

    static size_t q8_size(int64_t ne0, int64_t ncols) {
        return (size_t) (ncols * GGML_PAD(ne0, MATRIX_ROW_PADDING) / QK8_1) * sizeof(block_q8_1);
    }

    void reset() {
        for (slot & s : slots) {
            s.src = nullptr;
        }
        node      = -1;
        side      = false;
        side_fork = -1;
    }

    void * find(const void * src, int64_t ne0, int64_t ncols) {
        for (int i = 0; i < 2 * n_slots; ++i) {
            slot & s = slots[i];
            if (s.src == src && s.ne0 == ne0 && s.ncols == ncols) {
                if (side && i < n_slots && s.node >= side_fork) {
                    // written by the main stream while the side stream runs
                    continue;
                }
                s.used = ++clock;
                return s.q8;
            }
        }
        return nullptr;
    }

    // the buffer for the q8_1 form of src, which the caller fills; nullptr if it is too large to keep
    void * add(const void * src, size_t src_size, int64_t ne0, int64_t ncols, bool produced) {
        const size_t size = q8_size(ne0, ncols);
        if (size == 0 || size > max_size) {
            return nullptr;
        }
        slot * const own     = slots + (side ? n_slots : 0);
        slot * const own_end = own + n_slots;
        slot * best = nullptr;
        for (slot * s = own; s != own_end; ++s) {
            if (s->src == src) {
                best = s;
                break;
            }
        }
        if (best == nullptr) {
            // a free slot, one that is large enough if there is one, else the least recently used entry
            for (slot * s = own; s != own_end; ++s) {
                if (s->src == nullptr && (best == nullptr || (best->capacity < size && s->capacity >= size))) {
                    best = s;
                }
            }
        }
        if (best == nullptr) {
            best = own;
            for (slot * s = own; s != own_end; ++s) {
                if (s->used < best->used) {
                    best = s;
                }
            }
        }
        // the other stream's entry for the same activation, if any, would be found first
        for (slot & s : slots) {
            if (&s != best && s.src == src) {
                s.src = nullptr;
            }
        }
        if (best->capacity < size) {
            if (best->q8 != nullptr) {
                retired.push_back(best->q8);
            }
            best->capacity = GGML_PAD(size, (size_t) 65536);
            CUDA_CHECK(cudaMalloc(&best->q8, best->capacity));
        }
        best->src      = (const char *) src;
        best->src_size = src_size;
        best->ne0      = ne0;
        best->ncols    = ncols;
        best->produced = produced;
        best->node     = node;
        best->used     = ++clock;
        return best->q8;
    }

    void drop(const void * src) {
        for (slot & s : slots) {
            if (s.src == src) {
                s.src = nullptr;
            }
        }
    }

    // a node wrote [data, data + size). Entries that the node itself produced describe what it wrote and stay.
    void invalidate(const void * data, size_t size) {
        const char * d0 = (const char *) data;
        for (slot & s : slots) {
            if (s.src != nullptr && !(s.produced && s.node == node) && d0 < s.src + s.src_size && s.src < d0 + size) {
                s.src = nullptr;
            }
        }
    }

    ~ggml_cuda_q8_1_cache() {
        for (slot & s : slots) {
            if (s.q8 != nullptr) {
                CUDA_CHECK(cudaFree(s.q8));
            }
        }
        for (void * p : retired) {
            CUDA_CHECK(cudaFree(p));
        }
    }
};

// A weighted sum of routed experts that the kernel of a later node makes (fusion.cu): nothing was launched at its own
// nodes. tail_idx: the node where that kernel starts, -1 if there is none.
struct ggml_cuda_deferred_reduction {
    int                 tail_idx     = -1;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
};

// The conv of a linear attention layer in the replay form of a recurrent rollback (fusion.cu): one kernel at the CONT
// node i_cont for the nodes up to last; the CONCAT node i_cc and the nodes up to the CPY i_cpy launch nothing.
// i_cc: -1 if there is none.
struct ggml_cuda_conv_replay_plan {
    int                 i_cc     = -1;
    int                 i_cpy    = -1;
    int                 i_cont   = -1;
    int                 last     = -1;
    const ggml_tensor * hist     = nullptr;
    const ggml_tensor * win_cols = nullptr;
    const ggml_tensor * xin      = nullptr;
    const ggml_tensor * w        = nullptr;
    ggml_tensor *       hist_dst = nullptr;
    ggml_tensor *       out      = nullptr;
    int                 n_norm   = 0;
    const ggml_tensor * norm_rms[2]   = { nullptr, nullptr };
    ggml_tensor *       norm_scale[2] = { nullptr, nullptr };
};

// ggml_cuda_try_fuse: the node launches nothing, the nodes after it are not skipped
#define GGML_CUDA_FUSE_SKIP_NODE (-1)

struct ggml_backend_cuda_context {
    int device;
    ggml_cuda_q8_1_cache q8_1_cache;

    ggml_cuda_deferred_reduction deferred_reduction;
    ggml_cuda_conv_replay_plan   conv_replay;
    // the node count of the graph in evaluation, also while the matchers see a part of it
    int n_nodes_all = 0;
    std::string name;
    cudaEvent_t copy_event = nullptr;

    cudaStream_t streams[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    cublasHandle_t cublas_handles[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    void * cublas_workspaces[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    size_t cublas_workspace_sizes[GGML_CUDA_MAX_DEVICES] = {};
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handles[GGML_CUDA_MAX_DEVICES] = {};
#endif

    int curr_stream_no = 0;

    // side stream (side-stream.cuh): its number, and the events at the start and the end of a region
    static constexpr int side_stream_no = GGML_CUDA_MAX_STREAMS - 1;
    cudaEvent_t side_fork_event = nullptr;
    cudaEvent_t side_join_event = nullptr;

    // whether the current stream runs its nodes in graph order (the streams of a concurrent event do not)
    bool stream_in_order() const { return curr_stream_no == 0 || curr_stream_no == side_stream_no; }

#ifdef USE_CUDA_GRAPH
    // Map from first_node_ptr to cuda_graph - allows multiple graphs per context
    // when the computation is split across CPU/GPU (e.g., with --n-cpu-moe)
    std::unordered_map<const void *, std::unique_ptr<ggml_cuda_graph>> cuda_graphs;

    int64_t next_graph_eviction_time = 0;
    int64_t last_graph_use_time = 0;

    // defined in ggml-cuda.cu, which includes graph.cuh
    ggml_cuda_graph * cuda_graph(const void * first_node_ptr, int64_t time_now = ggml_time_us());

    // Check if any CUDA graph is enabled for this context (used by kernels that need to know
    // if graphs are in use without having access to the specific graph key)
    bool any_cuda_graph_enabled() const;

    // Check if any CUDA graph has an instance for this context
    bool any_cuda_graph_has_instance() const;
#endif // USE_CUDA_GRAPH

    explicit ggml_backend_cuda_context(int device);

    std::unique_ptr<ggml_cuda_stream_context> concurrent_stream_context;

    ~ggml_backend_cuda_context();

    cudaStream_t stream(int device, int stream) {
        if (streams[device][stream] == nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaStreamCreateWithFlags(&streams[device][stream], cudaStreamNonBlocking));
        }
        return streams[device][stream];
    }

    cudaStream_t stream() { return stream(device, curr_stream_no); }

    ggml_cuda_stream_context & stream_context() { return *concurrent_stream_context; }

    // GGML_CUDA_NO_TF32: F32 products in F32 (cuBLAS without TF32 tensor ops, no F32 MMA kernel), for checks held to F32
    static bool no_tf32() {
        static const bool v = getenv("GGML_CUDA_NO_TF32") != nullptr;
        return v;
    }

#if !defined(GGML_USE_HIP)
    // (HIP has no math mode: its cublasSetMathMode takes the argument unread)
    static auto cublas_math_mode() {
        return no_tf32() ? CUBLAS_DEFAULT_MATH : CUBLAS_TF32_TENSOR_OP_MATH;
    }
#endif

    cublasHandle_t cublas_handle() {
        if (cublas_handles[device][curr_stream_no] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasCreate(&cublas_handles[device][curr_stream_no]));
            CUBLAS_CHECK(cublasSetMathMode(cublas_handles[device][curr_stream_no], cublas_math_mode()));
            CUBLAS_CHECK(cublasSetStream(cublas_handles[device][curr_stream_no], stream()));
#if (defined(GGML_USE_HIP) && HIP_VERSION >= 70000000) || (!defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && (CUBLAS_VER_MAJOR > 11 || (CUBLAS_VER_MAJOR == 11 && CUBLAS_VER_MINOR >= 2)))
            if (cublas_workspace_sizes[device] == 0) {
#if defined(GGML_USE_HIP)
                cublas_workspace_sizes[device] = 32 * 1024 * 1024;
#else
                const int cc = ggml_cuda_info().devices[device].cc;
                cublas_workspace_sizes[device] = (cc >= GGML_CUDA_CC_HOPPER) ? 32 * 1024 * 1024 : 4 * 1024 * 1024;
#endif
            }
            CUDA_CHECK(cudaMalloc(&cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
            CUBLAS_CHECK(cublasSetWorkspace(cublas_handles[device][curr_stream_no], cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
#endif
        }
        return cublas_handles[device][curr_stream_no];
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handle() {
        if (cublaslt_handles[device] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasLtCreate(&cublaslt_handles[device]));
        }
        return cublaslt_handles[device];
    }
#endif

    // pool
    std::unique_ptr<ggml_cuda_pool> pools[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS];

    static std::unique_ptr<ggml_cuda_pool> new_pool_for_device(ggml_backend_cuda_context & ctx, int device, int stream_no);

    ggml_cuda_pool & pool(int device) {
        if (pools[device][curr_stream_no] == nullptr) {
            pools[device][curr_stream_no] = new_pool_for_device(*this, device, curr_stream_no);
        }
        return *pools[device][curr_stream_no];
    }

    ggml_cuda_pool & pool() {
        return pool(device);
    }
};

struct ggml_cuda_mm_fusion_args_host {
    const ggml_tensor * x_bias = nullptr;
    const ggml_tensor * gate = nullptr;
    const ggml_tensor * gate_bias = nullptr;
    const ggml_tensor * x_scale = nullptr;
    const ggml_tensor * gate_scale = nullptr;
    ggml_glu_op glu_op;
    float glu_limit = 0.0f;
    ggml_prec prec_src1 = GGML_PREC_UNDEFINED; // src1 precision requested by the fused MUL_MATs (MMQ)
    const ggml_tensor * shared_up = nullptr;
    const ggml_tensor * shared_gate = nullptr;
    ggml_tensor * shared_dst = nullptr;
};
struct ggml_cuda_mm_fusion_args_device {
    const void * x_bias = nullptr;
    const void * gate = nullptr;
    const void * gate_bias = nullptr;
    const void * x_scale = nullptr;
    const void * gate_scale = nullptr;
    ggml_glu_op glu_op;
    float glu_limit = 0.0f;
    const void * shared_up = nullptr;
    const void * shared_gate = nullptr;
    float * shared_dst = nullptr;
    uint32_t shared_stride_col_dst = 0;
};

struct ggml_cuda_kernel_launch_params {
    dim3 block_nums;
    dim3 block_dims;
    size_t shmem;
    cudaStream_t stream;

    // size_t shmem
    ggml_cuda_kernel_launch_params(const dim3& block_nums_, const dim3& block_dims_, const size_t shmem_, const cudaStream_t stream_)
        : block_nums(block_nums_), block_dims(block_dims_), shmem(shmem_), stream(stream_) {}

    // Some call sites pass ints instead of the required size_t. This 2nd constructor casts int->size_t to avoid these -Wnarrowing warnings.
    ggml_cuda_kernel_launch_params(const dim3& block_nums_, const dim3& block_dims_, const int shmem_, const cudaStream_t stream_)
        : block_nums(block_nums_), block_dims(block_dims_), shmem((size_t)shmem_), stream(stream_) {}
};

#if defined(GGML_CUDA_USE_PDL)
struct ggml_cuda_pdl_config {
    cudaLaunchAttribute attr;
    cudaLaunchConfig_t  cfg;

    ggml_cuda_pdl_config(const ggml_cuda_kernel_launch_params & params) {
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;

        cfg = {};
        cfg.gridDim          = params.block_nums;
        cfg.blockDim         = params.block_dims;
        cfg.dynamicSmemBytes = params.shmem;
        cfg.stream           = params.stream;
        cfg.attrs            = &attr;
        cfg.numAttrs         = 1;
    }

    // Delete due to &attr
    ggml_cuda_pdl_config(const ggml_cuda_pdl_config&) = delete;
    ggml_cuda_pdl_config& operator=(const ggml_cuda_pdl_config&) = delete;
    ggml_cuda_pdl_config& operator=(ggml_cuda_pdl_config&&) = delete;

};

// whether kernel can be launched with PDL on the current device (also honors GGML_CUDA_PDL=0), defined in ggml-cuda.cu
bool ggml_cuda_kernel_can_use_pdl(const void * kernel);

#endif //defined(GGML_CUDA_USE_PDL)

template<typename Kernel, typename... Args>
static __inline__ void ggml_cuda_kernel_launch(Kernel kernel, const ggml_cuda_kernel_launch_params & launch_params, Args&&... args) {
#if defined(GGML_CUDA_USE_PDL)
    if (ggml_cuda_kernel_can_use_pdl(reinterpret_cast<const void *>(kernel))) {
        auto pdl_cfg = ggml_cuda_pdl_config(launch_params);

        CUDA_CHECK(cudaLaunchKernelEx(&pdl_cfg.cfg, kernel, std::forward<Args>(args)... ));
        return;
    }
#endif //defined(GGML_CUDA_USE_PDL)

    kernel<<<launch_params.block_nums, launch_params.block_dims, launch_params.shmem, launch_params.stream>>>(std::forward<Args>(args)... );
    CUDA_CHECK(cudaGetLastError());
}
