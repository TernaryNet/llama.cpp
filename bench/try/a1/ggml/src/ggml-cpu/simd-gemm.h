#pragma once

// Computes C[M x N] += A[M x K] * B[K x N]

#include "simd-mappings.h"

// TODO: add support for sizeless vector types
// fork: a build with SVE takes the kernels below with NEON vectors (GEMM_F32_VEC) instead of the scalar path
#if defined(GGML_SIMD) && (!defined(__ARM_FEATURE_SVE) || (defined(__ARM_NEON) && defined(__aarch64__))) && !defined(__riscv_v)

// fork: the vectors of the kernels. In a build with SVE the GGML_F32_VEC macros are the sizeless SVE types, which the
// kernels' arrays of accumulators cannot hold, and such a build used to take the scalar path at the end of this file:
// one chain of multiply-adds for an element of C, each waiting for the one before it. Every SVE target has NEON, and
// most SVE cores have 128-bit vectors, the width of NEON; with wider SVE vectors the NEON kernels still run 64 chains
// side by side.
// An element of C sees the operations of the scalar path, its multiply-adds for kk = 0 .. K-1 in that order, each of
// them fused: the bits of the scalar path as it is compiled with floating-point contraction (the compilers' default).
#if defined(__ARM_FEATURE_SVE)
    #define GEMM_F32_EPR                4
    #define GEMM_F32_VEC                float32x4_t
    #define GEMM_F32_VEC_LOAD           vld1q_f32
    #define GEMM_F32_VEC_STORE          vst1q_f32
    #define GEMM_F32_VEC_SET1           vdupq_n_f32
    #define GEMM_F32_VEC_FMA(a, b, c)   vfmaq_f32(a, b, c)
#else
    #define GEMM_F32_EPR                GGML_F32_EPR
    #define GEMM_F32_VEC                GGML_F32_VEC
    #define GEMM_F32_VEC_LOAD           GGML_F32_VEC_LOAD
    #define GEMM_F32_VEC_STORE          GGML_F32_VEC_STORE
    #define GEMM_F32_VEC_SET1           GGML_F32_VEC_SET1
    #define GEMM_F32_VEC_FMA(a, b, c)   GGML_F32_VEC_FMA(a, b, c)
#endif

// TODO: untested on avx512
// These are in units of GEMM_F32_EPR
#if defined(__AVX512F__) || defined(__ARM_NEON)
    static constexpr int GEMM_RM = 4;
    static constexpr int GEMM_RN = 4; // 16+4+1 = 25/32
#elif defined(__AVX2__) || defined(__AVX__)
    static constexpr int GEMM_RM = 6;
    static constexpr int GEMM_RN = 2; // 12+2+1 = 15/16
#else
    static constexpr int GEMM_RM = 2;
    static constexpr int GEMM_RN = 2;
#endif

template <int RM, int RN>
static inline void simd_gemm_ukernel(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int K, int N)
{
    static constexpr int KN = GEMM_F32_EPR;

    GEMM_F32_VEC acc[RM][RN];
    for (int64_t i = 0; i < RM; i++) {
        for (int r = 0; r < RN; r++) {
            acc[i][r] = GEMM_F32_VEC_LOAD(C + i * N + r * KN);
        }
    }

    for (int64_t kk = 0; kk < K; kk++) {
        GEMM_F32_VEC Bv[RN];
        for (int r = 0; r < RN; r++) {
            Bv[r] = GEMM_F32_VEC_LOAD(B + kk * N + r * KN);
        }
        for (int64_t i = 0; i < RM; i++) {
            GEMM_F32_VEC p = GEMM_F32_VEC_SET1(A[i * K + kk]);
            for (int r = 0; r < RN; r++) {
                acc[i][r] = GEMM_F32_VEC_FMA(acc[i][r], Bv[r], p);
            }
        }
    }

    for (int64_t i = 0; i < RM; i++) {
        for (int r = 0; r < RN; r++) {
            GEMM_F32_VEC_STORE(C + i * N + r * KN, acc[i][r]);
        }
    }
}

template <int RM>
static inline void simd_gemm_ukernel_tail(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int K, int N, int cols)
{
#if defined(__AVX512F__)
    const __mmask16 mask = (1u << cols) - 1;
    __m512 acc[RM];
    for (int64_t i = 0; i < RM; i++) {
        acc[i] = _mm512_maskz_loadu_ps(mask, C + i * N);
    }
    for (int64_t kk = 0; kk < K; kk++) {
        const __m512 b = _mm512_maskz_loadu_ps(mask, B + kk * N);
        for (int64_t i = 0; i < RM; i++) {
            acc[i] = _mm512_mask3_fmadd_ps(_mm512_set1_ps(A[i * K + kk]), b, acc[i], mask);
        }
    }
    for (int64_t i = 0; i < RM; i++) {
        _mm512_mask_storeu_ps(C + i * N, mask, acc[i]);
    }
#elif defined(__AVX2__)
    const __m256i mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(cols), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    __m256 acc[RM];
    for (int64_t i = 0; i < RM; i++) {
        acc[i] = _mm256_maskload_ps(C + i * N, mask);
    }
    for (int64_t kk = 0; kk < K; kk++) {
        const __m256 b = _mm256_maskload_ps(B + kk * N, mask);
        for (int64_t i = 0; i < RM; i++) {
            acc[i] = GGML_F32_VEC_FMA(acc[i], b, _mm256_set1_ps(A[i * K + kk]));
        }
    }
    for (int64_t i = 0; i < RM; i++) {
        _mm256_maskstore_ps(C + i * N, mask, acc[i]);
    }
#else
    for (int64_t j = 0; j < cols; j++) {
        for (int64_t i = 0; i < RM; i++) {
            float a = C[i * N + j];
            for (int64_t kk = 0; kk < K; kk++) {
                a += A[i * K + kk] * B[kk * N + j];
            }
            C[i * N + j] = a;
        }
    }
#endif
}

// C[M x N] += A[M x K] * B[K x N]
static void simd_gemm(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    static constexpr int KN = GEMM_F32_EPR;

    int64_t ii = 0;
    for (; ii + GEMM_RM <= M; ii += GEMM_RM) {
        int64_t jj = 0;
        for (; jj + GEMM_RN * KN <= N; jj += GEMM_RN * KN) {
            simd_gemm_ukernel<GEMM_RM, GEMM_RN>(C + jj, A, B + jj, K, N);
        }
        for (; jj + KN <= N; jj += KN) {
            simd_gemm_ukernel<GEMM_RM, 1>(C + jj, A, B + jj, K, N);
        }
        if (jj < N) {
            simd_gemm_ukernel_tail<GEMM_RM>(C + jj, A, B + jj, K, N, N - jj);
        }

        A += GEMM_RM * K;
        C += GEMM_RM * N;
    }

    // Tail rows: one at a time
    for (; ii < M; ii++) {
        int64_t jj = 0;
        for (; jj + GEMM_RN * KN <= N; jj += GEMM_RN * KN) {
            simd_gemm_ukernel<1, GEMM_RN>(C + jj, A, B + jj, K, N);
        }
        for (; jj + KN <= N; jj += KN) {
            simd_gemm_ukernel<1, 1>(C + jj, A, B + jj, K, N);
        }
        if (jj < N) {
            simd_gemm_ukernel_tail<1>(C + jj, A, B + jj, K, N, N - jj);
        }

        A += K;
        C += N;
    }
}

// fork: the kernels of the attention (ggml_compute_forward_flash_attn_ext_grouped). The rows of the matrices
// are given by pointers and hold whole vectors (GEMM_F32_EPR elements). B is F32, or F16 where the build has an
// instruction that converts a vector of it (GEMM_ROWS_F16).
#define SIMD_GEMM_ROWS

#if defined(__AVX512F__)
    static constexpr bool GEMM_ROWS_F16 = true;
    #define GEMM_F32_VEC_LOAD_F16(p)    _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (p)))
#elif defined(__AVX__) && defined(__F16C__)
    static constexpr bool GEMM_ROWS_F16 = true;
    #define GEMM_F32_VEC_LOAD_F16(p)    _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (p)))
#elif defined(__ARM_NEON) && defined(__aarch64__) && !defined(_MSC_VER)
    static constexpr bool GEMM_ROWS_F16 = true;
    #define GEMM_F32_VEC_LOAD_F16(p)    vcvt_f32_f16(vld1_f16((const __fp16 *) (p)))
#else
    static constexpr bool GEMM_ROWS_F16 = false;
    #define GEMM_F32_VEC_LOAD_F16(p)    GEMM_F32_VEC_SET1(0.0f) // not used
#endif

// The rows M of A that run side by side, and how many rows of B (or vectors of its rows) the kernels take with them: 8 to 16
// accumulators, enough for the latency of the multiply-adds, next to the vectors of A and one of B
static constexpr int GEMM_ROWS_RM = 4;
#if defined(__AVX512F__) || defined(__ARM_NEON)
    static constexpr int GEMM_ROWS_RN[GEMM_ROWS_RM + 1] = { 0, 8, 8, 4, 4 };
#else
    static constexpr int GEMM_ROWS_RN[GEMM_ROWS_RM + 1] = { 0, 8, 4, 4, 2 };
#endif

// how many of the next n rows of A run side by side, so that no single one is left over
static inline int simd_gemm_rows_next(int n) {
#if defined(__AVX512F__) || defined(__ARM_NEON)
    return n == 5 ? 3 : n < 4 ? n : 4;
#else
    // (12 accumulators for three rows, 8 for four)
    return n == 4 || n == 8 ? 4 : n < 3 ? n : 3;
#endif
}

// asks for the bytes i0 .. i1 of a row that is needed soon
static inline void simd_gemm_fetch(const void * row, int64_t i0, int64_t i1) {
#if defined(__GNUC__)
    for (int64_t i = i0; i < i1; i += 64) {
        __builtin_prefetch((const char *) row + i, 0, 2);
    }
#elif defined(_MSC_VER) && defined(_M_X64)
    for (int64_t i = i0; i < i1; i += 64) {
        _mm_prefetch((const char *) row + i, _MM_HINT_T1);
    }
#else
    (void) row;
    (void) i0;
    (void) i1;
#endif
}

// vector i of a row
template <bool F16>
static inline GEMM_F32_VEC simd_gemm_load(const void * row, int64_t i) {
    if constexpr (F16) {
        return GEMM_F32_VEC_LOAD_F16((const ggml_fp16_t *) row + i * GEMM_F32_EPR);
    } else {
        return GEMM_F32_VEC_LOAD((const float *) row + i * GEMM_F32_EPR);
    }
}

// sum[i] = the sum of the elements of vector i
static inline void simd_gemm_hsum4(GEMM_F32_VEC a, GEMM_F32_VEC b, GEMM_F32_VEC c, GEMM_F32_VEC d, float * sum) {
#if defined(__AVX512F__)
    const __m512 ab  = _mm512_add_ps(_mm512_unpacklo_ps(a, b), _mm512_unpackhi_ps(a, b));
    const __m512 cd  = _mm512_add_ps(_mm512_unpacklo_ps(c, d), _mm512_unpackhi_ps(c, d));
    const __m512 abcd = _mm512_add_ps(_mm512_shuffle_ps(ab, cd, 0x44), _mm512_shuffle_ps(ab, cd, 0xee));
    const __m256 s   = _mm256_add_ps(_mm512_castps512_ps256(abcd), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(abcd), 1)));
    _mm_storeu_ps(sum, _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1)));
#elif defined(__AVX__)
    const __m256 ab  = _mm256_add_ps(_mm256_unpacklo_ps(a, b), _mm256_unpackhi_ps(a, b));
    const __m256 cd  = _mm256_add_ps(_mm256_unpacklo_ps(c, d), _mm256_unpackhi_ps(c, d));
    const __m256 abcd = _mm256_add_ps(_mm256_shuffle_ps(ab, cd, 0x44), _mm256_shuffle_ps(ab, cd, 0xee));
    _mm_storeu_ps(sum, _mm_add_ps(_mm256_castps256_ps128(abcd), _mm256_extractf128_ps(abcd, 1)));
#elif defined(__ARM_NEON) && defined(__aarch64__)
    vst1q_f32(sum, vpaddq_f32(vpaddq_f32(a, b), vpaddq_f32(c, d)));
#else
    float t[4][GEMM_F32_EPR];
    GEMM_F32_VEC_STORE(t[0], a);
    GEMM_F32_VEC_STORE(t[1], b);
    GEMM_F32_VEC_STORE(t[2], c);
    GEMM_F32_VEC_STORE(t[3], d);
    for (int i = 0; i < 4; i++) {
        sum[i] = 0.0f;
        for (int l = 0; l < GEMM_F32_EPR; l++) {
            sum[i] += t[i][l];
        }
    }
#endif
}

template <int RM, int RN, bool F16>
static inline void simd_gemm_rows_dot_ukernel(float * const * C, const float * const * A, const void * const * B, int KV, int64_t j) {
    GEMM_F32_VEC acc[RM][RN];
    for (int i = 0; i < RM; i++) {
        for (int r = 0; r < RN; r++) {
            acc[i][r] = GEMM_F32_VEC_SET1(0.0f);
        }
    }

    for (int64_t kk = 0; kk < KV; kk++) {
        GEMM_F32_VEC Av[RM];
        for (int i = 0; i < RM; i++) {
            Av[i] = simd_gemm_load<false>(A[i], kk);
        }
        for (int r = 0; r < RN; r++) {
            const GEMM_F32_VEC b = simd_gemm_load<F16>(B[j + r], kk);
            for (int i = 0; i < RM; i++) {
                acc[i][r] = GEMM_F32_VEC_FMA(acc[i][r], Av[i], b);
            }
        }
    }

    if constexpr (RN % 4 == 0) {
        for (int i = 0; i < RM; i++) {
            for (int r = 0; r < RN; r += 4) {
                simd_gemm_hsum4(acc[i][r], acc[i][r + 1], acc[i][r + 2], acc[i][r + 3], C[i] + j + r);
            }
        }
    } else {
        static_assert(RM % 2 == 0 && RN == 2, "sums of two rows at a time");
        for (int i = 0; i < RM; i += 2) {
            float sum[4];
            simd_gemm_hsum4(acc[i][0], acc[i][1], acc[i + 1][0], acc[i + 1][1], sum);
            memcpy(C[i]     + j, sum,     2 * sizeof(float));
            memcpy(C[i + 1] + j, sum + 2, 2 * sizeof(float));
        }
    }
}

template <int RM, bool F16>
static inline void simd_gemm_rows_dot_m(float * const * C, const float * const * A, const void * const * B, const void * const * ahead, int n_ahead, int K, int N) {
    static constexpr int RN = GEMM_ROWS_RN[RM];

    for (int64_t j = 0; j < N; ) {
        const int64_t n = j + RN <= N ? RN : 4;
        for (int64_t i = j; i < j + n && i < n_ahead; i++) {
            simd_gemm_fetch(ahead[i], 0, K * (F16 ? 2 : 4));
        }
        if (n == RN) {
            simd_gemm_rows_dot_ukernel<RM, RN, F16>(C, A, B, K / GEMM_F32_EPR, j);
        } else if constexpr (RN > 4) {
            simd_gemm_rows_dot_ukernel<RM, 4, F16>(C, A, B, K / GEMM_F32_EPR, j);
        }
        j += n;
    }
}

template <int RM, int RN, bool F16>
static inline void simd_gemm_rows_add_ukernel(float * const * C, const float * const * A, const void * const * B, const void * const * ahead, int n_ahead, bool first, int K, int64_t jv) {
    static constexpr int KN = GEMM_F32_EPR;
    static constexpr int BN = KN * (F16 ? 2 : 4); // bytes of a vector of B

    GEMM_F32_VEC acc[RM][RN];
    for (int i = 0; i < RM; i++) {
        for (int r = 0; r < RN; r++) {
            acc[i][r] = first ? GEMM_F32_VEC_SET1(0.0f) : GEMM_F32_VEC_LOAD(C[i] + (jv + r) * KN);
        }
    }

    for (int64_t kk = 0; kk < K; kk++) {
        GEMM_F32_VEC p[RM];
        for (int i = 0; i < RM; i++) {
            p[i] = GEMM_F32_VEC_SET1(A[i][kk]);
        }
        if (kk < n_ahead) {
            simd_gemm_fetch(ahead[kk], jv * BN, (jv + RN) * BN);
        }
        for (int r = 0; r < RN; r++) {
            const GEMM_F32_VEC x = simd_gemm_load<F16>(B[kk], jv + r);
            for (int i = 0; i < RM; i++) {
                acc[i][r] = GEMM_F32_VEC_FMA(acc[i][r], x, p[i]);
            }
        }
    }

    for (int i = 0; i < RM; i++) {
        for (int r = 0; r < RN; r++) {
            GEMM_F32_VEC_STORE(C[i] + (jv + r) * KN, acc[i][r]);
        }
    }
}

template <int RM, bool F16>
static inline void simd_gemm_rows_add_m(float * const * C, const float * const * A, const void * const * B, const void * const * ahead, int n_ahead, bool first, int K, int N) {
    static constexpr int RN = GEMM_ROWS_RN[RM];

    const int64_t nv = N / GEMM_F32_EPR;

    int64_t j = 0;
    for (; j + RN <= nv; j += RN) {
        simd_gemm_rows_add_ukernel<RM, RN, F16>(C, A, B, ahead, n_ahead, first, K, j);
    }
    // the rest side by side too: a single vector waits for its last multiply-add
    if constexpr (RN > 4) {
        if (j + 4 <= nv) {
            simd_gemm_rows_add_ukernel<RM, 4, F16>(C, A, B, ahead, n_ahead, first, K, j);
            j += 4;
        }
    }
    if constexpr (RN > 2) {
        if (j + 2 <= nv) {
            simd_gemm_rows_add_ukernel<RM, 2, F16>(C, A, B, ahead, n_ahead, first, K, j);
            j += 2;
        }
    }
    if (j < nv) {
        simd_gemm_rows_add_ukernel<RM, 1, F16>(C, A, B, ahead, n_ahead, first, K, j);
    }
}

// the number of rows of A as a template argument
#define SIMD_GEMM_ROWS_SWITCH(M, F, F16, ...) \
    switch (M) { case 4: F<4, F16>(__VA_ARGS__); break; case 3: F<3, F16>(__VA_ARGS__); break; \
                 case 2: F<2, F16>(__VA_ARGS__); break; case 1: F<1, F16>(__VA_ARGS__); break; default: GGML_ABORT("fatal error"); }

// C[M x N] = A[M x K] * B[N x K]^T, M <= GEMM_ROWS_RM, N a multiple of 4, K a multiple of GEMM_F32_EPR.
// ahead: n_ahead other rows of the size of those of B that are needed after these
static void simd_gemm_rows_dot(float * const * C, const float * const * A, const void * const * B, const void * const * ahead, int n_ahead, bool f16, int M, int K, int N) {
    if (f16) {
        SIMD_GEMM_ROWS_SWITCH(M, simd_gemm_rows_dot_m, true,  C, A, B, ahead, n_ahead, K, N)
    } else {
        SIMD_GEMM_ROWS_SWITCH(M, simd_gemm_rows_dot_m, false, C, A, B, ahead, n_ahead, K, N)
    }
}

// C[M x N] += A[M x K] * B[K x N], M <= GEMM_ROWS_RM, N a multiple of GEMM_F32_EPR; first: C starts from 0
static void simd_gemm_rows_add(float * const * C, const float * const * A, const void * const * B, const void * const * ahead, int n_ahead, bool first, bool f16, int M, int K, int N) {
    if (f16) {
        SIMD_GEMM_ROWS_SWITCH(M, simd_gemm_rows_add_m, true,  C, A, B, ahead, n_ahead, first, K, N)
    } else {
        SIMD_GEMM_ROWS_SWITCH(M, simd_gemm_rows_add_m, false, C, A, B, ahead, n_ahead, first, K, N)
    }
}

// c[N] = c*a + x*b, N a multiple of GEMM_F32_EPR
static void simd_gemm_rows_join(float * c, const float * x, float a, float b, int N) {
    const GEMM_F32_VEC va = GEMM_F32_VEC_SET1(a);
    const GEMM_F32_VEC vb = GEMM_F32_VEC_SET1(b);
    for (int64_t j = 0; j < N; j += GEMM_F32_EPR) {
        const GEMM_F32_VEC ca = GEMM_F32_VEC_FMA(GEMM_F32_VEC_SET1(0.0f), GEMM_F32_VEC_LOAD(c + j), va);
        GEMM_F32_VEC_STORE(c + j, GEMM_F32_VEC_FMA(ca, GEMM_F32_VEC_LOAD(x + j), vb));
    }
}

#elif defined(GGML_SIMD) && defined(__riscv_v)
// RM accumulators + 1 B vector = RM + 1 <= 8  =>  RM <= 7
// Microkernel: C[RM x vl] += A[RM x K] * B[K x N]
template <int RM>
static inline void rvv_simd_gemm_ukernel(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int K, int N, size_t vl)
{
    static_assert(RM >= 1 && RM <= 7, "RM must be 1..7 for LMUL=4");

    vfloat32m4_t acc_0 = __riscv_vle32_v_f32m4(C + 0 * N, vl);
    vfloat32m4_t acc_1, acc_2, acc_3, acc_4, acc_5, acc_6;
    if constexpr (RM > 1) acc_1 = __riscv_vle32_v_f32m4(C + 1 * N, vl);
    if constexpr (RM > 2) acc_2 = __riscv_vle32_v_f32m4(C + 2 * N, vl);
    if constexpr (RM > 3) acc_3 = __riscv_vle32_v_f32m4(C + 3 * N, vl);
    if constexpr (RM > 4) acc_4 = __riscv_vle32_v_f32m4(C + 4 * N, vl);
    if constexpr (RM > 5) acc_5 = __riscv_vle32_v_f32m4(C + 5 * N, vl);
    if constexpr (RM > 6) acc_6 = __riscv_vle32_v_f32m4(C + 6 * N, vl);

    for (int kk = 0; kk < K; kk++) {
        vfloat32m4_t b_0 = __riscv_vle32_v_f32m4(B + kk * N, vl);

                              acc_0 = __riscv_vfmacc_vf_f32m4(acc_0, A[0 * K + kk], b_0, vl);
        if constexpr (RM > 1) acc_1 = __riscv_vfmacc_vf_f32m4(acc_1, A[1 * K + kk], b_0, vl);
        if constexpr (RM > 2) acc_2 = __riscv_vfmacc_vf_f32m4(acc_2, A[2 * K + kk], b_0, vl);
        if constexpr (RM > 3) acc_3 = __riscv_vfmacc_vf_f32m4(acc_3, A[3 * K + kk], b_0, vl);
        if constexpr (RM > 4) acc_4 = __riscv_vfmacc_vf_f32m4(acc_4, A[4 * K + kk], b_0, vl);
        if constexpr (RM > 5) acc_5 = __riscv_vfmacc_vf_f32m4(acc_5, A[5 * K + kk], b_0, vl);
        if constexpr (RM > 6) acc_6 = __riscv_vfmacc_vf_f32m4(acc_6, A[6 * K + kk], b_0, vl);
    }

                          __riscv_vse32_v_f32m4(C + 0 * N, acc_0, vl);
    if constexpr (RM > 1) __riscv_vse32_v_f32m4(C + 1 * N, acc_1, vl);
    if constexpr (RM > 2) __riscv_vse32_v_f32m4(C + 2 * N, acc_2, vl);
    if constexpr (RM > 3) __riscv_vse32_v_f32m4(C + 3 * N, acc_3, vl);
    if constexpr (RM > 4) __riscv_vse32_v_f32m4(C + 4 * N, acc_4, vl);
    if constexpr (RM > 5) __riscv_vse32_v_f32m4(C + 5 * N, acc_5, vl);
    if constexpr (RM > 6) __riscv_vse32_v_f32m4(C + 6 * N, acc_6, vl);
}

template <int RM>
static inline void rvv_simd_gemm_dispatch_tail(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int K, int N, int KN, int remaining_rows)
{
    if constexpr (RM > 0) {
        if (remaining_rows == RM) {
            int64_t jj = 0;
            for (; jj + KN <= N; jj += KN) {
                rvv_simd_gemm_ukernel<RM>(C + jj, A, B + jj, K, N, KN);
            }
            if (jj < N) {
                rvv_simd_gemm_ukernel<RM>(C + jj, A, B + jj, K, N, N - jj);
            }
        } else {
            rvv_simd_gemm_dispatch_tail<RM - 1>(C, A, B, K, N, KN, remaining_rows);
        }
    }
}

static constexpr int GEMM_RM = 7;

// C[M x N] += A[M x K] * B[K x N]
static void simd_gemm(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    const int KN = (int)__riscv_vlenb();
    int64_t ii = 0;
    for (; ii + GEMM_RM <= M; ii += GEMM_RM) {
        int64_t jj = 0;
        for (; jj + KN <= N; jj += KN) {
            rvv_simd_gemm_ukernel<GEMM_RM>(C + jj, A, B + jj, K, N, KN);
        }
        if (jj < N) {
            rvv_simd_gemm_ukernel<GEMM_RM>(C + jj, A, B + jj, K, N, N - jj);
        }
        A += GEMM_RM * K;
        C += GEMM_RM * N;
    }

    int remaining_rows = M - ii;
    rvv_simd_gemm_dispatch_tail<GEMM_RM - 1>(C, A, B, K, N, KN, remaining_rows);
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

#else // scalar path

static void simd_gemm(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    for (int64_t i = 0; i < M; i++) {
        for (int64_t j = 0; j < N; j++) {
            float sum = C[i * N + j];
            for (int64_t kk = 0; kk < K; kk++) {
                sum += A[i * K + kk] * B[kk * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

// fork: the kernels of the attention (see above), B is F32
#define SIMD_GEMM_ROWS

static constexpr bool GEMM_ROWS_F16 = false;
static constexpr int  GEMM_ROWS_RM  = 1;

static void simd_gemm_rows_dot(float * const * C, const float * const * A, const void * const * B, const void * const * /*ahead*/, int /*n_ahead*/, bool /*f16*/, int M, int K, int N) {
    for (int64_t i = 0; i < M; i++) {
        for (int64_t j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int64_t kk = 0; kk < K; kk++) {
                sum += A[i][kk] * ((const float *) B[j])[kk];
            }
            C[i][j] = sum;
        }
    }
}

static inline int simd_gemm_rows_next(int /*n*/) {
    return 1;
}

static void simd_gemm_rows_add(float * const * C, const float * const * A, const void * const * B, const void * const * /*ahead*/, int /*n_ahead*/, bool first, bool /*f16*/, int M, int K, int N) {
    for (int64_t i = 0; i < M; i++) {
        float * GGML_RESTRICT c = C[i];
        for (int64_t j = 0; first && j < N; j++) {
            c[j] = 0.0f;
        }
        for (int64_t kk = 0; kk < K; kk++) {
            const float * GGML_RESTRICT b = (const float *) B[kk];
            for (int64_t j = 0; j < N; j++) {
                c[j] += A[i][kk] * b[j];
            }
        }
    }
}

static void simd_gemm_rows_join(float * c, const float * x, float a, float b, int N) {
    for (int64_t j = 0; j < N; j++) {
        const float ca = c[j] * a;
        c[j] = ca + x[j] * b;
    }
}

#endif // GGML_SIMD
