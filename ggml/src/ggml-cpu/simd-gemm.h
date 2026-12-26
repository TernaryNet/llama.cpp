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
// accumulators, enough for the latency of the multiply-adds, next to the smaller side's vectors and one of the other
static constexpr int GEMM_ROWS_RM = 4;
#if defined(__AVX512F__) || defined(__ARM_NEON)
    static constexpr int GEMM_ROWS_RN[GEMM_ROWS_RM + 1] = { 0, 8, 8, 4, 4 };
#elif defined(__FMA__)
    static constexpr int GEMM_ROWS_RN[GEMM_ROWS_RM + 1] = { 0, 8, 4, 4, 3 };
#else
    static constexpr int GEMM_ROWS_RN[GEMM_ROWS_RM + 1] = { 0, 8, 4, 4, 2 };
#endif
static constexpr int GEMM_ROWS_PAD = 7; // pointers after those of B that the kernels may use
static constexpr int GEMM_ROWS_EPR = GEMM_F32_EPR;
static constexpr int GEMM_ROWS_STEP = 60; // a multiple of the rows side by side of all kernels below

// how many of the next n rows of A run side by side, so that no single one is left over
static inline int simd_gemm_rows_next(int n) {
#if defined(__AVX512F__) || defined(__ARM_NEON)
    return n == 5 ? 3 : n < 4 ? n : 4;
#else
    // (three rows take four sums of a row at a time)
    return n == 4 || n == 8 ? 4 : n < 3 ? n : 3;
#endif
}

// the loops over the rows and vectors of a kernel: unrolled early, so that GCC keeps the accumulators in registers after them too
#if defined(__GNUC__) && !defined(__clang__)
    #define GEMM_UNROLL _Pragma("GCC unroll 8")
#else
    #define GEMM_UNROLL
#endif

// asks for the bytes i0 .. i1 of a row that is needed soon
static inline void simd_gemm_fetch(const void * row, int64_t i0, int64_t i1) {
#if defined(__GNUC__) || defined(__clang__)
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

// GEMM_IN_REG(v): v is loaded once and stays in its register for all products that take it. GCC tuned for Zen reads it from memory
// for each of them. GEMM_BEFORE_NEXT(v): v is finished before the next value is loaded. clang with AVX2 loads the next one early
// otherwise, has more values than registers, and keeps a sum in memory. (With AVX-512 clang does well alone, and badly with these.)
#if (defined(__AVX2__) || defined(__AVX512F__)) && ((defined(__GNUC__) && !defined(__clang__)) || (defined(__clang__) && !defined(__AVX512F__)))
#define GEMM_IN_REG(v)      __asm__ volatile("" : "+v"(v))
#define GEMM_BEFORE_NEXT(v) __asm__ volatile("" : : "v"(v))
#else
#define GEMM_IN_REG(v)      (void) 0
#define GEMM_BEFORE_NEXT(v) (void) 0
#endif

// acc[i][r] += a(i)*b(r): the smaller side stays in registers
template <int RM, int RN, typename FA, typename FB>
static inline void simd_gemm_rows_fma(GEMM_F32_VEC (& acc)[RM][RN], const FA & a, const FB & b) {
#if defined(__clang__)
    // only where the sums, the smaller side and one more value fill the 16 registers: clang unrolls the loop of a smaller tile, and
    // would not with these statements in it
    static constexpr bool PIN = RM*RN + (RN < RM ? RN : RM) + 1 >= 16;
#else
    static constexpr bool PIN = true;
#endif
    static constexpr bool REG_A = PIN && RN > 1; // (a value of a goes into RN products)
    static constexpr bool REG_B = PIN && RM > 1;
    if constexpr (RN < RM) {
        GEMM_F32_VEC v[RN];
        GEMM_UNROLL
        for (int r = 0; r < RN; r++) {
            GEMM_F32_VEC y = b(r);
            if constexpr (REG_B) { GEMM_IN_REG(y); }
            v[r] = y;
        }
        GEMM_UNROLL
        for (int i = 0; i < RM; i++) {
            GEMM_F32_VEC x = a(i);
            if constexpr (REG_A) { GEMM_IN_REG(x); }
            GEMM_UNROLL
            for (int r = 0; r < RN; r++) {
                acc[i][r] = GEMM_F32_VEC_FMA(acc[i][r], x, v[r]);
                if constexpr (REG_A && REG_B) { GEMM_BEFORE_NEXT(acc[i][r]); }
            }
        }
    } else {
        GEMM_F32_VEC v[RM];
        GEMM_UNROLL
        for (int i = 0; i < RM; i++) {
            GEMM_F32_VEC y = a(i);
            if constexpr (REG_A) { GEMM_IN_REG(y); }
            v[i] = y;
        }
        GEMM_UNROLL
        for (int r = 0; r < RN; r++) {
            GEMM_F32_VEC x = b(r);
            if constexpr (REG_B) { GEMM_IN_REG(x); }
            GEMM_UNROLL
            for (int i = 0; i < RM; i++) {
                acc[i][r] = GEMM_F32_VEC_FMA(acc[i][r], v[i], x);
                if constexpr (REG_A && REG_B) { GEMM_BEFORE_NEXT(acc[i][r]); }
            }
        }
    }
}

template <int RM, int RN, bool F16>
static inline void simd_gemm_rows_dot_ukernel(float * const * C, const float * const * A, const void * const * B, int KV, int64_t j) {
    GEMM_F32_VEC acc[RM][RN];
    GEMM_UNROLL
    for (int i = 0; i < RM; i++) {
        GEMM_UNROLL
        for (int r = 0; r < RN; r++) {
            acc[i][r] = GEMM_F32_VEC_SET1(0.0f);
        }
    }

    for (int64_t kk = 0; kk < KV; kk++) {
        simd_gemm_rows_fma(acc,
            [&](const int i) { return simd_gemm_load<false>(A[i], kk); },
            [&](const int r) { return simd_gemm_load<F16>(B[j + r], kk); });
    }

    if constexpr (RN % 4 == 0) {
        GEMM_UNROLL
        for (int i = 0; i < RM; i++) {
            GEMM_UNROLL
            for (int r = 0; r < RN; r += 4) {
                simd_gemm_hsum4(acc[i][r], acc[i][r + 1], acc[i][r + 2], acc[i][r + 3], C[i] + j + r);
            }
        }
    } else {
        static_assert(RM == 4, "the sums of four rows at a time");
        GEMM_UNROLL
        for (int r = 0; r < RN; r++) {
            float sum[4];
            simd_gemm_hsum4(acc[0][r], acc[1][r], acc[2][r], acc[3][r], sum);
            GEMM_UNROLL
            for (int i = 0; i < RM; i++) {
                C[i][j + r] = sum[i];
            }
        }
    }
}

template <int RM, bool F16>
static inline void simd_gemm_rows_dot_m(float * const * C, const float * const * A, const void * const * B, const void * const * ahead, int n_ahead, int K, int N) {
    static constexpr int RN = GEMM_ROWS_RN[RM];

    for (int64_t j = 0; j < N; j += RN) {
        for (int64_t i = j; i < j + RN && i < n_ahead; i++) {
            simd_gemm_fetch(ahead[i], 0, K * (F16 ? 2 : 4));
        }
        simd_gemm_rows_dot_ukernel<RM, RN, F16>(C, A, B, K / GEMM_F32_EPR, j);
    }
}

template <int RM, int RN, bool F16>
static inline void simd_gemm_rows_add_ukernel(float * const * C, const float * const * A, const void * const * B, const void * const * ahead, int n_ahead, bool first, int K, int64_t jv) {
    static constexpr int KN = GEMM_F32_EPR;
    static constexpr int BN = KN * (F16 ? 2 : 4); // bytes of a vector of B

    GEMM_F32_VEC acc[RM][RN];
    GEMM_UNROLL
    for (int i = 0; i < RM; i++) {
        GEMM_UNROLL
        for (int r = 0; r < RN; r++) {
            acc[i][r] = first ? GEMM_F32_VEC_SET1(0.0f) : GEMM_F32_VEC_LOAD(C[i] + (jv + r) * KN);
        }
    }

    for (int64_t kk = 0; kk < K; kk++) {
        if (kk < n_ahead) {
            simd_gemm_fetch(ahead[kk], jv * BN, (jv + RN) * BN);
        }
        simd_gemm_rows_fma(acc,
            [&](const int i) { return GEMM_F32_VEC_SET1(A[i][kk]); },
            [&](const int r) { return simd_gemm_load<F16>(B[kk], jv + r); });
    }

    GEMM_UNROLL
    for (int i = 0; i < RM; i++) {
        GEMM_UNROLL
        for (int r = 0; r < RN; r++) {
            GEMM_F32_VEC_STORE(C[i] + (jv + r) * KN, acc[i][r]);
        }
    }
}

template <int RM, bool F16>
static inline void simd_gemm_rows_add_m(float * const * C, const float * const * A, const void * const * B, const void * const * ahead, int n_ahead, bool first, int K, int N) {
    static constexpr int RN = GEMM_ROWS_RN[RM];

    const int64_t nv = N / GEMM_F32_EPR;

    // the last vectors side by side too: a single one waits for its last multiply-add
    int64_t j = 0;
    for (; j + RN <= nv && (RN != 3 || nv - j != 4); j += RN) {
        simd_gemm_rows_add_ukernel<RM, RN, F16>(C, A, B, ahead, n_ahead, first, K, j);
    }
    if constexpr (RN > 4) {
        for (; j + 4 <= nv; j += 4) {
            simd_gemm_rows_add_ukernel<RM, 4, F16>(C, A, B, ahead, n_ahead, first, K, j);
        }
    }
    if constexpr (RN > 2) {
        for (; j + 2 <= nv; j += 2) {
            simd_gemm_rows_add_ukernel<RM, 2, F16>(C, A, B, ahead, n_ahead, first, K, j);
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

// C[M x N] = A[M x K] * B[N x K]^T, M <= GEMM_ROWS_RM, K a multiple of GEMM_F32_EPR. B has GEMM_ROWS_PAD pointers more than N,
// and as many elements after the N of a row of C are written.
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

// fork: C[M x N] (+)= A[M x K] * B[K x N] for rows of B that lie one after the other, stride floats apart. For the products
// of attention without a mask: the scores of a tile (B: the cells of K as columns) and its sums of V. An element of C is one
// chain of multiply-adds in the order of K, whatever the shape of the kernel that has it, so its bits depend on its own row of
// A alone. The kernels keep 20 to 25 sums in registers (12 with 16 registers): enough chains for four units with a latency of
// four cycles.
//
// The most sums of a kernel and the most vectors of a row of B in it. Beside the sums a kernel needs a register for each row of A or
// for each vector of B, and one for the other side: 6 rows by 4 vectors, 5 by 5 or 4 by 6 with 32 registers, 6 by 2 or 4 by 3 with
// 16. aarch64 has 32 too, but takes 5 by 4 or 4 by 5: more sums are no faster there, and leave no register to a compiler that
// moves the loads up.
#if defined(__AVX512F__)
    static constexpr int GEMM_BLOCK_SUMS = 25;
    static constexpr int GEMM_BLOCK_RN   = 6;
#elif defined(__ARM_NEON) && defined(__aarch64__)
    static constexpr int GEMM_BLOCK_SUMS = 20;
    static constexpr int GEMM_BLOCK_RN   = 5;
#else
    static constexpr int GEMM_BLOCK_SUMS = 12;
    static constexpr int GEMM_BLOCK_RN   = 3;
#endif

template <int RM, int RN>
static inline void simd_gemm_block_ukernel(float * const * C, const float * const * A, const float * B, int64_t stride, bool first, int K, int64_t jv) {
    static constexpr int KN = GEMM_F32_EPR;

    GEMM_F32_VEC acc[RM][RN];
    GEMM_UNROLL
    for (int i = 0; i < RM; i++) {
        GEMM_UNROLL
        for (int r = 0; r < RN; r++) {
            acc[i][r] = first ? GEMM_F32_VEC_SET1(0.0f) : GEMM_F32_VEC_LOAD(C[i] + (jv + r) * KN);
        }
    }

    B += jv * KN;
    int64_t kk = 0;
#if defined(__ARM_NEON) && defined(__aarch64__) && defined(__clang__)
    // Four rows of B with one vector of each row of A. Of the loop below clang makes loads that copy a value into all lanes, and
    // such a copy costs as much as a multiply-add on many cores (GCC loads the value alone and multiplies by a lane)
    for (; kk + 4 <= K; kk += 4) {
        float32x4_t a[RM];
        GEMM_UNROLL
        for (int i = 0; i < RM; i++) {
            a[i] = vld1q_f32(A[i] + kk);
        }
        #define GEMM_BLOCK_STEP(l) \
            GEMM_UNROLL \
            for (int r = 0; r < RN; r++) { \
                const float32x4_t b = vld1q_f32(B + (kk + l) * stride + r * 4); \
                GEMM_UNROLL \
                for (int i = 0; i < RM; i++) { \
                    acc[i][r] = vfmaq_laneq_f32(acc[i][r], b, a[i], l); \
                } \
            }
        GEMM_BLOCK_STEP(0)
        GEMM_BLOCK_STEP(1)
        GEMM_BLOCK_STEP(2)
        GEMM_BLOCK_STEP(3)
        #undef GEMM_BLOCK_STEP
    }
#endif
    for (; kk < K; kk++) {
        simd_gemm_rows_fma(acc,
            [&](const int i) { return GEMM_F32_VEC_SET1(A[i][kk]); },
            [&](const int r) { return GEMM_F32_VEC_LOAD(B + kk * stride + r * KN); });
    }

    GEMM_UNROLL
    for (int i = 0; i < RM; i++) {
        GEMM_UNROLL
        for (int r = 0; r < RN; r++) {
            GEMM_F32_VEC_STORE(C[i] + (jv + r) * KN, acc[i][r]);
        }
    }
}

// the rows of A side by side for rows of C of nv vectors, and how many of the vectors that are left the next kernel takes
static inline int simd_gemm_block_rows(int nv) {
    if constexpr (GEMM_BLOCK_RN == 6) {
        return nv < 4 || nv % 4 == 0 ? 6 : nv % 4 <= nv / 4 ? 5 : 4;
    } else if constexpr (GEMM_BLOCK_RN == 5) {
        return nv < 4 || nv % 4 == 0 ? 5 : 4;
    } else {
        return nv % 3 == 0 || nv % 2 != 0 ? 4 : 6;
    }
}

static inline int simd_gemm_block_next(int rm, int left) {
    if constexpr (GEMM_BLOCK_RN == 6) {
        return left < 4 ? left : rm == 6 || left % 4 == 0 || left == 7 ? 4 : rm == 5 || left == 5 ? 5 : 6;
    } else if constexpr (GEMM_BLOCK_RN == 5) {
        return left < 4 ? left : rm == 5 || left % 4 == 0 || left == 6 || left == 7 ? 4 : 5;
    } else {
        return left < 2 ? left : rm == 6 || (left % 3 != 0 && left % 3 != 1) || left == 4 || left == 2 ? 2 : 3;
    }
}

// C[i][l] = B[l][i] for a vector's number of rows of B, m of its columns
static inline void simd_gemm_transpose(float * C, int64_t stride, const float * const * B, int m) {
#if defined(__AVX512F__)
    // four rows of B in the quarters of a vector, then 4 x 4 in every quarter
    for (int q = 0; q < 16 && q < m; q += 4) {
        __m512 x[4];
        for (int l = 0; l < 4; l++) {
            __m512 v = _mm512_castps128_ps512(_mm_loadu_ps(B[l] + q));
            v = _mm512_insertf32x4(v, _mm_loadu_ps(B[l + 4]  + q), 1);
            v = _mm512_insertf32x4(v, _mm_loadu_ps(B[l + 8]  + q), 2);
            x[l] = _mm512_insertf32x4(v, _mm_loadu_ps(B[l + 12] + q), 3);
        }
        const __m512 a = _mm512_unpacklo_ps(x[0], x[1]);
        const __m512 b = _mm512_unpackhi_ps(x[0], x[1]);
        const __m512 c = _mm512_unpacklo_ps(x[2], x[3]);
        const __m512 d = _mm512_unpackhi_ps(x[2], x[3]);
        const __m512 y[4] = { _mm512_shuffle_ps(a, c, 0x44), _mm512_shuffle_ps(a, c, 0xee), _mm512_shuffle_ps(b, d, 0x44), _mm512_shuffle_ps(b, d, 0xee) };
        for (int i = 0; i < 4 && q + i < m; i++) {
            _mm512_storeu_ps(C + (q + i) * stride, y[i]);
        }
    }
#elif defined(__AVX__)
    for (int q = 0; q < 8 && q < m; q += 4) {
        __m256 x[4];
        for (int l = 0; l < 4; l++) {
            x[l] = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(B[l] + q)), _mm_loadu_ps(B[l + 4] + q), 1);
        }
        const __m256 a = _mm256_unpacklo_ps(x[0], x[1]);
        const __m256 b = _mm256_unpackhi_ps(x[0], x[1]);
        const __m256 c = _mm256_unpacklo_ps(x[2], x[3]);
        const __m256 d = _mm256_unpackhi_ps(x[2], x[3]);
        const __m256 y[4] = { _mm256_shuffle_ps(a, c, 0x44), _mm256_shuffle_ps(a, c, 0xee), _mm256_shuffle_ps(b, d, 0x44), _mm256_shuffle_ps(b, d, 0xee) };
        for (int i = 0; i < 4 && q + i < m; i++) {
            _mm256_storeu_ps(C + (q + i) * stride, y[i]);
        }
    }
#elif defined(__ARM_NEON) && defined(__aarch64__)
    const float32x4x2_t ab = vtrnq_f32(vld1q_f32(B[0]), vld1q_f32(B[1]));
    const float32x4x2_t cd = vtrnq_f32(vld1q_f32(B[2]), vld1q_f32(B[3]));
    const float32x4_t y[4] = {
        vcombine_f32(vget_low_f32(ab.val[0]),  vget_low_f32(cd.val[0])),
        vcombine_f32(vget_low_f32(ab.val[1]),  vget_low_f32(cd.val[1])),
        vcombine_f32(vget_high_f32(ab.val[0]), vget_high_f32(cd.val[0])),
        vcombine_f32(vget_high_f32(ab.val[1]), vget_high_f32(cd.val[1])),
    };
    for (int i = 0; i < m; i++) {
        vst1q_f32(C + i * stride, y[i]);
    }
#else
    for (int i = 0; i < m; i++) {
        for (int l = 0; l < GEMM_F32_EPR; l++) {
            C[i * stride + l] = B[l][i];
        }
    }
#endif
}

template <int RM>
static inline void simd_gemm_block_width(float * const * C, const float * const * A, const float * B, int64_t stride, bool first, int K, int64_t jv, int rn) {
    #define GEMM_BLOCK_CASE(RN) \
        case RN: \
            if constexpr (RN <= GEMM_BLOCK_RN && RM * RN <= GEMM_BLOCK_SUMS) { \
                simd_gemm_block_ukernel<RM, RN>(C, A, B, stride, first, K, jv); \
                return; \
            } \
            break;
    switch (rn) {
        GEMM_BLOCK_CASE(1)
        GEMM_BLOCK_CASE(2)
        GEMM_BLOCK_CASE(3)
        GEMM_BLOCK_CASE(4)
        GEMM_BLOCK_CASE(5)
        GEMM_BLOCK_CASE(6)
    }
    #undef GEMM_BLOCK_CASE
    GGML_ABORT("fatal error");
}

// C[M x N] (+)= A[M x K] * B[K x N], N a multiple of GEMM_F32_EPR; first: C starts from 0
static void simd_gemm_block(float * const * C, const float * const * A, const float * B, int64_t stride, bool first, int M, int K, int N) {
    const int nv = N / GEMM_F32_EPR;
    const int rm = simd_gemm_block_rows(nv);
    for (int i = 0; i < M; i += rm) {
        for (int j = 0, rn; j < nv; j += rn) {
            rn = simd_gemm_block_next(rm, nv - j);
            switch (MIN(rm, M - i)) { // (6 at most)
                case 1: simd_gemm_block_width<1>(C + i, A + i, B, stride, first, K, j, rn); break;
                case 2: simd_gemm_block_width<2>(C + i, A + i, B, stride, first, K, j, rn); break;
                case 3: simd_gemm_block_width<3>(C + i, A + i, B, stride, first, K, j, rn); break;
                case 4: simd_gemm_block_width<4>(C + i, A + i, B, stride, first, K, j, rn); break;
                case 5: simd_gemm_block_width<5>(C + i, A + i, B, stride, first, K, j, rn); break;
                case 6: simd_gemm_block_width<6>(C + i, A + i, B, stride, first, K, j, rn); break;
                default: GGML_ABORT("fatal error");
            }
        }
    }
}

// n elements of a row of F32 or F16 as F32, padded with zeros to whole vectors
static inline void simd_gemm_copy(float * y, const void * x, bool f16, int n) {
    static constexpr int KN = GEMM_F32_EPR;
    if (f16 && !GEMM_ROWS_F16) {
        ggml_cpu_fp16_to_fp32((const ggml_fp16_t *) x, y, n);
        for (int j = n; j % KN != 0; j++) {
            y[j] = 0.0f;
        }
        return;
    }
    int j = 0;
    for (; j + KN <= n; j += KN) {
        GEMM_F32_VEC_STORE(y + j, f16 ? simd_gemm_load<true>(x, j / KN) : simd_gemm_load<false>(x, j / KN));
    }
    if (j < n) {
        const int size = f16 ? sizeof(ggml_fp16_t) : sizeof(float);
        float last[KN] = {};
        memcpy(last, (const char *) x + j * size, (n - j) * size);
        GEMM_F32_VEC_STORE(y + j, f16 ? simd_gemm_load<true>(last, 0) : simd_gemm_load<false>(last, 0));
    }
}

// C[kk][j] = B[j][kk] * scale for the n rows of B, which lie stride_b floats apart and hold K elements padded to whole vectors,
// and 0 for the other columns below stride (a multiple of GEMM_F32_EPR)
static void simd_gemm_columns(float * C, int64_t stride, const float * B, int64_t stride_b, int n, int K, float scale) {
    static constexpr int KN = GEMM_F32_EPR;
    static const float zeros[KN] = {};

    const GEMM_F32_VEC vs = GEMM_F32_VEC_SET1(scale);
    const GEMM_F32_VEC v0 = GEMM_F32_VEC_SET1(0.0f);
    for (int64_t kk = 0; kk < K; kk += KN) {
        const int m = (int) MIN(KN, K - kk);
        for (int64_t j = 0; j < stride; j += KN) {
            const float * b[KN];
            for (int l = 0; l < KN; l++) {
                b[l] = j + l < n ? B + (j + l) * stride_b + kk : zeros;
            }
            simd_gemm_transpose(C + kk * stride + j, stride, b, m);
        }
        for (int64_t j = 0; j < m * stride; j += KN) {
            float * c = C + kk * stride + j;
            GEMM_F32_VEC_STORE(c, GEMM_F32_VEC_FMA(v0, GEMM_F32_VEC_LOAD(c), vs));
        }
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

static constexpr int  GEMM_ROWS_PAD = 0;
static constexpr int  GEMM_ROWS_EPR = 1;
static constexpr int  GEMM_ROWS_STEP = 1;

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

static void simd_gemm_block(float * const * C, const float * const * A, const float * B, int64_t stride, bool first, int M, int K, int N) {
    for (int64_t i = 0; i < M; i++) {
        float * GGML_RESTRICT c = C[i];
        for (int64_t j = 0; first && j < N; j++) {
            c[j] = 0.0f;
        }
        for (int64_t kk = 0; kk < K; kk++) {
            for (int64_t j = 0; j < N; j++) {
                c[j] += A[i][kk] * B[kk * stride + j];
            }
        }
    }
}

static inline void simd_gemm_copy(float * y, const void * x, bool f16, int n) {
    if (f16) {
        ggml_cpu_fp16_to_fp32((const ggml_fp16_t *) x, y, n);
    } else {
        memcpy(y, x, n * sizeof(float));
    }
}

static void simd_gemm_columns(float * C, int64_t stride, const float * B, int64_t stride_b, int n, int K, float scale) {
    for (int64_t kk = 0; kk < K; kk++) {
        for (int64_t j = 0; j < stride; j++) {
            C[kk * stride + j] = j < n ? B[j * stride_b + kk] * scale : 0.0f;
        }
    }
}

#endif // GGML_SIMD
