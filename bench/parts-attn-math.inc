#if defined(SIMD_GEMM_ROWS)

// fork: the scores of a tile (see below) in the vectors of the matrix kernels. GGML_FA_VEC_EXP: where vec.h has the
// exponential function for these vectors
#if !defined(GEMM_F32_VEC)
    // (no vector kernels)
#elif defined(__AVX512F__)
    #define GGML_FA_VEC_MIN(a, b) _mm512_min_ps(a, b)
    #define GGML_FA_VEC_MAX(a, b) _mm512_max_ps(a, b)
    #define GGML_FA_VEC_ADD(a, b) _mm512_add_ps(a, b)
    #define GGML_FA_VEC_SUB(a, b) _mm512_sub_ps(a, b)
    #define GGML_FA_VEC_MUL(a, b) _mm512_mul_ps(a, b)
    #define GGML_FA_VEC_REDUCE_MAX(x) _mm512_reduce_max_ps(x)
    #if defined(__AVX512DQ__)
        #define GGML_FA_VEC_EXP(x)    ggml_v_expf(x)
    #endif
#elif defined(__AVX__)
    #define GGML_FA_VEC_MIN(a, b) _mm256_min_ps(a, b)
    #define GGML_FA_VEC_MAX(a, b) _mm256_max_ps(a, b)
    #define GGML_FA_VEC_ADD(a, b) _mm256_add_ps(a, b)
    #define GGML_FA_VEC_SUB(a, b) _mm256_sub_ps(a, b)
    #define GGML_FA_VEC_MUL(a, b) _mm256_mul_ps(a, b)
    #define GGML_FA_VEC_REDUCE_MAX(x) ggml_fa_reduce_max(_mm_max_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1)))
    #if defined(__AVX2__) && defined(__FMA__)
        #define GGML_FA_VEC_EXP(x)    ggml_v_expf(x)
    #endif
#elif defined(__SSE2__)
    #define GGML_FA_VEC_MIN(a, b) _mm_min_ps(a, b)
    #define GGML_FA_VEC_MAX(a, b) _mm_max_ps(a, b)
    #define GGML_FA_VEC_ADD(a, b) _mm_add_ps(a, b)
    #define GGML_FA_VEC_SUB(a, b) _mm_sub_ps(a, b)
    #define GGML_FA_VEC_MUL(a, b) _mm_mul_ps(a, b)
    #define GGML_FA_VEC_REDUCE_MAX(x) ggml_fa_reduce_max(x)
    #define GGML_FA_VEC_EXP(x)    ggml_v_expf(x)
#elif defined(__ARM_NEON) && defined(__aarch64__)
    #define GGML_FA_VEC_MIN(a, b) vminnmq_f32(a, b)
    #define GGML_FA_VEC_MAX(a, b) vmaxq_f32(a, b)
    #define GGML_FA_VEC_ADD(a, b) vaddq_f32(a, b)
    #define GGML_FA_VEC_SUB(a, b) vsubq_f32(a, b)
    #define GGML_FA_VEC_MUL(a, b) vmulq_f32(a, b)
    #define GGML_FA_VEC_REDUCE_MAX(x) vmaxvq_f32(x)
    #if !defined(__ARM_FEATURE_SVE)
        #define GGML_FA_VEC_EXP(x)    ggml_v_expf(x)
    #endif
#endif

#if defined(GGML_FA_VEC_MAX) && defined(__SSE2__)
static inline float ggml_fa_reduce_max(__m128 x) {
    x = _mm_max_ps(x, _mm_movehl_ps(x, x));
    x = _mm_max_ss(x, _mm_shuffle_ps(x, x, 1));
    return _mm_cvtss_f32(x);
}
#endif

static constexpr int GGML_FA_KV = 64; // the most cells of a tile

// x[j] = x[j]*scale for j < n, -INFINITY for the others of GGML_FA_KV. Returns the maximum
static inline float ggml_fa_scale_max(float * x, const int n, const float scale) {
    static constexpr int N = GGML_FA_KV;
#if defined(GGML_FA_VEC_MAX)
    static constexpr int EPR = GEMM_F32_EPR;

    // INFINITY for the n elements, -INFINITY after them
    #define GGML_FA_X8(x)  x, x, x, x, x, x, x, x
    #define GGML_FA_X64(x) GGML_FA_X8(GGML_FA_X8(x))
    static const float limits[2*N] = { GGML_FA_X64(INFINITY), GGML_FA_X64(-INFINITY) };
    #undef GGML_FA_X8
    #undef GGML_FA_X64

    const float      * lim = limits + N - n;
    const GEMM_F32_VEC vs  = GEMM_F32_VEC_SET1(scale);

    // the elements after the n are not set and may be NaN: the minimum has to be the limit then (on x86 it is the second
    // value, FMINNM gives the number)
    GEMM_F32_VEC max[4];
    for (int j = 0; j < N; j += 4*EPR) {
        for (int r = 0; r < 4; ++r) {
            const int i = j + r*EPR;
            const GEMM_F32_VEC y = GGML_FA_VEC_MIN(GGML_FA_VEC_MUL(GEMM_F32_VEC_LOAD(x + i), vs), GEMM_F32_VEC_LOAD(lim + i));
            GEMM_F32_VEC_STORE(x + i, y);
            max[r] = j == 0 ? y : GGML_FA_VEC_MAX(max[r], y);
        }
    }
    return GGML_FA_VEC_REDUCE_MAX(GGML_FA_VEC_MAX(GGML_FA_VEC_MAX(max[0], max[1]), GGML_FA_VEC_MAX(max[2], max[3])));
#else
    float res = -INFINITY;
    for (int j = 0; j < N; ++j) {
        x[j] = j < n ? x[j]*scale : -INFINITY;
        res  = MAX(res, x[j]);
    }
    return res;
#endif
}

// x[j] = exp(x[j] - max) for GGML_FA_KV elements. Returns their sum
static inline float ggml_fa_exp(float * x, const float max) {
    static constexpr int N = GGML_FA_KV;
#if defined(GGML_FA_VEC_EXP)
    static constexpr int EPR = GEMM_F32_EPR;

    const GEMM_F32_VEC vm = GEMM_F32_VEC_SET1(max);

    GEMM_F32_VEC sum[4];
    for (int j = 0; j < N; j += 4*EPR) {
        for (int r = 0; r < 4; ++r) {
            const int i = j + r*EPR;
            const GEMM_F32_VEC y = GGML_FA_VEC_EXP(GGML_FA_VEC_SUB(GEMM_F32_VEC_LOAD(x + i), vm));
            GEMM_F32_VEC_STORE(x + i, y);
            sum[r] = j == 0 ? y : GGML_FA_VEC_ADD(sum[r], y);
        }
    }
    float s[4];
    simd_gemm_hsum4(sum[0], sum[1], sum[2], sum[3], s);
    return (s[0] + s[1]) + (s[2] + s[3]);
#else
    return (float) ggml_vec_soft_max_f32(N, x, x, max);
#endif
}

#endif
