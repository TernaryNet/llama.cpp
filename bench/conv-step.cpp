#include "conv-step.h"

#include "ggml-cpu-impl.h"
#include "simd-mappings.h"
#include "vec.h"

#include <algorithm>
#include <cmath>

// A thread takes a range of the channels and goes through the tokens from the last one to the first: an output may lie
// where the input of its own token lay, and the outputs still to come need only earlier tokens. No thread writes what
// another one reads.

#if defined(__AVX512F__)
#define CONV_STEP_EPR 16
typedef __m512 conv_vec;
static inline conv_vec conv_zero() { return _mm512_setzero_ps(); }
static inline conv_vec conv_load(const float * p) { return _mm512_loadu_ps(p); }
static inline void     conv_store(float * p, conv_vec v) { _mm512_storeu_ps(p, v); }
static inline conv_vec conv_madd(conv_vec sum, conv_vec a, conv_vec b) { return _mm512_fmadd_ps(a, b, sum); }
#elif defined(__AVX2__) && defined(__FMA__)
#define CONV_STEP_EPR 8
typedef __m256 conv_vec;
static inline conv_vec conv_zero() { return _mm256_setzero_ps(); }
static inline conv_vec conv_load(const float * p) { return _mm256_loadu_ps(p); }
static inline void     conv_store(float * p, conv_vec v) { _mm256_storeu_ps(p, v); }
static inline conv_vec conv_madd(conv_vec sum, conv_vec a, conv_vec b) { return _mm256_fmadd_ps(a, b, sum); }
#elif defined(__ARM_NEON) && defined(__aarch64__)
#define CONV_STEP_EPR 4
typedef float32x4_t conv_vec;
static inline conv_vec conv_zero() { return vdupq_n_f32(0.0f); }
static inline conv_vec conv_load(const float * p) { return vld1q_f32(p); }
static inline void     conv_store(float * p, conv_vec v) { vst1q_f32(p, v); }
static inline conv_vec conv_madd(conv_vec sum, conv_vec a, conv_vec b) { return vfmaq_f32(sum, a, b); }
#endif

#ifndef CONV_STEP_BLOCK
#define CONV_STEP_BLOCK 1024 // channels whose tokens are worked off together
#endif
#ifndef CONV_STEP_AHEAD
#define CONV_STEP_AHEAD 0    // tiles from which the inputs are asked for ahead of time
#endif

#define CONV_STEP_TOKENS 4   // tokens of a tile
#define CONV_STEP_TAPS   4   // at most
#define CONV_STEP_ALIGN  16  // a thread's channels start at a multiple of it: a cache line, a whole vector of every build

#if defined(CONV_STEP_EPR)

static int conv_step_block = CONV_STEP_BLOCK; // variables for the trials only
static int conv_step_ahead = CONV_STEP_AHEAD;
static int conv_step_write = 0;
static thread_local const float * conv_step_prev = nullptr; // trial: the rows before the first token, by tokens

// The terms of row R of the inputs in the T sums: tap R - J of sum J. Written out by templates: with loops some compilers
// keep the sums in memory.
template <int NC, int T, int R, int J>
static inline void conv_step_terms(conv_vec * sum, const conv_vec v, const conv_vec * tap) {
    if constexpr (J < T) {
        if constexpr (R >= J && R - J < NC) {
            sum[J] = conv_madd(sum[J], v, tap[R - J]);
        }
        conv_step_terms<NC, T, R, J + 1>(sum, v, tap);
    }
}

// a row after the other: each of the sums takes its taps in order
template <int NC, int T, int R>
static inline void conv_step_rows(conv_vec * sum, const float * const * x, const int64_t c, const conv_vec * tap) {
    if constexpr (R < NC - 1 + T) {
        conv_step_terms<NC, T, R, 0>(sum, conv_load(x[R] + c), tap);
        conv_step_rows<NC, T, R + 1>(sum, x, c, tap);
    }
}

// T tokens of n channels: y[j] = the sum over the taps k of x[j + k]*w[k]. x holds NC - 1 + T rows, the oldest first.
template <int NC, int T, bool AHEAD>
static void conv_step_tile(const int64_t n, const float * const * x, const float * const * w, float * const * y, const char * const * ahead) {
    int64_t c = 0;
    for (; c + CONV_STEP_EPR <= n; c += CONV_STEP_EPR) {
        conv_vec tap[NC];
        for (int k = 0; k < NC; ++k) {
            tap[k] = conv_load(w[k] + c);
        }
        conv_vec sum[T];
        for (int j = 0; j < T; ++j) {
            sum[j] = conv_zero();
        }
        conv_step_rows<NC, T, 0>(sum, x, c, tap);
        if (AHEAD && c % 16 == 0) {
            for (int j = 0; j < T; ++j) {
                if (conv_step_write) {
                    __builtin_prefetch(ahead[j] + c*sizeof(float), 1, 3);
                } else {
                    __builtin_prefetch(ahead[j] + c*sizeof(float), 0, 3);
                }
            }
        }
        for (int j = 0; j < T; ++j) {
            conv_store(y[j] + c, sum[j]);
        }
    }
    for (; c < n; ++c) {
        float sum[T];
        for (int j = 0; j < T; ++j) {
            sum[j] = 0.0f;
            for (int k = 0; k < NC; ++k) {
                sum[j] = fmaf(x[j + k][c], w[k][c], sum[j]);
            }
        }
        for (int j = 0; j < T; ++j) {
            y[j][c] = sum[j];
        }
    }
}

template <int NC>
static void conv_step_channels(const ggml_conv_step & s, const int64_t c0, const int64_t n) {
    // the taps and the state of these channels, turned round: a row a tap, a row a token before the first
    alignas(64) float taps[NC][CONV_STEP_BLOCK];
    alignas(64) float hist[NC - 1][CONV_STEP_BLOCK];
    for (int64_t c = 0; c < n; ++c) {
        const float * w = (const float *) ((const char *) s.w + (c0 + c)*s.w_nb);
        const float * h = (const float *) ((const char *) s.cat + (c0 + c)*s.cat_nb);
        for (int k = 0; k < NC; ++k) {
            taps[k][c] = w[k];
        }
        for (int k = 0; k < NC - 1; ++k) {
            hist[k][c] = conv_step_prev ? conv_step_prev[k*s.n_ch + c0 + c] : h[k];
        }
    }
    const float * w[NC];
    for (int k = 0; k < NC; ++k) {
        w[k] = taps[k];
    }
    // the input of token t; the state holds the tokens -(NC - 1) to -1
    const auto in = [&](const int64_t t) {
        return t < 0 ? hist[t + NC - 1] : (const float *) ((const char *) s.x + t*s.x_nb) + c0;
    };

    constexpr int T = CONV_STEP_TOKENS;
    for (int64_t t = s.n_t; t > 0; ) {
        const int nt = (int) std::min<int64_t>(T, t);
        t -= nt;
        const float * x[NC - 1 + T];
        float *       y[T];
        const char *  ahead[T];
        for (int r = 0; r < NC - 1 + nt; ++r) {
            x[r] = in(t - (NC - 1) + r);
        }
        for (int j = 0; j < nt; ++j) {
            y[j] = (float *) ((char *) s.y + (t + j)*s.y_nb) + c0;
        }
        if (nt == T) {
            const int64_t first = t - (NC - 1) - (int64_t) T*conv_step_ahead;
            if (conv_step_ahead && first >= 0) {
                for (int j = 0; j < T; ++j) {
                    ahead[j] = (const char *) in(first + j);
                }
                conv_step_tile<NC, T, true>(n, x, w, y, ahead);
            } else {
                conv_step_tile<NC, T, false>(n, x, w, y, ahead);
            }
        } else {
            for (int j = nt - 1; j >= 0; --j) {
                conv_step_tile<NC, 1, false>(n, x + j, w, y + j, ahead);
            }
        }
        if (s.silu) {
            for (int j = 0; j < nt; ++j) {
                ggml_vec_silu_f32((int) n, y[j], y[j]);
            }
        }
    }
}

#endif // CONV_STEP_EPR

static void conv_step_share(const int64_t n, const int ith, const int nth, int64_t & a, int64_t & b) {
    const int64_t units = (n + CONV_STEP_ALIGN - 1)/CONV_STEP_ALIGN;
    a = std::min(n, units*ith/nth*CONV_STEP_ALIGN);
    b = std::min(n, units*(ith + 1)/nth*CONV_STEP_ALIGN);
}

bool ggml_conv_step_takes(const int nc) {
#if defined(CONV_STEP_EPR)
    return nc >= 2 && nc <= CONV_STEP_TAPS;
#else
    GGML_UNUSED(nc);
    return false;
#endif
}

void ggml_conv_step_ends(const float * state, const size_t state_nb, const float * x, const size_t x_nb, const int64_t n_ch,
        const int64_t n_t, const int nc, float * cat, const size_t cat_nb, const int ith, const int nth) {
    int64_t c0, c1;
    conv_step_share(n_ch, ith, nth, c0, c1);
    const int64_t n = nc - 1;
    for (int64_t c = c0; c < c1; ++c) {
        const float * h = (const float *) ((const char *) state + c*state_nb);
        float *       d = (float *) ((char *) cat + c*cat_nb);
        for (int64_t k = 0; k < n; ++k) {
            d[k] = h[k];
        }
        // the last columns; with few tokens some of them are the state's
        for (int64_t k = std::max(n, n_t); k < n + n_t; ++k) {
            d[k] = ((const float *) ((const char *) x + (k - n)*x_nb))[c];
        }
    }
}

void ggml_conv_step_run(const ggml_conv_step & s, const int ith, const int nth) {
#if defined(CONV_STEP_EPR)
    int64_t c0, c1;
    conv_step_share(s.n_ch, ith, nth, c0, c1);
    for (int64_t c = c0; c < c1; c += conv_step_block) {
        const int64_t n = std::min<int64_t>(conv_step_block, c1 - c);
        switch (s.nc) {
            case 2: conv_step_channels<2>(s, c, n); break;
            case 3: conv_step_channels<3>(s, c, n); break;
            case 4: conv_step_channels<4>(s, c, n); break;
            default: GGML_ABORT("fatal error");
        }
    }
#else
    GGML_UNUSED(s);
    GGML_UNUSED(ith);
    GGML_UNUSED(nth);
    GGML_ABORT("fatal error");
#endif
}
