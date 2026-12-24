// The causal convolution over the tokens (SSM_CONV) where it stands in a graph. A loop over the operation alone leaves its
// output in the cache of the core that writes it next time. In a graph the steps before and after it share the work out
// another way: the input is put together by channels, the output is read by tokens, so its lines come from other cores.
//
//   steps: source (by tokens) -> put together, transposed (by channels) -> convolution -> a use in place (by tokens)
//
//   old:    a token at a time, a scalar loop over the channels
//   scalar: blocks of 16 channels by 256 tokens, the sums along the tokens in a scratch by scalar multiply-adds, then
//           transposed: a line a token. What a build with SVE runs
//   now:    the same with whole vectors along the tokens. What the other builds run
//   out R T: the same with R channels (0: all of the thread) by T tokens: R contiguous outputs a token
//   in T:   the input of T tokens transposed into a scratch, the sums across the channels straight into the output
//   fused:  from the source by tokens, nothing put together or transposed
//
// Printed: the best and the median time of the convolution, of the step before it and of the use after it, microseconds.
// A build with -DBENCH_PARTS=conv compiles this file into the CPU backend.

#include "ggml-cpu-impl.h"
#include "simd-mappings.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

void bench_parts(const char * label);

namespace {

constexpr int K = 4;

double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct barrier {
    std::atomic<int> left;
    std::atomic<int> turn{0};
    int n;
    explicit barrier(int n_) : left(n_), n(n_) {}
    void wait() {
        const int t = turn.load(std::memory_order_acquire);
        if (left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            left.store(n, std::memory_order_relaxed);
            turn.store(t + 1, std::memory_order_release);
            return;
        }
        while (turn.load(std::memory_order_acquire) == t) {
#if defined(__aarch64__)
            __asm__ volatile("isb");
#elif defined(__x86_64__)
            __builtin_ia32_pause();
#endif
        }
    }
};

struct job {
    int64_t C, N;            // channels, tokens
    const float * src;       // [N][C]
    const float * hist;      // [K - 1][C]
    float * cat;             // [C][K - 1 + N]
    const float * w;         // [C][K]
    float * dst;             // [N][C]
};

// ---- the vector along the tokens: NEON on aarch64, with SVE or without (the header's vectors are SVE's there and its
// constant for their width is that of 32-byte registers)
#if defined(__ARM_NEON) && defined(__aarch64__)
typedef float32x4_t vf;
constexpr int VW = 4;
inline vf   vzero() { return vdupq_n_f32(0.0f); }
inline vf   vget(const float * p) { return vld1q_f32(p); }
inline vf   vall(float x) { return vdupq_n_f32(x); }
inline void vput(float * p, vf v) { vst1q_f32(p, v); }
inline vf   vmadd(vf sum, vf a, vf b) { return vfmaq_f32(sum, a, b); }
#else
typedef GGML_F32_VEC vf;
constexpr int VW = GGML_F32_EPR;
inline vf   vzero() { return GGML_F32_VEC_ZERO; }
inline vf   vget(const float * p) { return GGML_F32_VEC_LOAD(p); }
inline vf   vall(float x) { return GGML_F32_VEC_SET1(x); }
inline void vput(float * p, vf v) { GGML_F32_VEC_STORE(p, v); }
inline vf   vmadd(vf sum, vf a, vf b) { return GGML_F32_VEC_FMA(sum, a, b); }
#endif

// ---- four by four
#if defined(__ARM_NEON)
typedef float32x4_t v4;
inline v4 ld4(const float * p) { return vld1q_f32(p); }
inline void st4(float * p, v4 v) { vst1q_f32(p, v); }
inline void turn4(v4 & a, v4 & b, v4 & c, v4 & d) {
    const float32x4_t ab0 = vzip1q_f32(a, b), ab1 = vzip2q_f32(a, b), cd0 = vzip1q_f32(c, d), cd1 = vzip2q_f32(c, d);
    a = vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(ab0), vreinterpretq_f64_f32(cd0)));
    b = vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(ab0), vreinterpretq_f64_f32(cd0)));
    c = vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(ab1), vreinterpretq_f64_f32(cd1)));
    d = vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(ab1), vreinterpretq_f64_f32(cd1)));
}
#else
typedef __m128 v4;
inline v4 ld4(const float * p) { return _mm_loadu_ps(p); }
inline void st4(float * p, v4 v) { _mm_storeu_ps(p, v); }
inline void turn4(v4 & a, v4 & b, v4 & c, v4 & d) { _MM_TRANSPOSE4_PS(a, b, c, d); }
#endif

// y[j][i] = x[i][j] for m rows of x (xs values apart) and n values of each; the rows of y are ys values apart
void turn(const float * x, int64_t xs, int64_t m, int64_t n, float * y, int64_t ys) {
    for (int64_t j = 0; j < n; j += 4) {
        const int64_t nj = std::min<int64_t>(4, n - j);
        int64_t i = 0;
        if (nj == 4) {
            for (; i + 4 <= m; i += 4) {
                v4 a = ld4(x + (i + 0)*xs + j), b = ld4(x + (i + 1)*xs + j), c = ld4(x + (i + 2)*xs + j), d = ld4(x + (i + 3)*xs + j);
                turn4(a, b, c, d);
                st4(y + (j + 0)*ys + i, a);
                st4(y + (j + 1)*ys + i, b);
                st4(y + (j + 2)*ys + i, c);
                st4(y + (j + 3)*ys + i, d);
            }
        }
        for (; i < m; i++) {
            for (int64_t l = 0; l < nj; l++) {
                y[(j + l)*ys + i] = x[i*xs + j + l];
            }
        }
    }
}

// n outputs along the tokens of a channel
inline void along(int64_t n, const float * x, const float * c, float * y) {
    int64_t t = 0;
    for (; t + VW <= n; t += VW) {
        vf acc = vzero();
        for (int k = 0; k < K; k++) {
            acc = vmadd(acc, vget(x + t + k), vall(c[k]));
        }
        vput(y + t, acc);
    }
    for (; t < n; t++) {
        float s = 0.0f;
        for (int k = 0; k < K; k++) {
            s = fmaf(x[t + k], c[k], s);
        }
        y[t] = s;
    }
}

// one token of n channels: the taps' inputs x[k], the taps' weights c + k*cs
inline void across(int64_t n, const float * const * x, const float * c, int64_t cs, float * y) {
    int64_t i = 0;
    for (; i + VW <= n; i += VW) {
        vf acc = vzero();
        for (int k = 0; k < K; k++) {
            acc = vmadd(acc, vget(x[k] + i), vget(c + k*cs + i));
        }
        vput(y + i, acc);
    }
    for (; i < n; i++) {
        float s = 0.0f;
        for (int k = 0; k < K; k++) {
            s = fmaf(x[k][i], c[k*cs + i], s);
        }
        y[i] = s;
    }
}

void share(int64_t n, int64_t step, int ith, int nth, int64_t & a, int64_t & b) {
    const int64_t units = (n + step - 1)/step;
    const int64_t d = (units + nth - 1)/nth;
    a = std::min(n, d*ith*step);
    b = std::min(n, d*(ith + 1)*step);
}

typedef std::function<void(const job &, int, int)> form;

void conv_old(const job & q, int ith, int nth) {
    int64_t r0, r1;
    share(q.C, 1, ith, nth, r0, r1);
    const int64_t S = K - 1 + q.N;
    for (int64_t t = 0; t < q.N; t++) {
        const float * s = q.cat + r0*S + t;
        const float * c = q.w + r0*K;
        float * x = q.dst + t*q.C + r0;
        for (int64_t i = 0; i < r1 - r0; i++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += s[k + i*S]*c[k + i*K];
            }
            x[i] = sum;
        }
    }
}

// the operator's scalar row: the taps are a variable there, in a function of its own
inline float one(const int nc, const float * x, const float * c) {
    float sum = 0.0f;
    for (int k = 0; k < nc; ++k) {
        sum = fmaf(x[k], c[k], sum);
    }
    return sum;
}
#if defined(__GNUC__)
__attribute__((noinline))
#endif
void along_scalar(const int nc, const int n, const float * x, const float * c, float * y) {
    for (int t = 0; t < n; ++t) {
        y[t] = one(nc, x + t, c);
    }
}

template <bool SCALAR>
void conv_now(const job & q, int ith, int nth) {
    int64_t r0, r1;
    share(q.C, 1, ith, nth, r0, r1);
    const int64_t S = K - 1 + q.N;
    float sums[16*256];
    for (int64_t b = r0; b < r1; b += 16) {
        const int64_t nb = std::min<int64_t>(16, r1 - b);
        for (int64_t t0 = 0; t0 < q.N; t0 += 256) {
            const int64_t nt = std::min<int64_t>(256, q.N - t0);
            for (int64_t r = 0; r < nb; r++) {
                if (SCALAR) {
                    along_scalar(K, (int) nt, q.cat + (b + r)*S + t0, q.w + (b + r)*K, sums + r*256);
                } else {
                    along(nt, q.cat + (b + r)*S + t0, q.w + (b + r)*K, sums + r*256);
                }
            }
            for (int64_t t = 0; t < nt; t++) {
                float * x = q.dst + (t0 + t)*q.C + b;
                for (int64_t r = 0; r < nb; r++) {
                    x[r] = sums[r*256 + t];
                }
            }
        }
    }
}

form conv_out(int64_t R, int64_t T) {
    return [=](const job & q, int ith, int nth) {
        int64_t r0, r1;
        share(q.C, 16, ith, nth, r0, r1);
        const int64_t S = K - 1 + q.N;
        const int64_t step = R ? R : std::max<int64_t>(1, r1 - r0);
        static thread_local std::vector<float> buf;
        buf.resize(step*T + 16);
        float * sums = (float *) (((uintptr_t) buf.data() + 63) & ~(uintptr_t) 63);
        for (int64_t b = r0; b < r1; b += step) {
            const int64_t nb = std::min(step, r1 - b);
            for (int64_t t0 = 0; t0 < q.N; t0 += T) {
                const int64_t nt = std::min(T, q.N - t0);
                for (int64_t r = 0; r < nb; r++) {
                    along(nt, q.cat + (b + r)*S + t0, q.w + (b + r)*K, sums + r*T);
                }
                turn(sums, T, nb, nt, q.dst + t0*q.C + b, q.C);
            }
        }
    };
}

form conv_in(int64_t T) {
    return [=](const job & q, int ith, int nth) {
        int64_t r0, r1;
        share(q.C, 16, ith, nth, r0, r1);
        const int64_t S = K - 1 + q.N;
        const int64_t n = r1 - r0;
        if (n <= 0) {
            return;
        }
        const int64_t ns = (n + 15)/16*16;
        static thread_local std::vector<float> buf;
        buf.resize((T + K - 1 + K)*ns + 16);
        float * w  = (float *) (((uintptr_t) buf.data() + 63) & ~(uintptr_t) 63);
        float * xt = w + K*ns;
        turn(q.w + r0*K, K, n, K, w, ns);
        for (int64_t t0 = 0; t0 < q.N; t0 += T) {
            const int64_t nt = std::min(T, q.N - t0);
            turn(q.cat + r0*S + t0, S, n, nt + K - 1, xt, ns);
            for (int64_t t = 0; t < nt; t++) {
                const float * x[K] = { xt + t*ns, xt + (t + 1)*ns, xt + (t + 2)*ns, xt + (t + 3)*ns };
                across(n, x, w, ns, q.dst + (t0 + t)*q.C + r0);
            }
        }
    };
}

void conv_fused(const job & q, int ith, int nth) {
    int64_t t0, t1;
    share(q.N, 1, ith, nth, t0, t1);
    static thread_local std::vector<float> buf;
    buf.resize(K*q.C + 16);
    float * w = (float *) (((uintptr_t) buf.data() + 63) & ~(uintptr_t) 63);
    turn(q.w, K, q.C, K, w, q.C);
    for (int64_t t = t0; t < t1; t++) {
        const float * x[K];
        for (int k = 0; k < K; k++) {
            const int64_t at = t + k - (K - 1);
            x[k] = at < 0 ? q.hist + (at + K - 1)*q.C : q.src + at*q.C;
        }
        // blocks of channels, so that the taps' weights stay in the first-level cache
        across(q.C, x, w, q.C, q.dst + t*q.C);
    }
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size()/2];
}

void run(const char * label, int64_t C, int64_t N, int nth) {
    std::vector<float> mem((size_t) (C*(3*N + 3*K + 64) + 4096));
    float * p = (float *) (((uintptr_t) mem.data() + 4095) & ~(uintptr_t) 4095);
    float * src = p;             p += C*N;
    float * hist = p;            p += C*(K - 1);
    float * cat = p;             p += C*(N + K - 1);
    float * w = p;               p += C*K;
    p = (float *) (((uintptr_t) p + 63) & ~(uintptr_t) 63);
    float * dst = p;
    uint32_t z = 1;
    auto value = [&]() { z = z*1664525u + 1013904223u; return (float) ((int32_t) z)/2147483648.0f; };
    for (int64_t i = 0; i < C*(N + K - 1); i++) {
        src[i] = value();
    }
    for (int64_t i = 0; i < C*K; i++) {
        w[i] = value();
    }
    const job q = { C, N, src, hist, cat, w, dst };

    struct named { const char * name; form f; bool fused; };
    const std::vector<named> forms = {
        { "old", conv_old, false }, { "scalar", conv_now<true>, false }, { "now", conv_now<false>, false },
        { "out 16 256", conv_out(16, 256), false }, { "out 64 64", conv_out(64, 64), false }, { "out 256 32", conv_out(256, 32), false },
        { "out 0 16", conv_out(0, 16), false }, { "out 0 32", conv_out(0, 32), false }, { "out 0 64", conv_out(0, 64), false },
        { "in 16", conv_in(16), false }, { "in 32", conv_in(32), false }, { "in 64", conv_in(64), false },
        { "fused", conv_fused, true },
    };
    constexpr int ROUNDS = 25;
    std::vector<std::vector<double>> ta(forms.size()), tb(forms.size()), tc(forms.size());
    std::vector<int> wrong(forms.size());

    barrier bar(nth);
    std::vector<float> right((size_t) (C*N));
    double t0 = 0, t1 = 0, t2 = 0, t3 = 0;
    auto work = [&](int ith) {
#if defined(__linux__)
        cpu_set_t all, one;
        if (sched_getaffinity(0, sizeof(all), &all) == 0) {
            int seen = 0;
            for (int c = 0; c < CPU_SETSIZE; c++) {
                if (CPU_ISSET(c, &all) && seen++ == ith) {
                    CPU_ZERO(&one);
                    CPU_SET(c, &one);
                    pthread_setaffinity_np(pthread_self(), sizeof(one), &one);
                    break;
                }
            }
        }
#endif
        int64_t a, b, r0, r1;
        share(N, 1, ith, nth, a, b);
        share(C, 1, ith, nth, r0, r1);
        const int64_t S = K - 1 + N;
        for (int r = 0; r < ROUNDS; r++) {
            for (size_t v = 0; v < forms.size(); v++) {
                // the source is written by tokens
                if (ith == 0) {
                    for (int64_t i = 0; i < C*(K - 1); i++) {
                        hist[i] = -hist[i];
                    }
                }
                for (int64_t t = a; t < b; t++) {
                    float * x = src + t*C;
                    for (int64_t i = 0; i < C; i++) {
                        x[i] = -x[i];
                    }
                }
                bar.wait();
                if (ith == 0) { t0 = now_us(); }
                if (!forms[v].fused) {
                    for (int64_t i = r0; i < r1; i += 16) {
                        const int64_t n = std::min<int64_t>(16, r1 - i);
                        turn(hist + i, C, K - 1, n, cat + i*S, S);
                        turn(src + i, C, N, n, cat + i*S + K - 1, S);
                    }
                }
                bar.wait();
                if (ith == 0) { t1 = now_us(); }
                forms[v].f(q, ith, nth);
                bar.wait();
                if (ith == 0) {
                    t2 = now_us();
                    if (r == 0) {
                        // the sums by the written rule
                        if (v == 0) {
                            for (int64_t t = 0; t < N; t++) {
                                for (int64_t i = 0; i < C; i++) {
                                    float s = 0.0f;
                                    for (int k = 0; k < K; k++) {
                                        s = fmaf(cat[i*S + t + k], w[i*K + k], s);
                                    }
                                    right[t*C + i] = s;
                                }
                            }
                        }
                        for (int64_t i = 0; i < C*N; i++) {
                            // the sign of the source changes from form to form
                            wrong[v] += fabsf(dst[i]) != fabsf(right[i]);
                        }
                    }
                }
                bar.wait();
                if (ith == 0) { t3 = now_us(); }
                for (int64_t t = a; t < b; t++) {
                    float * x = dst + t*C;
                    for (int64_t i = 0; i < C; i++) {
                        x[i] = x[i]*0.5f + 1.0f;
                    }
                }
                bar.wait();
                if (ith == 0) {
                    const double t4 = now_us();
                    if (r) {
                        ta[v].push_back(t1 - t0);
                        tb[v].push_back(t2 - t1);
                        tc[v].push_back(t4 - t3);
                    }
                }
            }
        }
    };
    std::vector<std::thread> pool;
    for (int i = 1; i < nth; i++) {
        pool.emplace_back(work, i);
    }
    std::thread first(work, 0);
    first.join();
    for (auto & t : pool) {
        t.join();
    }
    printf("PART %s conv %lld channels x %lld tokens, %d threads: best (median) in us\n", label, (long long) C, (long long) N, nth);
    for (size_t v = 0; v < forms.size(); v++) {
        printf("PART %s   %-11s together %7.0f (%7.0f)   convolution %7.0f (%7.0f)   use %6.0f (%6.0f)   sum of the medians %7.0f   other bits %d\n",
               label, forms[v].name, *std::min_element(ta[v].begin(), ta[v].end()), median(ta[v]), *std::min_element(tb[v].begin(), tb[v].end()),
               median(tb[v]), *std::min_element(tc[v].begin(), tc[v].end()), median(tc[v]), median(ta[v]) + median(tb[v]) + median(tc[v]), wrong[v]);
    }
    fflush(stdout);
}

}  // namespace

void bench_parts(const char * label) {
    int n = (int) std::thread::hardware_concurrency();
#if defined(__linux__)
    cpu_set_t all;
    if (sched_getaffinity(0, sizeof(all), &all) == 0) {
        n = CPU_COUNT(&all);
    }
#endif
    for (int nth : { n, 1 }) {
        run(label, 352*(int64_t) nth, 512, nth);     // the share of a core on a machine with 48 of them
        run(label, 1152*(int64_t) nth, 512, nth);    // and with 8
        run(label, 1152*(int64_t) nth, 128, nth);
        if (nth > 2) {
            run(label, 1152*(int64_t) nth - 40, 512, nth); // shares that do not start at a line
        }
    }
}
