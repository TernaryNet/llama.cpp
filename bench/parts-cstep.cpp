// The causal convolution of a recurrent layer with the steps around it, as a graph runs them and as one step.
//
//   nodes: put together by channels (CONCAT), sums along the tokens (SSM_CONV), SILU by tokens
//   step:  conv-step.cpp, from the input by tokens to the output by tokens; "+ silu" with the SILU in the same pass
//
// Every case starts with an input that the threads have just written, a range of the channels each, as the product before
// it does, or of the tokens, and ends with a sum of squares a token, as the normalisation that follows reads it. "in place": the output lies where the input lay, which is
// what the graph's allocator does when nothing else needs the input. Best and median time in microseconds.
// A build with -DBENCH_PARTS=cstep compiles this file into the CPU backend.

#include "conv-step.cpp"

#include <atomic>
#include <chrono>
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
#if defined(__ARM_NEON) && defined(__aarch64__)
    for (; t + 4 <= n; t += 4) {
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (int k = 0; k < K; k++) {
            acc = vfmaq_f32(acc, vld1q_f32(x + t + k), vdupq_n_f32(c[k]));
        }
        vst1q_f32(y + t, acc);
    }
#else
    for (; t + GGML_F32_EPR <= n; t += GGML_F32_EPR) {
        GGML_F32_VEC acc = GGML_F32_VEC_ZERO;
        for (int k = 0; k < K; k++) {
            acc = GGML_F32_VEC_FMA(acc, GGML_F32_VEC_LOAD(x + t + k), GGML_F32_VEC_SET1(c[k]));
        }
        GGML_F32_VEC_STORE(y + t, acc);
    }
#endif
    for (; t < n; t++) {
        float s = 0.0f;
        for (int k = 0; k < K; k++) {
            s = fmaf(x[t + k], c[k], s);
        }
        y[t] = s;
    }
}

void share(int64_t n, int64_t step, int ith, int nth, int64_t & a, int64_t & b) {
    const int64_t units = (n + step - 1)/step;
    const int64_t d = (units + nth - 1)/nth;
    a = std::min(n, d*ith*step);
    b = std::min(n, d*(ith + 1)*step);
}

// SSM_CONV: blocks of 16 channels by 256 tokens, the sums in a scratch, then a line a token
void node_conv(int64_t C, int64_t N, const float * cat, const float * w, float * dst, int ith, int nth) {
    int64_t r0, r1;
    share(C, 1, ith, nth, r0, r1);
    const int64_t S = K - 1 + N;
    float sums[16*256];
    for (int64_t b = r0; b < r1; b += 16) {
        const int64_t nb = std::min<int64_t>(16, r1 - b);
        for (int64_t t0 = 0; t0 < N; t0 += 256) {
            const int64_t nt = std::min<int64_t>(256, N - t0);
            for (int64_t r = 0; r < nb; r++) {
                along(nt, cat + (b + r)*S + t0, w + (b + r)*K, sums + r*256);
            }
            for (int64_t t = 0; t < nt; t++) {
                float * x = dst + (t0 + t)*C + b;
                for (int64_t r = 0; r < nb; r++) {
                    x[r] = sums[r*256 + t];
                }
            }
        }
    }
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size()/2];
}

struct variant {
    const char * name;
    int  step; // 0: the nodes, 1: one step, the threads by channels, 2: by tokens
    bool silu; // the SILU inside the step
    int  block, ahead, write;
};

// the step with the threads by tokens: the inputs of the tokens before a thread's first are saved before anyone writes
void step_tokens(ggml_conv_step s, int ith, int nth, barrier & bar) {
    int64_t t0, t1;
    share(s.n_t, 1, ith, nth, t0, t1);
    static thread_local std::vector<float> prev;
    prev.resize((K - 1)*s.n_ch);
    const int64_t row = s.x_nb/sizeof(float);
    if (t1 > t0) {
        for (int k = 0; k < K - 1; k++) {
            const int64_t at = t0 - (K - 1) + k;
            for (int64_t c = 0; c < s.n_ch; c++) {
                prev[k*s.n_ch + c] = at < 0 ? s.cat[c*(int64_t) (s.cat_nb/sizeof(float)) + at + K - 1] : s.x[at*row + c];
            }
        }
    }
    bar.wait();
    if (t1 > t0) {
        s.x  += t0*row;
        s.y  += t0*(int64_t) (s.y_nb/sizeof(float));
        s.n_t = t1 - t0;
        conv_step_prev = prev.data();
        ggml_conv_step_run(s, 0, 1);
        conv_step_prev = nullptr;
    }
}

#if defined(__linux__)
cpu_set_t g_cpus; // the program's own, read before any thread is tied to a core
#endif

void run(const char * label, int64_t C, int64_t N, int nth, bool in_place, bool by_channels) {
    const int64_t S = K - 1 + N;
    std::vector<float> mem((size_t) (C*(5*N + 3*K + 64) + 8192));
    float * p = (float *) (((uintptr_t) mem.data() + 4095) & ~(uintptr_t) 4095);
    const auto take = [&](int64_t n) {
        float * r = p;
        p += (n + 15)/16*16;
        return r;
    };
    float * orig  = take(C*N);
    float * minus = take(C*N);
    float * src   = take(C*N);
    float * state = take(C*(K - 1));
    float * cat   = take(C*S);
    float * w     = take(C*K);
    float * dst   = in_place ? src : take(C*N);
    uint32_t z = 1;
    auto value = [&]() { z = z*1664525u + 1013904223u; return (float) ((int32_t) z)/2147483648.0f; };
    for (int64_t i = 0; i < C*N; i++) { orig[i] = value(); minus[i] = -orig[i]; }
    for (int64_t i = 0; i < C*(K - 1); i++) { state[i] = value(); }
    for (int64_t i = 0; i < C*K; i++) { w[i] = value(); }

    // the outputs by the written rule
    std::vector<float> right((size_t) (C*N));
    for (int64_t t = 0; t < N; t++) {
        for (int64_t c = 0; c < C; c++) {
            float s = 0.0f;
            for (int k = 0; k < K; k++) {
                const int64_t at = t + k - (K - 1);
                s = fmaf(at < 0 ? state[c*(K - 1) + at + K - 1] : orig[at*C + c], w[c*K + k], s);
            }
            right[t*C + c] = s;
        }
        ggml_vec_silu_f32((int) C, &right[t*C], &right[t*C]);
    }

    const std::vector<variant> forms = {
        { "nodes",              0, false, 1024, 0, 0 },
        { "channels",           1, false, 1024, 0, 0 },
        { "channels silu",      1, true,  1024, 0, 0 },
        { "channels silu a1w",  1, true,  1024, 1, 1 },
        { "channels silu a2w",  1, true,  1024, 2, 1 },
        { "ch 512 silu a1w",    1, true,   512, 1, 1 },
        { "tokens silu",        2, true,  1024, 0, 0 },
        { "tokens silu a1w",    2, true,  1024, 1, 1 },
    };
    constexpr int ROUNDS = 25;
    std::vector<std::vector<double>> tt(forms.size()), ta(forms.size()), tb(forms.size()), tc(forms.size()), td(forms.size());
    std::vector<int64_t> wrong(forms.size());
    std::vector<double> sums((size_t) N*8);

    barrier bar(nth);
    double t0 = 0, t1 = 0, t2 = 0, t3 = 0, t4 = 0;
    auto work = [&](int ith) {
#if defined(__linux__)
        cpu_set_t one;
        int seen = 0;
        for (int c = 0; c < CPU_SETSIZE; c++) {
            if (CPU_ISSET(c, &g_cpus) && seen++ == ith) {
                CPU_ZERO(&one);
                CPU_SET(c, &one);
                pthread_setaffinity_np(pthread_self(), sizeof(one), &one);
                break;
            }
        }
#endif
        int64_t a, b, r0, r1;
        share(N, 1, ith, nth, a, b);
        share(C, 16, ith, nth, r0, r1);
        for (int r = 0; r < ROUNDS; r++) {
            for (size_t v = 0; v < forms.size(); v++) {
                const variant & f = forms[v];
                // the source: a range of the tokens each, or a range of the channels as the products of the layer have it
                for (int64_t t = by_channels ? 0 : a; t < (by_channels ? N : b); t++) {
                    // ordinary stores, as a product writes its result: a copy by string instructions leaves its lines elsewhere
                    const float * o = minus + t*C;
                    float *       x = src + t*C;
                    for (int64_t c = by_channels ? r0 : 0; c < (by_channels ? r1 : C); c++) {
                        x[c] = -o[c];
                    }
                }
                bar.wait();
                if (ith == 0) {
                    conv_step_block = f.block;
                    conv_step_ahead = f.ahead;
                    conv_step_write = f.write;
                }
                bar.wait();
                if (ith == 0) { t0 = now_us(); }
                if (f.step) {
                    ggml_conv_step_ends(state, (K - 1)*sizeof(float), src, C*sizeof(float), C, N, K, cat, S*sizeof(float), ith, nth);
                } else {
                    for (int64_t i = r0; i < r1; i += 16) {
                        const int64_t n = std::min<int64_t>(16, r1 - i);
                        for (int64_t c = i; c < i + n; c++) {
                            memcpy(cat + c*S, state + c*(K - 1), (K - 1)*sizeof(float));
                        }
                        turn(src + i, C, N, n, cat + i*S + K - 1, S);
                    }
                }
                bar.wait();
                if (ith == 0) { t1 = now_us(); }
                if (f.step) {
                    const ggml_conv_step s = { C, N, K, f.silu, cat, S*sizeof(float), src, C*sizeof(float), w, K*sizeof(float), dst, C*sizeof(float) };
                    if (f.step == 1) {
                        ggml_conv_step_run(s, ith, nth);
                    } else {
                        step_tokens(s, ith, nth, bar);
                    }
                } else {
                    node_conv(C, N, cat, w, dst, ith, nth);
                }
                bar.wait();
                if (ith == 0) { t2 = now_us(); }
                if (!f.silu) {
                    for (int64_t t = a; t < b; t++) {
                        ggml_vec_silu_f32((int) C, dst + t*C, dst + t*C);
                    }
                    bar.wait();
                }
                if (ith == 0) { t3 = now_us(); }
                for (int64_t t = a; t < b; t++) {
                    float s = 0.0f;
                    ggml_vec_dot_f32((int) C, &s, 0, dst + t*C, 0, dst + t*C, 0, 1);
                    sums[t*8] = s;
                }
                bar.wait();
                if (ith == 0) {
                    t4 = now_us();
                    if (r > 0) {
                        tt[v].push_back(t4 - t0); ta[v].push_back(t1 - t0); tb[v].push_back(t2 - t1); tc[v].push_back(t3 - t2); td[v].push_back(t4 - t3);
                    } else {
                        for (int64_t i = 0; i < C*N; i++) {
                            wrong[v] += memcmp(&dst[i], &right[i], sizeof(float)) != 0;
                        }
                        // the columns of the next state
                        for (int64_t c = 0; c < C; c++) {
                            for (int64_t k = 0; k < K - 1; k++) {
                                const int64_t at = N - (K - 1) + k; // with fewer tokens than that some columns are the old state's
                                wrong[v] += cat[c*S + N + k] != (at < 0 ? state[c*(K - 1) + at + K - 1] : orig[at*C + c]);
                            }
                        }
                    }
                }
                bar.wait();
            }
        }
    };
    std::vector<std::thread> th;
    for (int i = 1; i < nth; i++) { th.emplace_back(work, i); }
    work(0);
    for (auto & t : th) { t.join(); }
    for (size_t v = 0; v < forms.size(); v++) {
        printf("CSTEP %s thr=%d %lldx%lld %s, source by %s | %-17s total %.1f %.1f | before %.1f conv %.1f silu %.1f read %.1f | other %lld\n", label, nth,
                (long long) C, (long long) N, in_place ? "in place" : "apart", by_channels ? "channels" : "tokens", forms[v].name,
                *std::min_element(tt[v].begin(), tt[v].end()), median(tt[v]), median(ta[v]), median(tb[v]), median(tc[v]), median(td[v]), (long long) wrong[v]);
    }
    fflush(stdout);
}

} // namespace

void bench_parts(const char * label) {
    const int all = std::max(1u, std::thread::hardware_concurrency());
#ifdef BENCH_PARTS_THREADS
    const int nth = std::min(all, BENCH_PARTS_THREADS);
#else
    const int nth = all;
#endif
#if defined(__linux__)
    sched_getaffinity(0, sizeof(g_cpus), &g_cpus);
#endif
#ifdef BENCH_PARTS_SMALL
    // shapes for a check of the outputs only
    for (const int64_t n : { 1, 2, 3, 4, 5, 7, 16, 33 }) {
        run(label, 1000, n, nth, true, true);
        run(label, 37, n, nth, false, true);
    }
    return;
#endif
    for (const bool by_channels : { true, false }) {
        run(label, 9216, 512, nth, true, by_channels);
        run(label, 9216, 128, nth, true, by_channels);
        run(label, 3448, 512, nth, true, by_channels);
    }
    run(label, 9216, 512, nth, false, true);
    run(label, 1152, 512, 1, true, true);
    run(label, 9216, 512, 1, true, true);
}
