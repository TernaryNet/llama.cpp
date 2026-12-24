// Rows with an exponential in them: SILU, SWIGLU (SILU of one row times a second row) and the exponentials of a soft-max
// with their sum.
//
//   lib:      the row function of the CPU backend this file is compiled into
//   neon 1:   the NEON function of the backend for one vector after the other, also in builds that have SVE
//   neon 2:   two vectors side by side, neon 4: four. One test for the group whether a value needs the slow path; the
//             signs of a negated argument are in the constants
//
// All forms compute the same bits; "other" counts the values that differ from the library's, over the timed rows and over
// a row with every kind of argument (large ones, infinities, NaN, zeros, subnormals). One row again and again (it stays in
// the first cache), and 512 rows one after the other by all threads. Best time over the rounds, in nanoseconds for four
// values. A build with -DBENCH_PARTS=exp compiles this file into the CPU backend.

#include "vec.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

void bench_parts(const char * label);

namespace {

double now_ns() {
    return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

typedef std::function<double(int n, float * y, const float * x, const float * g)> row_fn;

double lib_silu(int n, float * y, const float * x, const float *) {
    ggml_vec_silu_f32(n, y, x);
    return 0.0;
}

double lib_swiglu(int n, float * y, const float * x, const float * g) {
    ggml_vec_swiglu_f32(n, y, x, g);
    return 0.0;
}

// a build that only compares the values (-DBENCH_DEFS=BENCH_PARTS_SMALL=1), for an emulator
#if defined(BENCH_PARTS_SMALL)
constexpr int ROUNDS = 1;
#else
constexpr int ROUNDS = 15;
#endif

constexpr float MAX_ARG = 7.5f; // the largest value of a soft-max row: what the rows are lowered by

double lib_soft_max(int n, float * y, const float * x, const float *) {
    return ggml_vec_soft_max_f32(n, y, x, MAX_ARG);
}

#if defined(__ARM_NEON) && defined(__aarch64__)
#define HAVE_FORMS 1

#define ALWAYS inline __attribute__((always_inline))

// the backend's NEON function, one vector
ALWAYS float32x4_t exp_one(float32x4_t x) {
    const float32x4_t r = vdupq_n_f32(0x1.8p23f);
    const float32x4_t z = vfmaq_f32(r, x, vdupq_n_f32(0x1.715476p+0f));
    const float32x4_t n = vsubq_f32(z, r);
    const float32x4_t b = vfmsq_f32(vfmsq_f32(x, n, vdupq_n_f32(0x1.62e4p-1f)), n, vdupq_n_f32(0x1.7f7d1cp-20f));
    const uint32x4_t  e = vshlq_n_u32(vreinterpretq_u32_f32(z), 23);
    const float32x4_t k = vreinterpretq_f32_u32(vaddq_u32(e, vreinterpretq_u32_f32(vdupq_n_f32(1))));
    const uint32x4_t  c = vcagtq_f32(n, vdupq_n_f32(126));
    const float32x4_t u = vmulq_f32(b, b);
    const float32x4_t j = vfmaq_f32(
        vmulq_f32(vdupq_n_f32(0x1.ffffecp-1f), b),
        vfmaq_f32(vfmaq_f32(vdupq_n_f32(0x1.fffdb6p-2f), vdupq_n_f32(0x1.555e66p-3f), b),
                  vfmaq_f32(vdupq_n_f32(0x1.573e2ep-5f), vdupq_n_f32(0x1.0e4020p-7f), b), u), u);
    if (!vpaddd_u64(vreinterpretq_u64_u32(c))) {
        return vfmaq_f32(k, j, k);
    }
    const uint32x4_t  d  = vandq_u32(vclezq_f32(n), vdupq_n_u32(0x82000000));
    const float32x4_t s1 = vreinterpretq_f32_u32(vaddq_u32(d, vdupq_n_u32(0x7f000000)));
    const float32x4_t s2 = vreinterpretq_f32_u32(vsubq_u32(e, d));
    return vbslq_f32(vcagtq_f32(n, vdupq_n_f32(192)), vmulq_f32(s1, s1),
                     vbslq_f32(c, vmulq_f32(vfmaq_f32(s2, s2, j), s1), vfmaq_f32(k, k, j)));
}

__attribute__((noinline)) float32x4_t exp_slow(float32x4_t x) {
    return exp_one(x);
}

ALWAYS float32x4_t silu_of(float32x4_t x, float32x4_t e) {
    return vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.0f), e));
}

// a statement for each vector i of a group of N
#define EACH(...)                                                    \
    do {                                                             \
        { constexpr int i = 0; __VA_ARGS__; }                        \
        if constexpr (N > 1) { constexpr int i = 1; __VA_ARGS__; }   \
        if constexpr (N > 2) { { constexpr int i = 2; __VA_ARGS__; } \
                               { constexpr int i = 3; __VA_ARGS__; } } \
    } while (0)

// y = exp(x) for a group of vectors, or exp(-x) (NEG): with the argument's sign turned, z takes the product off, the rest b
// keeps the sign of x (it is minus the one of the function above) and the odd terms are taken off or have a negative factor
template <int N, bool NEG>
ALWAYS void exp_group(const float32x4_t (&x)[N], float32x4_t (&y)[N]) {
    const float32x4_t r    = vdupq_n_f32(0x1.8p23f);
    const float32x4_t c    = vdupq_n_f32(0x1.715476p+0f);
    const float32x4_t hi   = vdupq_n_f32(0x1.62e4p-1f);
    const float32x4_t lo   = vdupq_n_f32(0x1.7f7d1cp-20f);
    const float32x4_t c1   = vdupq_n_f32(NEG ? -0x1.ffffecp-1f : 0x1.ffffecp-1f);
    const float32x4_t c2   = vdupq_n_f32(0x1.fffdb6p-2f);
    const float32x4_t c3   = vdupq_n_f32(0x1.555e66p-3f);
    const float32x4_t c4   = vdupq_n_f32(0x1.573e2ep-5f);
    const float32x4_t c5   = vdupq_n_f32(0x1.0e4020p-7f);
    const uint32x4_t  one  = vreinterpretq_u32_f32(vdupq_n_f32(1.0f));
    const float32x4_t most = vdupq_n_f32(126.0f);

    float32x4_t z[N], n[N], b[N], k[N], u[N], p[N], q[N], j[N];
    uint32x4_t  w[N];
    EACH(z[i] = NEG ? vfmsq_f32(r, x[i], c) : vfmaq_f32(r, x[i], c));
    EACH(n[i] = vsubq_f32(z[i], r));
    EACH(b[i] = NEG ? vfmaq_f32(x[i], n[i], hi) : vfmsq_f32(x[i], n[i], hi));
    EACH(b[i] = NEG ? vfmaq_f32(b[i], n[i], lo) : vfmsq_f32(b[i], n[i], lo));
    EACH(k[i] = vreinterpretq_f32_u32(vaddq_u32(vshlq_n_u32(vreinterpretq_u32_f32(z[i]), 23), one)));
    EACH(w[i] = vcagtq_f32(n[i], most));
    EACH(u[i] = vmulq_f32(b[i], b[i]));
    EACH(p[i] = NEG ? vfmsq_f32(c2, b[i], c3) : vfmaq_f32(c2, b[i], c3));
    EACH(q[i] = NEG ? vfmsq_f32(c4, b[i], c5) : vfmaq_f32(c4, b[i], c5));
    EACH(j[i] = vmulq_f32(b[i], c1));
    EACH(p[i] = vfmaq_f32(p[i], q[i], u[i]));
    EACH(j[i] = vfmaq_f32(j[i], p[i], u[i]));
    EACH(y[i] = vfmaq_f32(k[i], j[i], k[i]));

    uint32x4_t any = w[0];
    if constexpr (N > 1) {
        any = vorrq_u32(any, w[1]);
    }
    if constexpr (N > 2) {
        any = vorrq_u32(any, vorrq_u32(w[2], w[3]));
    }
    if (__builtin_expect(vpaddd_u64(vreinterpretq_u64_u32(any)) != 0, 0)) {
        const float32x4_t zero = vdupq_n_f32(0.0f);
        EACH(y[i] = exp_slow(NEG ? vsubq_f32(zero, x[i]) : x[i]));
    }
}

double silu_1(int n, float * y, const float * x, const float *) {
    int l = 0;
    for (; l + 3 < n; l += 4) {
        const float32x4_t a = vld1q_f32(x + l);
        vst1q_f32(y + l, silu_of(a, exp_one(vsubq_f32(vdupq_n_f32(0.0f), a))));
    }
    if (l < n) {
        ggml_vec_silu_f32(n - l, y + l, x + l);
    }
    return 0.0;
}

template <int N>
double silu_n(int n, float * y, const float * x, const float *) {
    int l = 0;
    for (; l + 4*N <= n; l += 4*N) {
        float32x4_t a[N], e[N];
        EACH(a[i] = vld1q_f32(x + l + 4*i));
        exp_group<N, true>(a, e);
        EACH(vst1q_f32(y + l + 4*i, silu_of(a[i], e[i])));
    }
    if (l < n) {
        silu_1(n - l, y + l, x + l, nullptr);
    }
    return 0.0;
}

double swiglu_1(int n, float * y, const float * x, const float * g) {
    int l = 0;
    for (; l + 3 < n; l += 4) {
        const float32x4_t a = vld1q_f32(x + l);
        vst1q_f32(y + l, vmulq_f32(silu_of(a, exp_one(vsubq_f32(vdupq_n_f32(0.0f), a))), vld1q_f32(g + l)));
    }
    if (l < n) {
        ggml_vec_swiglu_f32(n - l, y + l, x + l, g + l);
    }
    return 0.0;
}

template <int N>
double swiglu_n(int n, float * y, const float * x, const float * g) {
    int l = 0;
    for (; l + 4*N <= n; l += 4*N) {
        float32x4_t a[N], e[N];
        EACH(a[i] = vld1q_f32(x + l + 4*i));
        exp_group<N, true>(a, e);
        EACH(vst1q_f32(y + l + 4*i, vmulq_f32(silu_of(a[i], e[i]), vld1q_f32(g + l + 4*i))));
    }
    if (l < n) {
        swiglu_1(n - l, y + l, x + l, g + l);
    }
    return 0.0;
}

// from a sum on: a row's sum is one chain of additions
double soft_max_from(double sum, int n, float * y, const float * x) {
    const float32x4_t top = vdupq_n_f32(MAX_ARG);
    int l = 0;
    for (; l + 3 < n; l += 4) {
        const float32x4_t e = exp_one(vsubq_f32(vld1q_f32(x + l), top));
        vst1q_f32(y + l, e);
        sum += (double) vaddvq_f32(e);
    }
    return l < n ? sum + ggml_vec_soft_max_f32(n - l, y + l, x + l, MAX_ARG) : sum;
}

double soft_max_1(int n, float * y, const float * x, const float *) {
    return soft_max_from(0.0, n, y, x);
}

// the sum adds a vector's sum after the other in double precision, as the function above does; a vector's four values in the
// same pairs
template <int N>
double soft_max_n(int n, float * y, const float * x, const float *) {
    const float32x4_t top = vdupq_n_f32(MAX_ARG);
    double sum = 0.0;
    int l = 0;
    for (; l + 4*N <= n; l += 4*N) {
        float32x4_t a[N], e[N];
        EACH(a[i] = vsubq_f32(vld1q_f32(x + l + 4*i), top));
        exp_group<N, false>(a, e);
        EACH(vst1q_f32(y + l + 4*i, e[i]));
        if constexpr (N == 4) {
            const float32x4_t s = vpaddq_f32(vpaddq_f32(e[0], e[1]), vpaddq_f32(e[2], e[3]));
            const float64x2_t s0 = vcvt_f64_f32(vget_low_f32(s));
            const float64x2_t s1 = vcvt_high_f64_f32(s);
            sum += vgetq_lane_f64(s0, 0);
            sum += vgetq_lane_f64(s0, 1);
            sum += vgetq_lane_f64(s1, 0);
            sum += vgetq_lane_f64(s1, 1);
        } else {
            EACH(sum += (double) vaddvq_f32(e[i]));
        }
    }
    return l < n ? soft_max_from(sum, n - l, y + l, x + l) : sum;
}
#endif

struct form {
    const char * op;
    const char * name;
    row_fn       run;
    bool         causal = false; // row r of the timed ones sees (r mod n) + 1 values, the others are -INFINITY
};

int64_t count_other(const float * a, const float * b, int64_t n) {
    int64_t other = 0;
    for (int64_t i = 0; i < n; i++) {
        uint32_t u;
        uint32_t v;
        memcpy(&u, a + i, 4);
        memcpy(&v, b + i, 4);
        // two NaNs count as the same value
        other += u != v && !(std::isnan(a[i]) && std::isnan(b[i]));
    }
    return other;
}

std::vector<float> all_kinds() {
    const float inf = std::numeric_limits<float>::infinity();
    std::vector<float> v = { 0.0f, -0.0f, inf, -inf, std::numeric_limits<float>::quiet_NaN(), 1e-40f, -1e-40f, 1e-30f, 3e38f, -3e38f,
                             86.9f, 87.0f, 87.3f, 87.34f, 88.0f, 88.3f, 88.4f, 88.72f, 88.73f, 89.0f, 103.0f, 103.9f, 104.0f, 133.0f, 134.0f };
    for (size_t i = 0, n = v.size(); i < n; i++) {
        v.push_back(-v[i]);
    }
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> wide(-150.0f, 150.0f);
    std::uniform_real_distribution<float> near(-20.0f, 20.0f);
    while (v.size() < 40000) {
        // groups of ordinary values with a large one here and there
        v.push_back(rng() % 8 == 0 ? wide(rng) : near(rng));
    }
    return v;
}

} // namespace

void bench_parts(const char * label) {
    std::vector<form> forms = {
        { "silu",     "lib",    lib_silu },
#if defined(HAVE_FORMS)
        { "silu",     "neon 1", silu_1 },
        { "silu",     "neon 2", silu_n<2> },
        { "silu",     "neon 4", silu_n<4> },
#endif
        { "swiglu",   "lib",    lib_swiglu },
#if defined(HAVE_FORMS)
        { "swiglu",   "neon 1", swiglu_1 },
        { "swiglu",   "neon 2", swiglu_n<2> },
        { "swiglu",   "neon 4", swiglu_n<4> },
#endif
        { "soft_max", "lib",    lib_soft_max },
#if defined(HAVE_FORMS)
        { "soft_max", "neon 1", soft_max_1 },
        { "soft_max", "neon 2", soft_max_n<2> },
        { "soft_max", "neon 4", soft_max_n<4> },
#endif
        { "causal",   "lib",    lib_soft_max, true },
#if defined(HAVE_FORMS)
        { "causal",   "neon 1", soft_max_1, true },
#endif
    };

    const int n_rows    = 512;
    const int n_threads = std::max(1, std::min(8, (int) std::thread::hardware_concurrency()));
    const std::vector<float> kinds = all_kinds();

    for (const int n : { 64, 512, 3072 }) {
        std::mt19937 rng(7);
        std::normal_distribution<float> nd(0.0f, 2.0f);
        std::vector<float> x((size_t) n*n_rows);
        std::vector<float> g((size_t) n*n_rows);
        for (size_t i = 0; i < x.size(); i++) {
            x[i] = std::min(nd(rng), MAX_ARG);
            g[i] = nd(rng);
        }
        // the same as an attention with a causal mask has them
        std::vector<float> xc = x;
        for (int r = 0; r < n_rows; r++) {
            for (int i = r % n + 1; i < n; i++) {
                xc[(size_t) r*n + i] = -std::numeric_limits<float>::infinity();
            }
        }
        std::vector<float> want(x.size());
        std::vector<float> got(x.size());
        double want_sum = 0.0;
        double lib_one  = 0.0;
        double lib_all  = 0.0;
        for (const form & f : forms) {
            const bool is_lib = std::string(f.name) == "lib";
            const std::vector<float> & xs = f.causal ? xc : x;
            // the values and the sums
            int64_t other = 0;
            double  sums  = 0.0;
            std::vector<float> & out = is_lib ? want : got;
            for (int r = 0; r < n_rows; r++) {
                sums += f.run(n, out.data() + (size_t) r*n, xs.data() + (size_t) r*n, g.data() + (size_t) r*n);
            }
            if (is_lib) {
                want_sum = sums;
            } else {
                other += count_other(want.data(), got.data(), (int64_t) got.size());
                other += memcmp(&sums, &want_sum, sizeof(sums)) != 0;
            }
            // every kind of argument, in rows of this length and one of another
            for (const int m : { n, std::string(f.op) == "soft_max" || f.causal ? 60 : 61 }) {
                for (size_t at = 0; at + m <= kinds.size(); at += m) {
                    std::vector<float> a(m);
                    std::vector<float> b(m);
                    const form * lib = nullptr;
                    for (const form & h : forms) {
                        if (std::string(h.op) == f.op && std::string(h.name) == "lib") {
                            lib = &h;
                        }
                    }
                    const double sa = lib->run(m, a.data(), kinds.data() + at, g.data());
                    const double sb = f.run(m, b.data(), kinds.data() + at, g.data());
                    other += count_other(a.data(), b.data(), m);
                    other += memcmp(&sa, &sb, sizeof(sa)) != 0 && !(std::isnan(sa) && std::isnan(sb));
                }
            }

            // one row in the first cache
            double one = 1e30;
            const int reps = std::max(1, 60000/n);
            const int mid  = std::min(n, n_rows)/2 + 1; // half of a causal row is seen
            for (int round = 0; round < 4*ROUNDS; round++) {
                const double t0 = now_ns();
                for (int i = 0; i < reps; i++) {
                    f.run(n, out.data(), xs.data() + (size_t) mid*n, g.data());
                }
                one = std::min(one, (now_ns() - t0)/reps/(n/4.0));
            }
            // all rows by all threads
            double all = 1e30;
            for (int round = 0; round < ROUNDS; round++) {
                std::vector<std::thread> pool;
                std::vector<double>      took(n_threads, 0.0);
                for (int t = 0; t < n_threads; t++) {
                    pool.emplace_back([&, t]() {
                        const int r0 = n_rows*t/n_threads;
                        const int r1 = n_rows*(t + 1)/n_threads;
                        for (int pass = 0; pass < 4; pass++) {
                            const double t0 = now_ns();
                            for (int r = r0; r < r1; r++) {
                                f.run(n, out.data() + (size_t) r*n, xs.data() + (size_t) r*n, g.data() + (size_t) r*n);
                            }
                            const double t1 = now_ns() - t0;
                            took[t] = pass == 0 ? t1 : std::min(took[t], t1);
                        }
                    });
                }
                for (std::thread & t : pool) {
                    t.join();
                }
                all = std::min(all, *std::max_element(took.begin(), took.end())/((double) n_rows/n_threads)/(n/4.0));
            }
            if (is_lib) {
                lib_one = one;
                lib_all = all;
            }
            printf("EXP %s %-8s %-6s n=%-4d | one row %.2f ns for 4, lib/this %.2f | %d rows, %d threads %.2f, %.2f | other %lld\n", label, f.op,
                   f.name, n, one, lib_one/one, n_rows, n_threads, all, lib_all/all, (long long) other);
            fflush(stdout);
        }
    }
}
