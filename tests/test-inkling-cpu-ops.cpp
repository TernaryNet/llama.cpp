// The CPU paths of Inkling's own ops against references that write out the order of their float operations, bit for bit
// (memcmp), at thread counts from 1 to 16. (test-inkling-fuse compares the ops with the chains of nodes that they replace.)
//
// SSM_CONV and SHORT_CONV take a sum over the taps in tap order, one multiply-add a tap: sum = x*c + sum, starting from
// 0. A build that has an instruction for a fused multiply-add (AVX-512, AVX or SSE3 with FMA, Arm with FMA, ...) fuses
// every one of them (one rounding); a build that has none rounds the product and then adds. Which of the two the library
// does is read from one element at the start (and compared with what the library says about its build); from then on every
// output must have exactly the bits of that rule. A generated token and a prompt run through different loops of SSM_CONV
// (a token at a time, or rows in blocks along their tokens): token counts on both sides of the switch and of the block
// and vector sizes, 1 to 8 taps, row counts that leave threads without rows or split blocks, several sequences.
//
// MUL_MAT with GGML_HINT_SRC0_SHORT_ROWS of a matrix with rows of up to 32 values (the table of REL_BIAS_MASK is such a product, of
// rows of 16) adds up the products of a row in their order, starting from 0, one multiply-add each by the same rule: row and column
// counts on both sides of a vector, a tile, a thread's share and a block of rows, rows with room between them, columns that are not
// contiguous. A product without the hint keeps the kernel it has.
//
// REL_BIAS_MASK copies runs of a table: bins in the order of the positions, the same with cells of other sequences in
// between, random ones and stairs; both types of mask and result, sinks, strided inputs, several streams. CLIP_ROWS and
// RMS_NORM_CAT add the squares of a row in the order of the row in double precision; in one case another order gives
// another float.
//
// SITU and GATED_UPDATE use the build's tanh and sigmoid (vector forms where there are some), so their last bits are the
// build's. Both functions are read out of the library: GATED_UPDATE of c = 0 and m = 1 is the tanh of g, and SITU with a
// tiny beta the sigmoid of the gate. They must be within a few ulp of the exact functions, and keep a NaN and the bits of
// its neighbours. With the library's values the outputs of both ops must then have exactly the bits of their products and
// sums, each rounded on its own, wherever an element is in its row.
//
// DEPTH_MIX is compared with double precision; its bits must not depend on the thread count or on the other tokens.
//
// `--hashes` prints a line per case with a hash of all its outputs: two builds of the CPU backend can be compared with it.
// `--dump <file>` writes every output of every case, `--all` prints every failed check, not the first 40.

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <vector>

static int n_fail = 0;
static int n_pass = 0;

// failed checks per op (the first word of a check)
static std::map<std::string, int> n_fail_op;

// --all: every failed check is printed
static bool print_all = false;

// --dump: every output of every graph that is run
static FILE * dump_file = nullptr;

// --hashes: a line per case with a hash (FNV-1a) of the outputs of all its graphs
static bool        print_hashes = false;
static uint64_t    case_hash    = 0;
static std::string case_label;

static const int THREADS[] = { 1, 2, 3, 5, 8, 16 };

static void check(bool ok, const std::string & what) {
    if (ok) {
        n_pass++;
    } else {
        n_fail++;
        n_fail_op[what.substr(0, what.find(' '))]++;
        if (print_all || n_fail <= 40) {
            printf("FAIL: %s\n", what.c_str());
        }
    }
}

static void case_end() {
    if (print_hashes && !case_label.empty()) {
        printf("%016llx %s\n", (unsigned long long) case_hash, case_label.c_str());
    }
    case_label.clear();
}

// the graphs that are run from here on belong to this case
static void case_begin(const std::string & label) {
    case_end();
    case_label = label;
    case_hash  = 14695981039346656037ull;
}

static std::string format(const char * fmt, ...) {
    char buf[512];
    va_list args;
    va_start(args, fmt);
    vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    return buf;
}

static bool same_bits(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && memcmp(a.data(), b.data(), a.size()*sizeof(float)) == 0;
}

// a product that is rounded to float before anything is added to it
static float mul_rounded(float a, float b) {
    volatile float p = a*b;
    return p;
}

// the multiply-add of the convolutions' sums in this build of the library: fused, or the product rounded first
static bool madd_fused = false;

static float madd(float a, float b, float sum) {
    return madd_fused ? fmaf(a, b, sum) : sum + mul_rounded(a, b);
}

struct graph {
    ggml_context * ctx;

    explicit graph(size_t n_bytes) {
        ggml_init_params ip = { 64u*1024*1024 + 4*n_bytes, nullptr, false };
        ctx = ggml_init(ip);
    }
    ~graph() {
        ggml_free(ctx);
    }

    ggml_tensor * tensor(const std::vector<float> & v, int64_t n0, int64_t n1 = 1, int64_t n2 = 1, int64_t n3 = 1) {
        ggml_tensor * t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n0, n1, n2, n3);
        GGML_ASSERT((int64_t) v.size() == n0*n1*n2*n3);
        memcpy(t->data, v.data(), v.size()*sizeof(float));
        return t;
    }

    std::vector<float> run(ggml_tensor * out, int n_threads) {
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        if (!out->view_src) {
            // an element that is not written is seen
            memset(out->data, 0xff, ggml_nbytes(out));
        }
        // the work memory holds NaN at the start: an op that reads what it has not written there is seen
        ggml_cplan plan = ggml_graph_plan(gf, n_threads, nullptr);
        std::vector<uint8_t> work(plan.work_size, 0xff);
        plan.work_data = work.data();
        // (one thread is planned for a graph whose ops ask for one task each; in the graph of a model all threads come to them)
        plan.n_threads = n_threads;
        ggml_graph_compute(gf, &plan);
        // (as floats, whatever the type; the last one filled up with zeros)
        std::vector<float> res((ggml_nbytes(out) + sizeof(float) - 1)/sizeof(float), 0.0f);
        memcpy(res.data(), out->data, ggml_nbytes(out));
        if (dump_file) {
            fwrite(res.data(), sizeof(float), res.size(), dump_file);
        }
        if (print_hashes) {
            const unsigned char * p = (const unsigned char *) out->data;
            for (size_t i = 0; i < ggml_nbytes(out); i++) {
                case_hash = (case_hash ^ p[i]) * 1099511628211ull;
            }
        }
        return res;
    }
};

static std::mt19937 rng(1234);

// A bell-shaped random value of unit variance (the sum of four uniform ones), made with operations that give the
// same float on every build: no library function, no multiply next to an add. The cases then have the same inputs
// everywhere, and the hashes of the ops whose results do not depend on the build can be compared across builds.
static float rand_bell() {
    int32_t s = 0;
    for (int i = 0; i < 4; i++) {
        s += (int32_t) (rng() >> 10);
    }
    // sqrt(3) / 2^22
    return (float) (s - (1 << 23)) * 4.1295309e-07f;
}

static std::vector<float> randn(int64_t n, float mean = 0.0f, float sd = 1.0f) {
    std::vector<float> v(n);
    for (auto & x : v) {
        x = mean + mul_rounded(sd, rand_bell());
    }
    return v;
}

// a tensor of ne[0..2] whose first two dimensions are swapped in memory (their strides are not those of a contiguous tensor)
static ggml_tensor * swapped(ggml_context * ctx, ggml_type type, int64_t n0, int64_t n1, int64_t n2, const std::function<float(int64_t, int64_t, int64_t)> & value) {
    ggml_tensor * t = ggml_new_tensor_3d(ctx, type, n1, n0, n2);
    for (int64_t i2 = 0; i2 < n2; i2++) {
        for (int64_t i1 = 0; i1 < n1; i1++) {
            for (int64_t i0 = 0; i0 < n0; i0++) {
                char * p = (char *) t->data + i1*t->nb[0] + i0*t->nb[1] + i2*t->nb[2];
                const float x = value(i0, i1, i2);
                if (type == GGML_TYPE_F16) {
                    *(ggml_fp16_t *) p = ggml_fp32_to_fp16(x);
                } else if (type == GGML_TYPE_I32) {
                    *(int32_t *) p = (int32_t) x;
                } else {
                    *(float *) p = x;
                }
            }
        }
    }
    return ggml_permute(ctx, t, 1, 0, 2, 3);
}

static void probe_madd() {
    case_begin("ssm_conv multiply-add probe");
    graph g(1024);
    // -1*1 + r*r, two taps
    const float r = 1.0f + 0x1p-12f;
    ggml_tensor * out = ggml_ssm_conv(g.ctx, g.tensor({ -1.0f, r }, 2, 1), g.tensor({ 1.0f, r }, 2, 1));
    const float got = g.run(out, 1)[0];
    const bool  fused   = got == 0x1p-11f + 0x1p-24f;
    const bool  rounded = got == 0x1p-11f;
    check(fused || rounded, format("ssm_conv multiply-add probe: %a is neither the fused nor the rounded sum", (double) got));
    madd_fused = fused;

    // what the library says about its build, where that settles it
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    const bool expect_fused = ggml_cpu_has_fma() || ggml_cpu_has_avx512();
    check(fused == expect_fused, format("ssm_conv multiply-add probe: fused=%d, but the library has fma=%d avx512=%d",
                                        fused, ggml_cpu_has_fma(), ggml_cpu_has_avx512()));
#elif defined(__aarch64__) || defined(_M_ARM64) || defined(__arm__) || defined(_M_ARM)
    const bool expect_fused = ggml_cpu_has_arm_fma();
    check(fused == expect_fused, format("ssm_conv multiply-add probe: fused=%d, but the library has arm_fma=%d",
                                        fused, ggml_cpu_has_arm_fma()));
#endif
    if (!print_hashes) {
        printf("multiply-add of the sums: %s\n", fused ? "fused" : "product rounded, then added");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// SSM_CONV

// sx [d_conv - 1 + n_t, d_inner, n_s], c [d_conv, d_inner] -> [d_inner, n_t, n_s]
static void test_ssm_conv(int64_t d_conv, int64_t d_inner, int64_t n_t, int64_t n_s) {
    const std::string name = format("ssm_conv d_conv=%lld d_inner=%lld n_t=%lld n_s=%lld",
                                    (long long) d_conv, (long long) d_inner, (long long) n_t, (long long) n_s);
    case_begin(name);

    const int64_t ncs = d_conv - 1 + n_t;
    std::vector<float> sx = randn(ncs*d_inner*n_s);
    std::vector<float> c  = randn(d_conv*d_inner, 0.0f, 0.5f);
    // products that are exactly zero, of either sign
    for (size_t i = 0; i < sx.size(); i += 7) {
        sx[i] = (i % 2) ? 0.0f : -0.0f;
    }

    std::vector<float> ref(d_inner*n_t*n_s);
    for (int64_t q = 0; q < n_s; q++) {
        for (int64_t t = 0; t < n_t; t++) {
            for (int64_t r = 0; r < d_inner; r++) {
                float sum = 0.0f;
                for (int64_t k = 0; k < d_conv; k++) {
                    sum = madd(sx[t + k + ncs*(r + d_inner*q)], c[k + d_conv*r], sum);
                }
                ref[r + d_inner*(t + n_t*q)] = sum;
            }
        }
    }

    for (int nth : THREADS) {
        graph g(8*(sx.size() + c.size() + ref.size()));
        ggml_tensor * out = ggml_ssm_conv(g.ctx, g.tensor(sx, ncs, d_inner, n_s), g.tensor(c, d_conv, d_inner));
        check(same_bits(g.run(out, nth), ref), name + format(" threads=%d", nth));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// MUL_MAT with short rows

// w [n0, m] by x [n0, n, n2, n3] -> [m, n, n2, n3]; gap: other values between the rows of both; turned: the last two dimensions of x are
// swapped in memory; exact: the product is of the kind that is computed in order (else it is only compared within a tolerance);
// w2, w3: w is a stack of so many matrices, 1 or n2 and 1 or n3
static void test_mul_mat_short(int64_t n0, int64_t m, int64_t n, int64_t n2, int64_t n3, int64_t gap, bool turned, bool exact = true,
                               int64_t w2 = 1, int64_t w3 = 1) {
    const std::string name = format("mul_mat_short w=[%lld, %lld, %lld, %lld] x=[%lld, %lld, %lld, %lld] gap=%lld turned=%d", (long long) n0, (long long) m,
                                    (long long) w2, (long long) w3, (long long) n0, (long long) n, (long long) n2, (long long) n3, (long long) gap, turned);
    case_begin(name);

    const int64_t s0 = n0 + gap;
    std::vector<float> w = randn(s0*m*w2*w3);
    const std::vector<float> x = randn(s0*n*n2*n3);
    // a row of zeros: its sums are +0 whatever the sign of the products
    for (int64_t i = 0; i < n0; i++) {
        w[i + s0*(m/2)] = 0.0f;
    }

    // x is [n2, n3] or [n3, n2] in memory
    const auto column = [&](int64_t j, int64_t j2, int64_t j3) { return x.data() + s0*(j + n*(turned ? j3 + n3*j2 : j2 + n2*j3)); };

    std::vector<float> ref(m*n*n2*n3);
    std::vector<float> tol(exact ? 0 : ref.size());
    for (int64_t j3 = 0; j3 < n3; j3++) {
        for (int64_t j2 = 0; j2 < n2; j2++) {
            for (int64_t j = 0; j < n; j++) {
                const float * y = column(j, j2, j3);
                for (int64_t r = 0; r < m; r++) {
                    const int64_t k = r + m*(j + n*(j2 + n2*j3));
                    float sum = 0.0f;
                    float big = 0.0f;
                    const float * v = w.data() + s0*(r + m*(j2 % w2 + w2*(j3 % w3)));
                    for (int64_t i = 0; i < n0; i++) {
                        sum  = madd(v[i], y[i], sum);
                        big += fabsf(v[i]*y[i]);
                    }
                    ref[k] = sum;
                    if (!exact) {
                        tol[k] = 4e-6f*big;
                    }
                }
            }
        }
    }

    for (int nth : THREADS) {
        graph g(8*(w.size() + x.size() + ref.size()));
        ggml_tensor * wt = g.tensor(w, s0, m, w2, w3);
        ggml_tensor * xt = turned ? g.tensor(x, s0, n, n3, n2) : g.tensor(x, s0, n, n2, n3);
        if (turned) {
            xt = ggml_permute(g.ctx, xt, 0, 1, 3, 2);
        }
        if (gap) {
            wt = ggml_view_4d(g.ctx, wt, n0, m, w2, w3, wt->nb[1], wt->nb[2], wt->nb[3], 0);
            xt = ggml_view_4d(g.ctx, xt, n0, n, n2, n3, xt->nb[1], xt->nb[2], xt->nb[3], 0);
        }
        ggml_tensor * out = ggml_mul_mat(g.ctx, wt, xt);
        ggml_mul_mat_set_hint(out, GGML_HINT_SRC0_SHORT_ROWS);
        const std::vector<float> res = g.run(out, nth);
        bool ok = res.size() == ref.size();
        if (exact) {
            ok = same_bits(res, ref);
        } else {
            for (size_t k = 0; ok && k < ref.size(); k++) {
                ok = fabsf(res[k] - ref[k]) <= tol[k];
            }
        }
        check(ok, name + format(" threads=%d", nth));
    }
}

// only the hint leads to the path of the short rows: in the plan of a product without it there is no room for the turned rows. The two
// results are the same to the rounding
static void test_mul_mat_no_hint() {
    case_begin("mul_mat_short without the hint");

    const int64_t n0 = 16, m = 1025, n = 24;
    const std::vector<float> w = randn(n0*m);
    const std::vector<float> x = randn(n0*n);

    size_t work[2];
    std::vector<float> res[2];
    for (int i = 0; i < 2; i++) {
        graph g(8*(w.size() + x.size() + m*n));
        ggml_tensor * out = ggml_mul_mat(g.ctx, g.tensor(w, n0, m), g.tensor(x, n0, n));
        if (i) {
            ggml_mul_mat_set_hint(out, GGML_HINT_SRC0_SHORT_ROWS);
        }
        ggml_cgraph * gf = ggml_new_graph(g.ctx);
        ggml_build_forward_expand(gf, out);
        work[i] = ggml_graph_plan(gf, 1, nullptr).work_size;
        res[i]  = g.run(out, 1);
    }
    check(work[0] < (size_t) (n0*m)*sizeof(float) && work[1] >= (size_t) (n0*m)*sizeof(float),
          format("mul_mat_short without the hint: work memory of %zu bytes, with it %zu", work[0], work[1]));
    bool close = true;
    for (size_t k = 0; k < res[0].size(); k++) {
        close = close && fabsf(res[0][k] - res[1][k]) <= 1e-4f;
    }
    check(close, "mul_mat_short without the hint: other values");
}

// CONV_2D (KD = 0) and CONV_3D call MUL_MAT from inside, with their values in the work memory: a kernel of up to 32 values must not take
// the path of the short rows, which needs that memory. Input [W, H, D, C, N], kernel [KW, KH, KD, C, OC], stride s, padding p
static void test_conv(int64_t W, int64_t H, int64_t D, int64_t C, int64_t N, int64_t KW, int64_t KH, int64_t KD, int64_t OC, int s, int p) {
    const std::string name = format("%s input=[%lld, %lld, %lld, %lld, %lld] kernel=[%lld, %lld, %lld, %lld] s=%d p=%d", KD ? "conv_3d" : "conv_2d",
                                    (long long) W, (long long) H, (long long) D, (long long) C, (long long) N,
                                    (long long) KW, (long long) KH, (long long) KD, (long long) OC, s, p);
    case_begin(name);

    const int64_t kd = KD ? KD : 1;
    const std::vector<float> w = randn(KW*KH*kd*C*OC);
    const std::vector<float> x = randn(W*H*D*C*N);

    const int64_t OW = (W + 2*p - KW)/s + 1;
    const int64_t OH = (H + 2*p - KH)/s + 1;
    const int64_t OD = KD ? (D + 2*p - KD)/s + 1 : 1;
    std::vector<float> ref(OW*OH*OD*OC*N);
    std::vector<float> tol(ref.size());
    for (int64_t k = 0; k < (int64_t) ref.size(); k++) {
        const int64_t ox = k % OW, oy = k/OW % OH, oz = k/OW/OH % OD, oc = k/OW/OH/OD % OC, n = k/OW/OH/OD/OC;
        double sum = 0.0;
        double big = 0.0;
        for (int64_t i = 0; i < KW*KH*kd*C; i++) {
            const int64_t c = i/KW/KH/kd;
            const int64_t ix = ox*s - p + i % KW, iy = oy*s - p + i/KW % KH, iz = KD ? oz*s - p + i/KW/KH % kd : 0;
            if (ix >= 0 && ix < W && iy >= 0 && iy < H && iz >= 0 && iz < D) {
                const double v = (double) w[i + KW*KH*kd*C*oc]*x[ix + W*(iy + H*(iz + D*(c + C*n)))];
                sum += v;
                big += fabs(v);
            }
        }
        ref[k] = (float) sum;
        tol[k] = (float) (4e-6*big);
    }

    for (int nth : THREADS) {
        graph g(8*(w.size() + x.size() + ref.size()));
        ggml_tensor * out;
        if (KD) {
            out = ggml_conv_3d_direct(g.ctx, g.tensor(w, KW, KH, KD, C*OC), g.tensor(x, W, H, D, C*N), s, s, s, p, p, p, 1, 1, 1, (int) C, (int) N, (int) OC);
        } else {
            out = ggml_conv_2d_direct(g.ctx, g.tensor(w, KW, KH, C, OC), g.tensor(x, W, H, C, N), s, s, p, p, 1, 1);
        }
        const std::vector<float> res = g.run(out, nth);
        bool ok = res.size() == ref.size();
        for (size_t k = 0; ok && k < ref.size(); k++) {
            ok = fabsf(res[k] - ref[k]) <= tol[k];
        }
        check(ok, name + format(" threads=%d", nth));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// REL_BIAS_MASK

// bins: 0 a cache in the order of the positions (the bins fall by one from cell to cell), 1 the same with cells of several sequences
// in between and a few cells moved, 2 random ones, 3 a bin alone and the next lower one twenty times
static void test_rel_bias_mask(int64_t n_kv, int64_t n_bins, int64_t H, int64_t T, int64_t n_stream, ggml_type tm, ggml_type td, int bins, bool sinks, bool strided) {
    const std::string name = format("rel_bias_mask n_kv=%lld n_bins=%lld H=%lld T=%lld n_stream=%lld mask=%s dst=%s bins=%d sinks=%d strided=%d", (long long) n_kv,
                                    (long long) n_bins, (long long) H, (long long) T, (long long) n_stream, ggml_type_name(tm), ggml_type_name(td), bins, sinks, strided);
    case_begin(name);

    const std::vector<float> table = randn(n_bins*H*T);
    const std::vector<float> sink  = randn(H*T, 0.0f, 3.0f);

    std::vector<int32_t> idx (n_kv*T);
    std::vector<float>   mask(n_kv*T);
    for (int64_t t = 0; t < T; t++) {
        for (int64_t k = 0; k < n_kv; k++) {
            const int64_t d = n_kv - T + t - k;
            int64_t b = d >= 0 && d < n_bins ? d : n_bins;
            if (bins == 3) {
                b = std::max<int64_t>(0, n_bins - 1 - 2*(k/21) - (k % 21 > 0));
            } else if (bins == 2 || (bins == 1 && rng() % 29 == 0)) {
                b = rng() % (n_bins + 1);
            } else if (bins == 1 && (k + t)/37 % 3 == 0) {
                b = n_bins;
            }
            idx [k + n_kv*t] = (int32_t) b;
            // half precision holds these values
            mask[k + n_kv*t] = d < 0 || rng() % 11 == 0 ? -INFINITY : (float) ((int) (rng() % 9) - 4)*0.25f;
        }
    }

    // [n_kv, T/n_stream, H, n_stream]
    const int64_t n_t = T/n_stream;
    std::vector<float> ref(n_kv*H*T);
    for (int64_t t = 0; t < T; t++) {
        for (int64_t h = 0; h < H; h++) {
            for (int64_t k = 0; k < n_kv; k++) {
                const int32_t b = idx[k + n_kv*t];
                float v = b < n_bins ? table[b + n_bins*(h + H*t)] : 0.0f;
                if (sinks) {
                    v = v - sink[h + H*t];
                }
                v = v + mask[k + n_kv*t];
                if (td == GGML_TYPE_F16) {
                    v = ggml_fp16_to_fp32(ggml_fp32_to_fp16(v));
                }
                ref[k + n_kv*(t % n_t + n_t*(h + H*(t/n_t)))] = v;
            }
        }
    }

    for (int nth : THREADS) {
        graph g(16*(table.size() + ref.size()));
        ggml_tensor * tt = strided ? swapped(g.ctx, GGML_TYPE_F32, n_bins, H, T, [&](int64_t b, int64_t h, int64_t t) { return table[b + n_bins*(h + H*t)]; }) : g.tensor(table, n_bins, H, T);
        ggml_tensor * st = strided ? swapped(g.ctx, GGML_TYPE_F32, H, T, 1, [&](int64_t h, int64_t t, int64_t) { return sink[h + H*t]; }) : g.tensor(sink, H, T);
        ggml_tensor * it;
        if (strided) {
            it = swapped(g.ctx, GGML_TYPE_I32, n_kv, T, 1, [&](int64_t k, int64_t t, int64_t) { return (float) idx[k + n_kv*t]; });
        } else {
            it = ggml_new_tensor_2d(g.ctx, GGML_TYPE_I32, n_kv, T);
            memcpy(it->data, idx.data(), idx.size()*sizeof(int32_t));
        }
        // [n_kv, n_t, 1, n_stream]
        ggml_tensor * mt;
        if (strided) {
            mt = swapped(g.ctx, tm, n_kv, n_t, n_stream, [&](int64_t k, int64_t t, int64_t s) { return mask[k + n_kv*(t + n_t*s)]; });
            mt = ggml_permute(g.ctx, mt, 0, 1, 3, 2);
        } else {
            mt = ggml_new_tensor_4d(g.ctx, tm, n_kv, n_t, 1, n_stream);
            if (tm == GGML_TYPE_F16) {
                ggml_fp32_to_fp16_row(mask.data(), (ggml_fp16_t *) mt->data, mask.size());
            } else {
                memcpy(mt->data, mask.data(), mask.size()*sizeof(float));
            }
        }
        ggml_tensor * out = ggml_rel_bias_mask_ext(g.ctx, tt, it, mt, sinks ? st : nullptr, td);
        // the conversion of a half precision output to float is exact
        out = td == GGML_TYPE_F32 ? out : ggml_cast(g.ctx, out, GGML_TYPE_F32);
        check(same_bits(g.run(out, nth), ref), name + format(" threads=%d", nth));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// CLIP_ROWS, RMS_NORM_CAT

// the squares of a row, each rounded to float, summed in double in the order of the row
static float sum_sq(const float * x, int64_t n, double div) {
    double sum = 0.0;
    for (int64_t i = 0; i < n; i++) {
        sum += (double) mul_rounded(x[i], x[i]);
    }
    return (float) (sum/div);
}

// x [n0, n1, n2], scale [s0, s1] (s0: n0 or 1, s1: n1 or 1; 0: none), post [1, 1, n2] or none
static void test_clip_rows(int64_t n0, int64_t n1, int64_t n2, int64_t s0, int64_t s1, bool post, float threshold) {
    const std::string name = format("clip_rows [%lld, %lld, %lld] scale=[%lld, %lld] post=%d threshold=%g",
                                    (long long) n0, (long long) n1, (long long) n2, (long long) s0, (long long) s1, post, (double) threshold);
    case_begin(name);

    const float eps = 1e-6f;

    const std::vector<float> x = randn(n0*n1*n2);
    const std::vector<float> s = randn(s0*s1, 1.0f, 0.5f);
    const std::vector<float> p = randn(n2, 1.0f, 0.5f);

    std::vector<float> ref(x.size());
    std::vector<float> y(n0);
    for (int64_t r = 0; r < n1*n2; r++) {
        for (int64_t i = 0; i < n0; i++) {
            y[i] = s0 == 0 ? x[i + n0*r] : mul_rounded(x[i + n0*r], s[i % s0 + s0*(r % n1 % s1)]);
        }
        const float n = sqrtf(sum_sq(y.data(), n0, 1.0));
        const float f = std::max(0.0f, std::min(1.0f, threshold/(n + eps)));
        for (int64_t i = 0; i < n0; i++) {
            const float v = mul_rounded(y[i], f);
            ref[i + n0*r] = post ? mul_rounded(v, p[r/n1]) : v;
        }
    }

    for (int nth : THREADS) {
        graph g(8*(x.size() + s.size() + p.size()));
        ggml_tensor * out = ggml_clip_rows(g.ctx, g.tensor(x, n0, n1, n2), s0 == 0 ? nullptr : g.tensor(s, s0, s1), post ? g.tensor(p, 1, 1, n2) : nullptr, threshold, eps);
        check(same_bits(g.run(out, nth), ref), name + format(" threads=%d", nth));
    }
}

// a row whose squares, added up in order, end halfway between two floats with the second one; each of the others is lost then. In another
// order these add up, and the sum rounds to the other float
static void test_clip_rows_halfway() {
    case_begin("clip_rows halfway");

    const int64_t n   = 4096;
    const float   eps = 1e-6f, threshold = 6.5f;

    std::vector<float> x(n, 0x1p-21f);
    x[0] = 64.02734375f;
    x[1] = 0x1p-6f;

    std::vector<float> ref(n);
    const float f = threshold/(sqrtf(sum_sq(x.data(), n, 1.0)) + eps);
    for (int64_t i = 0; i < n; i++) {
        ref[i] = mul_rounded(x[i], f);
    }
    // the other order gives another sum, or the case shows nothing
    const float back = sum_sq(std::vector<float>(x.rbegin(), x.rend()).data(), n, 1.0);
    check(back != sum_sq(x.data(), n, 1.0), "clip_rows halfway: the order of the squares does not matter");

    graph g(16*x.size());
    check(same_bits(g.run(ggml_clip_rows(g.ctx, g.tensor(x, n, 1, 1), nullptr, nullptr, threshold, eps), 1), ref), "clip_rows halfway");
}

static void test_rms_norm_cat(int64_t da, int64_t db, int64_t n_rows, int64_t gap) {
    const std::string name = format("rms_norm_cat [%lld + %lld, %lld] gap=%lld", (long long) da, (long long) db, (long long) n_rows, (long long) gap);
    case_begin(name);

    const float eps = 1e-6f;

    const std::vector<float> a = randn((da + gap)*n_rows, 0.1f, 2.0f);
    const std::vector<float> b = randn((db + gap)*n_rows, 0.1f, 0.01f);

    std::vector<float> ref((da + db)*n_rows);
    for (int64_t r = 0; r < n_rows; r++) {
        const float * ar = a.data() + (da + gap)*r;
        const float * br = b.data() + (db + gap)*r;
        const float   sa = 1.0f/sqrtf(sum_sq(ar, da, da) + eps);
        const float   sb = 1.0f/sqrtf(sum_sq(br, db, db) + eps);
        for (int64_t i = 0; i < da + db; i++) {
            ref[i + (da + db)*r] = i < da ? mul_rounded(ar[i], sa) : mul_rounded(br[i - da], sb);
        }
    }

    for (int nth : THREADS) {
        graph g(8*(a.size() + b.size()));
        ggml_tensor * at = g.tensor(a, da + gap, n_rows);
        ggml_tensor * bt = g.tensor(b, db + gap, n_rows);
        ggml_tensor * out = ggml_rms_norm_cat(g.ctx, ggml_view_2d(g.ctx, at, da, n_rows, at->nb[1], 0), ggml_view_2d(g.ctx, bt, db, n_rows, bt->nb[1], 0), eps);
        check(same_bits(g.run(out, nth), ref), name + format(" threads=%d", nth));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// SHORT_CONV

// past [n_conv - 1, C, n_seqs], x [C, n_t*n_seqs], w [n_conv, C], taps [n_conv*H, n_t*n_seqs] or none (H = 0), residual like x or none
static void test_short_conv(int64_t n_conv, int64_t C, int64_t n_t, int64_t n_seqs, int64_t H, bool with_residual, int64_t gap) {
    const std::string name = format("short_conv n_conv=%lld C=%lld n_t=%lld n_seqs=%lld H=%lld residual=%d gap=%lld",
                                    (long long) n_conv, (long long) C, (long long) n_t, (long long) n_seqs, (long long) H, with_residual, (long long) gap);
    case_begin(name);

    const int64_t n_past = n_conv - 1;
    const int64_t T      = n_t*n_seqs;
    const float   scale  = 0.37f;

    const std::vector<float> past     = randn((n_past + gap)*C*n_seqs);
    const std::vector<float> x        = randn((C + gap)*T);
    const std::vector<float> w        = randn(n_conv*C, 0.0f, 0.5f);
    const std::vector<float> taps     = randn(n_conv*H*T, 0.0f, 0.5f);
    const std::vector<float> residual = randn(C*T);

    // element i of the joined input of a channel
    auto in = [&](int64_t i, int64_t c, int64_t s) {
        return i < n_past ? past[i + (n_past + gap)*(c + C*s)] : x[c + (C + gap)*(i - n_past + n_t*s)];
    };

    std::vector<float> ref(C*T + n_past*C*n_seqs);
    for (int64_t s = 0; s < n_seqs; s++) {
        for (int64_t t = 0; t < n_t; t++) {
            for (int64_t c = 0; c < C; c++) {
                float v = 0.0f;
                for (int64_t k = 0; k < n_conv; k++) {
                    v = madd(in(t + k, c, s), w[k + n_conv*c], v);
                }
                for (int64_t l = 0; H > 0 && l < n_conv; l++) {
                    v = v + mul_rounded(in(t + n_past - l, c, s), taps[l + n_conv*(c/(C/H) + H*(t + n_t*s))]);
                }
                v = x[c + (C + gap)*(t + n_t*s)] + v;
                v = mul_rounded(v, scale);
                ref[c + C*(t + n_t*s)] = with_residual ? residual[c + C*(t + n_t*s)] + v : v;
            }
        }
        for (int64_t c = 0; c < C; c++) {
            for (int64_t i = 0; i < n_past; i++) {
                ref[C*T + i + n_past*(c + C*s)] = in(n_t + i, c, s);
            }
        }
    }

    for (int nth : THREADS) {
        graph g(8*(past.size() + x.size() + w.size() + taps.size() + residual.size() + ref.size()));
        ggml_tensor * pt = g.tensor(past, n_past + gap, C, n_seqs);
        ggml_tensor * xt = g.tensor(x, C + gap, T);
        pt = ggml_view_3d(g.ctx, pt, n_past, C, n_seqs, pt->nb[1], pt->nb[2], 0);
        xt = ggml_view_2d(g.ctx, xt, C, T, xt->nb[1], 0);
        ggml_tensor * out = ggml_short_conv(g.ctx, pt, xt, g.tensor(w, n_conv, C), H > 0 ? g.tensor(taps, n_conv*H, T) : nullptr,
                                            with_residual ? g.tensor(residual, C, T) : nullptr, scale);
        check(same_bits(g.run(out, nth), ref), name + format(" threads=%d", nth));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// SITU, GATED_UPDATE

// a tensor [n0, n1, n2] of rows with gap elements of other values between them
static ggml_tensor * with_gaps(graph & g, const std::vector<float> & v, int64_t n0, int64_t n1, int64_t n2, int64_t gap) {
    if (gap == 0) {
        return g.tensor(v, n0, n1, n2);
    }
    ggml_tensor * t = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, n0 + gap, n1, n2);
    memset(t->data, 0xff, ggml_nbytes(t));
    for (int64_t r = 0; r < n1*n2; r++) {
        memcpy((float *) t->data + r*(n0 + gap), v.data() + r*n0, n0*sizeof(float));
    }
    return ggml_view_3d(g.ctx, t, n0, n1, n2, t->nb[1], t->nb[2], 0);
}

// the library's tanh of the elements of x, in rows of n0: (0 - tanh(0)*0) + tanh(x)*1
static std::vector<float> lib_tanh(const std::vector<float> & x, int64_t n0) {
    const int64_t n1 = (int64_t) x.size()/n0;
    const std::vector<float> zero(x.size(), 0.0f);
    const std::vector<float> one (x.size(), 1.0f);
    graph g(16*x.size());
    return g.run(ggml_gated_update(g.ctx, g.tensor(zero, n0, n1), g.tensor(one, n0, n1), g.tensor(zero, n0, n1), g.tensor(x, n0, n1)), 1);
}

// the library's sigmoid of the elements of x, in rows of n0: tanh(x/beta)*beta*sigmoid(x)*(1/beta) where tanh(x/beta) is 1 or -1 and the products
// are exact: 2^-10 <= |x|, x > -69
static std::vector<float> lib_sigmoid(const std::vector<float> & x, int64_t n0) {
    const int64_t n1   = (int64_t) x.size()/n0;
    const float   beta = 0x1p-20f;
    std::vector<float> gate_up(2*x.size());
    for (int64_t r = 0; r < n1; r++) {
        for (int64_t i = 0; i < n0; i++) {
            gate_up[2*n0*r + i]      = x[n0*r + i];
            gate_up[2*n0*r + n0 + i] = x[n0*r + i] < 0.0f ? -1.0f/beta : 1.0f/beta;
        }
    }
    graph g(16*x.size());
    return g.run(ggml_situ(g.ctx, g.tensor(gate_up, 2*n0, n1), beta, 0.0f, nullptr), 1);
}

// tanhf and expf of the C libraries are within this too
static const double UNARY_ULPS = 5.0;

static double func_ulps[2] = { 0.0, 0.0 };

static void test_function(bool is_tanh) {
    const std::string name = is_tanh ? "gated_update tanh" : "situ sigmoid";
    case_begin(name);

    auto lib = [&](const std::vector<float> & x, int64_t n0) { return is_tanh ? lib_tanh(x, n0) : lib_sigmoid(x, n0); };

    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();

    // values whose result is exact
    const std::vector<float> xs = is_tanh ? std::vector<float>{ inf, -inf, 200.0f, -200.0f, 1e38f, -1e38f, 1e-30f, -1e-30f } : std::vector<float>{ inf, 200.0f, 1e38f };
    const std::vector<float> ys = is_tanh ? std::vector<float>{ 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1e-30f, -1e-30f }     : std::vector<float>{ 1.0f, 1.0f, 1.0f };
    check(same_bits(lib(xs, 1), ys), name + " exact values");

    // every 1009th float of 2^-20 (2^-10) <= |x| < 128, x > -69 for the sigmoid
    std::vector<float> x;
    for (uint32_t u = is_tanh ? 0x35800000 : 0x3a800000; u < 0x43000000; u += 1009) {
        float a;
        memcpy(&a, &u, sizeof(a));
        x.push_back(a);
        x.push_back(!is_tanh && a > 69.0f ? a : -a);
    }
    const std::vector<float> y = lib(x, (int64_t) x.size());
    double max_ulps = 0.0;
    bool   ok       = y.size() == x.size();
    for (size_t i = 0; i < y.size(); i++) {
        const double want = is_tanh ? tanh((double) x[i]) : 1.0/(1.0 + exp(-(double) x[i]));
        const double ulps = fabs((double) y[i] - want)/ldexp(1.0, ilogb(want) - 23);
        max_ulps = std::max(max_ulps, ulps);
        // (false for a NaN, which the maximum does not take)
        ok = ok && ulps <= UNARY_ULPS;
    }
    check(ok, name + format(" is %.2f ulp from the exact value (the bound is %.0f)", max_ulps, UNARY_ULPS));
    func_ulps[is_tanh ? 0 : 1] = max_ulps;

    // an element's bits do not depend on where it is: the reference are rows of one element. A NaN stays one and its neighbours keep their bits
    std::vector<float> v(420);
    for (auto & a : v) {
        const float b = 4.0f*rand_bell();
        a = fabsf(b) < 0x1p-10f ? 0.5f : b;
    }
    const std::vector<float> ref = lib(v, 1);
    for (int64_t n0 = 1; n0 <= 70; n0++) {
        const size_t n = n0*(v.size()/n0);
        check(same_bits(lib(std::vector<float>(v.begin(), v.begin() + n), n0), std::vector<float>(ref.begin(), ref.begin() + n)), name + format(" rows of %lld", (long long) n0));
    }
    for (int64_t n0 : { 1, 3, 20, 40, 300 }) {
        for (int64_t at = 0; at < n0; at += 7) {
            std::vector<float> w(v.begin(), v.begin() + n0);
            w[at] = nan;
            std::vector<float> got = lib(w, n0);
            const bool is_nan = std::isnan(got[at]);
            if (is_nan) {
                got[at] = ref[at];
            }
            check(is_nan && same_bits(got, std::vector<float>(ref.begin(), ref.begin() + n0)), name + format(" NaN at %lld of %lld", (long long) at, (long long) n0));
        }
    }
}

// gate_up [2*n_ff, n1, n2], signs [n_ff] or none
static void test_situ(int64_t n_ff, int64_t n1, int64_t n2, float beta, float lb, bool with_signs, int64_t gap) {
    const std::string name = format("situ [%lld, %lld, %lld] beta=%g lb=%g signs=%d gap=%lld", (long long) n_ff, (long long) n1, (long long) n2,
                                    (double) beta, (double) lb, with_signs, (long long) gap);
    case_begin(name);

    const int64_t n = n_ff*n1*n2;

    // past the knees of both tanh and well inside them
    std::vector<float> gate = randn(n, 0.0f, 6.0f);
    for (auto & a : gate) {
        a = fabsf(a) < 0x1p-10f ? 0.5f : a;
    }
    const std::vector<float> up = randn(n, 0.0f, 20.0f);
    std::vector<float> signs(n_ff);
    for (auto & a : signs) {
        a = rng() % 2 ? 1.0f : -1.0f;
    }

    std::vector<float> gate_up(2*n), t_gate(n), t_up(n);
    for (int64_t i = 0; i < n; i++) {
        const int64_t r = i/n_ff;
        gate_up[2*n_ff*r + i % n_ff]        = gate[i];
        gate_up[2*n_ff*r + n_ff + i % n_ff] = up[i];
        t_gate[i] = mul_rounded(gate[i], 1.0f/beta);
        t_up[i]   = lb > 0.0f ? mul_rounded(up[i], 1.0f/lb) : 0.0f;
    }
    const std::vector<float> tg = lib_tanh(t_gate, 1), tu = lib_tanh(t_up, 1), sg = lib_sigmoid(gate, 1);

    std::vector<float> ref(n);
    for (int64_t i = 0; i < n; i++) {
        const float a = mul_rounded(mul_rounded(tg[i], beta), sg[i]);
        const float b = lb > 0.0f ? mul_rounded(tu[i], lb) : up[i];
        const float v = mul_rounded(a, b);
        ref[i] = with_signs ? mul_rounded(v, signs[i % n_ff]) : v;
    }

    for (int nth : THREADS) {
        graph g(16*(gate_up.size() + gap*n1*n2));
        ggml_tensor * out = ggml_situ(g.ctx, with_gaps(g, gate_up, 2*n_ff, n1, n2, gap), beta, lb, with_signs ? g.tensor(signs, n_ff) : nullptr);
        check(same_bits(g.run(out, nth), ref), name + format(" threads=%d", nth));
    }
}

static void test_gated_update(int64_t n0, int64_t n1, int64_t gap) {
    const std::string name = format("gated_update [%lld, %lld] gap=%lld", (long long) n0, (long long) n1, (long long) gap);
    case_begin(name);

    const std::vector<float> c = randn(n0*n1);
    const std::vector<float> m = randn(n0*n1, 0.0f, 3.0f);
    const std::vector<float> f = randn(n0*n1, 0.0f, 2.0f);
    const std::vector<float> h = randn(n0*n1, 0.0f, 2.0f);
    const std::vector<float> tf = lib_tanh(f, 1), th = lib_tanh(h, 1);

    std::vector<float> ref(n0*n1);
    for (size_t i = 0; i < ref.size(); i++) {
        // (the difference and the sum are rounded by their assignments)
        const volatile float d = c[i] - mul_rounded(tf[i], c[i]);
        ref[i] = d + mul_rounded(th[i], m[i]);
    }

    for (int nth : THREADS) {
        graph g(32*(ref.size() + gap*n1));
        ggml_tensor * out = ggml_gated_update(g.ctx, with_gaps(g, c, n0, n1, 1, gap), with_gaps(g, m, n0, n1, 1, 0), with_gaps(g, f, n0, n1, 1, 2*gap), with_gaps(g, h, n0, n1, 1, gap));
        check(same_bits(g.run(out, nth), ref), name + format(" threads=%d", nth));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// DEPTH_MIX

// k states [d, T] and Q queries [d, Q] -> [d, Q, T]. The scores and the softmax are the build's (its dot product and its exp), so the outputs are
// compared with a double reference; they must not depend on the thread count, and a token has the same bits alone and with others. With
// one state the weight is 1, and the output is the normalized state, bit for bit
static void test_depth_mix(int64_t d, int64_t k, int64_t Q, int64_t T, int64_t gap) {
    const std::string name = format("depth_mix d=%lld k=%lld Q=%lld T=%lld gap=%lld", (long long) d, (long long) k, (long long) Q, (long long) T, (long long) gap);
    case_begin(name);

    const float eps   = 1e-6f;
    const float scale = 1.0f/sqrtf((float) d);

    std::vector<std::vector<float>> states(k);
    for (int64_t j = 0; j < k; j++) {
        states[j] = randn(d*T, 0.0f, 0.5f + (float) j);
    }
    const std::vector<float> query = randn(d*Q, 0.0f, 2.0f);

    std::vector<float>  norm(d*T);
    std::vector<double> ref (d*Q*T);
    double max_ref = 1.0;
    for (int64_t t = 0; t < T; t++) {
        std::vector<double> y(d*k);
        for (int64_t j = 0; j < k; j++) {
            const float * x = states[j].data() + d*t;
            const float   s = 1.0f/sqrtf(sum_sq(x, d, d) + eps);
            double sum = 0.0;
            for (int64_t i = 0; i < d; i++) {
                sum += (double) x[i]*x[i];
                norm[i + d*t] = mul_rounded(x[i], s);
            }
            for (int64_t i = 0; i < d; i++) {
                y[i + d*j] = x[i]/sqrt(sum/d + eps);
            }
        }
        for (int64_t q = 0; q < Q; q++) {
            std::vector<double> p(k, 0.0);
            for (int64_t j = 0; j < k; j++) {
                for (int64_t i = 0; i < d; i++) {
                    p[j] += y[i + d*j]*query[i + d*q];
                }
                p[j] *= scale;
            }
            const double top = *std::max_element(p.begin(), p.end());
            double sum = 0.0;
            for (auto & a : p) {
                a = exp(a - top);
                sum += a;
            }
            for (int64_t i = 0; i < d; i++) {
                double v = 0.0;
                for (int64_t j = 0; j < k; j++) {
                    v += p[j]/sum*y[i + d*j];
                }
                ref[i + d*(q + Q*t)] = v;
                max_ref = std::max(max_ref, fabs(v));
            }
        }
    }

    // the tokens t0 .. t0 + n - 1
    auto run = [&](int64_t t0, int64_t n, int nth) {
        graph g(16*(d + gap)*(k*n + Q*n + Q));
        std::vector<ggml_tensor *> in(k);
        for (int64_t j = 0; j < k; j++) {
            in[j] = with_gaps(g, std::vector<float>(states[j].begin() + d*t0, states[j].begin() + d*(t0 + n)), d, n, 1, j == 0 ? 0 : gap);
        }
        return g.run(ggml_depth_mix(g.ctx, in.data(), (int) k, g.tensor(query, d, Q), eps, scale), nth);
    };

    const std::vector<float> one = run(0, T, 1);
    double max_err = 0.0;
    for (size_t i = 0; i < ref.size(); i++) {
        const double err = fabs((double) one[i] - ref[i]);
        max_err = err <= max_err ? max_err : err;
    }
    check(one.size() == ref.size() && max_err <= 2e-6*max_ref, name + format(" is %.3g from the double reference (largest value %.3g)", max_err, max_ref));
    if (k == 1) {
        for (int64_t q = 0; q < Q; q++) {
            bool same = true;
            for (int64_t t = 0; t < T; t++) {
                same = same && memcmp(&one[d*(q + Q*t)], &norm[d*t], d*sizeof(float)) == 0;
            }
            check(same, name + format(" query %lld is the normalized state", (long long) q));
        }
    }
    for (int nth : THREADS) {
        check(same_bits(run(0, T, nth), one), name + format(" threads=%d", nth));
    }
    for (int64_t t = 0; t < T; t += 1 + T/5) {
        check(same_bits(run(t, 1, 3), std::vector<float>(one.begin() + d*Q*t, one.begin() + d*Q*(t + 1))), name + format(" token %lld alone", (long long) t));
    }
}

int main(int argc, char ** argv) {
    ggml_time_init();
    ggml_log_set([](ggml_log_level, const char *, void *) {}, nullptr);

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
            dump_file = fopen(argv[++i], "wb");
            if (!dump_file) {
                printf("cannot write %s\n", argv[i]);
                return 2;
            }
        } else if (strcmp(argv[i], "--hashes") == 0) {
            print_hashes = true;
        } else if (strcmp(argv[i], "--all") == 0) {
            print_all = true;
        } else {
            printf("usage: %s [--all] [--hashes] [--dump <file>]\n", argv[0]);
            return 2;
        }
    }

    probe_madd();

    for (int64_t n_t : { 1, 2, 15, 16, 17, 31, 255, 256, 257, 300 }) {
        for (int64_t d_inner : { 1, 17, 100 }) {
            test_ssm_conv(4, d_inner, n_t, 1);
        }
        test_ssm_conv(4, 33, n_t, 3);
    }
    for (int64_t d_conv : { 1, 2, 3, 5, 8 }) {
        for (int64_t n_t : { 1, 17, 260 }) {
            test_ssm_conv(d_conv, 19, n_t, 2);
        }
    }

    for (int64_t n0 : { 1, 2, 3, 4, 7, 16, 17, 32 }) {
        for (int64_t m : { 16, 17, 31, 65, 127, 128, 129, 257 }) {
            test_mul_mat_short(n0, m, 24, 1, 1, 0, false);
        }
        for (int64_t n : { 1, 2, 3, 5, 6, 7, 11, 13, 47, 48, 49, 53, 55 }) {
            test_mul_mat_short(n0, 145, n, 1, 1, 3, false);
        }
        test_mul_mat_short(n0, 67, 5, 3, 2, 0, true);
        test_mul_mat_short(n0, 67, 5, 3, 2, 1, true);
        // whole columns for each thread, in more than one share
        test_mul_mat_short(n0, 150, 24,  5, 1, 0, false);
        test_mul_mat_short(n0, 150, 11, 11, 1, 0, false);
        test_mul_mat_short(n0,  40, 13, 31, 2, 2, true);
        // more rows than a thread turns at once
        const int64_t block = 1024*16/n0/128*128;
        test_mul_mat_short(n0, block + 127, 3, 1, 1, 0, false);
        test_mul_mat_short(n0, block + 128, 3, 1, 1, 0, false);
        test_mul_mat_short(n0, 2*block + 1, 5, 1, 1, 0, false);
        test_mul_mat_short(n0, block + 129, 1, 1, 125, 1, false);
    }
    test_mul_mat_short(16, 1024, 24,  1, 1, 0, false);
    test_mul_mat_short(16, 1025, 24,  1, 1, 0, false);
    test_mul_mat_short(16, 1025, 24,  9, 1, 0, false);
    // not of this kind: a longer row, fewer rows, a stack of matrices
    test_mul_mat_short(33, 100, 24, 3, 1, 0, false, false);
    test_mul_mat_short(16,  15, 24, 3, 1, 0, false, false);
    test_mul_mat_short(16,  65, 24, 3, 2, 1, false, false, 3, 1);
    test_mul_mat_short(16,  65, 24, 3, 2, 1, false, false, 1, 2);
    test_mul_mat_short(16,  65, 24, 3, 2, 0, true,  false, 3, 2);
    test_mul_mat_no_hint();

    // kernels of 27, 9, 16, 32 and 48 values
    test_conv(19, 17, 1,  3, 2, 3, 3, 0, 32, 1, 1);
    test_conv(40, 30, 1,  1, 2, 3, 3, 0, 64, 2, 1);
    test_conv(13, 11, 1, 16, 3, 1, 1, 0, 33, 1, 0);
    test_conv(24, 24, 1,  2, 1, 4, 4, 0, 16, 4, 0);
    test_conv(16, 16, 1,  3, 1, 4, 4, 0, 24, 4, 0);
    // of 16, 24 and 36
    test_conv( 9,  7, 3, 16, 3, 1, 1, 1, 33, 1, 0);
    test_conv( 9,  5, 7,  8, 2, 1, 1, 3, 33, 2, 1);
    test_conv(10,  9, 6,  3, 1, 2, 2, 3, 20, 1, 1);

    for (int bins : { 0, 1, 2, 3 }) {
        for (bool strided : { false, true }) {
            test_rel_bias_mask( 100,   64, 3,  1, 1, GGML_TYPE_F16, GGML_TYPE_F16, bins, true,  strided);
            test_rel_bias_mask( 300,   64, 6,  5, 1, GGML_TYPE_F16, GGML_TYPE_F16, bins, false, strided);
            test_rel_bias_mask(1031, 1024, 8,  2, 1, GGML_TYPE_F16, GGML_TYPE_F16, bins, true,  strided);
            test_rel_bias_mask( 700,  512, 4, 20, 2, GGML_TYPE_F16, GGML_TYPE_F32, bins, true,  strided);
            test_rel_bias_mask( 257, 1024, 2,  3, 3, GGML_TYPE_F32, GGML_TYPE_F16, bins, true,  strided);
            test_rel_bias_mask(  17,    1, 2,  9, 1, GGML_TYPE_F32, GGML_TYPE_F32, bins, false, strided);
        }
    }
    for (int64_t n0 : { 1, 16, 21, 128 }) {
        const float threshold = 0.9f*sqrtf((float) n0);
        test_clip_rows(n0, 24, 1, n0, 24, false, threshold);
        test_clip_rows(n0,  8, 5,  0,  0, false, threshold);
        test_clip_rows(n0,  8, 5, n0,  1, true,  threshold);
        test_clip_rows(n0,  8, 5,  1,  8, true,  threshold);
    }
    test_clip_rows_halfway();
    for (int64_t gap : { 0, 5 }) {
        test_rms_norm_cat(64, 64, 1, gap);
        test_rms_norm_cat(100, 2304, 7, gap);
        test_rms_norm_cat(1027, 33, 40, gap);
    }
    for (int64_t n_t : { 1, 2, 3, 9, 70 }) {
        for (bool residual : { false, true }) {
            test_short_conv(4, 700, n_t, 1, 0, residual, 0);
            test_short_conv(4, 600, n_t, 1, 6, residual, 0);
            test_short_conv(4, 512, n_t, 2, 2, residual, 3);
            test_short_conv(3,  96, n_t, 3, 8, residual, 0);
            test_short_conv(2,  70, n_t, 1, 1, residual, 0);
            test_short_conv(6, 300, n_t, 2, 3, residual, 1);
        }
    }

    test_function(true);
    test_function(false);
    for (int64_t n_ff : { 1, 15, 256, 257, 1152 }) {
        for (float lb : { 25.0f, 0.0f }) {
            for (bool signs : { false, true }) {
                test_situ(n_ff, 8, 1, 4.0f, lb, signs, 0);
                test_situ(n_ff, 3, 5, 3.0f, lb, signs, 3);
            }
        }
    }
    for (int64_t n0 : { 1, 7, 255, 256, 257, 700 }) {
        for (int64_t gap : { 0, 5 }) {
            test_gated_update(n0,  1, gap);
            test_gated_update(n0, 11, gap);
        }
    }
    for (int64_t d : { 8, 70, 700 }) {
        for (int64_t k : { 1, 2, 5 }) {
            for (int64_t T : { 1, 3, 9, 70 }) {
                test_depth_mix(d, k, 1, T, 0);
                test_depth_mix(d, k, 4, T, 8);
            }
        }
    }

    case_end();

    if (dump_file) {
        fclose(dump_file);
    }

    if (!print_hashes) {
        printf("tanh: at most %.2f ulp from the exact value, sigmoid: %.2f\n", func_ulps[0], func_ulps[1]);
    }

    if (n_fail == 0) {
        printf("OK: %d checks pass\n", n_pass);
        return 0;
    }
    printf("FAILED: %d of %d checks (", n_fail, n_fail + n_pass);
    const char * sep = "";
    for (const auto & it : n_fail_op) {
        printf("%s%s %d", sep, it.first.c_str(), it.second);
        sep = ", ";
    }
    printf(")\n");
    return 1;
}
