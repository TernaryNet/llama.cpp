// CPU paths of DSV4_HC_PRE, DSV4_HC_POST, SSM_CONV, RMS_NORM and GATED_DELTA_NET against references that write out
// the order of their float operations, bit for bit (memcmp), at thread counts from 1 to 16.
//
// The hyper-connection ops take their sums in stream order, one multiply-add a stream (sum = a*b + sum). A build
// that has an instruction for a fused multiply-add (AVX-512, AVX or SSE3 with FMA, Arm with FMA, ...) fuses every
// one of them (one rounding); a build that has none rounds the product and then adds. Which of the two the library
// does is read from one element at the start (and compared with what the library says about its build); from then
// on every output must have exactly the bits of that rule:
//   DSV4_HC_PRE              sum = 0; sum = x*w + sum for every stream; scale*sum
//   DSV4_HC_POST with comb   sum = x*post, rounded; sum = residual*comb + sum for every source stream
//   DSV4_HC_POST without     x*post, rounded, plus the residual (no fused multiply-add on any build)
// Shapes: rows that are not a multiple of any vector width or of the ops' piece of 256 elements, 1 to 4 streams,
// 1 to 5 tokens, contiguous and strided (permuted) inputs; thread splits fall inside rows.
//
// The gated form of DSV4_HC_PRE weights a stream by 1/(1 + exp(-g)) with the build's exp (a vector exp where there
// is one), so the last bits of its gates are the build's. The gates are read out of the library (a stream of ones)
// and must be within a few ulp of the exact ones; gates of 0 and of large size must be exact (0.5, 0 and 1). With
// the library's gates the outputs must then have exactly the bits of the rule above, whatever the thread count,
// the layout of the inputs or the place of an element in its row (the same streams shifted by a few elements, in
// rows of other lengths).
//
// REPEAT copies the bits (random ones): repeats in every dimension, a single element over a row, gaps in dims 1 to 3 of the source,
// fewer rows than threads. SUM_ROWS adds a row up in element order in double precision (with Accelerate on Apple the reference is
// one thread).
//
// SSM_CONV takes each output as the sum over the taps, in tap order, of the same multiply-add (sum = x[t + k]*c[k] +
// sum, starting from 0). A generated token and a prompt run through different loops of the op (a token at a time, or
// rows in blocks along their tokens): token counts on both sides of the switch and of the block and vector sizes,
// 1 to 8 taps, row counts that leave threads without rows or split blocks, several sequences.
//
// RMS_NORM sums the squares of a row in element order in double precision: the reference is that loop. Shapes with
// few rows in dimension 1 and many in the others (the split is over all rows), in place, and followed by a MUL
// (which the CPU backend may fuse). In some cases the mean of every row lies next to the middle between two floats,
// where a sum in another order of the additions is often rounded to the other one.
//
// GATED_DELTA_NET's dot products are vector code whose order of additions depends on the vector width, so its exact
// cases use values that make every operation exact (small integers, one-hot keys, power-of-two betas, gates of 0
// and -inf): any order of additions then gives the same bits as the scalar reference. They cover head sizes that
// are and are not whole vector steps, fewer key heads than value heads, several sequences, a per-channel gate, and
// the replay of pending tokens with and without `keep`. With random values the outputs are compared with a double
// reference (NMSE) and must not depend, bit for bit, on the thread count, on how the tokens are split over nodes,
// on whether the first tokens run as a replay, or on the number of state snapshots that are kept.
// A head size that is a whole number of vector steps may run through a row kernel of its own, and any other size
// through the vector functions (ggml_vec_dot_f32, ggml_vec_mad_f32, ...) one row at a time. The two must agree in
// the order of their additions: a case padded with one zero element per row and column takes the other path and
// has to give the same bits.
// Heads that forget quickly (gates of -A*softplus(x) with an A of up to 16, as models have them) multiply the state by
// 1e-30 to 1e-45. Their outputs have to be those of the double reference and the same at every thread count and token
// by token, also over 300 tokens from a state of zeros. In x86-64 builds denormal numbers have to count as zero there, in
// every thread, and every thread has to have its floating-point control word back in the next operation.
// A node may take its tokens through the state in blocks (several tokens through a few rows at a time). The same
// tokens run one node at a time, each from the state the one before returned, must give the bits of the single
// node: token counts below, at and above the block size and its multiples, with and without a gate per channel,
// with snapshots that end blocks early, and as a replay.
// Rows of zeros at the end of the state whose values are zeros may be left out. The rows of a state do not depend on each other, so
// the same case with its rows in reverse order (the zeros at the start, where none is left out) must give the same bits: with zeros
// of either sign, values that start in the middle of a block, and infinities and NaN in the inputs.
//
// FLASH_ATTN_EXT runs in tiles of keys: sums of products (small matrix products), a vector exp and a running softmax,
// whose float order differs from build to build. Its outputs are compared with a double reference (NMSE) and must not
// depend, bit for bit, on the thread count, on the other queries of the node or on more keys that are hidden from all of
// them: a token has the same output alone and in any batch. A few queries and many, keys and values in half and in
// single precision, causal masks with and without earlier context and with hidden keys, no mask, a mask for each head, a
// bias, keys through kv_rows, sinks, fewer key heads than query heads, several sequences, a logit soft cap, and head
// sizes that are and are not a whole number of vectors of each width. A key that is hidden from a query must not touch
// its output, whatever the key holds.
//
// Two builds of the CPU backend can be compared with `--hashes` (a line per case with a hash of all its outputs:
// the cases whose lines differ are the ones that changed; between a build with and one without a fused
// multiply-add, or with another exp, those of the hyper-connection sums differ by the rule above) or `--dump <file>` (every output of every case).
// `--all` prints every failed check, not the first 40.

#include "ggml.h"
#include "ggml-cpu.h"
#include "cpu-threads.h"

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

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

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

// the multiply-add of the hyper-connection sums in this build of the library: fused, or the product rounded first
static bool madd_fused = false;

static float madd(float a, float b, float sum) {
    return madd_fused ? fmaf(a, b, sum) : sum + mul_rounded(a, b);
}

// the largest distance of a gate of the gated DSV4_HC_PRE from 1/(1 + exp(-g)), in ulp
static double hc_gate_ulps = 0.0;

// in one small case a build without OpenMP uses more threads than the machine has, too (see cpu-threads.h)
static bool more_threads = false;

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

    // zero_first: for an op that leaves a part of its output unwritten
    std::vector<float> run(ggml_tensor * out, int n_threads, bool zero_first = false) {
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        if (!out->view_src) {
            // an element that is not written is seen
            memset(out->data, 0xff, ggml_nbytes(out));
        }
        if (zero_first) {
            memset(out->data, 0, ggml_nbytes(out));
        }
        // the work memory holds NaN at the start: an op that reads what it has not written there is seen
        const int n_plan = more_threads ? n_threads : limit_threads(n_threads);
        ggml_cplan plan = ggml_graph_plan(gf, n_plan, nullptr);
        std::vector<uint8_t> work(plan.work_size, 0xff);
        plan.work_data = work.data();
        // (one thread is planned for a graph whose ops ask for one task each; in the graph of a model all threads come to them)
        plan.n_threads = n_plan;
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

// ---------------------------------------------------------------------------------------------------------------------
// DSV4_HC_POST

// x [n_embd, hc, T]; strided: the tensor is stored as [hc, n_embd, T] and permuted
static ggml_tensor * hc_stream_tensor(graph & g, const std::vector<float> & x, int64_t n_embd, int64_t hc, int64_t T, bool strided) {
    if (!strided) {
        return ggml_reshape_3d(g.ctx, g.tensor(x, n_embd, hc, T), n_embd, hc, T);
    }
    std::vector<float> xp(x.size());
    for (int64_t t = 0; t < T; t++) {
        for (int64_t h = 0; h < hc; h++) {
            for (int64_t i = 0; i < n_embd; i++) {
                xp[h + hc*(i + n_embd*t)] = x[i + n_embd*(h + hc*t)];
            }
        }
    }
    ggml_tensor * t = ggml_reshape_3d(g.ctx, g.tensor(xp, hc, n_embd, T), hc, n_embd, T);
    return ggml_permute(g.ctx, t, 1, 0, 2, 3);
}

static void test_hc_post(int64_t n_embd, int64_t hc, int64_t T, bool with_comb, bool strided) {
    const std::string name = format("hc_post n_embd=%lld hc=%lld T=%lld comb=%d strided=%d",
                                    (long long) n_embd, (long long) hc, (long long) T, with_comb, strided);
    case_begin(name);

    std::vector<float> x    = randn(n_embd*T);
    std::vector<float> res  = randn(n_embd*hc*T);
    std::vector<float> post = randn(hc*T, 1.0f, 0.5f);
    std::vector<float> comb = randn(hc*hc*T, 0.25f, 0.3f);
    for (size_t i = 0; i < res.size(); i += 5) {
        res[i] = (i % 2) ? 0.0f : -0.0f;
    }
    for (size_t i = 0; i < x.size(); i += 11) {
        x[i] = (i % 2) ? 0.0f : -0.0f;
    }

    std::vector<float> ref(n_embd*hc*T);
    for (int64_t t = 0; t < T; t++) {
        for (int64_t d = 0; d < hc; d++) {
            for (int64_t i = 0; i < n_embd; i++) {
                float sum = mul_rounded(x[i + n_embd*t], post[d + hc*t]);
                if (with_comb) {
                    for (int64_t s = 0; s < hc; s++) {
                        sum = madd(res[i + n_embd*(s + hc*t)], comb[d + hc*(s + hc*t)], sum);
                    }
                } else {
                    sum = sum + res[i + n_embd*(d + hc*t)];
                }
                ref[i + n_embd*(d + hc*t)] = sum;
            }
        }
    }

    for (int nth : THREADS) {
        graph g(8*(x.size() + res.size()));
        ggml_tensor * xt;
        if (strided) {
            std::vector<float> xp(x.size());
            for (int64_t t = 0; t < T; t++) {
                for (int64_t i = 0; i < n_embd; i++) {
                    xp[t + T*i] = x[i + n_embd*t];
                }
            }
            xt = ggml_permute(g.ctx, ggml_reshape_2d(g.ctx, g.tensor(xp, T, n_embd), T, n_embd), 1, 0, 2, 3);
        } else {
            xt = ggml_reshape_2d(g.ctx, g.tensor(x, n_embd, T), n_embd, T);
        }
        ggml_tensor * out = ggml_dsv4_hc_post(g.ctx, xt, hc_stream_tensor(g, res, n_embd, hc, T, strided),
                ggml_reshape_2d(g.ctx, g.tensor(post, hc, T), hc, T),
                with_comb ? ggml_reshape_3d(g.ctx, g.tensor(comb, hc, hc, T), hc, hc, T) : nullptr);
        check(same_bits(g.run(out, nth), ref), name + format(" threads=%d", nth));
    }
}

// Which multiply-add the library has, from one element of DSV4_HC_POST with comb: x*post = -1, then
// residual*comb = (1 + 2^-12)^2 = 1 + 2^-11 + 2^-24 is added. Fused, the sum is 2^-11 + 2^-24; with the product
// rounded first (to 1 + 2^-11) it is 2^-11.
static void probe_madd() {
    case_begin("hc_post multiply-add probe");
    graph g(1024);
    const float r = 1.0f + 0x1p-12f;
    ggml_tensor * out = ggml_dsv4_hc_post(g.ctx,
            ggml_reshape_2d(g.ctx, g.tensor({ -1.0f }, 1, 1), 1, 1),
            ggml_reshape_3d(g.ctx, g.tensor({ r }, 1, 1, 1), 1, 1, 1),
            ggml_reshape_2d(g.ctx, g.tensor({ 1.0f }, 1, 1), 1, 1),
            ggml_reshape_3d(g.ctx, g.tensor({ r }, 1, 1, 1), 1, 1, 1));
    const float got = g.run(out, 1)[0];
    const bool  fused   = got == 0x1p-11f + 0x1p-24f;
    const bool  rounded = got == 0x1p-11f;
    check(fused || rounded, format("hc_post multiply-add probe: %a is neither the fused nor the rounded sum", (double) got));
    madd_fused = fused;

    // what the library says about its build, where that settles it
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    const bool expect_fused = ggml_cpu_has_fma() || ggml_cpu_has_avx512();
    check(fused == expect_fused, format("hc_post multiply-add probe: fused=%d, but the library has fma=%d avx512=%d",
                                        fused, ggml_cpu_has_fma(), ggml_cpu_has_avx512()));
#elif defined(__aarch64__) || defined(_M_ARM64) || defined(__arm__) || defined(_M_ARM)
    const bool expect_fused = ggml_cpu_has_arm_fma();
    check(fused == expect_fused, format("hc_post multiply-add probe: fused=%d, but the library has arm_fma=%d",
                                        fused, ggml_cpu_has_arm_fma()));
#endif
    if (!print_hashes) {
        printf("multiply-add of the sums: %s\n", fused ? "fused" : "product rounded, then added");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// DSV4_HC_PRE

// the plain form: sum = 0; sum = x[h]*w[h] + sum for every stream; scale*sum (scale is 1 in the plain form)
static void test_hc_pre(int64_t n_embd, int64_t hc, int64_t T, bool strided) {
    const std::string name = format("hc_pre n_embd=%lld hc=%lld T=%lld strided=%d",
                                    (long long) n_embd, (long long) hc, (long long) T, strided);
    case_begin(name);

    std::vector<float> x = randn(n_embd*hc*T);
    std::vector<float> w = randn(hc*T, 0.25f, 0.5f);
    // products that are exactly zero, of either sign
    for (size_t i = 0; i < x.size(); i += 7) {
        x[i] = (i % 2) ? 0.0f : -0.0f;
    }

    std::vector<float> ref(n_embd*T);
    for (int64_t t = 0; t < T; t++) {
        for (int64_t i = 0; i < n_embd; i++) {
            float sum = 0.0f;
            for (int64_t h = 0; h < hc; h++) {
                sum = madd(x[i + n_embd*(h + hc*t)], w[h + hc*t], sum);
            }
            ref[i + n_embd*t] = sum;
        }
    }

    for (int nth : THREADS) {
        graph g(8*(x.size() + w.size()));
        ggml_tensor * out = ggml_dsv4_hc_pre(g.ctx, hc_stream_tensor(g, x, n_embd, hc, T, strided),
                                             ggml_reshape_2d(g.ctx, g.tensor(w, hc, T), hc, T));
        check(same_bits(g.run(out, nth), ref), name + format(" threads=%d", nth));
    }
}

static std::vector<float> run_hc_pre_gated(const std::vector<float> & x, const std::vector<float> & gate,
                                           int64_t n_embd, int64_t hc, int64_t T, float scale, bool strided, int nth) {
    graph g(8*(x.size() + gate.size()));
    ggml_tensor * out = ggml_dsv4_hc_pre_gated(g.ctx, hc_stream_tensor(g, x, n_embd, hc, T, strided),
                                               hc_stream_tensor(g, gate, n_embd, hc, T, strided), scale);
    return g.run(out, nth);
}

// The gated form with random gates. The gates the library computes are read out of it a stream at a time (x = 1 in
// that stream and 0 in the others, scale 1: the output is the stream's gate, exactly, on either rule). Every gate
// must be within GATE_ULPS ulp of 1/(1 + exp(-g)); with these gates every output must have exactly the bits of
//     sum = 0; sum = x*gate + sum for every stream; scale*sum
// at every thread count, for contiguous and strided inputs, and with the same streams shifted to other places of
// longer rows (a gate must not depend on where it is in its vector, its piece or its thread's range).
static const double GATE_ULPS = 8.0;

static void test_hc_pre_gated(int64_t n_embd, int64_t hc, int64_t T) {
    const std::string name = format("hc_pre gated n_embd=%lld hc=%lld T=%lld", (long long) n_embd, (long long) hc, (long long) T);
    case_begin(name);

    // 1, 1/3 and 1/4: with three streams the scale is not a power of two
    const float scale = 1.0f/(float) hc;

    std::vector<float> x    = randn(n_embd*hc*T);
    std::vector<float> gate = randn(n_embd*hc*T, 0.0f, 3.0f);
    for (size_t i = 0; i < x.size(); i += 7) {
        x[i] = (i % 2) ? 0.0f : -0.0f;
    }

    // the library's gates
    std::vector<float> w(n_embd*hc*T, -1.0f);
    for (int64_t h = 0; h < hc; h++) {
        std::vector<float> one(n_embd*hc*T, 0.0f);
        for (int64_t t = 0; t < T; t++) {
            std::fill_n(one.begin() + n_embd*(h + hc*t), n_embd, 1.0f);
        }
        const std::vector<float> wh = run_hc_pre_gated(one, gate, n_embd, hc, T, 1.0f, false, 1);
        for (int64_t t = 0; t < T && (int64_t) wh.size() == n_embd*T; t++) {
            std::copy_n(wh.begin() + n_embd*t, n_embd, w.begin() + n_embd*(h + hc*t));
        }
    }
    double max_ulps = 0.0;
    for (size_t e = 0; e < w.size(); e++) {
        const double want = 1.0/(1.0 + exp(-(double) gate[e]));
        const double ulp  = ldexp(1.0, ilogb(std::max(want, (double) std::numeric_limits<float>::min())) - 23);
        max_ulps = std::max(max_ulps, fabs((double) w[e] - want)/ulp);
    }
    check(max_ulps <= GATE_ULPS, name + format(": a gate is %.2f ulp from 1/(1 + exp(-g)) (the bound is %.0f)", max_ulps, GATE_ULPS));
    hc_gate_ulps = std::max(hc_gate_ulps, max_ulps);

    // the rule, with the library's gates
    std::vector<float> ref(n_embd*T);
    for (int64_t t = 0; t < T; t++) {
        for (int64_t i = 0; i < n_embd; i++) {
            float sum = 0.0f;
            for (int64_t h = 0; h < hc; h++) {
                sum = madd(x[i + n_embd*(h + hc*t)], w[i + n_embd*(h + hc*t)], sum);
            }
            ref[i + n_embd*t] = mul_rounded(scale, sum);
        }
    }

    for (int nth : THREADS) {
        for (bool strided : { false, true }) {
            check(same_bits(run_hc_pre_gated(x, gate, n_embd, hc, T, scale, strided, nth), ref),
                  name + format(" strided=%d threads=%d", strided, nth));
        }
    }

    // the same streams shifted by `shift` elements in rows that are `shift + extra` longer: every element sits in
    // another place of its vector, of its piece and of the thread's range
    for (int64_t shift : { 1, 3, 8 }) {
        const int64_t extra = shift == 3 ? 0 : 5;
        const int64_t n2    = n_embd + shift + extra;
        std::vector<float> x2    = randn(n2*hc*T);
        std::vector<float> gate2 = randn(n2*hc*T, 0.0f, 3.0f);
        for (int64_t r = 0; r < hc*T; r++) {
            memcpy(x2.data()    + r*n2 + shift, x.data()    + r*n_embd, n_embd*sizeof(float));
            memcpy(gate2.data() + r*n2 + shift, gate.data() + r*n_embd, n_embd*sizeof(float));
        }
        for (int nth : { 1, 3 }) {
            const std::vector<float> got = run_hc_pre_gated(x2, gate2, n2, hc, T, scale, false, nth);
            bool same = (int64_t) got.size() == n2*T;
            for (int64_t t = 0; same && t < T; t++) {
                same = memcmp(got.data() + t*n2 + shift, ref.data() + t*n_embd, n_embd*sizeof(float)) == 0;
            }
            check(same, name + format(" shifted by %lld in rows of %lld, threads=%d: the bits of the unshifted run",
                                      (long long) shift, (long long) n2, nth));
        }
    }
}

// the gated form with gates whose value is exact on every build: g = 0 gives 0.5, a large g gives 1, a large -g
// gives 0. The products are then exact (x is a small integer), and so is the sum on either rule.
static void test_hc_pre_gates_exact(int64_t n_embd, int64_t hc, int64_t T) {
    const std::string name = format("hc_pre exact gates n_embd=%lld hc=%lld T=%lld", (long long) n_embd, (long long) hc, (long long) T);
    case_begin(name);

    const float inf   = std::numeric_limits<float>::infinity();
    const float gv[]  = { 0.0f, -0.0f, 200.0f, -200.0f, inf, -inf, 1000.0f, -1000.0f };
    const float wv[]  = { 0.5f,  0.5f,   1.0f,    0.0f, 1.0f, 0.0f,   1.0f,     0.0f };
    const float scale = 0.25f;

    std::vector<float> x(n_embd*hc*T), gate(n_embd*hc*T), ref(n_embd*T, 0.0f);
    for (int64_t t = 0; t < T; t++) {
        for (int64_t h = 0; h < hc; h++) {
            for (int64_t i = 0; i < n_embd; i++) {
                const int64_t e = i + n_embd*(h + hc*t);
                const int     k = (int) (rng() % 8);
                x[e]    = (float) ((int) (rng() % 2001) - 1000);
                gate[e] = gv[k];
                ref[i + n_embd*t] += x[e]*wv[k];
            }
        }
    }
    for (auto & v : ref) {
        v = scale*v;
    }

    for (int nth : { 1, 2, 5 }) {
        for (bool strided : { false, true }) {
            check(same_bits(run_hc_pre_gated(x, gate, n_embd, hc, T, scale, strided, nth), ref),
                  name + format(" strided=%d threads=%d", strided, nth));
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// REPEAT, SUM_ROWS

// x [n0, n1, n2, n3] repeated r0, r1, r2, r3 times. With a gap, x is a view of a tensor that has gap more elements in dim 0, one
// more row in dim 1 and one more slice in dim 2
static void test_repeat(ggml_type type, int64_t n0, int64_t n1, int64_t n2, int64_t n3, int64_t r0, int64_t r1, int64_t r2, int64_t r3, int64_t gap) {
    const std::string name = format("repeat %s [%lld, %lld, %lld, %lld] x [%lld, %lld, %lld, %lld] gap=%lld", ggml_type_name(type), (long long) n0, (long long) n1, (long long) n2, (long long) n3,
                                    (long long) r0, (long long) r1, (long long) r2, (long long) r3, (long long) gap);
    case_begin(name);

    const size_t es = ggml_type_size(type);
    const int64_t m0 = n0 + gap, m1 = n1 + (gap > 0), m2 = n2 + (gap > 0);
    std::vector<unsigned char> x(es*m0*m1*m2*n3);
    for (auto & a : x) {
        a = (unsigned char) (rng() >> 11);
    }
    std::vector<unsigned char> y;
    for (int64_t i3 = 0; i3 < n3*r3; i3++) {
        for (int64_t i2 = 0; i2 < n2*r2; i2++) {
            for (int64_t i1 = 0; i1 < n1*r1; i1++) {
                for (int64_t i0 = 0; i0 < n0*r0; i0++) {
                    const unsigned char * a = x.data() + es*(i0%n0 + m0*(i1%n1 + m1*(i2%n2 + m2*(i3%n3))));
                    y.insert(y.end(), a, a + es);
                }
            }
        }
    }
    std::vector<float> ref((y.size() + sizeof(float) - 1)/sizeof(float), 0.0f);
    memcpy(ref.data(), y.data(), y.size());

    for (int nth : THREADS) {
        graph g(x.size() + 2*y.size());
        ggml_tensor * t = ggml_new_tensor_4d(g.ctx, type, m0, m1, m2, n3);
        memcpy(t->data, x.data(), x.size());
        t = ggml_view_4d(g.ctx, t, n0, n1, n2, n3, t->nb[1], t->nb[2], t->nb[3], 0);
        check(same_bits(g.run(ggml_repeat_4d(g.ctx, t, n0*r0, n1*r1, n2*r2, n3*r3), nth), ref), name + format(" threads=%d", nth));
    }
}

static void test_sum_rows(int64_t n0, int64_t n1, int64_t n2, int64_t n3, int64_t gap) {
    const std::string name = format("sum_rows [%lld, %lld, %lld, %lld] gap=%lld", (long long) n0, (long long) n1, (long long) n2, (long long) n3, (long long) gap);
    case_begin(name);

    // terms of very different sizes: the last bits show the order and the precision
    const int64_t m0 = n0 + gap, m1 = n1 + (gap > 0), m2 = n2 + (gap > 0);
    std::vector<float> x = randn(m0*m1*m2*n3);
    for (size_t i = 0; i < x.size(); i += 7) {
        x[i] *= 1e7f;
    }
    auto run = [&](int nth) {
        graph g(4*x.size());
        ggml_tensor * t = g.tensor(x, m0, m1, m2, n3);
        t = ggml_view_4d(g.ctx, t, n0, n1, n2, n3, t->nb[1], t->nb[2], t->nb[3], 0);
        return g.run(ggml_sum_rows(g.ctx, t), nth);
    };
#if defined(__APPLE__)
    const std::vector<float> ref = run(1);
#else
    std::vector<float> ref(n1*n2*n3);
    for (size_t r = 0; r < ref.size(); r++) {
        const float * a = x.data() + m0*(r%n1 + m1*(r/n1%n2 + m2*(r/(n1*n2))));
        double sum = 0.0;
        for (int64_t i = 0; i < n0; i++) {
            sum += (double) a[i];
        }
        ref[r] = (float) sum;
    }
#endif
    for (int nth : THREADS) {
        check(same_bits(run(nth), ref), name + format(" threads=%d", nth));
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
// RMS_NORM

// Two elements of a row are set so that the mean of its squares lies next to the middle between two floats: the last bits
// of the sum decide which one it is, and they depend on the order of the additions.
static void rms_norm_tie(std::vector<float> & x, int64_t r, int64_t n0) {
    float * xr = x.data() + r*n0;
    xr[r % n0]          = 0.0f;
    xr[(r + n0/2) % n0] = 0.0f;
    double sum = 0.0;
    for (int64_t i = 0; i < n0; i++) {
        sum += (double) (xr[i] * xr[i]);
    }
    const float m0 = (float) (sum/n0*1.001);
    const float m1 = nextafterf(m0, INFINITY);
    const double target = ((double) m0 + (double) m1)/2*n0;
    for (int64_t i : { r % n0, (r + n0/2) % n0 }) {
        // the largest float whose square, in single precision, is not above what is missing
        const double miss = target - sum;
        float v = (float) sqrt(miss);
        while ((double) (v*v) > miss) {
            v = nextafterf(v, 0.0f);
        }
        xr[i] = v;
        sum += (double) (v*v);
    }
}

// mode 0: rms_norm; 1: rms_norm in place; 2: rms_norm * w with w [n0, n1]; 3: w * rms_norm with w of the full shape;
// 4: rms_norm * w, both in the memory of the input (where the graph allocator puts them if nothing else reads it)
// tie: rows whose mean is hard to round
static void test_rms_norm(int64_t n0, int64_t n1, int64_t n2, int64_t n3, int mode, bool tie = false) {
    const std::string name = format("rms_norm [%lld, %lld, %lld, %lld] mode=%d%s",
                                    (long long) n0, (long long) n1, (long long) n2, (long long) n3, mode, tie ? " tie" : "");
    case_begin(name);

    const float eps = 1e-6f;

    std::vector<float> x = randn(n0*n1*n2*n3, 0.1f, 2.0f);
    std::vector<float> w = randn(mode == 3 ? n0*n1*n2*n3 : n0*n1, 1.0f, 0.5f);

    std::vector<float> ref(x.size());
    for (int64_t r = 0; r < n1*n2*n3; r++) {
        if (tie) {
            rms_norm_tie(x, r, n0);
        }
        const float * xr = x.data() + r*n0;
        double sum = 0.0;
        for (int64_t i = 0; i < n0; i++) {
            sum += (double) (xr[i] * xr[i]);
        }
        const float mean  = sum/n0;
        const float scale = 1.0f/sqrtf(mean + eps);
        const float * wr = mode == 3 ? w.data() + r*n0 : w.data() + (r % n1)*n0;
        for (int64_t i = 0; i < n0; i++) {
            float v = xr[i] * scale;
            if (mode >= 2) {
                v = v * wr[i];
            }
            ref[r*n0 + i] = v;
        }
    }

    for (int nth : THREADS) {
        graph g(8*(x.size() + w.size()));
        ggml_tensor * xt = g.tensor(x, n0, n1, n2, n3);
        ggml_tensor * out;
        if (mode == 0) {
            out = ggml_rms_norm(g.ctx, xt, eps);
        } else if (mode == 1) {
            out = ggml_rms_norm_inplace(g.ctx, xt, eps);
        } else if (mode == 2) {
            out = ggml_mul(g.ctx, ggml_rms_norm(g.ctx, xt, eps), g.tensor(w, n0, n1));
        } else if (mode == 4) {
            ggml_tensor * norm = ggml_rms_norm(g.ctx, xt, eps);
            out = ggml_mul(g.ctx, norm, g.tensor(w, n0, n1));
            norm->data    = xt->data;
            out->data     = xt->data;
            out->view_src = xt;
        } else {
            out = ggml_mul(g.ctx, g.tensor(w, n0, n1, n2, n3), ggml_rms_norm(g.ctx, xt, eps));
        }
        check(same_bits(g.run(out, nth), ref), name + format(" threads=%d", nth));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// GATED_DELTA_NET

struct gdn_case {
    int64_t S, Hk, Hv, T, B;
    bool    kda;
    std::vector<float> q, k, v, g, beta, state;

    // replay of P pending tokens, n_rep[b] of them run
    int64_t P = 0;
    bool    keep = false;
    std::vector<float>   pk, pv, pgb;
    std::vector<int32_t> n_rep;

    // state snapshots in the output (more than one: the deprecated ggml_gated_delta_net)
    int64_t K = 1;

    int64_t g0() const { return kda ? S : 1; }
};

// attn [S, Hv, T, B] then the state output [S, S, Hv, B], in double
static std::vector<double> gdn_reference(const gdn_case & c) {
    const int64_t S = c.S, Hk = c.Hk, Hv = c.Hv, T = c.T, B = c.B, G = c.g0();
    const float scale = 1.0f / sqrtf((float) S);

    std::vector<double> out(S*Hv*T*B + S*S*Hv*B);
    std::vector<double> M(S*S);

    auto token = [&](const float * k_d, const float * v_d, const float * g_d, float beta, const float * q_d, double * attn) {
        for (int64_t j = 0; j < S; j++) {
            double * row = M.data() + j*S;
            double sum = 0.0;
            for (int64_t i = 0; i < S; i++) {
                row[i] *= (double) expf(g_d[c.kda ? i : 0]);
                sum += row[i] * k_d[i];
            }
            const double delta = ((double) v_d[j] - sum) * beta;
            double o = 0.0;
            for (int64_t i = 0; i < S; i++) {
                row[i] += k_d[i] * delta;
                if (q_d) {
                    o += row[i] * q_d[i];
                }
            }
            if (attn) {
                attn[j] = (double) ((float) o * scale);
            }
        }
    };

    for (int64_t b = 0; b < B; b++) {
        for (int64_t h = 0; h < Hv; h++) {
            const int64_t hk = h % Hk;
            for (int64_t e = 0; e < S*S; e++) {
                M[e] = c.state[e + S*S*(h + Hv*b)];
            }
            std::vector<double> kept = M;
            if (c.P > 0) {
                for (int64_t t = 0; t < c.n_rep[b]; t++) {
                    token(c.pk.data() + S*(hk + Hk*(t + c.P*b)), c.pv.data() + S*(h + Hv*(t + c.P*b)),
                          c.pgb.data() + G*(h + Hv*(t + 2*c.P*b)), c.pgb[G*(h + Hv*(c.P + t + 2*c.P*b))], nullptr, nullptr);
                }
                kept = M;
            }
            for (int64_t t = 0; t < T; t++) {
                token(c.k.data() + S*(hk + Hk*(t + T*b)), c.v.data() + S*(h + Hv*(t + T*b)),
                      c.g.data() + G*(h + Hv*(t + T*b)), c.beta[h + Hv*(t + T*b)],
                      c.q.data() + S*(hk + Hk*(t + T*b)), out.data() + S*(h + Hv*(t + T*b)));
            }
            const std::vector<double> & so = c.keep ? kept : M;
            for (int64_t e = 0; e < S*S; e++) {
                out[S*Hv*T*B + e + S*S*(h + Hv*b)] = so[e];
            }
        }
    }

    return out;
}

// the control word of the thread's float operations, without the flags that any of them may set
static unsigned int control_word() {
#if defined(__x86_64__) || defined(_M_X64)
    return _mm_getcsr() & 0xffc0;
#else
    return 0;
#endif
}
static const unsigned int CONTROL_WORD = control_word();  // as the program found it

// words: the control word of every thread in an operation behind the node
static std::vector<float> gdn_run(const gdn_case & c, int nth, std::vector<unsigned int> * words = nullptr) {
    size_t n = c.q.size() + c.k.size() + c.v.size() + c.g.size() + c.beta.size() + 3*c.state.size() + c.pk.size() + c.pv.size() + c.pgb.size();
    graph g(8*n);
    ggml_tensor * q  = g.tensor(c.q, c.S, c.Hk, c.T, c.B);
    ggml_tensor * k  = g.tensor(c.k, c.S, c.Hk, c.T, c.B);
    ggml_tensor * v  = g.tensor(c.v, c.S, c.Hv, c.T, c.B);
    ggml_tensor * gt = g.tensor(c.g, c.g0(), c.Hv, c.T, c.B);
    ggml_tensor * bt = g.tensor(c.beta, 1, c.Hv, c.T, c.B);
    ggml_tensor * st = g.tensor(c.state, c.S, c.S, c.Hv, c.B);
    ggml_tensor * out;
    if (c.P > 0) {
        ggml_tensor * pk  = g.tensor(c.pk,  c.S,    c.Hk, c.P,   c.B);
        ggml_tensor * pv  = g.tensor(c.pv,  c.S,    c.Hv, c.P,   c.B);
        ggml_tensor * pgb = g.tensor(c.pgb, c.g0(), c.Hv, 2*c.P, c.B);
        ggml_tensor * nr  = ggml_new_tensor_1d(g.ctx, GGML_TYPE_I32, c.B);
        memcpy(nr->data, c.n_rep.data(), c.B*sizeof(int32_t));
        out = ggml_gated_delta_net_ext(g.ctx, q, k, v, gt, bt, st, pk, pv, pgb, nr, c.keep);
    } else if (c.K > 1) {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable: 4996)
#else
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
        out = ggml_gated_delta_net(g.ctx, q, k, v, gt, bt, st, c.K);
#if defined(_MSC_VER)
#pragma warning(pop)
#else
#pragma GCC diagnostic pop
#endif
    } else {
        out = ggml_gated_delta_net_ext(g.ctx, q, k, v, gt, bt, st, nullptr, nullptr, nullptr, nullptr, false);
    }
    if (words != nullptr) {
        words->assign(more_threads ? nth : limit_threads(nth), ~0u);
        out = ggml_map_custom1_inplace(g.ctx, out, [](ggml_tensor *, const ggml_tensor *, int ith, int, void * data) {
            (*(std::vector<unsigned int> *) data)[ith] = control_word();
        }, GGML_N_TASKS_MAX, words);
    }
    // with fewer tokens than snapshots the older snapshots are not written
    return g.run(out, nth, c.K > 1);
}

// exact: every value and every partial sum is a small dyadic number
static gdn_case gdn_make(int64_t S, int64_t Hk, int64_t Hv, int64_t T, int64_t B, bool kda, int64_t P, bool keep, bool exact) {
    gdn_case c;
    c.S = S; c.Hk = Hk; c.Hv = Hv; c.T = T; c.B = B; c.kda = kda; c.P = P; c.keep = keep;
    const int64_t G = c.g0();

    auto ints = [&](int64_t n, int lim) {
        std::vector<float> v(n);
        for (auto & x : v) {
            x = (float) ((int) (rng() % (2*lim + 1)) - lim);
        }
        return v;
    };
    // a key per (head, token): one-hot of either sign, or of unit norm
    auto keys = [&](int64_t n_vec) {
        std::vector<float> v(n_vec*S, 0.0f);
        for (int64_t e = 0; e < n_vec; e++) {
            if (exact) {
                const int64_t at = rng() % S;
                v[e*S + at] = (rng() % 2) ? 1.0f : -1.0f;
            } else {
                double nrm = 0.0;
                for (int64_t i = 0; i < S; i++) {
                    v[e*S + i] = rand_bell();
                    nrm += (double) v[e*S + i]*v[e*S + i];
                }
                for (int64_t i = 0; i < S; i++) {
                    v[e*S + i] = (float) (v[e*S + i]/sqrt(nrm));
                }
            }
        }
        return v;
    };
    auto gates = [&](int64_t n) {
        std::vector<float> v(n);
        for (auto & x : v) {
            if (exact) {
                x = (rng() % 4 == 0) ? -std::numeric_limits<float>::infinity() : 0.0f;
            } else {
                x = -0.5f*(float) (rng() % 1000)/1000.0f;
            }
        }
        return v;
    };
    auto betas = [&](int64_t n) {
        std::vector<float> v(n);
        for (auto & x : v) {
            if (exact) {
                const float b[3] = { 1.0f, 0.5f, 0.25f };
                x = b[rng() % 3];
            } else {
                x = 0.1f + 0.8f*(float) (rng() % 1000)/1000.0f;
            }
        }
        return v;
    };

    c.q     = exact ? ints(S*Hk*T*B, 2) : keys(Hk*T*B);
    c.k     = keys(Hk*T*B);
    c.v     = exact ? ints(S*Hv*T*B, 4) : randn(S*Hv*T*B);
    c.g     = gates(G*Hv*T*B);
    c.beta  = betas(Hv*T*B);
    c.state = exact ? ints(S*S*Hv*B, 3) : randn(S*S*Hv*B, 0.0f, 0.2f);
    if (P > 0) {
        c.pk = keys(Hk*P*B);
        c.pv = exact ? ints(S*Hv*P*B, 4) : randn(S*Hv*P*B);
        // the gates of the P tokens, then their betas in element 0
        c.pgb.assign(G*Hv*2*P*B, 0.0f);
        for (int64_t b = 0; b < B; b++) {
            std::vector<float> gg = gates(G*Hv*P);
            std::vector<float> bb = betas(Hv*P);
            for (int64_t e = 0; e < G*Hv*P; e++) {
                c.pgb[e + G*Hv*2*P*b] = gg[e];
            }
            for (int64_t e = 0; e < Hv*P; e++) {
                c.pgb[G*(e + Hv*P) + G*Hv*2*P*b] = bb[e];
            }
        }
        // all of them in the first sequence, none in the second, any number in the others
        c.n_rep.resize(B);
        for (int64_t b = 0; b < B; b++) {
            c.n_rep[b] = (int32_t) (b == 0 ? P : b == 1 ? 0 : rng() % (P + 1));
        }
    }

    return c;
}

static std::string gdn_name(const gdn_case & c, const char * kind) {
    char what[256];
    snprintf(what, sizeof(what), "gated_delta_net %s S=%lld Hk=%lld Hv=%lld T=%lld B=%lld kda=%d P=%lld keep=%d",
             kind, (long long) c.S, (long long) c.Hk, (long long) c.Hv, (long long) c.T, (long long) c.B, c.kda, (long long) c.P, c.keep);
    return what;
}

static void test_gdn_exact(int64_t S, int64_t Hk, int64_t Hv, int64_t T, int64_t B, bool kda, int64_t P, bool keep) {
    const gdn_case c = gdn_make(S, Hk, Hv, T, B, kda, P, keep, true);
    case_begin(gdn_name(c, "exact"));
    const std::vector<double> refd = gdn_reference(c);
    std::vector<float> ref(refd.size());
    bool exact = true;
    for (size_t i = 0; i < refd.size(); i++) {
        ref[i] = (float) refd[i];
        exact = exact && (double) ref[i] == refd[i];
    }
    check(exact, gdn_name(c, "exact (the reference itself is not exact)"));
    for (int nth : THREADS) {
        check(same_bits(gdn_run(c, nth), ref), gdn_name(c, "exact") + " threads=" + std::to_string(nth));
    }
}

// tokens [t0, t1) of a case as a case of their own, from a given state
static gdn_case gdn_slice(const gdn_case & c, int64_t t0, int64_t t1, const std::vector<float> & state) {
    gdn_case s;
    s.S = c.S; s.Hk = c.Hk; s.Hv = c.Hv; s.T = t1 - t0; s.B = c.B; s.kda = c.kda;
    const int64_t G = c.g0();
    auto cut = [&](const std::vector<float> & v, int64_t per_tok) {
        std::vector<float> r;
        for (int64_t b = 0; b < c.B; b++) {
            r.insert(r.end(), v.begin() + per_tok*(t0 + c.T*b), v.begin() + per_tok*(t1 + c.T*b));
        }
        return r;
    };
    s.q = cut(c.q, c.S*c.Hk);
    s.k = cut(c.k, c.S*c.Hk);
    s.v = cut(c.v, c.S*c.Hv);
    s.g = cut(c.g, G*c.Hv);
    s.beta = cut(c.beta, c.Hv);
    s.state = state;
    return s;
}

static void test_gdn_random(int64_t S, int64_t Hk, int64_t Hv, int64_t T, int64_t B, bool kda) {
    const gdn_case c = gdn_make(S, Hk, Hv, T, B, kda, 0, false, false);
    case_begin(gdn_name(c, "random"));
    const int64_t n_attn  = S*Hv*T*B;
    const int64_t n_state = S*S*Hv*B;

    const std::vector<float> out1 = gdn_run(c, 1);

    // against the double reference
    {
        const std::vector<double> ref = gdn_reference(c);
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < ref.size(); i++) {
            num += (out1[i] - ref[i])*(out1[i] - ref[i]);
            den += ref[i]*ref[i];
        }
        check(num/den < 1e-9, gdn_name(c, "random, NMSE against the double reference"));
    }

    // the thread count
    for (int nth : THREADS) {
        check(same_bits(gdn_run(c, nth), out1), gdn_name(c, "random, bits against one thread") + " threads=" + std::to_string(nth));
    }

    if (T < 2) {
        return;
    }

    // the tokens split over two nodes: [0, T1) then [T1, T) from the state the first node returns
    for (int64_t T1 = 1; T1 < T; T1 += (T > 4 ? T/2 : 1)) {
        const std::vector<float> a = gdn_run(gdn_slice(c, 0, T1, c.state), 3);
        const std::vector<float> state_a(a.begin() + S*Hv*T1*B, a.end());
        const std::vector<float> b = gdn_run(gdn_slice(c, T1, T, state_a), 2);

        std::vector<float> joined(n_attn + n_state);
        for (int64_t bb = 0; bb < B; bb++) {
            memcpy(joined.data() + S*Hv*T*bb,              a.data() + S*Hv*T1*bb,       S*Hv*T1*sizeof(float));
            memcpy(joined.data() + S*Hv*(T1 + T*bb),       b.data() + S*Hv*(T - T1)*bb, S*Hv*(T - T1)*sizeof(float));
        }
        memcpy(joined.data() + n_attn, b.data() + S*Hv*(T - T1)*B, n_state*sizeof(float));
        check(same_bits(joined, out1), gdn_name(c, "random, bits of a split at token") + " " + std::to_string(T1));

        // the first T1 tokens as a replay before the others: the outputs of the others and the final state (keep
        // off) or the state after the replay (keep on)
        for (bool keep : { false, true }) {
            gdn_case r = gdn_slice(c, T1, T, c.state);
            const int64_t G = c.g0();
            r.P = T1;
            r.keep = keep;
            r.n_rep.assign(B, (int32_t) T1);
            r.pk.resize(S*Hk*T1*B);
            r.pv.resize(S*Hv*T1*B);
            r.pgb.assign(G*Hv*2*T1*B, 0.0f);
            for (int64_t bb = 0; bb < B; bb++) {
                memcpy(r.pk.data() + S*Hk*T1*bb, c.k.data() + S*Hk*T*bb, S*Hk*T1*sizeof(float));
                memcpy(r.pv.data() + S*Hv*T1*bb, c.v.data() + S*Hv*T*bb, S*Hv*T1*sizeof(float));
                memcpy(r.pgb.data() + G*Hv*2*T1*bb, c.g.data() + G*Hv*T*bb, G*Hv*T1*sizeof(float));
                for (int64_t e = 0; e < Hv*T1; e++) {
                    r.pgb[G*(e + Hv*T1) + G*Hv*2*T1*bb] = c.beta[e + Hv*T*bb];
                }
            }
            const std::vector<float> ro = gdn_run(r, 5);
            std::vector<float> want(S*Hv*(T - T1)*B + n_state);
            memcpy(want.data(), b.data(), S*Hv*(T - T1)*B*sizeof(float));
            if (keep) {
                memcpy(want.data() + S*Hv*(T - T1)*B, state_a.data(), n_state*sizeof(float));
            } else {
                memcpy(want.data() + S*Hv*(T - T1)*B, out1.data() + n_attn, n_state*sizeof(float));
            }
            check(same_bits(ro, want), gdn_name(c, "random, bits of a replay of the first tokens") + " n=" + std::to_string(T1) + " keep=" + std::to_string(keep));
        }
    }
}

// The tokens of a case one node at a time (blocks of one token), each from the state the node before returned:
// the outputs and the final state must be those of the node that runs them all
static void test_gdn_token_by_token(int64_t S, int64_t Hk, int64_t Hv, int64_t T, int64_t B, bool kda) {
    const gdn_case c = gdn_make(S, Hk, Hv, T, B, kda, 0, false, false);
    case_begin(gdn_name(c, "token by token"));

    const int64_t n_attn  = S*Hv*T*B;
    const int64_t n_state = S*S*Hv*B;

    std::vector<float> state = c.state;
    std::vector<float> joined(n_attn + n_state);
    for (int64_t t = 0; t < T; t++) {
        const std::vector<float> o = gdn_run(gdn_slice(c, t, t + 1, state), 1 + (int) (t % 3));
        for (int64_t bb = 0; bb < B; bb++) {
            memcpy(joined.data() + S*Hv*(t + T*bb), o.data() + S*Hv*bb, S*Hv*sizeof(float));
        }
        state.assign(o.begin() + S*Hv*B, o.end());
    }
    memcpy(joined.data() + n_attn, state.data(), n_state*sizeof(float));

    for (int nth : { 1, 4 }) {
        check(same_bits(gdn_run(c, nth), joined), gdn_name(c, "token by token, bits of one node") + " threads=" + std::to_string(nth));
    }

    // all the tokens but the last as a replay (no outputs), then the last
    if (T > 1) {
        gdn_case r = gdn_slice(c, T - 1, T, c.state);
        const int64_t G  = c.g0();
        const int64_t T1 = T - 1;
        r.P = T1;
        r.n_rep.assign(B, (int32_t) T1);
        r.pk.resize(S*Hk*T1*B);
        r.pv.resize(S*Hv*T1*B);
        r.pgb.assign(G*Hv*2*T1*B, 0.0f);
        for (int64_t bb = 0; bb < B; bb++) {
            memcpy(r.pk.data() + S*Hk*T1*bb, c.k.data() + S*Hk*T*bb, S*Hk*T1*sizeof(float));
            memcpy(r.pv.data() + S*Hv*T1*bb, c.v.data() + S*Hv*T*bb, S*Hv*T1*sizeof(float));
            memcpy(r.pgb.data() + G*Hv*2*T1*bb, c.g.data() + G*Hv*T*bb, G*Hv*T1*sizeof(float));
            for (int64_t e = 0; e < Hv*T1; e++) {
                r.pgb[G*(e + Hv*T1) + G*Hv*2*T1*bb] = c.beta[e + Hv*T*bb];
            }
        }
        std::vector<float> want(S*Hv*B + n_state);
        for (int64_t bb = 0; bb < B; bb++) {
            memcpy(want.data() + S*Hv*bb, joined.data() + S*Hv*(T1 + T*bb), S*Hv*sizeof(float));
        }
        memcpy(want.data() + S*Hv*B, state.data(), n_state*sizeof(float));
        check(same_bits(gdn_run(r, 3), want), gdn_name(c, "token by token, bits of a replay of all but the last"));
    }
}

// heads that forget quickly
static void test_gdn_forgetful(int64_t S, int64_t Hk, int64_t Hv, int64_t T, int64_t B, bool kda, bool from_zero) {
    gdn_case c = gdn_make(S, Hk, Hv, T, B, kda, 0, false, false);
    case_begin(gdn_name(c, from_zero ? "forgetful from zero" : "forgetful"));
    if (from_zero) {
        std::fill(c.state.begin(), c.state.end(), 0.0f);
    }
    const int64_t G = c.g0();
    for (size_t e = 0; e < c.g.size(); e++) {
        const float A = 1.0f + 15.0f*(float) (e/G % Hv)/(float) std::max((int64_t) 1, Hv - 1);
        c.g[e] = -A*log1pf(expf(1.0f + 2.0f*rand_bell()));
    }

    const std::vector<float>  out = gdn_run(c, 1);
    const std::vector<double> ref = gdn_reference(c);
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); i++) {
        num += (out[i] - ref[i])*(out[i] - ref[i]);
        den += ref[i]*ref[i];
    }
    check(num/den < 1e-9, gdn_name(c, "forgetful, NMSE against the double reference"));

    for (int nth : THREADS) {
        check(same_bits(gdn_run(c, nth), out), gdn_name(c, "forgetful, bits against one thread") + " threads=" + std::to_string(nth));
    }

    // the last token from the state of the others
    const std::vector<float> a = gdn_run(gdn_slice(c, 0, T - 1, c.state), 3);
    const std::vector<float> b = gdn_run(gdn_slice(c, T - 1, T, std::vector<float>(a.begin() + S*Hv*(T - 1)*B, a.end())), 2);
    check(same_bits(std::vector<float>(b.begin() + S*Hv*B, b.end()), std::vector<float>(out.begin() + S*Hv*T*B, out.end())), gdn_name(c, "forgetful, bits of the last token by itself"));
}

#if defined(__x86_64__) || defined(_M_X64)
// denormal numbers as operands and as results count as zero
static void test_gdn_denormal(int64_t S, int64_t T, bool kda) {
    const int64_t Hv   = 4;
    const float   tiny = std::numeric_limits<float>::min()/8;
    const auto fill = [](std::vector<float> & v, float x) { std::fill(v.begin(), v.end(), x); };
    gdn_case c = gdn_make(S, 2, Hv, T, 1, kda, 0, false, false);
    case_begin(gdn_name(c, "denormal"));

    for (int form = 0; form < 4; form++) {
        const char * what[] = { "a denormal state", "a state that becomes denormal", "a denormal query", "a denormal addition to a state of zeros" };
        fill(c.q,     form == 2 ? tiny : 1.0f);
        fill(c.k,     form == 3 ? 1e-20f : 0.0f);
        fill(c.v,     form == 3 ? 1e-19f : 0.0f);
        fill(c.g,     form == 1 ? -20.0f/(float) T : 0.0f);
        fill(c.state, form == 0 ? tiny : form == 1 ? 1e-30f : form == 2 ? 1e5f : 0.0f);
        for (int nth : { 1, 3 }) {
            const std::vector<float> out = gdn_run(c, nth);
            // the outputs with a denormal query, else the new state
            const auto from = out.begin() + (form == 2 ? 0 : S*Hv*T);
            const auto to   = form == 2 ? out.begin() + S*Hv*T : out.end();
            check(std::all_of(from, to, [](float x) { return x == 0.0f; }), gdn_name(c, "denormal, ") + what[form] + " threads=" + std::to_string(nth));
        }
    }
}
#endif

// every thread has the control word that the program started with, in the operation behind the node and after the graph
static void test_gdn_control_word(int64_t T) {
    const gdn_case c = gdn_make(64, 2, 4, T, 1, false, 0, false, false);
    case_begin(gdn_name(c, "control word"));
    for (int nth : THREADS) {
        std::vector<unsigned int> words;
        gdn_run(c, nth, &words);
        check(std::all_of(words.begin(), words.end(), [](unsigned int w) { return w == CONTROL_WORD; }), gdn_name(c, "control word behind the node") + " threads=" + std::to_string(nth));
        check(control_word() == CONTROL_WORD, gdn_name(c, "control word after the graph") + " threads=" + std::to_string(nth));
    }
}

// K state snapshots: snapshot s is the state s tokens back, the final state of a node that runs the first T - s tokens
static void test_gdn_snapshots(int64_t S, int64_t Hk, int64_t Hv, int64_t T, int64_t B, bool kda, int64_t K) {
    gdn_case c = gdn_make(S, Hk, Hv, T, B, kda, 0, false, false);
    case_begin(gdn_name(c, "snapshots") + format(" K=%lld", (long long) K));

    const int64_t n_attn  = S*Hv*T*B;
    const int64_t n_state = S*S*Hv*B;

    const std::vector<float> one = gdn_run(c, 1);

    std::vector<std::vector<float>> back;
    for (int64_t s = 1; s < std::min(K, T); s++) {
        const std::vector<float> part = gdn_run(gdn_slice(c, 0, T - s, c.state), 2);
        back.emplace_back(part.begin() + S*Hv*(T - s)*B, part.end());
    }

    c.K = K;
    for (int nth : { 1, 3, 8 }) {
        const std::vector<float> out = gdn_run(c, nth);
        bool ok = (int64_t) out.size() == n_attn + K*n_state && memcmp(out.data(), one.data(), (n_attn + n_state)*sizeof(float)) == 0;
        for (size_t s = 1; ok && s <= back.size(); s++) {
            ok = memcmp(out.data() + n_attn + s*n_state, back[s - 1].data(), n_state*sizeof(float)) == 0;
        }
        check(ok, gdn_name(c, "snapshots, bits against nodes that keep one") + format(" K=%lld threads=%d", (long long) K, nth));
    }
}

// The threads take whole heads, or halves and quarters of a head's rows: the bits are those of one thread, which takes whole heads.
// The last rows of most heads are zeros, so some parts are zeros from their first row on and some from a later one.
static void test_gdn_parts(int64_t S, int64_t Hk, int64_t Hv, int64_t T, int64_t B, bool kda, int64_t P, bool keep, int64_t K) {
    gdn_case c = gdn_make(S, Hk, Hv, T, B, kda, P, keep, false);
    c.K = K;
    case_begin(gdn_name(c, "parts") + format(" K=%lld", (long long) K));

    const auto rows = [&](int64_t e) { return S - (e % 6)*(S/5); }; // of head e
    for (std::vector<float> * v : { &c.v, &c.pv }) {
        for (size_t i = 0; i < v->size(); i++) {
            const int64_t T1 = v == &c.v ? T : P;
            const int64_t h  = (int64_t) i/S % Hv;
            const int64_t b  = (int64_t) i/(S*Hv*T1);
            if ((int64_t) i % S >= rows(h + Hv*b)) {
                (*v)[i] = 0.0f;
            }
        }
    }
    for (size_t i = 0; i < c.state.size(); i++) {
        if ((int64_t) i/S % S >= rows((int64_t) i/(S*S))) {
            c.state[i] = 0.0f;
        }
    }

    const std::vector<float> one = gdn_run(c, 1);
    for (int nth : { 2, 3, 5, 6, 7, 10, 12, 23 }) {
        check(same_bits(gdn_run(c, nth), one), gdn_name(c, "parts, bits against one thread") + format(" K=%lld threads=%d", (long long) K, nth));
    }
}

// the largest distance of a gate per channel of GATED_DELTA_NET from exp(g), in ulp
static double gdn_gate_ulps = 0.0;

// The gate per channel is exp(g) with the build's exp (a vector exp where there is one), so its last bits are the
// build's. The gates are read out of the library: with keys and values of zero and a state of ones, a token leaves
// its gates in every row of the state. Eight gate values repeat along a row, shifted from head to head. Each must
// be within GDN_GATE_ULPS ulp of exp(g), exactly 1 for g = 0 and exactly 0 for g = -inf, and have the same bits at
// every place of a row, in rows of every length (whole vector steps or not, shorter than a vector: the two forms of
// the op and the end of a row), in every head and at every thread count.
static const double GDN_GATE_ULPS = 4.0;

static void test_gdn_gates() {
    static const float base[8] = { 0.0f, -std::numeric_limits<float>::infinity(), -0.3125f, -1.7f, -10.25f, 0.4f, -60.5f, 2.75f };
    case_begin("gated_delta_net gates");
    std::vector<float> first;
    for (int64_t S : { 128, 5, 16, 24, 32, 64, 100, 129, 131, 256 }) {
        const int64_t Hv = 3;
        gdn_case c;
        c.S = S; c.Hk = 1; c.Hv = Hv; c.T = 1; c.B = 1; c.kda = true;
        c.q.assign(S, 0.0f);
        c.k.assign(S, 0.0f);
        c.v.assign(S*Hv, 0.0f);
        c.beta.assign(Hv, 1.0f);
        c.state.assign(S*S*Hv, 1.0f);
        c.g.resize(S*Hv);
        for (int64_t h = 0; h < Hv; h++) {
            for (int64_t i = 0; i < S; i++) {
                c.g[i + S*h] = base[(i + 3*h) % 8];
            }
        }
        const std::string name = format("gated_delta_net gates S=%lld", (long long) S);
        for (int nth : THREADS) {
            const std::vector<float> out = gdn_run(c, nth);
            if ((int64_t) out.size() != S*Hv + S*S*Hv) {
                check(false, name + ": the size of the output");
                continue;
            }
            // the outputs of the token [S, Hv], then the state [S, S, Hv]
            const float * st = out.data() + S*Hv;
            if (first.empty()) {
                first.assign(st, st + 8);
                check(first[0] == 1.0f, name + ": exp(0) is 1");
                check(first[1] == 0.0f, name + ": exp(-inf) is 0");
                double max_ulps = 0.0;
                for (int e = 2; e < 8; e++) {
                    const double want = exp((double) base[e]);
                    const double ulp  = ldexp(1.0, ilogb(want) - 23);
                    max_ulps = std::max(max_ulps, fabs((double) first[e] - want)/ulp);
                }
                check(max_ulps <= GDN_GATE_ULPS, name + format(": a gate is %.2f ulp from exp(g) (the bound is %.0f)", max_ulps, GDN_GATE_ULPS));
                gdn_gate_ulps = std::max(gdn_gate_ulps, max_ulps);
            }
            bool same = true;
            for (int64_t h = 0; h < Hv; h++) {
                for (int64_t j = 0; j < S; j++) {
                    for (int64_t i = 0; i < S; i++) {
                        same = same && memcmp(st + i + S*(j + S*h), &first[(i + 3*h) % 8], sizeof(float)) == 0;
                    }
                }
            }
            check(same, name + format(": a gate has the same bits at every place threads=%d", nth));
        }
    }
}

// The case with one more element in every row and column of the state and in every vector, all of them zero. The
// larger head size is no whole number of vector steps, so it runs through the vector functions, which add the
// product of the last element after the sum of the others: no sum changes. The state must have the same bits, and
// so must the attention scores once the scale 1/sqrt(S) is taken out of them (exact for S a power of 4).
static void test_gdn_padded(int64_t S, int64_t Hk, int64_t Hv, int64_t T, int64_t B, bool kda) {
    const gdn_case c = gdn_make(S, Hk, Hv, T, B, kda, 0, false, false);
    case_begin(gdn_name(c, "padded"));

    const int64_t S1 = S + 1;

    // n vectors of S elements as vectors of S1
    auto pad = [&](const std::vector<float> & v, int64_t n) {
        std::vector<float> r(n*S1, 0.0f);
        for (int64_t e = 0; e < n; e++) {
            memcpy(r.data() + e*S1, v.data() + e*S, S*sizeof(float));
        }
        return r;
    };

    gdn_case p;
    p.S = S1; p.Hk = Hk; p.Hv = Hv; p.T = T; p.B = B; p.kda = kda;
    p.q     = pad(c.q, Hk*T*B);
    p.k     = pad(c.k, Hk*T*B);
    p.v     = pad(c.v, Hv*T*B);
    p.g     = kda ? pad(c.g, Hv*T*B) : c.g;
    p.beta  = c.beta;
    p.state = pad(c.state, S*Hv*B);
    p.state.resize(S1*S1*Hv*B, 0.0f);
    // the rows of a head are S1 apart now: move them, from the last head down
    for (int64_t e = Hv*B - 1; e >= 0; e--) {
        memmove(p.state.data() + e*S1*S1, p.state.data() + e*S*S1, S*S1*sizeof(float));
        memset(p.state.data() + e*S1*S1 + S*S1, 0, S1*sizeof(float));
    }

    const float scale  = 1.0f / sqrtf((float) S);
    const float scale1 = 1.0f / sqrtf((float) S1);
    GGML_ASSERT(scale*scale*(float) S == 1.0f);

    for (int nth : { 1, 4 }) {
        const std::vector<float> a = gdn_run(c, nth);
        const std::vector<float> b = gdn_run(p, nth);

        bool attn_ok = true, state_ok = true, zero_ok = true;
        for (int64_t e = 0; e < Hv*T*B; e++) {
            for (int64_t j = 0; j < S; j++) {
                const float want = mul_rounded(a[e*S + j]/scale, scale1);
                attn_ok = attn_ok && memcmp(&b[e*S1 + j], &want, sizeof(float)) == 0;
            }
            zero_ok = zero_ok && b[e*S1 + S] == 0.0f;
        }
        const float * sa = a.data() + S*Hv*T*B;
        const float * sb = b.data() + S1*Hv*T*B;
        for (int64_t e = 0; e < Hv*B; e++) {
            for (int64_t j = 0; j < S1; j++) {
                if (j < S) {
                    state_ok = state_ok && memcmp(sb + e*S1*S1 + j*S1, sa + e*S*S + j*S, S*sizeof(float)) == 0;
                }
                for (int64_t i = (j < S ? S : 0); i < S1; i++) {
                    zero_ok = zero_ok && sb[e*S1*S1 + j*S1 + i] == 0.0f;
                }
            }
        }
        check(attn_ok,  gdn_name(c, "padded, bits of the attention scores") + format(" threads=%d", nth));
        check(state_ok, gdn_name(c, "padded, bits of the state") + format(" threads=%d", nth));
        check(zero_ok,  gdn_name(c, "padded, the padding stays zero") + format(" threads=%d", nth));
    }
}

// The case with the rows of the state, and the values with them, in reverse order. The outputs of a run are put into the order of the case
static std::vector<float> gdn_run_reversed(const gdn_case & c, int nth) {
    // blocks of n values, S blocks after another in reverse order
    auto reversed = [&](std::vector<float> v, int64_t n, int64_t from = 0) {
        for (int64_t e = from; e < (int64_t) v.size(); e += c.S*n) {
            for (int64_t j = 0; j < c.S/2; j++) {
                std::swap_ranges(v.begin() + e + j*n, v.begin() + e + (j + 1)*n, v.begin() + e + (c.S - 1 - j)*n);
            }
        }
        return v;
    };
    gdn_case r = c;
    r.v     = reversed(c.v,     1);
    r.pv    = reversed(c.pv,    1);
    r.state = reversed(c.state, c.S);

    const std::vector<float> o = gdn_run(r, nth);
    const int64_t n_attn = c.S*c.Hv*c.T*c.B;
    std::vector<float> attn(o.begin(), o.begin() + n_attn);
    std::vector<float> back = reversed(attn, 1);
    const std::vector<float> state = reversed(o, c.S, n_attn);
    back.insert(back.end(), state.begin() + n_attn, state.end());
    return back;
}

// the last Z rows of the state are zeros and have the values 0
static void test_gdn_zero_rows(int64_t S, int64_t T, bool kda, int64_t P, bool keep, int64_t Z, const std::string & kind) {
    const int64_t Hk = 2, Hv = 4, B = 2;
    const float   inf = std::numeric_limits<float>::infinity();
    const float   nan = std::numeric_limits<float>::quiet_NaN();

    gdn_case c = gdn_make(S, Hk, Hv, T, B, kda, P, keep, false);
    const std::string name = gdn_name(c, "zero rows") + format(" Z=%lld ", (long long) Z) + kind;
    case_begin(name);

    for (std::vector<float> * v : { &c.v, &c.pv }) {
        for (size_t i = 0; i < v->size(); i++) {
            if ((int64_t) i % S >= S - Z) {
                (*v)[i] = kind == "minus" && rng() % 2 ? -0.0f : 0.0f;
            }
        }
    }
    for (size_t i = 0; i < c.state.size(); i++) {
        if ((int64_t) i/S % S >= S - Z) {
            c.state[i] = 0.0f;
        }
    }
    // the other cases have something in the second head of the first sequence and in the last head of the second one
    for (int64_t e : { (int64_t) 1, 2*Hv - 1 }) {
        const int64_t b = e/Hv;
        const int64_t h = e%Hv;
        const int64_t t = T/2;
        const int64_t j = S - 1 - (Z - 1)/2;
        const size_t  i = S/3;
        if (kind == "state-minus") {
            // a key below zero in every token keeps the sign: -0 + k*(+0)
            c.state[i + S*(j + S*e)] = -0.0f;
            for (int64_t u = 0; u < T; u++) {
                float & k = c.k[i + S*(h%Hk + Hk*(u + T*b))];
                k = -fabsf(k);
            }
            for (int64_t u = 0; u < P; u++) {
                float & k = c.pk[i + S*(h%Hk + Hk*(u + P*b))];
                k = -fabsf(k);
            }
        } else if (kind == "state-tiny") {
            c.state[i + S*(j + S*e)] = std::numeric_limits<float>::denorm_min();
        } else if (kind == "late") {
            c.v[j + S*(h + Hv*(t + T*b))] = 1.0f;
        } else if (kind == "inf-k") {
            c.k[i + S*(h%Hk + Hk*(t + T*b))] = inf;
        } else if (kind == "nan-q") {
            c.q[i + S*(h%Hk + Hk*(t + T*b))] = nan;
        } else if (kind == "inf-gate") {
            c.g[(kda ? i : 0) + c.g0()*(h + Hv*(t + T*b))] = 100.0f;
        } else if (kind == "nan-gate") {
            c.g[(kda ? i : 0) + c.g0()*(h + Hv*(t + T*b))] = nan;
        } else if (kind == "inf-beta") {
            c.beta[h + Hv*(t + T*b)] = -inf;
        }
    }

    for (int nth : { 1, 4 }) {
        const std::vector<float> out = gdn_run(c, nth);
        check(same_bits(out, gdn_run_reversed(c, nth)), name + format(", bits of the reverse order, threads=%d", nth));

        if (kind == "zero" || kind == "minus") {
            bool ok = true;
            for (int64_t e = 0; e < (int64_t) out.size(); e++) {
                const int64_t j = e < S*Hv*T*B ? e % S : (e - S*Hv*T*B)/S % S;
                const float zero = 0.0f;
                ok = ok && (j < S - Z || memcmp(&out[e], &zero, sizeof(float)) == 0);
            }
            check(ok, name + format(", the rows stay zeros, threads=%d", nth));
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// FLASH_ATTN_EXT

// what a case has beside q, k, v and one mask for all heads
enum {
    FA_HEADS = 1,  // a mask for each head, that hides other keys and, for the later half of the queries, adds a value to the scores of the visible ones
    FA_ALIBI = 2,  // max_bias: the mask holds the distances, each head has its slope
    FA_BIAS  = 4,  // bias[bias_idxs[key, query], head, query], which hides one bin from head 0 and every bin from head 1 of some queries
    FA_SINKS = 8,  // a score for each head that adds to the sum of the softmax only
    FA_ROWS  = 16, // kv_rows: the keys are rows of a cache that the sequences share, every seventh one is padding (no row)
    FA_SAME  = 32, // k is also v
    FA_SHARP = 64, // scores of up to thousands: the softmax overflows unless it starts from their maximum
};

struct fa_case {
    int64_t D;      // head size (of q, k and v)
    int64_t H;      // heads of q
    int64_t Hkv;    // heads of k and v (H is a multiple)
    int64_t N;      // queries
    int64_t NKV;    // keys (at least N)
    int64_t B;      // sequences
    bool    f16;    // k and v in half precision
    int     mask;   // 0 none, 1 causal (query i sees the keys up to NKV - N + i), 2 causal with every third key before the diagonal hidden,
                    // 3 each query sees a few blocks of 16 keys and the last ones up to its own, query 2 none at all,
                    // 4 of some stretches of 256 keys it sees two in eleven blocks of 4, of others all or none, the same ones as the
                    // next queries up to a multiple of 4; the last ones and query 2 as in 3
                    // 5 of each 64 keys it sees four that all queries see and two others; the last ones and query 2 as in 3
    float   softcap;
    int     with;   // FA_*

    std::vector<float> q, k, v;

    std::vector<float>   bias  = {}; // [n_bins, H, N*B]
    std::vector<int32_t> bins  = {}; // [NKV, N*B]
    std::vector<float>   sinks = {}; // [H]
    std::vector<int32_t> rows  = {}; // [NKV, B]

    static const int64_t n_bins = 16;

    // k and v: [D, n_rows(), Hkv, n_kv_seq()]
    int64_t n_rows()   const { return with & FA_ROWS ? 2*NKV : NKV; }
    int64_t n_kv_seq() const { return with & FA_ROWS ? 1 : B; }

    std::string name(const char * what) const {
        std::string res = format("flash_attn %s D=%lld H=%lld Hkv=%lld N=%lld NKV=%lld B=%lld kv=%s mask=%d softcap=%g",
                what, (long long) D, (long long) H, (long long) Hkv, (long long) N, (long long) NKV, (long long) B,
                f16 ? "f16" : "f32", mask, (double) softcap);
        const char * names[] = { " heads", " alibi", " bias", " sinks", " rows", " same", " sharp" };
        for (int i = 0; i < 7; i++) {
            res += with & (1 << i) ? names[i] : "";
        }
        return res;
    }

    // the row of k and v that holds a key of a sequence
    int64_t row(int64_t ik, int64_t b) const {
        return with & FA_ROWS ? rows[ik + NKV*b] : ik;
    }

    bool hidden(int64_t ik, int64_t iq, int64_t h, int64_t b) const {
        const int64_t last = NKV - N + iq;
        if (row(ik, b) < 0 || (mask != 0 && ik > last)) {
            return true;
        }
        if ((with & FA_HEADS) && ik < last && (ik + 2*h) % 5 == 0) {
            return true;
        }
        if (mask == 4) {
            const int64_t part = (ik/256 + iq/4) % 4;
            return iq == 2 || (ik < last - 8 && part != 2 && (part == 3 || (ik/4*7 + iq/4*5) % 11 >= 2));
        }
        if (mask == 5) {
            return iq == 2 || (ik < last - 8 && ik % 16 != 5 && ik % 32 != 9 + 2*(iq % 4));
        }
        return (mask == 2 && ik < last && ik % 3 == 1) || (mask == 3 && (iq == 2 || (ik < last - 20 && (ik/16*7 + iq*5) % 11 >= 3)));
    }

    // what the mask adds to the score of a visible key: half precision holds these values
    float added(int64_t ik, int64_t iq, int64_t h) const {
        const int64_t last = NKV - N + iq;
        return with & FA_ALIBI ? (float) (ik - last) : (with & FA_HEADS) && iq >= N/2 ? (float) ((ik*7 + iq*3 + h) % 17 - 8)*0.125f : 0.0f;
    }

    // one scale for every head size, a power of two: the same float on every build
    float scale() const {
        return 0.125f;
    }

    float max_bias() const {
        return with & FA_ALIBI ? 8.0f : 0.0f;
    }

    // the factor of the mask for head h
    double slope(int64_t h) const {
        if (!(with & FA_ALIBI)) {
            return 1.0;
        }
        int64_t n = 1;
        while (2*n <= H) {
            n *= 2;
        }
        return h < n ? pow(2.0, -8.0/n*(h + 1)) : pow(2.0, -4.0/n*(2*(h - n) + 1));
    }
};

// the queries iq0 .. iq0 + n of every sequence (all of them for n = 0), n_more keys behind the others are hidden from all of them
static std::vector<float> fa_run(const fa_case & c, int nth, int64_t iq0 = 0, int64_t n = 0, int64_t n_more = 0) {
    n = n == 0 ? c.N : n;

    // a mask for each head, or each sequence, or one for all
    const int64_t mh = c.with & FA_HEADS ? c.H : 1;
    const int64_t mb = c.with & (FA_ROWS | FA_BIAS) ? c.B : 1;

    const int64_t n_kv   = c.NKV + n_more;
    const int64_t n_rows = c.n_rows() + (c.with & FA_ROWS ? 0 : n_more);

    graph g((c.D*(n*c.H*c.B*2 + n_rows*c.Hkv*c.n_kv_seq()*2) + (c.n_bins*c.H + n_kv)*n*c.B + n_kv*c.B)*sizeof(float) + n_kv*n*mh*mb*sizeof(ggml_fp16_t));

    // some rows of a tensor with N of them
    auto rows_of = [&](const std::vector<float> & x, int64_t len, int64_t n_rep, int64_t n_rep2) {
        std::vector<float> res;
        for (int64_t i = 0; i < n_rep*n_rep2; i++) {
            res.insert(res.end(), x.begin() + len*(iq0 + c.N*i), x.begin() + len*(iq0 + n + c.N*i));
        }
        return res;
    };
    // k or v with rows of NaN behind the others
    auto kv = [&](const std::vector<float> & x) {
        std::vector<float> y;
        for (int64_t i = 0; i < c.Hkv*c.n_kv_seq(); i++) {
            y.insert(y.end(), x.begin() + c.D*c.n_rows()*i, x.begin() + c.D*c.n_rows()*(i + 1));
            y.insert(y.end(), c.D*(n_rows - c.n_rows()), NAN);
        }
        if (!c.f16) {
            return g.tensor(y, c.D, n_rows, c.Hkv, c.n_kv_seq());
        }
        ggml_tensor * t = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F16, c.D, n_rows, c.Hkv, c.n_kv_seq());
        ggml_fp32_to_fp16_row(y.data(), (ggml_fp16_t *) t->data, (int64_t) y.size());
        return t;
    };

    ggml_tensor * q = g.tensor(rows_of(c.q, c.D, c.H, c.B), c.D, n, c.H, c.B);
    ggml_tensor * k = kv(c.k);
    ggml_tensor * v = c.with & FA_SAME ? k : kv(c.v);

    ggml_tensor * mask = nullptr;
    if (c.mask != 0) {
        mask = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F16, n_kv, n, mh, mb);
        std::vector<float> m(n_kv*n*mh*mb, -INFINITY);
        for (int64_t b = 0; b < mb; b++) {
            for (int64_t h = 0; h < mh; h++) {
                for (int64_t i = 0; i < n; i++) {
                    for (int64_t ik = 0; ik < c.NKV; ik++) {
                        m[ik + n_kv*(i + n*(h + mh*b))] = c.hidden(ik, iq0 + i, h, b) ? -INFINITY : c.added(ik, iq0 + i, h);
                    }
                }
            }
        }
        ggml_fp32_to_fp16_row(m.data(), (ggml_fp16_t *) mask->data, (int64_t) m.size());
    }

    ggml_tensor * out;
    if (c.with & FA_ROWS) {
        ggml_tensor * rows = ggml_new_tensor_2d(g.ctx, GGML_TYPE_I32, n_kv, c.B);
        for (int64_t i = 0; i < n_kv*c.B; i++) {
            ((int32_t *) rows->data)[i] = i % n_kv < c.NKV ? c.rows[i % n_kv + c.NKV*(i/n_kv)] : -1;
        }
        out = ggml_flash_attn_ext_rows(g.ctx, q, k, v, mask, rows, c.scale(), c.max_bias(), c.softcap);
    } else {
        out = ggml_flash_attn_ext(g.ctx, q, k, v, mask, c.scale(), c.max_bias(), c.softcap);
    }
    if (c.with & FA_BIAS) {
        ggml_tensor * bins = ggml_new_tensor_2d(g.ctx, GGML_TYPE_I32, n_kv, n*c.B);
        for (int64_t i = 0; i < n_kv*n*c.B; i++) {
            const int64_t j = i/n_kv;
            ((int32_t *) bins->data)[i] = i % n_kv < c.NKV ? c.bins[i % n_kv + c.NKV*(iq0 + j % n + c.N*(j/n))] : 0;
        }
        ggml_flash_attn_ext_set_bias(out, g.tensor(rows_of(c.bias, c.n_bins*c.H, c.B, 1), c.n_bins, c.H, n*c.B), bins);
    }
    if (c.with & FA_SINKS) {
        ggml_flash_attn_ext_set_sinks(out, g.tensor(c.sinks, c.H));
    }

    return g.run(out, nth);
}

// out[d, h, iq, b] = sum over the keys of softmax(scale * k.q (soft-capped) + mask + bias, over the visible keys) * v[d]
static std::vector<double> fa_reference(const fa_case & c) {
    // the keys and values the op reads: rounded to half precision
    std::vector<float> k = c.k, v = c.with & FA_SAME ? c.k : c.v;
    if (c.f16) {
        std::vector<ggml_fp16_t> h(std::max(k.size(), v.size()));
        ggml_fp32_to_fp16_row(c.k.data(), h.data(), (int64_t) k.size());
        ggml_fp16_to_fp32_row(h.data(), k.data(), (int64_t) k.size());
        ggml_fp32_to_fp16_row(v.data(), h.data(), (int64_t) v.size());
        ggml_fp16_to_fp32_row(h.data(), v.data(), (int64_t) v.size());
    }

    std::vector<double> out(c.D*c.H*c.N*c.B, 0.0);
    std::vector<double> sc(c.NKV);
    for (int64_t b = 0; b < c.B; b++) {
        for (int64_t h = 0; h < c.H; h++) {
            const int64_t hkv = h/(c.H/c.Hkv);
            for (int64_t iq = 0; iq < c.N; iq++) {
                const float * qv = c.q.data() + c.D*(iq + c.N*(h + c.H*b));
                double top = -INFINITY;
                for (int64_t ik = 0; ik < c.NKV; ik++) {
                    if (c.hidden(ik, iq, h, b)) {
                        sc[ik] = -INFINITY;
                        continue;
                    }
                    const float * kv = k.data() + c.D*(c.row(ik, b) + c.n_rows()*(hkv + c.Hkv*(b % c.n_kv_seq())));
                    double dot = 0.0;
                    for (int64_t d = 0; d < c.D; d++) {
                        dot += (double) qv[d]*kv[d];
                    }
                    double x = dot*c.scale();
                    if (c.softcap != 0.0f) {
                        x = c.softcap*tanh(x/c.softcap);
                    }
                    if (c.mask != 0) {
                        x += c.added(ik, iq, h)*c.slope(h);
                    }
                    if (c.with & FA_BIAS) {
                        const int64_t j = iq + c.N*b;
                        x += c.bias[c.bins[ik + c.NKV*j] + c.n_bins*(h + c.H*j)];
                    }
                    sc[ik] = x;
                    top = std::max(top, x);
                }
                if (top == -INFINITY) {
                    // no visible key: zeros
                    continue;
                }
                double sum = c.with & FA_SINKS ? exp(c.sinks[h] - top) : 0.0;
                for (int64_t ik = 0; ik < c.NKV; ik++) {
                    sc[ik] = exp(sc[ik] - top);
                    sum += sc[ik];
                }
                double * o = out.data() + c.D*(h + c.H*(iq + c.N*b));
                for (int64_t ik = 0; ik < c.NKV; ik++) {
                    if (sc[ik] == 0.0) {
                        continue;
                    }
                    const float * vv = v.data() + c.D*(c.row(ik, b) + c.n_rows()*(hkv + c.Hkv*(b % c.n_kv_seq())));
                    const double w = sc[ik]/sum;
                    for (int64_t d = 0; d < c.D; d++) {
                        o[d] += w*vv[d];
                    }
                }
            }
        }
    }
    return out;
}

static void test_flash_attn(int64_t D, int64_t H, int64_t Hkv, int64_t N, int64_t NKV, int64_t B, bool f16, int mask, float softcap, int with = 0) {
    fa_case c = { D, H, Hkv, N, NKV, B, f16, mask, softcap, with, {}, {}, {} };
    c.q = randn(D*N*H*B, 0.0f, with & FA_SHARP ? 1024.0f : 1.0f);
    c.k = randn(D*c.n_rows()*Hkv*c.n_kv_seq());
    c.v = randn(D*c.n_rows()*Hkv*c.n_kv_seq());
    if (with & FA_BIAS) {
        c.bias = randn(c.n_bins*H*N*B);
        for (int64_t j = 0; j < N*B; j++) {
            c.bias[c.n_bins*H*j + 3] = -INFINITY;
            for (int64_t i = 0; i < c.n_bins && j % 5 == 1; i++) {
                c.bias[i + c.n_bins*(1 + H*j)] = -INFINITY;
            }
        }
        for (int64_t i = 0; i < NKV*N*B; i++) {
            c.bins.push_back((int32_t) (rng() % c.n_bins));
        }
    }
    if (with & FA_SINKS) {
        c.sinks = randn(H);
    }
    if (with & FA_ROWS) {
        for (int64_t b = 0; b < B; b++) {
            std::vector<int32_t> all(c.n_rows());
            for (size_t i = 0; i < all.size(); i++) {
                all[i] = (int32_t) i;
            }
            for (int64_t i = 0; i < NKV; i++) {
                std::swap(all[i], all[i + rng() % (all.size() - i)]);
                c.rows.push_back((i + b) % 7 == 3 ? -1 : all[i]);
            }
        }
    }
    case_begin(c.name("random"));

    const std::vector<float> out1 = fa_run(c, 1);

    // against the double reference
    {
        const std::vector<double> ref = fa_reference(c);
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < ref.size(); i++) {
            num += (out1[i] - ref[i])*(out1[i] - ref[i]);
            den += ref[i]*ref[i];
        }
        // (rounding moves a score of thousands further)
        check(num/den < (with & FA_SHARP ? 1e-7 : 1e-9), c.name("NMSE against the double reference"));
    }

    // the thread count (a build with the RISC-V vector extension splits the keys of a single query)
    const bool split_kv = ggml_cpu_has_riscv_v() && N*B == 1 && NKV >= 512;
    for (int nth : THREADS) {
        check(split_kv || same_bits(fa_run(c, nth), out1), c.name("bits against one thread") + " threads=" + std::to_string(nth));
    }

    // some of the queries by themselves, and with more keys that are hidden from them
    // (a build with the RISC-V vector extension has other tiles for them)
    if (!ggml_cpu_has_riscv_v()) {
        const int64_t some[][2] = { { 0, 1 }, { N/2, 1 }, { std::min(N - 1, (int64_t) 2), 1 }, { N - 1, 1 }, { N/2, N - N/2 }, { 0, std::min(N, (int64_t) 70) } };
        for (const auto & s : some) {
            for (int64_t n_more : { 0, 1, 300 }) {
                if (n_more != 0 && mask == 0) {
                    continue;
                }
                const std::vector<float> out = fa_run(c, 3, s[0], s[1], n_more);
                bool ok = true;
                for (int64_t b = 0; b < B; b++) {
                    ok = ok && memcmp(out.data() + D*H*s[1]*b, out1.data() + D*H*(s[0] + N*b), D*H*s[1]*sizeof(float)) == 0;
                }
                check(ok, c.name("bits of some queries") + format(" from=%d n=%d more_keys=%d", (int) s[0], (int) s[1], (int) n_more));
            }
        }
    }

    // with NaN in all the keys and values that are hidden from a query and head, their output has the same bits
    // (a build with the RISC-V vector extension computes them for the other queries of a tile of 64)
    if (mask != 0 && !ggml_cpu_has_riscv_v()) {
        for (int64_t iq : { (int64_t) 0, N/2, N - 1 }) {
            const int64_t h = (iq + 1) % H;
            const int64_t b = iq % B;
            fa_case p = c;
            std::vector<char> seen(c.n_rows(), 0);
            for (int64_t ik = 0; ik < NKV; ik++) {
                if (!c.hidden(ik, iq, h, b)) {
                    seen[c.row(ik, b)] = 1;
                }
            }
            for (int64_t ir = 0; ir < c.n_rows(); ir++) {
                const size_t o = D*(ir + c.n_rows()*(h/(H/Hkv) + Hkv*(b % c.n_kv_seq())));
                for (int64_t d = 0; d < D && !seen[ir]; d++) {
                    p.k[o + d] = NAN;
                    p.v[o + d] = NAN;
                }
            }
            const std::vector<float> out = fa_run(p, 2);
            const size_t o = D*(h + H*(iq + N*b));
            check(memcmp(out.data() + o, out1.data() + o, D*sizeof(float)) == 0, c.name("bits with NaN in the hidden keys") + format(" query=%d", (int) iq));
        }
    }
}

// A device that takes a part of the heads may get none of them. Its nodes are not computed, but the plan asks for their work
// memory. And nodes without tokens, streams or cells: what a node writes, if anything, is not checked
static void test_flash_attn_empty(bool f16, bool rows, int64_t H, int64_t Hkv, int64_t N, int64_t NKV, int64_t B) {
    const int64_t D = 64;
    for (int nth : { 1, 4 }) {
        const ggml_type type = f16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
        graph g(0);
        ggml_tensor * q = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F32, D, 4, 4, 2);
        ggml_tensor * k = ggml_new_tensor_4d(g.ctx, type, D, 70, 2, rows ? 1 : 2);
        ggml_tensor * v = ggml_new_tensor_4d(g.ctx, type, D, 70, 2, rows ? 1 : 2);
        ggml_tensor * m = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F16, 70, 4, 1, 2);
        ggml_tensor * r = ggml_new_tensor_2d(g.ctx, GGML_TYPE_I32, 70, 2);
        for (ggml_tensor * t : { q, k, v, m, r }) {
            memset(t->data, 0, ggml_nbytes(t));
        }
        ggml_tensor * out = rows ? ggml_flash_attn_ext_rows(g.ctx, q, k, v, m, r, 0.125f, 0.0f, 0.0f)
                                 : ggml_flash_attn_ext     (g.ctx, q, k, v, m,    0.125f, 0.0f, 0.0f);
        // (no function makes such a node: its sizes are cut by hand, as that device's are)
        q->ne[1] = m->ne[1] = out->ne[2] = N;
        q->ne[2] = out->ne[1] = H;
        k->ne[2] = v->ne[2] = Hkv;
        m->ne[0] = r->ne[0] = NKV;
        q->ne[3] = m->ne[3] = r->ne[1] = out->ne[3] = B;
        if (!rows) {
            k->ne[1] = v->ne[1] = NKV;
            k->ne[3] = v->ne[3] = B;
        }
        check(g.run(out, nth).size() == (size_t) (D*H*N*B), format("flash_attn %s%s heads=%d/%d tokens=%d cells=%d streams=%d threads=%d: an empty node",
                ggml_type_name(type), rows ? " kv_rows" : "", (int) H, (int) Hkv, (int) N, (int) NKV, (int) B, nth));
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

    for (int64_t n_embd : { 1, 7, 255, 256, 257, 700, 2048 }) {
        for (int64_t hc : { 1, 3, 4 }) {
            for (int64_t T : { 1, 2, 5 }) {
                for (bool strided : { false, true }) {
                    test_hc_post(n_embd, hc, T, false, strided);
                    test_hc_post(n_embd, hc, T, true,  strided);
                    test_hc_pre(n_embd, hc, T, strided);
                }
                test_hc_pre_gated(n_embd, hc, T);
                test_hc_pre_gates_exact(n_embd, hc, T);
            }
        }
    }

    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_I32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        for (int64_t gap : { 0, 3 }) {
            test_repeat(type,  1, 1, 1, 1, 100, 7, 1, 1, gap);
            test_repeat(type, 33, 1, 5, 1,   1, 3, 1, 1, gap);
            test_repeat(type, 17, 2, 3, 2,   3, 2, 2, 3, gap);
            test_repeat(type,  5, 3, 1, 4,   1, 1, 6, 1, gap);
            test_repeat(type, 40, 2, 1, 1,   2, 1, 1, 1, gap);
            test_repeat(type,  1, 9, 2, 1,  13, 1, 1, 2, gap);
        }
    }
    for (int64_t gap : { 0, 5 }) {
        for (int64_t n0 : { 1, 2, 31, 128, 1000 }) {
            test_sum_rows(n0,  1, 1, 1, gap);
            test_sum_rows(n0, 23, 1, 1, gap);
            test_sum_rows(n0,  3, 5, 2, gap);
        }
    }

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
    more_threads = true;
    test_ssm_conv(4, 19, 17, 2);
    more_threads = false;

    for (int mode = 0; mode < 4; mode++) {
        test_rms_norm(5, 1, 1, 1, mode);
        test_rms_norm(64, 3, 1, 1, mode);
        test_rms_norm(33, 4, 7, 1, mode);
        test_rms_norm(300, 4, 9, 1, mode);
        test_rms_norm(2048, 4, 3, 1, mode);
        test_rms_norm(17, 2, 3, 2, mode);
        test_rms_norm(1, 5, 5, 1, mode);
        test_rms_norm(129, 37, 1, 1, mode);
        test_rms_norm(40, 100, 1, 1, mode, true);
        test_rms_norm(300, 50, 1, 1, mode, true);
        test_rms_norm(5120, 8, 1, 1, mode, true);
    }

    for (int64_t S : { 5, 16, 24, 32, 64, 100, 128 }) {
        for (bool kda : { false, true }) {
            test_gdn_exact(S, 2, 2, 1, 1, kda, 0, false);
            test_gdn_exact(S, 2, 6, 3, 1, kda, 0, false);
            test_gdn_exact(S, 1, 2, 5, 2, kda, 0, false);
            test_gdn_exact(S, 2, 4, 2, 2, kda, 3, false);
            test_gdn_exact(S, 2, 4, 2, 2, kda, 3, true);
            test_gdn_exact(S, 1, 1, 1, 3, kda, 2, true);

            test_gdn_random(S, 2, 2, 1, 1, kda);
            test_gdn_random(S, 2, 6, 4, 1, kda);
            test_gdn_random(S, 1, 3, 9, 2, kda);
        }
    }
    // the head sizes of the models, and a longer run of tokens
    test_gdn_random(128, 4, 8, 33, 1, false);
    test_gdn_random(256, 2, 2, 5, 1, false);
    test_gdn_random(256, 1, 2, 3, 2, true);

    for (bool kda : { false, true }) {
        // blocks of tokens against single tokens: around the block size and its multiples
        for (int64_t T : { 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 50 }) {
            test_gdn_token_by_token(64, 2, 4, T, 1, kda);
        }
        test_gdn_token_by_token(128, 2, 4, 35, 2, kda);
        test_gdn_token_by_token(256, 1, 1, 18, 1, kda);
        test_gdn_token_by_token(100, 1, 2, 19, 1, kda);
    }

    for (bool kda : { false, true }) {
        // fewer tokens than snapshots, as many, more
        for (int64_t T : { 1, 2, 3, 7 }) {
            test_gdn_snapshots(64, 2, 4, T, 2, kda, 3);
        }
        test_gdn_snapshots(24, 1, 2, 4, 1, kda, 2);
        // more tokens than a block: the snapshots end blocks early
        test_gdn_snapshots(64, 1, 2, 40, 1, kda, 3);
        test_gdn_snapshots(64, 1, 2, 37, 1, kda, 20);
        test_gdn_snapshots(64, 1, 2, 18, 1, kda, 20);

        test_gdn_padded(64,  2, 4, 3, 2, kda);
        test_gdn_padded(256, 1, 2, 2, 1, kda);

        // S a whole number of vector steps, and not
        for (int64_t S : { 64, 20 }) {
            for (const char * kind : { "zero", "minus", "state-minus", "state-tiny", "late", "inf-k", "nan-q", "inf-gate", "nan-gate", "inf-beta" }) {
                for (int64_t T : { 1, 6, 19 }) {
                    test_gdn_zero_rows(S, T, kda, 0, false, S/2, kind);
                    test_gdn_zero_rows(S, T, kda, 0, false, 3, kind);
                }
                test_gdn_zero_rows(S, 3, kda, 10, false, S/2 + 1, kind);
                test_gdn_zero_rows(S, 3, kda, 10, true,  S/2 + 1, kind);
            }
            test_gdn_zero_rows(S, 9, kda, 0, false, S, "zero");
            test_gdn_zero_rows(S, 9, kda, 0, false, 1, "zero");
        }
    }
    // no random values: the cases after it keep theirs
    test_gdn_gates();

    // (the cases below keep their random values)
    const std::mt19937 rng_below = rng;
    test_gdn_control_word(1);
    test_gdn_control_word(9);
    for (bool kda : { false, true }) {
        test_gdn_forgetful(128, 4, 8,  35, 1, kda, false);
        test_gdn_forgetful( 64, 2, 6,   9, 2, kda, false);
        test_gdn_forgetful(100, 1, 3,   6, 1, kda, false);
        test_gdn_forgetful( 64, 4, 8, 300, 1, kda, true);
    }
#if defined(__x86_64__) || defined(_M_X64)
    for (bool kda : { false, true }) {
        for (int64_t T : { 1, 9, 300 }) {
            test_gdn_denormal(64, T, kda);
            test_gdn_denormal(20, T, kda);
        }
    }
#endif
    rng = rng_below;

    // (after every other case: the cases above keep their random values, and their hashes, from build to build)
    //              D  H Hkv   N  NKV B  f16    mask softcap
    test_flash_attn( 64, 2, 2,  64,  64, 1, true,  1, 0.0f);
    test_flash_attn(128, 3, 3, 130, 130, 1, true,  1, 0.0f);
    test_flash_attn(128, 2, 2,  96, 200, 1, true,  1, 0.0f);
    test_flash_attn(128, 4, 4, 256, 256, 1, true,  2, 0.0f);
    test_flash_attn( 64, 1, 1,  70,  70, 2, false, 1, 0.0f);
    test_flash_attn( 32, 2, 1,  64, 100, 1, true,  0, 0.0f);
    test_flash_attn(256, 2, 1,  65,  65, 2, true,  2, 0.0f);
    test_flash_attn( 64, 2, 2,  80, 150, 1, true,  1, 4.0f);
    // head sizes of 4, 8 and 16 floats a vector: whole vectors of some widths only
    test_flash_attn( 36, 2, 2,  67,  67, 1, true,  1, 0.0f);
    test_flash_attn( 72, 2, 2,  67,  90, 1, false, 2, 0.0f);
    test_flash_attn( 80, 1, 1, 129, 129, 1, true,  1, 0.0f);
    // fewer queries than a tile
    test_flash_attn(128, 2, 2,  17,  40, 1, true,  1, 0.0f);
    test_flash_attn(128, 24, 8, 1, 700, 1, true,  1, 0.0f);
    test_flash_attn(128, 24, 8, 1, 700, 1, true,  3, 0.0f);
    test_flash_attn( 64, 4, 2,   1, 640, 1, false, 0, 0.0f);
    test_flash_attn( 64, 4, 2,   5, 130, 2, false, 3, 0.0f);
    test_flash_attn( 36, 3, 3,   2, 100, 1, true,  2, 4.0f);
    test_flash_attn( 72, 4, 1,   8,  65, 1, true,  3, 0.0f, FA_SAME);
    test_flash_attn(128, 6, 2,   3, 200, 1, true,  3, 0.0f, FA_BIAS);
    test_flash_attn( 64, 4, 1,   7,  90, 2, true,  1, 0.0f, FA_HEADS);
    test_flash_attn( 64, 6, 2,   4, 150, 1, false, 1, 0.0f, FA_ALIBI);
    test_flash_attn( 32, 4, 4,   3,  77, 3, true,  3, 0.0f, FA_ROWS);
    test_flash_attn( 64, 2, 2,   9,  64, 1, true,  0, 0.0f, FA_SINKS);
    test_flash_attn( 64, 4, 2,   9,  60, 1, true,  3, 0.0f, FA_SINKS);
    test_flash_attn( 64, 4, 2,  10, 200, 1, true,  1, 0.0f, FA_SHARP);
    test_flash_attn( 64, 8, 2,   1, 500, 1, false, 0, 0.0f, FA_SHARP);
    test_flash_attn( 80, 4, 2,  40, 100, 2, true,  3, 2.0f, FA_BIAS | FA_SINKS | FA_ROWS);
    // the same with a tile of queries or more
    test_flash_attn(128, 8, 2,  65, 300, 1, true,  3, 0.0f);
    test_flash_attn( 64, 4, 2,  70, 100, 2, true,  3, 0.0f, FA_BIAS | FA_ROWS);
    test_flash_attn( 64, 4, 2,  66, 130, 1, false, 1, 0.0f, FA_HEADS | FA_SINKS);
    test_flash_attn( 64, 3, 1,  80,  90, 1, true,  2, 0.0f, FA_ALIBI | FA_SAME);
    // more tiles of keys than parts of the work, and rows of queries enough for a single part
    test_flash_attn( 32, 4, 2,   1, 5000, 1, true, 3, 0.0f);
    test_flash_attn( 32, 8, 2, 300, 460, 1, false, 1, 0.0f);
    test_flash_attn( 16, 32, 4, 260, 270, 1, true, 1, 0.0f);
    // a tile gathers its cells from many words of the mask
    test_flash_attn( 64, 4, 2,   1, 3000, 1, true,  4, 0.0f);
    test_flash_attn(128, 8, 2,   1, 1100, 1, false, 4, 0.0f);
    test_flash_attn( 64, 4, 2,   6, 1500, 1, true,  4, 0.0f);
    test_flash_attn(128, 8, 2,  40, 1300, 1, true,  4, 0.0f, FA_HEADS | FA_SINKS);
    test_flash_attn( 32, 8, 1,  90, 1100, 1, false, 4, 0.0f);
    test_flash_attn( 36, 4, 2,   5,  900, 1, true,  4, 0.0f);
    test_flash_attn( 64, 4, 1,   4,  700, 2, true,  4, 0.0f, FA_BIAS | FA_ROWS);
    test_flash_attn( 64, 6, 2,   9,  800, 1, false, 4, 4.0f, FA_ALIBI);
    test_flash_attn( 32, 4, 4,   3, 1200, 1, true,  4, 0.0f, FA_SAME | FA_SHARP);
    // many rows of queries take the keys of a tile in parts
    test_flash_attn(128, 4, 1,  20,  200, 1, false, 1, 0.0f);
    test_flash_attn(256, 6, 2,  11,  150, 1, true,  4, 0.0f);
    // rows with different keys read them together
    test_flash_attn( 36, 16, 1, 24, 1500, 1, false, 5, 0.0f);
    test_flash_attn( 72, 16, 1, 16,  700, 1, true,  4, 0.0f);
    // the first queries see one key, two keys, ...: every score of some rows is far below 0
    test_flash_attn( 64, 8, 2,  12,   12, 1, true,  1, 0.0f, FA_SHARP);

    case_begin("flash_attn empty nodes");
    for (bool f16 : { false, true }) {
        for (bool rows : { false, true }) {
            test_flash_attn_empty(f16, rows, 0, 0, 4, 70, 2);
            test_flash_attn_empty(f16, rows, 4, 2, 0, 70, 2);
            test_flash_attn_empty(f16, rows, 4, 2, 4, 70, 0);
            test_flash_attn_empty(f16, rows, 4, 2, 4,  0, 2);
        }
    }

    // (after every other case: the cases above keep their inputs)
    test_rms_norm(5, 1, 1, 1, 4);
    test_rms_norm(33, 4, 7, 1, 4);
    test_rms_norm(300, 4, 9, 1, 4);
    test_rms_norm(2048, 4, 3, 1, 4);
    test_rms_norm(17, 2, 3, 2, 4);
    test_rms_norm(300, 50, 1, 1, 4, true);

    for (bool kda : { false, true }) {
        // S  Hk  Hv  T  B      P  keep  K
        test_gdn_parts(128, 8, 32, 17, 1, kda, 0, false, 1);
        test_gdn_parts(128, 8, 32,  1, 1, kda, 0, false, 1);
        test_gdn_parts( 64, 4, 12,  9, 2, kda, 0, false, 1);
        test_gdn_parts( 32, 2,  6, 10, 1, kda, 0, false, 1);
        test_gdn_parts( 96, 1,  5,  3, 1, kda, 0, false, 1);
        test_gdn_parts(100, 1,  7,  4, 1, kda, 0, false, 1);
        test_gdn_parts( 64, 2,  8,  3, 2, kda, 9, false, 1);
        test_gdn_parts( 64, 2,  8,  3, 2, kda, 9, true,  1);
        test_gdn_parts(128, 2,  4, 11, 1, kda, 0, false, 3);
        // chunks of several heads, the last one shorter
        test_gdn_parts( 16, 4, 96,  2, 1, kda, 0, false, 1);
    }

    case_end();

    if (dump_file) {
        fclose(dump_file);
    }

    if (!print_hashes) {
        printf("gates per channel of GATED_DELTA_NET: at most %.2f ulp from exp(g)\n", gdn_gate_ulps);
        printf("gates of the gated DSV4_HC_PRE: at most %.2f ulp from 1/(1 + exp(-g))\n", hc_gate_ulps);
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
