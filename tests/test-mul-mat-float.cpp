// MUL_MAT in the CPU backend with F32, F16 and BF16 weights and F32 activations.
//
// Every output is compared with the sum of its products taken in double precision, from the values the backend
// multiplies: the stored weights, and the activations as given (for BF16 weights rounded to BF16 first, which is what
// the backend does before it multiplies). The bound is one that a sum of K products in F32 keeps in any order, fused
// or not, rounded to nearest or to odd:
//     |out - ref| <= (2 K + 32) * 2^-24 * sum of |w * x|
// It holds on every build and for every kernel, so a result outside it is a wrong product and not a rounding.
//
// What a rounding bound cannot see, rows with a single 1.0 do: such a row must return one activation of its column to
// the bit, wherever the 1.0 stands. A permutation matrix puts the 1.0 at every place of a row once, so a kernel that
// drops, repeats or misplaces an element at some vector step, row or column fails it. For long rows the ones stand in
// the last places only.
//
// Required to the bit as well:
//  - the same result at every thread count;
//  - in the reference mode of the backend, the dot product of the type for every row and column on its own;
//  - where the build promises it (batch_invariant below), the same result for a column whatever the number of columns
//    it is computed with. Elsewhere the number of columns that differ is printed and not judged: a matrix kernel
//    that takes only some batch sizes sums in another order than the dot product that takes the rest.
//    In a build that sends a column on its own to the dot product of the type (column_alone_by_rows below), the
//    promise is for two columns and more, and a column on its own must be that dot product, row for row.
//
// The same products once more as stacks of matrices, with a matrix of weights for each matrix of columns and with one
// for all, and with the columns side by side, as a permuted view (the columns of a matrix lie a stack apart, as the
// heads of an attention layer give them) and with room behind those of each matrix. The same bounds hold there, and the
// same promises.
//
// And products with a size of 0, as a device gets them that is left without a part of a tensor.
//
// Usage: test-mul-mat-float [--threads a,b,..]
//
// Shapes: row lengths on both sides of the vector steps (4, 8, 32, 64) and not a multiple of 4 (no matrix kernel takes
// those), row counts that are a multiple of 16, of 8, of 4 and of none (a matrix kernel packs rows in fours and
// eights, and its jobs in blocks of rows or in a share of the rows a thread), rows longer than the values that a job
// works off at a time (768 of F32 and 1536 of BF16 on x86, 3072 and 6144 on Arm), rows enough for one column in jobs from
// a counter (2048 x 521 with two threads, on x86), and the shapes of a model's own float matrices.

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

// the thread counts; --threads a,b,.. gives others (an emulated processor is slow with many)
static std::vector<int> THREADS = { 1, 2, 4, 7 };

// More threads than cores wait for each other's turn at every node, which takes long: where there are not enough cores only every
// 16th of those products has them, and the others have a thread a core.
static int threads_of(int n_threads) {
    static const int n_cores = std::max(1, (int) std::thread::hardware_concurrency());
    static int n_more = 0;
    return n_threads <= n_cores || n_more++ % 16 == 0 ? n_threads : n_cores;
}

static const int64_t COLS[]    = { 1, 2, 3, 4, 5, 7, 8, 13, 64 };
static const int64_t MAX_COLS  = 64;

static const ggml_type TYPES[] = { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 };

struct shape {
    int64_t K;  // the length of a row
    int64_t M;  // rows
};

static const shape SHAPES[] = {
    {    4,  16 }, {    8,   4 }, {   12,   7 }, {   28,  32 }, {   32,   8 }, {   36,  12 }, {   60,  48 }, {   64,  64 },
    {   68,   1 }, {  100,  24 }, {  128,   3 }, {  256,  16 }, {   61,  16 }, {   63,  32 }, {   65,   8 }, {  127,   5 },
    {  130,  20 }, {  512, 128 }, { 1024,  40 }, { 2048, 256 }, {   64,  12 }, {   32,  20 }, {   16,  44 }, {   24,  52 },
    {  772,  72 }, { 1544,  68 }, { 1541,  70 }, { 3076,  20 }, { 6152,  12 }, { 2048, 521 },
};

// the matrices of a stack and the numbers of columns they are computed with
static const int64_t STACK        = 3;
static const int64_t STACK_COLS[] = { 1, 2, 5, 13, 40 };

// matrices with a single 1.0 a row, one in each of the last M places: permutation matrices where M is K
static const shape PICKS[] = {
    { 4, 4 }, { 8, 8 }, { 36, 36 }, { 61, 61 }, { 64, 64 }, { 100, 100 }, { 256, 256 }, { 1544, 1544 }, { 3136, 128 }, { 6208, 128 },
};

enum value_mode { V_TRAINED, V_RANGE };
static const char * const VALUE_NAMES[] = { "trained", "range" };

static int n_fail  = 0;
static int n_check = 0;

static std::mt19937 rng(2468);

static float rand_weight(value_mode mode) {
    if (mode == V_TRAINED) {
        std::normal_distribution<float> nd(0.0f, 0.05f);
        return nd(rng);
    }
    // exponents an F16 holds as a normal number
    std::uniform_real_distribution<float> ue(-14.0f, 15.0f);
    const float v = std::exp2(ue(rng));
    return (rng() & 1) ? v : -v;
}

static float rand_act(value_mode mode) {
    if (mode == V_TRAINED) {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        return nd(rng);
    }
    std::uniform_real_distribution<float> ue(-20.0f, 12.0f);
    const float v = std::exp2(ue(rng));
    return (rng() & 1) ? v : -v;
}

// Whether this build promises that a column's result does not depend on the number of columns computed with it.
static bool batch_invariant(ggml_type type) {
#if defined(__aarch64__) && defined(__ARM_NEON) && !(defined(_MSC_VER) && !defined(__clang__))
    // these weights take the matrix kernel at every number of columns, or the dot product at every one (where
    // column_alone_by_rows: at every number from two up)
    return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16;
#elif defined(__x86_64__) || defined(_M_X64)
    // builds with the jobs of mul-mat-float.cpp
    const bool jobs = ggml_cpu_has_avx512() || (ggml_cpu_has_avx2() && ggml_cpu_has_fma() && ggml_cpu_has_f16c());
    return jobs && (type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16);
#else
    (void) type;
    return false;
#endif
}

// Whether a column on its own takes the dot product of the type a row in this build, also where the matrix kernel
// takes two columns and more: SGEMM_FORK_COLUMN_BY_ROWS of llamafile/sgemm.cpp, with its default (set on Apple).
#if !defined(SGEMM_FORK_COLUMN_BY_ROWS)
#if defined(__APPLE__)
#define SGEMM_FORK_COLUMN_BY_ROWS 1
#else
#define SGEMM_FORK_COLUMN_BY_ROWS 0
#endif
#endif
static bool column_alone_by_rows() {
#if defined(__aarch64__) && defined(__ARM_NEON) && !(defined(_MSC_VER) && !defined(__clang__))
    return SGEMM_FORK_COLUMN_BY_ROWS != 0;
#else
    return false;
#endif
}

static void set_weight(ggml_tensor * w, int64_t i, float v) {
    switch (w->type) {
        case GGML_TYPE_F32:  ((float *)       w->data)[i] = v;                    break;
        case GGML_TYPE_F16:  ((ggml_fp16_t *) w->data)[i] = ggml_fp32_to_fp16(v); break;
        case GGML_TYPE_BF16: ((ggml_bf16_t *) w->data)[i] = ggml_fp32_to_bf16(v); break;
        default: GGML_ABORT("not a float type");
    }
}

static double get_weight(const ggml_tensor * w, int64_t i) {
    switch (w->type) {
        case GGML_TYPE_F32:  return ((const float *)       w->data)[i];
        case GGML_TYPE_F16:  return ggml_fp16_to_fp32(((const ggml_fp16_t *) w->data)[i]);
        case GGML_TYPE_BF16: return ggml_bf16_to_fp32(((const ggml_bf16_t *) w->data)[i]);
        default: GGML_ABORT("not a float type");
    }
}

// the activation as the backend multiplies it
static float seen_act(ggml_type weights, float x) {
    return weights == GGML_TYPE_BF16 ? ggml_bf16_to_fp32(ggml_fp32_to_bf16(x)) : x;
}

static bool same_bits(float a, float b) {
    return memcmp(&a, &b, sizeof(float)) == 0;
}

// computes out, whose inputs are filled, and returns its values
static std::vector<float> compute(ggml_context * ctx, ggml_tensor * out, int n_threads, bool use_ref) {
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    // the output starts as NaN, so that a row no thread computes shows: its memory is often that of the call before
    // (the same product at another number of threads), with the right values still in it
    for (int64_t i = 0; i < ggml_nelements(out); i++) {
        ((float *) out->data)[i] = NAN;
    }

    ggml_cplan plan = ggml_graph_plan(gf, n_threads, nullptr);
    std::vector<uint8_t> work(plan.work_size + 64);
    plan.work_data = work.data();
    plan.use_ref   = use_ref;
    if (ggml_graph_compute(gf, &plan) != GGML_STATUS_SUCCESS) {
        GGML_ABORT("the graph did not compute");
    }

    const float * r = (const float *) out->data;
    return std::vector<float>(r, r + ggml_nelements(out));
}

// w [K, M] times n columns of xv [K, MAX_COLS] from col0 on, n_threads threads; returns out [M, n]
static std::vector<float> product(ggml_tensor * w, const std::vector<float> & xv, int64_t col0, int64_t n, int n_threads, bool use_ref) {
    const int64_t K = w->ne[0];
    const int64_t M = w->ne[1];

    ggml_init_params ip = { (size_t) (K*n*sizeof(float) + M*n*sizeof(float)) + 4u*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, n);
    memcpy(x->data, xv.data() + col0*K, (size_t) (K*n)*sizeof(float));

    const std::vector<float> r = compute(ctx, ggml_mul_mat(ctx, w, x), n_threads, use_ref);
    ggml_free(ctx);
    return r;
}

// the column of xv that column j of matrix g of a stack is
static int64_t stack_col(int64_t g, int64_t j) {
    return (7*g + j) % MAX_COLS;
}

// w [K, M] for every matrix of the stack, or [K, M, STACK], times STACK matrices of n columns; the columns lie side by
// side, or (apart) are a permuted view, or (room) there is room for one more column behind those of each matrix; returns
// out [M, n, STACK]
static std::vector<float> stack_product(ggml_tensor * w, const std::vector<float> & xv, int64_t n, bool apart, bool room, int n_threads, bool use_ref) {
    const int64_t K = w->ne[0];
    const int64_t M = w->ne[1];

    const int64_t nr = room ? n + 1 : n;
    ggml_init_params ip = { (size_t) ((K*nr + M*n)*STACK*sizeof(float)) + 4u*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * x = apart ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, STACK, nr) : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, nr, STACK);
    for (int64_t i = 0; i < ggml_nelements(x); i++) {
        ((float *) x->data)[i] = NAN;
    }
    for (int64_t g = 0; g < STACK; g++) {
        for (int64_t j = 0; j < n; j++) {
            memcpy((float *) x->data + (apart ? j*STACK + g : g*nr + j)*K, xv.data() + stack_col(g, j)*K, (size_t) K*sizeof(float));
        }
    }
    if (apart) {
        x = ggml_permute(ctx, x, 0, 2, 1, 3);
    }
    if (room) {
        x = ggml_view_3d(ctx, x, K, n, STACK, x->nb[1], x->nb[2], 0);
    }

    const std::vector<float> r = compute(ctx, ggml_mul_mat(ctx, w, x), n_threads, use_ref);
    ggml_free(ctx);
    return r;
}

static void fail(const std::string & what) {
    if (n_fail < 40) {
        printf("FAIL: %s\n", what.c_str());
    }
    n_fail++;
}

static std::string name_of(ggml_type type, int64_t K, int64_t M, const char * values) {
    char buf[160];
    snprintf(buf, sizeof(buf), "%s K=%lld M=%lld %s", ggml_type_name(type), (long long) K, (long long) M, values);
    return buf;
}

// columns whose bits depend on the number of columns, where that is not judged: per weight type
static int64_t n_batch_diff[GGML_TYPE_COUNT];
static int64_t n_batch_cols[GGML_TYPE_COUNT];

static void run_shape(ggml_type type, const shape & s, value_mode values) {
    const int64_t K = s.K;
    const int64_t M = s.M;
    const std::string name = name_of(type, K, M, VALUE_NAMES[values]);

    ggml_init_params ip = { (size_t) (K*M*sizeof(float)) + 1024*1024, nullptr, false };
    ggml_context * cw = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_2d(cw, type, K, M);
    for (int64_t i = 0; i < K*M; i++) {
        set_weight(w, i, rand_weight(values));
    }
    std::vector<float> xv((size_t) (K*MAX_COLS));
    for (float & v : xv) {
        v = rand_act(values);
    }

    // the double-precision sums and their bounds
    std::vector<double> ref((size_t) (M*MAX_COLS)), mag((size_t) (M*MAX_COLS));
    for (int64_t j = 0; j < MAX_COLS; j++) {
        for (int64_t i = 0; i < M; i++) {
            double sum = 0.0, abs_sum = 0.0;
            for (int64_t l = 0; l < K; l++) {
                const double p = get_weight(w, i*K + l) * (double) seen_act(type, xv[j*K + l]);
                sum     += p;
                abs_sum += std::fabs(p);
            }
            ref[j*M + i] = sum;
            mag[j*M + i] = abs_sum;
        }
    }
    const double bound = (2.0*K + 32.0) * std::ldexp(1.0, -24);

    // every column computed alone
    std::vector<float> single((size_t) (M*MAX_COLS));
    for (int64_t j = 0; j < MAX_COLS; j++) {
        const std::vector<float> r = product(w, xv, j, 1, 1, false);
        memcpy(single.data() + j*M, r.data(), (size_t) M*sizeof(float));
    }

    // every column computed as one of two: what the columns of a batch are compared with where a column on its own
    // goes by rows
    std::vector<float> paired;
    if (column_alone_by_rows()) {
        paired.resize((size_t) (M*MAX_COLS));
        for (int64_t j = 0; j < MAX_COLS; j += 2) {
            const std::vector<float> r = product(w, xv, j, 2, 1, false);
            memcpy(paired.data() + j*M, r.data(), (size_t) (2*M)*sizeof(float));
        }
    }

    // the dot product of the type for every row and column
    const ggml_type_traits_cpu * tt = ggml_get_type_traits_cpu(type);
    std::vector<float> dots((size_t) (M*MAX_COLS));
    {
        std::vector<uint8_t> col(ggml_row_size(tt->vec_dot_type, K));
        for (int64_t j = 0; j < MAX_COLS; j++) {
            const void * y = xv.data() + j*K;
            if (tt->vec_dot_type != GGML_TYPE_F32) {
                ggml_get_type_traits_cpu(tt->vec_dot_type)->from_float(xv.data() + j*K, col.data(), K);
                y = col.data();
            }
            for (int64_t i = 0; i < M; i++) {
                tt->vec_dot((int) K, &dots[j*M + i], 0, (const char *) w->data + i*ggml_row_size(type, K), 0, y, 0, 1);
            }
        }
    }

    for (int64_t n : COLS) {
        std::vector<float> first;
        for (int wanted : THREADS) {
            const int n_threads = threads_of(wanted);
            const std::vector<float> r = product(w, xv, 0, n, n_threads, false);
            n_check++;
            if (first.empty()) {
                first = r;
                for (int64_t at = 0; at < M*n; at++) {
                    const double err = std::fabs((double) r[at] - ref[at]);
                    if (!(err <= bound*mag[at])) {
                        char buf[200];
                        snprintf(buf, sizeof(buf), ", %lld columns: output %lld is %.9g, the sum is %.9g, off by %.3g of the sum of magnitudes (bound %.3g)",
                                 (long long) n, (long long) at, r[at], ref[at], err/mag[at], bound);
                        fail(name + buf);
                        break;
                    }
                }
                const bool by_two = column_alone_by_rows() && n > 1;
                const std::vector<float> & apart = by_two ? paired : single;
                int64_t n_diff = 0;
                for (int64_t j = 0; j < n; j++) {
                    n_diff += memcmp(r.data() + j*M, apart.data() + j*M, (size_t) M*sizeof(float)) != 0;
                }
                if (batch_invariant(type)) {
                    if (n_diff) {
                        char buf[160];
                        snprintf(buf, sizeof(buf), ", %lld columns: %lld of them differ from the column computed %s", (long long) n, (long long) n_diff,
                                 by_two ? "as one of two" : "alone");
                        fail(name + buf);
                    }
                    if (column_alone_by_rows() && n == 1 && memcmp(r.data(), dots.data(), (size_t) M*sizeof(float)) != 0) {
                        fail(name + ", 1 column: not the dot product of the type a row");
                    }
                } else {
                    n_batch_diff[type] += n_diff;
                    n_batch_cols[type] += n;
                }
            } else if (memcmp(r.data(), first.data(), r.size()*sizeof(float)) != 0) {
                char buf[160];
                snprintf(buf, sizeof(buf), ", %lld columns: %d threads give other bits than %d", (long long) n, n_threads, THREADS[0]);
                fail(name + buf);
            }
        }
    }

    // stacks: the rows of matrix g are those of w from row g on, round and round
    ggml_init_params is = { (size_t) (K*M*STACK*sizeof(float)) + 1024*1024, nullptr, false };
    ggml_context * cs = ggml_init(is);
    ggml_tensor * ws = ggml_new_tensor_3d(cs, type, K, M, STACK);
    for (int64_t g = 0; g < STACK; g++) {
        for (int64_t i = 0; i < M; i++) {
            memcpy((char *) ws->data + (g*M + i)*w->nb[1], (const char *) w->data + (i + g)%M*w->nb[1], w->nb[1]);
        }
    }
    for (int64_t n : STACK_COLS) {
        for (int layout = 0; layout < 6; layout++) {
            const bool one_weight = layout & 1;
            const bool apart      = layout & 2;
            const bool room       = layout & 4;
            const std::string what = name + (one_weight ? ", one matrix for a stack of " : ", a stack of ") + std::to_string(STACK) + " by " +
                                     std::to_string(n) + (apart ? " columns of a permuted view" : room ? " columns with room behind them" : " columns");
            // the output of row i and column j of matrix g among those of all rows and columns
            const auto at = [&](int64_t g, int64_t j, int64_t i) {
                return (size_t) (stack_col(g, j)*M + (one_weight ? i : (i + g)%M));
            };
            std::vector<float> first;
            for (int wanted : { THREADS.front(), THREADS.back() }) {
                const int n_threads = threads_of(wanted);
                const std::vector<float> r = stack_product(one_weight ? w : ws, xv, n, apart, room, n_threads, false);
                n_check++;
                if (!first.empty()) {
                    if (memcmp(r.data(), first.data(), r.size()*sizeof(float)) != 0) {
                        fail(what + ": " + std::to_string(n_threads) + " threads give other bits than " + std::to_string(THREADS.front()));
                    }
                    continue;
                }
                first = r;
                int64_t n_off = 0, n_diff = 0;
                const std::vector<float> & alone = column_alone_by_rows() && n > 1 ? paired : single;
                for (int64_t g = 0; g < STACK; g++) {
                    for (int64_t j = 0; j < n; j++) {
                        for (int64_t i = 0; i < M; i++) {
                            const float v = r[(g*n + j)*M + i];
                            n_off  += !(std::fabs((double) v - ref[at(g, j, i)]) <= bound*mag[at(g, j, i)]);
                            n_diff += !same_bits(v, alone[at(g, j, i)]);
                        }
                    }
                }
                if (n_off) {
                    fail(what + ": " + std::to_string(n_off) + " outputs are outside the bound");
                }
                if (n_diff && batch_invariant(type)) {
                    fail(what + ": " + std::to_string(n_diff) + " outputs differ from those of the column computed " + (n > 1 && column_alone_by_rows() ? "as one of two" : "alone"));
                }
            }
            // the reference mode
            if (n == 5) {
                const std::vector<float> r = stack_product(one_weight ? w : ws, xv, n, apart, room, threads_of(THREADS.back()), true);
                n_check++;
                int64_t n_diff = 0;
                for (int64_t g = 0; g < STACK; g++) {
                    for (int64_t j = 0; j < n; j++) {
                        for (int64_t i = 0; i < M; i++) {
                            n_diff += !same_bits(r[(g*n + j)*M + i], dots[at(g, j, i)]);
                        }
                    }
                }
                if (n_diff) {
                    fail(what + ", reference mode: " + std::to_string(n_diff) + " outputs are not the dot product of the type");
                }
            }
        }
    }
    ggml_free(cs);

    // the reference mode
    for (int64_t n : { (int64_t) 1, (int64_t) 5 }) {
        for (int wanted : { THREADS.front(), THREADS.back() }) {
            const int n_threads = threads_of(wanted);
            const std::vector<float> r = product(w, xv, 0, n, n_threads, true);
            n_check++;
            if (memcmp(r.data(), dots.data(), r.size()*sizeof(float)) != 0) {
                char buf[160];
                snprintf(buf, sizeof(buf), ", reference mode, %lld columns, %d threads: not the dot product of the type", (long long) n, n_threads);
                fail(name + buf);
            }
        }
    }

    ggml_free(cw);
}

// Three products in one graph have the bits of each on its own: the jobs of a node start from the first one, whatever the
// node before it has left in the counter.
static void run_in_a_row(ggml_type type) {
    const int64_t K = 2048, M = 521;

    ggml_init_params ip = { (size_t) (K*M*sizeof(float)) + 1024*1024, nullptr, false };
    ggml_context * cw = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_2d(cw, type, K, M);
    for (int64_t i = 0; i < K*M; i++) {
        set_weight(w, i, rand_weight(V_TRAINED));
    }
    std::vector<float> xv((size_t) (K*MAX_COLS));
    for (float & v : xv) {
        v = rand_act(V_TRAINED);
    }

    for (int64_t n : { (int64_t) 1, (int64_t) 5, (int64_t) 13 }) {
        for (int wanted : THREADS) {
            const int n_threads = threads_of(wanted);

            ggml_init_params ig = { (size_t) (3*(K + 2*M)*n*sizeof(float)) + 4u*1024*1024, nullptr, false };
            ggml_context * ctx = ggml_init(ig);
            ggml_tensor * out = nullptr;
            for (int g = 0; g < 3; g++) {
                ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, n);
                memcpy(x->data, xv.data() + g*n*K, (size_t) (K*n)*sizeof(float));
                ggml_tensor * y = ggml_mul_mat(ctx, w, x);
                for (int64_t i = 0; i < ggml_nelements(y); i++) {
                    ((float *) y->data)[i] = NAN;
                }
                out = out ? ggml_concat(ctx, out, y, 1) : y;
            }
            const std::vector<float> r = compute(ctx, out, n_threads, false);
            ggml_free(ctx);
            n_check++;
            for (int g = 0; g < 3; g++) {
                const std::vector<float> one = product(w, xv, g*n, n, 1, false);
                if (memcmp(r.data() + g*n*M, one.data(), one.size()*sizeof(float)) != 0) {
                    fail(name_of(type, K, M, "in a row") + ", " + std::to_string(n) + " columns, " + std::to_string(n_threads) + " threads: product " +
                         std::to_string(g + 1) + " of three in a graph has other bits than on its own");
                }
            }
        }
    }
    ggml_free(cw);
}

// A device that takes a part of every tensor of a model can be left with no part of one: products whose rows have no weights (the
// result is zeros), and products without rows, columns or matrices. The device does not build them, it gets the finished graph with a
// size cut to 0, and so does this.
static void run_empty(ggml_type type, int64_t K, int64_t M) {
    const int64_t N = 9, G = 3;

    for (int64_t n : { N, (int64_t) 1 }) {
        for (int64_t cut : { K, M, N, G }) {
            for (int wanted : THREADS) {
                const int n_threads = threads_of(wanted);

                ggml_init_params ip = { 1024*1024, nullptr, false };
                ggml_context * ctx = ggml_init(ip);
                ggml_tensor * w = ggml_new_tensor_3d(ctx, type, K, M, G);
                ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, n, G);
                for (int64_t i = 0; i < ggml_nelements(w); i++) {
                    set_weight(w, i, 1.0f);
                }
                for (int64_t i = 0; i < ggml_nelements(x); i++) {
                    ((float *) x->data)[i] = 1.0f;
                }
                ggml_tensor * out = ggml_mul_mat(ctx, w, x);
                for (ggml_tensor * t : { w, x, out }) {
                    for (int d = 0; d < 3; d++) {
                        if (t->ne[d] == cut) {
                            t->ne[d] = 0;
                            std::fill(t->nb + d + 1, t->nb + GGML_MAX_DIMS, 0);
                        }
                    }
                }
                // (a single column with the cut N keeps all its sizes: every value is a sum of K ones)
                const float  want = cut == K ? 0.0f : (float) K;
                const size_t size = (size_t) ggml_nelements(out);
                const std::vector<float> r = compute(ctx, out, n_threads, false);
                ggml_free(ctx);
                n_check++;
                if (size != (size_t) (cut == K || (cut == N && n == 1) ? M*n*G : 0) ||
                    !std::all_of(r.begin(), r.end(), [&](float v) { return v == want; })) {
                    fail(std::string(ggml_type_name(type)) + ", " + std::to_string(n) + " columns, the size " + std::to_string(cut) + " cut to 0, " +
                         std::to_string(n_threads) + " threads: wrong result");
                }
            }
        }
    }
}

// row i holds a single 1.0, at place[i]: every one of the last M places once
static void run_picks(ggml_type type, const shape & s) {
    const int64_t K = s.K;
    const int64_t M = s.M;
    const std::string name = name_of(type, K, M, "single ones");

    ggml_init_params ip = { (size_t) (K*M*sizeof(float)) + 1024*1024, nullptr, false };
    ggml_context * cw = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_2d(cw, type, K, M);

    std::vector<int64_t> place((size_t) M);
    for (int64_t i = 0; i < M; i++) {
        place[i] = K - M + i;
    }
    std::shuffle(place.begin(), place.end(), rng);
    for (int64_t i = 0; i < K*M; i++) {
        set_weight(w, i, 0.0f);
    }
    for (int64_t i = 0; i < M; i++) {
        set_weight(w, i*K + place[i], 1.0f);
    }

    // activations without a zero: a sum of zeros and one value is that value to the bit
    std::vector<float> xv((size_t) (K*MAX_COLS));
    for (float & v : xv) {
        do {
            v = rand_act(V_TRAINED);
        } while (v == 0.0f || seen_act(type, v) == 0.0f);
    }

    for (int64_t n : { (int64_t) 1, (int64_t) 2, (int64_t) 5, (int64_t) 8, (int64_t) 13 }) {
        for (int wanted : { THREADS.front(), THREADS.back() }) {
            for (int use_ref = 0; use_ref < 2; use_ref++) {
                const int n_threads = threads_of(wanted);
                const std::vector<float> r = product(w, xv, 0, n, n_threads, use_ref != 0);
                n_check++;
                bool ok = true;
                for (int64_t j = 0; j < n && ok; j++) {
                    for (int64_t i = 0; i < M && ok; i++) {
                        ok = same_bits(r[j*M + i], seen_act(type, xv[j*K + place[i]]));
                        if (!ok) {
                            char buf[200];
                            snprintf(buf, sizeof(buf), ", %lld columns, %d threads%s: row %lld of column %lld is %.9g and not the activation %.9g",
                                     (long long) n, n_threads, use_ref ? ", reference mode" : "", (long long) i, (long long) j,
                                     r[j*M + i], seen_act(type, xv[j*K + place[i]]));
                            fail(name + buf);
                        }
                    }
                }
            }
        }
    }

    ggml_free(cw);
}

int main(int argc, char ** argv) {
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            THREADS.clear();
            for (const char * p = argv[++i]; *p; ) {
                char * end = nullptr;
                const long v = strtol(p, &end, 10);
                if (end == p || v < 1 || v > 64) {
                    fprintf(stderr, "--threads takes numbers from 1 to 64 separated by ','\n");
                    return 2;
                }
                THREADS.push_back((int) v);
                p = *end == ',' ? end + 1 : end;
            }
        } else {
            fprintf(stderr, "usage: %s [--threads a,b,..]\n", argv[0]);
            return 2;
        }
    }
    if (THREADS.empty()) {
        fprintf(stderr, "--threads takes numbers from 1 to 64 separated by ','\n");
        return 2;
    }

    ggml_cpu_init();

    for (ggml_type type : TYPES) {
        for (const shape & s : SHAPES) {
            run_shape(type, s, V_TRAINED);
            run_shape(type, s, V_RANGE);
        }
        run_in_a_row(type);
        run_empty(type, 64, 12);
        // a single short row a matrix, as a depthwise convolution has it
        run_empty(type, 5, 1);
        for (const shape & s : PICKS) {
            run_picks(type, s);
        }
        printf("%s weights: %d products so far, %d failed\n", ggml_type_name(type), n_check, n_fail);
        fflush(stdout);
    }

    for (ggml_type type : TYPES) {
        if (batch_invariant(type) && column_alone_by_rows()) {
            printf("%s weights: a column has the same bits at every number of columns from two up, and on its own the dot product's (required)\n",
                   ggml_type_name(type));
        } else if (batch_invariant(type)) {
            printf("%s weights: a column has the same bits at every number of columns (required)\n", ggml_type_name(type));
        } else {
            printf("%s weights: %lld of %lld columns have other bits than the column computed alone (not judged)\n",
                   ggml_type_name(type), (long long) n_batch_diff[type], (long long) n_batch_cols[type]);
        }
    }
    printf("%d products checked, %d failed\n", n_check, n_fail);
    return n_fail ? 1 : 0;
}
