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
// drops, repeats or misplaces an element at some vector step, row or column fails it.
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
// Usage: test-mul-mat-float [--threads a,b,..]
//
// Shapes: row lengths on both sides of the vector steps (4, 8, 32, 64) and not a multiple of 4 (no matrix kernel takes
// those), row counts that are a multiple of 16, of 8, of 4 and of none (a matrix kernel packs rows in fours and
// eights, and its jobs in blocks of rows or in a share of the rows a thread), and the shapes of a model's own float
// matrices.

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
#include <vector>

// the thread counts; --threads a,b,.. gives others (an emulated processor is slow with many)
static std::vector<int> THREADS = { 1, 2, 4, 7 };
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
};

// the side of the permutation matrices
static const int64_t PERM_SIDES[] = { 4, 8, 36, 61, 64, 100, 256 };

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
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(_MSC_VER)
    // these weights take the matrix kernel at every number of columns, or the dot product at every one (where
    // column_alone_by_rows: at every number from two up)
    return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16;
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
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(_MSC_VER)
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

// w [K, M] times the first n columns of xv [K, MAX_COLS], n_threads threads; returns out [M, n]
static std::vector<float> product(ggml_tensor * w, const std::vector<float> & xv, int64_t col0, int64_t n, int n_threads, bool use_ref) {
    const int64_t K = w->ne[0];
    const int64_t M = w->ne[1];

    ggml_init_params ip = { (size_t) (K*n*sizeof(float) + M*n*sizeof(float)) + 4u*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, n);
    memcpy(x->data, xv.data() + col0*K, (size_t) (K*n)*sizeof(float));

    ggml_tensor * out = ggml_mul_mat(ctx, w, x);
    ggml_cgraph * gf  = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    // the output starts as NaN, so that a row no thread computes shows: its memory is often that of the call before
    // (the same product at another number of threads), with the right values still in it
    for (int64_t i = 0; i < M*n; i++) {
        ((float *) out->data)[i] = NAN;
    }

    ggml_cplan plan = ggml_graph_plan(gf, n_threads, nullptr);
    std::vector<uint8_t> work(plan.work_size + 64);
    plan.work_data = work.data();
    plan.use_ref   = use_ref;
    if (ggml_graph_compute(gf, &plan) != GGML_STATUS_SUCCESS) {
        GGML_ABORT("the graph did not compute");
    }

    std::vector<float> r((size_t) (M*n));
    memcpy(r.data(), out->data, r.size()*sizeof(float));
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
        for (int n_threads : THREADS) {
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

    // the reference mode
    for (int64_t n : { (int64_t) 1, (int64_t) 5 }) {
        for (int n_threads : { THREADS.front(), THREADS.back() }) {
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

// a permutation matrix: row i holds a single 1.0, at perm[i]
static void run_permutation(ggml_type type, int64_t side) {
    const std::string name = name_of(type, side, side, "permutation");

    ggml_init_params ip = { (size_t) (side*side*sizeof(float)) + 1024*1024, nullptr, false };
    ggml_context * cw = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_2d(cw, type, side, side);

    std::vector<int64_t> perm((size_t) side);
    for (int64_t i = 0; i < side; i++) {
        perm[i] = i;
    }
    std::shuffle(perm.begin(), perm.end(), rng);
    for (int64_t i = 0; i < side*side; i++) {
        set_weight(w, i, 0.0f);
    }
    for (int64_t i = 0; i < side; i++) {
        set_weight(w, i*side + perm[i], 1.0f);
    }

    // activations without a zero: a sum of zeros and one value is that value to the bit
    std::vector<float> xv((size_t) (side*MAX_COLS));
    for (float & v : xv) {
        do {
            v = rand_act(V_TRAINED);
        } while (v == 0.0f || seen_act(type, v) == 0.0f);
    }

    for (int64_t n : { (int64_t) 1, (int64_t) 2, (int64_t) 5, (int64_t) 8, (int64_t) 13 }) {
        for (int n_threads : { THREADS.front(), THREADS.back() }) {
            for (int use_ref = 0; use_ref < 2; use_ref++) {
                const std::vector<float> r = product(w, xv, 0, n, n_threads, use_ref != 0);
                n_check++;
                bool ok = true;
                for (int64_t j = 0; j < n && ok; j++) {
                    for (int64_t i = 0; i < side && ok; i++) {
                        ok = same_bits(r[j*side + i], seen_act(type, xv[j*side + perm[i]]));
                        if (!ok) {
                            char buf[200];
                            snprintf(buf, sizeof(buf), ", %lld columns, %d threads%s: row %lld of column %lld is %.9g and not the activation %.9g",
                                     (long long) n, n_threads, use_ref ? ", reference mode" : "", (long long) i, (long long) j,
                                     r[j*side + i], seen_act(type, xv[j*side + perm[i]]));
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
        for (int64_t side : PERM_SIDES) {
            run_permutation(type, side);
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
