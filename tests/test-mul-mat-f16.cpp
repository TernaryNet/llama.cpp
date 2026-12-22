// MUL_MAT with F16 weights in the CPU backend against the dot product of the type (the vec_dot of
// ggml_get_type_traits_cpu(GGML_TYPE_F16), F16 by F32) taken for every row and column on its own, bit for bit.
//
// The op may take a block of rows and columns together and convert a piece of a row once for all the columns of the
// block. Each of its dot products must still be the type's dot product to the bit: the same operations in the same
// order, at any thread count, wherever the split of the work falls.
//
// Where the bits are required:
//  - in the reference mode of the backend (use_ref), on every build;
//  - for activations that are a strided view, on every build: no other kernel takes them;
//  - for contiguous activations (F32, or F16 / BF16 that the op converts), on a build whose only product for the pair
//    is the dot product. A build with a matrix kernel for the pair sums in another order, and takes the shapes it
//    likes: there the result must be equal to the bit or within a tolerance of the sum of |w * x|. The kernels are
//    llamafile's: F16 by F32 on x86 with AVX512 or AVX and F16C and on NEON without FP16 arithmetic (they sum in F32:
//    TOL), and F16 by F16 for F16 activations on NEON with FP16 arithmetic (it sums in F16: TOL_F16).
//
// Cases: row lengths around the 64 elements that the dot product converts at a time and around the vector steps, row
// and column counts around the block of 16, activations with more dimensions (the columns of a block lie in different
// matrices of the batch), weights with more than one matrix (broadcast), values of the size of trained weights, values
// over the whole F16 range (subnormal ones and zeros of both signs included; not with F16 activations, whose kernel
// could overflow) and small integers.

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static const double TOL     = 2e-5;
static const double TOL_F16 = 1e-2;

static const int THREADS[] = { 1, 2, 3, 5, 8, 16 };

static int n_fail = 0;
static int n_pass = 0;

static std::mt19937 rng(4321);

enum value_mode { V_TRAINED, V_RANGE, V_INT };
enum act_kind   { A_F32, A_VIEW, A_F16, A_BF16 };

static const char * const VALUE_NAMES[] = { "trained", "range", "int" };
static const char * const ACT_NAMES[]   = { "f32", "view", "f16", "bf16" };

static float rand_weight(value_mode mode) {
    switch (mode) {
        case V_TRAINED: {
            std::normal_distribution<float> nd(0.0f, 0.05f);
            return nd(rng);
        }
        case V_RANGE: {
            // exponents from below the least subnormal F16 (2^-24: these become zeros) to the greatest F16
            std::uniform_real_distribution<float> ue(-27.0f, 15.99f);
            const float v = std::min(std::exp2(ue(rng)), 65504.0f);
            return (rng() & 1) ? v : -v;
        }
        default:
            return (float) ((int) (rng() % 17) - 8);
    }
}

static float rand_act(value_mode mode) {
    switch (mode) {
        case V_TRAINED: {
            std::normal_distribution<float> nd(0.0f, 1.0f);
            return nd(rng);
        }
        case V_RANGE: {
            std::uniform_real_distribution<float> ue(-20.0f, 12.0f);
            const float v = std::exp2(ue(rng));
            return (rng() & 1) ? v : -v;
        }
        default:
            return (float) ((int) (rng() % 9) - 4);
    }
}

struct mm_case {
    int64_t    K;       // the length of a row
    int64_t    M;       // rows of a matrix
    int64_t    N;       // columns: the activations of a matrix of the batch
    int64_t    B2, B3;  // the batch dimensions of the activations
    int64_t    W2;      // matrices in the weights: 1, or a divisor of B2
    act_kind   act;
    value_mode values;
};

static std::string case_name(const mm_case & c) {
    char buf[256];
    snprintf(buf, sizeof(buf), "K=%lld M=%lld N=%lld B=%lldx%lld W2=%lld act=%s values=%s", (long long) c.K, (long long) c.M,
             (long long) c.N, (long long) c.B2, (long long) c.B3, (long long) c.W2, ACT_NAMES[c.act], VALUE_NAMES[c.values]);
    return buf;
}

// The tolerance of the default mode for these activations on this build of the CPU backend: 0 where the dot product
// is the only kernel and the bits are required (see the head of the file).
static double default_tolerance(act_kind act) {
    if (act == A_VIEW) {
        return 0.0;
    }
    if (ggml_cpu_has_avx512() || (ggml_cpu_has_avx() && ggml_cpu_has_f16c())) {
        return TOL;
    }
    if (ggml_cpu_has_neon()) {
        if (!ggml_cpu_has_fp16_va()) {
            return TOL;
        }
        return act == A_F16 ? TOL_F16 : 0.0;
    }
    return 0.0;
}

static void run_case(const mm_case & c) {
    const int64_t n_cols = c.N*c.B2*c.B3;
    const int64_t pad    = 3;  // elements between the columns of a strided view

    const size_t n_bytes = (size_t) (c.K*c.M*c.W2*sizeof(ggml_fp16_t) + (c.K + pad)*n_cols*sizeof(float)*2 + c.M*n_cols*sizeof(float));
    ggml_init_params ip = { 16u*1024*1024 + 16*n_bytes, nullptr, false };
    ggml_context * ctx = ggml_init(ip);

    // the weights, and the activations as the F32 values the dot product is to see
    ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, c.K, c.M, c.W2);
    ggml_fp16_t * wd = (ggml_fp16_t *) w->data;
    for (int64_t i = 0; i < c.K*c.M*c.W2; i++) {
        wd[i] = ggml_fp32_to_fp16(rand_weight(c.values));
    }

    std::vector<float> xv(c.K*n_cols);
    for (float & v : xv) {
        v = rand_act(c.values);
    }

    ggml_tensor * x = nullptr;
    switch (c.act) {
        case A_F32: {
            x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.K, c.N, c.B2, c.B3);
            memcpy(x->data, xv.data(), xv.size()*sizeof(float));
        } break;
        case A_VIEW: {
            ggml_tensor * base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (c.K + pad)*n_cols);
            float * bd = (float *) base->data;
            for (int64_t i = 0; i < (c.K + pad)*n_cols; i++) {
                bd[i] = 1e30f;  // between the columns: a value that would show in any sum
            }
            for (int64_t j = 0; j < n_cols; j++) {
                memcpy(bd + j*(c.K + pad), xv.data() + j*c.K, c.K*sizeof(float));
            }
            const size_t nb1 = (c.K + pad)*sizeof(float);
            x = ggml_view_4d(ctx, base, c.K, c.N, c.B2, c.B3, nb1, nb1*c.N, nb1*c.N*c.B2, 0);
        } break;
        case A_F16: {
            x = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.K, c.N, c.B2, c.B3);
            ggml_fp32_to_fp16_row(xv.data(), (ggml_fp16_t *) x->data, (int64_t) xv.size());
            ggml_fp16_to_fp32_row((const ggml_fp16_t *) x->data, xv.data(), (int64_t) xv.size());
        } break;
        case A_BF16: {
            x = ggml_new_tensor_4d(ctx, GGML_TYPE_BF16, c.K, c.N, c.B2, c.B3);
            ggml_fp32_to_bf16_row(xv.data(), (ggml_bf16_t *) x->data, (int64_t) xv.size());
            ggml_bf16_to_fp32_row((const ggml_bf16_t *) x->data, xv.data(), (int64_t) xv.size());
        } break;
    }

    ggml_tensor * out = ggml_mul_mat(ctx, w, x);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    // the type's dot product of every row and column, and the sum of the sizes of its terms
    const ggml_vec_dot_t dot = ggml_get_type_traits_cpu(GGML_TYPE_F16)->vec_dot;
    std::vector<float>  ref(c.M*n_cols);
    std::vector<double> mag(c.M*n_cols);
    std::vector<float>  wf(c.K);
    for (int64_t j = 0; j < n_cols; j++) {
        const int64_t i2 = (j / c.N) % c.B2;
        const ggml_fp16_t * wm = wd + (i2 / (c.B2 / c.W2))*c.K*c.M;
        const float * xc = xv.data() + j*c.K;
        for (int64_t r = 0; r < c.M; r++) {
            dot((int) c.K, &ref[j*c.M + r], 0, wm + r*c.K, 0, xc, 0, 1);
            ggml_fp16_to_fp32_row(wm + r*c.K, wf.data(), c.K);
            double m = 0.0;
            for (int64_t k = 0; k < c.K; k++) {
                m += std::fabs((double) wf[k]*(double) xc[k]);
            }
            mag[j*c.M + r] = m;
        }
    }

    const double tol_default = default_tolerance(c.act);
    const size_t n_out       = ref.size()*sizeof(float);

    // tol 0: the bits
    auto check = [&](const char * what, int n_threads, double tol) {
        const float * od = (const float *) out->data;
        bool ok = memcmp(od, ref.data(), n_out) == 0;
        int64_t at = -1;
        if (!ok) {
            for (int64_t i = 0; i < (int64_t) ref.size(); i++) {
                const bool same = memcmp(&od[i], &ref[i], sizeof(float)) == 0;
                if (!same && (tol == 0.0 || !(std::fabs((double) od[i] - (double) ref[i]) <= tol*mag[i]))) {
                    at = i;
                    break;
                }
            }
            ok = at < 0;
        }
        if (ok) {
            n_pass++;
        } else {
            n_fail++;
            if (n_fail <= 40) {
                printf("FAIL: %s, %s, %d threads: output %lld (row %lld, column %lld) is %.9g, the dot product gives %.9g\n",
                       case_name(c).c_str(), what, n_threads, (long long) at, (long long) (at % c.M), (long long) (at / c.M),
                       (double) od[at], (double) ref[at]);
            }
        }
    };

    for (int n_threads : THREADS) {
        for (int use_ref = 0; use_ref < 2; use_ref++) {
            if (use_ref && n_threads != 1 && n_threads != 5) {
                continue;
            }
            ggml_cplan plan = ggml_graph_plan(gf, n_threads, nullptr);
            std::vector<uint8_t> work(plan.work_size + 64);
            plan.work_data = work.data();
            plan.use_ref   = use_ref != 0;
            memset(out->data, 0xff, n_out);
            if (ggml_graph_compute(gf, &plan) != GGML_STATUS_SUCCESS) {
                printf("FAIL: %s: the graph did not run\n", case_name(c).c_str());
                n_fail++;
                continue;
            }
            check(use_ref ? "reference mode" : "default mode", n_threads, use_ref ? 0.0 : tol_default);
        }
    }

    ggml_free(ctx);
}

int main(void) {
    ggml_time_init();
    ggml_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    // the type's dot product is called before any graph runs: the backend's tables have to be there
    ggml_cpu_init();

    std::vector<mm_case> shapes;
    // row lengths around the 64 elements of a conversion and around the vector steps
    for (int64_t K : { 1, 5, 16, 63, 64, 65, 100, 127, 128, 129, 200, 1024, 2051 }) {
        shapes.push_back({ K, 19, 21, 1, 1, 1, A_F32, V_TRAINED });
    }
    // rows and columns around the block of 16
    const int64_t counts[][2] = { { 1, 1 }, { 1, 2 }, { 2, 1 }, { 5, 3 }, { 16, 16 }, { 17, 17 }, { 15, 32 }, { 33, 40 }, { 256, 9 }, { 3, 70 }, { 48, 2 } };
    for (const auto & mn : counts) {
        shapes.push_back({ 200, mn[0], mn[1], 1, 1, 1, A_F32, V_TRAINED });
    }
    // the columns of a block in different matrices of the batch
    shapes.push_back({ 130, 18,  5, 3, 2, 1, A_F32, V_TRAINED });
    shapes.push_back({  70,  7, 23, 2, 3, 1, A_F32, V_TRAINED });
    // weights with a matrix for every one or two matrices of the batch
    shapes.push_back({ 130, 18,  5, 4, 1, 2, A_F32, V_TRAINED });
    shapes.push_back({ 130, 18, 19, 3, 1, 3, A_F32, V_TRAINED });
    // the size of a matrix that picks experts
    shapes.push_back({ 2048, 256, 40, 1, 1, 1, A_F32, V_TRAINED });

    int n_cases = 0;
    for (mm_case c : shapes) {
        for (act_kind act : { A_F32, A_VIEW, A_F16, A_BF16 }) {
            for (value_mode values : { V_TRAINED, V_RANGE, V_INT }) {
                if (c.K*c.M*c.N > 4*1000*1000 && (act == A_F16 || act == A_BF16 || values == V_INT)) {
                    continue;
                }
                if (act == A_F16 && values == V_RANGE) {
                    continue;
                }
                c.act    = act;
                c.values = values;
                run_case(c);
                n_cases++;
            }
        }
    }

    printf("%s: %d cases, %d checks pass, %d fail; the bits are required in the default mode for %s\n", n_fail ? "FAIL" : "OK",
           n_cases, n_pass, n_fail,
           default_tolerance(A_F32) == 0.0 ? (default_tolerance(A_F16) == 0.0 ? "every kind of activations" : "all but F16 activations")
                                           : "strided views");
    return n_fail ? 1 : 0;
}
