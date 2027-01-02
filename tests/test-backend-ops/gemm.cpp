#include "common.h"

#include <tuple>
#include <algorithm>
#include <bitset>
#include <cstring>
#include <random>
#include <utility>


// The persistent SYCL weight reorder installs on the first small-batch mul_mat; a
// later >8-column mul_mat on the same weight goes through the fused-dequant GEMM /
// conversion routes, which must decode the reordered layout (regression test for the
// #29107 crash: the plain fused-dequant GEMM decoded standard layout unconditionally).
struct test_mul_mat_reorder_then_big_batch : public test_case {
    // lives in gemm.cpp, also when its output op belongs to another group
    test_group group(ggml_tensor *) override { return TEST_GROUP_GEMM; }

    const ggml_type type;
    const int n; // cols of the big batch
    const int m; // rows

    std::string vars() override {
        return VARS_TO_STR3(type, n, m);
    }

    test_mul_mat_reorder_then_big_batch(ggml_type type = GGML_TYPE_IQ3_S, int n = 64, int m = 64)
        : type(type), n(n), m(m) {}

    double max_nmse_err() override {
        return 5e-4; // same as test_mul_mat
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, type, 1*256, m);
        ggml_set_name(w, "w");

        ggml_tensor * x1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1*256, 1);
        ggml_set_name(x1, "x1");

        ggml_tensor * x2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1*256, n);
        ggml_set_name(x2, "x2");

        ggml_tensor * mm1 = ggml_mul_mat(ctx, w, x1);
        ggml_set_name(mm1, "mm1");

        ggml_tensor * mm2 = ggml_mul_mat(ctx, w, x2);
        ggml_set_name(mm2, "mm2");

        // mm1 is the first source of the final ADD, so the reorder-installing
        // small-batch mul_mat is computed before the big-batch one
        return ggml_add(ctx, ggml_repeat(ctx, mm1, mm2), mm2);
    }
};

// fork: the CPU kernels quantize the activations to 8 bits, other backends may not. The error of that alone exceeds the bound where
// all output values are close to zero, which happens by chance if they are few (one: every tenth time). Such a case with one of
// this fork's types gets positive inputs, which keep the sums large. The cases with more values have weights of both signs,
// and so has test-fork-decode.
static bool few_fork_outputs(ggml_type type, int64_t n_outputs) {
    return type >= GGML_TYPE_P5_0 && n_outputs < 8;
}

// GGML_OP_MUL_MAT
struct test_mul_mat : public test_case {
    // lives in gemm.cpp, its fused cases too
    test_group group(ggml_tensor *) override { return TEST_GROUP_GEMM; }

    const ggml_type type_a;
    const ggml_type type_b;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const std::array<int64_t, 2> bs;  // dims 3 and 4
    const std::array<int64_t, 2> nr;  // repeat in dims 3 and 4
    const std::array<int64_t, 4> per; // permutation of dimensions
    const int64_t k_v; // size of k in memory, resulting in a non-contiguous view for k_v > k, no view for k_v == 0
    const uint32_t o; // number of outputs
    const bool src_overlap; // a and b are overlapping views of the same tensor
    const int64_t m_v; // rows of a in memory, the batches of a are strided for m_v > m, no view for m_v == 0
    const int64_t pad; // bytes after the m_v rows of each batch of a, so nb[2] of a is not a multiple of nb[1]
    const size_t offset_a; // byte offset of the a view when k_v > k or m_v > m
    const bool weights; // a in a weights buffer (CUDA with PDL reads weights early)
    const int scale_gran; // weight scale granularity: 0=default, 1=per-tensor, 2=per-output-channel
    const bool scale_view;

    std::string vars() override {
        std::string s = VARS_TO_STR16(type_a, type_b, m, n, k, bs, nr, per, k_v, o, src_overlap, m_v, pad, offset_a, scale_gran, scale_view);
        if (weights) {
            s += ",weights=1";
        }
        return s;
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        // for blackwell we quantize activations to mxfp4 instead of q8_1 so we add higher tolerance
        if ((type_a == GGML_TYPE_MXFP4 || type_a == GGML_TYPE_NVFP4) &&
                !graph_mul_mat_hi_prec_act(gf, GGML_OP_MUL_MAT) &&
                backend_has_feature(backend, "BLACKWELL_NATIVE_FP4")) {
            return 2e-2;
        }
        // src1 may be converted to FP8 (cuBLASLt above 8 columns, Vulkan fp8 matmul at any n)
        if (type_a == GGML_TYPE_F8_E4M3 && backend_has_feature(backend, "NATIVE_FP8")) {
            return 5e-3;
        }
        return max_nmse_err();
    }

    int64_t grad_nmax() override {
        return 20000;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * m * n * k * bs[0] * nr[0] * bs[1] * nr[1];
    }

    test_mul_mat(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int64_t m = 32, int64_t n = 32, int64_t k = 32,
            std::array<int64_t, 2> bs = {10, 10},
            std::array<int64_t, 2> nr = {2, 2},
            std::array<int64_t, 4> per = {0, 1, 2, 3},
            int64_t k_v = 0, uint32_t o = 1, bool src_overlap = false, int64_t m_v = 0, int64_t pad = 0, size_t offset_a = 0, bool weights = false, int scale_gran = 0, bool scale_view = false)
        : type_a(type_a), type_b(type_b), m(m), n(n), k(k), bs(bs), nr(nr), per(per), k_v(k_v), o(o), src_overlap(src_overlap), m_v(m_v), pad(pad), offset_a(offset_a), weights(weights), scale_gran(scale_gran), scale_view(scale_view) {}

    bool use_weight_context() override {
        return weights;
    }

    void initialize_tensors(ggml_context * ctx) override {
        const bool few = few_fork_outputs(type_a, m*n*bs[0]*nr[0]*bs[1]*nr[1]);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, few ? 0.1f : -1.0f, 1.0f);
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        return build_graph(ctx, ctx);
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_context * ctx_a = weights ? ctx_weights : ctx;
        GGML_ASSERT(ctx_a);

        // C^T = A * B^T: (k, m) * (k, n) => (m, n)
        ggml_tensor * a;
        ggml_tensor * b;

        const int npermuted = (per[0] != 0) + (per[1] != 1) + (per[2] != 2) + (per[3] != 3);
        if (npermuted > 0) {
            GGML_ASSERT(npermuted == 2);
            GGML_ASSERT(k_v == 0); // not handled
            GGML_ASSERT(m_v == 0); // not handled
            GGML_ASSERT(!ggml_is_quantized(type_a) || per[0] == 0);
            GGML_ASSERT(!ggml_is_quantized(type_b) || per[0] == 0);

            // Create tensors with the permuted dimensions, then permute them back to the dimensions given by m,n,k.
            const int64_t ne_a[4] = {k, m, bs[0],       bs[1]};
            const int64_t ne_b[4] = {k, n, bs[0]*nr[0], bs[1]*nr[1]};

            a = ggml_new_tensor_4d(ctx_a, type_a, ne_a[per[0]], ne_a[per[1]], ne_a[per[2]], ne_a[per[3]]);
            b = ggml_new_tensor_4d(ctx, type_b, ne_b[per[0]], ne_b[per[1]], ne_b[per[2]], ne_b[per[3]]);
            if (!ggml_is_quantized(type_a)) {
                // with weights, a is not a param: the backends do not treat params as constant weights
                if (bs[1] == 1 && nr[1] == 1 && !weights) {
                    ggml_set_param(a);
                }
                ggml_set_param(b);
            }
            ggml_set_name(a, "a");
            ggml_set_name(b, "b");

            a = ggml_permute(ctx, a, per[0], per[1], per[2], per[3]);
            b = ggml_permute(ctx, b, per[0], per[1], per[2], per[3]);
            ggml_set_name(a, "a_permuted");
            ggml_set_name(b, "b_permuted");
        } else if (src_overlap) {
            GGML_ASSERT(type_a == type_b);
            GGML_ASSERT(k_v == 0);
            GGML_ASSERT(m_v == 0);
            GGML_ASSERT(ctx_a == ctx); // not handled: b is a view of the same tensor

            // a and b are interleaved views of the same tensor: (e.g. fused QKV in MiniMax-01)
            ggml_tensor * base = ggml_new_tensor_4d(ctx, type_a, 2*k, std::max(m, n), bs[0]*nr[0], bs[1]*nr[1]);
            ggml_set_name(base, "base");

            a = ggml_view_4d(ctx, base, k, m, bs[0],       bs[1],       base->nb[1], base->nb[2], base->nb[3], 0);
            b = ggml_view_4d(ctx, base, k, n, bs[0]*nr[0], bs[1]*nr[1], base->nb[1], base->nb[2], base->nb[3], k*ggml_type_size(type_a));
            ggml_set_name(a, "a");
            ggml_set_name(b, "b");
        } else {
            const int64_t k_physical = k_v == 0 ? k : k_v;
            const int64_t m_physical = m_v == 0 ? m : m_v + (pad != 0);
            a = ggml_new_tensor_4d(ctx_a, type_a, k_physical, m_physical, bs[0], bs[1]);
            b = ggml_new_tensor_4d(ctx, type_b, k_physical, n,          bs[0]*nr[0], bs[1]*nr[1]);

            if (!ggml_is_quantized(type_a)) {
                // with weights, a is not a param: the backends do not treat params as constant weights
                if (bs[1] == 1 && nr[1] == 1 && !weights) {
                    ggml_set_param(a);
                }
                ggml_set_param(b);
            }

            if (k_v != 0) {
                GGML_ASSERT(k_v > k);
                GGML_ASSERT(offset_a <= ggml_row_size(type_a, k_v) - ggml_row_size(type_a, k));
                a = ggml_view_4d(ctx, a, k, m, bs[0],       bs[1],       a->nb[1], a->nb[2], a->nb[3], offset_a);
                b = ggml_view_4d(ctx, b, k, n, bs[0]*nr[0], bs[1]*nr[1], b->nb[1], b->nb[2], b->nb[3], 0);
            }
            if (m_v != 0) {
                GGML_ASSERT(m_v > m);
                GGML_ASSERT(pad < (int64_t) a->nb[1]);
                GGML_ASSERT(k_v != 0 || offset_a <= (m_v - m)*a->nb[1]);
                a = ggml_view_4d(ctx, a, k, m, bs[0], bs[1], a->nb[1], m_v*a->nb[1] + pad, a->nb[3], k_v == 0 ? offset_a : 0);
            }
            ggml_set_name(a, "a");
            ggml_set_name(b, "b");
        }

        ggml_tensor * s = nullptr;
        if (scale_gran == 2) {
            s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, m);
        } else if (scale_gran == 1 || ggml_needs_scale(type_a)) {
            s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        }
        if (s && scale_view) {
            s = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2, s->ne[0], s->ne[1]);
            s = ggml_view_3d(ctx, s, 1, s->ne[1], s->ne[2], s->nb[1], s->nb[2], sizeof(float));
            s = ggml_permute(ctx, s, 2, 0, 1, 3);
        }
        if (s) {
            ggml_set_name(s, "s");
        }

        ggml_tensor * out = ggml_mul_mat_ext(ctx, a, b, s, nullptr);
        ggml_set_name(out, "out");
        for (uint32_t i = 1; i < o; ++i) {
            ggml_tensor * out2 = ggml_mul_mat_ext(ctx, a, b, s, nullptr);
            ggml_set_name(out2, "out2");
            out = ggml_add(ctx, out, out2);
        }

        return out;
    }

    bool run_whole_graph() override { return o > 1; }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// MUL_MAT with the result type set by ggml_set_compute_type, then changed by ggml_set_type if set_type is given
struct test_mul_mat_compute_type : public test_mul_mat {
    const ggml_type type_dst;
    const ggml_type set_type; // GGML_TYPE_COUNT: no ggml_set_type

    test_mul_mat_compute_type(ggml_type type_dst, ggml_type type_a, ggml_type type_b, int64_t m, int64_t n, int64_t k,
            std::array<int64_t, 2> bs = {1, 1}, std::array<int64_t, 2> nr = {1, 1}, int scale_gran = 0,
            ggml_type set_type = GGML_TYPE_COUNT)
        : test_mul_mat(type_a, type_b, m, n, k, bs, nr, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, scale_gran),
          type_dst(type_dst), set_type(set_type) {}

    std::string vars() override {
        std::string s = test_mul_mat::vars() + "," + VAR_TO_STR(type_dst);
        if (set_type != GGML_TYPE_COUNT) {
            s += "," + VAR_TO_STR(set_type);
        }
        return s;
    }

    using test_mul_mat::build_graph;
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_set_compute_type(ctx, type_dst);
        ggml_tensor * out = test_mul_mat::build_graph(ctx, ctx_weights);
        ggml_set_compute_type(ctx, GGML_TYPE_F32);
        if (set_type != GGML_TYPE_COUNT) {
            ggml_set_type(out, set_type);
        }
        return out;
    }
};

// fork: MUL_MAT of the fork's ternary and nine-level types held to the CPU at an NMSE of 1e-10 (MUL_MAT's own is 5e-4).
// Each 32-value block of the activations is whole numbers -127..127 (127 among them) times a scale d that fp16 holds
// exactly (k 2^-14, k in 1025..2047, not a power of two): the CPU's Q8_0 and CUDA's q8_1 then hold the same integers,
// and the scale is the same whether a path keeps it as fp16 (the CPU, q8_1's ds.x) or as a float (MMQ's D4 layout),
// so the backends' sums are the same integers, apart in float rounding only. d * sum(q8) is not exact in fp16, so a
// kernel that dots code + k and takes k d8 sum(q8) off through q8_1's fp16 ds.y keeps its rounding here: every other
// block's values are of one sign (32..127, or their negatives), whose large sums that subtraction cancels against.
// Such mat-vec kernels were ~3e-4 off a row of a real model; here they are an NMSE of ~1e-6 (a desk emulation of both
// arithmetics on these inputs: 5e-7..1.6e-6, the exact sums 1e-14). With power-of-two scales and small sums, d8 sum(q8)
// was exact in fp16, and the old kernels passed: these inputs are what make the test fail before the fix.
struct test_mul_mat_exact : public test_mul_mat {
    test_mul_mat_exact(ggml_type type_a, int64_t m, int64_t n, int64_t k)
        : test_mul_mat(type_a, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}) {}

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_EXACT";
    }

    double max_nmse_err() override {
        return 1e-10;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        // Metal's matrix kernels, which take the most columns, read weights and activations as half floats: 3e-8 to 8e-8 here on an M4, for
        // Q4_0 and Q8_0 as for the packed types. The few values of a single row can all lie near zero, where the rounding
        // of their sums weighs more
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        // so do Vulkan's, from 9 columns on: up to 6e-6 on an RTX PRO 6000
        if (n > 8 && strcmp(ggml_backend_reg_name(reg), "Vulkan") == 0) {
            return 1e-5;
        }
        return (n > 16 && strcmp(ggml_backend_reg_name(reg), "MTL") == 0) || m == 1 ? 1e-6 : 1e-10;
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_mul_mat::initialize_tensors(ctx);
        std::mt19937 rng(20261224);
        std::uniform_int_distribution<int> code(-127, 127);
        std::uniform_int_distribution<int> one_sign(32, 127);
        std::uniform_int_distribution<int> scale_k(1025, 2047);
        std::uniform_int_distribution<int> top(0, 31);
        std::uniform_int_distribution<int> coin(0, 1);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "b") != 0) {
                continue;
            }
            GGML_ASSERT(t->type == GGML_TYPE_F32 && t->ne[0] % 32 == 0 && ggml_is_contiguous(t));
            const int64_t ne = ggml_nelements(t);
            std::vector<float> data(ne);
            for (int64_t i0 = 0; i0 < ne; i0 += 32) {
                const float scale = ldexpf((float) scale_k(rng), -14);
                const bool biased = (i0 / 32) % 2 == 1;
                const int sign = coin(rng) ? 1 : -1;
                const int j_top = top(rng);
                for (int j = 0; j < 32; ++j) {
                    const int q = j == j_top ? 127 * (biased ? sign : 1) : (biased ? sign * one_sign(rng) : code(rng));
                    data[i0 + j] = (float) q * scale;
                }
            }
            ggml_backend_tensor_set(t, data.data(), 0, ne * sizeof(float));
        }
    }
};

// GGML_HINT_SRC0_IS_HADAMARD
struct test_mul_mat_hadamard : public test_mul_mat {
    const ggml_type type_dst;

    test_mul_mat_hadamard(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int64_t m = 32, int64_t n = 32, int64_t k = 32,
            std::array<int64_t, 2> bs = {1, 1},
            std::array<int64_t, 2> nr = {1, 1},
            ggml_type type_dst = GGML_TYPE_F32)
        : test_mul_mat(type_a, type_b, m, n, k, bs, nr), type_dst(type_dst) {
            GGML_ASSERT(type_a == GGML_TYPE_F32);
        }

    std::string vars() override {
        std::string s = test_mul_mat::vars();
        if (type_dst != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type_dst);
        }
        return s;
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_set_compute_type(ctx, type_dst);
        ggml_tensor * out = test_mul_mat::build_graph(ctx, ctx_weights);
        ggml_set_compute_type(ctx, GGML_TYPE_F32);
        // Find the mul_mat op in the graph and set the hint
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT) {
                ggml_mul_mat_set_hint(t, GGML_HINT_SRC0_IS_HADAMARD);
            }
        }
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "a") == 0) {
                const int64_t n_cols = t->ne[0];
                const int64_t n_rows = ggml_nrows(t);
                std::vector<float> data(n_cols * n_rows);
                float scale = 1.0f / sqrtf((float)n_cols);
                for (int64_t r = 0; r < n_rows; r++) {
                    float * row_data = data.data() + r * n_cols;
                    for (int64_t i = 0; i < n_cols; i++) {
                        int pop = 0;
                        int64_t val = r & i;
                        while (val) {
                            pop += (val & 1);
                            val >>= 1;
                        }
                        row_data[i] = (pop % 2 == 0) ? scale : -scale;
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(float));
            } else if (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16) {
                init_tensor_uniform(t);
            }
        }
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_HADAMARD";
    }
};

// FP4 W4A8 path (GGML_PREC_Q8 on src1 disallows 4-bit activations), or with prec = GGML_PREC_Q4 the W4A4 path requested by the graph
struct test_mul_mat_w4a8 : public test_mul_mat {
    const ggml_prec prec;

    test_mul_mat_w4a8(ggml_type type_a = GGML_TYPE_NVFP4, ggml_type type_b = GGML_TYPE_F32,
            int64_t m = 32, int64_t n = 32, int64_t k = 256,
            std::array<int64_t, 2> bs = {1, 1},
            std::array<int64_t, 2> nr = {1, 1},
            ggml_prec prec = GGML_PREC_Q8)
        : test_mul_mat(type_a, type_b, m, n, k, bs, nr), prec(prec) {}
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * out = test_mul_mat::build_graph(ctx, ctx_weights);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT) {
                ggml_prec_set_src(t, prec, 1);
            }
        }
        return out;
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return prec == GGML_PREC_Q4 ? "MUL_MAT_W4A4_REQ" : "MUL_MAT_W4A8";
    }
};

// src1 GGML_PREC_BF16: the implementation may keep src1 in F32 or BF16, but must not convert it down to F16,
// which cannot hold the src1 values that the BF16 range allows
struct test_mul_mat_prec_src1_bf16 : public test_mul_mat {
    test_mul_mat_prec_src1_bf16(ggml_type type_a = GGML_TYPE_F32, int64_t m = 64, int64_t n = 32, int64_t k = 256,
            std::array<int64_t, 2> bs = {1, 1},
            std::array<int64_t, 2> nr = {1, 1})
        : test_mul_mat(type_a, GGML_TYPE_F32, m, n, k, bs, nr) {}
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * out = test_mul_mat::build_graph(ctx, ctx_weights);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT) {
                ggml_prec_set_src(t, GGML_PREC_BF16, 1);
            }
        }
        return out;
    }
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "b") == 0) {
                init_tensor_uniform(t, -1e6f, 1e6f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_PREC_SRC1_BF16";
    }
};

// src1 GGML_PREC_F32: the implementation can not convert src1 or the F32 src0 tiles down to F16 or TF32
struct test_mul_mat_prec_src1_f32 : public test_mul_mat {
    test_mul_mat_prec_src1_f32(ggml_type type_a = GGML_TYPE_F32, int64_t m = 64, int64_t n = 32, int64_t k = 256,
            std::array<int64_t, 2> bs = {1, 1},
            std::array<int64_t, 2> nr = {1, 1})
        : test_mul_mat(type_a, GGML_TYPE_F32, m, n, k, bs, nr) {}
    double max_nmse_err() override {
        return 1e-10;
    }
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * out = test_mul_mat::build_graph(ctx, ctx_weights);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT) {
                ggml_prec_set_src(t, GGML_PREC_F32, 1);
            }
        }
        return out;
    }
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "b") == 0) {
                init_tensor_uniform(t, -1e6f, 1e6f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_PREC_SRC1_F32";
    }
};

// src1 GGML_PREC_BF16 with src0 values outside the F16 range: the F32 src0 tiles must not be downcast to F16
struct test_mul_mat_prec_src1_bf16_src0 : public test_mul_mat_prec_src1_bf16 {
    test_mul_mat_prec_src1_bf16_src0(ggml_type type_a = GGML_TYPE_F32, int64_t m = 64, int64_t n = 32, int64_t k = 256,
            std::array<int64_t, 2> bs = {1, 1},
            std::array<int64_t, 2> nr = {1, 1})
        : test_mul_mat_prec_src1_bf16(type_a, m, n, k, bs, nr) {}
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "a") == 0) {
                init_tensor_uniform(t, -1e6f, 1e6f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_PREC_SRC1_BF16_SRC0";
    }
};

// FP4 native W4A4 path (default precision)
struct test_mul_mat_w4a4 : public test_mul_mat {
    test_mul_mat_w4a4(ggml_type type_a = GGML_TYPE_NVFP4, ggml_type type_b = GGML_TYPE_F32,
            int64_t m = 32, int64_t n = 32, int64_t k = 256,
            std::array<int64_t, 2> bs = {1, 1},
            std::array<int64_t, 2> nr = {1, 1})
        : test_mul_mat(type_a, type_b, m, n, k, bs, nr) {}
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_W4A4";
    }
};

// GGML_OP_MUL_MAT on a weight that an earlier mat-vec used: a backend that reorders the weight on
// its first mat-vec must compute the wider product from the reordered layout. The second input
// depends on the first product, so the mat-vec runs first.
struct test_mul_mat_reused_weight : public test_case {
    const ggml_type type_a;
    const int64_t   k;
    const int64_t   n;

    std::string vars() override {
        return VARS_TO_STR3(type_a, k, n);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * k * k * n;
    }

    test_mul_mat_reused_weight(ggml_type type_a = GGML_TYPE_Q8_0, int64_t k = 256, int64_t n = 128)
        : type_a(type_a), k(k), n(n) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, type_a, k, k);
        ggml_set_name(w, "w");
        ggml_tensor * x1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
        ggml_set_name(x1, "x1");
        ggml_tensor * y1 = ggml_mul_mat(ctx, w, x1);
        ggml_set_name(y1, "y1");
        ggml_tensor * xn = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_set_name(xn, "xn");
        // scaled down so that the shared y1 term does not hide errors in single columns
        ggml_tensor * xb = ggml_add(ctx, xn, ggml_scale(ctx, y1, 1.0f / k));
        ggml_set_name(xb, "xb");
        ggml_tensor * out = ggml_mul_mat(ctx, w, xb);
        ggml_set_name(out, "out");
        return out;
    }
};

// fork: a product computed in two parts of its rows, each with its part of the rows' factors, as two devices would
struct test_mul_mat_row_parts : public test_case {
    const ggml_type type;
    const int64_t m, m0, n, k;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ROW_PARTS";
    }

    std::string vars() override {
        return VARS_TO_STR5(type, m, m0, n, k);
    }

    bool run_whole_graph() override { return true; }

    test_mul_mat_row_parts(ggml_type type, int64_t m, int64_t m0, int64_t n, int64_t k) : type(type), m(m), m0(m0), n(n), k(k) {}

    double max_nmse_err() override { return 5e-4; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, type, k, m);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_tensor * s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, m);
        ggml_set_name(a, "a");
        ggml_set_name(b, "b");
        ggml_set_name(s, "s");
        auto part = [&](int64_t row, int64_t rows) {
            return ggml_mul_mat_ext(ctx, ggml_view_2d(ctx, a, k, rows, a->nb[1], row*a->nb[1]), b,
                ggml_view_1d(ctx, s, rows, row*s->nb[0]), nullptr);
        };
        ggml_tensor * out = ggml_concat(ctx, part(0, m0), part(m0, m - m0), 0);
        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_MUL_MAT_ID
struct test_mul_mat_id : public test_case {
    const ggml_type type_a;
    const ggml_type type_b;
    const int n_mats;
    const int n_used;
    const bool b; // broadcast b matrix
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const int64_t m_v; // rows of as in memory, the experts of as are strided for m_v > m, no view for m_v == 0
    const bool ids_offset;
    const bool skip; // set some ids to a negative value
    const int scale_gran; // weight scale granularity: 0=default, 1=per-expert scalar, 2=per-channel-per-expert, 3=per-tensor scalar
    const bool scale_view;

    std::string vars() override {
        return VARS_TO_STR13(type_a, type_b, n_mats, n_used, b, m, n, k, m_v, ids_offset, skip, scale_gran, scale_view);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        // for blackwell we quantize activations to mxfp4 instead of q8_1 so we add higher tolerance
        if ((type_a == GGML_TYPE_MXFP4 || type_a == GGML_TYPE_NVFP4) &&
                !graph_mul_mat_hi_prec_act(gf, GGML_OP_MUL_MAT_ID) &&
                backend_has_feature(backend, "BLACKWELL_NATIVE_FP4")) {
            return 2e-2;
        }
        // src1 may be converted to FP8 (cuBLASLt above 8 columns, Vulkan fp8 matmul at any n)
        if (type_a == GGML_TYPE_F8_E4M3 && backend_has_feature(backend, "NATIVE_FP8")) {
            return 5e-3;
        }
        return max_nmse_err();
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * m * k * n * n_used;
    }

    test_mul_mat_id(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int n_mats = 8, int n_used = 2, bool b = false,
            int64_t m = 32, int64_t n = 32, int64_t k = 32,
            int64_t m_v = 0, bool ids_offset = false, bool skip = false, int scale_gran = 0, bool scale_view = false)
        : type_a(type_a), type_b(type_b), n_mats(n_mats), n_used(n_used), b(b),
            m(m), n(n), k(k), m_v(m_v), ids_offset(ids_offset), skip(skip), scale_gran(scale_gran), scale_view(scale_view) {
            GGML_ASSERT(n_used <= n_mats);
            GGML_ASSERT(m_v == 0 || m_v > m);
        }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        // C^T = A * B^T: (k, m) * (k, n) => (m, n)
        ggml_tensor * as = ggml_new_tensor_3d(ctx, type_a, k, m_v == 0 ? m : m_v, n_mats);
        if (m_v != 0) {
            as = ggml_view_3d(ctx, as, k, m, n_mats, as->nb[1], as->nb[2], 0);
        }
        ggml_set_name(as, "as");

        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_mats + int(ids_offset), n);
        ggml_set_name(ids, "ids");
        if (n_used != n_mats || ids_offset) {
            ids = ggml_view_2d(ctx, ids, n_used, n, ids->nb[1], ids_offset ? sizeof(int32_t) : 0);
            ggml_set_name(ids, "view_of_ids");
        }

        ggml_tensor * b = ggml_new_tensor_3d(ctx, type_b, k, this->b ? 1 : n_used, n);
        ggml_set_name(b, "b");

        ggml_tensor * s = nullptr;
        if (scale_gran == 3) {
            s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        } else if (scale_gran == 2) {
            s = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, m, n_mats);
        } else if (scale_gran == 1 || ggml_needs_scale(type_a)) {
            s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_mats);
        }
        if (s && skip && !scale_view && scale_gran != 3) {
            const int64_t n_channels = scale_gran == 2 ? m : 1;
            ggml_tensor * storage = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_channels, n_mats + 1);
            ggml_set_name(storage, "scale_storage");
            s = scale_gran == 2 ? ggml_view_2d(ctx, storage, m, n_mats, storage->nb[1], storage->nb[1]) :
                ggml_view_1d(ctx, storage, n_mats, sizeof(float));
        }
        if (s && scale_view) {
            s = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2, s->ne[0], s->ne[1]);
            s = ggml_view_3d(ctx, s, 1, s->ne[1], s->ne[2], s->nb[1], s->nb[2], sizeof(float));
            s = ggml_permute(ctx, s, 2, 0, 1, 3);
        }
        if (s) {
            ggml_set_name(s, "s");
        }

        ggml_tensor * out = ggml_mul_mat_id_ext(ctx, as, b, ids, s, nullptr);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        init_mul_mat_id_tensors(ctx, n_mats, skip);
        if (ggml_tensor * storage = ggml_get_tensor(ctx, "scale_storage")) {
            // A skipped expert must not read the scale row before the view.
            std::vector<float> prefix(storage->ne[0], NAN);
            ggml_backend_tensor_set(storage, prefix.data(), 0, prefix.size()*sizeof(float));
        }
        if (scale_gran == 3 || few_fork_outputs(type_a, m*n*n_used)) {
            for (const char * name : {"as", "b"}) {
                init_tensor_uniform(ggml_get_tensor(ctx, name), 0.1f, 1.0f);
            }
        }
        if (scale_gran == 3) {
            // Infinity exposes scaling of skipped zeros. A finite scale exposes repeated scaling.
            const float s = skip ? INFINITY : 4.0f;
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "s"), &s, 0, sizeof(float));
        }
    }

    void reinit_perf_iter(ggml_context * ctx) override {
        init_mul_mat_id_ids(ctx, n_mats, skip);
    }
};

// fork: MUL_MAT_ID on a folded input, as a model with Hadamard-folded experts computes it (build_hadamard_input): the
// input times its +1/-1 signs, the normalized block Walsh-Hadamard transform of each block of `blk` (a MUL_MAT with
// the Hadamard hint), then the expert product with a per-channel per-expert weight scale. The block is the largest
// power of two dividing k: 64 at 1856, 128 at 2688.
struct test_mul_mat_id_folded : public test_case {
    const ggml_type type_a;
    const int n_mats;
    const int n_used;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const int64_t blk;

    std::string vars() override {
        return VARS_TO_STR7(type_a, n_mats, n_used, m, n, k, blk);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_mul_mat_id_folded(ggml_type type_a = GGML_TYPE_T3_2, int n_mats = 8, int n_used = 2,
            int64_t m = 32, int64_t n = 4, int64_t k = 768)
        : type_a(type_a), n_mats(n_mats), n_used(n_used), m(m), n(n), k(k), blk(std::min<int64_t>(k & -k, 1024)) {
            GGML_ASSERT(n_used <= n_mats);
        }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * as = ggml_new_tensor_3d(ctx, type_a, k, m, n_mats);
        ggml_set_name(as, "as");
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_mats, n);
        ggml_set_name(ids, "ids");
        if (n_used != n_mats) {
            ids = ggml_view_2d(ctx, ids, n_used, n, ids->nb[1], 0);
            ggml_set_name(ids, "view_of_ids");
        }
        // the activation [k, 1, n], read by every used expert, as the routed experts read theirs
        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, 1, n);
        ggml_set_name(x, "x");
        ggml_tensor * signs = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
        ggml_set_name(signs, "signs");
        ggml_tensor * had = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, blk, blk);
        ggml_set_name(had, "had");
        ggml_tensor * rot = ggml_mul_mat(ctx, had, ggml_reshape_2d(ctx, ggml_mul(ctx, x, signs), blk, k / blk * n));
        ggml_mul_mat_set_hint(rot, GGML_HINT_SRC0_IS_HADAMARD);
        ggml_tensor * b = ggml_reshape_3d(ctx, rot, k, 1, n);
        ggml_tensor * s = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, m, n_mats);
        ggml_set_name(s, "s");
        ggml_tensor * out = ggml_mul_mat_id_ext(ctx, as, b, ids, s, nullptr);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        init_mul_mat_id_tensors(ctx, n_mats);
        std::vector<float> h(blk * blk);
        const float scale = 1.0f / sqrtf((float) blk);
        for (int64_t r = 0; r < blk; r++) {
            for (int64_t i = 0; i < blk; i++) {
                h[r * blk + i] = std::bitset<64>(r & i).count() % 2 == 0 ? scale : -scale;
            }
        }
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "had"), h.data(), 0, h.size() * sizeof(float));
        std::vector<float> sg(k);
        for (int64_t i = 0; i < k; i++) {
            sg[i] = (i * 2654435761u >> 13) & 1 ? 1.0f : -1.0f;
        }
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "signs"), sg.data(), 0, sg.size() * sizeof(float));
        // per-channel per-expert scales near 1
        init_tensor_uniform(ggml_get_tensor(ctx, "s"), 0.5f, 2.0f);
    }
};

// MUL_MAT_ID with skipped slots (id -1: the slot's row of the result is zero) and repeated ids, in fixed patterns per
// token t and slot i (only the n_used slots that the view uses are set):
//   0: -1 where (i + t) % 3 != 2: two or more -1 in every token for n_used >= 3, all or one -1 for n_used = 2
//   1: every third token has all of its slots -1, the other tokens use distinct experts
//   2: valid ids repeated within a token (each slot one of two experts), no -1
//   3: -1 mixed with repeated valid ids; every fifth token all -1, every seventh token one expert in all slots
//   4: all slots of all tokens -1
//   5: other negative ids (-2, INT32_MIN) next to -1 and valid ids, every fourth token all negative (every
//      negative id skips, on the CPU and on CUDA)
struct test_mul_mat_id_skip : public test_mul_mat_id {
    const int pattern;

    test_mul_mat_id_skip(ggml_type type_a, int n_mats, int n_used, bool b, int64_t m, int64_t n, int64_t k, int pattern)
        : test_mul_mat_id(type_a, GGML_TYPE_F32, n_mats, n_used, b, m, n, k), pattern(pattern) {}

    std::string vars() override {
        return test_mul_mat_id::vars() + ",pattern=" + std::to_string(pattern);
    }

    void fill_ids(ggml_context * ctx) {
        std::default_random_engine rng(4321 + pattern);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type != GGML_TYPE_I32 || ggml_is_view_op(t->op)) {
                continue;
            }
            for (int64_t r = 0; r < ggml_nrows(t); r++) {
                std::vector<int32_t> data(t->ne[0]);
                for (int i = 0; i < t->ne[0]; i++) {
                    data[i] = i % n_mats;
                }
                std::shuffle(data.begin(), data.end(), rng);
                const int32_t e0 = rng() % n_mats;
                const int32_t e1 = rng() % n_mats;
                for (int i = 0; i < n_used; i++) {
                    switch (pattern) {
                        case 0: if ((i + r) % 3 != 2) { data[i] = -1; } break;
                        case 1: if (r % 3 == 0) { data[i] = -1; } break;
                        case 2: data[i] = rng() % 2 ? e0 : e1; break;
                        case 3: {
                            const int u = rng() % 3;
                            data[i] = r % 5 == 0 ? -1 : r % 7 == 3 ? e0 : u == 0 ? -1 : u == 1 ? e0 : e1;
                        } break;
                        case 5: {
                            const int32_t neg[3] = { -1, -2, INT32_MIN };
                            if (r % 4 == 1 || (i + r) % 2 == 0) { data[i] = neg[(i + r) % 3]; }
                        } break;
                        default: data[i] = -1; break;
                    }
                }
                ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
            }
        }
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type != GGML_TYPE_I32) {
                init_tensor_uniform(t);
            }
        }
        fill_ids(ctx);
    }

    void reinit_perf_iter(ggml_context * ctx) override {
        fill_ids(ctx);
    }
};

// MUL_MAT_ID with the result type set by ggml_set_compute_type, then changed by ggml_set_type if set_type is given
struct test_mul_mat_id_compute_type : public test_mul_mat_id {
    const ggml_type type_dst;
    const ggml_type set_type; // GGML_TYPE_COUNT: no ggml_set_type

    test_mul_mat_id_compute_type(ggml_type type_dst, ggml_type type_a, ggml_type type_b, int n_mats, int n_used, bool b,
            int64_t m, int64_t n, int64_t k, int scale_gran = 0, ggml_type set_type = GGML_TYPE_COUNT, bool skip = false)
        : test_mul_mat_id(type_a, type_b, n_mats, n_used, b, m, n, k, 0, false, skip, scale_gran),
          type_dst(type_dst), set_type(set_type) {}

    std::string vars() override {
        std::string s = test_mul_mat_id::vars() + "," + VAR_TO_STR(type_dst);
        if (set_type != GGML_TYPE_COUNT) {
            s += "," + VAR_TO_STR(set_type);
        }
        return s;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_set_compute_type(ctx, type_dst);
        ggml_tensor * out = test_mul_mat_id::build_graph(ctx);
        ggml_set_compute_type(ctx, GGML_TYPE_F32);
        if (set_type != GGML_TYPE_COUNT) {
            ggml_set_type(out, set_type);
        }
        return out;
    }
};

// MUL_MAT_ID with expert ids repeated within a token's row
struct test_mul_mat_id_dup : public test_mul_mat_id {
    using test_mul_mat_id::test_mul_mat_id;
    std::string vars() override { return test_mul_mat_id::vars() + ",dup=1"; }
    void initialize_tensors(ggml_context * ctx) override {
        std::default_random_engine rng(1234);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                if (ggml_is_view_op(t->op)) { continue; }
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    std::vector<int32_t> data(t->ne[0]);
                    for (int i = 0; i < t->ne[0]; i++) {
                        data[i] = (rng() % 4 == 0) ? (int32_t) (rng() % n_mats) : 0;   // repeated ids, mostly expert 0
                    }
                    if (r == ggml_nrows(t) - 1) {
                        data[ids_offset ? 1 : 0] = n_mats - 1;
                    }
                    ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
                }
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// MUL_MAT_ID with weights beyond the f16 range (|w| up to 1e5), which a BF16 weight can hold
struct test_mul_mat_id_wide_range : public test_mul_mat_id {
    using test_mul_mat_id::test_mul_mat_id;
    std::string vars() override { return test_mul_mat_id::vars() + ",wide_range=1"; }
    void initialize_tensors(ggml_context * ctx) override {
        test_mul_mat_id::initialize_tensors(ctx);
        init_tensor_uniform(ggml_get_tensor(ctx, "as"), -1e5f, 1e5f);
    }
};

// MUL_MAT_ID with all slots skipped, the result is all zeros
struct test_mul_mat_id_skip_all : public test_mul_mat_id {
    using test_mul_mat_id::test_mul_mat_id;
    std::string vars() override { return test_mul_mat_id::vars() + ",skip_all=1"; }
    void initialize_tensors(ggml_context * ctx) override {
        test_mul_mat_id::initialize_tensors(ctx);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32 && !ggml_is_view_op(t->op)) {
                std::vector<int32_t> data(ggml_nelements(t), -1);
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            }
        }
    }
};

// FP4 W4A8 path on the MoE path (GGML_PREC_Q8 on src1 disallows 4-bit activations)
struct test_mul_mat_id_w4a8 : public test_mul_mat_id {
    test_mul_mat_id_w4a8(ggml_type type_a = GGML_TYPE_NVFP4, ggml_type type_b = GGML_TYPE_F32,
            int n_mats = 8, int n_used = 2, bool b = false,
            int64_t m = 32, int64_t n = 32, int64_t k = 256)
        : test_mul_mat_id(type_a, type_b, n_mats, n_used, b, m, n, k) {}
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * out = test_mul_mat_id::build_graph(ctx);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT_ID) {
                ggml_prec_set_src(t, GGML_PREC_Q8, 1);
            }
        }
        return out;
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ID_W4A8";
    }
};

// src1 GGML_PREC_BF16: the implementation may keep src1 in F32 or BF16, but must not convert it down to F16
struct test_mul_mat_id_prec_src1_bf16 : public test_mul_mat_id {
    test_mul_mat_id_prec_src1_bf16(ggml_type type_a = GGML_TYPE_F32,
            int n_mats = 8, int n_used = 2, bool b = false,
            int64_t m = 32, int64_t n = 32, int64_t k = 256)
        : test_mul_mat_id(type_a, GGML_TYPE_F32, n_mats, n_used, b, m, n, k) {}
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * out = test_mul_mat_id::build_graph(ctx);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT_ID) {
                ggml_prec_set_src(t, GGML_PREC_BF16, 1);
            }
        }
        return out;
    }
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                continue;
            }
            if (strcmp(t->name, "b") == 0) {
                init_tensor_uniform(t, -1e6f, 1e6f);
            } else {
                init_tensor_uniform(t);
            }
        }
        init_mul_mat_id_ids(ctx, n_mats, skip);
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ID_PREC_SRC1_BF16";
    }
};

struct test_mul_mat_id_prec_src1_f32 : public test_mul_mat_id {
    test_mul_mat_id_prec_src1_f32(ggml_type type_a = GGML_TYPE_F32,
            int n_mats = 8, int n_used = 2, bool b = false,
            int64_t m = 32, int64_t n = 32, int64_t k = 256)
        : test_mul_mat_id(type_a, GGML_TYPE_F32, n_mats, n_used, b, m, n, k) {}
    double max_nmse_err() override {
        if (type_a == GGML_TYPE_F32 || type_a == GGML_TYPE_F16) {
            return 1e-10;
        }
        return test_mul_mat_id::max_nmse_err();
    }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * out = test_mul_mat_id::build_graph(ctx);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT_ID) {
                ggml_prec_set_src(t, GGML_PREC_F32, 1);
            }
        }
        return out;
    }
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                continue;
            }
            if (strcmp(t->name, "b") == 0) {
                init_tensor_uniform(t, -1e6f, 1e6f);
            } else {
                init_tensor_uniform(t);
            }
        }
        init_mul_mat_id_ids(ctx, n_mats, skip);
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ID_PREC_SRC1_F32";
    }
};

// FP4 native W4A4 path on the MoE path (default precision)
struct test_mul_mat_id_w4a4 : public test_mul_mat_id {
    test_mul_mat_id_w4a4(ggml_type type_a = GGML_TYPE_NVFP4, ggml_type type_b = GGML_TYPE_F32,
            int n_mats = 8, int n_used = 2, bool b = false,
            int64_t m = 32, int64_t n = 32, int64_t k = 256)
        : test_mul_mat_id(type_a, type_b, n_mats, n_used, b, m, n, k) {}
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ID_W4A4";
    }
};

// GGML_OP_OUT_PROD
struct test_out_prod : public test_case {
    const ggml_type type_a;
    const ggml_type type_b;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const std::array<int64_t, 2> bs; // dims 3 and 4
    const std::array<int64_t, 2> nr; // repeat in dims 3 and 4
    const bool trans_b;
    const bool view_a;

    std::string vars() override {
        return VARS_TO_STR9(type_a, type_b, m, n, k, bs, nr, trans_b, view_a);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_out_prod(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int64_t m = 32, int64_t n = 32, int64_t k = 32,
            std::array<int64_t, 2> bs = {10, 10},
            std::array<int64_t, 2> nr = {2, 2},
            bool trans_b = false, bool view_a = false)
        : type_a(type_a), type_b(type_b), m(m), n(n), k(k), bs(bs), nr(nr), trans_b(trans_b), view_a(view_a) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type_a, m + (view_a ? 4 : 0), k, bs[0], bs[1]);
        if (view_a) {
            a = ggml_view_4d(ctx, a, m, k, bs[0], bs[1], a->nb[1], a->nb[2], a->nb[3], ggml_type_size(type_a));
        }
        ggml_set_name(a, "a");

        ggml_tensor * b;
        if (trans_b) {
            b = ggml_new_tensor_4d(ctx, type_b, k, n, bs[0]*nr[0], bs[1]*nr[1]);
            b = ggml_transpose(ctx, b);
        } else {
            b = ggml_new_tensor_4d(ctx, type_b, n, k, bs[0]*nr[0], bs[1]*nr[1]);
        }
        ggml_set_name(b, "b");

        ggml_tensor * out = ggml_out_prod(ctx, a, b);
        ggml_set_name(out, "out");

        return out;
    }
};

// mul_mat with src1 in [0, 1]: a zero-mean src1 hides errors in the zero point or the min of a quantized src0
struct test_mul_mat_pos : public test_mul_mat {
    using test_mul_mat::test_mul_mat;

    std::string vars() override {
        return test_mul_mat::vars() + ",src1=[0,1]";
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_F32) {
                init_tensor_uniform(t, 0.0f, 1.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// fork: mul_mat with src1 a view whose rows lie one value further apart than they are long: the stride is no multiple
// of 16 bytes, so a kernel that steps from row to row in vectors reads a wrong row
struct test_mul_mat_src1_stride : public test_mul_mat {
    using test_mul_mat::test_mul_mat;

    std::string vars() override {
        return test_mul_mat::vars() + ",src1_gap=1";
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        GGML_UNUSED(ctx_weights);
        ggml_tensor * a    = ggml_new_tensor_2d(ctx, type_a, k, m);
        ggml_tensor * base = ggml_new_tensor_1d(ctx, type_b, (k + 1)*n);
        ggml_tensor * b    = ggml_view_2d(ctx, base, k, n, ggml_row_size(type_b, k + 1), 0);
        ggml_set_name(a,    "a");
        ggml_set_name(base, "b_base");
        ggml_set_name(b,    "b");

        ggml_tensor * out = ggml_mul_mat(ctx, a, b);
        ggml_set_name(out, "out");
        return out;
    }
};

// mul_mat with 4-bit src1 requested by the graph (GGML_PREC_Q4): the FP4 W4A4 path also where the default src1 is 8-bit (CUDA few-row MMQ)
struct test_mul_mat_src1_q4 : public test_mul_mat {
    using test_mul_mat::test_mul_mat;

    std::string vars() override {
        return test_mul_mat::vars() + ",src1_prec=q4";
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * out = test_mul_mat::build_graph(ctx, ctx_weights);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT) {
                ggml_prec_set_src(t, GGML_PREC_Q4, 1);
            }
        }
        return out;
    }
};

// mul_mat with 4-bit src1 and the src1 rows scaled by 1, 5, ..., 25 (period 7): with a src1 scale per row (FP4 W4A4) the scale of a wrong row changes the result.
// Period 7 does not divide the row offsets of other channels and samples for the shapes used here, so a wrong channel or sample also changes it.
struct test_mul_mat_rows_scaled : public test_mul_mat_src1_q4 {
    using test_mul_mat_src1_q4::test_mul_mat_src1_q4;

    std::string vars() override {
        return test_mul_mat_src1_q4::vars() + ",src1_rows=x1..x25";
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t);
            if (std::string(ggml_get_name(t)) != "b") {
                continue;
            }
            GGML_ASSERT(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t));
            std::vector<float> data(ggml_nelements(t));
            ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
            for (size_t i = 0; i < data.size(); ++i) {
                data[i] *= 1.0f + 4.0f*((int64_t) i / t->ne[0] % 7);
            }
            ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
        }
    }
};

// mul_mat with the default src1 precision and at most 8 columns: CUDA keeps 8-bit src1 there (MMVQ or few-row MMQ W4A8), so the W4A8 tolerance applies also on Blackwell.
// Checks that the default does not switch to 4-bit src1.
struct test_mul_mat_8bit_default : public test_mul_mat {
    using test_mul_mat::test_mul_mat;

    std::string vars() override {
        return test_mul_mat::vars() + ",src1_prec=default_8bit";
    }

    double max_nmse_err(ggml_backend_t backend) override {
        GGML_UNUSED(backend);
        GGML_ASSERT(n <= 8);
        return test_mul_mat::max_nmse_err();
    }
};

// mul_mat with the src1 values scaled by 2^(r % 3 + u % 3), r the src1 row and u the block of 256 values in the row.
// CUDA few-row MMQ for F8_E4M3 converts src1 to F16 with a power of 2 scale per 256 values and src1 row. With these values the scales differ, so a wrong or missing scale changes the result.
struct test_mul_mat_src1_pow2 : public test_mul_mat {
    using test_mul_mat::test_mul_mat;

    std::string vars() override {
        return test_mul_mat::vars() + ",src1=x2^(r%3+u%3)";
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t);
            if (std::string(ggml_get_name(t)) != "b") {
                continue;
            }
            GGML_ASSERT(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t));
            std::vector<float> data(ggml_nelements(t));
            ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
            for (size_t i = 0; i < data.size(); ++i) {
                const int64_t r = (int64_t) i / t->ne[0];
                const int64_t u = (int64_t) i % t->ne[0] / 256;
                data[i] = ldexpf(data[i], (int) (r % 3 + u % 3));
            }
            ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
        }
    }
};

static const ggml_type other_types[] = {
    GGML_TYPE_Q4_1,
    GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
    GGML_TYPE_Q8_0,
    GGML_TYPE_Q1_0,
    GGML_TYPE_U27_1,
    GGML_TYPE_U27_2,
    GGML_TYPE_U81_1,
    GGML_TYPE_U9_1,
    GGML_TYPE_T3_1,
    GGML_TYPE_T3_3,
    GGML_TYPE_Q2_0,
    GGML_TYPE_P5_0,
    GGML_TYPE_P5_1,
    GGML_TYPE_P5_2,
    GGML_TYPE_Q2_K, GGML_TYPE_Q3_K,
    GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
    GGML_TYPE_TQ2_0,
    GGML_TYPE_TQ1_0,
    GGML_TYPE_PTQ1_0,
    GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
    GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,
    GGML_TYPE_IQ4_NL, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS,
    GGML_TYPE_BF16,
};

#ifdef _MSC_VER
// Workaround long compile time with msvc
#pragma optimize("", off)
#endif

void add_eval_cases_gemm(std::vector<std::unique_ptr<test_case>> & test_cases) {
    // tiny inner dimension, e.g. NemoChonk hyper-connection read [3,1], mix [3,3], write [1,3]
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        for (int64_t k : {1, 2, 3, 5, 8}) {
            for (int64_t m : {1, 3, 16}) {
                for (int64_t n : {1, 7, 3072}) {
                    if (type_a == GGML_TYPE_BF16 && n == 1) {
                        // the CPU rounds src1 to BF16: with so few results, one that cancels to almost 0 fails the NMSE check
                        continue;
                    }
                    test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}));
                }
            }
        }
        // many columns, the last block is not full
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 3, 100003, 3, {1, 1}, {1, 1}));
    }
    // just outside the small-K limits, a strided src0 view and a broadcast
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 17, 4096, 3, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 3, 4096, 9, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 3, 4096, 3, {1, 1}, {1, 1}, {0, 1, 2, 3}, 8));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 3, 4096, 3, {2, 1}, {1, 1}));
    // weight scale, per tensor and per output channel
    for (int scale_gran : {1, 2}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 3, 4096, 3, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, scale_gran));
    }

    std::default_random_engine rng(0);
    for (ggml_type type : {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS}) {
        test_cases.emplace_back(new test_mul_mat_reorder_then_big_batch(type));
    }
    // past the fused dequant GEMM's column limit the reordered weight goes through the conversion kernels
    for (ggml_type type : {GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS}) {
        test_cases.emplace_back(new test_mul_mat_reorder_then_big_batch(type, 128));
    }

    // FWHT tests
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 1, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 64, 1, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 256, 1, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 512, 1, 512));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 32, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 4, 128, {2, 3}));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 256, 512, 256)); // many rows
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 64, 1, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 1, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 256, 1, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 512, 1, 512));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 32, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 256, 512, 256)); // many rows
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 32, 1, 32)); // too small (N<64)
    test_cases.emplace_back(
        new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 16384, 1, 16384));               // too big (N>8192)
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 64, 1, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 1, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 256, 1, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 512, 1, 512));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 32, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 4, 128, {2, 3}));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 256, 512, 256)); // many rows
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 1024, 1, 1024));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 2048, 1, 2048));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 4096, 1, 4096));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 8192, 1, 8192));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 1024, 7, 1024));  // many rows
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 1024, 1, 1024));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 2048, 1, 2048));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 4096, 1, 4096));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 8192, 1, 8192));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 1024, 7, 1024));  // many rows
    // the block counts of rotated inputs of a token and of 16 (DeepSeek-V4.1: 5120 / 1024, 2304 / 256, 1280 / 256,
    // 4096 / 1024 a group x 8 groups, 8192 / 1024)
    for (int64_t n_tok : {1, 16}) {
        for (auto [b, n_blk] : std::vector<std::pair<int64_t, int64_t>>{{1024, 5}, {256, 9}, {256, 5}, {1024, 32}, {1024, 8}}) {
            test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, b, n_blk*n_tok, b));
        }
    }
    // a grouped low-rank output projection (DeepSeek-V4.1 attn_output_a): one matrix a group, the groups in dim 2
    for (int64_t n : {1, 4, 32}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_U27_1, GGML_TYPE_F32, 1024, n, 4096, {8, 1}, {1, 1}));
    }

    // src1 precision: few-row paths, aligned tiles, partial tiles (K and output), broadcast batches
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
        // Q8_0 requires K to be a multiple of its block size (32)
        const int64_t k_partial = type_a == GGML_TYPE_Q8_0 ? 96 : 100;
        test_cases.emplace_back(new test_mul_mat_prec_src1_bf16(type_a,  64,   1, 256));
        test_cases.emplace_back(new test_mul_mat_prec_src1_bf16(type_a,  64,   8, 256));
        test_cases.emplace_back(new test_mul_mat_prec_src1_bf16(type_a,  64,  32, 256));
        test_cases.emplace_back(new test_mul_mat_prec_src1_bf16(type_a, 128, 512, 512));
        test_cases.emplace_back(new test_mul_mat_prec_src1_bf16(type_a,  67,  33, k_partial));
        test_cases.emplace_back(new test_mul_mat_prec_src1_bf16(type_a,  64,  32, 256, {2, 3}, {2, 1}));
    }

    // src1 precision: same shapes with GGML_PREC_F32, which the backends must not round down to F16 or TF32
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        test_cases.emplace_back(new test_mul_mat_prec_src1_f32(type_a,  64,   1, 256));
        test_cases.emplace_back(new test_mul_mat_prec_src1_f32(type_a,  64,   8, 256));
        test_cases.emplace_back(new test_mul_mat_prec_src1_f32(type_a,  64,  32, 256));
        test_cases.emplace_back(new test_mul_mat_prec_src1_f32(type_a, 128, 512, 512));
        test_cases.emplace_back(new test_mul_mat_prec_src1_f32(type_a,  67,  33, 100));
        test_cases.emplace_back(new test_mul_mat_prec_src1_f32(type_a,  64,  32, 256, {2, 3}, {2, 1}));
    }

    // src0 range: an F32 src0 must not be downcast to F16 when src1 requests BF16
    test_cases.emplace_back(new test_mul_mat_prec_src1_bf16_src0(GGML_TYPE_F32,  64,   1, 256));
    test_cases.emplace_back(new test_mul_mat_prec_src1_bf16_src0(GGML_TYPE_F32,  64,   8, 256));
    test_cases.emplace_back(new test_mul_mat_prec_src1_bf16_src0(GGML_TYPE_F32,  64,  32, 256));
    test_cases.emplace_back(new test_mul_mat_prec_src1_bf16_src0(GGML_TYPE_F32, 128, 512, 512));
    test_cases.emplace_back(new test_mul_mat_prec_src1_bf16_src0(GGML_TYPE_F32,  67,  33, 100));
    test_cases.emplace_back(new test_mul_mat_prec_src1_bf16_src0(GGML_TYPE_F32,  64,  32, 256, {2, 3}, {2, 1}));

    // src1 precision on the MoE path: mm_id (n >= 32) and mv_id (n < 32), broadcast and partial K
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_MXFP4}) {
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_bf16(type_a,  8, 2, false,  64,   1, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_bf16(type_a,  8, 2, false,  64,  32, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_bf16(type_a,  8, 2, false,  64, 512, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_bf16(type_a, 16, 4, true,   72,  33, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_bf16(type_a,  4, 2, false,  67, 100, 256));
    }

    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_MXFP4}) {
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_f32(type_a,  8, 2, false,  64,   1, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_f32(type_a,  8, 2, false,  64,  32, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_f32(type_a,  8, 2, false,  64, 512, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_f32(type_a, 16, 4, true,   72,  33, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_f32(type_a,  4, 2, false,  67, 100, 256));
    }

    // FP4 activation precision (default = native W4A4, src1 GGML_PREC_Q8 = W4A8)
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 32,  1, 256));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 64, 16, 512));
    test_cases.emplace_back(new test_mul_mat_w4a4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 32,  1, 256));
    test_cases.emplace_back(new test_mul_mat_w4a4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_id_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 8, 2, false, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_id_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 4, 2, true,  64, 16, 256));
    test_cases.emplace_back(new test_mul_mat_id_w4a4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 8, 2, false, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_id_w4a4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 4, 2, true,  64, 16, 256));
    // stream-k fixup with a partial column tile
    test_cases.emplace_back(new test_mul_mat_id_w4a4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 4, 4, false, 32, 17, 1024));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_MXFP4, GGML_TYPE_F32, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_MXFP4, GGML_TYPE_F32, 64, 16, 512));
    test_cases.emplace_back(new test_mul_mat_w4a4(GGML_TYPE_MXFP4, GGML_TYPE_F32, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_id_w4a8(GGML_TYPE_MXFP4, GGML_TYPE_F32, 8, 2, false, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_id_w4a4(GGML_TYPE_MXFP4, GGML_TYPE_F32, 8, 2, false, 32, 32, 256));

    // small K at batch > 8, e.g. LoRA B matrices with K = rank
    for (ggml_type type_a : {GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_BF16}) {
        for (int64_t k : {16, 32, 48}) {
            for (int64_t n : {9, 33, 128}) {
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 100, n, k, {1, 1}, {1, 1}));
            }
        }
    }

    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F8_E4M3}) {
        for (int64_t n : {1, 9}) {
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 4, 2, false, 32, n, 32, 0, false, true, 3));
        }
        test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 4, 2, false, 32, 9, 32, 0, true, true, 3));
    }

    for (int scale_gran : {1, 2}) {
        for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F8_E4M3}) {
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 1, 1, false, 32, 4, 32, 0, false, false, scale_gran));
            for (int64_t n : {1, 4}) {
                test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 4, 4, false, 64, n, 256, 0, false, true, scale_gran));
            }
            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 32, 4, 32, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, scale_gran, true));
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 4, 2, false, 32, 4, 32, 0, false, false, scale_gran, true));
            // misaligned ids view
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 4, 2, false, 32, 9, 32, 0, true, true, scale_gran));
        }
        for (int64_t n : {1, 8}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 32, n, 256, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, scale_gran));
        }
    }
    // per-tensor weight scale applied by cuBLAS as alpha (strided batched GEMM)
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 256, 64, 1024, {2, 3}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, 1));

    for (int64_t n : {1, 16}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_NVFP4, GGML_TYPE_F32, 4, 2, false, 32, n, 256, 0, false, false, 0, true));
    }

#if 0
    // > 2^31-element dst (8.9 GB), about 45 GB peak memory. Too large to be enabled by default.
    // kernel_mul_mm dst offset of the last batch is past INT32_MAX: rows 0-31 use full tiles, rows 32-39 use edge tiles.
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 1048576, 40, 64, {1, 1}, {53, 1}));
    // CUDA mul_mat_q: > 2^31-element dst (8.9 GB), the dst offset of column tiles starting past column 8648 does not fit in 32 bits
    // (same shape class as a 248k-vocab output head with a 16k ubatch of outputs)
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 248320, 8960, 32, {1, 1}, {1, 1}));

    // kernel_mul_mm_id: the index of tokens 32768-33791 does not fit in 16 bits (about 0.3 GB peak memory).
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 4, 2, false, 64, 33792, 64));
    // kernel_mul_mm_id: > 2^31-element dst (8.7 GB), about 45 GB peak memory. Tokens 32514+ have a dst offset past INT32_MAX, tokens 32768+ also need a 32-bit token index.
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 16, 8, false, 8256, 32832, 64));
    // CUDA mul_mat_f_ids: 160 F16 experts of 4096 x 7168 (9.4 GB), about 36 GB peak memory. Experts 147-159 start past INT32_MAX half2 values, 32 tokens x 8 random experts.
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 160, 8, true, 4096, 32, 7168));
#endif

#if 0
    // > 4GB A matrix. Too slow to be enabled by default.
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16,  900000,  3, 2592, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 1700000, 96, 2592, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 1700000,  3, 2592, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 1700000,  1, 2592, {1, 1}, {1, 1}));

    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 128, 128, false, 8192, 2, 5120)); // Llama-4-Maverick-17B-128E-PAB-Q8_0
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 128, 128, false, 8192, 1, 5120)); // Llama-4-Maverick-17B-128E-PAB-Q8_0
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 8192, 1, 5120, {128, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 8192, 512, 5120, {128, 1}, {1, 1}));
#endif

    for (ggml_type type_a : all_types) {
        for (int i = 1; i < 10; ++i) {
            test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 16,  i, 1*256, { 1,  1}, {1, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 12,  i, 2*256, { 2,  1}, {1, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 11,  i, 3*256, { 1,  3}, {5, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 13,  i, 4*256, { 2,  3}, {1, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 17,  i, 31*256, { 4,  1}, {1, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 18,  i, 32*256, { 1,  1}, {8, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 19,  i, 33*256, { 1,  1}, {1, 1}));
        }
        // mat-vec shaders split k across lanes and loop over the blocks in strides. k must be
        // long enough that the loop wraps, else the stride is never exercised
        test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 16,  1, 16*256, { 1,  1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 16,  8, 16*256, { 1,  1}, {1, 1}));
    }

    // Multi-column MMVQ coverage for the Q4_K and IQ4 weight-reuse paths and a Q5_K control.
    for (ggml_type type_a : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS }) {
        for (int n = 1; n <= 8; ++n) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 4096, n, 1024, { 1, 1 }, { 1, 1 }));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1023, n, 4096, { 1, 1 }, { 1, 1 }));
        }
    }

    // The SYCL backend picks between one and two output rows per subgroup by row count when there
    // are two destination columns (Q4_K_MMVQ_ROW_PAIR_MIN_NROWS in ggml-sycl/mmvq.cpp). Cover both
    // sides of that boundary, including an odd row count above it for the row-pair tail.
    for (int64_t m : {6271, 6272, 6273}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, m, 2, 1024, { 1, 1 }, { 1, 1 }));
    }

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 2880, 32, 2880, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 2880, 32, 2880, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_MXFP4, GGML_TYPE_F32, 2880, 32, 2880, {1, 1}, {1, 1}));


    // m == 1, with n on both sides of MMVF_MAX_BATCH_SIZE (8): mmvf below, operand swap above
    for (int64_t n : {1, 7, 8, 9, 16, 127, 128, 511, 512}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 1, n, 2048, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 1, 512, 2048, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 1, 512, 2048, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 1, 509, 2051, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 1, 509, 2051, {1, 1}, {1, 1}));
    // f32 -> f16 convert of src1 with a launch range past INT_MAX (qwen4 PLE conv shape, n_tokens = 2048)
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 1, 2048, 4, {8192, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 16, 4, 3, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 16, 4, 256, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 65, 13, 33, {1, 1}, {2, 1}));

    for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0}) {
        for (int64_t n : {1, 8, 32}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_BF16, 64, n, 256, {1, 1}, {1, 1}));
        }
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_BF16, 2880, 32, 2880, {1, 1}, {1, 1}));
    }

    // FP8 views with an odd byte offset must use the cuBLAS fallback instead of MMVF.
    for (int n : {1, 2}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 2, n, 64, {1, 1}, {1, 1}, {0, 1, 2, 3}, 66, 1, false, 0, 0, 1));
    }
    // Native FP8 cuBLASLt requires 16-byte alignment, including each batch pointer.
    for (size_t offset_a : {1, 2, 4, 16}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 16, 16, 64, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 17, 0, offset_a));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 16, 16, 64, {2, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 17, 4));
    // scaled weights sliced out of a larger tensor
    for (ggml_type type : {GGML_TYPE_F8_E4M3, GGML_TYPE_NVFP4}) {
        for (int scale_gran : {1, 2}) {
            for (int64_t n : {1, 16}) {
                for (int64_t bs : {1, 2}) {
                    test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 16, n, 64, {bs, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 20, 0, 3*ggml_row_size(type, 64), false, scale_gran));
                }
            }
        }
    }

    // testing very large N
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 16, 2105344, 32, {1, 1}, {1, 1}));

#if 0
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 16, 8400000, 32, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 16, 8400000, 32, {1, 1}, {1, 1}));
    // same shapes with a repeat in dim 3
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 16, 8400000, 32, {1, 1}, {2, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 16, 8400000, 32, {1, 1}, {2, 1}));
#endif

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 31, 509, 2051, {1, 1}, {1, 1}));

    // a few rows of a few columns against many rows, batched (the weighted sum over the depth states of Inkling 2)
    for (int64_t m : {1, 3, 8, 33}) {
        for (int64_t k : {2, 5, 24, 31}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, m, 2304, k, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, m, 97, k, {7, 2}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, m, 33, k, {2, 3}, {2, 1}));
        }
    }
    // K up to 8 and M up to 16, and 9 and 17, just past the Vulkan small-K limits
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F8_E4M3}) {
        for (int64_t k : {1, 3, 4, 7, 8, 9}) {
            for (int64_t m : {1, 3, 16, 17}) {
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, 4099, k, {1, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, 37, k, {2, 3}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, 37, k, {1, 2}, {2, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, 37, k, {1, 1}, {2, 3}));
            }
        }
        // non-contiguous: permuted dims, rows wider than K; then a weight scale per row of A
        for (int64_t k : {3, 8, 9}) {
            for (int64_t m : {3, 17}) {
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, 37, k, {3, 2}, {1, 1}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, 37, k, {1, 1}, {2, 1}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, 37, k, {2, 3}, {1, 1}, {0, 3, 2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, 37, k, {2, 1}, {1, 1}, {0, 1, 2, 3}, k + 5));
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, 37, k, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, 2));
            }
        }
    }
    // more elements of D than 65535 workgroups of 256 invocations cover
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 16, 1048577, 3, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 32, 509, 2112, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 32, 509, 2112, {1, 1}, {1, 1}));

    // a tiny inner dimension (the CUDA small-K path): Mistral Large 5's residual streams, read [3, 1] and the update's
    // gains [1, 3], over many columns
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        for (int64_t k : {1, 2, 3, 5, 8}) {
            for (int64_t m : {1, 3, 16}) {
                for (int64_t n : {1, 7, 3072}) {
                    if (type_a == GGML_TYPE_BF16 && n == 1) {
                        // the CPU rounds src1 to BF16: with so few results, one that cancels to almost 0 fails the NMSE check
                        continue;
                    }
                    test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}));
                }
            }
        }
        // many columns, the last block not full
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 3, 100003, 3, {1, 1}, {1, 1}));
    }
    // just outside the small-K limits, a strided src0 view and a broadcast
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 17, 4096, 3, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 3, 4096, 9, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 3, 4096, 3, {1, 1}, {1, 1}, {0, 1, 2, 3}, 8));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 3, 4096, 3, {2, 1}, {1, 1}));
    // a weight scale, per tensor and per output channel
    for (int scale_gran : {1, 2}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 3, 4096, 3, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, scale_gran));
    }

    // few src1 rows (speculative verify): odd m, a single K block, long K, every tile width, broadcast batches
    for (int64_t n : {2, 3, 5, 8, 9, 13, 16}) {
        for (auto [m, k] : std::vector<std::pair<int64_t, int64_t>>{{40, 32}, {100, 96}, {1000, 5120}, {3000, 1024}, {6144, 5120}, {17408, 512}}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}));
        }
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 64, n, 256, {3, 2}, {2, 1}));
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
                                 GGML_TYPE_Q8_0, GGML_TYPE_Q1_0, GGML_TYPE_U27_1, GGML_TYPE_U27_2, GGML_TYPE_U81_1, GGML_TYPE_U9_1, GGML_TYPE_T3_1, GGML_TYPE_Q2_0, GGML_TYPE_MXFP4, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K,
                                 GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_TQ2_0,
                                 GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,
                                 GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 48,  n, 2560, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1000, n, 1024, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 3000, n, 512,  {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 4100, n, 256,  {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 64,  n, 256,  {3, 2}, {2, 1}));
            // a K that is not a multiple of the 64-weight chunk takes the other kernels
            if (96 % ggml_blck_size(type_a) == 0) {
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 100, n, 96, {1, 1}, {1, 1}));
            }
        }
        // the widest tiles with two src1 tiles, and src1 rows padded in memory
        for (ggml_type type_a : {GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 8192, n, 512,  {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1000, n, 1024, {1, 1}, {1, 1}, {0, 1, 2, 3}, 1280));
        }
        // a src1 with a nonzero mean, for the zero points and mins of quantized src0 types
        for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K}) {
            test_cases.emplace_back(new test_mul_mat_pos(type_a, GGML_TYPE_F32, 1000, n, 1024, {1, 1}, {1, 1}));
        }
    }
    // CUDA few-row MMQ: 1-3 column groups, 32-row tiles (6170 rows), K = 18 units (uneven over the warps) and 9 units (one unit per ring stage)
    for (ggml_type type_a : {GGML_TYPE_Q8_0, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
                             GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_MXFP4, GGML_TYPE_NVFP4}) {
        for (int64_t k : {4608, 2304}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1000,  8, k, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 6170, 13, k, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1000, 21, k, {1, 1}, {1, 1}));
        }
        // MUL_MAT_ID: K = 8 units (the warps split K, broadcast src1), K = 2 units (the warps split the rows, more than 8 tokens per expert, unaligned experts)
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 16, 4, true,   72, 13, 2048));
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32,  4, 2, false, 202, 24,  512));
    }
    // MXFP4 3 column groups (17-24 columns) and BF16 src1 with few-row MMQ (on Blackwell W4A8 exercises ncg=3)
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_MXFP4, GGML_TYPE_F32,  1000, 21, 4608));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_MXFP4, GGML_TYPE_BF16, 1000, 13, 2304));
    test_cases.emplace_back(new test_mul_mat     (GGML_TYPE_MXFP4, GGML_TYPE_F32,    64, 13, 4608, {3, 2}, {2, 2}));
    test_cases.emplace_back(new test_mul_mat_id  (GGML_TYPE_MXFP4, GGML_TYPE_BF16,   16,  4, true, 72, 13, 2048));
    // Metal k-quant expert mat-vec: 4 rows a simdgroup, and two row groups a simdgroup for q5_K rows of 512 inputs; partial row groups (202 rows)
    for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS}) {
        for (int64_t k : {512, 1024, 2048}) {
            for (int n : {1, 3, 8}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 16, 4, false, 202, n, k));
            }
        }
    }
    // permuted and broadcast src0/src1 for the 2 byte aligned types
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q6_K,  GGML_TYPE_F32, 64, 13, 2304, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q6_K,  GGML_TYPE_F32, 63,  5, 2304, {3, 2}, {2, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q3_K,  GGML_TYPE_F32, 64, 13, 4608, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 63,  5, 4608, {3, 2}, {2, 2}));
    // partial column group, broadcast, padded rows, src1 in [0, 1], src0 in a weights buffer
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 1000,  5, 4608, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32,   64, 13, 4608, {3, 2}, {2, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 5120));
    test_cases.emplace_back(new test_mul_mat_pos(GGML_TYPE_Q4_K, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat_pos(GGML_TYPE_Q5_K, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6170, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, true));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q6_K, GGML_TYPE_F32, 1000, 21, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, true));
    // CUDA few-row MMQ for MUL_MAT_ID: strided experts, more than 32 experts
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32,  16, 4, true,  72, 13, 2048, 80));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 128, 8, false, 72, 16, 2048));
    // CUDA few-row MMQ for NVFP4 (also in the loop above): 8-bit src1 (by default and with GGML_PREC_Q8) from 7 tokens (DGX Spark: 9),
    // 4-bit src1 only with GGML_PREC_Q4, from 6 tokens (DGX Spark: 8), K = 8 units and not a multiple of 256
    for (int64_t n : {7, 8, 9, 21, 24}) {
        test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, n, 4608));
        if (n <= 8) {
            test_cases.emplace_back(new test_mul_mat_8bit_default(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, n, 2048, {1, 1}, {1, 1}));
        } else {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, n, 2048, {1, 1}, {1, 1}));
        }
    }
    for (int64_t n : {6, 8, 9, 21, 24}) {
        test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, n, 4608, {1, 1}, {1, 1}, GGML_PREC_Q4));
    }
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 6170, 13, 4608));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, 21, 2304));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000,  8, 4160));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32,   64, 13, 4608, {3, 2}, {2, 2}));
    // 4-bit src1 with broadcast: src1 rows of different magnitudes, so a wrong row, channel or sample of the src1 scales changes the result
    test_cases.emplace_back(new test_mul_mat_rows_scaled(GGML_TYPE_NVFP4, GGML_TYPE_F32, 63, 13, 4608, {3, 2}, {2, 2}));
    // 8-bit and 4-bit src1 with the weights in a WEIGHTS buffer (with PDL the kernel reads them before the wait)
    test_cases.emplace_back(new test_mul_mat        (GGML_TYPE_NVFP4, GGML_TYPE_F32, 6170, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, true));
    test_cases.emplace_back(new test_mul_mat_src1_q4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 6170, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, true));
    // 4-bit and 8-bit src1 with padded and permuted rows of src0 and src1
    test_cases.emplace_back(new test_mul_mat_src1_q4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 5120));
    test_cases.emplace_back(new test_mul_mat_src1_q4(GGML_TYPE_NVFP4, GGML_TYPE_F32,   64, 13, 4608, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat        (GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 5120));
    test_cases.emplace_back(new test_mul_mat        (GGML_TYPE_NVFP4, GGML_TYPE_F32,   64, 13, 4608, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    // BF16 src1: 8-bit (NVFP4 value order) and 4-bit src1, contiguous and as a permuted view (rows 4*k values apart)
    for (int64_t n : {8, 13, 24}) {
        test_cases.emplace_back(new test_mul_mat        (GGML_TYPE_NVFP4, GGML_TYPE_BF16, 1000, n, 4608, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat_src1_q4(GGML_TYPE_NVFP4, GGML_TYPE_BF16, 1000, n, 4608, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat        (GGML_TYPE_NVFP4, GGML_TYPE_BF16, 64, 13, 4608, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat_src1_q4(GGML_TYPE_NVFP4, GGML_TYPE_BF16, 64, 13, 4608, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    // weight scale as a strided view: per tensor (applied in the few-row write-back) and per output channel (a separate pass)
    for (int scale_gran : {1, 2}) {
        test_cases.emplace_back(new test_mul_mat        (GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, scale_gran, true));
        test_cases.emplace_back(new test_mul_mat_src1_q4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, scale_gran, true));
    }
    // CUDA few-row MMQ for F8_E4M3 with F16 src1 (Blackwell): 2-24 columns, 1-3 column groups, partial row tiles, K = 18 units (uneven over the warps) and K = 9 units (odd, one unit per ring stage)
    for (int64_t n : {2, 3, 5, 8, 9, 13, 16, 17, 21, 24}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 1000, n, 4608, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 6170, 13, 4608, {1, 1}, {1, 1}));
    for (int64_t n : {8, 13, 21}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 1000, n, 2304, {1, 1}, {1, 1}));
    }
    // src1 scales that differ per src1 row and 256 values, also with broadcast
    for (int64_t n : {4, 13, 24}) {
        test_cases.emplace_back(new test_mul_mat_src1_pow2(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 1000, n, 4608, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat_src1_pow2(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 63, 13, 4608, {3, 2}, {2, 2}));
    // broadcast, permuted src0 and src1, padded src0 rows, src0 in a weights buffer
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32,   64, 13, 4608, {3, 2}, {2, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32,   64, 13, 4608, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 5120));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 6170, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, true));
    // BF16 src1, contiguous and as a permuted view (rows 4*k values apart)
    for (int64_t n : {4, 13, 24}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 1000, n, 4608, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 64, 13, 4608, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    // weight scale as a strided view: per tensor (applied in the few-row write-back) and per output channel (a separate pass)
    for (int scale_gran : {1, 2}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, scale_gran, true));
    }
    // KQV with an F8_E4M3 V cache without flash attention: V^T rows padded to the cache size (8192 > n_kv 4096), GQA broadcast 6
    for (int64_t n : {8, 16}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 256, n, 4096, {4, 1}, {6, 1}, {0, 1, 2, 3}, 8192));
    }
    // MUL_MAT_ID with more than 8 tokens runs a MUL_MAT per expert, few-row MMQ for the experts with 2-24 tokens: all experts with all tokens, random routing, strided experts with per-channel scales
    for (int64_t n : {9, 16, 24}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 4, 4, false, 72, n, 2304));
    }
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 8, 2, false, 72, 16, 2304));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 4, 4, false, 72, 16, 2304, 80, false, false, 2));

#if 0
    {
        // Test paths in OpenCL
        std::vector<int> ns = {32, 64, 128, 256, 512, 1024, 4096};
        std::vector<int> ks = {896, 1536, 4096};
        for (auto n : ns) {
            for (auto k : ks) {
                test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 1024, n, k, {1, 1}, {1, 1}));
            }
        }
    }
#endif
#if 1
    for (ggml_type type_a : base_types) {
        for (ggml_type type_b : {GGML_TYPE_F32, GGML_TYPE_F16}) {
            std::vector<int> ks = { 256 };
            if (ggml_blck_size(type_a) == 1) {
                ks.push_back(4);
            }
            for (auto k : ks) {
                // test cases without permutation
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {1, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {1, 1}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {1, 1}, {1, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 1}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 2}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 2}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 2}, {1, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 2}, {2, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  4, k, {3, 2}, {2, 2}));

                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {1, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {1, 1}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {1, 1}, {1, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 1}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 2}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 2}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 2}, {1, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 2}, {2, 2}));

                // test cases with permutation
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {2, 3}, {1, 1}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {2, 3}, {1, 1}, {0, 1, 3, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {2, 3}, {1, 1}, {0, 3, 2, 1}));

                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  4, k, {2, 3}, {1, 1}, {0, 3, 2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, k, {2, 3}, {1, 1}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, k, {2, 3}, {1, 1}, {0, 1, 3, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, k, {2, 3}, {1, 1}, {0, 3, 2, 1}));

                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {2, 3}, {1, 1}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {2, 3}, {1, 1}, {0, 1, 3, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {2, 3}, {1, 1}, {0, 3, 2, 1}));

                // test cases with permutation and a broadcast of a in dim 3 (e.g. a weight against a per-stream attention output)
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {1, 1}, {1, 2}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, k, {1, 1}, {1, 2}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, k, {1, 1}, {4, 2}, {0, 2, 1, 3}));
            }

            // test cases with large ne00/ne10 to cover stream-k fixup
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, 1024, {3, 2}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, 1024, {3, 2}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, 1024, {3, 2}, {1, 1}));

            // test cases with large batch size
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 8, 256, {1536, 1}, {1, 1}));
        }
    }

    // stream-k with more tiles than SMs, also batched
    for (ggml_type type_a : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_K}) {
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 3968, 512, 1024, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 2688, 384, 1024, {3, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1025, 383, 1024, {2, 2}, {1, 1}));
    }

    // F32 and BF16 matrices of few rows and a long K at small batch sizes (MMVF instead of MMF)
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_BF16}) {
        for (int n : {2, 3, 4, 5, 8}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32,  320, n, 10240, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32,  512, n,  2560, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32,  128, n,  2560, {1, 1}, {1, 1}));
        }
    }

    // BF16 mat-vec with short rows (CUDA: one warp per row): nw 2..8, partial last chunks (K 96, 300, 350), a partial last block
    for (int k : {96, 192, 256, 300, 350, 448, 512}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 1003, 1, k, {1, 1}, {1, 1}));
    }
    // the same with a row stride longer than the row
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 1003, 1, 192, {1, 1}, {1, 1}, {0, 1, 2, 3}, 256));

    // BF16 is absent from base_types: add the 3 standard non-contig permutations explicitly
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  1, 256, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  1, 256, {2, 3}, {1, 1}, {0, 1, 3, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  1, 256, {2, 3}, {1, 1}, {0, 3, 2, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  8, 256, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  8, 256, {2, 3}, {1, 1}, {0, 1, 3, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  8, 256, {2, 3}, {1, 1}, {0, 3, 2, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, 256, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, 256, {2, 3}, {1, 1}, {0, 1, 3, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, 256, {2, 3}, {1, 1}, {0, 3, 2, 1}));

    // BF16 in src1, as ggml_conv_1d_dw emits it for a BF16 kernel
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_BF16, 16, 1, 256, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_BF16, 16, 1, 256, {3, 2}, {2, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_BF16, 16, 8, 256, {1, 1}, {1, 1}));

    // BF16 in src1 (activations): MMVQ, few-row MMQ, MMQ with each layout of the Q8_1 src1 and the FP4 src1,
    // cuBLAS for F16 weights, MMVF for BF16 weights and the transposed F32 vector
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0,  GGML_TYPE_BF16, 256,  1, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0,  GGML_TYPE_BF16, 256,  8, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K,  GGML_TYPE_BF16, 256,  8, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0,  GGML_TYPE_BF16, 256, 64, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K,  GGML_TYPE_BF16, 256, 64, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q2_K,  GGML_TYPE_BF16, 256, 64, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_NVFP4, GGML_TYPE_BF16, 256, 64, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_MXFP4, GGML_TYPE_BF16, 256, 64, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16,   GGML_TYPE_BF16, 256,  1, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16,  GGML_TYPE_BF16, 256,  1, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32,   GGML_TYPE_BF16,   1, 16, 2048, {1, 1}, {1, 1}));
    // FP8 weights with more tokens than MMVF takes: src1 quantized to FP8 for cuBLASLt
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 16, 16, 64, {1, 1}, {1, 1}));
    // BF16 src1 as a permuted view (rows 4*k values apart, channels k apart): MMVQ, few-row MMQ, MMQ with the Q8_1 and the FP4 src1,
    // FP8 on cuBLASLt, MMVF for BF16 and FP8 weights
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 16,  3,  256, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 64, 13, 4608, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 16, 64,  256, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_NVFP4,    GGML_TYPE_BF16, 16, 64,  256, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3,  GGML_TYPE_BF16, 16, 16,   64, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16,     GGML_TYPE_BF16, 16,  3,  256, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3,  GGML_TYPE_BF16, 16,  3,  256, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    // MUL_MAT_ID: MMVQ, MMQ without and with a broadcast src1 (quantized once per token), MMVF with several tokens
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 8, 2, true,  256,  1, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 8, 2, false, 256, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 8, 2, true,  256, 32, 1024));
    // MUL_MAT_ID few-row MMQ (CUDA, from MMVQ's max. batch size up to 24 tokens)
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 16, 4, false, 72, 13, 2048));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_NVFP4,    GGML_TYPE_BF16, 8, 2, true,  256, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_MXFP4,    GGML_TYPE_BF16, 8, 2, true,  256, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3,  GGML_TYPE_BF16, 8, 2, false, 256,  4, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 4, 4, true, 65, 13, 33));
    // MUL_MAT_ID with BF16 activations and F32 or FP8 weights
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32,     GGML_TYPE_BF16, 8, 2, false, 256, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 8, 2, false, 256, 32, 1024));
    // K not a multiple of 64: exercises the coopmat2 K-padded Y staging
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16,     GGML_TYPE_BF16, 8, 2, false, 256, 32, 1056));
    // float experts (MMF reads only an F32 src1): MMVF for BF16 experts up to 8 tokens, the fallback that sorts src1 by expert for F16
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16,     GGML_TYPE_BF16, 8, 2, false, 256,  1, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16,     GGML_TYPE_BF16, 8, 2, false, 256,  4, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16,      GGML_TYPE_BF16, 8, 2, false, 256, 32, 1024));

    // BF16 result (ggml_set_compute_type): MMVF for BF16 weights (also a transposed vector), MMF, MMVQ, few-row MMQ, MMQ (stream-k fixup, batched and with a partial row tile; native FP4), few-row MMQ for NVFP4 and F8_E4M3 (weight scale in the kernel)
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_BF16,  GGML_TYPE_BF16, 256,  3, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F32,   GGML_TYPE_BF16,   1, 16, 2048));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F16,   GGML_TYPE_F32,  256,  8, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_0,  GGML_TYPE_BF16, 256,  3, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K,  GGML_TYPE_BF16, 256,  8, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q8_0,  GGML_TYPE_BF16, 256, 64, 4096, {2, 3}));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q8_0,  GGML_TYPE_BF16, 1000, 64, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_NVFP4, GGML_TYPE_BF16, 256, 64, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_NVFP4, GGML_TYPE_BF16, 256, 16, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 256, 16, 4096));
    // BF16 result: cuBLAS with BF16 compute (single, strided batched, broadcast batched), with F16 and F32 compute (FP8 cuBLASLt: the weight-scale case below)
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_BF16,  GGML_TYPE_F32,  256, 64, 1024));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_BF16,  GGML_TYPE_F32,   64, 32,  256, {2, 3}));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_BF16,  GGML_TYPE_F32,   64, 32,  256, {2, 1}, {2, 1}));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F16,   GGML_TYPE_BF16, 256, 64, 1024));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F32,   GGML_TYPE_F32,  256, 64, 1024));
    // BF16 result of a Hadamard-hinted MUL_MAT: the FWHT writes only F32, so the general path runs
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 4, 128, {1, 1}, {1, 1}, GGML_TYPE_BF16));
    // BF16 result of MUL_MAT_ID: MMVQ (1 token, and 4 tokens except on DGX Spark), few-row MMQ, MMQ, MMVF (BF16 experts), MMF and the fallback that sorts src1 by expert
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16,  8, 2, false, 256,  1, 1024));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16,  8, 2, false, 256,  4, 1024));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16, 16, 4, false,  72, 13, 2048));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16,  8, 2, false, 256, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_BF16, GGML_TYPE_BF16,  8, 2, false, 256,  4, 1024));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_F16,  GGML_TYPE_F32,   8, 2, false, 256, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_F16,  GGML_TYPE_BF16,  8, 2, false, 256, 32, 1024));
    // BF16 result of MUL_MAT_ID with skipped slots (id -1), zeroed by MMVQ (1 token, and 4 tokens except on DGX Spark), few-row MMQ and MMQ
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16,  8, 2, false, 256,  1, 1024, 0, GGML_TYPE_COUNT, true));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16,  8, 2, false, 256,  4, 1024, 0, GGML_TYPE_COUNT, true));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16, 16, 4, false,  72, 13, 2048, 0, GGML_TYPE_COUNT, true));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16,  8, 2, false, 256, 32, 1024, 0, GGML_TYPE_COUNT, true));
    // BF16 result with a weight scale: per-expert NVFP4 scale applied by MMQ, per-tensor scale applied by cuBLAS as alpha (BF16 weights); on routes that do not apply it (FP8 per channel on MMVF and cuBLASLt, per expert on MMVF, per channel and expert in the fallback) the BF16 result is scaled afterwards
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_NVFP4,   GGML_TYPE_BF16, 8, 2, false, 256, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_BF16,    GGML_TYPE_F32,  256, 64, 1024, {1, 1}, {1, 1}, 1));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 256,  4, 1024, {1, 1}, {1, 1}, 2));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 256, 64, 1024, {1, 1}, {1, 1}, 2));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 8, 2, false, 256,  4, 1024));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 8, 2, false, 256, 32, 1024, 2));
    // F32 src1 so the mat-mat ID route with a weight scale runs on every backend
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_F32,   8, 2, false, 256, 32, 1024, 3));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_F32,   8, 2, false, 256, 32, 1024, 1));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_NVFP4,   GGML_TYPE_F32,   8, 2, false, 256, 32, 1024, 2));
    // n and k select split-K or stream-K on the bf16-dst mat-mat route, m leaves a partial output tile
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 256, 32, 4096, {1, 1}, {1, 1}, 2));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 180, 64, 1024, {1, 1}, {1, 1}, 2));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_F32,   8, 2, false, 180, 32, 1024, 2));
    // ggml_set_type: an F32 result in a BF16 context (the logits), a BF16 result of MUL_MAT_ID in an F32 context
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q6_K, GGML_TYPE_BF16, 256, 8, 1024, {1, 1}, {1, 1}, 0, GGML_TYPE_F32));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_F32, GGML_TYPE_Q4_K, GGML_TYPE_F32, 8, 2, false, 256, 32, 1024, 0, GGML_TYPE_BF16));

    // token-tile boundary coverage. With n_used == n_mats every token routes to every expert, so
    // each expert receives exactly n rows, with no dependence on the random draw. mul_mm_id is used
    // from 32 tokens up: n = 32, 33, 47, 48, 49 reach it, leaving a last tile of 32, 1, 15, 16 and
    // 17 rows - 16 and 17 straddle the point where the upper half stops being skipped. The smaller
    // n cover the same row counts on the mat-vec path.
    for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_IQ2_XS, GGML_TYPE_F16}) {
        for (int n : {1, 15, 16, 17, 31, 32, 33, 47, 48, 49}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 4, false, 512, n, 256));
        }
        // experts that receive no rows at all
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 1, false, 512, 1, 256));
    }

    // K-quant mat-vec with less superblocks per row than groups of threads, m = 70 leaves a partial last workgroup
    for (ggml_type type_a : {GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
        for (int64_t k : {256, 512, 768}) {
            for (int n : {1, 2, 8}) {
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 70, n, k, {1, 1}, {1, 1}));
            }
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 4, false, 70, 2, k));
        }
    }

    for (ggml_type type_a : other_types) {
        for (ggml_type type_b : {GGML_TYPE_F32}) {
            if (ggml_blck_size(type_a) != 256) {
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 1, ggml_blck_size(type_a), {1,  1}, {1, 1}));
            }
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 1, 256, {1,  1}, {1, 1}));
        }
    }

    // Test IQP panel path for all grid IQ types
    for (ggml_type type_a : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS,
                             GGML_TYPE_IQ3_S, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ4_XS}) {
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 16, 10, 256, {1, 1}, {1, 1}));
    }

    // Tile-aligned shapes for NVFP4 and IQ2_XXS across GEMV (n=1, 2) and HMX (n=16, 64) paths
    for (ggml_type type_a : {GGML_TYPE_NVFP4, GGML_TYPE_IQ2_XXS}) {
        for (int n : {1, 2, 16, 64}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 64, n, 256, {1, 1}, {1, 1}));
        }
    }
#else
    // m = a rows
    // n = b rows
    // k = cols
    std::uniform_int_distribution<> dist_m(1, 128);
    std::uniform_int_distribution<> dist_n(16, 128);
    std::uniform_int_distribution<> dist_k(1, 16);
    for (int i = 0; i < 1000; i++) {
        for (ggml_type type_a : all_types) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                int m = dist_m(rng);
                int n = dist_n(rng);
                int k = dist_k(rng) * ggml_blck_size(type_a);
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, m, n, k, { 1,  1}, {1, 1}));
            }
        }
    }
#endif
    // Exercise both small and larger batches with negative Q8 codes.
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 128,  8, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q2_K, GGML_TYPE_F32, 128, 43, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 128, 43, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 128, 43, 4096, {1, 1}, {1, 1}));

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  64, 2,  128, { 8,  1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  83, 2,  128, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  64, 2,   64, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  83, 2,   64, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  64, 45, 128, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 128, 45,  64, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 1056, 1, 193, {1,  1}, {4, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 1056, 1, 67,  {1,  1}, {4, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 16, 32, 32, { 1,  1}, {1, 1}, {0, 1, 2, 3}, 64, 3));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 77, 77, {12,1}, {1,1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 32, 4, 96, {3, 2}, {1, 1}, {0, 1, 2, 3}, 0, 1, true));
    // the first rows of a KV cache: a is a view whose batches are strided by the cache length
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 8,  1, 64, {8, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 5120));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 8, 16, 64, {8, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 5120));
    // the batches of a are padded, nb[2] is not a multiple of nb[1]
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 8, 1, 64, {8, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 16, 16));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 8, 16, 64, {8, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 16, 16));
    // Ragged expert slices, strided routing IDs and broadcast activations.
    for (ggml_type type : {GGML_TYPE_Q8_0, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ3_S, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_IQ2_XXS}) {
        for (int n : {3, 17, 33}) {
            for (bool broadcast : {false, true}) {
                test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 37, 2, broadcast, 65, n, 256));
            }
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 37, 2, false, 65, n, 256, 0, false, true));
        }
    }

    // Both experts receive every token
    for (ggml_type type : {GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K}) {
        for (int n : {64, 65}) {
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 2, 2, false, 33, n, 512));
        }
    }
    // more than 256 columns an expert, for which a backend may take larger tiles
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_P5_1, GGML_TYPE_F32, 2, 2, false, 130, 300, 512));

    // as is a view whose experts are strided by more rows than it uses
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 4, 2, false, 8,  1, 64, 64));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 4, 2, false, 8, 16, 64, 64));

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 576, 512, 576, {1,1}, {1,1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 1, 2048, 8192, {1,  1}, {1, 1}));

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 128, 128,  4352, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32,  64, 192, 17664, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 128, 128, 4096, {1, 1}, {2, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 512, 1, 256, {1, 1}, {1, 1}, {0, 1, 2, 3}, 512));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 512, 1, 512, {1, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 576));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 512, 1, 512, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 576, 0, 64*ggml_row_size(GGML_TYPE_Q8_0, 512)));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 512, 1, 512, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 515, 0, 0));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 512, 1, 512, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 576, 0, 64*ggml_row_size(GGML_TYPE_Q4_0, 512)));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 128, 256, 4096, {1, 1}, {1, 1}));

    for (ggml_type type_a : all_types) {
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1, 64, 256, {1,  1}, {1, 1}));
    }

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 6, 4096, 5120, {1, 1}, {1, 1}));

    // The dense ESIMD cases below are smaller than GGML_SYCL_DENSE_ESIMD_MIN_WEIGHTS (16M weights), so with the default
    // thresholds they check the paths that replace the dense ESIMD GEMM. Lower the threshold to run them on it.
    // Dense ESIMD K ranges (few row tiles, K of >= 16 stored blocks): ranges on separate threads, summed atomically.
    for (ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS, GGML_TYPE_Q8_0}) {
        for (int n : {17, 64, 100}) {
            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 64, n, 4096, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 96, n, 8192, {1, 1}, {1, 1}));
        }
        test_cases.emplace_back(new test_mul_mat_reused_weight(type, 4096, 64));
    }

    // Dense ESIMD tile tails and reuse after the single-column weight reorder.
    for (ggml_type type : { GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
                            GGML_TYPE_IQ4_XS }) {
        for (int n : {2, 31, 32, 33, 63, 64, 65, 80, 81, 127, 128, 129}) {
            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 96, n, 256, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat_reused_weight(type, 256, n));
        }
        test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 97, 65, 256, {1, 1}, {1, 1}));
    }

    // Dense ESIMD: short and odd K, row counts not a multiple of the row tile.
    for (ggml_type type : { GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
                            GGML_TYPE_IQ4_XS }) {
        for (int n : {33, 65, 129}) {
            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 24, n, 768, {1, 1}, {1, 1}));
        }
        test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 32, 129, 1536, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 25, 65, 768, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat_reused_weight(type, 768, 65));
    }

    // These reach the dense ESIMD GEMM with the default thresholds in a GGML_SYCL_F16 build: 2048 rows split K into
    // ranges, 2064 rows use 16-row tiles, 8192 rows keep the whole K per thread, and the reused-weight products have
    // more columns than the XMX mat-vec takes (80).
    for (ggml_type type : { GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
                            GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS }) {
        for (int n : {17, 127}) {
            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 2048, n, 8192, {1, 1}, {1, 1}));
        }
        test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 2064, 65, 8192, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 8192, 65, 2048, {1, 1}, {1, 1}));
        for (int n : {81, 127}) {
            test_cases.emplace_back(new test_mul_mat_reused_weight(type, 4096, n));
        }
    }

    // SIMD K boundaries, including tails shorter than one vector.
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        for (int k : {1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 48}) {
            test_cases.emplace_back(new test_mul_mat(type, type, 64, 17, k, {1, 1}, {1, 1}));
            if (type != GGML_TYPE_F32) {
                test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 64, 17, k, {1, 1}, {1, 1}));
            }
        }
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 64, 32,  65, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 64, 32,  80, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 64, 32,  80, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 131, 137, 80, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 131, 137, 80, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 133, 4));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 131, 137, 64, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 133, 4)); // misaligned A batch offset, K a multiple of the tile K
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 131, 137, 128, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 133, 4)); // misaligned A batch offset, K aligned for the large tile
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_BF16, 131, 137, 128, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 133, 4)); // misaligned A batch offset, K aligned for the large tile
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 128, 128, 128, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 133, 4)); // A batch stride is 1 mod 4
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 128, 128, 128, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 133, 2)); // A batch stride is 1 mod 8
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_BF16, 128, 128, 128, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 133, 2)); // A batch stride is 1 mod 8
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 128, 128, 128, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 133, 0, 4)); // A base pointer is 4-byte aligned
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 128, 1, 128, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 133, 4)); // A batch stride is 1 mod 4, mat-vec
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 128, 1, 128, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 129, 0, 4)); // A offset is 1 mod 4, mat-vec
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 128, 128, 128, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 133, 2)); // A batch stride is 2 mod 4
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 32,  80, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 64, 32, 588, {1, 1}, {1, 1})); // 14*14*3, e.g. conv_2d im2col
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 64, 32,  80, {4, 1}, {1, 1}));

#if 0
    // test the mat-mat path for Metal
    for (int k = 1; k < 512; ++k) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 64, 127, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 127, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 64, 77, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 77, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 64, 128, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 128, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, false, 50, 200, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, true, 50, 200, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, false, 50, 200, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, true, 50, 200, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 16, 16, false, 50, 200, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 16, 16, true, 50, 200, k));
    }
#endif

    for (auto bs2 : {1,3}) {
        for (auto bs : {1,2,4,8}) {
            for (auto nr : {1,4}) {
                for (uint32_t m = 0; m < 2; ++m) {
                    for (uint32_t k = 0; k < 2; ++k) {
                        for (ggml_type type: {GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32}) {
                            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 1056 + m, 1, 128 + k,  {bs,  bs2}, {nr, 1}, {0, 2, 1, 3}));
                            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 128 + m,  1, 1056 + k, {bs,  bs2}, {nr, 1}, {0, 1, 2, 3}, 2*1056 + k));
                        }
                    }
                }
            }
        }
    }

    // sycl backend will limit task global_range < MAX_INT
    // test case for f16-type-convert-to-fp32 kernel with large k under fp32 compute dtype (occurs in stable-diffusion)
    // however this case needs to alloc more memory which may fail in some devices (Intel Arc770, etc.)
    // this case is verified (pass) in Intel(R) Data Center GPU Max 1100 (sycl backend) and NV A30 (cuda backend)
    // test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 512, 262144, 9216, {1, 1}, {1, 1}));

    // test large experts*tokens
    for (bool b : {false, true}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, b, 32, 1024, 16));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 2, 2, b, 32, 8192, 64));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, b, 50, 200, 64));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, b, 32, 1024, 16));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, b, 50, 200, 64));
    }

    // One very large one to trigger a code path in CUDA requiring >1 pass over expert IDs due to shared memory limits:
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 16, 16, false, 32, 65536, 256));

    // For issue 27873
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 1, 1, false, 1, 8192, 4096));

    for (int k : {1, 63, 65}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 1, 1, false, 8, 16, k));
    }
    // odd k with few tokens, e.g. lora_b of a rank 1 LoRA on expert weights
    for (int n : {1, 2}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 4, 2, false, 32, n, 1));
    }

    // gpt-oss issue with Vulkan mmq_id
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_MXFP4, GGML_TYPE_F32, 32, 2, false, 2880, 32, 2880));
    // more than 256 experts (hoisted row-id path): 512 as in Qwen3.8-Flash-Next,
    // and 1024 at the LLAMA_MAX_EXPERTS limit
    for (int n : {1, 5, 64, 300}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_IQ3_S,  GGML_TYPE_F32,  512, 10, false, 128, n, 512));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_0,   GGML_TYPE_F32,  512, 10, false, 256, n, 128));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_IQ3_S,  GGML_TYPE_F32, 1024, 10, false, 128, n, 512));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_0,   GGML_TYPE_F32, 1024, 10, false, 256, n, 128));
    }
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_0, GGML_TYPE_F32, 32, 2, false, 2880, 32, 2880));

    // multiple blocks per row: exercises the block-stride loop and the
    // per-expert base offset, which k == 256 alone leaves untested
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_TQ1_0, GGML_TYPE_F32, 28, 10, false, 1024, 1, 4096));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_TQ1_0, GGML_TYPE_F32, 128, 8, false, 1024, 1, 2048));

    // repeated expert ids within a row
    for (ggml_type ta : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
        for (int n : {9, 16, 33, 64}) {
            test_cases.emplace_back(new test_mul_mat_id_dup(ta, GGML_TYPE_F32, 28, 10, false, 1024, n, 256));
        }
    }

    for (ggml_type ta : {GGML_TYPE_F16, GGML_TYPE_Q4_0}) {
        test_cases.emplace_back(new test_mul_mat_id_dup(ta, GGML_TYPE_F32, 1025, 10, false, 64, 33, 256, 0, true));
        test_cases.emplace_back(new test_mul_mat_id_dup(ta, GGML_TYPE_F32, 2050, 10, true, 64, 33, 256));
    }

    for (ggml_type type_a : all_types) {
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 2, false, 64, 16, 3*ggml_blck_size(type_a)));
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 2, false, 96, 1, 256));
    }

    // one token, short K (several rows per block), rows not a multiple of the block: the last block of an expert slot must not write into the next slot
    for (ggml_type type_a : all_types) {
        if (ggml_blck_size(type_a) < 32) {
            continue;
        }
        for (int n_used : {2, 4}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, n_used, false, 67, 1, 2*ggml_blck_size(type_a)));
        }
        // the same with skipped experts (id < 0): their zero rows must not go into the next slot either
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 4, false, 67, 1, 2*ggml_blck_size(type_a), 0, false, true));
    }

    // fork: T3_4 / U9_2 (256-weight blocks on T3_2's grid): blocks of random bytes (any grid code in either sub-block, see
    // init_tensor_uniform); the input widths 2304 and 5120 (rows starting at 2 mod 4 bytes), mat-vec and MMQ batch sizes,
    // and experts with skipped slots and per-channel per-expert weight scales
    for (ggml_type t : {GGML_TYPE_T3_4, GGML_TYPE_U9_2}) {
        for (ggml_type type_b : {GGML_TYPE_F32, GGML_TYPE_F16}) {
            for (int n : {1, 4, 16}) {
                test_cases.emplace_back(new test_mul_mat(t, type_b, 16, n, 512, {1, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(t, type_b, 16, n, 512, {3, 2}, {2, 2}));
                test_cases.emplace_back(new test_mul_mat(t, type_b, 16, n, 512, {2, 3}, {1, 1}, {0, 2, 1, 3}));
            }
        }
        for (int n : {1, 2, 3, 5, 8, 9, 17, 33, 129}) {
            // at least 7 outputs a case: the error of a single dot product is its relative error, large when it cancels
            for (auto mk : std::vector<std::pair<int64_t, int64_t>>{{16, 256}, {7, 2304}, {48, 5120}, {1001, 2304}, {1024, 4096}}) {
                test_cases.emplace_back(new test_mul_mat(t, GGML_TYPE_F32, mk.first, n, mk.second, {1, 1}, {1, 1}));
            }
        }
        for (int n : {1, 4, 9, 33}) {
            for (auto mk : std::vector<std::pair<int64_t, int64_t>>{{256, 2304}, {512, 5120}}) {
                // plain, then with skipped slots and a per-channel per-expert scale [m, n_mats]
                test_cases.emplace_back(new test_mul_mat_id(t, GGML_TYPE_F32, 8, 2, false, mk.first, n, mk.second));
                test_cases.emplace_back(new test_mul_mat_id(t, GGML_TYPE_F32, 8, 2, false, mk.first, n, mk.second, 0, false, true, 2));
            }
        }
        // the skip patterns of test_mul_mat_id_skip (pattern 4: every slot of every token skipped, as a rich stack sees
        // when no token routes to it) at one token, 2-8 and 9+, and many experts with 6 used, skipped slots and a
        // per-channel per-expert scale
        for (int pattern = 0; pattern <= 5; ++pattern) {
            for (int n : {1, 5, 16}) {
                test_cases.emplace_back(new test_mul_mat_id_skip(t, 16, 6, false, 256, n, 2304, pattern));
            }
        }
        for (int n : {1, 5, 16}) {
            test_cases.emplace_back(new test_mul_mat_id(t, GGML_TYPE_F32, 64, 6, false, 256, n, 2304, 0, false, true, 2));
        }
    }

    // fork: the coded types: blocks of random bytes (any digits, any scale step, see init_tensor_uniform). Rows of one block, of an odd
    // number and of more than one pass of a thread block; one column, short batches (one decode for the columns), and the tiles from 8
    // on, past the batch where other types go to the BLAS library; the factors of the rows; experts with skipped slots and factors
    for (ggml_type t : {GGML_TYPE_C3_1, GGML_TYPE_C5_1, GGML_TYPE_C9_1, GGML_TYPE_C27_1}) {
        const int64_t blck = ggml_blck_size(t);
        for (ggml_type type_b : {GGML_TYPE_F32, GGML_TYPE_F16}) {
            for (int n : {1, 4, 16}) {
                test_cases.emplace_back(new test_mul_mat(t, type_b, 16, n, 1024, {1, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(t, type_b, 16, n, 1024, {3, 2}, {2, 2}));
                test_cases.emplace_back(new test_mul_mat(t, type_b, 16, n, 1024, {2, 3}, {1, 1}, {0, 2, 1, 3}));
            }
        }
        for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 33, 129, 1100}) {
            for (auto mk : std::vector<std::pair<int64_t, int64_t>>{{16, blck}, {7, 3*blck}, {48, 4096}, {1001, 6656}, {256, 19968}}) {
                test_cases.emplace_back(new test_mul_mat(t, GGML_TYPE_F32, mk.first, n, mk.second, {1, 1}, {1, 1}));
                // a factor for every row
                test_cases.emplace_back(new test_mul_mat(t, GGML_TYPE_F32, mk.first, n, mk.second, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, 2));
            }
        }
        // two products and an ADD behind them, with and without the factors: each product takes its factors once. The small matrix runs a
        // block a column
        for (int n : {1, 2, 3, 4, 5, 6, 7, 8}) {
            for (auto mk : std::vector<std::pair<int64_t, int64_t>>{{96, blck}, {1001, 4096}}) {
                for (int scale_gran : {0, 2}) {
                    test_cases.emplace_back(new test_mul_mat(t, GGML_TYPE_F32, mk.first, n, mk.second, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 2, false, 0, 0, 0, false, scale_gran));
                }
            }
            test_cases.emplace_back(new test_mul_mat(t, GGML_TYPE_F32, 1001, n, 4096, {2, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, 2));
        }
        // the other forms of a factor, which the kernels must leave to the pass behind them: one for the whole matrix (of one row too), one
        // that is not contiguous, one an expert, one an expert and row, one for all experts. And a product in two parts of its rows
        for (int n : {1, 2, 5, 8, 33}) {
            for (int64_t m : {1, 48, 1001}) {
                test_cases.emplace_back(new test_mul_mat(t, GGML_TYPE_F32, m, n, 4096, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, 1));
                test_cases.emplace_back(new test_mul_mat(t, GGML_TYPE_F32, m, n, 4096, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, 2));
                test_cases.emplace_back(new test_mul_mat(t, GGML_TYPE_F32, m, n, 4096, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, 2, true));
            }
            for (int scale_gran : {1, 2, 3}) {
                for (bool scale_view : {false, true}) {
                    if (scale_gran != 3 || !scale_view) {
                        test_cases.emplace_back(new test_mul_mat_id(t, GGML_TYPE_F32, 8, 2, false, 8, n, 4096, 0, false, false, scale_gran, scale_view));
                        test_cases.emplace_back(new test_mul_mat_id(t, GGML_TYPE_F32, 8, 2, true, 256, n, 4096, 0, false, true, scale_gran, scale_view));
                    }
                }
            }
            test_cases.emplace_back(new test_mul_mat_row_parts(t, 1001, 512, n, 4096));
            test_cases.emplace_back(new test_mul_mat_row_parts(t, 96, 33, n, 3*blck));
        }
        for (int n : {1, 2, 4, 7, 8, 16, 33}) {
            for (auto mk : std::vector<std::pair<int64_t, int64_t>>{{7, 512}, {64, 2048}, {256, 4096}}) {
                test_cases.emplace_back(new test_mul_mat_exact(t, mk.first, n, mk.second));
            }
        }
        for (int n : {1, 4, 9, 33}) {
            for (auto mk : std::vector<std::pair<int64_t, int64_t>>{{256, 3*blck}, {512, 4096}}) {
                test_cases.emplace_back(new test_mul_mat_id(t, GGML_TYPE_F32, 8, 2, false, mk.first, n, mk.second));
                test_cases.emplace_back(new test_mul_mat_id(t, GGML_TYPE_F32, 8, 2, false, mk.first, n, mk.second, 0, false, true, 2));
            }
            test_cases.emplace_back(new test_mul_mat_id_folded(t, 8, 2, 3*blck, n, 4096));
            test_cases.emplace_back(new test_mul_mat_id_folded(t, 8, 2, 4096, n, 3*blck));
        }
        for (int pattern = 0; pattern <= 5; ++pattern) {
            for (int n : {1, 5, 16}) {
                test_cases.emplace_back(new test_mul_mat_id_skip(t, 16, 6, false, 256, n, 3*blck, pattern));
            }
        }
    }

    // fork: the routed experts of a rotated mistral-large5 file (orders/mistral5_rotation-1): the product on a folded input
    // at the previews' expert widths, NemoChonk Nano's up 768 (block 256: T3_4, U9_2) and down 4096, Flash's up 1536
    // (block 512) and down 7168, and 2048; mat-vec and MMQ batch sizes
    for (int n : {1, 4, 9, 33}) {
        for (ggml_type t : {GGML_TYPE_T3_4, GGML_TYPE_U9_2}) {
            test_cases.emplace_back(new test_mul_mat_id_folded(t, 8, 2, 4096, n, 768));
        }
        for (ggml_type t : {GGML_TYPE_T3_2, GGML_TYPE_U9_2}) {
            test_cases.emplace_back(new test_mul_mat_id_folded(t, 8, 2, 768, n, 4096));
            test_cases.emplace_back(new test_mul_mat_id_folded(t, 8, 2, 1536, n, 2048));
            test_cases.emplace_back(new test_mul_mat_id_folded(t, 8, 2, 7168, n, 1536));
            test_cases.emplace_back(new test_mul_mat_id_folded(t, 8, 2, 1536, n, 7168));
        }
    }

    // fork: T3_6 / U9_3 (64-weight blocks on T3_2's grid): blocks of random bytes (any grid code, see init_tensor_uniform).
    // The input widths: 64 (one block), 1856 (29 blocks, the routed experts' down projection of a nemotron_h model, whose
    // last MMQ step of 256 weights holds one block of the row and three past it), 2688 (42 blocks, its up projection),
    // 2304 and 4096; rows start at any even byte (T3_6) or any byte (U9_3). Mat-vec and MMQ batch sizes; experts with
    // skipped slots and per-channel per-expert weight scales at the model's shapes; GET_ROWS and CPY.
    for (ggml_type t : {GGML_TYPE_T3_6, GGML_TYPE_U9_3}) {
        for (ggml_type type_b : {GGML_TYPE_F32, GGML_TYPE_F16}) {
            for (int n : {1, 4, 16}) {
                test_cases.emplace_back(new test_mul_mat(t, type_b, 16, n, 1856, {1, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(t, type_b, 16, n, 512, {3, 2}, {2, 2}));
                test_cases.emplace_back(new test_mul_mat(t, type_b, 16, n, 1856, {2, 3}, {1, 1}, {0, 2, 1, 3}));
            }
        }
        for (int n : {1, 2, 3, 5, 8, 9, 17, 33, 129}) {
            for (auto mk : std::vector<std::pair<int64_t, int64_t>>{{1, 64}, {7, 1856}, {48, 2688}, {1001, 1856}, {13, 2304}, {256, 4096}}) {
                test_cases.emplace_back(new test_mul_mat(t, GGML_TYPE_F32, mk.first, n, mk.second, {1, 1}, {1, 1}));
            }
        }
        for (int n : {1, 4, 9, 33}) {
            for (auto mk : std::vector<std::pair<int64_t, int64_t>>{{2688, 1856}, {1856, 2688}, {256, 64}}) {
                // plain, then with skipped slots and a per-channel per-expert scale [m, n_mats]
                test_cases.emplace_back(new test_mul_mat_id(t, GGML_TYPE_F32, 8, 2, false, mk.first, n, mk.second));
                test_cases.emplace_back(new test_mul_mat_id(t, GGML_TYPE_F32, 8, 2, false, mk.first, n, mk.second, 0, false, true, 2));
            }
        }
    }

    // fork: the ternary and nine-level types held to the CPU at 1e-10 (test_mul_mat_exact): mat-vec batch sizes (MMVQ)
    // and two of MMQ's
    for (ggml_type t : {GGML_TYPE_T3_1, GGML_TYPE_T3_2, GGML_TYPE_T3_4, GGML_TYPE_U9_1, GGML_TYPE_U9_2}) {
        for (int n : {1, 2, 4, 8, 16, 33}) {
            for (auto mk : std::vector<std::pair<int64_t, int64_t>>{{7, 512}, {64, 2048}, {256, 4096}}) {
                test_cases.emplace_back(new test_mul_mat_exact(t, mk.first, n, mk.second));
            }
        }
    }

    // fork: GGML_TYPE_T3_2 (512-weight blocks) has its own cases: the shared type lists feed loops with K = 256
    {
        const ggml_type t32 = GGML_TYPE_T3_2;
        // MUL_MAT as base_types (16 rows), K = 512 / 1024, src1 f32 and f16, with and without broadcast / permutation
        for (ggml_type type_b : {GGML_TYPE_F32, GGML_TYPE_F16}) {
            for (int64_t k : {512, 1024}) {
                for (int n : {1, 4, 16}) {
                    test_cases.emplace_back(new test_mul_mat(t32, type_b, 16, n, k, {1, 1}, {1, 1}));
                    test_cases.emplace_back(new test_mul_mat(t32, type_b, 16, n, k, {3, 2}, {2, 2}));
                    test_cases.emplace_back(new test_mul_mat(t32, type_b, 16, n, k, {3, 1}, {2, 1}));
                    test_cases.emplace_back(new test_mul_mat(t32, type_b, 16, n, k, {2, 3}, {1, 1}, {0, 2, 1, 3}));
                    test_cases.emplace_back(new test_mul_mat(t32, type_b, 16, n, k, {2, 3}, {1, 1}, {0, 1, 3, 2}));
                    test_cases.emplace_back(new test_mul_mat(t32, type_b, 16, n, k, {2, 3}, {1, 1}, {0, 3, 2, 1}));
                    test_cases.emplace_back(new test_mul_mat(t32, type_b, 16, n, k, {1, 1}, {1, 2}, {0, 2, 1, 3}));
                }
            }
            // stream-k fixup, large batch
            test_cases.emplace_back(new test_mul_mat(t32, type_b, 16,  8, 2048, {3, 2}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(t32, type_b, 16, 16, 2048, {3, 2}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(t32, type_b, 16,  8, 512, {1536, 1}, {1, 1}));
        }
        // MMVQ (n <= 8) and MMQ (n > 8), odd n (as the speculative-verify list), odd and large row counts, K up to 4096
        for (int n : {1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 33, 64, 129}) {
            for (auto mk : std::vector<std::pair<int64_t, int64_t>>{{48, 2560}, {1000, 1024}, {3000, 512}, {1, 512}, {7, 1024}, {1001, 2048}, {4096, 4096}}) {
                if (mk.first == 1) {
                    // the CPU rounds activations to 8 bits: one to three values near zero then miss the limit of random activations
                    test_cases.emplace_back(new test_mul_mat_exact(t32, 1, n, mk.second));
                    continue;
                }
                test_cases.emplace_back(new test_mul_mat(t32, GGML_TYPE_F32, mk.first, n, mk.second, {1, 1}, {1, 1}));
            }
        }
        // MUL_MAT_ID as base_types (m = 512) at K = 512; odd row counts (the one-column row tail); the u_t3p K = 4096
        for (int n_mats : {4, 8}) {
            for (int n_used : {1, 2, 4}) {
                for (bool b : {false, true}) {
                    for (int n : {1, 4, 5, 17, 32, 129}) {
                        test_cases.emplace_back(new test_mul_mat_id(t32, GGML_TYPE_F32, n_mats, n_used, b, 512, n, 512));
                    }
                }
            }
        }
        for (int64_t m : {1, 6, 7, 9, 1001, 1002}) {
            for (int n : {1, 2, 8, 33}) {
                if (m*n < 6) {
                    continue; // two or four values: too few for random activations, see above
                }
                for (int64_t k : {512, 2048, 4096}) {
                    test_cases.emplace_back(new test_mul_mat_id(t32, GGML_TYPE_F32, 4, 2, false, m, n, k));
                }
            }
        }
        for (int n : {1, 8, 64}) {
            test_cases.emplace_back(new test_mul_mat_id(t32, GGML_TYPE_F32, 16, 8, false, 4096, n, 4096));
        }
    }

    // Test IQP panel path for all grid IQ types
    for (ggml_type type_a : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS,
                             GGML_TYPE_IQ3_S, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ4_XS}) {
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 4, false, 16, 10, 256));
    }

    for (ggml_type type_a : base_types) {
        for (ggml_type type_b : {GGML_TYPE_F32 /*, GGML_TYPE_F16 */}) {
            for (int n_mats : {4, 8}) {
                for (int n_used : {1, 2, 4}) {
                    for (bool b : {false, true}) {
                        for (int n : {1, 4, 5, 17, 32, 129}) {
                            int m = 512;
                            int k = 256;
                            test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, n_mats, n_used, b, m, n, k));
                        }
                    }
                }
            }
        }
    }

    for (ggml_type type_a : other_types) {
        for (ggml_type type_b : {GGML_TYPE_F32 /*, GGML_TYPE_F16 */}) {
            for (int n_mats : {4}) {
                for (int n_used : {2}) {
                    for (bool b : {false}) {
                        for (int n : {1, 32}) {
                            int m = 512;
                            int k = 256;
                            test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, n_mats, n_used, b, m, n, k));
                        }
                    }
                }
            }
        }
    }

    // MMVQ row tails: row counts that are not a multiple of the rows of an MMVQ block (one token: 4 rows at K < 4096 for the
    // 128-weight blocks and Q1_0, 8 for P5_1, 2 for the two-row types at larger K; 2 rows at 2-8 tokens). The tail rows of
    // the last block must not be loaded past the matrix nor written into the next expert slot (MUL_MAT_ID) or past dst.
    for (ggml_type type_a : {GGML_TYPE_T3_1, GGML_TYPE_T3_3, GGML_TYPE_P5_0, GGML_TYPE_P5_1, GGML_TYPE_P5_2, GGML_TYPE_U9_1, GGML_TYPE_Q1_0, GGML_TYPE_Q2_0, GGML_TYPE_Q4_0}) {
        // m = 5 instead of 1 (2 Dec): a single output value made the relative-error check flaky against the CPU
        // reference (8-bit activations there); 5 still leaves a 1-row tail for 4-row blocks and 3 unused rows for 8-row ones
        for (int64_t m : {5, 7, 9, 1001}) {
            for (int64_t k : {1152, 2304, 4608}) {
                for (int64_t n : {1, 8, 64}) {
                    test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}));
                    for (bool b : {false, true}) {
                        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 2, b, m, n, k));
                    }
                    if (k != 4608) {
                        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 128, 8, false, m, n, k));
                    }
                }
            }
        }
        // the 200058 rows of the Inkling-2-Mini head
        for (int64_t n : {1, 8, 64}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 200058, n, 1152, {1, 1}, {1, 1}));
        }
    }

    // skipped slots (id -1) and repeated ids in fixed patterns on every MUL_MAT_ID path: 1 token (MMVQ), 4 (MMVQ, several
    // tokens), 16, 64, 257 (MMQ; MMF for F16 at 256 rows, the generic path for F16 at 1001 rows)
    for (ggml_type type_a : {GGML_TYPE_T3_1, GGML_TYPE_T3_3, GGML_TYPE_P5_0, GGML_TYPE_P5_1, GGML_TYPE_P5_2, GGML_TYPE_U9_1, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_F16}) {
        for (int pattern = 0; pattern < 5; ++pattern) {
            for (int64_t n : {1, 4, 16, 64, 257}) {
                for (int64_t m : {256, 1001}) {
                    test_cases.emplace_back(new test_mul_mat_id_skip(type_a, 8, 2, false, m, n, 2304, pattern));
                    test_cases.emplace_back(new test_mul_mat_id_skip(type_a, 4, 4, true,  m, n, 1152, pattern));
                }
                test_cases.emplace_back(new test_mul_mat_id_skip(type_a, 128, 8, false, 256, n, 2304, pattern));
            }
        }
    }
    // other negative ids than -1
    // Qwen4 expert shapes (tiered stacks send -1 to the stack that does not hold an expert): T3_2 (K % 512 == 0) and
    // U27_1 beside P5_1 / U9_1, gate / up K = 2048, down K = 512, 8 of 32 experts per token, every -1 pattern
    // fork: tiered experts with a Q2_0 plain stack beside a P5_0 rich stack, gate / up 640 x 2560,
    // down 2560 x 640, 16 experts a token, every -1 pattern (each stack sees -1 for the experts the other holds); 128
    // stacks, and 512 at one pattern
    for (ggml_type type_a : {GGML_TYPE_Q2_0, GGML_TYPE_P5_0}) {
        for (int pattern = 0; pattern < 5; ++pattern) {
            for (int64_t n : {1, 4, 16, 64, 257}) {
                test_cases.emplace_back(new test_mul_mat_id_skip(type_a, 128, 16, false,  640, n, 2560, pattern));
                test_cases.emplace_back(new test_mul_mat_id_skip(type_a, 128, 16, false, 2560, n,  640, pattern));
            }
        }
        for (int64_t n : {1, 16, 257}) {
            test_cases.emplace_back(new test_mul_mat_id_skip(type_a, 512, 16, false,  640, n, 2560, 0));
            test_cases.emplace_back(new test_mul_mat_id_skip(type_a, 512, 16, false, 2560, n,  640, 0));
        }
    }
    // fork (T3_3): tiered experts with a T3_3 plain stack beside the P5_0 rich one, gate / up 640 x 2560,
    // down 2560 x 640, 16 experts a token, every -1 pattern, and the whole tiered group (see above)
    for (int pattern = 0; pattern < 5; ++pattern) {
        for (int64_t n : {1, 4, 16, 64, 257}) {
            test_cases.emplace_back(new test_mul_mat_id_skip(GGML_TYPE_T3_3, 128, 16, false,  640, n, 2560, pattern));
            test_cases.emplace_back(new test_mul_mat_id_skip(GGML_TYPE_T3_3, 128, 16, false, 2560, n,  640, pattern));
        }
    }
    for (int64_t n : {1, 16, 257}) {
        test_cases.emplace_back(new test_mul_mat_id_skip(GGML_TYPE_T3_3, 512, 16, false,  640, n, 2560, 0));
        test_cases.emplace_back(new test_mul_mat_id_skip(GGML_TYPE_T3_3, 512, 16, false, 2560, n,  640, 0));
    }
    // fork: P5_4 / T3_7 (640-weight blocks: K a multiple of 640): MUL_MAT, MUL_MAT_ID (row tails, 8 and 128 experts),
    // GET_ROWS, and the fused tier paths with T3_7 plain beside P5_4 rich, at each token range
    for (ggml_type type_a : {GGML_TYPE_P5_4, GGML_TYPE_T3_7}) {
        for (int64_t m : {5, 7, 9, 1001}) {
            for (int64_t k : {640, 1280, 2560, 3840}) {
                for (int64_t n : {1, 8, 64}) {
                    test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}));
                    for (bool b : {false, true}) {
                        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 2, b, m, n, k));
                    }
                }
            }
        }
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 128, 8, false, 640, 16, 2560));
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 128, 8, false, 2560, 16, 640));
    }
    for (ggml_type type_a : {GGML_TYPE_T3_2, GGML_TYPE_U27_1, GGML_TYPE_U27_2, GGML_TYPE_P5_1, GGML_TYPE_U9_1}) {
        for (int pattern = 0; pattern < 5; ++pattern) {
            for (int64_t n : {1, 4, 16, 64, 257}) {
                test_cases.emplace_back(new test_mul_mat_id_skip(type_a, 32, 8, false,  512, n, 2048, pattern));
                test_cases.emplace_back(new test_mul_mat_id_skip(type_a, 32, 8, false, 2048, n,  512, pattern));
            }
        }
    }
    for (ggml_type type_a : {GGML_TYPE_T3_1, GGML_TYPE_T3_3, GGML_TYPE_P5_0, GGML_TYPE_P5_1, GGML_TYPE_P5_2, GGML_TYPE_U9_1, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_F16}) {
        for (int64_t n : {1, 4, 16, 64}) {
            test_cases.emplace_back(new test_mul_mat_id_skip(type_a, 8, 2, false, 1001, n, 2304, 5));
            test_cases.emplace_back(new test_mul_mat_id_skip(type_a, 128, 8, false, 256, n, 2304, 5));
        }
    }
    // a short batch (2 to 4 columns, the verify step of a speculative decode): U27_1 in the rows layout with a chunk
    // decoded once for the columns (K = 512, 1024, 2048: 16, 32, 64 threads a row; a row count with a tail), small
    // matrices with a block a column (rows x columns <= 1024, on both sides of it), and the K-quants at one column
    // with K = 2048 (a row is one pass of the block: four rows a block)
    for (int64_t n : {2, 3, 4}) {
        for (int64_t k : {512, 1024, 2048}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_U27_1, GGML_TYPE_F32, 1027, n, k, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_U27_2, GGML_TYPE_F32, 1027, n, k, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_U81_1, GGML_TYPE_F32, 1027, n, k, {1, 1}, {1, 1}));
        }
        for (ggml_type type_a : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_U27_1, GGML_TYPE_U27_2, GGML_TYPE_U81_1, GGML_TYPE_T3_2}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 260, n, 8192, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 67,  n, 2048, {1, 1}, {1, 1}));
        }
    }
    // rows of src1 one value further apart than they are long, for the kernels that take several of them at a time
    for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_T3_2, GGML_TYPE_P5_1, GGML_TYPE_U27_1, GGML_TYPE_U27_2, GGML_TYPE_U81_1}) {
        for (int64_t n : {2, 3, 4}) {
            test_cases.emplace_back(new test_mul_mat_src1_stride(type_a, GGML_TYPE_F32, 67, n,  512, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat_src1_stride(type_a, GGML_TYPE_F32, 67, n, 2048, {1, 1}, {1, 1}));
        }
    }
    // rows of an odd number of blocks (K = 384): with 82-byte blocks every second row of U27_2 starts 2 bytes off a
    // 4-byte boundary
    for (ggml_type type_a : {GGML_TYPE_U27_1, GGML_TYPE_U27_2}) {
        for (int64_t n : {1, 3, 64}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1027, n, 384, {1, 1}, {1, 1}));
        }
    }
    // rows of src1 one value further apart than they are long, for the kernels that take several of them at a time
    for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_T3_2, GGML_TYPE_P5_1, GGML_TYPE_U27_1, GGML_TYPE_U81_1}) {
        for (int64_t n : {2, 3, 4}) {
            test_cases.emplace_back(new test_mul_mat_src1_stride(type_a, GGML_TYPE_F32, 67, n,  512, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat_src1_stride(type_a, GGML_TYPE_F32, 67, n, 2048, {1, 1}, {1, 1}));
        }
    }
    // one column, rows whose chunks of 32 weights do not fill a subgroup: several rows share one (Vulkan), and the last one of each
    // matrix of the batch is not full
    for (ggml_type type_a : {GGML_TYPE_U27_1, GGML_TYPE_U81_1, GGML_TYPE_P5_1}) {
        for (int64_t k : {384, 640}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1027, 1, k, {3, 1}, {1, 1}));
        }
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_T3_2, GGML_TYPE_F32, 1027, 1, 1536, {3, 1}, {1, 1}));
    // the two tensors of a split Qwen4 head (40,960 rows of U81_1, 207,360 of U27_1, K = 2048): one token, the few
    // tokens of a verify step, and batches
    for (int64_t n : {1, 2, 3, 4, 5, 8, 9, 16, 64}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_U81_1, GGML_TYPE_F32, 40960, n, 2048, {1, 1}, {1, 1}));
        if (n <= 4 || n == 16) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_U27_1, GGML_TYPE_F32, 207360, n, 2048, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_U27_2, GGML_TYPE_F32, 207360, n, 2048, {1, 1}, {1, 1}));
        }
    }
    // more columns than the usual tile of a matrix shader has: few rows and long ones (a GPU with many cores splits such a product along K),
    // rows of an odd number of blocks, and two matrices with two batches each
    for (ggml_type type_a : {GGML_TYPE_U27_1, GGML_TYPE_U81_1, GGML_TYPE_P5_1, GGML_TYPE_T3_2}) {
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 260, 129, 4096, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_U27_1, GGML_TYPE_F32, 1027, 300, 384, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_U27_1, GGML_TYPE_F32,  130, 200, 512, {2, 1}, {2, 1}));
    for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1027, 1, 2048, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 3,    1, 2048, {1, 1}, {1, 1}));
    }
    // few-row MMQ (Q8_0, 9-24 tokens where the GPU has it)
    for (int pattern = 0; pattern < 5; ++pattern) {
        for (int64_t n : {9, 16, 24}) {
            test_cases.emplace_back(new test_mul_mat_id_skip(GGML_TYPE_Q8_0, 8, 2, false, 1001, n, 3072, pattern));
            test_cases.emplace_back(new test_mul_mat_id_skip(GGML_TYPE_Q8_0, 128, 8, false, 256, n, 3072, pattern));
        }
    }

    // skipped slots (negative ids)
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GGML_TYPE_MXFP4}) {
        for (int n_used : {1, 2, 4}) {
            for (bool b : {false, true}) {
                for (int n : {1, 4, 33, 129}) {
                    test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, n_used, b, 512, n, 256, 0, false, true));
                }
            }
        }
    }
    // skipped slots at 2 to 32 tokens with K = 2 units of 256 values, e.g. for the CUDA few-row MMQ, and with all slots skipped
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_Q4_0, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K,
                             GGML_TYPE_Q8_0, GGML_TYPE_IQ4_XS, GGML_TYPE_MXFP4, GGML_TYPE_NVFP4}) {
        for (bool b : {false, true}) {
            for (int n : {2, 3, 5, 8, 9, 16, 32}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 4, b, 96, n, 512, 0, false, true));
            }
        }
        for (int n : {1, 2, 8, 9, 33}) {
            test_cases.emplace_back(new test_mul_mat_id_skip_all(type_a, GGML_TYPE_F32, 8, 4, false, 96, n, 512, 0, false, true));
        }
    }
    // BF16 src1, CUDA takes MMVF for these
    for (int n : {1, 2, 8}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_BF16, 8, 4, false, 96, n, 512, 0, false, true));
        test_cases.emplace_back(new test_mul_mat_id_skip_all(GGML_TYPE_BF16, GGML_TYPE_BF16, 8, 4, false, 96, n, 512, 0, false, true));
    }
    // BF16 weights beyond the f16 range keep it in the grouped paths
    for (int n : {8, 64, 256}) {
        test_cases.emplace_back(new test_mul_mat_id_wide_range(GGML_TYPE_BF16, GGML_TYPE_F32, 8, 2, false, 256, n, 1024));
    }
    // more tokens than the CUDA MMF takes, the experts are done one by one
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 4, 2, false, 32, 600, 64, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id_skip_all(GGML_TYPE_F32, GGML_TYPE_F32, 4, 2, false, 32, 600, 64, 0, false, true));
    // more tokens than a GPU has SMs, a CUDA block zeroes the rows of several tokens
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_0, GGML_TYPE_F32, 8, 4, false, 96, 600, 512, 0, false, true));
    // single-expert prefill (n_used == 1): exercises mm_ids_helper<1> in both MMF and MMQ, with skipped slots
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0}) {
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 1, false, 64, 512, 256, 0, false, true));
    }
    test_cases.emplace_back(new test_mul_mat_id_skip_all(GGML_TYPE_BF16, GGML_TYPE_F32, 4, 1, false, 64, 512, 256, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_0, GGML_TYPE_F32, 16, 1, false, 96, 600, 512, 0, false, true));
    // large n_mats (e.g. MoE cache bank with >6143 slots): exercises hash mmq-few and tiles_by_col mm_ids_helper paths
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512, 0, false, false));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, true,  16, 32, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id_dup(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512));
    test_cases.emplace_back(new test_mul_mat_id_skip_all(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 6400, 10, false, 16, 32, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id_dup(GGML_TYPE_Q8_0, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16,  GGML_TYPE_F32, 6400, 10, false, 32, 16, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16,  GGML_TYPE_F32, 6400, 10, true,  32, 32, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id_skip_all(GGML_TYPE_F16, GGML_TYPE_F32, 6400, 10, false, 32, 32, 512, 0, false, true));
    // nentries > 1024 with few-row MMQ: exercises the non-hash fallback quantizer
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 128, 128, false, 16, 9, 512, 0, false, true));
    // n_used == n_mats, so every expert can be skipped
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 4, 4, false, 512, 64, 256, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 1, 1, false, 8, 16, 1, 0, false, true));

    // multi-token (2 <= n <= 8) MoE MMVQ edge cases: strided experts (m_v > m), ids_offset, skip, and non-512-multiple k
    for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GGML_TYPE_MXFP4}) {
        for (int n : {2, 4, 8}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 2, false, 128, n, 256, 0, true, true));
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 2, false, 128, n, 256, 256, true, true));
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 4, true, 128, n, 768, 0, false, false));
        }
    }


    for (ggml_type type_a : base_types) {
        for (ggml_type type_b : {GGML_TYPE_F32, GGML_TYPE_F16}) {
            for (int n : {1, 16}) {
                for (int k : {1, 16}) {
                    for (int bs2 : {1, 3}) {
                        for (int bs3 : {1, 3}) {
                            for (int nr2 : {1, 2}) {
                                for (int nr3 : {1, 2}) {
                                    test_cases.emplace_back(new test_out_prod(type_a, type_b, 256, n, k, {bs2, bs3}, {nr2, nr3}));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32, 32, 13, 17, {2, 2}, {2, 1}, true, true));
    // a transposed b with one column (k = 1) or one row (n = 1) has equal strides
    test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32, 32, 13, 1, {2, 2}, {2, 1}, true));
    test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32, 32, 1, 17, {2, 2}, {2, 1}, true));
    test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32, 128, 128, 128, {1, 1}, {2, 1}, false, true));
    test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32, 128, 128, 128, {1, 1}, {2, 1}, true, true));

    // ne2 sweep to cover the cublasSgemmStridedBatched path (dps2 == 1, ne2 > 1)
    for (int64_t ne2 : {1, 8, 16, 32}) {
        test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32,
                                                  256, 16, 16, {ne2, 1}, {1, 1}));
    }

    // nr2 sweep to cover the cublasSgemmBatched pointer-array path (dps2 > 1)
    for (int64_t nr2 : {8, 16, 32}) {
        test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32,
                                                  256, 16, 16, {1, 1}, {nr2, 1}));
    }

    // fork: the widths of Muse Glimmer 1.5 30B's packed matrices: MUL_MAT of P5_1, T3_2, U9_2 and U27_1 at K = 6656 (the
    // hidden width, 13 blocks of 512), 19968 (the MLP's, 39 x 512) and 4096 (the attention's), at MMVQ and MMQ batch
    // sizes and a row count that leaves a tail in every MMVQ block
    for (ggml_type type_a : {GGML_TYPE_P5_1, GGML_TYPE_T3_2, GGML_TYPE_U9_2, GGML_TYPE_U27_1}) {
        for (int64_t k : {6656, 19968, 4096}) {
            for (int n : {1, 2, 8, 9, 64, 129}) {
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 33, n, k, {1, 1}, {1, 1}));
            }
        }
    }

    // T3_2 MUL_MAT_ID past MMVQ's batch limit (on Blackwell MMVQ takes up to ggml_cuda_mmvq_mmid_max_tokens tokens in
    // groups of the limit; GGML_CUDA_MMID_MMVQ_TOKENS moves it): the MoE kernel (3 or more blocks a row) and the rows
    // layout (1-2 blocks), uneven groups, an odd row count, skipped slots, a scale per row and expert
    for (int64_t k : { 6144, 5120, 3584, 2048, 1536, 1024, 512 }) {
        for (int64_t n : { 9, 16, 17, 24, 33, 64 }) {
            test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_T3_2, GGML_TYPE_F32, 64, 16, false, 96, n, k, 0, false, false, 2));
        }
    }
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_T3_2, GGML_TYPE_F32, 64, 16, false, 97, 13, 3584, 0, false, false, 2));
    for (int64_t n : { 12, 16 }) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_T3_2, GGML_TYPE_F32, 64, 16, false, 96, n, 3584, 0, false, true, 2));
    }
}
#ifdef _MSC_VER
#pragma optimize("", on)
#endif

void add_perf_cases_gemm(std::vector<std::unique_ptr<test_case>> & test_cases) {
    // Mistral Large 5's residual streams at Nano's width (3072) and Flash's (5632), one token and a prompt batch of 512:
    // the read [3 -> 1], the update's gains [1 -> 3]
    for (int64_t n_embd : {3072, 5632}) {
        for (int64_t n : {n_embd, n_embd*512}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 1, n, 3, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 3, n, 1, {1, 1}, {1, 1}));
        }
    }

    // MUL_MAT_ID at the Inkling-2-Mini expert shapes (128 experts, top-8; gate/up 2304 -> 1152, down 1152 -> 2304) and the
    // 200058-row head, for the row-tail fix; pattern 0 skips about 2/3 of the slots
    for (ggml_type type_a : {GGML_TYPE_T3_1, GGML_TYPE_T3_3, GGML_TYPE_P5_0, GGML_TYPE_P5_1, GGML_TYPE_P5_2, GGML_TYPE_U9_1, GGML_TYPE_Q1_0, GGML_TYPE_Q2_0, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0}) {
        for (auto [m, k] : std::vector<std::pair<int64_t, int64_t>>{{1152, 2304}, {2304, 1152}}) {
            for (int64_t n : {1, 4, 16, 512}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 128, 8, false, m, n, k));
            }
            for (int64_t n : {1, 512}) {
                test_cases.emplace_back(new test_mul_mat_id_skip(type_a, 128, 8, false, m, n, k, 0));
            }
        }
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 200058, 1, 1152, {1, 1}, {1, 1}));
    }

    // fork: a nemotron_h model's routed experts (128 stacks, top-6; up 2688 -> 1856, down 1856 -> 2688) in T3_6 / U9_3,
    // against the same products with the input width padded to 1920 (15 blocks of 128) in T3_1 / U9_1, and to 2048 in
    // T3_4. Plain products of one [2688, k] matrix and the expert stacks, mat-vec and batched
    for (auto [t, k] : std::vector<std::pair<ggml_type, int64_t>>{{GGML_TYPE_T3_6, 1856}, {GGML_TYPE_T3_1, 1920}, {GGML_TYPE_T3_4, 2048},
                                                                   {GGML_TYPE_U9_3, 1856}, {GGML_TYPE_U9_1, 1920}}) {
        for (int64_t n : {1, 4, 16, 512}) {
            test_cases.emplace_back(new test_mul_mat(t, GGML_TYPE_F32, 2688, n, k, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat_id(t, GGML_TYPE_F32, 128, 6, false, 2688, n, k));
        }
    }
    for (ggml_type t : {GGML_TYPE_T3_6, GGML_TYPE_T3_1, GGML_TYPE_U9_3, GGML_TYPE_U9_1}) {
        for (int64_t n : {1, 16, 512}) {
            test_cases.emplace_back(new test_mul_mat_id(t, GGML_TYPE_F32, 128, 6, false, 1856, n, 2688));
        }
    }

    // fork: tiered experts, 512 stacks, top-16, 640 x 2560 and 2560 x 640; pattern 0 skips about 2/3
    // of the slots (the tiered stacks)
    for (ggml_type type_a : {GGML_TYPE_Q2_0, GGML_TYPE_T3_3, GGML_TYPE_P5_0, GGML_TYPE_Q8_0}) {
        for (auto [m, k] : std::vector<std::pair<int64_t, int64_t>>{{640, 2560}, {2560, 640}}) {
            for (int64_t n : {1, 16}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 512, 16, false, m, n, k));
                test_cases.emplace_back(new test_mul_mat_id_skip(type_a, 512, 16, false, m, n, k, 0));
            }
        }
    }

    // qwen4exp (Qwen4-35B-A3B) decode shapes, rows x columns. Hyper-connection mixer: down_inject 260 x 8192, up 8192 x 256.
    // Linear attention: qkv+gate 12288 x 2048, beta/alpha 64 x 2048, out 2048 x 4096. Full attention: q 8192 x 2048,
    // k and v 512 x 2048. Shared expert: 512 x 2048 and 2048 x 512. Head: 248320 x 2048.
    // Experts: 256 stacks, top-8, 512 x 2048 and 2048 x 512; pattern 0 skips about 2/3 of the slots (the tiered stacks).
    for (ggml_type type_a : {GGML_TYPE_U27_1, GGML_TYPE_U27_2, GGML_TYPE_T3_2, GGML_TYPE_P5_1, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K}) {
        for (auto [m, k] : std::vector<std::pair<int64_t, int64_t>>{{260, 8192}, {8192, 256}, {12288, 2048}, {64, 2048}, {2048, 4096},
                                                                    {8192, 2048}, {512, 2048}, {2048, 512}, {248320, 2048}}) {
            if (k % ggml_blck_size(type_a) != 0) {
                continue; // the 256-wide mixer input does not fill a 512-weight block
            }
            for (int64_t n : {1, 4}) {
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}));
            }
        }
        for (auto [m, k] : std::vector<std::pair<int64_t, int64_t>>{{512, 2048}, {2048, 512}}) {
            for (int64_t n : {1, 4}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 256, 8, false, m, n, k));
            }
            test_cases.emplace_back(new test_mul_mat_id_skip(type_a, 256, 8, false, m, 1, k, 0));
        }
    }

    // NemoChonk hyper-connection shapes: n = n_embd (3072) x n_tokens (1 = decode, 512 = one prefill ubatch)
    for (int64_t n : {3072, 3072*512}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32,  GGML_TYPE_F32, 1, n, 3, {1, 1}, {1, 1})); // read
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 3, n, 3, {1, 1}, {1, 1})); // mix
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32,  GGML_TYPE_F32, 3, n, 1, {1, 1}, {1, 1})); // write
    }

    // hyper-connection stream mixes: 3 streams, 3072 features, 512 tokens
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 1, 3072*512, 3, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 3, 3072*512, 3, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 3, 3072*512, 1, {1, 1}, {1, 1}));

    // MoE expert projections at decode sizes, 256 experts, 8 used: gate/up [2048 -> 512] and down [512 -> 2048]
    for (int n : {1, 2, 4, 8}) {
        for (ggml_type t : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS}) {
            test_cases.emplace_back(new test_mul_mat_id(t, GGML_TYPE_F32, 256, 8, false, 512, n, 2048));
            test_cases.emplace_back(new test_mul_mat_id(t, GGML_TYPE_F32, 256, 8, false, 2048, n, 512));
        }
    }

    // LoRA at prefill: B is [rank, n_out], so K = rank
    for (int64_t k : {16, 32, 48, 64}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 2048, 512, k, {1, 1}, {1, 1}));
    }

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 16416, 1, 128, {8,  1}, {4, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 128, 1, 16416, {8,  1}, {4, 1}, {0, 1, 2, 3}, 2*16416));

    // FWHT tests
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 1, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 64, 1, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 256, 1, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 32, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 64, 2048, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 2048, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 256, 2048, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 512, 2048, 512));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 1, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 64, 1, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 256, 1, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 32, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 64, 2048, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 2048, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 256, 2048, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 512, 2048, 512));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 1024, 2048, 1024));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 4096, 2048, 4096));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 8192, 2048, 8192));

    for (int bs : {1, 2, 3, 4, 5, 8, 512}) {
        for (ggml_type type_a : all_types) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 4096, bs, 14336, {1,  1}, {1, 1}));
            }
        }
    }

    for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 24, 25, 32, 33}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 4096, n, 14336, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 14336, n, 4096, {1, 1}, {1, 1}));
    }

    // The same product on a weight an earlier mat-vec used: a backend that reorders weights on their first mat-vec
    // (as in real inference, after the first decode) computes these from the reordered layout. Only the last node
    // is repeated; the mat-vec and add before it run once per graph and add a small share to the time.
    // Square sizes from 4M to 67M weights, also as a plain product (canonical layout), to place the dense ESIMD
    // GEMM's size threshold (GGML_SYCL_DENSE_ESIMD_MIN_WEIGHTS).
    for (ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_IQ3_S}) {
        for (int64_t k : {2048, 4096, 8192}) {
            for (int n : {32, 64, 128, 256, 512}) {
                test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, k, n, k, {1, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat_reused_weight(type, k, n));
            }
        }
    }

    // Dense FFN gate/up and down shapes of a 27B model (17408 x 5120).
    for (ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_IQ4_XS}) {
        for (auto mk : std::vector<std::array<int64_t, 2>>{ { 17408, 5120 }, { 5120, 17408 } }) {
            for (int n : {16, 32, 64, 128, 256, 512, 1024}) {
                test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, mk[0], n, mk[1], {1, 1}, {1, 1}));
            }
        }
    }

    // Q4_K multi-column mat-vec
    for (int64_t m : {4096, 6144, 6272, 14336}) {
        for (int bs : {1, 2, 3, 4, 8}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, m, bs, 4096, {1, 1}, {1, 1}));
        }
    }

    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 128, 8, false, 768, 64, 2048));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 128, 8, false, 768, 64, 2048));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 128, 8, false, 768, 512, 2048));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 768, 64, 2048, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 768, 512, 2048, {1, 1}, {1, 1}));

    // qwen3-30b-a3b
    for (int bs : {1, 4, 8, 32, 64, 128, 256, 512}) {
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ4_XS, GGML_TYPE_NVFP4}) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, 128, 8, false, 768, bs, 2048));
            }
        }
    }

    for (int bs : {1, 4, 8, 32, 64, 128, 256, 512}) {
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ4_XS}) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, 32, 4, false, 1792, bs, 2048));
            }
        }
    }

    // gpt-oss-20b
    for (int bs : {1, 4, 8, 512}) {
        for (ggml_type type_a : {GGML_TYPE_MXFP4}) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, 32, 4, false, 2880, bs, 2880));
            }
        }
    }

    // T3_2 experts across MMVQ's batch limit: 896 stacks, top-16 (gate / up 3072 x 3584, down 3584 x 3072), 384 stacks,
    // top-6 (2304 x 5120), 256 stacks, top-8 (2048 x 6144, 6144 x 2048), a scale per row and expert
    for (auto [mats, used, m, k] : std::vector<std::tuple<int, int, int64_t, int64_t>>{
            {896, 16, 3072, 3584}, {896, 16, 3584, 3072}, {384, 6, 2304, 5120}, {256, 8, 2048, 6144}, {256, 8, 6144, 2048}}) {
        for (int64_t n : {1, 4, 8, 9, 16, 24, 32, 64, 128}) {
            test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_T3_2, GGML_TYPE_F32, mats, used, false, m, n, k, 0, false, false, 2));
        }
    }
}
