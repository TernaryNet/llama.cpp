// test-inkling-fuse [-b BACKEND] [-o OP] [-v]: Inkling's fused ops against the node chains they replace, on one
// backend, bit for bit. For every case the old chain (built exactly as src/models/inkling2.cpp builds it) and the
// fused op run on the same inputs; the results must be equal in every bit (or, for ops that are not exact by design,
// within the stated tolerance). Run it on CPU (the reference forwards) and on
// every backend that implements the ops (e.g. -b CUDA0, which has some of them), at T = 1 and T = 512.
//
// DEPTH_MIX is gated on a float64 reference instead: a case passes when the op is within
// 2e-6 of max(1, max |ref|) of a float64 mix computed on the host from the same inputs, by the op's formula. The
// op-vs-chain difference is printed as information, with the chain's own error against float64 next to it; it never
// fails a case (with the op within its budget, a larger difference is the chain's error: |op - chain| <= |op - ref| +
// |chain - ref|). On the CPU a token's mix also has the same bits alone and in a batch (the depth_mix cases by token).
//
// SITU and GATED_UPDATE use vector forms of tanh and the sigmoid on the CPU, the chain's unary ops libm: there the op is
// within 1e-6 of max(1, max |ref|) of the chain (test-inkling-cpu-ops checks its bits). On the other backends both sides
// run the same functions, bit for bit.
//
// On the CPU every op also gives the same bits at 1, 3 and 4 threads.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

struct inputs_t {
    std::vector<std::pair<ggml_tensor *, std::vector<uint8_t>>> data;
};

// a case: build(ctx, fused, in) returns the output; the inputs are created on the first call (fused == false) and
// reused on the second, so both graphs read the same tensors
struct fuse_case {
    std::string name;
    std::string op;
    double      tol;              // 0: bit for bit, else max |diff| <= tol*max(1, max |ref|)
    double      tol_other = -1.0; // on a backend other than the CPU, if >= 0 (ops that are exact on the CPU only)
    // >= 0: the gate is the op against ref(), max |op - ref| <= ref_tol*max(1, max |ref|), on every backend; the chain
    // comparison is information then
    double      ref_tol = -1.0;
    std::function<ggml_tensor *(ggml_context *, bool)> build;
    std::function<void(ggml_tensor *, std::mt19937 &)> init; // fills one input tensor
    std::function<std::vector<double>()> ref;                // a float64 result: the gate with ref_tol, else -v only
};

// the number of set bits, portable: the GCC and Clang popcount builtin is not in MSVC, and std::popcount is C++20
static int popcount64(uint64_t x) {
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return (int) ((x * 0x0101010101010101ULL) >> 56);
}

static std::vector<float> to_f32(ggml_tensor * t) {
    std::vector<float> out(ggml_nelements(t));
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    GGML_ASSERT(ggml_is_contiguous(t));
    if (t->type == GGML_TYPE_F32) {
        memcpy(out.data(), raw.data(), raw.size());
    } else if (t->type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) raw.data(), out.data(), out.size());
    } else {
        GGML_ABORT("unsupported output type");
    }
    return out;
}

static bool run_case(ggml_backend_t backend, const fuse_case & c, bool verbose, int & n_skipped) {
    const bool   is_cpu = ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_CPU;
    const double tol    = !is_cpu && c.tol_other >= 0.0 ? c.tol_other : c.tol;

    // one context for both graphs: the inputs are shared, the outputs differ
    ggml_init_params ip = { /*.mem_size =*/ 64*1024*1024, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * out_old = c.build(ctx, false);
    ggml_tensor * out_new = c.build(ctx, true);
    ggml_set_output(out_old);
    ggml_set_output(out_new);

    // a device without the op runs the chain in a model. The CPU has them all
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t && !is_cpu; t = ggml_get_next_tensor(ctx, t)) {
        if (t->op != GGML_OP_NONE && !ggml_backend_supports_op(backend, t)) {
            printf("  %-60s skipped, no %s on this device\n", c.name.c_str(), ggml_op_name(t->op));
            ggml_free(ctx);
            ++n_skipped;
            return true;
        }
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    std::mt19937 gen(0x1F05E);
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        if (t->op == GGML_OP_NONE && t->view_src == nullptr && (t->flags & GGML_TENSOR_FLAG_INPUT)) {
            c.init(t, gen);
        }
    }

    // every tensor of both graphs has its own memory (ggml_backend_alloc_ctx_tensors): nothing is shared or reused
    auto run = [&](ggml_tensor * out) {
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 16384, false);
        ggml_build_forward_expand(gf, out);
        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        return to_f32(out);
    };
    std::vector<float> a = run(out_old);
    std::vector<float> b = run(out_new);

    bool ok_threads = true;
    if (is_cpu) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        auto set_n_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
        for (int n_threads : {1, 3}) {
            set_n_threads(backend, n_threads);
            const std::vector<float> x = run(out_new);
            if (memcmp(x.data(), b.data(), b.size()*sizeof(float)) != 0) {
                printf("  %-60s FAIL  other bits with %d threads than with %d\n", c.name.c_str(), n_threads, GGML_DEFAULT_N_THREADS);
                ok_threads = false;
            }
        }
        set_n_threads(backend, GGML_DEFAULT_N_THREADS);
    }

    size_t n_diff = 0, n_nan = 0;
    double max_abs = 0.0, max_ref = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua, ub;
        memcpy(&ua, &a[i], 4);
        memcpy(&ub, &b[i], 4);
        if (std::isnan(a[i]) || std::isnan(b[i])) {
            n_nan += !(std::isnan(a[i]) && std::isnan(b[i]));
            continue;
        }
        if (ua != ub) {
            ++n_diff;
            if (std::isfinite(a[i]) && std::isfinite(b[i])) {
                max_abs = std::max(max_abs, (double) fabsf(a[i] - b[i]));
            } else {
                max_abs = INFINITY;
            }
        }
        if (std::isfinite(a[i])) {
            max_ref = std::max(max_ref, (double) fabsf(a[i]));
        }
    }
    const bool ok_chain = n_nan == 0 && (tol == 0.0 ? n_diff == 0 : max_abs <= tol*std::max(1.0, max_ref));

    // the float64 gate: the op against the reference, the chain's own error next to it
    if (c.ref_tol >= 0.0) {
        GGML_ASSERT(c.ref);
        const std::vector<double> r = c.ref();
        GGML_ASSERT(r.size() == a.size());
        double e_op = 0.0, e_chain = 0.0, r_max = 0.0;
        for (size_t i = 0; i < r.size(); ++i) {
            const double eo = std::isfinite(b[i]) ? fabs(b[i] - r[i]) : INFINITY;
            const double ec = std::isfinite(a[i]) ? fabs(a[i] - r[i]) : INFINITY;
            e_op    = std::max(e_op, eo);
            e_chain = std::max(e_chain, ec);
            r_max   = std::max(r_max, fabs(r[i]));
        }
        const double budget = c.ref_tol*std::max(1.0, r_max);
        const bool   ok     = e_op <= budget && ok_threads;
        const char * side   = n_diff == 0 ? "bit for bit" :
                              e_chain > e_op ? "the chain is the less accurate side" : "the op is the less accurate side";
        printf("  %-60s %s  %zu values: op vs float64 max |err| %.3g (gate %.3g = %.0e of max(1, max |ref| %.3g)); "
               "chain vs float64 %.3g; op vs chain %zu differ, max |diff| %.3g: %s (information)\n",
                c.name.c_str(), ok ? "OK  " : "FAIL", a.size(), e_op, budget, c.ref_tol, r_max, e_chain, n_diff, max_abs, side);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return ok;
    }

    const bool ok = ok_chain && ok_threads;
    printf("  %-60s %s  %zu values, %zu differ (max |diff| %.3g, max |ref| %.3g)%s\n", c.name.c_str(), ok ? "OK  " : "FAIL",
            a.size(), n_diff, max_abs, max_ref, tol == 0.0 ? ", bit for bit" : "");

    // -v: the float error of both results against a double-precision computation, what a tolerance must cover
    if (verbose && c.ref) {
        const std::vector<double> r = c.ref();
        GGML_ASSERT(r.size() == a.size());
        double e_old = 0.0, e_new = 0.0, r_max = 0.0;
        for (size_t i = 0; i < r.size(); ++i) {
            e_old = std::max(e_old, fabs(a[i] - r[i]));
            e_new = std::max(e_new, fabs(b[i] - r[i]));
            r_max = std::max(r_max, fabs(r[i]));
        }
        printf("  %-60s       vs double: chain max |err| %.3g, op max |err| %.3g, max |ref| %.3g\n", "", e_old, e_new, r_max);
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

// helpers to make inputs
static ggml_tensor * input(ggml_context * ctx, ggml_type type, std::vector<int64_t> ne, const char * name) {
    ggml_tensor * t = ggml_new_tensor(ctx, type, (int) ne.size(), ne.data());
    ggml_set_name(t, name);
    ggml_set_input(t);
    return t;
}

static void fill_uniform(ggml_tensor * t, std::mt19937 & gen, float lo, float hi) {
    std::uniform_real_distribution<float> dis(lo, hi);
    std::vector<float> v(ggml_nelements(t));
    for (auto & x : v) {
        x = dis(gen);
    }
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> h(v.size());
        ggml_fp32_to_fp16_row(v.data(), h.data(), v.size());
        ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t));
    } else if (t->type == GGML_TYPE_BF16) {
        std::vector<ggml_bf16_t> h(v.size());
        ggml_fp32_to_bf16_row(v.data(), h.data(), v.size());
        ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t));
    } else if (ggml_is_quantized(t->type)) {
        std::vector<uint8_t> q(ggml_nbytes(t));
        ggml_quantize_chunk(t->type, v.data(), q.data(), 0, ggml_nrows(t), t->ne[0], nullptr);
        ggml_backend_tensor_set(t, q.data(), 0, ggml_nbytes(t));
    } else {
        GGML_ABORT("type");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// REL_BIAS_MASK with the sinks input and the implicit zero bin
//   old: table = mul_mat(pad(W, 0, 1), R) - reshape(sinks, 1, H, T); rel_bias_mask(table, idx, mask)
//   new: table = mul_mat(W, R) (or the padded one); rel_bias_mask_ext(table, idx, mask, sinks)
static void add_rel_bias_cases(std::vector<fuse_case> & cases) {
    for (int64_t T : {1, 7, 512}) {
        for (bool unpadded : {false, true}) {
            const int64_t n_rel = 16, H = 24, ext = 1024, n_kv = T == 512 ? 1543 : 1031;
            fuse_case c;
            c.name = "rel_bias_mask sinks, T=" + std::to_string(T) + (unpadded ? ", unpadded table" : ", padded table");
            c.op = "REL_BIAS_MASK";
            // the unpadded table is not bit for bit by design: the table matmul has 1024 rows instead of 1025 and the
            // CPU takes another kernel for it (tinyBLAS vs ggml's dot product): an f16 rounding step at most
            c.tol = unpadded ? 1e-3 : 0.0;
            auto st = std::make_shared<std::vector<ggml_tensor *>>();
            c.build = [=](ggml_context * ctx, bool fused) -> ggml_tensor * {
                if (!fused) {
                    st->clear();
                    st->push_back(input(ctx, GGML_TYPE_F32, {n_rel, ext}, "W"));
                    st->push_back(input(ctx, GGML_TYPE_F32, {n_rel, H, T}, "R"));
                    st->push_back(input(ctx, GGML_TYPE_F32, {H, T}, "sinks"));
                    st->push_back(input(ctx, GGML_TYPE_I32, {n_kv, T}, "idx"));
                    st->push_back(input(ctx, GGML_TYPE_F16, {n_kv, T, 1, 1}, "mask"));
                }
                ggml_tensor * W = (*st)[0], * R = (*st)[1], * S = (*st)[2], * idx = (*st)[3], * mask = (*st)[4];
                if (!fused) {
                    ggml_tensor * table = ggml_mul_mat(ctx, ggml_pad(ctx, W, 0, 1, 0, 0), R);
                    table = ggml_sub(ctx, table, ggml_reshape_3d(ctx, S, 1, H, T));
                    return ggml_rel_bias_mask(ctx, table, idx, mask, GGML_TYPE_F16);
                }
                ggml_tensor * table = ggml_mul_mat(ctx, unpadded ? W : ggml_pad(ctx, W, 0, 1, 0, 0), R);
                return ggml_rel_bias_mask_ext(ctx, table, idx, mask, S, GGML_TYPE_F16);
            };
            c.init = [=](ggml_tensor * t, std::mt19937 & gen) {
                if (strcmp(t->name, "idx") == 0) {
                    // distance bins of a causal cache: the cells past the token and the far ones take the last bin (ext)
                    std::vector<int32_t> v(ggml_nelements(t));
                    for (int64_t r = 0; r < T; ++r) {
                        const int64_t pos = n_kv - T + r;
                        for (int64_t k = 0; k < n_kv; ++k) {
                            const int64_t d = pos - k;
                            v[r*n_kv + k] = (int32_t) (d >= 0 && d < ext ? d : ext);
                        }
                    }
                    ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
                } else if (strcmp(t->name, "mask") == 0) {
                    std::vector<ggml_fp16_t> v(ggml_nelements(t));
                    for (int64_t r = 0; r < T; ++r) {
                        const int64_t pos = n_kv - T + r;
                        for (int64_t k = 0; k < n_kv; ++k) {
                            v[r*n_kv + k] = ggml_fp32_to_fp16(k > pos || gen() % 16 == 0 ? -INFINITY : 0.0f);
                        }
                    }
                    ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
                } else if (strcmp(t->name, "sinks") == 0) {
                    fill_uniform(t, gen, -6.0f, 6.0f);
                } else {
                    fill_uniform(t, gen, -2.0f, 2.0f);
                }
            };
            cases.push_back(c);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// CLIP_ROWS: clip() of src/models/inkling2.cpp (and the tau multiply of the full-attention layers)
static ggml_tensor * clip_chain(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * scale, float threshold, ggml_tensor * post) {
    if (scale) {
        cur = ggml_mul(ctx, cur, scale);
    }
    ggml_tensor * norm = ggml_sqrt(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, cur)));
    norm = ggml_scale_bias(ctx, norm, 1.0f, 1e-6f);
    ggml_tensor * factor = ggml_div(ctx, ggml_fill(ctx, norm, threshold), norm);
    cur = ggml_mul(ctx, cur, ggml_clamp(ctx, factor, 0.0f, 1.0f));
    if (post) {
        cur = ggml_mul(ctx, cur, post);
    }
    return cur;
}

// whether the CPU backend was built with this feature. Asked this way, since the backend can be a library that is loaded at the start
static bool cpu_has(const char * name) {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    auto * features = reg ? (ggml_backend_get_features_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_features") : nullptr;
    for (ggml_backend_feature * f = features ? features(reg) : nullptr; f && f->name; f++) {
        if (strcmp(f->name, name) == 0) {
            return true;
        }
    }
    return false;
}

// the tolerance of these cases on the CPU. The op adds a row's squares up in order, in double. The chain does as well, except in a
// build with Apple's Accelerate library: there SUM_ROWS is vDSP_sve, which adds floats in an order of its own. The op is then
// some units in the last place from the chain
static double clip_tol() {
    return cpu_has("ACCELERATE") ? 4*FLT_EPSILON : 0.0;
}

static void add_clip_cases(std::vector<fuse_case> & cases) {
    struct shape { const char * what; int64_t m, rows; bool scale; float thr; };
    for (int64_t T : {1, 512}) {
        for (const shape & sh : {shape{"Q", 128, 24, true, 6.5f}, shape{"K", 128, 8, false, 6.5f}, shape{"R", 16, 24, true, 2.3f}}) {
            for (bool post : {false, true}) {
                if (post && !sh.scale) {
                    continue; // K has no tau
                }
                fuse_case c;
                c.name = std::string("clip_rows ") + sh.what + ", T=" + std::to_string(T) + (post ? ", x tau" : "");
                c.op = "CLIP_ROWS";
                c.tol = clip_tol();
                c.tol_other = 0.0;
                auto st = std::make_shared<std::vector<ggml_tensor *>>();
                c.build = [=](ggml_context * ctx, bool fused) -> ggml_tensor * {
                    if (!fused) {
                        st->clear();
                        // the clip input is a reshape of a matmul output in the model: a contiguous [m, rows, T]
                        st->push_back(input(ctx, GGML_TYPE_F32, {sh.m, sh.rows, T}, "x"));
                        st->push_back(sh.scale ? input(ctx, GGML_TYPE_F32, {sh.m, sh.rows}, "scale") : nullptr);
                        st->push_back(post ? input(ctx, GGML_TYPE_F32, {1, 1, T}, "tau") : nullptr);
                    }
                    ggml_tensor * x = (*st)[0], * s = (*st)[1], * p = (*st)[2];
                    return fused ? ggml_clip_rows(ctx, x, s, p, sh.thr, 1e-6f) : clip_chain(ctx, x, s, sh.thr, p);
                };
                c.init = [=](ggml_tensor * t, std::mt19937 & gen) {
                    if (strcmp(t->name, "scale") == 0) {
                        fill_uniform(t, gen, 0.5f, 1.5f);
                    } else if (strcmp(t->name, "tau") == 0) {
                        fill_uniform(t, gen, 1.0f, 2.0f);
                    } else {
                        fill_uniform(t, gen, -1.0f, 1.0f);
                    }
                };
                cases.push_back(c);
            }
        }
    }

    // the chain adds the squares up in order: the first two end halfway between two floats, and each of the others is lost
    // then. In another order these add up, and the sum rounds to the other float
    fuse_case c;
    c.name = "clip_rows a sum halfway between two floats";
    c.op = "CLIP_ROWS";
    c.tol = clip_tol();
    c.tol_other = 1e-6;
    auto x = std::make_shared<ggml_tensor *>();
    c.build = [=](ggml_context * ctx, bool fused) -> ggml_tensor * {
        if (!fused) {
            *x = input(ctx, GGML_TYPE_F32, {4096, 1, 1}, "x");
        }
        return fused ? ggml_clip_rows(ctx, *x, nullptr, nullptr, 6.5f, 1e-6f) : clip_chain(ctx, *x, nullptr, 6.5f, nullptr);
    };
    c.init = [=](ggml_tensor * t, std::mt19937 &) {
        std::vector<float> v(ggml_nelements(t), 0x1p-21f);
        v[0] = 64.02734375f;
        v[1] = 0x1p-6f;
        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
    };
    cases.push_back(c);
}

// ---------------------------------------------------------------------------------------------------------------------
// SHORT_CONV: convolve() of src/models/inkling2.cpp, the residual add that follows it at the attention-out and FFN-out
// convs, and the source of the conv state store (the last n_conv - 1 columns of the concat)
static ggml_tensor * short_conv_chain(ggml_context * ctx, ggml_tensor * past, ggml_tensor * cur, ggml_tensor * w,
        ggml_tensor * dynamic, ggml_tensor * residual, int64_t n_seqs) {
    const int64_t n_conv   = w->ne[0];
    const int64_t C        = cur->ne[0];
    const int64_t n_tokens = cur->ne[1];
    const int64_t n_t      = n_tokens/n_seqs;

    ggml_tensor * x = ggml_transpose(ctx, ggml_reshape_3d(ctx, cur, C, n_t, n_seqs));
    x = ggml_concat(ctx, past, x, 0);

    ggml_tensor * out = ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, x, w), C, n_tokens);

    if (dynamic) {
        const int64_t n_heads = dynamic->ne[0]/n_conv;
        dynamic = ggml_reshape_3d(ctx, dynamic, n_conv, n_heads, n_tokens);
        for (int64_t lag = 0; lag < n_conv; ++lag) {
            ggml_tensor * tap    = ggml_view_3d(ctx, dynamic, 1, n_heads, n_tokens, dynamic->nb[1], dynamic->nb[2], lag*dynamic->nb[0]);
            ggml_tensor * window = ggml_view_3d(ctx, x, n_t, C, n_seqs, x->nb[1], x->nb[2], (n_conv - 1 - lag)*x->nb[0]);
            window = ggml_cont(ctx, ggml_transpose(ctx, window));
            window = ggml_reshape_3d(ctx, window, C/n_heads, n_heads, n_tokens);
            out = ggml_add(ctx, out, ggml_reshape_2d(ctx, ggml_mul(ctx, window, tap), C, n_tokens));
        }
    }

    out = ggml_scale(ctx, ggml_add(ctx, cur, out), 1.0f/sqrtf((dynamic ? 2 : 1)*n_conv + 1));
    if (residual) {
        out = ggml_add(ctx, residual, out);
    }

    ggml_tensor * last = ggml_cont(ctx, ggml_view_3d(ctx, x, n_conv - 1, C, n_seqs, x->nb[1], x->nb[2], n_t*x->nb[0]));

    return ggml_concat(ctx, ggml_reshape_1d(ctx, out, C*n_tokens), ggml_reshape_1d(ctx, last, ggml_nelements(last)), 0);
}

static void add_short_conv_cases(std::vector<fuse_case> & cases) {
    struct shape { const char * what; int64_t C, H; bool residual; };
    const int64_t n_conv = 4;
    for (int64_t n_t : {1, 2, 5, 512}) {
        for (int64_t n_seqs : {1, 2}) {
            for (const shape & sh : {shape{"K/V, sliding", 1024, 0, false}, shape{"K/V, full (taps)", 1024, 8, false},
                                     shape{"out, block start", 2304, 0, false}, shape{"out + residual", 2304, 0, true}}) {
                fuse_case c;
                c.name = std::string("short_conv ") + sh.what + ", n_t=" + std::to_string(n_t) + ", n_seqs=" + std::to_string(n_seqs);
                c.op = "SHORT_CONV";
                c.tol = 0.0;
                auto st = std::make_shared<std::vector<ggml_tensor *>>();
                c.build = [=](ggml_context * ctx, bool fused) -> ggml_tensor * {
                    const int64_t n_tokens = n_t*n_seqs;
                    if (!fused) {
                        st->clear();
                        // the conv state of all four convs of a layer, [n_conv - 1, channels, n_seqs], as build_rs gives it
                        st->push_back(input(ctx, GGML_TYPE_F32, {n_conv - 1, sh.C + 1024, n_seqs}, "history"));
                        st->push_back(input(ctx, GGML_TYPE_F32, {sh.C, n_tokens}, "x"));
                        st->push_back(input(ctx, GGML_TYPE_F32, {n_conv, sh.C}, "w"));
                        st->push_back(sh.H ? input(ctx, GGML_TYPE_F32, {n_conv*sh.H, n_tokens}, "taps") : nullptr);
                        st->push_back(sh.residual ? input(ctx, GGML_TYPE_F32, {sh.C, n_tokens}, "residual") : nullptr);
                    }
                    ggml_tensor * hist = (*st)[0], * x = (*st)[1], * w = (*st)[2], * taps = (*st)[3], * res = (*st)[4];
                    // this conv's channels start at an offset in the state, as the V, out and FFN convs do
                    ggml_tensor * past = ggml_view_3d(ctx, hist, n_conv - 1, sh.C, n_seqs, hist->nb[1], hist->nb[2], 1024*hist->nb[1]);
                    if (!fused) {
                        return short_conv_chain(ctx, past, x, w, taps, res, n_seqs);
                    }
                    ggml_tensor * out = ggml_short_conv(ctx, past, x, w, taps, res, 1.0f/sqrtf((taps ? 2 : 1)*n_conv + 1));
                    return ggml_reshape_1d(ctx, out, ggml_nelements(out));
                };
                c.init = [=](ggml_tensor * t, std::mt19937 & gen) {
                    if (strcmp(t->name, "w") == 0) {
                        fill_uniform(t, gen, -0.5f, 0.5f);
                    } else {
                        fill_uniform(t, gen, -1.0f, 1.0f);
                    }
                };
                cases.push_back(c);
            }
        }
    }
}

// The op with the store of its new state into the cache, as build_conv_state_store makes it: the CPY of the state part of the
// result into the cells, which a back end may let the op write itself. The reference reads the state part of the result. With
// own_cell the op reads its past from the cell that the store writes, as a graph without rollback snapshots does
static void add_short_conv_state_cases(std::vector<fuse_case> & cases) {
    const int64_t n_conv = 4, C = 1024, n_cells = 4, row = (n_conv - 1)*(C + 1024);
    for (bool own_cell : {false, true}) {
        for (int64_t n_t : {1, 2, 7}) {
            for (int64_t n_seqs : {1, 2}) {
                fuse_case c;
                c.name = std::string("short_conv + state store") + (own_cell ? " over its own past" : "") + ", n_t=" +
                    std::to_string(n_t) + ", n_seqs=" + std::to_string(n_seqs);
                c.op = "SHORT_CONV_STATE";
                c.tol = 0.0;
                auto st = std::make_shared<std::vector<ggml_tensor *>>();
                c.build = [=](ggml_context * ctx, bool fused) -> ggml_tensor * {
                    const int64_t n_tokens = n_t*n_seqs;
                    if (!fused) {
                        st->clear();
                        st->push_back(input(ctx, GGML_TYPE_F32, {n_conv - 1, C + 1024, n_seqs}, "history"));
                        st->push_back(input(ctx, GGML_TYPE_F32, {C, n_tokens}, "x"));
                        st->push_back(input(ctx, GGML_TYPE_F32, {n_conv, C}, "w"));
                        st->push_back(input(ctx, GGML_TYPE_F32, {row, n_cells}, "cache"));
                    }
                    ggml_tensor * hist = (*st)[0], * x = (*st)[1], * w = (*st)[2], * cache = (*st)[3];
                    if (own_cell && fused) {
                        // the store writes on the past: a copy for each run
                        cache = ggml_cont(ctx, cache);
                    }
                    // cells 1.., this conv's channels at offset 1024
                    const size_t offs = cache->nb[1] + (n_conv - 1)*1024*sizeof(float);
                    ggml_tensor * past = own_cell ?
                        ggml_view_3d(ctx, cache, n_conv - 1, C, n_seqs, (n_conv - 1)*sizeof(float), cache->nb[1], offs) :
                        ggml_view_3d(ctx, hist,  n_conv - 1, C, n_seqs, hist->nb[1], hist->nb[2], 1024*hist->nb[1]);
                    ggml_tensor * out = ggml_short_conv(ctx, past, x, w, nullptr, nullptr, 1.0f/sqrtf(n_conv + 1));
                    ggml_tensor * state = ggml_view_3d(ctx, out, n_conv - 1, C, n_seqs, (n_conv - 1)*sizeof(float),
                            (n_conv - 1)*C*sizeof(float), n_tokens*out->nb[1]);
                    ggml_tensor * stored = fused ?
                        ggml_cpy(ctx, state, ggml_view_2d(ctx, cache, (n_conv - 1)*C, n_seqs, cache->nb[1], offs)) : state;
                    stored = ggml_cont(ctx, stored);
                    ggml_tensor * y = ggml_cont(ctx, ggml_view_2d(ctx, out, C, n_tokens, out->nb[1], 0));
                    // the stored rows first: the graph then runs the op, the CPY next (the model's order), then the rest
                    return ggml_concat(ctx, ggml_reshape_1d(ctx, stored, ggml_nelements(stored)), ggml_reshape_1d(ctx, y, ggml_nelements(y)), 0);
                };
                c.init = [=](ggml_tensor * t, std::mt19937 & gen) {
                    fill_uniform(t, gen, strcmp(t->name, "w") == 0 ? -0.5f : -1.0f, strcmp(t->name, "w") == 0 ? 0.5f : 1.0f);
                };
                cases.push_back(c);
            }
        }
    }
}

// The op with rollback snapshots of its state: the join of the past and the input, whose last windows go into the slots of the
// cells (slot k: the state k tokens ago). A back end may let the op write them itself. The reference joins copies, which no back
// end takes for the op's own past
static void add_short_conv_snapshot_cases(std::vector<fuse_case> & cases) {
    const int64_t n_conv = 4, n_cols = n_conv - 1, C = 1024, n_cells = 4, K = 5, row = n_cols*(C + 1024);
    for (int64_t n_t : {1, 3, 7}) {
        for (int64_t n_seqs : {1, 2}) {
            for (bool view : {false, true}) {
                fuse_case c;
                c.name = "short_conv + " + std::to_string(K) + " snapshots, n_t=" + std::to_string(n_t) + ", n_seqs=" +
                    std::to_string(n_seqs) + (view ? ", strided x" : "");
                c.op = "SHORT_CONV_SNAPSHOTS";
                c.tol = 0.0;
                auto st = std::make_shared<std::vector<ggml_tensor *>>();
                c.build = [=](ggml_context * ctx, bool fused) -> ggml_tensor * {
                    const int64_t n_tokens = n_t*n_seqs, Kw = std::min(n_t, K);
                    if (!fused) {
                        st->clear();
                        st->push_back(input(ctx, GGML_TYPE_F32, {n_cols, C + 1024, n_seqs}, "history"));
                        st->push_back(input(ctx, GGML_TYPE_F32, {C + (view ? 16 : 0), n_tokens}, "x"));
                        st->push_back(input(ctx, GGML_TYPE_F32, {n_conv, C}, "w"));
                        st->push_back(input(ctx, GGML_TYPE_F32, {row, n_cells*K}, "cache"));
                        st->push_back(input(ctx, GGML_TYPE_I32, {K}, "slot_rev"));
                    }
                    ggml_tensor * hist = (*st)[0], * x = (*st)[1], * w = (*st)[2], * cache = (*st)[3], * slot_rev = (*st)[4];
                    if (view) {
                        x = ggml_view_2d(ctx, x, C, n_tokens, x->nb[1], 8*sizeof(float));
                    }
                    ggml_tensor * past = ggml_view_3d(ctx, hist, n_cols, C, n_seqs, hist->nb[1], hist->nb[2], 1024*hist->nb[1]);
                    ggml_tensor * out  = ggml_short_conv(ctx, past, x, w, nullptr, nullptr, 1.0f/sqrtf(n_conv + 1));

                    // a copy of strided rows, as the model makes it: the one row of one token is taken as it is, whatever its stride
                    ggml_tensor * xc   = !fused || !ggml_is_contiguous(x) ? ggml_cont(ctx, x) : x;
                    ggml_tensor * join = ggml_concat(ctx, fused ? past : ggml_cont(ctx, past),
                            ggml_transpose(ctx, ggml_reshape_3d(ctx, xc, C, n_t, n_seqs)), 0);
                    ggml_tensor * windows = ggml_view_4d(ctx, join, n_cols, Kw, C, n_seqs, sizeof(float), join->nb[1], join->nb[2],
                            (n_t - (Kw - 1))*sizeof(float));
                    ggml_tensor * order = ggml_view_1d(ctx, slot_rev, Kw, (K - Kw)*sizeof(int32_t));
                    // the reference stores into a copy, so that a store that is left out shows
                    cache = fused ? cache : ggml_cont(ctx, cache);
                    ggml_tensor * slots = ggml_view_4d(ctx, cache, n_cols, K, C, n_seqs, n_cells*cache->nb[1], n_cols*sizeof(float),
                            cache->nb[1], cache->nb[1] + n_cols*1024*sizeof(float));
                    ggml_tensor * stored = ggml_cont(ctx, ggml_set_rows(ctx, slots, windows, order));
                    // the op first and the join next, the model's order
                    return ggml_concat(ctx, ggml_reshape_1d(ctx, out, ggml_nelements(out)), ggml_reshape_1d(ctx, stored, ggml_nelements(stored)), 0);
                };
                c.init = [=](ggml_tensor * t, std::mt19937 & gen) {
                    if (strcmp(t->name, "slot_rev") == 0) {
                        std::vector<int32_t> v(K);
                        for (int64_t i = 0; i < K; ++i) {
                            v[i] = (int32_t) (K - 1 - i);
                        }
                        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
                        return;
                    }
                    fill_uniform(t, gen, strcmp(t->name, "w") == 0 ? -0.5f : -1.0f, strcmp(t->name, "w") == 0 ? 0.5f : 1.0f);
                };
                cases.push_back(c);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// DEPTH_MIX: mix() of src/models/inkling2.cpp, gated on a float64 mix (the rule at the top of this file): the op within
// 2e-6 of max(1, max |ref|). The chain is information: on CUDA its cuBLAS handles run in TF32 tensor-core math
// (common.cuh), and the Q = 4 scores matmul at T = 1 takes a TF32 kernel, about 1e-3 relative; the op is fp32
// throughout. On the CPU the chain's matmuls sum in the order of the kernel that fits their shape, the op in one order.
// Calibration on the CPU: the f32 op and chain err by at most 1.4e-6 at max |ref| 1.8 over these cases
static ggml_tensor * mix_chain(ggml_context * ctx, const std::vector<ggml_tensor *> & blocks, ggml_tensor * cur, ggml_tensor * query) {
    const int64_t n_embd = cur->ne[0], n_tokens = cur->ne[1];
    ggml_tensor * states = ggml_reshape_3d(ctx, cur, n_embd, 1, n_tokens);
    for (ggml_tensor * block : blocks) {
        states = ggml_concat(ctx, ggml_reshape_3d(ctx, block, n_embd, 1, n_tokens), states, 1);
    }
    states = ggml_rms_norm(ctx, states, 1e-6f);

    ggml_tensor * queries = ggml_repeat(ctx, query, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, query->ne[1], n_tokens));

    ggml_tensor * scores = ggml_mul_mat(ctx, states, queries);
    scores = ggml_soft_max_ext(ctx, scores, nullptr, 1.0f/sqrtf(n_embd), 0.0f);

    return ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, states)), scores);
}

static std::vector<float> get_f32(ggml_tensor * t) {
    GGML_ASSERT(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t));
    std::vector<float> v(ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
    return v;
}

static void add_depth_mix_cases(std::vector<fuse_case> & cases) {
    const int64_t d = 2304;
    // (T = 7 also with scores of hundreds, whose exponentials are finite only relative to the largest one)
    for (int64_t T_case : {1, 7, -7, 512}) {
        for (int64_t k : {1, 2, 3, 5}) {
            for (int64_t Q : {1, 3, 4}) {
                const int64_t T     = std::abs(T_case);
                const float   q_max = T_case < 0 ? 800.0f : 4.0f;
                fuse_case c;
                c.name = "depth_mix k=" + std::to_string(k) + ", Q=" + std::to_string(Q) + ", T=" + std::to_string(T) + (T_case < 0 ? ", large scores" : "");
                c.op = "DEPTH_MIX";
                c.tol = 0.0;
                c.ref_tol = 2e-6;
                auto st = std::make_shared<std::vector<ggml_tensor *>>();
                c.build = [=](ggml_context * ctx, bool fused) -> ggml_tensor * {
                    if (!fused) {
                        st->clear();
                        // the earlier block outputs b_first .. b_last, then cur, then the query
                        for (int64_t j = 0; j < k; ++j) {
                            st->push_back(input(ctx, GGML_TYPE_F32, {d, T}, ("state" + std::to_string(j)).c_str()));
                        }
                        st->push_back(input(ctx, GGML_TYPE_F32, {d, Q}, "query"));
                    }
                    std::vector<ggml_tensor *> blocks(st->begin(), st->begin() + (k - 1));
                    ggml_tensor * cur = (*st)[k - 1], * query = (*st)[k];
                    if (!fused) {
                        return mix_chain(ctx, blocks, cur, query);
                    }
                    std::vector<ggml_tensor *> states(blocks.rbegin(), blocks.rend());
                    states.push_back(cur);
                    return ggml_depth_mix(ctx, states.data(), (int) states.size(), query, 1e-6f, 1.0f/sqrtf(d));
                };
                c.init = [=](ggml_tensor * t, std::mt19937 & gen) {
                    if (strcmp(t->name, "query") == 0) {
                        // scores of a few units (or hundreds): a softmax that is far from flat
                        fill_uniform(t, gen, -q_max, q_max);
                    } else {
                        // states of different sizes (the rms norm takes it out)
                        const float s = 0.5f + (float) (t->name[5] - '0');
                        fill_uniform(t, gen, -s, s);
                    }
                };
                // the op's formula in float64 from the inputs as they are in the backend, independent of every forward:
                // per token, s_j = x_j/sqrt(mean(x_j^2) + eps), z = s_j . w_q, p = softmax_j(z*scale), out = sum_j s_j p_j,
                // with the op's own eps and scale (the f32 values it is given)
                c.ref = [=]() {
                    const double eps   = (double) 1e-6f;
                    const double scale = (double) (1.0f/sqrtf(d));
                    std::vector<std::vector<float>> x(k);
                    for (int64_t j = 0; j < k; ++j) {
                        x[j] = get_f32((*st)[j]);
                    }
                    const std::vector<float> w = get_f32((*st)[k]);
                    // the concat order: [b_last, ..., b_first, cur] = inputs k-2 .. 0, then k-1
                    std::vector<int64_t> order;
                    for (int64_t j = k - 2; j >= 0; --j) {
                        order.push_back(j);
                    }
                    order.push_back(k - 1);
                    std::vector<double> out(d*Q*T);
                    std::vector<double> s(k*d), z(k);
                    for (int64_t t = 0; t < T; ++t) {
                        for (int64_t j = 0; j < k; ++j) {
                            const float * xr = x[order[j]].data() + t*d;
                            double ss = 0.0;
                            for (int64_t i = 0; i < d; ++i) {
                                ss += (double) xr[i]*xr[i];
                            }
                            const double r = 1.0/sqrt(ss/d + eps);
                            for (int64_t i = 0; i < d; ++i) {
                                s[j*d + i] = xr[i]*r;
                            }
                        }
                        for (int64_t q = 0; q < Q; ++q) {
                            double zmax = -INFINITY, zsum = 0.0;
                            for (int64_t j = 0; j < k; ++j) {
                                double acc = 0.0;
                                for (int64_t i = 0; i < d; ++i) {
                                    acc += s[j*d + i]*w[q*d + i];
                                }
                                z[j] = acc*scale;
                                zmax = std::max(zmax, z[j]);
                            }
                            for (int64_t j = 0; j < k; ++j) {
                                z[j] = exp(z[j] - zmax);
                                zsum += z[j];
                            }
                            for (int64_t i = 0; i < d; ++i) {
                                double acc = 0.0;
                                for (int64_t j = 0; j < k; ++j) {
                                    acc += s[j*d + i]*z[j]/zsum;
                                }
                                out[(t*Q + q)*d + i] = acc;
                            }
                        }
                    }
                    return out;
                };
                cases.push_back(c);
            }
        }
    }
}

// the op on T tokens against the op on each of them alone: bit for bit on the CPU
static void add_depth_mix_token_cases(std::vector<fuse_case> & cases) {
    const int64_t d = 2304;
    for (int64_t T : {2, 9, 33}) {
        for (int64_t k : {2, 5}) {
            for (int64_t Q : {1, 3, 4}) {
                fuse_case c;
                c.name = "depth_mix by token k=" + std::to_string(k) + ", Q=" + std::to_string(Q) + ", T=" + std::to_string(T);
                c.op = "DEPTH_MIX";
                c.tol = 0.0;
                c.tol_other = 4e-6;
                auto st = std::make_shared<std::vector<ggml_tensor *>>();
                c.build = [=](ggml_context * ctx, bool fused) -> ggml_tensor * {
                    if (!fused) {
                        st->clear();
                        for (int64_t j = 0; j < k; ++j) {
                            st->push_back(input(ctx, GGML_TYPE_F32, {d, T}, "state"));
                        }
                        st->push_back(input(ctx, GGML_TYPE_F32, {d, Q}, "query"));
                    }
                    ggml_tensor * query = (*st)[k];
                    if (fused) {
                        return ggml_depth_mix(ctx, st->data(), (int) k, query, 1e-6f, 1.0f/sqrtf(d));
                    }
                    ggml_tensor * res = nullptr;
                    for (int64_t t = 0; t < T; ++t) {
                        std::vector<ggml_tensor *> states;
                        for (int64_t j = 0; j < k; ++j) {
                            states.push_back(ggml_view_2d(ctx, (*st)[j], d, 1, (*st)[j]->nb[1], t*(*st)[j]->nb[1]));
                        }
                        ggml_tensor * y = ggml_depth_mix(ctx, states.data(), (int) k, query, 1e-6f, 1.0f/sqrtf(d));
                        res = res ? ggml_concat(ctx, res, y, 2) : y;
                    }
                    return res;
                };
                c.init = [=](ggml_tensor * t, std::mt19937 & gen) {
                    fill_uniform(t, gen, strcmp(t->name, "query") == 0 ? -4.0f : -1.0f, strcmp(t->name, "query") == 0 ? 4.0f : 1.0f);
                };
                cases.push_back(c);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// SITU: the LLM_FFN_SITU case of build_moe_ffn (src/llama-graph.cpp) on the merged gate_up output, then build_rot's
// sign flip (Inkling's down rotation)
static ggml_tensor * situ_chain(ggml_context * ctx, ggml_tensor * gate_up, float beta, float lb, ggml_tensor * signs) {
    const int64_t n_ff = gate_up->ne[0]/2;
    ggml_tensor * cur = ggml_view_3d(ctx, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2], gate_up->nb[1], gate_up->nb[2], 0);
    ggml_tensor * up  = ggml_view_3d(ctx, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2], gate_up->nb[1], gate_up->nb[2], n_ff*gate_up->nb[0]);

    ggml_tensor * act = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, cur, 1.0f/beta)), beta);
    act = ggml_mul(ctx, act, ggml_sigmoid(ctx, cur));
    if (lb > 0.0f) {
        up = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, up, 1.0f/lb)), lb);
    }
    cur = ggml_mul(ctx, act, up);
    if (signs) {
        cur = ggml_mul(ctx, cur, signs);
    }
    return cur;
}

static void add_situ_cases(std::vector<fuse_case> & cases) {
    const int64_t n_ff = 1152, n_used = 8;
    // (T = 7 also with a beta that is not a power of two: the order of the products shows in the last bits)
    for (int64_t T : {1, 7, -7, 512}) {
        for (float lb : {25.0f, 0.0f}) {
            for (bool with_signs : {true, false}) {
                const float   beta = T < 0 ? 3.0f : 4.0f;
                const int64_t n_t  = std::abs(T);
                fuse_case c;
                c.name = "situ T=" + std::to_string(n_t) + ", beta " + std::to_string((int) beta) + (lb > 0.0f ? ", lb 25" : ", lb 0 (up as is)") + (with_signs ? ", signs" : "");
                c.op = "SITU";
                c.tol = 1e-6;
                c.tol_other = 0.0;
                auto st = std::make_shared<std::vector<ggml_tensor *>>();
                c.build = [=](ggml_context * ctx, bool fused) -> ggml_tensor * {
                    if (!fused) {
                        st->clear();
                        st->push_back(input(ctx, GGML_TYPE_F32, {2*n_ff, n_used, n_t}, "gate_up"));
                        st->push_back(with_signs ? input(ctx, GGML_TYPE_F32, {n_ff}, "signs") : nullptr);
                    }
                    ggml_tensor * gu = (*st)[0], * signs = (*st)[1];
                    return fused ? ggml_situ(ctx, gu, beta, lb, signs) : situ_chain(ctx, gu, beta, lb, signs);
                };
                c.init = [=](ggml_tensor * t, std::mt19937 & gen) {
                    if (strcmp(t->name, "signs") == 0) {
                        std::vector<float> v(ggml_nelements(t));
                        for (auto & x : v) {
                            x = gen() % 2 ? 1.0f : -1.0f;
                        }
                        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
                    } else {
                        // past both tanh knees (4 and 25) and well inside them
                        fill_uniform(t, gen, -40.0f, 40.0f);
                    }
                };
                cases.push_back(c);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// RMS_NORM_CAT and GATED_UPDATE: control() of src/models/inkling2.cpp. The controlled input and the message are views
// (with the mix views on): the input a row of the [d, 3, T] attention mix, the message a row of the [d, 4, T] message
// mix; the logits are matmul outputs
static void add_control_cases(std::vector<fuse_case> & cases) {
    const int64_t d = 2304;
    for (int64_t T : {1, 7, 512}) {
        for (bool views : {true, false}) {
            for (int which = 0; which < 2; ++which) {
                fuse_case c;
                c.name = std::string(which ? "gated_update" : "rms_norm_cat") + " T=" + std::to_string(T) + (views ? ", strided views" : ", contiguous");
                c.op = which ? "GATED_UPDATE" : "RMS_NORM_CAT";
                c.tol = which ? 1e-6 : 0.0;
                c.tol_other = 0.0;
                auto st = std::make_shared<std::vector<ggml_tensor *>>();
                c.build = [=](ggml_context * ctx, bool fused) -> ggml_tensor * {
                    if (!fused) {
                        st->clear();
                        st->push_back(input(ctx, GGML_TYPE_F32, {d, views ? 3 : 1, T}, "mixed"));
                        st->push_back(input(ctx, GGML_TYPE_F32, {d, views ? 4 : 1, T}, "messages"));
                        st->push_back(input(ctx, GGML_TYPE_F32, {d, T}, "forget_logits"));
                        st->push_back(input(ctx, GGML_TYPE_F32, {d, T}, "gain_logits"));
                    }
                    ggml_tensor * mixed = (*st)[0], * msgs = (*st)[1], * f = (*st)[2], * g = (*st)[3];
                    // the K input (row 1 of the mix) and the K message (row 1 of the messages)
                    ggml_tensor * cur = ggml_view_2d(ctx, mixed, d, T, mixed->nb[2], (views ? 1 : 0)*mixed->nb[1]);
                    ggml_tensor * msg = ggml_view_2d(ctx, msgs,  d, T, msgs->nb[2],  (views ? 1 : 0)*msgs->nb[1]);
                    if (which == 0) {
                        return fused ? ggml_rms_norm_cat(ctx, cur, msg, 1e-6f)
                                     : ggml_concat(ctx, ggml_rms_norm(ctx, cur, 1e-6f), ggml_rms_norm(ctx, msg, 1e-6f), 0);
                    }
                    if (fused) {
                        return ggml_gated_update(ctx, cur, msg, f, g);
                    }
                    ggml_tensor * gain   = ggml_tanh(ctx, g);
                    ggml_tensor * forget = ggml_tanh(ctx, f);
                    return ggml_add(ctx, ggml_sub(ctx, cur, ggml_mul(ctx, forget, cur)), ggml_mul(ctx, gain, msg));
                };
                c.init = [=](ggml_tensor * t, std::mt19937 & gen) {
                    if (strstr(t->name, "logits")) {
                        fill_uniform(t, gen, -3.0f, 3.0f);
                    } else {
                        fill_uniform(t, gen, -2.0f, 2.0f);
                    }
                };
                cases.push_back(c);
            }
        }
    }
}

// RMS_NORM_CAT for every kernel variant of rms_norm_f32_dispatch (float4 with 32 / 128 / 256 / 512 / 1024 threads,
// 1024 x 4 values, the long and the two scalar rows), the two sources the same or different variants
static void add_rms_norm_cat_shape_cases(std::vector<fuse_case> & cases) {
    const std::vector<std::pair<int64_t, int64_t>> dims = {
        {128, 128}, {512, 512}, {1024, 1024}, {2048, 2048}, {8192, 8192}, {20480, 20480}, {1002, 1002}, {2050, 2050},
        {2304, 8192}, {8192, 2304}, {1002, 2304}, {128, 2050},
    };
    for (const auto & dim : dims) {
        // plain copies: a lambda cannot capture a structured binding before C++20
        const int64_t da = dim.first;
        const int64_t db = dim.second;
        const int64_t T = 3;
        fuse_case c;
        c.name = "rms_norm_cat " + std::to_string(da) + " + " + std::to_string(db) + ", T=3";
        c.op = "RMS_NORM_CAT";
        c.tol = 0.0;
        auto st = std::make_shared<std::vector<ggml_tensor *>>();
        c.build = [=](ggml_context * ctx, bool fused) -> ggml_tensor * {
            if (!fused) {
                st->clear();
                st->push_back(input(ctx, GGML_TYPE_F32, {da, T}, "a"));
                st->push_back(input(ctx, GGML_TYPE_F32, {db, T}, "b"));
            }
            ggml_tensor * a = (*st)[0], * b = (*st)[1];
            return fused ? ggml_rms_norm_cat(ctx, a, b, 1e-6f)
                         : ggml_concat(ctx, ggml_rms_norm(ctx, a, 1e-6f), ggml_rms_norm(ctx, b, 1e-6f), 0);
        };
        c.init = [=](ggml_tensor * t, std::mt19937 & gen) {
            fill_uniform(t, gen, -2.0f, 2.0f);
        };
        cases.push_back(c);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// CTRL_MERGED: the gain and forget logits of a loop control from one matmul with the stacked [rank, 2*d] weight
// (inkling2_loop::post_load_data) against two matmuls; no new op. CPU: bit for bit (each output row keeps its dot
// product: ggml_vec_dot_f32 at T = 1, tinyBLAS per element otherwise). CUDA: T = 1 should be bit for bit (mmvf runs
// one block per output row, its size from K alone); T > 1 runs cuBLAS, so within tol_other
static void add_ctrl_merged_cases(std::vector<fuse_case> & cases) {
    const int64_t d = 2304, rank = 64;
    for (int64_t T : {1, 7, 512}) {
        fuse_case c;
        c.name = "gain/forget stacked weight, T=" + std::to_string(T);
        c.op = "CTRL_MERGED";
        c.tol = 0.0;
        c.tol_other = T == 1 ? 0.0 : 1e-5;
        auto st = std::make_shared<std::vector<ggml_tensor *>>();
        c.build = [=](ggml_context * ctx, bool fused) -> ggml_tensor * {
            if (!fused) {
                st->clear();
                st->push_back(input(ctx, GGML_TYPE_F32, {rank, 2*d}, "w_gain_forget"));
                st->push_back(input(ctx, GGML_TYPE_F32, {rank, T}, "gate"));
            }
            ggml_tensor * w = (*st)[0], * gate = (*st)[1];
            if (fused) {
                return ggml_mul_mat(ctx, w, gate);
            }
            // the two loaded weights hold the same rows as the stacked one
            ggml_tensor * wg = ggml_view_2d(ctx, w, rank, d, w->nb[1], 0);
            ggml_tensor * wf = ggml_view_2d(ctx, w, rank, d, w->nb[1], d*w->nb[1]);
            return ggml_concat(ctx, ggml_mul_mat(ctx, wg, gate), ggml_mul_mat(ctx, wf, gate), 0);
        };
        c.init = [=](ggml_tensor * t, std::mt19937 & gen) {
            fill_uniform(t, gen, -1.0f, 1.0f);
        };
        cases.push_back(c);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// ATTN_STACKED: the attention projections of one input from one matmul with the weight stacked at load
// (llama_model_inkling2::pre_alloc_tensors, the loaded weights views of its rows), read back as row views, against a
// matmul per weight; no new op. Release shapes: d = 2304; Q8_0 [wq; wqkv_gate; wk; wv] = 3072 + 3072 + 1024 + 1024 rows
// (the model's SWA layers; the full-attention ones stack the first two), BF16 [attn_rel; attn_sink_proj] = 384 + 24
// rows, at the token counts the graph stacks for (Q8_0: 1-8, BF16: 1). Each output row keeps its own dot product (mmvq
// and mmvf run a row per warp or block, sized from K and the token count, not the row count; the CPU a dot product per
// row), so bit for bit. Not so where CUDA picks the kernel by the row count: BF16 above one token (mmvf, mmf or cuBLAS
// by rows x tokens and the SM count: [rel; sink] at T = 8 differs on an RTX PRO 6000), hence its one-token limit.
// And the relative-bias table padded at load (a zero row after the [16, 1024] table) against ggml_pad per graph, at
// every T: the same values in, bit for bit
static void add_attn_stacked_cases(std::vector<fuse_case> & cases) {
    const int64_t d = 2304;
    struct stack_shape { const char * name; ggml_type type; std::vector<int64_t> rows; std::vector<int64_t> T; };
    const stack_shape shapes[] = {
        { "Q8_0 [q; gate; k; v]", GGML_TYPE_Q8_0, {3072, 3072, 1024, 1024}, {1, 2, 4, 5, 8} },
        { "Q8_0 [q; gate]",       GGML_TYPE_Q8_0, {3072, 3072},             {1, 2, 4, 5, 8} },
        { "BF16 [rel; sink]",     GGML_TYPE_BF16, {384, 24},                {1} },
    };
    for (const auto & sh : shapes) {
        for (int64_t T : sh.T) {
            fuse_case c;
            c.name = std::string(sh.name) + " stacked weight, T=" + std::to_string(T);
            c.op = "ATTN_STACKED";
            c.tol = 0.0;
            int64_t n_rows = 0;
            for (int64_t r : sh.rows) {
                n_rows += r;
            }
            auto st = std::make_shared<std::vector<ggml_tensor *>>();
            c.build = [=](ggml_context * ctx, bool fused) -> ggml_tensor * {
                if (!fused) {
                    st->clear();
                    st->push_back(input(ctx, sh.type, {d, n_rows}, "w_stack"));
                    st->push_back(input(ctx, GGML_TYPE_F32, {d, T}, "x"));
                }
                ggml_tensor * w = (*st)[0], * x = (*st)[1];
                if (fused) {
                    return ggml_mul_mat(ctx, w, x);
                }
                // the loaded weights: views of consecutive rows, a matmul each, the outputs joined in row order
                ggml_tensor * out = nullptr;
                int64_t r0 = 0;
                for (int64_t r : sh.rows) {
                    ggml_tensor * y = ggml_mul_mat(ctx, ggml_view_2d(ctx, w, d, r, w->nb[1], r0*w->nb[1]), x);
                    out = out ? ggml_concat(ctx, out, y, 0) : y;
                    r0 += r;
                }
                return out;
            };
            c.init = [=](ggml_tensor * t, std::mt19937 & gen) {
                fill_uniform(t, gen, -1.0f, 1.0f);
            };
            cases.push_back(c);
        }
    }

    // 2-8 tokens whose K and V inputs differ: wk and wv (neighbours in the stack, one row count) as the two matrices of
    // one batched matmul with the inputs [d, T, 2], against a matmul per weight (the mat-vec's arithmetic per row and
    // column is the same with two matrices in the grid)
    for (int64_t T : {2, 4, 5}) {
        fuse_case c;
        c.name = "Q8_0 [q; gate; k; v], k and v as one batched matmul, T=" + std::to_string(T);
        c.op = "ATTN_STACKED";
        c.tol = 0.0;
        const int64_t nqg = 6144, nk = 1024;
        auto st = std::make_shared<std::vector<ggml_tensor *>>();
        c.build = [=](ggml_context * ctx, bool fused) -> ggml_tensor * {
            if (!fused) {
                st->clear();
                st->push_back(input(ctx, GGML_TYPE_Q8_0, {d, nqg + 2*nk}, "w_stack"));
                st->push_back(input(ctx, GGML_TYPE_F32, {d, 3*T}, "x3"));
            }
            ggml_tensor * w = (*st)[0], * x3 = (*st)[1];
            if (fused) {
                ggml_tensor * w2 = ggml_view_3d(ctx, w, d, nk, 2, w->nb[1], nk*w->nb[1], nqg*w->nb[1]);
                ggml_tensor * x2 = ggml_view_3d(ctx, x3, d, T, 2, x3->nb[1], T*x3->nb[1], T*x3->nb[1]);
                return ggml_mul_mat(ctx, w2, x2);
            }
            ggml_tensor * out = nullptr;
            for (int j = 0; j < 2; ++j) {
                ggml_tensor * y = ggml_mul_mat(ctx, ggml_view_2d(ctx, w, d, nk, w->nb[1], (nqg + j*nk)*w->nb[1]),
                        ggml_view_2d(ctx, x3, d, T, x3->nb[1], (1 + j)*T*x3->nb[1]));
                y = ggml_reshape_3d(ctx, y, nk, T, 1);
                out = out ? ggml_concat(ctx, out, y, 2) : y;
            }
            return out;
        };
        c.init = [=](ggml_tensor * t, std::mt19937 & gen) {
            fill_uniform(t, gen, -1.0f, 1.0f);
        };
        cases.push_back(c);
    }

    // one token whose Q, K and V inputs differ (loop messages, full-attention layers): the inputs as three columns of
    // one matmul, each weight's rows read at its input's column, against a matmul per weight on its own input. The
    // quantized mat-vec's per-column arithmetic does not depend on the column count up to 3 (CUDA mmvq: the same warps
    // per row up to 4 columns; the CPU: a dot product per row and column), so bit for bit. An Arm CPU with the dot
    // product and without the int8 matrix multiply is an exception: its sgemm takes three columns at once and adds in
    // another order. So is an x86 one with AVX and without AVX2. So are the processors whose CPU backend takes plain Q8_0
    // rows 16 at a time from three columns on (AVX-512 with VNNI, Arm with the int8 matrix multiply). (BF16 is not: the
    // CPU takes another kernel for three columns, 1e-5 apart; the graph keeps BF16 to one column)
    struct col_shape { const char * name; ggml_type type; std::vector<int64_t> rows; std::vector<int> col; };
    const col_shape col_shapes[] = {
        { "Q8_0 [q; gate; k; v], inputs as 3 columns",                  GGML_TYPE_Q8_0, {3072, 3072, 1024, 1024}, {0, 0, 1, 2} },
    };
    for (const auto & sh : col_shapes) {
        fuse_case c;
        c.name = std::string(sh.name) + ", T=1";
        c.op = "ATTN_STACKED";
#if defined(__aarch64__) || defined(_M_ARM64)
        c.tol = 1e-6;
        c.tol_other = 0.0;
#else
        c.tol = (cpu_has("AVX") && !cpu_has("AVX2")) || cpu_has("AVX512_VNNI") ? 1e-6 : 0.0;
        c.tol_other = 0.0;
#endif
        int64_t n_rows = 0;
        for (int64_t r : sh.rows) {
            n_rows += r;
        }
        auto st = std::make_shared<std::vector<ggml_tensor *>>();
        c.build = [=](ggml_context * ctx, bool fused) -> ggml_tensor * {
            if (!fused) {
                st->clear();
                st->push_back(input(ctx, sh.type, {d, n_rows}, "w_stack"));
                st->push_back(input(ctx, GGML_TYPE_F32, {d, 3}, "x3"));
            }
            ggml_tensor * w = (*st)[0], * x3 = (*st)[1];
            ggml_tensor * y3 = fused ? ggml_mul_mat(ctx, w, x3) : nullptr;
            ggml_tensor * out = nullptr;
            int64_t r0 = 0;
            for (size_t i = 0; i < sh.rows.size(); ++i) {
                const int64_t r = sh.rows[i];
                const int     j = sh.col[i];
                ggml_tensor * y;
                if (fused) {
                    y = ggml_view_2d(ctx, y3, r, 1, y3->nb[1], r0*ggml_element_size(y3) + j*y3->nb[1]);
                } else {
                    y = ggml_mul_mat(ctx, ggml_view_2d(ctx, w, d, r, w->nb[1], r0*w->nb[1]),
                            ggml_view_2d(ctx, x3, d, 1, x3->nb[1], j*x3->nb[1]));
                }
                out = out ? ggml_concat(ctx, out, y, 0) : y;
                r0 += r;
            }
            return out;
        };
        c.init = [=](ggml_tensor * t, std::mt19937 & gen) {
            fill_uniform(t, gen, -1.0f, 1.0f);
        };
        cases.push_back(c);
    }

    // the three input norms of a full-attention layer at one token: one rms norm of [d, 3] times the stacked weights
    // [d, 3], against a norm per row times its weight
    {
        fuse_case c;
        c.name = "Q/K/V input norms as one [d, 3], T=1";
        c.op = "ATTN_STACKED";
        c.tol = 0.0;
        auto st = std::make_shared<std::vector<ggml_tensor *>>();
        c.build = [=](ggml_context * ctx, bool fused) -> ggml_tensor * {
            if (!fused) {
                st->clear();
                st->push_back(input(ctx, GGML_TYPE_F32, {d, 3}, "x3"));
                st->push_back(input(ctx, GGML_TYPE_F32, {d, 3}, "norm_w"));
            }
            ggml_tensor * x3 = (*st)[0], * nw = (*st)[1];
            if (fused) {
                return ggml_mul(ctx, ggml_rms_norm(ctx, x3, 1e-6f), nw);
            }
            ggml_tensor * out = nullptr;
            for (int j = 0; j < 3; ++j) {
                ggml_tensor * y = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_view_2d(ctx, x3, d, 1, x3->nb[1], j*x3->nb[1]), 1e-6f),
                        ggml_view_1d(ctx, nw, d, j*nw->nb[1]));
                out = out ? ggml_concat(ctx, out, y, 1) : y;
            }
            return out;
        };
        c.init = [=](ggml_tensor * t, std::mt19937 & gen) {
            fill_uniform(t, gen, -1.0f, 1.0f);
        };
        cases.push_back(c);
    }

    for (int64_t T : {1, 7, 512}) {
        const int64_t n_rel = 16, H = 24, ext = 1024;
        fuse_case c;
        c.name = "relative-bias table padded at load, T=" + std::to_string(T);
        c.op = "ATTN_STACKED";
        c.tol = 0.0;
        auto st = std::make_shared<std::vector<ggml_tensor *>>();
        c.build = [=](ggml_context * ctx, bool fused) -> ggml_tensor * {
            if (!fused) {
                st->clear();
                st->push_back(input(ctx, GGML_TYPE_F32, {n_rel, ext + 1}, "w_pad"));
                st->push_back(input(ctx, GGML_TYPE_F32, {n_rel, H, T}, "R"));
            }
            ggml_tensor * wp = (*st)[0], * R = (*st)[1];
            if (fused) {
                return ggml_mul_mat(ctx, wp, R);
            }
            ggml_tensor * w = ggml_view_2d(ctx, wp, n_rel, ext, wp->nb[1], 0);
            return ggml_mul_mat(ctx, ggml_pad(ctx, w, 0, 1, 0, 0), R);
        };
        c.init = [=](ggml_tensor * t, std::mt19937 & gen) {
            fill_uniform(t, gen, -1.0f, 1.0f);
            if (strcmp(ggml_get_name(t), "w_pad") == 0) {
                // the zero row of the padded table
                const std::vector<float> zero(n_rel, 0.0f);
                ggml_backend_tensor_set(t, zero.data(), ext*t->nb[1], n_rel*sizeof(float));
            }
        };
        cases.push_back(c);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// CTRL_BATCHED: the q, k and v loop controls of one decode token as one batch of three rows (src/models/inkling2.cpp
// build_layer, weights stacked at load by inkling2_loop::pre_alloc_tensors) against the three controls one by one as
// control() builds them (rms_norm_cat, the down matmul, the merged gain / forget matmul, gated_update), then the SWA
// layer's input norm. Batched: one rms_norm_cat of [d, 3] (the SWA layer's input repeated, or the full-attention
// layer's three rows), batched matmuls over the three controls' stacked weights, one gated_update, one rms norm. No
// new op; each row keeps its kernels and its arithmetic, so bit for bit
static void add_ctrl_batched_cases(std::vector<fuse_case> & cases) {
    const int64_t d = 2304, rank = 64;
    // T > 1 (a draft's verify batch): the rows ordered (control, token), cur [d, 3, T] and the messages [d, 4, T] as
    // the depth mix gives them (token by token), reordered by two copies
    for (int64_t T : {1, 4}) {
    for (bool swa : {true, false}) {
        fuse_case c;
        c.name = std::string("q/k/v controls batched, ") + (swa ? "SWA (one input, normed)" : "full attention (three inputs)") +
            (T > 1 ? ", T=" + std::to_string(T) : "");
        c.op = "CTRL_BATCHED";
        c.tol = 0.0;
        auto st = std::make_shared<std::vector<ggml_tensor *>>();
        c.build = [=](ggml_context * ctx, bool fused) -> ggml_tensor * {
            if (!fused) {
                st->clear();
                st->push_back(input(ctx, GGML_TYPE_F32, {d, swa ? 1 : 3, T}, "cur"));
                st->push_back(input(ctx, GGML_TYPE_F32, {d, 4, T}, "messages"));
                st->push_back(input(ctx, GGML_TYPE_F32, {2*d, 3*rank}, "w_down_qkv"));
                st->push_back(input(ctx, GGML_TYPE_F32, {rank, 6*d}, "w_gf_qkv"));
                st->push_back(input(ctx, GGML_TYPE_F32, {d}, "attn_norm"));
            }
            ggml_tensor * cur = (*st)[0], * msg = (*st)[1], * wd = (*st)[2], * wg = (*st)[3], * nw = (*st)[4];
            if (fused) {
                ggml_tensor * c3;
                ggml_tensor * m3;
                if (T == 1) {
                    c3 = swa ? ggml_repeat_4d(ctx, ggml_reshape_2d(ctx, cur, d, 1), d, 3, 1, 1) : ggml_reshape_2d(ctx, cur, d, 3);
                    m3 = ggml_view_2d(ctx, msg, d, 3, msg->nb[1], 0);
                } else {
                    c3 = swa ? ggml_repeat_4d(ctx, ggml_reshape_2d(ctx, cur, d, T), d, T, 3, 1) :
                        ggml_cont(ctx, ggml_permute(ctx, cur, 0, 2, 1, 3));
                    m3 = ggml_cont(ctx, ggml_permute(ctx, ggml_view_3d(ctx, msg, d, 3, T, msg->nb[1], msg->nb[2], 0), 0, 2, 1, 3));
                    c3 = ggml_reshape_2d(ctx, c3, d, 3*T);
                    m3 = ggml_reshape_2d(ctx, m3, d, 3*T);
                }
                ggml_tensor * gate = ggml_rms_norm_cat(ctx, c3, m3, 1e-6f);
                gate = ggml_mul_mat(ctx, ggml_view_3d(ctx, wd, 2*d, rank, 3, wd->nb[1], rank*wd->nb[1], 0),
                        ggml_reshape_3d(ctx, gate, 2*d, T, 3));
                ggml_tensor * gf = ggml_mul_mat(ctx, ggml_view_3d(ctx, wg, rank, 2*d, 3, wg->nb[1], 2*d*wg->nb[1], 0), gate);
                ggml_tensor * g = ggml_view_2d(ctx, gf, d, 3*T, gf->nb[1], 0);
                ggml_tensor * f = ggml_view_2d(ctx, gf, d, 3*T, gf->nb[1], d*ggml_element_size(gf));
                ggml_tensor * u = ggml_gated_update(ctx, c3, m3, f, g);
                return swa ? ggml_mul(ctx, ggml_rms_norm(ctx, u, 1e-6f), nw) : u;
            }
            // one by one, each control's weights the views of its rows in the stacks; the rows of control j: [d, T]
            ggml_tensor * out = nullptr;
            for (int j = 0; j < 3; ++j) {
                ggml_tensor * cj = ggml_view_2d(ctx, cur, d, T, cur->nb[2], swa ? 0 : j*cur->nb[1]);
                ggml_tensor * mj = ggml_view_2d(ctx, msg, d, T, msg->nb[2], j*msg->nb[1]);
                ggml_tensor * gate = ggml_rms_norm_cat(ctx, cj, mj, 1e-6f);
                gate = ggml_mul_mat(ctx, ggml_view_2d(ctx, wd, 2*d, rank, wd->nb[1], j*rank*wd->nb[1]), gate);
                ggml_tensor * gf = ggml_mul_mat(ctx, ggml_view_2d(ctx, wg, rank, 2*d, wg->nb[1], 2*j*d*wg->nb[1]), gate);
                ggml_tensor * g = ggml_view_2d(ctx, gf, d, T, gf->nb[1], 0);
                ggml_tensor * f = ggml_view_2d(ctx, gf, d, T, gf->nb[1], d*ggml_element_size(gf));
                ggml_tensor * u = ggml_gated_update(ctx, cj, mj, f, g);
                if (swa) {
                    u = ggml_mul(ctx, ggml_rms_norm(ctx, u, 1e-6f), nw);
                }
                out = out ? ggml_concat(ctx, out, u, 1) : u;
            }
            return out;
        };
        c.init = [=](ggml_tensor * t, std::mt19937 & gen) {
            // weights at the scale of the trained ones, inputs O(1)
            const bool w = strncmp(ggml_get_name(t), "w_", 2) == 0;
            fill_uniform(t, gen, w ? -0.05f : -1.0f, w ? 0.05f : 1.0f);
        };
        cases.push_back(c);
    }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// FWHT_QUANT: the expert rotations of build_rot before an expert matmul (the input rotation: x * signs, then the
// Walsh-Hadamard transform of blocks of 256; the down rotation: the transform of blocks of 128 of the SITU output),
// which a back end may join with each other or with the matmul behind them, against the same graph with the transform's
// output marked as a graph output, which no fusion takes. Release shapes (d = 2304, 1152 per expert, 8 of 32 experts),
// T = 1, 2, 5, T3_1 and P5_1 experts. Bit for bit
static void add_fwht_quant_cases(std::vector<fuse_case> & cases) {
    const int64_t d = 2304, ff = 1152, n_exp = 32, n_used = 8;
    for (ggml_type type : {GGML_TYPE_T3_1, GGML_TYPE_P5_1}) {
        for (int64_t T : {1, 2, 5}) {
            for (bool down : {false, true}) {
                fuse_case c;
                c.name = std::string(down ? "down rotation (128) -> " : "input rotation (signs, 256) -> ") +
                    ggml_type_name(type) + " mul_mat_id, T=" + std::to_string(T);
                c.op = "FWHT_QUANT";
                c.tol = 0.0;
                const int64_t K = down ? ff : d, M = down ? d : 2*ff, nb = down ? 128 : 256;
                auto st = std::make_shared<std::vector<ggml_tensor *>>();
                c.build = [=](ggml_context * ctx, bool fused) -> ggml_tensor * {
                    if (!fused) {
                        st->clear();
                        st->push_back(input(ctx, GGML_TYPE_F32, {K, down ? n_used : 1, T}, "x"));
                        st->push_back(input(ctx, GGML_TYPE_F32, {K}, "signs"));
                        st->push_back(input(ctx, GGML_TYPE_F32, {nb, nb}, "had"));
                        st->push_back(input(ctx, type, {K, M, n_exp}, "experts"));
                        st->push_back(input(ctx, GGML_TYPE_I32, {n_used, T}, "ids"));
                    }
                    ggml_tensor * x = (*st)[0], * signs = (*st)[1], * had = (*st)[2], * w = (*st)[3], * ids = (*st)[4];
                    ggml_tensor * y = down ? x : ggml_mul(ctx, x, signs);
                    y = ggml_reshape_2d(ctx, y, nb, ggml_nelements(y)/nb);
                    y = ggml_mul_mat(ctx, had, y);
                    ggml_mul_mat_set_hint(y, GGML_HINT_SRC0_IS_HADAMARD);
                    if (!fused) {
                        ggml_set_output(y);
                    }
                    y = ggml_reshape_3d(ctx, y, K, x->ne[1], T);
                    return ggml_mul_mat_id(ctx, w, y, ids);
                };
                c.init = [=](ggml_tensor * t, std::mt19937 & gen) {
                    if (strcmp(t->name, "signs") == 0) {
                        std::vector<float> v(ggml_nelements(t));
                        for (auto & s : v) {
                            s = (gen() & 1) ? 1.0f : -1.0f;
                        }
                        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
                    } else if (strcmp(t->name, "had") == 0) {
                        std::vector<float> v(nb*nb);
                        for (int64_t i = 0; i < nb; ++i) {
                            for (int64_t j = 0; j < nb; ++j) {
                                v[i*nb + j] = (popcount64((uint64_t) (i & j)) & 1 ? -1.0f : 1.0f)/sqrtf((float) nb);
                            }
                        }
                        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
                    } else if (strcmp(t->name, "ids") == 0) {
                        std::vector<int32_t> v(ggml_nelements(t));
                        for (int64_t tok = 0; tok < T; ++tok) {
                            std::vector<int32_t> e(n_exp);
                            for (int32_t k = 0; k < n_exp; ++k) {
                                e[k] = k;
                            }
                            std::shuffle(e.begin(), e.end(), gen);
                            for (int64_t k = 0; k < n_used; ++k) {
                                v[tok*n_used + k] = e[k];
                            }
                        }
                        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
                    } else {
                        fill_uniform(t, gen, -1.0f, 1.0f);
                    }
                };
                cases.push_back(c);
            }
        }
    }
}

int main(int argc, char ** argv) {
    std::string backend_name = "CPU";
    std::string op_filter;
    bool verbose = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-b") && i + 1 < argc) {
            backend_name = argv[++i];
        } else if (!strcmp(argv[i], "-o") && i + 1 < argc) {
            op_filter = argv[++i];
        } else if (!strcmp(argv[i], "-v")) {
            verbose = true;
        } else {
            fprintf(stderr, "usage: %s [-b BACKEND] [-o OP] [-v]\n", argv[0]);
            return 2;
        }
    }

    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(backend_name.c_str());
    if (!dev) {
        fprintf(stderr, "no backend device %s\n", backend_name.c_str());
        return 2;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);

    std::vector<fuse_case> cases;
    add_rel_bias_cases(cases);
    add_clip_cases(cases);
    add_short_conv_cases(cases);
    add_depth_mix_cases(cases);
    add_depth_mix_token_cases(cases);
    add_situ_cases(cases);
    add_control_cases(cases);
    add_rms_norm_cat_shape_cases(cases);
    add_ctrl_merged_cases(cases);
    add_attn_stacked_cases(cases);
    add_ctrl_batched_cases(cases);
    add_short_conv_state_cases(cases);
    add_short_conv_snapshot_cases(cases);
    add_fwht_quant_cases(cases);

    int n_ok = 0, n_run = 0, n_skipped = 0;
    printf("test-inkling-fuse on %s\n", backend_name.c_str());
    for (const auto & c : cases) {
        if (!op_filter.empty() && c.op != op_filter) {
            continue;
        }
        ++n_run;
        n_ok += run_case(backend, c, verbose, n_skipped);
    }
    printf("%d/%d cases passed", n_ok - n_skipped, n_run - n_skipped);
    if (n_skipped > 0) {
        printf(", %d skipped", n_skipped);
    }
    printf("\n");
    ggml_backend_free(backend);
    return n_ok == n_run ? 0 : 1;
}
