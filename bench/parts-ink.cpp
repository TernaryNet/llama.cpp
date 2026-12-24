// The operations that the inkling branch has of its own, each over the inputs of a layer: microseconds a node. A build with
// -DBENCH_PARTS=ink compiles this file into the CPU backend. For trees of that branch only.

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

void bench_parts(const char * label);

namespace {

const char * g_label = "";

int n_cpus() {
#if defined(__linux__)
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        return CPU_COUNT(&set);
    }
#endif
    return std::max(1, (int) std::thread::hardware_concurrency());
}

struct inputs_t {
    std::vector<std::pair<ggml_tensor *, std::vector<uint8_t>>> data;
};

struct fuse_case {
    std::string name;
    std::string op;
    double      tol;
    double      tol_other = -1.0;
    double      ref_tol = -1.0;
    std::function<ggml_tensor *(ggml_context *, bool)> build;
    std::function<void(ggml_tensor *, std::mt19937 &)> init;
    std::function<std::vector<double>()> ref;
};

[[maybe_unused]] int popcount64(uint64_t x) {
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return (int) ((x * 0x0101010101010101ULL) >> 56);
}

[[maybe_unused]] std::vector<float> to_f32(ggml_tensor * t) {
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

int g_nth = 1;
bool run_case(ggml_backend_t backend, const fuse_case & c, bool chain) {
    ggml_init_params ip = { 64*1024*1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * out_old = c.build(ctx, false);
    ggml_tensor * out_new = c.build(ctx, true);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    std::mt19937 gen(0x1F05E);
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        if (t->op == GGML_OP_NONE && t->view_src == nullptr && (t->flags & GGML_TENSOR_FLAG_INPUT)) {
            c.init(t, gen);
        }
    }
    auto time_graph = [&](ggml_cgraph * gf) {
        double best = 1e30;
        const int64_t t_end = ggml_time_us() + 12000;
        for (int r = 0; r < 3 || ggml_time_us() < t_end; r++) {
            const int64_t t0 = ggml_time_us();
            int k = 0;
            do { ggml_backend_graph_compute(backend, gf); k++; } while (ggml_time_us() - t0 < 1000);
            best = std::min(best, (double) (ggml_time_us() - t0)/k);
        }
        return best;
    };
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 16384, false);
    ggml_build_forward_expand(gf, chain ? out_old : out_new);
    printf("PART %s thr=%d %-60s %.2f\n", g_label, g_nth, c.name.c_str(), time_graph(gf));
    // each node on its own, where there are several
    const auto computes = [](const ggml_tensor * t) {
        return t->op != GGML_OP_NONE && t->op != GGML_OP_VIEW && t->op != GGML_OP_RESHAPE && t->op != GGML_OP_PERMUTE && t->op != GGML_OP_TRANSPOSE;
    };
    int n_nodes = 0;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        n_nodes += computes(ggml_graph_node(gf, i));
    }
    for (int i = 0; i < ggml_graph_n_nodes(gf) && n_nodes > 1; ++i) {
        const ggml_tensor * t = ggml_graph_node(gf, i);
        if (computes(t)) {
            ggml_cgraph one = *gf;
            one.nodes  += i;
            one.n_nodes = 1;
            one.n_leafs = 0;
            printf("NODE %s thr=%d %s | %s %dx%dx%d from %d: %.2f\n", g_label, g_nth, c.name.c_str(), ggml_op_name(t->op), (int) t->ne[0], (int) t->ne[1],
                (int) t->ne[2], (int) (t->src[0] ? t->src[0]->ne[0] : 0), time_graph(&one));
        }
    }
    fflush(stdout);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return true;
}

ggml_tensor * input(ggml_context * ctx, ggml_type type, std::vector<int64_t> ne, const char * name) {
    ggml_tensor * t = ggml_new_tensor(ctx, type, (int) ne.size(), ne.data());
    ggml_set_name(t, name);
    ggml_set_input(t);
    return t;
}

void fill_uniform(ggml_tensor * t, std::mt19937 & gen, float lo, float hi) {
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

void add_rel_bias_cases(std::vector<fuse_case> & cases) {
    for (int64_t T : {1, 7, 512}) {
        for (bool unpadded : {false, true}) {
            const int64_t n_rel = 16, H = 24, ext = 1024, n_kv = T == 512 ? 1543 : 1031;
            fuse_case c;
            c.name = "rel_bias_mask sinks, T=" + std::to_string(T) + (unpadded ? ", unpadded table" : ", padded table");
            c.op = "REL_BIAS_MASK";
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

ggml_tensor * clip_chain(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * scale, float threshold, ggml_tensor * post) {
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

void add_clip_cases(std::vector<fuse_case> & cases) {
    struct shape { const char * what; int64_t m, rows; bool scale; float thr; };
    for (int64_t T : {1, 512}) {
        for (const shape & sh : {shape{"Q", 128, 24, true, 6.5f}, shape{"K", 128, 8, false, 6.5f}, shape{"R", 16, 24, true, 2.3f}}) {
            for (bool post : {false, true}) {
                if (post && !sh.scale) {
                    continue;
                }
                fuse_case c;
                c.name = std::string("clip_rows ") + sh.what + ", T=" + std::to_string(T) + (post ? ", x tau" : "");
                c.op = "CLIP_ROWS";
                c.tol = 0.0;
                auto st = std::make_shared<std::vector<ggml_tensor *>>();
                c.build = [=](ggml_context * ctx, bool fused) -> ggml_tensor * {
                    if (!fused) {
                        st->clear();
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
}

ggml_tensor * short_conv_chain(ggml_context * ctx, ggml_tensor * past, ggml_tensor * cur, ggml_tensor * w,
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
            ggml_tensor * part = ggml_view_3d(ctx, x, n_t, C, n_seqs, x->nb[1], x->nb[2], (n_conv - 1 - lag)*x->nb[0]);
            part = ggml_cont(ctx, ggml_transpose(ctx, part));
            part = ggml_reshape_3d(ctx, part, C/n_heads, n_heads, n_tokens);
            out = ggml_add(ctx, out, ggml_reshape_2d(ctx, ggml_mul(ctx, part, tap), C, n_tokens));
        }
    }

    out = ggml_scale(ctx, ggml_add(ctx, cur, out), 1.0f/sqrtf((dynamic ? 2 : 1)*n_conv + 1));
    if (residual) {
        out = ggml_add(ctx, residual, out);
    }

    ggml_tensor * last = ggml_cont(ctx, ggml_view_3d(ctx, x, n_conv - 1, C, n_seqs, x->nb[1], x->nb[2], n_t*x->nb[0]));

    return ggml_concat(ctx, ggml_reshape_1d(ctx, out, C*n_tokens), ggml_reshape_1d(ctx, last, ggml_nelements(last)), 0);
}

void add_short_conv_cases(std::vector<fuse_case> & cases) {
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
                        st->push_back(input(ctx, GGML_TYPE_F32, {n_conv - 1, sh.C + 1024, n_seqs}, "history"));
                        st->push_back(input(ctx, GGML_TYPE_F32, {sh.C, n_tokens}, "x"));
                        st->push_back(input(ctx, GGML_TYPE_F32, {n_conv, sh.C}, "w"));
                        st->push_back(sh.H ? input(ctx, GGML_TYPE_F32, {n_conv*sh.H, n_tokens}, "taps") : nullptr);
                        st->push_back(sh.residual ? input(ctx, GGML_TYPE_F32, {sh.C, n_tokens}, "residual") : nullptr);
                    }
                    ggml_tensor * hist = (*st)[0], * x = (*st)[1], * w = (*st)[2], * taps = (*st)[3], * res = (*st)[4];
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

ggml_tensor * mix_chain(ggml_context * ctx, const std::vector<ggml_tensor *> & blocks, ggml_tensor * cur, ggml_tensor * query) {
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

std::vector<float> get_f32(ggml_tensor * t) {
    GGML_ASSERT(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t));
    std::vector<float> v(ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
    return v;
}

void add_depth_mix_cases(std::vector<fuse_case> & cases) {
    const int64_t d = 2304;
    for (int64_t T : {1, 7, 512}) {
        for (int64_t k : {1, 2, 3, 5}) {
            for (int64_t Q : {1, 3, 4}) {
                fuse_case c;
                c.name = "depth_mix k=" + std::to_string(k) + ", Q=" + std::to_string(Q) + ", T=" + std::to_string(T);
                c.op = "DEPTH_MIX";
                c.tol = 0.0;
                c.ref_tol = 2e-6;
                auto st = std::make_shared<std::vector<ggml_tensor *>>();
                c.build = [=](ggml_context * ctx, bool fused) -> ggml_tensor * {
                    if (!fused) {
                        st->clear();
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
                        fill_uniform(t, gen, -4.0f, 4.0f);
                    } else {
                        const float s = 0.5f + (float) (t->name[5] - '0');
                        fill_uniform(t, gen, -s, s);
                    }
                };
                c.ref = [=]() {
                    const double eps   = (double) 1e-6f;
                    const double scale = (double) (1.0f/sqrtf(d));
                    std::vector<std::vector<float>> x(k);
                    for (int64_t j = 0; j < k; ++j) {
                        x[j] = get_f32((*st)[j]);
                    }
                    const std::vector<float> w = get_f32((*st)[k]);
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

ggml_tensor * situ_chain(ggml_context * ctx, ggml_tensor * gate_up, float beta, float lb, ggml_tensor * signs) {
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

void add_situ_cases(std::vector<fuse_case> & cases) {
    const int64_t n_ff = 1152, n_used = 8;
    const float   beta = 4.0f;
    for (int64_t T : {1, 7, 512}) {
        for (float lb : {25.0f, 0.0f}) {
            for (bool with_signs : {true, false}) {
                fuse_case c;
                c.name = "situ T=" + std::to_string(T) + (lb > 0.0f ? ", lb 25" : ", lb 0 (up as is)") + (with_signs ? ", signs" : "");
                c.op = "SITU";
                c.tol = 0.0;
                auto st = std::make_shared<std::vector<ggml_tensor *>>();
                c.build = [=](ggml_context * ctx, bool fused) -> ggml_tensor * {
                    if (!fused) {
                        st->clear();
                        st->push_back(input(ctx, GGML_TYPE_F32, {2*n_ff, n_used, T}, "gate_up"));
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
                        fill_uniform(t, gen, -40.0f, 40.0f);
                    }
                };
                cases.push_back(c);
            }
        }
    }
}

void add_control_cases(std::vector<fuse_case> & cases) {
    const int64_t d = 2304;
    for (int64_t T : {1, 7, 512}) {
        for (bool views : {true, false}) {
            for (int which = 0; which < 2; ++which) {
                fuse_case c;
                c.name = std::string(which ? "gated_update" : "rms_norm_cat") + " T=" + std::to_string(T) + (views ? ", strided views" : ", contiguous");
                c.op = which ? "GATED_UPDATE" : "RMS_NORM_CAT";
                c.tol = 0.0;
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

void add_rms_norm_cat_shape_cases(std::vector<fuse_case> & cases) {
    const std::vector<std::pair<int64_t, int64_t>> dims = {
        {128, 128}, {512, 512}, {1024, 1024}, {2048, 2048}, {8192, 8192}, {20480, 20480}, {1002, 1002}, {2050, 2050},
        {2304, 8192}, {8192, 2304}, {1002, 2304}, {128, 2050},
    };
    for (const auto & dim : dims) {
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

} // namespace

void bench_parts(const char * label) {
    g_label = label;
    std::vector<fuse_case> cases;
    add_rel_bias_cases(cases);
    add_clip_cases(cases);
    add_short_conv_cases(cases);
    add_depth_mix_cases(cases);
    add_situ_cases(cases);
    add_control_cases(cases);
    add_rms_norm_cat_shape_cases(cases);
    ggml_backend_t backend = ggml_backend_cpu_init();
    for (const int n : { 1, n_cpus() }) {
        g_nth = n;
        ggml_backend_cpu_set_n_threads(backend, n);
        for (const auto & c : cases) {
            run_case(backend, c, false);
        }
    }
    ggml_backend_free(backend);
}
