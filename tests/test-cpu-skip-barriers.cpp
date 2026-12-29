// fork: graphs whose threads leave out barriers between nodes (see ggml_cpu_barrier_needed in ggml-cpu.c)
// against the same graphs with a barrier behind every node (GGML_CPU_ALL_BARRIERS, read when a threadpool is made, here for every
// graph), bit for bit.
//
// The graphs are random. Most have tensors of one row, as those of a generated token, where the first thread computes many nodes
// alone: every operation of which ggml_cpu_first_thread_alone says so is among them, so that the test sees when one of them comes
// to share a row among the threads. Between them are nodes whose threads do share the row (copies, products, sums over streams),
// and there are graphs of many rows. The nodes read tensors from near and far, write into a tensor that lives on (as into a KV cache)
// and read it again, and the allocator uses their memory again as soon as it can.
//
// The second part ends graphs from the abort callback, at every call in turn: all threads have to leave the graph together,
// and the next graph has to be computed as if nothing had been. Threads that wait for each other for ever end the test after a while.
//
//   test-cpu-skip-barriers [graphs] [seed] [threads]

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "cpu-threads.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

static void all_barriers(bool all) {
#if defined(_WIN32)
    _putenv_s("GGML_CPU_ALL_BARRIERS", all ? "1" : ""); // (an empty value takes the variable away)
#else
    if (all) {
        setenv("GGML_CPU_ALL_BARRIERS", "1", 1);
    } else {
        unsetenv("GGML_CPU_ALL_BARRIERS");
    }
#endif
}

static constexpr int64_t N_EMBD = 512;

struct random_graph {
    std::mt19937  rng;
    const int64_t n_rows;

    ggml_context_ptr        ctx_data; // tensors that live on
    ggml_backend_buffer_ptr buf_data;
    ggml_context_ptr        ctx_graph;
    ggml_gallocr_ptr        galloc;
    ggml_cgraph           * gf = nullptr;

    std::vector<ggml_tensor *> leafs, weights, outputs;
    ggml_tensor * cache = nullptr;
    ggml_tensor * pos   = nullptr;
    ggml_tensor * rows  = nullptr;
    ggml_tensor * cols  = nullptr;
    ggml_tensor * gamma = nullptr;
    ggml_tensor * post  = nullptr;
    std::vector<uint8_t> cache0;

    int rnd(int n) { return (int) (rng() % (unsigned) n); }

    void fill(ggml_tensor * t) {
        std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
        std::vector<float> f(ggml_nelements(t));
        for (float & x : f) {
            x = dis(rng);
        }
        if (t->type == GGML_TYPE_F32) {
            ggml_backend_tensor_set(t, f.data(), 0, ggml_nbytes(t));
        } else {
            std::vector<uint8_t> q(ggml_nbytes(t));
            ggml_quantize_chunk(t->type, f.data(), q.data(), 0, ggml_nrows(t), t->ne[0], nullptr);
            ggml_backend_tensor_set(t, q.data(), 0, q.size());
        }
    }

    void fill_ids(ggml_tensor * t, bool shuffled) {
        std::vector<int32_t> ids(t->ne[0]);
        for (size_t i = 0; i < ids.size(); i++) {
            ids[i] = (int32_t) i;
        }
        if (shuffled) {
            std::shuffle(ids.begin(), ids.end(), rng);
        }
        ggml_backend_tensor_set(t, ids.data(), 0, ggml_nbytes(t));
    }

    random_graph(unsigned seed, int64_t n_rows, int n_nodes, ggml_backend_t backend) : rng(seed), n_rows(n_rows) {
        ggml_init_params p = { ggml_tensor_overhead()*64, nullptr, true };
        ctx_data.reset(ggml_init(p));
        ggml_context * c = ctx_data.get();
        for (int i = 0; i < 6; i++) {
            leafs.push_back(ggml_new_tensor_2d(c, GGML_TYPE_F32, N_EMBD, n_rows));
        }
        for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
            weights.push_back(ggml_new_tensor_2d(c, type, N_EMBD, N_EMBD));
        }
        cache = ggml_new_tensor_2d(c, GGML_TYPE_F32, N_EMBD, 4*n_rows);
        pos   = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_rows);
        rows  = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_rows);
        cols  = ggml_new_tensor_1d(c, GGML_TYPE_I32, N_EMBD);
        gamma = ggml_new_tensor_1d(c, GGML_TYPE_F32, N_EMBD);
        post  = ggml_new_tensor_2d(c, GGML_TYPE_F32, 4, n_rows);
        buf_data.reset(ggml_backend_alloc_ctx_tensors(c, backend));
        for (ggml_tensor * t : leafs)   { fill(t); }
        for (ggml_tensor * t : weights) { fill(t); }
        fill(cache);
        fill(gamma);
        fill(post);
        fill_ids(pos,  false);
        fill_ids(rows, true);
        fill_ids(cols, true);
        cache0.resize(ggml_nbytes(cache));
        ggml_backend_tensor_get(cache, cache0.data(), 0, cache0.size());

        const size_t n_max = (size_t) 12*n_nodes + 64;
        ggml_init_params pg = { ggml_tensor_overhead()*n_max + ggml_graph_overhead_custom(n_max, false), nullptr, true };
        ctx_graph.reset(ggml_init(pg));
        build(n_nodes, n_max);
        galloc.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
        GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), gf));
    }

    void build(int n_nodes, size_t n_max) {
        ggml_context * c = ctx_graph.get();
        gf = ggml_new_graph_custom(c, n_max, false);
        std::vector<ggml_tensor *> have = leafs;
        // a tensor from anywhere: neighbors with and without a dependence
        auto any = [&]() { return rnd(2) == 0 ? have.back() : have[have.size() - 1 - rnd((int) std::min<size_t>(have.size(), 12))]; };
        // rows of the tensor that lives on
        auto slot = [&](int64_t i) { return ggml_view_2d(c, cache, N_EMBD, n_rows, cache->nb[1], i*cache->nb[1]); };
        for (int i = 0; i < n_nodes; i++) {
            ggml_tensor * a = any();
            ggml_tensor * r = nullptr;
            switch (rnd(37)) {
                case  0: r = ggml_add(c, a, any()); break;
                case  1: r = ggml_mul(c, a, any()); break;
                case  2: r = ggml_sub(c, a, any()); break;
                case  3: r = ggml_scale(c, a, 0.5f); break;
                case  4: r = ggml_soft_max(c, a); break;
                case  5: case 6: {
                    static const ggml_unary_op ops[] = {
                        GGML_UNARY_OP_ABS, GGML_UNARY_OP_SGN, GGML_UNARY_OP_NEG, GGML_UNARY_OP_STEP, GGML_UNARY_OP_TANH, GGML_UNARY_OP_ELU,
                        GGML_UNARY_OP_RELU, GGML_UNARY_OP_SIGMOID, GGML_UNARY_OP_GELU, GGML_UNARY_OP_GELU_QUICK, GGML_UNARY_OP_SILU,
                        GGML_UNARY_OP_HARDSWISH, GGML_UNARY_OP_HARDSIGMOID, GGML_UNARY_OP_SOFTPLUS, GGML_UNARY_OP_EXPM1, GGML_UNARY_OP_FLOOR,
                        GGML_UNARY_OP_CEIL, GGML_UNARY_OP_ROUND, GGML_UNARY_OP_TRUNC, GGML_UNARY_OP_GELU_ERF,
                    };
                    r = ggml_unary(c, a, ops[rnd((int) (sizeof(ops)/sizeof(ops[0])))]);
                } break;
                case  7: case 8: case 9: r = ggml_scale(c, ggml_mul_mat(c, weights[rnd((int) weights.size())], a), 0.1f); break;
                case 10: r = ggml_mul(c, ggml_rms_norm(c, a, 1e-5f), gamma); break; // runs fused
                case 11: r = ggml_norm(c, a, 1e-5f); break;
                case 12: r = ggml_get_rows(c, a, rows); break;
                case 13: { // two halves, the second one first
                    ggml_tensor * x = ggml_view_2d(c, a, N_EMBD/2, n_rows, a->nb[1], 0);
                    ggml_tensor * y = ggml_view_2d(c, any(), N_EMBD/2, n_rows, a->nb[1], N_EMBD/2*sizeof(float));
                    r = ggml_concat(c, y, x, 0);
                } break;
                case 14: r = ggml_cont(c, ggml_transpose(c, ggml_cont(c, ggml_transpose(c, a)))); break;
                case 15: // into the tensor that lives on, and out of it again
                    ggml_build_forward_expand(gf, ggml_cpy(c, a, slot(rnd(4)*n_rows)));
                    r = ggml_scale(c, slot(rnd((int) (3*n_rows))), 0.7f);
                    break;
                case 16: ggml_build_forward_expand(gf, ggml_set_rows(c, slot(rnd(4)*n_rows), a, rows)); continue;
                case 17: { // a group of nodes that do not depend on each other
                    ggml_tensor * x = ggml_scale(c, a, 0.3f), * y = ggml_silu(c, any()), * z = ggml_scale(c, any(), 1.5f), * w = ggml_tanh(c, any());
                    for (ggml_tensor * t : { x, y, z, w }) { ggml_build_forward_expand(gf, t); }
                    r = ggml_add(c, ggml_add(c, x, y), ggml_mul(c, z, w));
                } break;
                case 18: r = ggml_rope(c, ggml_reshape_3d(c, a, N_EMBD, 1, n_rows), pos, N_EMBD, 0); r = ggml_reshape_2d(c, r, N_EMBD, n_rows); break;
                case 19: r = ggml_clamp(c, a, -0.5f, 0.5f); break;
                case 20: r = ggml_mul(c, a, ggml_sum_rows(c, any())); break;
                case 21: r = ggml_scale(c, ggml_repeat_4d(c, ggml_view_2d(c, a, N_EMBD, 1, a->nb[1], rnd((int) n_rows)*a->nb[1]), N_EMBD, n_rows, 1, 1), 0.9f); break;
                case 22: r = ggml_cumsum(c, ggml_scale(c, a, 0.01f)); break;
                case 23: r = ggml_cont(c, any()); break; // the threads share a row
                case 24: { // sums over streams: the threads share a row
                    ggml_tensor * x = ggml_dsv4_hc_post(c, a, ggml_repeat_4d(c, ggml_reshape_3d(c, any(), N_EMBD, 1, n_rows), N_EMBD, 4, n_rows, 1), post, nullptr);
                    r = ggml_dsv4_hc_pre(c, x, post);
                } break;
                case 25: { // the elements of two tensors by an index: the threads share a row
                    ggml_tensor * x = ggml_view_2d(c, a, N_EMBD/2, n_rows, a->nb[1], 0);
                    r = ggml_concat_gather0(c, x, ggml_view_2d(c, any(), N_EMBD/2, n_rows, a->nb[1], N_EMBD/2*sizeof(float)), cols);
                } break;
                case 26: {
                    static const ggml_glu_op ops[] = {
                        GGML_GLU_OP_REGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU_ERF, GGML_GLU_OP_GEGLU_QUICK,
                    };
                    r = ggml_glu_split(c, a, any(), ops[rnd((int) (sizeof(ops)/sizeof(ops[0])))]);
                } break;
                case 27: { // the largest elements (of a leaf: a wrong rule makes elements that std::sort cannot take)
                    ggml_tensor * ids = ggml_argsort(c, leafs[rnd((int) leafs.size())], GGML_SORT_ORDER_DESC);
                    ggml_tensor * val = ggml_get_rows(c, ggml_reshape_3d(c, a, 1, N_EMBD, n_rows), ggml_view_2d(c, ids, 8, n_rows, ids->nb[1], 0));
                    r = ggml_mul(c, a, ggml_sum_rows(c, ggml_reshape_2d(c, val, 8, n_rows)));
                } break;
                case 28: // copies between nodes of one row
                    r = ggml_scale(c, ggml_cont(c, ggml_scale(c, a, 0.8f)), 1.1f);
                    break;
                case 29: { // nodes without elements, as the copies of none of the states of a recurrent model
                    ggml_tensor * x = ggml_get_rows(c, a, ggml_view_1d(c, rows, 0, 0));
                    ggml_build_forward_expand(gf, ggml_cpy(c, x, ggml_view_2d(c, cache, N_EMBD, 0, cache->nb[1], 0)));
                    continue;
                }
                case 30: r = ggml_div(c, a, ggml_scale_bias(c, ggml_abs(c, any()), 1.0f, 1.0f)); break;
                case 31: r = ggml_sqrt(c, ggml_sqr(c, a)); break;
                case 32: r = ggml_mul(c, any(), ggml_fill(c, a, 0.75f)); break;
                case 33: { // only the largest elements (of a leaf, as above) stay
                    ggml_tensor * ids = ggml_top_k(c, leafs[rnd((int) leafs.size())], 40);
                    r = ggml_soft_max(c, ggml_add(c, a, ggml_top_k_mask(c, gamma, ids, nullptr, nullptr, nullptr)));
                } break;
                case 34: { // the convolution of a recurrent layer with a single channel: its CONCAT is one row, but it may run fused
                    ggml_tensor * x   = ggml_view_2d(c, ggml_scale(c, a, 0.6f), N_EMBD, 1, sizeof(float), 0); // as if transposed
                    ggml_tensor * cat = ggml_concat(c, ggml_view_2d(c, any(), 3, 1, a->nb[1], 0), x, 0);
                    ggml_tensor * y   = ggml_silu(c, ggml_ssm_conv(c, cat, ggml_view_2d(c, gamma, 4, 1, gamma->nb[1], 0)));
                    r = ggml_mul(c, a, ggml_reshape_2d(c, y, N_EMBD, 1));
                } break;
                default: r = ggml_abs(c, a); break;
            }
            ggml_build_forward_expand(gf, r);
            have.push_back(r);
            if (rnd(8) == 0 && !r->view_src) {
                ggml_set_output(r);
                outputs.push_back(r);
            }
        }
        ggml_set_output(have.back());
        outputs.push_back(have.back());
    }

    // all outputs and the tensor that lives on
    std::vector<uint8_t> compute(ggml_backend_t backend) {
        ggml_backend_tensor_set(cache, cache0.data(), 0, cache0.size());
        const ggml_status status = ggml_backend_graph_compute(backend, gf);
        if (status != GGML_STATUS_SUCCESS) {
            printf("status %d\n", (int) status);
            exit(1);
        }
        std::vector<uint8_t> out(ggml_nbytes(cache));
        ggml_backend_tensor_get(cache, out.data(), 0, out.size());
        for (ggml_tensor * t : outputs) {
            const size_t n = out.size();
            out.resize(n + ggml_nbytes(t));
            ggml_backend_tensor_get(t, out.data() + n, 0, ggml_nbytes(t));
        }
        return out;
    }
};

struct abort_at {
    int calls;
    int at;
    static bool callback(void * data) {
        abort_at * a = (abort_at *) data;
        return ++a->calls >= a->at;
    }
};

int main(int argc, char ** argv) {
    const int      n_graphs = argc > 1 ? atoi(argv[1]) : 40;
    const unsigned seed     = argc > 2 ? (unsigned) atoi(argv[2]) : 1;
    const int      only     = argc > 3 ? atoi(argv[3]) : 0;

    ggml_backend_ptr backend(ggml_backend_cpu_init());
    int n_bad = 0, n_runs = 0, n_graph_threads = 0;

    for (int g = 0; g < n_graphs; g++) {
        random_graph graph(seed*100003u + g, g % 4 == 3 ? 24 : 1, 60, backend.get());
        for (int n_threads : { 2, 3, 4, 8 }) {
            if ((only && n_threads != only) || limit_threads(n_threads) != n_threads) {
                continue;
            }
            n_graph_threads++;
            ggml_backend_cpu_set_n_threads(backend.get(), n_threads);
            all_barriers(true);
            const std::vector<uint8_t> ref = graph.compute(backend.get());
            all_barriers(false);
            bool bad = false;
            for (int k = 0; k < 3; k++) {
                bad = graph.compute(backend.get()) != ref || bad;
                n_runs++;
            }
            if (bad) {
                n_bad++;
                if (n_bad <= 5) {
                    printf("graph %d, %d threads: not the same bits\n", g, n_threads);
                }
            }
        }
    }
    printf("random graphs: %d runs, %d of %d graphs and thread counts differ\n", n_runs, n_bad, n_graph_threads);
    fflush(stdout);

    // aborted graphs
#if !defined(_WIN32)
    alarm(300);
#endif
    int n_abort = 0;
    for (int n_threads : { 2, 4, 7 }) {
        if ((only && n_threads != only) || limit_threads(n_threads) != n_threads) {
            continue;
        }
        random_graph graph(seed*7919u + n_threads, 1, 40, backend.get());
        ggml_backend_cpu_set_n_threads(backend.get(), n_threads);
        all_barriers(true);
        const std::vector<uint8_t> ref = graph.compute(backend.get());
        all_barriers(false);
        for (int at = 1; ; at++) {
            abort_at a = { 0, at };
            ggml_backend_cpu_set_abort_callback(backend.get(), abort_at::callback, &a);
            const ggml_status status = ggml_backend_graph_compute(backend.get(), graph.gf);
            ggml_backend_cpu_set_abort_callback(backend.get(), nullptr, nullptr);
            if (a.calls < at) {
                // the callback is not asked so often
                if (status != GGML_STATUS_SUCCESS) {
                    printf("abort: status %d of a graph that was not aborted\n", (int) status);
                    n_bad++;
                }
                break;
            }
            n_abort++;
            if (status != GGML_STATUS_ABORTED || a.calls != at) {
                printf("abort: status %d after %d calls instead of aborted after %d\n", (int) status, a.calls, at);
                n_bad++;
            }
            if (graph.compute(backend.get()) != ref) {
                printf("abort: %d threads, the graph after an abort at call %d differs\n", n_threads, at);
                n_bad++;
            }
        }
    }
    printf("aborted graphs: %d\n", n_abort);
    printf("%s\n", n_bad == 0 ? "OK" : "FAIL");
    return n_bad == 0 ? 0 : 1;
}
