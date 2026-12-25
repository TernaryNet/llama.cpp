// products <label> <threads, separated by commas> <ms a case> <case>...: synthetic products and expert layers, the weights in the repack's buffer
//   d:<type>:<K>:<M>:<columns>                       MUL_MAT
//   a|b:<type>:<K>:<M>:<experts>:<used>:<tokens>     MUL_MAT_ID, a: an input row a token and expert (down), b: one a token (up, gate)
//   l:<model>:<tokens>:<layers>                      the experts of a layer as src/llama-graph.cpp builds them (build_moe_ffn), q4 | ds | nemo
//   m:<tokens>:<layers>                              layers of two dense products, a gated activation, norms and sums
// a line a case and number of threads: RESULT <label> thr= min_us= med_us= runs= hash= <case>
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

struct bench {
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_buffer_type_t rb = nullptr;
    std::vector<ggml_context *> ctxs;
    std::vector<ggml_backend_buffer_t> bufs;
    std::mt19937 rng{1};

    bench() {
        ggml_backend_dev_t dev = ggml_backend_get_device(be);
        auto fn = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
        for (auto * b = fn(dev); b && *b; ++b) if (strcmp(ggml_backend_buft_name(*b), "CPU_REPACK") == 0) rb = *b;
    }
    ggml_context * ctx(size_t nodes) {
        ggml_init_params ip = { nodes*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(nodes, false), nullptr, true };
        ctxs.push_back(ggml_init(ip));
        return ctxs.back();
    }
    void drop() {
        for (auto * b : bufs) ggml_backend_buffer_free(b);
        for (auto * c : ctxs) ggml_free(c);
        bufs.clear(); ctxs.clear();
    }
    static ggml_type type_of(const std::string & s) {
        for (int i = 0; i < GGML_TYPE_COUNT; i++) if (ggml_type_name((ggml_type) i) && s == ggml_type_name((ggml_type) i)) return (ggml_type) i;
        return GGML_TYPE_COUNT;
    }
    // random bytes with small fp16 scales: normal numbers whatever the type's layout is
    void weights(ggml_tensor * t) {
        const size_t ts = ggml_type_size(t->type);
        std::vector<uint8_t> w(ggml_nbytes(t));
        for (size_t i = 0; i + 4 <= w.size(); i += 4) { const uint32_t r = rng(); memcpy(&w[i], &r, 4); }
        const bool fp16 = t->type != GGML_TYPE_T3_2;
        for (size_t o = 0; fp16 && o + ts <= w.size(); o += ts) { const ggml_fp16_t d = ggml_fp32_to_fp16(0.002f + (rng() % 1000)*2.8e-5f); memcpy(&w[o], &d, 2); memcpy(&w[o + ts - 2], &d, 2); }
        ggml_backend_tensor_set(t, w.data(), 0, w.size());
    }
    bool put(ggml_context * cw) {
        ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors_from_buft(cw, rb);
        if (!b) return false;
        bufs.push_back(b);
        for (ggml_tensor * t = ggml_get_first_tensor(cw); t; t = ggml_get_next_tensor(cw, t)) { if (!t->extra) return false; weights(t); }
        return true;
    }
    void put_plain(ggml_context * c) { bufs.push_back(ggml_backend_alloc_ctx_tensors(c, be)); }
    void normal(ggml_tensor * t) { std::normal_distribution<float> n; for (int64_t i = 0; i < ggml_nelements(t); i++) ((float *) t->data)[i] = n(rng); }

    void time(const char * label, const std::vector<int> & threads, double ms, const char * name, ggml_cgraph * gf, const ggml_tensor * out) {
        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
        if (!ggml_gallocr_alloc_graph(ga, gf)) { printf("no memory: %s\n", name); return; }
        for (int nth : threads) {
            // threads that wait stay awake, as in a run of a model
            ggml_threadpool_params tpp = ggml_threadpool_params_default(nth);
            ggml_threadpool_t pool = ggml_threadpool_new(&tpp);
            ggml_backend_cpu_set_n_threads(be, nth);
            ggml_backend_cpu_set_threadpool(be, pool);
            rounds(label, nth, ms, name, gf, out);
            ggml_backend_cpu_set_threadpool(be, nullptr);
            ggml_threadpool_free(pool);
        }
        ggml_gallocr_free(ga);
    }
    void rounds(const char * label, int nth, double ms, const char * name, ggml_cgraph * gf, const ggml_tensor * out) {
        std::vector<double> t; double sum = 0;
        for (int i = 0; sum < 1e3*ms || (int) t.size() < 5; i++) {
            const auto t0 = std::chrono::steady_clock::now();
            ggml_backend_graph_compute(be, gf);
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            if (i >= 2) { t.push_back(us); sum += us; }
        }
        uint64_t h = 1469598103934665603ull;
        for (size_t i = 0; i < ggml_nbytes(out); i++) h = (h ^ ((const uint8_t *) out->data)[i])*1099511628211ull;
        std::sort(t.begin(), t.end());
        printf("RESULT %s thr=%d min_us=%.2f med_us=%.2f runs=%zu hash=%016llx %s\n", label, nth, t[0], t[t.size()/2], t.size(), (unsigned long long) h, name);
        fflush(stdout);
    }
};

enum act { SWIGLU, SWIGLU_CLAMP, RELU_SQR };
struct model { const char * name; int64_t K, F, D, E, U, hi_front, hi_down; ggml_type lo_front, lo_down, hi; bool gate, own_maps; act a; int64_t transform; bool scales; };
static const model models[] = {
    { "q4",   2048,  512, 2048, 256,  8, 96, 96, GGML_TYPE_T3_2, GGML_TYPE_T3_2, GGML_TYPE_P5_1, true,  false, SWIGLU,       512, false },
    { "ds",   5120, 2304, 5120, 384,  6, 16, 60, GGML_TYPE_T3_2, GGML_TYPE_T3_3, GGML_TYPE_P5_1, true,  true,  SWIGLU_CLAMP, 256, true  },
    { "nemo", 1536, 7168, 1536, 512, 10, 47, 47, GGML_TYPE_T3_2, GGML_TYPE_T3_2, GGML_TYPE_P5_1, false, true,  RELU_SQR,    1024, true  },
};

static void layers(bench & b, const char * label, const std::vector<int> & nth, double ms, const char * name, const model & m, int64_t nt, int L) {
    const int64_t U = m.U, E = m.E;
    ggml_context * cw = b.ctx(64), * ci = b.ctx(128), * cg = b.ctx(4096);
    struct layer { ggml_tensor * w[3][2] = {}, * s[3][2] = {}, * map[3][2] = {}, * routed = nullptr; };
    std::vector<layer> ls(L);
    for (auto & l : ls) {
        for (int p = 0; p < 3; p++) {
            if (p == 1 && !m.gate) continue;
            const int64_t K = p == 2 ? m.F : m.K, M = p == 2 ? m.D : m.F, hi = p == 2 ? m.hi_down : m.hi_front;
            for (int j = 0; j < 2; j++) {
                l.w[p][j]   = ggml_new_tensor_3d(cw, j ? m.hi : p == 2 ? m.lo_down : m.lo_front, K, M, j ? hi : E - hi);
                l.s[p][j]   = m.scales ? ggml_new_tensor_2d(ci, GGML_TYPE_F32, M, j ? hi : E - hi) : nullptr;
                l.map[p][j] = p == 1 && !m.own_maps ? l.map[0][j] : ggml_new_tensor_2d(ci, GGML_TYPE_F32, 1, E);
            }
        }
        l.routed = ggml_new_tensor_2d(ci, GGML_TYPE_I32, E, nt);
    }
    ggml_tensor * x = ggml_new_tensor_2d(ci, GGML_TYPE_F32, m.K, nt), * rw = ggml_new_tensor_3d(ci, GGML_TYPE_F32, 1, U, nt), * rot = ggml_new_tensor_2d(ci, GGML_TYPE_F32, m.transform, m.transform);
    if (!b.put(cw)) { printf("not repacked: %s\n", name); return; }
    b.put_plain(ci);
    b.normal(x); b.normal(rot);
    for (int64_t i = 0; i < ggml_nelements(rw); i++) ((float *) rw->data)[i] = 0.02f + 0.001f*(b.rng() % 200);
    for (auto & y : ls) {
        for (int p = 0; p < 3; p++) {
            if (!y.w[p][0]) continue;
            for (int j = 0; j < 2; j++) if (y.s[p][j]) for (int64_t i = 0; i < ggml_nelements(y.s[p][j]); i++) ((float *) y.s[p][j]->data)[i] = 0.5f + 0.001f*(b.rng() % 1000);
            if (p == 1 && !m.own_maps) continue;
            const int64_t hi = p == 2 ? m.hi_down : m.hi_front;
            std::vector<int> e(E); for (int64_t i = 0; i < E; i++) e[i] = (int) i;
            std::shuffle(e.begin(), e.end(), b.rng);
            for (int64_t i = 0; i < E; i++) {
                const bool h = i >= E - hi;
                ((float *) y.map[p][0]->data)[e[i]] = h ? -1.0f : (float) i;
                ((float *) y.map[p][1]->data)[e[i]] = h ? (float) (i - (E - hi)) : -1.0f;
            }
        }
        for (int64_t t = 0; t < nt; t++) {
            std::vector<int> e(E); for (int64_t i = 0; i < E; i++) e[i] = (int) i;
            std::shuffle(e.begin(), e.end(), b.rng);
            for (int64_t u = 0; u < E; u++) ((int32_t *) y.routed->data)[t*E + u] = e[u];
        }
    }
    ggml_cgraph * gf = ggml_new_graph_custom(cg, 4096, false);
    ggml_tensor * cur = x;
    for (auto & y : ls) {
        cur = ggml_reshape_3d(cg, cur, m.K, 1, nt);
        ggml_tensor * ids  = ggml_view_2d(cg, y.routed, U, nt, y.routed->nb[1], 0);
        ggml_tensor * flat = nullptr;
        std::map<ggml_tensor *, ggml_tensor *> seen;
        auto look = [&](ggml_tensor * map) {
            if (seen.count(map)) return seen[map];
            if (!flat) flat = ggml_reshape_1d(cg, ggml_cont(cg, ids), U*nt);
            ggml_tensor * a = ggml_cast(cg, ggml_reshape_2d(cg, ggml_get_rows(cg, map, flat), U, nt), GGML_TYPE_I32);
            ggml_build_forward_expand(gf, a);
            return seen[map] = a;
        };
        auto product = [&](int p, ggml_tensor * in) {
            ggml_build_forward_expand(gf, in);
            ggml_tensor * i0 = look(y.map[p][0]), * i1 = look(y.map[p][1]);
            ggml_tensor * s = ggml_add(cg, ggml_mul_mat_id_ext(cg, y.w[p][0], in, i0, y.s[p][0], nullptr), ggml_mul_mat_id_ext(cg, y.w[p][1], in, i1, y.s[p][1], nullptr));
            ggml_build_forward_expand(gf, s);
            return s;
        };
        ggml_tensor * up = product(0, cur), * a = m.gate ? product(1, cur) : up;
        a = m.a == SWIGLU ? ggml_swiglu_split(cg, a, up) : m.a == SWIGLU_CLAMP ? ggml_swiglu_clamp(cg, a, up, 10.0f) :
            ggml_sqr(cg, ggml_relu(cg, ggml_scale(cg, ggml_tanh(cg, ggml_scale(cg, a, 0.1f)), 10.0f)));
        ggml_tensor * h = ggml_mul_mat(cg, rot, ggml_reshape_2d(cg, a, m.transform, ggml_nelements(a)/m.transform));
        ggml_mul_mat_set_hint(h, GGML_HINT_SRC0_IS_HADAMARD);
        ggml_tensor * ex = ggml_mul(cg, product(2, ggml_reshape_3d(cg, h, m.F, U, nt)), rw);
        ggml_build_forward_expand(gf, ex);
        std::vector<ggml_tensor *> part;
        for (int64_t u = 0; u < U; u++) { part.push_back(ggml_view_2d(cg, ex, m.D, nt, ex->nb[2], u*ex->nb[1])); ggml_build_forward_expand(gf, part[u]); }
        ggml_tensor * s = part[0];
        for (int64_t u = 1; u < U; u++) { s = ggml_add(cg, s, part[u]); ggml_build_forward_expand(gf, s); }
        cur = ggml_rms_norm(cg, s, 1e-6f);
    }
    ggml_build_forward_expand(gf, cur);
    b.time(label, nth, ms, name, gf, cur);
}

static void dense_layers(bench & b, const char * label, const std::vector<int> & nth, double ms, const char * name, int64_t T, int L) {
    ggml_context * cw = b.ctx(64), * ci = b.ctx(16), * cg = b.ctx(1024);
    std::vector<ggml_tensor *> w1(L), w2(L);
    for (int l = 0; l < L; l++) { w1[l] = ggml_new_tensor_2d(cw, GGML_TYPE_U27_1, 2048, 12288); w2[l] = ggml_new_tensor_2d(cw, GGML_TYPE_U27_1, 6144, 2048); }
    ggml_tensor * x0 = ggml_new_tensor_3d(ci, GGML_TYPE_F32, 2048, 4, T), * g = ggml_new_tensor_1d(ci, GGML_TYPE_F32, 2048), * m = ggml_new_tensor_3d(ci, GGML_TYPE_F32, 1, 4, T);
    if (!b.put(cw)) { printf("not repacked: %s\n", name); return; }
    b.put_plain(ci);
    b.normal(x0); b.normal(g); b.normal(m);
    ggml_cgraph * gf = ggml_new_graph_custom(cg, 1024, false);
    ggml_tensor * x = x0;
    for (int l = 0; l < L; l++) {
        ggml_tensor * n = ggml_mul(cg, ggml_mul(cg, ggml_rms_norm(cg, x, 1e-6f), g), m);
        ggml_tensor * y = ggml_cont(cg, ggml_view_2d(cg, n, 2048, T, n->nb[2], 0));
        ggml_tensor * o = ggml_mul_mat(cg, w2[l], ggml_glu(cg, ggml_mul_mat(cg, w1[l], y), GGML_GLU_OP_SWIGLU, false));
        x = ggml_add(cg, x, ggml_reshape_3d(cg, ggml_mul(cg, ggml_rms_norm(cg, o, 1e-6f), g), 2048, 1, T));
    }
    ggml_build_forward_expand(gf, x);
    b.time(label, nth, ms, name, gf, x);
}

static void product(bench & b, const char * label, const std::vector<int> & nth, double ms, const char * name, const std::vector<std::string> & f) {
    const bool dense = f[0] == "d", shared = f[0] == "b";
    const ggml_type type = bench::type_of(f[1]);
    const int64_t K = atoi(f[2].c_str()), M = atoi(f[3].c_str()), E = dense ? 1 : atoi(f[4].c_str()), U = dense ? 1 : atoi(f[5].c_str()), nt = atoi(f[dense ? 4 : 6].c_str());
    ggml_context * cw = b.ctx(4), * ci = b.ctx(4), * cg = b.ctx(16);
    ggml_tensor * w   = dense ? ggml_new_tensor_2d(cw, type, K, M) : ggml_new_tensor_3d(cw, type, K, M, E);
    ggml_tensor * x   = dense ? ggml_new_tensor_2d(ci, GGML_TYPE_F32, K, nt) : ggml_new_tensor_3d(ci, GGML_TYPE_F32, K, shared ? 1 : U, nt);
    ggml_tensor * ids = ggml_new_tensor_2d(ci, GGML_TYPE_I32, U, nt);
    if (!b.put(cw)) { printf("not repacked: %s\n", name); return; }
    b.put_plain(ci);
    b.normal(x);
    std::vector<int32_t> perm(E); for (int64_t e = 0; e < E; e++) perm[e] = (int32_t) e;
    for (int64_t t = 0; t < nt; t++) { std::shuffle(perm.begin(), perm.end(), b.rng); for (int64_t u = 0; u < U; u++) ((int32_t *) ids->data)[t*U + u] = perm[u % E]; }
    ggml_cgraph * gf = ggml_new_graph_custom(cg, 16, false);
    ggml_tensor * op = dense ? ggml_mul_mat(cg, w, x) : ggml_mul_mat_id(cg, w, x, ids);
    ggml_build_forward_expand(gf, op);
    b.time(label, nth, ms, name, gf, op);
}

int main(int argc, char ** argv) {
    if (argc < 5) return 1;
    ggml_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    const char * label = argv[1]; const double ms = atof(argv[3]);
    std::vector<int> nth;
    for (const char * s = argv[2]; s; s = strchr(s, ',')) { s += *s == ','; nth.push_back(std::max(1, atoi(s))); }
    bench b;
    if (!b.rb) { printf("this build has no repack\n"); return 1; }
    for (int a = 4; a < argc; a++) {
        std::vector<std::string> f; { std::string s = argv[a]; size_t p; while ((p = s.find(':')) != std::string::npos) { f.push_back(s.substr(0, p)); s = s.substr(p + 1); } f.push_back(s); }
        b.rng.seed(1);
        if (f[0] == "l") {
            for (const auto & m : models) if (f[1] == m.name) layers(b, label, nth, ms, argv[a], m, atoi(f[2].c_str()), atoi(f[3].c_str()));
        } else if (f[0] == "m") {
            dense_layers(b, label, nth, ms, argv[a], atoi(f[1].c_str()), atoi(f[2].c_str()));
        } else {
            product(b, label, nth, ms, argv[a], f);
        }
        b.drop();
    }
    return 0;
}
