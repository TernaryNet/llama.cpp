// encoder.cpp: the layers of T-Qwen4's vision encoder (tools/mtmd/models/qwen3vl.cpp: 1152 wide, 16 heads, 4304 in the feed-forward part, BF16 weights) with random weights, by themselves
//   encoder <threads> [patches (1024)] [layers (2)] [runs (3)] [flash attention (1)]
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <cmath>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char ** argv) {
    const int nth = argc > 1 ? atoi(argv[1]) : 8, N = argc > 2 ? atoi(argv[2]) : 1024, L = argc > 3 ? atoi(argv[3]) : 2, R = argc > 4 ? atoi(argv[4]) : 3, fa = argc > 5 ? atoi(argv[5]) : 1;
    const int64_t E = 1152, H = 16, D = 72, F = 4304;
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be, nth);
    ggml_threadpool_params tp = ggml_threadpool_params_default(nth);
    ggml_backend_cpu_set_threadpool(be, ggml_threadpool_new(&tp));
    ggml_init_params ip = { 4096*ggml_tensor_overhead() + 2*ggml_graph_overhead(), nullptr, true };
    ggml_context * cw = ggml_init(ip), * cg = ggml_init(ip);
    auto w2 = [&](ggml_type t, int64_t a, int64_t b) { return ggml_new_tensor_2d(cw, t, a, b); };
    auto w1 = [&](int64_t a) { return ggml_new_tensor_1d(cw, GGML_TYPE_F32, a); };
    struct layer { ggml_tensor * ln1, * ln1b, * qkv, * qkvb, * o, * ob, * ln2, * ln2b, * up, * upb, * down, * downb; };
    std::vector<layer> ls(L);
    for (auto & l : ls) { l = { w1(E), w1(E), w2(GGML_TYPE_BF16, E, 3*E), w1(3*E), w2(GGML_TYPE_BF16, E, E), w1(E), w1(E), w1(E), w2(GGML_TYPE_BF16, E, F), w1(F), w2(GGML_TYPE_BF16, F, E), w1(E) }; }
    ggml_tensor * x0 = w2(GGML_TYPE_F32, E, N), * pos = ggml_new_tensor_1d(cw, GGML_TYPE_I32, 4*N);
    ggml_backend_alloc_ctx_tensors(cw, be);
    std::mt19937 rng(1);
    for (ggml_tensor * w = ggml_get_first_tensor(cw); w; w = ggml_get_next_tensor(cw, w)) {
        const int64_t n = ggml_nelements(w);
        if (w == pos) { const int side = (int) sqrt((double) N); for (int64_t i = 0; i < N; i++) { int32_t * p = (int32_t *) w->data; p[i] = p[i + 2*N] = (int32_t) (i / side); p[i + N] = p[i + 3*N] = (int32_t) (i % side); } continue; }
        const float s = w->ne[1] > 1 && w != x0 ? 1.0f/sqrtf((float) w->ne[0]) : 1.0f;
        std::vector<float> f(n);
        uint32_t v = rng();
        for (auto & a : f) { v = v*1664525u + 1013904223u; a = ((int32_t) v)*4.6566e-10f*s; }
        if (w->type == GGML_TYPE_BF16) { ggml_fp32_to_bf16_row(f.data(), (ggml_bf16_t *) w->data, n); } else { memcpy(w->data, f.data(), n*4); }
    }
    ggml_cgraph * gf = ggml_new_graph_custom(cg, 4096, false);
    int sec[4] = { (int) D/4, (int) D/4, (int) D/4, (int) D/4 };
    ggml_tensor * inp = ggml_scale(cg, x0, 1.0f);
    auto norm = [&](ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) { return ggml_add(cg, ggml_mul(cg, ggml_norm(cg, x, 1e-6f), w), b); };
    for (auto & l : ls) {
        ggml_tensor * cur = norm(inp, l.ln1, l.ln1b);
        cur = ggml_add(cg, ggml_mul_mat(cg, l.qkv, cur), l.qkvb);
        ggml_tensor * q = ggml_view_3d(cg, cur, D, H, N, D*4, cur->nb[1], 0), * k = ggml_view_3d(cg, cur, D, H, N, D*4, cur->nb[1], E*4), * v = ggml_view_3d(cg, cur, D, H, N, D*4, cur->nb[1], 2*E*4);
        q = ggml_rope_multi(cg, q, pos, nullptr, D/2, sec, GGML_ROPE_TYPE_VISION, 32768, 10000, 1, 0, 1, 32, 1);
        k = ggml_rope_multi(cg, k, pos, nullptr, D/2, sec, GGML_ROPE_TYPE_VISION, 32768, 10000, 1, 0, 1, 32, 1);
        ggml_build_forward_expand(gf, q); ggml_build_forward_expand(gf, k); ggml_build_forward_expand(gf, v);
        q = ggml_permute(cg, q, 0, 2, 1, 3); k = ggml_permute(cg, k, 0, 2, 1, 3);
        const float ks = 1.0f/sqrtf((float) D);
        if (fa) {
            v = ggml_permute(cg, v, 0, 2, 1, 3);
            cur = ggml_flash_attn_ext(cg, q, ggml_cast(cg, k, GGML_TYPE_F16), ggml_cast(cg, v, GGML_TYPE_F16), nullptr, ks, 0.0f, 0.0f);
            ggml_prec_set_acc(cur, GGML_PREC_F32);
            cur = ggml_reshape_2d(cg, cur, E, N);
        } else {
            v = ggml_cont(cg, ggml_permute(cg, v, 1, 2, 0, 3));
            ggml_tensor * kq = ggml_soft_max_ext(cg, ggml_mul_mat(cg, k, q), nullptr, ks, 0.0f);
            cur = ggml_cont_2d(cg, ggml_permute(cg, ggml_mul_mat(cg, v, kq), 0, 2, 1, 3), E, N);
        }
        cur = ggml_add(cg, ggml_mul_mat(cg, l.o, cur), l.ob);
        cur = ggml_add(cg, cur, inp);
        inp = cur;
        cur = norm(cur, l.ln2, l.ln2b);
        cur = ggml_gelu(cg, ggml_add(cg, ggml_mul_mat(cg, l.up, cur), l.upb));
        cur = ggml_add(cg, ggml_mul_mat(cg, l.down, cur), l.downb);
        inp = ggml_add(cg, inp, cur);
    }
    ggml_build_forward_expand(gf, inp);
    ggml_gallocr_t al = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    if (!ggml_gallocr_alloc_graph(al, gf)) { return 1; }
    double best = 1e9;
    for (int r = 0; r < R; r++) { const double t = now(); ggml_backend_graph_compute(be, gf); best = std::min(best, now() - t); }
    const double mm = 2.0*N*(E*3*E + E*E + 2*E*F), at = 2.0*2*(double) N*N*D*H;
    printf("%d threads, %d patches, %s: %.1f ms a layer, %.0f GFLOPS over the products (%.1f G in matrices, %.1f G in the attention); 27 layers %.1f s\n", nth, N, fa ? "flash attention" : "products and soft max", 1e3*best/L, (mm + at)/1e9/(best/L), mm/1e9, at/1e9, 27*best/L);
    return 0;
}
