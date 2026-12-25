// mix.cpp: the hyper-connection chain of T-Qwen4 (src/models/qwen4exp.cpp, build_hc_mix and build_hc_combine) by itself, without a model: RMS_NORM and MUL, the product with the low-rank weights, SILU, signs and
// a Hadamard transform (the model's file has them for the second weights), the product that gives the gates, the gated sum of the four streams, and the block's output added to the streams. Needs mix.patch. Six
// forms in turns, whether they give the same bits, and whether the step was taken:
//   as it is; "two": the nodes from RMS_NORM to DSV4_HC_PRE in one step, all tokens up to the SILU, then all from there on; "one": the same step, a block of tokens after the other from the streams to the sums;
//   "place": the streams' sums in the place of the old streams, alone and with either form of the step
//   Build: g++ -std=c++17 -O2 -I<tree>/ggml/include mix.cpp -o mix -L<build>/bin -Wl,-rpath,<build>/bin -lggml -lggml-cpu -lggml-base
//   Run:   ./mix <threads> [tokens (512)] [half-layers (8)] [rounds (24)]
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

extern "C" int ggml_cpu_mix_step, ggml_mix_inplace;

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static const int64_t E = 2048, HC = 4, LR = 256;

struct chain {
    ggml_context * ctx;
    ggml_cgraph  * gf;
    ggml_gallocr_t alloc;
    ggml_tensor  * out;
};

static chain build(const std::vector<ggml_tensor *> & down, const std::vector<ggml_tensor *> & up, const std::vector<ggml_tensor *> & gam, ggml_tensor * x0, ggml_tensor * signs, ggml_tensor * turn, int in_place) {
    const int64_t T = x0->ne[2];
    chain c;
    ggml_init_params ip = { 4096*ggml_tensor_overhead() + 2*ggml_graph_overhead(), nullptr, true };
    ggml_context * cg = c.ctx = ggml_init(ip);
    c.gf = ggml_new_graph(cg);
    ggml_tensor * x = ggml_scale(cg, x0, 1.0f);
    for (size_t l = 0; l < down.size(); l++) {
        ggml_tensor * f    = ggml_reshape_2d(cg, ggml_mul(cg, ggml_rms_norm(cg, x, 1e-6f), gam[l]), HC*E, T);
        ggml_tensor * li   = ggml_scale(cg, ggml_mul_mat(cg, down[l], f), 0.25f);
        ggml_tensor * lo   = ggml_silu(cg, ggml_view_2d(cg, li, LR, T, li->nb[1], 0));
        ggml_tensor * inj  = ggml_view_2d(cg, li, HC, T, li->nb[1], LR*sizeof(float));
        ggml_tensor * h    = ggml_mul_mat(cg, turn, ggml_reshape_2d(cg, ggml_mul(cg, lo, signs), LR, T));
        ggml_mul_mat_set_hint(h, GGML_HINT_SRC0_IS_HADAMARD);
        ggml_tensor * gate = ggml_mul_mat(cg, up[l], ggml_reshape_2d(cg, h, LR, T));
        ggml_tensor * b    = ggml_dsv4_hc_pre_gated(cg, ggml_reshape_3d(cg, f, E, HC, T), ggml_reshape_3d(cg, gate, E, HC, T), 0.25f);
        // (the layer's block would be here)
        b = ggml_scale(cg, b, 1.0f);
        x = ggml_dsv4_hc_post(cg, b, x, ggml_scale(cg, ggml_sigmoid(cg, inj), 2.0f), nullptr);
    }
    c.out = x;
    ggml_build_forward_expand(c.gf, x);
    ggml_mix_inplace = in_place;
    c.alloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    if (!ggml_gallocr_alloc_graph(c.alloc, c.gf)) { fprintf(stderr, "no memory\n"); exit(1); }
    return c;
}

int main(int argc, char ** argv) {
    const int nth = argc > 1 ? atoi(argv[1]) : 8, T = argc > 2 ? atoi(argv[2]) : 512, L = argc > 3 ? atoi(argv[3]) : 8, R = argc > 4 ? atoi(argv[4]) : 24;
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be, nth);
    ggml_threadpool_params tp = ggml_threadpool_params_default(nth);
    ggml_backend_cpu_set_threadpool(be, ggml_threadpool_new(&tp));
    auto fn = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(ggml_backend_get_device(be)), "ggml_backend_dev_get_extra_bufts");
    ggml_backend_buffer_type_t repack = nullptr;
    for (ggml_backend_buffer_type_t * b = fn ? fn(ggml_backend_get_device(be)) : nullptr; b && *b; ++b) {
        if (strcmp(ggml_backend_buft_name(*b), "CPU_REPACK") == 0) { repack = *b; }
    }
    if (repack == nullptr) { printf("no repack\n"); return 1; }

    ggml_init_params ip = { 256*ggml_tensor_overhead(), nullptr, true };
    ggml_context * cw = ggml_init(ip), * cn = ggml_init(ip);
    std::vector<ggml_tensor *> down, up, gam;
    for (int l = 0; l < L; l++) {
        down.push_back(ggml_new_tensor_2d(cw, GGML_TYPE_U27_1, HC*E, LR + HC));
        up  .push_back(ggml_new_tensor_2d(cw, GGML_TYPE_U27_1, LR, HC*E));
        gam .push_back(ggml_new_tensor_2d(cn, GGML_TYPE_F32, E, HC));
    }
    ggml_tensor * x0 = ggml_new_tensor_3d(cn, GGML_TYPE_F32, E, HC, T);
    ggml_tensor * signs = ggml_new_tensor_1d(cn, GGML_TYPE_F32, LR), * turn = ggml_new_tensor_2d(cn, GGML_TYPE_F32, LR, LR);
    ggml_backend_alloc_ctx_tensors_from_buft(cw, repack);
    ggml_backend_alloc_ctx_tensors(cn, be);
    std::mt19937 rng(1);
    for (ggml_tensor * w = ggml_get_first_tensor(cw); w != nullptr; w = ggml_get_next_tensor(cw, w)) {
        // random codes, small scales
        std::vector<uint8_t> d(ggml_nbytes(w));
        for (auto & v : d) { v = (uint8_t) (rng() % 243); }
        const size_t ts = ggml_type_size(w->type);
        for (size_t o = 0; o + ts <= d.size(); o += ts) {
            const ggml_fp16_t s = ggml_fp32_to_fp16(0.0005f + (rng() % 1000)*2.8e-7f);
            memcpy(&d[o], &s, 2);
            memcpy(&d[o + ts - 2], &s, 2);
        }
        ggml_backend_tensor_set(w, d.data(), 0, d.size());
    }
    for (ggml_tensor * g : gam) { for (int64_t i = 0; i < ggml_nelements(g); i++) { ((float *) g->data)[i] = 0.5f + (rng() % 1000)*1e-3f; } }
    for (int64_t i = 0; i < ggml_nelements(x0); i++) { ((float *) x0->data)[i] = (float) (rng() % 2001)*0.001f - 1.0f; }

    for (int64_t i = 0; i < LR; i++) {
        ((float *) signs->data)[i] = rng() % 2 ? 1.0f : -1.0f;
        for (int64_t j = 0; j < LR; j++) { ((float *) turn->data)[i*LR + j] = (__builtin_popcountll(i & j) % 2 ? -1.0f : 1.0f)/16.0f; }
    }

    const chain c[2] = { build(down, up, gam, x0, signs, turn, 0), build(down, up, gam, x0, signs, turn, 1) };
    static const char * const NAME[] = { "as it is", "two", "one", "place", "place two", "place one" };
    std::vector<double> t[6], ratio[6];
    std::vector<float> y[6];
    int steps[6] = {};
    for (int r = -1; r < R; r++) {
        double took[6];
        for (int i = 0; i < 6; i++) {
            const int k = r % 2 ? 5 - i : i;
            ggml_cpu_mix_step = k % 3;
            const chain & g = c[k / 3];
            const int before = ggml_backend_cpu_n_fused(GGML_OP_DSV4_HC_PRE);
            const double a = now();
            ggml_backend_graph_compute(be, g.gf);
            took[k] = now() - a;
            steps[k] = ggml_backend_cpu_n_fused(GGML_OP_DSV4_HC_PRE) - before;
            if (y[k].empty()) { y[k].assign((const float *) g.out->data, (const float *) g.out->data + ggml_nelements(g.out)); }
        }
        for (int k = 0; k < 6 && r >= 0; k++) { t[k].push_back(took[k]); ratio[k].push_back(took[0]/took[k]); }
    }
    printf("%d threads, %d tokens:", nth, T);
    for (int k = 0; k < 6; k++) {
        std::sort(t[k].begin(), t[k].end());
        std::sort(ratio[k].begin(), ratio[k].end());
        printf("  %s %.0f", NAME[k], 1e6*t[k][R/2]/L);
        if (k > 0) { printf(" (%.3f, %.3f %.3f%s)", ratio[k][R/2], ratio[k][R/4], ratio[k][3*R/4], y[k] == y[0] ? "" : ", OTHER BITS"); }
    }
    printf("  steps %d %d %d %d %d %d of %d\n", steps[0], steps[1], steps[2], steps[3], steps[4], steps[5], L);
    return 0;
}
