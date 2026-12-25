// floats <threads> [rounds]: products with float weights in the shapes of T-Qwen4's vision encoder and of its routers, with other sizes of a job of the float driver (floats.patch), in turns: GFLOPS
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern int64_t mmf_stretch, mmf_most_rows, mmf_most_cols, mmf_job_rows, mmf_job_cols;

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct sizes { const char * name; int64_t stretch, rows, cols, jr, jc; };
static const sizes S[] = {
    { "as it is",        3072, 256 << 10, 256 << 10, 64, 72 },
    { "rows 48 cols 48", 3072, 144 << 10, 144 << 10, 48, 48 },
    { "rows 32 cols 48", 3072,  96 << 10, 144 << 10, 32, 48 },
    { "rows 48 cols 36", 3072, 144 << 10, 108 << 10, 48, 36 },
    { "rows 32 cols 36", 3072,  96 << 10, 108 << 10, 32, 36 },
    { "rows 32 cols 24", 3072,  96 << 10,  72 << 10, 32, 24 },
    { "2 KB, 48 x 72",   2048, 128 << 10, 192 << 10, 48, 72 },
    { "4 KB, 32 x 36",   4096, 128 << 10, 144 << 10, 32, 36 },
    { "4.6 KB, 32 x 24", 4608, 144 << 10, 108 << 10, 32, 24 },
};

int main(int argc, char ** argv) {
    const int nth = argc > 1 ? atoi(argv[1]) : 4, R = argc > 2 ? atoi(argv[2]) : 7;
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be, nth);
    ggml_threadpool_params tp = ggml_threadpool_params_default(nth);
    ggml_backend_cpu_set_threadpool(be, ggml_threadpool_new(&tp));
    struct shape { const char * name; ggml_type type; int64_t k, m, n; };
    const shape P[] = { { "qkv", GGML_TYPE_BF16, 1152, 3456, 1200 }, { "up", GGML_TYPE_BF16, 1152, 4304, 1200 }, { "down", GGML_TYPE_BF16, 4304, 1152, 1200 }, { "router", GGML_TYPE_F16, 2048, 256, 512 }, { "f32", GGML_TYPE_F32, 1024, 2048, 256 } };
    constexpr int NS = sizeof(S)/sizeof(S[0]);
    for (const shape & p : P) {
        ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * c = ggml_init(ip);
        ggml_tensor * w = ggml_new_tensor_2d(c, p.type, p.k, p.m), * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, p.k, p.n), * y = ggml_mul_mat(c, w, x);
        ggml_cgraph * gf = ggml_new_graph(c);
        ggml_build_forward_expand(gf, y);
        ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(c, be);
        uint32_t v = 1;
        std::vector<float> f(p.k*p.m);
        for (float & a : f) { v = v*1664525u + 1013904223u; a = ((int32_t) v)*1.5e-11f; }
        if (p.type == GGML_TYPE_BF16) { ggml_fp32_to_bf16_row(f.data(), (ggml_bf16_t *) w->data, f.size()); } else if (p.type == GGML_TYPE_F16) { ggml_fp32_to_fp16_row(f.data(), (ggml_fp16_t *) w->data, f.size()); } else { memcpy(w->data, f.data(), f.size()*4); }
        for (int64_t i = 0; i < p.k*p.n; i++) { v = v*1664525u + 1013904223u; ((float *) x->data)[i] = ((int32_t) v)*4.6566e-10f; }
        std::vector<double> t[NS];
        std::vector<float> one;
        bool same = true;
        for (int r = -1; r < R; r++) {
            for (int i = 0; i < NS; i++) {
                const int s = r % 2 ? NS - 1 - i : i;
                mmf_stretch = S[s].stretch; mmf_most_rows = S[s].rows; mmf_most_cols = S[s].cols; mmf_job_rows = S[s].jr; mmf_job_cols = S[s].jc;
                const double a = now();
                ggml_backend_graph_compute(be, gf);
                if (r >= 0) { t[s].push_back(now() - a); }
                if (one.empty()) { one.assign((const float *) y->data, (const float *) y->data + ggml_nelements(y)); }
                same = same && memcmp(one.data(), y->data, one.size()*sizeof(float)) == 0;
            }
        }
        printf("%-6s %4d x %4d x %4d, %2d threads, GFLOPS:", p.name, (int) p.k, (int) p.m, (int) p.n, nth);
        for (int s = 0; s < NS; s++) { std::sort(t[s].begin(), t[s].end()); printf("  %s %.1f", S[s].name, 2e-9*p.k*p.m*p.n/t[s][R/2]); }
        printf("  %s\n", same ? "" : "OTHER BITS");
        ggml_backend_buffer_free(b);
        ggml_free(c);
    }
    return 0;
}
