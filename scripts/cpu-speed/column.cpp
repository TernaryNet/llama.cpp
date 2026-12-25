// column.cpp: one column (a generated token) by float weights: the time of MUL_MAT for matrices of the shapes that models have
//   Build: g++ -std=c++17 -O2 -I<tree>/ggml/include column.cpp -o column -L<build>/bin -Wl,-rpath,<build>/bin -lggml -lggml-cpu -lggml-base
//   Run:   ./column <threads, as 1,4,8>
// Prints the microseconds a matrix, the least of the rounds, and the bits of the last output as one number (the sum), for comparing two libraries. Many matrices one after the other come from memory, as in a model; one matrix
// again and again stays in the caches.
#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

struct shape { ggml_type type; int64_t k, m; int n; int rounds; };

static double run(const shape & s, int n_threads, double & sum) {
    const size_t row = ggml_row_size(s.type, s.k);
    ggml_init_params ip = { (size_t) s.n*(row*s.m + s.m*sizeof(float) + 1024) + s.k*sizeof(float) + (1 << 22), nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float> f((size_t) (s.k*s.m));
    for (float & v : f) { v = u(rng); }
    ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, s.k);
    for (int64_t i = 0; i < s.k; i++) { ((float *) x->data)[i] = u(rng); }
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 2*s.n + 16, false);
    ggml_tensor * last = nullptr;
    for (int i = 0; i < s.n; i++) {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, s.type, s.k, s.m);
        switch (s.type) {
            case GGML_TYPE_F16:  ggml_fp32_to_fp16_row(f.data(), (ggml_fp16_t *) w->data, (int64_t) f.size()); break;
            case GGML_TYPE_BF16: ggml_fp32_to_bf16_row(f.data(), (ggml_bf16_t *) w->data, (int64_t) f.size()); break;
            default:             memcpy(w->data, f.data(), f.size()*sizeof(float)); break;
        }
        ggml_build_forward_expand(gf, last = ggml_mul_mat(ctx, w, x));
    }
    ggml_threadpool_params tp = ggml_threadpool_params_default(n_threads);
    ggml_threadpool * pool = ggml_threadpool_new(&tp);
    ggml_cplan plan = ggml_graph_plan(gf, n_threads, pool);
    std::vector<uint8_t> work(plan.work_size + 64);
    plan.work_data = work.data();
    double best = 1e30;
    for (int r = 0; r <= s.rounds; r++) {
        const auto a = std::chrono::steady_clock::now();
        ggml_graph_compute(gf, &plan);
        const auto b = std::chrono::steady_clock::now();
        if (r > 0) { best = std::min(best, std::chrono::duration<double, std::micro>(b - a).count()/s.n); }
    }
    sum = 0;
    for (int64_t i = 0; i < s.m; i++) { sum += ((const float *) last->data)[i]; }
    ggml_threadpool_free(pool);
    ggml_free(ctx);
    return best;
}

int main(int argc, char ** argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s <threads, as 1,4,8>\n", argv[0]); return 2; }
    ggml_cpu_init();
    const shape shapes[] = {
        // routers, 60 to 100 MB of them: from memory or the third-level cache
        { GGML_TYPE_F16,  2048,  256, 120, 12 }, { GGML_TYPE_F32,  2048,  256,  60, 12 }, { GGML_TYPE_BF16, 2048,  256, 120, 12 },
        // a large matrix, 340 MB: its rows come from a counter
        { GGML_TYPE_F16,  2048, 2048,  40,  5 },
        // small ones: 130 MB, then in the caches
        { GGML_TYPE_F32,  2048,   32, 500, 12 }, { GGML_TYPE_F32,  2048,    8, 2000, 12 }, { GGML_TYPE_BF16, 512, 64, 2000, 12 },
        { GGML_TYPE_F32,   512,  512,   1, 3000 }, { GGML_TYPE_F32,   32,   32,   1, 3000 }, { GGML_TYPE_BF16, 2048, 4, 1, 3000 },
    };
    for (const shape & s : shapes) {
        for (const char * p = argv[1]; *p; ) {
            char * end = nullptr;
            const int n_threads = (int) strtol(p, &end, 10);
            if (end == p || n_threads < 1) { fprintf(stderr, "threads: numbers separated by ','\n"); return 2; }
            p = *end == ',' ? end + 1 : end;
            double sum = 0;
            const double t = run(s, n_threads, sum);
            printf("%s %lldx%lld x%d %d %.3f %.9g\n", ggml_type_name(s.type), (long long) s.k, (long long) s.m, s.n, n_threads, t, sum);
            fflush(stdout);
        }
    }
    return 0;
}
