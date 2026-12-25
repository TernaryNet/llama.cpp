// delta.cpp: the time of GATED_DELTA_NET by itself, 32 heads of 128 (T-Qwen4), in nanoseconds and clock cycles for a row of the state and a token
//   Build: g++ -std=c++17 -O2 -I<tree>/ggml/include delta.cpp -o delta -L<build>/bin -Wl,-rpath,<build>/bin -lggml -lggml-cpu -lggml-base
//   Run:   ./delta <threads, as 1,8>       GLIBC_TUNABLES=glibc.malloc.hugetlb=1 ./delta ... : with huge pages, where the system gives them
// "near": 32 tokens at a time, one node again and again, all of it in the caches of the core or close to them; "far": 512 tokens, four nodes one after the other with inputs of their own, from memory as in a model
#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// the core's clock, in GHz: additions that wait for each other, one a cycle
static double clock_ghz() {
    double best = 0;
#if defined(__x86_64__)
    for (int r = 0; r < 5; r++) {
        unsigned long x = 1, n = 100000000ul;
        const double t = now();
        __asm__ volatile("1: add %0, %0\n add %0, %0\n add %0, %0\n add %0, %0\n add %0, %0\n add %0, %0\n add %0, %0\n add %0, %0\n sub $8, %1\n jnz 1b" : "+r"(x), "+r"(n));
        best = std::max(best, 0.1/(now() - t));
    }
#endif
    return best;
}

int main(int argc, char ** argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s <threads, as 1,8>\n", argv[0]); return 2; }
    ggml_cpu_init();
    const double ghz = clock_ghz();
    printf("one core alone: %.2f GHz\n", ghz);
    const int64_t S = 128, H = 32;
    for (int far = 0; far < 2; far++) {
        const int64_t T = far ? 512 : 32;
        const int N = far ? 4 : 1, rounds = far ? 6 : 60;
        ggml_init_params ip = { (size_t) N*(size_t) ((4*S*H*T + 2*S*S*H + 4*H*T)*4 + (1 << 20)) + (1 << 24), nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        std::mt19937 rng(1);
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        const auto fill = [&](int64_t a, int64_t b, int64_t c, float lo, float hi) {
            ggml_tensor * t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, a, b, c, 1);
            for (int64_t i = 0; i < ggml_nelements(t); i++) { ((float *) t->data)[i] = lo + (hi - lo)*u(rng); }
            return t;
        };
        ggml_cgraph * gf = ggml_new_graph(ctx);
        for (int i = 0; i < N; i++) {
            ggml_tensor * q = fill(S, H, T, -.1f, .1f), * k = fill(S, H, T, -.1f, .1f), * v = fill(S, H, T, -1, 1), * g = fill(1, H, T, -.2f, -.01f), * b = fill(1, H, T, 0, 1), * s = fill(S, S, H, -.1f, .1f);
            ggml_build_forward_expand(gf, ggml_gated_delta_net_ext(ctx, q, k, v, g, b, s, nullptr, nullptr, nullptr, nullptr, false));
        }
        for (const char * p = argv[1]; *p; ) {
            char * end = nullptr;
            const int n_threads = (int) strtol(p, &end, 10);
            if (end == p || n_threads < 1) { fprintf(stderr, "threads: numbers separated by ','\n"); return 2; }
            p = *end == ',' ? end + 1 : end;
            ggml_threadpool_params tp = ggml_threadpool_params_default(n_threads);
            ggml_threadpool * pool = ggml_threadpool_new(&tp);
            ggml_cplan plan = ggml_graph_plan(gf, n_threads, pool);
            std::vector<uint8_t> work(plan.work_size + 64);
            plan.work_data = work.data();
            std::vector<double> ts;
            for (int r = 0; r <= rounds; r++) {
                const double t = now();
                ggml_graph_compute(gf, &plan);
                if (r > 0) { ts.push_back((now() - t)/N); }
            }
            std::sort(ts.begin(), ts.end());
            const double ns = 1e9*ts[0]*n_threads/(double) (S*H*T);
            printf("%s %3d threads: %9.1f us a node (middle %9.1f), %6.2f ns = %5.1f cycles of that clock for a row, a token and a thread\n", far ? "far " : "near", n_threads, 1e6*ts[0], 1e6*ts[ts.size()/2], ns, ns*ghz);
            fflush(stdout);
            ggml_threadpool_free(pool);
        }
        ggml_free(ctx);
    }
    return 0;
}
