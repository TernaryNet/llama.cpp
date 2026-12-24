// The product of an F32 matrix with short rows by many columns, in a graph of its own: w {length, rows} by x {length, 24, tokens}.
// A build with -DBENCH_PARTS=short compiles this file into the CPU backend.
//
// Printed: microseconds a node, the least of many runs, and a hash of the output.

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

void bench_parts(const char * label);

namespace {

int n_cpus() {
#if defined(__linux__)
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        return CPU_COUNT(&set);
    }
#endif
    return std::max(1, (int) std::thread::hardware_concurrency());
}

double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void time_product(const char * label, const int nth, const int len, const int rows, const int tokens) {
    ggml_init_params ip = { (size_t) 16*1024*1024 + sizeof(float)*((size_t) len*rows + (size_t) (len + rows)*24*tokens), nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, len, rows);
    ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, len, 24, tokens);
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    std::mt19937 rng(1);
    for (ggml_tensor * t : { w, x }) {
        for (int64_t i = 0; i < ggml_nelements(t); i++) {
            ((float *) t->data)[i] = (float) (int32_t) rng()*4e-10f;
        }
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_cplan plan = ggml_graph_plan(gf, nth, nullptr);
    std::vector<uint8_t> work(plan.work_size);
    plan.work_data = work.data();

    double best = 1e30;
    const double t_end = now_us() + 60e3;
    for (int r = 0; r < 5 || now_us() < t_end; r++) {
        const double t0 = now_us();
        ggml_graph_compute(gf, &plan);
        best = std::min(best, now_us() - t0);
    }
    uint32_t hash = 2166136261u;
    const uint8_t * p = (const uint8_t *) y->data;
    for (size_t i = 0; i < ggml_nbytes(y); i++) {
        hash = (hash ^ p[i])*16777619u;
    }
    printf("SHORT %s thr=%d len=%d rows=%d tok=%d %.2f us hash=%08x\n", label, nth, len, rows, tokens, best, hash);
    fflush(stdout);
    ggml_free(ctx);
}

} // namespace

void bench_parts(const char * label) {
    ggml_cpu_init();
    const int all = n_cpus();
    std::vector<int> threads = { 1 };
    if (all > 2) {
        threads.push_back(2);
    }
    if (all > 1) {
        threads.push_back(all);
    }
    for (int nth : threads) {
        for (int tokens : { 1, 2, 3, 4, 6, 8, 16, 32, 128, 512 }) {
            time_product(label, nth, 16, 1025, tokens);
        }
        for (int len : { 4, 8, 32, 64 }) {
            time_product(label, nth, len, 1025, 8);
        }
        for (int rows : { 1024, 64, 256 }) {
            time_product(label, nth, 16, rows, 8);
        }
    }
}
