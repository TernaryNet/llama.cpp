// products <threads>: MUL_MAT with repacked weights [2048, 2048] of random bytes and 1 and 512 columns: the least time of the runs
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

#if !defined(TYPES)
#define TYPES GGML_TYPE_T3_2, GGML_TYPE_T3_3, GGML_TYPE_U27_1, GGML_TYPE_U81_1, GGML_TYPE_P5_1
#endif

int main(int argc, char ** argv) {
    const int n_threads = argc > 1 ? atoi(argv[1]) : 4;
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be, n_threads);
    // (without a pool of its own the backend makes new threads for each graph)
    ggml_threadpool_params tp = ggml_threadpool_params_default(n_threads);
    ggml_threadpool_t pool = ggml_threadpool_new(&tp);
    ggml_backend_cpu_set_threadpool(be, pool);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(be));
    auto fn = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    ggml_backend_buffer_type_t repack = nullptr;
    for (ggml_backend_buffer_type_t * b = fn ? fn(ggml_backend_get_device(be)) : nullptr; b && *b; ++b) {
        if (strcmp(ggml_backend_buft_name(*b), "CPU_REPACK") == 0) {
            repack = *b;
        }
    }
    const int64_t K = 2048, M = 2048;
    for (ggml_type type : { TYPES }) {
        ggml_init_params ip = { 16*ggml_tensor_overhead() + 2*ggml_graph_overhead(), nullptr, true };
        ggml_context * cw = ggml_init(ip);
        ggml_tensor * w = ggml_new_tensor_2d(cw, type, K, M);
        ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors_from_buft(cw, repack ? repack : ggml_backend_cpu_buffer_type());
        std::mt19937 rng(1);
        std::vector<uint8_t> d(ggml_nbytes(w));
        for (auto & x : d) {
            x = (uint8_t) (rng() % 243);
        }
        // small scales, whatever the block's layout is
        const size_t ts = ggml_type_size(type);
        for (size_t o = 0; o + ts <= d.size(); o += ts) {
            const ggml_fp16_t s = ggml_fp32_to_fp16(0.002f + (rng() % 1000)*2.8e-5f);
            memcpy(&d[o], &s, 2);
            memcpy(&d[o + ts - 2], &s, 2);
        }
        ggml_backend_tensor_set(w, d.data(), 0, d.size());
        for (int64_t n : { 1, 512 }) {
            ggml_context * cg = ggml_init(ip);
            ggml_tensor * x = ggml_new_tensor_2d(cg, GGML_TYPE_F32, K, n);
            ggml_tensor * y = ggml_mul_mat(cg, w, x);
            ggml_cgraph * gf = ggml_new_graph(cg);
            ggml_build_forward_expand(gf, y);
            ggml_backend_buffer_t bg = ggml_backend_alloc_ctx_tensors(cg, be);
            for (int64_t i = 0; i < K*n; i++) {
                ((float *) x->data)[i] = (float) (rng() % 2001)*0.001f - 1.0f;
            }
            double best = 1e30, sum = 0.0;
            while (sum < 1.0) {
                const auto t0 = std::chrono::steady_clock::now();
                ggml_backend_graph_compute(be, gf);
                const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                best = std::min(best, t);
                sum += t;
            }
            printf("%-6s %3d columns, %d threads: %9.1f us%s\n", ggml_type_name(type), (int) n, n_threads, 1e6*best, w->extra ? "" : " (not repacked)");
            ggml_backend_buffer_free(bg);
            ggml_free(cg);
        }
        ggml_backend_buffer_free(bw);
        ggml_free(cw);
    }
    ggml_backend_free(be);
    ggml_threadpool_free(pool);
    return 0;
}
