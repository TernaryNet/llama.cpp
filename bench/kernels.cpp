// kernels <threads> [least seconds a case]: the time of single operations at T-Qwen4's shapes, random contents: the least of the runs
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

static std::mt19937 rng(1);

static void fill_floats(ggml_tensor * t, float a, float b) {
    float * d = (float *) t->data;
    for (int64_t i = 0; i < ggml_nelements(t); i++) {
        d[i] = a + (b - a)*(float) (rng() % 4096)/4096.0f;
    }
}

int main(int argc, char ** argv) {
    const int n_threads = argc > 1 ? atoi(argv[1]) : 1;
    const double least  = argc > 2 ? atof(argv[2]) : 0.5;
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be, n_threads);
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
    auto time = [&](const std::string & name, ggml_cgraph * gf) {
        double best = 1e30, sum = 0.0;
        while (sum < least) {
            const auto t0 = std::chrono::steady_clock::now();
            ggml_backend_graph_compute(be, gf);
            const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            best = std::min(best, t);
            sum += t;
        }
        printf("%-28s %2d %10.1f us\n", name.c_str(), n_threads, 1e6*best);
        fflush(stdout);
    };
    // products: K weights a row, M rows, A matrices of which each token takes 8 (0: one matrix, MUL_MAT)
    struct product { ggml_type type; int64_t K, M, A; };
    for (const product & p : { product{ GGML_TYPE_T3_2, 2048, 2048, 0 }, product{ GGML_TYPE_T3_3, 2048, 2048, 0 }, product{ GGML_TYPE_U27_1, 2048, 2048, 0 }, product{ GGML_TYPE_U81_1, 2048, 2048, 0 },
                               product{ GGML_TYPE_P5_1, 2048, 2048, 0 }, product{ GGML_TYPE_Q8_0, 2048, 2048, 0 }, product{ GGML_TYPE_F16, 2048, 256, 0 }, product{ GGML_TYPE_T3_2, 2048, 512, 64 } }) {
        ggml_init_params ip = { 16*ggml_tensor_overhead() + 2*ggml_graph_overhead(), nullptr, true };
        ggml_context * cw = ggml_init(ip);
        ggml_tensor * w = p.A ? ggml_new_tensor_3d(cw, p.type, p.K, p.M, p.A) : ggml_new_tensor_2d(cw, p.type, p.K, p.M);
        const bool fl = p.type == GGML_TYPE_F16;
        ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors_from_buft(cw, repack && !fl ? repack : ggml_backend_cpu_buffer_type());
        if (repack && !fl && w->extra == nullptr) {
            // this build has no packed form of the type, and the loader would not have put it there
            ggml_backend_buffer_free(bw);
            ggml_free(cw);
            continue;
        }
        std::vector<uint8_t> d(ggml_nbytes(w));
        if (fl) {
            for (size_t i = 0; i < d.size()/2; i++) {
                const ggml_fp16_t s = ggml_fp32_to_fp16((float) (rng() % 2001)*0.001f - 1.0f);
                memcpy(&d[2*i], &s, 2);
            }
        } else {
            for (auto & x : d) {
                x = (uint8_t) (rng() % 243);
            }
            const size_t ts = ggml_type_size(p.type);
            for (size_t o = 0; o + ts <= d.size(); o += ts) {
                const ggml_fp16_t s = ggml_fp32_to_fp16(0.002f + (rng() % 1000)*2.8e-5f);
                memcpy(&d[o], &s, 2);
                memcpy(&d[o + ts - 2], &s, 2);
            }
        }
        ggml_backend_tensor_set(w, d.data(), 0, d.size());
        for (int64_t n : { 1, 512 }) {
            ggml_context * cg = ggml_init(ip);
            ggml_tensor * x;
            ggml_tensor * ids = nullptr;
            ggml_tensor * y;
            if (p.A) {
                x   = ggml_new_tensor_3d(cg, GGML_TYPE_F32, p.K, 1, n);
                ids = ggml_new_tensor_2d(cg, GGML_TYPE_I32, 8, n);
                y   = ggml_mul_mat_id(cg, w, x, ids);
            } else {
                x = ggml_new_tensor_2d(cg, GGML_TYPE_F32, p.K, n);
                y = ggml_mul_mat(cg, w, x);
            }
            ggml_cgraph * gf = ggml_new_graph(cg);
            ggml_build_forward_expand(gf, y);
            ggml_backend_buffer_t bg = ggml_backend_alloc_ctx_tensors(cg, be);
            fill_floats(x, -1.0f, 1.0f);
            for (int64_t i = 0; ids && i < 8*n; i++) {
                // eight different ones
                ((int32_t *) ids->data)[i] = (int32_t) ((i % 8)*(p.A/8) + rng() % (p.A/8));
            }
            time(std::string(ggml_type_name(p.type)) + (p.A ? " experts" : "") + (n == 1 ? " 1" : " 512") + (w->extra || fl ? "" : " (not repacked)"), gf);
            ggml_backend_buffer_free(bg);
            ggml_free(cg);
        }
        ggml_backend_buffer_free(bw);
        ggml_free(cw);
    }
    // the delta net: heads of 128, 16 of them with two values each
    for (int64_t n : { 1, 512 }) {
        ggml_init_params ip = { 16*ggml_tensor_overhead() + 2*ggml_graph_overhead(), nullptr, true };
        ggml_context * cg = ggml_init(ip);
        ggml_tensor * q = ggml_new_tensor_4d(cg, GGML_TYPE_F32, 128, 16, n, 1);
        ggml_tensor * k = ggml_new_tensor_4d(cg, GGML_TYPE_F32, 128, 16, n, 1);
        ggml_tensor * v = ggml_new_tensor_4d(cg, GGML_TYPE_F32, 128, 32, n, 1);
        ggml_tensor * g = ggml_new_tensor_4d(cg, GGML_TYPE_F32, 1, 32, n, 1);
        ggml_tensor * b = ggml_new_tensor_4d(cg, GGML_TYPE_F32, 1, 32, n, 1);
        ggml_tensor * s = ggml_new_tensor_4d(cg, GGML_TYPE_F32, 128, 128, 32, 1);
        ggml_tensor * y = ggml_gated_delta_net_ext(cg, q, k, v, g, b, s, nullptr, nullptr, nullptr, nullptr, false);
        ggml_cgraph * gf = ggml_new_graph(cg);
        ggml_build_forward_expand(gf, y);
        ggml_backend_buffer_t bg = ggml_backend_alloc_ctx_tensors(cg, be);
        fill_floats(q, -0.1f, 0.1f); fill_floats(k, -0.1f, 0.1f); fill_floats(v, -1.0f, 1.0f); fill_floats(g, -2.0f, -1e-3f); fill_floats(b, 0.0f, 1.0f); fill_floats(s, -1.0f, 1.0f);
        time(std::string("delta net") + (n == 1 ? " 1" : " 512"), gf);
        ggml_backend_buffer_free(bg);
        ggml_free(cg);
    }
    ggml_backend_free(be);
    ggml_threadpool_free(pool);
    return 0;
}
