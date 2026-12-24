// upstream_repack: products with weights of upstream's types in the CPU_REPACK buffer against the reference kernels
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be, 3);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(be));
    auto fn = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    ggml_backend_buffer_type_t repack = nullptr;
    for (ggml_backend_buffer_type_t * b = fn(ggml_backend_get_device(be)); b && *b; ++b) {
        if (strcmp(ggml_backend_buft_name(*b), "CPU_REPACK") == 0) {
            repack = *b;
        }
    }
    const int64_t K = 512, M = 96;
    std::mt19937 rng(1);
    std::normal_distribution<float> nd;
    int bad = 0, n_repacked = 0;
    for (ggml_type type : { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q2_K, GGML_TYPE_IQ4_NL }) {
        std::vector<float> wf(K*M);
        for (auto & x : wf) {
            x = nd(rng);
        }
        ggml_init_params ip = { 32*ggml_tensor_overhead() + 2*ggml_graph_overhead(), nullptr, true };
        std::vector<uint8_t> d(ggml_row_size(type, K)*M);
        ggml_quantize_chunk(type, wf.data(), d.data(), 0, M, K, nullptr);
        ggml_context * cw = ggml_init(ip), * cp = ggml_init(ip);
        ggml_tensor * wr = ggml_new_tensor_2d(cw, type, K, M), * wp = ggml_new_tensor_2d(cp, type, K, M);
        ggml_backend_buffer_t br = ggml_backend_alloc_ctx_tensors_from_buft(cw, repack), bp = ggml_backend_alloc_ctx_tensors(cp, be);
        // (a type that this processor does not repack must not be set there)
        const bool repacked = wr->extra != nullptr;
        if (repacked) {
            ggml_backend_tensor_set(wr, d.data(), 0, d.size());
        }
        ggml_backend_tensor_set(wp, d.data(), 0, d.size());
        n_repacked += repacked;
        for (int64_t n : { 1, 4, 7, 32 }) {
            std::vector<float> out[2];
            std::vector<float> xf(K*n);
            for (auto & x : xf) {
                x = nd(rng);
            }
            for (int k = 0; k < (repacked ? 2 : 0); k++) {
                ggml_context * cg = ggml_init(ip);
                ggml_tensor * x = ggml_new_tensor_2d(cg, GGML_TYPE_F32, K, n);
                ggml_tensor * y = ggml_mul_mat(cg, k == 0 ? wr : wp, x);
                ggml_cgraph * gf = ggml_new_graph(cg);
                ggml_build_forward_expand(gf, y);
                ggml_backend_buffer_t bg = ggml_backend_alloc_ctx_tensors(cg, be);
                memcpy(x->data, xf.data(), ggml_nbytes(x));
                ggml_backend_cpu_set_use_ref(be, k == 1);
                ggml_backend_graph_compute(be, gf);
                ggml_backend_cpu_set_use_ref(be, false);
                out[k].assign((float *) y->data, (float *) y->data + M*n);
                ggml_backend_buffer_free(bg);
                ggml_free(cg);
            }
            double e = 0, s = 0;
            for (size_t i = 0; i < out[0].size(); i++) {
                e += (out[0][i] - out[1][i])*(double) (out[0][i] - out[1][i]);
                s += (double) out[1][i]*out[1][i];
            }
            const bool ok = !repacked || e <= 1e-9*s;
            bad += !ok;
            if (repacked) {
                printf("%-8s %2d columns: %s, nmse %.1e\n", ggml_type_name(type), (int) n, ok ? "ok" : "FAIL", s > 0 ? e/s : -1.0);
            }
        }
        ggml_backend_buffer_free(br);
        ggml_backend_buffer_free(bp);
        ggml_free(cw);
        ggml_free(cp);
    }
    ggml_backend_free(be);
    printf("%d types repacked, %d products wrong\n", n_repacked, bad);
    return bad != 0;
}
