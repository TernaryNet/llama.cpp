// Products of Q6_K weights in the repack buffer of the CPU backend, compared to the bit.
//
// The weights are blocks of random codes, scales and block scales; the block scales are powers of two, and every block of the
// activations holds whole numbers up to 127 with one of them 127 or -127, so that their quantization is exact. Then a kernel has one
// right answer: the integer sum of a block is exact, its product with the scales too, and what is left is the sum over the blocks in F32,
// one after the other, which the reference does as well. Fused or not makes no difference.
//
// The shapes: 1 to 17 columns (a tile takes 8 or 4 columns, the rest go one by one), 8 to 48 rows, several matrices of activations, 1 to
// 5 threads, blocks with all codes and scales at an end of their range. A row count that is no multiple of 8 has no repacked form.
// With block scales and activations of any size a sum is rounded. There the outputs of a column have to be the same bits with 1 column as
// with 2 to 17, and with every number of threads.
//
// What the test proves about the path: the weight in the repack buffer has to be taken by it. A build that has no form for Q6_K says so
// and skips; one for aarch64 with the dot product has to have it.

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include "../ggml/src/ggml-quants.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static ggml_backend_buffer_type_t find_repack_buft() {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    auto fn = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    if (fn == nullptr) {
        return nullptr;
    }
    for (ggml_backend_buffer_type_t * b = fn(dev); b != nullptr && *b != nullptr; b++) {
        if (strcmp(ggml_backend_buft_name(*b), "CPU_REPACK") == 0) {
            return *b;
        }
    }
    return nullptr;
}

enum fill { RANDOM, LOWEST, HIGHEST, MIXED };  // the codes and scales: MIXED takes both ends at random

struct weights {
    int64_t K, M;
    std::vector<block_q6_K> blocks;
    std::vector<int32_t>    products;  // code times scale, row by row
    std::vector<float>      d;         // the block scales
};

static weights make_weights(int64_t K, int64_t M, fill how, std::mt19937 & rng) {
    weights w;
    w.K = K;
    w.M = M;
    const int64_t nb = K/QK_K;
    w.blocks.resize(M*nb);
    w.products.resize(M*K);
    w.d.resize(M*nb);
    for (int64_t b = 0; b < M*nb; b++) {
        block_q6_K & q = w.blocks[b];
        memset(&q, 0, sizeof(q));
        w.d[b] = std::ldexp((rng() & 1) != 0 ? 1.0f : -1.0f, -(int) (rng() % 9));
        q.d    = ggml_fp32_to_fp16(w.d[b]);
        for (int j = 0; j < QK_K/16; j++) {
            q.scales[j] = how == RANDOM ? (int8_t) (rng() & 0xFF) : how == LOWEST ? -128 : how == HIGHEST ? 127 : (rng() & 1) != 0 ? 127 : -128;
        }
        for (int i = 0; i < QK_K; i++) {
            const int c = how == RANDOM ? (int) (rng() & 63) : how == LOWEST ? 0 : how == HIGHEST ? 63 : (rng() & 1) != 0 ? 63 : 0;
            // the layout of a block: halves of 128 weights, four times 32 of them on top of each other
            const int h = i/128, k = i % 128;
            q.ql[64*h + k % 64] |= (uint8_t) ((c & 15) << (k < 64 ? 0 : 4));
            q.qh[32*h + k % 32] |= (uint8_t) ((c >> 4) << (2*(k/32)));
            w.products[b*QK_K + i] = (c - 32)*q.scales[i/16];
        }
    }
    return w;
}

struct counts {
    int run = 0, failed = 0;
};

static void run_case(ggml_backend_t backend, ggml_backend_buffer_type_t repack, const weights & w, int64_t N, int64_t N2, int threads, bool ends,
                     std::mt19937 & rng, counts & n) {
    const int64_t K = w.K, M = w.M, nb = K/QK_K;
    ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_context * ctx   = ggml_init(ip);
    ggml_tensor * tw = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q6_K, K, M);
    ggml_tensor * tx = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, N, N2);
    ggml_tensor * ty = ggml_mul_mat(ctx, tw, tx);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, repack);
    ggml_backend_buffer_t buf   = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
    ggml_backend_tensor_set(tw, w.blocks.data(), 0, ggml_nbytes(tw));

    std::vector<float> x(K*N*N2);
    for (int64_t b = 0; b < nb*N*N2; b++) {
        for (int i = 0; i < QK_K; i++) {
            x[b*QK_K + i] = ends ? ((rng() & 1) != 0 ? 127.0f : -127.0f) : (float) ((int) (rng() % 255) - 127);
        }
        x[b*QK_K + rng() % QK_K] = (rng() & 1) != 0 ? 127.0f : -127.0f;
    }
    memcpy(tx->data, x.data(), ggml_nbytes(tx));
    // what the product does not write shows
    memset(ty->data, 0xFF, ggml_nbytes(ty));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, ty);
    ggml_backend_cpu_set_n_threads(backend, threads);
    const bool ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;

    int64_t bad = 0;
    for (int64_t c = 0; ok && c < N*N2; c++) {
        for (int64_t r = 0; r < M; r++) {
            float ref = 0.0f;
            for (int64_t b = 0; b < nb; b++) {
                int32_t sum = 0;
                for (int i = 0; i < QK_K; i++) {
                    sum += w.products[(r*nb + b)*QK_K + i]*(int32_t) x[(c*nb + b)*QK_K + i];
                }
                ref += (float) sum*w.d[r*nb + b];
            }
            const float out = ((const float *) ty->data)[c*M + r];
            bad += memcmp(&out, &ref, sizeof(float)) != 0 && !(out == 0.0f && ref == 0.0f);
        }
    }
    n.run++;
    if (!ok || bad != 0) {
        n.failed++;
        printf("FAIL: %lldx%lld by %lldx%lld columns, %d threads: %lld outputs differ\n", (long long) K, (long long) M, (long long) N,
               (long long) N2, threads, (long long) bad);
    }
    ggml_backend_buffer_free(buf);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx);
    ggml_free(ctx_w);
}

// the outputs of N columns of any size
static std::vector<float> outputs(ggml_backend_t backend, ggml_backend_buffer_type_t repack, const weights & w, const std::vector<float> & x, int64_t N, int threads) {
    ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_context * ctx   = ggml_init(ip);
    ggml_tensor * tw = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q6_K, w.K, w.M);
    ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w.K, N);
    ggml_tensor * ty = ggml_mul_mat(ctx, tw, tx);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, repack);
    ggml_backend_buffer_t buf   = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
    ggml_backend_tensor_set(tw, w.blocks.data(), 0, ggml_nbytes(tw));
    memcpy(tx->data, x.data(), ggml_nbytes(tx));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, ty);
    ggml_backend_cpu_set_n_threads(backend, threads);
    ggml_backend_graph_compute(backend, gf);
    std::vector<float> y((const float *) ty->data, (const float *) ty->data + w.M*N);
    ggml_backend_buffer_free(buf);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx);
    ggml_free(ctx_w);
    return y;
}

static void columns_case(ggml_backend_t backend, ggml_backend_buffer_type_t repack, int64_t K, int64_t M, std::mt19937 & rng, counts & n) {
    const int64_t N_MAX = 17;
    weights w = make_weights(K, M, RANDOM, rng);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (block_q6_K & q : w.blocks) {
        q.d = ggml_fp32_to_fp16(0.01f*normal(rng));
    }
    std::vector<float> x(K*N_MAX);
    for (float & v : x) {
        v = normal(rng);
    }
    std::vector<float> one;
    for (int64_t c = 0; c < N_MAX; c++) {
        const std::vector<float> y = outputs(backend, repack, w, std::vector<float>(x.begin() + c*K, x.begin() + (c + 1)*K), 1, 1);
        one.insert(one.end(), y.begin(), y.end());
    }
    for (int64_t N = 2; N <= N_MAX; N++) {
        const int threads = 1 + (int) (rng() % 5);
        const std::vector<float> y = outputs(backend, repack, w, x, N, threads);
        n.run++;
        if (memcmp(y.data(), one.data(), y.size()*sizeof(float)) != 0) {
            n.failed++;
            printf("FAIL: %lldx%lld: %lld columns with %d threads are not the columns one by one\n", (long long) K, (long long) M, (long long) N, threads);
        }
    }
}

// whether the repack buffer has a form for Q6_K weights in this build
static bool takes_q6_K(ggml_backend_buffer_type_t repack) {
    ggml_init_params ip = { 8*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, QK_K, 8);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, QK_K, 1);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, repack);
    x->buffer = nullptr;  // the activations lie in ordinary memory
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    const bool yes = ggml_backend_dev_supports_op(dev, ggml_mul_mat(ctx, w, x));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return yes;
}

int main() {
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_buffer_type_t repack = find_repack_buft();
    if (repack == nullptr || !takes_q6_K(repack)) {
#if defined(__aarch64__)
        // the kernels are there wherever the dot product is, but for registers of 256 bits
        const bool missing = ggml_cpu_has_dotprod() && ggml_cpu_get_sve_cnt() != 32;
#else
        const bool missing = false;
#endif
        printf(missing ? "FAILED: this build has the dot product and does not repack Q6_K\n" : "SKIP: this build does not repack Q6_K\n");
        ggml_backend_free(backend);
        return missing ? 1 : 0;
    }
    std::mt19937 rng(1234);
    counts n;
    const int64_t K[] = { 256, 512, 1280, 2048 };
    const int64_t M[] = { 8, 16, 24, 48 };
    for (int64_t k : K) {
        for (int64_t m : M) {
            for (int f = RANDOM; f <= MIXED; f++) {
                const weights w = make_weights(k, m, (fill) f, rng);
                for (int64_t c = 1; c <= 17; c++) {
                    run_case(backend, repack, w, c, 1, 1 + (int) (rng() % 5), f != RANDOM, rng, n);
                }
                run_case(backend, repack, w, 6, 3, 3, f != RANDOM, rng, n);
            }
            columns_case(backend, repack, k, m, rng, n);
        }
    }
    ggml_backend_free(backend);
    if (n.failed == 0) {
        printf("OK: %d products, every output to the bit\n", n.run);
    } else {
        printf("%d of %d products FAILED\n", n.failed, n.run);
    }
    return n.failed == 0 ? 0 : 1;
}
