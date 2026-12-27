// GGML_HINT_SRC0_IS_HADAMARD on a backend against the CPU backend's Walsh-Hadamard transform and against float64:
// y = H x for the normalized Sylvester Hadamard matrix H (n x n), x [n, rows]. Per case: how many values are bit for
// bit equal to the CPU's, the largest difference in ulps, and the max |error| against float64 of the backend's
// transform, the CPU's transform and the same matmul without the hint (the backend's plain GEMM path, e.g. cuBLAS
// with TF32 on CUDA). The shapes include Inkling's expert rotations (input rotation: n = 256, 2304 / 256 = 9 rows per
// token; down rotation: n = 128, 8 experts x 1152 / 128 = 72 rows per token; llama_model_inkling2::post_load_data).
//
// usage: test-fwht-backends [-b BACKEND] [-u MAX_ULP]   (exit 1 if a case exceeds MAX_ULP vs the CPU, default 1)

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

struct fwht_case {
    std::string name;
    int64_t     n;
    int64_t     rows;
};

// the number of set bits, portable: the GCC and Clang popcount builtin is not in MSVC, and std::popcount is C++20
static int popcount64(uint64_t x) {
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return (int) ((x * 0x0101010101010101ULL) >> 56);
}

static std::vector<float> hadamard(int64_t n) {
    std::vector<float> h(n*n);
    const float s = 1.0f/sqrtf((float) n);
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            h[i*n + j] = (popcount64((uint64_t) (i & j)) & 1) ? -s : s;
        }
    }
    return h;
}

// y = H x on one backend, the hint set or not
static std::vector<float> run(ggml_backend_t backend, const std::vector<float> & h, const std::vector<float> & x, int64_t n,
        int64_t rows, bool hinted) {
    ggml_init_params ip = { /*.mem_size =*/ 16*ggml_tensor_overhead() + ggml_graph_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, n);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, rows);
    ggml_tensor * y = ggml_mul_mat(ctx, a, b);
    if (hinted) {
        ggml_mul_mat_set_hint(y, GGML_HINT_SRC0_IS_HADAMARD);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(a, h.data(), 0, ggml_nbytes(a));
    ggml_backend_tensor_set(b, x.data(), 0, ggml_nbytes(b));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    std::vector<float> out(n*rows);
    ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

static int64_t ulp_diff(float a, float b) {
    int32_t ia, ib;
    memcpy(&ia, &a, 4);
    memcpy(&ib, &b, 4);
    // map to a monotonic integer line
    const int64_t la = ia < 0 ? (int64_t) INT32_MIN - ia : ia;
    const int64_t lb = ib < 0 ? (int64_t) INT32_MIN - ib : ib;
    return la > lb ? la - lb : lb - la;
}

int main(int argc, char ** argv) {
    std::string backend_name = "CUDA0";
    int64_t max_ulp_allowed = 1;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-b") && i + 1 < argc) {
            backend_name = argv[++i];
        } else if (!strcmp(argv[i], "-u") && i + 1 < argc) {
            max_ulp_allowed = atoll(argv[++i]);
        } else {
            fprintf(stderr, "usage: %s [-b BACKEND] [-u MAX_ULP]\n", argv[0]);
            return 2;
        }
    }

    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(backend_name.c_str());
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev || !cpu_dev) {
        fprintf(stderr, "no backend device %s (or no CPU)\n", backend_name.c_str());
        return 2;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_t cpu     = ggml_backend_dev_init(cpu_dev, nullptr);

    std::vector<fwht_case> cases = {
        {"Inkling input rotation, T=1",      256,   2304/256},
        {"Inkling input rotation, T=3",      256,   3*2304/256},
        {"Inkling input rotation, T=512",    256,   512*2304/256},
        {"Inkling down rotation, T=1",       128,   8*1152/128},
        {"Inkling down rotation, T=512",     128,   512*8*1152/128},
    };
    for (int64_t n : {64, 128, 512, 2048, 4096, 8192}) {
        for (int64_t rows : {1, 37}) {
            cases.push_back({"n=" + std::to_string(n) + " rows=" + std::to_string(rows), n, rows});
        }
    }

    std::mt19937 gen(0xF7A7);
    int n_fail = 0;
    printf("test-fwht-backends: %s against CPU (GGML_HINT_SRC0_IS_HADAMARD), max allowed %lld ulp\n", backend_name.c_str(),
            (long long) max_ulp_allowed);
    for (const auto & c : cases) {
        const std::vector<float> h = hadamard(c.n);
        std::vector<float> x(c.n*c.rows);
        // activations at the scale of the model's (O(1), with a few large outliers)
        std::normal_distribution<float> dis(0.0f, 1.0f);
        for (auto & v : x) {
            v = dis(gen);
        }
        for (int64_t k = 0; k < c.rows; ++k) {
            x[k*c.n + (k*7919) % c.n] *= 30.0f;
        }

        const std::vector<float> yb = run(backend, h, x, c.n, c.rows, true);
        const std::vector<float> yc = run(cpu,     h, x, c.n, c.rows, true);
        const std::vector<float> yp = run(backend, h, x, c.n, c.rows, false);

        size_t n_eq = 0;
        int64_t max_ulp = 0;
        double e_b = 0.0, e_c = 0.0, e_p = 0.0, r_max = 0.0;
        for (int64_t k = 0; k < c.rows; ++k) {
            for (int64_t m = 0; m < c.n; ++m) {
                double r = 0.0;
                for (int64_t i = 0; i < c.n; ++i) {
                    r += (double) h[m*c.n + i] * (double) x[k*c.n + i];
                }
                const size_t o = k*c.n + m;
                n_eq += memcmp(&yb[o], &yc[o], 4) == 0;
                max_ulp = std::max(max_ulp, ulp_diff(yb[o], yc[o]));
                e_b = std::max(e_b, fabs(yb[o] - r));
                e_c = std::max(e_c, fabs(yc[o] - r));
                e_p = std::max(e_p, fabs(yp[o] - r));
                r_max = std::max(r_max, fabs(r));
            }
        }
        const bool ok = max_ulp <= max_ulp_allowed;
        n_fail += !ok;
        printf("  %-34s %s  %8zu values: %8zu bit for bit with the CPU, max %lld ulp; max |err| vs float64: %s %.3g, "
               "CPU %.3g, %s without the hint %.3g (max |ref| %.3g)\n",
                c.name.c_str(), ok ? "OK  " : "FAIL", yb.size(), n_eq, (long long) max_ulp, backend_name.c_str(), e_b, e_c,
                backend_name.c_str(), e_p, r_max);
    }
    printf("%zu/%zu cases passed\n", cases.size() - n_fail, cases.size());

    ggml_backend_free(backend);
    ggml_backend_free(cpu);
    return n_fail == 0 ? 0 : 1;
}
