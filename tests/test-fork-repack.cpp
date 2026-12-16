// Fork block types (T3_2, T3_3, U27_1, P5_2) in the CPU_REPACK buffer against the same weights in a plain CPU buffer
// (the vec_dot path): MUL_MAT at 1..7 columns (the kernel's 4-column tiles and their remainders) and MUL_MAT_ID with
// skipped slots (id -1), a broadcast or per-slot input, several tokens per expert and a per-channel per-expert weight
// scale. Both use the same Q8_0 activations, so the integer sums agree exactly; only the float order may differ.
// The weights are random bytes (every byte value at every digit position, any grid code) with random fp16 scales.
// Builds without the fork repack (neither AVX-512 VNNI nor AVX2 + FMA + F16C) report SKIP.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static const double NMSE_TOL = 1e-10;

static ggml_backend_buffer_type_t find_repack_buft(ggml_backend_dev_t dev) {
    auto * reg = ggml_backend_dev_backend_reg(dev);
    auto fn = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    if (!fn) {
        return nullptr;
    }
    for (ggml_backend_buffer_type_t * b = fn(dev); b && *b; ++b) {
        if (strcmp(ggml_backend_buft_name(*b), "CPU_REPACK") == 0) {
            return *b;
        }
    }
    return nullptr;
}

static void fill_weights(std::vector<uint8_t> & w, ggml_type type, std::mt19937 & rng) {
    for (auto & b : w) {
        b = (uint8_t) rng();
    }
    // byte offsets of the fp16 scales in a block
    std::vector<size_t> so;
    if (type == GGML_TYPE_U27_1) {
        so = {0};
    } else if (type == GGML_TYPE_T3_3) {
        so = {0, 2};
    } else if (type == GGML_TYPE_P5_2) {
        so = {38, 40};
    }
    std::uniform_real_distribution<float> ud(-8.0f, -2.0f);
    for (size_t off = 0; off < w.size(); off += ggml_type_size(type)) {
        for (size_t o : so) {
            const ggml_fp16_t d = ggml_fp32_to_fp16(std::exp2(ud(rng)) * ((rng() & 1) ? 1.0f : -1.0f));
            memcpy(&w[off + o], &d, sizeof(d));
        }
    }
}

struct result {
    bool skipped = false;
    bool ok = false;
    double nmse = 0.0;
};

// one case: a weight tensor [K, M, E] (E = 0: MUL_MAT on [K, M]), the same op on a repacked and a plain copy
static result run_case(ggml_backend_t backend, ggml_backend_buffer_type_t repack_buft, ggml_type type, int64_t K,
                       int64_t M, int64_t E, int64_t n_used, int64_t ne11, int64_t ntok, bool scale, std::mt19937 & rng) {
    result res;
    ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_r = ggml_init(ip);
    ggml_context * ctx_p = ggml_init(ip);
    ggml_context * ctx_i = ggml_init(ip);
    ggml_context * ctx_g = ggml_init(ip);

    ggml_tensor * wr = E ? ggml_new_tensor_3d(ctx_r, type, K, M, E) : ggml_new_tensor_2d(ctx_r, type, K, M);
    ggml_tensor * wp = E ? ggml_new_tensor_3d(ctx_p, type, K, M, E) : ggml_new_tensor_2d(ctx_p, type, K, M);
    ggml_tensor * b  = E ? ggml_new_tensor_3d(ctx_i, GGML_TYPE_F32, K, ne11, ntok) : ggml_new_tensor_2d(ctx_i, GGML_TYPE_F32, K, ntok);
    ggml_tensor * ids = E ? ggml_new_tensor_2d(ctx_i, GGML_TYPE_I32, n_used, ntok) : nullptr;
    ggml_tensor * ws  = E && scale ? ggml_new_tensor_2d(ctx_i, GGML_TYPE_F32, M, E) : nullptr;

    ggml_backend_buffer_t buf_r = ggml_backend_alloc_ctx_tensors_from_buft(ctx_r, repack_buft);
    ggml_backend_buffer_t buf_p = ggml_backend_alloc_ctx_tensors_from_buft(ctx_p, ggml_backend_cpu_buffer_type());
    ggml_backend_buffer_t buf_i = ggml_backend_alloc_ctx_tensors_from_buft(ctx_i, ggml_backend_cpu_buffer_type());
    if (wr->extra == nullptr) {
        // the repack buffer has no traits for this tensor: this build has no fork repack
        res.skipped = true;
    } else {
        std::vector<uint8_t> w(ggml_nbytes(wr));
        fill_weights(w, type, rng);
        ggml_backend_tensor_set(wr, w.data(), 0, w.size());
        ggml_backend_tensor_set(wp, w.data(), 0, w.size());
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> bv(ggml_nelements(b));
        for (auto & v : bv) {
            v = nd(rng);
        }
        ggml_backend_tensor_set(b, bv.data(), 0, ggml_nbytes(b));
        if (ids) {
            std::vector<int32_t> iv(n_used*ntok);
            for (int64_t t = 0; t < ntok; t++) {
                for (int64_t u = 0; u < n_used; u++) {
                    int32_t e;
                    bool dup;
                    do {
                        // about one slot in four skipped, as a tiered stack sees
                        e = (rng() % 4 == 0) ? -1 : (int32_t) (rng() % E);
                        dup = false;
                        for (int64_t v = 0; v < u; v++) {
                            dup |= e >= 0 && iv[t*n_used + v] == e;
                        }
                    } while (dup);
                    iv[t*n_used + u] = e;
                }
            }
            ggml_backend_tensor_set(ids, iv.data(), 0, ggml_nbytes(ids));
        }
        if (ws) {
            std::uniform_real_distribution<float> us(0.5f, 2.0f);
            std::vector<float> sv(ggml_nelements(ws));
            for (auto & v : sv) {
                v = us(rng);
            }
            ggml_backend_tensor_set(ws, sv.data(), 0, ggml_nbytes(ws));
        }

        ggml_tensor * or_ = E ? ggml_mul_mat_id_ext(ctx_g, wr, b, ids, ws, nullptr) : ggml_mul_mat(ctx_g, wr, b);
        ggml_tensor * op_ = E ? ggml_mul_mat_id_ext(ctx_g, wp, b, ids, ws, nullptr) : ggml_mul_mat(ctx_g, wp, b);
        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf, or_);
        ggml_build_forward_expand(gf, op_);
        ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
        ggml_gallocr_alloc_graph(galloc, gf);
        ggml_backend_graph_compute(backend, gf);

        std::vector<float> vr(ggml_nelements(or_)), vp(ggml_nelements(op_));
        ggml_backend_tensor_get(or_, vr.data(), 0, ggml_nbytes(or_));
        ggml_backend_tensor_get(op_, vp.data(), 0, ggml_nbytes(op_));
        double num = 0.0, den = 0.0;
        bool finite = true;
        for (size_t i = 0; i < vr.size(); i++) {
            finite &= std::isfinite(vr[i]);
            num += ((double) vr[i] - vp[i])*((double) vr[i] - vp[i]);
            den += (double) vp[i]*vp[i];
        }
        res.nmse = den > 0 ? num/den : num;
        res.ok = finite && res.nmse <= NMSE_TOL;
        ggml_gallocr_free(galloc);
    }
    ggml_backend_buffer_free(buf_r);
    ggml_backend_buffer_free(buf_p);
    ggml_backend_buffer_free(buf_i);
    ggml_free(ctx_r);
    ggml_free(ctx_p);
    ggml_free(ctx_i);
    ggml_free(ctx_g);
    return res;
}

int main() {
    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(backend, 4);
    ggml_backend_buffer_type_t repack_buft = find_repack_buft(ggml_backend_get_device(backend));
    if (!repack_buft) {
        printf("SKIP: no CPU_REPACK buffer type\n");
        ggml_backend_free(backend);
        return 0;
    }
    std::mt19937 rng(4321);
    struct tcase { ggml_type type; int64_t K; };
    const tcase types[] = {
        { GGML_TYPE_T3_2, 1024 }, { GGML_TYPE_T3_2, 5120 },
        { GGML_TYPE_T3_3, 2560 }, { GGML_TYPE_T3_3, 640 }, { GGML_TYPE_T3_3, 128 },
        { GGML_TYPE_U27_1, 1024 }, { GGML_TYPE_U27_1, 128 },
        { GGML_TYPE_P5_2, 2560 }, { GGML_TYPE_P5_2, 640 }, { GGML_TYPE_P5_2, 128 },
    };
    int fails = 0, cases = 0, skips = 0;
    for (const auto & tc : types) {
        int tf = 0, tn = 0;
        double worst = 0.0;
        auto record = [&](const char * what, const result & r) {
            if (r.skipped) {
                skips++;
                return;
            }
            tn++;
            worst = std::max(worst, r.nmse);
            if (!r.ok) {
                tf++;
                printf("  %s K=%lld %s: nmse %.3g FAIL\n", ggml_type_name(tc.type), (long long) tc.K, what, r.nmse);
            }
        };
        for (int64_t n : {1, 2, 3, 4, 5, 7, 8, 9, 16, 70}) {
            record(("MUL_MAT n=" + std::to_string(n)).c_str(), run_case(backend, repack_buft, tc.type, tc.K, 48, 0, 0, 0, n, false, rng));
        }
        for (int64_t ntok : {1, 5, 9, 33}) {
            for (int64_t ne11 : {(int64_t) 1, (int64_t) 4}) {
                for (bool scale : {false, true}) {
                    const std::string what = "MUL_MAT_ID tok=" + std::to_string(ntok) + " ne11=" + std::to_string(ne11) + (scale ? " scaled" : "");
                    record(what.c_str(), run_case(backend, repack_buft, tc.type, tc.K, 32, 6, 4, ne11, ntok, scale, rng));
                }
            }
        }
        if (tn) {
            printf("%-6s K=%-5lld: %d / %d cases pass, worst nmse %.3g\n", ggml_type_name(tc.type), (long long) tc.K, tn - tf, tn, worst);
        }
        fails += tf;
        cases += tn;
    }
    ggml_backend_free(backend);
    if (cases == 0) {
        printf("SKIP: this build has no fork repack (%d cases)\n", skips);
        return 0;
    }
    printf("%s: %d / %d cases pass\n", fails ? "FAIL" : "OK", cases - fails, cases);
    return fails ? 1 : 0;
}
