// MUL_MAT_ID with weights that the CPU backend repacks, over groups of tokens of every size.
//
// The tokens that go to the same expert are computed several at a time where there are enough of them. Whatever the number,
// an output must be the one that the token gets on its own, up to the rounding of the sums. An output is a sum of K products
// taken by blocks: a block's part is exact in integers, then scaled and added to a float, and types with a minimum subtract
// a second sum of that kind. No partial sum is larger than A = 2 * (largest weight) * (sum of the activations), by magnitude,
// so with the K/32 blocks of the smallest kind
//     |out - alone| <= (K/32 + 8) * 2^-24 * A
// (a wrong place of a value or of a scale is some 10000 times as large). It must be the same to the bit at every number of
// threads. A token on its own is compared with the product of the weights and the activations taken in double precision,
// within the error that the activations' own 8 bits make.
//
// Expert 0 gets all tokens of a batch, the others whatever a random choice gives them, one of them none.
//
// Usage: test-repack-experts [--threads a,b,..]

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

static std::vector<int> THREADS = { 1, 3, 8 };

static const ggml_type TYPES[] = {
    GGML_TYPE_Q4_0, GGML_TYPE_Q8_0,   GGML_TYPE_Q2_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K, GGML_TYPE_IQ4_NL, GGML_TYPE_MXFP4,
};

struct shape {
    int64_t K;  // the length of a row
    int64_t M;  // rows
};

static const shape SHAPES[] = { { 256, 8 }, { 512, 24 }, { 768, 64 }, { 1280, 72 }, { 2048, 200 } };

static const int64_t N_EXPERT = 6;
static const int64_t N_USED   = 3;
static const int64_t TOKENS[] = { 1, 2, 3, 4, 5, 7, 8, 12, 15, 16, 17, 20, 35, 64 };
static const int64_t MAX_TOK  = 64;

static int n_fail  = 0;
static int n_check = 0;

static std::mt19937 rng(97531);

static ggml_backend_buffer_type_t repack_buft() {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    auto fn = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
    for (ggml_backend_buffer_type_t * b = fn ? fn(dev) : nullptr; b && *b; b++) {
        if (strstr(ggml_backend_buft_name(*b), "REPACK")) {
            return *b;
        }
    }
    return nullptr;
}

static void fail(const std::string & what) {
    if (n_fail < 40) {
        printf("FAIL: %s\n", what.c_str());
    }
    n_fail++;
}

// tokens [from, from + n) of x [K, own ? N_USED : 1, MAX_TOK] and of ids [N_USED, MAX_TOK]; returns [M, N_USED, n]
static std::vector<float> product(ggml_backend_t backend, ggml_tensor * w, const std::vector<float> & x, const std::vector<int32_t> & ids,
                                  bool own, int64_t from, int64_t n, int n_threads) {
    const int64_t K   = w->ne[0];
    const int64_t per = own ? N_USED : 1;

    ggml_init_params ip = { 8*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * b    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, per, n);
    ggml_tensor * i    = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, N_USED, n);
    ggml_tensor * out  = ggml_mul_mat_id(ctx, w, b, i);
    ggml_cgraph * gf   = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());

    memcpy(b->data, x.data() + from*per*K, ggml_nbytes(b));
    memcpy(i->data, ids.data() + from*N_USED, ggml_nbytes(i));
    for (int64_t k = 0; k < ggml_nelements(out); k++) {
        ((float *) out->data)[k] = NAN;
    }

    ggml_backend_cpu_set_n_threads(backend, n_threads);
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        GGML_ABORT("the graph did not compute");
    }

    std::vector<float> r((size_t) ggml_nelements(out));
    memcpy(r.data(), out->data, ggml_nbytes(out));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return r;
}

static void run(ggml_backend_t backend, ggml_backend_buffer_type_t buft, ggml_type type, const shape & s, bool own) {
    const int64_t K   = s.K;
    const int64_t M   = s.M;
    const int64_t per = own ? N_USED : 1;

    char name[160];
    snprintf(name, sizeof(name), "%s K=%d M=%d, %s", ggml_type_name(type), (int) K, (int) M, own ? "an input an expert" : "one input for all");

    ggml_init_params ip = { 2*ggml_tensor_overhead(), nullptr, true };
    ggml_context * cw = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_3d(cw, type, K, M, N_EXPERT);
    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors_from_buft(cw, buft);
    if (!w->extra) {
        // this build has no kernel for the type
        ggml_backend_buffer_free(bw);
        ggml_free(cw);
        return;
    }

    std::normal_distribution<float> nw(0.01f, 0.05f), nx(0.1f, 1.0f);
    std::vector<float> wv((size_t) (K*M*N_EXPERT));
    for (float & v : wv) {
        v = nw(rng);
    }
    std::vector<uint8_t> q(ggml_nbytes(w));
    ggml_quantize_chunk(type, wv.data(), q.data(), 0, M*N_EXPERT, K, nullptr);
    ggml_backend_tensor_set(w, q.data(), 0, q.size());
    ggml_get_type_traits(type)->to_float(q.data(), wv.data(), K*M*N_EXPERT);

    std::vector<float> x((size_t) (K*per*MAX_TOK));
    for (float & v : x) {
        v = nx(rng);
    }
    // expert 0 for every token, at any of its places; expert N_EXPERT - 1 for none
    std::vector<int32_t> ids;
    for (int64_t t = 0; t < MAX_TOK; t++) {
        int32_t others[N_EXPERT - 2];
        for (int e = 0; e < N_EXPERT - 2; e++) {
            others[e] = e + 1;
        }
        std::shuffle(others, others + N_EXPERT - 2, rng);
        others[N_USED - 1] = 0;
        std::shuffle(others, others + N_USED, rng);
        ids.insert(ids.end(), others, others + N_USED);
    }

    // every token on its own, and against the product in double precision
    std::vector<float> alone((size_t) (M*N_USED*MAX_TOK));
    std::vector<double> bound((size_t) (N_USED*MAX_TOK));
    float w_max = 0.0f;
    for (float v : wv) {
        w_max = std::max(w_max, std::fabs(v));
    }
    double err2 = 0.0, ref2 = 0.0;
    for (int64_t t = 0; t < MAX_TOK; t++) {
        const std::vector<float> r = product(backend, w, x, ids, own, t, 1, 1);
        memcpy(alone.data() + t*M*N_USED, r.data(), r.size()*sizeof(float));
        for (int64_t u = 0; u < N_USED; u++) {
            const float * xt = x.data() + (t*per + u%per)*K;
            double x_sum = 0.0;
            for (int64_t k = 0; k < K; k++) {
                x_sum += std::fabs(xt[k]);
            }
            bound[t*N_USED + u] = (K/32 + 8)*std::ldexp(1.0, -24)*2.0*w_max*x_sum;
            for (int64_t m = 0; m < M; m++) {
                if (t % 16 == 0) {
                    const float * wr = wv.data() + (ids[t*N_USED + u]*M + m)*K;
                    double sum = 0.0;
                    for (int64_t k = 0; k < K; k++) {
                        sum += (double) wr[k]*xt[k];
                    }
                    err2 += (sum - r[u*M + m])*(sum - r[u*M + m]);
                    ref2 += sum*sum;
                }
            }
        }
    }
    n_check++;
    if (!(err2 <= 1e-3*ref2)) {
        fail(std::string(name) + ": a token on its own is off by " + std::to_string(err2/ref2) + " of the outputs' squares");
    }

    double worst = 0.0;
    int64_t n_other = 0, n_out = 0;
    for (int64_t n : TOKENS) {
        std::vector<float> first;
        for (int n_threads : THREADS) {
            const std::vector<float> r = product(backend, w, x, ids, own, 0, n, n_threads);
            n_check++;
            if (!first.empty()) {
                if (memcmp(first.data(), r.data(), r.size()*sizeof(float)) != 0) {
                    fail(std::string(name) + ", " + std::to_string(n) + " tokens: " + std::to_string(n_threads) + " threads give other bits than " + std::to_string(THREADS[0]));
                }
                continue;
            }
            first = r;
            bool ok = true;
            for (int64_t k = 0; k < (int64_t) r.size(); k++) {
                const double off = std::fabs((double) r[k] - alone[k])/bound[k/M];
                ok       = ok && off <= 1.0;
                worst    = off > worst || std::isnan(off) ? off : worst;
                n_other += memcmp(&r[k], &alone[k], sizeof(float)) != 0;
                n_out++;
            }
            if (!ok) {
                fail(std::string(name) + ", " + std::to_string(n) + " tokens: outputs differ from those of the tokens on their own");
            }
        }
    }
    printf("%-52s error of a token alone %.1e, %d of %d outputs with other bits, by %.3f of the bound at most\n", name, std::sqrt(err2/ref2),
           (int) n_other, (int) n_out, worst);

    ggml_backend_buffer_free(bw);
    ggml_free(cw);
}

int main(int argc, char ** argv) {
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            THREADS.clear();
            for (const char * p = argv[++i]; *p; ) {
                char * end = nullptr;
                const long v = strtol(p, &end, 10);
                if (end == p || v < 1 || v > 64) {
                    break;
                }
                THREADS.push_back((int) v);
                p = *end == ',' ? end + 1 : end;
            }
        }
        if (THREADS.empty() || strcmp(argv[i - 1], "--threads") != 0) {
            fprintf(stderr, "usage: %s [--threads a,b,..]\n", argv[0]);
            return 2;
        }
    }

    ggml_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_WARN) {
            fputs(text, stderr);
        }
    }, nullptr);
    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_backend_buffer_type_t buft = repack_buft();
    if (!buft) {
        printf("this build repacks no weights\n");
        ggml_backend_free(backend);
        return 0;
    }
    for (ggml_type type : TYPES) {
        for (const shape & s : SHAPES) {
            run(backend, buft, type, s, false);
            run(backend, buft, type, s, true);
        }
    }
    ggml_backend_free(backend);
    printf("%d products checked, %d failed\n", n_check, n_fail);
    return n_fail ? 1 : 0;
}
