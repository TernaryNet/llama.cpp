// fork: how fast a GPU reads this fork's weight types. For measurements only, no test.
//
//   fork-gpu-speed                       chains of MUL_MAT at the shapes of a feed-forward layer, beside upstream's types; then
//                                        chains of MUL_MAT_ID at the shapes of T-Qwen4's experts
//   GGML_VK_PERF_LOGGER=1 fork-gpu-speed rows
//                                        one column times rows of many lengths; the backend's timers print each shape
//
// The variants of a comparison take turns, so that a change of the card's clock meets all of them.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

static const int64_t N_EMBD = 2048;
static const int64_t N_FF   = 6144;

static const int64_t N_EXPERT = 256;
static const int64_t N_USED   = 8;
static const int64_t N_FF_EXP = 512;

static double seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// 128 rows of random weights that keep the length of a vector; a weight repeats them
static const std::vector<uint8_t> & some_rows(ggml_type type, int64_t n_k) {
    static std::map<std::pair<int, int64_t>, std::vector<uint8_t>> cache;
    std::vector<uint8_t> & rows = cache[{ type, n_k }];
    if (rows.empty()) {
        std::mt19937 rng((uint32_t) (7*n_k + type));
        std::normal_distribution<float> value(0.0f, 1.0f/std::sqrt((float) n_k));
        std::vector<float> x(128*n_k);
        for (float & v : x) {
            v = value(rng);
        }
        rows.resize(ggml_row_size(type, x.size()));
        ggml_quantize_chunk(type, x.data(), rows.data(), 0, 128, n_k, nullptr);
    }
    return rows;
}

static std::vector<uint8_t> weights(const ggml_tensor * t) {
    const std::vector<uint8_t> & rows = some_rows(t->type, t->ne[0]);
    std::vector<uint8_t> data(ggml_nbytes(t));
    for (size_t at = 0; at < data.size(); at += rows.size()) {
        memcpy(&data[at], rows.data(), std::min(rows.size(), data.size() - at));
    }
    return data;
}

struct variant {
    ggml_type                  type;
    ggml_backend_buffer_type_t buft;

    ggml_context_ptr        ctx, ctx_graph;
    ggml_backend_buffer_ptr buf, buf_graph;
    ggml_cgraph *           gf = nullptr;
    size_t                  size = 0; // of the weights on the device
    std::vector<double>     ms;
};

// x -> up -> down -> up ...: each product waits for the one before, as in a model. With experts: 8 of 256 for each column, and
// their sum goes to the next layer
static bool prepare(ggml_backend_t backend, variant & v, int n_layers, int64_t n_cols, bool experts) {
    ggml_init_params params = { (size_t) 16*n_layers*ggml_tensor_overhead() + 2*ggml_graph_overhead(), nullptr, true };
    v.ctx.reset(ggml_init(params));
    std::vector<ggml_tensor *> w;
    for (int i = 0; i < n_layers; i++) {
        const int64_t n_ff = experts ? N_FF_EXP : N_FF;
        const int64_t n_as = experts ? N_EXPERT : 1;
        w.push_back(ggml_new_tensor_3d(v.ctx.get(), v.type, N_EMBD, n_ff, n_as));
        w.push_back(ggml_new_tensor_3d(v.ctx.get(), v.type, n_ff, N_EMBD, n_as));
    }
    v.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(v.ctx.get(), v.buft));
    if (!v.buf) {
        printf("%-6s in %s: no memory\n", ggml_type_name(v.type), ggml_backend_buft_name(v.buft));
        return false;
    }
    ggml_backend_buffer_set_usage(v.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    v.ctx_graph.reset(ggml_init(params));
    ggml_tensor * x = ggml_new_tensor_2d(v.ctx_graph.get(), GGML_TYPE_F32, N_EMBD, n_cols);
    ggml_tensor * ids = ggml_new_tensor_2d(v.ctx_graph.get(), GGML_TYPE_I32, N_USED, n_cols);
    ggml_tensor * y = x;
    for (ggml_tensor * t : w) {
        const bool up = t->ne[0] == N_EMBD;
        if (!experts) {
            y = ggml_mul_mat(v.ctx_graph.get(), t, y);
        } else {
            y = ggml_mul_mat_id(v.ctx_graph.get(), t, up ? ggml_reshape_3d(v.ctx_graph.get(), y, N_EMBD, 1, n_cols) : y, ids);
        }
        if (!ggml_backend_supports_op(backend, y)) {
            printf("%-6s in %s: not supported\n", ggml_type_name(v.type), ggml_backend_buft_name(v.buft));
            return false;
        }
        if (experts && !up) {
            ggml_tensor * sum = ggml_view_2d(v.ctx_graph.get(), y, N_EMBD, n_cols, y->nb[2], 0);
            for (int64_t e = 1; e < N_USED; e++) {
                sum = ggml_add(v.ctx_graph.get(), sum, ggml_view_2d(v.ctx_graph.get(), y, N_EMBD, n_cols, y->nb[2], e*y->nb[1]));
            }
            y = sum;
        }
        v.size += ggml_backend_buffer_get_alloc_size(v.buf.get(), t);
    }
    v.gf = ggml_new_graph(v.ctx_graph.get());
    ggml_build_forward_expand(v.gf, y);
    v.buf_graph.reset(ggml_backend_alloc_ctx_tensors(v.ctx_graph.get(), backend));
    for (ggml_tensor * t : w) {
        const std::vector<uint8_t> data = weights(t);
        ggml_backend_tensor_set(t, data.data(), 0, data.size());
    }
    std::mt19937 rng(1);
    std::normal_distribution<float> value(0.0f, 1.0f);
    std::vector<float> data(N_EMBD*n_cols);
    for (float & f : data) {
        f = value(rng);
    }
    ggml_backend_tensor_set(x, data.data(), 0, ggml_nbytes(x));
    if (experts) {
        std::vector<int32_t> all(N_EXPERT), used;
        for (int64_t e = 0; e < N_EXPERT; e++) {
            all[e] = (int32_t) e;
        }
        for (int64_t col = 0; col < n_cols; col++) {
            std::shuffle(all.begin(), all.end(), rng);
            used.insert(used.end(), all.begin(), all.begin() + N_USED);
        }
        ggml_backend_tensor_set(ids, used.data(), 0, ggml_nbytes(ids));
    }
    return true;
}

static void compare(ggml_backend_t backend, int n_layers, int64_t n_cols, int n_rounds, bool experts) {
    ggml_backend_buffer_type_t def = ggml_backend_get_default_buffer_type(backend);
    std::vector<variant> variants;
    auto add = [&](ggml_type type, ggml_backend_buffer_type_t buft) {
        variant v;
        v.type = type;
        v.buft = buft;
        if (prepare(backend, v, n_layers, n_cols, experts)) {
            variants.push_back(std::move(v));
        }
    };
    if (experts) {
        add(GGML_TYPE_T3_2, def);
        add(GGML_TYPE_P5_1, def);
    } else {
        for (ggml_type type : { GGML_TYPE_T3_2, GGML_TYPE_P5_1, GGML_TYPE_U27_1, GGML_TYPE_U81_1 }) {
            add(type, def);
        }
    }
    add(GGML_TYPE_Q4_0, def);
    add(GGML_TYPE_Q4_K, def);
    add(GGML_TYPE_Q8_0, def);

    for (int round = -3; round < n_rounds; round++) {
        for (variant & v : variants) {
            const double start = seconds();
            GGML_ASSERT(ggml_backend_graph_compute(backend, v.gf) == GGML_STATUS_SUCCESS);
            if (round >= 0) {
                v.ms.push_back(1e3*(seconds() - start));
            }
        }
    }
    const int n_ff = (int) (experts ? N_FF_EXP : N_FF);
    printf("\n%d column(s), %d products of %dx%d and %dx%d weights%s, %d rounds\n", (int) n_cols, 2*n_layers,
            (int) N_EMBD, n_ff, n_ff, (int) N_EMBD, experts ? ", 8 of 256 experts for a column" : "", n_rounds);
    printf("%-6s %-16s %9s %10s %10s %10s %14s %12s\n", "type", "buffer", "MB", "ms median", "ms min", "ms 90 %", "GB/s (median)", "ns/product");
    for (variant & v : variants) {
        std::sort(v.ms.begin(), v.ms.end());
        const double median = v.ms[v.ms.size()/2];
        const double read = 1e-6*v.size*n_cols*(experts ? (double) N_USED/N_EXPERT : 1.0); // MB that the products use
        printf("%-6s %-16s %9.1f %10.3f %10.3f %10.3f %14.1f %12.0f\n", ggml_type_name(v.type), ggml_backend_buft_name(v.buft),
                1e-6*v.size, median, v.ms.front(), v.ms[v.ms.size()*9/10], read/median, 1e6*median/(2*n_layers));
    }
    fflush(stdout);
}

static void measure_rows(ggml_backend_t backend, bool quick) {
    const int n_products = quick ? 1 : 8;
    const std::vector<int64_t> lengths = { 128, 256, 384, 512, 768, 1024, 1280, 1536, 2048, 2560, 3072, 3584, 4096, 5120, 8192 };
    for (ggml_type type : { GGML_TYPE_U27_1, GGML_TYPE_U81_1, GGML_TYPE_P5_1, GGML_TYPE_T3_2 }) {
        ggml_init_params params = { 1024*ggml_tensor_overhead() + ggml_graph_overhead_custom(1024, false), nullptr, true };
        ggml_context_ptr ctx(ggml_init(params));
        ggml_context_ptr ctx_graph(ggml_init(params));
        std::vector<std::pair<ggml_tensor *, ggml_tensor *>> products;
        for (int64_t n_k : lengths) {
            if (n_k % ggml_blck_size(type) != 0) {
                continue;
            }
            for (int64_t n_m : { 512, 2048, 8192 }) {
                products.push_back({ ggml_new_tensor_2d(ctx.get(), type, n_k, n_m), ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n_k) });
            }
        }
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
        GGML_ASSERT(buf);
        // a shape comes back after all the others: its weights have left the caches by then, as in a model
        ggml_cgraph * gf = ggml_new_graph_custom(ctx_graph.get(), 1024, false);
        for (int i = 0; i < n_products; i++) {
            for (const auto & p : products) {
                ggml_build_forward_expand(gf, ggml_mul_mat(ctx_graph.get(), p.first, p.second));
            }
        }
        ggml_backend_buffer_ptr buf_graph(ggml_backend_alloc_ctx_tensors(ctx_graph.get(), backend));
        GGML_ASSERT(buf_graph);
        for (const auto & p : products) {
            const std::vector<uint8_t> data = weights(p.first);
            ggml_backend_tensor_set(p.first, data.data(), 0, data.size());
            const std::vector<float> x(p.second->ne[0], 1.0f);
            ggml_backend_tensor_set(p.second, x.data(), 0, ggml_nbytes(p.second));
        }
        for (int round = 0; round < (quick ? 1 : 12); round++) {
            GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        }
    }
}

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr));
    if (!backend) {
        fprintf(stderr, "no GPU\n");
        return 1;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
    printf("%s: %s\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
    const bool quick = getenv("FORK_GPU_SPEED_QUICK") != nullptr;
    if (argc == 2 && strcmp(argv[1], "rows") == 0) {
        measure_rows(backend.get(), quick);
        return 0;
    }
    compare(backend.get(), quick ? 2 : 32, 1,   quick ? 3 : 60, false);
    compare(backend.get(), quick ? 1 : 8,  8,   quick ? 3 : 40, false);
    compare(backend.get(), quick ? 1 : 8,  512, quick ? 2 : 20, false);
    compare(backend.get(), quick ? 1 : 3,  1,   quick ? 3 : 60, true);
    compare(backend.get(), quick ? 1 : 3,  512, quick ? 2 : 20, true);
    return 0;
}
