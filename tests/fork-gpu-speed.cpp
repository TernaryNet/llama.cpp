// fork: how fast a GPU reads this fork's weight types. For measurements only, no test.
//
//   fork-gpu-speed                       chains of MUL_MAT at the shapes of a feed-forward layer, with the weights in the
//                                        device's default buffer type and in its extra ones (repack), beside upstream's types
//   fork-gpu-speed write <type> <file>   writes a llama model of random weights of that type (llama-bench reads it)
//   fork-gpu-speed load <file>           the time to load that model, with and without the repack
//
// The variants of a comparison take turns, so that a change of the card's clock meets all of them.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"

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

static double seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static ggml_type find_type(const std::string & name) {
    for (int i = 0; i < GGML_TYPE_COUNT; i++) {
        if (ggml_type_name((ggml_type) i) && name == ggml_type_name((ggml_type) i)) {
            return (ggml_type) i;
        }
    }
    fprintf(stderr, "no type %s\n", name.c_str());
    exit(1);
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

// x -> up -> down -> up ...: each product waits for the one before, as in a model
static bool prepare(ggml_backend_t backend, variant & v, int n_layers, int64_t n_cols) {
    ggml_init_params params = { (size_t) 8*n_layers*ggml_tensor_overhead() + 2*ggml_graph_overhead(), nullptr, true };
    v.ctx.reset(ggml_init(params));
    std::vector<ggml_tensor *> w;
    for (int i = 0; i < n_layers; i++) {
        w.push_back(ggml_new_tensor_2d(v.ctx.get(), v.type, N_EMBD, N_FF));
        w.push_back(ggml_new_tensor_2d(v.ctx.get(), v.type, N_FF, N_EMBD));
    }
    v.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(v.ctx.get(), v.buft));
    if (!v.buf) {
        printf("%-6s in %s: no memory\n", ggml_type_name(v.type), ggml_backend_buft_name(v.buft));
        return false;
    }
    ggml_backend_buffer_set_usage(v.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    v.ctx_graph.reset(ggml_init(params));
    ggml_tensor * x = ggml_new_tensor_2d(v.ctx_graph.get(), GGML_TYPE_F32, N_EMBD, n_cols);
    ggml_tensor * y = x;
    for (ggml_tensor * t : w) {
        y = ggml_mul_mat(v.ctx_graph.get(), t, y);
        if (!ggml_backend_supports_op(backend, y)) {
            printf("%-6s in %s: not supported\n", ggml_type_name(v.type), ggml_backend_buft_name(v.buft));
            return false;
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
    return true;
}

static void compare(ggml_backend_t backend, const std::vector<ggml_backend_buffer_type_t> & extra, int n_layers, int64_t n_cols, int n_rounds) {
    ggml_backend_buffer_type_t def = ggml_backend_get_default_buffer_type(backend);
    std::vector<variant> variants;
    auto add = [&](ggml_type type, ggml_backend_buffer_type_t buft) {
        variant v;
        v.type = type;
        v.buft = buft;
        if (prepare(backend, v, n_layers, n_cols)) {
            variants.push_back(std::move(v));
        }
    };
    add(GGML_TYPE_U27_1, def);
    for (ggml_backend_buffer_type_t buft : extra) {
        add(GGML_TYPE_U27_1, buft);
        add(GGML_TYPE_U81_1, buft);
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
    printf("\n%d column(s), %d products of %dx%d and %dx%d weights, %d rounds\n", (int) n_cols, 2*n_layers,
            (int) N_EMBD, (int) N_FF, (int) N_FF, (int) N_EMBD, n_rounds);
    printf("%-6s %-16s %9s %10s %10s %10s %14s %12s\n", "type", "buffer", "MB", "ms median", "ms min", "ms 90 %", "GB/s (median)", "ns/product");
    for (variant & v : variants) {
        std::sort(v.ms.begin(), v.ms.end());
        const double median = v.ms[v.ms.size()/2];
        printf("%-6s %-16s %9.1f %10.3f %10.3f %10.3f %14.1f %12.0f\n", ggml_type_name(v.type), ggml_backend_buft_name(v.buft),
                1e-6*v.size, median, v.ms.front(), v.ms[v.ms.size()*9/10], 1e-6*v.size/median*n_cols, 1e6*median/(2*n_layers));
    }
    fflush(stdout);
}

static void write_model(ggml_type type, const std::string & path) {
    const int64_t n_vocab = 32000;
    const int     n_layer = 28;
    const int     n_head  = 16;
    const int     n_kv    = 4;

    gguf_context_ptr gguf(gguf_init_empty());
    gguf_context * g = gguf.get();
    gguf_set_val_str(g, "general.architecture", "llama");
    gguf_set_val_u32(g, "llama.context_length", 4096);
    gguf_set_val_u32(g, "llama.embedding_length", N_EMBD);
    gguf_set_val_u32(g, "llama.block_count", n_layer);
    gguf_set_val_u32(g, "llama.feed_forward_length", N_FF);
    gguf_set_val_u32(g, "llama.attention.head_count", n_head);
    gguf_set_val_u32(g, "llama.attention.head_count_kv", n_kv);
    gguf_set_val_f32(g, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(g, "llama.rope.dimension_count", N_EMBD/n_head);
    gguf_set_val_u32(g, "llama.vocab_size", n_vocab);
    gguf_set_val_str(g, "tokenizer.ggml.model", "no_vocab");

    ggml_init_params params = { (size_t) 3 << 30, nullptr, false };
    ggml_context_ptr ctx(ggml_init(params));
    auto add = [&](const std::string & name, ggml_type t, int64_t n_k, int64_t n_m) {
        ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), t, n_k, n_m);
        ggml_set_name(w, name.c_str());
        const std::vector<uint8_t> data = weights(w);
        memcpy(w->data, data.data(), data.size());
        gguf_add_tensor(g, w);
    };
    auto add_norm = [&](const std::string & name) {
        ggml_tensor * w = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, N_EMBD);
        ggml_set_name(w, name.c_str());
        std::fill((float *) w->data, (float *) w->data + N_EMBD, 1.0f);
        gguf_add_tensor(g, w);
    };
    add("token_embd.weight", GGML_TYPE_Q8_0, N_EMBD, n_vocab);
    add("output.weight", type, N_EMBD, n_vocab);
    add_norm("output_norm.weight");
    for (int il = 0; il < n_layer; il++) {
        const std::string blk = "blk." + std::to_string(il) + ".";
        add_norm(blk + "attn_norm.weight");
        add(blk + "attn_q.weight",      type, N_EMBD, N_EMBD);
        add(blk + "attn_k.weight",      type, N_EMBD, N_EMBD/n_head*n_kv);
        add(blk + "attn_v.weight",      type, N_EMBD, N_EMBD/n_head*n_kv);
        add(blk + "attn_output.weight", type, N_EMBD, N_EMBD);
        add_norm(blk + "ffn_norm.weight");
        add(blk + "ffn_gate.weight",    type, N_EMBD, N_FF);
        add(blk + "ffn_up.weight",      type, N_EMBD, N_FF);
        add(blk + "ffn_down.weight",    type, N_FF, N_EMBD);
    }
    GGML_ASSERT(gguf_write_to_file(g, path.c_str(), false));
}

static void measure_load(const char * path) {
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) {
            fputs(text, stderr);
        }
    }, nullptr);
    llama_backend_init();
    for (int round = -1; round < 5; round++) {
        for (bool repack : { false, true }) {
            llama_model_params params = llama_model_default_params();
            params.n_gpu_layers    = 99;
            params.use_extra_bufts = repack;
            const double start = seconds();
            llama_model_ptr model(llama_model_load_from_file(path, params));
            GGML_ASSERT(model);
            if (round >= 0) { // the first one reads the file
                printf("load, repack %d: %.3f s\n", repack, seconds() - start);
            }
        }
    }
}

int main(int argc, char ** argv) {
    if (argc == 4 && strcmp(argv[1], "write") == 0) {
        write_model(find_type(argv[2]), argv[3]);
        return 0;
    }
    ggml_backend_load_all();
    if (argc == 3 && strcmp(argv[1], "load") == 0) {
        measure_load(argv[2]);
        return 0;
    }
    ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr));
    if (!backend) {
        fprintf(stderr, "no GPU\n");
        return 1;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
    printf("%s: %s\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
    std::vector<ggml_backend_buffer_type_t> extra;
    auto get_extra_bufts = (ggml_backend_dev_get_extra_bufts_t)
        ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
    for (ggml_backend_buffer_type_t * buft = get_extra_bufts ? get_extra_bufts(dev) : nullptr; buft && *buft; buft++) {
        extra.push_back(*buft);
    }
    const bool quick = getenv("FORK_GPU_SPEED_QUICK") != nullptr;
    compare(backend.get(), extra, quick ? 2 : 32, 1,   quick ? 3 : 60);
    compare(backend.get(), extra, quick ? 1 : 8,  8,   quick ? 3 : 40);
    compare(backend.get(), extra, quick ? 1 : 8,  512, quick ? 2 : 20);
    return 0;
}
