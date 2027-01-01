// fork: a mixture-of-experts model whose experts stay in the file (experts_ram_mib) gives the same bits as with all experts in RAM.
// The models have random weights and are laid out like released ones: experts in one stack or in two, with and without scales

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "llama-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <thread>
#include <vector>

struct model_kind {
    const char * name;
    ggml_type    gate_up, down;
    ggml_type    hi;          // of the second stack, GGML_TYPE_COUNT: there is none
    int64_t      n_embd, n_ff;
    bool         scaled;      // a scale for each row and expert
    int          mib_small;   // for the experts: little more than a layer needs, and for about half of them
    int          mib_large;
};

static constexpr int64_t N_LAYER = 6, N_EXPERT = 16, N_EXPERT_USED = 2, N_VOCAB = 256, N_HEAD = 4, N_EMBD_HEAD = 64;

static constexpr int N_PROMPT = 64, N_GEN = 24, N_BATCH = 32;

// whether the processor's kernels take experts of this type from the file, asked in the way of the model loader
static bool kernels_take(ggml_type type, int64_t n_embd, int64_t n_ff) {
    auto * dev      = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    auto * reg      = ggml_backend_dev_backend_reg(dev);
    auto * get_buft = (decltype(ggml_backend_cpu_experts_buffer_type) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_experts_buffer_type");
    if (get_buft == nullptr) {
        return false;
    }
    ggml_context_ptr ctx(ggml_init({ 8*ggml_tensor_overhead(), nullptr, true }));
    ggml_tensor * w   = ggml_new_tensor_3d(ctx.get(), type, n_embd, n_ff, N_EXPERT);
    ggml_tensor * x   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_embd, N_EXPERT_USED, 8);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, N_EXPERT_USED, 8);
    ggml_tensor * op  = ggml_mul_mat_id(ctx.get(), w, x, ids);
    ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(get_buft(), 0));
    w->buffer = buf.get();
    return ggml_backend_dev_supports_op(dev, op);
}

struct model_writer {
    ggml_context_ptr ctx;
    gguf_context_ptr gguf;
    std::mt19937     rng{ 7 };

    model_writer() : ctx(ggml_init({ (size_t) 256 << 20, nullptr, false })), gguf(gguf_init_empty()) {}

    ggml_tensor * add(const std::string & name, ggml_type type, std::vector<int64_t> ne) {
        ggml_tensor * t = ggml_new_tensor(ctx.get(), type, (int) ne.size(), ne.data());
        ggml_set_name(t, name.c_str());
        return t;
    }

    void normal(const std::string & name, std::vector<int64_t> ne, float scale) {
        ggml_tensor * t = add(name, GGML_TYPE_F32, ne);
        std::normal_distribution<float> dist(0.0f, scale/std::sqrt((float) ne[0]));
        std::generate_n((float *) t->data, ggml_nelements(t), [&] { return dist(rng); });
        gguf_add_tensor(gguf.get(), t);
    }

    void ones(const std::string & name, int64_t n) {
        ggml_tensor * t = add(name, GGML_TYPE_F32, { n });
        std::fill_n((float *) t->data, n, 1.0f);
        gguf_add_tensor(gguf.get(), t);
    }

    // random codes, with sane scales where a block has some
    void experts(const std::string & name, ggml_type type, int64_t n_per_row, int64_t n_rows, int64_t n) {
        ggml_tensor * t = add(name, type, { n_per_row, n_rows, n });
        uint8_t * data = (uint8_t *) t->data;
        for (size_t i = 0; i < ggml_nbytes(t); i++) {
            data[i] = (uint8_t) rng();
        }
        const int n_scales = type == GGML_TYPE_T3_7 || type == GGML_TYPE_P5_4 ? 10 : type == GGML_TYPE_Q5_0 ? 1 : 0;
        for (size_t at = 0; at < ggml_nbytes(t); at += ggml_type_size(type)) {
            for (int i = 0; i < n_scales; i++) {
                const ggml_fp16_t s = ggml_fp32_to_fp16((1.0f + (rng() % 64)/64.0f)/64.0f);
                memcpy(data + at + i*sizeof(s), &s, sizeof(s));
            }
        }
        gguf_add_tensor(gguf.get(), t);
    }

    bool write(const model_kind & k, const std::string & path) {
        gguf_context * g = gguf.get();
        gguf_set_val_str(g, "general.architecture", "qwen3moe");
        gguf_set_val_str(g, "tokenizer.ggml.model", "no_vocab");
        for (const auto & [key, value] : std::vector<std::pair<const char *, int64_t>> {
                { "context_length", 512 }, { "embedding_length", k.n_embd }, { "block_count", N_LAYER }, { "feed_forward_length", k.n_ff },
                { "expert_feed_forward_length", k.n_ff }, { "attention.head_count", N_HEAD }, { "attention.head_count_kv", N_HEAD },
                { "attention.key_length", N_EMBD_HEAD }, { "attention.value_length", N_EMBD_HEAD }, { "expert_count", N_EXPERT },
                { "expert_used_count", N_EXPERT_USED }, { "vocab_size", N_VOCAB } }) {
            gguf_set_val_u32(g, (std::string("qwen3moe.") + key).c_str(), (uint32_t) value);
        }
        gguf_set_val_f32(g, "qwen3moe.attention.layer_norm_rms_epsilon", 1e-6f);
        gguf_set_val_f32(g, "qwen3moe.rope.freq_base", 1e6f);

        normal("token_embd.weight", { k.n_embd, N_VOCAB }, 20.0f);
        normal("output.weight",     { k.n_embd, N_VOCAB }, 1.0f);
        ones("output_norm.weight", k.n_embd);
        for (int il = 0; il < N_LAYER; il++) {
            const std::string blk = "blk." + std::to_string(il) + ".";
            for (const char * name : { "attn_q", "attn_k", "attn_v" }) {
                normal(blk + name + ".weight", { k.n_embd, N_HEAD*N_EMBD_HEAD }, 1.0f);
            }
            normal(blk + "attn_output.weight", { N_HEAD*N_EMBD_HEAD, k.n_embd }, 1.0f);
            ones(blk + "attn_q_norm.weight", N_EMBD_HEAD);
            ones(blk + "attn_k_norm.weight", N_EMBD_HEAD);
            ones(blk + "attn_norm.weight",   k.n_embd);
            ones(blk + "ffn_norm.weight",    k.n_embd);
            normal(blk + "ffn_gate_inp.weight", { k.n_embd, N_EXPERT }, 8.0f);
            for (const std::string name : { "gate", "up", "down" }) {
                const bool    down  = name == "down";
                const int64_t n_in  = down ? k.n_ff : k.n_embd, n_out = down ? k.n_embd : k.n_ff;
                const bool    two   = k.hi != GGML_TYPE_COUNT;
                const int64_t n_hi  = two ? N_EXPERT/4 : 0;
                std::vector<int32_t> order(N_EXPERT);
                for (int i = 0; i < N_EXPERT; i++) {
                    order[i] = i;
                }
                std::shuffle(order.begin(), order.end(), rng);
                for (const bool hi : { false, true }) {
                    const int64_t n = hi ? n_hi : N_EXPERT - n_hi;
                    if (n == 0) {
                        continue;
                    }
                    const std::string stack = blk + "ffn_" + name + "_exps" + (hi ? "_hi" : "");
                    experts(stack + ".weight", hi ? k.hi : down ? k.down : k.gate_up, n_in, n_out, n);
                    if (k.scaled) {
                        ggml_tensor * s = add(stack + ".scale", GGML_TYPE_F32, { n_out, n });
                        std::generate_n((float *) s->data, ggml_nelements(s), [&] { return (0.5f + (rng() % 1024)/1024.0f)/16.0f; });
                        gguf_add_tensor(g, s);
                    }
                    if (two) {
                        ggml_tensor * m = add(blk + "ffn_" + name + "_map_" + (hi ? "hi" : "lo") + ".weight", GGML_TYPE_F32, { 1, N_EXPERT });
                        std::fill_n((float *) m->data, N_EXPERT, -1.0f);
                        for (int64_t i = 0; i < n; i++) {
                            ((float *) m->data)[order[hi ? N_EXPERT - n_hi + i : i]] = (float) i;
                        }
                        gguf_add_tensor(g, m);
                    }
                }
            }
        }
        return gguf_write_to_file(g, path.c_str(), false);
    }
};

struct result {
    std::vector<float>  logits;
    llama_experts_stats stats = {};
};

// a prompt, then token by token
static bool run(const std::string & path, int n_gpu_layers, int experts_ram_mib, int n_threads, result & res) {
    const llama_model_tensor_buft_override on_cpu[] = { { "ffn_.*_exps", ggml_backend_cpu_buffer_type() }, { nullptr, nullptr } };
    ggml_backend_dev_t none[] = { nullptr };

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers          = n_gpu_layers;
    mparams.devices               = n_gpu_layers == 0 ? none : nullptr;
    mparams.tensor_buft_overrides = on_cpu;
    mparams.no_host               = true; // the experts would be packed for the card otherwise
    mparams.experts_ram_mib       = experts_ram_mib;
    llama_model_ptr model(llama_model_load_from_file(path.c_str(), mparams));
    if (!model) {
        fprintf(stderr, "the model does not load\n");
        return false;
    }
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = 256;
    cparams.n_batch   = cparams.n_ubatch        = N_BATCH;
    cparams.n_threads = cparams.n_threads_batch = n_threads;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
    if (!ctx) {
        fprintf(stderr, "no context\n");
        return false;
    }
    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx.get()));
    std::mt19937 rng(3);
    res.logits.clear();
    for (int pos = 0; pos < N_PROMPT + N_GEN;) {
        const int n = pos < N_PROMPT ? N_BATCH : 1;
        llama_batch_ext_clear(batch.get());
        for (int i = 0; i < n; i++) {
            const int32_t idx = llama_batch_ext_add_token(batch.get(), 0, (llama_token) (rng() % N_VOCAB));
            const llama_pos p = pos + i;
            llama_batch_ext_set_pos(batch.get(), idx, &p);
            llama_batch_ext_set_output_logits(batch.get(), idx, true);
        }
        const int ret = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
        for (int i = 0; ret == 0 && i < n; i++) {
            const float * l = llama_get_logits_ith(ctx.get(), i);
            res.logits.insert(res.logits.end(), l, l + N_VOCAB);
        }
        if (ret != 0) {
            fprintf(stderr, "llama_process: %d\n", ret);
            return false;
        }
        pos += n;
    }
    res.stats = llama_model_get_experts_stats(model.get());
    return true;
}

static size_t n_different(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) {
        return SIZE_MAX;
    }
    size_t n = 0;
    for (size_t i = 0; i < a.size(); i++) {
        n += memcmp(&a[i], &b[i], sizeof(float)) != 0;
    }
    return n;
}

static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    double err = 0, sum = 0;
    for (size_t i = 0; i < a.size(); i++) {
        err += (double) (a[i] - b[i])*(a[i] - b[i]);
        sum += (double) a[i]*a[i];
    }
    return err/sum;
}

int main() {
    const model_kind kinds[] = {
        { "two stacks, scales", GGML_TYPE_T3_2, GGML_TYPE_T3_4, GGML_TYPE_U9_2,  1024, 2304, true,  85, 120 },
        { "two stacks",         GGML_TYPE_T3_7, GGML_TYPE_T3_7, GGML_TYPE_P5_4,  1280, 1280, false, 75, 100 },
        { "one stack",          GGML_TYPE_Q5_0, GGML_TYPE_Q5_0, GGML_TYPE_COUNT,  512, 1024, false, 55, 80 },
    };

    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) {
            fputs(text, stderr);
        }
    }, nullptr);
    ggml_backend_load_all();
    llama_backend_init();

    setvbuf(stdout, nullptr, _IONBF, 0); // the results so far show if the time runs out
    // a thread without a core of its own makes every step of a graph slow. One core is left for the threads that read
    const int many = std::max(2, std::min(4, (int) std::thread::hardware_concurrency() - 1));

    int  n_run = 0, n_fail = 0;
    auto check = [&](const std::string & what, bool ok, const std::string & detail) {
        n_run++;
        n_fail += !ok;
        printf("  %-60s %s%s\n", what.c_str(), ok ? "OK" : "FAIL: ", ok ? "" : detail.c_str());
    };

    const auto dir = std::filesystem::temp_directory_path() / ("test-experts-file-" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(dir);

    for (const model_kind & k : kinds) {
        printf("%s: %s, %s%s%s\n", k.name, ggml_type_name(k.gate_up), ggml_type_name(k.down), k.hi == GGML_TYPE_COUNT ? "" : ", ",
                k.hi == GGML_TYPE_COUNT ? "" : ggml_type_name(k.hi));
        if (!kernels_take(k.gate_up, k.n_embd, k.n_ff) || !kernels_take(k.down, k.n_ff, k.n_embd) || (k.hi != GGML_TYPE_COUNT && !kernels_take(k.hi, k.n_embd, k.n_ff))) {
            printf("  SKIP: this processor's kernels do not take them from the file\n");
            continue;
        }
        const std::string path = (dir / "model.gguf").string();
        if (!model_writer().write(k, path)) {
            check("write the model", false, path);
            continue;
        }
        for (const int n_gpu_layers : { 0, 99 }) {
            if (n_gpu_layers > 0 && !llama_supports_gpu_offload()) {
                continue;
            }
            const std::string where = n_gpu_layers > 0 ? "with a card, " : "";
            result ref, again;
            if (!run(path, n_gpu_layers, 0, many, ref) || !run(path, n_gpu_layers, 0, many, again)) {
                check(where + "all experts in RAM", false, "no result");
                continue;
            }
            const bool finite = std::all_of(ref.logits.begin(), ref.logits.end(), [](float v) { return std::isfinite(v); });
            const bool varied = !std::equal(ref.logits.begin(), ref.logits.begin() + N_VOCAB, ref.logits.end() - N_VOCAB);
            check(where + "all experts in RAM", finite && varied && ref.stats.n_used == 0, "bad reference");
            // a card may not give the same bits twice: then only the error counts
            const bool   exact = n_different(ref.logits, again.logits) == 0;
            const double most  = exact ? 0.0 : std::max(1e-9, 10*nmse(ref.logits, again.logits));

            struct test_case { const char * name; int mib; int n_threads; bool in_file; };
            uint64_t n_read_small = 0;
            for (const test_case & c : {
                    test_case { "little memory, 1 thread",   k.mib_small, 1, true  },
                    test_case { "little memory, threads",    k.mib_small, many, true  },
                    test_case { "more memory, threads",      k.mib_large, many, true  },
                    test_case { "too little for a layer",    1,           many, false },
                    test_case { "enough for all",            1 << 20,     many, false },
                    test_case { "decided by the free RAM",   -1,          many, false } }) {
                result res;
                if (!run(path, n_gpu_layers, c.mib, c.n_threads, res)) {
                    check(where + c.name, false, "no result");
                    continue;
                }
                const size_t n_diff = n_different(ref.logits, res.logits);
                const auto & s      = res.stats;
                std::string error;
                if (exact ? n_diff != 0 : !(nmse(ref.logits, res.logits) <= most)) {
                    error = std::to_string(n_diff) + " of " + std::to_string(ref.logits.size()) + " values differ";
                } else if (c.in_file != (s.n_used > 0)) {
                    error = c.in_file ? "the experts were not in the file" : "the experts were in the file";
                } else if (c.in_file && (s.n_read == 0 || s.n_read > s.n_used || s.n_bytes == 0)) {
                    error = "wrong counters";
                } else if (c.mib == k.mib_large && s.n_read >= n_read_small) {
                    error = "more memory did not save reads";
                }
                if (c.mib == k.mib_small) {
                    n_read_small = s.n_read;
                }
                check(where + c.name, error.empty(), error);
            }
        }
    }

    std::filesystem::remove_all(dir);
    llama_backend_free();

    printf("%s: %d / %d cases pass\n", n_fail ? "FAIL" : "OK", n_run - n_fail, n_run);
    return n_fail ? 1 : 0;
}
