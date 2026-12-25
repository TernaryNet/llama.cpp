// fork: a model with weights that a GPU repacks at load (extra buffer types): where each tensor goes, and that the model
// computes the same as without the repack and as the CPU. The buffers themselves: test-fork-repack-gpu.cpp.
//
// The model is written here: two llama layers of U27_1, U27_2 and U81_1 weights beside plain ones, one weight with rows
// that the repack does not take, a weight with a scale, rotated weights (prism.hadamard) and the token embedding as output
// matrix (tied). Cases:
//   - repacked, with --no-repack (use_extra_bufts off) and on the CPU, each with and without a mapped file
//   - all weights of the device repacked, the others on the CPU (overrides)
//   - a LoRA on repacked weights
//   - a saved state, continued by a model with and without the repack
//   - two devices: split by layers, and by tensors, where every weight stays plain. A Vulkan device that was chosen by its
//     number (GGML_VK_VISIBLE_DEVICES=0) is listed twice for it
// All of it also with U27_1 as the only one of these types, which a device may read without the repack, too, and without
// the rotations, which the split by tensors does not take.
//
// Devices without an extra buffer type for these weights are skipped.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"
#include "common.h"

#include "../src/llama-adapter.h"
#include "../src/llama-model.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

static const int64_t N_EMBD  = 256;
static const int64_t N_HEAD  = 4;
static const int64_t N_KV    = 2;
static const int64_t N_VOCAB = 320;
static const int64_t N_LAYER = 2;
static const int64_t N_FF    = 640; // not a multiple of the 256 weights that U27_1 repacks together

static const int N_TOKENS = 48;

// bounds of the normalized squared error: a device sums in half precision and may do it in another order, the CPU rounds the
// inputs of its products to 8 bits
static const double DEVICE_BOUND = 1e-3;
static const double CPU_BOUND    = 5e-3;

static int n_checks = 0;
static int n_failed = 0;

static void check(const std::string & what, bool ok, const std::string & detail = "") {
    printf("%-72s %s%s\n", what.c_str(), ok ? "OK" : "FAIL", detail.empty() ? "" : (" (" + detail + ")").c_str());
    fflush(stdout);
    n_checks++;
    n_failed += !ok;
}

struct tensor_file {
    std::mt19937     rng { 7 };
    ggml_context_ptr ctx;
    gguf_context_ptr gguf { gguf_init_empty() };

    tensor_file() {
        ggml_init_params params = { 16*1024*1024, nullptr, false };
        ctx.reset(ggml_init(params));
    }

    void add(const std::string & name, ggml_type type, std::vector<int64_t> ne, float mean, float stdev) {
        ggml_tensor * t = ggml_new_tensor(ctx.get(), type, (int) ne.size(), ne.data());
        ggml_set_name(t, name.c_str());
        std::normal_distribution<float> value(mean, stdev);
        std::vector<float> x(ggml_nelements(t));
        for (float & v : x) {
            v = value(rng);
        }
        if (type == GGML_TYPE_F32) {
            memcpy(t->data, x.data(), ggml_nbytes(t));
        } else {
            ggml_quantize_chunk(type, x.data(), t->data, 0, ggml_nrows(t), t->ne[0], nullptr);
        }
        gguf_add_tensor(gguf.get(), t);
    }

    void write(const std::string & path) const {
        GGML_ASSERT(gguf_write_to_file(gguf.get(), path.c_str(), false));
    }
};

// one_type: U27_1 in the place of the others, no rotations
static void write_model(const std::string & path, bool one_type) {
    const ggml_type U27_2 = one_type ? GGML_TYPE_U27_1 : GGML_TYPE_U27_2;
    const ggml_type U81_1 = one_type ? GGML_TYPE_U27_1 : GGML_TYPE_U81_1;
    tensor_file file;
    gguf_context * g = file.gguf.get();
    gguf_set_val_str(g, "general.architecture", "llama");
    gguf_set_val_u32(g, "llama.context_length", 128);
    gguf_set_val_u32(g, "llama.embedding_length", N_EMBD);
    gguf_set_val_u32(g, "llama.block_count", N_LAYER);
    gguf_set_val_u32(g, "llama.feed_forward_length", N_FF);
    gguf_set_val_u32(g, "llama.attention.head_count", N_HEAD);
    gguf_set_val_u32(g, "llama.attention.head_count_kv", N_KV);
    gguf_set_val_f32(g, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(g, "llama.rope.dimension_count", N_EMBD/N_HEAD);
    gguf_set_val_u32(g, "llama.vocab_size", N_VOCAB);
    gguf_set_val_str(g, "tokenizer.ggml.model", "no_vocab");
    if (!one_type) {
        const char * rotated[] = { "blk.0.attn_q.weight", "blk.1.ffn_down.weight" };
        const char * inverse[] = { "token_embd.weight" };
        gguf_set_val_u32 (g, "prism.hadamard.version", 2);
        gguf_set_val_bool(g, "prism.hadamard.tied_output", true);
        gguf_set_val_u32 (g, "prism.hadamard.block_size", 64);
        gguf_set_val_str (g, "prism.hadamard.transform", "normalized-sylvester-walsh-hadamard");
        gguf_set_val_str (g, "prism.hadamard.axis", "input-last-dimension");
        gguf_set_val_str (g, "prism.hadamard.sign_mode", "identity");
        gguf_set_arr_str (g, "prism.hadamard.weight_names", rotated, 2);
        gguf_set_arr_str (g, "prism.hadamard.inverse_weight_names", inverse, 1);
    }

    // columns of about unit length
    const float in  = 1.0f/std::sqrt((float) N_EMBD);
    const int64_t n_kv = N_EMBD/N_HEAD*N_KV;
    file.add("token_embd.weight",  GGML_TYPE_U27_1, { N_EMBD, N_VOCAB }, 0.0f, 1.0f);
    file.add("output_norm.weight", GGML_TYPE_F32,   { N_EMBD },          1.0f, 0.1f);
    for (int il = 0; il < N_LAYER; il++) {
        const std::string blk = "blk." + std::to_string(il) + ".";
        file.add(blk + "attn_norm.weight",   GGML_TYPE_F32,   { N_EMBD },           1.0f, 0.1f);
        file.add(blk + "attn_q.weight",      GGML_TYPE_U27_1, { N_EMBD, N_EMBD },   0.0f, in);
        file.add(blk + "attn_k.weight",      U27_2,           { N_EMBD, n_kv },     0.0f, in);
        file.add(blk + "attn_v.weight",      GGML_TYPE_Q8_0,  { N_EMBD, n_kv },     0.0f, in);
        file.add(blk + "attn_output.weight", U81_1,           { N_EMBD, N_EMBD },   0.0f, in);
        file.add(blk + "ffn_norm.weight",    GGML_TYPE_F32,   { N_EMBD },           1.0f, 0.1f);
        file.add(blk + "ffn_gate.weight",    GGML_TYPE_U27_1, { N_EMBD, N_FF },     0.0f, in);
        file.add(blk + "ffn_up.weight",      GGML_TYPE_U27_1, { N_EMBD, N_FF },     0.0f, in);
        file.add(blk + "ffn_up.scale",       GGML_TYPE_F32,   { N_FF },             1.0f, 0.2f);
        // the rows of the first one stay plain
        file.add(blk + "ffn_down.weight", il == 0 ? GGML_TYPE_U27_1 : U81_1, { N_FF, N_EMBD }, 0.0f, in);
    }
    file.write(path);
}

static void write_lora(const std::string & path) {
    tensor_file file;
    gguf_context * g = file.gguf.get();
    gguf_set_val_str(g, "general.architecture", "llama");
    gguf_set_val_str(g, "general.type", "adapter");
    gguf_set_val_str(g, "adapter.type", "lora");
    gguf_set_val_f32(g, "adapter.lora.alpha", 4.0f);
    const int64_t rank = 4;
    const struct { const char * name; int64_t n_in; int64_t n_out; } weights[] = {
        { "blk.0.attn_q.weight",      N_EMBD,  N_EMBD  }, // U27_1
        { "blk.0.attn_v.weight",      N_EMBD,  N_EMBD/N_HEAD*N_KV }, // plain
        { "blk.1.attn_output.weight", N_EMBD,  N_EMBD  }, // U81_1
        { "blk.1.ffn_up.weight",      N_EMBD,  N_FF    }, // U27_1 with a scale
    };
    for (const auto & w : weights) {
        file.add(std::string(w.name) + ".lora_a", GGML_TYPE_F32, { w.n_in, rank },  0.0f, 0.1f);
        file.add(std::string(w.name) + ".lora_b", GGML_TYPE_F32, { rank, w.n_out }, 0.0f, 0.1f);
    }
    file.write(path);
}

static bool is_extra(ggml_backend_buffer_type_t buft) {
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr; // none for a split over devices
    auto get_extra_bufts = !reg ? nullptr : (ggml_backend_dev_get_extra_bufts_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    for (ggml_backend_buffer_type_t * extra = get_extra_bufts ? get_extra_bufts(dev) : nullptr; extra && *extra; extra++) {
        if (*extra == buft) {
            return true;
        }
    }
    return false;
}

static ggml_backend_buffer_type_t buft_of(const ggml_tensor * t) {
    return ggml_backend_buffer_get_type(t->buffer);
}

struct load_options {
    std::vector<ggml_backend_dev_t> devices; // empty: the CPU
    bool                            repack = true;
    bool                            mmap   = true;
    enum llama_split_mode           split  = LLAMA_SPLIT_MODE_LAYER;
    std::vector<const char *>       on_cpu; // patterns of tensors that stay on the CPU
};

static llama_model_ptr load(const std::string & path, const load_options & opts) {
    std::vector<ggml_backend_dev_t> devices = opts.devices;
    devices.push_back(nullptr);
    std::vector<llama_model_tensor_buft_override> overrides;
    for (const char * pattern : opts.on_cpu) {
        overrides.push_back({ pattern, ggml_backend_cpu_buffer_type() });
    }
    overrides.push_back({ nullptr, nullptr });
    const std::vector<float> split(llama_max_devices(), 1.0f);

    llama_model_params params = llama_model_default_params();
    params.devices               = devices.data();
    params.n_gpu_layers          = opts.devices.empty() ? 0 : 99;
    params.split_mode            = opts.split;
    params.tensor_split          = split.data();
    params.load_mode             = opts.mmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;
    params.use_extra_bufts       = opts.repack;
    params.tensor_buft_overrides = opts.on_cpu.empty() ? nullptr : overrides.data();
    llama_model_ptr model(llama_model_load_from_file(path.c_str(), params));
    GGML_ASSERT(model);
    return model;
}

static llama_context_ptr new_context(llama_model * model) {
    llama_context_params params = llama_context_default_params();
    params.n_ctx           = 64;
    params.n_threads       = 4;
    params.n_threads_batch = 4;
    llama_context_ptr ctx(llama_init_from_model(model, params));
    GGML_ASSERT(ctx);
    return ctx;
}

static std::vector<llama_token> tokens() {
    std::vector<llama_token> ids(N_TOKENS);
    for (int i = 0; i < N_TOKENS; i++) {
        ids[i] = (i*37 + 11) % N_VOCAB;
    }
    return ids;
}

// the logits of tokens [from, to), in batches of n_batch
static std::vector<float> decode(llama_context * ctx, int from, int to, int n_batch) {
    const std::vector<llama_token> ids = tokens();
    std::vector<float> logits;
    for (int i = from; i < to; i += n_batch) {
        const int n = std::min(n_batch, to - i);
        common_batch batch(ctx);
        for (int j = 0; j < n; j++) {
            batch.add(ids[i + j], i + j, 0, true);
        }
        GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
        for (int j = 0; j < n; j++) {
            const float * l = llama_get_logits_ith(ctx, j);
            logits.insert(logits.end(), l, l + N_VOCAB);
        }
    }
    return logits;
}

// a prompt of several tokens, then one token at a time
static std::vector<float> run(llama_context * ctx) {
    std::vector<float> logits = decode(ctx, 0, N_TOKENS/2, N_TOKENS);
    const std::vector<float> rest = decode(ctx, N_TOKENS/2, N_TOKENS, 1);
    logits.insert(logits.end(), rest.begin(), rest.end());
    return logits;
}

static double nmse(const std::vector<float> & got, const std::vector<float> & want) {
    GGML_ASSERT(got.size() == want.size());
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < got.size(); i++) {
        num += ((double) got[i] - want[i])*((double) got[i] - want[i]);
        den += (double) want[i]*want[i];
    }
    return num/den;
}

static void check_logits(const std::string & what, const std::vector<float> & got, const std::vector<float> & want, double bound) {
    const double error = nmse(got, want);
    char detail[64];
    snprintf(detail, sizeof(detail), "error %.1e of %.0e", error, bound);
    check(what, error <= bound, detail); // a NaN fails
}

// every weight is in an extra buffer type exactly if the options and its type ask for it
static void check_places(const std::string & what, const llama_model & model, const load_options & opts, bool all_plain = false) {
    std::string wrong;
    int n_repacked = 0;
    auto look = [&](const ggml_tensor * t, bool product, bool on_cpu) {
        const bool groups = (t->type == GGML_TYPE_U27_1 || t->type == GGML_TYPE_U27_2) && t->ne[0] % 256 == 0;
        const bool wanted = !opts.devices.empty() && opts.repack && !all_plain && !on_cpu && product &&
                            (groups || (t->type == GGML_TYPE_U81_1 && t->ne[0] % 128 == 0));
        const bool device_extra = is_extra(buft_of(t)) && ggml_backend_dev_type(ggml_backend_buft_get_device(buft_of(t))) != GGML_BACKEND_DEVICE_TYPE_CPU;
        if (device_extra != wanted) {
            wrong += std::string(wrong.empty() ? "" : ", ") + t->name + " in " + ggml_backend_buft_name(buft_of(t));
        }
        n_repacked += device_extra;
    };
    const bool norms_on_cpu = !opts.on_cpu.empty();
    look(model.tok_embd,    false, true);
    look(model.output,      true,  false);
    look(model.output_norm, false, norms_on_cpu);
    for (const llama_layer & layer : model.layers) {
        for (const ggml_tensor * t : { layer.attn_norm, layer.ffn_norm }) {
            look(t, false, norms_on_cpu);
        }
        for (const ggml_tensor * t : { layer.wq, layer.wk, layer.wv, layer.wo, layer.ffn_gate, layer.ffn_up, layer.ffn_down }) {
            look(t, true, false);
        }
    }
    check(what + ": every weight where it belongs", wrong.empty(), wrong.empty() ? std::to_string(n_repacked) + " repacked" : wrong);
}

static void test_device(ggml_backend_dev_t dev, ggml_backend_dev_t second, bool one_type, const std::string & path, const std::string & path_lora) {
    const std::string name = std::string(ggml_backend_dev_name(dev)) + (one_type ? ", U27_1: " : ", all types: ");

    load_options on;
    on.devices = { dev };
    load_options off = on;
    off.repack = false;
    load_options host;

    llama_model_ptr model_on   = load(path, on);
    llama_model_ptr model_off  = load(path, off);
    llama_model_ptr model_host = load(path, host);
    check_places(name + "repack", *model_on, on);
    check_places(name + "no repack", *model_off, off);
    check(name + "tied: GET_ROWS and MUL_MAT read two tensors",
          model_on->output != model_on->tok_embd && is_extra(buft_of(model_on->output)) && !is_extra(buft_of(model_on->tok_embd)));
    ggml_backend_buffer_type_t scale_buft = buft_of(model_on->w_scales.scale.at(model_on->layers[0].ffn_up));
    check(name + "the scale of a repacked weight in the default buffer type", scale_buft == ggml_backend_dev_buffer_type(dev),
          ggml_backend_buft_name(scale_buft));

    if (!one_type) {
        bool in_default = model_on->hdmd.rot.size() == 3 && model_on->hdmd.inv.size() == 1;
        for (const auto & transforms : { model_on->hdmd.rot, model_on->hdmd.inv }) {
            for (const auto & it : transforms) {
                in_default = in_default && buft_of(it.second.rot) == ggml_backend_dev_buffer_type(dev);
            }
        }
        check(name + "rotations of repacked weights in the default buffer type", in_default);
    }

    const std::vector<float> plain    = run(new_context(model_off.get()).get());
    const std::vector<float> repacked = run(new_context(model_on.get()).get());
    const std::vector<float> on_host  = run(new_context(model_host.get()).get());
    check_logits(name + "repack against no repack", repacked, plain, DEVICE_BOUND);
    check_logits(name + "repack against the CPU", repacked, on_host, CPU_BOUND);
    check_logits(name + "no repack against the CPU", plain, on_host, CPU_BOUND);

    for (load_options opts : { on, off }) {
        opts.mmap = false;
        llama_model_ptr model = load(path, opts);
        const std::string what = name + (opts.repack ? "repack" : "no repack") + ", no mapped file";
        check_places(what, *model, opts);
        check_logits(what, run(new_context(model.get()).get()), opts.repack ? repacked : plain, 1e-12);
    }
    for (bool mmap : { true, false }) {
        // nothing is left for the default buffer type (a scale goes where its weight is)
        load_options opts = on;
        opts.mmap   = mmap;
        opts.on_cpu = { "norm", "attn_v", "ffn_up", "ffn_down" };
        llama_model_ptr model = load(path, opts);
        const std::string what = name + "only repacked weights on the device" + (mmap ? "" : ", no mapped file");
        std::string in_default;
        for (const auto & it : llama_internal_get_tensor_map(model.get())) {
            if (buft_of(it.second) == ggml_backend_dev_buffer_type(dev)) {
                in_default += " " + it.first;
            }
        }
        check(what + ": none in the default type", in_default.empty(), in_default);
        check_logits(what, run(new_context(model.get()).get()), on_host, CPU_BOUND);
    }

    // LoRA
    std::vector<std::vector<float>> with_lora;
    for (llama_model * model : { model_on.get(), model_off.get(), model_host.get() }) {
        llama_adapter_lora * lora = llama_adapter_lora_init(model, path_lora.c_str());
        GGML_ASSERT(lora);
        if (model == model_on.get()) {
            bool in_default = true;
            for (const auto & it : lora->ab_map) {
                in_default = in_default && buft_of(it.second.a) == ggml_backend_dev_buffer_type(dev) && buft_of(it.second.b) == ggml_backend_dev_buffer_type(dev);
            }
            check(name + "LoRA of repacked weights in the default buffer type", in_default && lora->ab_map.size() == 4);
        }
        llama_context_ptr ctx = new_context(model);
        float scale = 1.0f;
        GGML_ASSERT(llama_set_adapters_lora(ctx.get(), &lora, 1, &scale) == 0);
        with_lora.push_back(run(ctx.get()));
    }
    check(name + "the LoRA changes the logits", nmse(with_lora[0], repacked) > 0.05);
    check_logits(name + "LoRA, repack against no repack", with_lora[0], with_lora[1], DEVICE_BOUND);
    check_logits(name + "LoRA, repack against the CPU", with_lora[0], with_lora[2], CPU_BOUND);

    // half of the tokens, the state, the other half
    {
        llama_context_ptr ctx = new_context(model_on.get());
        decode(ctx.get(), 0, N_TOKENS/2, N_TOKENS);
        std::vector<uint8_t> state(llama_state_get_size(ctx.get()));
        GGML_ASSERT(llama_state_get_data(ctx.get(), state.data(), state.size()) == state.size());
        const std::vector<float> want(repacked.begin() + N_TOKENS/2*N_VOCAB, repacked.end());
        for (llama_model * model : { model_on.get(), model_off.get() }) {
            llama_context_ptr next = new_context(model);
            GGML_ASSERT(llama_state_set_data(next.get(), state.data(), state.size()) == state.size());
            check_logits(name + "a saved state, continued " + (model == model_on.get() ? "with" : "without") + " repack",
                         decode(next.get(), N_TOKENS/2, N_TOKENS, 1), want, DEVICE_BOUND);
        }
    }

    if (second == nullptr) {
        printf("%sone device: no split\n", name.c_str());
        return;
    }
    load_options split = on;
    split.devices = { dev, second };
    llama_model_ptr model_split = load(path, split);
    check_places(name + "layers on two devices", *model_split, split);
    check(name + "layers on two devices: a repacked weight on each",
          ggml_backend_buft_get_device(buft_of(model_split->layers[0].wq)) == dev &&
          ggml_backend_buft_get_device(buft_of(model_split->output))       == second);
    check_logits(name + "layers on two devices", run(new_context(model_split.get()).get()), repacked, DEVICE_BOUND);

    if (!one_type) {
        return; // a weight on the CPU cannot feed a cache that is split by tensors, with and without the repack
    }
    split.split = LLAMA_SPLIT_MODE_TENSOR;
    model_split = load(path, split);
    check_places(name + "tensors split over two devices", *model_split, split, /*all_plain =*/ true);
    check_logits(name + "tensors split over two devices", run(new_context(model_split.get()).get()), plain, DEVICE_BOUND);
}

int main(void) {
    // a second device, see above
    const char * devices = getenv("GGML_VK_VISIBLE_DEVICES");
    if (devices && strlen(devices) == 1) {
        const std::string twice = std::string(devices) + "," + devices;
#if defined(_WIN32)
        _putenv_s("GGML_VK_VISIBLE_DEVICES", twice.c_str());
#else
        setenv("GGML_VK_VISIBLE_DEVICES", twice.c_str(), 1);
#endif
    }
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) {
            fputs(text, stderr);
        }
    }, nullptr);
    llama_backend_init();
    ggml_backend_load_all();

    // a name of its own for each run: two may share the directory
    const std::filesystem::path dir = std::filesystem::temp_directory_path();
    const std::string name      = "test-fork-repack-model-" + std::to_string(std::random_device{}());
    const std::string path      = (dir / (name + ".gguf")).string();
    const std::string path_lora = (dir / (name + "-lora.gguf")).string();

    std::vector<ggml_backend_dev_t> devs;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU &&
            ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts")) {
            devs.push_back(dev);
        }
    }
    if (devs.empty()) {
        printf("no device with an extra buffer type: skipped\n");
        return 0;
    }
    write_lora(path_lora);
    for (bool one_type : { true, false }) {
        write_model(path, one_type);
        test_device(devs[0], devs.size() > 1 ? devs[1] : nullptr, one_type, path, path_lora);
    }
    std::filesystem::remove(path);
    std::filesystem::remove(path_lora);

    printf("%d checks, %d failed\n", n_checks, n_failed);
    return n_failed > 0;
}
