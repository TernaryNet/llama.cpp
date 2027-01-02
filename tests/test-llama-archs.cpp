#include "common.h"
#include "log.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "coded-blocks.h"
#include "ggml.h"
#include "gguf.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "llama-cpp.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <map>
#include <numeric>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static bool arch_matches(const std::string & filter, llm_arch arch) {
    if (filter.empty()) {
        return true;
    }
    return std::regex_search(llama_arch_name(arch), std::regex(filter));
}

// normalized mean squared error = mse(a, b) / mse(a, 0)
static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size());
    double mse_a_b = 0.0;
    double mse_a_0 = 0.0;

    for (size_t i = 0; i < a.size(); i++) {
        float a_i = a[i];
        float b_i = b[i];

        mse_a_b += (a_i - b_i) * (a_i - b_i);
        mse_a_0 += a_i * a_i;
    }

    return mse_a_b / mse_a_0;
}

struct tensor_data_params {
    size_t seed;
    float  stdev;
    bool   pos_invariant; // remove the dependency on the absolute position where weights allow it
    std::vector<ggml_tensor *> * tensors = nullptr; // if set, collects the model's tensors, each once
    bool loop_gate_shut = false; // the second cycle of a looped model leaves the state as it is
};

// fills the values of one tensor, the name carries whatever the property needs
typedef void (*tensor_filler)(std::vector<float> & dst, const char * name, const tensor_data_params & params);

// a pool of normal draws, generated once and reused for every model
static std::vector<float> g_normal_pool;
static const size_t NORMAL_POOL_SIZE = 16 * 1024 * 1024;

// fill the pool once; each tensor copies a slice of it
static void init_normal_pool(const size_t seed, const float stdev) {
    g_normal_pool.resize(NORMAL_POOL_SIZE);
    std::mt19937 gen(seed);
    std::normal_distribution<float> dist(0.0f, stdev);
    for (float & v : g_normal_pool) {
        v = dist(gen);
    }
}

// a normal draw keyed on a name, so that tensors which share a draw ask for the same key
static void fill_normal(std::vector<float> & dst, const char * key, const tensor_data_params &) {
    const size_t n = dst.size();
    const size_t pool_size = g_normal_pool.size();
    const size_t start = std::hash<std::string>{}(key) % pool_size;

    // copy a cyclic slice of the pool, so a tensor larger than the pool still fills
    size_t i = 0;
    size_t pos = start;
    while (i < n) {
        const size_t chunk = std::min(pool_size - pos, n - i);
        std::memcpy(dst.data() + i, g_normal_pool.data() + pos, chunk * sizeof(float));
        i += chunk;
        pos = 0;
    }
}

// Mamba A must be negative (state decay)
static void fill_ssm_a(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = -fabsf(v);
    }
}

// RoPE factors divide the frequencies, a value close to 0 gives angles too large for F32 sin/cos to stay accurate
static void fill_rope_factors(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = 1.0f + fabsf(v);
    }
}

// FFN act scales divide the activation, a value close to 0 overflows the F16 staging of the Metal mul-mat kernel
static void fill_ffn_act(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = copysignf(1.0f + fabsf(v), v);
    }
}

// a norm preserving residual gate holds alpha^2 + beta^2 == 1, and the conversion resolves both from one raw weight
// the alpha and the beta of a block share that weight, so the key drops the suffix and keeps the block
static void fill_resid_gate(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    const char * suffix = strstr(name, "_resid_");
    const bool is_beta = strstr(suffix, "_resid_beta") != nullptr;
    fill_normal(dst, std::string(name, suffix - name).c_str(), params);
    for (float & v : dst) {
        const float beta = 1.0f / (1.0f + expf(-v));
        v = is_beta ? beta : sqrtf(1.0f - beta*beta);
    }
}

// a random router bias can tie within the noise between the backends, a ramp keeps the top-k selection the same
static void fill_exp_probs_b(std::vector<float> & dst, const char *, const tensor_data_params &) {
    for (size_t i = 0; i < dst.size(); i++) {
        dst[i] = 2.0f*i;
    }
}

// SSMax scales Q by s * log(pos + 1) + b, a zero slope keeps it constant
static void fill_ssmax_s(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    if (params.pos_invariant) {
        std::fill(dst.begin(), dst.end(), 0.0f);
    } else {
        fill_normal(dst, name, params);
    }
}

// a tensor whose values hold a property of their own, matched on a substring of its name, first match wins
static const struct { const char * match; tensor_filler fill; } TENSOR_FILLERS[] = {
    { "ssmax.weight", fill_ssmax_s      },
    { "ssm_a",        fill_ssm_a        },
    { "_resid_",      fill_resid_gate   },
    { "exp_probs_b",  fill_exp_probs_b  },
    { "ffn.act",      fill_ffn_act      },
    { "rope_freqs",   fill_rope_factors },
    { "rope_factors", fill_rope_factors },
};

static void set_tensor_data(struct ggml_tensor * tensor, void * userdata) {
    const tensor_data_params & params = *(const tensor_data_params *) userdata;
    if (params.tensors) {
        params.tensors->push_back(tensor);
    }

    tensor_filler fill = fill_normal;
    for (const auto & filler : TENSOR_FILLERS) {
        if (strstr(tensor->name, filler.match) != nullptr) {
            fill = filler.fill;
            break;
        }
    }

    std::vector<float> tmp(ggml_nelements(tensor));
    fill(tmp, tensor->name, params);
    if (params.loop_gate_shut && strstr(tensor->name, "loop_gate_1") != nullptr) {
        std::fill(tmp.begin(), tmp.end(), strstr(tensor->name, "bias") != nullptr ? -1e9f : 0.0f);
    }

    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp16(tmp.size());
        for (size_t i = 0; i < tmp.size(); i++) {
            tmp16[i] = ggml_fp32_to_fp16(tmp[i]);
        }
        ggml_backend_tensor_set(tensor, tmp16.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("fatal error");
    }
}

static void usage(char ** argv) {
    LOG("Usage: %s [options]\n\n", argv[0]);
    LOG("Options:\n");
    LOG("  -a, --arch <arch|regex>  Run only matching LLM architectures (default: all supported)\n");
    LOG("  -s, --seed <seed>        Set the random seed for tensor initialization and token generation\n");
    LOG("  -d, --stdev <stdev>      Set the standard deviation of the tensor initialization distribution (default: 0.1f)\n");
    LOG("  -o, --out <dir>          Save generated test models to <dir> instead of running backend tests\n");
    LOG("  -v <N>                   Set log verbosity level\n");
    LOG("  -b, --backend <backend>  Run only on the given backend device\n");
    LOG("  --rpc <endpoints>        Add RPC servers (comma-separated host:port), must precede -b\n");
    LOG("  --kv-shift               Check K-shift against a decode at the shifted positions (CPU only)\n");
    LOG("  --tiers                  Check MoE models with their expert stacks split into plain and rich stacks\n");
    LOG("  --swa-unified            Check sliding windows in a unified KV cache (CPU only)\n");
    LOG("  --hadamard               Check models with Hadamard-folded weights (prism.hadamard) against the unfolded model\n");
    LOG("  --coded                  Check models in the coded types (C3_1, C5_1, C9_1, C27_1) against the same values in F32\n");
    LOG("  --kv-rows                Check the models that read a unified KV cache through lists of cells against masks over the whole cache\n");
    LOG("  --loopcd                 Check LoopCD: off, its formula, a weight a sequence, and that other models refuse it\n");
    LOG("  -h, --help               Show this help message\n\n");
    LOG("Examples:\n");
    LOG("  %s\n", argv[0]);
    LOG("  %s -a qwen35moe\n", argv[0]);
    LOG("  %s -a deepseek4 -o tests/test-models/\n", argv[0]);
    LOG("  %s -a cohere2moe -v 5\n", argv[0]);
}

static std::vector<llama_token> get_tokens(const uint32_t n_tokens, const uint32_t n_vocab, const size_t seed){
    std::mt19937 gen(seed);
    std::uniform_int_distribution<> dis(0, n_vocab - 1);
    std::vector<llama_token> ret;
    ret.reserve(n_tokens);
    for (uint32_t i = 0; i < n_tokens; i++) {
        ret.push_back(dis(gen));
    }
    return ret;
}

// a CPU buffer type that is not host memory, e.g. experts read from a file on demand
// the base cannot be dereferenced, so a read through tensor->data crashes; the data is only accessible with set_tensor/get_tensor
static constexpr uintptr_t NON_HOST_BASE = 0x1000;

static uint8_t * non_host_data(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, size_t offset) {
    return (uint8_t *) buffer->context + ((uintptr_t) tensor->data - NON_HOST_BASE) + offset;
}

static ggml_backend_buffer_type_t non_host_buffer_type() {
    static ggml_backend_buffer_i buffer_iface = {
        /* .free_buffer   = */ [](ggml_backend_buffer_t buffer) { free(buffer->context); },
        /* .get_base      = */ [](ggml_backend_buffer_t) { return (void *) NON_HOST_BASE; },
        /* .init_tensor   = */ nullptr,
        /* .memset_tensor = */ [](ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
            memset(non_host_data(buffer, tensor, offset), value, size);
        },
        /* .set_tensor    = */ [](ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
            memcpy(non_host_data(buffer, tensor, offset), data, size);
        },
        /* .get_tensor    = */ [](ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
            memcpy(data, non_host_data(buffer, tensor, offset), size);
        },
        /* .set_tensor_2d = */ nullptr,
        /* .get_tensor_2d = */ nullptr,
        /* .cpy_tensor    = */ nullptr,
        /* .clear         = */ [](ggml_backend_buffer_t buffer, uint8_t value) { memset(buffer->context, value, buffer->size); },
        /* .reset         = */ nullptr,
        /* .set_tensor_n  = */ nullptr,
        /* .get_tensor_n  = */ nullptr,
        /* .cpy_tensor_n  = */ nullptr,
    };
    static ggml_backend_buffer_type buft = {
        /* .iface = */ {
            /* .get_name         = */ [](ggml_backend_buffer_type_t) { return "NonHost"; },
            /* .alloc_buffer     = */ [](ggml_backend_buffer_type_t buft, size_t size) {
                return ggml_backend_buffer_init(buft, buffer_iface, calloc(1, size), size);
            },
            /* .alloc_buffer_n   = */ nullptr,
            /* .get_alignment    = */ [](ggml_backend_buffer_type_t) { return (size_t) 64; },
            /* .get_max_size     = */ nullptr,
            /* .get_alloc_size   = */ nullptr,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host          = */ nullptr,
        },
        /* .device  = */ ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU),
        /* .context = */ nullptr,
    };
    return &buft;
}

static bool supports_moe_cache(ggml_backend_dev_t dev) {
    ggml_init_params params = {
        /*.mem_size   =*/ 8*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx(ggml_init(params));

    ggml_tensor * bank    = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 192, 128, 5);
    ggml_tensor * experts = ggml_view_3d(ctx.get(), bank, 192, 128, 4, bank->nb[1], bank->nb[2], 0);
    ggml_tensor * cur     = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 192, 2, 2);
    ggml_tensor * ids     = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 2, 2);

    return ggml_backend_dev_supports_op(dev, ggml_mul_mat_id(ctx.get(), experts, cur, ids));
}

// MoE archs that are also tested with the experts in host memory
static bool host_experts_test(const llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_INKLING2_LOOP:
            return true;
        default:
            return false;
    }
}

// writes arch-resolved GGUF keys into the fixture context, the test-side equivalent of llama_model_saver
struct kv_writer {
    struct gguf_context * gguf_ctx;
    const llm_arch        arch;

    kv_writer(enum llm_arch arch, struct gguf_context * gguf_ctx) : gguf_ctx(gguf_ctx), arch(arch) {}

    void add_kv(enum llm_kv key, uint32_t     value) { gguf_set_val_u32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, int32_t      value) { gguf_set_val_i32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, uint64_t     value) { gguf_set_val_u64 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, float        value) { gguf_set_val_f32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, bool         value) { gguf_set_val_bool(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, const char * value) { gguf_set_val_str (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }

    template <typename T>
    void add_kv(enum llm_kv key, const std::vector<T> & value) {
        if (value.empty()) {
            return;
        }
        if (std::is_same<T, uint32_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT32, value.data(), value.size());
        } else if (std::is_same<T, int32_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_INT32, value.data(), value.size());
        } else if (std::is_same<T, uint64_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT64, value.data(), value.size());
        } else if (std::is_same<T, float>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_FLOAT32, value.data(), value.size());
        } else {
            GGML_ABORT("fatal error");
        }
    }

    void add_kv(enum llm_kv key, const std::vector<std::string> & value) {
        std::vector<const char *> tmp(value.size());
        for (size_t i = 0; i < value.size(); ++i) {
            tmp[i] = value[i].c_str();
        }
        gguf_set_arr_str(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), tmp.data(), tmp.size());
    }
};

// n_expert > 0 sets the expert count of a MoE model (the tier check needs more experts than a token uses)
static gguf_context_ptr get_gguf_ctx(const llm_arch arch, const bool moe, const uint32_t n_layer_min = 0, const uint32_t n_expert = 0) {
    gguf_context_ptr ret(gguf_init_empty());
    kv_writer ms(arch, ret.get());
    const uint32_t n_ctx = 256;

    uint32_t n_vocab = 128;
    uint32_t n_embd  = 256;
    uint32_t n_head  = 2;
    uint32_t n_ff    = 384;
    uint32_t n_layer = 2;
    if (arch == LLM_ARCH_LLAMA4) {
        n_layer = 4; // hparams.n_no_rope_layer_step is hard-coded to 4
    } else if (arch == LLM_ARCH_MAION_CODER) {
        n_head = 4;
        n_layer = 4; // dense and MoE layers, each with local and full attention
    } else if (arch == LLM_ARCH_GEMMA4) {
        // TODO: expand coverage to both GQA and MQA (see https://github.com/ggml-org/llama.cpp/pull/31401#pullrequestreview-5710165130)
        n_head = 4;
        n_layer = 10; // last 5 layers reuse KV, both SWA and full attention
    } else if (arch == LLM_ARCH_GEMMA3N) {
        n_embd = 64;
        n_head = 1;
        n_ff   = 96;
        n_layer = 22; // hparams.n_layer_kv_from_start = 20 is hardcoded
    } else if (arch == LLM_ARCH_LFM3) {
        n_layer = 3;
    } else if (arch == LLM_ARCH_DEEPSEEK4) {
        // head size 64 so that GPU flash attention kernels support the model
        n_embd  = 512;
        n_head  = 8;
        n_ff    = 1024;
        n_layer = 4;
    } else if (arch == LLM_ARCH_DEEPSEEK41) {
        // window-only, Engram, ratio-2 and ratio-1 sources, top-k reuse and a candidate-masked index layer
        n_embd  = 512;
        n_head  = 8;
        n_ff    = 1024;
        n_layer = 6;
    } else if (arch == LLM_ARCH_STEP35 || arch == LLM_ARCH_LAGUNA) {
        n_embd = 160; // exercise per-head tensor split granularity with head size 80
    } else if (arch == LLM_ARCH_QWEN3 || arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_AFMOE || arch == LLM_ARCH_MINICPM5_MOE || arch == LLM_ARCH_RICURSIVE) {
        n_head = 4;
    } else if (arch == LLM_ARCH_AION) {
        n_head  = 6;
        n_layer = 4;
    } else if (arch == LLM_ARCH_LIMITE) {
        n_head  = 4;
        n_layer = 4; // dense connections on the last two layers
    } else if (arch == LLM_ARCH_DEEPSEEK2
            || arch == LLM_ARCH_DEEPSEEK32
            || arch == LLM_ARCH_GLM_DSA
            || arch == LLM_ARCH_GLM_LOOP
            || arch == LLM_ARCH_DOTS3NOTE
            || arch == LLM_ARCH_KIMI_LINEAR
            || arch == LLM_ARCH_BAILINGMOE3
            || arch == LLM_ARCH_KIMI_K3
            || arch == LLM_ARCH_KIMI_K31
            || arch == LLM_ARCH_RAON1_MINI
            || arch == LLM_ARCH_MISTRAL4
            || arch == LLM_ARCH_MISTRAL_LARGE4
            || arch == LLM_ARCH_HY_V4
            || arch == LLM_ARCH_HY_V4_FLASH
            || arch == LLM_ARCH_XING4_0) {
        n_embd = 128;
        n_head = 1;
        n_ff   = 192;
        if (arch == LLM_ARCH_GLM_LOOP) {
            n_layer = 5;
        }
        if (arch == LLM_ARCH_MISTRAL_LARGE4) {
            n_layer = 4; // cover NoPE, shared indexer and KV sharing layers
        }
        if (arch == LLM_ARCH_HY_V4_FLASH) {
            n_layer = 4; // dense + MoE across both sparse and sliding attention layers
        }
    } else if (arch == LLM_ARCH_GLM5_NEXT) {
        // several heads so that -sm tensor can split them and the MLA flash attention has GQA > 1
        n_embd = 128;
        n_head = 16;
        n_ff   = 192;
    } else if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
        n_layer = 3;
    } else if (arch == LLM_ARCH_MISTRAL_LARGE5) {
        n_layer = 4; // the four kinds of block, see the pattern below
    } else if (arch == LLM_ARCH_METIS16) {
        n_layer = 4; // 2 passes over 2 physical layers, one attention and one Mamba-2
    } else if (arch == LLM_ARCH_CHAMELEON) {
        n_vocab = 10240;
    } else if (arch == LLM_ARCH_QWEN3TTS) {
        //n_vocab = 4096; // must be >= the hard-coded codec head size (3072)
        n_vocab = 3072; // TODO: should be 4096, but user code cannot get `n_vocab_out` yet [TAG_LLAMA_N_VOCAB_OUT]
    } else if (arch == LLM_ARCH_HRM_TEXT) {
        n_layer = 6; // 1 layer per stack x 2 h-cycles x (2 l-cycles + 1) cache slots
    } else if (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
        n_embd  = 128;
        n_head  = 4;
        n_ff    = 24;
        n_layer = 3;
    }

    uint32_t n_head_kv = n_head;
    if (arch == LLM_ARCH_QWEN3) {
        n_head_kv = 1; // MQA coverage
    } else if (arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_MUSE_SPARK || arch == LLM_ARCH_AFMOE || arch == LLM_ARCH_MAION_CODER ||
            arch == LLM_ARCH_BIENENELFE1 || arch == LLM_ARCH_LIMITE || arch == LLM_ARCH_GEMMA4 || arch == LLM_ARCH_RICURSIVE ||
            arch == LLM_ARCH_ZAYA1 || arch == LLM_ARCH_MINICPM5_MOE || arch == LLM_ARCH_AION) {
        n_head_kv = 2; // GQA coverage
    }
    if (arch == LLM_ARCH_BEAM) {
        n_head    = 4;
        n_head_kv = 2;
        n_layer   = 4;
    }
    n_layer = std::max(n_layer, n_layer_min);
    const uint32_t n_embd_head = arch == LLM_ARCH_AION
        ? 64
        : (arch == LLM_ARCH_MINICPM5_MOE ? 2 : 1) * n_embd / n_head;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,      llama_arch_name(arch));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,            n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,          n_embd);
    ms.add_kv(LLM_KV_FEATURES_LENGTH,           n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,               n_layer);
    ms.add_kv(LLM_KV_LEADING_DENSE_BLOCK_COUNT, uint32_t(1));

    if (arch == LLM_ARCH_K2_HORIZON) {
        ms.add_kv(LLM_KV_ROPE_SCALING_YARN_BETA_FAST, 128.0f);
        ms.add_kv(LLM_KV_ROPE_SCALING_YARN_BETA_SLOW,   4.0f);
    }

    if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
        std::vector<uint32_t> n_ff_per_layer;
        n_ff_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            n_ff_per_layer.push_back(il <= 1 ? 0 : n_ff);
        }
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, n_ff_per_layer);
    } else {
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, n_ff);
    }

    ms.add_kv(LLM_KV_USE_PARALLEL_RESIDUAL,   false);
    ms.add_kv(LLM_KV_LOGIT_SCALE,             1.0f);
    ms.add_kv(LLM_KV_TIME_MIX_EXTRA_DIM,      uint32_t(64));
    ms.add_kv(LLM_KV_TIME_DECAY_EXTRA_DIM,    uint32_t(128));
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL, uint32_t(2));

    if (arch == LLM_ARCH_PLAMO2 || arch == LLM_ARCH_JAMBA || arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE ||
            arch == LLM_ARCH_GRANITE_HYBRID || arch == LLM_ARCH_LFM2 || arch == LLM_ARCH_LFM2MOE || arch == LLM_ARCH_LFM3 ||
            arch == LLM_ARCH_KIMI_LINEAR || arch == LLM_ARCH_BAILINGMOE3 || arch == LLM_ARCH_KIMI_K3 || arch == LLM_ARCH_KIMI_K31 ||
            arch == LLM_ARCH_GLM5_NEXT || arch == LLM_ARCH_HY_V4_FLASH || arch == LLM_ARCH_RAON1_MINI
            ) {
        GGML_ASSERT(n_layer >= 2);
        std::vector<uint32_t> n_head_per_layer;
        n_head_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            // hy_v4_flash: the odd layers are sliding-window, with twice the heads
            // plamo2: the first layer is recurrent, like in the released models
            n_head_per_layer.push_back(arch == LLM_ARCH_HY_V4_FLASH
                    ? (il % 2 ? 2*n_head : n_head)
                    : (il == (arch == LLM_ARCH_PLAMO2 ? 0u : 1u) ? 0 : n_head));
        }
        // GLM5 next KDA heads come from the uniform head count, only head_count_kv is per layer.
        if (arch == LLM_ARCH_GLM5_NEXT || arch == LLM_ARCH_RAON1_MINI) {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
            // the MLA cache holds one latent head
            for (uint32_t & n : n_head_per_layer) {
                n = std::min(n, uint32_t(1));
            }
        } else {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head_per_layer);
        }
        if (arch == LLM_ARCH_HY_V4_FLASH) {
            // MLA-as-MQA: one latent KV head on every layer, whatever the query head count
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, uint32_t(1));
        } else {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_per_layer);
        }
    } else if (arch == LLM_ARCH_METIS16) {
        // the layer types repeat in every pass
        std::vector<uint32_t> n_head_kv_per_layer;
        n_head_kv_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            n_head_kv_per_layer.push_back(il % 2 == 0 ? n_head_kv : 0);
        }
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_kv_per_layer);
    } else {
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) ? uint32_t(1) : n_head_kv);
    }

    ms.add_kv(LLM_KV_ATTENTION_MAX_ALIBI_BIAS, 8.0f);
    if (arch == LLM_ARCH_AION) {
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,   n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, n_embd_head);
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,   n_embd_head);
    } else if (arch == LLM_ARCH_PLAMO2) {
        // no heads on the first layer, the head size comes from the metadata
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,   n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, n_embd_head);
    } else if (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) {
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,   n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, n_embd_head);
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,   n_embd_head/2);
    } else if (arch == LLM_ARCH_DEEPSEEK2
            || arch == LLM_ARCH_DEEPSEEK32
            || arch == LLM_ARCH_GLM_DSA
            || arch == LLM_ARCH_GLM_LOOP
            || arch == LLM_ARCH_DOTS3NOTE
            || arch == LLM_ARCH_KIMI_LINEAR
            || arch == LLM_ARCH_BAILINGMOE3
            || arch == LLM_ARCH_KIMI_K3
            || arch == LLM_ARCH_KIMI_K31
            || arch == LLM_ARCH_RAON1_MINI
            || arch == LLM_ARCH_GLM5_NEXT
            || arch == LLM_ARCH_HY_V4
            || arch == LLM_ARCH_HY_V4_FLASH
            || arch == LLM_ARCH_MISTRAL4
            || arch == LLM_ARCH_MISTRAL_LARGE4
            || arch == LLM_ARCH_XING4_0) {
        // GLM5 next MLA is nope only, the cache row is the compressed latent alone.
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,       arch == LLM_ARCH_GLM5_NEXT ? uint32_t(512) : uint32_t(576));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,     uint32_t(512));
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       arch == LLM_ARCH_GLM5_NEXT ? uint32_t(0) : uint32_t(64));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   uint32_t(192));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, uint32_t(128));
        if (arch == LLM_ARCH_DOTS3NOTE) {
            // SWA layers reuse the same MLA geometry as the full layers in this fixture
            ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK_SWA,     uint32_t(512));
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,       uint32_t(576));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,     uint32_t(512));
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA_SWA,   uint32_t(192));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA_SWA, uint32_t(128));
            ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,             10000.0f);
            // indexer on the full-attention layers (inverse of the swa pattern)
            std::vector<uint32_t> indexer_types;
            indexer_types.reserve(n_layer);
            for (uint32_t il = 0; il < n_layer; il++) {
                indexer_types.push_back(il % 2 ? 0 : 1);
            }
            ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
        }
    } else if (arch == LLM_ARCH_MINIMAX_M3) {
        // partial rotary: n_rot must not exceed the indexer key length (64)
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       uint32_t(64));
    }
    if (arch == LLM_ARCH_SENSENOVA_U1) {
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SPATIAL, 10000.0f);
    }

    if (arch == LLM_ARCH_XING4_0) {
        // Manifold-Constrained Hyper-Connections (MHC) multi-residual-stream blocks
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,               uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(20));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,             1e-6f);
    }
    ms.add_kv(LLM_KV_ATTENTION_CLAMP_KQV,              1.0f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,      1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_LATENT_NORM_RMS_EPS,    1e-6f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_GROUPS,       uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,            (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) ? uint32_t(64) : uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK,           uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_RELATIVE_BUCKETS_COUNT, uint32_t(8));
    if (arch == LLM_ARCH_GLM_LOOP) {
        ms.add_kv(LLM_KV_LOOP_START, uint32_t(2));
        ms.add_kv(LLM_KV_LOOP_END,   uint32_t(4));
        ms.add_kv(LLM_KV_LOOP_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, std::vector<uint32_t>({1, 0, 1, 0, 0}));
    }
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,         n_ctx/8);

    if (arch == LLM_ARCH_AION) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>{1, 0, 1, 1});
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE,                  32000.0f);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,              10000.0f);
        ms.add_kv(LLM_KV_ROPE_SCALING_TYPE,               "yarn");
        ms.add_kv(LLM_KV_ROPE_SCALING_FACTOR,             16.0f);
        ms.add_kv(LLM_KV_ROPE_SCALING_ORIG_CTX_LEN,       uint32_t(16));
    } else if (arch == LLM_ARCH_MAION_CODER) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>{1, 1, 0, 0});
    } else if (arch == LLM_ARCH_GEMMA4) {
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,      n_embd/2);
        ms.add_kv(LLM_KV_ATTENTION_SHARED_KV_LAYERS,      uint32_t(5));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,        n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,      n_embd_head);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,              10000.0f);
        // SWA pattern: every 5th layer is full attention (matches E2B layer_types)
        std::vector<uint32_t> pattern;
        pattern.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            pattern.push_back((il + 1) % 5 != 0);
        }
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
    } else if (arch == LLM_ARCH_COHERE2MOE || arch == LLM_ARCH_MIMO2 || arch == LLM_ARCH_STEP35 || arch == LLM_ARCH_SPARK2_5 ||
            arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_MUSE_SPARK || arch == LLM_ARCH_GRANITE_SWA || arch == LLM_ARCH_DOTS3NOTE ||
            arch == LLM_ARCH_BIENENELFE1 || arch == LLM_ARCH_MAPLE || arch == LLM_ARCH_FLINT || arch == LLM_ARCH_BEAM || arch == LLM_ARCH_ERGO || arch == LLM_ARCH_RICURSIVE || arch == LLM_ARCH_DOMYN_EDGE ||
            arch == LLM_ARCH_HY_V4_FLASH) {
        std::vector<uint32_t> pattern;
        pattern.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            pattern.push_back(il % 2);
        }
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
        if (arch == LLM_ARCH_FLINT || arch == LLM_ARCH_DOMYN_EDGE) {
            ms.add_kv(LLM_KV_ATTENTION_ROPE_PATTERN, pattern);
        }
        if (arch == LLM_ARCH_DOMYN_EDGE) {
            // SWA (rope) layers use a smaller head dim than the full-attention (nope) layers
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,   n_embd_head/2);
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA, n_embd_head/2);
            ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT_SWA, n_embd_head/2);
        }
    } else if (arch == LLM_ARCH_LFM3) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>({0, 0, 1}));
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,               10000.0f);
    } else if (arch == LLM_ARCH_QUARK) {
        // three local layers, then a global one
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>({1, 1, 1, 0}));
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,               10000.0f);
    } else {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, uint32_t(2));
    }

    if (arch == LLM_ARCH_MUSE_SPARK) {
        ms.add_kv(LLM_KV_POST_NORM_EPS,           1e-5f);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,      10000.0f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING, 30.0f);
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,         n_embd/2);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,    1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,     true);
    }

    if (arch == LLM_ARCH_BIENENELFE1 || arch == LLM_ARCH_LIMITE) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, false);
    }

    if (arch == LLM_ARCH_RAON1_MINI) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE, 1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT, uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON, 1e-5f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
    }

    // MSA requires one indexer head per GQA (KV) head, unlike the DSA archs where the
    // indexer head count is independent of the main attention head count.
    if (arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_GLM5_NEXT) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,    uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,  1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK, uint32_t(8));
        // without this the QSA layers fall back to dense and go uncovered
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, std::vector<uint32_t>(n_layer, 4));

        // has_cell_ext() needs ple_n_heads here: the indexer cache serializes no ext without it
        const uint32_t ple_ngram_size      = 3;
        const uint32_t ple_heads_per_ngram = 2;
        const uint32_t ple_n_heads         = (ple_ngram_size - 1)*ple_heads_per_ngram;
        GGML_ASSERT(n_embd % ple_n_heads == 0);
        const uint32_t ple_head_dim = n_embd/ple_n_heads;

        std::vector<uint64_t> ple_head_offsets(ple_n_heads);
        std::vector<uint64_t> ple_head_vocab_sizes(ple_n_heads, n_vocab);
        for (uint32_t h = 0; h < ple_n_heads; h++) {
            ple_head_offsets[h] = uint64_t(h)*n_vocab;
        }

        // the PLE history lives in the recurrent cache, so it must sit on a linear attention layer
        ms.add_kv(LLM_KV_PLE_LAYERS,                  std::vector<uint32_t>({ 0 }));
        ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,              ple_ngram_size);
        ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,         ple_heads_per_ngram);
        ms.add_kv(LLM_KV_PLE_CONV_KERNEL,             uint32_t(4));
        ms.add_kv(LLM_KV_PLE_EOS_TOKEN_ID,            uint32_t(0));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  ple_head_dim);
        ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,       std::vector<uint64_t>({ 1, 3, 5 }));
        ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,            ple_head_offsets);
        ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,        ple_head_vocab_sizes);
    }

    // minimax-m3 keeps one indexer head per GQA head; the rest use a fixed 64 to match the fused
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,   arch == LLM_ARCH_MINIMAX_M3 ? n_head : uint32_t(64));
    // qwen4exp ropes indexer keys with the main rotary width, so its head can't be < n_rot
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,
              arch == LLM_ARCH_QWEN4EXP ? n_embd_head : uint32_t(128));

    // note: using a realistic top-k here makes the results unstable and hard to match between CPU and GPU
    //       a large value makes things deterministic since all data is selected by the indexer
    //ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        uint32_t(131072));

    ms.add_kv(LLM_KV_ATTENTION_INDEXER_BLOCK_SIZE,   uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL,        uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL_SELECT_TAIL, true);
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_LOCAL_BLOCKS, uint32_t(1));
    // mrope sections count rope pairs; Ling 3.0 VL files carry [t, h, w] sections
    // summing to n_rot / 2 (n_rot is 64 in this fixture)
    if (arch == LLM_ARCH_BAILINGMOE3) {
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({8, 12, 12, 0}));
    } else if (arch == LLM_ARCH_HY_V4_FLASH) {
        // the published files carry the VL sections, so the text model runs the M-RoPE path
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({12, 10, 10, 0}));
    } else {
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({n_embd_head/4, n_embd_head/4, n_embd_head/4, n_embd_head/4}));
    }

    if (arch == LLM_ARCH_HY_V4) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,     uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,   1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,           10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,       1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,        true);
        // layer 0 must own an indexer, the odd layers share it
        std::vector<uint32_t> indexer_types;
        indexer_types.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            indexer_types.push_back(il % 2 ? 0 : 1);
        }
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
    }

    if (arch == LLM_ARCH_HY_V4_FLASH) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,     uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,   1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,           10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,       1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,        true);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,         10000.0f);
        // the indexer lives on the non-SWA layers, the even ones here
        {
            std::vector<uint32_t> indexer_types;
            indexer_types.reserve(n_layer);
            for (uint32_t il = 0; il < n_layer; il++) {
                indexer_types.push_back(il % 2 ? 0 : 1);
            }
            ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
        }
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, uint32_t(96));

        // one Engram module on layer 1, the head offsets are the running sum of the bucket counts
        {
            // the loader reads the bucket ranges as u64 arrays
            const std::vector<uint64_t> primes = {7, 11, 13, 17};
            std::vector<uint64_t> offsets;
            uint64_t base = 0;
            for (uint64_t p : primes) {
                offsets.push_back(base);
                base += p;
            }
            ms.add_kv(LLM_KV_PLE_LAYERS,                  std::vector<uint32_t>({1}));
            ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,              uint32_t(3));
            ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,         uint32_t(2));
            ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  uint32_t(32));
            // n_modules * ngram_size multipliers, odd as the reference derives them
            ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,       std::vector<uint64_t>({3, 5, 7}));
            ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,            offsets);
            ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,        primes);
            ms.add_kv(LLM_KV_ENGRAM_PAD_TOKEN_ID,         uint32_t(1));
            std::vector<int32_t> token_map(n_vocab);
            for (uint32_t t = 0; t < n_vocab; t++) {
                token_map[t] = (int32_t) t;
            }
            ms.add_kv(LLM_KV_ENGRAM_TOKEN_MAP,            token_map);
        }
    }

    if (arch == LLM_ARCH_LLAMA4) {
        // NoPE layer in the middle instead of the default "every 4th layer", to exercise loading and the K-shift path with a non-default pattern
        ms.add_kv(LLM_KV_ATTENTION_ROPE_PATTERN, std::vector<uint32_t>({1, 0, 1, 1}));
    }

    if (arch == LLM_ARCH_MISTRAL_LARGE4) {
        // layer 3 reads the KV cache of layer 2, both are NoPE
        ms.add_kv(LLM_KV_ATTENTION_ROPE_PATTERN,     std::vector<uint32_t>({1, 1, 0, 0}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES,    std::vector<uint32_t>({1, 0, 1, 1}));
        ms.add_kv(LLM_KV_ATTENTION_KV_SOURCE_MAP,    std::vector<uint32_t>({0, 1, 2, 2}));
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,    30.0f);
    }

    if (arch == LLM_ARCH_DEEPSEEK4) {
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,          uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,            uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,             std::vector<uint32_t>({0, 0, 4, 128}));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,     160000.0f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS,  uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,              1.0e-6f);
        ms.add_kv(LLM_KV_HASH_LAYER_COUNT,                      uint32_t(0));
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,                      10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,                  1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                   true);
    }

    if (arch == LLM_ARCH_DEEPSEEK41) {
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,          uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,            uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,             std::vector<uint32_t>({0, 0, 2, 2, 1, 1}));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,     160000.0f);
        ms.add_kv(LLM_KV_ATTENTION_KV_SOURCE_LAYERS,            std::vector<uint32_t>({2, 4}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_SOURCE_LAYERS,       std::vector<uint32_t>({2, 4, 5}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_SOURCE_LAYER, int32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_TOP_K_BLOCKS, uint32_t(4096));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_BLOCK_SIZE,   uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS,  uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,              1.0e-6f);
        ms.add_kv(LLM_KV_HASH_LAYER_COUNT,                      uint32_t(0));
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,                      10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,                  1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                   true);
        std::vector<int32_t> token_map(n_vocab);
        for (uint32_t i = 0; i < n_vocab; ++i) {
            token_map[i] = (int32_t) (i % 61);
        }
        ms.add_kv(LLM_KV_PLE_LAYERS,                   std::vector<uint32_t>({1, 3}));
        ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,               uint32_t(3));
        ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,          uint32_t(2));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,   uint32_t(64));
        ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,        std::vector<uint64_t>({ 76632096046245ull, 4839876093313ull, 35959672319349ull,
                                                                               67716810739261ull, 51510806800915ull, 30921347202721ull }));
        ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,             std::vector<uint64_t>({0, 101, 204, 311, 420, 533, 660, 791}));
        ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,         std::vector<uint64_t>({101, 103, 107, 109, 113, 127, 131, 137}));
        ms.add_kv(LLM_KV_ENGRAM_PAD_TOKEN_ID,          uint32_t(2));
        ms.add_kv(LLM_KV_ENGRAM_TOKEN_MAP,             token_map);
    }

    if (arch == LLM_ARCH_HRM_TEXT) {
        // 6 cache slots alias 2 physical blocks: 1 low-stack layer + 1 high-stack layer
        ms.add_kv(LLM_KV_HRM_LAYERS_PER_STACK, uint32_t(1));
        ms.add_kv(LLM_KV_HRM_H_CYCLES,         uint32_t(2));
        ms.add_kv(LLM_KV_HRM_L_CYCLES,         uint32_t(2));
    }

    if (arch == LLM_ARCH_MAPLE) {
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP, 7.0f);
    }

    if (arch == LLM_ARCH_RICURSIVE) {
        std::vector<float> swiglu_clamp;
        swiglu_clamp.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            // the random weight scales keep the FFN activations small, a small limit still clamps so the roundtrip checks the per-layer values
            swiglu_clamp.push_back(il % 3 == 1 ? 0.0f : 1e-3f);
        }
        ms.add_kv(LLM_KV_EMBEDDING_SCALE, 16.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP,    swiglu_clamp);
    }

    if (arch == LLM_ARCH_METIS16) {
        ms.add_kv(LLM_KV_METIS_PASS_COUNT,               uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,         uint32_t(4));
        ms.add_kv(LLM_KV_METIS_MEMORY_LENGTH,            uint32_t(64));
        ms.add_kv(LLM_KV_METIS_ROUTE_LENGTH,             uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_PASS_LORA_RANK,       uint32_t(8));
        ms.add_kv(LLM_KV_METIS_CONTINUATION_LOGIT_LIMIT, 4.0f);
        ms.add_kv(LLM_KV_SSM_NORM_EPS,                   1e-5f);
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,                n_embd/2);
    }

    if (arch == LLM_ARCH_LIMITE) {
        ms.add_kv(LLM_KV_ATTENTION_SCALE,             0.1f);
        ms.add_kv(LLM_KV_ATTENTION_XSA_EPS,           1e-4f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SIGMOID_CAPPING, std::vector<float>({23.0f, 5.0f, 7.5f}));
        ms.add_kv(LLM_KV_MUDD_FEED_FORWARD_LENGTH,    uint32_t(8));
        ms.add_kv(LLM_KV_MUDD_TAP_COUNT,              uint32_t(2));
        ms.add_kv(LLM_KV_MUDD_TAP_INDICES,            std::vector<int32_t>({-1, -1, -1, -1, 0, 2, 1, 3}));
    }

    if (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
        const bool loop = arch == LLM_ARCH_INKLING2_LOOP;
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_LENGTH,   uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_EXTENT,   uint32_t(16));
        ms.add_kv(LLM_KV_ATTENTION_QK_CLIP,           0.25f);
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_CLIP,     0.1f);
        ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_FLOOR,   uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_ALPHA,   0.1f);
        ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,         uint32_t(2));
        if (loop) {
            // prelude 0, core 1, coda 2; the loader adds slot 3 for the second pass over the core
            ms.add_kv(LLM_KV_LOOP_START,     uint32_t(1));
            ms.add_kv(LLM_KV_LOOP_END,       uint32_t(2));
            ms.add_kv(LLM_KV_LOOP_COUNT,     uint32_t(2));
            ms.add_kv(LLM_KV_LOOP_GATE_RANK, uint32_t(8));
            ms.add_kv(LLM_KV_LOOP_VARYING,   false);
        }
        ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,           uint32_t(4));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                  n_vocab + 2);
        ms.add_kv(LLM_KV_VOCAB_SIZE_UNPADDED,         n_vocab);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,        0.2f);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, 0.3f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,        8.0f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     30.0f);
        ms.add_kv(LLM_KV_EXPERT_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,           uint32_t(2));
        std::vector<bool> pattern(n_layer);
        for (uint32_t i = 0; i < n_layer; ++i) {
            pattern[i] = i % 2 == 0;
        }
        std::vector<uint8_t> values(pattern.begin(), pattern.end());
        gguf_set_arr_data(ret.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN).c_str(), GGUF_TYPE_BOOL, values.data(), values.size());
    }

    // dummy tokenizer: token ids are derived from fixed-size chunks and detokenized as hex ids
    {
        std::vector<std::string> tokenizer_list(n_vocab);
        std::vector<float>       tokenizer_scores(n_vocab, 0.0f);

        ms.add_kv(LLM_KV_TOKENIZER_MODEL,         "test");
        for (uint32_t i = 0; i < n_vocab; i++) {
            tokenizer_list[i] = "tok_" + std::to_string(i);
        }
        ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokenizer_list);
        ms.add_kv(LLM_KV_TOKENIZER_SCORES, tokenizer_scores);
    }

    // ms.add_kv(LLM_KV_DENSE_2_FEAT_OUT,     n_embd);
    // ms.add_kv(LLM_KV_DENSE_3_FEAT_IN,      n_embd);

    if (moe) {
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
        ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff / 2);  // distinct from n_ff so a saver key-clobber surfaces on reload
        // a latent width distinct from n_ff_exp catches a transposed routed_down / routed_up
        ms.add_kv(LLM_KV_EXPERT_LATENT_LENGTH,       arch == LLM_ARCH_HY_V4_FLASH ? uint32_t(64) : n_ff);
        ms.add_kv(LLM_KV_INTERLEAVE_MOE_LAYER_STEP,  uint32_t(2));
        // with more experts than a ubatch uses, the copy of the used experts in host memory skips some of them
        ms.add_kv(LLM_KV_EXPERT_COUNT,               n_expert > 0 ? n_expert : uint32_t(host_experts_test(arch) ? 64 : arch == LLM_ARCH_CLOVER_MOE ? 4 : 2));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,          uint32_t(arch == LLM_ARCH_ZAYA1 ? 1 : 2)); // ZAYA routes top-1
        ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT,        uint32_t(1));

        uint32_t gating_func = 2;
        switch (arch) {
            case LLM_ARCH_MELLUM:
                gating_func = 1;
                break;
            case LLM_ARCH_DEEPSEEK4:
            case LLM_ARCH_DEEPSEEK41:
                gating_func = 4;
                break;
            default:
                break;
        }

        ms.add_kv(LLM_KV_EXPERT_GATING_FUNC,         gating_func); // sigmoid : softmax : sqrtsoftplus
        ms.add_kv(LLM_KV_EXPERT_GROUP_SCALE,         1.0f);
        ms.add_kv(LLM_KV_EXPERTS_PER_GROUP,          uint32_t(1));
        if (arch == LLM_ARCH_FLINT) {
            ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
        }
        if (arch == LLM_ARCH_K2_HORIZON) {
            ms.add_kv(LLM_KV_ATTENTION_VALUE_EXPERT_COUNT,      uint32_t(2));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_EXPERT_USED_COUNT, uint32_t(2));
        }
    }

    if (arch == LLM_ARCH_MINICPM5_MOE) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE, 3.66f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,  true);
    }

    if (arch == LLM_ARCH_BEAM) {
        ms.add_kv(LLM_KV_EXPERT_COUNT,            uint32_t(8));
        ms.add_kv(LLM_KV_EXPERT_GROUP_COUNT,      uint32_t(4));
        ms.add_kv(LLM_KV_EXPERT_GROUP_USED_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,    2.5f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,     true);
    }

    if (arch == LLM_ARCH_ERGO) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE, 2.5f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,  true);
    }

    if (arch == LLM_ARCH_MAION_CODER) {
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE, n_embd / 2);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, std::vector<uint32_t>{n_ff, n_ff / 2, n_ff, n_ff});
    }

    if (arch == LLM_ARCH_ZONOS3) {
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,            n_embd / 2);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
    }

    ms.add_kv(LLM_KV_POSNET_EMBEDDING_LENGTH,   n_embd);
    ms.add_kv(LLM_KV_POSNET_BLOCK_COUNT,        n_layer);
    ms.add_kv(LLM_KV_CONVNEXT_EMBEDDING_LENGTH, n_embd);
    ms.add_kv(LLM_KV_CONVNEXT_BLOCK_COUNT,      n_layer);
    ms.add_kv(LLM_KV_XIELU_ALPHA_N,             1.0f);
    ms.add_kv(LLM_KV_XIELU_ALPHA_P,             1.0f);
    ms.add_kv(LLM_KV_XIELU_BETA,                1.0f);
    ms.add_kv(LLM_KV_XIELU_EPS,                 1.0e-7f);
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,            arch == LLM_ARCH_QWEN3NEXT || arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_CLOVER_MOE || arch == LLM_ARCH_ZONOS3 ? 256 : 2*n_embd);
    ms.add_kv(LLM_KV_ROUTER_HIDDEN_SIZE,        n_embd);
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,           uint32_t(arch == LLM_ARCH_ZAYA1 ? 2 : 4)); // ZAYA CCA convs have kernel 2
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,            uint32_t(128));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,        n_head);
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,           arch == LLM_ARCH_PLAMO2 ? 0 : uint32_t(2));
    if (arch == LLM_ARCH_NEMOCHONK) {
        std::vector<uint32_t> kv(n_layer), ff(n_layer), ff_exp(n_layer);
        kv[1] = 1;
        ff[0] = ff_exp[1] = n_ff;
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, kv);
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, ff);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, ff_exp);
        ms.add_kv(LLM_KV_SSM_INNER_SIZE,        n_head*64);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT, uint32_t(3));
        ms.add_kv(LLM_KV_ROUTER_BIAS_SPACE,     "logit");
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,       n_embd/2);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,  3.16f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,   true);
    }
    ms.add_kv(LLM_KV_KDA_HEAD_DIM,              uint32_t(128));
    ms.add_kv(LLM_KV_KDA_SAFE_GATE,             true);
    ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND,      -5.0f);
    if (arch == LLM_ARCH_BAILINGMOE3) {
        std::vector<float> clamp_exp;
        std::vector<float> clamp_shexp;
        for (uint32_t il = 0; il < n_layer; il++) {
            clamp_exp  .push_back(il % 2 ? 4.0f : 0.0f);
            clamp_shexp.push_back(il % 2 ? 5.0f : 0.0f);
        }
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,   clamp_exp);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_SHEXP, clamp_shexp);
    }
    ms.add_kv(LLM_KV_WKV_HEAD_SIZE,               n_embd/n_head);
    ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,           uint32_t(3));
    ms.add_kv(LLM_KV_RESIDUAL_SCALE,              3.5565588200778455f);
    // the inkling2_loop core boundaries must be multiples of the block size
    ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,         uint32_t(arch == LLM_ARCH_INKLING2_LOOP ? 1 : 12));
    ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,        4.0f);
    ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, 25.0f);
    ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND,        -5.0f);

    if (arch == LLM_ARCH_MISTRAL_LARGE5) {
        // gated DeltaProduct + dense FFN, sparse MQA + latent MoE, gated DeltaProduct + latent MoE, sparse MQA with the
        // previous block's indexer + dense FFN; key and value heads of the delta rule differ, as in the NemoChonk previews
        GGML_ASSERT(n_layer == 4);
        ms.add_kv(LLM_KV_ML5_LAYER_PATTERN,            "M-*EME*-");
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,         n_head);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,      std::vector<uint32_t>{0, 1, 0, 1});
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,          std::vector<uint32_t>{n_ff, 64, 64, n_ff});
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,         uint32_t(128));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,       uint32_t(128));
        ms.add_kv(LLM_KV_ML5_WIDE_RES_COUNT,           uint32_t(3));
        ms.add_kv(LLM_KV_ML5_WIDE_RES_FORGET,          0.1f);
        ms.add_kv(LLM_KV_ML5_ACT_TANH_CLAMP,           4.0f);
        ms.add_kv(LLM_KV_SSM_CONV_KERNEL,              uint32_t(4));
        ms.add_kv(LLM_KV_SSM_STATE_SIZE,               uint32_t(32));
        ms.add_kv(LLM_KV_SSM_GROUP_COUNT,              uint32_t(4));
        ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,           uint32_t(4));
        ms.add_kv(LLM_KV_SSM_INNER_SIZE,               uint32_t(64));
        ms.add_kv(LLM_KV_ML5_HOUSEHOLDER_COUNT,        uint32_t(3));
        ms.add_kv(LLM_KV_ML5_DECAY_LOWER_BOUND,        -20.0f);
        // 16 indexer heads (the previews have 4 and 8): with few heads a key's score is often exactly 0 and the order
        // of tied keys at the top-k's edge differs between backends
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(16));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, uint32_t(128));
        // a top-k as large as the context: a backend's last-bit difference in a score would otherwise pick another key
        // at the top-k's edge; the selection itself is held by the tiny model's checks against PyTorch
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,      uint32_t(256));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES,      std::vector<uint32_t>{1, 1, 1, 0});
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,   uint32_t(64));
        ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT,          uint32_t(1));
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,         2.5f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,          true);
        ms.add_kv(LLM_KV_EXPERT_GATING_FUNC,           uint32_t(2)); // sigmoid
        ms.add_kv(LLM_KV_EXPERT_LATENT_LENGTH,         uint32_t(64));
        // the FP8 rounding is held bit for bit by test-backend-ops (FP8_ROUND); here it would turn a backend's last-bit
        // difference into a step of an e4m3 value, which the NMSE bound is not for
        ms.add_kv(LLM_KV_ML5_FP8_KV_CACHE,             false);
        ms.add_kv(LLM_KV_ML5_FP8_INDEXER,              false);
    }

    for (uint32_t il = 0; il < n_layer; il++) {
        ggml_tensor t;
        memset(&t, 0, sizeof(ggml_tensor));
        t.type = GGML_TYPE_F16;
        ggml_format_name(&t, "conv%" PRIu32 "d.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "posnet.%" PRIu32 ".conv1.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "posnet.%" PRIu32 ".conv2.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "convnext.%" PRIu32 ".dw.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
    }
    return ret;
}

static bool silent_model_load_progress(float /*progress*/, void * /*user_data*/) {
    return true;
}

static std::string get_tmp_gguf_path() {
    static size_t id = 0;
    // a token per process: ctest runs the modes of this test in parallel, each writing its own files
    static const std::string token = std::to_string(std::random_device{}());
    return (std::filesystem::temp_directory_path() / ("test-llama-archs-" + token + "-" + std::to_string(++id) + ".gguf")).string();
}

static llama_model_ptr get_model(
        struct gguf_context * gguf_ctx, FILE * file, const size_t seed, const float stdev,
        const std::vector<ggml_backend_dev_t> & devs,
        const llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER,
        const llama_model_tensor_buft_override * tensor_buft_overrides = nullptr, bool pos_invariant = false) {
    GGML_ASSERT((gguf_ctx == nullptr) != (file == nullptr));
    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    std::vector<ggml_backend_dev_t> devs_copy = devs;
    devs_copy.push_back(nullptr);
    model_params.devices = devs_copy.data();
    model_params.split_mode = split_mode;
    model_params.tensor_buft_overrides = tensor_buft_overrides;

    tensor_data_params tensor_params = { seed, stdev, pos_invariant };
    llama_model_ptr model(gguf_ctx != nullptr ?
        llama_model_init_from_user(gguf_ctx, set_tensor_data, &tensor_params, model_params) :
        llama_model_load_from_file_ptr(file, model_params));
    if (!model) {
        throw std::runtime_error("failed to create llama model");
    }
    return model;
}

static std::pair<llama_model_ptr, llama_context_ptr> get_model_and_ctx(
        struct gguf_context * gguf_ctx, FILE * file, const size_t seed, const float stdev,
        const std::vector<ggml_backend_dev_t> & devs,
        const llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER, bool encode = false,
        const llama_model_tensor_buft_override * tensor_buft_overrides = nullptr, const size_t moe_cache_size = 0, const float moe_cache_cpu_share = 0.0f) {
    llama_model_ptr model = get_model(gguf_ctx, file, seed, stdev, devs, split_mode, tensor_buft_overrides);

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 0;
    ctx_params.n_threads = 4;
    ctx_params.n_threads_batch = 4;
    if (!encode) {
        ctx_params.n_ubatch = 64;
    }
    if (moe_cache_size > 0) {
        // the MoE cache is only used for small ubatches
        ctx_params.moe_cache_size = moe_cache_size;
        ctx_params.moe_cache_cpu_share = moe_cache_cpu_share;
        ctx_params.n_ubatch = 2;
    }

    llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }
    return std::make_pair(std::move(model), std::move(lctx));
}

static std::vector<float> get_logits(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, bool encode = false) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_ctx    = llama_n_ctx(lctx);
    const uint32_t n_tokens = tokens.size();
    common_batch batch(lctx);
    GGML_ASSERT(n_tokens <= n_ctx);
    for (uint32_t pos = 0; pos < n_tokens; pos++) {
        batch.add(tokens[pos], pos, 0, true);
    }
    if (encode) {
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_ENCODE, batch.get())) {
            throw std::runtime_error("failed to encode batch");
        }
    }
    if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }

    std::vector<float> ret;
    ret.reserve(n_tokens*n_vocab);
    for (uint32_t i = 0; i < n_tokens; i++) {
        const float * logits_ith = llama_get_logits_ith(lctx, i);
        for (uint32_t j = 0; j < n_vocab; j++) {
            ret.push_back(logits_ith[j]);
        }
    }
    return ret;
}

// entries [n/4, n/2) are embd rows, decoded either as token/embd/token chunks or as one mixed batch
// returns the llama_process() error code
static int32_t get_logits_mixed(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, const std::vector<float> & embd, bool mixed,
        std::vector<float> & ret, ggml_backend_dev_t dev = nullptr) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_embd   = llama_model_n_embd_inp(model);
    const uint32_t n_tokens = tokens.size();
    const uint32_t i_embd_0 = n_tokens/4;
    const uint32_t i_embd_1 = n_tokens/2;

    const std::vector<uint32_t> bounds = mixed
        ? std::vector<uint32_t>{0, n_tokens}
        : std::vector<uint32_t>{0, i_embd_0, i_embd_1, n_tokens};

    llama_memory_clear(llama_get_memory(lctx), true);
    llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));

    ret.clear();
    ret.reserve(n_tokens*n_vocab);
    for (size_t c = 0; c + 1 < bounds.size(); c++) {
        llama_batch_ext_clear(batch.get());
        for (uint32_t i = bounds[c]; i < bounds[c + 1]; i++) {
            if (dev && i == i_embd_0 + 1) {
                ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead(), nullptr, true }));
                auto * src = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_embd, i_embd_1 - i_embd_0);
                ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_dev_buffer_type(dev)));
                GGML_ASSERT(buf);
                ggml_backend_tensor_set(src, embd.data(), 0, ggml_nbytes(src));

                const int32_t n = i_embd_1 - i - 1;
                GGML_ASSERT(llama_batch_ext_add_embd_tensor(batch.get(), 0, src, 1, n + 2) < 0);
                const int32_t first = llama_batch_ext_add_embd_tensor(batch.get(), 0, src, 1, n);
                GGML_ASSERT(first == (int32_t) (i - bounds[c]));
                for (int32_t j = 0; j < n; ++j) {
                    const llama_pos p = i + j;
                    const llama_pos pos[4] = { p, p, p, 0 };
                    llama_batch_ext_set_pos(batch.get(), first + j, pos);
                    llama_batch_ext_set_output_logits(batch.get(), first + j, true);
                }
                i += n - 1;
                continue;
            }
            const bool is_embd = i >= i_embd_0 && i < i_embd_1;
            const int32_t idx = is_embd
                ? llama_batch_ext_add_embd(batch.get(), 0, { embd.data() + (size_t) (i - i_embd_0)*n_embd, 1, n_embd })
                : llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            GGML_ASSERT(idx >= 0);
            const llama_pos pos[4] = { (llama_pos) i, (llama_pos) i, (llama_pos) i, 0 };
            llama_batch_ext_set_pos(batch.get(), idx, pos);
            llama_batch_ext_set_output_logits(batch.get(), idx, true);
        }
        const int32_t err = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (err != 0) {
            return err;
        }
        for (uint32_t i = 0; i < bounds[c + 1] - bounds[c]; i++) {
            const float * logits_ith = llama_get_logits_ith(lctx, i);
            ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
        }
    }
    return 0;
}

static bool check_causal_attn_toggle(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_past   = tokens.size();
    const uint32_t n_ubatch = llama_n_ubatch(lctx);

    GGML_ASSERT(n_past + n_ubatch/2 + n_ubatch <= llama_n_ctx(lctx));

    llama_set_causal_attn(lctx, false);

    common_batch batch(lctx);

    bool ok = true;
    uint32_t pos = n_past;
    for (const uint32_t n_tokens : { n_ubatch/2, n_ubatch }) {
        batch.clear();
        for (uint32_t i = 0; i < n_tokens; i++) {
            batch.add(tokens[i], pos++, 0, true);
        }

        const int32_t rc = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (rc != 0) {
            LOG_ERR("%s: n_tokens=%u: llama_process returned %d\n", __func__, n_tokens, rc);
            ok = false;
            break;
        }

        const float * logits = llama_get_logits_ith(lctx, n_tokens - 1);
        if (logits == nullptr) {
            LOG_ERR("%s: n_tokens=%u: no logits\n", __func__, n_tokens);
            ok = false;
            break;
        }
        for (uint32_t j = 0; j < n_vocab; j++) {
            if (std::isnan(logits[j])) {
                LOG_ERR("%s: n_tokens=%u: nan logit\n", __func__, n_tokens);
                ok = false;
                break;
            }
        }
    }

    return ok;
}

// speculative decoding: each step decodes a token and 0 to n_draft_max drafts, then rejects the drafts
// the logits of the token must match a decode without drafts
static double check_draft_rollback(llama_model * model, const std::vector<llama_token> & tokens, const std::vector<float> & logits_ref) {
    const uint32_t n_vocab     = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_tokens    = tokens.size();
    const uint32_t n_draft_max = 2;

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx           = 0;
    ctx_params.n_threads       = 4;
    ctx_params.n_threads_batch = 4;
    ctx_params.n_ubatch        = 64;
    ctx_params.n_rs_seq        = n_draft_max;

    llama_context_ptr lctx(llama_init_from_model(model, ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }

    common_batch batch(lctx.get());
    for (uint32_t pos = 0; pos < n_tokens/2; pos++) {
        batch.add(tokens[pos], pos, 0, false);
    }
    if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }

    std::vector<float> logits;
    std::vector<float> ref;
    for (uint32_t pos = n_tokens/2; pos < n_tokens; pos++) {
        batch.clear();
        batch.add(tokens[pos], pos, 0, true);
        const uint32_t n_draft = pos % (n_draft_max + 1);
        for (uint32_t i = 1; i <= n_draft; i++) {
            batch.add((tokens[pos] + i) % n_vocab, pos + i, 0, true);
        }
        if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("failed to decode batch");
        }

        const float * logits_ith = llama_get_logits_ith(lctx.get(), 0);
        logits.insert(logits.end(), logits_ith, logits_ith + n_vocab);
        ref.insert(ref.end(), logits_ref.begin() + (size_t) pos*n_vocab, logits_ref.begin() + (size_t) (pos + 1)*n_vocab);

        if (!llama_memory_seq_rm(llama_get_memory(lctx.get()), 0, pos + 1, -1)) {
            throw std::runtime_error("failed to reject the drafts");
        }
    }

    return nmse(ref, logits);
}

static bool moe_mandatory(const llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_MISTRAL_LARGE5:
        case LLM_ARCH_FLINT:
        case LLM_ARCH_ZAYA1:
        case LLM_ARCH_LLAMA4:
        case LLM_ARCH_MAION_CODER:
        case LLM_ARCH_COHERE2MOE:
        case LLM_ARCH_GROK:
        case LLM_ARCH_QWEN2MOE:
        case LLM_ARCH_QWEN3MOE:
        case LLM_ARCH_QWEN3NEXT:
        case LLM_ARCH_QWEN3VLMOE:
        case LLM_ARCH_CLEF_OMNI:
        case LLM_ARCH_CLEF2:
        case LLM_ARCH_QWEN35MOE:
        case LLM_ARCH_CLOVER_MOE:
        case LLM_ARCH_QWEN4EXP:
        case LLM_ARCH_PHIMOE:
        case LLM_ARCH_DBRX:
        case LLM_ARCH_OLMOE:
        case LLM_ARCH_ARCTIC:
        case LLM_ARCH_DEEPSEEK:
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_DEEPSEEK32:
        case LLM_ARCH_DOTS3NOTE:
        case LLM_ARCH_DEEPSEEK4:
        case LLM_ARCH_DEEPSEEK41:
        case LLM_ARCH_XING4_0:
        case LLM_ARCH_GLM4_MOE:
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_GLM_LOOP:
        case LLM_ARCH_EXAONE_MOE:
        case LLM_ARCH_BAILINGMOE:
        case LLM_ARCH_BAILINGMOE2:
        case LLM_ARCH_BAILINGMOE3:
        case LLM_ARCH_DOTS1:
        case LLM_ARCH_AFMOE:
        case LLM_ARCH_MINICPM5_MOE:
        case LLM_ARCH_BEAM:
        case LLM_ARCH_ERNIE4_5:
        case LLM_ARCH_ERNIE4_5_MOE:
        case LLM_ARCH_HUNYUAN_MOE:
        case LLM_ARCH_HY_V3:
        case LLM_ARCH_HY_V4:
        case LLM_ARCH_HY_V4_FLASH:
        case LLM_ARCH_OPENAI_MOE:
        case LLM_ARCH_LFM2MOE:
        case LLM_ARCH_SMALLTHINKER:
        case LLM_ARCH_LLADA_MOE:
        case LLM_ARCH_GROVEMOE:
        case LLM_ARCH_MINIMAX_01:
        case LLM_ARCH_MINIMAX_M2:
        case LLM_ARCH_MINIMAX_M3:
        case LLM_ARCH_RND1:
        case LLM_ARCH_PADDLEOCR:
        case LLM_ARCH_MIMO2:
        case LLM_ARCH_KIMI_LINEAR:
        case LLM_ARCH_KIMI_K3:
        case LLM_ARCH_KIMI_K31:
        case LLM_ARCH_RAON1_MINI:
        case LLM_ARCH_GLM5_NEXT:
        case LLM_ARCH_STEP35:
        case LLM_ARCH_MISTRAL4:
        case LLM_ARCH_MISTRAL_LARGE4:
        case LLM_ARCH_NEMOCHONK:
        case LLM_ARCH_MELLUM:
        case LLM_ARCH_LAGUNA:
        case LLM_ARCH_MAPLE:
        case LLM_ARCH_MUSE_SPARK:
        case LLM_ARCH_BIENENELFE1:
        case LLM_ARCH_METIS16:
        case LLM_ARCH_ZONOS3:
        case LLM_ARCH_INKLING2:
        case LLM_ARCH_INKLING2_LOOP:
        case LLM_ARCH_ERGO:
            return true;
        default:
            return false;
    }
}

static bool moe_implemented(const llm_arch arch) {
    if (moe_mandatory(arch)) {
        return true;
    }
    switch (arch) {
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_GEMMA4:
        case LLM_ARCH_REFACT:
        case LLM_ARCH_MINICPM:
        case LLM_ARCH_GRANITE:
        case LLM_ARCH_GRANITE_MOE:
        case LLM_ARCH_MISTRAL3:
        case LLM_ARCH_LLAMA_EMBED:
        case LLM_ARCH_K2_HORIZON:
            return true;
        default:
            return false;
    }
}

static bool arch_supported(const llm_arch arch) {
    if (arch == LLM_ARCH_CLIP || arch == LLM_ARCH_GPTJ || arch == LLM_ARCH_UNKNOWN) {
        return false; // These models don't have usable implementations.
    }
    if (arch == LLM_ARCH_CHAMELEON) {
        return false; // Only half-implemented and to be removed in the future.
    }
    if (arch == LLM_ARCH_WAVTOKENIZER_DEC) {
        return false; // FIXME CUDA backend crashes.
    }
    if (arch == LLM_ARCH_GRANITE_SWITCH) {
        return false; // FIXME adapter fixture
    }
    if (arch == LLM_ARCH_LLAMA_EMBED || arch == LLM_ARCH_GEMMA_EMBEDDING || arch == LLM_ARCH_GEMMA_EMBEDDING2 || arch == LLM_ARCH_T5ENCODER) {
        return false; // FIXME Embedding (?) models produce inconsistent results.
    }
    if (arch == LLM_ARCH_RWKV6 || arch == LLM_ARCH_RWKV6QWEN2 || arch == LLM_ARCH_RWKV7 || arch == LLM_ARCH_ARWKV7) {
        return false; // FIXME RWKV models hang indefinitely.
    }
    if (arch == LLM_ARCH_BERT || arch == LLM_ARCH_MODERN_BERT || arch == LLM_ARCH_NOMIC_BERT || arch == LLM_ARCH_NOMIC_BERT_MOE ||
            arch == LLM_ARCH_NEO_BERT || arch == LLM_ARCH_JINA_BERT_V2 || arch == LLM_ARCH_JINA_BERT_V3 || arch == LLM_ARCH_EUROBERT) {
        return false; // TODO vocab
    }
    if (arch == LLM_ARCH_KOKORO || arch == LLM_ARCH_TINY_VOCA) {
        return false; // TODO encoder without memory, a sequence must fit in one ubatch
    }
    if (arch == LLM_ARCH_PLM) {
        return false; // TODO tensor shapes
    }
    if (arch == LLM_ARCH_CLEF || arch == LLM_ARCH_CLEF_OMNI || arch == LLM_ARCH_CLEF2 || arch == LLM_ARCH_VLLM_DECISION2) {
        return false; // TODO decision head tensors
    }
    if (arch == LLM_ARCH_DEEPSEEK2OCR) {
        return false;
    }
    if (arch == LLM_ARCH_KOLIBRI1) {
        return false;
    }
    // FIXME: these hit scheduler/view-backed-output issues with WebGPU on CI.
#ifdef GGML_USE_WEBGPU
    if (arch == LLM_ARCH_DEEPSEEK32 || arch == LLM_ARCH_GLM_DSA || arch == LLM_ARCH_DOTS3NOTE || arch == LLM_ARCH_QWEN4EXP ||
            arch == LLM_ARCH_HY_V4 || arch == LLM_ARCH_HY_V4_FLASH) {
        return false;
    }
#endif // GGML_USE_WEBGPU

    // FIXME: jamba produces incorrect output (~0.55 NMSE vs CPU) on the HIP
    // backend on RDNA3.5 (gfx1151); the SSM kernels need investigation.
#ifdef GGML_USE_HIP
    if (arch == LLM_ARCH_JAMBA) {
        return false;
    }
#endif // GGML_USE_HIP

    return true;
}

static int save_models(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity, const std::string & dir) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN) {
            continue;
        }
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue;
        }
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            if (!llama_arch_supports_save(arch) || !arch_supported(arch)) {
                LOG_INF("%s: %s model (%s) is unsupported, skipping\n", __func__, llama_arch_name(arch), moe ? "MoE" : "dense");
                continue;
            }
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe);
            llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
            const std::string path = dir + "/" + llama_arch_name(arch) + (moe ? "-moe.gguf" : "-dense.gguf");
            LOG_INF("%s: '%s %s' -> %s ...", __func__, llama_arch_name(arch), moe ? "MoE" : "dense", path.c_str());
            llama_model_save_to_file(model.get(), path.c_str());
            const std::uintmax_t size = std::filesystem::file_size(path);
            LOG_CNT(" (%.2f MB)\n", (double) size / (1024.0 * 1024.0));
        }
    }
    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return 0;
}

// the CPU and the GPU of an Apple SoC carry the same description, the name tells them apart (CPU, MTL0)
static std::string get_device_label(ggml_backend_dev_t dev) {
    const char * desc = ggml_backend_dev_description(dev);
    const char * name = ggml_backend_dev_name(dev);

    if (strcmp(desc, name) == 0) {
        return desc;
    }

    return std::string(desc) + " (" + name + ")";
}

static int test_backends(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity, const char * target_backend) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    const std::vector<llama_token> tokens = get_tokens(128, 128, seed);

    struct device_config {
        std::vector<ggml_backend_dev_t> devs;
        std::string                     label;
        llama_split_mode                split_mode;
        const llama_model_tensor_buft_override * experts; // where to keep the experts instead of the devices, see host_experts_test
        size_t                          moe_cache_size;
        float                           moe_cache_cpu_share;

        device_config(std::vector<ggml_backend_dev_t> devs, std::string name, llama_split_mode split_mode, const llama_model_tensor_buft_override * experts = nullptr, size_t moe_cache_size = 0,
                float moe_cache_cpu_share = 0.0f)
            : devs(std::move(devs)), label(std::move(name)), split_mode(split_mode), experts(experts), moe_cache_size(moe_cache_size),
              moe_cache_cpu_share(moe_cache_cpu_share) {}
    };

    const llama_model_tensor_buft_override host_experts_overrides[] = {
        { LLM_FFN_EXPS_REGEX, ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };
    const llama_model_tensor_buft_override non_host_experts_overrides[] = {
        { LLM_FFN_EXPS_REGEX, non_host_buffer_type() },
        { nullptr, nullptr },
    };

    std::vector<device_config> dev_configs;
    size_t max_device_label_length = 4;
    {
        std::vector<ggml_backend_dev_t> devices_meta;
        {
            const size_t device_count = ggml_backend_dev_count();
            for (size_t i = 0; i < device_count; i++) {
                ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                if (target_backend != nullptr && strcmp(target_backend, ggml_backend_dev_name(dev)) != 0) {
                    continue;
                }
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{dev}, get_device_label(dev), LLAMA_SPLIT_MODE_LAYER);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());

                // cpu-based devices cannot be used in tensor split mode
                if (ggml_backend_dev_buffer_type(dev) != ggml_backend_cpu_buffer_type()) {
                    devices_meta.push_back(dev);
                }
            }
        }

        if (target_backend == nullptr) {
            dev_configs.emplace_back(devices_meta, "Meta", LLAMA_SPLIT_MODE_TENSOR);
        }

        // the ops that use the experts are offloaded to the first device and the scheduler copies the used experts
        if (!devices_meta.empty()) {
            dev_configs.emplace_back(devices_meta, "Host experts", LLAMA_SPLIT_MODE_LAYER, host_experts_overrides);
            max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
        }

        // the ops that use the host experts run on a GPU and read the experts from a cache
        // the cache has only a few slots (4 for 288 KiB experts), so the experts are evicted and uploaded again
        if (!devices_meta.empty()) {
            const enum ggml_backend_dev_type type = ggml_backend_dev_type(devices_meta[0]);
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{devices_meta[0]}, "MoE cache", LLAMA_SPLIT_MODE_LAYER, host_experts_overrides, 1536*1024);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                // room for all the experts that are used, so after the first tokens every lookup is a hit
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{devices_meta[0]}, "MoE cache, no eviction", LLAMA_SPLIT_MODE_LAYER, host_experts_overrides, 4096*1024);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                // the cache reads the experts with ggml_backend_tensor_get
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{devices_meta[0]}, "MoE cache, non-host", LLAMA_SPLIT_MODE_LAYER, non_host_experts_overrides, 1536*1024);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                // once the cache is full, the CPU computes half of the misses from the host experts
                // the experts of the CPU read zero slots, which take part of the budget: 5 slots are left
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{devices_meta[0]}, "MoE cache, CPU share", LLAMA_SPLIT_MODE_LAYER, host_experts_overrides, 2304*1024, 0.5f);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                // each GPU caches the layers assigned to it, the budget is split between the GPUs
                if (devices_meta.size() > 1) {
                    dev_configs.emplace_back(devices_meta, "MoE cache, layer split", LLAMA_SPLIT_MODE_LAYER, host_experts_overrides, 1536*1024*devices_meta.size());
                    max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                }
            }
        }
    }

    size_t max_arch_name_length = 0;
    for (const llm_arch & arch : llama_arch_all()) {
        max_arch_name_length = std::max(max_arch_name_length, strlen(llama_arch_name(arch)));
    }

    const std::string template_header  = std::string("|%" + std::to_string(max_arch_name_length) + "s|%") + std::to_string(max_device_label_length) + "s|%6s|%15s|%9s|%15s|\n";
    const std::string template_row_cfg = std::string("|%" + std::to_string(max_arch_name_length) + "s|%") + std::to_string(max_device_label_length) + "s|%6s|";
    const std::string template_row_res = "%15s %10s|%20s|%15s %10s|\n";

    bool all_ok = true;
    size_t n_tests = 0;
    size_t n_failed = 0;
    common_log_flush(common_log_main());
    LOG(template_header.c_str(), "Model arch.", "Device", "Config", "NMSE vs. CPU", "Roundtrip", "Mixed batch");
    LOG("|");
    for (size_t i = 0; i < max_arch_name_length; i++) {
        LOG("-");
    }
    LOG("|");
    for (size_t i = 0; i < max_device_label_length; i++) {
        LOG("-");
    }
    LOG("|------|---------------|---------|---------------|\n");
    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN) {
            continue;
        }
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue;
        }

        const bool encode = arch == LLM_ARCH_T5 || arch == LLM_ARCH_COHERE_ASR_V2 || arch == LLM_ARCH_DREAM || arch == LLM_ARCH_LLADA || arch == LLM_ARCH_LLADA_MOE || arch == LLM_ARCH_RND1;
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            const std::string config_name = moe ? "MoE" : "Dense";
            // the router picks the same experts for every token (see fill_exp_probs_b) and the layers share the MoE cache:
            // the experts of 3 MoE layers do not fit, so the cache fills and evicts
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe, moe && host_experts_test(arch) ? 4 : 0);
            if (arch == LLM_ARCH_BAILINGMOE3) {
                GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), "bailingmoe3.kda.safe_gate") >= 0);
            }
            std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_cpu;
            std::vector<float> logits_cpu;
            for (device_config & dc : dev_configs) {
                if (dc.experts && (!moe || !host_experts_test(arch))) {
                    continue;
                }
                const llama_model_tensor_buft_override * overrides = dc.experts;

                // print test config first; should anything fail during model loading or inference, at least we know which test case caused it
                LOG(template_row_cfg.c_str(), llama_arch_name(arch), dc.label.c_str(), config_name.c_str());
                fflush(stdout);

                std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_dev;
                std::vector<float> logits_dev;
                std::string status_nmse      = "\033[1;33mSKIP\033[0m";
                std::string status_roundtrip = "\033[1;33mSKIP\033[0m";
                std::string status_mixed     = "\033[1;33mSKIP\033[0m";
                char nmse_str[12] = {0};
                char mixed_str[12] = {0};

                bool skip = !arch_supported(arch) || (dc.split_mode == LLAMA_SPLIT_MODE_TENSOR && dc.devs.empty()) ||
                    (dc.experts == non_host_experts_overrides && !supports_moe_cache(dc.devs[0]));
                bool test_executed = false;
                bool test_ok = true;
                if (!skip) {
                    if (logits_cpu.empty()) {
                        model_and_ctx_cpu = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, {}, LLAMA_SPLIT_MODE_LAYER, encode);
                        if (arch == LLM_ARCH_GLM_LOOP) {
                            GGML_ASSERT(llama_model_n_layer(model_and_ctx_cpu.first.get()) == 7);
                            GGML_ASSERT(llama_model_n_layer_offload(model_and_ctx_cpu.first.get()) == 5);
                        }
                        logits_cpu = get_logits(model_and_ctx_cpu.first.get(), model_and_ctx_cpu.second.get(), tokens, encode);
                    }
                    if (dc.split_mode != LLAMA_SPLIT_MODE_TENSOR || llama_arch_supports_sm_tensor(arch)) {
                        test_executed = true;
                        model_and_ctx_dev = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, dc.devs, dc.split_mode, encode, overrides, dc.moe_cache_size, dc.moe_cache_cpu_share);
                        logits_dev = get_logits(model_and_ctx_dev.first.get(), model_and_ctx_dev.second.get(), tokens, encode);
                        const double nmse_val = nmse(logits_cpu, logits_dev);
                        snprintf(nmse_str, sizeof(nmse_str), "(%.2e)", nmse_val);
                        status_nmse = "\033[1;32mOK\033[0m";
                        // hrm_text repeats its stacks, which accumulates rounding error
                        const double nmse_max = arch == LLM_ARCH_HRM_TEXT ? 5e-4 : 1e-4;
                        if (nmse_val > nmse_max) {
                            test_ok = false;
                            status_nmse = "\033[1;31mFAIL\033[0m";
                        }

                        // chunked decode matches a single batch only with causal attention over a memory
                        llama_context * lctx_dev = model_and_ctx_dev.second.get();
                        if (!encode && llama_get_memory(lctx_dev) != nullptr) {
                            std::vector<float> embd_mixed((size_t) llama_model_n_embd_inp(model_and_ctx_dev.first.get())*tokens.size()/4);
                            std::mt19937 gen(seed);
                            std::normal_distribution<float> dis(0.0f, stdev);
                            for (float & v : embd_mixed) {
                                v = dis(gen);
                            }
                            std::vector<float> logits_mixed;
                            std::vector<float> logits_chunks;
                            if (llama_arch_supports_mixed_batch(arch)) {
                                if (get_logits_mixed(model_and_ctx_dev.first.get(), lctx_dev, tokens, embd_mixed, false, logits_chunks) != 0 ||
                                    get_logits_mixed(model_and_ctx_dev.first.get(), lctx_dev, tokens, embd_mixed, true,  logits_mixed)  != 0) {
                                    throw std::runtime_error("failed to decode mixed batch");
                                }
                                double nmse_mixed = nmse(logits_chunks, logits_mixed);
                                if ((arch == LLM_ARCH_LLAMA || arch == LLM_ARCH_QWEN3VL || arch == LLM_ARCH_GEMMA4) && dc.split_mode == LLAMA_SPLIT_MODE_LAYER) {
                                    for (bool mixed : {false, true}) {
                                        if (get_logits_mixed(model_and_ctx_dev.first.get(), lctx_dev, tokens, embd_mixed, mixed, logits_mixed, dc.devs[0]) != 0) {
                                            throw std::runtime_error("failed to decode tensor embeddings");
                                        }
                                        nmse_mixed = std::max(nmse_mixed, nmse(logits_chunks, logits_mixed));
                                    }
                                }
                                snprintf(mixed_str, sizeof(mixed_str), "(%.2e)", nmse_mixed);
                                status_mixed = "\033[1;32mOK\033[0m";
                                if (nmse_mixed > 1e-4) {
                                    test_ok = false;
                                    status_mixed = "\033[1;31mFAIL\033[0m";
                                }
                            } else {
                                // must be rejected as an invalid batch, mute the expected error log
                                ud.verbosity = LOG_LEVEL_OUTPUT;
                                const int32_t err = get_logits_mixed(model_and_ctx_cpu.first.get(), model_and_ctx_cpu.second.get(), tokens, embd_mixed, true, logits_mixed);
                                ud.verbosity = verbosity;
                                if (err != -1) {
                                    test_ok = false;
                                    status_mixed = "\033[1;31mFAIL\033[0m";
                                }
                            }
                        }

                        // runs after the mixed batch check, as it leaves the context with non-causal attention
                        if (!encode && !check_causal_attn_toggle(model_and_ctx_dev.first.get(), model_and_ctx_dev.second.get(), tokens)) {
                            if (test_ok) {
                                status_nmse = "\033[1;31mFAIL\033[0m (toggle)";
                            }
                            test_ok = false;
                        }

                        // the k-pool layout is updated in place when drafts are rejected
                        // TODO: the meta backend aborts with n_rs_seq > 0 (view of permuted tensor not implemented)
                        if ((arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_GLM5_NEXT || arch == LLM_ARCH_GLM_LOOP ||
                                 arch == LLM_ARCH_NEMOCHONK) && dc.split_mode != LLAMA_SPLIT_MODE_TENSOR) {
                            const double nmse_rollback = check_draft_rollback(model_and_ctx_dev.first.get(), tokens, logits_dev);
                            if (!(nmse_rollback <= 1e-4)) {
                                if (test_ok) {
                                    status_nmse = "\033[1;31mFAIL\033[0m (rollback)";
                                }
                                test_ok = false;
                            }
                        }
                    }

                    if (llama_arch_supports_save(arch) && dc.split_mode != LLAMA_SPLIT_MODE_TENSOR) {
                        test_executed = true;
                        GGML_ASSERT(model_and_ctx_dev.first && model_and_ctx_dev.second);
                        // FIXME: when adding a tensor to a gguf_context a copy is made, this changes the pointer which the meta backend
                        //     in turn uses to map the tensors to their simple equivalents - this is fundamentally incompatible
                        const std::string path = get_tmp_gguf_path();
                        llama_model_save_to_file(model_and_ctx_dev.first.get(), path.c_str());
                        FILE * file = fopen(path.c_str(), "rb");
                        GGML_ASSERT(file != nullptr);

                        {
                            auto model_and_ctx_roundtrip = get_model_and_ctx(nullptr, file, seed, stdev, dc.devs, dc.split_mode, encode, overrides, dc.moe_cache_size, dc.moe_cache_cpu_share);
                            const std::vector<float> logits_roundtrip = get_logits(
                                model_and_ctx_roundtrip.first.get(), model_and_ctx_roundtrip.second.get(), tokens, encode);
                            status_roundtrip = "\033[1;32mOK\033[0m";
                            GGML_ASSERT(logits_roundtrip.size() == logits_dev.size());
                            for (size_t i = 0; i < logits_roundtrip.size(); i++) {
                                if (logits_roundtrip[i] != logits_dev[i]) {
                                    test_ok = false;
                                    status_roundtrip = "\033[1;31mFAIL\033[0m";
                                    break;
                                }
                            }
                        }

                        fclose(file);
                        std::filesystem::remove(path);
                    }
                }

                if (test_executed) {
                    n_tests++;
                    if (!test_ok) {
                        n_failed++;
                        all_ok = false;
                    }
                }

                // log the results for this test case
                LOG(template_row_res.c_str(), status_nmse.c_str(), nmse_str, status_roundtrip.c_str(), status_mixed.c_str(), mixed_str);
            }
        }
    }

    if (n_tests == 0) {
        LOG("Summary: no tests executed\n");
    } else if (n_failed == 0) {
        LOG("Summary: all %zu test(s) passed\n", n_tests);
    } else {
        LOG("Summary: %zu test(s) executed, %zu failed\n", n_tests, n_failed);
    }

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return all_ok ? 0 : 1;
}

struct kv_shift_move {
    llama_pos p0;
    llama_pos p1;
    llama_pos delta;
};

static void decode_range(llama_context * lctx, const llama_token * tokens, uint32_t n_tokens, llama_pos pos0, llama_seq_id seq_id, bool output) {
    common_batch batch(lctx);
    for (uint32_t i = 0; i < n_tokens; i++) {
        batch.add(tokens[i], pos0 + i, seq_id, output || i == n_tokens - 1);
    }
    if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }
}

// the raw attention scores of each layer are linear in K, unlike the logits they do not depend on how sharp the attention is
struct kq_capture {
    bool active = false;
    std::vector<std::pair<std::string, std::vector<float>>> data;
};

// the scores are compared cell by cell, so the cells of the probe must match: prefix and probe fit in the SWA window,
// otherwise the probe can reuse a masked SWA cell in one run and not in the other
static bool kq_capture_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    kq_capture * cap = (kq_capture *) user_data;
    const char * name = ggml_get_name(t);
    const bool want = cap->active && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
        (strncmp(name, "kq-", 3) == 0 || strncmp(name, "indexer_kq-", 11) == 0 || strncmp(name, "indexer_score-", 14) == 0);
    if (ask) {
        return want;
    }
    if (want) {
        std::vector<float> buf(ggml_nelements(t));
        ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));
        auto it = std::find_if(cap->data.begin(), cap->data.end(), [&](const auto & e) { return e.first == name; });
        if (it == cap->data.end()) {
            cap->data.emplace_back(name, std::move(buf));
        } else {
            it->second = std::move(buf);
        }
    }
    return true;
}

struct kq_diff {
    double      worst = 0.0;
    std::string first_bad; // first tensor above the threshold, later layers can inherit its error through Q
    std::string bad;       // all tensors above the threshold, with their nmse
};

static kq_diff compare_kq(const std::vector<std::pair<std::string, std::vector<float>>> & ref,
                          const std::vector<std::pair<std::string, std::vector<float>>> & cur, double thold) {
    if (ref.size() != cur.size()) {
        throw std::runtime_error("kq tensor count mismatch");
    }
    kq_diff res;
    for (size_t i = 0; i < ref.size(); i++) {
        if (ref[i].first != cur[i].first || ref[i].second.size() != cur[i].second.size()) {
            throw std::runtime_error("kq tensor mismatch: " + ref[i].first);
        }
        double mse_a_b = 0.0;
        double mse_a_0 = 0.0;
        for (size_t j = 0; j < ref[i].second.size(); j++) {
            const double a = ref[i].second[j];
            const double b = cur[i].second[j];
            // masked rows may hold -inf in both
            if (!std::isfinite(a) && a == b) {
                continue;
            }
            mse_a_b += (a - b)*(a - b);
            mse_a_0 += a*a;
        }
        const double val = mse_a_b == 0.0 ? 0.0 : mse_a_0 == 0.0 ? INFINITY : mse_a_b/mse_a_0;
        res.worst = std::max(res.worst, std::isnan(val) ? INFINITY : val);
        if (!(val <= thold)) {
            if (res.first_bad.empty()) {
                res.first_bad = ref[i].first;
            }
            char buf[64];
            snprintf(buf, sizeof(buf), " %s=%.1e", ref[i].first.c_str(), val);
            res.bad += buf;
        }
    }
    return res;
}

// decodes the prefix at pos_prefix, applies each step of moves with its own K-shift and returns the logits of the probe at pos_probe
static std::vector<float> get_logits_kv_shift(
        llama_model * model, llama_context * lctx, kq_capture & cap, const std::vector<llama_token> & prefix, const std::vector<llama_token> & probe,
        llama_pos pos_prefix, const std::vector<std::vector<kv_shift_move>> & steps, llama_pos pos_probe) {
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_memory_t mem = llama_get_memory(lctx);

    cap.data.clear();
    llama_memory_clear(mem, true);
    decode_range(lctx, prefix.data(), prefix.size(), pos_prefix, 0, false);

    for (size_t i = 0; i < steps.size(); i++) {
        for (const kv_shift_move & mv : steps[i]) {
            llama_memory_seq_add(mem, 0, mv.p0, mv.p1, mv.delta);
        }
        // there is no public API to apply a pending shift, a decode of a throwaway token in seq 1 does it
        if (i + 1 < steps.size()) {
            decode_range(lctx, probe.data(), 1, 0, 1, false);
            llama_memory_seq_rm(mem, 1, -1, -1);
        }
    }

    cap.active = true;
    decode_range(lctx, probe.data(), probe.size(), pos_probe, 0, true);
    cap.active = false;

    std::vector<float> ret;
    ret.reserve(probe.size()*n_vocab);
    for (uint32_t i = 0; i < probe.size(); i++) {
        const float * logits_ith = llama_get_logits_ith(lctx, i);
        ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
    }
    return ret;
}

// a sliding window in a unified cache: batches of random length for one of four sequences, of one and of several
// ubatches, so that the order of the cells is not the order of the tokens. The window's cache in its small size against
// one of full size
static int test_swa_unified(const std::string & arch_filter, const size_t seed, const float stdev) {
    size_t n_tests  = 0;
    size_t n_failed = 0;
    for (const llm_arch arch : { LLM_ARCH_MUSE_GLIMMER, LLM_ARCH_GEMMA3, LLM_ARCH_GLM_LOOP, LLM_ARCH_INKLING2, LLM_ARCH_INKLING2_LOOP }) {
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, /*moe =*/ moe_mandatory(arch));
        llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        const std::vector<llama_token> tokens = get_tokens(2048, 128, seed);

        const auto decode = [&](const bool swa_full) {
            llama_context_params params = llama_context_default_params();
            params.n_ctx = 8192;
            params.n_batch = 1024;
            params.n_ubatch = 64;
            params.n_seq_max = 4;
            params.kv_unified = true;
            params.n_threads = 4;
            params.n_threads_batch = 4;
            params.swa_full = swa_full;
            llama_context_ptr lctx(llama_init_from_model(model.get(), params));
            if (!lctx) {
                throw std::runtime_error("failed to create llama context");
            }
            std::vector<float> logits;
            llama_pos pos[4] = { 0, 0, 0, 0 };
            size_t i_tok = 0;
            const auto run = [&](const std::vector<llama_seq_id> & seqs) {
                common_batch batch(lctx.get());
                for (const llama_seq_id seq : seqs) {
                    batch.add(tokens[i_tok++ % tokens.size()], pos[seq]++, seq, true);
                }
                if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                    throw std::runtime_error("failed to decode");
                }
                for (size_t i = 0; i < seqs.size(); i++) {
                    const float * l = llama_get_logits_ith(lctx.get(), i);
                    logits.insert(logits.end(), l, l + n_vocab);
                }
            };
            std::mt19937 gen(seed);
            for (int i = 0; i < 60; i++) {
                const llama_seq_id seq = gen() % 4;
                run(std::vector<llama_seq_id>(gen() % 3 == 0 ? 64 + gen() % 150 : 1 + gen() % 20, seq));
            }
            return logits;
        };
        const double d = nmse(decode(true), decode(false));
        const bool ok = d <= 1e-9;
        n_tests++;
        n_failed += ok ? 0 : 1;
        LOG("%-12s %s sliding window in a unified cache: nmse %.2e\n", llama_arch_name(arch), ok ? "\033[1;32mOK\033[0m" : "\033[1;31mFAIL\033[0m", d);
    }
    LOG("%zu of %zu window tests passed\n", n_tests - n_failed, n_tests);
    return n_failed == 0 ? 0 : 1;
}

// a K-shift is correct if decoding at [d, d+n) and shifting by -d gives the same probe logits as decoding at [0, n)
static int test_kv_shift(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    // n_prefix + n_probe stays below the fixture SWA window (n_ctx/8 = 32)
    const uint32_t  n_prefix = 20;
    const uint32_t  n_probe  = 8;
    const llama_pos d        = 64;
    const llama_pos gap      = 4;

    const std::vector<llama_token> tokens = get_tokens(n_prefix + n_probe, 128, seed);
    const std::vector<llama_token> prefix(tokens.begin(), tokens.begin() + n_prefix);
    const std::vector<llama_token> probe (tokens.begin() + n_prefix, tokens.end());

    const std::vector<std::vector<kv_shift_move>> steps_shift  = { { { d, d + (llama_pos) n_prefix, -d } } };
    const std::vector<std::vector<kv_shift_move>> steps_shift2 = { { { d, d + (llama_pos) n_prefix, -d/2 } }, { { d/2, d/2 + (llama_pos) n_prefix, -d/2 } } };
    // control: the second half of the prefix ends up gap positions too far, which tells if the probe is sensitive to K positions at all
    const std::vector<std::vector<kv_shift_move>> steps_ctrl   = { {
        { d,                           d + (llama_pos) n_prefix/2, -d       },
        { d + (llama_pos) n_prefix/2,  d + (llama_pos) n_prefix,   -d + gap },
    } };

    size_t max_arch_name_length = 0;
    for (const llm_arch & arch : llama_arch_all()) {
        max_arch_name_length = std::max(max_arch_name_length, strlen(llama_arch_name(arch)));
    }
    const std::string template_row = "|%" + std::to_string(max_arch_name_length) + "s|%6s|%10s|%10s|%10s|%10s|%s\n";

    size_t n_tests  = 0;
    size_t n_failed = 0;
    common_log_flush(common_log_main());
    LOG(template_row.c_str(), "Model arch.", "Config", "Shift kq", "Shift2 kq", "Logits", "Control kq", "Status");

    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN || !arch_matches(arch_filter, arch) || !arch_supported(arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue;
        }
        const bool encode = arch == LLM_ARCH_T5 || arch == LLM_ARCH_COHERE_ASR_V2 || arch == LLM_ARCH_DREAM || arch == LLM_ARCH_LLADA || arch == LLM_ARCH_LLADA_MOE || arch == LLM_ARCH_RND1;
        if (encode) {
            continue;
        }
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            const char * config_name = moe ? "MoE" : "Dense";

            // the hidden states of the prefix depend on the absolute position:
            // hunyuan/maincoder apply q/k norm weights after RoPE
            // mistral-large4 SSMax is made constant via pos_invariant, so it uses the strict threshold
            const bool pos_dependent = arch == LLM_ARCH_HUNYUAN_MOE || arch == LLM_ARCH_HUNYUAN_DENSE || arch == LLM_ARCH_MAINCODER;
            const double thold = pos_dependent ? 1e-4 : 1e-6;

            // at least 4 layers, so that "every 4th layer" patterns (NoPE, full attention) are covered
            // smallthinker always ropes with 4
            const uint32_t n_layer_min = arch == LLM_ARCH_SMALLTHINKER ? 8 : 4;
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe, n_layer_min);
            // different bases, so that a shift using the wrong one is caught
            gguf_set_val_f32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ROPE_FREQ_BASE).c_str(),     20000.0f);
            gguf_set_val_f32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ROPE_FREQ_BASE_SWA).c_str(), 10000.0f);
            if (arch == LLM_ARCH_BAILINGMOE3) {
                GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), "bailingmoe3.kda.safe_gate") >= 0);
            }

            llama_model_ptr model;
            try {
                model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {}, LLAMA_SPLIT_MODE_LAYER, nullptr, true);
            } catch (const std::exception & err) {
                LOG(template_row.c_str(), llama_arch_name(arch), config_name, "", "", "", "", "\033[1;31mERROR\033[0m (model load)");
                n_tests++;
                n_failed++;
                continue;
            }
            // absolute position embeddings are not translation invariant, the comparison does not hold
            if (llama_model_rope_type(model.get()) == LLAMA_ROPE_TYPE_NONE) {
                LOG(template_row.c_str(), llama_arch_name(arch), config_name, "", "", "", "", "\033[1;33mSKIP\033[0m (no rope)");
                continue;
            }

            LOG("|%*s|%6s|", (int) max_arch_name_length, llama_arch_name(arch), config_name);
            fflush(stdout);

            llama_context_params ctx_params = llama_context_default_params();
            ctx_params.n_ctx           = 0;
            ctx_params.n_threads       = 4;
            ctx_params.n_threads_batch = 4;
            ctx_params.n_seq_max       = 2;
            ctx_params.kv_unified      = true;
            ctx_params.type_k          = GGML_TYPE_F32;
            ctx_params.type_v          = GGML_TYPE_F32;
            ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            // differs from the SWA default, so that a shift using the wrong scale is caught
            ctx_params.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_LINEAR;
            ctx_params.rope_freq_scale   = 0.5f;
            kq_capture cap;
            ctx_params.cb_eval           = kq_capture_cb;
            ctx_params.cb_eval_user_data = &cap;

            ud.verbosity = LOG_LEVEL_OUTPUT;
            llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
            ud.verbosity = verbosity;
            if (!lctx) {
                LOG("%10s|%10s|%10s|%10s|\033[1;33mSKIP\033[0m (context)\n", "", "", "", "");
                continue;
            }
            llama_memory_t mem = llama_get_memory(lctx.get());
            if (mem == nullptr || !llama_memory_can_shift(mem)) {
                LOG("%10s|%10s|%10s|%10s|\033[1;33mSKIP\033[0m (no shift)\n", "", "", "", "");
                continue;
            }

            std::string status;
            char shift_str[16]  = "";
            char shift2_str[16] = "";
            char logits_str[16] = "";
            char ctrl_str[16]   = "";
            n_tests++;
            try {
                const std::vector<float> logits_ref = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, 0, {}, n_prefix);
                const auto kq_ref = cap.data;
                if (verbosity >= LOG_LEVEL_INFO) {
                    for (const auto & e : kq_ref) {
                        LOG("[%s: %zu] ", e.first.c_str(), e.second.size());
                    }
                }
                const std::vector<float> logits_shift = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_shift, n_prefix);
                const kq_diff diff_shift = compare_kq(kq_ref, cap.data, thold);
                get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_shift2, n_prefix);
                const kq_diff diff_shift2 = compare_kq(kq_ref, cap.data, thold);
                const std::vector<float> logits_ctrl = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_ctrl, n_prefix + gap);
                const kq_diff diff_ctrl = compare_kq(kq_ref, cap.data, thold);

                const double nmse_logits = nmse(logits_ref, logits_shift);
                snprintf(shift_str,  sizeof(shift_str),  "%.2e", diff_shift.worst);
                snprintf(shift2_str, sizeof(shift2_str), "%.2e", diff_shift2.worst);
                snprintf(logits_str, sizeof(logits_str), "%.2e", nmse_logits);
                snprintf(ctrl_str,   sizeof(ctrl_str),   "%.2e", diff_ctrl.worst);

                if (kq_ref.empty()) {
                    status = "\033[1;33mSKIP\033[0m (no kq captured)";
                } else if (!diff_shift.first_bad.empty() || !diff_shift2.first_bad.empty()) {
                    n_failed++;
                    status = "\033[1;31mFAIL\033[0m" + (diff_shift.bad.empty() ? " x2:" + diff_shift2.bad : diff_shift.bad);
                } else if (!(diff_ctrl.worst > 10*thold)) {
                    status = "\033[1;33mOK\033[0m (low sensitivity)";
                } else {
                    status = "\033[1;32mOK\033[0m";
                }
            } catch (const std::exception & err) {
                n_failed++;
                status = std::string("\033[1;31mERROR\033[0m (") + err.what() + ")";
            }
            LOG("%10s|%10s|%10s|%10s|%s\n", shift_str, shift2_str, logits_str, ctrl_str, status.c_str());
        }
    }

    if (n_tests == 0) {
        LOG("Summary: no tests executed\n");
    } else if (n_failed == 0) {
        LOG("Summary: all %zu test(s) passed\n", n_tests);
    } else {
        LOG("Summary: %zu test(s) executed, %zu failed\n", n_tests, n_failed);
    }

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return n_failed == 0 ? 0 : 1;
}

// LLAMA4 reads the per-layer RoPE pattern from the GGUF: all-RoPE layouts (BOOL array as written by the converter,
// scalar UINT32 as written by llama-model-saver) must differ from the default "every 4th layer is NoPE", and the two encodings must agree
static int test_llama4_rope_pattern(const size_t seed, const float stdev, const int verbosity) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    const std::vector<llama_token> tokens = get_tokens(16, 128, seed);
    const std::string key = llama_arch_kv_name(LLM_ARCH_LLAMA4, LLM_KV_ATTENTION_ROPE_PATTERN);

    auto run = [&](const char * name, const std::function<void(gguf_context *)> & set_pattern) {
        gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_LLAMA4, true);
        gguf_remove_key(gguf_ctx.get(), key.c_str());
        set_pattern(gguf_ctx.get());
        auto mc = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, {});
        std::vector<float> logits = get_logits(mc.first.get(), mc.second.get(), tokens);
        LOG_INF("%s: %s\n", __func__, name);
        return logits;
    };

    const uint8_t all_rope[4] = {1, 1, 1, 1};
    const std::vector<float> l_default = run("default", [](gguf_context *) {});
    const std::vector<float> l_bool    = run("BOOL array 1,1,1,1", [&](gguf_context * g) {
        gguf_set_arr_data(g, key.c_str(), GGUF_TYPE_BOOL, all_rope, 4);
    });
    const std::vector<float> l_u32     = run("UINT32 scalar 1", [&](gguf_context * g) {
        gguf_set_val_u32(g, key.c_str(), 1);
    });
    const std::vector<float> l_mixed   = run("UINT32 array 1,0,1,1", [&](gguf_context * g) {
        const uint32_t v[4] = {1, 0, 1, 1};
        gguf_set_arr_data(g, key.c_str(), GGUF_TYPE_UINT32, v, 4);
    });

    const double nmse_enc     = nmse(l_bool, l_u32);
    const double nmse_default = nmse(l_default, l_bool);
    const double nmse_mixed   = nmse(l_mixed, l_bool);
    LOG("llama4 rope_pattern: nmse(BOOL, scalar) = %.2e, nmse(default, all-RoPE) = %.2e, nmse(1,0,1,1, all-RoPE) = %.2e\n",
        nmse_enc, nmse_default, nmse_mixed);

    size_t n_failed = 0;
    if (!(nmse_enc < 1e-10)) {
        LOG("FAIL: BOOL array and scalar UINT32 all-RoPE patterns disagree\n");
        n_failed++;
    }
    if (!(nmse_default > 1e-6)) {
        LOG("FAIL: all-RoPE pattern behaves like the default pattern (rope_pattern ignored?)\n");
        n_failed++;
    }
    if (!(nmse_mixed > 1e-6)) {
        LOG("FAIL: pattern 1,0,1,1 behaves like all-RoPE\n");
        n_failed++;
    }
    LOG(n_failed == 0 ? "Summary: llama4 rope_pattern test passed\n" : "Summary: llama4 rope_pattern test failed\n");

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return n_failed == 0 ? 0 : 1;
}

// counts the ops that read the KV cache through lists of cells
static bool count_kv_rows_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    if (ask && ((t->op == GGML_OP_FLASH_ATTN_EXT && t->src[5]) || (t->op == GGML_OP_LIGHTNING_INDEXER && t->src[4]))) {
        ++*(size_t *) user_data;
    }
    return false;
}

// logits of three sequences whose cells are scattered over one unified KV cache
static std::vector<float> get_logits_scattered(llama_model * model, const std::vector<llama_token> & tokens, const bool rows, size_t & n_rows_ops) {
    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx             = 512;
    ctx_params.n_ubatch          = 32;
    ctx_params.n_seq_max         = 3;
    ctx_params.kv_unified        = true;
    ctx_params.n_threads         = 4;
    ctx_params.n_threads_batch   = 4;
    ctx_params.cb_eval           = count_kv_rows_cb;
    ctx_params.cb_eval_user_data = &n_rows_ops;

    // read when the context is created
#ifdef _WIN32
    _putenv_s("LLAMA_KV_ROWS_DISABLE", rows ? "" : "1"); // an empty value removes it
#else
    rows ? unsetenv("LLAMA_KV_ROWS_DISABLE") : setenv("LLAMA_KV_ROWS_DISABLE", "1", 1);
#endif
    llama_context_ptr lctx(llama_init_from_model(model, ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }
    n_rows_ops = 0;

    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_pos n_past[3] = { 0, 0, 0 };
    size_t i_token = 0;
    std::vector<float> ret;

    // one batch with n[s] tokens of each sequence, taken in turn
    const auto decode = [&](std::array<int, 3> n) {
        common_batch batch(lctx.get());
        while (n[0] + n[1] + n[2] > 0) {
            for (int seq = 0; seq < 3; ++seq) {
                if (n[seq] > 0) {
                    batch.add(tokens[i_token++ % tokens.size()], n_past[seq]++, seq, true);
                    --n[seq];
                }
            }
        }
        if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("failed to decode batch");
        }
        for (int32_t i = 0; i < batch.size(); ++i) {
            const float * logits_ith = llama_get_logits_ith(lctx.get(), i);
            ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
        }
    };

    // longer than a sliding window (32), whose cache of 256 cells is full before the end: cells out of the window are taken again
    for (int i = 0; i < 12; ++i) {
        decode({ 9, 0, 0 });
        decode({ 0, 5, 0 });
        decode({ 0, 0, 3 });
    }
    // sequence 1 starts again: its new tokens fill the holes that it left, and go on behind the others
    llama_memory_seq_rm(llama_get_memory(lctx.get()), 1, -1, -1);
    n_past[1] = 0;
    decode({ 0, 75, 0 });
    // batches of all three, also of different lengths and longer than a ubatch
    decode({ 6, 6, 6 });
    decode({ 2, 21, 13 });
    for (int i = 0; i < 4; ++i) {
        decode({ 1, 1, 1 });
    }

    return ret;
}

struct loopcd_run {
    std::vector<float> logits;  // of three sequences in one batch, [n_seq*n_tokens*n_vocab], a token of each in turn
    size_t n_nodes    = 0;      // of the graph
    size_t state_size = 0;      // of the KV cache of sequence 0
};

// three sequences with the same tokens in one unified KV cache, each with its own LoopCD weight (NaN: the model's)
static loopcd_run run_loopcd(llama_model * model, const std::vector<llama_token> & tokens, const std::array<float, 3> & w) {
    loopcd_run res;
    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx             = 512;
    ctx_params.n_ubatch          = 48;
    ctx_params.n_seq_max         = 3;
    ctx_params.kv_unified        = true;
    ctx_params.n_threads         = 4;
    ctx_params.n_threads_batch   = 4;
    ctx_params.cb_eval           = [](ggml_tensor * /*t*/, bool ask, void * user_data) { *(size_t *) user_data += ask; return false; };
    ctx_params.cb_eval_user_data = &res.n_nodes;
    llama_context_ptr lctx(llama_init_from_model(model, ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }
    res.n_nodes = 0;
    common_batch batch(lctx.get());
    for (int seq = 0; seq < 3; ++seq) {
        llama_set_loopcd_w(lctx.get(), seq, w[seq]);
    }
    for (size_t i = 0; i < tokens.size(); ++i) {
        for (int seq = 0; seq < 3; ++seq) {
            batch.add(tokens[i], i, seq, true);
        }
    }
    if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    for (int32_t i = 0; i < batch.size(); ++i) {
        const float * logits_ith = llama_get_logits_ith(lctx.get(), i);
        res.logits.insert(res.logits.end(), logits_ith, logits_ith + n_vocab);
    }
    res.state_size = llama_state_seq_get_size(lctx.get(), 0);
    return res;
}

// LoopCD: z' = z + w (z - z1), where z1 is what the model says after the first cycle of its loop
static int test_loopcd(const size_t seed, const float stdev) {
    // the refusals are wanted, and would read like errors of the test
    llama_log_set([](ggml_log_level /*level*/, const char * /*text*/, void * /*user_data*/) {}, nullptr);
    const auto make = [&](const llm_arch arch, const char * key_mode, const char * mode, const bool gate_shut = false) {
        gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true, 4);
        llama_model_params model_params = llama_model_default_params();
        // as --loopcd and --override-kv give it
        llama_model_kv_override overrides[2] = {};
        if (mode != nullptr) {
            overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
            snprintf(overrides[0].key,     sizeof(overrides[0].key),     "%s", key_mode);
            snprintf(overrides[0].val_str, sizeof(overrides[0].val_str), "%s", mode);
            model_params.kv_overrides = overrides;
        }
        model_params.progress_callback = silent_model_load_progress;
        ggml_backend_dev_t no_devs[] = { nullptr };
        model_params.devices = no_devs;
        tensor_data_params tensor_params = { seed, stdev, false };
        tensor_params.loop_gate_shut = gate_shut;
        return llama_model_ptr(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &tensor_params, model_params));
    };
    size_t n_tests = 0, n_failed = 0;
    const auto check = [&](const char * what, const bool ok) {
        n_tests++;
        n_failed += !ok;
        LOG("|%-78s|%s\n", what, ok ? "\033[1;32mOK\033[0m" : "\033[1;31mFAIL\033[0m");
    };
    common_log_flush(common_log_main());

    const std::vector<llama_token> tokens = get_tokens(40, 128, seed);
    const float own = std::numeric_limits<float>::quiet_NaN();
    const char * key = "glm-loop.loopcd.mode";

    llama_model_ptr m_plain = make(LLM_ARCH_GLM_LOOP, key, nullptr);
    llama_model_ptr m_off   = make(LLM_ARCH_GLM_LOOP, key, "off");
    llama_model_ptr m_on    = make(LLM_ARCH_GLM_LOOP, key, "logits");
    llama_model_ptr m_any   = make(LLM_ARCH_GLM_LOOP, "loopcd.mode", "logits");
    llama_model_ptr m_first = make(LLM_ARCH_GLM_LOOP, key, nullptr, true);
    GGML_ASSERT(m_plain && m_off && m_on && m_any && m_first);

    float    w = 0.0f;
    uint32_t n = 0;
    check("without the key and with 'off' it is off", !llama_model_loopcd(m_plain.get(), nullptr, nullptr) && !llama_model_loopcd(m_off.get(), nullptr, nullptr));
    check("on: the weight is 0.3, the layers are those after the loop", llama_model_loopcd(m_on.get(), &w, &n) && w == 0.3f && n == 1);
    check("on: the model's layer count is the one without it", llama_model_n_layer(m_on.get()) == llama_model_n_layer(m_plain.get()));

    const loopcd_run plain = run_loopcd(m_plain.get(), tokens, { own, own, own });
    const loopcd_run off   = run_loopcd(m_off.get(),   tokens, { own, own, own });
    const loopcd_run first = run_loopcd(m_first.get(), tokens, { own, own, own });
    const loopcd_run on    = run_loopcd(m_on.get(),    tokens, { own, own, own });
    const loopcd_run any   = run_loopcd(m_any.get(),   tokens, { own, own, own });
    const loopcd_run zero  = run_loopcd(m_on.get(),    tokens, { 0.0f, 0.0f, 0.0f });
    const loopcd_run mixed = run_loopcd(m_on.get(),    tokens, { 0.0f, own, 0.0f });
    const loopcd_run minus = run_loopcd(m_on.get(),    tokens, { -1.0f, -1.0f, -1.0f });

    check("off: the same logits, graph and cache as without the key", off.logits == plain.logits && off.n_nodes == plain.n_nodes && off.state_size == plain.state_size);
    check("on: a larger graph, and a larger cache that is saved with the sequence", on.n_nodes > plain.n_nodes && on.state_size > plain.state_size);
    check("weight 0: the logits of the model without LoopCD, bit for bit", zero.logits == plain.logits);
    check("weight -1: the logits of a model whose second cycle does nothing", nmse(first.logits, minus.logits) <= 1e-10 && nmse(first.logits, plain.logits) > 1e-3);

    std::vector<float> formula(plain.logits.size());
    for (size_t i = 0; i < formula.size(); ++i) {
        formula[i] = plain.logits[i] + 0.3f*(plain.logits[i] - first.logits[i]);
    }
    check("weight 0.3: z + 0.3 (z - z1), with both from other models", nmse(formula, on.logits) <= 1e-10 && nmse(plain.logits, on.logits) > 1e-4);
    check("the key for any looped model gives the same", any.logits == on.logits);

    bool each = true;
    const size_t n_vocab = plain.logits.size()/(3*tokens.size());
    for (size_t i = 0; i < 3*tokens.size(); ++i) {
        const auto & want = i % 3 == 1 ? on.logits : plain.logits;
        each = each && std::equal(mixed.logits.begin() + i*n_vocab, mixed.logits.begin() + (i + 1)*n_vocab, want.begin() + i*n_vocab);
    }
    check("one batch, a weight a sequence: each as if all had its weight", each);

    check("an unknown mode is refused", !make(LLM_ARCH_GLM_LOOP, key, "other"));
    for (const llm_arch arch : { LLM_ARCH_LLAMA, LLM_ARCH_GLM_DSA, LLM_ARCH_INKLING2_LOOP }) {
        const std::string name = llama_arch_name(arch);
        check((name + ": loads without, refuses LoopCD").c_str(), make(arch, key, nullptr) && !make(arch, "loopcd.mode", "logits") && !make(arch, (name + ".loopcd.mode").c_str(), "logits"));
    }

    LOG(n_failed == 0 ? "Summary: all %zu test(s) passed\n" : "Summary: %zu test(s) executed, %zu failed\n", n_tests, n_failed);
    return n_failed == 0 ? 0 : 1;
}

// a unified KV cache read through lists of the cells of each sequence must give what masks over the whole cache give
static int test_kv_rows(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity, const char * target_backend) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    std::vector<ggml_backend_dev_t> devs;
    if (target_backend != nullptr) {
        devs.push_back(ggml_backend_dev_by_name(target_backend));
    }
    const std::vector<llama_token> tokens = get_tokens(199, 128, seed);

    const std::string template_row = "|%16s|%9s|%9s|%12s|%s\n";

    size_t n_tests  = 0;
    size_t n_failed = 0;
    common_log_flush(common_log_main());
    LOG(template_row.c_str(), "Model arch.", "Top-k", "List ops", "NMSE", "Status");

    for (const llm_arch arch : { LLM_ARCH_GLM_DSA, LLM_ARCH_GLM_LOOP, LLM_ARCH_KIMI_K31 }) {
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        // cells that the indexer picks for a token: all, or a part of them (only on the CPU, see get_gguf_ctx)
        const bool has_top_k = arch != LLM_ARCH_KIMI_K31;
        for (const uint32_t top_k : { 131072, 16 }) {
            if (top_k == 16 && (!has_top_k || !devs.empty())) {
                continue;
            }
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true, 4);
            if (has_top_k) {
                gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_INDEXER_TOP_K).c_str(), top_k);
            }
            const std::string top_k_str = !has_top_k ? "" : top_k == 16 ? "16" : "all";

            n_tests++;
            size_t n_ops_rows = 0;
            size_t n_ops_mask = 0;
            char nmse_str[16] = "";
            std::string status;
            try {
                llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, devs);
                const std::vector<float> logits_mask = get_logits_scattered(model.get(), tokens, false, n_ops_mask);
                const std::vector<float> logits_rows = get_logits_scattered(model.get(), tokens, true,  n_ops_rows);
                const double nmse_val = nmse(logits_mask, logits_rows);
                snprintf(nmse_str, sizeof(nmse_str), "%.2e", nmse_val);
                if (n_ops_rows == 0 && !devs.empty()) {
                    status = "\033[1;33mSKIP\033[0m (no lists on this device)";
                } else if (n_ops_rows == 0 || n_ops_mask != 0) {
                    status = "\033[1;31mFAIL\033[0m (the lists were not switched)";
                } else if (!(nmse_val <= 1e-6)) {
                    status = "\033[1;31mFAIL\033[0m";
                } else {
                    status = "\033[1;32mOK\033[0m";
                }
            } catch (const std::exception & err) {
                status = std::string("\033[1;31mERROR\033[0m (") + err.what() + ")";
            }
            n_failed += status.find("31m") != std::string::npos;
            LOG(template_row.c_str(), llama_arch_name(arch), top_k_str.c_str(), std::to_string(n_ops_rows).c_str(), nmse_str, status.c_str());
        }
    }

    if (n_tests == 0) {
        LOG("Summary: no tests executed\n");
    } else if (n_failed == 0) {
        LOG("Summary: all %zu test(s) passed\n", n_tests);
    } else {
        LOG("Summary: %zu test(s) executed, %zu failed\n", n_tests, n_failed);
    }

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return n_failed == 0 ? 0 : 1;
}

static bool add_rpc_devices(const std::string & endpoints) {
    ggml_backend_reg_t rpc_reg = ggml_backend_reg_by_name("RPC");
    if (rpc_reg == nullptr) {
        LOG_ERR("%s: RPC backend not available\n", __func__);
        return false;
    }
    typedef ggml_backend_reg_t (*add_server_t)(const char * endpoint);
    auto add_server = (add_server_t) ggml_backend_reg_get_proc_address(rpc_reg, "ggml_backend_rpc_add_server");
    if (add_server == nullptr) {
        LOG_ERR("%s: RPC backend has no ggml_backend_rpc_add_server\n", __func__);
        return false;
    }
    std::stringstream ss(endpoints);
    std::string endpoint;
    while (std::getline(ss, endpoint, ',')) {
        ggml_backend_reg_t reg = add_server(endpoint.c_str());
        if (reg == nullptr) {
            LOG_ERR("%s: failed to connect to RPC server %s\n", __func__, endpoint.c_str());
            return false;
        }
        ggml_backend_register(reg);
    }
    return true;
}

// tiered expert stacks: a plain stack ffn_<k>_exps.weight split into a plain part (same name) and a rich part
// ffn_<k>_exps_hi.weight, with F32 maps [1, n_expert] from the expert to its row in each stack (-1: not in that stack)
enum tier_layout {
    TIER_LAYOUT_NONE,     // nothing split (with add_scales: the unsplit reference with scales)
    TIER_LAYOUT_GU_DOWN,  // gate and up share one partition and the ffn_gu_map pair, down has its own pair
    TIER_LAYOUT_SEPARATE, // gate, up and down each have their own partition and map pair
    TIER_LAYOUT_DOWN,     // only the down stacks are split
    TIER_LAYOUT_MIXED,    // own map pairs; per layer with experts in turn: down only, gate only, up + down, all three
};

enum tier_fault {
    TIER_FAULT_NONE,
    TIER_FAULT_SWAP,  // every map names two experts' rows the other way round: valid maps, the wrong weights
    // the rest change the first split stack only, and the load must refuse each
    TIER_FAULT_RANGE,       // its map names a row past the end of its stack
    TIER_FAULT_BOTH,        // an expert in both stacks (and so another in neither, the lower-numbered one in both)
    TIER_FAULT_NEITHER,     // an expert in neither stack
    TIER_FAULT_DUP,         // a row of a stack named twice
    TIER_FAULT_MAP_TYPE,    // the maps stored as F16
    TIER_FAULT_MAP_SHAPE,   // the plain stack's map one entry too long
    TIER_FAULT_HI_ONLY,     // the rich stack without its plain stack
    TIER_FAULT_INPUT_SCALE, // an input scale on the plain stack
};

// what the load must say when it refuses a fault
static const char * tier_fault_refusal(const tier_fault fault) {
    switch (fault) {
        case TIER_FAULT_RANGE:       return "has row";
        case TIER_FAULT_BOTH:        return "is in 2 of the stacks";
        case TIER_FAULT_NEITHER:     return "is in 0 of the stacks";
        case TIER_FAULT_DUP:         return "is named twice";
        case TIER_FAULT_MAP_TYPE:    return "must be F32";
        case TIER_FAULT_MAP_SHAPE:   return "_map_lo.weight' has wrong shape";
        case TIER_FAULT_HI_ONLY:     return "but not";
        case TIER_FAULT_INPUT_SCALE: return "an input scale on a tiered expert stack";
        default:                     return nullptr;
    }
}

struct tier_partition {
    std::vector<int32_t> order[2]; // order[s][r]: the expert in row r of stack s (0 plain, 1 rich)
    std::vector<int32_t> rows[2];  // rows[s][e]: the row of expert e in stack s, -1 if it is in the other stack
};

// a random partition with both stacks non-empty (n_hi experts in the rich stack, random if 0), and the rows of each
// stack in a random order; with by_parity the odd experts are the rich stack and the even the plain one, in order
static tier_partition make_tier_partition(const int64_t n_expert, std::mt19937 & gen, int64_t n_hi = 0, const bool by_parity = false) {
    GGML_ASSERT(n_expert >= 2 && n_hi >= 0 && n_hi < n_expert);
    std::vector<int32_t> experts(n_expert);
    std::iota(experts.begin(), experts.end(), 0);
    tier_partition p;
    if (by_parity) {
        for (int32_t e = 0; e < (int32_t) n_expert; e++) {
            p.order[e % 2].push_back(e);
        }
    } else {
        std::shuffle(experts.begin(), experts.end(), gen);
        if (n_hi == 0) {
            n_hi = std::uniform_int_distribution<int64_t>(1, n_expert - 1)(gen);
        }
        p.order[1].assign(experts.begin(), experts.begin() + n_hi);
        p.order[0].assign(experts.begin() + n_hi, experts.end());
    }
    for (int s = 0; s < 2; s++) {
        p.rows[s].assign(n_expert, -1);
        for (size_t r = 0; r < p.order[s].size(); r++) {
            p.rows[s][p.order[s][r]] = (int32_t) r;
        }
    }
    return p;
}

// a per-channel per-expert weight scale [rows, n_expert] for an expert stack: the same values whatever the split
static std::vector<float> tier_stack_scale(const std::string & name, const int64_t n_rows, const int64_t n_expert) {
    std::mt19937 gen(std::hash<std::string>{}(name));
    std::uniform_real_distribution<float> dist(0.5f, 2.0f);
    std::vector<float> ret(n_rows*n_expert);
    for (float & v : ret) {
        v = dist(gen);
    }
    return ret;
}

// rewrites the model file src with its expert stacks split per layout, and with add_scales a weight scale
// <stack>.scale [rows, n] on every expert stack (split with it, in its row order); with by_parity, each split puts the
// odd experts in the rich stack and the even in the plain one (else, with add_scales, one rich expert and one plain
// expert in turn); returns the number of stacks changed
static int write_tiered_gguf(const std::string & src, const std::string & dst, const tier_layout layout, const tier_fault fault, const size_t seed,
        const bool add_scales = false, const bool by_parity = false) {
    ggml_context * ctx_src_raw = nullptr;
    gguf_context_ptr gguf_src(gguf_init_from_file(src.c_str(), { /*no_alloc =*/ false, /*ctx =*/ &ctx_src_raw }));
    if (!gguf_src) {
        throw std::runtime_error("failed to read " + src);
    }
    ggml_context_ptr ctx_src(ctx_src_raw);
    const int64_t n_tensors = gguf_get_n_tensors(gguf_src.get());

    size_t mem = 0;
    for (int64_t i = 0; i < n_tensors; i++) {
        const ggml_tensor * t = ggml_get_tensor(ctx_src.get(), gguf_get_tensor_name(gguf_src.get(), i));
        // a split stack's two parts, up to two maps, and the scales of the two parts
        mem += ggml_nbytes(t) + 7*(ggml_tensor_overhead() + GGML_MEM_ALIGN) + (2*t->ne[2] + 2 + 2*t->ne[1]*t->ne[2])*sizeof(float);
    }
    ggml_context_ptr ctx_dst(ggml_init({ mem, nullptr, /*no_alloc =*/ false }));
    gguf_context_ptr gguf_dst(gguf_init_empty());
    gguf_set_kv(gguf_dst.get(), gguf_src.get());

    std::mt19937 gen(seed);
    std::map<std::string, tier_partition> partitions; // by map prefix, e.g. blk.3.ffn_gu
    bool fault_done = false;
    int n_changed = 0;
    std::map<int, int> mixed_patterns; // layer -> pattern of TIER_LAYOUT_MIXED, in the order the layers come
    const std::regex re_stack(R"(^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$)");
    const std::regex re_stack_scale(R"(^blk\.\d+\.ffn_(gate|up|down)_exps\.(scale|input_scale)$)");
    // the scale of a stack (or of one part of it) with the experts in the given order
    const auto add_scale = [&](const ggml_tensor * stack, const std::string & part_name, const std::vector<int32_t> & experts) {
        const std::vector<float> full = tier_stack_scale(ggml_get_name(stack), stack->ne[1], stack->ne[2]);
        ggml_tensor * sc = ggml_new_tensor_2d(ctx_dst.get(), GGML_TYPE_F32, stack->ne[1], (int64_t) experts.size());
        ggml_set_name(sc, (part_name.substr(0, part_name.size() - strlen(".weight")) + ".scale").c_str());
        for (size_t r = 0; r < experts.size(); r++) {
            memcpy((float *) sc->data + r*stack->ne[1], full.data() + experts[r]*stack->ne[1], stack->ne[1]*sizeof(float));
        }
        gguf_add_tensor(gguf_dst.get(), sc);
    };
    for (int64_t i = 0; i < n_tensors; i++) {
        const char * name = gguf_get_tensor_name(gguf_src.get(), i);
        ggml_tensor * t = ggml_get_tensor(ctx_src.get(), name);
        if (std::regex_match(name, re_stack_scale)) {
            throw std::runtime_error(std::string("the fixture already has expert scales: ") + name);
        }
        std::cmatch match;
        const bool is_stack = std::regex_match(name, match, re_stack) && ggml_n_dims(t) == 3 && t->ne[2] >= 2;
        const std::string kind = is_stack ? match[2].str() : "";
        bool split = is_stack && layout != TIER_LAYOUT_NONE && (layout != TIER_LAYOUT_DOWN || kind == "down");
        if (split && layout == TIER_LAYOUT_MIXED) {
            const int il = std::stoi(match[1].str());
            const auto it_p = mixed_patterns.emplace(il, (int) mixed_patterns.size() % 4).first;
            static const char * const tiered[4] = { "down", "gate", "up down", "gate up down" };
            split = std::regex_search(tiered[it_p->second], std::regex("\\b" + kind + "\\b"));
        }
        if (!split) {
            gguf_add_tensor(gguf_dst.get(), t);
            if (is_stack && add_scales) {
                std::vector<int32_t> all(t->ne[2]);
                std::iota(all.begin(), all.end(), 0);
                add_scale(t, name, all);
                n_changed++;
            }
            continue;
        }
        const std::string map_kind = layout == TIER_LAYOUT_GU_DOWN && kind != "down" ? "gu" : kind;
        const std::string prefix   = "blk." + match[1].str() + ".ffn_" + map_kind;
        auto it = partitions.find(prefix);
        const bool new_maps = it == partitions.end();
        if (new_maps) {
            // with scales, stacks of one expert in turn (a scale [rows, 1]): one rich expert, then one plain expert
            const int64_t n_hi = !add_scales ? 0 : partitions.size() % 2 == 0 ? 1 : t->ne[2] - 1;
            it = partitions.emplace(prefix, make_tier_partition(t->ne[2], gen, n_hi, by_parity)).first;
        }
        const tier_partition & p = it->second;
        // a fault of one stack goes to the first split stack, which also makes the first maps
        const bool fault_here = fault != TIER_FAULT_NONE && fault != TIER_FAULT_SWAP && !fault_done;
        GGML_ASSERT(!fault_here || new_maps);

        // the two parts hold the experts' weights in the partition's row order
        ggml_tensor * parts[2];
        for (int s = 0; s < 2; s++) {
            parts[s] = ggml_new_tensor_3d(ctx_dst.get(), t->type, t->ne[0], t->ne[1], (int64_t) p.order[s].size());
            ggml_set_name(parts[s], s == 0 ? name : (std::string(name).substr(0, strlen(name) - strlen(".weight")) + "_hi.weight").c_str());
            for (size_t r = 0; r < p.order[s].size(); r++) {
                memcpy((char *) parts[s]->data + r*parts[s]->nb[2], (const char *) t->data + p.order[s][r]*t->nb[2], t->nb[2]);
            }
            if (s == 0 && fault_here && fault == TIER_FAULT_HI_ONLY) {
                continue;
            }
            gguf_add_tensor(gguf_dst.get(), parts[s]);
            if (add_scales) {
                add_scale(t, ggml_get_name(parts[s]), p.order[s]);
            }
        }
        if (fault_here && fault == TIER_FAULT_INPUT_SCALE) {
            ggml_tensor * xs = ggml_new_tensor_1d(ctx_dst.get(), GGML_TYPE_F32, 1);
            ggml_set_name(xs, (std::string(name).substr(0, strlen(name) - strlen(".weight")) + ".input_scale").c_str());
            ((float *) xs->data)[0] = 1.0f;
            gguf_add_tensor(gguf_dst.get(), xs);
        }
        n_changed++;

        if (new_maps) {
            std::vector<int32_t> rows[2] = { p.rows[0], p.rows[1] };
            // a stack with two rows, and the first expert of the other stack
            const int s2 = p.order[0].size() >= 2 ? 0 : 1;
            GGML_ASSERT(p.order[s2].size() >= 2);
            const int32_t e0 = p.order[s2][0];
            const int32_t e1 = p.order[s2][1];
            const int32_t eo = p.order[1 - s2][0];
            if (fault == TIER_FAULT_SWAP) {
                std::swap(rows[s2][e0], rows[s2][e1]);
            } else if (fault_here) {
                switch (fault) {
                    case TIER_FAULT_RANGE:   rows[s2][e0] = (int32_t) p.order[s2].size(); break;
                    case TIER_FAULT_NEITHER: rows[s2][e0] = -1;                           break;
                    case TIER_FAULT_DUP:     rows[s2][e1] = rows[s2][e0];                 break;
                    case TIER_FAULT_BOTH:
                        // the lower-numbered of e0 / eo takes the other's row too, the other loses its row: the load
                        // meets the expert in both stacks first
                        if (e0 < eo) {
                            rows[1 - s2][e0] = rows[1 - s2][eo];
                            rows[1 - s2][eo] = -1;
                        } else {
                            rows[s2][eo] = rows[s2][e0];
                            rows[s2][e0] = -1;
                        }
                        break;
                    default: break;
                }
            }
            if (fault_here) {
                fault_done = true;
            }
            for (int s = 0; s < 2; s++) {
                const bool f16  = fault_here && fault == TIER_FAULT_MAP_TYPE;
                const bool long_map = fault_here && fault == TIER_FAULT_MAP_SHAPE && s == 0;
                const int64_t n = t->ne[2] + (long_map ? 1 : 0);
                ggml_tensor * m = ggml_new_tensor_2d(ctx_dst.get(), f16 ? GGML_TYPE_F16 : GGML_TYPE_F32, 1, n);
                ggml_set_name(m, (prefix + (s == 0 ? "_map_lo.weight" : "_map_hi.weight")).c_str());
                for (int64_t e = 0; e < n; e++) {
                    const float v = e < t->ne[2] ? (float) rows[s][e] : -1.0f;
                    if (f16) {
                        ((ggml_fp16_t *) m->data)[e] = ggml_fp32_to_fp16(v);
                    } else {
                        ((float *) m->data)[e] = v;
                    }
                }
                gguf_add_tensor(gguf_dst.get(), m);
            }
        }
    }
    if (n_changed > 0 && !gguf_write_to_file(gguf_dst.get(), dst.c_str(), /*only_meta =*/ false)) {
        throw std::runtime_error("failed to write " + dst);
    }
    return n_changed;
}

// the logits of a model file; on the CPU alone unless devs names devices
static std::vector<float> get_file_logits(const std::string & path, const size_t seed, const float stdev,
        const std::vector<ggml_backend_dev_t> & devs, const std::vector<llama_token> & tokens) {
    FILE * file = fopen(path.c_str(), "rb");
    if (file == nullptr) {
        throw std::runtime_error("failed to open " + path);
    }
    std::vector<float> logits;
    try {
        auto model_and_ctx = get_model_and_ctx(nullptr, file, seed, stdev, devs);
        logits = get_logits(model_and_ctx.first.get(), model_and_ctx.second.get(), tokens, false);
    } catch (const std::runtime_error &) {
        fclose(file);
        throw;
    }
    fclose(file);
    return logits;
}

// the model file src with a draft layer added: blk.<n> a copy of the last layer, block_count n + 1 and
// nextn_predict_layers 1. An arch that loads a draft layer without its head (nextn_flags) skips that layer: with_head
// adds the head's tensors (random projection, norms of ones), so that a draft context can read the layer. Returns
// false if src already has a draft layer.
static bool write_draft_layer_gguf(const std::string & src, const std::string & dst, const llm_arch arch, const bool with_head = false,
        const size_t seed = 0) {
    ggml_context * ctx_src_raw = nullptr;
    gguf_context_ptr gguf_src(gguf_init_from_file(src.c_str(), { /*no_alloc =*/ false, /*ctx =*/ &ctx_src_raw }));
    if (!gguf_src) {
        throw std::runtime_error("failed to read " + src);
    }
    ggml_context_ptr ctx_src(ctx_src_raw);
    const std::string a = llama_arch_name(arch);
    const int64_t kid_nextn = gguf_find_key(gguf_src.get(), (a + ".nextn_predict_layers").c_str());
    if (kid_nextn >= 0 && gguf_get_val_u32(gguf_src.get(), kid_nextn) > 0) {
        return false;
    }
    const int64_t kid = gguf_find_key(gguf_src.get(), (a + ".block_count").c_str());
    if (kid < 0) {
        throw std::runtime_error("no block_count in " + src);
    }
    const uint32_t n_layer = gguf_get_val_u32(gguf_src.get(), kid);
    const std::string last = "blk." + std::to_string(n_layer - 1) + ".";
    const std::string next = "blk." + std::to_string(n_layer) + ".";

    const int64_t n_tensors = gguf_get_n_tensors(gguf_src.get());
    size_t mem = 0;
    for (int64_t i = 0; i < n_tensors; i++) {
        const ggml_tensor * t = ggml_get_tensor(ctx_src.get(), gguf_get_tensor_name(gguf_src.get(), i));
        mem += ggml_nbytes(t) + ggml_tensor_overhead() + GGML_MEM_ALIGN;
    }
    const int64_t n_embd = ggml_get_tensor(ctx_src.get(), "token_embd.weight")->ne[0];
    // with hyper-connections the draft layer reads the wide state and has a mixer of its own before the head
    const ggml_tensor * hc_down = ggml_get_tensor(ctx_src.get(), "output_hc_down.weight");
    const int64_t n_state = hc_down ? hc_down->ne[0] : n_embd;
    if (with_head) {
        mem += (2*n_embd*n_embd + n_embd + n_state)*sizeof(float) + 3*(ggml_tensor_overhead() + GGML_MEM_ALIGN);
    }
    ggml_context_ptr ctx_dst(ggml_init({ mem, nullptr, /*no_alloc =*/ false }));
    gguf_context_ptr gguf_dst(gguf_init_empty());
    gguf_set_kv(gguf_dst.get(), gguf_src.get());
    gguf_set_val_u32(gguf_dst.get(), (a + ".block_count").c_str(), n_layer + 1);
    gguf_set_val_u32(gguf_dst.get(), (a + ".nextn_predict_layers").c_str(), 1);
    // the lists with one entry per layer: the added layer's entry is the last layer's
    for (int64_t i = 0; with_head && i < gguf_get_n_kv(gguf_src.get()); i++) {
        if (gguf_get_kv_type(gguf_src.get(), i) != GGUF_TYPE_ARRAY || gguf_get_arr_type(gguf_src.get(), i) == GGUF_TYPE_STRING ||
                gguf_get_arr_n(gguf_src.get(), i) != n_layer) {
            continue;
        }
        const char *    key  = gguf_get_key(gguf_src.get(), i);
        const gguf_type type = gguf_get_arr_type(gguf_src.get(), i);
        const size_t    size = type == GGUF_TYPE_BOOL ? 1 : 4;
        if (strncmp(key, a.c_str(), a.size()) != 0 ||
                (type != GGUF_TYPE_BOOL && type != GGUF_TYPE_UINT32 && type != GGUF_TYPE_INT32 && type != GGUF_TYPE_FLOAT32)) {
            continue;
        }
        const uint8_t * data = (const uint8_t *) gguf_get_arr_data(gguf_src.get(), i);
        std::vector<uint8_t> list(data, data + n_layer*size);
        list.insert(list.end(), data + (n_layer - 1)*size, data + n_layer*size);
        gguf_set_arr_data(gguf_dst.get(), key, type, list.data(), n_layer + 1);
    }
    std::vector<ggml_tensor *> copies;
    for (int64_t i = 0; i < n_tensors; i++) {
        const char * name = gguf_get_tensor_name(gguf_src.get(), i);
        ggml_tensor * t = ggml_get_tensor(ctx_src.get(), name);
        gguf_add_tensor(gguf_dst.get(), t);
        const bool is_layer = strncmp(name, last.c_str(), last.size()) == 0;
        const bool is_mixer = with_head && strncmp(name, "output_hc_", 10) == 0;
        if (is_layer || is_mixer) {
            ggml_tensor * c = ggml_dup_tensor(ctx_dst.get(), t);
            ggml_set_name(c, (next + (is_layer ? std::string(name + last.size()) : "nextn.hc_head_" + std::string(name + 10))).c_str());
            memcpy(c->data, t->data, ggml_nbytes(t));
            copies.push_back(c);
        }
    }
    if (with_head) {
        ggml_tensor * eh_proj = ggml_new_tensor_2d(ctx_dst.get(), GGML_TYPE_F32, 2*n_embd, n_embd);
        std::mt19937 gen(seed);
        std::normal_distribution<float> dist(0.0f, 0.1f);
        for (int64_t i = 0; i < ggml_nelements(eh_proj); i++) {
            ((float *) eh_proj->data)[i] = dist(gen);
        }
        ggml_set_name(eh_proj, (next + "nextn.eh_proj.weight").c_str());
        copies.push_back(eh_proj);
        for (const auto & [name, n] : { std::pair("nextn.enorm.weight", n_embd), std::pair("nextn.hnorm.weight", n_state) }) {
            ggml_tensor * norm = ggml_new_tensor_1d(ctx_dst.get(), GGML_TYPE_F32, n);
            std::fill_n((float *) norm->data, n, 1.0f);
            ggml_set_name(norm, (next + name).c_str());
            copies.push_back(norm);
        }
    }
    for (ggml_tensor * c : copies) {
        gguf_add_tensor(gguf_dst.get(), c);
    }
    if (!gguf_write_to_file(gguf_dst.get(), dst.c_str(), /*only_meta =*/ false)) {
        throw std::runtime_error("failed to write " + dst);
    }
    return true;
}

// a LoRA adapter for arch with a rank-2 delta on each named weight ({ne0, ne1} or {ne0, ne1, n_expert}); alpha = rank,
// so the delta is scaled by the adapter scale alone
static void write_lora_gguf(const std::string & dst, const llm_arch arch, const std::vector<std::pair<std::string, std::vector<int64_t>>> & weights,
        const size_t seed) {
    const int64_t rank = 2;
    size_t mem = 0;
    for (const auto & w : weights) {
        int64_t n = rank;
        for (const int64_t ne : w.second) {
            n *= ne;
        }
        mem += 2*(n*sizeof(float) + ggml_tensor_overhead() + GGML_MEM_ALIGN);
    }
    ggml_context_ptr ctx(ggml_init({ mem, nullptr, /*no_alloc =*/ false }));
    gguf_context_ptr gguf(gguf_init_empty());
    gguf_set_val_str(gguf.get(), "general.type", "adapter");
    gguf_set_val_str(gguf.get(), "general.architecture", llama_arch_name(arch));
    gguf_set_val_str(gguf.get(), "adapter.type", "lora");
    gguf_set_val_f32(gguf.get(), "adapter.lora.alpha", (float) rank);
    std::mt19937 gen(seed);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    for (const auto & [name, ne] : weights) {
        const int64_t n_exp = ne.size() > 2 ? ne[2] : 1;
        // a: [ne0, rank(, n_expert)] reads the input, b: [rank, ne1(, n_expert)] writes the output
        ggml_tensor * ta = ne.size() > 2 ? ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, ne[0], rank, n_exp) :
                                           ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, ne[0], rank);
        ggml_tensor * tb = ne.size() > 2 ? ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, rank, ne[1], n_exp) :
                                           ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, rank, ne[1]);
        ggml_set_name(ta, (name + ".lora_a").c_str());
        ggml_set_name(tb, (name + ".lora_b").c_str());
        for (ggml_tensor * t : {ta, tb}) {
            for (int64_t i = 0; i < ggml_nelements(t); i++) {
                ((float *) t->data)[i] = dist(gen);
            }
            gguf_add_tensor(gguf.get(), t);
        }
    }
    if (!gguf_write_to_file(gguf.get(), dst.c_str(), /*only_meta =*/ false)) {
        throw std::runtime_error("failed to write " + dst);
    }
}

// the logits of a model file on the CPU alone or on devs, with a LoRA adapter at scale 1 (refused: throws), or with the
// MoE cache (moe_cache_size > 0)
static std::vector<float> get_file_logits_with(const std::string & path, const size_t seed, const float stdev,
        const std::vector<ggml_backend_dev_t> & devs, const std::vector<llama_token> & tokens, const std::string & lora_path,
        const size_t moe_cache_size = 0) {
    FILE * file = fopen(path.c_str(), "rb");
    if (file == nullptr) {
        throw std::runtime_error("failed to open " + path);
    }
    std::vector<float> logits;
    try {
        auto model_and_ctx = get_model_and_ctx(nullptr, file, seed, stdev, devs, LLAMA_SPLIT_MODE_LAYER, false, nullptr, moe_cache_size);
        if (!lora_path.empty()) {
            llama_adapter_lora * adapter = llama_adapter_lora_init(model_and_ctx.first.get(), lora_path.c_str());
            if (adapter == nullptr) {
                throw std::runtime_error("the LoRA adapter was refused");
            }
            float scale = 1.0f;
            if (llama_set_adapters_lora(model_and_ctx.second.get(), &adapter, 1, &scale) != 0) {
                throw std::runtime_error("failed to set the LoRA adapter");
            }
        }
        logits = get_logits(model_and_ctx.first.get(), model_and_ctx.second.get(), tokens, false);
    } catch (const std::runtime_error &) {
        fclose(file);
        throw;
    }
    fclose(file);
    return logits;
}

// the 2-D weights of a model file whose names match re, with their shapes, in file order
static std::vector<std::pair<std::string, std::vector<int64_t>>> gguf_weights_matching(const std::string & path, const std::regex & re) {
    gguf_init_params params = { /*no_alloc =*/ true, /*ctx =*/ nullptr };
    gguf_context_ptr g(gguf_init_from_file(path.c_str(), params));
    if (!g) {
        throw std::runtime_error("failed to read " + path);
    }
    std::vector<std::pair<std::string, std::vector<int64_t>>> ret;
    for (int64_t i = 0; i < gguf_get_n_tensors(g.get()); i++) {
        const char * name = gguf_get_tensor_name(g.get(), i);
        if (!std::regex_match(name, re)) {
            continue;
        }
        const int64_t * ne = gguf_get_tensor_ne(g.get(), i);
        std::vector<int64_t> shape = { ne[0], ne[1] };
        if (ne[2] > 1) {
            shape.push_back(ne[2]);
        }
        ret.push_back({ name, shape });
    }
    return ret;
}

// each MoE arch with its expert stacks split into plain and rich stacks: the same weights, so the logits must match the
// unsplit model's (bit for bit on the CPU, where a skipped slot is an exact zero); a map naming the wrong rows must change
// them; every malformed file (tier_fault), the MoE cache and a LoRA delta on a tiered stack must be refused with their
// own message; a skipped draft layer tiered with the shared gate / up maps must load; and a LoRA adapter on another
// weight must give the tiered model the same logits as the unsplit one
static int test_tiers(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity, const char * target_backend) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;
        std::string errors; // the error log since the last clear

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        user_data_t * ud = (user_data_t *) user_data;
        if (level == GGML_LOG_LEVEL_ERROR) {
            ud->errors += text;
        }
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    std::vector<ggml_backend_dev_t> devs;
    if (target_backend != nullptr) {
        devs.push_back(ggml_backend_dev_by_name(target_backend));
    }
    // bit-exact on the CPU; a device may pick other kernels for the smaller stacks
    const double nmse_max = devs.empty() ? 0.0 : 1e-6;
    const std::vector<llama_token> tokens = get_tokens(64, 128, seed);

    // fn must fail and leave `refusal` in the error log; the expected error log is muted
    const auto refused = [&](const std::function<void()> & fn, const char * refusal) {
        ud.verbosity = LOG_LEVEL_OUTPUT;
        ud.errors.clear();
        bool ok = false;
        try {
            fn();
        } catch (const std::runtime_error &) {
            ok = ud.errors.find(refusal) != std::string::npos;
        }
        ud.verbosity = verbosity;
        return ok;
    };

    size_t max_arch_name_length = 0;
    for (const llm_arch & arch : llama_arch_all()) {
        max_arch_name_length = std::max(max_arch_name_length, strlen(llama_arch_name(arch)));
    }
    const std::string template_row = "|%" + std::to_string(max_arch_name_length) + "s|%10s|%10s|%10s|%10s|%10s|%10s|%10s|%10s|%10s|%s\n";

    const tier_fault faults[] = {
        TIER_FAULT_RANGE, TIER_FAULT_BOTH, TIER_FAULT_NEITHER, TIER_FAULT_DUP, TIER_FAULT_MAP_TYPE, TIER_FAULT_MAP_SHAPE,
        TIER_FAULT_HI_ONLY, TIER_FAULT_INPUT_SCALE };

    size_t n_tests  = 0;
    size_t n_failed = 0;
    common_log_flush(common_log_main());
    LOG(template_row.c_str(), "Model arch.", "gu + down", "separate", "down", "mixed", "scaled", "swap", "refused", "draft", "lora", "Status");

    for (const llm_arch & arch : llama_arch_all()) {
        // nemotron_h_moe: MoE in this fixture, though the generic MoE tests leave it out
        const bool moe = moe_implemented(arch) || arch == LLM_ARCH_NEMOTRON_H_MOE;
        if (arch == LLM_ARCH_UNKNOWN || !arch_matches(arch_filter, arch) || !arch_supported(arch) || !moe) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT || !llama_arch_supports_save(arch)) {
            continue;
        }
        const bool encode = arch == LLM_ARCH_T5 || arch == LLM_ARCH_DREAM || arch == LLM_ARCH_LLADA || arch == LLM_ARCH_LLADA_MOE || arch == LLM_ARCH_RND1;
        if (encode) {
            continue;
        }

        const std::string path_plain  = get_tmp_gguf_path();
        const std::string path_tier   = get_tmp_gguf_path();
        const std::string path_scaled = get_tmp_gguf_path();
        const std::string path_draft  = get_tmp_gguf_path();
        const std::string path_lora   = get_tmp_gguf_path();
        // gu + down, separate, down, mixed, scaled, swap, refused, draft, lora
        std::string res[9] = { "-", "-", "-", "-", "-", "-", "-", "-", "-" };
        // the largest difference of a split model that must match: a control must stand well above it
        double d_pass_max = 0.0;
        std::string status = "OK";
        bool ok = true;
        // the archs with tiered releases: the controls must bite, and their stacks must take scales and LoRA adapters
        // on their other weights; glm4moe: the arch the draft-layer check must reach
        const bool must_tier  = arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_DEEPSEEK41;
        const bool must_draft = arch == LLM_ARCH_GLM4_MOE;
        try {
            {
                gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, /*moe =*/ true, 0, /*n_expert =*/ 8);
                llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
                llama_model_save_to_file(model.get(), path_plain.c_str());
            }
            // the reference: the unsplit model, from its file
            const std::vector<float> logits_ref = get_file_logits(path_plain, seed, stdev, devs, tokens);

            const tier_layout layouts[4] = { TIER_LAYOUT_GU_DOWN, TIER_LAYOUT_SEPARATE, TIER_LAYOUT_DOWN, TIER_LAYOUT_MIXED };
            bool any_split = false;
            for (int il = 0; il < 4; il++) {
                if (write_tiered_gguf(path_plain, path_tier, layouts[il], TIER_FAULT_NONE, seed + il) == 0) {
                    continue;
                }
                any_split = true;
                const double d = nmse(logits_ref, get_file_logits(path_tier, seed, stdev, devs, tokens));
                char buf[16];
                snprintf(buf, sizeof(buf), "%.2e", d);
                res[il] = buf;
                d_pass_max = d > d_pass_max || std::isnan(d) ? d : d_pass_max;
                if (!(d <= nmse_max)) {
                    ok = false;
                }
            }
            if (!any_split) {
                status = "no expert stacks";
            } else {
                char buf[32];
                // the swapped maps must change the logits; if they do not, the swap does not reach the logits in this
                // fixture and the matches above prove nothing. The archs with tiered releases must be sensitive to it.
                write_tiered_gguf(path_plain, path_tier, TIER_LAYOUT_SEPARATE, TIER_FAULT_SWAP, seed + 7);
                const double d_swap = nmse(logits_ref, get_file_logits(path_tier, seed, stdev, devs, tokens));
                snprintf(buf, sizeof(buf), "%.2e", d_swap);
                res[5] = buf;
                if (d_swap == 0.0 && !must_tier) {
                    status = "swap has no effect";
                } else if (!(d_swap > std::max(1e3*d_pass_max, 1e-12))) {
                    ok = false;
                }

                // the refusals: each malformed file at load, the MoE cache at context creation, a LoRA delta on either
                // stack of a tiered projection at adapter load
                int n_refusals = 0;
                int n_refused  = 0;
                std::string not_refused;
                const auto count = [&](const bool r, const std::string & what) {
                    n_refusals++;
                    n_refused += r ? 1 : 0;
                    if (!r) {
                        not_refused += " " + what;
                    }
                };
                for (const tier_fault fault : faults) {
                    write_tiered_gguf(path_plain, path_tier, TIER_LAYOUT_SEPARATE, fault, seed + 8 + (int) fault);
                    count(refused([&] { get_file_logits(path_tier, seed, stdev, devs, tokens); }, tier_fault_refusal(fault)),
                        "fault" + std::to_string((int) fault));
                }
                write_tiered_gguf(path_plain, path_tier, TIER_LAYOUT_SEPARATE, TIER_FAULT_NONE, seed + 20);
                count(refused([&] { get_file_logits_with(path_tier, seed, stdev, devs, tokens, "", 2); },
                    "the MoE cache does not support tiered expert stacks"), "moe-cache");
                for (const char * re : { R"(^blk\.\d+\.ffn_(gate|up|down)_exps\.weight$)", R"(^blk\.\d+\.ffn_(gate|up|down)_exps_hi\.weight$)" }) {
                    const auto stacks = gguf_weights_matching(path_tier, std::regex(re));
                    if (stacks.empty()) {
                        continue;
                    }
                    write_lora_gguf(path_lora, arch, { stacks.front() }, seed);
                    count(refused([&] { get_file_logits_with(path_tier, seed, stdev, devs, tokens, path_lora); },
                        "targets a tiered expert stack"), std::string("lora-") + (strstr(re, "_hi") ? "hi" : "lo"));
                }
                snprintf(buf, sizeof(buf), "%d/%d", n_refused, n_refusals);
                res[6] = buf;
                if (n_refused != n_refusals) {
                    ok = false;
                    status = "not refused:" + not_refused;
                }

                // a skipped draft layer tiered with the shared gu maps: the draft-layer file must first load and match
                // unsplit (the arch skips such a layer), then split
                if (write_draft_layer_gguf(path_plain, path_draft, arch)) {
                    double d0 = INFINITY;
                    ud.verbosity = LOG_LEVEL_OUTPUT;
                    try {
                        d0 = nmse(logits_ref, get_file_logits(path_draft, seed, stdev, devs, tokens));
                    } catch (const std::runtime_error &) {
                        // the arch does not load a draft layer this way
                    }
                    ud.verbosity = verbosity;
                    if (d0 <= nmse_max) {
                        write_tiered_gguf(path_draft, path_tier, TIER_LAYOUT_GU_DOWN, TIER_FAULT_NONE, seed + 21);
                        try {
                            const double d = nmse(logits_ref, get_file_logits(path_tier, seed, stdev, devs, tokens));
                            snprintf(buf, sizeof(buf), "%.2e", d);
                            res[7] = buf;
                            d_pass_max = d > d_pass_max || std::isnan(d) ? d : d_pass_max;
                            ok = ok && d <= nmse_max;
                        } catch (const std::runtime_error & err) {
                            res[7] = "LOAD FAIL";
                            status = std::string("draft layer: ") + err.what();
                            ok = false;
                        }
                    }
                }
                if (must_draft && res[7] == "-") {
                    ok = false;
                    status = "the draft-layer check did not run";
                }

                // a LoRA adapter on an attention weight: the tiered model with it must match the unsplit model with
                // it, and it must reach the logits (the first such weight that does, of up to three)
                const auto attn = gguf_weights_matching(path_plain, std::regex(R"(^blk\.\d+\.attn_[a-z0-9_]+\.weight$)"));
                int n_tried = 0;
                for (const auto & w : attn) {
                    if (w.second.size() != 2 || w.first.find("norm") != std::string::npos || n_tried >= 3) {
                        continue;
                    }
                    n_tried++;
                    write_lora_gguf(path_lora, arch, { w }, seed + 22);
                    std::vector<float> logits_lora;
                    ud.verbosity = LOG_LEVEL_OUTPUT;
                    try {
                        logits_lora = get_file_logits_with(path_plain, seed, stdev, devs, tokens, path_lora);
                    } catch (const std::runtime_error &) {
                        // not an adapter target in this arch
                    }
                    ud.verbosity = verbosity;
                    if (logits_lora.empty() || !(nmse(logits_ref, logits_lora) > std::max(1e3*d_pass_max, 1e-12))) {
                        continue;
                    }
                    write_tiered_gguf(path_plain, path_tier, TIER_LAYOUT_GU_DOWN, TIER_FAULT_NONE, seed + 23);
                    double d = INFINITY;
                    try {
                        d = nmse(logits_lora, get_file_logits_with(path_tier, seed, stdev, devs, tokens, path_lora));
                        snprintf(buf, sizeof(buf), "%.2e", d);
                        res[8] = buf;
                    } catch (const std::runtime_error & err) {
                        res[8] = "FAIL";
                        status = std::string("lora: ") + err.what();
                    }
                    ok = ok && d <= nmse_max;
                    break;
                }
                if (must_tier && res[8] == "-") {
                    ok = false;
                    status = "the LoRA check did not run";
                }

                // every stack with a per-channel per-expert weight scale, split with the stack: the scaled unsplit model's
                // logits. The scales must reach the logits, else the comparison proves nothing.
                std::vector<float> logits_scaled;
                bool scaled_ok = false;
                if (write_tiered_gguf(path_plain, path_scaled, TIER_LAYOUT_NONE, TIER_FAULT_NONE, seed, true) > 0) {
                    ud.verbosity = LOG_LEVEL_OUTPUT;
                    try {
                        logits_scaled = get_file_logits(path_scaled, seed, stdev, devs, tokens);
                        scaled_ok = nmse(logits_ref, logits_scaled) > std::max(1e3*d_pass_max, 1e-12);
                    } catch (const std::runtime_error &) {
                        scaled_ok = false;
                    }
                    ud.verbosity = verbosity;
                }
                if (!scaled_ok) {
                    // the arch takes no scales on its expert stacks, split or not
                    res[4] = "n/a";
                    if (must_tier) {
                        ok = false;
                    }
                } else {
                    double d_max = 0.0;
                    for (const tier_layout layout : { TIER_LAYOUT_GU_DOWN, TIER_LAYOUT_SEPARATE, TIER_LAYOUT_MIXED }) {
                        write_tiered_gguf(path_plain, path_tier, layout, TIER_FAULT_NONE, seed + 11 + (int) layout, true);
                        const double d = nmse(logits_scaled, get_file_logits(path_tier, seed, stdev, devs, tokens));
                        d_max = d > d_max || std::isnan(d) ? d : d_max;
                    }
                    snprintf(buf, sizeof(buf), "%.2e", d_max);
                    res[4] = buf;
                    if (!(d_max <= nmse_max)) {
                        ok = false;
                    }
                }
            }
        } catch (const std::runtime_error & err) {
            ud.verbosity = verbosity;
            ok = false;
            status = std::string("error: ") + err.what();
        }
        for (const std::string * p : { &path_plain, &path_tier, &path_scaled, &path_draft, &path_lora }) {
            std::filesystem::remove(*p);
        }

        if (status == "no expert stacks" || (ok && status == "swap has no effect")) {
            LOG(template_row.c_str(), llama_arch_name(arch), res[0].c_str(), res[1].c_str(), res[2].c_str(), res[3].c_str(), res[4].c_str(),
                res[5].c_str(), res[6].c_str(), res[7].c_str(), res[8].c_str(), status.c_str());
            continue;
        }
        n_tests++;
        if (!ok) {
            n_failed++;
            if (status == "OK") {
                status = "FAIL";
            }
        }
        LOG(template_row.c_str(), llama_arch_name(arch), res[0].c_str(), res[1].c_str(), res[2].c_str(), res[3].c_str(), res[4].c_str(),
            res[5].c_str(), res[6].c_str(), res[7].c_str(), res[8].c_str(), ok ? "\033[1;32mOK\033[0m" : ("\033[1;31m" + status + "\033[0m").c_str());
    }

    if (n_tests == 0) {
        LOG("Summary: no tests executed\n");
    } else if (n_failed == 0) {
        LOG("Summary: all %zu test(s) passed\n", n_tests);
    } else {
        LOG("Summary: %zu test(s) executed, %zu failed\n", n_tests, n_failed);
    }

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return n_failed == 0 ? 0 : 1;
}

// multiplies every F32 tensor of the file whose name matches `pattern` by `factor`, in place; returns how many
static int scale_gguf_f32(const std::string & path, const std::regex & pattern, const float factor) {
    ggml_context * ctx_raw = nullptr;
    gguf_context_ptr g(gguf_init_from_file(path.c_str(), { /*no_alloc =*/ false, /*ctx =*/ &ctx_raw }));
    if (!g) {
        throw std::runtime_error("failed to read " + path);
    }
    ggml_context_ptr ctx(ctx_raw);
    FILE * f = fopen(path.c_str(), "r+b");
    if (f == nullptr) {
        throw std::runtime_error("failed to open " + path);
    }
    int n = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(g.get()); i++) {
        const char * name = gguf_get_tensor_name(g.get(), i);
        if (!std::regex_match(name, pattern)) {
            continue;
        }
        const ggml_tensor * t = ggml_get_tensor(ctx.get(), name);
        if (t->type != GGML_TYPE_F32) {
            fclose(f);
            throw std::runtime_error(std::string(name) + " is not F32");
        }
        std::vector<float> v(ggml_nelements(t));
        memcpy(v.data(), t->data, v.size()*sizeof(float));
        for (float & x : v) {
            x *= factor;
        }
        const size_t at = gguf_get_data_offset(g.get()) + gguf_get_tensor_offset(g.get(), i);
        if (fseek(f, (long) at, SEEK_SET) != 0 || fwrite(v.data(), sizeof(float), v.size(), f) != v.size()) {
            fclose(f);
            throw std::runtime_error("failed to write " + std::string(name) + " in " + path);
        }
        n++;
    }
    fclose(f);
    return n;
}

// prism.hadamard: a folded weight W_f = W D H (D the +1/-1 signs of its input width, H the normalized Sylvester-Walsh
// Hadamard of its block, in blocks along the input) reads the input H (D x), which the graph computes, so the model's
// logits do not change. Rewrites the file src with the weights of the given kinds (blk.N.<kind>.weight) stored as F32,
// folded when rotate is set; the kind `unlisted` is folded but left out of prism.hadamard.weight_names (a control: the
// logits must change). Returns the number of weights rewritten. Two kinds name a tensor outside the blocks: `output`
// the head (output.weight, folded as the others), and `token_embd` the token table, whose rows are stored rotated
// (z = H (D e), the same transform of each row) and listed in prism.hadamard.inverse_weight_names: the graph restores
// D (H z) = e after the lookup.
static int write_rotated_gguf(const std::string & src, const std::string & dst, const std::vector<std::string> & kinds,
        const bool rotate, const std::string & unlisted, const size_t seed, int * n_unlisted = nullptr) {
    ggml_context * ctx_src_raw = nullptr;
    gguf_context_ptr gguf_src(gguf_init_from_file(src.c_str(), { /*no_alloc =*/ false, /*ctx =*/ &ctx_src_raw }));
    if (!gguf_src) {
        throw std::runtime_error("failed to read " + src);
    }
    ggml_context_ptr ctx_src(ctx_src_raw);
    const int64_t n_tensors = gguf_get_n_tensors(gguf_src.get());

    size_t mem = 0;
    for (int64_t i = 0; i < n_tensors; i++) {
        const ggml_tensor * t = ggml_get_tensor(ctx_src.get(), gguf_get_tensor_name(gguf_src.get(), i));
        mem += ggml_nelements(t)*sizeof(float) + ggml_tensor_overhead() + GGML_MEM_ALIGN;
    }
    ggml_context_ptr ctx_dst(ggml_init({ mem, nullptr, /*no_alloc =*/ false }));
    gguf_context_ptr gguf_dst(gguf_init_empty());
    gguf_set_kv(gguf_dst.get(), gguf_src.get());

    // one sign vector per input width, as the format has it
    std::map<int64_t, std::vector<int32_t>> signs;
    std::vector<std::string> names;
    std::vector<uint32_t>    blocks;
    // the token table: latent rows, undone after the lookup
    std::vector<std::string> inv_names;
    std::vector<uint32_t>    inv_blocks;
    int n_done = 0;
    for (int64_t i = 0; i < n_tensors; i++) {
        const char * name = gguf_get_tensor_name(gguf_src.get(), i);
        ggml_tensor * t = ggml_get_tensor(ctx_src.get(), name);
        int kind = -1;
        for (size_t k = 0; k < kinds.size(); k++) {
            const bool top = kinds[k] == "output" || kinds[k] == "token_embd";
            if (top ? kinds[k] + ".weight" == name :
                    std::regex_match(name, std::regex("^blk\\.\\d+\\." + kinds[k] + "\\.weight$"))) {
                kind = (int) k;
            }
        }
        if (kind < 0 || (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16)) {
            gguf_add_tensor(gguf_dst.get(), t);
            continue;
        }
        // a block below the width (several blocks a row): the largest power of two dividing it, at most half of it,
        // and two sizes in turn over the kinds
        const int64_t n = t->ne[0];
        int64_t b = n & -n;
        b = std::min<int64_t>({ b, n/2, kind % 2 == 0 ? 128 : 32 });
        if (b < 2) {
            throw std::runtime_error(std::string("no Hadamard block below the input width of ") + name);
        }
        auto it = signs.find(n);
        if (it == signs.end()) {
            std::mt19937 gen(seed + (size_t) n);
            std::vector<int32_t> d(n);
            for (int32_t & v : d) {
                v = gen() & 1 ? 1 : -1;
            }
            it = signs.emplace(n, d).first;
        }
        const std::vector<int32_t> & d = it->second;

        ggml_tensor * w = ggml_new_tensor(ctx_dst.get(), GGML_TYPE_F32, GGML_MAX_DIMS, t->ne);
        ggml_set_name(w, name);
        float * wd = (float *) w->data;
        const int64_t n_rows = ggml_nelements(t)/n;
        for (int64_t r = 0; r < n_rows; r++) {
            float * row = wd + r*n;
            for (int64_t j = 0; j < n; j++) {
                row[j] = t->type == GGML_TYPE_F32 ? ((const float *) t->data)[r*n + j] :
                    ggml_fp16_to_fp32(((const ggml_fp16_t *) t->data)[r*n + j]);
            }
            if (!rotate) {
                continue;
            }
            // row (D H): the signs, then the transform of each block (H is symmetric)
            for (int64_t j = 0; j < n; j++) {
                row[j] *= (float) d[j];
            }
            for (int64_t j0 = 0; j0 < n; j0 += b) {
                for (int64_t h = 1; h < b; h *= 2) {
                    for (int64_t j = j0; j < j0 + b; j += 2*h) {
                        for (int64_t k = j; k < j + h; k++) {
                            const float x = row[k];
                            const float y = row[k + h];
                            row[k]     = x + y;
                            row[k + h] = x - y;
                        }
                    }
                }
                const float norm = 1.0f/sqrtf((float) b);
                for (int64_t j = j0; j < j0 + b; j++) {
                    row[j] *= norm;
                }
            }
        }
        gguf_add_tensor(gguf_dst.get(), w);
        if (kinds[kind] != unlisted) {
            (kinds[kind] == "token_embd" ? inv_names : names).push_back(name);
            (kinds[kind] == "token_embd" ? inv_blocks : blocks).push_back((uint32_t) b);
        } else if (n_unlisted != nullptr) {
            (*n_unlisted)++;
        }
        n_done++;
    }
    if (n_done == 0) {
        return 0;
    }
    if (rotate) {
        std::vector<int32_t> widths;
        std::vector<int32_t> values;
        for (const auto & [n, d] : signs) {
            widths.push_back((int32_t) n);
            values.insert(values.end(), d.begin(), d.end());
        }
        std::vector<const char *> cnames;
        for (const std::string & s : names) {
            cnames.push_back(s.c_str());
        }
        gguf_context * g = gguf_dst.get();
        gguf_set_val_u32(g, "prism.hadamard.version", 3);
        gguf_set_val_str(g, "prism.hadamard.transform", "normalized-sylvester-walsh-hadamard");
        gguf_set_val_str(g, "prism.hadamard.axis", "input-last-dimension");
        gguf_set_val_u32(g, "prism.hadamard.block_size", 32);
        gguf_set_val_str(g, "prism.hadamard.sign_mode", "explicit");
        gguf_set_arr_str(g, "prism.hadamard.weight_names", cnames.data(), cnames.size());
        gguf_set_arr_data(g, "prism.hadamard.block_sizes", GGUF_TYPE_UINT32, blocks.data(), blocks.size());
        gguf_set_arr_data(g, "prism.hadamard.sign_widths", GGUF_TYPE_INT32, widths.data(), widths.size());
        gguf_set_arr_data(g, "prism.hadamard.sign_values", GGUF_TYPE_INT32, values.data(), values.size());
        if (!inv_names.empty()) {
            std::vector<const char *> cinv;
            for (const std::string & s : inv_names) {
                cinv.push_back(s.c_str());
            }
            gguf_set_arr_str(g, "prism.hadamard.inverse_weight_names", cinv.data(), cinv.size());
            gguf_set_arr_data(g, "prism.hadamard.inverse_block_sizes", GGUF_TYPE_UINT32, inv_blocks.data(), inv_blocks.size());
        }
    }
    if (!gguf_write_to_file(gguf_dst.get(), dst.c_str(), /*only_meta =*/ false)) {
        throw std::runtime_error("failed to write " + dst);
    }
    return n_done;
}

// a model file of a fixture whose architecture llama_model_save_to_file does not support (glm-loop): the fixture's own
// keys and the tensors that the model creates from them, as a converter would write them
static void write_fixture_gguf(gguf_context * keys, const std::string & path, const size_t seed, const float stdev) {
    std::vector<ggml_tensor *> tensors;
    tensor_data_params tensor_params = { seed, stdev, /*pos_invariant =*/ false, &tensors };
    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    model_params.n_gpu_layers = 0;
    llama_model_ptr model(llama_model_init_from_user(keys, set_tensor_data, &tensor_params, model_params));
    if (!model) {
        throw std::runtime_error("failed to create llama model");
    }
    gguf_context_ptr out(gguf_init_empty());
    gguf_set_kv(out.get(), keys);
    for (const ggml_tensor * t : tensors) {
        gguf_add_tensor(out.get(), t);
    }
    if (!gguf_write_to_file(out.get(), path.c_str(), /*only_meta =*/ false)) {
        throw std::runtime_error("failed to write " + path);
    }
}

static void write_plain_gguf(const llm_arch arch, const bool moe, const std::string & path, const size_t seed, const float stdev) {
    gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe, 0, moe ? 8 : 0);
    if (llama_arch_supports_save(arch)) {
        llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
        llama_model_save_to_file(model.get(), path.c_str());
    } else {
        write_fixture_gguf(gguf_ctx.get(), path, seed, stdev);
    }
}

// the logits of a model file's draft layer on the CPU or on devs: a draft context reads the tokens and a random hidden state each
static std::vector<float> get_draft_layer_logits(const std::string & path, const std::vector<llama_token> & tokens, const size_t seed, std::vector<ggml_backend_dev_t> devs = {}) {
    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    // on the CPU no device at all: with one in the list some products would run there, whose rounding is far above the CPU's limits
    model_params.n_gpu_layers = devs.empty() ? 0 : 999;
    devs.push_back(nullptr);
    model_params.devices = devs.data();
    model_params.load_mtp = true;
    llama_model_ptr model(llama_model_load_from_file(path.c_str(), model_params));
    if (!model) {
        throw std::runtime_error("failed to load llama model");
    }
    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 128;
    ctx_params.n_ubatch = 64;
    ctx_params.n_threads = 4;
    ctx_params.n_threads_batch = 4;
    ctx_params.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create the draft context");
    }

    const int32_t n_tokens = std::min<int32_t>(tokens.size(), 16);
    const size_t  n_embd   = llama_model_n_embd_nextn(model.get());
    std::vector<float> state(n_tokens*n_embd);
    std::mt19937 gen(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (float & x : state) {
        x = dist(gen);
    }
    common_batch batch(lctx.get());
    for (int32_t i = 0; i < n_tokens; i++) {
        batch.add(tokens[i], i, 0, true);
        batch.set_embd_state(i, { state.data() + i*n_embd, 1, n_embd });
    }
    if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode with the draft context");
    }
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    std::vector<float> logits;
    for (int32_t i = 0; i < n_tokens; i++) {
        const float * l = llama_get_logits_ith(lctx.get(), i);
        logits.insert(logits.end(), l, l + n_vocab);
    }
    return logits;
}

// rewrites the F32 model file src with its matrices, token table and head in the coded types in turn (those whose blocks divide the
// row length): random blocks, and a factor for each row that gives it the size it had. twin gets the same values as F32. fault: 1 the
// factors of the table are left out, 2 that of row fault_row of fault_name is doubled, 3 the first norm, which can have no factors, is
// in a coded type. Returns the number of matrices, and adds the types used to types
static int write_coded_gguf(const std::string & src, const std::string & dst, const std::string & twin, const int fault, const std::string & fault_name,
        const int64_t fault_row, std::set<ggml_type> & types) {
    ggml_context * ctx_src_raw = nullptr;
    gguf_context_ptr gguf_src(gguf_init_from_file(src.c_str(), { /*no_alloc =*/ false, /*ctx =*/ &ctx_src_raw }));
    if (!gguf_src) {
        throw std::runtime_error("failed to read " + src);
    }
    ggml_context_ptr ctx_src(ctx_src_raw);
    const int64_t n_tensors = gguf_get_n_tensors(gguf_src.get());
    size_t mem = 0;
    for (int64_t i = 0; i < n_tensors; i++) {
        mem += 3*(ggml_nbytes(ggml_get_tensor(ctx_src.get(), gguf_get_tensor_name(gguf_src.get(), i))) + ggml_tensor_overhead() + GGML_MEM_ALIGN);
    }
    ggml_context_ptr ctx_dst(ggml_init({ mem, nullptr, /*no_alloc =*/ false }));
    gguf_context_ptr gguf_dst(gguf_init_empty()), gguf_twin(gguf_init_empty());
    gguf_set_kv(gguf_dst.get(),  gguf_src.get());
    gguf_set_kv(gguf_twin.get(), gguf_src.get());
    const ggml_type coded[] = { GGML_TYPE_C3_1, GGML_TYPE_C5_1, GGML_TYPE_C9_1, GGML_TYPE_C27_1 };
    std::mt19937 rng(1);
    const std::regex re(R"(^(token_embd|output|blk\.\d+\.(attn_(q|k|v|output|gate|kv|q_a|qkv)|ffn_(gate|up|down|gate_up)(_exps|_shexp)?))\.weight$)");
    int n = 0, at = 0;
    bool norm_done = false;
    for (int64_t i = 0; i < n_tensors; i++) {
        const std::string name = gguf_get_tensor_name(gguf_src.get(), i);
        ggml_tensor * t = ggml_get_tensor(ctx_src.get(), name.c_str());
        const int64_t K = t->ne[0], R = ggml_nrows(t);
        int c = 0;
        if (fault == 3 && !norm_done && name.find("norm.weight") != std::string::npos && K % ggml_blck_size(GGML_TYPE_C3_1) == 0) {
            norm_done = true;
            ggml_tensor * q = ggml_new_tensor(ctx_dst.get(), GGML_TYPE_C3_1, ggml_n_dims(t), t->ne);
            ggml_set_name(q, name.c_str());
            coded_random_blocks(q->type, q->data, K*R, rng);
            gguf_add_tensor(gguf_dst.get(),  q);
            gguf_add_tensor(gguf_twin.get(), t);
            continue;
        }
        if (t->type == GGML_TYPE_F32 && ggml_n_dims(t) > 1 && std::regex_match(name, re)) {
            for (c = 1; c <= 4 && K % ggml_blck_size(coded[(at + c - 1) % 4]) != 0; c++) {}
            c = c > 4 ? 0 : c;
        }
        if (c == 0) {
            gguf_add_tensor(gguf_dst.get(),  t);
            gguf_add_tensor(gguf_twin.get(), t);
            continue;
        }
        const ggml_type ct = coded[(at + c - 1) % 4];
        at += c;
        types.insert(ct);
        ggml_tensor * q = ggml_new_tensor_3d(ctx_dst.get(), ct, K, t->ne[1], t->ne[2]);
        ggml_tensor * f = ggml_new_tensor_2d(ctx_dst.get(), GGML_TYPE_F32, t->ne[1], t->ne[2]);
        ggml_tensor * y = ggml_new_tensor_3d(ctx_dst.get(), GGML_TYPE_F32, K, t->ne[1], t->ne[2]);
        ggml_set_name(q, name.c_str());
        ggml_set_name(y, name.c_str());
        ggml_set_name(f, (name.substr(0, name.size() - strlen("weight")) + "scale").c_str());
        std::vector<float> row(K);
        for (int64_t r = 0; r < R; r++) {
            const float * x = (const float *) t->data + r*K;
            coded_random_blocks(ct, (char *) q->data + r*q->nb[1], K, rng);
            ggml_get_type_traits(ct)->to_float((char *) q->data + r*q->nb[1], row.data(), K);
            double size = 0, size_coded = 0;
            for (int64_t k = 0; k < K; k++) {
                size       += (double) x[k]*x[k];
                size_coded += (double) row[k]*row[k];
            }
            const float s = (float) std::sqrt(size/size_coded);
            for (int64_t k = 0; k < K; k++) {
                ((float *) y->data)[r*K + k] = row[k]*s;
            }
            ((float *) f->data)[r] = s;
        }
        if (fault == 2 && name == fault_name) {
            ((float *) f->data)[fault_row] *= 2;
        }
        gguf_add_tensor(gguf_dst.get(), q);
        if (fault != 1 || name != "token_embd.weight") {
            gguf_add_tensor(gguf_dst.get(), f);
        }
        gguf_add_tensor(gguf_twin.get(), y);
        n++;
    }
    if (!gguf_write_to_file(gguf_dst.get(), dst.c_str(), /*only_meta =*/ false) || !gguf_write_to_file(gguf_twin.get(), twin.c_str(), /*only_meta =*/ false)) {
        throw std::runtime_error("failed to write " + dst);
    }
    return n;
}

// models whose matrices, token table and head are in the coded types (C3_1, C5_1, C9_1, C27_1) against the same values in F32: only the
// activations' rounding to 8 bits may differ. Controls: a doubled factor of a token's row in the table must show
// (of its output in Muse Glimmer, which normalizes the rows it has read), missing factors must be refused
static int test_coded(const std::string & arch_filter, const size_t seed, const float stdev, const char * target_backend) {
    std::vector<ggml_backend_dev_t> devs;
    if (target_backend != nullptr) {
        devs.push_back(ggml_backend_dev_by_name(target_backend));
    }
    const std::vector<llama_token> tokens = get_tokens(64, 128, seed);
    const double nmse_max = 2e-3;
    std::set<ggml_type> types;
    int n_tests = 0, n_failed = 0;
    // rotated: a file whose weights of these names are Hadamard-folded; `token_embd` is a table whose rows are stored rotated, so its
    // factors stand between the lookup and the transform back
    const struct { llm_arch arch; std::vector<std::string> rotated; } cases[] = {
        { LLM_ARCH_MUSE_GLIMMER,   {} },
        { LLM_ARCH_MUSE_GLIMMER,   { "attn_q", "attn_k", "attn_v", "attn_gate", "attn_output", "ffn_gate", "ffn_up", "ffn_down", "output", "token_embd" } },
        { LLM_ARCH_QWEN3MOE,       {} },
        { LLM_ARCH_QWEN3MOE,       { "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" } },
        { LLM_ARCH_MISTRAL_LARGE5, {} },
        { LLM_ARCH_DEEPSEEK41,     {} },
        { LLM_ARCH_QWEN4EXP,       {} },
    };
    for (const auto & [arch, rotated] : cases) {
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        const std::string path = get_tmp_gguf_path(), path_plain = get_tmp_gguf_path(), path_coded = get_tmp_gguf_path(), path_twin = get_tmp_gguf_path();
        std::string status = "OK";
        int    n = 0;
        double d = NAN, d_fault = NAN;
        try {
            {
                gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe_mandatory(arch) || arch == LLM_ARCH_QWEN3MOE);
                llama_model_ptr  model    = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
                llama_model_save_to_file(model.get(), rotated.empty() ? path.c_str() : path_plain.c_str());
            }
            if (!rotated.empty() && write_rotated_gguf(path_plain, path, rotated, true, "", seed) == 0) {
                throw std::runtime_error("nothing to rotate");
            }
            n = write_coded_gguf(path, path_coded, path_twin, 0, "", 0, types);
            const std::vector<float> ref = get_file_logits(path_twin, seed, stdev, devs, tokens);
            d = nmse(ref, get_file_logits(path_coded, seed, stdev, devs, tokens));
            write_coded_gguf(path, path_coded, path_twin, 2, arch == LLM_ARCH_MUSE_GLIMMER ? "output.weight" : "token_embd.weight", tokens[tokens.size()/2], types);
            d_fault = nmse(ref, get_file_logits(path_coded, seed, stdev, devs, tokens));
            if (n == 0 || !(d <= nmse_max)) {
                status = "FAIL (differs)";
            } else if (!(d_fault > 5*d)) {
                status = "FAIL (a doubled factor does not show)";
            }
            for (const int fault : { 1, 3 }) {
                write_coded_gguf(path, path_coded, path_twin, fault, "", 0, types);
                try {
                    get_file_logits(path_coded, seed, stdev, devs, tokens);
                    status = fault == 1 ? "FAIL (a token table without its factors is taken)" : "FAIL (a norm in a coded type is taken)";
                } catch (const std::runtime_error &) {
                }
            }
        } catch (const std::exception & e) {
            status = std::string("FAIL: ") + e.what();
        }
        for (const std::string & f : { path, path_plain, path_coded, path_twin }) {
            std::remove(f.c_str());
        }
        n_tests++;
        n_failed += status != "OK";
        LOG("%-16s %-8s %3d matrices, nmse %.2e, with a doubled factor %.2e: %s\n", llama_arch_name(arch), rotated.empty() ? "" : "rotated", n, d, d_fault, status.c_str());
    }
    if (arch_filter.empty() && types.size() != 4) {
        LOG("not every coded type was used\n");
        n_failed++;
    }
    LOG("Summary: %d of %d test(s) passed\n", n_tests - n_failed, n_tests);
    return n_failed == 0 ? 0 : 1;
}

// the archs whose graph is verified to put every folded weight through build_lora_mm / build_lora_mm_id, with the kinds
// this check folds (all on one file: experts split into tiers with per-stack scales where the arch has expert stacks);
// then the draft layer of glm-dsa, which has a graph of its own, and files the loader must refuse (an arch off its list, a
// kind outside the foldable kinds)
static int test_hadamard(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity, const char * target_backend) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;
        std::string errors; // the error log since the last clear

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        user_data_t * ud = (user_data_t *) user_data;
        if (level == GGML_LOG_LEVEL_ERROR) {
            ud->errors += text;
        }
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    std::vector<ggml_backend_dev_t> devs;
    if (target_backend != nullptr) {
        devs.push_back(ggml_backend_dev_by_name(target_backend));
    }
    // F32 weights: the folded model is the unfolded one up to rounding. On the CPU that is ~1e-11, so the bound is tight
    // (the fixture's attention is nearly uniform: a q / k projection that missed its transform moves the logits by only
    // ~1e-5) and every unlisted kind must stand 1000x above the folded run. A device's own floor is far higher (CUDA's
    // F32 products: ~3e-7 to 3e-6 against the CPU), so there the folded run is measured against the unfolded model's
    // device-vs-CPU difference and the unlisted kinds are only reported; the CPU run is what proves each kind reaches
    // the logits.
    const double nmse_max = devs.empty() ? 1e-8 : 1e-6;
    const std::vector<llama_token> tokens = get_tokens(64, 128, seed);

    const std::vector<std::string> kinds_dense = { "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down" };
    // every listed kind must name a weight of the fixture, and each is a control in turn
    const std::vector<std::string> kinds_exps  = {
        "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_exps_hi", "ffn_up_exps_hi", "ffn_down_exps_hi" };
    const std::vector<std::string> kinds_shexp = { "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp" };
    struct arch_case {
        llm_arch                 arch;
        bool                     moe;
        std::vector<std::string> kinds;
        // how the expert stacks are written: split into tiers, or whole (both with a weight scale on every stack)
        tier_layout              layout = TIER_LAYOUT_SEPARATE;
    };
    // qwen3moe has no shared expert
    std::vector<std::string> kinds_qwen3moe = { "attn_q", "attn_k", "attn_v", "attn_output" };
    kinds_qwen3moe.insert(kinds_qwen3moe.end(), kinds_exps.begin(), kinds_exps.end());
    std::vector<std::string> kinds_deepseek41 = { "attn_q_a", "attn_q_b", "attn_kv", "attn_output_a", "attn_output_b" };
    kinds_deepseek41.insert(kinds_deepseek41.end(), kinds_exps.begin(), kinds_exps.end());
    kinds_deepseek41.insert(kinds_deepseek41.end(), kinds_shexp.begin(), kinds_shexp.end());
    // mistral-large5: the gated DeltaProduct's projections (q, k, v, the output gate, decay and beta, o), the sparse
    // MQA's q, k, v and o, the dense FFN, the latent MoE (the projections into and out of the latent, the routed experts
    // in two tiers, the shared expert); the fixture has every kind of block (M-, *E, ME, *-)
    const std::vector<std::string> kinds_mistral_large5 = {
        "attn_q", "attn_k", "attn_v", "attn_gate", "attn_output", "ssm_alpha", "ssm_beta", "ffn_up", "ffn_down",
        "ffn_routed_down", "ffn_routed_up", "ffn_up_exps", "ffn_down_exps", "ffn_up_exps_hi", "ffn_down_exps_hi",
        "ffn_up_shexp", "ffn_down_shexp" };
    // muse-glimmer: every matrix of the text model, the attention's output gate, the head and the token table (stored
    // rotated) included; the fixture has a global and a windowed layer, and the tokens run past the window
    const std::vector<std::string> kinds_muse_glimmer = {
        "attn_q", "attn_k", "attn_v", "attn_gate", "attn_output", "ffn_gate", "ffn_up", "ffn_down", "output", "token_embd" };
    // glm-dsa and glm-loop (one graph; a looped layer reads its weights on two visits): the low-rank attention
    // projections and the output, the dense lead layer's FFN, the shared expert and the routed stacks, kept whole: the
    // fixture's router bias (a ramp) sends every token to the same two experts, so a split would leave stacks that no
    // token reads, whose controls cannot bite (a tiered product is the same build_lora_mm_id, checked on qwen3moe and
    // deepseek41), the head and the token table (stored rotated)
    std::vector<std::string> kinds_glm = { "attn_q_a", "attn_q_b", "attn_kv_a_mqa", "attn_output", "ffn_gate", "ffn_up", "ffn_down",
        "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" };
    kinds_glm.insert(kinds_glm.end(), kinds_shexp.begin(), kinds_shexp.end());
    kinds_glm.insert(kinds_glm.end(), { "output", "token_embd" });
    const std::vector<arch_case> cases = {
        { LLM_ARCH_LLAMA,          false, kinds_dense          },
        { LLM_ARCH_QWEN3MOE,       true,  kinds_qwen3moe       },
        { LLM_ARCH_DEEPSEEK41,     true,  kinds_deepseek41     },
        { LLM_ARCH_MISTRAL_LARGE5, true,  kinds_mistral_large5 },
        { LLM_ARCH_MUSE_GLIMMER,   false, kinds_muse_glimmer   },
        { LLM_ARCH_GLM_DSA,        true,  kinds_glm,            TIER_LAYOUT_NONE },
        { LLM_ARCH_GLM_LOOP,       true,  kinds_glm,            TIER_LAYOUT_NONE },
    };

    size_t n_tests  = 0;
    size_t n_failed = 0;
    common_log_flush(common_log_main());
    for (const arch_case & c : cases) {
        if (!arch_matches(arch_filter, c.arch)) {
            continue;
        }
        const std::string path_plain = get_tmp_gguf_path();
        const std::string path_base  = get_tmp_gguf_path();
        const std::string path_ref   = get_tmp_gguf_path();
        const std::string path_rot   = get_tmp_gguf_path();
        bool ok = true;
        std::string line;
        try {
            write_plain_gguf(c.arch, c.moe, path_plain, seed, stdev);
            // mistral-large5: the fixture keeps the delta rule's decay near 1 at every step (its A is -|N(0, stdev)|,
            // fill_ssm_a) and its decay and beta projections small, so that those two kinds, read without their
            // transform, move the logits by only about 1000x the folded run's rounding, which another CPU's F32 products
            // raise twenty to sixty times (the CI's x64 and Windows jobs). Ten times A, thirty times the decay
            // projection and ten times beta give each kind of this check a reach of 1e-5 or more
            if (c.arch == LLM_ARCH_MISTRAL_LARGE5) {
                const std::pair<const char *, float> scales[] = {
                    { "^blk\\.\\d+\\.ssm_a$",            10.0f },
                    { "^blk\\.\\d+\\.ssm_alpha\\.weight$", 30.0f },
                    { "^blk\\.\\d+\\.ssm_beta\\.weight$",  10.0f },
                };
                for (const auto & [pattern, factor] : scales) {
                    if (scale_gguf_f32(path_plain, std::regex(pattern), factor) == 0) {
                        throw std::runtime_error(std::string("no tensor matches ") + pattern);
                    }
                }
            }
            // the experts split into tiers with separate maps (or kept whole), every stack with its scale
            const std::string * base = &path_plain;
            // a router with a bias (mistral-large5) selects by the fixture's ramp of a bias (fill_exp_probs_b): the last
            // two experts for every token. A stack that holds neither is never read, and its control cannot move the
            // logits; there the odd experts are the rich stack, so each stack holds one of the two
            const bool by_parity = c.arch == LLM_ARCH_MISTRAL_LARGE5;
            if (c.moe && write_tiered_gguf(path_plain, path_base, c.layout, TIER_FAULT_NONE, seed, true, by_parity) > 0) {
                base = &path_base;
            }
            if (write_rotated_gguf(*base, path_ref, c.kinds, false, "", seed) == 0) {
                throw std::runtime_error("no weights of the listed kinds");
            }
            const std::vector<float> logits_ref = get_file_logits(path_ref, seed, stdev, devs, tokens);
            // the device's floor: the unfolded model on the device against the same model on the CPU
            const double floor_dev = devs.empty() ? 0.0 : nmse(get_file_logits(path_ref, seed, stdev, {}, tokens), logits_ref);
            const double pass_max  = std::max(nmse_max, 4.0*floor_dev);

            const int n_rot = write_rotated_gguf(*base, path_rot, c.kinds, true, "", seed);
            const double d = nmse(logits_ref, get_file_logits(path_rot, seed, stdev, devs, tokens));
            char buf[256];
            snprintf(buf, sizeof(buf), "%d weights folded: nmse %.2e", n_rot, d);
            line = buf;
            if (!devs.empty()) {
                snprintf(buf, sizeof(buf), " (device floor %.2e)", floor_dev);
                line += buf;
            }
            ok = d <= pass_max;

            // each kind folded but not listed: the logits must change, else the kind does not reach them
            int    n_controls  = 0;
            double d_ctrl_min  = INFINITY;
            for (const std::string & kind : c.kinds) {
                int n_unlisted = 0;
                write_rotated_gguf(*base, path_rot, c.kinds, true, kind, seed, &n_unlisted);
                if (n_unlisted == 0) {
                    // a listed kind the fixture does not have would check nothing
                    ok = false;
                    snprintf(buf, sizeof(buf), "; %s names no weight", kind.c_str());
                    line += buf;
                    continue;
                }
                const double dk = nmse(logits_ref, get_file_logits(path_rot, seed, stdev, devs, tokens));
                n_controls++;
                d_ctrl_min = std::min(d_ctrl_min, dk);
                // gating on the CPU only: there the controls stand 1e5x above the folded run; on a device they are
                // reported (a device's floor leaves a margin of a few times, too little to gate on)
                const double ctrl_min = devs.empty() ? std::max(1e3*d, 1e-12) : 4.0*std::max(d, floor_dev);
                if (!(dk > ctrl_min)) {
                    ok = ok && !devs.empty();
                    snprintf(buf, sizeof(buf), "; %s unlisted: nmse %.2e", kind.c_str(), dk);
                    line += buf;
                }
            }
            snprintf(buf, sizeof(buf), "; %d of %zu kinds unlisted in turn: nmse >= %.2e", n_controls, c.kinds.size(), d_ctrl_min);
            line += buf;
            if (n_controls != (int) c.kinds.size()) {
                ok = false;
            }
        } catch (const std::runtime_error & err) {
            ok = false;
            line += std::string(" error: ") + err.what();
        }
        for (const std::string * p : { &path_plain, &path_base, &path_ref, &path_rot }) {
            std::filesystem::remove(*p);
        }
        n_tests++;
        n_failed += ok ? 0 : 1;
        LOG("%-12s %s %s\n", llama_arch_name(c.arch), ok ? "\033[1;32mOK\033[0m" : "\033[1;31mFAIL\033[0m", line.c_str());
    }

    // draft layers (a copy of the last layer, with a head): these graphs read the model's token table and head themselves. On a
    // device its own limit holds and the unlisted kinds are only reported, as above
    struct draft_case {
        llm_arch                 arch;
        std::vector<std::string> kinds;
    };
    const std::vector<draft_case> drafts = {
        // the layer is an expert layer: it has no dense FFN
        { LLM_ARCH_GLM_DSA,   { "attn_q_a", "attn_q_b", "attn_kv_a_mqa", "attn_output", "ffn_gate_exps", "ffn_up_exps",
            "ffn_down_exps", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", "output", "token_embd" } },
        { LLM_ARCH_QWEN35MOE, { "attn_output", "ffn_down_exps", "output", "token_embd" } },
        { LLM_ARCH_QWEN3NEXT, { "attn_output", "ffn_down_exps", "output", "token_embd" } },
        { LLM_ARCH_QWEN4EXP,  { "ffn_down_exps", "output", "token_embd" } },
    };
    for (const draft_case & c : drafts) {
        if (!arch_matches(arch_filter, c.arch)) {
            continue;
        }
        const std::string path_plain = get_tmp_gguf_path();
        const std::string path_draft = get_tmp_gguf_path();
        const std::string path_rot   = get_tmp_gguf_path();
        const std::vector<std::string> & kinds = c.kinds;
        bool ok = false;
        std::string line = "draft layer: ";
        try {
            write_plain_gguf(c.arch, true, path_plain, seed, stdev);
            if (!write_draft_layer_gguf(path_plain, path_draft, c.arch, /*with_head =*/ true, seed)) {
                throw std::runtime_error("the fixture has a draft layer already");
            }
            const std::vector<float> logits_ref = get_draft_layer_logits(path_draft, tokens, seed, devs);
            write_rotated_gguf(path_draft, path_rot, kinds, true, "", seed);
            const double d = nmse(logits_ref, get_draft_layer_logits(path_rot, tokens, seed, devs));
            ok = d <= nmse_max;
            double d_ctrl_min = INFINITY;
            for (const std::string & kind : kinds) {
                write_rotated_gguf(path_draft, path_rot, kinds, true, kind, seed);
                const double dk = nmse(logits_ref, get_draft_layer_logits(path_rot, tokens, seed, devs));
                d_ctrl_min = std::min(d_ctrl_min, dk);
                if (devs.empty() && !(dk > std::max(1e3*d, 1e-12))) {
                    ok = false;
                    line += kind + " unlisted does not change the logits; ";
                }
            }
            char buf[128];
            snprintf(buf, sizeof(buf), "nmse %.2e; %zu kinds unlisted in turn: nmse >= %.2e", d, kinds.size(), d_ctrl_min);
            line += buf;
        } catch (const std::runtime_error & err) {
            ok = false;
            line += std::string("error: ") + err.what();
        }
        for (const std::string * p : { &path_plain, &path_draft, &path_rot }) {
            std::filesystem::remove(*p);
        }
        n_tests++;
        n_failed += ok ? 0 : 1;
        LOG("%-12s %s %s\n", llama_arch_name(c.arch), ok ? "\033[1;32mOK\033[0m" : "\033[1;31mFAIL\033[0m", line.c_str());
    }

    // files the loader must refuse, each with its own message: a folded file of an arch that is not on the loader's
    // list, and a file of a listed arch that lists a kind outside the foldable kinds (a norm)
    struct refusal_case {
        llm_arch                 arch;
        bool                     moe;
        std::vector<std::string> kinds;
        const char *             what;
        const char *             refusal;
    };
    const std::vector<refusal_case> refusals = {
        { LLM_ARCH_MUSE_SPARK,   true,  { "attn_q", "attn_k", "attn_v" }, "an arch not on the list",
            "is not verified to apply the activation transform" },
        { LLM_ARCH_MISTRAL_LARGE5, true, { "attn_q", "indexer.attn_k" },   "indexer.attn_k listed",
            "is not on a verified Hadamard-aware matmul path" },
        { LLM_ARCH_MUSE_GLIMMER, false, { "attn_q", "attn_q_norm" },      "attn_q_norm listed",
            "is not on a verified Hadamard-aware matmul path" },
        { LLM_ARCH_GLM_DSA,      true,  { "attn_kv_a_mqa", "attn_k_b" },  "attn_k_b listed",
            "is not on a verified Hadamard-aware matmul path" },
        { LLM_ARCH_GLM_DSA,      true,  { "attn_kv_a_mqa", "indexer.attn_k" }, "indexer.attn_k listed",
            "is not on a verified Hadamard-aware matmul path" },
        { LLM_ARCH_GLM_LOOP,     true,  { "attn_kv_a_mqa", "attn_v_b" },  "attn_v_b listed",
            "is not on a verified Hadamard-aware matmul path" },
    };
    for (const refusal_case & c : refusals) {
        if (!arch_matches(arch_filter, c.arch)) {
            continue;
        }
        const std::string path_plain = get_tmp_gguf_path();
        const std::string path_rot   = get_tmp_gguf_path();
        bool ok = false;
        std::string line = std::string(c.what) + ": ";
        try {
            write_plain_gguf(c.arch, c.moe, path_plain, seed, stdev);
            // the last kind must name a weight of the fixture, else the file checks nothing
            int n_last = 0;
            write_rotated_gguf(path_plain, path_rot, c.kinds, true, c.kinds.back(), seed, &n_last);
            if (n_last == 0) {
                throw std::runtime_error(c.kinds.back() + " names no weight");
            }
            write_rotated_gguf(path_plain, path_rot, c.kinds, true, "", seed);
            // the expected error log is muted
            ud.verbosity = LOG_LEVEL_OUTPUT;
            ud.errors.clear();
            try {
                get_file_logits(path_rot, seed, stdev, devs, tokens);
                line += "loaded";
            } catch (const std::runtime_error &) {
                ok = ud.errors.find(c.refusal) != std::string::npos;
                line += ok ? "refused" : "refused without the message";
            }
            ud.verbosity = verbosity;
        } catch (const std::runtime_error & err) {
            ud.verbosity = verbosity;
            line += std::string("error: ") + err.what();
        }
        for (const std::string * p : { &path_plain, &path_rot }) {
            std::filesystem::remove(*p);
        }
        n_tests++;
        n_failed += ok ? 0 : 1;
        LOG("%-12s %s %s\n", llama_arch_name(c.arch), ok ? "\033[1;32mOK\033[0m" : "\033[1;31mFAIL\033[0m", line.c_str());
    }

    if (n_tests == 0) {
        LOG("Summary: no tests executed\n");
    } else if (n_failed == 0) {
        LOG("Summary: all %zu test(s) passed\n", n_tests);
    } else {
        LOG("Summary: %zu test(s) executed, %zu failed\n", n_tests, n_failed);
    }

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return n_failed == 0 ? 0 : 1;
}

int main(int argc, char ** argv) {
    // init the logger at max verbosity. filter with a custom callback respecting the user-configure verbosity
    common_log_set_verbosity_thold(LOG_LEVEL_DEBUG);
    common_init();
    llama_backend_init();

    std::random_device rd;

    std::string arch_filter;
    size_t seed = rd();
    float stdev = 0.1f;
    std::string out;
    const char * target_backend = nullptr;
    bool kv_shift = false;
    bool tiers = false;
    bool coded = false;
    bool hadamard = false;
    bool swa_unified = false;
    bool kv_rows = false;
    bool loopcd = false;

    int verbosity = LOG_LEVEL_ERROR;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(argv);
            return 0;
        } else if (strcmp(argv[i], "-a") == 0 || strcmp(argv[i], "--arch") == 0) {
            if (i + 1 < argc) {
                const std::string arch_name = argv[++i];
                if (llama_arch_from_string(arch_name) != LLM_ARCH_UNKNOWN) {
                    // exact architecture name
                    arch_filter = "^" + arch_name + "$";
                } else {
                    try {
                        std::regex re(arch_name);
                        arch_filter = arch_name;
                    } catch (const std::regex_error & err) {
                        LOG_ERR("%s: invalid architecture regex: %s (%s)\n", __func__, arch_name.c_str(), err.what());
                        return 1;
                    }
                }
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-s") == 0 || strcmp(argv[i], "--seed") == 0) {
            if (i + 1 < argc) {
                seed = std::stoull(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-d") == 0 || strcmp(argv[i], "--stdev") == 0) {
            if (i + 1 < argc) {
                stdev = std::stof(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-v") == 0) {
            if (i + 1 < argc) {
                verbosity = std::stoull(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--out") == 0) {
            if (i + 1 < argc) {
                out = argv[++i];
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-b") == 0 || strcmp(argv[i], "--backend") == 0) {
            if (i + 1 < argc) {
                const char * backend_name = argv[++i];
                ggml_backend_dev_t dev = ggml_backend_dev_by_name(backend_name);
                if (dev == nullptr) {
                    LOG_ERR("%s: unknown backend device: %s\n", __func__, backend_name);
                    return 1;
                }
                target_backend = ggml_backend_dev_name(dev);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--rpc") == 0) {
            if (i + 1 < argc) {
                // must precede -b so that the RPC devices can be selected by name
                if (!add_rpc_devices(argv[++i])) {
                    return 1;
                }
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--kv-shift") == 0) {
            kv_shift = true;
        } else if (strcmp(argv[i], "--tiers") == 0) {
            tiers = true;
        } else if (strcmp(argv[i], "--swa-unified") == 0) {
            swa_unified = true;
        } else if (strcmp(argv[i], "--hadamard") == 0) {
            hadamard = true;
        } else if (strcmp(argv[i], "--coded") == 0) {
            coded = true;
        } else if (strcmp(argv[i], "--kv-rows") == 0) {
            kv_rows = true;
        } else if (strcmp(argv[i], "--loopcd") == 0) {
            loopcd = true;
        } else {
            LOG_ERR("%s: unknown argument: %s\n", __func__, argv[i]);
            usage(argv);
            return 1;
        }
    }
    if (stdev <= 0.0f) {
        LOG_ERR("%s: stdev must be > 0\n", __func__);
        return 1;
    }
    LOG_INF("%s: using seed %zu, stdev %f\n", __func__, seed, stdev);

    init_normal_pool(seed, stdev);

    try {
        if (!out.empty()) {
            return save_models(arch_filter, seed, stdev, verbosity, out);
        }
        if (kv_shift) {
            return test_kv_shift(arch_filter, seed, stdev, verbosity);
        }
        if (tiers) {
            return test_tiers(arch_filter, seed, stdev, verbosity, target_backend);
        }
        if (swa_unified) {
            return test_swa_unified(arch_filter, seed, stdev);
        }
        if (coded) {
            return test_coded(arch_filter, seed, stdev, target_backend);
        }
        if (hadamard) {
            return test_hadamard(arch_filter, seed, stdev, verbosity, target_backend);
        }
        if (kv_rows) {
            return test_kv_rows(arch_filter, seed, stdev, verbosity, target_backend);
        }
        if (loopcd) {
            return test_loopcd(seed, stdev);
        }
        const int ret = test_backends(arch_filter, seed, stdev, verbosity, target_backend);
        if (ret == 0 && arch_matches(arch_filter, LLM_ARCH_LLAMA4) && target_backend == nullptr) {
            return test_llama4_rope_pattern(seed, stdev, verbosity);
        }
        return ret;
    } catch (const std::exception & err) {
        fprintf(stderr, "encountered runtime error: %s\n", err.what());
        return -1;
    }
}
