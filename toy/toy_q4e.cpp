// toy_q4e.cpp: a small random model of the qwen4exp architecture (hyper-connections, gated delta attention, one sparse attention
// layer in four, experts in two stacks, rotated weights, the n-gram table) with this fork's block types; a twin file holds the
// same packed weights decoded to F32. Logits of both files on a device and on the CPU.
//
//   toy-q4e <device> <embd> <ff> <expert ff> <experts> <used> <seed> <rule>[,<rule>...]      rule = <regex on the tensor's name>=<TYPE>
//
// The first rule whose expression matches and whose type fits the row length is taken. Every rule must pack a weight. The dense
// width <ff> is the shared expert's. TOY_CPU: a regex, these tensors stay on the CPU and nothing is offloaded for one operation.
// TOY_BATCHES: how many of the batch sizes 96, 21 and 1 are run. TOY_BOUND: absolute bound; without it 2 times what the CPU's rounding of the inputs does (with 6 seeds the stock type Q8_0 spreads from 0.80 to 1.59).

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include <unistd.h>

struct pack_rule {
    std::string text;
    std::regex  name;
    ggml_type   type;
    int         n = 0;
};

static ggml_type type_by_name(const std::string & s) {
    std::string low = s;
    for (char & c : low) { c = (char) tolower(c); }
    for (int i = 0; i < GGML_TYPE_COUNT; i++) {
        const char * n = ggml_type_name((ggml_type) i);
        if (n == nullptr) { continue; }
        std::string m = n;
        for (char & c : m) { c = (char) tolower(c); }
        if (m == low) { return (ggml_type) i; }
    }
    throw std::runtime_error("no type " + s);
}

// the tensors of a random model, plain, and the metadata
struct writer {
    ggml_context_ptr ctx;
    gguf_context_ptr gguf { gguf_init_empty() };
    std::mt19937     rng;

    explicit writer(uint32_t seed) : rng(seed) {
        ggml_init_params params = { (size_t) 3 << 30, nullptr, false };
        ctx.reset(ggml_init(params));
    }

    ggml_tensor * add(const std::string & name, ggml_type type, std::vector<int64_t> ne, float mean, float stdev) {
        ggml_tensor * t = ggml_new_tensor(ctx.get(), type, (int) ne.size(), ne.data());
        ggml_set_name(t, name.c_str());
        std::normal_distribution<float> value(mean, stdev);
        std::vector<float> x(ggml_nelements(t));
        for (float & v : x) { v = value(rng); }
        if (type == GGML_TYPE_F32) {
            memcpy(t->data, x.data(), ggml_nbytes(t));
        } else {
            ggml_quantize_chunk(type, x.data(), t->data, 0, ggml_nrows(t), t->ne[0], nullptr);
        }
        gguf_add_tensor(gguf.get(), t);
        return t;
    }
    // a weight that keeps the length of a vector
    void matrix(const std::string & name, std::vector<int64_t> ne, ggml_type type = GGML_TYPE_F32) {
        add(name + ".weight", type, ne, 0.0f, 1.0f/std::sqrt((float) ne[0]));
    }
    void experts(const std::string & blk, const std::vector<std::string> & kinds, const std::string & map, int64_t n_k, int64_t n_m, int n, int hi) {
        for (const std::string & kind : kinds) {
            matrix(blk + "ffn_" + kind + "_exps", { n_k, n_m, n - hi });
            if (hi > 0) { matrix(blk + "ffn_" + kind + "_exps_hi", { n_k, n_m, hi }); }
        }
        if (hi == 0) { return; }
        std::vector<bool> is_hi(n, false);
        std::fill(is_hi.begin(), is_hi.begin() + hi, true);
        std::shuffle(is_hi.begin(), is_hi.end(), rng);
        for (bool second : { false, true }) {
            ggml_tensor * t = add(blk + map + (second ? "_hi" : "_lo") + ".weight", GGML_TYPE_F32, { 1, n }, 0.0f, 0.0f);
            for (int i = 0, row = 0; i < n; i++) { ((float *) t->data)[i] = is_hi[i] == second ? (float) row++ : -1.0f; }
        }
    }
};

static void write_model(const std::string & path, const int n_embd, const int n_ff_shexp, const int n_ff, const int n_expert, const int n_used, const uint32_t seed) {
    const int n_layer = 4, n_vocab = 2048, n_hi = 384, hc = 4, rank = 256;
    const int n_state = 128, n_key = 4, n_value = 8, n_heads = 16, d_head = n_embd/n_heads, n_rows = 1024;
    const char * arch = "qwen4exp";
    writer w(seed);
    gguf_context * g = w.gguf.get();
    const auto key = [&](const char * name) { return std::string(arch) + "." + name; };
    const auto u32 = [&](const char * name, uint32_t v) { gguf_set_val_u32(g, key(name).c_str(), v); };
    gguf_set_val_str(g, "general.architecture", arch);
    gguf_set_val_str(g, "tokenizer.ggml.model", "no_vocab");
    u32("vocab_size", n_vocab);
    u32("block_count", n_layer);
    u32("context_length", 8192);
    u32("embedding_length", n_embd);
    u32("feed_forward_length", n_ff);
    u32("attention.head_count", 4);
    u32("attention.head_count_kv", 2);
    u32("attention.key_length", 256);
    u32("attention.value_length", 256);
    gguf_set_val_f32(g, key("attention.layer_norm_rms_epsilon").c_str(), 1e-6f);
    gguf_set_val_f32(g, key("rope.freq_base").c_str(), 1e7f);
    u32("rope.dimension_count", 64);
    u32("expert_count", n_expert);
    u32("expert_used_count", n_used);
    u32("expert_feed_forward_length", n_ff);
    u32("expert_shared_feed_forward_length", n_ff_shexp);
    u32("ssm.conv_kernel", 4);
    u32("ssm.state_size", n_state);
    u32("ssm.group_count", n_key);
    u32("ssm.time_step_rank", n_value);
    u32("ssm.inner_size", n_state*n_value);
    u32("full_attention_interval", 4);
    u32("hyper_connection.count", hc);
    u32("hyper_connection.low_rank", rank);
    u32("attention.indexer.head_count", 4);
    u32("attention.indexer.key_length", 128);
    u32("attention.indexer.top_k", 2048);
    u32("ple.ngram_size", 3);
    u32("ple.heads_per_ngram", n_heads/2);
    u32("ple.conv_kernel", 4);
    u32("ple.eos_token_id", 0);
    u32("embedding_length_per_layer_input", d_head);
    const int32_t  sections[] = { 11, 11, 10, 0 };
    const uint32_t ple_layers[] = { 1 };
    const uint64_t multipliers[] = { 23703573157769, 20109073645365, 8052911324071 };
    std::vector<uint64_t> offsets, sizes;
    for (int h = 0; h < n_heads; h++) { offsets.push_back((uint64_t) h*n_rows); sizes.push_back(n_rows); }
    gguf_set_arr_data(g, key("rope.dimension_sections").c_str(), GGUF_TYPE_INT32, sections, 4);
    gguf_set_arr_data(g, key("ple.layers").c_str(), GGUF_TYPE_UINT32, ple_layers, 1);
    gguf_set_arr_data(g, key("ple.layer_multipliers").c_str(), GGUF_TYPE_UINT64, multipliers, 3);
    gguf_set_arr_data(g, key("ple.head_offsets").c_str(), GGUF_TYPE_UINT64, offsets.data(), offsets.size());
    gguf_set_arr_data(g, key("ple.head_vocab_sizes").c_str(), GGUF_TYPE_UINT64, sizes.data(), sizes.size());
    std::vector<uint32_t> ratios;
    for (int il = 0; il < n_layer; il++) { ratios.push_back((il + 1) % 4 == 0 ? 4 : 0); }
    gguf_set_arr_data(g, key("attention.compress_ratios").c_str(), GGUF_TYPE_UINT32, ratios.data(), ratios.size());

    std::vector<std::string> rotated;
    std::vector<uint32_t>    blocks;
    std::set<int32_t>        widths;
    // the block is the largest power of two in the width
    const auto rotate = [&](const std::string & name, int width) {
        rotated.push_back(name + ".weight");
        blocks.push_back((uint32_t) std::min(width & -width, 1024));
        widths.insert(width);
    };
    w.matrix("token_embd", { n_embd, n_vocab });
    w.add("output_hc_norm.weight", GGML_TYPE_F32, { n_embd*hc }, 1.0f, 0.1f);
    w.matrix("output_hc_down", { n_embd*hc, rank });
    w.matrix("output_hc_up", { rank, n_embd*hc });
    rotate("output_hc_up", rank);
    w.matrix("output_hi", { n_embd, n_hi });
    w.matrix("output_lo", { n_embd, n_vocab - n_hi });
    {
        const int64_t n = n_vocab;
        ggml_tensor * t = ggml_new_tensor(w.ctx.get(), GGML_TYPE_I32, 1, &n);
        ggml_set_name(t, "output_inv_perm");
        int32_t * row = (int32_t *) t->data;
        for (int i = 0; i < n_vocab; i++) { row[i] = i; }
        std::shuffle(row, row + n_vocab, w.rng);
        gguf_add_tensor(g, t);
    }
    for (int il = 0; il < n_layer; il++) {
        const std::string blk = "blk." + std::to_string(il) + ".";
        const auto norm = [&](const char * name, int64_t n) { w.add(blk + name + ".weight", GGML_TYPE_F32, { n }, 1.0f, 0.1f); };
        for (const char * part : { "hc_attn", "hc_ffn" }) {
            const std::string name = part;
            norm((name + "_norm").c_str(), n_embd*hc);
            w.matrix(blk + name + "_down_inject", { n_embd*hc, rank + hc });
            w.matrix(blk + name + "_up", { rank, n_embd*hc });
            rotate(blk + name + "_up", rank);
        }
        if ((il + 1) % 4 == 0) {
            const std::vector<std::pair<const char *, std::pair<int64_t, int64_t>>> weights = {
                { "attn_q", { n_embd, 4*256*2 } }, { "attn_k", { n_embd, 2*256 } }, { "attn_v", { n_embd, 2*256 } }, { "attn_output", { 4*256, n_embd } },
                { "indexer.q_proj", { n_embd, 4*128 } }, { "indexer.k_proj", { n_embd, 128 } },
            };
            for (const auto & weight : weights) {
                w.matrix(blk + weight.first, { weight.second.first, weight.second.second });
                rotate(blk + weight.first, (int) weight.second.first);
            }
            norm("attn_q_norm", 256);
            norm("attn_k_norm", 256);
            norm("indexer.q_norm", 128);
            norm("indexer.k_norm", 128);
        } else {
            const int d_key = n_state*n_key, d_value = n_state*n_value;
            w.matrix(blk + "attn_qkv_gate", { n_embd, 2*d_key + 2*d_value });
            rotate(blk + "attn_qkv_gate", n_embd);
            w.add(blk + "ssm_conv1d.weight", GGML_TYPE_F32, { 4, 2*d_key + d_value }, 0.25f, 0.2f);
            w.add(blk + "ssm_dt.bias", GGML_TYPE_F32, { n_value }, 0.0f, 0.1f);
            w.add(blk + "ssm_a", GGML_TYPE_F32, { n_value }, -1.0f, 0.1f); // below zero: the state decays
            w.matrix(blk + "ssm_beta_alpha", { n_embd, 2*n_value });
            rotate(blk + "ssm_beta_alpha", n_embd);
            norm("ssm_norm", n_state);
            w.matrix(blk + "ssm_out", { d_value, n_embd });
            rotate(blk + "ssm_out", d_value);
        }
        if (il == 1) {
            w.matrix(blk + "ple_key", { n_embd, n_embd*hc });
            w.matrix(blk + "ple_value", { n_embd, n_embd });
            norm("ple_norm_key", n_embd*hc);
            norm("ple_norm_query", n_embd*hc);
            norm("ple_norm_conv", n_embd*hc);
            w.add(blk + "ple_conv1d.weight", GGML_TYPE_BF16, { 4, n_embd*hc }, 0.25f, 0.2f);
        }
        w.matrix(blk + "ffn_gate_inp", { n_embd, n_expert }, GGML_TYPE_F16);
        w.add(blk + "ffn_gate_inp_shexp.weight", GGML_TYPE_F32, { n_embd }, 0.0f, 1.0f/std::sqrt((float) n_embd));
        for (const char * kind : { "gate", "up" }) { w.matrix(blk + "ffn_" + kind + "_shexp", { n_embd, n_ff_shexp }); }
        w.matrix(blk + "ffn_down_shexp", { n_ff_shexp, n_embd });
        // the second stack has none, one or several experts
        const int hi = il % 3 == 2 ? 0 : il == 3 ? 1 : n_expert/8;
        w.experts(blk, { "gate", "up" }, "ffn_gu_map", n_embd, n_ff, n_expert, hi);
        w.experts(blk, { "down" }, "ffn_down_map", n_ff, n_embd, n_expert, 3*n_expert/8);
        for (const char * kind : { "gate", "up", "down" }) {
            const bool down = strcmp(kind, "down") == 0;
            rotate(blk + "ffn_" + kind + "_shexp", down ? n_ff_shexp : n_embd);
            rotate(blk + "ffn_" + kind + "_exps", down ? n_ff : n_embd);
            if (hi > 0 || down) { rotate(blk + "ffn_" + kind + "_exps_hi", down ? n_ff : n_embd); }
        }
    }
    std::vector<int32_t> signs, all_widths(widths.begin(), widths.end());
    for (int32_t width : all_widths) {
        for (int i = 0; i < width; i++) { signs.push_back(w.rng() & 1 ? 1 : -1); }
    }
    std::vector<const char *> names;
    for (const std::string & name : rotated) { names.push_back(name.c_str()); }
    gguf_set_val_u32 (g, "prism.hadamard.version", 3);
    gguf_set_val_u32 (g, "prism.hadamard.block_size", 128);
    gguf_set_val_str (g, "prism.hadamard.transform", "normalized-sylvester-walsh-hadamard");
    gguf_set_val_str (g, "prism.hadamard.axis", "input-last-dimension");
    gguf_set_val_str (g, "prism.hadamard.sign_mode", "explicit");
    gguf_set_arr_data(g, "prism.hadamard.sign_widths", GGUF_TYPE_INT32, all_widths.data(), all_widths.size());
    gguf_set_arr_data(g, "prism.hadamard.sign_values", GGUF_TYPE_INT32, signs.data(), signs.size());
    gguf_set_arr_str (g, "prism.hadamard.weight_names", names.data(), names.size());
    gguf_set_arr_data(g, "prism.hadamard.block_sizes", GGUF_TYPE_UINT32, blocks.data(), blocks.size());
    w.add("per_layer_token_embd.weight", GGML_TYPE_F32, { d_head, n_heads*n_rows }, 0.0f, 1.0f);
    if (!gguf_write_to_file(g, path.c_str(), false)) { throw std::runtime_error("failed to write " + path); }
}

// packed: the weights in their types; else the same weights decoded
static void write_packed_gguf(const std::string & src, const std::string & dst, std::vector<pack_rule> & rules, const bool packed) {
    ggml_context * ctx_src_raw = nullptr;
    gguf_context_ptr gguf_src(gguf_init_from_file(src.c_str(), { false, &ctx_src_raw }));
    if (!gguf_src) { throw std::runtime_error("failed to read " + src); }
    ggml_context_ptr ctx_src(ctx_src_raw);
    const int64_t n_tensors = gguf_get_n_tensors(gguf_src.get());
    size_t mem = 0;
    for (int64_t i = 0; i < n_tensors; i++) {
        const ggml_tensor * t = ggml_get_tensor(ctx_src.get(), gguf_get_tensor_name(gguf_src.get(), i));
        mem += ggml_nelements(t)*sizeof(float) + ggml_tensor_overhead() + GGML_MEM_ALIGN;
    }
    ggml_context_ptr ctx_dst(ggml_init({ mem, nullptr, false }));
    gguf_context_ptr gguf_dst(gguf_init_empty());
    gguf_set_kv(gguf_dst.get(), gguf_src.get());
    for (pack_rule & r : rules) { r.n = 0; }
    for (int64_t i = 0; i < n_tensors; i++) {
        const char * name = gguf_get_tensor_name(gguf_src.get(), i);
        ggml_tensor * t = ggml_get_tensor(ctx_src.get(), name);
        pack_rule * rule = nullptr;
        for (pack_rule & r : rules) {
            // a vector is no matrix: the norms stay plain
            if (ggml_nrows(t) > 1 && std::regex_match(name, r.name) && t->ne[0] % ggml_blck_size(r.type) == 0) { rule = &r; break; }
        }
        if (rule == nullptr || t->type != GGML_TYPE_F32) { gguf_add_tensor(gguf_dst.get(), t); continue; }
        rule->n++;
        std::vector<uint8_t> q(ggml_row_size(rule->type, t->ne[0])*ggml_nrows(t));
        ggml_quantize_chunk(rule->type, (const float *) t->data, q.data(), 0, ggml_nrows(t), t->ne[0], nullptr);
        ggml_tensor * p = ggml_new_tensor(ctx_dst.get(), packed ? rule->type : GGML_TYPE_F32, GGML_MAX_DIMS, t->ne);
        ggml_set_name(p, name);
        if (packed) {
            GGML_ASSERT(ggml_nbytes(p) == q.size());
            memcpy(p->data, q.data(), q.size());
        } else {
            const size_t rs = ggml_row_size(rule->type, t->ne[0]);
            for (int64_t r = 0; r < ggml_nrows(t); r++) {
                ggml_get_type_traits(rule->type)->to_float(q.data() + r*rs, (float *) p->data + r*t->ne[0], t->ne[0]);
            }
        }
        gguf_add_tensor(gguf_dst.get(), p);
        if (getenv("TOY_LIST") && packed) {
            printf("  %-40s %5d x %5d x %3d  %s\n", name, (int) t->ne[0], (int) t->ne[1], (int) t->ne[2], ggml_type_name(rule->type));
        }
    }
    for (const pack_rule & r : rules) {
        if (r.n == 0) { throw std::runtime_error("the rule " + r.text + " packs nothing"); }
    }
    if (!gguf_write_to_file(gguf_dst.get(), dst.c_str(), false)) { throw std::runtime_error("failed to write " + dst); }
}

static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size());
    double d = 0, s = 0;
    for (size_t i = 0; i < a.size(); i++) { d += ((double) a[i] - b[i])*((double) a[i] - b[i]); s += (double) a[i]*a[i]; }
    return d/s;
}

// every node of the graphs, in the order in which they are computed
struct trace {
    std::vector<std::pair<std::string, std::vector<float>>> nodes;
    static bool callback(ggml_tensor * t, bool ask, void * user) {
        if (ask) { return true; }
        trace & r = *(trace *) user;
        std::vector<float> x;
        if (t->type == GGML_TYPE_F32 && ggml_nelements(t) > 0) {
            std::vector<uint8_t> data(ggml_nbytes(t));
            ggml_backend_tensor_get(t, data.data(), 0, data.size());
            for (int64_t i3 = 0; i3 < t->ne[3]; i3++) for (int64_t i2 = 0; i2 < t->ne[2]; i2++) for (int64_t i1 = 0; i1 < t->ne[1]; i1++) for (int64_t i0 = 0; i0 < t->ne[0]; i0++) {
                float v; memcpy(&v, data.data() + i0*t->nb[0] + i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3], sizeof v); x.push_back(v);
            }
        }
        char s[256];
        snprintf(s, sizeof s, "%-18s %-28s {%d, %d, %d, %d} src0 %s (%s) src1 %s", ggml_op_desc(t), t->name, (int) t->ne[0], (int) t->ne[1], (int) t->ne[2], (int) t->ne[3],
            t->src[0] ? t->src[0]->name : "-", t->src[0] ? ggml_type_name(t->src[0]->type) : "-", t->src[1] ? t->src[1]->name : "-");
        r.nodes.push_back({ s, std::move(x) });
        return true;
    }
};
static trace * the_trace = nullptr;

// logits of every position, n_batch tokens at a time
static std::vector<float> logits_by(const std::string & path, ggml_backend_dev_t dev, const std::vector<llama_token> & tokens, const int n_batch) {
    ggml_backend_dev_t devices[] = { dev, nullptr };
    llama_model_params mp = llama_model_default_params();
    mp.devices         = devices;
    mp.n_gpu_layers    = dev ? 99 : 0;
    mp.use_extra_bufts = false;
    const llama_model_tensor_buft_override cpu[] = { { getenv("TOY_CPU"), ggml_backend_cpu_buffer_type() }, { nullptr, nullptr } };
    if (cpu[0].pattern) { mp.tensor_buft_overrides = cpu; }
    llama_model_ptr model(llama_model_load_from_file(path.c_str(), mp));
    if (!model) { throw std::runtime_error("failed to load " + path); }
    llama_context_params p = llama_context_default_params();
    p.n_ctx           = 256;
    p.n_batch         = 256;
    p.n_ubatch        = 256;
    p.n_threads       = 4;
    p.n_threads_batch = 4;
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    p.type_k          = GGML_TYPE_F32;
    p.type_v          = GGML_TYPE_F32;
    p.op_offload      = cpu[0].pattern == nullptr;
    if (the_trace) { p.cb_eval = trace::callback; p.cb_eval_user_data = the_trace; }
    llama_context_ptr ctx(llama_init_from_model(model.get(), p));
    if (!ctx) { throw std::runtime_error("failed to create the context"); }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    std::vector<float> out;
    for (int at = 0; at < (int) tokens.size(); at += n_batch) {
        const int n = std::min(n_batch, (int) tokens.size() - at);
        llama_batch batch = llama_batch_init(n, 0, 1);
        batch.n_tokens = n;
        for (int i = 0; i < n; i++) {
            batch.token[i] = tokens[at + i]; batch.pos[i] = at + i; batch.n_seq_id[i] = 1; batch.seq_id[i][0] = 0; batch.logits[i] = true;
        }
        const int rc = llama_decode(ctx.get(), batch);
        llama_batch_free(batch);
        if (rc != 0) { throw std::runtime_error("failed to decode"); }
        for (int i = 0; i < n; i++) {
            const float * l = llama_get_logits_ith(ctx.get(), i);
            out.insert(out.end(), l, l + n_vocab);
        }
    }
    return out;
}


int main(int argc, char ** argv) {
    if (argc != 9) { fprintf(stderr, "see the comment at the top\n"); return 2; }
    llama_backend_init();
    if (!getenv("TOY_V")) {
        llama_log_set([](ggml_log_level level, const char * text, void *) { if (level == GGML_LOG_LEVEL_ERROR) { fputs(text, stderr); } }, nullptr);
    }
    const uint32_t seed = (uint32_t) atoi(argv[7]);
    std::vector<pack_rule> rules;
    {
        std::stringstream ss(argv[8]);
        std::string s;
        while (std::getline(ss, s, ',')) {
            const size_t at = s.rfind('=');
            rules.push_back({ s, std::regex(s.substr(0, at)), type_by_name(s.substr(at + 1)) });
        }
    }
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(argv[1]);
    if (dev == nullptr) { fprintf(stderr, "no device %s\n", argv[1]); return 2; }
    std::vector<llama_token> tokens;
    std::mt19937 rng(seed + 100);
    for (int i = 0; i < 96; i++) { tokens.push_back((llama_token) (rng() % 2048)); }
    const char * tmp = getenv("TMPDIR");
    std::string p[3];
    for (int i = 0; i < 3; i++) { p[i] = std::string(tmp ? tmp : "/tmp") + "/toy_q4e_" + std::to_string(getpid()) + "_" + std::to_string(i) + ".gguf"; }
    int rc = 0;
    try {
        write_model(p[0], atoi(argv[2]), atoi(argv[3]), atoi(argv[4]), atoi(argv[5]), atoi(argv[6]), seed);
        write_packed_gguf(p[0], p[1], rules, true);
        write_packed_gguf(p[0], p[2], rules, false);
        std::string packed;
        for (const pack_rule & r : rules) { packed += " " + r.text.substr(r.text.rfind('=') + 1) + ":" + std::to_string(r.n); }
        double worst = 0, ratio = 0;
        if (getenv("TOY_TRACE")) {
            // the first token alone, every node: which one differs first
            trace d, c;
            const std::vector<llama_token> first(tokens.begin(), tokens.begin() + atoi(getenv("TOY_TRACE")));
            the_trace = &d; logits_by(p[2], dev, first, 1);
            the_trace = &c; logits_by(p[2], nullptr, first, 1);
            the_trace = nullptr;
            printf("%zu nodes on the device, %zu on the CPU\n", d.nodes.size(), c.nodes.size());
            int shown = 0;
            for (size_t i = 0; i < std::min(d.nodes.size(), c.nodes.size()) && shown < 40; i++) {
                if (d.nodes[i].first.substr(0, 47) != c.nodes[i].first.substr(0, 47)) { printf("  other order at %zu: %s | %s\n", i, d.nodes[i].first.c_str(), c.nodes[i].first.c_str()); shown++; continue; }
                if (d.nodes[i].second.empty()) { continue; }
                const double e = nmse(c.nodes[i].second, d.nodes[i].second);
                if (e > 1e-10) { printf("  %5zu %.2e %s\n", i, e, d.nodes[i].first.c_str()); shown++; }
            }
        }
        if (getenv("TOY_POS")) {
            // the decoded weights only: which position differs, between which of device and CPU, a batch and single tokens
            const std::vector<float> d96 = logits_by(p[2], dev, tokens, 96), d1 = logits_by(p[2], dev, tokens, 1);
            const std::vector<float> c96 = logits_by(p[2], nullptr, tokens, 96), c1 = logits_by(p[2], nullptr, tokens, 1);
            printf("device 96 / device 1 %.2e, CPU 96 / CPU 1 %.2e, CPU 96 / device 96 %.2e, CPU 1 / device 1 %.2e\n", nmse(d96, d1), nmse(c96, c1), nmse(c96, d96), nmse(c1, d1));
            const size_t n = d96.size()/tokens.size();
            for (size_t i = 0; i < tokens.size(); i++) {
                const auto part = [&](const std::vector<float> & x) { return std::vector<float>(x.begin() + i*n, x.begin() + (i + 1)*n); };
                const double dd = nmse(part(d96), part(d1)), cc = nmse(part(c96), part(c1));
                if (dd > 1e-7 || cc > 1e-7) { printf("  position %zu: device %.2e, CPU %.2e\n", i, dd, cc); }
            }
        }
        int left = getenv("TOY_BATCHES") ? atoi(getenv("TOY_BATCHES")) : 3;
        for (const int nb : { 96, 21, 1 }) {
            if (left-- <= 0) { break; }
            const std::vector<float> dq = logits_by(p[1], dev, tokens, nb);
            const std::vector<float> df = logits_by(p[2], dev, tokens, nb);
            const std::vector<float> cq = logits_by(p[1], nullptr, tokens, nb);
            const std::vector<float> cf = logits_by(p[2], nullptr, tokens, nb);
            const double d = nmse(df, dq);
            worst = std::max(worst, d);
            ratio = std::max(ratio, d/nmse(cf, cq));
            printf("%-14s %-3s seed %-4u batch %3d  packed/decoded on the device %.2e, on the CPU %.2e; device/CPU packed %.2e, decoded %.2e\n",
                "qwen4exp", "tr", seed, nb, d, nmse(cf, cq), nmse(cq, dq), nmse(cf, df));
            if (!std::isfinite(d)) { throw std::runtime_error("not a number"); }
        }
        printf("%-14s %-3s seed %-4u worst %.2e, %.2f of the rounding on the CPU, packed%s\n", "qwen4exp", "tr", seed, worst, ratio, packed.c_str());
        if (const char * keep = getenv("TOY_KEEP")) {
            std::filesystem::copy_file(p[1], std::string(keep) + "/packed.gguf", std::filesystem::copy_options::overwrite_existing);
            std::filesystem::copy_file(p[2], std::string(keep) + "/decoded.gguf", std::filesystem::copy_options::overwrite_existing);
        }
        rc = getenv("TOY_BOUND") ? worst > atof(getenv("TOY_BOUND")) : ratio > 2.0;
    } catch (const std::exception & e) {
        printf("%-14s %-3s seed %-4u error: %s\n", "qwen4exp", "tr", seed, e.what());
        rc = 1;
    }
    for (const std::string & s : p) { std::error_code ec; std::filesystem::remove(s, ec); }
    return rc;
}
