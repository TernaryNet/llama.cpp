// Experts in two stacks (ffn_up_exps and ffn_up_exps_hi, ...) come with maps that give the row of an expert in its stack. Where the
// experts lie in system memory (-cmoe, -ncmoe, --fit), the maps have to lie there too, or to have a copy there: on the graphics card every
// lookup cuts the graph of the layer once more, and at every cut the processor and the card wait for each other.
//
// The same toy model is written with one stack and with two, and both run with several placements. The graphics card is played by the
// processor behind a buffer type of its own. It counts the graphs that it computes: the pieces between two cuts.

#include "common.h"
#include "fit.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "log.h"

#include "../ggml/src/ggml-backend-impl.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <random>
#include <regex>
#include <set>
#include <string>
#include <vector>

static const int N_LAYER  = 4;
static const int N_VOCAB  = 128;
static const int N_EXPERT = 8;
static const int N_PLAIN  = 5; // the first experts, in the first of two stacks

static int n_failed = 0;

#define CHECK(x)                                              \
    do {                                                      \
        if (!(x)) {                                           \
            printf("FAILED, line %d: %s\n", __LINE__, #x);    \
            n_failed++;                                       \
        }                                                     \
    } while (0)

//
// the graphics card
//

static struct {
    ggml_backend_dev_t            cpu;
    ggml_backend_reg              reg;
    ggml_backend_device           dev;
    ggml_backend_buffer_type      buft;
    size_t                        memory;   // free, as it reports
    int                           n_graphs; // computed so far
    std::map<std::string, size_t> tensors;  // that were placed on it: bytes in its buffers
} card;

static ggml_backend_buffer_t card_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    if (buffer != nullptr) {
        buffer->buft = buft;
        buffer->iface.init_tensor = [](ggml_backend_buffer_t b, ggml_tensor * t) {
            card.tensors[t->name] = GGML_PAD(ggml_nbytes(t), ggml_backend_buffer_get_alignment(b));
            return GGML_STATUS_SUCCESS;
        };
    }
    return buffer;
}

static ggml_backend_t card_init_backend(ggml_backend_dev_t dev, const char * /*params*/) {
    static ggml_guid guid = { 'c', 'a', 'r', 'd' };
    ggml_backend_t backend = new ggml_backend();
    backend->guid                = &guid;
    backend->device              = dev;
    backend->context             = ggml_backend_dev_init(card.cpu, nullptr);
    backend->iface.get_name      = [](ggml_backend_t) { return "Card"; };
    backend->iface.free          = [](ggml_backend_t b) { ggml_backend_free((ggml_backend_t) b->context); delete b; };
    backend->iface.graph_compute = [](ggml_backend_t b, ggml_cgraph * graph) {
        card.n_graphs++;
        return ggml_backend_graph_compute((ggml_backend_t) b->context, graph);
    };
    return backend;
}

static void card_init() {
    card.cpu    = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    card.memory = 1024*1024*1024;
    GGML_ASSERT(card.cpu != nullptr);

    card.reg.api_version    = GGML_BACKEND_API_VERSION;
    card.reg.iface.get_name = [](ggml_backend_reg_t) { return "Card"; };

    card.buft.device              = &card.dev;
    card.buft.iface.get_name      = [](ggml_backend_buffer_type_t) { return "Card"; };
    card.buft.iface.alloc_buffer  = card_alloc_buffer;
    card.buft.iface.get_alignment = [](ggml_backend_buffer_type_t) { return ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type()); };

    card.dev.reg                   = &card.reg;
    card.dev.iface.get_name        = [](ggml_backend_dev_t) { return "Card"; };
    card.dev.iface.get_description = [](ggml_backend_dev_t) { return "Card"; };
    card.dev.iface.get_memory      = [](ggml_backend_dev_t, size_t * free, size_t * total) { *free = *total = card.memory; };
    card.dev.iface.get_type        = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; };
    card.dev.iface.get_props       = [](ggml_backend_dev_t, ggml_backend_dev_props * props) {
        *props = {};
        props->name         = "Card";
        props->description  = "Card";
        props->type         = GGML_BACKEND_DEVICE_TYPE_GPU;
        props->memory_free  = card.memory;
        props->memory_total = card.memory;
    };
    card.dev.iface.init_backend    = card_init_backend;
    card.dev.iface.get_buffer_type = [](ggml_backend_dev_t) { return &card.buft; };
    card.dev.iface.supports_op     = [](ggml_backend_dev_t, const ggml_tensor * op) { return ggml_backend_dev_supports_op(card.cpu, op); };
    card.dev.iface.supports_buft   = [](ggml_backend_dev_t, ggml_backend_buffer_type_t buft) { return buft == &card.buft; };
}

//
// the toy model
//

static void fill_weight(ggml_tensor * t, void * /*userdata*/) {
    std::mt19937 gen((unsigned) std::hash<std::string>{}(t->name));
    std::normal_distribution<float> dist(0.0f, 0.1f);
    std::vector<float> values(ggml_nelements(t));
    for (float & v : values) {
        v = dist(gen);
    }
    GGML_ASSERT(t->type == GGML_TYPE_F32);
    ggml_backend_tensor_set(t, values.data(), 0, ggml_nbytes(t));
}

static llama_model_params model_params(bool with_card) {
    static ggml_backend_dev_t devices[2][2] = { { nullptr, nullptr }, { &card.dev, nullptr } };
    llama_model_params params = llama_model_default_params();
    params.devices = devices[with_card];
    return params;
}

static llama_context_params context_params() {
    llama_context_params params = llama_context_default_params();
    params.n_ctx           = 256;
    params.n_ubatch        = 64;
    params.n_threads       = 2;
    params.n_threads_batch = 2;
    return params;
}

// as the loader makes it: gate and up of an expert in one tensor
static void write_toy(const std::string & path) {
    gguf_context_ptr toy(gguf_init_empty());
    gguf_set_val_str(toy.get(), "general.architecture", "qwen4exp");
    gguf_set_val_str(toy.get(), "tokenizer.ggml.model", "no_vocab");
    gguf_set_val_f32(toy.get(), "qwen4exp.attention.layer_norm_rms_epsilon", 1e-5f);
    const uint32_t sections[4] = { 16, 16, 16, 16 };
    gguf_set_arr_data(toy.get(), "qwen4exp.rope.dimension_sections", GGUF_TYPE_UINT32, sections, 4);
    const std::map<std::string, uint32_t> numbers = {
        { "vocab_size", N_VOCAB }, { "context_length", 256 }, { "embedding_length", 128 }, { "block_count", N_LAYER },
        { "feed_forward_length", 256 }, { "expert_feed_forward_length", 256 }, { "expert_shared_feed_forward_length", 32 },
        { "expert_count", N_EXPERT }, { "expert_used_count", 2 },
        // every other layer has attention, the rest a linear one
        { "full_attention_interval", 2 }, { "attention.head_count", 2 }, { "attention.head_count_kv", 2 },
        { "attention.indexer.head_count", 2 }, { "attention.indexer.key_length", 64 }, { "attention.indexer.top_k", 256 },
        { "ssm.conv_kernel", 4 }, { "ssm.inner_size", 128 }, { "ssm.state_size", 64 }, { "ssm.time_step_rank", 2 }, { "ssm.group_count", 2 },
        { "hyper_connection.count", 4 }, { "hyper_connection.low_rank", 8 },
    };
    for (const auto & [key, value] : numbers) {
        gguf_set_val_u32(toy.get(), ("qwen4exp." + key).c_str(), value);
    }
    llama_model_ptr model(llama_model_init_from_user(toy.get(), fill_weight, nullptr, model_params(false)));
    GGML_ASSERT(model);
    llama_model_save_to_file(model.get(), path.c_str());
}

// some rows of some experts
static ggml_tensor * part(ggml_context * ctx, const ggml_tensor * t, int64_t row, int64_t n_row, int64_t expert, int64_t n_expert,
        const std::string & name) {
    ggml_tensor * p = ggml_new_tensor_3d(ctx, t->type, t->ne[0], n_row, n_expert);
    for (int64_t e = 0; e < n_expert; e++) {
        memcpy((char *) p->data + e*p->nb[2], (const char *) t->data + (expert + e)*t->nb[2] + row*t->nb[1], p->nb[2]);
    }
    ggml_set_name(p, name.c_str());
    return p;
}

// the same weights with gate and up in tensors of their own, and with the last experts of every projection in a second stack
static void write_stacks(const std::string & src, const std::string & dst, bool two) {
    ggml_context * ctx_src = nullptr;
    gguf_context_ptr from(gguf_init_from_file(src.c_str(), { /*.no_alloc =*/ false, /*.ctx =*/ &ctx_src }));
    GGML_ASSERT(from);
    ggml_context_ptr weights(ctx_src);
    ggml_context_ptr ctx(ggml_init({ 32*1024*1024, nullptr, /*.no_alloc =*/ false }));
    gguf_context_ptr to(gguf_init_empty());
    gguf_set_kv(to.get(), from.get());

    const std::regex stack("(blk\\.\\d+\\.ffn_)(gate_up|down)_exps\\.weight");
    int n_stacks = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(from.get()); i++) {
        const std::string name = gguf_get_tensor_name(from.get(), i);
        ggml_tensor * t = ggml_get_tensor(weights.get(), name.c_str());
        std::smatch m;
        if (!std::regex_match(name, m, stack)) {
            gguf_add_tensor(to.get(), t);
            continue;
        }
        GGML_ASSERT(t->ne[2] == N_EXPERT);
        n_stacks++;
        const std::string layer = m[1];
        const bool gate_up      = m[2] == "gate_up";
        const int  n_proj       = gate_up ? 2 : 1;
        for (int p = 0; p < n_proj; p++) {
            const std::string exps  = layer + (gate_up ? p == 0 ? "gate" : "up" : "down") + "_exps";
            const int64_t     n_row = t->ne[1]/n_proj;
            const int         n_lo  = two ? N_PLAIN : N_EXPERT;
            gguf_add_tensor(to.get(), part(ctx.get(), t, p*n_row, n_row, 0, n_lo, exps + ".weight"));
            if (two) {
                gguf_add_tensor(to.get(), part(ctx.get(), t, p*n_row, n_row, n_lo, N_EXPERT - n_lo, exps + "_hi.weight"));
            }
        }
        for (int hi = 0; two && hi < 2; hi++) {
            // the row of an expert in this stack, or -1
            ggml_tensor * map = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 1, N_EXPERT);
            ggml_set_name(map, (layer + (gate_up ? "gu" : "down") + (hi ? "_map_hi.weight" : "_map_lo.weight")).c_str());
            for (int e = 0; e < N_EXPERT; e++) {
                ((float *) map->data)[e] = hi == (e >= N_PLAIN) ? e - hi*N_PLAIN : -1;
            }
            gguf_add_tensor(to.get(), map);
        }
    }
    GGML_ASSERT(n_stacks == 2*N_LAYER);
    GGML_ASSERT(gguf_write_to_file(to.get(), dst.c_str(), /*only_meta =*/ false));
}

//
// placements
//

struct placement {
    std::vector<llama_model_tensor_buft_override> where;
    int n_gpu_layers = -1; // all
};

struct result {
    int                           token  = 0; // pieces on the card for one token
    int                           prompt = 0; // and for a prompt
    std::vector<float>            logits;
    std::map<std::string, size_t> on_card;    // weights
};

static result run(const std::string & what, const std::string & path, const placement & place) {
    llama_model_params params = model_params(true);
    params.tensor_buft_overrides = place.where.data();
    params.n_gpu_layers          = place.n_gpu_layers;
    card.tensors.clear();
    llama_model_ptr model(llama_model_load_from_file(path.c_str(), params));
    GGML_ASSERT(model);
    result r;
    r.on_card = card.tensors;
    llama_context_ptr ctx(llama_init_from_model(model.get(), context_params()));
    GGML_ASSERT(ctx);

    const int n_prompt = 40;
    common_batch batch(ctx.get());
    for (int pos = 0; pos <= n_prompt; pos++) {
        batch.add(pos*7 % N_VOCAB, pos, 0, pos + 1 >= n_prompt);
        if (pos + 1 < n_prompt) {
            continue;
        }
        const int before = card.n_graphs;
        GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
        const float * logits = llama_get_logits_ith(ctx.get(), -1);
        r.logits.insert(r.logits.end(), logits, logits + N_VOCAB);
        (pos < n_prompt ? r.prompt : r.token) = card.n_graphs - before;
        batch.clear();
    }
    printf("%-44s %2d pieces on the card for one token, %2d for a prompt\n", what.c_str(), r.token, r.prompt);
    return r;
}

// the weights that are not on the card with this placement, but with the other one
static std::set<std::string> moved(const result & from, const result & to) {
    std::set<std::string> names;
    for (const auto & [name, size] : from.on_card) {
        if (to.on_card.count(name) == 0) {
            names.insert(name);
        }
    }
    CHECK(names.size() + to.on_card.size() == from.on_card.size());
    return names;
}

// all weights of the experts of the first layers, with their maps
static std::set<std::string> experts(const result & all, int n_layer) {
    std::set<std::string> names;
    for (const auto & [name, size] : all.on_card) {
        if (std::regex_match(name, std::regex("blk\\.[0-" + std::to_string(n_layer - 1) + "]\\.ffn_.*_(exps|exps_hi|map_lo|map_hi)\\.weight"))) {
            names.insert(name);
        }
    }
    return names;
}

// bytes that --fit counts for the card
static common_memory_breakdown_row measure(const std::string & path, const placement & place) {
    llama_model_params   mparams = model_params(true);
    llama_context_params cparams = context_params();
    mparams.tensor_buft_overrides = place.where.data();
    mparams.n_gpu_layers          = place.n_gpu_layers;
    for (const auto & row : common_fit_measure({ path }, &mparams, &cparams, nullptr, nullptr, GGML_LOG_LEVEL_ERROR)) {
        if (row.kind == common_memory_breakdown_row::DEVICE) {
            return row;
        }
    }
    GGML_ABORT("the card has no row");
}

// where --fit puts the weights when the card has this much memory
static placement fit(const std::string & path, size_t memory) {
    llama_model_params   mparams = model_params(true);
    llama_context_params cparams = context_params();
    std::vector<float>   tensor_split(llama_max_devices());
    std::vector<size_t>  margins(llama_max_devices());
    placement place;
    place.where.resize(llama_max_tensor_buft_overrides());
    const size_t old = card.memory;
    card.memory = memory;
    CHECK(common_fit_params({ path }, &mparams, &cparams, tensor_split.data(), place.where.data(), margins.data(), 0, nullptr,
                GGML_LOG_LEVEL_ERROR) == COMMON_PARAMS_FIT_STATUS_SUCCESS);
    card.memory = old;
    place.n_gpu_layers = mparams.n_gpu_layers;
    return place;
}

int main() {
    common_log_set_verbosity_thold(LOG_LEVEL_ERROR);
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) {
            fputs(text, stderr);
        }
    }, nullptr);
    llama_backend_init();
    card_init();

    // names that no toy tensor has
    const std::regex pattern(std::string("blk\\.\\d+") + LLM_FFN_EXPS_REGEX);
    for (const char * name : { "ffn_up_exps", "ffn_gate_up_exps", "ffn_down_chexps", "ffn_down_exps_hi", "ffn_gu_map_lo", "ffn_down_map_hi" }) {
        CHECK(std::regex_search("blk.12." + std::string(name) + ".weight", pattern));
    }
    for (const char * name : { "ffn_up", "ffn_gate_inp", "ffn_norm_exps", "ffn_down_shexp", "ffn_gate_tid2eid" }) {
        CHECK(!std::regex_search("blk.12." + std::string(name) + ".weight", pattern));
    }

    const std::string base = (std::filesystem::temp_directory_path()/("test-moe-placement-" + std::to_string(std::random_device{}()))).string();
    const std::string toy  = base + "-toy.gguf";
    const std::string one  = base + "-one.gguf";
    const std::string two  = base + "-two.gguf";
    write_toy(toy);
    write_stacks(toy, one, false);
    write_stacks(toy, two, true);

    const llama_model_tensor_buft_override end = { nullptr, nullptr };
    placement all_on_card, cmoe, ncmoe;
    all_on_card.where = { end };
    cmoe.where        = { llm_ffn_exps_cpu_override(), end };
    llm_add_n_cpu_ffn_overrides(2, LLM_FFN_EXPS_REGEX, ncmoe.where);
    ncmoe.where.push_back(end);

    const result one_card = run("one stack,  all on the card", one, all_on_card);
    const result two_card = run("two stacks, all on the card", two, all_on_card);
    CHECK(one_card.token == two_card.token && one_card.prompt == two_card.prompt);
    CHECK(one_card.logits == two_card.logits);
    CHECK(two_card.on_card.size() == one_card.on_card.size() + N_LAYER*(3 + 4)); // the second stacks and the maps
    for (float v : one_card.logits) {
        CHECK(std::isfinite(v));
    }

    // a layer whose experts are in system memory is cut once, with one stack and with two
    const struct {
        const char *      name;
        const placement & place;
        int               n_layer; // with their experts in system memory
    } options[] = {
        { "-cmoe",    cmoe,  N_LAYER },
        { "-ncmoe 2", ncmoe, 2       },
    };
    for (const auto & [name, place, n_layer] : options) {
        for (const bool stacks : { false, true }) {
            const std::string & path = stacks ? two : one;
            const result & on_card   = stacks ? two_card : one_card;
            const result r = run((stacks ? "two stacks, " : "one stack,  ") + std::string(name), path, place);
            CHECK(r.token  == on_card.token  + n_layer);
            CHECK(r.prompt == on_card.prompt + n_layer);
            CHECK(r.logits == on_card.logits);
            CHECK(moved(on_card, r) == experts(on_card, n_layer));
            // what --fit counts for the card is what lies there
            size_t bytes = 0;
            for (const auto & [tensor, size] : r.on_card) {
                bytes += size;
            }
            CHECK(measure(path, place).model == bytes);
        }
    }

    // the pattern as it was before it knew the maps
    {
        placement no_maps;
        no_maps.where = { { "\\.ffn_(up|down|gate|gate_up)_(ch|)exps", ggml_backend_cpu_buffer_type() }, end };
        // files without maps get the same placement
        for (const std::string & path : { toy, one }) {
            const result a = run("no maps in the file, pattern without them", path, no_maps);
            const result b = run("no maps in the file, pattern with them",    path, cmoe);
            CHECK(a.on_card == b.on_card && a.token == b.token && a.prompt == b.prompt);
        }
        // maps that stay on the card have a copy in system memory: no more cuts than with the maps there
        const result r = run("two stacks, pattern without the maps", two, no_maps);
        CHECK(r.token == two_card.token + N_LAYER && r.prompt == two_card.prompt + N_LAYER);
        CHECK(r.logits == two_card.logits);
    }

    // --fit, for sizes of the card between no expert on it and all of them
    const auto total = [](const common_memory_breakdown_row & row) { return row.model + row.context + row.compute; };
    const size_t least = total(measure(two, cmoe));
    const size_t most  = total(measure(two, all_on_card));
    std::set<std::string> kinds;
    for (int step = 1; step < 16; step++) {
        const size_t memory   = least + (most - least)*step/16;
        const placement place = fit(two, memory);
        const std::string what = "--fit to " + std::to_string(memory/1024) + " KiB, " + std::to_string(place.n_gpu_layers) + " layers";
        const result r = run("two stacks, " + what, two, place);
        const result s = run("one stack,  same placement", one, place);
        CHECK(total(measure(two, place)) <= memory);
        CHECK(r.token == s.token && r.prompt == s.prompt);
        CHECK(r.logits == two_card.logits);
        for (int il = 0; il < N_LAYER; il++) {
            const auto has = [&](const char * name) { return r.on_card.count("blk." + std::to_string(il) + "." + name + ".weight") != 0; };
            std::string kind;
            for (const char * name : { "ffn_gate_inp", "ffn_up_exps", "ffn_gate_exps", "ffn_down_exps" }) {
                kind += has(name) ? '1' : '0';
            }
            kinds.insert(kind);
            for (const char * hi : { "lo", "hi" }) {
                CHECK(has((std::string("ffn_down_map_") + hi).c_str()) == has("ffn_down_exps"));
                CHECK(has((std::string("ffn_gu_map_")   + hi).c_str()) == (has("ffn_up_exps") || has("ffn_gate_exps")));
            }
        }
    }
    CHECK(kinds.size() > 3); // also layers with only some of their experts on the card

    for (const std::string & path : { toy, one, two }) {
        std::filesystem::remove(path);
    }
    printf("%s, %d checks failed\n", n_failed ? "FAILED" : "OK", n_failed);
    return n_failed ? 1 : 0;
}
