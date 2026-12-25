// fork: a model on the GPU against the same model on the CPU. For measurements only, no test.
//
//   fork-model-check write <model> <second file>                 writes a small model of T-Qwen4's architecture and weight types
//                                                                with random weights, to try the other two
//   fork-model-check save <reference> <model> [<second file>]    the CPU reads a few prompts and answers each one, always with
//                                                                the most likely token (96 of them, or FORK_ANSWER)
//   fork-model-check compare <reference> <model> [<second file>] the GPU reads the same tokens in the same batches, then
//                                                                answers on its own. FORK_REPACK=1: with the weights repacked
//   fork-model-check speed <model> [<second file>]               the time that the GPU takes to read the first 512 tokens of
//                                                                the longest prompt (FORK_PROMPT) and to answer (FORK_ANSWER)
//   fork-model-check experts <model> [<second file>]             how many columns the experts get in such a prompt, and in one
//                                                                of random tokens as in llama-bench
//
// The reference is text: the tokens, and for the compared positions the tokens that the CPU finds most likely with their
// log-probabilities. Two devices round differently, so their most likely tokens can differ where the CPU has two about equal
// ones. "compare" prints each such position with the CPU's preference for its own token (the difference of the log-probabilities).

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

static const int N_BATCH = 512;
static const int N_TOP   = 32;
static const int STEP    = 4; // of a prompt, every 4th position is compared

struct position {
    int                                n_past; // the tokens before and including this one
    std::vector<std::pair<int, float>> top;    // token, log-probability
};

struct prompt {
    std::vector<llama_token> tokens; // with the answer of the CPU
    int                      n_prompt = 0;
    std::vector<position>    positions;
};

static void log_important(ggml_log_level level, const char * text, void *) {
    static bool print = false; // the parts of a line come one by one
    if (level != GGML_LOG_LEVEL_CONT) {
        print = level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN;
        for (const char * part : { "buffer size", "splits", "offloaded", "Vulkan0", "fused" }) {
            print = print || strstr(text, part) != nullptr;
        }
    }
    if (print) {
        fputs(text, stdout);
    }
}

static double seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static int setting(const char * name, int value) {
    const char * s = getenv(name);
    return s ? atoi(s) : value;
}

// the experts that a graph chose, by layer: n_used numbers for each column
struct routing {
    int                                 n_used = 0;
    std::map<int, std::vector<int32_t>> ids;

    static bool callback(ggml_tensor * t, bool ask, void * user) {
        int il = 0;
        if (sscanf(t->name, "ffn_moe_topk-%d", &il) != 1) {
            return !ask;
        }
        if (!ask) {
            routing & r = *(routing *) user;
            r.n_used = (int) t->ne[0];
            // the choice is the start of each row of the sorted numbers
            std::vector<uint8_t> data(ggml_nbytes(t));
            ggml_backend_tensor_get(t, data.data(), 0, data.size());
            std::vector<int32_t> & ids = r.ids[il];
            ids.resize(ggml_nelements(t));
            for (int64_t i = 0; i < t->ne[1]; i++) {
                memcpy(&ids[i*t->ne[0]], &data[i*t->nb[1]], t->ne[0]*sizeof(int32_t));
            }
        }
        return true;
    }
};

// the model with its context
struct session {
    llama_model_ptr   model;
    llama_context_ptr ctx;
    int               n_vocab = 0;
    bool              has_text = false;

    session(bool gpu, int argc, char ** argv, routing * experts = nullptr) {
        ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_dev_t no_device = nullptr;
        // the table of the second file stays in host memory, only a few of its rows are read
        const llama_model_tensor_buft_override overrides[] = {
            { "per_layer_token_embd", ggml_backend_dev_buffer_type(cpu) },
            { nullptr, nullptr },
        };
        llama_model_params mparams = llama_model_default_params();
        mparams.tensor_buft_overrides = overrides;
        mparams.n_gpu_layers          = gpu ? 99 : 0;
        // the CPU reads the weights from the file as they are, which takes no memory of its own
        mparams.use_extra_bufts       = gpu && setting("FORK_REPACK", 0) != 0;
        if (!gpu) {
            mparams.devices = &no_device;
        }
        std::vector<const char *> paths(argv, argv + argc);
        model.reset(paths.size() == 1 ? llama_model_load_from_file(paths[0], mparams) :
                                        llama_model_load_from_splits(paths.data(), paths.size(), mparams));
        GGML_ASSERT(model);

        const int n_threads = std::max(1, (int) std::thread::hardware_concurrency()/2);
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = 4096;
        cparams.n_batch         = N_BATCH;
        cparams.n_ubatch        = N_BATCH;
        cparams.n_outputs_max   = N_BATCH/STEP;
        cparams.n_threads       = n_threads;
        cparams.n_threads_batch = n_threads;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        if (experts) {
            cparams.cb_eval           = routing::callback;
            cparams.cb_eval_user_data = experts;
        }
        ctx.reset(llama_init_from_model(model.get(), cparams));
        GGML_ASSERT(ctx);
        const llama_vocab * vocab = llama_model_get_vocab(model.get());
        n_vocab  = llama_vocab_n_tokens(vocab);
        has_text = llama_vocab_type(vocab) != LLAMA_VOCAB_TYPE_NONE;
    }

    std::vector<llama_token> tokenize(const std::string & text) const {
        std::vector<llama_token> tokens(text.size() + 8);
        const int n = llama_tokenize(llama_model_get_vocab(model.get()), text.c_str(), (int) text.size(), tokens.data(), (int) tokens.size(), true, true);
        GGML_ASSERT(n > 0);
        tokens.resize(n);
        return tokens;
    }

    std::string text(const llama_token * tokens, int n) const {
        std::string s;
        for (int i = 0; i < n; i++) {
            char piece[256];
            const int len = has_text ? llama_token_to_piece(llama_model_get_vocab(model.get()), tokens[i], piece, sizeof(piece), 0, true) :
                                       snprintf(piece, sizeof(piece), " %d", tokens[i]);
            s.append(piece, std::max(0, len));
        }
        return s;
    }

    // reads tokens[from, to) in one batch; logits for the positions in "wanted" (numbers in tokens)
    void read(const std::vector<llama_token> & tokens, int from, int to, const std::vector<int> & wanted) {
        llama_batch batch = llama_batch_init(to - from, 0, 1);
        batch.n_tokens = to - from;
        for (int i = 0; i < batch.n_tokens; i++) {
            batch.token[i]     = tokens[from + i];
            batch.pos[i]       = from + i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = false;
        }
        for (int at : wanted) {
            batch.logits[at - from] = true;
        }
        GGML_ASSERT(llama_decode(ctx.get(), batch) == 0);
        llama_batch_free(batch);
    }

    std::vector<float> log_probabilities(int i) const {
        const float * logits = llama_get_logits_ith(ctx.get(), i);
        GGML_ASSERT(logits);
        std::vector<float> p(logits, logits + n_vocab);
        const float max = *std::max_element(p.begin(), p.end());
        GGML_ASSERT(std::isfinite(max));
        double sum = 0.0;
        for (float v : p) {
            sum += std::exp((double) v - max);
        }
        const float norm = max + (float) std::log(sum);
        for (float & v : p) {
            v -= norm;
        }
        return p;
    }
};

// the compared positions of a prompt's batch [from, to): every 4th, and the last one of the prompt
static std::vector<int> compared(int from, int to, int n_prompt) {
    std::vector<int> wanted;
    for (int i = from; i < to; i++) {
        if (i % STEP == STEP - 1 || i == n_prompt - 1) {
            wanted.push_back(i);
        }
    }
    while ((int) wanted.size() > N_BATCH/STEP) {
        wanted.erase(wanted.begin());
    }
    return wanted;
}

static std::vector<std::vector<llama_token>> make_prompts(const session & s) {
    std::vector<std::vector<llama_token>> prompts;
    if (!s.has_text) {
        std::mt19937 rng(3);
        for (int n : { 5, 40, 600 }) {
            prompts.emplace_back();
            for (int i = 0; i < n; i++) {
                prompts.back().push_back((llama_token) (rng() % s.n_vocab));
            }
        }
        return prompts;
    }
    std::ifstream file("docs/build.md");
    std::stringstream page;
    page << file.rdbuf();
    GGML_ASSERT(page.str().size() > 5000 && "start this in the folder of the source");
    for (const std::string & text : {
            std::string("What is the capital of Australia, and why was it chosen?"),
            std::string("Write a Python function that returns the n-th Fibonacci number without recursion."),
            std::string("Translate into German: The weather was so good that we walked along the river until sunset."),
            std::string("A train leaves at 14:35 and arrives at 17:10. How long does the journey take? Answer in one sentence."),
            "Summarise this text in three sentences.\n\n" + page.str().substr(0, 5000) }) {
        prompts.push_back(s.tokenize("<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n"));
    }
    return prompts;
}

static void save(const char * path, int argc, char ** argv) {
    session s(false, argc, argv);
    const int n_answer = setting("FORK_ANSWER", 96);
    GGML_ASSERT(n_answer > 0);
    FILE * out = fopen(path, "w");
    GGML_ASSERT(out);
    const std::vector<std::vector<llama_token>> prompts = make_prompts(s);
    fprintf(out, "%zu\n", prompts.size());
    for (size_t ip = 0; ip < prompts.size(); ip++) {
        std::vector<llama_token> tokens = prompts[ip];
        const int n_prompt = (int) tokens.size();
        std::vector<position> positions;
        const auto keep = [&](int at, int i) {
            const std::vector<float> p = s.log_probabilities(i);
            std::vector<int> order(p.size());
            for (size_t t = 0; t < p.size(); t++) {
                order[t] = (int) t;
            }
            std::partial_sort(order.begin(), order.begin() + N_TOP, order.end(), [&](int a, int b) { return p[a] > p[b]; });
            position pos;
            pos.n_past = at + 1;
            for (int t = 0; t < N_TOP; t++) {
                pos.top.push_back({ order[t], p[order[t]] });
            }
            positions.push_back(pos);
        };
        llama_memory_clear(llama_get_memory(s.ctx.get()), true);
        for (int from = 0; from < n_prompt; from += N_BATCH) {
            const int to = std::min(from + N_BATCH, n_prompt);
            const std::vector<int> wanted = compared(from, to, n_prompt);
            s.read(tokens, from, to, wanted);
            for (int at : wanted) {
                keep(at, at - from);
            }
        }
        for (int i = 0; i < n_answer; i++) {
            tokens.push_back(positions.back().top[0].first);
            s.read(tokens, n_prompt + i, n_prompt + i + 1, { n_prompt + i });
            keep(n_prompt + i, 0);
        }
        fprintf(out, "%d %zu %zu\n", n_prompt, tokens.size(), positions.size());
        for (llama_token t : tokens) {
            fprintf(out, "%d ", t);
        }
        fprintf(out, "\n");
        for (const position & pos : positions) {
            fprintf(out, "%d", pos.n_past);
            for (const auto & t : pos.top) {
                fprintf(out, " %d %.5f", t.first, t.second);
            }
            fprintf(out, "\n");
        }
        printf("\nprompt %zu, %d tokens, the CPU's answer:\n%s\n", ip + 1, n_prompt, s.text(&tokens[n_prompt], n_answer).c_str());
    }
    fclose(out);
}

static std::vector<prompt> load(const char * path) {
    FILE * in = fopen(path, "r");
    GGML_ASSERT(in);
    size_t n_prompts = 0;
    GGML_ASSERT(fscanf(in, "%zu", &n_prompts) == 1);
    std::vector<prompt> prompts(n_prompts);
    for (prompt & p : prompts) {
        size_t n_tokens = 0, n_positions = 0;
        GGML_ASSERT(fscanf(in, "%d %zu %zu", &p.n_prompt, &n_tokens, &n_positions) == 3);
        p.tokens.resize(n_tokens);
        p.positions.resize(n_positions);
        for (llama_token & t : p.tokens) {
            GGML_ASSERT(fscanf(in, "%d", &t) == 1);
        }
        for (position & pos : p.positions) {
            GGML_ASSERT(fscanf(in, "%d", &pos.n_past) == 1);
            pos.top.resize(N_TOP);
            for (auto & t : pos.top) {
                GGML_ASSERT(fscanf(in, "%d %f", &t.first, &t.second) == 2);
            }
        }
    }
    fclose(in);
    return prompts;
}

static int compare(const char * path, int argc, char ** argv) {
    const std::vector<prompt> prompts = load(path);
    session s(true, argc, argv);
    int    n_all = 0, n_same = 0, n_answers = 0;
    float  worst = 0.0f;
    double sum_sq = 0.0;
    for (size_t ip = 0; ip < prompts.size(); ip++) {
        const prompt & p = prompts[ip];
        const int n_tokens = (int) p.tokens.size();
        const int n_answer = n_tokens - p.n_prompt;
        int   n_here = 0, same[2] = { 0, 0 }, all[2] = { 0, 0 }, first = -1;
        float largest = 0.0f;
        size_t next = 0;
        const auto check = [&](int at, int i) {
            const position & pos = p.positions[next++];
            GGML_ASSERT(pos.n_past == at + 1);
            const std::vector<float> q = s.log_probabilities(i);
            const int best = (int) (std::max_element(q.begin(), q.end()) - q.begin());
            const int own  = pos.top[0].first;
            const float diff = q[own] - pos.top[0].second;
            sum_sq += (double) diff*diff;
            largest = std::max(largest, std::fabs(diff));
            const bool in_answer = at >= p.n_prompt - 1;
            all[in_answer]++;
            n_here++;
            if (best == own) {
                same[in_answer]++;
                return;
            }
            if (in_answer && first < 0) {
                first = at + 1 - p.n_prompt;
            }
            // a token outside of the CPU's list is less likely than all in it
            float preference = pos.top[0].second - pos.top[N_TOP - 1].second;
            bool  listed = false;
            for (const auto & t : pos.top) {
                if (t.first == best) {
                    preference = pos.top[0].second - t.second;
                    listed = true;
                }
            }
            worst = std::max(worst, preference);
            printf("prompt %zu, position %d (%s): the CPU has%s, the GPU%s. The CPU prefers its token by %s%.3f, the GPU by %.3f\n",
                    ip + 1, at, in_answer ? "answer" : "prompt", s.text(&own, 1).c_str(), s.text(&best, 1).c_str(),
                    listed ? "" : "more than ", preference, q[best] - q[own]);
        };
        // the same batches as the CPU
        llama_memory_clear(llama_get_memory(s.ctx.get()), true);
        for (int from = 0; from < p.n_prompt; from += N_BATCH) {
            const int to = std::min(from + N_BATCH, p.n_prompt);
            const std::vector<int> wanted = compared(from, to, p.n_prompt);
            s.read(p.tokens, from, to, wanted);
            for (int at : wanted) {
                check(at, at - from);
            }
        }
        for (int at = p.n_prompt; at < n_tokens; at++) {
            s.read(p.tokens, at, at + 1, { at });
            check(at, 0);
        }
        GGML_ASSERT(next == p.positions.size());
        // an answer of its own
        std::vector<llama_token> own(p.tokens.begin(), p.tokens.begin() + p.n_prompt);
        llama_memory_clear(llama_get_memory(s.ctx.get()), true);
        for (int from = 0; from < p.n_prompt; from += N_BATCH) {
            const int to = std::min(from + N_BATCH, p.n_prompt);
            s.read(own, from, to, compared(from, to, p.n_prompt));
        }
        for (int i = 0; i < n_answer; i++) {
            const std::vector<float> q = s.log_probabilities(-1);
            own.push_back((llama_token) (std::max_element(q.begin(), q.end()) - q.begin()));
            s.read(own, p.n_prompt + i, p.n_prompt + i + 1, { p.n_prompt + i });
        }
        int n_equal = 0;
        while (n_equal < n_answer && own[p.n_prompt + n_equal] == p.tokens[p.n_prompt + n_equal]) {
            n_equal++;
        }
        n_answers += n_equal == n_answer;
        printf("prompt %zu, %d tokens: the same most likely token at %d of %d positions of the prompt and %d of %d of the answer; "
               "log-probability of the CPU's token differs by at most %.3f\n",
                ip + 1, p.n_prompt, same[0], all[0], same[1], all[1], largest);
        printf("prompt %zu, the GPU's answer, %s%s:\n%s\n\n", ip + 1, n_equal == n_answer ? "the same tokens" : "other tokens from number ",
                n_equal == n_answer ? "" : std::to_string(n_equal + 1).c_str(), s.text(&own[p.n_prompt], n_answer).c_str());
        n_all  += n_here;
        n_same += same[0] + same[1];
    }
    const double noise = std::sqrt(sum_sq/n_all);
    // two equal programs differ in few places, and there only between tokens that are about equally likely
    const bool ok = n_same >= 0.9*n_all && worst < 1.0f;
    printf("%s: %d of %d positions with the same most likely token, elsewhere the CPU prefers its own by at most %.3f; "
           "%d of %zu answers the same; rms difference of the log-probabilities %.4f\n",
            ok ? "OK" : "NOT AS EXPECTED", n_same, n_all, worst, n_answers, prompts.size(), noise);
    return ok ? 0 : 1;
}

// the start of the longest prompt
static std::vector<llama_token> first_tokens(const session & s) {
    std::vector<llama_token> tokens = make_prompts(s).back();
    const size_t n = setting("FORK_PROMPT", N_BATCH);
    GGML_ASSERT(n > 0 && n <= N_BATCH && n <= tokens.size());
    tokens.resize(n);
    return tokens;
}

static void speed(int argc, char ** argv) {
    session s(true, argc, argv);
    const std::vector<llama_token> text = first_tokens(s);
    const int n_prompt = (int) text.size();
    const int n_answer = setting("FORK_ANSWER", 64);
    std::vector<double> ms_prompt, ms_token;
    const int n_rounds = setting("FORK_ROUNDS", 5);
    // the first round compiles the shaders
    for (int round = -1; round < n_rounds; round++) {
        std::vector<llama_token> tokens = text;
        double answer = 0.0;
        llama_memory_clear(llama_get_memory(s.ctx.get()), true);
        for (int at = 0; at <= n_answer; at++) {
            const double start = seconds();
            const int from = at == 0 ? 0 : n_prompt + at - 1;
            s.read(tokens, from, (int) tokens.size(), { (int) tokens.size() - 1 });
            llama_synchronize(s.ctx.get());
            const double ms = 1e3*(seconds() - start);
            if (at > 0) {
                answer += ms;
            } else if (round >= 0) {
                ms_prompt.push_back(ms);
            }
            const float * logits = llama_get_logits_ith(s.ctx.get(), -1);
            tokens.push_back((llama_token) (std::max_element(logits, logits + s.n_vocab) - logits));
        }
        if (round >= 0 && n_answer > 0) {
            ms_token.push_back(answer/n_answer);
        }
    }
    const auto print = [](const char * what, std::vector<double> ms, int n) {
        if (ms.empty()) {
            return;
        }
        std::sort(ms.begin(), ms.end());
        const double median = ms[ms.size()/2];
        printf("speed, %s: %.3f ms (%.1f tokens/s), %.3f to %.3f ms in %zu rounds\n", what, median, 1e3*n/median, ms.front(), ms.back(), ms.size());
    };
    print(("a prompt of " + std::to_string(n_prompt)).c_str(), ms_prompt, n_prompt);
    print("a token of the answer", ms_token, 1);
}

// a tensor of floats as it is in the file, empty if it has none of that name
static std::vector<float> read_floats(const gguf_context * g, const char * path, const std::string & name) {
    const int64_t id = gguf_find_tensor(g, name.c_str());
    if (id < 0) {
        return {};
    }
    GGML_ASSERT(gguf_get_tensor_type(g, id) == GGML_TYPE_F32);
    std::vector<float> data(gguf_get_tensor_size(g, id)/sizeof(float));
    std::ifstream file(path, std::ios::binary);
    file.seekg((std::streamoff) (gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id)));
    file.read((char *) data.data(), (std::streamsize) (data.size()*sizeof(float)));
    GGML_ASSERT(file);
    return data;
}

static void experts(int argc, char ** argv) {
    routing r;
    session s(true, argc, argv, &r);
    gguf_context_ptr gguf(gguf_init_from_file(argv[0], { true, nullptr }));
    GGML_ASSERT(gguf);
    const std::string arch = gguf_get_val_str(gguf.get(), gguf_find_key(gguf.get(), "general.architecture"));
    const uint32_t n_expert = gguf_get_val_u32(gguf.get(), gguf_find_key(gguf.get(), (arch + ".expert_count").c_str()));
    std::vector<llama_token> random = first_tokens(s);
    std::mt19937 rng(5);
    for (llama_token & t : random) {
        t = (llama_token) (rng() % s.n_vocab);
    }
    const int widths[] = { 8, 16, 32, 64, 128 };
    for (bool text : { true, false }) {
        const std::vector<llama_token> tokens = text ? first_tokens(s) : random;
        llama_memory_clear(llama_get_memory(s.ctx.get()), true);
        r.ids.clear();
        s.read(tokens, 0, (int) tokens.size(), { (int) tokens.size() - 1 });
        llama_synchronize(s.ctx.get());
        printf("\n%zu tokens of %s, %zu layers\n", tokens.size(), text ? "the longest prompt" : "random numbers", r.ids.size());
        printf("%-22s %8s %8s %8s %8s %8s %8s   tiles of 8, 16, 32, 64, 128 columns, how full they are\n",
                "stack", "layers", "experts", "used", "slots", "columns", "most");
        for (const char * kind : { "ffn_gu_map", "ffn_down_map" }) {
            for (const char * part : { "lo", "hi" }) {
                int64_t n_layers = 0, n_experts = 0, n_used = 0, n_slots = 0, most = 0, tiles[5] = {};
                for (const auto & layer : r.ids) {
                    if ((int) layer.second.size() < r.n_used*(int) tokens.size()) {
                        continue; // the last layer only has the columns that are read afterwards
                    }
                    const std::string name = "blk." + std::to_string(layer.first) + "." + kind + "_" + part + ".weight";
                    std::vector<float> map = read_floats(gguf.get(), argv[0], name);
                    if (map.empty() && strcmp(part, "lo") == 0) {
                        map.assign(n_expert, 0.0f); // one stack for all experts
                    }
                    if (map.empty()) {
                        continue;
                    }
                    std::map<int32_t, int64_t> columns;
                    for (int32_t id : layer.second) {
                        GGML_ASSERT(id >= 0 && id < (int32_t) map.size());
                        if (map[id] >= 0.0f) {
                            columns[id]++;
                        }
                    }
                    n_layers++;
                    n_experts += std::count_if(map.begin(), map.end(), [](float v) { return v >= 0.0f; });
                    n_used    += (int64_t) columns.size();
                    for (const auto & c : columns) {
                        n_slots += c.second;
                        most     = std::max(most, c.second);
                        for (int i = 0; i < 5; i++) {
                            tiles[i] += (c.second + widths[i] - 1)/widths[i];
                        }
                    }
                }
                if (n_layers == 0 || n_used == 0) {
                    continue;
                }
                printf("%-22s %8" PRId64 " %8.1f %8.1f %8.1f %8.1f %8" PRId64 "  ", (std::string(kind) + "_" + part).c_str(), n_layers,
                        (double) n_experts/n_layers, (double) n_used/n_layers, (double) n_slots/n_layers, (double) n_slots/n_used, most);
                for (int i = 0; i < 5; i++) {
                    printf(" %7.1f %3.0f%%", (double) tiles[i]/n_layers, 100.0*n_slots/(tiles[i]*widths[i]));
                }
                printf("\n");
            }
        }
    }
}

// a small model of random weights with the types, the rotations and the two stacks of experts of T-Qwen4
struct writer {
    ggml_context_ptr ctx;
    gguf_context_ptr gguf { gguf_init_empty() };
    std::mt19937     rng { 7 };

    writer() {
        ggml_init_params params = { (size_t) 2 << 30, nullptr, false };
        ctx.reset(ggml_init(params));
    }

    ggml_tensor * add(const std::string & name, ggml_type type, std::vector<int64_t> ne, float mean, float stdev) {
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
        return t;
    }

    // a weight that keeps the length of a vector
    void matrix(const std::string & name, ggml_type type, std::vector<int64_t> ne) {
        add(name + ".weight", type, ne, 0.0f, 1.0f/std::sqrt((float) ne[0]));
    }

    // experts in two stacks: "hi" of the n in the second one, with the row of each expert in either
    void experts(const std::string & blk, const std::vector<std::string> & kinds, const std::string & map, int64_t n_k, int64_t n_m, int n, int hi) {
        for (const std::string & kind : kinds) {
            matrix(blk + "ffn_" + kind + "_exps", GGML_TYPE_T3_2, { n_k, n_m, n - hi });
            if (hi > 0) {
                matrix(blk + "ffn_" + kind + "_exps_hi", GGML_TYPE_P5_1, { n_k, n_m, hi });
            }
        }
        if (hi == 0) {
            return;
        }
        std::vector<bool> is_hi(n, false);
        std::fill(is_hi.begin(), is_hi.begin() + hi, true);
        std::shuffle(is_hi.begin(), is_hi.end(), rng);
        for (bool second : { false, true }) {
            ggml_tensor * t = add(blk + map + (second ? "_hi" : "_lo") + ".weight", GGML_TYPE_F32, { 1, n }, 0.0f, 0.0f);
            for (int i = 0, row = 0; i < n; i++) {
                ((float *) t->data)[i] = is_hi[i] == second ? (float) row++ : -1.0f;
            }
        }
    }
};

static void write(const char * path, const char * path_second) {
    const int n_embd = 512, n_layer = 8, n_vocab = 2048, n_hi = 384, n_expert = 32, n_ff = 512, hc = 4, rank = 256;
    const int n_state = 128, n_key = 4, n_value = 8, n_heads = 16, d_head = n_embd/n_heads, n_rows = 1024;
    const char * arch = "qwen4exp";
    writer w;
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
    u32("expert_used_count", 8);
    u32("expert_feed_forward_length", n_ff);
    u32("expert_shared_feed_forward_length", n_ff);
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
    for (int h = 0; h < n_heads; h++) {
        offsets.push_back((uint64_t) h*n_rows);
        sizes.push_back(n_rows);
    }
    gguf_set_arr_data(g, key("rope.dimension_sections").c_str(), GGUF_TYPE_INT32, sections, 4);
    gguf_set_arr_data(g, key("ple.layers").c_str(), GGUF_TYPE_UINT32, ple_layers, 1);
    gguf_set_arr_data(g, key("ple.layer_multipliers").c_str(), GGUF_TYPE_UINT64, multipliers, 3);
    gguf_set_arr_data(g, key("ple.head_offsets").c_str(), GGUF_TYPE_UINT64, offsets.data(), offsets.size());
    gguf_set_arr_data(g, key("ple.head_vocab_sizes").c_str(), GGUF_TYPE_UINT64, sizes.data(), sizes.size());
    std::vector<uint32_t> ratios;
    for (int il = 0; il < n_layer; il++) {
        ratios.push_back((il + 1) % 4 == 0 ? 4 : 0);
    }
    gguf_set_arr_data(g, key("attention.compress_ratios").c_str(), GGUF_TYPE_UINT32, ratios.data(), ratios.size());

    const ggml_type U = GGML_TYPE_U27_1;
    std::vector<std::string> rotated;
    std::vector<uint32_t>    blocks;
    const auto rotate = [&](const std::string & name, uint32_t block) {
        rotated.push_back(name + ".weight");
        blocks.push_back(block);
    };
    w.matrix("token_embd", U, { n_embd, n_vocab });
    w.add("output_hc_norm.weight", GGML_TYPE_F32, { n_embd*hc }, 1.0f, 0.1f);
    w.matrix("output_hc_down", U, { n_embd*hc, rank });
    w.matrix("output_hc_up", U, { rank, n_embd*hc });
    rotate("output_hc_up", 256);
    w.matrix("output_hi", GGML_TYPE_U81_1, { n_embd, n_hi });
    w.matrix("output_lo", U, { n_embd, n_vocab - n_hi });
    {
        const int64_t n = n_vocab;
        ggml_tensor * t = ggml_new_tensor(w.ctx.get(), GGML_TYPE_I32, 1, &n);
        ggml_set_name(t, "output_inv_perm");
        int32_t * row = (int32_t *) t->data;
        for (int i = 0; i < n_vocab; i++) {
            row[i] = i;
        }
        std::shuffle(row, row + n_vocab, w.rng);
        gguf_add_tensor(g, t);
    }
    for (int il = 0; il < n_layer; il++) {
        const std::string blk = "blk." + std::to_string(il) + ".";
        const auto norm = [&](const char * name, int64_t n) { w.add(blk + name + ".weight", GGML_TYPE_F32, { n }, 1.0f, 0.1f); };
        for (const char * part : { "hc_attn", "hc_ffn" }) {
            const std::string name = part;
            norm((name + "_norm").c_str(), n_embd*hc);
            w.matrix(blk + name + "_down_inject", U, { n_embd*hc, rank + hc });
            w.matrix(blk + name + "_up", U, { rank, n_embd*hc });
            rotate(blk + name + "_up", 256);
        }
        if ((il + 1) % 4 == 0) {
            const std::vector<std::pair<const char *, std::pair<int64_t, int64_t>>> weights = {
                { "attn_q", { n_embd, 4*256*2 } }, { "attn_k", { n_embd, 2*256 } }, { "attn_v", { n_embd, 2*256 } }, { "attn_output", { 4*256, n_embd } },
                { "indexer.q_proj", { n_embd, 4*128 } }, { "indexer.k_proj", { n_embd, 128 } },
            };
            for (const auto & weight : weights) {
                w.matrix(blk + weight.first, U, { weight.second.first, weight.second.second });
                rotate(blk + weight.first, (uint32_t) weight.second.first);
            }
            norm("attn_q_norm", 256);
            norm("attn_k_norm", 256);
            norm("indexer.q_norm", 128);
            norm("indexer.k_norm", 128);
        } else {
            const int d_key = n_state*n_key, d_value = n_state*n_value;
            w.matrix(blk + "attn_qkv_gate", U, { n_embd, 2*d_key + 2*d_value });
            rotate(blk + "attn_qkv_gate", n_embd);
            w.add(blk + "ssm_conv1d.weight", GGML_TYPE_F32, { 4, 2*d_key + d_value }, 0.25f, 0.2f);
            w.add(blk + "ssm_dt.bias", GGML_TYPE_F32, { n_value }, 0.0f, 0.1f);
            w.add(blk + "ssm_a", GGML_TYPE_F32, { n_value }, -1.0f, 0.1f); // below zero: the state decays
            w.matrix(blk + "ssm_beta_alpha", U, { n_embd, 2*n_value });
            rotate(blk + "ssm_beta_alpha", n_embd);
            norm("ssm_norm", n_state);
            w.matrix(blk + "ssm_out", U, { d_value, n_embd });
            rotate(blk + "ssm_out", 1024);
        }
        if (il == 1) {
            w.matrix(blk + "ple_key", U, { n_embd, n_embd*hc });
            w.matrix(blk + "ple_value", U, { n_embd, n_embd });
            norm("ple_norm_key", n_embd*hc);
            norm("ple_norm_query", n_embd*hc);
            norm("ple_norm_conv", n_embd*hc);
            w.add(blk + "ple_conv1d.weight", GGML_TYPE_BF16, { 4, n_embd*hc }, 0.25f, 0.2f);
        }
        w.matrix(blk + "ffn_gate_inp", GGML_TYPE_F16, { n_embd, n_expert });
        w.add(blk + "ffn_gate_inp_shexp.weight", GGML_TYPE_F32, { n_embd }, 0.0f, 1.0f/std::sqrt((float) n_embd));
        for (const char * kind : { "gate", "up" }) {
            w.matrix(blk + "ffn_" + kind + "_shexp", U, { n_embd, n_ff });
        }
        w.matrix(blk + "ffn_down_shexp", U, { n_ff, n_embd });
        // the second stack has none, one or several experts
        const int hi = il % 3 == 2 ? 0 : il == 3 ? 1 : 4;
        w.experts(blk, { "gate", "up" }, "ffn_gu_map", n_embd, n_ff, n_expert, hi);
        w.experts(blk, { "down" }, "ffn_down_map", n_ff, n_embd, n_expert, 12);
        for (const char * kind : { "gate", "up", "down" }) {
            rotate(blk + "ffn_" + kind + "_shexp", 0);
            rotate(blk + "ffn_" + kind + "_exps", 0);
            if (hi > 0 || strcmp(kind, "down") == 0) {
                rotate(blk + "ffn_" + kind + "_exps_hi", 0);
            }
        }
    }
    const int32_t widths[] = { 256, 512, 1024 };
    std::vector<int32_t> signs;
    for (int32_t width : widths) {
        for (int i = 0; i < width; i++) {
            signs.push_back(w.rng() & 1 ? 1 : -1);
        }
    }
    std::vector<const char *> names;
    for (const std::string & name : rotated) {
        names.push_back(name.c_str());
    }
    gguf_set_val_u32 (g, "prism.hadamard.version", 3);
    gguf_set_val_u32 (g, "prism.hadamard.block_size", 512);
    gguf_set_val_str (g, "prism.hadamard.transform", "normalized-sylvester-walsh-hadamard");
    gguf_set_val_str (g, "prism.hadamard.axis", "input-last-dimension");
    gguf_set_val_str (g, "prism.hadamard.sign_mode", "explicit");
    gguf_set_arr_data(g, "prism.hadamard.sign_widths", GGUF_TYPE_INT32, widths, 3);
    gguf_set_arr_data(g, "prism.hadamard.sign_values", GGUF_TYPE_INT32, signs.data(), signs.size());
    gguf_set_arr_str (g, "prism.hadamard.weight_names", names.data(), names.size());
    gguf_set_arr_data(g, "prism.hadamard.block_sizes", GGUF_TYPE_UINT32, blocks.data(), blocks.size());

    // the second file has the table of the n-grams
    writer second;
    second.add("per_layer_token_embd.weight", GGML_TYPE_Q8_0, { d_head, n_heads*n_rows }, 0.0f, 1.0f);
    const int n_tensors = (int) (gguf_get_n_tensors(g) + gguf_get_n_tensors(second.gguf.get()));
    int no = 0;
    for (gguf_context * file : { g, second.gguf.get() }) {
        gguf_set_val_u16(file, "split.no", (uint16_t) no++);
        gguf_set_val_u16(file, "split.count", 2);
        gguf_set_val_i32(file, "split.tensors.count", n_tensors);
    }
    GGML_ASSERT(gguf_write_to_file(g, path, false));
    GGML_ASSERT(gguf_write_to_file(second.gguf.get(), path_second, false));
}

int main(int argc, char ** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "write" && argc == 4) {
        write(argv[2], argv[3]);
        return 0;
    }
    if (argc < 3 || (mode != "speed" && mode != "experts" && (argc < 4 || (mode != "save" && mode != "compare")))) {
        fprintf(stderr, "usage: %s write <model> <second file>\n       %s save|compare <reference> <model> [<second file>]\n"
                        "       %s speed|experts <model> [<second file>]\n", argv[0], argv[0], argv[0]);
        return 1;
    }
    llama_log_set(log_important, nullptr);
    ggml_backend_load_all();
    if (mode == "save") {
        save(argv[2], argc - 3, argv + 3);
        return 0;
    }
    if (mode == "speed") {
        speed(argc - 2, argv + 2);
        return 0;
    }
    if (mode == "experts") {
        experts(argc - 2, argv + 2);
        return 0;
    }
    return compare(argv[2], argc - 3, argv + 3);
}
