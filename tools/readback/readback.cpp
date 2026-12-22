// llama-readback: a model's reading of given token ids, position by position, as a read-back file (the likeliest
// tokens of every position with their log-probabilities, for comparing two engines on the same ids), and the token
// ids of prompts as the model's chat template and tokenizer make them.
//
//   llama-readback -m MODEL --readback IN.json -o OUT.json [--top 20] [-ub N] [-ngl N] ...
//       IN is {"prompts": [{"id", "ids", ...}, ...]} (a read-back: only "id" and "ids" are read). Each sequence is
//       evaluated alone, from an empty memory, with the logits of every position; OUT is
//       {"prompts": [{"id", "ids", "top"}]} in IN's order, top[0] null and top[i] the `top` likeliest tokens of
//       position i (given ids[0..i-1]) as [id, log-probability], the likeliest first, ties by id.
//   llama-readback -m MODEL --tokenize PROMPTS.json -o OUT.json
//       PROMPTS is {"prompts": [...]} or a recipe with "original_reference": {"prompts": [...]}; each prompt is
//       {"id", "text"} (tokenized with the BOS, special tokens not parsed) or {"id", "messages"} (rendered by the
//       GGUF's chat template with the generation prompt; template text parsed for special tokens, message text
//       not). OUT is {"prompts": [{"id", "ids"}]}.
//   llama-readback -m MODEL --answer PROMPTS.json -o OUT.json [-n 128] [common options]
//       each prompt's ids as --tokenize makes them, then up to -n tokens written greedily after them; OUT is
//       {"prompts": [{"id", "ids", "answer_ids", "answer"}]}.
//   --mtp N (with --readback, a model with a draft layer): after each prompt's reading, the draft context reads every
//       position as draft-mtp's catch-up does (ids[i+1] with the target's hidden state of position i), then N draft
//       steps from the end of the prompt, each with the hidden state of the step before (the first with the target's
//       last), of the prompt's "chain" ids (N of them; the drafted tokens, given so that both engines draft the same).
//       Each prompt's entry in OUT gets "draft_top": for the catch-up's positions then the steps, the likeliest
//       token of the draft and its log-probability. With --dump, the draft context's tensors go to
//       DIR/<prompt>.prefill and DIR/<prompt>.step<k>.

#include "arg.h"
#include "chat.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include <nlohmann/json.hpp>

#include "ggml-backend.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

// --dump DIR: every named graph tensor whose name (without the layer suffix) is in --dump-names is written as
// DIR/<prompt>/<name>.bin: four int64 ne, then the values as float32, ne[0] fastest
struct dump_state {
    std::string dir;
    std::vector<std::string> names;
    std::vector<uint8_t> buf;
};

static bool dump_wanted(const dump_state & st, const char * name) {
    std::string n = name;
    const size_t dash = n.rfind('-');
    const std::string base = dash == std::string::npos ? n : n.substr(0, dash);
    for (const auto & w : st.names) {
        if (w == n || w == base) {
            return true;
        }
    }
    return false;
}

static bool dump_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = (dump_state *) user_data;
    if (st->dir.empty() || !dump_wanted(*st, t->name)) {
        return !ask;
    }
    if (ask) {
        return true;
    }
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_I32) {
        return true;
    }
    const size_t nbytes = ggml_nbytes(t);
    st->buf.resize(nbytes);
    ggml_backend_tensor_get(t, st->buf.data(), 0, nbytes);
    std::vector<float> out;
    out.reserve(ggml_nelements(t));
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                    const size_t off = i0*t->nb[0] + i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3];
                    if (t->type == GGML_TYPE_F32) {
                        float v;
                        memcpy(&v, st->buf.data() + off, sizeof(v));
                        out.push_back(v);
                    } else {
                        int32_t v;
                        memcpy(&v, st->buf.data() + off, sizeof(v));
                        out.push_back((float) v);
                    }
                }
            }
        }
    }
    std::ofstream f(st->dir + "/" + t->name + ".bin", std::ios::binary);
    const int64_t ne[4] = { t->ne[0], t->ne[1], t->ne[2], t->ne[3] };
    f.write((const char *) ne, sizeof(ne));
    f.write((const char *) out.data(), out.size()*sizeof(float));
    return true;
}

static json read_json(const std::string & path) {
    std::ifstream f(path);
    if (!f) {
        throw std::runtime_error("cannot open " + path);
    }
    return json::parse(f);
}

static void write_json(const std::string & path, const json & j) {
    std::ofstream f(path);
    if (!f) {
        throw std::runtime_error("cannot write " + path);
    }
    // a written answer can end inside a character: such bytes are replaced, not refused
    f << j.dump(-1, ' ', false, json::error_handler_t::replace);
}

static json prompts_of(const json & j) {
    if (j.contains("prompts")) {
        return j.at("prompts");
    }
    return j.at("original_reference").at("prompts");
}

static std::vector<llama_token> ids_of_prompt(const llama_vocab * ctx, const common_chat_templates * tmpls, const json & p) {
    if (p.contains("text")) {
        return common_tokenize(ctx, p.at("text").get<std::string>(), true, false);
    }
    common_chat_templates_inputs inputs;
    for (const auto & m : p.at("messages")) {
        common_chat_msg msg;
        msg.role    = m.at("role").get<std::string>();
        msg.content = m.at("content").get<std::string>();
        inputs.messages.push_back(msg);
    }
    inputs.add_generation_prompt = true;
    inputs.use_jinja             = true;
    const auto params = common_chat_templates_apply(tmpls, inputs);
    // as the server does: the chat layer leaves the BOS to the tokenizer when the vocabulary adds one
    std::vector<llama_token> ids;
    for (size_t i = 0; i < params.prompt.parts.size(); ++i) {
        const auto & part = params.prompt.parts[i];
        const auto t = common_tokenize(ctx, part.text, i == 0, !part.is_input);
        ids.insert(ids.end(), t.begin(), t.end());
    }
    return ids;
}

int main(int argc, char ** argv) {
    common_params params;
    std::string in_readback;
    std::string in_tokenize;
    std::string in_answer;
    std::string out_path;
    int top = 20;
    int n_mtp = 0;
    dump_state dump;

    // the tool's own arguments, taken out before the common parser sees the rest
    std::vector<char *> rest = { argv[0] };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--readback" && i + 1 < argc) {
            in_readback = argv[++i];
        } else if (a == "--tokenize" && i + 1 < argc) {
            in_tokenize = argv[++i];
        } else if (a == "--answer" && i + 1 < argc) {
            in_answer = argv[++i];
        } else if ((a == "-o" || a == "--out") && i + 1 < argc) {
            out_path = argv[++i];
        } else if (a == "--top" && i + 1 < argc) {
            top = std::stoi(argv[++i]);
        } else if (a == "--mtp" && i + 1 < argc) {
            n_mtp = std::stoi(argv[++i]);
        } else if (a == "--dump" && i + 1 < argc) {
            dump.dir = argv[++i];
        } else if (a == "--dump-names" && i + 1 < argc) {
            std::string list = argv[++i];
            size_t at = 0;
            while (at <= list.size()) {
                const size_t comma = list.find(',', at);
                const std::string one = list.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
                if (!one.empty()) {
                    dump.names.push_back(one);
                }
                if (comma == std::string::npos) {
                    break;
                }
                at = comma + 1;
            }
        } else {
            rest.push_back(argv[i]);
        }
    }
    if (((int) !in_readback.empty() + (int) !in_tokenize.empty() + (int) !in_answer.empty()) != 1 || out_path.empty()) {
        fprintf(stderr, "usage: %s -m MODEL (--readback IN.json | --tokenize PROMPTS.json | --answer PROMPTS.json) -o OUT.json [--top N] [-n N] [common options]\n", argv[0]);
        return 2;
    }

    if (!common_params_parse((int) rest.size(), rest.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 2;
    }

    common_init();
    llama_backend_init();
    llama_numa_init(params.numa);

    json in = read_json(!in_readback.empty() ? in_readback : (!in_tokenize.empty() ? in_tokenize : in_answer));
    const json prompts = prompts_of(in);

    if (!in_readback.empty()) {
        // the whole sequence must fit one context; the batch the readback is evaluated in is -ub
        size_t longest = 0;
        for (const auto & p : prompts) {
            longest = std::max(longest, p.at("ids").size());
        }
        params.n_ctx   = std::max<int>(params.n_ctx, (int) longest + 16);
        params.n_batch = std::max<int>(params.n_batch, (int) longest);
        params.n_parallel = 1;
    }

    if (!in_tokenize.empty()) {
        // the vocabulary and the chat template are enough
        llama_model_params mparams = llama_model_default_params();
        mparams.vocab_only = true;
        llama_model * model = llama_model_load_from_file(params.model.path.c_str(), mparams);
        if (model == nullptr) {
            LOG_ERR("%s: failed to load the vocabulary\n", __func__);
            return 1;
        }
        common_chat_templates_ptr tmpls = common_chat_templates_init(model, params.chat_template);
        json out_ids = json::array();
        for (const auto & p : prompts) {
            const auto ids = ids_of_prompt(llama_model_get_vocab(model), tmpls.get(), p);
            LOG_INF("%s: %zu ids\n", p.at("id").get<std::string>().c_str(), ids.size());
            out_ids.push_back({ { "id", p.at("id") }, { "ids", ids } });
        }
        write_json(out_path, { { "prompts", out_ids } });
        llama_model_free(model);
        return 0;
    }

    const std::string dump_root = dump.dir;
    if (!dump_root.empty()) {
        params.cb_eval           = dump_cb;
        params.cb_eval_user_data = &dump;
        params.warmup            = false;
    }
    if (n_mtp > 0) {
        if (in_readback.empty()) {
            LOG_ERR("%s: --mtp goes with --readback\n", __func__);
            return 2;
        }
        params.load_mtp = true;
    }

    common_init_result_ptr init = common_init_from_params(params);
    llama_model   * model = init->model();
    llama_context * ctx   = init->context();
    if (model == nullptr || ctx == nullptr) {
        LOG_ERR("%s: failed to load the model\n", __func__);
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    json out_prompts = json::array();

    llama_memory_t mem = llama_get_memory(ctx);

    if (!in_answer.empty()) {
        common_chat_templates_ptr tmpls = common_chat_templates_init(model, params.chat_template);
        const int n_write = params.n_predict > 0 ? params.n_predict : 128;
        for (const auto & p : prompts) {
            const std::string id = p.at("id").get<std::string>();
            const auto ids = ids_of_prompt(vocab, tmpls.get(), p);
            llama_memory_clear(mem, true);
            // the prompt in pieces of the context's batch, the last position's logits kept
            common_batch batch(ctx);
            for (size_t i = 0; i < ids.size(); ++i) {
                batch.add(ids[i], (llama_pos) i, 0, i + 1 == ids.size());
            }
            const int32_t n_batch = (int32_t) llama_n_batch(ctx);
            for (int32_t off = 0; off < (int32_t) ids.size(); off += n_batch) {
                const int32_t n = std::min<int32_t>(n_batch, (int32_t) ids.size() - off);
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get_sub_batch(off, n)) != 0) {
                    LOG_ERR("%s: decoding the prompt failed\n", id.c_str());
                    return 1;
                }
            }
            std::vector<llama_token> written;
            std::string text;
            for (int k = 0; k < n_write; ++k) {
                const float * logits = llama_get_logits_ith(ctx, -1);
                const llama_token t = (llama_token) (std::max_element(logits, logits + n_vocab) - logits);
                written.push_back(t);
                if (llama_vocab_is_eog(vocab, t)) {
                    break;
                }
                text += common_token_to_piece(ctx, t, true);
                common_batch next(ctx);
                next.add(t, (llama_pos) (ids.size() + k), 0, true);
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, next.get()) != 0) {
                    LOG_ERR("%s: decoding the answer failed\n", id.c_str());
                    return 1;
                }
            }
            LOG_INF("%s: %zu ids, %zu written: %s\n", id.c_str(), ids.size(), written.size(), text.c_str());
            out_prompts.push_back({ { "id", id }, { "ids", ids }, { "answer_ids", written }, { "answer", text } });
        }
        write_json(out_path, { { "prompts", out_prompts } });
        return 0;
    }
    const int n_ubatch = (int) llama_n_ubatch(ctx);
    double sum_own = 0.0;
    size_t n_own = 0;

    // the draft context on the same weights, as draft-mtp makes it
    llama_context_ptr ctx_mtp;
    const int n_embd = llama_model_n_embd_out(model);
    if (n_mtp > 0) {
        if (llama_model_n_layer_nextn(model) == 0) {
            LOG_ERR("%s: --mtp: the model has no draft layer\n", __func__);
            return 1;
        }
        llama_context_params cparams = common_context_params_to_llama(params);
        cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        cparams.n_rs_seq = 0;
        ctx_mtp.reset(llama_init_from_model(model, cparams));
        if (!ctx_mtp) {
            LOG_ERR("%s: failed to create the draft context\n", __func__);
            return 1;
        }
        llama_set_embeddings_nextn(ctx, true, /*masked*/ false);
        llama_set_embeddings_nextn(ctx_mtp.get(), true, /*masked*/ true);
    }

    // the likeliest token of a row of logits and its log-probability
    const auto best_of = [n_vocab](const float * logits) -> json {
        const int t = (int) (std::max_element(logits, logits + n_vocab) - logits);
        double sum = 0.0;
        for (int v = 0; v < n_vocab; ++v) {
            sum += std::exp((double) logits[v] - (double) logits[t]);
        }
        return json::array({ t, -std::log(sum) });
    };

    for (const auto & p : prompts) {
        const std::string id = p.at("id").get<std::string>();
        const std::vector<llama_token> ids = p.at("ids").get<std::vector<llama_token>>();
        const int n = (int) ids.size();
        for (llama_token t : ids) {
            if (t < 0 || t >= n_vocab) {
                LOG_ERR("%s: token %d out of the vocabulary\n", id.c_str(), t);
                return 1;
            }
        }

        llama_memory_clear(mem, true);
        if (!dump_root.empty()) {
            dump.dir = dump_root + "/" + id;
            std::filesystem::create_directories(dump.dir);
        }

        // all the positions in one decode call: the context splits it into ubatches of -ub
        common_batch batch(ctx);
        for (int i = 0; i < n; ++i) {
            batch.add(ids[i], i, 0, true);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            LOG_ERR("%s: decoding failed\n", id.c_str());
            return 1;
        }

        json tops = json::array();
        tops.push_back(nullptr);
        double own = 0.0;
        std::vector<std::pair<double, int>> lp(n_vocab);
        for (int i = 1; i < n; ++i) {
            const float * logits = llama_get_logits_ith(ctx, i - 1);
            double mx = -INFINITY;
            for (int t = 0; t < n_vocab; ++t) {
                mx = std::max(mx, (double) logits[t]);
            }
            double sum = 0.0;
            for (int t = 0; t < n_vocab; ++t) {
                sum += std::exp((double) logits[t] - mx);
            }
            const double lse = mx + std::log(sum);
            for (int t = 0; t < n_vocab; ++t) {
                lp[t] = { (double) logits[t] - lse, t };
            }
            own += lp[ids[i]].first;
            std::partial_sort(lp.begin(), lp.begin() + top, lp.end(), [](const auto & a, const auto & b) {
                return a.first > b.first || (a.first == b.first && a.second < b.second);
            });
            json row = json::array();
            for (int r = 0; r < top; ++r) {
                row.push_back({ lp[r].second, lp[r].first });
            }
            tops.push_back(row);
        }
        sum_own += own;
        n_own   += n - 1;
        LOG_INF("%s: %d positions, mean log-probability of the next id %.4f (ubatch %d)\n",
                id.c_str(), n - 1, own / std::max(1, n - 1), n_ubatch);

        json entry = { { "id", id }, { "ids", ids }, { "top", tops } };

        if (n_mtp > 0) {
            const std::vector<llama_token> chain = p.value("chain", std::vector<llama_token>());
            if ((int) chain.size() < n_mtp) {
                LOG_ERR("%s: --mtp %d needs %d chain ids, the prompt has %zu\n", id.c_str(), n_mtp, n_mtp, chain.size());
                return 1;
            }
            // the target's hidden states, before the draft context runs
            std::vector<float> h((size_t) n * n_embd);
            for (int i = 0; i < n; ++i) {
                const float * row = llama_get_embeddings_nextn_ith(ctx, i);
                if (row == nullptr) {
                    LOG_ERR("%s: no hidden state for the draft layer at %d\n", id.c_str(), i);
                    return 1;
                }
                std::memcpy(h.data() + (size_t) i * n_embd, row, (size_t) n_embd * sizeof(float));
            }

            llama_memory_clear(llama_get_memory(ctx_mtp.get()), true);
            json draft_top = json::array();

            // the catch-up: ids[i+1] at its position with the hidden state of position i
            if (!dump_root.empty()) {
                dump.dir = dump_root + "/" + id + ".prefill";
                std::filesystem::create_directories(dump.dir);
            }
            common_batch bm(ctx_mtp.get());
            for (int i = 0; i + 1 < n; ++i) {
                const int32_t idx = bm.add(ids[i + 1], i + 1, 0, true);
                bm.set_embd_state(idx, { h.data() + (size_t) i * n_embd, 1, (size_t) n_embd });
            }
            if (llama_process(ctx_mtp.get(), LLAMA_PROCESS_TYPE_DECODE, bm.get()) != 0) {
                LOG_ERR("%s: the draft context's catch-up failed\n", id.c_str());
                return 1;
            }
            for (int i = 0; i + 1 < n; ++i) {
                draft_top.push_back(best_of(llama_get_logits_ith(ctx_mtp.get(), i)));
            }

            // the draft steps: each reads the hidden state the step before wrote
            std::vector<float> h_prev(h.end() - n_embd, h.end());
            for (int k = 0; k < n_mtp; ++k) {
                if (!dump_root.empty()) {
                    dump.dir = dump_root + "/" + id + ".step" + std::to_string(k + 1);
                    std::filesystem::create_directories(dump.dir);
                }
                common_batch bs(ctx_mtp.get());
                const int32_t idx = bs.add(chain[k], n + k, 0, true);
                bs.set_embd_state(idx, { h_prev.data(), 1, (size_t) n_embd });
                if (llama_process(ctx_mtp.get(), LLAMA_PROCESS_TYPE_DECODE, bs.get()) != 0) {
                    LOG_ERR("%s: draft step %d failed\n", id.c_str(), k + 1);
                    return 1;
                }
                draft_top.push_back(best_of(llama_get_logits_ith(ctx_mtp.get(), 0)));
                const float * row = llama_get_embeddings_nextn_ith(ctx_mtp.get(), 0);
                if (row == nullptr) {
                    LOG_ERR("%s: draft step %d wrote no hidden state\n", id.c_str(), k + 1);
                    return 1;
                }
                h_prev.assign(row, row + n_embd);
            }
            LOG_INF("%s: draft layer, %d catch-up positions and %d steps\n", id.c_str(), n - 1, n_mtp);
            entry["draft_top"] = draft_top;
        }

        out_prompts.push_back(entry);
    }

    LOG_INF("all: %zu positions, mean log-probability of the next id %.4f\n", n_own, sum_own / std::max<size_t>(1, n_own));
    write_json(out_path, { { "prompts", out_prompts } });

    return 0;
}
