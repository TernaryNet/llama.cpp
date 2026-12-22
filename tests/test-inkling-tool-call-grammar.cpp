// Inkling 2 with tools and tool_choice "auto": the piece after a message header must be sampled under the tool grammar.
//
// The model wrote <|message_model|> and then "create", the start of a tool the request does not offer. With the lazy
// grammar the trigger needs the character after the header, so "create" was sampled with no constraint and the replay
// into a grammar that only knows the offered tool emptied it: "Unexpected empty grammar stack after accepting piece".
//
// No model file: a vocabulary with the Inkling control tokens and a tiny llama model with fixed small weights are made
// in memory. The request takes the server's own path: oaicompat_chat_params_parse, eval_llama_cmpl_schema,
// apply_chat_session and common_sampler_init; the output so far is accepted the way the server accepts sampled tokens,
// then the next token is sampled with a logit bias on "create" in place of the model's preference, and accepted.
//
// usage: test-inkling-tool-call-grammar [--request turn.json] [--template file.jinja] [--reasoning-format none]
//                                       [--add-tool NAME] [--accept-only] [--probe-reasoning] [--parse-unoffered]
//   --request          an OpenAI chat request, or a file with it under "request" (default: a built-in one)
//   --template         the chat template (default: models/templates/thinkingmachines-Inkling-2-Small.jinja)
//   --reasoning-format overrides the request's reasoning_format
//   --add-tool         also offer a copy of the first tool under this name
//   --accept-only      accept "create" directly instead of sampling it: this skips the mask, so it fails with the fix too
//   --probe-reasoning  also put a header followed by "create" inside the thinking block
//   --parse-unoffered  only print what the chat parser makes of a turn that calls create_draft, then exit
// exit: 0 = no exception, "create" masked unless an offered tool starts with it, and a call to the offered tool
//       parses; 1 = the grammar exception; 2 = another failure

#include "chat.h"
#include "common.h"
#include "llama-cpp.h"
#include "llama.h"
#include "sampling.h"

#include "../tools/server/server-common.h"
#include "../tools/server/server-schema.h"
#include "../tools/server/server-task.h"

#include "ggml-backend.h"
#include "gguf.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// the id of "create": any id above the byte and control tokens does
static const llama_token ID_CREATE = 67178;

static const char * SPECIALS[] = {
    "<|message_model|>",  "<|message_user|>",           "<|message_system|>",  "<|message_tool|>",
    "<|content_text|>",   "<|content_thinking|>",       "<|content_invoke_tool_json|>",
    "<|end_message|>",    "<|content_model_end_sampling|>", "<|content_image|>", "<|content_xml|>",
};

static const char * REASONING =
    "Need to submit. Make a draft first? There is create_draft from the earlier turn. Make the draft for the "
    "summary.";

static const char * BUILTIN_REQUEST = R"({
  "messages": [
    {"role": "system", "content": "Use the tools to look up records."},
    {"role": "user", "content": "Prepare the summary of the open records."},
    {"role": "assistant", "content": "", "reasoning_content": "Look up the records.",
     "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "search_records", "arguments": "{\"query\":\"open\"}"}}]},
    {"role": "tool", "tool_call_id": "call_1", "content": "{\"ok\":true,\"records\":[{\"id\":\"REC-101\"}]}"},
    {"role": "user", "content": "Submit the result using submit_result."}
  ],
  "tools": [{"type": "function", "function": {"name": "submit_result", "description": "Submit the final result.",
    "parameters": {"type": "object", "properties": {"summary": {"type": "string"}, "record_ids": {"type": "array", "items": {"type": "string"}}},
                   "required": ["summary", "record_ids"], "additionalProperties": false}}}],
  "tool_choice": "auto", "seed": 1234, "temperature": 0.6, "top_p": 1.0, "top_k": 0, "min_p": 0,
  "reasoning_effort": "low", "reasoning_format": "deepseek", "reasoning_budget_tokens": -1,
  "chat_template_kwargs": {"enable_thinking": true}
})";

static std::string read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("cannot read " + path);
    }
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// GPT-2 byte-level text of a byte
static std::string byte_text(int b) {
    int cp = b;
    const bool printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
    if (!printable) {
        int n = 0;
        for (int x = 0; x < b; x++) {
            const bool p = (x >= 0x21 && x <= 0x7E) || (x >= 0xA1 && x <= 0xAC) || (x >= 0xAE && x <= 0xFF);
            n += p ? 0 : 1;
        }
        cp = 256 + n;
    }
    std::string s;
    if (cp < 0x80) {
        s += (char) cp;
    } else {
        s += (char) (0xC0 | (cp >> 6));
        s += (char) (0x80 | (cp & 0x3F));
    }
    return s;
}

// small deterministic weights (all-zero weights give NaN logits), norms at 1; the logits only need to be finite
static void fill_tensor(struct ggml_tensor * tensor, void * /*userdata*/) {
    GGML_ASSERT(tensor->type == GGML_TYPE_F32);
    std::vector<float> v(ggml_nelements(tensor));
    const bool norm = strstr(tensor->name, "norm") != nullptr;
    uint32_t   x    = 12345;
    for (auto & f : v) {
        x = x * 1664525u + 1013904223u;
        f = norm ? 1.0f : ((float) (x >> 8) / (float) (1u << 24) - 0.5f) * 0.04f;
    }
    ggml_backend_tensor_set(tensor, v.data(), 0, ggml_nbytes(tensor));
}

// the Inkling 2 tokenizer settings (gpt2 model, inkling2 pre-tokenizer) with the control tokens, and a 1-layer llama
static llama_model * make_model(const std::string & chat_template, llama_token & id_first_special) {
    std::vector<std::string> tokens;
    std::vector<int32_t>     types;
    for (int b = 0; b < 256; b++) {
        tokens.push_back(byte_text(b));
        types.push_back(LLAMA_TOKEN_TYPE_NORMAL);
    }
    while ((llama_token) tokens.size() < ID_CREATE) {
        tokens.push_back("filler" + std::to_string(tokens.size()));
        types.push_back(LLAMA_TOKEN_TYPE_NORMAL);
    }
    tokens.push_back("create");
    types.push_back(LLAMA_TOKEN_TYPE_NORMAL);
    id_first_special = (llama_token) tokens.size();
    for (const char * s : SPECIALS) {
        tokens.push_back(s);
        types.push_back(LLAMA_TOKEN_TYPE_CONTROL);
    }
    const llama_token id_eos = id_first_special + 8;

    std::vector<const char *> tokens_c;
    for (const auto & t : tokens) {
        tokens_c.push_back(t.c_str());
    }
    const char * merges[] = { "c r" };

    gguf_context * meta = gguf_init_empty();
    gguf_set_val_str(meta, "general.architecture", "llama");
    gguf_set_val_u32(meta, "llama.vocab_size", (uint32_t) tokens.size());
    gguf_set_val_u32(meta, "llama.context_length", 256);
    gguf_set_val_u32(meta, "llama.embedding_length", 32);
    gguf_set_val_u32(meta, "llama.block_count", 1);
    gguf_set_val_u32(meta, "llama.feed_forward_length", 64);
    gguf_set_val_u32(meta, "llama.attention.head_count", 1);
    gguf_set_val_u32(meta, "llama.attention.head_count_kv", 1);
    gguf_set_val_f32(meta, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_str(meta, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(meta, "tokenizer.ggml.pre", "inkling2");
    gguf_set_arr_str(meta, "tokenizer.ggml.tokens", tokens_c.data(), tokens_c.size());
    gguf_set_arr_data(meta, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_arr_str(meta, "tokenizer.ggml.merges", merges, 1);
    gguf_set_val_u32(meta, "tokenizer.ggml.eos_token_id", (uint32_t) id_eos);
    gguf_set_val_str(meta, "tokenizer.chat_template", chat_template.c_str());

    llama_model_params mparams = llama_model_default_params();
    llama_model * model = llama_model_init_from_user(meta, fill_tensor, nullptr, mparams);
    gguf_free(meta);
    if (!model) {
        throw std::runtime_error("failed to make the model");
    }
    return model;
}

static std::string escape(const std::string & s) {
    std::string r;
    for (char c : s) {
        if (c == '\n') {
            r += "\\n";
        } else {
            r += c;
        }
    }
    return r;
}

struct request_setup {
    task_params         params;
    common_chat_session session;
};

// the server's path from the request body to the task's sampling parameters
static request_setup setup_request(llama_model * model, json body, common_reasoning_format reasoning_format_cli) {
    const llama_vocab * vocab = llama_model_get_vocab(model);

    // llama-server --jinja --reasoning on --reasoning-format deepseek --reasoning-budget -1
    server_chat_params opt;
    opt.use_jinja                = true;
    opt.prefill_assistant        = true;
    opt.reasoning_format         = reasoning_format_cli;
    opt.tmpls                    = common_chat_templates_init(model, /* chat_template_override= */ "");
    opt.allow_image              = false;
    opt.allow_audio              = false;
    opt.allow_video              = false;
    opt.enable_thinking          = common_chat_templates_support_enable_thinking(opt.tmpls.get());
    opt.reasoning_budget         = -1;

    std::vector<raw_buffer> files;
    request_setup           res;
    json llama_params = oaicompat_chat_params_parse(vocab, body, opt, files, res.session);

    // --temp 0.6 --top-p 1.0 --top-k 0 --min-p 0 --presence-penalty 0 --repeat-penalty 1.0
    common_params params_base;
    params_base.use_jinja                        = true;
    params_base.reasoning_format                 = reasoning_format_cli;
    params_base.sampling.temp                    = 0.6f;
    params_base.sampling.top_p                   = 1.0f;
    params_base.sampling.top_k                   = 0;
    params_base.sampling.min_p                   = 0.0f;
    params_base.sampling.penalty_present         = 0.0f;
    params_base.sampling.penalty_repeat          = 1.0f;
    params_base.sampling.reasoning_budget_tokens = -1;

    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.params = server_schema::eval_llama_cmpl_schema(vocab, params_base, {}, llama_params);
    task.apply_chat_session(res.session);
    res.params = task.params;
    return res;
}

static void print_setup(const request_setup & rs) {
    const auto & s = rs.params.sampling;
    printf("chat format: %s, grammar: %s, lazy: %d, generation prompt: \"%s\"\n",
           common_chat_format_name(rs.session.format()), s.grammar.empty() ? "none" : "tool calls", s.grammar_lazy,
           escape(s.generation_prompt).c_str());
    static const char * TRIGGER_TYPES[] = { "token", "word", "pattern", "pattern_full" };
    for (const auto & t : s.grammar_triggers) {
        printf("trigger: %s \"%s\"\n", TRIGGER_TYPES[(int) t.type], t.value.c_str());
    }
    printf("reasoning budget: %d tokens, start tag %zu tokens, %zu end tags\n", s.reasoning_budget_tokens,
           s.reasoning_budget_start.size(), s.reasoning_budget_end.size());
    if (const char * path = getenv("REPRO_GRAMMAR_OUT")) {
        std::ofstream(path) << s.grammar.grammar;
    }
    // the start of the rules, enough to see where the grammar starts
    std::istringstream lines(s.grammar.grammar);
    std::string        line;
    int                n = 0;
    while (std::getline(lines, line) && n < 4) {
        if (line.rfind("root ", 0) == 0 || line.rfind("tool-calls ", 0) == 0 || line.rfind("tool-0 ", 0) == 0) {
            printf("grammar: %s\n", line.substr(0, 160).c_str());
            n++;
        }
    }
}

static int run(int argc, char ** argv) {
    std::string request_path;
    std::string template_path = "models/templates/thinkingmachines-Inkling-2-Small.jinja";
    std::string reasoning_format_override;
    std::string add_tool;
    bool        accept_only     = false;
    bool        probe_reasoning = false;
    bool        parse_unoffered = false;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--probe-reasoning") {
            probe_reasoning = true;
        } else if (a == "--parse-unoffered") {
            parse_unoffered = true;
        } else if (a == "--request" && i + 1 < argc) {
            request_path = argv[++i];
        } else if (a == "--template" && i + 1 < argc) {
            template_path = argv[++i];
        } else if (a == "--reasoning-format" && i + 1 < argc) {
            reasoning_format_override = argv[++i];
        } else if (a == "--add-tool" && i + 1 < argc) {
            add_tool = argv[++i];
        } else if (a == "--accept-only") {
            accept_only = true;
        } else {
            fprintf(stderr, "unknown argument: %s\n", a.c_str());
            return 2;
        }
    }

    json body = json::parse(request_path.empty() ? std::string(BUILTIN_REQUEST) : read_file(request_path));
    if (body.contains("request")) {
        body = body.at("request");
    }
    if (!reasoning_format_override.empty()) {
        body["reasoning_format"] = reasoning_format_override;
    }
    if (!add_tool.empty()) {
        json tool = body.at("tools").at(0);
        tool["function"]["name"] = add_tool;
        body["tools"].push_back(tool);
    }
    std::vector<std::string> tool_names;
    for (const auto & t : body.at("tools")) {
        tool_names.push_back(t.at("function").at("name").get<std::string>());
    }
    printf("request: %zu messages, tools offered: %s, tool_choice: %s, reasoning_format: %s\n",
           body.at("messages").size(), string_join(tool_names, ",").c_str(),
           json_value(body, "tool_choice", std::string("auto")).c_str(),
           json_value(body, "reasoning_format", std::string("")).c_str());

    llama_token id_first_special = 0;
    llama_model_ptr model(make_model(read_file(template_path), id_first_special));
    const llama_vocab * vocab = llama_model_get_vocab(model.get());

    request_setup rs = setup_request(model.get(), body, COMMON_REASONING_FORMAT_DEEPSEEK);
    print_setup(rs);

    // stands in for the model: its first choice after the second header is "create"
    rs.params.sampling.logit_bias.push_back({ ID_CREATE, 30.0f });

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = 256;
    cparams.n_batch   = 32;
    cparams.n_ubatch  = 32;
    cparams.n_threads = 2;
    cparams.no_perf   = true;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
    if (!ctx) {
        throw std::runtime_error("failed to make the context");
    }

    common_sampler * smpl = common_sampler_init(model.get(), rs.params.sampling);

    // what the model wrote before the failing piece: a thinking block, then the header of a new block
    // with --probe-reasoning the thinking block also has a header followed by "create", which would fire the trigger if
    // the grammar saw the thinking block
    const std::string reasoning = std::string(REASONING) + (probe_reasoning ? " Call <|message_model|>create_draft now." : "");
    const std::string so_far = std::string("<|message_model|><|content_thinking|>") + reasoning + "<|end_message|><|message_model|>";
    const auto tokens = common_tokenize(vocab, so_far, false, true);
    printf("output so far: %zu tokens, ends with \"...%s\"\n", tokens.size(), so_far.substr(so_far.size() - 60).c_str());

    // what the chat parser makes of the turn if the model went on with no grammar to a call of the tool it named
    if (parse_unoffered) {
        common_sampler_free(smpl);
        request_setup     rs2 = setup_request(model.get(), body, COMMON_REASONING_FORMAT_DEEPSEEK);
        const std::string out = so_far + "create_draft<|content_invoke_tool_json|>{\"name\":\"create_draft\",\"args\":{}}<|end_message|>";
        try {
            const auto & msg = rs2.session.finish(common_chat_input_tokenize(vocab, out));
            printf("unoffered call: parsed %zu tool call(s), content \"%s\", reasoning %zu chars\n", msg.tool_calls.size(), msg.content.c_str(), msg.reasoning_content.size());
        } catch (const std::exception & e) {
            printf("unoffered call: final parse exception: %s\n", e.what());
        }
        return 0;
    }

    int exit_code = 0;
    try {
        for (const auto t : tokens) {
            common_sampler_accept(smpl, t, true);
        }
        printf("accepted the %zu tokens of the output so far\n", tokens.size());

        llama_token id = ID_CREATE;
        if (!accept_only) {
            llama_batch_ext_ptr batch(llama_batch_ext_init(ctx.get()));
            const int32_t   idx    = llama_batch_ext_add_token(batch.get(), 0, tokens.back());
            const llama_pos pos[4] = { 0, 0, 0, 0 };
            llama_batch_ext_set_pos(batch.get(), idx, pos);
            llama_batch_ext_set_output_logits(batch.get(), idx, true);
            if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                throw std::runtime_error("decode failed");
            }
            id = common_sampler_sample(smpl, ctx.get(), 0);
            int n_allowed = 0;
            std::vector<std::string> allowed;
            const auto * cands = common_sampler_get_candidates(smpl, false);
            for (size_t i = 0; i < cands->size; i++) {
                if (cands->data[i].logit != -INFINITY) {
                    n_allowed++;
                    if (allowed.size() < 8) {
                        allowed.push_back("'" + common_token_to_piece(vocab, cands->data[i].id, true) + "'");
                    }
                }
            }
            printf("sampled after the header: %d '%s' (%d of %zu candidates left unmasked%s%s)\n", id,
                   common_token_to_piece(vocab, id, true).c_str(), n_allowed, cands->size,
                   n_allowed <= 8 ? ": " : "", n_allowed <= 8 ? string_join(allowed, " ").c_str() : "");
        }
        common_sampler_accept(smpl, id, true);
        printf("accepted '%s' with no exception\n", common_token_to_piece(vocab, id, true).c_str());
        bool offered = false;
        for (const auto & n : tool_names) {
            offered = offered || n.rfind("create", 0) == 0;
        }
        if (id == ID_CREATE && !offered) {
            printf("'create' was not masked although no offered tool starts with it\n");
            exit_code = 2;
        }
    } catch (const std::exception & e) {
        printf("got exception: %s\n", e.what());
        exit_code = 1;
    }
    common_sampler_free(smpl);
    if (exit_code != 0) {
        return exit_code;
    }

    // a call to the offered tool still passes the grammar and parses as a tool call
    {
        request_setup rs2 = setup_request(model.get(), body, COMMON_REASONING_FORMAT_DEEPSEEK);
        common_sampler * s2 = common_sampler_init(model.get(), rs2.params.sampling);
        const std::string name = tool_names.at(0);
        const std::string call = so_far + name + "<|content_invoke_tool_json|>{\"name\":\"" + name +
                                 "\",\"args\":{\"summary\":\"none\",\"record_ids\":[]}}<|end_message|><|content_model_end_sampling|>";
        try {
            for (const auto t : common_tokenize(vocab, call, false, true)) {
                common_sampler_accept(s2, t, true);
            }
        } catch (const std::exception & e) {
            printf("valid call: got exception: %s\n", e.what());
            common_sampler_free(s2);
            return 2;
        }
        common_sampler_free(s2);
        const std::string out = call.substr(0, call.size() - strlen("<|content_model_end_sampling|>"));
        const auto & msg = rs2.session.finish(common_chat_input_tokenize(vocab, out));
        printf("valid call: accepted, parsed %zu tool call(s)%s%s, reasoning %zu chars\n", msg.tool_calls.size(),
               msg.tool_calls.empty() ? "" : ": ", msg.tool_calls.empty() ? "" : msg.tool_calls[0].name.c_str(),
               msg.reasoning_content.size());
        if (msg.tool_calls.size() != 1 || msg.tool_calls[0].name != name) {
            return 2;
        }
    }
    return 0;
}

int main(int argc, char ** argv) {
    llama_backend_init();
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) {
            fputs(text, stderr);
        }
    }, nullptr);
    int rc = 2;
    try {
        rc = run(argc, argv);
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        rc = 2;
    }
    llama_backend_free();
    printf("exit %d\n", rc);
    return rc;
}
