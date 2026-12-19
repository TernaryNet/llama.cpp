// llama-block-dump: one decode of given token ids, with the named intermediates of the graph and the logits of every
// position written to files, so that two runs (two files of one model, two backends, two builds) can be compared block
// by block.
//
//   llama-block-dump -m MODEL --ids 1,17,9 | --n-ids N   --out DIR   [--names a,b,...]   [the common options: -ngl,
//                    --device, -t, -fa, -ctk, -ctv, -ub, ...]
//
// --n-ids N takes the ids 1, then (7919 i) % (n_vocab - 4) + 3 for i = 1 .. N-1. Every graph tensor whose name, or its
// name without the layer suffix ("-12"), is in --names (default: the blocks' outputs and the mixture's intermediates) and
// whose type is F32 or I32 (the experts' ids) is written as DIR/<name>.bin: four int64 ne, then the values as float32,
// ne[0] fastest; the logits
// as DIR/logits.bin, [n_ids, n_vocab] in the same form. All the ids go in one ubatch (-ub and -b are raised to them), so
// that each tensor is computed once.

#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include <clocale>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

struct dump_state {
    std::string dir;
    std::vector<std::string> names;
    std::vector<uint8_t> buf;
    int n_written = 0;
};

static bool dump_wanted(const dump_state & st, const char * name) {
    const std::string n = name;
    const size_t dash = n.rfind('-');
    const std::string base = dash == std::string::npos ? n : n.substr(0, dash);
    for (const auto & w : st.names) {
        if (w == n || w == base) {
            return true;
        }
    }
    return false;
}

static void write_f32(const std::string & path, const int64_t ne[4], const float * data, size_t n) {
    std::ofstream f(path, std::ios::binary);
    f.write((const char *) ne, 4*sizeof(int64_t));
    f.write((const char *) data, n*sizeof(float));
}

static bool dump_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = (dump_state *) user_data;
    if (!dump_wanted(*st, t->name)) {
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
    const int64_t ne[4] = { t->ne[0], t->ne[1], t->ne[2], t->ne[3] };
    write_f32(st->dir + "/" + t->name + ".bin", ne, out.data(), out.size());
    st->n_written++;
    return true;
}

static std::vector<std::string> split(const std::string & s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string one;
    while (std::getline(ss, one, ',')) {
        if (!one.empty()) {
            out.push_back(one);
        }
    }
    return out;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    dump_state dump;
    dump.names = split("attn_norm,attn_out,ffn_inp,ffn_norm,ffn_moe_logits,ffn_moe_probs,ffn_moe_topk,ffn_moe_up,ffn_moe_relu_sqr,"
                       "ffn_moe_down,ffn_moe_weighted,ffn_moe_out,ffn_shexp,ffn_out,l_out,nemotron_h_block_out,ssm_in,ssm_out,"
                       "result_norm,result_output");
    std::string ids_arg;
    int n_ids = 0;

    // this tool's own options; the rest go to the common parser
    std::vector<char *> rest = { argv[0] };
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) {
            dump.dir = argv[++i];
        } else if (a == "--names" && i + 1 < argc) {
            dump.names = split(argv[++i]);
        } else if (a == "--ids" && i + 1 < argc) {
            ids_arg = argv[++i];
        } else if (a == "--n-ids" && i + 1 < argc) {
            n_ids = std::stoi(argv[++i]);
        } else {
            rest.push_back(argv[i]);
        }
    }
    if (dump.dir.empty() || (ids_arg.empty() && n_ids <= 0)) {
        fprintf(stderr, "usage: %s -m MODEL (--ids a,b,... | --n-ids N) --out DIR [--names a,b,...] [common options]\n", argv[0]);
        return 1;
    }

    common_params params;
    common_init();
    if (!common_params_parse((int) rest.size(), rest.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    llama_backend_init();
    llama_numa_init(params.numa);

    std::filesystem::create_directories(dump.dir);
    params.cb_eval           = dump_cb;
    params.cb_eval_user_data = &dump;
    params.warmup            = false;

    std::vector<llama_token> ids;
    for (const auto & s : split(ids_arg)) {
        ids.push_back((llama_token) std::stol(s));
    }
    const int n_req = ids.empty() ? n_ids : (int) ids.size();
    params.n_batch  = std::max(params.n_batch,  n_req);
    params.n_ubatch = std::max(params.n_ubatch, n_req);
    params.n_ctx    = std::max(params.n_ctx,    n_req + 16);

    auto llama_init = common_init_from_params(params);
    llama_model   * model = llama_init->model();
    llama_context * ctx   = llama_init->context();
    if (model == nullptr || ctx == nullptr) {
        LOG_ERR("failed to load the model\n");
        return 1;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    if (ids.empty()) {
        ids.push_back(1);
        for (int i = 1; i < n_ids; i++) {
            ids.push_back((llama_token) ((7919LL*i) % (n_vocab - 4) + 3));
        }
    }
    for (llama_token t : ids) {
        if (t < 0 || t >= n_vocab) {
            LOG_ERR("token %d out of the vocabulary (%d)\n", t, n_vocab);
            return 1;
        }
    }

    llama_memory_clear(llama_get_memory(ctx), true);
    common_batch batch(ctx);
    for (int i = 0; i < (int) ids.size(); ++i) {
        batch.add(ids[i], i, 0, true);
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        LOG_ERR("decoding failed\n");
        return 1;
    }
    std::vector<float> logits((size_t) ids.size()*n_vocab);
    for (int i = 0; i < (int) ids.size(); ++i) {
        memcpy(logits.data() + (size_t) i*n_vocab, llama_get_logits_ith(ctx, i), n_vocab*sizeof(float));
    }
    const int64_t ne[4] = { n_vocab, (int64_t) ids.size(), 1, 1 };
    write_f32(dump.dir + "/logits.bin", ne, logits.data(), logits.size());
    printf("{\"ids\": %zu, \"n_vocab\": %d, \"tensors_written\": %d}\n", ids.size(), n_vocab, dump.n_written);
    return dump.n_written > 0 ? 0 : 1;
}
