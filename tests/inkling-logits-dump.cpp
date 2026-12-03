// inkling-logits-dump MODEL TOKENS.txt OUT.bin MODE P N_UBATCH [N_GREEDY]: run a fixed token sequence through a
// llama.cpp model and write every requested logit row (float32, n_vocab each, in order) to OUT.bin, for bitwise /
// numeric comparisons between builds and modes: the model-level A/B of Inkling's fused ops (FUSE_SPEC.md) runs it
// twice, with and without LLAMA_<OP>_DISABLE=1, and compares the two files (cmp for the exact ops).
// TOKENS.txt: token ids separated by spaces, one sequence per line (multi: two lines of the same length).
//   tf      teacher-forced, line 1 of TOKENS.txt: the first P tokens in one llama_decode call (logits for all of them;
//           the context splits them into ubatches of N_UBATCH), then every later token in a call of its own (logits
//           each). P = all tokens: prefill only; P = 1: token by token.
//   multi   the same for TWO sequences (lines 1 and 2) side by side: both prompts in one call, then one token of each
//           sequence per call. Rows: sequence 0 in position order, then sequence 1.
//   greedy  line 1's first P tokens in one call (logits for the last only), then N_GREEDY greedy steps (argmax);
//           rows: the prompt's last position, then each step's; the generated tokens go to OUT.bin.tokens.
// Environment: LCD_OVERRIDE_KV="key=type:value;..." (model metadata overrides, as --override-kv), LCD_NCTX (4096),
// LCD_NO_MMAP=1 (no file mapping), LCD_FA (-1 auto, 0 off, 1 on), LCD_THREADS (CPU threads, 8), LCD_KV (f16 default, or q8_0 for K and V), LCD_RS_SEQ (n_rs_seq, the recurrent-state
// rollback snapshots; 0 default), LCD_COUNT_OPS=1 (count the graph nodes of the last llama_decode call: all, the ones
// that compute, the views; and the computing ones by op). Prints the time spent in llama_decode for the prompt and for
// the later calls.
//
// inkling-logits-dump --compare A.bin B.bin N_VOCAB: two dumps of the same rows (N_VOCAB as the LCD_DUMP line prints
// it), compared row by row: the values that differ in any bit, max |diff| (and its row), mean |diff| over all values,
// max |logit| of A, and the rows whose argmax differs. Exit 0 when the files are bitwise equal, 3 when they differ.
#include <algorithm>
#include <chrono>
#include <map>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "llama.h"
#include "ggml.h"

// the classic llama_batch / llama_decode API on purpose: the same calls on every branch it is compared across
#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

static std::vector<llama_model_kv_override> parse_overrides(const char * env) {
    std::vector<llama_model_kv_override> out;
    if (!env || !*env) {
        return out;
    }
    std::stringstream ss(env);
    std::string item;
    while (std::getline(ss, item, ';')) {
        if (item.empty()) {
            continue;
        }
        const size_t eq = item.find('='), colon = item.find(':', eq == std::string::npos ? 0 : eq);
        if (eq == std::string::npos || colon == std::string::npos || eq >= 127) {
            fprintf(stderr, "bad override %s\n", item.c_str());
            exit(2);
        }
        llama_model_kv_override o{};
        snprintf(o.key, sizeof(o.key), "%s", item.substr(0, eq).c_str());
        const std::string type = item.substr(eq + 1, colon - eq - 1), val = item.substr(colon + 1);
        if (type == "int") {
            o.tag = LLAMA_KV_OVERRIDE_TYPE_INT;
            o.val_i64 = atoll(val.c_str());
        } else if (type == "float") {
            o.tag = LLAMA_KV_OVERRIDE_TYPE_FLOAT;
            o.val_f64 = atof(val.c_str());
        } else if (type == "bool") {
            o.tag = LLAMA_KV_OVERRIDE_TYPE_BOOL;
            o.val_bool = val == "true";
        } else if (type == "str") {
            o.tag = LLAMA_KV_OVERRIDE_TYPE_STR;
            snprintf(o.val_str, sizeof(o.val_str), "%s", val.c_str());
        } else {
            fprintf(stderr, "bad override type %s\n", type.c_str());
            exit(2);
        }
        fprintf(stderr, "override %s = %s:%s\n", o.key, type.c_str(), val.c_str());
        out.push_back(o);
    }
    out.emplace_back();
    out.back().key[0] = 0;
    return out;
}

// LCD_COUNT_OPS: the nodes of one graph evaluation, by op (the scheduler asks once per node)
struct op_counter {
    bool on = false;
    std::map<std::string, int> by_op;
    int n_all = 0, n_view = 0;
    // LCD_COUNT_OPS=2: the weight bytes the matmuls read, by src0 type and kind (MUL_MAT with its src1 columns,
    // MUL_MAT_ID): nodes and bytes (MUL_MAT: the src0 rows; MUL_MAT_ID: the rows of the experts the ids select, all
    // ids counted, so at one token the n_expert_used distinct experts); hinted matmuls (FWHT) are left out
    bool bytes = false;
    std::map<std::string, std::pair<int, double>> mm;
};

static bool count_ops_cb(ggml_tensor * t, bool ask, void * user_data) {
    auto * c = (op_counter *) user_data;
    if (ask && c->on) {
        ++c->n_all;
        switch (t->op) {
            case GGML_OP_NONE:
            case GGML_OP_VIEW:
            case GGML_OP_RESHAPE:
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
                ++c->n_view;
                break;
            default:
                c->by_op[t->op == GGML_OP_UNARY ? std::string(ggml_op_desc(t)) : std::string(ggml_op_name(t->op))]++;
        }
        const ggml_tensor * w = t->src[0];
        if (c->bytes && t->op == GGML_OP_MUL_MAT && ((const int32_t *) t->op_params)[1] == 0) {
            const std::string key = std::string(ggml_type_name(w->type)) + " MUL_MAT " + std::to_string(t->src[1]->ne[1]) + " col K " + std::to_string(w->ne[0]);
            c->mm[key].first++;
            c->mm[key].second += (double) ggml_row_size(w->type, w->ne[0])*w->ne[1]*w->ne[2]*w->ne[3];
        } else if (c->bytes && t->op == GGML_OP_MUL_MAT_ID) {
            const std::string key = std::string(ggml_type_name(w->type)) + " MUL_MAT_ID K " + std::to_string(w->ne[0]);
            c->mm[key].first++;
            c->mm[key].second += (double) ggml_row_size(w->type, w->ne[0])*w->ne[1]*ggml_nelements(t->src[2]);
        }
    }
    return false;
}

static std::vector<std::vector<llama_token>> read_lines(const char * path) {
    std::vector<std::vector<llama_token>> seqs;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream ls(line);
        std::vector<llama_token> s;
        long v;
        while (ls >> v) {
            s.push_back((llama_token) v);
        }
        if (!s.empty()) {
            seqs.push_back(s);
        }
    }
    return seqs;
}

// --compare: streamed row by row, the files can be large (rows x n_vocab x 4 bytes)
static int compare_dumps(const char * path_a, const char * path_b, const long n_vocab) {
    FILE * fa = fopen(path_a, "rb");
    FILE * fb = fopen(path_b, "rb");
    if (!fa || !fb || n_vocab <= 0) {
        fprintf(stderr, "cannot open %s or %s, or bad N_VOCAB\n", path_a, path_b);
        return 2;
    }
    std::vector<float> ra(n_vocab), rb(n_vocab);
    size_t rows = 0, n_diff = 0, n_argmax = 0, n_nan = 0, worst_row = 0;
    double max_abs = 0.0, sum_abs = 0.0, max_ref = 0.0;
    while (fread(ra.data(), sizeof(float), n_vocab, fa) == (size_t) n_vocab) {
        if (fread(rb.data(), sizeof(float), n_vocab, fb) != (size_t) n_vocab) {
            fprintf(stderr, "%s has fewer rows than %s\n", path_b, path_a);
            return 2;
        }
        long am = 0, bm = 0;
        for (long i = 0; i < n_vocab; ++i) {
            if (memcmp(&ra[i], &rb[i], sizeof(float)) != 0) {
                ++n_diff;
            }
            if (std::isnan(ra[i]) || std::isnan(rb[i])) {
                ++n_nan;
                continue;
            }
            const double d = fabs((double) ra[i] - (double) rb[i]);
            sum_abs += d;
            if (d > max_abs) {
                max_abs   = d;
                worst_row = rows;
            }
            max_ref = std::max(max_ref, fabs((double) ra[i]));
            am = ra[i] > ra[am] ? i : am;
            bm = rb[i] > rb[bm] ? i : bm;
        }
        n_argmax += am != bm;
        ++rows;
    }
    if (fread(rb.data(), sizeof(float), 1, fb) == 1) {
        fprintf(stderr, "%s has more rows than %s\n", path_b, path_a);
        return 2;
    }
    fclose(fa);
    fclose(fb);
    printf("LCD_COMPARE %zu rows x %ld: %zu values differ%s, max |diff| %.4g (row %zu), mean |diff| %.4g, max |logit| %.4g, "
           "argmax differs in %zu of %zu rows%s\n", rows, n_vocab, n_diff, n_diff == 0 ? " (bitwise equal)" : "", max_abs,
           worst_row, rows ? sum_abs/((double) rows*n_vocab) : 0.0, max_ref, n_argmax, rows,
           n_nan ? ", NaN present" : "");
    return n_diff == 0 ? 0 : 3;
}

int main(int argc, char ** argv) {
    if (argc == 5 && std::string(argv[1]) == "--compare") {
        return compare_dumps(argv[2], argv[3], atol(argv[4]));
    }
    if (argc < 7) {
        fprintf(stderr, "usage: inkling-logits-dump MODEL TOKENS.txt OUT.bin tf|multi|greedy P N_UBATCH [N_GREEDY]\n"
                        "       inkling-logits-dump --compare A.bin B.bin N_VOCAB\n");
        return 2;
    }
    const std::string mode = argv[4];
    const int P = atoi(argv[5]);
    const int ub = atoi(argv[6]);
    const int n_greedy = argc > 7 ? atoi(argv[7]) : 64;
    auto seqs = read_lines(argv[2]);
    const int n_seq = mode == "multi" ? 2 : 1;
    if ((int) seqs.size() < n_seq || P < 1 || P > (int) seqs[0].size() || (n_seq == 2 && seqs[1].size() != seqs[0].size())) {
        fprintf(stderr, "bad tokens or P\n");
        return 2;
    }

    llama_backend_init();
    const auto ov = parse_overrides(getenv("LCD_OVERRIDE_KV"));
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    // LCD_NO_MMAP=1: read the weights into the backend's buffers instead of mapping the file (on Metal the stacked
    // attention weights are made only then)
    if (getenv("LCD_NO_MMAP") && atoi(getenv("LCD_NO_MMAP")) != 0) {
        mp.load_mode = LLAMA_LOAD_MODE_NONE;
    }
    if (!ov.empty()) {
        mp.kv_overrides = ov.data();
    }
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        fprintf(stderr, "load failed\n");
        return 1;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = getenv("LCD_NCTX") ? atoi(getenv("LCD_NCTX")) : 4096;
    cp.n_batch = cp.n_ctx;
    cp.n_ubatch = ub;
    cp.n_seq_max = n_seq;
    // LCD_THREADS: CPU threads (8 by default; a CPU-only reference run, CUDA_VISIBLE_DEVICES="", wants the box's cores)
    cp.n_threads = getenv("LCD_THREADS") ? atoi(getenv("LCD_THREADS")) : 8;
    cp.n_threads_batch = cp.n_threads;
    if (getenv("LCD_FA")) {
        const int fa = atoi(getenv("LCD_FA"));
        cp.flash_attn_type = fa < 0 ? LLAMA_FLASH_ATTN_TYPE_AUTO : fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }
    if (getenv("LCD_RS_SEQ")) {
        cp.n_rs_seq = atoi(getenv("LCD_RS_SEQ"));
    }
    if (getenv("LCD_KV") && std::string(getenv("LCD_KV")) == "q8_0") {
        cp.type_k = GGML_TYPE_Q8_0;
        cp.type_v = GGML_TYPE_Q8_0;
    }
    op_counter counter;
    const bool count_ops = getenv("LCD_COUNT_OPS") && atoi(getenv("LCD_COUNT_OPS")) != 0;
    counter.bytes = count_ops && atoi(getenv("LCD_COUNT_OPS")) == 2;
    if (count_ops) {
        cp.cb_eval           = count_ops_cb;
        cp.cb_eval_user_data = &counter;
    }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        fprintf(stderr, "context failed\n");
        return 1;
    }

    FILE * out = fopen(argv[3], "wb");
    std::vector<std::vector<float>> rows[2];
    std::vector<llama_token> generated;
    double t_prompt = 0, t_rest = 0;
    auto decode = [&](llama_batch & b, double & t) {
        const auto t0 = std::chrono::steady_clock::now();
        // count each call afresh: what is printed is the last one
        counter.on = count_ops;
        counter.by_op.clear();
        counter.mm.clear();
        counter.n_all = counter.n_view = 0;
        const int rc = llama_decode(ctx, b);
        llama_synchronize(ctx);
        t += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (rc != 0) {
            fprintf(stderr, "decode failed %d\n", rc);
            exit(1);
        }
    };
    auto keep = [&](int seq, int i) {
        const float * l = llama_get_logits_ith(ctx, i);
        rows[seq].emplace_back(l, l + n_vocab);
    };

    const int L = (int) seqs[0].size();
    if (mode == "tf" || mode == "multi") {
        llama_batch b = llama_batch_init(P * n_seq, 0, 1);
        b.n_tokens = 0;
        for (int s = 0; s < n_seq; ++s) {
            for (int i = 0; i < P; ++i) {
                const int k = b.n_tokens++;
                b.token[k] = seqs[s][i];
                b.pos[k] = i;
                b.n_seq_id[k] = 1;
                b.seq_id[k][0] = s;
                b.logits[k] = 1;
            }
        }
        decode(b, t_prompt);
        for (int s = 0; s < n_seq; ++s) {
            for (int i = 0; i < P; ++i) {
                keep(s, s * P + i);
            }
        }
        llama_batch_free(b);
        llama_batch d = llama_batch_init(n_seq, 0, 1);
        for (int i = P; i < L; ++i) {
            d.n_tokens = 0;
            for (int s = 0; s < n_seq; ++s) {
                const int k = d.n_tokens++;
                d.token[k] = seqs[s][i];
                d.pos[k] = i;
                d.n_seq_id[k] = 1;
                d.seq_id[k][0] = s;
                d.logits[k] = 1;
            }
            decode(d, t_rest);
            for (int s = 0; s < n_seq; ++s) {
                keep(s, s);
            }
        }
        llama_batch_free(d);
    } else if (mode == "greedy") {
        llama_batch b = llama_batch_init(P, 0, 1);
        b.n_tokens = P;
        for (int i = 0; i < P; ++i) {
            b.token[i] = seqs[0][i];
            b.pos[i] = i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = i == P - 1;
        }
        decode(b, t_prompt);
        keep(0, P - 1);
        llama_batch_free(b);
        llama_batch d = llama_batch_init(1, 0, 1);
        for (int step = 0; step < n_greedy; ++step) {
            const auto & l = rows[0].back();
            int best = 0;
            for (int v = 1; v < n_vocab; ++v) {
                if (l[v] > l[best]) {
                    best = v;
                }
            }
            generated.push_back(best);
            d.n_tokens = 1;
            d.token[0] = best;
            d.pos[0] = P + step;
            d.n_seq_id[0] = 1;
            d.seq_id[0][0] = 0;
            d.logits[0] = 1;
            decode(d, t_rest);
            keep(0, 0);
        }
        llama_batch_free(d);
        FILE * tf = fopen((std::string(argv[3]) + ".tokens").c_str(), "w");
        for (auto t : generated) {
            fprintf(tf, "%d ", t);
        }
        fprintf(tf, "\n");
        fclose(tf);
    } else {
        fprintf(stderr, "bad mode\n");
        return 2;
    }
    size_t n_rows = 0;
    for (int s = 0; s < n_seq; ++s) {
        for (const auto & r : rows[s]) {
            fwrite(r.data(), sizeof(float), r.size(), out);
            ++n_rows;
        }
    }
    fclose(out);
    printf("LCD_DUMP %s mode %s P %d ub %d: %zu rows x %d, prompt %.3f s, later calls %.3f s\n", argv[3], mode.c_str(), P,
           ub, n_rows, n_vocab, t_prompt, t_rest);
    if (count_ops) {
        std::vector<std::pair<int, std::string>> ops;
        for (const auto & [name, n] : counter.by_op) {
            ops.emplace_back(n, name);
        }
        std::sort(ops.rbegin(), ops.rend());
        printf("LCD_OPS last call: %d nodes, %d compute, %d views (none/view/reshape/permute/transpose):", counter.n_all,
               counter.n_all - counter.n_view, counter.n_view);
        for (const auto & [n, name] : ops) {
            printf(" %s %d", name.c_str(), n);
        }
        printf("\n");
        for (const auto & [key, v] : counter.mm) {
            printf("LCD_MM last call: %-36s %4d nodes %12.0f bytes\n", key.c_str(), v.first, v.second);
        }
    }
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
