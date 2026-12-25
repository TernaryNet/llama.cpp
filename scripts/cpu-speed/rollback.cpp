// rollback.cpp: are tokens that were decoded and then removed again (drafts that were thrown away) without any trace in the memory of a recurrent model
//   Build: g++ -std=c++17 -O2 -Wno-deprecated-declarations -I<tree>/include -I<tree>/ggml/include -I<tree>/common -I<tree>/vendor rollback.cpp -o rollback -L<build>/bin -Wl,-rpath,<build>/bin -lllama-common -lllama -lggml -lggml-base
//   Run:   ./rollback -m <model> [--ple <file>] -ngl 0 -t <threads> -f text.txt -o none
// The same tokens go through the model again and again: one at a time, two or three at a time, and with one or two foreign tokens behind them that are removed after the decode, twice with other foreign ones.
//   Must be the same bits: one at a time with and without the means to roll back; two runs that differ in the removed tokens only; and, where the kernels give two and three tokens a batch the same bits (on x86 they do, one token
//   takes other paths), all runs with more than one token a batch, whatever was removed.
#include "arg.h"
#include "common.h"
#include "llama.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

struct run {
    std::string        name;
    int                n_keep, n_away; // tokens of the text a batch, foreign ones behind them
    int                seed;           // of the foreign ones
    uint32_t           n_back;         // how many tokens the context can take back
    std::vector<float> logits;
};

int main(int argc, char ** argv) {
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_RESULTS)) { return 1; }
    params.warmup = false;
    llama_backend_init();
    common_init_result_ptr init = common_init_from_params(params);
    llama_model * model = init->model();
    if (model == nullptr) { fprintf(stderr, "no model\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const std::vector<llama_token> text = common_tokenize(vocab, params.prompt, true);
    const int P = 32, N = P + ((int) text.size() - P)/6*6; // whole batches of 1, 2 and 3
    if (N < P + 6) { fprintf(stderr, "the text is too short\n"); return 1; }

    std::vector<run> runs = {
        { "one at a time",                         1, 0, 0, 0, {} },
        { "one, able to roll back",                1, 0, 0, 2, {} },
        { "two at a time",                         2, 0, 0, 2, {} },
        { "three at a time",                       3, 0, 0, 2, {} },
        { "one, and one removed",                  1, 1, 1, 2, {} },
        { "one, and another one removed",          1, 1, 2, 2, {} },
        { "one, and two removed",                  1, 2, 1, 2, {} },
        { "one, and two others removed",           1, 2, 2, 2, {} },
        { "two, and one removed",                  2, 1, 1, 2, {} },
        { "two, and another one removed",          2, 1, 2, 2, {} },
    };
    int n_bad = 0;
    for (run & r : runs) {
        llama_context_params cp = common_context_params_to_llama(params);
        cp.n_ctx = 1024; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_seq_max = 1; cp.n_rs_seq = r.n_back;
        llama_context * ctx = llama_init_from_model(model, cp);
        if (ctx == nullptr) { fprintf(stderr, "no context\n"); return 1; }
        if (llama_n_rs_seq(ctx) != r.n_back) { printf("!! the context can take back %u tokens, not %u\n", llama_n_rs_seq(ctx), r.n_back); n_bad++; }
        llama_memory_t mem = llama_get_memory(ctx);
        llama_batch b = llama_batch_init(512, 0, 1);
        const auto add = [&](llama_token t, int pos, bool out) {
            b.token[b.n_tokens] = t; b.pos[b.n_tokens] = pos; b.n_seq_id[b.n_tokens] = 1; b.seq_id[b.n_tokens][0] = 0; b.logits[b.n_tokens] = out; b.n_tokens++;
        };
        for (int i = 0; i < P; i++) { add(text[i], i, i == P - 1); }
        if (llama_decode(ctx, b) != 0) { fprintf(stderr, "the prompt cannot be decoded\n"); return 1; }
        r.logits.reserve((size_t) (N - P)*n_vocab);
        unsigned rng = 12345u*(unsigned) r.seed;
        for (int i = P; i < N; i += r.n_keep) {
            b.n_tokens = 0;
            for (int k = 0; k < r.n_keep; k++) { add(text[i + k], i + k, true); }
            for (int k = 0; k < r.n_away; k++) { rng = rng*1664525u + 1013904223u; add((llama_token) ((rng >> 8) % (unsigned) n_vocab), i + r.n_keep + k, true); }
            if (llama_decode(ctx, b) != 0) { fprintf(stderr, "%s: decode at %d\n", r.name.c_str(), i); return 1; }
            for (int k = 0; k < r.n_keep; k++) { const float * l = llama_get_logits_ith(ctx, k); r.logits.insert(r.logits.end(), l, l + n_vocab); }
            if (r.n_away > 0 && !llama_memory_seq_rm(mem, 0, i + r.n_keep, -1)) { printf("!! %s: the tokens behind %d cannot be removed\n", r.name.c_str(), i); n_bad++; break; }
        }
        llama_batch_free(b);
        llama_free(ctx);
    }

    const size_t n = (size_t) (N - P)*n_vocab;
    printf("%d tokens after a prompt of %d; the logits against those of one token at a time\n%-32s %12s %12s %20s\n", N - P, P, "", "mean |d|", "largest |d|", "another best token");
    for (const run & r : runs) {
        if (r.logits.size() != n) { continue; }
        double sum = 0, big = 0; int other = 0;
        for (int t = 0; t < N - P; t++) {
            const float * a = &runs[0].logits[(size_t) t*n_vocab], * c = &r.logits[(size_t) t*n_vocab];
            int ia = 0, ic = 0;
            for (int j = 0; j < n_vocab; j++) { const double d = std::fabs(a[j] - c[j]); sum += d; big = std::max(big, d); if (a[j] > a[ia]) { ia = j; } if (c[j] > c[ic]) { ic = j; } }
            other += ia != ic;
        }
        printf("%-32s %12.3e %12.3e %14d of %d\n", r.name.c_str(), sum/(double) n, big, other, N - P);
    }
    const auto same = [&](int a, int c) { return runs[a].logits.size() == n && runs[c].logits.size() == n && memcmp(runs[a].logits.data(), runs[c].logits.data(), n*sizeof(float)) == 0; };
    std::vector<std::pair<int, int>> must = { { 0, 1 }, { 4, 5 }, { 6, 7 }, { 8, 9 } };
    if (same(2, 3)) {
        for (int i = 4; i < (int) runs.size(); i++) { must.push_back({ 2, i }); }
    } else {
        printf("two and three tokens a batch do not give the same bits here: the runs with removed tokens are compared with each other only\n");
    }
    for (const auto & p : must) {
        const bool ok = same(p.first, p.second);
        printf("%s\"%s\" and \"%s\": %s\n", ok ? "" : "!! ", runs[p.first].name.c_str(), runs[p.second].name.c_str(), ok ? "the same bits" : "NOT the same bits");
        n_bad += !ok;
    }
    printf("rollback: %d failed checks\n", n_bad);
    return n_bad != 0;
}
