// prompt.cpp: the time of prompts of natural text (llama-bench takes random tokens), and a hash of the logits of the last token: two CPU libraries that compute the same bits show the same hashes
//   Build: g++ -std=c++17 -O2 -Wno-deprecated-declarations -I<tree>/include -I<tree>/ggml/include -I<tree>/common -I<tree>/vendor prompt.cpp -o prompt -L<build>/bin -Wl,-rpath,<build>/bin -lllama-common -lllama -lggml -lggml-base
//   Run:   ./prompt -m <model> [--ple <file>] -ngl 0 -t <threads> -tb <threads> -f <a text of more than 2050 tokens> -o none
// Four pieces of 512 tokens of the text, each from an empty memory and in batches of 512, twice: the least time of each, and one line for all of them: "prompt <tokens a second> <hash>"
//   env: LENGTH (512) the tokens of a piece, PIECES (4), ROUNDS (2), SINGLE (0) tokens behind the last piece that are decoded one at a time: "single <tokens a second> <hash>"
#include "arg.h"
#include "common.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int env(const char * name, int def) { const char * v = getenv(name); return v ? atoi(v) : def; }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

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
    const int B = 512, N = env("LENGTH", 512), PIECES = env("PIECES", 4), ROUNDS = env("ROUNDS", 2), SINGLE = env("SINGLE", 0);
    if ((int) text.size() < N*PIECES + SINGLE) { fprintf(stderr, "the text has %d tokens, %d are needed\n", (int) text.size(), N*PIECES + SINGLE); return 1; }

    llama_context_params cp = common_context_params_to_llama(params);
    cp.n_ctx = N + SINGLE + B; cp.n_batch = B; cp.n_ubatch = B; cp.n_seq_max = 1;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (ctx == nullptr) { fprintf(stderr, "no context\n"); return 1; }
    llama_batch b = llama_batch_init(B, 0, 1);
    // n tokens of the text from t on at the places pos ...; the logits of the last one if it is the end
    const auto decode = [&](int t, int pos, int n, bool end) {
        b.n_tokens = n;
        for (int i = 0; i < n; i++) { b.token[i] = text[t + i]; b.pos[i] = pos + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = end && i == n - 1; }
        if (llama_decode(ctx, b) != 0) { fprintf(stderr, "the tokens from %d on cannot be decoded\n", t); exit(1); }
    };
    const auto add = [&](unsigned long long & hash, int i) {
        const float * l = llama_get_logits_ith(ctx, i);
        for (int j = 0; j < n_vocab; j++) { unsigned u; memcpy(&u, l + j, 4); hash = (hash ^ u)*1099511628211ull; }
    };
    std::vector<double> least(PIECES, 1e9);
    unsigned long long hash = 1469598103934665603ull, hash1 = hash;
    double single = 0;
    for (int round = 0; round < ROUNDS; round++) {
        for (int p = 0; p < PIECES; p++) {
            llama_memory_clear(llama_get_memory(ctx), true);
            const double a = now();
            for (int i = 0; i < N; i += B) { decode(p*N + i, i, std::min(B, N - i), i + B >= N); }
            const int last = b.n_tokens - 1;
            llama_get_logits_ith(ctx, last);
            least[p] = std::min(least[p], now() - a);
            if (round == 0) { add(hash, last); }
        }
    }
    for (int i = 0; i < SINGLE; i++) {
        const double a = now();
        decode((PIECES - 1)*N + N + i, N + i, 1, true);
        llama_get_logits_ith(ctx, 0);
        single += now() - a;
        add(hash1, 0);
    }
    double sum = 0;
    for (int p = 0; p < PIECES; p++) { sum += least[p]; fprintf(stderr, "piece %d: %.1f ms\n", p, 1e3*least[p]); }
    printf("prompt %.2f %016llx\n", N*PIECES/sum, hash);
    if (SINGLE > 0) { printf("single %.2f %016llx\n", SINGLE/single, hash1); }
    llama_batch_free(b);
    llama_free(ctx);
    return 0;
}
