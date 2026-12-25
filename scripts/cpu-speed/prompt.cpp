// prompt.cpp: the time of prompts of natural text (llama-bench takes random tokens), and a hash of the logits of the last token: two CPU libraries that compute the same bits show the same hashes
//   Build: g++ -std=c++17 -O2 -Wno-deprecated-declarations -I<tree>/include -I<tree>/ggml/include -I<tree>/common -I<tree>/vendor prompt.cpp -o prompt -L<build>/bin -Wl,-rpath,<build>/bin -lllama-common -lllama -lggml -lggml-base
//   Run:   ./prompt -m <model> [--ple <file>] -ngl 0 -t <threads> -tb <threads> -f <a text of more than 2050 tokens> -o none
// Four pieces of 512 tokens of the text, each in one batch and from an empty memory, twice: the least time of each, and one line for all of them: "prompt <tokens a second> <hash>"
#include "arg.h"
#include "common.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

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
    const int N = 512, PIECES = 4;
    if ((int) text.size() < N*PIECES) { fprintf(stderr, "the text has %d tokens, %d are needed\n", (int) text.size(), N*PIECES); return 1; }

    llama_context_params cp = common_context_params_to_llama(params);
    cp.n_ctx = 1024; cp.n_batch = N; cp.n_ubatch = N; cp.n_seq_max = 1;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (ctx == nullptr) { fprintf(stderr, "no context\n"); return 1; }
    llama_batch b = llama_batch_init(N, 0, 1);
    double least[PIECES];
    std::fill(least, least + PIECES, 1e9);
    unsigned long long hash = 1469598103934665603ull;
    for (int round = 0; round < 2; round++) {
        for (int p = 0; p < PIECES; p++) {
            llama_memory_clear(llama_get_memory(ctx), true);
            b.n_tokens = N;
            for (int i = 0; i < N; i++) { b.token[i] = text[p*N + i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = i == N - 1; }
            const auto a = std::chrono::steady_clock::now();
            if (llama_decode(ctx, b) != 0) { fprintf(stderr, "piece %d cannot be decoded\n", p); return 1; }
            const float * l = llama_get_logits_ith(ctx, N - 1);
            least[p] = std::min(least[p], std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count());
            if (round == 0) {
                for (int j = 0; j < n_vocab; j++) { unsigned u; memcpy(&u, l + j, 4); hash = (hash ^ u)*1099511628211ull; }
            }
        }
    }
    double sum = 0;
    for (int p = 0; p < PIECES; p++) { sum += least[p]; fprintf(stderr, "piece %d: %.1f ms\n", p, 1e3*least[p]); }
    printf("prompt %.2f %016llx\n", N*PIECES/sum, hash);
    llama_batch_free(b);
    llama_free(ctx);
    return 0;
}
