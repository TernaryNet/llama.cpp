// Can the experts of the next layer be named before its router has run? (For ggml-cpu/experts-tier.h, an experiment.)
//
//   experts-guess -m MODEL -f TEXT [-ngl N, -ot ..., -t N, -ub N: as for llama-server]
//
// A missing expert of layer L could be asked for while layer L-1 still computes, if something said which ones L is going to choose.
// Here the router of L (its weights, its bias) is applied to the input that the router of L-1 got, which is known at that time:
//   as it is             that input itself
//   norm exchanged       divided by the norm weights of L-1 and multiplied by those of L
//   ..., corrected       and a slope and an offset for each expert, fitted while the text goes on to the router outputs that came
// The text is computed as a prompt and evaluated token by token, as if each had been generated. The table: for some sizes of a
// memory in which the experts stay that were used last, how many of the missing experts are among the first guesses, and how many
// experts would be read that the next layer does not choose. A token of a model without a vocabulary is a random number.
//
//   EXPERTS_GUESS_GB="12 22 ..."   other sizes of the memory
//   EXPERTS_GUESS_OUT=FILE         the choices, and the first guesses of the second and the last form with their scores

#include "arg.h"
#include "common.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "llama.h"
#include "log.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

static constexpr int N_FORMS = 4;
static constexpr int N_FIRST = 16; // guesses that are kept
static const char * const FORM[N_FORMS] = { "as it is", "norm exchanged", "as it is, corrected", "norm exchanged, corrected" };

// F32 values of a tensor or view in any memory, row after row
static std::vector<float> values(const ggml_tensor * t) {
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    const int64_t n = t->ne[0], rows = ggml_nrows(t);
    GGML_ASSERT(t->ne[2]*t->ne[3] == 1 || ggml_is_contiguous(t));
    std::vector<float> v(n*rows);
    for (int64_t r = 0; r < rows; r++) {
        const uint8_t * p = raw.data() + r*(ggml_is_contiguous(t) ? ggml_row_size(t->type, n) : t->nb[1]);
        if (t->type == GGML_TYPE_F32) {
            memcpy(v.data() + r*n, p, n*sizeof(float));
        } else if (const auto to_float = ggml_get_type_traits(t->type)->to_float) {
            to_float(p, v.data() + r*n, n);
        } else {
            GGML_ABORT("a router of type %s", ggml_type_name(t->type));
        }
    }
    return v;
}

struct layer {
    int                n_expert = 0;
    int                n_used   = 0;
    ggml_context_ptr   ctx;
    ggml_backend_buffer_ptr buf;
    ggml_tensor *      router   = nullptr; // [n_embd, n_expert] in system memory
    std::vector<float> norm;               // the weights of the norm before the router, if there are any
    std::vector<float> bias;               // of the choice, if there is one
    enum { NONE, SIGMOID, SOFTMAX, SQRT_SOFTPLUS, OTHER } gate = NONE;
    std::set<std::string> seen;            // tensors of experts
    double             bytes    = 0;       // of all experts
    bool               in_ram   = false;
    // for each expert: sums over the tokens so far of 1, x, y, xx, xy; x: the guess, y: what the router said then
    std::vector<double> sums[2];
};

struct choice { std::vector<int> real; std::vector<std::pair<int, float>> guess[N_FORMS]; };

struct state {
    ggml_backend_t             cpu = nullptr;
    std::map<int, layer>       layers;
    std::vector<float>         last;          // what the router of the layer before got: [n_embd, n_tokens]
    int                        last_il = -2;
    std::vector<float>         input, logits; // of this layer
    std::vector<std::map<int, choice>> tokens; // [token][layer]
    size_t                     first = 0;     // the token that this batch begins with
    long                       same = 0, all = 0; // the control: the router on its own input
    long                       hit[N_FORMS] = {}, of[N_FORMS] = {};
};

static std::vector<float> product(const state & s, ggml_tensor * router, const std::vector<float> & x) {
    ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead()*8 + ggml_graph_overhead(), nullptr, true }));
    ggml_tensor * in  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, router->ne[0], x.size()/router->ne[0]);
    ggml_tensor * out = ggml_mul_mat(ctx.get(), router, in);
    ggml_cgraph * g   = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(g, out);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), s.cpu));
    ggml_backend_tensor_set(in, x.data(), 0, ggml_nbytes(in));
    GGML_ASSERT(ggml_backend_graph_compute(s.cpu, g) == GGML_STATUS_SUCCESS);
    std::vector<float> y(ggml_nelements(out));
    ggml_backend_tensor_get(out, y.data(), 0, ggml_nbytes(out));
    return y;
}

// the experts that a router would choose with these outputs, the best first
static std::vector<std::pair<int, float>> best(const layer & l, std::vector<float> y, int n) {
    if (l.gate == layer::SIGMOID) {
        for (float & v : y) {
            v = 1.0f/(1.0f + std::exp(-v));
        }
    } else if (l.gate == layer::SQRT_SOFTPLUS) {
        for (float & v : y) {
            v = std::sqrt(std::max(v, 0.0f) + std::log1p(std::exp(-std::abs(v))));
        }
    } else if (l.gate == layer::SOFTMAX) {
        const float most = *std::max_element(y.begin(), y.end());
        double sum = 0;
        for (float & v : y) {
            v = std::exp(v - most);
            sum += v;
        }
        for (float & v : y) {
            v = (float) (v/sum);
        }
    }
    for (size_t e = 0; e < l.bias.size(); e++) {
        y[e] += l.bias[e];
    }
    std::vector<int> order(y.size());
    std::iota(order.begin(), order.end(), 0);
    n = std::min(n, (int) order.size());
    std::partial_sort(order.begin(), order.begin() + n, order.end(), [&](int a, int b) { return y[a] != y[b] ? y[a] > y[b] : a < b; });
    std::vector<std::pair<int, float>> r;
    for (int i = 0; i < n; i++) {
        r.emplace_back(order[i], y[order[i]]);
    }
    return r;
}

static int common_part(const std::vector<int> & real, const std::vector<std::pair<int, float>> & guess, size_t n) {
    int k = 0;
    for (size_t i = 0; i < std::min(n, guess.size()); i++) {
        k += std::find(real.begin(), real.end(), guess[i].first) != real.end();
    }
    return k;
}

// the choices of layer il are known: what would have been guessed one layer earlier?
static void evaluate(state & s, int il, const std::vector<std::vector<int>> & real) {
    layer & l = s.layers[il];
    const int n_tokens = (int) real.size(), n_expert = l.n_expert;
    if (s.tokens.size() < s.first + n_tokens) {
        s.tokens.resize(s.first + n_tokens);
    }
    // the control
    for (int t = 0; t < n_tokens; t++) {
        const std::vector<float> y(s.logits.begin() + (size_t) t*n_expert, s.logits.begin() + (size_t) (t + 1)*n_expert);
        s.same += common_part(real[t], best(l, y, l.n_used), l.n_used);
        s.all  += l.n_used;
        s.tokens[s.first + t][il].real = real[t];
    }
    if (s.last_il != il - 1 || s.last.size() != s.input.size()) {
        return; // the first layer with experts, or the last ones that compute only the tokens whose output is wanted
    }
    std::vector<float> y[2] = { product(s, l.router, s.last), {} };
    const layer & before = s.layers[il - 1];
    if (!l.norm.empty() && before.norm.size() == l.norm.size()) {
        std::vector<float> x = s.last;
        for (size_t i = 0; i < x.size(); i++) {
            const size_t k = i % l.norm.size();
            x[i] *= before.norm[k] != 0 ? l.norm[k]/before.norm[k] : 0.0f;
        }
        y[1] = product(s, l.router, x);
    }
    for (int t = 0; t < n_tokens; t++) {
        choice & c = s.tokens[s.first + t][il];
        for (int k = 0; k < 2; k++) {
            if (y[k].empty()) {
                continue;
            }
            const float * x = y[k].data() + (size_t) t*n_expert;
            const float * r = s.logits.data() + (size_t) t*n_expert;
            c.guess[k] = best(l, { x, x + n_expert }, N_FIRST);
            std::vector<double> & sums = l.sums[k];
            sums.resize(5*n_expert);
            std::vector<float> z(n_expert);
            for (int e = 0; e < n_expert; e++) {
                double * a = &sums[5*e];
                double slope = 1, offset = 0;
                if (a[0] > 0) {
                    // the slope as if eight more tokens had said 1
                    const double var = a[3] - a[1]*a[1]/a[0], cov = a[4] - a[1]*a[2]/a[0], more = 8*var/a[0] + 1e-12;
                    slope  = (cov + more)/(var + more);
                    offset = (a[2] - slope*a[1])/a[0];
                }
                z[e] = (float) (slope*x[e] + offset);
                const double now[5] = { 1, x[e], r[e], (double) x[e]*x[e], (double) x[e]*r[e] };
                for (int i = 0; i < 5; i++) {
                    a[i] = 0.998*a[i] + now[i]; // the last few hundred tokens count
                }
            }
            c.guess[k + 2] = best(l, z, N_FIRST);
        }
        for (int f = 0; f < N_FORMS; f++) {
            s.hit[f] += common_part(real[t], c.guess[f], l.n_used);
            s.of[f]  += c.guess[f].empty() ? 0 : l.n_used;
        }
    }
}

static bool callback(ggml_tensor * t, bool ask, void * data) {
    state & s = *(state *) data;
    int il = -1, end = 0;
    if (t->op == GGML_OP_MUL_MAT_ID) {
        const ggml_tensor * w = t->src[0];
        if (ask && sscanf(w->name, "blk.%d.", &il) == 1 && s.layers[il].seen.insert(w->name).second) {
            ggml_backend_dev_t dev = w->buffer ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(w->buffer)) : nullptr;
            s.layers[il].bytes += ggml_nbytes(w);
            s.layers[il].in_ram = !dev || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
        }
        return false;
    }
    // "<name>-<layer>", nothing behind it
    const auto is = [&](const char * name) {
        const size_t n = strlen(name);
        end = 0;
        return strncmp(t->name, name, n) == 0 && sscanf(t->name + n, "-%d%n", &il, &end) == 1 && t->name[n + end] == 0;
    };
    if (is("ffn_moe_logits") && t->op == GGML_OP_MUL_MAT) {
        if (ask) {
            return true;
        }
        layer & l = s.layers[il];
        const ggml_tensor * w = t->src[0], * x = t->src[1];
        if (!l.router) {
            l.n_expert = (int) w->ne[1];
            l.ctx.reset(ggml_init({ ggml_tensor_overhead()*2, nullptr, true }));
            l.router = ggml_new_tensor_2d(l.ctx.get(), GGML_TYPE_F32, w->ne[0], w->ne[1]);
            l.buf.reset(ggml_backend_alloc_ctx_tensors(l.ctx.get(), s.cpu));
            const std::vector<float> v = values(w);
            ggml_backend_tensor_set(l.router, v.data(), 0, ggml_nbytes(l.router));
            if (x->op == GGML_OP_MUL && x->src[1]->ne[0] == x->ne[0] && ggml_nrows(x->src[1]) == 1 && strstr(x->src[1]->name, "norm")) {
                l.norm = values(x->src[1]);
            }
        }
        s.input  = values(x);
        s.logits = values(t);
        return true;
    }
    if (is("ffn_moe_probs")) {
        if (ask) {
            const auto unary = [](const ggml_tensor * u, ggml_unary_op op) { return u->op == GGML_OP_UNARY && ggml_get_unary_op(u) == op; };
            s.layers[il].gate = t->op == GGML_OP_SOFT_MAX ? layer::SOFTMAX : unary(t, GGML_UNARY_OP_SIGMOID) ? layer::SIGMOID :
                t->op == GGML_OP_SQRT && unary(t->src[0], GGML_UNARY_OP_SOFTPLUS) ? layer::SQRT_SOFTPLUS : t->op == GGML_OP_MUL_MAT ? layer::NONE : layer::OTHER;
        }
        return false;
    }
    if (is("ffn_moe_probs_biased")) {
        layer & l = s.layers[il];
        if (ask && l.bias.empty()) {
            l.bias = values(t->src[1]);
            GGML_ASSERT(l.gate != layer::OTHER && "this gating function with a bias is not known here");
        }
        return false;
    }
    if (is("ffn_moe_topk")) {
        if (ask) {
            return true;
        }
        layer & l = s.layers[il];
        GGML_ASSERT(l.router && !s.logits.empty() && t->type == GGML_TYPE_I32);
        l.n_used = (int) t->ne[0];
        std::vector<uint8_t> raw(ggml_nbytes(t));
        ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
        std::vector<std::vector<int>> real(t->ne[1]);
        for (int64_t i = 0; i < t->ne[1]; i++) {
            const int32_t * p = (const int32_t *) (raw.data() + i*t->nb[1]);
            real[i].assign(p, p + l.n_used);
        }
        evaluate(s, il, real);
        s.last.swap(s.input);
        s.last_il = il;
        s.logits.clear();
        return true;
    }
    return false;
}

static void table(const state & s, const std::vector<double> & sizes) {
    double bytes = 0;
    int    n_layers = 0, n_expert = 0, n_used = 0;
    bool   any_in_ram = false;
    for (const auto & [il, l] : s.layers) {
        any_in_ram = any_in_ram || l.in_ram;
    }
    const auto counts = [&](const layer & l) { return l.router && (l.in_ram || !any_in_ram); };
    for (const auto & [il, l] : s.layers) {
        if (counts(l)) {
            n_layers++;
            bytes   += l.bytes;
            n_expert = l.n_expert;
            n_used   = l.n_used;
        }
    }
    printf("\n%zu tokens; %d layers%s with %d experts each, %d used by a token; %.1f GB, %.2f MB an expert in the mean\n",
        s.tokens.size(), n_layers, any_in_ram ? " whose experts lie in system memory," : ",", n_expert, n_used, bytes/1e9, bytes/1e6/std::max(1, n_layers*n_expert));
    printf("control: the routers on their own input name %.2f %% of the choices\n", 100.0*s.same/std::max(1L, s.all));
    if (s.of[0] == 0) {
        printf("no layer follows another one: nothing to guess\n");
        return;
    }
    printf("choices of the next layer among as many first guesses:");
    for (int f = 0; f < N_FORMS; f++) {
        if (s.of[f] > 0) {
            printf("%s %s %.1f %%", f ? "," : "", FORM[f], 100.0*s.hit[f]/s.of[f]);
        }
    }
    if (s.of[1] == 0) {
        printf(" (this model has no single norm in front of a router to exchange)");
    }
    const int firsts[3] = { n_used, n_used*3/2, 2*n_used };
    printf("\n\nof the missing experts found | experts read in vain, a layer; by the number of guesses that are looked at\n");
    printf("%7s %15s %10s  %-28s", "GB", "missing a token", "from token", "");
    for (const int n : firsts) {
        printf(" %8d guesses", n);
    }
    printf("\n");
    for (const double gb : sizes) {
        std::map<std::pair<int, int>, long> when; // (layer, expert): last use
        std::map<long, std::pair<int, int>> order;
        double used = 0;
        long   now = 0, missing = 0, n_layer = 0, found[N_FORMS][3] = {}, vain[N_FORMS][3] = {};
        size_t from = 0;
        bool   full = false;
        for (size_t t = 0; t < s.tokens.size(); t++) {
            if (!full) {
                from = t + 1;
            }
            const bool count = full && t >= s.tokens.size()/4;
            if (full && !count) {
                from = t + 1;
            }
            for (const auto & [il, c] : s.tokens[t]) {
                const layer & l = s.layers.at(il);
                if (!counts(l)) {
                    continue;
                }
                if (count) {
                    n_layer++;
                    for (const int e : c.real) {
                        missing += !when.count({ il, e });
                    }
                    for (int f = 0; f < N_FORMS; f++) {
                        for (size_t i = 0; i < c.guess[f].size(); i++) {
                            const int e = c.guess[f][i].first;
                            if (when.count({ il, e })) {
                                continue;
                            }
                            const bool right = std::find(c.real.begin(), c.real.end(), e) != c.real.end();
                            for (int k = 0; k < 3; k++) {
                                if ((int) i < firsts[k]) {
                                    (right ? found : vain)[f][k]++;
                                }
                            }
                        }
                    }
                }
                for (const int e : c.real) {
                    const auto it = when.find({ il, e });
                    if (it != when.end()) {
                        order.erase(it->second);
                    } else {
                        used += l.bytes/l.n_expert;
                    }
                    when[{ il, e }] = ++now;
                    order[now] = { il, e };
                }
                while (used > gb*1e9 && !order.empty()) {
                    const auto [i, e] = order.begin()->second;
                    used -= s.layers.at(i).bytes/s.layers.at(i).n_expert;
                    when.erase({ i, e });
                    order.erase(order.begin());
                    full = true;
                }
            }
        }
        const size_t n = s.tokens.size() - from;
        if (from >= s.tokens.size() || missing == 0) {
            printf("%7.1f   never full\n", gb);
            continue;
        }
        for (int f = 0; f < N_FORMS; f++) {
            if (s.of[f] == 0) {
                continue;
            }
            if (f == 0) {
                printf("%7.1f %15.1f %10zu", gb, (double) missing/n, from);
            } else {
                printf("%7s %15s %10s", "", "", "");
            }
            printf("  %-28s", FORM[f]);
            for (int k = 0; k < 3; k++) {
                printf("  %5.1f %% | %5.2f", 100.0*found[f][k]/missing, (double) vain[f][k]/n_layer);
            }
            printf("\n");
        }
    }
}

int main(int argc, char ** argv) {
    common_params params;
    common_init();
    params.n_ctx = 0;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    std::vector<double> sizes = { 12, 22, 32, 54.5, 86 };
    if (const char * e = getenv("EXPERTS_GUESS_GB")) {
        sizes.clear();
        std::istringstream in(e);
        for (double x; in >> x;) {
            sizes.push_back(x);
        }
    }
    llama_backend_init();
    llama_numa_init(params.numa);
    state s;
    s.cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(s.cpu, std::max(1, params.cpuparams_batch.n_threads > 0 ? params.cpuparams_batch.n_threads : params.cpuparams.n_threads));
    params.cb_eval           = callback;
    params.cb_eval_user_data = &s;
    params.warmup            = false;
    auto init = common_init_from_params(params);
    llama_model   * model = init->model();
    llama_context * ctx   = init->context();
    if (!model || !ctx) {
        return 1;
    }
    std::vector<llama_token> tokens;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    if (llama_vocab_type(vocab) == LLAMA_VOCAB_TYPE_NONE) {
        std::mt19937 rng(7);
        for (int i = 0; i < 400; i++) {
            tokens.push_back((llama_token) (rng() % llama_vocab_n_tokens(vocab)));
        }
    } else {
        tokens = common_tokenize(ctx, params.prompt, true, false);
    }
    tokens.resize(std::min<size_t>(tokens.size(), llama_n_ctx(ctx)));
    if (tokens.empty()) {
        LOG_ERR("%s: no text (-f FILE)\n", __func__);
        return 1;
    }
    const int n_ubatch = (int) llama_n_ubatch(ctx);
    for (size_t at = 0; at < tokens.size(); at += n_ubatch) {
        common_batch batch(ctx);
        for (size_t i = at; i < std::min(tokens.size(), at + n_ubatch); i++) {
            // an output for every token: the last layers then compute all of them
            batch.add(tokens[i], (llama_pos) i, 0, true);
        }
        s.first   = at;
        s.last_il = -2; // no layer yet
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            LOG_ERR("%s: failed at token %zu\n", __func__, at);
            return 1;
        }
    }
    table(s, sizes);
    if (const char * path = getenv("EXPERTS_GUESS_OUT")) {
        FILE * f = fopen(path, "w");
        if (!f) {
            LOG_ERR("%s: cannot write %s\n", __func__, path);
            return 1;
        }
        for (const auto & [il, l] : s.layers) {
            fprintf(f, "layer %d %d %.0f %d\n", il, l.n_expert, l.bytes, l.in_ram);
        }
        for (size_t t = 0; t < s.tokens.size(); t++) {
            for (const auto & [il, c] : s.tokens[t]) {
                fprintf(f, "%zu %d", t, il);
                for (const int e : c.real) {
                    fprintf(f, " %d", e);
                }
                for (const int form : { 1, 3 }) {
                    fprintf(f, " |");
                    for (const auto & [e, score] : c.guess[form]) {
                        fprintf(f, " %d:%.4g", e, score);
                    }
                }
                fprintf(f, "\n");
            }
        }
        fclose(f);
    }
    ggml_backend_free(s.cpu);
    llama_backend_free();
    return 0;
}
