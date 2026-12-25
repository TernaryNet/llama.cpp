// The causal convolution over the tokens of a recurrent layer is four nodes: the CONCAT of its state and its input, a copy of
// the last columns to the state of the next batch, SSM_CONV and SILU. The CPU backend computes them in one step where the graph
// allows it. Every output must have the bits that the nodes give one by one.
//
// Each graph runs twice: as it is, and with the CONCAT marked as an output, which rules the step out. The step leaves the
// columns of the CONCAT that nobody reads as they are. The test fills them with a pattern before, so it sees whether the step
// was taken: it has to be in graphs of the form that the models have, and it must not be where it would be wrong (another node
// reads the CONCAT, or writes into the input's memory before SSM_CONV comes to read it, ...), or where the backend could not say
// so: the CONCAT and, without the SILU, SSM_CONV need a node behind them that has nothing to compute.
//
// With GGML_CPU_DISABLE_FUSION=1 no graph may take the step. All tensors lie in allocations of their own.

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

enum form {
    SILU,              // the form in the models, each output in memory of its own
    SILU_ON_X,         // ... all outputs in the place of the input
    SILU_ON_CONV,      // ... SILU in place
    NO_SILU,           // the output of SSM_CONV (or a RESHAPE of it) is the end
    NO_SILU_ON_X,
    CONV_READ_TWICE,   // SILU and another node read the output of SSM_CONV
    CONV_IS_OUTPUT,    // the output of SSM_CONV is an output of the graph
    SILU_ON_CAT,       // the output of SILU lies where the CONCAT lay
    SILU_ACROSS_X,     // ... or partly where the input lay
    CONV_ACROSS_X,     // the output of SSM_CONV, which nobody reads but SILU, lies partly on the input
    OTHER_ACTIVATION,
    RESHAPED,          // a RESHAPE between SSM_CONV and SILU
    RESHAPED_ON_X,     // ... and all outputs in the place of the input
    RESHAPE_READ_TWICE, // SILU and another node read that RESHAPE
    RESHAPE_IS_OUTPUT,
    OTHER_SILU,        // the SILU of another tensor comes first
    OTHER_RESHAPED,    // ... with a RESHAPE before it
    SILU_NOT_SELECTED, // the SILU is not to be computed
    SILU_ON_TAPS,      // the output of SILU lies in the place of the taps
    X_APART,           // the tokens of the input have room between them
    // the library computes the nodes of the rest one by one. The first would do in one step as well, the others would not:
    LATE_READER,       // the last columns of the CONCAT are read once more after SSM_CONV
    X_WRITTEN,         // a node before SSM_CONV writes into the memory of the input
    X_WRITTEN_IN_PLACE,
    CAT_READ,          // another node reads the whole CONCAT before SSM_CONV
    CAT_READ_LATER,    // ... or after it
    WIDE_VIEW,         // ... or one column more than the last ones
    ROW_VIEW,          // ... or some of its rows
    CAT_WRITTEN,       // a node writes into the CONCAT
    NO_SILU_ACROSS_X,  // the output of SSM_CONV is the end and lies partly on the input
    NO_SILU_ON_X_APART, // the output of SSM_CONV is the end, has no room between the tokens and lies on an input that has
    SEQS_APART_ON_X,   // all outputs lie on an input with room between its sequences (with one sequence this is SILU_ON_X)
    DIAGONAL_VIEW,     // a view that begins in the last columns and leaves them
    X_BY_CHANNELS,     // the tokens of a channel are side by side in the input
    STATE_BY_TOKENS,   // the channels of a token are side by side in the state
    LONGER_STATE,      // a column more than SSM_CONV needs
    NO_CONV,           // no SSM_CONV after the CONCAT, whose last columns are the only ones that are read
    WORK_BEHIND_CAT,   // the node behind the CONCAT has something to compute
    NO_STORE,          // ... and is SSM_CONV: nobody reads the last columns
    N_FORMS,
    // checked with many distances: all outputs begin some values before or after the input and lie on a part of it
    SILU_MOVED = N_FORMS,
    NO_SILU_MOVED,
    RESHAPED_MOVED,
    X_APART_MOVED,     // ... of an input with room between its tokens
    SEQS_APART_MOVED,  // ... of an input with room between its sequences
    N_FORMS_ALL,
};

static const char * form_names[N_FORMS_ALL] = {
    "SILU", "SILU on x", "SILU in place", "no SILU", "no SILU on x", "SSM_CONV read twice", "SSM_CONV an output", "SILU on CONCAT",
    "SILU across x", "SSM_CONV across x", "GELU", "RESHAPE before SILU", "RESHAPE before SILU on x", "RESHAPE read twice", "RESHAPE an output",
    "another SILU first", "another RESHAPE and SILU first", "SILU not selected", "SILU on the taps", "x with room between tokens",
    "last columns read later", "x written", "x written in place", "CONCAT read", "CONCAT read later", "view of one more column", "view of rows",
    "CONCAT written", "no SILU across x", "no SILU on x with room between tokens", "SILU on x with room between sequences", "diagonal view", "x by channels", "state by tokens", "longer state",
    "no SSM_CONV", "work right behind CONCAT", "SSM_CONV right behind CONCAT", "SILU moved", "no SILU moved", "RESHAPE before SILU moved",
    "SILU moved, x with room between tokens", "SILU moved, x with room between sequences",
};

// Forms whose step ends with SSM_CONV. It is there if the node behind that has nothing to compute, as a RESHAPE of the output.
static bool ends_with_conv(const form f) {
    switch (f) {
        case NO_SILU:
        case NO_SILU_ON_X:
        case NO_SILU_ACROSS_X:
        case NO_SILU_ON_X_APART:
        case NO_SILU_MOVED:
        case CONV_READ_TWICE:
        case CONV_IS_OUTPUT:
        case SILU_ON_CAT:
        case SILU_ACROSS_X:
        case SILU_ON_TAPS:
        case OTHER_ACTIVATION:
        case OTHER_SILU: return true;
        default:         return false;
    }
}

struct shape {
    int64_t n_ch;  // channels
    int64_t n_t;   // tokens
    int64_t taps;
    int64_t n_seq;
};

static constexpr uint32_t PATTERN = 0x7fc12345; // a NaN that no sum gives

struct rng_t {
    std::mt19937 gen;
    explicit rng_t(uint32_t seed) : gen(seed) {}
    // values of a few sizes, now and then a zero of either sign
    float value() {
        const uint32_t r = gen();
        if (r % 97 == 0) {
            return r % 2 ? 0.0f : -0.0f;
        }
        return ((float) (int32_t) gen()/2147483648.0f)*(r % 13 == 0 ? 60.0f : r % 7 == 0 ? 1e-3f : 3.0f);
    }
};

struct outcome {
    std::vector<std::vector<uint8_t>> outs;
    enum { NODES, STEP, MIXED, UNKNOWN } taken; // by the columns of the CONCAT that nobody reads (UNKNOWN: y lies on all of them)
};

struct graph {
    ggml_context * ctx;
    std::vector<std::unique_ptr<uint8_t[]>> mem;
    rng_t rng;

    explicit graph(uint32_t seed) : rng(seed) {
        ggml_init_params ip = { 512*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ctx = ggml_init(ip);
    }
    ~graph() {
        ggml_free(ctx);
    }

    // memory of its own, filled with the pattern
    ggml_tensor * own(ggml_tensor * t) {
        const size_t n = ggml_nbytes(t);
        mem.emplace_back(new uint8_t[n]);
        t->data = mem.back().get();
        for (size_t i = 0; i + 4 <= n; i += 4) {
            memcpy((char *) t->data + i, &PATTERN, 4);
        }
        return t;
    }

    ggml_tensor * input(int64_t n0, int64_t n1 = 1, int64_t n2 = 1) {
        ggml_tensor * t = own(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n0, n1, n2));
        for (int64_t i = 0; i < n0*n1*n2; i++) {
            ((float *) t->data)[i] = rng.value();
        }
        return t;
    }

    static ggml_tensor * on(ggml_tensor * t, void * data) {
        t->data = data;
        return t;
    }
};

static std::vector<uint8_t> bytes(const ggml_tensor * t) {
    return std::vector<uint8_t>((const uint8_t *) t->data, (const uint8_t *) t->data + ggml_nbytes(t));
}

// reshaped: a RESHAPE behind SSM_CONV in the forms of ends_with_conv()
// moved: how many values the outputs of the forms ..._MOVED begin after the input (before it if negative)
static outcome run(const shape & s, const form f, const bool step, const int n_threads, const int n_between, const bool reshaped,
                   const int64_t moved) {
    graph g(1234 + 7*f + 31*(uint32_t) s.n_ch + (uint32_t) s.n_t);
    ggml_context * ctx = g.ctx;
    const int64_t n = s.taps - 1;

    // (across x: with room for an output that begins one row after it)
    const bool    across = f == SILU_ACROSS_X || f == CONV_ACROSS_X || f == NO_SILU_ACROSS_X;
    const int64_t row    = s.n_ch + (f == X_APART || f == NO_SILU_ON_X_APART || f == X_APART_MOVED ? 7 : 0);
    const int64_t seq    = s.n_t + (f == SEQS_APART_ON_X || f == SEQS_APART_MOVED ? 2 : 0);
    ggml_tensor * x_mem = g.input(row*(seq*s.n_seq + across) + std::abs(moved));
    ggml_tensor * x     = ggml_view_3d(ctx, x_mem, s.n_ch, s.n_t, s.n_seq, row*sizeof(float), row*seq*sizeof(float),
                                       std::max<int64_t>(0, -moved)*sizeof(float));
    // (on the taps: with room for the output behind them)
    ggml_tensor * w     = f == SILU_ON_TAPS ? ggml_view_2d(ctx, g.input(s.n_ch*(s.taps + s.n_t*s.n_seq)), s.taps, s.n_ch, s.taps*sizeof(float), 0) :
                                              g.input(s.taps - (f == LONGER_STATE), s.n_ch);
    ggml_tensor * cache = g.input(n*s.n_ch*s.n_seq);
    ggml_tensor * other = g.input(s.n_ch);

    ggml_tensor * state = f == STATE_BY_TOKENS ? ggml_transpose(ctx, ggml_reshape_3d(ctx, cache, s.n_ch, n, s.n_seq)) :
                                                 ggml_reshape_3d(ctx, cache, n, s.n_ch, s.n_seq);
    ggml_tensor * x_t   = f == X_BY_CHANNELS   ? ggml_reshape_3d(ctx, x_mem, s.n_t, s.n_ch, s.n_seq) : ggml_transpose(ctx, x);
    ggml_tensor * cat   = g.own(ggml_concat(ctx, state, x_t, 0));
    if (!step) {
        ggml_set_output(cat);
    }
    // the last columns become the state, in the place of the old one
    ggml_tensor * last  = ggml_view_3d(ctx, cat, n, s.n_ch, s.n_seq, cat->nb[1], cat->nb[2], s.n_t*sizeof(float));
    ggml_tensor * store = ggml_cpy(ctx, last, ggml_view_1d(ctx, cache, n*s.n_ch*s.n_seq, 0));

    std::vector<ggml_tensor *> outs = { f == NO_STORE ? cache : store };
    std::vector<ggml_tensor *> first, before, after;
    const auto extra = [&](std::vector<ggml_tensor *> & list, ggml_tensor * t) {
        list.push_back(t);
        outs.push_back(t);
    };
    for (int i = 0; i < n_between; i++) {
        before.push_back(g.own(ggml_scale(ctx, i ? before.back() : other, 0.75f)));
    }

    ggml_tensor * conv = ggml_ssm_conv(ctx, cat, w);
    switch (f) {
        case SILU_ON_X:
        case NO_SILU_ON_X:
        case RESHAPED_ON_X:
        case SEQS_APART_ON_X:
        case NO_SILU_ON_X_APART: graph::on(conv, x->data); break;
        case CONV_ACROSS_X:
        case NO_SILU_ACROSS_X: graph::on(conv, (float *) x->data + s.n_ch); break;
        case SILU_MOVED:
        case RESHAPED_MOVED:
        case X_APART_MOVED:
        case SEQS_APART_MOVED:
        case NO_SILU_MOVED: graph::on(conv, (float *) x->data + moved); break;
        default:            g.own(conv); break;
    }

    ggml_tensor * r   = ggml_reshape_2d(ctx, conv, s.n_ch, ggml_nelements(conv)/s.n_ch); // (for the forms that have it)
    ggml_tensor * sum = ends_with_conv(f) && reshaped ? r : conv;
    ggml_tensor * y   = sum;
    switch (f) {
        case NO_SILU:
        case NO_SILU_ON_X:
        case NO_SILU_ON_X_APART:
        case NO_SILU_ACROSS_X:
        case NO_SILU_MOVED:    break;
        case OTHER_ACTIVATION: y = g.own(ggml_gelu(ctx, sum)); break;
        case NO_CONV:          y = g.own(ggml_silu(ctx, other)); break;
        case RESHAPED:
        case RESHAPE_READ_TWICE:
        case RESHAPE_IS_OUTPUT: y = g.own(ggml_silu(ctx, r)); break;
        case RESHAPED_ON_X:
        case RESHAPED_MOVED:   y = graph::on(ggml_silu(ctx, r), conv->data); break;
        default:               y = ggml_silu(ctx, sum); break;
    }
    if (y->data == nullptr) {
        switch (f) {
            case SILU_ON_X:
            case SEQS_APART_ON_X:
            case SILU_MOVED:
            case X_APART_MOVED:
            case SEQS_APART_MOVED:
            case SILU_ON_CONV:  graph::on(y, conv->data); break;
            case SILU_ON_TAPS:  graph::on(y, w->data); break;
            case SILU_ON_CAT:   graph::on(y, cat->data); break;
            case SILU_ACROSS_X: graph::on(y, (float *) x->data + s.n_ch); break;
            default:            g.own(y); break;
        }
    }

    switch (f) {
        case CONV_READ_TWICE:    extra(after, g.own(ggml_scale(ctx, conv, 2.0f))); break;
        case CONV_IS_OUTPUT:     ggml_set_output(conv); outs.push_back(conv); break;
        case RESHAPE_READ_TWICE: extra(after, g.own(ggml_scale(ctx, r, 2.0f))); break;
        case RESHAPE_IS_OUTPUT:  r->flags |= GGML_TENSOR_FLAG_OUTPUT; outs.push_back(conv); break; // (ggml_set_output would mark conv as well)
        case LATE_READER:        extra(after, g.own(ggml_scale(ctx, last, 2.0f))); break;
        case X_WRITTEN:          extra(before, graph::on(ggml_scale(ctx, other, 2.0f), (float *) x->data + s.n_ch*(s.n_t - 5))); outs.pop_back(); break;
        case X_WRITTEN_IN_PLACE: extra(before, ggml_scale_inplace(ctx, x, 2.0f)); outs.pop_back(); break;
        case CAT_READ:           extra(before, g.own(ggml_scale(ctx, cat, 2.0f))); break;
        case CAT_READ_LATER:     extra(after,  g.own(ggml_scale(ctx, cat, 2.0f))); break;
        case WORK_BEHIND_CAT: { // (scaled before the state is stored)
            ggml_tensor * t = g.own(ggml_scale(ctx, other, 2.0f));
            outs.push_back(t);
            first = { cat, t };
        } break;
        case WIDE_VIEW:
            extra(before, g.own(ggml_scale(ctx, ggml_view_3d(ctx, cat, n + 1, s.n_ch, s.n_seq, cat->nb[1], cat->nb[2], (s.n_t - 1)*sizeof(float)), 2.0f)));
            break;
        case ROW_VIEW:
            extra(before, g.own(ggml_scale(ctx, ggml_view_2d(ctx, cat, cat->ne[0], 1, cat->nb[1], (s.n_ch - 1)*cat->nb[1]), 2.0f)));
            break;
        case CAT_WRITTEN:
            before.push_back(ggml_scale_inplace(ctx, last, 2.0f));
            break;
        case DIAGONAL_VIEW: // (a column earlier in every row)
            extra(before, g.own(ggml_scale(ctx, ggml_view_2d(ctx, cat, 1, std::min(s.n_ch, n + 2), cat->nb[1] - sizeof(float),
                                                             (s.n_t + n - 1)*sizeof(float)), 2.0f)));
            break;
        case OTHER_SILU:
        case OTHER_RESHAPED: {
            ggml_tensor * t = g.own(ggml_silu(ctx, f == OTHER_SILU ? other : ggml_reshape_2d(ctx, other, 1, s.n_ch)));
            outs.push_back(t);
            before.push_back(sum);
            before.push_back(t);
        } break;
        default: break;
    }
    // (the output of a node that is not computed keeps the pattern)
    outs.push_back(y);
    if (f == SILU_NOT_SELECTED) {
        outs.push_back(conv);
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    for (ggml_tensor * t : first) {
        ggml_build_forward_expand(gf, t);
    }
    if (f != NO_STORE) {
        ggml_build_forward_expand(gf, store);
    }
    for (ggml_tensor * t : before) {
        ggml_build_forward_expand(gf, t);
    }
    ggml_build_forward_expand(gf, y);
    for (ggml_tensor * t : after) {
        ggml_build_forward_expand(gf, t);
    }
    if (f == SILU_NOT_SELECTED) {
        y->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
    }

    ggml_cplan plan = ggml_graph_plan(gf, n_threads, nullptr);
    std::vector<uint8_t> work(plan.work_size + 64);
    plan.work_data = work.data();
    GGML_ASSERT(ggml_graph_compute(gf, &plan) == GGML_STATUS_SUCCESS);

    outcome o = {};
    for (const ggml_tensor * t : outs) {
        o.outs.push_back(bytes(t));
    }
    // the columns between the first and the last ones, where y does not lie on them
    int64_t n_same = 0, n_all = 0;
    const char * y0 = (const char *) y->data, * y1 = y0 + ggml_nbytes(y);
    for (int64_t q = 0; q < s.n_seq; q++) {
        for (int64_t c = 0; c < s.n_ch; c++) {
            for (int64_t t = n; t < s.n_t; t++) {
                const char * p = (const char *) cat->data + q*cat->nb[2] + c*cat->nb[1] + t*cat->nb[0];
                if (p < y0 || p >= y1) {
                    n_same += memcmp(p, &PATTERN, 4) == 0;
                    n_all++;
                }
            }
        }
    }
    o.taken = n_all == 0 ? outcome::UNKNOWN : n_same == n_all ? outcome::STEP : n_same == 0 ? outcome::NODES : outcome::MIXED;
    return o;
}

int main() {
    // as in the library: the step is there where SSM_CONV's sums are fused multiply-adds of whole vectors
#if defined(__aarch64__) || defined(_M_ARM64)
    bool has_step = ggml_cpu_has_neon();
#else
    bool has_step = ggml_cpu_has_avx512() || (ggml_cpu_has_avx2() && ggml_cpu_has_fma());
#endif
    const char * env = getenv("GGML_CPU_DISABLE_FUSION");
    if (env && atoi(env) == 1) {
        has_step = false;
    }

    int n_run = 0, n_step = 0, n_fail = 0;
    enum { NO, YES, EITHER };
    const auto check = [&](const shape & s, const form f, const int n_threads, const int n_between, const int expected,
                           const bool reshaped = true, const int64_t moved = 0) {
        const outcome a = run(s, f, true,  n_threads, n_between, reshaped, moved);
        const outcome b = run(s, f, false, n_threads, n_between, reshaped, moved);
        const char * bad = nullptr;
        if (b.taken != outcome::NODES && b.taken != outcome::UNKNOWN) {
            bad = "the reference took the step";
        } else if (a.taken == outcome::MIXED) {
            bad = "some of the columns between are written";
        } else if (a.taken != outcome::UNKNOWN && (a.taken == outcome::STEP) != (has_step && expected == YES) && !(has_step && expected == EITHER)) {
            bad = a.taken == outcome::STEP ? "the step was taken" : "the step was not taken";
        }
        for (size_t i = 0; i < a.outs.size() && !bad; i++) {
            if (a.outs[i] != b.outs[i]) {
                bad = i == 0 ? "another state" : "another output";
            }
        }
        n_run++;
        n_step += a.taken == outcome::STEP;
        if (bad) {
            n_fail++;
            printf("FAIL: %s%s by %d, %d channels, %d tokens, %d taps, %d sequences, %d threads, %d nodes between: %s\n", form_names[f],
                ends_with_conv(f) && !reshaped ? " without RESHAPE" : "", (int) moved, (int) s.n_ch, (int) s.n_t, (int) s.taps,
                (int) s.n_seq, n_threads, n_between, bad);
        }
    };

    // 1, 2, 4 and 5 threads in turn. More threads than cores wait for each other's turn at every node, which takes long: where
    // there are not enough cores only every 16th of those graphs has them
    const int n_cores = std::max(1, (int) std::thread::hardware_concurrency());
    const auto threads_of = [&](const int i) {
        static const int threads[] = { 1, 2, 4, 5 };
        return threads[i % 4] <= n_cores || (i/4) % 16 == 0 ? threads[i % 4] : std::min(threads[i % 2], n_cores);
    };
    int k = 0;
    for (int64_t n_ch : { 1, 15, 16, 17, 100, 1023, 1024, 1040, 2100 }) {
        for (int64_t n_t : { 8, 9, 10, 11, 16, 19, 35, 70 }) {
            for (int64_t taps : { 2, 3, 4 }) {
                for (int i = 0; i < N_FORMS; i++, k++) {
                    const form f = (form) i;
                    // every form with every number of taps, the other choices in turn
                    if (n_ch > 1000 && k % 3 != 0) {
                        continue;
                    }
                    const shape s = { n_ch, n_t, taps, 1 + (k/5) % 2 };
                    // (with one channel these two are like the first form)
                    const bool usual = (n_ch == 1 && (f == DIAGONAL_VIEW || f == STATE_BY_TOKENS)) || (s.n_seq == 1 && f == SEQS_APART_ON_X);
                    const bool reshaped = !ends_with_conv(f) || (k/3) % 4 != 0;
                    check(s, f, threads_of(k), k % 3, (f < LATE_READER || usual) && reshaped ? YES : NO, reshaped);
                }
            }
        }
    }
    // Outputs that lie on inputs of other tokens, a number of whole tokens and some channels away. The step is there from some
    // distance on. How far that is is the library's choice: the test wants it for 24 tokens, and not for fewer than 8.
    for (int64_t n_ch : { 1, 16, 45, 1040, 2100 }) {
        for (int64_t n_t : { 17, 40, 75, 130 }) {
            for (int64_t tokens : { 0, 1, 2, 7, 8, 9, 10, 11, 12, 15, 17, 18, 19, 23, 24, 37, 39, 41, 62, 74, 80, 129, 131, 200 }) {
                for (int64_t channels : { (int64_t) 0, (int64_t) 1, n_ch/2, n_ch - 1 }) {
                    for (int side : { -1, 1 }) {
                        const shape s = { n_ch, n_t, 2 + k % 3, 1 + (k/3) % 2 };
                        const int64_t moved = tokens*n_ch + channels;
                        k++;
                        if (moved == 0 || (n_ch > 1000 && k % 5 != 0)) {
                            continue;
                        }
                        static const form forms[] = { NO_SILU_MOVED, SILU_MOVED, RESHAPED_MOVED, SILU_MOVED, X_APART_MOVED, SEQS_APART_MOVED };
                        const form f = forms[(k/2) % 6];
                        // values from the first one of the input to the last one, and of the output
                        const int64_t row   = n_ch + (f == X_APART_MOVED ? 7 : 0);
                        const int64_t seq   = n_t + (f == SEQS_APART_MOVED ? 2 : 0);
                        const int64_t len_x = row*(seq*(s.n_seq - 1) + n_t - 1) + n_ch;
                        const int64_t len_y = n_ch*n_t*s.n_seq;
                        const bool    apart = moved >= (side > 0 ? len_x : len_y);
                        const bool    same  = f != X_APART_MOVED && (f != SEQS_APART_MOVED || s.n_seq == 1);
                        check(s, f, threads_of(k/7), k % 3,
                            apart || (same && moved >= 24*n_ch) ? YES : !same || moved < 8*n_ch ? NO : EITHER, true, side*moved);
                    }
                }
            }
        }
    }
    // shapes that take the usual way: too few tokens, more taps, SSM_CONV too far away
    for (int64_t n_t : { 1, 2, 3, 7 }) {
        check({ 100, n_t, 4, 1 }, SILU, 2, 0, NO);
        check({ 100, n_t, 2, 2 }, SILU_ON_X, 4, 1, NO);
    }
    check({ 100, 40, 5, 1 }, SILU, 2, 0, NO);
    check({ 100, 40, 1 + 4, 2 }, SILU_ON_X, 4, 0, NO);
    check({ 100, 40, 4, 1 }, SILU, 2, 100, NO);

    printf("%s: %d graphs, %d of them with the convolution in one step%s\n", n_fail ? "FAILED" : "OK", n_run, n_step,
        has_step ? "" : " (it is not in this build, or switched off)");
    return n_fail ? 1 : 0;
}
