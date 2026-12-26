// The CPU backend's GATED_DELTA_NET that writes its new states straight into the memory cells of a recurrent model, against the same
// graph node by node, bit for bit (memcmp).
//
// src/models/delta-net-base.cpp copies the states behind the outputs of the operation into the cells with a CPY. The backend may take
// both in one step and leave the part of the output where the states would lie unwritten. The old states may lie in the same cells.
//
// The reference is the same graph with the operation's result marked as an output: it must then exist as a whole. Before a run the
// memory of the result holds a pattern; where the pattern is still there behind the outputs, the step was taken. It must have been,
// except
//   - with GGML_CPU_DISABLE_FUSION=1 (never then, and everything must be right all the same)
//   - in the forms from FORM_FIRST_BROKEN on: each breaks one condition
// The cells around the target must keep their bytes. The numbers of threads give every kind of share: some heads, one head, and parts
// of one.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "cpu-threads.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

struct shape {
    int64_t S, Hk, Hv; // the size of a head, the heads of the keys and of the values
    int64_t T, B;      // tokens, sequences
    bool    kda;       // a gate for each channel
    int64_t P;         // pending tokens to replay before the others
    bool    keep;      // the state after the replay is the one to keep
};

enum form {
    FORM_SAME,           // the new states go to the cells of the old ones
    FORM_BEHIND,         // to other cells, behind them
    FORM_BEFORE,         // before them
    FORM_GATHERED,       // the old states are a copy of cells, the target is among those
    FORM_SHAPES,         // the copied view and the target have other shapes with the same elements, and the nodes another order
    FORM_NO_READER,      // nothing reads the outputs

    FORM_FIRST_BROKEN,
    FORM_OVERLAP_CELL = FORM_FIRST_BROKEN, // the target begins one sequence behind the old states
    FORM_OVERLAP_ROW,    // one row of a state behind them
    FORM_PENDING,        // the target covers values of the tokens to replay
    FORM_VALUES,         // the target covers the values of the last token
    FORM_KEYS,           // the target covers the keys
    FORM_OUTPUTS,        // the target covers outputs
    FORM_READ_STATES,    // another node reads the copied view
    FORM_READ_VIEW,      // another view of the new states has a reader
    FORM_READ_ALL,       // another node reads the whole result
    FORM_READ_TAIL,      // a view of outputs reaches one float into the states
    FORM_READ_FAR,       // the outputs are read far behind the operation: not looked for there
    FORM_OUT_VIEW,       // the copied view is an output of the graph
    FORM_OUT_OUTPUTS,    // the view of the outputs is
    FORM_OUT_COPY,       // the copy is
    FORM_PART,           // the copy leaves out the last row
    FORM_SHIFTED,        // the copy leaves out the first row
    FORM_EARLY,          // the copy begins with a row of outputs and leaves out the last row
    FORM_F16,            // the target has another type
    FORM_GAPS,           // the target has gaps between the sequences
    FORM_TURNED,         // the copy exchanges rows and columns of the states
    FORM_HEADS,          // the copy exchanges rows and heads
    FORM_OTHER,          // the copy behind the operation is that of the operation before it
    FORM_NODE_BETWEEN,   // a node that computes something stands between the two
    FORM_NOT_COMPUTED,   // the copy is not to be computed
    FORM_NO_COPY,        // nothing follows the operation
    FORM_SNAPSHOTS,      // two states for each sequence (the older form of the operation)
    FORM_COUNT,
};

static const char * form_name(int f) {
    static const char * names[FORM_COUNT] = {
        "same cells", "cells behind", "cells before", "gathered", "other shapes", "no reader",
        "overlap by a sequence", "overlap by a row", "over pending rows", "over the values", "over the keys", "over the outputs", "states read", "another view of the states",
        "result read", "outputs and a float more", "read far behind", "copied view is an output", "outputs are an output", "copy is an output",
        "without the last row", "without the first row", "from a row of outputs on", "f16 target", "gaps", "rows and columns exchanged", "rows and heads exchanged", "the copy of another result", "a node between", "copy not computed", "no copy", "two snapshots",
    };
    return names[f];
}

static int  n_fail = 0;
static int  n_pass = 0;
static int  n_step = 0;
static bool fusion_off = false;

static std::mt19937 rng(1);

static void fill(ggml_tensor * t, float lo, float hi) {
    std::uniform_real_distribution<float> u(lo, hi);
    for (int64_t i = 0; i < ggml_nelements(t); i++) {
        ((float *) t->data)[i] = u(rng);
    }
}

struct result {
    std::vector<uint8_t> cells, seen;
    bool                 one_step;
};

static void test(const shape & s, int f, const std::vector<int> & threads) {
    const int64_t D  = s.S*s.S*s.Hv;
    const int64_t G  = s.kda ? s.S : 1;
    const int64_t nc = 3*s.B + 2 + s.S*(s.Hk + s.Hv)*(s.T + s.P)*s.B/std::max<int64_t>(D, 1); // cells, with room for an input behind the target
    const size_t  F  = sizeof(float);

    const std::string name = std::string(form_name(f)) + ": S=" + std::to_string(s.S) + " Hk=" + std::to_string(s.Hk) + " Hv=" + std::to_string(s.Hv) +
        " T=" + std::to_string(s.T) + " B=" + std::to_string(s.B) + (s.kda ? " kda" : "") + (s.P ? " P=" + std::to_string(s.P) : "") + (s.keep ? " keep" : "");

    // every tensor has memory of its own, but for the views
    ggml_init_params ip = { (size_t) (16*1024*1024 + F*(6*nc*D + 8*s.B*(2*D + (s.T + 2*s.P)*(2*s.S*s.Hk + 6*s.S*s.Hv)))), nullptr, false };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * cells = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, nc);

    const int64_t at_old = s.B; // the first cell of the old states
    const int64_t at_new = f == FORM_BEHIND ? 2*s.B : f == FORM_BEFORE ? 0 : at_old;
    size_t        offs   = at_new*D*F + (f == FORM_OVERLAP_CELL ? D*F : f == FORM_OVERLAP_ROW ? s.S*F : 0);

    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.S, s.Hk, s.T, s.B);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.S, s.Hk, s.T, s.B);
    ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.S, s.Hv, s.T, s.B);
    ggml_tensor * g = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, G,   s.Hv, s.T, s.B);
    ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,   s.Hv, s.T, s.B);
    // an input inside of the target
    const auto inside = [&](const ggml_tensor * t, size_t at) {
        GGML_ASSERT(at + ggml_nbytes(t) <= ggml_nbytes(cells));
        return ggml_view_4d(ctx, cells, t->ne[0], t->ne[1], t->ne[2], t->ne[3], t->nb[1], t->nb[2], t->nb[3], at);
    };
    if (f == FORM_VALUES || f == FORM_KEYS || f == FORM_PENDING) {
        // the target is behind the old states then, the input begins before it and ends in it
        offs = 2*s.B*D*F;
    }
    if (f == FORM_VALUES) {
        v = inside(v, offs - ggml_nbytes(v) + F*s.S);
    }
    if (f == FORM_KEYS) {
        k = inside(k, offs + s.B*D*F - F);
    }

    ggml_tensor * pk = nullptr, * pv = nullptr, * pgb = nullptr, * n_rep = nullptr;
    if (s.P > 0) {
        pk    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.S, s.Hk, s.P,   s.B);
        pv    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.S, s.Hv, s.P,   s.B);
        pgb   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, G,   s.Hv, 2*s.P, s.B);
        n_rep = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, s.B);
        if (f == FORM_PENDING) {
            pv = inside(pv, offs - F*s.S);
        }
    }

    ggml_tensor * old;
    ggml_tensor * ids = nullptr;
    if (f == FORM_GATHERED) {
        // the cells of the sequences in another order
        ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, s.B);
        for (int64_t i = 0; i < s.B; i++) {
            ((int32_t *) ids->data)[i] = (int32_t) (at_old + s.B - 1 - i);
        }
        old = ggml_reshape_4d(ctx, ggml_get_rows(ctx, cells, ids), s.S, s.S, s.Hv, s.B);
    } else {
        old = ggml_view_4d(ctx, cells, s.S, s.S, s.Hv, s.B, s.S*F, s.S*s.S*F, D*F, at_old*D*F);
    }

    const int64_t K = f == FORM_SNAPSHOTS ? 2 : 1;
    ggml_tensor * res;
    if (K > 1) {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable: 4996)
#else
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
        res = ggml_gated_delta_net(ctx, q, k, v, g, b, old, K);
#if defined(_MSC_VER)
#pragma warning(pop)
#else
#pragma GCC diagnostic pop
#endif
    } else {
        res = ggml_gated_delta_net_ext(ctx, q, k, v, g, b, old, pk, pv, pgb, n_rep, s.keep);
    }

    const size_t n_out = s.S*s.Hv*s.T*s.B*F;
    ggml_tensor * out = f == FORM_READ_TAIL ? ggml_view_1d(ctx, res, s.S*s.Hv*s.T*s.B + 1, 0) :
        ggml_view_4d(ctx, res, s.S, s.Hv, s.T, s.B, s.S*F, s.S*s.Hv*F, s.S*s.Hv*s.T*F, 0);

    // the copy
    ggml_tensor * from, * to;
    ggml_tensor * other = nullptr;
    ggml_tensor * after = nullptr;
    if (f == FORM_SHAPES) {
        from = ggml_view_4d(ctx, res, s.S, s.S, s.Hv, s.B, s.S*F, s.S*s.S*F, D*F, n_out);
        to   = ggml_view_1d(ctx, cells, D*s.B, offs);
    } else if (f == FORM_PART || f == FORM_SHIFTED) {
        from = ggml_view_1d(ctx, res, D*s.B - s.S, n_out + (f == FORM_SHIFTED ? s.S*F : 0));
        to   = ggml_view_1d(ctx, cells, D*s.B - s.S, offs);
    } else if (f == FORM_EARLY) {
        from = ggml_view_1d(ctx, res, D*s.B, n_out - s.S*F);
        to   = ggml_view_1d(ctx, cells, D*s.B, offs);
    } else if (f == FORM_TURNED) {
        from = ggml_transpose(ctx, ggml_view_4d(ctx, res, s.S, s.S, s.Hv, s.B, s.S*F, s.S*s.S*F, D*F, n_out));
        to   = ggml_view_4d(ctx, cells, s.S, s.S, s.Hv, s.B, s.S*F, s.S*s.S*F, D*F, offs);
    } else if (f == FORM_HEADS) {
        from = ggml_view_4d(ctx, res, s.S, s.Hv, s.S, s.B, s.S*s.S*F, s.S*F, D*F, n_out);
        to   = ggml_view_4d(ctx, cells, s.S, s.Hv, s.S, s.B, s.S*F, s.S*s.Hv*F, D*F, offs);
    } else if (f == FORM_OUTPUTS) {
        from = ggml_view_2d(ctx, res, D, s.B, D*F, n_out);
        to   = ggml_view_2d(ctx, res, D, s.B, D*F, 0);
    } else {
        from = ggml_view_2d(ctx, res, D, s.B, D*F, n_out);
        if (f == FORM_F16) {
            other = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, D, s.B);
            to    = ggml_view_2d(ctx, other, D, s.B, other->nb[1], 0);
        } else if (f == FORM_GAPS) {
            other = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D + 8, s.B);
            to    = ggml_view_2d(ctx, other, D, s.B, other->nb[1], 0);
        } else {
            to = ggml_view_2d(ctx, cells, D, s.B, D*F, offs);
        }
    }
    ggml_tensor * cpy = ggml_cpy(ctx, from, to);

    ggml_cgraph * gf   = ggml_new_graph(ctx);
    ggml_tensor * seen = nullptr;
    if (f == FORM_NODE_BETWEEN) {
        seen = ggml_dup(ctx, out);
        ggml_build_forward_expand(gf, seen);
    }
    if (f == FORM_SHAPES) {
        // the view of the outputs stands before the copy, and their reader right behind it
        ggml_build_forward_expand(gf, out);
    }
    if (f == FORM_OTHER) {
        // the same with other values: the last node before the copy
        ggml_build_forward_expand(gf, res);
        after = ggml_gated_delta_net_ext(ctx, q, k, k->ne[1] == v->ne[1] ? k : ggml_repeat(ctx, k, v), g, b, old, pk, pv, pgb, n_rep, s.keep);
        ggml_build_forward_expand(gf, after);
    }
    if (f == FORM_NO_COPY) {
        ggml_build_forward_expand(gf, res);
    } else {
        ggml_build_forward_expand(gf, cpy);
    }
    if (f == FORM_READ_FAR) {
        ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
        fill(x, 0.0f, 1.0f);
        for (int i = 0; i < 120; i++) {
            x = ggml_scale(ctx, x, 0.5f);
        }
        ggml_build_forward_expand(gf, x);
    }
    switch (f) {
        case FORM_READ_STATES: seen = ggml_dup(ctx, from); break;
        case FORM_READ_VIEW:   seen = ggml_dup(ctx, ggml_view_1d(ctx, res, s.S, n_out + F*(D*s.B - s.S))); break;
        case FORM_READ_ALL:    seen = ggml_sum(ctx, res); break;
        case FORM_NO_READER:
        case FORM_NODE_BETWEEN: break;
        default:               seen = ggml_dup(ctx, out); break;
    }
    if (seen) {
        ggml_build_forward_expand(gf, seen);
    }
    if (f == FORM_READ_STATES || f == FORM_READ_VIEW || f == FORM_READ_ALL) {
        // (the outputs have their reader too)
        ggml_build_forward_expand(gf, ggml_dup(ctx, out));
    }
    if (f == FORM_OUT_VIEW) {
        from->flags |= GGML_TENSOR_FLAG_OUTPUT;
    }
    if (f == FORM_OUT_OUTPUTS) {
        out->flags |= GGML_TENSOR_FLAG_OUTPUT;
    }
    if (f == FORM_OUT_COPY) {
        cpy->flags |= GGML_TENSOR_FLAG_OUTPUT;
    }
    if (f == FORM_NOT_COMPUTED) {
        cpy->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
    }

    // the inputs; those inside of the cells are cells
    fill(cells, -1.0f, 1.0f);
    fill(q, -0.3f, 0.3f);
    if (k->view_src == nullptr) { fill(k, -0.3f, 0.3f); }
    if (v->view_src == nullptr) { fill(v, -2.0f, 2.0f); }
    fill(g, -3.0f, -0.01f);
    fill(b, 0.0f, 1.0f);
    if (s.P > 0) {
        fill(pk, -0.3f, 0.3f);
        if (pv->view_src == nullptr) { fill(pv, -2.0f, 2.0f); }
        fill(pgb, -3.0f, -0.01f);
        for (int64_t i = 0; i < s.B; i++) {
            ((int32_t *) n_rep->data)[i] = (int32_t) ((s.P - i % (s.P + 1) + s.P + 1) % (s.P + 1)); // P, P - 1, ..., 0, P, ...
        }
    }
    const std::vector<uint8_t> cells0((const uint8_t *) cells->data, (const uint8_t *) cells->data + ggml_nbytes(cells));

    const auto run = [&](int n_threads, bool as_output) {
        std::copy(cells0.begin(), cells0.end(), (uint8_t *) cells->data);
        for (ggml_tensor * t : { res, seen, other, after }) {
            if (t && ggml_nbytes(t) > 0) {
                memset(t->data, 0xff, ggml_nbytes(t));
            }
        }
        const int32_t flags = res->flags;
        if (as_output) {
            res->flags |= GGML_TENSOR_FLAG_OUTPUT;
        }
        if (after) {
            after->flags = res->flags;
        }
        ggml_cplan plan = ggml_graph_plan(gf, n_threads, nullptr);
        std::vector<uint8_t> work(plan.work_size, 0xff);
        plan.work_data = work.data();
        // (one thread is planned where nothing is to be computed; in the graph of a model all threads come to every node)
        plan.n_threads = n_threads;
        GGML_ASSERT(ggml_graph_compute(gf, &plan) == GGML_STATUS_SUCCESS);
        res->flags = flags;

        result r;
        r.cells.assign((const uint8_t *) cells->data, (const uint8_t *) cells->data + ggml_nbytes(cells));
        for (const ggml_tensor * t : { seen, other, after }) {
            if (t) {
                r.seen.insert(r.seen.end(), (const uint8_t *) t->data, (const uint8_t *) t->data + ggml_nbytes(t));
            }
        }
        const uint8_t * p = (const uint8_t *) res->data;
        r.one_step = std::all_of(p + n_out, p + ggml_nbytes(res), [](uint8_t x) { return x == 0xff; });
        return r;
    };

    const auto check = [&](bool ok, const std::string & what) {
        if (ok) {
            n_pass++;
        } else if (n_fail++ < 40) {
            printf("FAIL: %s: %s\n", name.c_str(), what.c_str());
        }
    };

    const bool   states = D*s.B > 0;
    const result ref    = run(1, true);
    check(!ref.one_step || !states, "the reference has no states in its result");
    for (int wanted : threads) {
        const int nth = limit_threads(wanted);
        const result r   = run(nth, false);
        const std::string th = " (" + std::to_string(nth) + " threads)";
        check(r.cells == ref.cells, "other cells" + th);
        check(r.seen  == ref.seen,  "other outputs" + th);
        check(r.one_step == (f < FORM_FIRST_BROKEN && !fusion_off) || !states, (r.one_step ? "one step" : "not one step") + th);
        n_step += r.one_step && states;
    }

    ggml_free(ctx);
}

int main() {
    const char * env = getenv("GGML_CPU_DISABLE_FUSION");
    fusion_off = env != nullptr && atoi(env) == 1;

    const std::vector<shape> shapes = {
        // S  Hk  Hv  T  B  kda   P  keep
        {  64, 2,  4,  1, 1, false, 0, false },
        {  64, 2,  4,  1, 1, true,  0, false },
        {  64, 2,  4, 19, 1, false, 0, false },
        {  32, 1,  6,  5, 3, false, 0, false },
        {  32, 1,  6,  9, 3, true,  0, false },
        {  20, 1,  3,  4, 2, false, 0, false }, // no whole number of vector steps: a token at a time
        {  20, 1,  3,  4, 2, true,  0, false },
        {  16, 2,  2, 17, 2, false, 0, false }, // more outputs than states
        { 128, 4, 32,  3, 1, false, 0, false },
        {  64, 2,  4,  1, 3, false, 2, false }, // a replay, then the new tokens
        {  64, 2,  4,  1, 3, false, 2, true  }, // the state after the replay is kept
        {  32, 2,  4, 11, 3, true,  9, false },
        {  32, 2,  4,  3, 3, true,  9, true  },
        {  20, 1,  2,  2, 2, false, 3, true  },
    };
    const std::vector<int> threads = { 1, 2, 3, 5, 8 };

    for (const shape & s : shapes) {
        for (int f = 0; f < FORM_COUNT; f++) {
            if ((f == FORM_OVERLAP_CELL && s.B < 2) || (f == FORM_GAPS && s.B < 2) || (f == FORM_OUTPUTS && s.T < s.S) ||
                (f == FORM_PENDING && s.P == 0) || (f == FORM_SNAPSHOTS && s.P > 0)) {
                continue;
            }
            test(s, f, threads);
        }
    }
    // no tokens; and no heads or no sequences, as for a device that takes a part of them and gets none
    for (const shape & s : std::vector<shape>{
            { 64, 2, 4, 0, 2, false, 0, false },
            { 64, 2, 4, 0, 3, true,  2, false },
            { 64, 0, 0, 3, 2, false, 0, false },
            { 64, 0, 0, 3, 2, true,  2, true  },
            { 64, 2, 4, 3, 0, false, 0, false } }) {
        for (int f : { FORM_SAME, FORM_BEHIND, FORM_BEFORE, FORM_NO_READER }) {
            test(s, f, threads);
        }
    }

    if (n_fail == 0) {
        printf("OK: %d checks pass, %d runs in one step\n", n_pass, n_step);
        return 0;
    }
    printf("FAILED: %d of %d checks\n", n_fail, n_fail + n_pass);
    return 1;
}
