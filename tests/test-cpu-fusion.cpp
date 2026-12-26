// The CPU backend's fusions of MoE nodes against the same nodes one by one, bit for bit (memcmp).
//
// 1. The experts of a layer split over two stacks (src/llama-graph.cpp, build_lora_mm_id): MUL_MAT_ID + MUL_MAT_ID + ADD. A
// slot's expert is in one of the stacks and the other product skips the slot (an id < 0, a row of zeros), so the backend
// may compute both products into the memory of the sum, which the allocator puts on the first product.
// 2. All nodes of a layer's experts (src/llama-graph.cpp, build_moe_ffn), from the products with up and gate to the weighted
// sum of the experts' outputs, where the weights are in the fork's repack. The backend may compute them in one step and leave
// out all that the nodes in between would write.
//
// The reference is the same graph with the products and the sums marked as outputs: they must then exist, and nothing is
// fused. Before a run every node's memory holds a pattern: where the pattern is still there in the memory of a product (the
// second one of the stacks), the nodes were fused. They must have been, except
//   - with GGML_CPU_DISABLE_FUSION=1 (nothing is fused then, and every output must be right all the same)
//   stacks:
//   - where a slot has an expert in both stacks: the output is the sum of the two rows
//   - where the second product reads the first one's output, or the sum lies on the second product
//   - where one stack's weights are in a repack that zeroes the rows of skipped slots by itself (Q4_0)
//   one step:
//   - in the forms of moe_form from MOE_FIRST_READ on and of sum_form from SUM_MUL_READ on: each breaks one condition
//   - with more than 32 experts a token
//   - from down's product on, where an expert is in both of its stacks
// Slots: experts in both stacks, all in the first, all in the second, some in neither (zeros), one in both. Weights in
// a plain CPU buffer, in CPU_REPACK and one stack in each; one token and more, an input a token or a slot; with scales of
// the weights (a row, an expert, a stack), of which a negative one makes -0.0 of a zero, and the sum +0.0 of that. Stacks of
// a single expert. The graphs run through the scheduler, as a model's does; an eval callback that asks for the nodes must
// see each of them.
// On Arm GGML_CPU_FUSE_EXPERTS=1 asks for them (on Apple's cores two stacks at a time are on without it): this test sets it.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "cpu-threads.h"

#include <algorithm>
#include <cmath>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static ggml_backend_buffer_type_t find_repack_buft(ggml_backend_dev_t dev) {
    auto * reg = ggml_backend_dev_backend_reg(dev);
    auto fn = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    for (ggml_backend_buffer_type_t * b = fn ? fn(dev) : nullptr; b && *b; ++b) {
        if (strcmp(ggml_backend_buft_name(*b), "CPU_REPACK") == 0) {
            return *b;
        }
    }
    return nullptr;
}

static bool is_fork_type(ggml_type type) {
    return type == GGML_TYPE_T3_2 || type == GGML_TYPE_T3_3 || type == GGML_TYPE_U27_1 || type == GGML_TYPE_P5_1;
}
// whether the fork's repack takes weights of the type: Q8_0 where there is vpdpbusd, else upstream's does
static bool in_fork_repack(ggml_type type) {
    return is_fork_type(type) ||
        (type == GGML_TYPE_Q8_0 && (ggml_cpu_has_avx_vnni() || ggml_cpu_has_avx512_vnni()));
}

// random weights: random bytes with random fp16 scales for the fork's types, quantized normal numbers for the others
static std::vector<uint8_t> random_weights(const ggml_tensor * w, std::mt19937 & rng) {
    std::vector<uint8_t> out(ggml_nbytes(w));
    if (!is_fork_type(w->type)) {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> f(ggml_nelements(w));
        for (auto & v : f) {
            v = nd(rng);
        }
        if (w->type == GGML_TYPE_F32) {
            memcpy(out.data(), f.data(), out.size());
        } else {
            ggml_quantize_chunk(w->type, f.data(), out.data(), 0, ggml_nrows(w), w->ne[0], nullptr);
        }
        return out;
    }
    for (auto & b : out) {
        b = (uint8_t) rng();
    }
    std::vector<size_t> scales;
    if (w->type == GGML_TYPE_T3_3) {
        scales = {0, 2};
    } else if (w->type == GGML_TYPE_U27_1) {
        scales = {0};
    } else if (w->type == GGML_TYPE_P5_1) {
        scales = {38};
    }
    for (size_t off = 0; off < out.size(); off += ggml_type_size(w->type)) {
        for (size_t s : scales) {
            const ggml_fp16_t d = ggml_fp32_to_fp16(((rng() & 1) ? 1.0f : -1.0f)*std::ldexp(1.0f + (rng() % 64)/64.0f, -5));
            memcpy(&out[off + s], &d, sizeof(d));
        }
    }
    return out;
}

static bool holds_pattern(const ggml_tensor * t) {
    const uint8_t * p = (const uint8_t *) t->data;
    return std::all_of(p, p + ggml_nbytes(t), [](uint8_t b) { return b == 0xFF; });
}

// the bytes of the rows, without the gaps between them
static std::vector<uint8_t> bytes_of(const ggml_tensor * t) {
    const size_t n = ggml_row_size(t->type, t->ne[0]);
    std::vector<uint8_t> out(n*ggml_nrows(t));
    for (int64_t i = 0; i < ggml_nrows(t); i++) {
        const int64_t i1 = i % t->ne[1], i2 = i / t->ne[1] % t->ne[2], i3 = i / (t->ne[1]*t->ne[2]);
        memcpy(&out[i*n], (const uint8_t *) t->data + i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3], n);
    }
    return out;
}

// an eval callback that asks for some of the nodes and keeps their bytes
struct seen_nodes {
    std::vector<const ggml_tensor *>  want;
    std::vector<std::vector<uint8_t>> bytes;
};

static bool see_node(ggml_tensor * t, bool ask, void * user_data) {
    seen_nodes & s = *(seen_nodes *) user_data;
    const bool wanted = std::find(s.want.begin(), s.want.end(), t) != s.want.end();
    if (!ask && wanted) {
        s.bytes.push_back(bytes_of(t));
    }
    return ask ? wanted : true;
}

struct tester {
    ggml_backend_t             backend;
    ggml_backend_buffer_type_t repack;
    bool                       enabled; // the library may fuse
    std::mt19937               rng{1234};
    int cases = 0, fails = 0, fused = 0;
    int n_threads = 1; // of the graph computed with a work buffer of its own

    void record(const std::string & what, const std::string & error) {
        cases++;
        if (!error.empty()) {
            fails++;
            printf("  %s: %s FAIL\n", what.c_str(), error.c_str());
        }
    }

    // fills the memory of every node that is computed with the pattern
    static void fill(ggml_cgraph * gf) {
        for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
            ggml_tensor * node = ggml_graph_node(gf, i);
            if (!node->view_src && (node->flags & GGML_TENSOR_FLAG_COMPUTE)) {
                memset(node->data, 0xFF, ggml_nbytes(node));
            }
        }
    }

    using moves = std::vector<std::pair<ggml_tensor *, ggml_tensor *>>;

    // puts nodes on the memory of others, and the views where their sources are
    static void place(ggml_cgraph * gf, const moves & moved) {
        for (const auto & m : moved) {
            m.first->data = m.second->data;
        }
        for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
            ggml_tensor * node = ggml_graph_node(gf, i);
            if (node->view_src) {
                node->data = (char *) node->view_src->data + node->view_offs;
            }
        }
    }

    // computes the graph through a scheduler, every node's memory filled with the pattern before. moved: nodes to put on the
    // memory of others. work_size: of the work buffer, 0: as planned. planned: where the nodes were when the plan was made, as
    // for a backend that keeps it; null: where they are
    void compute(ggml_cgraph * gf, seen_nodes * see, const moves & moved = {}, size_t work_size = 0, const moves * planned = nullptr) {
        ggml_backend_sched_t sched = ggml_backend_sched_new(&backend, nullptr, 1, 256, false, false);
        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, gf));
        ggml_cplan old_plan = {};
        if (planned) {
            std::vector<void *> data;
            for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
                data.push_back(ggml_graph_node(gf, i)->data);
            }
            place(gf, *planned);
            old_plan = ggml_graph_plan(gf, n_threads, nullptr);
            for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
                ggml_graph_node(gf, i)->data = data[i];
            }
        }
        place(gf, moved);
        fill(gf);
        if (see) {
            ggml_backend_sched_set_eval_callback(sched, see_node, see);
        }
        if (planned) {
            std::vector<uint8_t> work(old_plan.work_size);
            old_plan.work_data = work.data();
            GGML_ASSERT(ggml_graph_compute(gf, &old_plan) == GGML_STATUS_SUCCESS);
        } else if (work_size > 0) {
            ggml_cplan plan = ggml_graph_plan(gf, n_threads, nullptr);
            GGML_ASSERT(plan.work_size >= work_size);
            std::vector<uint8_t> work(work_size);
            plan.work_size = work_size;
            plan.work_data = work.data();
            GGML_ASSERT(ggml_graph_compute(gf, &plan) == GGML_STATUS_SUCCESS);
        } else {
            GGML_ASSERT(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
        }
        // the nodes stay readable: the scheduler's buffer is freed by the caller
        scheds.push_back(sched);
    }
    std::vector<ggml_backend_sched_t> scheds;
    void free_scheds() {
        for (auto * s : scheds) {
            ggml_backend_sched_free(s);
        }
        scheds.clear();
    }
};

enum slots_mode { SLOTS_MIXED, SLOTS_FIRST, SLOTS_SECOND, SLOTS_NEITHER, SLOTS_BOTH };

// A batch that asks for no output leaves the last layer without a single slot. Its nodes have nothing to compute, the one behind
// them (a square of x) does
static ggml_tensor * node_behind(ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * x) {
    ggml_tensor * y = ggml_sqr(ctx, x);
    ggml_build_forward_expand(gf, y);
    return y;
}

static bool is_square(const ggml_tensor * y) {
    const float * a = (const float *) y->src[0]->data;
    const float * b = (const float *) y->data;
    bool ok = ggml_nelements(y) > 0;
    for (int64_t i = 0; i < ggml_nelements(y); i++) {
        ok = ok && b[i] == a[i]*a[i];
    }
    return ok;
}

// how the sum is built: as the model does; with the second product reading the first one's output (K == M); second + first
enum graph_form { FORM_MODEL, FORM_CHAIN, FORM_SWAPPED };

struct stacks_case {
    ggml_type  type[2];
    bool       repacked[2];
    int64_t    K, M, ne11, ntok;
    slots_mode slots;
    graph_form form   = FORM_MODEL;
    int        scales = 0; // of the weights: 1 a row and expert, 2 an expert, 3 a stack
};

static void test_expert_stacks(tester & t, const stacks_case & c, const std::vector<int> & threads) {
    const int64_t E = 6, U = 4;
    ggml_init_params ip = { 64*ggml_tensor_overhead() + 4*ggml_graph_overhead(), nullptr, true };

    std::string what = "stacks";
    ggml_context *        ctx_w[2];
    ggml_backend_buffer_t buf_w[2];
    ggml_tensor *         w[2];
    bool                  packed = true; // the repack buffer has a layout for the weights that go into it
    bool                  knows  = true; // both kernels leave the rows of skipped slots alone when they are told to
    for (int i = 0; i < 2; i++) {
        ctx_w[i] = ggml_init(ip);
        w[i]     = ggml_new_tensor_3d(ctx_w[i], c.type[i], c.K, c.M, E);
        buf_w[i] = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w[i], c.repacked[i] ? t.repack : ggml_backend_cpu_buffer_type());
        packed   = packed && (!c.repacked[i] || w[i]->extra != nullptr);
        knows    = knows && (!c.repacked[i] || in_fork_repack(c.type[i]));
        what    += std::string(" ") + ggml_type_name(c.type[i]) + (c.repacked[i] ? " repacked" : "");
    }
    auto free_weights = [&]() {
        for (int i = 0; i < 2; i++) {
            ggml_backend_buffer_free(buf_w[i]);
            ggml_free(ctx_w[i]);
        }
    };
    if (!packed) {
        free_weights();
        return;
    }
    for (int i = 0; i < 2; i++) {
        const std::vector<uint8_t> bytes = random_weights(w[i], t.rng);
        ggml_backend_tensor_set(w[i], bytes.data(), 0, bytes.size());
    }

    static const char * slot_names[]  = { "mixed", "all in the first", "all in the second", "some in neither", "one in both" };
    static const char * scale_names[] = { "", ", a scale a row", ", a scale an expert", ", a scale a stack" };
    what += " K=" + std::to_string(c.K) + " M=" + std::to_string(c.M) + " ne11=" + std::to_string(c.ne11) + " tok=" +
            std::to_string(c.ntok) + ", slots " + slot_names[c.slots] + (c.form == FORM_CHAIN ? ", chained" : c.form == FORM_SWAPPED ? ", second + first" : "") +
            scale_names[c.scales];

    ggml_context * ctx_i = ggml_init(ip);
    ggml_tensor *  x     = ggml_new_tensor_3d(ctx_i, GGML_TYPE_F32, c.K, c.ne11, c.ntok);
    ggml_tensor *  some  = ggml_new_tensor_1d(ctx_i, GGML_TYPE_F32, 100);
    ggml_tensor *  ids[2];
    ggml_tensor *  scale[2] = { nullptr, nullptr };
    for (int i = 0; i < 2; i++) {
        ids[i] = ggml_new_tensor_2d(ctx_i, GGML_TYPE_I32, U, c.ntok);
        if (c.scales) {
            scale[i] = c.scales == 1 ? ggml_new_tensor_2d(ctx_i, GGML_TYPE_F32, c.M, E) : ggml_new_tensor_1d(ctx_i, GGML_TYPE_F32, c.scales == 2 ? E : 1);
        }
    }
    ggml_backend_buffer_t buf_i = ggml_backend_alloc_ctx_tensors_from_buft(ctx_i, ggml_backend_cpu_buffer_type());
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int64_t i = 0; i < ggml_nelements(x); i++) {
        // some inputs of zeros: products of +0.0
        ((float *) x->data)[i] = (i/c.K) % 5 == 3 ? 0.0f : nd(t.rng);
    }
    for (int64_t i = 0; i < ggml_nelements(some); i++) {
        ((float *) some->data)[i] = (float) i;
    }
    for (auto * a : scale) {
        for (int64_t i = 0; a && i < ggml_nelements(a); i++) {
            ((float *) a->data)[i] = nd(t.rng);
        }
    }
    // every id < 0 skips its slot, not only -1 (the repack of Q4_0 takes only -1)
    static const int32_t neg[] = { -1, -2, -1000, INT32_MIN };
    const int64_t both = c.slots == SLOTS_BOTH ? (int64_t) (t.rng() % (U*c.ntok)) : -1;
    for (int64_t i = 0; i < U*c.ntok; i++) {
        const uint32_t r = t.rng();
        const int in = c.slots == SLOTS_FIRST ? 0 : c.slots == SLOTS_SECOND ? 1 : c.slots == SLOTS_NEITHER && r % 4 == 0 ? 2 : (int) (r / 4) % 2;
        for (int s = 0; s < 2; s++) {
            // the experts of a token are distinct, as a router's are
            const int32_t e = (int32_t) ((i/U + (i % U)*(s ? 5 : 1)) % E);
            ((int32_t *) ids[s]->data)[i] = in == s || i == both ? e : neg[knows ? t.rng() % 4 : 0];
        }
    }

    struct nodes { ggml_cgraph * gf; ggml_tensor * p[2]; ggml_tensor * sum; };
    auto build = [&](ggml_context * ctx, bool outputs) {
        nodes g;
        g.gf   = ggml_new_graph(ctx);
        g.p[0] = ggml_mul_mat_id_ext(ctx, w[0], x, ids[0], scale[0], nullptr);
        g.p[1] = ggml_mul_mat_id_ext(ctx, w[1], c.form == FORM_CHAIN ? g.p[0] : x, ids[1], scale[1], nullptr);
        g.sum  = c.form == FORM_SWAPPED ? ggml_add(ctx, g.p[1], g.p[0]) : ggml_add(ctx, g.p[0], g.p[1]);
        for (int s = 0; s < 2; s++) {
            if (outputs) {
                ggml_set_output(g.p[s]);
            }
            ggml_build_forward_expand(g.gf, g.p[s]);
        }
        ggml_build_forward_expand(g.gf, g.sum);
        return g;
    };

    for (int wanted : threads) {
        const int nth = limit_threads(wanted);
        ggml_backend_cpu_set_n_threads(t.backend, nth);
        const std::string name = what + ", " + std::to_string(nth) + " threads";
        ggml_context * ctx_g = ggml_init(ip);

        if (c.ntok == 0) {
            nodes g = build(ctx_g, false);
            const ggml_tensor * y = node_behind(ctx_g, g.gf, some);
            t.compute(g.gf, nullptr);
            t.record(name, is_square(y) ? "" : "the node behind them is wrong");
            t.free_scheds();
            ggml_free(ctx_g);
            continue;
        }

        nodes ref = build(ctx_g, true);
        t.compute(ref.gf, nullptr);
        bool finite = true;
        for (int64_t i = 0; i < ggml_nelements(ref.sum); i++) {
            finite = finite && std::isfinite(((const float *) ref.sum->data)[i]);
        }
        // a product on its own keeps the sign of a zero: that of the scale
        bool signs = true;
        for (int64_t i = 0; i < U*c.ntok && c.scales == 1; i++) {
            const float * in = (const float *) x->data + (i/U*c.ne11 + i % U % c.ne11)*c.K;
            for (int s = 0; s < 2; s++) {
                const int32_t e = ((const int32_t *) ids[s]->data)[i];
                if (e >= 0 && is_fork_type(c.type[s]) && std::all_of(in, in + c.K, [](float v) { return v == 0.0f; })) {
                    for (int64_t j = 0; j < c.M; j++) {
                        const float y = ((const float *) ref.p[s]->data)[i*c.M + j];
                        signs = signs && y == 0.0f && std::signbit(y) == std::signbit(((const float *) scale[s]->data)[e*c.M + j]);
                    }
                }
            }
        }
        const bool ref_ok = finite && signs && !holds_pattern(ref.p[1]) && ref.sum->data != ref.p[0]->data;

        nodes g = build(ctx_g, false);
        t.compute(g.gf, nullptr);
        const bool fused = holds_pattern(g.p[1]);
        const bool want  = t.enabled && knows && c.slots != SLOTS_BOTH && c.form == FORM_MODEL;
        t.fused += fused;
        t.record(name, !ref_ok ? "the reference is no reference" :
                       g.sum->data != g.sum->src[0]->data ? "the sum is not on its first source" :
                       bytes_of(g.sum) != bytes_of(ref.sum) ? "the output differs" :
                       fused != want ? (fused ? "the nodes were fused" : "the nodes were not fused") : "");

        // a callback that asks for the products gets them, whatever it computes with
        nodes s = build(ctx_g, false);
        seen_nodes see;
        see.want = { s.p[0], s.p[1], s.sum };
        t.compute(s.gf, &see);
        t.record(name + ", all nodes seen", see.bytes.size() != 3 || see.bytes[0] != bytes_of(ref.p[0]) || see.bytes[1] != bytes_of(ref.p[1]) ||
                 see.bytes[2] != bytes_of(ref.sum) ? "a node's output differs" : "");

        t.free_scheds();
        ggml_free(ctx_g);
    }

    ggml_backend_buffer_free(buf_i);
    ggml_free(ctx_i);
    free_weights();
}

// how the weighted sum of the experts is built, and whether it may be a part of the one step
enum sum_form {
    SUM_MODEL,        // yes: all views, then the sums, as the model builds it
    SUM_IN_TURN,      // yes: a view before each sum
    SUM_GAPS,         // yes: gaps between the weights
    SUM_MUL_READ,     // the products have another reader
    SUM_VIEW_READ,    // a view has another reader
    SUM_INNER_READ,   // a sum that is not the last has another reader
    SUM_MUL_OUTPUT,   // the products are an output
    SUM_VIEW_OUTPUT,  // a view is an output
    SUM_INNER_OUTPUT, // a sum that is not the last is an output
    SUM_ORDER,        // the views of the last two experts swapped
    SUM_ADD_ORDER,    // their sums swapped
    SUM_TWICE,        // the first expert twice, the last one not at all
    SUM_SWAPPED,      // the last sum: the expert + the sum so far
    SUM_SUB,          // the last one a difference
    SUM_OTHER_TERM,   // another tensor is added in between
    SUM_OTHER_VIEW,   // the last view is one of another tensor
    SUM_UNFINISHED,   // the graph ends before the last expert is added
    SUM_HALF_ROWS,    // views of a part of the rows
    SUM_HALF_TOKENS,  // of a part of the tokens
    SUM_DEEP,         // the first view has the rows of two experts
    SUM_STRIDE,       // views of neighbouring slots, not of one expert
    SUM_TOKEN_WEIGHT, // a weight a token
    SUM_SLOT_WEIGHT,  // the same weights for all tokens
    SUM_ALL_WEIGHTS,  // a weight an element
    SUM_MUL_INPLACE,  // the products take the memory of the experts' outputs by request
    SUM_ADD_INPLACE,  // a sum takes the memory of the products by request
    SUM_SKIPPED,      // a sum that the graph does not compute
    SUM_MUL_SKIPPED,  // the products that it does not compute
    SUM_COUNT,
};

static const char * sum_form_names[SUM_COUNT] = {
    "", ", views in turn", ", gaps between the weights", ", products read", ", view read", ", inner sum read", ", products an output",
    ", view an output", ", inner sum an output", ", views in another order", ", sums in another order", ", an expert twice", ", expert + sum", ", a difference",
    ", another term", ", another view", ", unfinished sum", ", half rows", ", half the tokens", ", a view of two experts", ", views of neighbours",
    ", a weight a token", ", one weight for all tokens", ", a weight an element", ", products in place", ", sum in place", ", a sum not computed",
    ", products not computed",
};

struct sum_nodes {
    ggml_tensor *              mul;
    std::vector<ggml_tensor *> views, sums;
    ggml_tensor *              out;             // the last sum
    ggml_tensor *              extra = nullptr; // the other reader
};

// a weight of each expert and token, from the first floats of w
static ggml_tensor * sum_weights(ggml_context * ctx, ggml_tensor * w, int64_t D, int64_t U, int64_t T, sum_form form) {
    const int64_t n0 = form == SUM_ALL_WEIGHTS ? D : 1, step = form == SUM_GAPS ? 2 : n0;
    return ggml_view_3d(ctx, w, n0, form == SUM_TOKEN_WEIGHT ? 1 : U, form == SUM_SLOT_WEIGHT ? 1 : T, step*sizeof(float), step*U*sizeof(float), 0);
}

// adds the nodes of the sum of x [D, U, T] with the weights w to the graph; other: D*U*T more floats, or the other term
// [D, T]. With outputs = true every node has to exist: the reference
static sum_nodes build_sum(ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * x, ggml_tensor * w, ggml_tensor * other, sum_form form, bool outputs) {
    const int64_t U = x->ne[1];
    sum_nodes g;
    g.mul = form == SUM_MUL_INPLACE && !outputs ? ggml_mul_inplace(ctx, x, w) : ggml_mul(ctx, x, w);
    ggml_build_forward_expand(gf, g.mul);
    const int64_t D = form == SUM_HALF_ROWS ? (x->ne[0] + 1)/2 : x->ne[0], T = form == SUM_HALF_TOKENS ? (x->ne[2] + 1)/2 : x->ne[2];
    const size_t  nb1 = g.mul->nb[1], nb2 = form == SUM_STRIDE ? nb1 : g.mul->nb[2];
    const int64_t k = U/2; // the view and the sum with the other reader
    for (int64_t e = 0; e < U; e++) {
        const int64_t from = form == SUM_TWICE && e == U - 1 ? 0 : form == SUM_ORDER && e >= U - 2 ? 2*U - 3 - e : e;
        g.views.push_back(form == SUM_OTHER_VIEW && e == U - 1 ? ggml_view_2d(ctx, other, D, T, nb2, e*nb1) :
                          form == SUM_DEEP && e == 0 ? ggml_view_3d(ctx, g.mul, D, T, 2, nb2, nb1, 0) : ggml_view_2d(ctx, g.mul, D, T, nb2, from*nb1));
        if (form != SUM_IN_TURN && form != SUM_OTHER_TERM) {
            ggml_build_forward_expand(gf, g.views.back());
        }
    }
    g.out = g.views[0];
    auto add = [&](ggml_tensor * a) {
        g.sums.push_back(a);
        g.out = a;
        ggml_build_forward_expand(gf, a);
    };
    if (form == SUM_OTHER_TERM) {
        add(ggml_add(ctx, g.out, other));
    }
    for (int64_t e = 1; e < U - (form == SUM_UNFINISHED); e++) {
        ggml_tensor * v = g.views[form == SUM_ADD_ORDER && e >= U - 2 ? 2*U - 3 - e : e];
        const bool last = e == U - 1;
        add(last && form == SUM_SWAPPED ? ggml_add(ctx, v, g.out) : last && form == SUM_SUB ? ggml_sub(ctx, g.out, v) :
            e == 1 && form == SUM_ADD_INPLACE && !outputs ? ggml_add_inplace(ctx, g.out, v) : ggml_add(ctx, g.out, v));
    }
    if (U == 1) {
        g.out = ggml_cont(ctx, g.out);
        ggml_build_forward_expand(gf, g.out);
    }
    ggml_tensor * read = form == SUM_MUL_READ ? g.mul : form == SUM_VIEW_READ ? g.views[k] : form == SUM_INNER_READ ? g.sums[k - 1] :
                         form == SUM_OTHER_VIEW ? ggml_view_2d(ctx, g.mul, D, T, nb2, (U - 1)*nb1) : nullptr;
    if (read) {
        g.extra = ggml_scale(ctx, read, 2.0f);
        ggml_build_forward_expand(gf, g.extra);
    }
    if (form == SUM_UNFINISHED) {
        g.extra = g.views[U - 1];
    }
    ggml_tensor * output = form == SUM_MUL_OUTPUT ? g.mul : form == SUM_VIEW_OUTPUT ? g.views[k] : form == SUM_INNER_OUTPUT ? g.sums[k - 1] : g.extra;
    if (output) {
        ggml_set_output(output);
    }
    if (outputs) {
        ggml_set_output(g.mul);
        for (auto * a : g.sums) {
            ggml_set_output(a);
        }
    }
    return g;
}

// normal numbers, some of them 0.0 and -0.0
static void fill_inputs(ggml_tensor * t, std::mt19937 & rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int64_t i = 0; i < ggml_nelements(t); i++) {
        ((float *) t->data)[i] = rng() % 16 == 0 ? (rng() % 2 ? 0.0f : -0.0f) : nd(rng);
    }
}

// what stands between up and gate and down's product
enum moe_act { ACT_SWIGLU, ACT_SWIGLU_CLAMP, ACT_SITU, ACT_RELU_SQR, ACT_SILU, ACT_TWICE };

static const char * moe_act_names[] = { "swiglu", "swiglu with a limit", "situ", "scaled relu squared", "silu", "read twice" };

// which experts are in which stack
enum moe_slots { MOE_IN_ONE, MOE_IN_NEITHER, MOE_BOTH_UP, MOE_BOTH_DOWN };

static const char * moe_slots_names[] = { "", ", an expert in neither stack", ", an expert in both stacks of up and gate", ", an expert in both stacks of down" };

// how the graph is built, and whether all of it may be one step
enum moe_form {
    MOE_MODEL,         // yes: as the model builds it
    MOE_SUM_ON_WEIGHTS,// yes, the output on memory that is free by then: the router's weights
    MOE_SUM_ON_X,      // yes: the input
    MOE_IDS_ON_X,      // yes, down's looked up ids: on the input
    MOE_IDS_ON_IDS,    // yes: on up's
    MOE_OTHER_IDS,     // yes: gate has other experts than up
    MOE_ONE_FACTOR,    // yes: the activation times one number
    MOE_MAP_COPIED,    // yes: the maps of the experts are copied first, by one thread, and then read by all
    MOE_FIRST_READ,    // the output of up's first stack has another reader
    MOE_SECOND_READ,   // of its second stack
    MOE_UP_READ,       // the output of up
    MOE_ACT_READ,      // of the activation
    MOE_X_READ,        // the input of down's product
    MOE_DOWN_READ,     // the output of down
    MOE_UP_OUTPUT,     // an output of the graph: up's
    MOE_ACT_OUTPUT,    // the activation's
    MOE_DOWN_OUTPUT,   // down's
    MOE_UP_PLAIN,      // up's last stack is not repacked
    MOE_DOWN_PLAIN,    // down's last stack is not repacked
    MOE_ODD_ROWS,      // down's rows are no multiple of 16 (stacks of one expert, whose repack is padded)
    MOE_SCALE_GAPS,    // the scales of up's first stack are not in a row
    MOE_STACKS_SWAPPED,// up: the second stack's output + the first one's
    MOE_STACKS_INPLACE,// up: their sum in place by request
    MOE_STACK_REPEAT,  // up's second stack has one slot a token, for all of the first one's
    MOE_NORM,          // a norm before down's product
    MOE_NORM_SUM,      // a norm before the weighted sum
    MOE_NO_SUM,        // the graph ends with down's product
    MOE_OTHER_SUM,     // the weighted sum of something else comes first
    MOE_BIAS,          // a bias on the activation
    MOE_SLOT_FACTOR,   // the activation times a number a slot
    MOE_FULL_FACTOR,   // times a tensor of its size
    MOE_FACTOR,        // such a tensor times the activation
    MOE_ACT_INPLACE,   // a node writes over a source that is read again
    MOE_MATRIX,        // the activation times a matrix
    MOE_INNER_MATRIX,  // a transform with the activation as the matrix, which it does not read
    MOE_CLAMP,         // up with a clamp, which writes in place
    MOE_OTHER_X,       // down's stacks read two tensors
    MOE_OUTER_X,       // the second one from before all this, and the first one has another reader
    MOE_THIRD,         // a third product before down's
    MOE_HALVES,        // up has the rows of both halves of the activation
    MOE_OTHER_GATE,    // gate is something else
    MOE_GATE_SLOTS,    // gate has the slots of two tokens in one
    MOE_TWICE_SLOTS,   // down takes rows of half the length, in twice as many slots
    MOE_TWICE_TOKENS,  // the same, of twice as many tokens
    MOE_OTHER_NODE,    // a node between them that has nothing to do with it, and is no lookup
    MOE_SUM_ON_SCALE,  // the output on the scales of down's first stack
    MOE_IDS_ON_SIGNS,  // looked up ids on the signs before the transform
    MOE_X_ON_SIGNS,    // the input of down's product on them
    MOE_LONG_ROWS,     // a node with all slots of a token in a row
    MOE_MANY_NODES,    // more nodes between up and down than the step takes
    MOE_MANY_OTHERS,   // more lookups between them
    MOE_SKIPPED_STACK, // the graph does not compute up's second stack
    MOE_SKIPPED_UP,    // or up's sum
    MOE_SKIPPED_ACT,   // or the activation
    MOE_SMALL_BUFFER,  // a work buffer that is large enough for each node only
    MOE_COUNT,
};

static const char * moe_form_names[MOE_COUNT] = {
    "as the model", "sum on the weights", "sum on the input", "ids on the input", "ids on ids", "other experts of gate", "one factor", "maps copied", "first product read", "second product read",
    "up read", "activation read", "input of down read", "down read", "up an output", "activation an output", "down an output", "up not repacked", "down not repacked",
    "odd rows", "gaps between the scales", "second stack + first", "stacks in place", "one slot for all", "norm before down", "norm before the sum", "no sum", "another sum first",
    "bias", "factor a slot", "full factor", "factor times activation", "activation in place", "matrix", "transform by the activation", "clamp", "two inputs of down", "an input of down from before",
    "third product", "halves", "another gate", "other slots of gate", "twice the slots", "twice the tokens", "another node", "sum on the scales", "ids on the signs",
    "input of down on the signs", "long rows", "many nodes", "many lookups", "second stack not computed", "up not computed", "activation not computed", "small work buffer",
};

struct moe_case {
    int64_t   K = 512, F = 512, M = 144; // floats of a row of the input, of up's output and of down's
    int64_t   U = 4, T = 2, ne11 = 1;    // experts a token, tokens, rows of the input a token
    int64_t   E = 12;                    // experts
    bool      single    = false;         // one of them in the second stack
    bool      gate      = true;
    int       stacks[2] = { 2, 2 };      // of up and gate, of down
    ggml_type type[2]   = { GGML_TYPE_T3_2, GGML_TYPE_P5_1 };
    moe_act   act       = ACT_SWIGLU;
    int64_t   transform = 0;             // its length, 0: none
    bool      signs     = false;         // the activation times signs before it
    int       scales    = 0;             // of the weights: 1 a row and expert, 2 an expert, 3 a stack
    bool      own_maps  = false;         // up and gate are not split into their stacks alike
    moe_slots slots     = MOE_IN_ONE;
    moe_form  form      = MOE_MODEL;
    sum_form  sum       = SUM_MODEL;

    std::string name() const {
        static const char * scale_names[] = { "", ", a scale a row", ", a scale an expert", ", a scale a stack" };
        return std::string("experts ") + std::to_string(K) + " -> " + std::to_string(F) + " -> " + std::to_string(M) + ", " + std::to_string(U) + " of " +
               std::to_string(T) + " tokens, input " + std::to_string(ne11) + (gate ? "" : ", no gate") + (single ? ", one expert apart" : "") +
               ", stacks " + std::to_string(stacks[0]) + " " +
               std::to_string(stacks[1]) + " " + ggml_type_name(type[0]) + " " + ggml_type_name(type[1]) + ", " + moe_act_names[act] +
               (transform ? ", transform " + std::to_string(transform) : "") + (signs ? " signs" : "") + scale_names[scales] +
               (own_maps ? ", own maps" : "") + moe_slots_names[slots] + ", " + moe_form_names[form] + sum_form_names[sum];
    }
};

struct moe_nodes {
    ggml_cgraph *              gf;
    std::vector<ggml_tensor *> up, down; // the nodes to down's input and from down's product on, without the last
    std::vector<ggml_tensor *> written;  // the nodes that are written in any case
    ggml_tensor *              x_down = nullptr;
    ggml_tensor *              out    = nullptr;
    ggml_tensor *              extra  = nullptr; // the other reader
    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> moved; // a node on another one's memory
};

// The layer's nodes in the order of src/llama-graph.cpp (build_moe_ffn, build_lora_mm_id)
struct moe_layer {
    const moe_case & c;
    const int64_t    E;
    ggml_context * ctx_w[2]; // weights in a repack buffer, others
    ggml_backend_buffer_t buf_w[2];
    ggml_tensor * w[3][2]     = {}; // up, gate, down: the weights, their scales and the maps from an expert to its place in a stack
    ggml_tensor * scale[3][2] = {};
    ggml_tensor * map[3][2]   = {};
    ggml_tensor * x, * routed, * router, * rot, * signs, * bias, * factor, * third, * room, * spare;
    bool ok = true;

    int n_stacks(int p) const { return c.stacks[p == 2]; }

    moe_layer(tester & t, const moe_case & mc) : c(mc), E(mc.E) {
        ggml_init_params ip = { 128*ggml_tensor_overhead(), nullptr, true };
        for (auto & ctx : ctx_w) {
            ctx = ggml_init(ip);
        }
        std::vector<std::vector<float>> maps[3];
        for (int p = 0; p < 3; p++) {
            if (p == 1 && !c.gate) {
                continue;
            }
            // each expert in one stack, except the last one
            maps[p].assign(2, std::vector<float>(E, -1.0f));
            int count[2] = { 0, 0 };
            for (int64_t e = 0; e < E; e++) {
                const bool last = e == E - 1;
                const bool both = last && (p == 2 ? c.slots == MOE_BOTH_DOWN : c.slots == MOE_BOTH_UP);
                // with maps of its own, up has two experts in neither stack, and gate one of them
                const bool none = c.slots == MOE_IN_NEITHER && (last || (e == E - 2 && p == 0 && c.own_maps));
                const int  s    = c.single ? e == 1 : e < 4 ? (int) (e % 2) : (int) (t.rng() % 5 < 2);
                for (int j = 0; j < 2; j++) {
                    if (both || (j == s && !none)) {
                        maps[p][j][e] = (float) count[j]++;
                    }
                }
            }
            if (p == 1 && !c.own_maps) {
                maps[1] = maps[0];
                count[0] = count[1] = 0;
                for (int64_t e = 0; e < E; e++) {
                    count[0] += maps[1][0][e] >= 0;
                    count[1] += maps[1][1][e] >= 0;
                }
            }
            for (int s = 0; s < n_stacks(p); s++) {
                const int64_t n     = n_stacks(p) == 1 ? E : count[s];
                const int64_t rows  = p == 2 ? c.M : c.form == MOE_HALVES ? 2*c.F : c.F;
                const bool    plain = (c.form == MOE_UP_PLAIN && p == 0 && s == n_stacks(p) - 1) || (c.form == MOE_DOWN_PLAIN && p == 2 && s == n_stacks(p) - 1);
                const int64_t k     = p < 2 ? c.K : c.form == MOE_TWICE_SLOTS || c.form == MOE_TWICE_TOKENS ? c.F/2 : c.F;
                w[p][s] = ggml_new_tensor_3d(ctx_w[plain], c.type[s], k, rows, n);
                if (c.scales) {
                    scale[p][s] = c.scales == 1 ? ggml_new_tensor_2d(ctx_w[1], GGML_TYPE_F32, rows, n) : ggml_new_tensor_1d(ctx_w[1], GGML_TYPE_F32, c.scales == 2 ? n : 1);
                }
                map[p][s] = p == 1 && !c.own_maps ? map[0][s] : ggml_new_tensor_2d(ctx_w[1], GGML_TYPE_F32, 1, E);
            }
        }
        third = c.form == MOE_THIRD ? ggml_new_tensor_3d(ctx_w[0], GGML_TYPE_T3_2, c.K, c.F, E) : nullptr;
        ggml_context * ci = ctx_w[1];
        x      = ggml_new_tensor_3d(ci, GGML_TYPE_F32, c.K, c.ne11, c.T);
        routed = ggml_new_tensor_2d(ci, GGML_TYPE_I32, E, c.T);
        router = ggml_new_tensor_1d(ci, GGML_TYPE_F32, 2*c.M*c.U*c.T); // with room for the sum
        room   = ggml_new_tensor_1d(ci, GGML_TYPE_F32, std::max(c.M, c.F)*c.U*c.T + E*std::max(c.F, c.M));
        spare  = ggml_new_tensor_1d(ci, GGML_TYPE_F32, std::max(c.M, c.F)*c.U*c.T);
        rot    = ggml_new_tensor_2d(ci, GGML_TYPE_F32, c.transform ? c.transform : 1, c.transform ? c.transform : 1);
        signs  = ggml_new_tensor_1d(ci, GGML_TYPE_F32, c.F);
        bias   = ggml_new_tensor_1d(ci, GGML_TYPE_F32, c.F);
        factor = ggml_new_tensor_3d(ci, GGML_TYPE_F32, 1, c.U, c.T);
        buf_w[0] = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w[0], t.repack);
        buf_w[1] = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w[1], ggml_backend_cpu_buffer_type());

        for (auto & ctx : ctx_w) {
            for (ggml_tensor * a = ggml_get_first_tensor(ctx); a; a = ggml_get_next_tensor(ctx, a)) {
                if (a->type == GGML_TYPE_F32) {
                    fill_inputs(a, t.rng);
                } else if (a->type != GGML_TYPE_I32) {
                    ok = ok && (ctx == ctx_w[1] || a->extra != nullptr);
                }
            }
        }
        if (!ok) {
            return;
        }
        for (auto & ctx : ctx_w) {
            for (ggml_tensor * a = ggml_get_first_tensor(ctx); a; a = ggml_get_next_tensor(ctx, a)) {
                if (is_fork_type(a->type)) {
                    const std::vector<uint8_t> bytes = random_weights(a, t.rng);
                    ggml_backend_tensor_set(a, bytes.data(), 0, bytes.size());
                }
            }
        }
        for (int p = 0; p < 3; p++) {
            for (int s = 0; s < 2; s++) {
                if (map[p][s]) {
                    memcpy(map[p][s]->data, maps[p][s].data(), E*sizeof(float));
                }
            }
        }
        // rows of zeros in the input too
        for (int64_t i = 0; i < ggml_nrows(x); i++) {
            if (i % 7 == 5) {
                memset((float *) x->data + i*c.K, 0, c.K*sizeof(float));
            }
        }
        for (int64_t i = 0; i < c.F; i++) {
            ((float *) signs->data)[i] = t.rng() % 2 ? 1.0f : -1.0f;
        }
        if (c.form == MOE_SUM_ON_SCALE) {
            memcpy(room->data, scale[2][0]->data, ggml_nbytes(scale[2][0]));
        } else {
            memcpy(room->data, signs->data, ggml_nbytes(signs));
        }
        // a token's experts are distinct; ids < 0 skip a slot where no map is read
        const bool skip = c.slots == MOE_IN_NEITHER && c.stacks[0] == 1 && c.stacks[1] == 1;
        std::vector<int32_t> order(E);
        for (int64_t e = 0; e < E; e++) {
            order[e] = (int32_t) e;
        }
        for (int64_t i = 0; i < c.T; i++) {
            std::shuffle(order.begin(), order.end(), t.rng);
            if (i == 0) {
                std::swap(order[0], *std::find(order.begin(), order.end(), (int32_t) E - 1));
            }
            for (int64_t e = 0; e < E; e++) {
                ((int32_t *) routed->data)[i*E + e] = skip && t.rng() % 4 == 0 ? -1 - (int32_t) (t.rng() % 3) : order[e];
            }
        }
    }

    ~moe_layer() {
        for (int i = 0; i < 2; i++) {
            ggml_backend_buffer_free(buf_w[i]);
            ggml_free(ctx_w[i]);
        }
    }

    // with outputs = true every node exists: the reference
    moe_nodes build(ggml_context * ctx, bool outputs) const {
        moe_nodes g;
        g.gf = ggml_new_graph(ctx);
        std::vector<ggml_tensor *> * nodes = &g.up;
        auto inner = [&](ggml_tensor * a) {
            nodes->push_back(a);
            return a;
        };
        // the input and the router's weights come from nodes, whose memory others get after the last reader
        const bool    twice   = c.form == MOE_TWICE_SLOTS || c.form == MOE_TWICE_TOKENS;
        const int64_t U_down  = c.form == MOE_TWICE_SLOTS ? 2*c.U : c.U, T_down = c.form == MOE_TWICE_TOKENS ? 2*c.T : c.T;
        ggml_tensor * in      = ggml_scale(ctx, x, 1.0f);
        ggml_tensor * routes  = ggml_scale(ctx, router, 1.0f);
        ggml_tensor * weights = sum_weights(ctx, routes, c.M, U_down, T_down, c.sum);
        g.written = { in, routes };
        ggml_build_forward_expand(g.gf, weights);
        ggml_build_forward_expand(g.gf, in);
        // numbers that a node of the experts reads, and another one may be put on
        ggml_tensor * once = nullptr, * once_signs = nullptr, * once_scale = nullptr;
        if (c.form == MOE_SUM_ON_SCALE || c.form == MOE_IDS_ON_SIGNS || c.form == MOE_X_ON_SIGNS || c.form == MOE_OUTER_X) {
            once       = ggml_scale(ctx, room, 1.0f);
            if (c.form == MOE_SUM_ON_SCALE) {
                once_scale = ggml_view_2d(ctx, once, c.M, scale[2][0]->ne[1], c.M*sizeof(float), 0);
            } else {
                once_signs = ggml_view_1d(ctx, once, c.F, 0);
            }
            g.written.push_back(once);
            ggml_build_forward_expand(g.gf, once_scale ? once_scale : once_signs);
        }
        // the experts by slot: of up and gate, others of gate, down's where it has other slots
        ggml_tensor * ids     = ggml_view_2d(ctx, routed, c.U, c.T, routed->nb[1], 0);
        ggml_tensor * from[3] = { ids, ggml_view_2d(ctx, routed, c.U, c.T, routed->nb[1], c.form == MOE_OTHER_IDS ? c.U*sizeof(int32_t) : 0),
                                  ggml_view_2d(ctx, routed, U_down, T_down, routed->nb[1]/(c.form == MOE_TWICE_TOKENS ? 2 : 1), 0) };
        ggml_tensor * flat[3] = { nullptr, nullptr, nullptr };
        std::vector<std::pair<ggml_tensor *, ggml_tensor *>> looked_up;
        auto ids_of = [&](ggml_tensor * m, int o) {
            for (const auto & l : looked_up) {
                if (l.first == m) {
                    return l.second;
                }
            }
            if (!flat[o]) {
                flat[o] = ggml_cont(ctx, from[o]);
                g.written.push_back(flat[o]);
                flat[o] = ggml_reshape_1d(ctx, flat[o], ggml_nelements(flat[o]));
            }
            ggml_tensor * from_map = m;
            if (c.form == MOE_MAP_COPIED) {
                from_map = ggml_cont(ctx, m);
                g.written.push_back(from_map);
            }
            ggml_tensor * a = ggml_get_rows(ctx, from_map, flat[o]);
            ggml_tensor * b = ggml_cast(ctx, ggml_reshape_2d(ctx, a, from[o]->ne[0], from[o]->ne[1]), GGML_TYPE_I32);
            g.written.push_back(a);
            g.written.push_back(b);
            ggml_build_forward_expand(g.gf, b);
            looked_up.push_back({ m, b });
            return b;
        };
        auto product = [&](int p, ggml_tensor * a) {
            ggml_tensor * s0 = p == 2 && once_scale ? once_scale : scale[p][0];
            if (p == 0 && c.form == MOE_SCALE_GAPS) {
                s0 = ggml_transpose(ctx, ggml_view_2d(ctx, room, s0->ne[1], s0->ne[0], s0->ne[1]*sizeof(float), 0));
            }
            const int     o  = p == 1 && c.form == MOE_OTHER_IDS ? 1 : p == 2 && twice ? 2 : 0;
            if (n_stacks(p) == 1) {
                return inner(ggml_mul_mat_id_ext(ctx, w[p][0], a, from[o], s0, nullptr));
            }
            ggml_tensor * b = p == 2 && c.form == MOE_OTHER_X ? inner(ggml_scale(ctx, a, 1.0f)) :
                              p == 2 && c.form == MOE_OUTER_X ? ggml_view_3d(ctx, once, c.F, c.U, c.T, c.F*sizeof(float), c.F*c.U*sizeof(float), 0) : a;
            ggml_build_forward_expand(g.gf, a);
            ggml_build_forward_expand(g.gf, b);
            ggml_tensor * ids0 = ids_of(map[p][0], o);
            ggml_tensor * ids1 = ids_of(map[p][1], o);
            if (p == 1 && c.form == MOE_GATE_SLOTS) {
                a    = b = ggml_reshape_3d(ctx, a, c.K, 2*c.ne11, c.T/2);
                ids0 = ggml_reshape_2d(ctx, ids0, 2*c.U, c.T/2);
                ids1 = ggml_reshape_2d(ctx, ids1, 2*c.U, c.T/2);
                ggml_build_forward_expand(g.gf, a);
                ggml_build_forward_expand(g.gf, ids0);
                ggml_build_forward_expand(g.gf, ids1);
            }
            if (p == 0 && c.form == MOE_STACK_REPEAT) {
                ids1 = ggml_view_2d(ctx, ids1, 1, c.T, ids1->nb[1], 0);
                ggml_build_forward_expand(g.gf, ids1);
            }
            ggml_tensor * lo   = inner(ggml_mul_mat_id_ext(ctx, w[p][0], a, ids0, s0, nullptr));
            ggml_tensor * hi   = inner(ggml_mul_mat_id_ext(ctx, w[p][1], b, ids1, scale[p][1], nullptr));
            ggml_build_forward_expand(g.gf, lo);
            ggml_tensor * sum  = inner(p == 0 && c.form == MOE_STACKS_SWAPPED ? ggml_add(ctx, hi, lo) :
                                       p == 0 && c.form == MOE_STACKS_INPLACE && !outputs ? ggml_add_inplace(ctx, lo, hi) : ggml_add(ctx, lo, hi));
            ggml_build_forward_expand(g.gf, sum);
            return p == 1 && c.form == MOE_GATE_SLOTS ? ggml_reshape_3d(ctx, sum, c.F, c.U, c.T) : sum;
        };

        ggml_tensor * up  = product(0, in);
        ggml_tensor * cur = c.form == MOE_OTHER_GATE ? ggml_view_3d(ctx, room, c.F, c.U, c.T, up->nb[1], up->nb[2], 0) : c.gate ? product(1, in) : up;
        ggml_tensor * up0 = up;
        if (c.form == MOE_CLAMP) {
            up = ggml_clamp(ctx, up, -0.5f, 0.5f);
        }
        switch (c.act) {
            case ACT_SWIGLU:
                cur = inner(c.form == MOE_HALVES ? ggml_swiglu(ctx, up) : ggml_swiglu_split(ctx, cur, up));
                break;
            case ACT_SWIGLU_CLAMP:
                cur = inner(ggml_swiglu_clamp(ctx, cur, up, 0.75f));
                break;
            case ACT_SITU:
                {
                    ggml_tensor * a = inner(ggml_scale(ctx, inner(ggml_tanh(ctx, inner(ggml_scale(ctx, cur, 0.5f)))), 2.0f));
                    a   = inner(ggml_mul(ctx, a, inner(ggml_sigmoid(ctx, cur))));
                    up  = inner(ggml_scale(ctx, inner(ggml_tanh(ctx, inner(ggml_scale(ctx, up, 0.25f)))), 4.0f));
                    cur = inner(ggml_mul(ctx, a, up));
                } break;
            case ACT_RELU_SQR:
                cur = inner(ggml_scale(ctx, inner(ggml_tanh(ctx, inner(ggml_scale(ctx, cur, 0.5f)))), 2.0f));
                cur = inner(ggml_sqr(ctx, inner(ggml_relu(ctx, cur))));
                break;
            case ACT_SILU:
                cur = inner(ggml_silu(ctx, cur));
                break;
            case ACT_TWICE:
                // by a reshape, whose reader could write in place, and after that by the product
                {
                    ggml_tensor * a = inner(ggml_scale(ctx, ggml_reshape_2d(ctx, cur, c.F/2, 2*c.U*c.T), 0.5f));
                    cur = inner(ggml_mul(ctx, ggml_reshape_3d(ctx, a, c.F, c.U, c.T), cur));
                } break;
        }
        ggml_tensor * act = cur;
        if (c.form == MOE_THIRD) {
            cur = inner(ggml_mul(ctx, cur, inner(ggml_mul_mat_id(ctx, third, in, ids))));
        }
        if (c.form == MOE_NORM) {
            cur = inner(ggml_rms_norm(ctx, cur, 1e-6f));
        }
        if (c.form == MOE_BIAS) {
            cur = inner(ggml_add(ctx, cur, bias));
        }
        if (c.form == MOE_SLOT_FACTOR) {
            cur = inner(ggml_mul(ctx, cur, factor));
        }
        if (c.form == MOE_ONE_FACTOR) {
            cur = inner(ggml_mul(ctx, cur, ggml_view_1d(ctx, room, 1, 0)));
        }
        if (c.form == MOE_FULL_FACTOR || c.form == MOE_FACTOR) {
            ggml_tensor * full = ggml_view_3d(ctx, room, c.F, c.U, c.T, cur->nb[1], cur->nb[2], 0);
            cur = inner(c.form == MOE_FACTOR ? ggml_mul(ctx, full, cur) : ggml_mul(ctx, cur, full));
        }
        if (c.form == MOE_ACT_INPLACE) {
            ggml_tensor * a = inner(ggml_scale_inplace(ctx, cur, 0.5f));
            cur = inner(ggml_mul(ctx, a, cur));
        }
        if (c.form == MOE_INNER_MATRIX) {
            const int64_t n = 64;
            ggml_tensor * a = ggml_mul_mat(ctx, ggml_reshape_2d(ctx, cur, n, n), ggml_view_2d(ctx, room, n, n, n*sizeof(float), 0));
            ggml_mul_mat_set_hint(a, GGML_HINT_SRC0_IS_HADAMARD);
            cur = ggml_reshape_3d(ctx, inner(a), c.F, c.U, c.T);
        }
        if (c.form == MOE_OTHER_NODE) {
            ggml_tensor * other = ggml_scale(ctx, in, 2.0f);
            g.written.push_back(other);
            ggml_build_forward_expand(g.gf, cur);
            ggml_build_forward_expand(g.gf, other);
            g.extra = other;
        }
        if (c.form == MOE_LONG_ROWS) {
            ggml_tensor * a = inner(ggml_scale(ctx, ggml_reshape_2d(ctx, cur, c.F*c.U, c.T), 0.5f));
            cur = ggml_reshape_3d(ctx, a, c.F, c.U, c.T);
        }
        for (int i = 0; i < 20 && c.form == MOE_MANY_NODES; i++) {
            cur = inner(ggml_scale(ctx, cur, i % 2 ? 0.5f : 2.0f));
        }
        for (int i = 0; i < 17 && c.form == MOE_MANY_OTHERS; i++) {
            g.written.push_back(ggml_cont(ctx, ids));
            ggml_build_forward_expand(g.gf, cur);
            ggml_build_forward_expand(g.gf, g.written.back());
        }
        if (c.signs) {
            cur = inner(ggml_mul(ctx, cur, once_signs ? once_signs : signs));
        }
        if (c.transform) {
            ggml_tensor * a = ggml_mul_mat(ctx, rot, ggml_reshape_2d(ctx, cur, c.transform, ggml_nelements(cur)/c.transform));
            if (c.form != MOE_MATRIX) {
                ggml_mul_mat_set_hint(a, GGML_HINT_SRC0_IS_HADAMARD);
            }
            cur = ggml_reshape_4d(ctx, inner(a), cur->ne[0], cur->ne[1], cur->ne[2], cur->ne[3]);
        }
        if (twice) {
            cur = ggml_reshape_3d(ctx, cur, c.F/2, U_down, T_down);
        }
        g.x_down = cur;

        nodes = &g.down;
        ggml_tensor * apart = c.form == MOE_OTHER_SUM ? ggml_view_3d(ctx, room, c.M, c.U, c.T, c.M*sizeof(float), c.M*c.U*sizeof(float), 0) :
                              c.sum == SUM_OTHER_TERM ? ggml_view_2d(ctx, room, c.M, c.T, c.M*sizeof(float), 0) : nullptr;
        if (apart) {
            ggml_build_forward_expand(g.gf, apart);
        }
        ggml_tensor * down = product(2, cur);
        ggml_tensor * ex   = down;
        if (c.form == MOE_NORM_SUM) {
            ex = inner(ggml_rms_norm(ctx, ex, 1e-6f));
        }
        if (c.form == MOE_OTHER_SUM) {
            ggml_build_forward_expand(g.gf, ex);
            const sum_nodes o = build_sum(ctx, g.gf, apart, weights, room, SUM_MODEL, outputs);
            g.written.push_back(o.mul);
            g.written.insert(g.written.end(), o.sums.begin(), o.sums.end());
            g.extra = o.out;
        }
        sum_nodes sum = {};
        if (c.form == MOE_NO_SUM) {
            g.out = down;
            g.down.pop_back();
        } else {
            sum   = build_sum(ctx, g.gf, ex, weights, c.sum == SUM_OTHER_TERM ? apart : room, c.sum, outputs);
            g.out = sum.out;
            inner(sum.mul);
            for (auto * a : sum.sums) {
                if (a != sum.out) {
                    inner(a);
                }
            }
            if (sum.extra) {
                g.extra = sum.extra;
            }
            if (sum.views.size() == 1) {
                g.written.push_back(sum.mul); // the sum is a view of them
            }
        }

        ggml_tensor * read = c.form == MOE_FIRST_READ ? g.up[0] : c.form == MOE_SECOND_READ ? g.up[1] : c.form == MOE_UP_READ ? up0 : c.form == MOE_ACT_READ ? act :
                             c.form == MOE_X_READ || c.form == MOE_OUTER_X ? g.x_down : c.form == MOE_DOWN_READ ? down : nullptr;
        if (read) {
            g.extra = ggml_scale(ctx, read, 2.0f);
            ggml_build_forward_expand(g.gf, g.extra);
        }
        ggml_tensor * output = c.form == MOE_UP_OUTPUT ? up0 : c.form == MOE_ACT_OUTPUT ? act : c.form == MOE_DOWN_OUTPUT ? down : nullptr;
        if (output) {
            ggml_set_output(output);
        }
        if (outputs) {
            for (const auto * list : { &g.up, &g.down }) {
                for (auto * a : *list) {
                    ggml_set_output(a);
                }
            }
        }
        // a node that is not computed: its readers find other numbers
        ggml_tensor * skipped = c.form == MOE_SKIPPED_STACK ? g.up[1] : c.form == MOE_SKIPPED_UP ? up0 : c.form == MOE_SKIPPED_ACT ? act :
                                c.sum == SUM_SKIPPED ? sum.sums[0] : c.sum == SUM_MUL_SKIPPED ? sum.mul : nullptr;
        if (skipped) {
            skipped->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
            g.moved = { { skipped, spare } };
        } else if (!outputs) {
            ggml_tensor * down_ids = looked_up.empty() ? nullptr : looked_up.back().second;
            switch (c.form) {
                case MOE_SUM_ON_WEIGHTS: g.moved = { { g.out, routes } }; break;
                case MOE_SUM_ON_X:       g.moved = { { g.out, in } }; break;
                case MOE_IDS_ON_X:       g.moved = { { down_ids, in } }; break;
                case MOE_IDS_ON_IDS:     g.moved = { { down_ids, looked_up[0].second } }; break;
                case MOE_SUM_ON_SCALE:   g.moved = { { g.out, once } }; break;
                case MOE_IDS_ON_SIGNS:   g.moved = { { down_ids, once } }; break;
                case MOE_X_ON_SIGNS:     g.moved = { { g.x_down->src[0], once }, { g.x_down, once } }; break;
                default: break;
            }
            for (const auto & m : g.moved) {
                ggml_set_output(m.second); // the allocator gives its memory to no other node
            }
        }
        return g;
    }
};

// whether the memory of the nodes still holds the pattern, apart from the places of others: 1 or 0, -1 if they have it all
static int untouched(const std::vector<ggml_tensor *> & nodes, const std::vector<ggml_tensor *> & others) {
    int result = -1;
    for (const auto * n : nodes) {
        const uint8_t * p = (const uint8_t *) n->data;
        for (size_t at = 0, size = ggml_nbytes(n); at < size; at += 13*sizeof(float)) {
            bool other = false;
            for (const auto * o : others) {
                const uint8_t * q = (const uint8_t *) o->data;
                other = other || (p + at >= q && p + at < q + ggml_nbytes(o));
            }
            if (!other) {
                if (p[at] != 0xFF) {
                    return 0;
                }
                result = 1;
            }
        }
    }
    return result;
}

static void test_expert_block(tester & t, const moe_case & c, const std::vector<int> & threads) {
    const moe_layer layer(t, c);
    if (!layer.ok) {
        t.record(c.name(), "the weights are not repacked");
        return;
    }
    ggml_init_params ip = { 1024*ggml_tensor_overhead() + 4*ggml_graph_overhead(), nullptr, true };
    for (int wanted : threads) {
        const int nth = limit_threads(wanted);
        ggml_backend_cpu_set_n_threads(t.backend, nth);
        const std::string name = c.name() + ", " + std::to_string(nth) + " threads";
        ggml_context * ctx = ggml_init(ip);

        if (c.T == 0) {
            moe_nodes g = layer.build(ctx, false);
            const ggml_tensor * y = node_behind(ctx, g.gf, layer.bias);
            t.compute(g.gf, nullptr);
            t.record(name, is_square(y) ? "" : "the node behind it is wrong");
            t.free_scheds();
            ggml_free(ctx);
            continue;
        }

        moe_nodes ref = layer.build(ctx, true);
        t.compute(ref.gf, nullptr, ref.moved);
        bool finite = true;
        for (int64_t i = 0; i < ggml_nelements(ref.out); i++) {
            finite = finite && std::isfinite(((const float *) ref.out->data)[i]);
        }
        const bool ref_ok = finite && untouched(ref.up, {}) == 0 && untouched(ref.down, {}) == 0;

        moe_nodes g = layer.build(ctx, false);
        if (c.form == MOE_SMALL_BUFFER) {
            t.n_threads = nth;
            t.compute(g.gf, nullptr, {}, ggml_graph_plan(ref.gf, nth, nullptr).work_size);
        } else {
            t.compute(g.gf, nullptr, g.moved);
        }
        std::vector<ggml_tensor *> written = g.written;
        written.push_back(g.out);
        if (g.extra) {
            written.push_back(g.extra);
        }
        const bool both  = c.slots == MOE_BOTH_DOWN && c.stacks[1] == 2;
        const bool want  = t.enabled && c.form < MOE_FIRST_READ && c.sum < SUM_MUL_READ && c.U <= 32;
        // the products of 32 tokens and more may take SME's path, node by node
        const bool any   = c.T >= 32 && ggml_cpu_has_sme();
        // with an expert in both of down's stacks, the nodes from down's product on are computed one by one
        int up = 0, down = 0;
        if (both) {
            written.insert(written.end(), g.down.begin(), g.down.end());
            written.push_back(g.x_down);
            up   = untouched(g.up, written);
            down = untouched(g.down, { g.out }) != 1;
        } else {
            up   = untouched(g.up, written);
            down = untouched(g.down, written);
        }
        // where nothing is left to look at, no answer
        const bool fused = up < 0 || down < 0 ? want : up == 1 && down == 1;
        t.fused += fused;
        t.record(name, !ref_ok ? "the reference is no reference" :
                       bytes_of(g.out) != bytes_of(ref.out) ? "the output differs" :
                       g.extra && bytes_of(g.extra) != bytes_of(ref.extra) ? "the other reader's output differs" :
                       fused != want && !any ? (fused ? "one step" : "not one step") : "");

        // the plan was made when the nodes were elsewhere: a step that it has room for is not possible, or it has none for one that is
        const bool addresses = c.form == MOE_SUM_ON_SCALE || c.form == MOE_IDS_ON_SIGNS || c.form == MOE_X_ON_SIGNS;
        for (int before = 0; before < (addresses ? 2 : 0); before++) {
            moe_nodes o = layer.build(ctx, false);
            const tester::moves none;
            t.n_threads = nth;
            t.compute(o.gf, nullptr, before ? none : o.moved, 0, before ? &o.moved : &none);
            t.record(name + (before ? ", planned when they were there" : ", planned before"), bytes_of(o.out) != bytes_of(ref.out) ? "the output differs" : "");
        }

        // a callback that asks for a node of each part gets them, and so does one that asks for the last node before the output:
        // the scheduler computes the graph up to it first
        for (int pass = 0; pass < (c.form == MOE_MODEL && wanted == threads.back() ? 2 : 0); pass++) {
            moe_nodes  s = layer.build(ctx, false);
            seen_nodes see;
            if (pass == 0) {
                see.want = { s.up[t.rng() % s.up.size()], s.down[t.rng() % s.down.size()], s.out };
            } else {
                see.want = { s.down.back(), s.out };
            }
            std::vector<const ggml_tensor *> refs;
            for (const auto * a : see.want) {
                for (size_t i = 0; i < s.up.size(); i++) {
                    if (s.up[i] == a) { refs.push_back(ref.up[i]); }
                }
                for (size_t i = 0; i < s.down.size(); i++) {
                    if (s.down[i] == a) { refs.push_back(ref.down[i]); }
                }
            }
            refs.push_back(ref.out);
            t.compute(s.gf, &see, s.moved);
            bool ok = see.bytes.size() == refs.size();
            for (size_t i = 0; ok && i < refs.size(); i++) {
                ok = see.bytes[i] == bytes_of(refs[i]);
            }
            t.record(name + (pass == 0 ? ", nodes seen" : ", one node seen"), ok ? "" : "a node's output differs");
        }

        t.free_scheds();
        ggml_free(ctx);
    }
}

// whether this build has a repack of the type
static bool repacks(const tester & t, ggml_type type) {
    ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor *  w   = ggml_new_tensor_3d(ctx, type, 512, 16, 2);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, t.repack);
    const bool yes = w->extra != nullptr;
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return yes;
}

int main() {
    // on Arm these fusions are off otherwise
#if defined(_WIN32)
    _putenv_s("GGML_CPU_FUSE_EXPERTS", "1");
#else
    setenv("GGML_CPU_FUSE_EXPERTS", "1", 1);
#endif

    tester t;
    t.backend = ggml_backend_cpu_init();
    t.repack  = find_repack_buft(ggml_backend_get_device(t.backend));
    const char * env = getenv("GGML_CPU_DISABLE_FUSION");
    t.enabled = !(env && atoi(env) == 1);

    const std::vector<int> threads = { 1, 3, 4, 8 };
    const slots_mode all_slots[] = { SLOTS_MIXED, SLOTS_FIRST, SLOTS_SECOND, SLOTS_NEITHER, SLOTS_BOTH };
    const std::vector<std::pair<ggml_type, ggml_type>> pairs = {
        { GGML_TYPE_T3_2, GGML_TYPE_P5_1  },
        { GGML_TYPE_T3_3, GGML_TYPE_U27_1 },
        { GGML_TYPE_Q8_0, GGML_TYPE_F32   },
        { GGML_TYPE_Q4_0, GGML_TYPE_T3_3  },
        { GGML_TYPE_T3_3, GGML_TYPE_Q4_0  },
    };
    for (const auto & p : pairs) {
        for (int where = 0; where < (t.repack ? 4 : 1); where++) {
            for (slots_mode slots : all_slots) {
                for (int64_t ntok : { 1, 2, 40 }) {
                    for (int64_t ne11 : { 1, 4 }) {
                        test_expert_stacks(t, { { p.first, p.second }, { (where & 1) != 0, (where & 2) != 0 }, 1024, 48, ne11, ntok, slots }, threads);
                    }
                }
            }
        }
    }
    // no slots at all
    for (const auto & p : pairs) {
        for (int where = 0; where < (t.repack ? 4 : 1); where++) {
            test_expert_stacks(t, { { p.first, p.second }, { (where & 1) != 0, (where & 2) != 0 }, 1024, 48, 1, 0, SLOTS_MIXED }, { 1, 4 });
        }
    }
    // scales of the weights
    for (const auto & p : pairs) {
        for (int where = 0; where < (t.repack ? 4 : 1); where++) {
            for (slots_mode slots : { SLOTS_MIXED, SLOTS_NEITHER, SLOTS_BOTH }) {
                for (int64_t ntok : { 2, 40 }) {
                    for (int scales : { 1, 2, 3 }) {
                        test_expert_stacks(t, { { p.first, p.second }, { (where & 1) != 0, (where & 2) != 0 }, 1024, 48, 4, ntok, slots, FORM_MODEL, scales }, { 1, 4 });
                    }
                }
            }
        }
    }
    // unquantized weights: a product reads its input while it writes
    for (int64_t ntok : { 1, 40 }) {
        for (slots_mode slots : all_slots) {
            for (graph_form form : { FORM_MODEL, FORM_CHAIN, FORM_SWAPPED }) {
                test_expert_stacks(t, { { GGML_TYPE_F32, GGML_TYPE_F32 }, { false, false }, 64, 64, 4, ntok, slots, form }, threads);
            }
        }
    }

    if (t.repack && repacks(t, GGML_TYPE_T3_2)) {
        const std::vector<std::pair<ggml_type, ggml_type>> stacks = {
            { GGML_TYPE_T3_2, GGML_TYPE_P5_1  },
            { GGML_TYPE_T3_3, GGML_TYPE_U27_1 },
            { GGML_TYPE_T3_2, GGML_TYPE_T3_3  },
        };
        // every activation with every number of stacks; the rest drawn
        for (int64_t T : { 1, 2, 40, 200 }) {
            for (int s = 0; s < 4; s++) {
                for (moe_act act : { ACT_SWIGLU, ACT_SWIGLU_CLAMP, ACT_SITU, ACT_RELU_SQR, ACT_SILU, ACT_TWICE }) {
                    for (int i = 0; i < (T == 200 ? 1 : 3); i++) {
                        const auto & types = stacks[T == 200 ? t.rng() % 3 : i];
                        moe_case c;
                        c.T         = T;
                        c.U         = std::vector<int64_t>{ 2, 3, 8 }[t.rng() % 3];
                        c.ne11      = t.rng() % 4 == 0 ? c.U : 1;
                        c.gate      = act == ACT_SWIGLU || act == ACT_SWIGLU_CLAMP || act == ACT_SITU;
                        c.stacks[0] = 1 + (s & 1);
                        c.stacks[1] = 1 + (s >> 1);
                        c.type[0]   = types.first;
                        c.type[1]   = types.second;
                        c.act       = act;
                        // the types come in blocks of 128 to 512 weights
                        const int64_t block = std::max<int64_t>({ 128, ggml_blck_size(c.type[0]), ggml_blck_size(c.type[1]) });
                        c.K         = block*(1 + t.rng() % 2);
                        c.F         = block*(1 + t.rng() % 3);
                        c.transform = std::vector<int64_t>{ 0, 64, c.F == 3*block ? block : c.F }[t.rng() % 3];
                        c.signs     = t.rng() % 2;
                        c.scales    = t.rng() % 4;
                        c.own_maps  = t.rng() % 2;
                        c.single    = t.rng() % 4 == 0;
                        c.slots     = (moe_slots) std::max(0, (int) (t.rng() % 7) - 3);
                        test_expert_block(t, c, i == 1 ? std::vector<int>{ 1, 8 } : std::vector<int>{ 3, 4 });
                    }
                }
            }
        }
        // no slots at all
        for (int s = 0; s < 4; s++) {
            for (moe_act act : { ACT_SWIGLU, ACT_RELU_SQR }) {
                moe_case c;
                c.T         = 0;
                c.gate      = act == ACT_SWIGLU;
                c.stacks[0] = 1 + (s & 1);
                c.stacks[1] = 1 + (s >> 1);
                c.act       = act;
                test_expert_block(t, c, { 1, 4 });
            }
        }
        // nodes on the memory of others, and the graphs that are not one step
        moe_case one;
        one.transform = 128;
        one.signs     = true;
        one.scales    = 1;
        one.own_maps  = true;
        for (int f = MOE_SUM_ON_WEIGHTS; f < MOE_COUNT; f++) {
            for (int64_t T : { 1, 2, 40 }) {
                moe_case c = one;
                c.T    = T;
                c.form = (moe_form) f;
                if ((f == MOE_GATE_SLOTS && T == 1) || (f == MOE_INNER_MATRIX && T != 2)) {
                    continue;
                }
                if (f == MOE_HALVES || f == MOE_OTHER_GATE) {
                    c.gate = false;
                }
                if (f == MOE_ODD_ROWS) {
                    c.E = c.U = 2;
                    c.M = 136;
                }
                if (f == MOE_MAP_COPIED && T == 40) {
                    c.T = 300; // enough for all threads to look up
                }
                if (f == MOE_TWICE_SLOTS || f == MOE_TWICE_TOKENS) {
                    c.F = 1024;
                }
                test_expert_block(t, c, { 1, 4 });
                if (f < MOE_FIRST_READ) {
                    c.slots = MOE_BOTH_DOWN;
                    test_expert_block(t, c, { 1, 4 });
                }
            }
        }
        for (int f = SUM_IN_TURN; f < SUM_COUNT; f++) {
            for (int64_t T : { 2, 40 }) {
                moe_case c = one;
                c.T   = T;
                c.sum = (sum_form) f;
                test_expert_block(t, c, { 1, 4 });
            }
        }
        // as many slots as floats in a row
        {
            moe_case c = one;
            c.form = MOE_SLOT_FACTOR;
            c.U    = 8;
            c.T    = c.F/c.U;
            test_expert_block(t, c, { 1, 4 });
        }
        // experts a token
        for (int64_t U : { 1, 12, 32, 33 }) {
            for (int64_t T : { 1, 5 }) {
                moe_case c = one;
                c.E = 40;
                c.U = U;
                c.T = T;
                test_expert_block(t, c, { 1, 4 });
            }
        }
        // several rounds
        moe_case c;
        c.K = 512;
        c.F = c.M = 1024;
        c.U = 8;
        c.T = 300;
        test_expert_block(t, c, { 3 });
    }

    ggml_backend_free(t.backend);
    printf("%s: %d / %d cases pass, %d graphs with fused nodes%s\n", t.fails ? "FAIL" : "OK", t.cases - t.fails, t.cases, t.fused,
           t.enabled ? "" : " (GGML_CPU_DISABLE_FUSION is set)");
    return t.fails ? 1 : 0;
}
