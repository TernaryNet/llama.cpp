// The CPU backend's fusions of MoE nodes against the same nodes one by one, bit for bit (memcmp).
//
// The experts of a layer split over two stacks (src/llama-graph.cpp, build_lora_mm_id): MUL_MAT_ID + MUL_MAT_ID + ADD. A
// slot's expert is in one of the stacks and the other product skips the slot (an id < 0, a row of zeros), so the backend
// may compute both products into the memory of the sum, which the allocator puts on the first product. The reference is
// the same graph with both products marked as outputs: they must then exist, and nothing is fused.
// Before a run every node's memory holds a pattern: where the pattern is still there in the second product's memory, the
// nodes were fused. They must have been, except
//   - with GGML_CPU_DISABLE_FUSION=1 (nothing is fused then, and every output must be right all the same)
//   - where a slot has an expert in both stacks: the output is the sum of the two rows
//   - where the second product reads the first one's output, or the sum lies on the second product
//   - where one stack's weights are in a repack that zeroes the rows of skipped slots by itself (Q4_0)
// Slots: experts in both stacks, all in the first, all in the second, some in neither (zeros), one in both. Weights in
// a plain CPU buffer, in CPU_REPACK and one stack in each; one token and more, an input a token or a slot; with scales of
// the weights (a row, an expert, a stack), of which a negative one makes -0.0 of a zero, and the sum +0.0 of that. The
// graph runs through the scheduler, as a model's does; an eval callback that asks for the products must see each of them.
// On Arm the backend fuses them with GGML_CPU_FUSE_EXPERTS=1 only, which this test sets.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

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

static std::vector<uint8_t> bytes_of(const ggml_tensor * t) {
    const uint8_t * p = (const uint8_t *) t->data;
    return std::vector<uint8_t>(p, p + ggml_nbytes(t));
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

    void record(const std::string & what, const std::string & error) {
        cases++;
        if (!error.empty()) {
            fails++;
            printf("  %s: %s FAIL\n", what.c_str(), error.c_str());
        }
    }

    // computes the graph through a scheduler, every node's memory filled with the pattern before
    void compute(ggml_cgraph * gf, seen_nodes * see) {
        ggml_backend_sched_t sched = ggml_backend_sched_new(&backend, nullptr, 1, 64, false, false);
        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, gf));
        for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
            memset(ggml_graph_node(gf, i)->data, 0xFF, ggml_nbytes(ggml_graph_node(gf, i)));
        }
        if (see) {
            ggml_backend_sched_set_eval_callback(sched, see_node, see);
        }
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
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
        knows    = knows && (!c.repacked[i] || is_fork_type(c.type[i]));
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

    for (int nth : threads) {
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

    ggml_backend_free(t.backend);
    printf("%s: %d / %d cases pass, %d graphs with fused nodes%s\n", t.fails ? "FAIL" : "OK", t.cases - t.fails, t.cases, t.fused,
           t.enabled ? "" : " (GGML_CPU_DISABLE_FUSION is set)");
    return t.fails ? 1 : 0;
}
