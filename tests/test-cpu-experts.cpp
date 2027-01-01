// Experts that are read from the model file when they are needed (the buffer type CPU_EXPERTS) against the same experts in
// CPU_REPACK, bit for bit (memcmp).
//
// 1. A model of some layers with the nodes of src/llama-graph.cpp (build_moe_ffn, build_lora_mm_id) computes batches of one token
// and more: each layer in one step, with the products of two stacks in pairs, and node by node. The "file" is in memory. A read
// takes a while, so that the reads end in any order, and brings other bytes from behind the end of the file. The memory has room
// for one layer, for a part of the model, or for all of it: then nothing is read any more once all experts have been used.
// 2. Which experts stay: the reads of many steps, against the order of last use.
// 3. Graphs that are stopped in between, and two graphs at once.
// 4. The start: too little memory, a stack without a source, a memory that is never used.
// 5. Experts that are there, taken out of the memory for another device: the weights of the file, also while products bring in others.
// On Arm the backend computes a layer in one step with GGML_CPU_FUSE_EXPERTS=1 only, which this test sets.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

struct model_file {
    std::vector<uint8_t> bytes;
    size_t               alignment = 4096;
    int                  most_us   = 0;    // of a read
    std::atomic<int>     n_reads { 0 };
    std::atomic<int>     n_now   { 0 };    // at the same time
    std::atomic<int>     most    { 0 };
    std::atomic<bool>    bad     { false };
};

static bool read_file(void * file, uint64_t offs, size_t size, void * dst) {
    model_file & f = *(model_file *) file;
    const uint32_t n = (uint32_t) f.n_reads.fetch_add(1);
    const int now = f.n_now.fetch_add(1) + 1;
    for (int most = f.most.load(); now > most && !f.most.compare_exchange_weak(most, now);) {}
    if (offs % f.alignment != 0 || size % f.alignment != 0 || (uintptr_t) dst % f.alignment != 0 || size == 0 || offs >= f.bytes.size()) {
        f.bad = true;
    } else {
        if (f.most_us > 0) {
            std::this_thread::sleep_for(std::chrono::microseconds((n*2654435761u >> 8) % (uint32_t) f.most_us));
        }
        memset(dst, 0xAA, size);
        memcpy(dst, &f.bytes[offs], std::min<uint64_t>(size, f.bytes.size() - offs));
    }
    f.n_now.fetch_sub(1);
    return true;
}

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

// random bytes with random fp16 scales
static std::vector<uint8_t> random_weights(const ggml_tensor * w, std::mt19937 & rng) {
    std::vector<uint8_t> out(ggml_nbytes(w));
    for (size_t i = 0; i < out.size(); i += 4) {
        const uint32_t r = (uint32_t) rng();
        memcpy(&out[i], &r, std::min<size_t>(4, out.size() - i));
    }
    std::vector<size_t> scales;
    switch (w->type) {
        case GGML_TYPE_T3_1:
        case GGML_TYPE_U9_1:
        case GGML_TYPE_U27_1:
        case GGML_TYPE_U81_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:  scales = { 0 };                                 break;
        case GGML_TYPE_T3_3:  scales = { 0, 2 };                              break;
        case GGML_TYPE_P5_1:  scales = { 38 };                                break;
        case GGML_TYPE_P5_2:  scales = { 38, 40 };                            break;
        case GGML_TYPE_U27_2: scales = { 80 };                                break;
        case GGML_TYPE_P5_4:
        case GGML_TYPE_T3_7:  scales = { 0, 2, 4, 6, 8, 10, 12, 14, 16, 18 }; break;
        default:              break; // codes of a grid
    }
    for (size_t off = 0; off < out.size(); off += ggml_type_size(w->type)) {
        for (size_t s : scales) {
            const ggml_fp16_t d = ggml_fp32_to_fp16(((rng() & 1) ? 1.0f : -1.0f)*std::ldexp(1.0f + (rng() % 64)/64.0f, -5));
            memcpy(&out[off + s], &d, sizeof(d));
        }
    }
    return out;
}

static std::vector<uint8_t> bytes_of(const ggml_tensor * t) {
    const uint8_t * p = (const uint8_t *) t->data;
    return std::vector<uint8_t>(p, p + ggml_nbytes(t));
}

struct tester {
    ggml_backend_t             backend;
    ggml_backend_buffer_type_t repack;
    std::mt19937               rng{4321};
    int                        cases = 0, fails = 0;

    void record(const std::string & what, const std::string & error) {
        cases++;
        if (!error.empty()) {
            fails++;
            printf("  %s: %s FAIL\n", what.c_str(), error.c_str());
        }
    }
};

struct moe_params {
    int64_t   K = 512, F = 1024;     // floats of a row of the layers' inputs and outputs, and of up's output
    int64_t   E = 10, U = 3;         // experts, those of a token
    int       L = 3;                 // layers
    bool      gate    = true;
    int       n_stack = 2;           // of each projection
    ggml_type type[2] = { GGML_TYPE_T3_2, GGML_TYPE_P5_1 };
    bool      scaled  = false;       // the weights have a scale for each row of an expert
    bool      twice   = false;       // the last expert is in both of down's stacks: the output is the sum of the two

    std::string name() const {
        return std::to_string(L) + " layers " + std::to_string(K) + " -> " + std::to_string(F) + (gate ? "" : ", no gate") + ", " + std::to_string(U) + " of " +
               std::to_string(E) + " experts, " + ggml_type_name(type[0]) + (n_stack == 2 ? std::string(" ") + ggml_type_name(type[1]) : "") +
               (scaled ? ", scales" : "") + (twice ? ", an expert twice" : "");
    }
};

// the inputs of a graph
struct batch {
    int64_t                    T;
    ggml_context *             ctx;
    ggml_backend_buffer_t      buf;
    ggml_tensor *              x;
    std::vector<ggml_tensor *> ids, router;     // of each layer: the experts of the tokens, and their weights

    batch(const moe_params & c, int64_t T, std::mt19937 & rng) : T(T) {
        ggml_init_params ip = { (size_t) (1 + 2*c.L)*ggml_tensor_overhead(), nullptr, true };
        ctx = ggml_init(ip);
        x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.K, T);
        for (int l = 0; l < c.L; l++) {
            ids.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.U, T));
            router.push_back(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, c.U, T));
        }
        buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (ggml_tensor * a = ggml_get_first_tensor(ctx); a; a = ggml_get_next_tensor(ctx, a)) {
            for (int64_t i = 0; a->type == GGML_TYPE_F32 && i < ggml_nelements(a); i++) {
                ((float *) a->data)[i] = nd(rng);
            }
        }
        // a token's experts are distinct, and the first half of them is used more often
        std::vector<int32_t> order(c.E);
        for (ggml_tensor * a : ids) {
            for (int64_t i = 0; i < T; i++) {
                for (int64_t e = 0; e < c.E; e++) {
                    order[e] = (int32_t) e;
                }
                const int64_t among = rng() % 3 ? std::max(c.U, c.E/2) : c.E;
                std::shuffle(order.begin(), order.begin() + among, rng);
                memcpy((int32_t *) a->data + i*c.U, order.data(), c.U*sizeof(int32_t));
            }
        }
    }
    ~batch() {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    batch(const batch &) = delete;
    batch & operator=(const batch &) = delete;
};

// where a graph's weights are, and how its layers are computed
enum place_of_weights { FROM_FILE, IN_REPACK };
enum graph_form { ONE_STEP, PAIRS, ALL_NODES };

struct moe_graph {
    ggml_cgraph *              gf;
    std::vector<ggml_tensor *> outputs;
    std::vector<ggml_tensor *> products;        // of the first layer, without those that end the step
    std::vector<ggml_tensor *> written;         // its nodes that are written in any case
};

struct moe_model {
    const moe_params      c;
    ggml_context *        ctx[2], * ctx_map;
    ggml_backend_buffer_t buf[2], buf_map;
    std::vector<ggml_tensor *> w[2][3][2];      // [layer]: up, gate and down
    std::vector<ggml_tensor *> scale[3][2];     // of the weights
    std::vector<ggml_tensor *> map[2][2];       // of up and gate, of down: an expert's place in a stack, or -1
    model_file            file;
    std::map<const ggml_tensor *, size_t> offs; // of a stack in the file
    bool                  ok = true;

    moe_model(tester & t, const moe_params & c, bool sources = true) : c(c) {
        ggml_init_params ip = { (size_t) (10*c.L)*ggml_tensor_overhead(), nullptr, true };
        for (auto & a : ctx) {
            a = ggml_init(ip);
        }
        ctx_map = ggml_init(ip);
        std::vector<std::vector<float>> places;
        for (int l = 0; l < c.L; l++) {
            int64_t n[2][2];
            for (int d = 0; d < 2; d++) {
                std::vector<float> at[2] = { std::vector<float>(c.E, -1.0f), std::vector<float>(c.E, -1.0f) };
                n[d][0] = n[d][1] = 0;
                for (int64_t e = 0; e < c.E; e++) {
                    const int s = c.n_stack == 1 ? 0 : e < 2 ? (int) e : (int) (t.rng() % 5 < 2);
                    at[s][e] = (float) n[d][s]++;
                    if (c.twice && d == 1 && e == c.E - 1) {
                        at[1 - s][e] = (float) n[d][1 - s]++;
                    }
                }
                for (int s = 0; s < c.n_stack; s++) {
                    map[d][s].push_back(ggml_new_tensor_2d(ctx_map, GGML_TYPE_F32, 1, c.E));
                    places.push_back(at[s]);
                }
            }
            for (int p = 0; p < 3; p++) {
                for (int s = 0; s < c.n_stack; s++) {
                    scale[p][s].push_back(c.scaled ? ggml_new_tensor_2d(ctx_map, GGML_TYPE_F32, p == 2 ? c.K : c.F, n[p == 2][s]) : nullptr);
                    for (int where = 0; where < 2; where++) {
                        ggml_tensor * a = p == 1 && !c.gate ? nullptr : ggml_new_tensor_3d(ctx[where], c.type[s], p == 2 ? c.F : c.K, p == 2 ? c.K : c.F, n[p == 2][s]);
                        w[where][p][s].push_back(a);
                    }
                }
            }
        }
        buf[FROM_FILE] = ggml_backend_alloc_ctx_tensors_from_buft(ctx[FROM_FILE], ggml_backend_cpu_experts_buffer_type());
        buf[IN_REPACK] = ggml_backend_alloc_ctx_tensors_from_buft(ctx[IN_REPACK], t.repack);
        buf_map        = ggml_backend_alloc_ctx_tensors_from_buft(ctx_map, ggml_backend_cpu_buffer_type());
        if (!buf[FROM_FILE] || !buf[IN_REPACK]) {
            ok = false;
            return;
        }
        // names: a graph gives one to each leaf without, and two threads may build graphs with these
        for (ggml_context * from : { ctx[0], ctx[1], ctx_map }) {
            int n = 0;
            for (ggml_tensor * a = ggml_get_first_tensor(from); a; a = ggml_get_next_tensor(from, a)) {
                ggml_format_name(a, "weight_%d", n++);
            }
        }
        size_t i = 0;
        for (ggml_tensor * a = ggml_get_first_tensor(ctx_map); a; a = ggml_get_next_tensor(ctx_map, a)) {
            if (a->ne[0] == 1) {
                memcpy(a->data, places[i++].data(), ggml_nbytes(a));
                continue;
            }
            for (int64_t k = 0; k < ggml_nelements(a); k++) {
                ((float *) a->data)[k] = (t.rng() % 2 ? 1.0f : -1.0f)*(0.5f + (t.rng() % 1024)/1024.0f);
            }
        }
        // the tensors in the file: in any order, at multiples of 32 bytes. The last one ends the file
        struct entry {
            int l, p, s;
        };
        std::vector<entry> entries;
        for (int l = 0; l < c.L; l++) {
            for (int p = 0; p < 3; p++) {
                for (int s = 0; s < c.n_stack && w[FROM_FILE][p][s][l]; s++) {
                    entries.push_back({ l, p, s });
                }
            }
        }
        std::shuffle(entries.begin(), entries.end(), t.rng);
        for (const entry & e : entries) {
            ggml_tensor * a = w[FROM_FILE][e.p][e.s][e.l];
            const std::vector<uint8_t> bytes = random_weights(a, t.rng);
            file.bytes.resize((file.bytes.size() + 31)/32*32 + 32*(t.rng() % 300), 0x55);
            offs[a] = file.bytes.size();
            if (sources) {
                ggml_backend_cpu_experts_set_source(a, read_file, &file, offs[a], e.l);
            }
            file.bytes.insert(file.bytes.end(), bytes.begin(), bytes.end());
            ggml_backend_tensor_set(w[IN_REPACK][e.p][e.s][e.l], bytes.data(), 0, bytes.size());
        }
    }
    ~moe_model() {
        for (int i = 0; i < 2; i++) {
            ggml_backend_buffer_free(buf[i]);
            ggml_free(ctx[i]);
        }
        ggml_backend_buffer_free(buf_map);
        ggml_free(ctx_map);
    }

    bool read_ahead = true;

    bool start(size_t size, int n_readers, int n_threads, int n_buffers = 0) {
        ggml_cpu_experts_params params;
        params.read_ahead = read_ahead;
        params.size      = size;
        params.alignment = file.alignment;
        params.n_readers = n_readers;
        params.n_threads = n_threads;
        params.n_buffers = n_buffers;
        return ggml_backend_cpu_experts_start(buf[FROM_FILE], &params);
    }
    // with the least memory that is enough, and more
    size_t start_least(size_t more, int n_readers, int n_threads, int n_buffers = 0) {
        size_t size = more;
        while (!start(size, n_readers, n_threads, n_buffers)) {
            size += 64*1024;
        }
        return size;
    }
    ggml_cpu_experts_stats stats() const {
        ggml_cpu_experts_stats s;
        ggml_backend_cpu_experts_get_stats(buf[FROM_FILE], &s);
        return s;
    }

    moe_graph build(ggml_context * ctx, const batch & b, place_of_weights where, graph_form form) const {
        moe_graph g;
        g.gf = ggml_new_graph_custom(ctx, 128*c.L, false);
        const int64_t U = c.U, T = b.T;
        ggml_tensor * x = ggml_scale(ctx, b.x, 1.0f);
        for (int l = 0; l < c.L; l++) {
            ggml_tensor * flat = ggml_reshape_1d(ctx, b.ids[l], U*T);
            ggml_tensor * ids[2][2] = {};
            std::vector<ggml_tensor *> nodes;
            auto add = [&](ggml_tensor * a) {
                ggml_build_forward_expand(g.gf, a);
                nodes.push_back(a);
                return a;
            };
            auto product = [&](int p, ggml_tensor * a) {
                ggml_build_forward_expand(g.gf, a);
                if (c.n_stack == 1) {
                    return add(ggml_mul_mat_id_ext(ctx, w[where][p][0][l], a, b.ids[l], scale[p][0][l], nullptr));
                }
                ggml_tensor * y[2];
                for (int s = 0; s < 2; s++) {
                    ggml_tensor *& at = ids[p == 2][s];
                    if (at == nullptr) {
                        ggml_tensor * rows = ggml_get_rows(ctx, map[p == 2][s][l], flat);
                        at = ggml_cast(ctx, ggml_reshape_2d(ctx, rows, U, T), GGML_TYPE_I32);
                        ggml_build_forward_expand(g.gf, at);
                        g.written.push_back(rows);
                        g.written.push_back(at);
                    }
                    y[s] = ggml_mul_mat_id_ext(ctx, w[where][p][s][l], a, at, scale[p][s][l], nullptr);
                }
                add(y[0]);
                add(y[1]);
                return add(ggml_add(ctx, y[0], y[1]));
            };
            ggml_tensor * in  = ggml_reshape_3d(ctx, x, c.K, 1, T);
            ggml_tensor * up  = product(0, in);
            ggml_tensor * cur = add(c.gate ? ggml_swiglu_split(ctx, product(1, in), up) : ggml_silu(ctx, up));
            if (form == PAIRS) {
                cur = add(ggml_rms_norm(ctx, cur, 1e-6f));
            }
            const size_t n_front = nodes.size() - 1;
            ggml_tensor * down = product(2, cur);
            ggml_tensor * mul  = add(ggml_mul(ctx, down, b.router[l]));
            ggml_tensor * sum  = nullptr;
            for (int64_t e = 0; e < U; e++) {
                ggml_tensor * v = ggml_view_2d(ctx, mul, c.K, T, mul->nb[2], e*mul->nb[1]);
                ggml_build_forward_expand(g.gf, v);
                sum = U == 1 ? add(ggml_cont(ctx, v)) : sum == nullptr ? v : add(ggml_add(ctx, sum, v));
            }
            if (form == ALL_NODES) {
                for (ggml_tensor * a : nodes) {
                    ggml_set_output(a);
                }
            }
            // the products of up and gate, and what is written behind them
            if (l == 0) {
                g.products = { up };
            }
            x = ggml_rms_norm(ctx, ggml_add(ctx, x, sum), 1e-6f);
            if (U == 1) {
                g.written.push_back(mul); // the step ends there
            }
            if (c.twice) {
                g.written.insert(g.written.end(), nodes.begin() + n_front, nodes.end()); // node by node from down's input on
            }
            g.written.push_back(sum);
            g.written.push_back(x->src[0]);
            g.written.push_back(x);
            ggml_set_output(x);
            ggml_build_forward_expand(g.gf, x);
            g.outputs.push_back(x);
        }
        return g;
    }
};

static const char * form_names[] = { "one step", "pairs", "all nodes" };

// computes a graph; its outputs stay readable until the scheduler is freed
struct computed {
    ggml_context *        ctx;
    ggml_backend_sched_t  sched;
    moe_graph             g;
    ggml_status           status;

    computed(ggml_backend_t backend, const moe_model & m, const batch & b, place_of_weights where, graph_form form) {
        ggml_init_params ip = { (size_t) (128*m.c.L)*ggml_tensor_overhead() + ggml_graph_overhead_custom(128*m.c.L, false), nullptr, true };
        ctx   = ggml_init(ip);
        sched = ggml_backend_sched_new(&backend, nullptr, 1, 128*m.c.L, false, false);
        g     = m.build(ctx, b, where, form);
        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, g.gf));
        for (ggml_tensor * a : g.products) {
            memset(a->data, 0xFF, ggml_nbytes(a));
        }
        status = ggml_backend_sched_graph_compute(sched, g.gf);
    }
    ~computed() {
        ggml_backend_sched_free(sched);
        ggml_free(ctx);
    }
    computed(const computed &) = delete;
    computed & operator=(const computed &) = delete;

    std::vector<std::vector<uint8_t>> outputs() const {
        std::vector<std::vector<uint8_t>> all;
        for (const ggml_tensor * a : g.outputs) {
            all.push_back(bytes_of(a));
        }
        return all;
    }

    // whether the first layer was one step: the memory of up's product still holds what was there before, apart from the places of nodes
    // that are written in any case. 1 or 0, -1 if they have all of it
    int in_one_step() const {
        int result = -1;
        for (const ggml_tensor * a : g.products) {
            const uint8_t * p = (const uint8_t *) a->data;
            for (size_t at = 0, size = ggml_nbytes(a); at < size; at += 13*sizeof(float)) {
                const bool other = std::any_of(g.written.begin(), g.written.end(), [&](const ggml_tensor * o) {
                    const uint8_t * q = (const uint8_t *) o->data;
                    return p + at >= q && p + at < q + ggml_nbytes(o);
                });
                if (!other && p[at] != 0xFF) {
                    return 0;
                }
                result = other ? result : 1;
            }
        }
        return result;
    }
};

static bool is_finite(const moe_graph & g) {
    for (const ggml_tensor * a : g.outputs) {
        for (int64_t i = 0; i < ggml_nelements(a); i++) {
            if (!std::isfinite(((const float *) a->data)[i])) {
                return false;
            }
        }
    }
    return true;
}

// room for all experts, beside the buffers of the reads
static constexpr double ALL_EXPERTS = 4.0;

// more: memory in addition to the least that is enough, in parts of all experts
static void test_model(tester & t, const moe_params & c, double more, const std::vector<int64_t> & tokens, const std::vector<int> & threads) {
    moe_model m(t, c);
    if (!m.ok) {
        t.record(c.name(), "the weights are not repacked");
        return;
    }
    m.file.alignment    = std::vector<size_t>{ 1, 512, 4096, 65536 }[t.rng() % 4];
    m.file.most_us      = std::vector<int>{ 0, 50, 400 }[t.rng() % 3];
    const int n_readers = 1 + t.rng() % 8;
    // a large layer has more reads than there are buffers: a thread that waits has to make room then
    const int n_buffers = std::vector<int>{ 0, 1, 2, 7 }[t.rng() % 4];
    m.start_least((size_t) (more*ggml_backend_buffer_get_size(m.buf[IN_REPACK])), n_readers, 1 + t.rng() % 4, n_buffers);
    const std::string name = c.name() + ", " + std::to_string(more).substr(0, 4) + " more, " + std::to_string(n_readers) + " readers, " +
                             (n_buffers > 0 ? std::to_string(n_buffers) : "all") + " buffers, reads of up to " +
                             std::to_string(m.file.most_us) + " us at " + std::to_string(m.file.alignment);
    size_t size_file = 0;
    int64_t n_all = 0;
    for (ggml_tensor * a = ggml_get_first_tensor(m.ctx[FROM_FILE]); a; a = ggml_get_next_tensor(m.ctx[FROM_FILE], a)) {
        n_all     += a->ne[2];
        size_file += ggml_nbytes(a);
    }
    for (int64_t T : tokens) {
        const batch b(c, T, t.rng);
        const int nth = threads[t.rng() % threads.size()];
        ggml_backend_cpu_set_n_threads(t.backend, nth);
        const std::string what = name + ", " + std::to_string(T) + " tokens, " + std::to_string(nth) + " threads";
        const computed ref(t.backend, m, b, IN_REPACK, ALL_NODES);
        const computed ref_norm(t.backend, m, b, IN_REPACK, PAIRS);
        if (!is_finite(ref.g) || !is_finite(ref_norm.g)) {
            t.record(what, "the reference is not finite");
            continue;
        }
        for (graph_form form : { ONE_STEP, PAIRS, ALL_NODES }) {
            const ggml_cpu_experts_stats before = m.stats();
            const computed y(t.backend, m, b, FROM_FILE, form);
            const ggml_cpu_experts_stats after = m.stats();
            const std::string error = y.status != GGML_STATUS_SUCCESS                                  ? "not computed" :
                                      y.outputs() != (form == PAIRS ? ref_norm : ref).outputs()        ? "the output differs" :
                                      form == ONE_STEP && y.in_one_step() == 0                         ? "not one step" :
                                      form == ALL_NODES && y.in_one_step() == 1                        ? "one step" :
                                      after.n_used - before.n_used > (uint64_t) n_all                  ? "more experts used than there are" :
                                      after.n_read - after.n_ahead - (before.n_read - before.n_ahead) > after.n_used - before.n_used ? "more experts read than used" :
                                      m.file.bad                                                       ? "a read at a wrong place" : "";
            t.record(what + ", " + form_names[form], error);
        }
    }
    if (more >= ALL_EXPERTS) {
        // all of them are used: every expert was read once, and that is the last time
        batch b(c, 1, t.rng);
        for (int pass = 0; pass < 2; pass++) {
            for (int64_t e0 = 0; e0 < c.E; e0++) {
                for (ggml_tensor * a : b.ids) {
                    for (int64_t u = 0; u < c.U; u++) {
                        ((int32_t *) a->data)[u] = (int32_t) ((e0 + u) % c.E);
                    }
                }
                const computed y(t.backend, m, b, FROM_FILE, ONE_STEP);
            }
            const ggml_cpu_experts_stats s = m.stats();
            t.record(name + ", all of them used", s.n_read != (uint64_t) n_all ? "read " + std::to_string(s.n_read) + " times, not " + std::to_string(n_all) :
                                                  s.n_bytes != size_file ? "other bytes read than the experts have" : "");
        }
    }
    t.record(name + ", readers", m.file.most > n_readers ? "more reads at once" : "");
}

// The rule of the memory for experts that are all of one size, in the order of their last use. A step needs distinct experts of one stack,
// in the order of their numbers. If a prompt needs so many that those of all stacks would be more than 3/5 of the room, those that are there
// keep their places, and those that it reads into a full memory are the first to go, but for the ones that the most outputs need, for 3/4 of
// the stack's part of the room: these are the last ones used. n_out: the outputs by expert
struct order_of_use {
    size_t               room;
    size_t               n_stack = 0;
    std::vector<int32_t> in; // the last one used first

    size_t step(const std::vector<int32_t> & need, const std::vector<int32_t> & n_out, bool prompt) {
        prompt = prompt && 5*need.size()*n_stack > 3*room;
        std::vector<int32_t> missing;
        for (int32_t e : need) {
            const auto it = std::find(in.begin(), in.end(), e);
            if (it == in.end()) {
                missing.push_back(e);
            } else if (!prompt) {
                in.erase(it);
                in.insert(in.begin(), e);
            }
        }
        for (int32_t e : missing) {
            const bool full = in.size() == room;
            for (size_t i = in.size(); full && i-- > 0;) {
                if (std::find(need.begin(), need.end(), in[i]) == need.end()) {
                    in.erase(in.begin() + i);
                    break;
                }
            }
            in.insert(prompt && full ? in.end() : in.begin(), e);
        }
        if (prompt) {
            std::vector<size_t> by_use(need.size());
            for (size_t i = 0; i < need.size(); i++) {
                by_use[i] = i;
            }
            std::stable_sort(by_use.begin(), by_use.end(), [&](size_t a, size_t b) { return n_out[a] > n_out[b]; });
            for (size_t i = std::min(need.size(), 3*room/(4*n_stack)); i-- > 0;) {
                in.erase(std::find(in.begin(), in.end(), need[by_use[i]]));
                in.insert(in.begin(), need[by_use[i]]);
            }
        }
        return missing.size();
    }
};

static void test_order(tester & t, size_t more) {
    moe_params c;
    c.K = c.F = 512;
    c.E = 8;
    c.L = 6;
    c.gate    = false;
    c.n_stack = 1;
    moe_model all(t, c);
    all.read_ahead = false;
    const size_t size = all.start_least(more, 3, 1);
    ggml_backend_cpu_set_n_threads(t.backend, 2);

    // the reads of one product with experts of the stack with number a
    ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    auto reads = [&](const moe_model & m, int a, const std::vector<int32_t> & ids, int64_t T) {
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor *  x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 512, 1, T);
        ggml_tensor *  id  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, ids.size()/T, T);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
        memset(x->data, 0, ggml_nbytes(x));
        memcpy(id->data, ids.data(), ggml_nbytes(id));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, ggml_mul_mat_id(ctx, m.w[FROM_FILE][a % 2 ? 2 : 0][0][a/2], x, id));
        ggml_backend_sched_t sched = ggml_backend_sched_new(&t.backend, nullptr, 1, 64, false, false);
        const uint64_t before = m.stats().n_read;
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_sched_free(sched);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return (size_t) (m.stats().n_read - before);
    };
    // How many have room: all of them once, then back, until one of them is not there any more
    const int32_t E = (int32_t) c.E, n_stack = 2*c.L, n_all = n_stack*E;
    bool all_read = true;
    for (int32_t i = 0; i < n_all; i++) {
        all_read = reads(all, i/E, { i % E }, 1) == 1 && all_read;
    }
    order_of_use o;
    o.room    = 0;
    o.n_stack = n_stack;
    while ((int32_t) o.room < n_all && reads(all, (n_all - 1 - (int32_t) o.room)/E, { (n_all - 1 - (int32_t) o.room) % E }, 1) == 0) {
        o.room++;
    }
    const std::string name = "experts one by one, room for " + std::to_string(o.room) + " of " + std::to_string(n_all);
    t.record(name, !all_read ? "an expert was there before its first use" : o.room < (size_t) 2*E ? "less room than for a layer" : "");

    // Memories of this size from the start, one for many steps and others for a few: while there is room, what a prompt reads is used last
    // like all the rest, and it takes a while from there until something else has to go in its place
    size_t n_wrong = 0, n_read = 0, n_steps = 0, n_short = 0, n_long = 0;
    for (int start = 0; start < 25; start++) {
        moe_model some(t, c);
        some.read_ahead = false;
        GGML_ASSERT(some.start(size, 3, 1));
        o.in.clear();
        for (int i = 0; i < (start == 0 ? 800 : 80); i++) {
            const int     a = t.rng() % n_stack;
            const bool    prompt = t.rng() % (i < 40 ? 2 : 5) == 0;
            const int64_t T = prompt ? 17 + t.rng() % 8 : 1, U = 1 + t.rng() % 4;
            std::vector<int32_t> ids, order(E), need, n_out;
            for (int32_t e = 0; e < E; e++) {
                order[e] = e;
            }
            const int64_t among = std::max<int64_t>(U, 1 + t.rng() % E);
            for (int64_t j = 0; j < T; j++) {
                std::shuffle(order.begin(), order.begin() + among, t.rng);
                ids.insert(ids.end(), order.begin(), order.begin() + U);
            }
            for (int32_t e = 0; e < E; e++) {
                if (std::find(ids.begin(), ids.end(), e) != ids.end()) {
                    need.push_back(a*E + e);
                    n_out.push_back((int32_t) std::count(ids.begin(), ids.end(), e));
                }
            }
            (prompt && 5*need.size()*n_stack <= 3*o.room ? n_short : n_long) += prompt;
            const size_t want = o.step(need, n_out, prompt), have = reads(some, a, ids, T);
            n_wrong += want != have;
            n_read  += have;
            n_steps += 1;
        }
    }
    t.record(name + ", " + std::to_string(n_steps) + " steps", n_wrong ? std::to_string(n_wrong) + " of them with other reads than the order of last use has" :
             n_read == 0 ? "nothing was read" : (n_short == 0 && (size_t) 5*n_stack <= 3*o.room) || n_long == 0 ? "no prompts of both kinds" : "");
}

// A long prompt in several parts with pauses between them, then single tokens: experts are read before their step asks for them, all of what it
// needs or a part, and it is the same as without
static void test_ahead(tester & t, moe_params c, int most_us, int pause_us) {
    moe_model m(t, c);
    m.file.most_us = most_us;
    m.start_least(0, 6, 1);
    ggml_backend_cpu_set_n_threads(t.backend, 4);
    const std::string name = c.name() + ", ahead, reads of up to " + std::to_string(most_us) + " us, pauses of " + std::to_string(pause_us) + " us";
    for (int i = 0; i < 12; i++) {
        const batch b(c, i % 6 == 5 ? 1 : 60, t.rng);
        const computed ref(t.backend, m, b, IN_REPACK, ALL_NODES), y(t.backend, m, b, FROM_FILE, i < 9 ? ONE_STEP : ALL_NODES);
        t.record(name + ", part " + std::to_string(i), y.outputs() != ref.outputs() ? "the output differs" : m.file.bad ? "a read at a wrong place" : "");
        std::this_thread::sleep_for(std::chrono::microseconds(pause_us));
    }
    const ggml_cpu_experts_stats s = m.stats();
    t.record(name, pause_us > 20*most_us && s.n_ahead == 0 ? "nothing was read ahead" : s.n_ahead > s.n_read ? "more read ahead than read" : "");
}

// graphs that are stopped between two nodes; the next one is right all the same
static void test_stopped(tester & t, const moe_params & c) {
    moe_model m(t, c);
    m.file.most_us = 100;
    m.start_least(0, 4, 1);
    ggml_backend_cpu_set_n_threads(t.backend, 4);
    int n_stopped = 0;
    for (int i = 0; i < 24; i++) {
        const batch b(c, i % 3 == 0 ? 20 : 1, t.rng), other(c, 1 + t.rng() % 3, t.rng);
        const graph_form form = (graph_form) (i % 3);
        int left = 1 + t.rng() % 40;
        ggml_backend_cpu_set_abort_callback(t.backend, [](void * data) { return --*(int *) data == 0; }, &left);
        {
            const computed y(t.backend, m, b, FROM_FILE, form);
            n_stopped += y.status == GGML_STATUS_ABORTED;
        }
        ggml_backend_cpu_set_abort_callback(t.backend, nullptr, nullptr);
        const computed ref(t.backend, m, other, IN_REPACK, ALL_NODES), y(t.backend, m, other, FROM_FILE, i % 2 ? ONE_STEP : ALL_NODES);
        t.record(c.name() + ", behind a stopped graph", y.outputs() != ref.outputs() ? "the output differs" : "");
    }
    t.record(c.name() + ", stopped graphs", n_stopped < 12 ? "only " + std::to_string(n_stopped) + " graphs were stopped" : "");
}

// two contexts with the same weights
static void test_two_graphs(tester & t, const moe_params & c) {
    moe_model m(t, c);
    m.file.most_us = 100;
    m.start_least(256*1024, 4, 1);
    const int n = 12;
    std::vector<std::unique_ptr<batch>> batches;
    std::vector<std::vector<std::vector<uint8_t>>> want, have(2*n);
    ggml_backend_cpu_set_n_threads(t.backend, 2);
    for (int i = 0; i < 2*n; i++) {
        batches.emplace_back(new batch(c, i % 5 == 0 ? 18 : 1 + i % 2, t.rng));
        want.push_back(computed(t.backend, m, *batches.back(), IN_REPACK, ALL_NODES).outputs());
    }
    auto run = [&](int k) {
        ggml_backend_t backend = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(backend, 2 + k);
        for (int i = k; i < 2*n; i += 2) {
            have[i] = computed(backend, m, *batches[i], FROM_FILE, i % 4 < 2 ? ONE_STEP : ALL_NODES).outputs();
        }
        ggml_backend_free(backend);
    };
    std::thread second(run, 1);
    run(0);
    second.join();
    for (int i = 0; i < 2*n; i++) {
        t.record(c.name() + ", two graphs at once", have[i] != want[i] ? "the output differs" : "");
    }
}

// Bytes offs .. offs + size - 1 of a stack out of the memory: "" if they are not there, "right" if they hold the file's weights. The bytes may
// be others where 4 digits are in one, so the rows are compared as floats
static std::string take_out(const moe_model & m, const ggml_tensor * w, size_t offs, size_t size) {
    std::vector<uint8_t> got(size + 128, 0xCC);
    if (!ggml_backend_cpu_experts_try_get(w, got.data() + 64, offs, size)) {
        return std::count(got.begin(), got.end(), 0xCC) == (int64_t) got.size() ? "" : "written though they are not there";
    }
    for (int i = 0; i < 64; i++) {
        if (got[i] != 0xCC || got[size + 64 + i] != 0xCC) {
            return "more is written than the size";
        }
    }
    for (size_t i = 0; w->type == GGML_TYPE_U81_1 && i < size; i++) {
        if ((offs + i) % 108 >= 106 && got[64 + i] != 0) {
            return "a pad that is not zero";
        }
    }
    const size_t row = w->nb[1], r0 = offs/row, r1 = (offs + size + row - 1)/row;
    const uint8_t * in_file = &m.file.bytes[m.offs.at(w) + r0*row];
    std::vector<uint8_t> a(in_file, in_file + (r1 - r0)*row), b = a;
    memcpy(&b[offs - r0*row], got.data() + 64, size);
    std::vector<float> fa(w->ne[0]), fb(w->ne[0]);
    for (size_t r = 0; r < r1 - r0; r++) {
        ggml_get_type_traits(w->type)->to_float(&a[r*row], fa.data(), w->ne[0]);
        ggml_get_type_traits(w->type)->to_float(&b[r*row], fb.data(), w->ne[0]);
        if (memcmp(fa.data(), fb.data(), fa.size()*sizeof(float)) != 0) {
            return "other weights than in the file";
        }
    }
    return "right";
}

static std::vector<const ggml_tensor *> stacks_of(const moe_model & m) {
    std::vector<const ggml_tensor *> res;
    for (const auto & [w, offs] : m.offs) {
        res.push_back(w);
    }
    std::sort(res.begin(), res.end(), [](const ggml_tensor * a, const ggml_tensor * b) { return strcmp(a->name, b->name) < 0; });
    return res;
}

// the least length of a row that both types can have
static int64_t row_unit(const moe_params & c) {
    return std::lcm(std::lcm(ggml_blck_size(c.type[0]), c.n_stack == 2 ? ggml_blck_size(c.type[1]) : (int64_t) 128), (int64_t) 128);
}

static void test_copies(tester & t, ggml_type type, bool can) {
    moe_params c;
    c.type[0] = c.type[1] = type;
    c.L = 1;
    c.K = std::max<int64_t>(512, row_unit(c));
    c.F = c.K*(1 + t.rng() % 3);
    moe_model m(t, c);
    m.start_least((size_t) (1.1*ggml_backend_buffer_get_size(m.buf[IN_REPACK])), 3, 1);
    ggml_backend_cpu_set_n_threads(t.backend, 3);
    for (const char * used : { "none", "some", "all" }) {
        for (int64_t e0 = 0; e0 < (used[0] == 'n' ? 0 : used[0] == 's' ? 2 : c.E); e0++) {
            const batch b(c, 1, t.rng);
            for (int64_t u = 0; u < c.U; u++) {
                ((int32_t *) b.ids[0]->data)[u] = (int32_t) ((e0 + u) % c.E);
            }
            const computed y(t.backend, m, b, FROM_FILE, ONE_STEP);
        }
        std::string error;
        uint64_t n_there = 0;
        for (const ggml_tensor * w : stacks_of(m)) {
            const size_t size = ggml_nbytes(w), each = w->nb[2];
            std::vector<bool> there;
            for (int64_t e = 0; e < w->ne[2]; e++) {
                there.push_back(ggml_backend_cpu_experts_try_get(w, nullptr, e*each, each));
                n_there += there.back();
            }
            for (int i = 0; i < 24; i++) {
                size_t offs = i == 0 ? 0 : t.rng() % size, n = i == 0 ? size : 1 + t.rng() % (size - offs);
                if (i % 3 == 1) {
                    // whole experts
                    offs = offs/each*each;
                    n    = std::min(size - offs, (n/each + 1)*each);
                } else if (i % 3 == 2) {
                    n = std::min<size_t>(n, 1 + t.rng() % 300);
                }
                const bool all = std::count(there.begin() + offs/each, there.begin() + (offs + n - 1)/each + 1, false) == 0;
                const std::string have = take_out(m, w, offs, n);
                if (have != (all ? "right" : "") || ggml_backend_cpu_experts_try_get(w, nullptr, offs, n) != all) {
                    error = have.empty() ? "not there" : have == "right" ? "there though an expert is not" : have;
                }
            }
        }
        // the memory has room for all: what was read is there
        if (n_there != (can ? m.stats().n_read : 0)) {
            error = std::to_string(n_there) + " experts are there";
        }
        t.record(std::string("copies of ") + ggml_type_name(type) + ", " + used + " used", error);
    }
}

// two threads take experts out while products bring in others
static void test_copies_at_once(tester & t, const moe_params & c, int most_us) {
    moe_model m(t, c);
    m.file.most_us = most_us;
    m.start_least(0, 4, 1);
    const std::vector<const ggml_tensor *> stacks = stacks_of(m);
    std::atomic<bool> stop { false };
    std::atomic<int>  n_there { 0 }, n_away { 0 }, n_bad { 0 };
    auto copy = [&](int k) {
        std::mt19937 rng(77 + k);
        while (!stop) {
            const ggml_tensor * w = stacks[rng() % stacks.size()];
            const size_t offs = rng() % ggml_nbytes(w), n = std::min<size_t>(ggml_nbytes(w) - offs, 1 + rng() % (2*w->nb[2]));
            const std::string have = take_out(m, w, offs, n);
            (have.empty() ? n_away : have == "right" ? n_there : n_bad)++;
        }
    };
    std::thread others[2] = { std::thread(copy, 0), std::thread(copy, 1) };
    ggml_backend_cpu_set_n_threads(t.backend, 3);
    int n_wrong = 0;
    for (int i = 0; i < 60 || (n_there < 200 && i < 3000); i++) {
        const batch b(c, i % 5 == 0 ? 18 : 1 + i % 2, t.rng);
        const computed ref(t.backend, m, b, IN_REPACK, ALL_NODES), y(t.backend, m, b, FROM_FILE, i % 3 ? ONE_STEP : ALL_NODES);
        n_wrong += y.outputs() != ref.outputs();
    }
    stop = true;
    others[0].join();
    others[1].join();
    t.record(c.name() + ", copies beside the products", n_bad ? std::to_string(n_bad) + " of " + std::to_string(n_bad + n_there) + " copies hold something else" :
             n_wrong ? "the output differs" : n_there == 0 || n_away == 0 ? "tests nothing" : "");
}

static void test_start(tester & t) {
    moe_params c;
    {
        moe_model m(t, c);
        t.record("a memory that is never started", !m.ok ? "no buffer" : "");
    }
    {
        moe_model m(t, c, false);
        t.record("experts without a source", m.start(1u << 30, 1, 1) ? "started" : "");
    }
    {
        moe_model m(t, c);
        const bool none = m.start(0, 1, 1), little = m.start(200*1024, 1, 1), enough = m.start(1u << 28, 2, 4);
        const ggml_cpu_experts_stats s = m.stats();
        t.record("too little memory, then enough", none || little ? "started with too little" : !enough ? "not started" :
                 s.n_used + s.n_read + s.n_bytes > 0 || m.file.n_reads > 0 ? "something was read at the start" : "");
    }
}

int main() {
#if defined(_WIN32)
    _putenv_s("GGML_CPU_FUSE_EXPERTS", "1");
#else
    setenv("GGML_CPU_FUSE_EXPERTS", "1", 1);
#endif
    ggml_log_set([](ggml_log_level, const char *, void *) {}, nullptr);

    tester t;
    t.backend = ggml_backend_cpu_init();
    t.repack  = find_repack_buft(ggml_backend_get_device(t.backend));
    if (t.repack == nullptr || !moe_model(t, moe_params()).ok) {
        printf("SKIP: this build has no fork repack\n");
        ggml_backend_free(t.backend);
        return 0;
    }

    test_start(t);

    const std::vector<int>       threads = { 1, 2, 3, 4, 8 };
    std::vector<ggml_type>       types   = { GGML_TYPE_T3_2, GGML_TYPE_T3_3, GGML_TYPE_U27_1, GGML_TYPE_P5_1, GGML_TYPE_U81_1, GGML_TYPE_U27_2, GGML_TYPE_T3_1, GGML_TYPE_T3_4,
                                             GGML_TYPE_T3_7, GGML_TYPE_U9_1, GGML_TYPE_U9_2, GGML_TYPE_P5_2, GGML_TYPE_P5_4, GGML_TYPE_Q5_0 };
    {
        // not in every build
        moe_params c;
        c.type[0] = c.type[1] = GGML_TYPE_Q8_0;
        if (moe_model(t, c).ok) {
            types.push_back(GGML_TYPE_Q8_0);
        }
    }
    for (double more : { 0.0, 0.0, 0.3, 0.6, ALL_EXPERTS }) {
        for (int n_stack : { 1, 2 }) {
            for (bool gate : { false, true }) {
                moe_params c;
                c.n_stack = n_stack;
                c.gate    = gate;
                c.type[0] = types[t.rng() % types.size()];
                c.type[1] = types[t.rng() % types.size()];
                const int64_t unit = std::max<int64_t>(512, row_unit(c));
                c.K       = unit*(1 + t.rng() % 2);
                c.F       = unit*(1 + t.rng() % 3);
                c.U       = 1 + t.rng() % 6;
                c.scaled  = t.rng() % 2;
                c.twice   = n_stack == 2 && t.rng() % 3 == 0;
                test_model(t, c, more, { 1, 1, 1, 2, 16, 17, 60, 1, 1 }, threads);
            }
        }
    }
    {
        // experts that come in several reads, in rounds
        moe_params c;
        c.K = 2048;
        c.F = 2560;
        c.E = 7;
        c.U = 5;
        c.L = 2;
        test_model(t, c, 0.1, { 1, 300, 1, 1 }, { 8 });
        // so many slots that a round has the fewest groups of down that it may have
        c.F = 512;
        test_model(t, c, 0.1, { 900, 1 }, { 8 });
        // 520 groups of rows: the pieces have 16 of them, the last one 8
        c         = moe_params();
        c.F       = 128*65;
        c.type[0] = GGML_TYPE_T3_3;
        c.gate    = false;
        c.n_stack = 1;
        test_model(t, c, 0.2, { 1, 40, 2 }, { 3, 4 });
        // more slots of an expert than are computed together
        c         = moe_params();
        c.F       = 512;
        c.E       = 4;
        c.scaled  = true;
        test_model(t, c, 0.2, { 400, 1, 400 }, { 1, 4, 8 });
        // and more than a round has
        c.F       = 4096;
        c.E       = 2;
        c.U       = 2;
        c.L       = 2;
        test_model(t, c, 0.0, { 300, 1, 300 }, { 4, 7 });
    }
    for (size_t more : { 0, 1 << 20, 3 << 20 }) {
        test_order(t, more);
    }
    for (int most_us : { 0, 100, 1000 }) {
        for (int pause_us : { 0, 1000, 40000 }) {
            for (int n_stack : { 1, 2 }) {
                moe_params c;
                c.n_stack = n_stack;
                c.scaled  = n_stack == 2;
                test_ahead(t, c, most_us, pause_us);
            }
        }
    }
    test_stopped(t, moe_params());
    test_two_graphs(t, moe_params());
    for (ggml_type type : types) {
        // the others have codes in the memory, or lie there in another type's form
#if defined(__aarch64__) || defined(_M_ARM64)
        // all of them are numbers of digits there
        const std::vector<ggml_type> back;
#else
        const std::vector<ggml_type> back = { GGML_TYPE_T3_1, GGML_TYPE_T3_2, GGML_TYPE_T3_3, GGML_TYPE_T3_4, GGML_TYPE_U9_1, GGML_TYPE_U9_2, GGML_TYPE_P5_1, GGML_TYPE_P5_2 };
#endif
        test_copies(t, type, std::find(back.begin(), back.end(), type) != back.end());
    }
#if !defined(__aarch64__) && !defined(_M_ARM64)
    // (nothing can be copied where every type is numbers of digits)
    test_copies_at_once(t, moe_params(), 0);
    test_copies_at_once(t, moe_params(), 100);
#endif

    ggml_backend_free(t.backend);
    printf("%s: %d / %d cases pass\n", t.fails ? "FAIL" : "OK", t.cases - t.fails, t.cases);
    return t.fails ? 1 : 0;
}
