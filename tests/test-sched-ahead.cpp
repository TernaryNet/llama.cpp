// the scheduler can send the weights in host memory to a device while the device computes the splits before [GGML_SCHED_AHEAD_MIB]
// the results must have the same bits as with the weights copied at the start of each split, for batches of different sizes one
// behind the other without waiting in between, for a graph that is computed again, and after a graph that was aborted
// each weight that is sent ahead has to save the scheduler the wait for the device
// the weights may not use more memory than allowed, and if there is less the scheduler has to go on without sending ahead

#include "late-device.h"

#include <cstdio>
#include <cstdlib>
#include <string>

static void set_env(const char * name, const std::string & value) {
#ifdef _WIN32
    _putenv_s(name, value.c_str());
#else
    setenv(name, value.c_str(), 1);
#endif
}

// layers with a dense part and experts, as in a model with the experts in host memory
struct toy_model {
    static const int64_t n_embd = 128;

    struct stack {
        ggml_tensor * exps;
        ggml_tensor * map; // expert -> row of the stack or -1, NULL if there is one stack only
    };

    struct layer {
        ggml_tensor * dense;  // on the device
        ggml_tensor * host;   // dense weight in host memory, or NULL
        ggml_tensor * router; // on the device
        std::vector<stack> up;
        std::vector<stack> down;
    };

    int64_t n_expert;
    int64_t n_used;
    int64_t n_ff;
    bool    locked; // the host memory is of the device's host buffer type, other memory is not sent ahead
    bool    shared; // two layers use the same experts
    std::vector<layer> layers;

    ggml_context_ptr        ctx_dev;
    ggml_context_ptr        ctx_host;
    ggml_backend_buffer_ptr buf_dev;
    ggml_backend_buffer_ptr buf_host;

    size_t max_stack = 0;
    size_t all_host  = 0;
    size_t n_host    = 0;
    size_t n_dense   = 0; // of them not experts

    toy_model(std::mt19937 & rng) {
        const ggml_type types[] = { GGML_TYPE_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_F16 };

        n_used   = 1 + rng() % 3;
        n_expert = 4 + rng() % 13;
        n_ff     = 32*(2 + rng() % 8);
        locked   = rng() % 8 != 0;
        layers.resize(1 + rng() % 5);
        shared   = layers.size() > 2 && rng() % 4 == 0;

        const ggml_init_params params = { 64*layers.size()*ggml_tensor_overhead(), nullptr, true };
        ctx_dev.reset(ggml_init(params));
        ctx_host.reset(ggml_init(params));

        for (layer & l : layers) {
            l.dense  = ggml_new_tensor_2d(ctx_dev.get(), GGML_TYPE_F32, n_embd, n_embd);
            l.router = ggml_new_tensor_2d(ctx_dev.get(), GGML_TYPE_F32, n_embd, n_expert);
            l.host   = rng() % 3 == 0 ? ggml_new_tensor_2d(ctx_host.get(), types[rng() % 4], n_embd, n_embd) : nullptr;
            n_dense += l.host != nullptr;

            if (shared && &l == &layers.back()) {
                l.up   = layers[0].up;
                l.down = layers[0].down;
                continue;
            }

            // the experts of a product in one or two stacks, the maps are used by the CPU
            const int64_t n_first = rng() % 2 ? n_expert : 1 + rng() % (n_expert - 1);
            auto new_stacks = [&](int64_t n_in, int64_t n_out) {
                std::vector<stack> res;
                for (int64_t n : { n_first, n_expert - n_first }) {
                    if (n > 0) {
                        res.push_back({
                            ggml_new_tensor_3d(ctx_host.get(), types[rng() % 4], n_in, n_out, n),
                            n < n_expert ? ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, n_expert) : nullptr,
                        });
                    }
                }
                return res;
            };
            l.up   = new_stacks(n_embd, n_ff);
            l.down = new_stacks(n_ff, n_embd);
        }

        buf_dev.reset (ggml_backend_alloc_ctx_tensors_from_buft(ctx_dev.get(),  late_buffer_type()));
        buf_host.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_host.get(), locked ? late_host_buffer_type() : ggml_backend_cpu_buffer_type()));
        ggml_backend_buffer_set_usage(buf_dev.get(),  GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (ggml_context * ctx : { ctx_dev.get(), ctx_host.get() }) {
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                if (t->type != GGML_TYPE_I32) {
                    fill(t, rng);
                    if (ctx == ctx_host.get()) {
                        max_stack = std::max(max_stack, ggml_nbytes(t));
                        all_host += ggml_nbytes(t);
                        n_host++;
                    }
                }
            }
        }

        for (layer & l : layers) {
            if (shared && &l == &layers.back()) {
                continue;
            }
            std::vector<int32_t> order(n_expert);
            for (int32_t i = 0; i < n_expert; i++) {
                order[i] = i;
            }
            std::shuffle(order.begin(), order.end(), rng);
            for (std::vector<stack> * stacks : { &l.up, &l.down }) {
                int64_t first = 0;
                for (stack & s : *stacks) {
                    if (s.map) {
                        std::vector<int32_t> map(n_expert, -1);
                        for (int64_t i = 0; i < s.exps->ne[2]; i++) {
                            map[order[first + i]] = i;
                        }
                        first += s.exps->ne[2];
                        ggml_backend_tensor_set(s.map, map.data(), 0, ggml_nbytes(s.map));
                    }
                }
            }
        }
    }

    // nothing may read the host memory any more
    void touch_host() const {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_host.get()); t != nullptr; t = ggml_get_next_tensor(ctx_host.get(), t)) {
            volatile char * data = (volatile char *) t->data;
            data[0] = data[0];
        }
    }

    static void fill(ggml_tensor * t, std::mt19937 & rng) {
        std::normal_distribution<float> dist(0.0f, 0.1f);
        std::vector<float> data(ggml_nelements(t));
        for (float & x : data) {
            x = dist(rng);
        }
        std::vector<uint8_t> res(ggml_nbytes(t));
        if (t->type == GGML_TYPE_F32) {
            memcpy(res.data(), data.data(), res.size());
        } else {
            ggml_quantize_chunk(t->type, data.data(), res.data(), 0, ggml_nrows(t), t->ne[0], nullptr);
        }
        ggml_backend_tensor_set(t, res.data(), 0, res.size());
    }

    ggml_tensor * products(ggml_context * ctx, const std::vector<stack> & stacks, ggml_tensor * cur, ggml_tensor * ids) const {
        ggml_tensor * res = nullptr;
        for (const stack & s : stacks) {
            ggml_tensor * part;
            if (s.map) {
                // the experts of the other stack are computed with the first expert and multiplied by 0
                ggml_tensor * rows = ggml_get_rows(ctx, s.map, ggml_reshape_1d(ctx, ids, ggml_nelements(ids)));
                rows = ggml_reshape_2d(ctx, rows, ids->ne[0], ids->ne[1]);
                ggml_tensor * rows_f = ggml_cast(ctx, rows, GGML_TYPE_F32);
                ggml_tensor * mask   = ggml_step(ctx, ggml_scale_bias(ctx, rows_f, 1.0f, 0.5f));
                rows = ggml_cast(ctx, ggml_clamp(ctx, ggml_dup(ctx, rows_f), 0.0f, 1e6f), GGML_TYPE_I32);
                part = ggml_mul_mat_id(ctx, s.exps, cur, rows);
                part = ggml_mul(ctx, part, ggml_reshape_3d(ctx, mask, 1, ids->ne[0], ids->ne[1]));
            } else {
                part = ggml_mul_mat_id(ctx, s.exps, cur, ids);
            }
            res = res ? ggml_add(ctx, res, part) : part;
        }
        return res;
    }

    ggml_cgraph * build(ggml_context * ctx, int64_t n_tokens, ggml_tensor ** inp, ggml_tensor ** out) const {
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 1024, false);

        ggml_tensor * cur = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_input(cur);
        *inp = cur;

        for (const layer & l : layers) {
            ggml_tensor * x = ggml_mul_mat(ctx, l.dense, cur);
            x   = ggml_soft_max(ctx, x);
            cur = ggml_rms_norm(ctx, ggml_add(ctx, cur, x), 1e-5f);
            if (l.host) {
                cur = ggml_add(ctx, cur, ggml_silu(ctx, ggml_mul_mat(ctx, l.host, cur)));
            }

            ggml_tensor * logits = ggml_mul_mat(ctx, l.router, cur);
            ggml_tensor * ids    = ggml_argsort_top_k(ctx, logits, n_used);
            ids = ggml_cont(ctx, ids);
            ggml_tensor * probs = ggml_get_rows(ctx, ggml_reshape_3d(ctx, ggml_soft_max(ctx, logits), 1, n_expert, n_tokens), ids);

            x = ggml_reshape_3d(ctx, cur, n_embd, 1, n_tokens);
            x = ggml_silu(ctx, products(ctx, l.up, x, ids));
            x = products(ctx, l.down, x, ids);
            x = ggml_mul(ctx, x, ggml_reshape_3d(ctx, probs, 1, n_used, n_tokens));
            for (int64_t i = 0; i < n_used; i++) {
                cur = ggml_add(ctx, cur, ggml_view_2d(ctx, x, n_embd, n_tokens, x->nb[2], i*x->nb[1]));
            }
            cur = ggml_rms_norm(ctx, cur, 1e-5f);
        }
        ggml_set_output(cur);
        *out = cur;
        ggml_build_forward_expand(gf, cur);
        return gf;
    }
};

struct step {
    int64_t            n_tokens;
    std::vector<float> inp;
    bool               again;    // compute the graph a second time
    int                abort_at; // the CPU stops the graph before this one of its nodes, -1: never
};

struct output {
    int64_t n_tokens;
    bool again;              // the graph was computed a second time
    std::vector<float> data; // empty if the graph was aborted
    size_t n_ahead;          // weights that a second backend sent
    size_t n_synchronize;    // times that the scheduler waited for the device
};

struct run_result {
    std::vector<output> outputs;
    size_t n_ahead      = 0;
    size_t n_aborted    = 0;
    size_t n_realloc    = 0;     // graphs that did not fit into the last allocation
    size_t n_busy       = 0;     // times that a backend was still busy after a synchronize
    size_t max_ahead    = 0;     // most memory of the weights that were sent ahead and not used yet
    size_t compute_size = 0;     // of the device's compute buffer
    bool   gave_up      = false; // there was not enough memory
};

// the CPU asks before each of its nodes whether it should go on
struct abort_state {
    int n_left = -1; // -1: never stop
};

static bool abort_callback(void * data) {
    auto * state = (abort_state *) data;
    return state->n_left >= 0 && state->n_left-- == 0;
}

struct run_params {
    int      ahead_mib        = 0;
    bool     parallel         = false;    // several copies of the graph, nothing is sent ahead then
    size_t   max_compute_size = SIZE_MAX; // there is no memory for a larger compute buffer
    bool     wait             = false;    // finish each graph before the next one
    int      max_delay_us     = 0;        // of each job of the device
    int      stop_delay_us    = 0;        // of each weight that is sent ahead in a graph that is stopped
    unsigned seed             = 0;
};

static run_result run(const toy_model & model, const std::vector<step> & steps, int64_t n_max, const run_params & rp) {
    set_env("GGML_SCHED_AHEAD_MIB",   std::to_string(rp.ahead_mib));
    set_env("GGML_SCHED_AHEAD_BATCH", "64");
    set_env("GGML_SCHED_DEBUG_REALLOC", "0"); // they are counted
    late_get_settings().max_delay_us = rp.max_delay_us;

    std::mt19937 rng(rp.seed);

    ggml_backend_ptr dev(ggml_backend_dev_init(late_device(), nullptr));
    ggml_backend_ptr cpu(ggml_backend_cpu_init());
    ggml_backend_cpu_set_n_threads(cpu.get(), 2);
    abort_state state;
    ggml_backend_cpu_set_abort_callback(cpu.get(), abort_callback, &state);

    ggml_backend_t             backends[] = { dev.get(), cpu.get() };
    ggml_backend_buffer_type_t bufts[]    = { late_buffer_type(), late_host_buffer_type() };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, bufts, 2, 2048, rp.parallel, true));

    const ggml_init_params params = { 1024*ggml_tensor_overhead() + ggml_graph_overhead_custom(1024, false), nullptr, true };
    ggml_tensor * inp;
    ggml_tensor * out;
    run_result res;
    ggml_backend_sched_set_realloc_callback(sched.get(), [](ggml_backend_sched_t, ggml_cgraph *, bool, bool, void * n) { ++*(size_t *) n; }, &res.n_realloc);

    const auto reserve = [&]() {
        ggml_backend_sched_reset(sched.get());
        ggml_context_ptr ctx(ggml_init(params));
        return ggml_backend_sched_reserve(sched.get(), model.build(ctx.get(), n_max, &inp, &out));
    };
    late_get_settings().max_buffer_size = rp.max_compute_size;
    if (!reserve()) {
        res.gave_up = true;
        GGML_ASSERT(reserve());
    }
    late_get_settings().max_buffer_size = SIZE_MAX;
    res.compute_size = ggml_backend_sched_get_buffer_size(sched.get(), dev.get());

    const auto count_ahead = [&]() {
        size_t n = 0;
        for (ggml_backend_t backend : late_get_registry().backends) {
            n += backend != dev.get() ? late_context(backend)->n_set_async : 0;
        }
        return n;
    };

    const auto synchronize = [&]() {
        ggml_backend_sched_synchronize(sched.get());
        for (ggml_backend_t backend : late_get_registry().backends) {
            res.n_busy += !late_context(backend)->queue.is_idle();
        }
        model.touch_host();
    };

    // the weights that were sent ahead, each until the split that uses it is computed
    std::vector<const ggml_tensor *> ahead;
    size_t size_ahead = 0;
    late_get_settings().on_set_tensor = [&](ggml_backend_t backend, const ggml_tensor * t) {
        if (backend != dev.get()) {
            ahead.push_back(t);
            size_ahead   += ggml_nbytes(t);
            res.max_ahead = std::max(res.max_ahead, size_ahead);
        }
    };
    late_get_settings().on_compute = [&](ggml_backend_t, const ggml_cgraph * graph) {
        for (int i = 0; i < graph->n_nodes; i++) {
            for (const ggml_tensor * src : graph->nodes[i]->src) {
                const auto it = src ? std::find(ahead.begin(), ahead.end(), src) : ahead.end();
                if (it != ahead.end()) {
                    size_ahead -= ggml_nbytes(src);
                    ahead.erase(it);
                }
            }
        }
    };

    for (size_t j = 0; j < steps.size(); j++) {
        const step & s     = steps[j];
        const bool   abort = s.abort_at >= 0 && rp.ahead_mib > 0;
        ggml_backend_sched_reset(sched.get());
        ggml_context_ptr ctx(ggml_init(params));
        ggml_cgraph * gf = model.build(ctx.get(), s.n_tokens, &inp, &out);
        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), gf));

        for (int i = 0; i < (s.again ? 2 : 1); i++) {
            std::vector<float> data = s.inp;
            if (i == 1) {
                // the input is host memory that the first computation may still read
                ggml_backend_sched_synchronize(sched.get());
                std::reverse(data.begin(), data.end());
            }
            ggml_backend_tensor_set(inp, data.data(), 0, ggml_nbytes(inp));

            state.n_left = abort ? s.abort_at : -1;
            const size_t n_ahead       = count_ahead();
            const size_t n_synchronize = late_context(dev.get())->n_synchronize;
            // after an aborted graph weights are still on their way when the next graph is computed
            late_get_settings().set_delay_us = abort ? rp.stop_delay_us : 0;
            ahead.clear();
            size_ahead = 0;
            const ggml_status status = ggml_backend_sched_graph_compute_async(sched.get(), gf);
            late_get_settings().set_delay_us = 0;
            state.n_left = -1;

            res.outputs.push_back({ s.n_tokens, i == 1, {}, count_ahead() - n_ahead, late_context(dev.get())->n_synchronize - n_synchronize });
            if (status == GGML_STATUS_ABORTED) {
                res.n_aborted++;
                if (rng() % 3 == 0) {
                    synchronize();
                }
            } else {
                GGML_ASSERT(status == GGML_STATUS_SUCCESS);
                ggml_backend_t backend_out = ggml_backend_sched_get_tensor_backend(sched.get(), out);
                // not read before the end
                std::vector<float> & data_out = res.outputs.back().data;
                data_out.resize(ggml_nelements(out));
                ggml_backend_tensor_get_async(backend_out, out, data_out.data(), 0, ggml_nbytes(out));
                if (backend_out == cpu.get()) {
                    ggml_backend_synchronize(backend_out);
                }
            }
            if (rp.wait) {
                ggml_backend_sched_synchronize(sched.get());
            }
        }
    }
    synchronize();
    late_get_settings().on_set_tensor = nullptr;
    late_get_settings().on_compute    = nullptr;

    res.n_ahead = count_ahead();
    return res;
}

struct totals {
    size_t n_runs    = 0;
    size_t n_ahead   = 0;
    size_t n_outputs = 0;
    size_t n_aborted = 0;
    size_t n_none    = 0; // runs without a weight that was sent ahead
    size_t n_again   = 0; // graphs that were computed twice
    size_t n_gave_up = 0;
    int    n_failed  = 0;
    double grown     = 0; // the compute buffers of the runs where the weights have to share the allowed memory
    double allowed   = 0;
};

// each run has to give the same bits as the reference: nothing is sent ahead, and each graph is finished before the next one
static void test(const char * name, const toy_model & model, const std::vector<step> & steps, int64_t n_max, std::vector<run_params> runs, bool less_memory, totals & sum) {
    run_params rp_ref;
    rp_ref.wait = true;
    const run_result ref = run(model, steps, n_max, rp_ref);
    GGML_ASSERT(ref.n_ahead == 0 && ref.n_aborted == 0 && !ref.gave_up);

    if (less_memory) {
        // the last run once more with no more memory than without sending ahead
        runs.push_back(runs.back());
        runs.back().max_compute_size = ref.compute_size;
    }

    size_t last_size = 0;
    for (const run_params & rp : runs) {
        const run_result res = run(model, steps, n_max, rp);

        const double more = (double) res.compute_size - (double) ref.compute_size;
        const double most = rp.ahead_mib*1048576.0;
        // experts that two layers use keep their memory from the first layer to the last
        const bool can_check = !rp.parallel && !model.shared && !res.gave_up && res.n_ahead > 0;
        if (can_check && most < model.all_host) {
            sum.grown   += more;
            sum.allowed += most;
        }
        // tensors of different sizes can leave a gap between them
        const bool too_large = can_check && more > most + model.max_stack + 0.1*ref.compute_size;
        const bool gave_up   = rp.max_compute_size != SIZE_MAX && last_size > ref.compute_size;
        last_size = res.compute_size;
        if (res.max_ahead > most || res.n_busy > 0) {
            printf("%s, %d MiB: %.2f MiB sent ahead at a time, %zu backends busy after a synchronize\n", name, rp.ahead_mib, res.max_ahead/1048576.0, res.n_busy);
            sum.n_failed++;
        }
        if (too_large || res.gave_up != gave_up || (res.n_ahead > 0 && (gave_up || !model.locked || rp.parallel))) {
            printf("%s, %d MiB: the compute buffer has %.2f MiB instead of %.2f, gave up %d instead of %d, %zu weights sent ahead\n", name, rp.ahead_mib,
                    res.compute_size/1048576.0, ref.compute_size/1048576.0, res.gave_up, gave_up, res.n_ahead);
            sum.n_failed++;
        }

        size_t n_bad   = 0;
        size_t n_late  = 0;
        size_t n_other = 0; // the second computation of a graph sent another number of weights
        size_t n_small = 0; // a small batch sent experts
        GGML_ASSERT(res.outputs.size() == ref.outputs.size());
        for (size_t j = 0; j < ref.outputs.size(); j++) {
            const output & a = ref.outputs[j];
            const output & b = res.outputs[j];
            if (!b.data.empty()) {
                sum.n_outputs++;
                n_bad += memcmp(b.data.data(), a.data.data(), a.data.size()*sizeof(float)) != 0;
                // a copy at the start of the split waits twice
                n_late  += b.n_synchronize + 2*b.n_ahead > a.n_synchronize && !rp.parallel;
                n_small += b.n_tokens < 64 && b.n_ahead > model.n_dense;
                if (b.again) {
                    sum.n_again++;
                    n_other += !res.outputs[j - 1].data.empty() && b.n_ahead != res.outputs[j - 1].n_ahead;
                }
            }
        }
        if (res.n_realloc != ref.n_realloc) {
            printf("%s, %d MiB: %zu graphs needed another allocation instead of %zu\n", name, rp.ahead_mib, res.n_realloc, ref.n_realloc);
            sum.n_failed++;
        }
        if (n_bad > 0 || n_late > 0 || n_other > 0 || n_small > 0) {
            printf("%s (%zu layers, %zu weights of %.2f MiB in host memory), %d MiB: %zu of %zu outputs differ, "
                    "%zu graphs waited for the device, %zu sent other weights the second time, %zu small batches sent experts\n",
                    name, model.layers.size(), model.n_host, model.all_host/1048576.0, rp.ahead_mib, n_bad, ref.outputs.size(), n_late, n_other, n_small);
            sum.n_failed++;
        }
        sum.n_runs++;
        sum.n_ahead   += res.n_ahead;
        sum.n_aborted += res.n_aborted;
        sum.n_none    += res.n_ahead == 0;
        sum.n_gave_up += res.gave_up;
    }
}

int main(int argc, char ** argv) {
    const int      n_models = argc > 1 ? atoi(argv[1]) : 12;
    const unsigned seed0    = argc > 2 ? atoi(argv[2]) : 1;

    totals sum;
    for (int i = 0; i < n_models; i++) {
        std::mt19937 rng(seed0 + i);
        late_get_settings().seed        = seed0 + i;
        late_get_settings().async_input = rng() % 2;

        const toy_model model(rng);
        const int mib_stack = (int) (model.max_stack >> 20) + 1;
        const int mib_all   = (int) (model.all_host  >> 20) + 1;

        // the largest batch has tensors as large as the weights, so that they use the same memory one after the other
        const int64_t n_max   = 600;
        const int64_t sizes[] = { 1, 31, 32, 63, 64, 200, n_max };
        const auto new_step = [&](int64_t n_tokens, bool again, int abort_at) {
            step s = { n_tokens, std::vector<float>(toy_model::n_embd*n_tokens), again, abort_at };
            std::normal_distribution<float> dist(0.0f, 1.0f);
            for (float & x : s.inp) {
                x = dist(rng);
            }
            return s;
        };

        // batches of all sizes, some graphs are stopped somewhere
        const int n_nodes = 16*(int) model.layers.size(); // of the CPU, about
        std::vector<step> steps;
        for (int j = 6 + rng() % 6; j > 0; j--) {
            const int64_t n_tokens = sizes[rng() % 7];
            const bool    again    = rng() % 4 == 0;
            steps.push_back(new_step(n_tokens, again, rng() % 6 == 0 ? rng() % n_nodes : -1));
        }
        std::vector<run_params> runs;
        for (int mib : { 1, mib_stack, 2*mib_stack, (mib_stack + mib_all)/2 + 1, mib_all }) {
            runs.emplace_back();
            runs.back().ahead_mib    = mib;
            runs.back().max_delay_us = rng() % 2 ? 300 : 30;
            runs.back().seed         = rng();
        }
        runs.insert(runs.begin(), runs.back());
        runs.front().parallel = true;
        test(("model " + std::to_string(i)).c_str(), model, steps, n_max, runs, true, sum);

        // stop a graph at one place after the other while slow weights are on their way, and compute one to its end behind it
        // the experts of a small batch are not sent ahead, so they are copied while those weights still arrive
        if (model.locked) {
            steps.clear();
            for (int at = 0; at < n_nodes; at += 6) {
                steps.push_back(new_step(n_max, false, at));
                steps.push_back(new_step(rng() % 4 ? 32 : n_max, false, -1));
            }
            runs.clear();
            for (int mib : { 1, mib_stack }) {
                runs.emplace_back();
                runs.back().ahead_mib     = mib;
                runs.back().max_delay_us  = 30;
                runs.back().stop_delay_us = 2000;
                runs.back().seed          = rng();
            }
            test(("model " + std::to_string(i) + ", stopped graphs").c_str(), model, steps, n_max, runs, false, sum);
        }
    }

    printf("%d models, %zu runs, %zu outputs compared, %zu weights sent ahead, %zu graphs computed again, %zu aborted, "
            "%zu runs without a weight sent ahead, %zu without enough memory, %.2f of the allowed memory used\n",
            n_models, sum.n_runs, sum.n_outputs, sum.n_ahead, sum.n_again, sum.n_aborted, sum.n_none, sum.n_gave_up, sum.grown/sum.allowed);
    if (sum.grown > sum.allowed) {
        printf("the weights use more memory than allowed\n");
        sum.n_failed++;
    }
    if (sum.n_ahead == 0 || sum.n_again == 0 || sum.n_aborted == 0 || sum.n_none == sum.n_gave_up || sum.n_gave_up == 0) {
        printf("nothing was tested: FAIL\n");
        return 1;
    }
    printf("%d runs failed: %s\n", sum.n_failed, sum.n_failed ? "FAIL" : "OK");
    return sum.n_failed ? 1 : 0;
}
