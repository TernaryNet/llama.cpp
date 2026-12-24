// fork: the CPU backend keeps the plan of a graph that is computed again (ggml_cgraph::uid). Each graph here is computed by one
// backend after others and with other settings, and by a new backend with the same settings: the same bytes in the memory of its
// nodes, and the same number of threads.
//   - with another number of threads each time (the work memory and the threads are the plan's)
//   - with another graph in between, whose nodes need more work memory
//   - two graphs without a uid (0), the second one with more work memory: 0 does not mean the same graph
//   - with another thread pool, after the first one was freed
//   - with an abort callback that was not there when the plan was made, and without it again
//   - with the reference kernels, which fuse no nodes, and without them again
//   - through the scheduler, which gives the uids: a graph with other inputs, then another graph

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "../ggml/src/ggml-impl.h"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

// a node that copies its source and tells the number of threads
static std::atomic<int> n_threads_seen;

static void copy_and_tell(ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void * /*userdata*/) {
    if (ith == 0) {
        memcpy(dst->data, a->data, ggml_nbytes(a));
        n_threads_seen = nth;
    }
}

struct context_deleter { void operator()(ggml_context * ctx) { ggml_free(ctx); } };
struct buffer_deleter  { void operator()(ggml_backend_buffer_t buf) { ggml_backend_buffer_free(buf); } };

struct graph {
    std::unique_ptr<ggml_context, context_deleter>         ctx;
    std::unique_ptr<ggml_backend_buffer, buffer_deleter> buf;
    ggml_tensor * x;
    ggml_tensor * norm;
    ggml_tensor * out;
    ggml_cgraph * gf;

    // a norm and a product that are fused, which leaves the norm's own memory as it was, and a soft max, which takes a row of work
    // memory a thread
    graph(int64_t n, uint64_t uid, bool alloc = true) {
        ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ctx.reset(ggml_init(ip));
        x    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, 9);
        norm = ggml_rms_norm(ctx.get(), x, 1e-5f);
        out  = ggml_mul(ctx.get(), norm, x);
        out  = ggml_soft_max(ctx.get(), out);
        out  = ggml_map_custom1(ctx.get(), out, copy_and_tell, GGML_N_TASKS_MAX, nullptr);
        gf   = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, out);
        gf->uid = uid;
        if (alloc) {
            buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
            fill(1);
        }
    }

    void fill(int seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int64_t i = 0; i < ggml_nelements(x); i++) {
            ((float *) x->data)[i] = nd(rng);
        }
    }
};

struct settings {
    int                 n_threads = 4;
    ggml_threadpool_t   pool      = nullptr;
    ggml_abort_callback abort     = nullptr;
    void *              data      = nullptr;
    bool                use_ref   = false;
};

struct result {
    ggml_status          status;
    int                  n_threads;
    std::vector<uint8_t> out;  // of the last node, then of the norm
};

static result compute(ggml_backend_t backend, graph & g, const settings & s) {
    ggml_backend_cpu_set_n_threads(backend, s.n_threads);
    ggml_backend_cpu_set_threadpool(backend, s.pool);
    ggml_backend_cpu_set_abort_callback(backend, s.abort, s.data);
    ggml_backend_cpu_set_use_ref(backend, s.use_ref);
    n_threads_seen = 0;
    for (auto * t : { g.norm, g.out }) {
        memset(t->data, 0xFF, ggml_nbytes(t));
    }
    result r;
    r.status    = ggml_backend_graph_compute(backend, g.gf);
    r.n_threads = n_threads_seen;
    for (const auto * t : { g.out, g.norm }) {
        r.out.insert(r.out.end(), (const uint8_t *) t->data, (const uint8_t *) t->data + ggml_nbytes(t));
    }
    return r;
}

static int n_cases = 0, n_fails = 0;

static void record(const std::string & what, bool ok) {
    n_cases++;
    if (!ok) {
        n_fails++;
        printf("  %s: FAIL\n", what.c_str());
    }
}

// computes g with the backend that has seen others, and with a new one
static void check(ggml_backend_t backend, graph & g, const settings & s, const std::string & what) {
    const result r = compute(backend, g, s);
    ggml_backend_t fresh = ggml_backend_cpu_init();
    const result f = compute(fresh, g, s);
    // the pool is the caller's
    ggml_backend_cpu_set_threadpool(fresh, nullptr);
    ggml_backend_free(fresh);
    record(what, r.status == f.status && r.n_threads == f.n_threads && r.out == f.out &&
                 (s.abort != nullptr || (r.status == GGML_STATUS_SUCCESS && r.n_threads == s.n_threads)));
}

static bool abort_now(void * data) {
    ++*(int *) data;
    return true;
}

int main() {
    ggml_backend_t backend = ggml_backend_cpu_init();

    const int64_t small = 32, large = 200000;
    {
        graph g(3000, 11);
        for (int n_threads : { 1, 4, 4, 2, 8, 1, 3 }) {
            settings s;
            s.n_threads = n_threads;
            check(backend, g, s, "the same graph, " + std::to_string(n_threads) + " threads");
        }
    }
    {
        graph a(small, 21), b(large, 22);
        for (int i = 0; i < 6; i++) {
            check(backend, i % 2 ? b : a, {}, "two graphs in turn, " + std::to_string(i));
        }
    }
    {
        graph a(small, 0), b(2*large, 0);
        for (int i = 0; i < 4; i++) {
            check(backend, i % 2 ? b : a, {}, "two graphs without a uid, " + std::to_string(i));
        }
    }
    {
        graph g(3000, 41);
        settings s;
        for (int i = 0; i < 4; i++) {
            ggml_threadpool_params tpp = ggml_threadpool_params_default(s.n_threads);
            ggml_threadpool_t pool = ggml_threadpool_new(&tpp);
            ggml_threadpool_t last = s.pool;
            s.pool = pool;
            check(backend, g, s, "another thread pool, " + std::to_string(i));
            if (last) {
                ggml_threadpool_free(last);
            }
            check(backend, g, s, "the same thread pool, " + std::to_string(i));
        }
        settings none;
        check(backend, g, none, "no thread pool");
        ggml_threadpool_free(s.pool);
        check(backend, g, none, "no thread pool again");
    }
    {
        graph g(3000, 51);
        int calls = 0;
        settings with;
        with.abort = abort_now;
        with.data  = &calls;
        check(backend, g, {}, "before the abort callback");
        const result r = compute(backend, g, with);
        record("the abort callback is called and stops the graph", calls > 0 && r.status == GGML_STATUS_ABORTED);
        calls = 0;
        check(backend, g, {}, "after the abort callback");
        record("the abort callback is not called any more", calls == 0);
    }
    {
        graph g(3000, 61);
        settings ref;
        ref.use_ref = true;
        for (int i = 0; i < 4; i++) {
            check(backend, g, i % 2 ? ref : settings(), "reference kernels " + std::string(i % 2 ? "on" : "off"));
        }
    }
    {
        ggml_backend_cpu_set_n_threads(backend, 4);
        ggml_backend_cpu_set_use_ref(backend, false);
        ggml_backend_sched_t sched = ggml_backend_sched_new(&backend, nullptr, 1, 64, false, true);
        for (int64_t n : { small, large, small }) {
            graph g(n, 0, false), copy(n, 0);
            ggml_backend_sched_reset(sched);
            bool ok = ggml_backend_sched_alloc_graph(sched, g.gf);
            for (int seed = 1; seed < 4; seed++) {
                g.fill(seed);
                copy.fill(seed);
                ok = ok && ggml_backend_sched_graph_compute(sched, g.gf) == GGML_STATUS_SUCCESS && n_threads_seen == 4;
                ggml_backend_t fresh = ggml_backend_cpu_init();
                const result f = compute(fresh, copy, {});
                ggml_backend_free(fresh);
                record("the scheduler's graph of " + std::to_string(n) + ", inputs " + std::to_string(seed),
                       ok && memcmp(f.out.data(), g.out->data, ggml_nbytes(g.out)) == 0);
            }
        }
        ggml_backend_sched_free(sched);
    }

    ggml_backend_free(backend);
    printf("%s: %d / %d cases pass\n", n_fails ? "FAIL" : "OK", n_cases - n_fails, n_cases);
    return n_fails ? 1 : 0;
}
