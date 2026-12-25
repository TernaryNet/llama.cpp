#pragma once

// a device for tests that works like a GPU: each backend is a queue, the calls return at once and a thread does the work later
// its memory is ordinary memory that is not reported as host memory, and the CPU backend computes the operations
//
// the threads have no other order than the one that the callers ask for with events and ggml_backend_synchronize
// so a missing wait gives wrong results sooner or later, and the thread sanitizer reports it even if the results are right:
// the queues hand over the work without locks, because a lock would give the threads an order that a GPU does not have

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include "../ggml/src/ggml-backend-impl.h"
#include "../ggml/src/ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <thread>
#include <unordered_map>
#include <vector>

struct late_settings {
    int      max_delay_us      = 100;  // every second job starts up to this much later, as set when it is queued
    int      set_delay_us      = 0;    // and the ones that set a tensor in any case this much later
    int      n_threads         = 1;    // of the CPU backend that computes
    int      offload_min_batch = 32;   // as GGML_OP_OFFLOAD_MIN_BATCH
    bool     async_input       = true; // caps.fast_async_host_input
    size_t   memory            = (size_t) 64 << 30; // as the device reports it
    size_t   max_buffer_size   = SIZE_MAX;          // there is no memory for a larger buffer
    unsigned seed              = 1;

    // called when a job is queued
    std::function<void(ggml_backend_t backend, const ggml_tensor * tensor)> on_set_tensor;
    std::function<void(ggml_backend_t backend, const ggml_cgraph * graph)>  on_compute;
};

static late_settings & late_get_settings() {
    static late_settings settings;
    return settings;
}

static void late_pause(int & n) {
    if (++n < 100) {
        std::this_thread::yield();
    } else {
        std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
}

// the caller appends jobs, one thread runs them in order
struct late_queue {
    struct job {
        std::function<void()> run;
        int                   delay_us     = 0;
        int                   max_delay_us = 0;
        std::atomic<job *>    next{nullptr};
    };

    std::vector<std::unique_ptr<job>> jobs;     // kept until the queue is empty, the last one until the next job
    job *               last      = nullptr;    // used by the caller only
    size_t              n_issued  = 0;          // used by the caller only
    std::atomic<size_t> n_done{0};
    std::atomic<bool>   stop{false};
    std::thread         thread;

    explicit late_queue(unsigned seed) {
        jobs.push_back(std::make_unique<job>());
        last   = jobs.back().get();
        thread = std::thread([this, seed, cur = last]() mutable {
            std::mt19937 rng(seed);
            for (size_t i = 1;; i++) {
                job * next = nullptr;
                for (int n = 0; (next = cur->next.load(std::memory_order_acquire)) == nullptr; late_pause(n)) {
                    if (stop.load(std::memory_order_acquire)) {
                        return;
                    }
                }
                cur = next;
                const int delay_us = cur->delay_us + (cur->max_delay_us > 0 && rng() % 2 ? rng() % cur->max_delay_us : 0);
                if (delay_us > 0) {
                    std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
                }
                cur->run();
                n_done.store(i, std::memory_order_release);
            }
        });
    }

    ~late_queue() {
        synchronize();
        stop.store(true, std::memory_order_release);
        thread.join();
    }

    void push(std::function<void()> && run, int delay_us = 0) {
        jobs.push_back(std::make_unique<job>());
        job * j = jobs.back().get();
        j->run          = std::move(run);
        j->delay_us     = delay_us;
        j->max_delay_us = late_get_settings().max_delay_us;
        last->next.store(j, std::memory_order_release);
        last = j;
        n_issued++;
    }

    // gives the threads no order
    bool is_idle() const {
        return n_done.load(std::memory_order_relaxed) == n_issued;
    }

    void synchronize() {
        for (int n = 0; n_done.load(std::memory_order_acquire) < n_issued; late_pause(n)) {
        }
        if (jobs.size() > 1) {
            jobs.erase(jobs.begin(), jobs.end() - 1);
        }
    }
};

// as in CUDA: a wait is for the last record at the time of the call, later records do not change it
struct late_event {
    size_t              n_recorded = 0; // used by the caller only
    std::atomic<size_t> n_reached{0};

    void reach(size_t n) {
        size_t cur = n_reached.load(std::memory_order_relaxed);
        while (cur < n && !n_reached.compare_exchange_weak(cur, n, std::memory_order_release, std::memory_order_relaxed)) {
        }
    }

    void wait(size_t n) const {
        for (int i = 0; n_reached.load(std::memory_order_acquire) < n; late_pause(i)) {
        }
    }
};

// the tensors of a graph can be gone or changed when the graph is computed, so it is copied at the time of the call
struct late_graph {
    ggml_context_ptr ctx;
    ggml_cgraph *    graph;
    std::unordered_map<const ggml_tensor *, ggml_tensor *> copies;

    explicit late_graph(const ggml_cgraph * src) {
        size_t n_tensors = 0;
        for (int i = 0; i < src->n_nodes; i++) {
            n_tensors += 2*(GGML_MAX_SRC + 1);
        }
        ggml_init_params params = {
            /*.mem_size   =*/ n_tensors*ggml_tensor_overhead() + ggml_graph_overhead_custom(std::max(src->n_nodes, 1), false),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx.reset(ggml_init(params));
        graph = ggml_new_graph_custom(ctx.get(), std::max(src->n_nodes, 1), false);
        for (int i = 0; i < src->n_nodes; i++) {
            ggml_tensor * node = copy(src->nodes[i]);
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                node->src[j] = src->nodes[i]->src[j] ? copy(src->nodes[i]->src[j]) : nullptr;
            }
            graph->nodes[graph->n_nodes++] = node;
        }
    }

    ggml_tensor * copy(const ggml_tensor * t) {
        const auto it = copies.find(t);
        if (it != copies.end()) {
            return it->second;
        }
        ggml_tensor * res = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, 1);
        *res = *t;
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            res->src[j] = nullptr;
        }
        copies[t] = res;
        if (t->view_src) {
            res->view_src = copy(t->view_src);
        }
        return res;
    }
};

struct late_backend_context {
    ggml_backend_ptr cpu;
    late_queue       queue; // ends before the backend that computes for it
    size_t           n_set_async   = 0;
    size_t           n_synchronize = 0;

    explicit late_backend_context(unsigned seed) : cpu(ggml_backend_cpu_init()), queue(seed) {
        ggml_backend_cpu_set_n_threads(cpu.get(), late_get_settings().n_threads);
    }
};

// the backends that exist, in the order of their creation
struct late_registry {
    std::vector<ggml_backend_t> backends;
    unsigned n_created = 0;
};

static late_registry & late_get_registry() {
    static late_registry registry;
    return registry;
}

static late_backend_context * late_context(ggml_backend_t backend) {
    return (late_backend_context *) backend->context;
}

// buffers

static void late_buffer_free(ggml_backend_buffer_t buffer) {
    ggml_aligned_free(buffer->context, buffer->size);
}

static void * late_buffer_get_base(ggml_backend_buffer_t buffer) {
    return buffer->context;
}

static void late_buffer_memset(ggml_backend_buffer_t, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    memset((char *) tensor->data + offset, value, size);
}

static void late_buffer_set(ggml_backend_buffer_t, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    memcpy((char *) tensor->data + offset, data, size);
}

static void late_buffer_get(ggml_backend_buffer_t, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    memcpy(data, (const char *) tensor->data + offset, size);
}

static void late_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    memset(buffer->context, value, buffer->size);
}

static ggml_backend_buffer_t late_buft_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    void * data = size <= late_get_settings().max_buffer_size ? ggml_aligned_malloc(size) : nullptr;
    if (data == nullptr) {
        return nullptr;
    }
    ggml_backend_buffer_i iface = {};
    iface.free_buffer   = late_buffer_free;
    iface.get_base      = late_buffer_get_base;
    iface.memset_tensor = late_buffer_memset;
    iface.set_tensor    = late_buffer_set;
    iface.get_tensor    = late_buffer_get;
    iface.clear         = late_buffer_clear;
    return ggml_backend_buffer_init(buft, iface, data, size);
}

static ggml_backend_buffer_t late_host_buft_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    void * data = ggml_aligned_malloc(size);
    if (data == nullptr) {
        return nullptr;
    }
    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(data, size);
    buffer->buft              = buft;
    buffer->iface.free_buffer = late_buffer_free;
    return buffer;
}

static size_t late_buft_get_alignment(ggml_backend_buffer_type_t) {
    return ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type());
}

static ggml_backend_dev_t late_device();

static ggml_backend_buffer_type_t late_buffer_type() {
    static ggml_backend_buffer_type buft = {
        /* .iface = */ {
            /* .get_name         = */ [](ggml_backend_buffer_type_t) { return "LATE"; },
            /* .alloc_buffer     = */ late_buft_alloc,
            /* .alloc_buffer_n   = */ nullptr,
            /* .get_alignment    = */ late_buft_get_alignment,
            /* .get_max_size     = */ nullptr,
            /* .get_alloc_size   = */ nullptr,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host          = */ nullptr,
        },
        /* .device  = */ late_device(),
        /* .context = */ nullptr,
    };
    return &buft;
}

static ggml_backend_buffer_type_t late_host_buffer_type() {
    static ggml_backend_buffer_type buft = {
        /* .iface = */ {
            /* .get_name         = */ [](ggml_backend_buffer_type_t) { return "LATE_Host"; },
            /* .alloc_buffer     = */ late_host_buft_alloc,
            /* .alloc_buffer_n   = */ nullptr,
            /* .get_alignment    = */ late_buft_get_alignment,
            /* .get_max_size     = */ nullptr,
            /* .get_alloc_size   = */ nullptr,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host          = */ [](ggml_backend_buffer_type_t) { return true; },
        },
        /* .device  = */ late_device(),
        /* .context = */ nullptr,
    };
    return &buft;
}

// backends

static void late_backend_free(ggml_backend_t backend) {
    auto & backends = late_get_registry().backends;
    backends.erase(std::find(backends.begin(), backends.end(), backend));
    delete late_context(backend);
    delete backend;
}

static void late_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    char * dst = (char *) tensor->data + offset;
    late_context(backend)->queue.push([dst, data, size]() { memcpy(dst, data, size); }, late_get_settings().set_delay_us);
    late_context(backend)->n_set_async++;
    if (late_get_settings().on_set_tensor) {
        late_get_settings().on_set_tensor(backend, tensor);
    }
}

static void late_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    const char * src = (const char *) tensor->data + offset;
    late_context(backend)->queue.push([src, data, size]() { memcpy(data, src, size); });
}

static void late_synchronize(ggml_backend_t backend) {
    late_context(backend)->queue.synchronize();
    late_context(backend)->n_synchronize++;
}

static ggml_status late_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    auto graph = std::make_shared<late_graph>(cgraph);
    ggml_backend_t cpu = late_context(backend)->cpu.get();
    late_context(backend)->queue.push([graph, cpu]() {
        GGML_ASSERT(ggml_backend_graph_compute(cpu, graph->graph) == GGML_STATUS_SUCCESS);
    });
    if (late_get_settings().on_compute) {
        late_get_settings().on_compute(backend, cgraph);
    }
    return GGML_STATUS_SUCCESS;
}

static void late_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    late_event * ev = (late_event *) event->context;
    const size_t n  = ++ev->n_recorded;
    late_context(backend)->queue.push([ev, n]() { ev->reach(n); });
}

static void late_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    late_event * ev = (late_event *) event->context;
    const size_t n  = ev->n_recorded;
    late_context(backend)->queue.push([ev, n]() { ev->wait(n); });
}

static ggml_backend_t late_device_init_backend(ggml_backend_dev_t dev, const char *) {
    static ggml_guid guid = { 0x6c, 0x61, 0x74, 0x65, 0x2d, 0x64, 0x65, 0x76, 0x69, 0x63, 0x65, 0x2d, 0x30, 0x30, 0x30, 0x31 };

    late_registry & registry = late_get_registry();

    ggml_backend_i iface = {};
    iface.get_name         = [](ggml_backend_t) { return "LATE0"; };
    iface.free             = late_backend_free;
    iface.set_tensor_async = late_set_tensor_async;
    iface.get_tensor_async = late_get_tensor_async;
    iface.synchronize      = late_synchronize;
    iface.graph_compute    = late_graph_compute;
    iface.event_record     = late_event_record;
    iface.event_wait       = late_event_wait;

    ggml_backend_t backend = new ggml_backend {
        /* .guid    = */ &guid,
        /* .iface   = */ iface,
        /* .device  = */ dev,
        /* .context = */ new late_backend_context(late_get_settings().seed + 1000*registry.n_created++),
    };
    registry.backends.push_back(backend);
    return backend;
}

// device

static void late_device_get_memory(ggml_backend_dev_t, size_t * free, size_t * total) {
    *free  = late_get_settings().memory;
    *total = late_get_settings().memory;
}

static void late_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    props->name        = dev->iface.get_name(dev);
    props->description = dev->iface.get_description(dev);
    props->type        = GGML_BACKEND_DEVICE_TYPE_GPU;
    props->device_id   = nullptr;
    late_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ true,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ true,
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ late_get_settings().async_input,
    };
}

static bool late_device_supports_op(ggml_backend_dev_t, const ggml_tensor * op) {
    return ggml_backend_dev_supports_op(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), op);
}

static bool late_device_offload_op(ggml_backend_dev_t, const ggml_tensor * op) {
    const int64_t n_min = late_get_settings().offload_min_batch;
    switch (op->op) {
        case GGML_OP_GET_ROWS:   return false;
        case GGML_OP_MUL_MAT:    return op->ne[1] >= n_min;
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:       return op->ne[2] >= n_min;
        default:                 return ggml_nrows(op) >= n_min;
    }
}

static ggml_backend_reg_t late_reg() {
    static ggml_backend_reg reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ {
            /* .get_name         = */ [](ggml_backend_reg_t) { return "LATE"; },
            /* .get_device_count = */ [](ggml_backend_reg_t) { return (size_t) 1; },
            /* .get_device       = */ [](ggml_backend_reg_t, size_t) { return late_device(); },
            /* .get_proc_address = */ nullptr,
        },
        /* .context     = */ nullptr,
    };
    return &reg;
}

static ggml_backend_dev_t late_device() {
    static ggml_backend_device dev = {
        /* .iface = */ {
            /* .get_name             = */ [](ggml_backend_dev_t) { return "LATE0"; },
            /* .get_description      = */ [](ggml_backend_dev_t) { return "a device that does everything later"; },
            /* .get_memory           = */ late_device_get_memory,
            /* .get_type             = */ [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; },
            /* .get_props            = */ late_device_get_props,
            /* .init_backend         = */ late_device_init_backend,
            /* .get_buffer_type      = */ [](ggml_backend_dev_t) { return late_buffer_type(); },
            /* .get_host_buffer_type = */ [](ggml_backend_dev_t) { return late_host_buffer_type(); },
            /* .buffer_from_host_ptr = */ nullptr,
            /* .supports_op          = */ late_device_supports_op,
            /* .supports_buft        = */ [](ggml_backend_dev_t, ggml_backend_buffer_type_t buft) { return buft == late_buffer_type(); },
            /* .offload_op           = */ late_device_offload_op,
            /* .event_new            = */ [](ggml_backend_dev_t d) { return new ggml_backend_event { d, new late_event }; },
            /* .event_free           = */ [](ggml_backend_dev_t, ggml_backend_event_t event) { delete (late_event *) event->context; delete event; },
            /* .event_synchronize    = */ [](ggml_backend_dev_t, ggml_backend_event_t event) {
                const late_event * ev = (const late_event *) event->context;
                ev->wait(ev->n_recorded);
            },
        },
        /* .reg     = */ late_reg(),
        /* .context = */ nullptr,
    };
    return &dev;
}
