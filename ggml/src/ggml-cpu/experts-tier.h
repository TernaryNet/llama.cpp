#pragma once

// An experiment, not a feature: packed experts of a model file that is larger than the RAM, computed on the processor.
// With GGML_EXPERTS_TIER_MIB=N the packed expert tensors are not loaded. When a product needs an expert that is not there, it
// is read from the model file around Linux's file cache (O_DIRECT, several reads at a time), packed, and kept in one of the
// slots of N MiB of large memory pages; the expert that was not used for the longest time gives its slot away. In answers the
// experts that are there are computed while threads of their own read the missing ones; a long prompt waits for its reads.
// Linux only. Included by repack-fork.cpp.

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-cpu-impl.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <fcntl.h>
#include <immintrin.h>
#include <sys/mman.h>
#include <unistd.h>

extern "C" const struct ggml_cgraph * ggml_threadpool_graph(const struct ggml_threadpool * tp);

namespace ggml::cpu::experts_tier {

using pack_fn = std::function<void(const uint8_t * src, uint8_t * dst, int64_t nrows)>;

struct slot_info {
    int32_t  tensor = -1;
    int32_t  expert = -1;
    int32_t  prev   = -1;
    int32_t  next   = -1;
    uint64_t round  = 0; // the last round of requests that needs it
    bool     fresh  = false; // read ahead of its product, which has not asked yet
    int32_t  coming = -1;    // the entry of T.coming while it is read and packed
};

// the slots for experts of one size, in order of their last use
struct pool {
    size_t                 size  = 0; // one expert
    uint64_t               total = 0; // all experts of this size
    uint8_t *              base  = nullptr;
    std::vector<slot_info> slots;
    int32_t                head  = -1; // used last
    int32_t                tail  = -1;
    int32_t                n     = 0;  // slots in use
    int32_t                scan  = -1; // where the search for a slot goes on in this round
    uint64_t               scan_round = 0;

    void unlink(int32_t s) {
        slot_info & i = slots[s];
        (i.prev >= 0 ? slots[i.prev].next : head) = i.next;
        (i.next >= 0 ? slots[i.next].prev : tail) = i.prev;
    }
    void to_front(int32_t s) {
        slots[s].prev = -1;
        slots[s].next = head;
        (head >= 0 ? slots[head].prev : tail) = s;
        head = s;
    }
    void to_back(int32_t s) {
        slots[s].next = -1;
        slots[s].prev = tail;
        (tail >= 0 ? slots[tail].next : head) = s;
        tail = s;
    }
};

struct tensor_info {
    int                  fd   = -1;
    uint64_t             offs = 0; // of the tensor's data in the model file
    size_t               size = 0; // one expert
    size_t               row  = 0;
    int64_t              rows = 0;
    pack_fn              pack;
    int                  ipool = -1;
    std::vector<int32_t> slot;
};

struct read_job { int fd; uint64_t offs; size_t size; uint8_t * dst; std::atomic<int> * left; };
struct pack_job { const tensor_info * t; const uint8_t * src; uint8_t * dst; int64_t rows; };

// an expert on its way into its slot
struct arrival {
    bool              busy = false;
    int32_t           ipool = -1;
    int32_t           slot  = -1;
    uint8_t *         stage = nullptr;
    pack_job          pack {};
    int               n_pack = 0;
    std::atomic<int>  reads_left { 0 };
    std::atomic<int>  next_pack { 0 };
    std::atomic<int>  packs_left { 0 };
};

// threads that only read
struct reader {
    std::mutex              m;
    std::condition_variable cv;
    std::vector<read_job>   jobs;
    size_t                  next = 0;
    std::vector<std::thread> threads;
};

static constexpr int    WAVE   = 32;   // experts read and packed in one go for a long prompt
static constexpr int    COMING = 48;   // experts on their way at the same time in answers
static constexpr size_t BLOCK  = 4096; // direct reads start and end at multiples of this
static constexpr int64_t PACK_ROWS = 128;

struct tier {
    std::unordered_map<const void *, int32_t> index; // by the tensor's (never touched) place in its buffer
    std::vector<std::unique_ptr<tensor_info>> tensors;
    std::unordered_map<std::string, int>      files;
    std::vector<pool>                         pools;
    bool                                      ready = false;

    // one round of requests, prepared by the first thread
    std::vector<std::pair<int32_t, int32_t>> todo; // tensor, expert
    size_t                                   pos   = 0;
    size_t                                   n_own = 0; // the first ones are for the product that starts now
    std::vector<read_job>                    reads;
    std::vector<pack_job>                    packs;
    std::atomic<int>                         next_read { 0 };
    std::atomic<int>                         next_pack { 0 };
    uint8_t *                                staging      = nullptr;
    size_t                                   staging_size = 0;
    uint64_t                                 round        = 0;

    int64_t mib        = 0;
    int     io_threads = 8;
    size_t  chunk      = 256*1024;
    bool    ahead      = true;
    bool    overlap    = true;

    arrival coming[COMING];
    reader  io;

    // statistics
    uint64_t hits = 0, misses = 0, bytes = 0, waves = 0;
    double   wait_s = 0, read_s = 0, pack_s = 0, idle_s = 0, last_s = 0;
};

inline tier & get() {
    static tier & t = *new tier; // never destroyed: the reading threads wait on it until the program ends
    return t;
}

inline double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline int64_t env(const char * name, int64_t def) {
    const char * e = getenv(name);
    return e ? atoll(e) : def;
}

// where in which file is this mapped address?
inline bool file_of(const void * data, std::string & path, uint64_t & offs) {
    FILE * f = fopen("/proc/self/maps", "r");
    if (!f) {
        return false;
    }
    char line[4600];
    bool found = false;
    while (!found && fgets(line, sizeof(line), f)) {
        unsigned long long beg, end, off, inode;
        int at = 0;
        if (sscanf(line, "%llx-%llx %*s %llx %*s %llu %n", &beg, &end, &off, &inode, &at) == 4 && inode != 0 &&
                (uintptr_t) data >= beg && (uintptr_t) data < end) {
            path = line + at;
            path.erase(path.find_last_not_of("\n") + 1);
            offs  = off + ((uintptr_t) data - beg);
            found = true;
        }
    }
    fclose(f);
    return found;
}

// the tensor is about to be packed from `data`: true if its experts are read later instead
inline bool add(const ggml_tensor * t, const void * data, pack_fn pack) {
    tier & T = get();
    T.mib = env("GGML_EXPERTS_TIER_MIB", 0);
    if (T.mib <= 0 || t->ne[2] <= 1 || t->ne[3] != 1) {
        return false;
    }
    std::string path;
    uint64_t    offs = 0;
    if (!file_of(data, path, offs)) {
        return false;
    }
    if (!T.files.count(path)) {
        int fd = open(path.c_str(), O_RDONLY | O_DIRECT);
        if (fd < 0) {
            GGML_LOG_WARN("%s: no direct reads from %s\n", __func__, path.c_str());
            fd = open(path.c_str(), O_RDONLY);
        }
        if (fd < 0) {
            return false;
        }
        T.files[path] = fd;
    }
    auto info = std::make_unique<tensor_info>();
    info->fd   = T.files[path];
    info->offs = offs;
    info->size = t->nb[2];
    info->row  = t->nb[1];
    info->rows = t->ne[1];
    info->pack = std::move(pack);
    info->slot.assign(t->ne[2], -1);
    for (size_t i = 0; i < T.pools.size(); i++) {
        if (T.pools[i].size == info->size) {
            info->ipool = (int) i;
        }
    }
    if (info->ipool < 0) {
        info->ipool = (int) T.pools.size();
        T.pools.emplace_back();
        T.pools.back().size = info->size;
    }
    T.pools[info->ipool].total += t->ne[2]*info->size;
    T.index[t->data] = (int32_t) T.tensors.size();
    T.tensors.push_back(std::move(info));
    return true;
}

inline const tensor_info * find(const ggml_tensor * t) {
    tier & T = get();
    if (T.index.empty()) {
        return nullptr;
    }
    auto it = T.index.find(t->data);
    return it == T.index.end() ? nullptr : T.tensors[it->second].get();
}

inline const uint8_t * where(const tensor_info * t, int64_t e) {
    const pool & p = get().pools[t->ipool];
    return p.base + t->slot[e]*p.size;
}

inline uint8_t * map_large(size_t size) {
    const size_t large = 2u << 20;
    uint8_t * m = (uint8_t *) mmap(nullptr, size + large, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    GGML_ASSERT(m != MAP_FAILED);
    m = (uint8_t *) GGML_PAD((uintptr_t) m, large);
    madvise(m, size, MADV_HUGEPAGE);
    return m;
}

inline void read_one(const read_job & r) {
    size_t done = 0;
    while (done < r.size) {
        const ssize_t n = pread(r.fd, r.dst + done, r.size - done, r.offs + done);
        if (n <= 0) {
            break; // the end of the file
        }
        done += n;
    }
    GGML_ASSERT(done + BLOCK > r.size && "experts tier: read error");
    if (r.left) {
        r.left->fetch_sub(1, std::memory_order_release);
    }
}

inline void reader_loop() {
    reader & io = get().io;
    for (;;) {
        read_job job;
        {
            std::unique_lock<std::mutex> lock(io.m);
            io.cv.wait(lock, [&] { return io.next < io.jobs.size(); });
            job = io.jobs[io.next++];
            if (io.next == io.jobs.size()) {
                io.jobs.clear();
                io.next = 0;
            }
        }
        read_one(job);
    }
}

inline void start() {
    tier & T = get();
    uint64_t total = 0;
    size_t   most  = 0;
    for (const pool & p : T.pools) {
        total += p.total;
        most = std::max(most, p.size);
    }
    for (pool & p : T.pools) {
        const uint64_t part = std::min<uint64_t>(p.total, (uint64_t) ((double) T.mib*1024*1024*p.total/total));
        p.slots.resize(part/p.size);
        p.base = map_large(p.slots.size()*p.size);
        fprintf(stderr, "experts tier: %zu slots of %.2f MiB for %.1f GiB of experts\n", p.slots.size(), p.size/1048576.0, p.total/1073741824.0);
    }
    // take the memory now, with several threads: later every first use of a slot would wait for Linux
    {
        const double t0 = now();
        std::vector<std::thread> th;
        std::atomic<size_t> next { 0 };
        for (int i = 0; i < 8; i++) {
            th.emplace_back([&] {
                const size_t step = 256u << 20;
                for (size_t j; (j = next.fetch_add(1)) < 1u << 20;) {
                    size_t at = j*step;
                    for (pool & p : T.pools) {
                        const size_t size = p.slots.size()*p.size;
                        if (at < size) {
                            for (size_t o = at; o < std::min(size, at + step); o += 4096) {
                                p.base[o] = 0;
                            }
                            at = 0;
                            break;
                        }
                        at -= GGML_PAD(size, step);
                        if (&p == &T.pools.back()) {
                            return;
                        }
                    }
                }
            });
        }
        for (auto & t : th) {
            t.join();
        }
        fprintf(stderr, "experts tier: memory taken in %.1f s\n", now() - t0);
    }
    T.staging_size = GGML_PAD(most, BLOCK) + 2*BLOCK;
    T.staging      = map_large((WAVE + COMING)*T.staging_size); // of its own for each way: they can meet in one product
    for (int i = 0; i < COMING; i++) {
        T.coming[i].stage = T.staging + (WAVE + i)*T.staging_size;
    }
    T.io_threads   = (int) env("GGML_EXPERTS_TIER_IO", 8);
    T.chunk        = GGML_PAD(env("GGML_EXPERTS_TIER_CHUNK_KIB", 256)*1024, BLOCK);
    T.ahead        = env("GGML_EXPERTS_TIER_AHEAD", 1) != 0;
    T.overlap      = env("GGML_EXPERTS_TIER_OVERLAP", 1) != 0;
    if (T.overlap) {
        for (int i = 0; i < T.io_threads; i++) {
            T.io.threads.emplace_back(reader_loop);
            T.io.threads.back().detach();
        }
    }
    T.last_s = now();
    T.ready = true;
}

// all experts that `op` chooses: there, or to be read. own: for the product that starts now, else for a later one
inline void request(const ggml_tensor * op, bool batch, bool own) {
    tier & T = get();
    auto it = T.index.find(op->src[0]->data);
    if (it == T.index.end()) {
        return;
    }
    tensor_info & t = *T.tensors[it->second];
    pool & p = T.pools[t.ipool];
    const ggml_tensor * ids = op->src[2];
    std::vector<bool> seen(t.slot.size());
    for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
        for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
            const int32_t e = *(const int32_t *) ((const char *) ids->data + i1*ids->nb[1] + i0*ids->nb[0]);
            if (e < 0 || seen[e]) {
                continue;
            }
            seen[e] = true;
            const int32_t s = t.slot[e];
            if (s < 0) {
                T.misses++;
                T.todo.emplace_back(it->second, e);
                continue;
            }
            if (own) {
                T.hits += !p.slots[s].fresh;
                p.slots[s].fresh = false;
            }
            p.slots[s].round = T.round;
            if (!batch) {
                p.unlink(s);
                p.to_front(s);
            }
        }
    }
}

// a slot for an expert; those of this round stay
inline int32_t take(int32_t it, int32_t e, bool batch) {
    tier & T = get();
    tensor_info & t = *T.tensors[it];
    pool & p = T.pools[t.ipool];
    int32_t s;
    bool back = batch;
    if (p.n < (int32_t) p.slots.size()) {
        s = p.n++;
        back = false;
    } else {
        s = p.scan_round == T.round ? p.scan : p.tail;
        while (s >= 0 && (p.slots[s].round == T.round || p.slots[s].coming >= 0)) {
            s = p.slots[s].prev;
        }
        GGML_ASSERT(s >= 0 && "experts tier: too small for one product");
        p.scan       = p.slots[s].prev;
        p.scan_round = T.round;
        T.tensors[p.slots[s].tensor]->slot[p.slots[s].expert] = -1;
        p.unlink(s);
    }
    p.slots[s].tensor = it;
    p.slots[s].expert = e;
    p.slots[s].round  = T.round;
    p.slots[s].fresh  = T.pos >= T.n_own;
    // a long prompt needs nearly all experts of every layer: what it reads goes first, the ones that answers use stay
    if (back) { p.to_back(s); } else { p.to_front(s); }
    t.slot[e] = s;
    return s;
}

inline int node_index(const ggml_cgraph * g, const ggml_tensor * t) {
    for (int i = 0; i < g->n_nodes; i++) {
        if (g->nodes[i] == t) {
            return i;
        }
    }
    return -1; // computed before this graph
}

// the reads of one expert, from the aligned block in front of it to the one behind it
inline uint64_t add_reads(std::vector<read_job> & jobs, const tensor_info & t, int32_t e, uint8_t * stage, std::atomic<int> * left, const uint8_t ** src) {
    const uint64_t beg  = t.offs + e*t.size;
    const uint64_t from = beg & ~(uint64_t) (BLOCK - 1);
    const uint64_t to   = GGML_PAD(beg + t.size, BLOCK);
    for (uint64_t o = from; o < to; o += get().chunk) {
        jobs.push_back({ t.fd, o, (size_t) std::min<uint64_t>(get().chunk, to - o), stage + (o - from), left });
    }
    *src = stage + (beg - from);
    return to - from;
}

// first thread: sends the reads for as many missing experts as there is room for; the rest stays in T.todo
inline void send() {
    tier & T = get();
    std::vector<read_job> jobs;
    int c = 0;
    for (; T.pos < T.todo.size(); T.pos++) {
        while (c < COMING && T.coming[c].busy) {
            c++;
        }
        if (c == COMING) {
            if (T.pos >= T.n_own) {
                T.pos = T.todo.size(); // only the next products need them: they ask again
            }
            break;
        }
        const auto [it, e] = T.todo[T.pos];
        const tensor_info & t = *T.tensors[it];
        arrival & a = T.coming[c];
        a.busy  = true;
        a.ipool = t.ipool;
        a.slot  = take(it, e, false);
        T.pools[t.ipool].slots[a.slot].coming = c;
        const size_t before = jobs.size();
        const uint8_t * src;
        T.bytes += add_reads(jobs, t, e, a.stage, &a.reads_left, &src);
        a.pack   = { &t, src, T.pools[t.ipool].base + a.slot*t.size, t.rows };
        a.n_pack = (int) ((t.rows + PACK_ROWS - 1)/PACK_ROWS);
        a.next_pack  = 0;
        a.packs_left = a.n_pack;
        a.reads_left = (int) (jobs.size() - before);
    }
    if (!jobs.empty()) {
        T.waves++;
        {
            std::lock_guard<std::mutex> lock(T.io.m);
            T.io.jobs.insert(T.io.jobs.end(), jobs.begin(), jobs.end());
        }
        T.io.cv.notify_all();
    }
}

inline bool is_coming(const tensor_info * t, int64_t e) {
    return get().pools[t->ipool].slots[t->slot[e]].coming >= 0;
}

// every thread: computes its part of the experts in `rest` as they arrive, and helps to pack them
template <typename F>
void finish(const ggml_compute_params * params, const tensor_info * t, std::vector<int64_t> & rest, F && compute) {
    tier & T = get();
    pool & p = T.pools[t->ipool];
    double since = 0;
    while (!rest.empty()) {
        bool moved = false;
        for (size_t i = 0; i < rest.size();) {
            arrival & a = T.coming[p.slots[t->slot[rest[i]]].coming];
            if (a.reads_left.load(std::memory_order_acquire) == 0) {
                while (a.next_pack.load(std::memory_order_relaxed) < a.n_pack) {
                    const int j = a.next_pack.fetch_add(1);
                    if (j < a.n_pack) {
                        const int64_t r = j*PACK_ROWS;
                        t->pack(a.pack.src + r*t->row, a.pack.dst + r*t->row, std::min(PACK_ROWS, a.pack.rows - r));
                        a.packs_left.fetch_sub(1, std::memory_order_acq_rel);
                        moved = true;
                    }
                }
                if (a.packs_left.load(std::memory_order_acquire) == 0) {
                    compute(rest[i]);
                    rest[i] = rest.back();
                    rest.pop_back();
                    moved = true;
                    continue;
                }
            }
            i++;
        }
        if (params->ith == 0) {
            if (moved && since > 0) {
                T.idle_s += now() - since;
                since = 0;
            } else if (!moved && since == 0) {
                since = now();
            }
        }
        if (!moved) {
            _mm_pause();
        }
    }
    if (params->ith == 0 && since > 0) {
        T.idle_s += now() - since;
    }
}

// called by all threads before the product `op`: afterwards its experts are in their slots, or on their way (is_coming)
inline void prepare(const ggml_compute_params * params, const ggml_tensor * op) {
    tier & T = get();
    const bool first = params->ith == 0;
    const bool batch = op->src[2]->ne[1] > 16;
    double t0 = 0;
    if (first) {
        if (!T.ready) {
            start();
        }
        t0 = now();
        T.round++;
        // what was on its way for the last products has been used by all threads
        for (arrival & a : T.coming) {
            if (a.busy && a.packs_left.load() == 0) {
                T.pools[a.ipool].slots[a.slot].coming = -1;
                a.busy = false;
            }
        }
        T.todo.clear();
        T.pos = 0;
        request(op, batch, true);
        T.n_own = T.todo.size();
        if (T.ahead) {
            // also the experts of the next products whose choice is known by now
            const ggml_cgraph * g = ggml_threadpool_graph(params->threadpool);
            const int i = node_index(g, op);
            for (int j = i + 1; j < g->n_nodes && j <= i + 64; j++) {
                const ggml_tensor * n = g->nodes[j];
                if (n->op == GGML_OP_MUL_MAT_ID && node_index(g, n->src[2]) < i) {
                    request(n, batch, false);
                }
            }
        }
    }
    if (first && !batch && T.overlap) {
        send();
    }
    for (;;) {
        if (first) {
            T.reads.clear();
            T.packs.clear();
            for (int w = 0; w < WAVE && T.pos < T.todo.size(); w++, T.pos++) {
                const auto [it, e] = T.todo[T.pos];
                const tensor_info & t = *T.tensors[it];
                uint8_t * dst = T.pools[t.ipool].base + take(it, e, batch)*t.size;
                const uint8_t * src;
                const uint64_t n = add_reads(T.reads, t, e, T.staging + w*T.staging_size, nullptr, &src);
                for (int64_t r = 0; r < t.rows; r += PACK_ROWS) {
                    T.packs.push_back({ &t, src + r*t.row, dst + r*t.row, std::min(PACK_ROWS, t.rows - r) });
                }
                T.bytes += n;
            }
            T.waves += !T.reads.empty();
            T.next_read = 0;
            T.next_pack = 0;
        }
        ggml_barrier(params->threadpool);
        if (T.reads.empty()) {
            break;
        }
        const double r0 = first ? now() : 0;
        if (params->ith < T.io_threads) {
            for (int j; (j = T.next_read.fetch_add(1)) < (int) T.reads.size();) {
                read_one(T.reads[j]);
            }
        }
        ggml_barrier(params->threadpool);
        const double r1 = first ? now() : 0;
        for (int j; (j = T.next_pack.fetch_add(1)) < (int) T.packs.size();) {
            const pack_job & k = T.packs[j];
            k.t->pack(k.src, k.dst, k.rows);
        }
        ggml_barrier(params->threadpool);
        if (first) {
            T.read_s += r1 - r0;
            T.pack_s += now() - r1;
        }
    }
    if (first) {
        const double t1 = now();
        T.wait_s += t1 - t0;
        if (t1 - T.last_s > 10) {
            const double all = t1 - T.last_s;
            fprintf(stderr, "experts tier: of %.1f s waiting for arrivals %.1f %%, in waves reading %.1f %% and packing %.1f %%, choosing and sending %.1f %%; "
                    "%.1f %% of the experts were there; %.1f GB in %llu rounds\n",
                    all, 100*T.idle_s/all, 100*T.read_s/all, 100*T.pack_s/all, 100*(T.wait_s - T.read_s - T.pack_s)/all,
                    100.0*T.hits/std::max<uint64_t>(1, T.hits + T.misses), T.bytes/1e9, (unsigned long long) T.waves);
            T.last_s = t1;
            T.wait_s = T.read_s = T.pack_s = T.idle_s = 0;
            T.hits = T.misses = T.bytes = T.waves = 0;
        }
    }
}

} // namespace ggml::cpu::experts_tier
