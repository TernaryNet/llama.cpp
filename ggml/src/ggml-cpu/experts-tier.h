#pragma once

// An experiment, not a feature: packed experts of a model file that is larger than the RAM, computed on the processor.
// With GGML_EXPERTS_TIER_MIB=N the packed expert tensors are not loaded. When a product needs an expert that is not there, it
// is read from the model file around the system's file cache (O_DIRECT, F_NOCACHE on macOS; several reads at a time), packed, and kept in N MiB of
// large memory pages; the experts that were not used for the longest time give their room away. The experts that are there are
// computed while threads of their own read the missing ones. Linux and macOS. Included by repack-fork.cpp.
//
// Switches, for comparisons with one build:
//   GGML_EXPERTS_TIER_ORDER=1   one order of last use for the experts of all tensors, which share blocks of memory (default)
//                          =0   a fixed share of the memory for each size of expert, with an order of its own
//   GGML_EXPERTS_TIER_EARLY=1   the choices for all products of a layer are computed before the first of them, so that all
//                               parts of a missing expert are asked for at once: in src/llama-graph.cpp (default)
//                          =0   each product's choice just before the product
//   GGML_EXPERTS_TIER_PROMPT=1  a long prompt computes with what is there while the rest is read and packed (default)
//                           =0  it waits for the reads of a product, then for the packing, and computes then
//   GGML_EXPERTS_TIER_OVERLAP=0 answers wait for their reads as well
//   GGML_EXPERTS_TIER_AHEAD=0   no requests for later products
//   GGML_EXPERTS_TIER_SHARE=1   the threads take the work of a product piece by piece as it comes, and a thread that has packed a
//                               piece of an expert computes it at once, while it is in its cache (default)
//                          =0   every thread has the same rows of every expert to compute
//   GGML_EXPERTS_TIER_QUESTION=N  the experts of the last N tokens of a question or a prompt count as used, since the answer begins
//                               with them. Not for parts of 2^k tokens, 128 or more: a longer prompt goes on after them. It made
//                               answers slower, by 2 % (T-DeepSeek with 32 and with 64 GB)
//                          =0   the order of last use knows answers only (default)
//   GGML_EXPERTS_TIER_PACK=1    rows are packed four at a time with vectors (default)
//                         =0    one after the other
//   GGML_EXPERTS_TIER_IO=N, _CHUNK_KIB=N   threads that read, and the bytes of one read

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-cpu-impl.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <libproc.h>
#endif
#if defined(__x86_64__)
#include <immintrin.h>
#endif

extern "C" const struct ggml_cgraph * ggml_threadpool_graph(const struct ggml_threadpool * tp);

namespace ggml::cpu::experts_tier {

using pack_fn = std::function<void(const uint8_t * src, uint8_t * dst, int64_t nrows)>;

static constexpr int     WAVE        = 32;   // experts that are read and packed in one go where a product waits for its reads
static constexpr int     STAGES      = 48;   // experts that are read or packed at the same time otherwise
#if defined(__APPLE__)
static constexpr size_t  BLOCK       = 16384; // reads around the file cache start and end at multiples of this, a page
#else
static constexpr size_t  BLOCK       = 4096; // direct reads start and end at multiples of this
#endif
static constexpr int64_t GROUP_ROWS  = 16;   // rows that are packed together
static constexpr int64_t PACK_GROUPS = 8;    // groups that one thread packs at a time, at most
static constexpr int     MAX_PIECES  = 64;   // of one expert: a bit for each

// groups of an expert that one thread packs, in one block of memory
struct piece { int64_t g0, g1; };

// the experts of one tensor
struct tensor_info {
    int                  fd        = -1;
    uint64_t             offs      = 0; // of the tensor's data in the model file
    size_t               size      = 0; // one expert
    size_t               group     = 0; // GROUP_ROWS rows, packed or not
    int64_t              groups    = 0; // of one expert
    int64_t              n_expert  = 0;
    pack_fn              pack;
    pack_fn              unpack;        // packed rows as they are in the file
    int32_t              first     = 0; // its first expert in tier::entries
    int                  istore    = 0;
    int64_t              per_block = 0; // groups in one block of memory
    int64_t              n_blocks  = 0; // blocks of one expert
    std::vector<int32_t> blocks;        // [n_expert][n_blocks]
    std::vector<piece>   pieces;        // of every expert
};

// one expert of one tensor
struct entry {
    int32_t  tensor = -1;
    int32_t  prev   = -1;    // in the order of last use, if it is not away
    int32_t  next   = -1;
    uint64_t round  = 0;     // the last round of requests whose product needs it
    uint64_t later  = 0;     // the last round that knew a later product which needs it
    bool     fresh  = false; // read ahead of its product, which has not asked yet
};

enum : int8_t { AWAY, COMING, THERE };

// memory in blocks of one size, and the experts that are in it in the order of their last use
struct store {
    size_t               block = 0;
    int64_t              n     = 0;
    uint64_t             total = 0; // bytes of all experts that are kept here
    uint8_t *            base  = nullptr;
    std::vector<int32_t> free;
    int32_t              head  = -1; // used last
    int32_t              tail  = -1;
    int32_t              scan  = -1; // where the search for room goes on in this round
    uint64_t             scan_round = 0;
    bool                 scan_later = false; // the experts of later products have to give their room away, too
};

// memory for one expert as it is in the file, between its reads and its packing
struct stage {
    uint8_t *        mem = nullptr;
    int32_t          id  = -1;      // in tier::entries
    const uint8_t *  src = nullptr; // where in mem it begins
    std::atomic<int> reads_left { 0 };
    std::atomic<int> packs_left { 0 };
};

struct read_job { int fd; uint64_t offs; size_t size; uint8_t * dst; stage * st; };
struct pack_job {
    const tensor_info * t   = nullptr;
    const uint8_t *     src = nullptr;
    uint8_t *           dst = nullptr;
    int64_t             e   = 0;
    int                 i   = 0; // tensor_info::pieces[i]
    stage *             st  = nullptr;
};

// groups of an expert that are there when a product begins
struct span {
    int64_t e, g0, g1;
    int64_t cost; // of one group
    int64_t from; // the cost of all spans before this one
};

// the experts on their way: threads that only read bring them into stages, the computing threads pack them from there
struct arrivals {
    std::mutex               read_m;
    std::condition_variable  read_cv;
    std::deque<int32_t>      wanted;   // in tier::entries, in the order of the requests
    std::vector<read_job>    reads;    // the pieces of the one that is read now
    size_t                   next = 0;
    std::vector<stage *>     empty;
    std::vector<std::thread> threads;

    std::mutex               pack_m;
    std::deque<pack_job>     packs;
    std::atomic<int>         n_packs { 0 };
    std::atomic<int>         n_coming { 0 }; // experts that were asked for and are not there yet

    stage                    stages[STAGES];
};

struct tier {
    std::unordered_map<const void *, int32_t> index; // by the tensor's (never touched) place in its buffer
    std::vector<std::unique_ptr<tensor_info>> tensors;
    std::unordered_map<std::string, int>      files;
    std::vector<entry>                        entries;
    std::unique_ptr<std::atomic<int8_t>[]>    state;  // of each entry
    std::unique_ptr<std::atomic<uint64_t>[]>  packed; // the pieces of each entry that have been packed since it was asked for
    std::vector<store>                        stores;
    bool                                      ready = false;

    // one round of requests, prepared by the first thread
    std::vector<int32_t>  todo; // the missing ones, in tier::entries
    size_t                pos   = 0;
    size_t                n_own = 0; // the first ones are for the product that starts now
    // where a product waits for its reads
    std::vector<read_job> reads;
    std::vector<pack_job> packs;
    std::atomic<int>      next_read { 0 };
    std::atomic<int>      next_pack { 0 };
    uint8_t *             staging      = nullptr;
    size_t                staging_size = 0;
    uint64_t              round        = 0;

    // the work of the running product: what was there when it began, and the pieces that are packed since then
    std::vector<span>     spans;
    int64_t               cost = 0; // of all spans
    std::atomic<int64_t>  cost_next { 0 };
    std::atomic<int>      own_left { 0 };

    int64_t mib        = 0;
    int     io_threads = 8;
    size_t  chunk      = 256*1024;
    bool    one_order  = true;
    bool    ahead      = true;
    bool    overlap    = true;
    bool    prompt     = true;
    bool    share      = true;
    bool    fast_pack  = true;
    int64_t question   = 0;

    arrivals arr;

    // others read the experts that are there, while no product changes which ones that are
    std::atomic<bool> changing { false };
    std::atomic<int>  n_copying { 0 };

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

inline void relax() {
#if defined(__x86_64__)
    _mm_pause();
#elif defined(__aarch64__)
    __asm__ volatile("yield");
#endif
}

inline int64_t env(const char * name, int64_t def) {
    const char * e = getenv(name);
    return e ? atoll(e) : def;
}

// where in which file is this mapped address?
inline bool file_of(const void * data, std::string & path, uint64_t & offs) {
#if defined(__APPLE__)
    struct proc_regionwithpathinfo info = {};
    if (proc_pidinfo(getpid(), PROC_PIDREGIONPATHINFO, (uintptr_t) data, &info, sizeof(info)) < (int) sizeof(info) || info.prp_vip.vip_path[0] == 0) {
        return false;
    }
    path = info.prp_vip.vip_path;
    offs = info.prp_prinfo.pri_offset + ((uintptr_t) data - info.prp_prinfo.pri_address);
    return true;
#else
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
#endif
}

// a file whose reads go around the file cache
inline int open_direct(const char * path) {
#if defined(__APPLE__)
    const int fd = open(path, O_RDONLY);
    if (fd >= 0 && fcntl(fd, F_NOCACHE, 1) != 0) {
        GGML_LOG_WARN("%s: reads from %s go through the file cache\n", __func__, path);
    }
    return fd;
#else
    const int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd >= 0) {
        return fd;
    }
    GGML_LOG_WARN("%s: no direct reads from %s\n", __func__, path);
    return open(path, O_RDONLY);
#endif
}

// the tensor is about to be packed from `data`: true if its experts are read later instead
inline bool add(const ggml_tensor * t, const void * data, pack_fn pack, pack_fn unpack) {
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
        const int fd = open_direct(path.c_str());
        if (fd < 0) {
            return false;
        }
        T.files[path] = fd;
    }
    GGML_ASSERT(!T.ready && t->ne[1] % GROUP_ROWS == 0);
    auto info = std::make_unique<tensor_info>();
    info->fd       = T.files[path];
    info->offs     = offs;
    info->size     = t->nb[2];
    info->group    = GROUP_ROWS*t->nb[1];
    info->groups   = t->ne[1]/GROUP_ROWS;
    info->n_expert = t->ne[2];
    info->pack     = std::move(pack);
    info->unpack   = std::move(unpack);
    info->first    = (int32_t) T.entries.size();
    entry x;
    x.tensor = (int32_t) T.tensors.size();
    T.entries.insert(T.entries.end(), t->ne[2], x);
    T.index[t->data] = x.tensor;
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

// group g of expert e, which is there
inline uint8_t * where(const tensor_info * t, int64_t e, int64_t g) {
    const store & s = get().stores[t->istore];
    return s.base + (size_t) t->blocks[e*t->n_blocks + g/t->per_block]*s.block + (size_t) (g % t->per_block)*t->group;
}

// Bytes offs .. offs + size - 1 of the experts of a tensor, as they are in the file: whole groups of rows. false: not all of these
// experts are there, or a product begins just now. dst == nullptr: only the question
inline bool copy_out(const tensor_info & t, size_t offs, size_t size, uint8_t * dst) {
    tier & T = get();
    GGML_ASSERT(offs % t.size % t.group == 0 && size > 0 && size % t.group == 0 && t.size % t.group == 0);
    T.n_copying.fetch_add(1);
    bool res = !T.changing.load() && T.ready;
    for (size_t e = offs/t.size; res && e <= (offs + size - 1)/t.size; e++) {
        res = T.state[t.first + e].load(std::memory_order_acquire) == THERE;
    }
    for (size_t done = 0; res && dst != nullptr && done < size;) {
        const int64_t e = (offs + done)/t.size;
        const int64_t g = (offs + done)%t.size/t.group;
        const int64_t n = std::min<int64_t>((size - done)/t.group, std::min(t.groups - g, t.per_block - g % t.per_block));
        t.unpack(where(&t, e, g), dst + done, n*GROUP_ROWS);
        done += n*t.group;
    }
    T.n_copying.fetch_sub(1);
    return res;
}

inline uint8_t * map_large(size_t size) {
    const size_t large = 2u << 20;
    uint8_t * m = (uint8_t *) mmap(nullptr, size + large, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    GGML_ASSERT(m != MAP_FAILED);
    m = (uint8_t *) GGML_PAD((uintptr_t) m, large);
#if defined(MADV_HUGEPAGE)
    madvise(m, size, MADV_HUGEPAGE);
#endif
    return m;
}

inline void read_one(const read_job & r) {
    size_t done = 0;
    while (done < r.size) {
        const ssize_t n = pread(r.fd, r.dst + done, r.size - done, r.offs + done);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            break; // the end of the file
        }
        // a direct read that gave less goes on at a multiple of BLOCK
        const size_t next = (done + n)/BLOCK*BLOCK;
        if (done + n >= r.size || next <= done) {
            done += n;
            break;
        }
        done = next;
    }
    GGML_ASSERT(done + BLOCK > r.size && "experts tier: read error");
}

// the reads of one expert, from the aligned block in front of it to the one behind it
inline uint64_t add_reads(std::vector<read_job> & jobs, const tensor_info & t, int64_t e, uint8_t * mem, stage * st, const uint8_t ** src) {
    const uint64_t beg  = t.offs + e*t.size;
    const uint64_t from = beg & ~(uint64_t) (BLOCK - 1);
    const uint64_t to   = GGML_PAD(beg + t.size, BLOCK);
    for (uint64_t o = from; o < to; o += get().chunk) {
        jobs.push_back({ t.fd, o, (size_t) std::min<uint64_t>(get().chunk, to - o), mem + (o - from), st });
    }
    *src = mem + (beg - from);
    return to - from;
}

// cuts the experts of a tensor into pieces of up to n groups
inline void cut(tensor_info & t, int64_t n) {
    t.pieces.clear();
    for (int64_t g = 0; g < t.groups;) {
        const int64_t to = std::min(std::min(g + n, t.groups), (g/t.per_block + 1)*t.per_block);
        t.pieces.push_back({ g, to });
        g = to;
    }
}

// the pieces of an expert that has been read
template <typename V>
int add_packs(V & packs, const tensor_info & t, int64_t e, const uint8_t * src, stage * st) {
    for (size_t i = 0; i < t.pieces.size(); i++) {
        pack_job k;
        k.t   = &t;
        k.src = src + t.pieces[i].g0*t.group;
        k.dst = where(&t, e, t.pieces[i].g0);
        k.e   = e;
        k.i   = (int) i;
        k.st  = st;
        packs.push_back(k);
    }
    return (int) t.pieces.size();
}

inline void pack(const pack_job & k) {
    const piece & p = k.t->pieces[k.i];
    k.t->pack(k.src, k.dst, (p.g1 - p.g0)*GROUP_ROWS);
}

// a thread that only reads: the pieces of the wanted experts one after the other, each expert into an empty stage
[[noreturn]] inline void reader_loop() {
    tier & T = get();
    arrivals & A = T.arr;
    for (;;) {
        read_job job;
        {
            std::unique_lock<std::mutex> lock(A.read_m);
            A.read_cv.wait(lock, [&] { return A.next < A.reads.size() || (!A.wanted.empty() && !A.empty.empty()); });
            if (A.next == A.reads.size()) {
                stage * st = A.empty.back();
                A.empty.pop_back();
                st->id = A.wanted.front();
                A.wanted.pop_front();
                const tensor_info & t = *T.tensors[T.entries[st->id].tensor];
                A.reads.clear();
                A.next = 0;
                add_reads(A.reads, t, st->id - t.first, st->mem, st, &st->src);
                st->reads_left.store((int) A.reads.size(), std::memory_order_relaxed);
                A.read_cv.notify_all();
            }
            job = A.reads[A.next++];
        }
        read_one(job);
        stage * st = job.st;
        if (st->reads_left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            const tensor_info & t = *T.tensors[T.entries[st->id].tensor];
            std::lock_guard<std::mutex> lock(A.pack_m);
            st->packs_left.store(add_packs(A.packs, t, st->id - t.first, st->src, st), std::memory_order_relaxed);
            A.n_packs.store((int) A.packs.size(), std::memory_order_relaxed);
        }
    }
}

// a computing thread packs a piece of an expert that has been read, if there is one. own: the running product needs it
inline bool help(pack_job & k, bool & own) {
    tier & T = get();
    arrivals & A = T.arr;
    if (A.n_packs.load(std::memory_order_relaxed) <= 0) {
        return false;
    }
    {
        std::unique_lock<std::mutex> lock(A.pack_m, std::defer_lock);
        if (!T.share) {
            lock.lock();
        } else if (!lock.try_lock()) {
            return false; // others take pieces just now: rather something else, or another try, than to sleep
        }
        if (A.packs.empty()) {
            return false;
        }
        k = A.packs.front();
        A.packs.pop_front();
        A.n_packs.store((int) A.packs.size(), std::memory_order_relaxed);
    }
    const int32_t id = k.t->first + (int32_t) k.e;
    own = T.entries[id].round == T.round;
    pack(k);
    if (T.share) {
        T.packed[id].fetch_or((uint64_t) 1 << k.i, std::memory_order_relaxed);
    }
    if (k.st->packs_left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        T.state[id].store(THERE, std::memory_order_release);
        A.n_coming.fetch_sub(1, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lock(A.read_m);
            A.empty.push_back(k.st);
        }
        A.read_cv.notify_one();
    }
    return true;
}

inline bool help() {
    pack_job k;
    bool     own;
    return help(k, own);
}

// Experts lie in whole blocks and groups of rows in one block. Of all sizes the one that needs the least memory for all experts
// of these tensors, and of several such sizes the largest.
inline size_t block_size(const std::vector<const tensor_info *> & tensors) {
    std::map<std::pair<size_t, int64_t>, int64_t> kinds; // bytes of a group, groups of an expert: how many experts
    size_t most = 0;
    for (const tensor_info * t : tensors) {
        kinds[{ t->group, t->groups }] += t->n_expert;
        most = std::max(most, t->size);
    }
    size_t   best  = 0;
    uint64_t least = 0;
    for (size_t b = GGML_PAD(most/16, 64); b <= GGML_PAD(most, 64); b += 64) {
        uint64_t need = 0;
        bool     fits = true;
        for (const auto & [kind, n] : kinds) {
            const int64_t per = b/kind.first;
            fits = fits && per > 0;
            need += per > 0 ? (uint64_t) n*((kind.second + per - 1)/per)*b : 0;
        }
        if (fits && (best == 0 || need <= least)) {
            best  = b;
            least = need;
        }
    }
    return best;
}

inline void start(int n_threads) {
    tier & T = get();
    T.one_order  = env("GGML_EXPERTS_TIER_ORDER", 1) != 0;
    T.io_threads = (int) env("GGML_EXPERTS_TIER_IO", 8);
    T.chunk      = GGML_PAD(env("GGML_EXPERTS_TIER_CHUNK_KIB", 256)*1024, BLOCK);
    T.ahead      = env("GGML_EXPERTS_TIER_AHEAD", 1) != 0;
    T.overlap    = env("GGML_EXPERTS_TIER_OVERLAP", 1) != 0;
    T.prompt     = env("GGML_EXPERTS_TIER_PROMPT", 1) != 0;
    T.share      = env("GGML_EXPERTS_TIER_SHARE", 1) != 0;
    T.question   = env("GGML_EXPERTS_TIER_QUESTION", 0);
    T.fast_pack  = env("GGML_EXPERTS_TIER_PACK", 1) != 0;

    // which experts share their memory
    std::map<size_t, std::vector<const tensor_info *>> shares;
    uint64_t total = 0;
    size_t   most  = 0;
    for (const auto & t : T.tensors) {
        shares[T.one_order ? 0 : t->size].push_back(t.get());
        total += t->n_expert*t->size;
        most   = std::max(most, t->size);
    }
    for (const auto & [size, tensors] : shares) {
        store s;
        s.block = block_size(tensors);
        uint64_t with_waste = 0;
        for (const tensor_info * info : tensors) {
            tensor_info & t = *T.tensors[T.entries[info->first].tensor];
            t.istore    = (int) T.stores.size();
            t.per_block = s.block/t.group;
            t.n_blocks  = (t.groups + t.per_block - 1)/t.per_block;
            t.blocks.assign(t.n_expert*t.n_blocks, -1);
            cut(t, PACK_GROUPS);
            if (T.share) {
                // some for every thread, so that none waits long for the last ones of the others
                const size_t most = std::min<size_t>(MAX_PIECES, std::max<size_t>(t.pieces.size(), 3*n_threads));
                int64_t n = 1;
                for (cut(t, n); t.pieces.size() > most; cut(t, n)) {
                    n++;
                }
            }
            s.total    += t.n_expert*t.size;
            with_waste += t.n_expert*t.n_blocks*s.block;
        }
        const uint64_t part = std::min<uint64_t>(with_waste, (uint64_t) ((double) T.mib*1024*1024*s.total/total));
        s.n    = part/s.block;
        s.base = map_large(s.n*s.block);
        for (int64_t i = s.n - 1; i >= 0; i--) {
            s.free.push_back((int32_t) i);
        }
        fprintf(stderr, "experts tier: %lld blocks of %.2f MiB for %.1f GiB of experts, %.1f %% of a full memory unused\n",
                (long long) s.n, s.block/1048576.0, s.total/1073741824.0, 100.0*(with_waste - s.total)/with_waste);
        T.stores.push_back(std::move(s));
    }
    // take the memory now, with several threads: later every first use of a block would wait for Linux
    {
        const double t0 = now();
        std::vector<std::thread> th;
        std::atomic<size_t> next { 0 };
        for (int i = 0; i < 8; i++) {
            th.emplace_back([&] {
                const size_t step = 256u << 20;
                for (;;) {
                    size_t at = next.fetch_add(1)*step;
                    size_t k  = 0;
                    for (; k < T.stores.size(); k++) {
                        const size_t size = T.stores[k].n*T.stores[k].block;
                        if (at < size) {
                            for (size_t o = at; o < std::min(size, at + step); o += 4096) {
                                T.stores[k].base[o] = 0;
                            }
                            break;
                        }
                        at -= GGML_PAD(size, step);
                    }
                    if (k == T.stores.size()) {
                        return;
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
    if (!T.overlap || !T.prompt) {
        T.staging = map_large(WAVE*T.staging_size);
    }
    if (T.overlap || T.prompt) {
        uint8_t * mem = map_large(STAGES*T.staging_size);
        for (int i = 0; i < STAGES; i++) {
            T.arr.stages[i].mem = mem + i*T.staging_size;
            T.arr.empty.push_back(&T.arr.stages[i]);
        }
        for (int i = 0; i < T.io_threads; i++) {
            T.arr.threads.emplace_back(reader_loop);
            T.arr.threads.back().detach();
        }
    }
    T.state.reset(new std::atomic<int8_t>[T.entries.size()]);
    T.packed.reset(new std::atomic<uint64_t>[T.entries.size()]);
    for (size_t i = 0; i < T.entries.size(); i++) {
        T.state[i].store(AWAY, std::memory_order_relaxed);
        T.packed[i].store(0, std::memory_order_relaxed);
    }
    T.last_s = now();
    T.ready = true;
}

// the order of last use

inline void unlink(store & s, int32_t id) {
    std::vector<entry> & E = get().entries;
    (E[id].prev >= 0 ? E[E[id].prev].next : s.head) = E[id].next;
    (E[id].next >= 0 ? E[E[id].next].prev : s.tail) = E[id].prev;
}

inline void to_front(store & s, int32_t id) {
    std::vector<entry> & E = get().entries;
    E[id].prev = -1;
    E[id].next = s.head;
    (s.head >= 0 ? E[s.head].prev : s.tail) = id;
    s.head = id;
}

inline void to_back(store & s, int32_t id) {
    std::vector<entry> & E = get().entries;
    E[id].next = -1;
    E[id].prev = s.tail;
    (s.tail >= 0 ? E[s.tail].next : s.head) = id;
    s.tail = id;
}

// all experts that `op` chooses: here or on their way, or to be read. own: for the product that starts now, else for a later one
inline void request(const ggml_tensor * op, bool batch, bool own) {
    tier & T = get();
    auto it = T.index.find(op->src[0]->data);
    if (it == T.index.end()) {
        return;
    }
    const tensor_info & t = *T.tensors[it->second];
    store & s = T.stores[t.istore];
    const ggml_tensor * ids = op->src[2];
    std::vector<bool> seen(t.n_expert);
    for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
        for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
            const int32_t e = *(const int32_t *) ((const char *) ids->data + i1*ids->nb[1] + i0*ids->nb[0]);
            if (e < 0 || seen[e]) {
                continue;
            }
            seen[e] = true;
            const int32_t id = t.first + e;
            entry & x = T.entries[id];
            (own ? x.round : x.later) = T.round;
            if (T.state[id].load(std::memory_order_acquire) == AWAY) {
                T.misses++;
                T.todo.push_back(id);
                continue;
            }
            if (own) {
                T.hits += !x.fresh;
                x.fresh = false;
            }
            if (!batch) {
                unlink(s, id);
                to_front(s, id);
            }
        }
    }
}

// Whether an answer may follow a batch of n tokens: a longer prompt comes in parts of 2^k tokens, and only its last part is another one
inline bool ends_prompt(int64_t n) {
    return n < 128 || (n & (n - 1)) != 0;
}

// The experts of a question's last tokens count as used, those of the very last token as used last: an answer begins with many of the
// same ones. By now all of them are there or on their way.
inline void touch_last(const tensor_info & t, const ggml_tensor * ids) {
    tier & T = get();
    store & s = T.stores[t.istore];
    for (int64_t i1 = std::max<int64_t>(0, ids->ne[1] - T.question); i1 < ids->ne[1]; i1++) {
        for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
            const int32_t e = *(const int32_t *) ((const char *) ids->data + i1*ids->nb[1] + i0*ids->nb[0]);
            if (e >= 0) {
                unlink(s, t.first + e);
                to_front(s, t.first + e);
            }
        }
    }
}

// Room for an expert that is away. What the product that starts now needs stays, and what is on its way; the experts of later
// products give their room away for this product only. false: no room for an expert of a later product
inline bool take(int32_t id, bool batch, bool own) {
    tier & T = get();
    entry & x = T.entries[id];
    tensor_info & t = *T.tensors[x.tensor];
    store & s = T.stores[t.istore];
    if (s.scan_round != T.round) {
        s.scan_round = T.round;
        s.scan_later = false;
        s.scan       = s.tail;
    }
    // a long prompt needs nearly all experts of every layer: what it reads goes first, the ones that answers use stay
    const bool back = batch && (int64_t) s.free.size() < t.n_blocks;
    while ((int64_t) s.free.size() < t.n_blocks) {
        const bool coming = T.arr.n_coming.load(std::memory_order_acquire) > 0;
        int32_t v = s.scan;
        while (v >= 0 && (T.entries[v].round == T.round || (T.entries[v].later == T.round && !s.scan_later) ||
                    T.state[v].load(std::memory_order_acquire) != THERE)) {
            v = T.entries[v].prev;
        }
        if (v < 0) {
            if (!own) {
                s.scan = -1;
                return false;
            }
            if (s.scan_later) {
                // the rest is on its way for products of a graph that was stopped: it can leave as soon as it is there
                GGML_ASSERT(coming && "experts tier: too small for one product");
                if (!help()) {
                    relax();
                }
            }
            s.scan_later = true;
            s.scan       = s.tail;
            continue;
        }
        s.scan = T.entries[v].prev;
        tensor_info & u = *T.tensors[T.entries[v].tensor];
        for (int64_t k = u.n_blocks - 1; k >= 0; k--) {
            int32_t & b = u.blocks[(v - u.first)*u.n_blocks + k];
            s.free.push_back(b);
            b = -1;
        }
        T.state[v].store(AWAY, std::memory_order_relaxed);
        unlink(s, v);
    }
    for (int64_t k = 0; k < t.n_blocks; k++) {
        t.blocks[(id - t.first)*t.n_blocks + k] = s.free.back();
        s.free.pop_back();
    }
    T.packed[id].store(0, std::memory_order_relaxed);
    T.state[id].store(COMING, std::memory_order_relaxed);
    x.fresh = !own;
    if (back) { to_back(s, id); } else { to_front(s, id); }
    T.bytes += t.size;
    return true;
}

// the products that come soon after `op` and whose experts are chosen by now
template <typename F>
void next_products(const ggml_cgraph * g, const ggml_tensor * op, F && f) {
    static int last = 0; // where the search for `op` begins: behind the product before it
    int i = last < g->n_nodes ? last : 0;
    for (int n = 0; g->nodes[i] != op; n++) {
        GGML_ASSERT(n < g->n_nodes);
        i = i + 1 < g->n_nodes ? i + 1 : 0;
    }
    last = i;
    const int end = std::min(g->n_nodes, i + 65);
    for (int j = i + 1; j < end; j++) {
        const ggml_tensor * n = g->nodes[j];
        if (n->op == GGML_OP_MUL_MAT_ID && std::find(g->nodes + i, g->nodes + j, n->src[2]) == g->nodes + j) {
            f(n); // nothing from `op` on computes the choice: it was computed before
        }
    }
}

// first thread: takes room for the missing experts and hands them to the threads that read
inline void send(bool batch) {
    tier & T = get();
    size_t n = 0;
    while (n < T.todo.size() && take(T.todo[n], batch, n < T.n_own)) {
        n++; // later products for which there is no room ask again
    }
    if (n > 0) {
        T.waves++;
        T.arr.n_coming.fetch_add((int) n, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lock(T.arr.read_m);
            T.arr.wanted.insert(T.arr.wanted.end(), T.todo.begin(), T.todo.begin() + n);
        }
        T.arr.read_cv.notify_all();
    }
}

inline bool is_there(const tensor_info * t, int64_t e) {
    return get().state[t->first + e].load(std::memory_order_acquire) == THERE;
}

// every thread: computes its part of the experts in `rest` as they arrive, and helps to pack
template <typename F>
void finish(const ggml_compute_params * params, const tensor_info * t, std::vector<int64_t> & rest, F && compute) {
    tier & T = get();
    double since = 0;
    for (;;) {
        bool moved = false;
        for (size_t i = 0; i < rest.size();) {
            if (is_there(t, rest[i])) {
                compute(rest[i]);
                rest[i] = rest.back();
                rest.pop_back();
                moved = true;
            } else {
                i++;
            }
        }
        if (rest.empty()) {
            break;
        }
        moved = help() || moved;
        if (params->ith == 0) {
            if (moved && since > 0) {
                T.idle_s += now() - since;
                since = 0;
            } else if (!moved && since == 0) {
                since = now();
            }
        }
        if (!moved) {
            relax();
        }
    }
    if (since > 0) {
        T.idle_s += now() - since;
    }
}

// First thread, before the others begin to compute: the work of the product. columns: of each expert. What is not packed yet is computed
// by the threads that pack it.
inline void share_out(const tensor_info & t, const int64_t * columns) {
    tier & T = get();
    int left = 0;
    T.spans.clear();
    for (int64_t e = 0; e < t.n_expert; e++) {
        if (columns[e] == 0) {
            continue;
        }
        const int64_t cost  = columns[e] + 8; // to decode a group takes about as long as 8 columns of it
        const int8_t  state = T.state[t.first + e].load(std::memory_order_acquire);
        GGML_ASSERT(state != AWAY);
        if (state == THERE) {
            T.spans.push_back({ e, 0, t.groups, cost, 0 });
            continue;
        }
        const uint64_t packed = T.packed[t.first + e].load(std::memory_order_relaxed);
        for (size_t i = 0; i < t.pieces.size(); i++) {
            if (packed >> i & 1) {
                T.spans.push_back({ e, t.pieces[i].g0, t.pieces[i].g1, cost, 0 });
            } else {
                left++;
            }
        }
    }
    // the cheap groups last, when the threads take small parts
    std::stable_sort(T.spans.begin(), T.spans.end(), [](const span & a, const span & b) { return a.cost > b.cost; });
    T.cost = 0;
    for (span & s : T.spans) {
        s.from  = T.cost;
        T.cost += s.cost*(s.g1 - s.g0);
    }
    T.cost_next.store(0, std::memory_order_relaxed);
    T.own_left.store(left, std::memory_order_relaxed);
}

// A part of what was there when the product began: half of an even share of what is left. Not more than an eighth of a thread's share of
// all, so that it looks for arrivals now and then, and at least one group.
template <typename F>
bool next_part(int nth, F && compute) {
    tier & T = get();
    int64_t a = T.cost_next.load(std::memory_order_relaxed);
    int64_t n;
    do {
        if (a >= T.cost) {
            return false;
        }
        n = std::max(T.spans[0].cost, std::max(T.cost/(32*nth), std::min(T.cost/(8*nth), (T.cost - a)/(2*nth))));
    } while (!T.cost_next.compare_exchange_weak(a, a + n, std::memory_order_relaxed));
    const int64_t b = a + n;
    auto s = std::upper_bound(T.spans.begin(), T.spans.end(), a, [](int64_t x, const span & y) { return x < y.from; }) - 1;
    for (; s != T.spans.end() && s->from < b; ++s) {
        // the groups whose cost begins in a .. b - 1
        const int64_t i0 = a <= s->from ? 0 : (a - s->from + s->cost - 1)/s->cost;
        const int64_t i1 = std::min(s->g1 - s->g0, (b - s->from + s->cost - 1)/s->cost);
        if (i0 < i1) {
            compute(s->e, s->g0 + i0, s->g0 + i1);
        }
    }
    return true;
}

// every thread: packs what has been read and computes it at once, if it is for this product, or computes a part of what was there
template <typename F>
void work(const ggml_compute_params * params, F && compute) {
    tier & T = get();
    bool   parts = true;
    double since = 0; // when the first thread began to wait
    auto waited = [&] {
        if (since > 0) {
            T.idle_s += now() - since;
            since = 0;
        }
    };
    while (parts || T.own_left.load(std::memory_order_relaxed) > 0) {
        pack_job k;
        bool     own;
        if (help(k, own)) {
            waited();
            if (own) {
                T.own_left.fetch_sub(1, std::memory_order_relaxed);
                const piece & p = k.t->pieces[k.i];
                compute(k.e, p.g0, p.g1);
            }
            continue;
        }
        if (parts) {
            parts = next_part(params->nth, compute);
            continue;
        }
        if (params->ith == 0 && since == 0) {
            since = now();
        }
        relax();
    }
    waited();
}

// called by all threads before the product `op`: afterwards its experts are there, or on their way
inline void prepare(const ggml_compute_params * params, const ggml_tensor * op, const tensor_info * t_op, const int64_t * columns) {
    tier & T = get();
    const bool first = params->ith == 0;
    const bool batch = op->src[2]->ne[1] > 16;
    double t0 = 0;
    if (first) {
        if (!T.ready) {
            start(params->nth);
        }
        t0 = now();
        T.changing.store(true);
        while (T.n_copying.load() > 0) {
            relax();
        }
        T.round++;
        T.todo.clear();
        T.pos = 0;
        request(op, batch, true);
        T.n_own = T.todo.size();
        if (T.ahead) {
            next_products(ggml_threadpool_graph(params->threadpool), op, [&](const ggml_tensor * n) { request(n, batch, false); });
        }
    }
    if (first && (batch ? T.prompt : T.overlap)) {
        send(batch);
        T.todo.clear();
    }
    for (;;) {
        // where a product waits for its reads: in waves of so many experts
        if (first) {
            T.reads.clear();
            T.packs.clear();
            for (int w = 0; w < WAVE && T.pos < T.todo.size(); w++, T.pos++) {
                const int32_t id = T.todo[T.pos];
                const tensor_info & t = *T.tensors[T.entries[id].tensor];
                if (!take(id, batch, T.pos < T.n_own)) {
                    T.pos = T.todo.size();
                    break;
                }
                const uint8_t * src;
                add_reads(T.reads, t, id - t.first, T.staging + w*T.staging_size, nullptr, &src);
                add_packs(T.packs, t, id - t.first, src, nullptr);
                T.state[id].store(THERE, std::memory_order_relaxed); // nobody looks before the reads and the packing are done
            }
            T.waves += !T.reads.empty();
            T.next_read = 0;
            T.next_pack = 0;
            if (T.reads.empty()) {
                if (batch && T.question > 0 && ends_prompt(op->src[2]->ne[1])) {
                    touch_last(*t_op, op->src[2]);
                }
                if (T.share) {
                    share_out(*t_op, columns);
                }
                T.changing.store(false);
            }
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
            pack(T.packs[j]);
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
