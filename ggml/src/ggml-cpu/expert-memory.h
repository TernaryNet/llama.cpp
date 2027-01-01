#pragma once

// GGML internal header

// fork: experts of a model that is larger than the RAM. A stack of experts in the buffer type CPU_EXPERTS has no memory of its own.
// When a product needs an expert that is not there, threads of this memory read it from the model file, the threads that compute
// pack it as CPU_REPACK would have, and it stays until others need its room: the one whose last use is longest ago goes first.
//
// An expert is read and packed in pieces of some groups of 16 rows. The threads compute with what is there, and with each piece
// that comes as soon as it has been read.

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace ggml::cpu::experts {

class memory;

// the experts of one weight
struct stack {
    std::string name;
    int64_t     n_expert   = 0;
    int64_t     groups     = 0; // of 16 rows, of an expert
    size_t      file_group = 0; // bytes of a group in the file
    size_t      mem_group  = 0; // and packed
    std::function<void(const uint8_t * src, uint8_t * dst)> pack;   // a group
    std::function<void(const uint8_t * src, uint8_t * dst)> unpack; // the other way round; none: this type stays packed

    // where they are
    ggml_cpu_experts_read_t read  = nullptr;
    void *                  file  = nullptr;
    uint64_t                offs  = 0;
    int                     layer = 0;

    // the rest is the memory's
    memory *             mem       = nullptr;
    int32_t              first     = 0; // number of its first expert among those of all stacks
    mutable uint64_t     used_in   = 0; // the last step that needs some of it
    int64_t              per_block = 0; // groups in a block of memory
    int64_t              n_blocks  = 0; // blocks of an expert
    int64_t              step      = 0; // groups of a piece
    int                  n_pieces  = 0; // of an expert
    int                  per_read  = 0; // pieces that are read together
    int                  n_reads   = 0; // of an expert
    std::vector<int32_t> blocks;        // [n_expert][n_blocks]
};

class memory {
  public:
    // groups g0 .. g1 - 1 of expert e
    struct use {
        const stack * st;
        int32_t       e;
        int32_t       g0, g1;
        int32_t       n;      // outputs that need them
    };

    memory() = default;
    memory(const memory &) = delete;
    memory & operator=(const memory &) = delete;
    ~memory();
    // no reads from now on, and no threads
    void end();

    void add(stack * st);

    // when all stacks are added and have their source. false: not enough memory
    bool start(const ggml_cpu_experts_params & params);

    // One graph at a time: its first thread enters before a product (or a step of several), and each of its nth threads leaves
    void enter();
    void leave(int nth);

    // The first thread, while the others wait: all experts of `uses`, which are in the order in which the threads need them, are there
    // or on their way afterwards. A long prompt needs nearly all experts of every layer: what it reads is the first to go, but for the
    // experts that most of its tokens need. prompt: many tokens at once; whether they need too much is decided here
    std::vector<use> uses;
    void begin(bool prompt);

    // the first thread, before a barrier: for the next product
    void renew() {
        next_late.store(0, std::memory_order_relaxed);
        next_cell.store(0, std::memory_order_relaxed);
    }

    // groups of a piece, by those of an expert: an expert has 64 pieces at most
    static int64_t piece_groups(int64_t groups) { return 8*((groups + 8*MAX_PIECES - 1)/(8*MAX_PIECES)); }

    bool there(const stack & st, int64_t e) const { return experts[st.first + e].state.load(std::memory_order_acquire) == THERE; }

    // whether the piece with group g is there, or has been read
    bool arrived(const stack & st, int64_t e, int64_t g) const {
        return there(st, e) || (experts[st.first + e].read.load(std::memory_order_acquire) >> (g/st.step) & 1) != 0;
    }

    // where group g of an expert is, or will be
    uint8_t * place(const stack & st, int64_t e, int64_t g) const {
        return base + (size_t) st.blocks[e*st.n_blocks + g/st.per_block]*block + (size_t) (g % st.per_block)*st.mem_group;
    }

    // Group g of an expert: waits for it, and packs it if no other thread does. Groups g .. end - 1 follow each other in memory
    const uint8_t * get(const stack & st, int64_t e, int64_t g, int64_t & end) {
        end = std::min(st.groups, (g/st.per_block + 1)*st.per_block);
        if (!there(st, e)) {
            const int p = (int) (g/st.step);
            end = std::min(end, (p + 1)*st.step);
            if ((experts[st.first + e].packed.load(std::memory_order_acquire) >> p & 1) == 0) {
                wait(st, e, p);
            }
        }
        return place(st, e, g);
    }

    // The threads of a product. n pieces of experts that were not there when it began, in the order in which they are read: the next one is
    // computed as soon as it has arrived, late(i), by the thread that packs it. In the meantime parts of a line of `total` cells, the
    // work with the experts that were there: line(c0, c1)
    template <typename ARRIVED, typename LATE, typename LINE>
    void as_it_comes(int64_t n, int64_t total, int64_t least, int nth, ARRIVED && arrived, LATE && late, LINE && line) {
        for (bool parts = true;;) {
            int64_t i = next_late.load(std::memory_order_relaxed);
            if (i < n && arrived(i)) {
                if (next_late.compare_exchange_strong(i, i + 1, std::memory_order_relaxed)) {
                    late(i);
                }
                continue;
            }
            // more is read than is needed now: the threads that read get their buffers back
            if (n_full.load(std::memory_order_relaxed) > n_buffers/4 && help()) {
                continue;
            }
            if (parts) {
                int64_t c0, c1;
                parts = next_part(total, least, nth, c0, c1);
                if (parts) {
                    line(c0, c1);
                }
                continue;
            }
            if (i >= n) {
                return;
            }
            i = next_late.fetch_add(1, std::memory_order_relaxed);
            if (i < n) {
                late(i);
            }
        }
    }

    // Bytes offs .. offs + size - 1 of a stack's data as the file has them. false: not all of these experts are there. dst == nullptr: only
    // the question. For any thread at any time
    bool try_get(const stack & st, size_t offs, size_t size, uint8_t * dst);

    ggml_cpu_experts_stats stats() const;

  private:
    static constexpr int     MAX_PIECES  = 64;         // of an expert: a bit for each
    static constexpr size_t  READ_SIZE   = 256*1024;
    static constexpr int     MAX_BUFFERS = 256;

    enum state : int8_t { AWAY, COMING, THERE };

    struct expert {
        std::atomic<int8_t>   state  { AWAY };
        std::atomic<int32_t>  copies { 0 };  // that threads of others make of it now: it keeps its place meanwhile
        std::atomic<uint64_t> read   { 0 };  // the pieces that have been read since it was asked for,
        std::atomic<uint64_t> taken  { 0 };  // that a thread packs or has packed
        std::atomic<uint64_t> packed { 0 };  // and that are packed
        uint64_t              asked  = 0;    // the reads that were asked for
        uint64_t              step   = 0;    // the last one that needs it,
        int64_t               n      = 0;    // and for how many outputs
        int32_t               first_read = 0; // in landings
        int32_t               stack  = 0;
        int32_t               prev   = -1;   // in the order of last use, if it is not away
        int32_t               next   = -1;
    };

    // read number `read` of an expert
    struct job {
        int32_t expert;
        int32_t read;
    };

    // where a read has put its pieces
    struct landing {
        const uint8_t *  at     = nullptr;
        int32_t          buffer = -1;
        std::atomic<int> left   { 0 };  // pieces that are not packed
    };

    std::vector<stack *>        stacks;
    std::unique_ptr<expert[]>   experts;
    int32_t                     n_experts = 0;
    size_t                      alignment = 1;
    int                         n_readers = 0;

    size_t                      block   = 0;       // bytes of a block
    int64_t                     n_block = 0;
    int64_t                     n_blocks_all = 0;  // that all experts would need
    uint8_t *                   base    = nullptr;
    std::vector<int32_t>        free;              // blocks
    int32_t                     head    = -1;      // the expert used last
    int32_t                     tail    = -1;
    int32_t                     scan    = -1;      // where the search for room goes on
    bool                        full    = false;   // an expert had to go
    uint64_t                    n_step  = 0;

    // the reads of a step
    std::vector<int32_t>                    needed;       // the experts, each once
    std::vector<int32_t>                    missing;
    std::vector<job>                        jobs;
    std::unique_ptr<landing[]>              landings;
    size_t                                  n_landings = 0;
    std::unique_ptr<std::atomic<int32_t>[]> done;         // jobs in the order in which they have been read, then -1
    size_t                                  max_done = 0;
    alignas(128) std::atomic<int32_t>       n_done    { 0 };
    alignas(128) std::atomic<int32_t>       help_from { 0 }; // in done: all pieces before it are taken

    // the threads that read
    alignas(128) std::mutex     m;
    std::condition_variable     wake;
    std::vector<std::thread>    readers;
    std::vector<int32_t>        empty;              // buffers
    uint8_t *                   buffers     = nullptr;
    size_t                      buffer_size = 0;
    int                         n_buffers   = 0;
    size_t                      n_jobs      = 0;
    size_t                      next_job    = 0;
    std::atomic<int>            n_active    { 0 };  // threads between a read's start and its end

    // Long prompts: a layer needs mostly the experts that it needed for the tokens before. Between two steps the threads that read bring
    // those of the next step that are away, and pack them. What they have not brought when it begins is asked for as always
    struct long_step {
        std::vector<int32_t> experts;       // that it needed, the most used first
        int32_t              next = -1;     // the step that came behind it
    };
    bool                         read_ahead = false;
    uint64_t                     n_ahead    = 0;
    std::map<int32_t, long_step> long_steps;            // by the first expert of their first stack
    int32_t                      last_step  = -1;       // of them, -1: the last one was no long prompt's
    std::vector<int32_t>         ahead;                 // experts to read, all of them COMING
    size_t                       next_ahead = 0;
    std::atomic<bool>            no_more_ahead { false };
    bool                        stop        = false;

    alignas(128) std::atomic<int>     n_full    { 0 }; // buffers that have been read and wait for their packing
    alignas(128) std::atomic<int64_t> next_late { 0 };
    alignas(128) std::atomic<int64_t> next_cell { 0 };

    // one graph at a time
    alignas(128) std::mutex     enter_m;
    std::condition_variable     enter_cv;
    bool                        busy = false;
    std::atomic<int>            n_left { 0 };

    uint64_t              n_used   = 0;
    uint64_t              n_read   = 0;
    uint64_t              n_bytes  = 0;
    std::atomic<int64_t>  waited   { 0 }; // us, of all threads

    void wait(const stack & st, int64_t e, int p);
    bool help();
    void pack(expert & x, const stack & st, int64_t e, int p);
    void reader();
    void take_room(int32_t id, bool scan_like);
    void keep_most_used(double room);
    void drop(int32_t id);
    void remember(int32_t key);
    void begin_ahead();
    void end_ahead();
    void read_expert(int32_t id, uint8_t * buffer);
    void unlink(int32_t id);
    void to_front(int32_t id);
    void to_back(int32_t id);
    size_t block_size() const;

    // A part of the line: half of an even share of what is left, an eighth of a thread's share of all at most, so that the thread
    // looks for arrivals now and then
    bool next_part(int64_t total, int64_t least, int nth, int64_t & c0, int64_t & c1) {
        c0 = next_cell.load(std::memory_order_relaxed);
        do {
            if (c0 >= total) {
                return false;
            }
            c1 = std::min(total, c0 + std::max(least, std::max(total/(32*nth), std::min(total/(8*nth), (total - c0)/(2*nth)))));
        } while (!next_cell.compare_exchange_weak(c0, c1, std::memory_order_relaxed));
        return true;
    }
};

}  // namespace ggml::cpu::experts
