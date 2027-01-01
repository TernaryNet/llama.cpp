// fork: experts of a model that is larger than the RAM (expert-memory.h), and their buffer type

#include "expert-memory.h"

#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "repack-fork.h"
#include "traits.h"

#include <cinttypes>
#include <map>
#include <utility>

#if defined(__linux__)
#include <sys/mman.h>
#endif
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace ggml::cpu::experts {

// Threads that wait here only pause. A loop of yields is no kindness to other programs: on Linux, each one may put the thread back by
// another slice while a second one wants its processor, and then a layer takes a hundred times as long
static inline void relax() {
#if defined(_MSC_VER) && defined(_M_X64)
    _mm_pause();
#elif defined(_MSC_VER) && defined(_M_ARM64)
    __yield();
#elif defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#elif defined(__aarch64__)
    __asm__ volatile("yield");
#endif
}

// memory that the system gives when it is written first; on Linux in large pages, if there are any
static uint8_t * new_memory(size_t size) {
#if defined(__linux__)
    // more than the RAM and the swap memory have together is refused otherwise, though not all of it may be written
    void * p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) {
        return nullptr;
    }
    madvise(p, size, MADV_HUGEPAGE);
    return (uint8_t *) p;
#else
    return (uint8_t *) ggml_aligned_malloc(size);
#endif
}

static void free_memory(uint8_t * p, size_t size) {
    if (p == nullptr) {
        return;
    }
#if defined(__linux__)
    munmap(p, size);
#else
    ggml_aligned_free(p, size);
#endif
}

// memcpy past the caches: what is copied for a device is not read here again, and without it each line of dst would be read first.
// The end of several: the bytes are there for other threads and devices
static void copy_out(uint8_t * dst, const uint8_t * src, size_t n) {
#if defined(__x86_64__) || defined(_M_X64)
    const size_t head = std::min<size_t>(n, (16 - (uintptr_t) dst % 16) % 16);
    memcpy(dst, src, head);
    size_t i = head;
    for (; i + 16 <= n; i += 16) {
        _mm_stream_si128((__m128i *) (dst + i), _mm_loadu_si128((const __m128i *) (src + i)));
    }
    dst += i;
    src += i;
    n   -= i;
#endif
    memcpy(dst, src, n);
}

static void copy_out_end() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_sfence();
#endif
}

// pieces p0 .. p1 - 1
static uint64_t bits(int p0, int p1) {
    return (p1 - p0 >= 64 ? ~(uint64_t) 0 : ((uint64_t) 1 << (p1 - p0)) - 1) << p0;
}

void memory::end() {
    no_more_ahead.store(true, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lock(m);
        stop = true;
    }
    wake.notify_all();
    for (std::thread & t : readers) {
        t.join();
    }
    readers.clear();
}

memory::~memory() {
    end();
    free_memory(base, (size_t) n_block*block);
    free_memory(buffers, n_buffers*buffer_size + alignment);
}

void memory::add(stack * st) {
    GGML_ASSERT(base == nullptr);
    st->mem = this;
    stacks.push_back(st);
}

// An expert lies in whole blocks, and each of its groups in one of them. Of all sizes the one that needs the least memory for all experts,
// and of several such sizes the largest
size_t memory::block_size() const {
    std::map<std::pair<size_t, int64_t>, int64_t> kinds; // bytes of a group, groups of an expert: the number of experts
    size_t most = 0;
    for (const stack * st : stacks) {
        kinds[{ st->mem_group, st->groups }] += st->n_expert;
        most = std::max<size_t>(most, st->groups*st->mem_group);
    }
    size_t   best  = 0;
    uint64_t least = 0;
    for (size_t b = GGML_PAD(most/16, 64); b <= GGML_PAD(most, 64); b += 64) {
        uint64_t need = 0;
        bool     fits = true;
        for (const auto & [kind, n] : kinds) {
            const int64_t per = b/kind.first;
            fits  = fits && per > 0;
            need += per > 0 ? (uint64_t) n*((kind.second + per - 1)/per)*b : 0;
        }
        if (fits && (best == 0 || need <= least)) {
            best  = b;
            least = need;
        }
    }
    return best;
}

bool memory::start(const ggml_cpu_experts_params & params) {
    GGML_ASSERT(base == nullptr);
    GGML_ASSERT(params.alignment > 0 && (params.alignment & (params.alignment - 1)) == 0);
    if (stacks.empty()) {
        return true;
    }
    alignment = params.alignment;
    n_readers = std::max(1, params.n_readers);
    read_ahead = params.read_ahead;

    // the pieces, and what one read brings: some pieces, about READ_SIZE bytes
    size_t   size = 0; // of all experts
    uint64_t all  = 0; // their blocks
    std::map<int, uint64_t> layers, layer_reads;
    n_experts = 0;
    for (stack * st : stacks) {
        if (st->read == nullptr) {
            GGML_LOG_ERROR("%s: the experts of %s have no source\n", __func__, st->name.c_str());
            return false;
        }
        const size_t piece = piece_groups(st->groups)*st->file_group;
        st->step     = piece_groups(st->groups);
        st->n_pieces = (int) ((st->groups + st->step - 1)/st->step);
        st->per_read = (int) std::min<size_t>(st->n_pieces, std::max<size_t>(1, (READ_SIZE + piece/2)/piece));
        st->n_reads  = (st->n_pieces + st->per_read - 1)/st->per_read;
        st->first    = n_experts;
        n_experts   += (int32_t) st->n_expert;
        size        += st->n_expert*st->groups*st->mem_group;
        // a read begins and ends at multiples of the alignment
        buffer_size  = std::max(buffer_size, GGML_PAD(st->per_read*piece, alignment) + 2*alignment);
        layer_reads[st->layer] += st->n_expert*st->n_reads;
    }
    block = block_size();
    for (stack * st : stacks) {
        st->per_block = block/st->mem_group;
        st->n_blocks  = (st->groups + st->per_block - 1)/st->per_block;
        st->blocks.assign(st->n_expert*st->n_blocks, -1);
        layers[st->layer] += st->n_expert*st->n_blocks;
        all += st->n_expert*st->n_blocks;
    }

    n_blocks_all = (int64_t) all;

    // the buffers are a part of the memory. A step may need all experts of a layer at once
    uint64_t most = 0, most_reads = 0;
    for (const auto & [layer, n] : layers) {
        most       = std::max(most, n);
        most_reads = std::max(most_reads, layer_reads[layer]);
    }
    n_buffers = (int) std::min<uint64_t>(params.n_buffers > 0 ? params.n_buffers : MAX_BUFFERS, most_reads);
    const size_t for_buffers = n_buffers*buffer_size + alignment;
    n_block = params.size > for_buffers ? std::min<uint64_t>(all, (params.size - for_buffers)/block) : 0;
    if ((uint64_t) n_block < most) {
        GGML_LOG_ERROR("%s: %.0f MiB of memory are too small for the experts of one layer, which need %.0f MiB\n", __func__, params.size/1048576.0,
                (most*block + for_buffers)/1048576.0);
        n_block = 0;
        return false;
    }
    base    = new_memory((size_t) n_block*block);
    buffers = new_memory(for_buffers);
    if (base == nullptr || buffers == nullptr) {
        GGML_LOG_ERROR("%s: no memory of %.0f MiB\n", __func__, (n_block*block + for_buffers)/1048576.0);
        free_memory(base, (size_t) n_block*block);
        free_memory(buffers, for_buffers);
        base = buffers = nullptr;
        return false;
    }
    // Taken now, by several threads: later every first use of a page would wait for the system
    {
        const size_t part = 64u << 20, bytes = (size_t) n_block*block;
        std::atomic<size_t> next { 0 };
        auto take = [&] {
            for (size_t at; (at = next.fetch_add(1)*part) < bytes;) {
                for (size_t o = at; o < std::min(bytes, at + part); o += 4096) {
                    base[o] = 0;
                }
            }
        };
        std::vector<std::thread> threads;
        for (int i = 1; i < params.n_threads; i++) {
            threads.emplace_back(take);
        }
        take();
        for (std::thread & t : threads) {
            t.join();
        }
        memset(buffers, 0, for_buffers);
    }

    for (int64_t i = n_block - 1; i >= 0; i--) {
        free.push_back((int32_t) i);
    }
    for (int i = n_buffers - 1; i >= 0; i--) {
        empty.push_back(i);
    }
    experts.reset(new expert[n_experts]);
    for (size_t i = 0; i < stacks.size(); i++) {
        for (int64_t e = 0; e < stacks[i]->n_expert; e++) {
            experts[stacks[i]->first + e].stack = (int32_t) i;
        }
    }
    GGML_LOG_INFO("%s: room for %.1f of %.1f GiB of experts, in %" PRId64 " blocks of %.2f MiB, and %.0f MiB for reading\n", __func__,
            std::min<double>(size, (double) n_block*block)/(1 << 30), size/(double) (1 << 30), n_block, block/1048576.0, for_buffers/1048576.0);
    return true;
}

void memory::enter() {
    GGML_ASSERT(base != nullptr && "the experts' memory was not started");
    std::unique_lock<std::mutex> lock(enter_m);
    enter_cv.wait(lock, [&] { return !busy; });
    busy = true;
}

void memory::leave(int nth) {
    if (n_left.fetch_add(1, std::memory_order_acq_rel) + 1 == nth) {
        n_left.store(0, std::memory_order_relaxed);
        if (last_step >= 0) {
            begin_ahead();
        }
        {
            std::lock_guard<std::mutex> lock(enter_m);
            busy = false;
        }
        enter_cv.notify_one();
    }
}

void memory::unlink(int32_t id) {
    const expert & x = experts[id];
    (x.prev >= 0 ? experts[x.prev].next : head) = x.next;
    (x.next >= 0 ? experts[x.next].prev : tail) = x.prev;
}

void memory::to_front(int32_t id) {
    experts[id].prev = -1;
    experts[id].next = head;
    (head >= 0 ? experts[head].prev : tail) = id;
    head = id;
}

void memory::to_back(int32_t id) {
    experts[id].next = -1;
    experts[id].prev = tail;
    (tail >= 0 ? experts[tail].next : head) = id;
    tail = id;
}

// gives the room of an expert back
void memory::drop(int32_t v) {
    // Whoever copies an expert says so before it looks at the state; here it is the other way round (all four sequentially consistent):
    // so either the copy finds that the expert is away, or it is waited for
    experts[v].state.store(AWAY);
    while (experts[v].copies.load() > 0) {
        relax();
    }
    stack & sv = *stacks[experts[v].stack];
    for (int64_t k = sv.n_blocks - 1; k >= 0; k--) {
        int32_t & b = sv.blocks[(v - sv.first)*sv.n_blocks + k];
        free.push_back(b);
        b = -1;
    }
    unlink(v);
}

// room for an expert that is away: what this step needs stays
void memory::take_room(int32_t id, bool scan_like) {
    expert & x = experts[id];
    stack & st = *stacks[x.stack];
    // (reads ahead that were not needed give room back, which does not make the memory one that is not full yet)
    full = full || (int64_t) free.size() < st.n_blocks;
    const bool back = scan_like && full;
    while ((int64_t) free.size() < st.n_blocks) {
        while (scan >= 0 && experts[scan].step == n_step) {
            scan = experts[scan].prev;
        }
        GGML_ASSERT(scan >= 0 && "the experts' memory is too small for one step");
        const int32_t v = scan;
        scan = experts[v].prev;
        drop(v);
    }
    for (int64_t k = 0; k < st.n_blocks; k++) {
        st.blocks[(id - st.first)*st.n_blocks + k] = free.back();
        free.pop_back();
    }
    x.asked = 0;
    x.read.store(0, std::memory_order_relaxed);
    x.taken.store(0, std::memory_order_relaxed);
    x.packed.store(0, std::memory_order_relaxed);
    x.state.store(COMING, std::memory_order_relaxed);
    x.first_read = (int32_t) n_landings;
    n_landings  += st.n_reads;
    if (back) {
        to_back(id);
    } else {
        to_front(id);
    }
}

void memory::begin(bool prompt) {
    end_ahead();
    // the threads that read are in the last lines of what the last step has asked for: it has packed all of it
    while (n_active.load(std::memory_order_acquire) > 0) {
        relax();
    }
    {
        std::lock_guard<std::mutex> lock(m);
        GGML_ASSERT(next_job == n_jobs);
        n_jobs = next_job = 0;
    }
    GGML_ASSERT(n_full.load(std::memory_order_relaxed) == 0);

    n_step++;
    needed.clear();
    missing.clear();
    int64_t used = 0, of = 0; // blocks: of the experts of this step, and of all in its stacks
    for (const use & u : uses) {
        const int32_t id = u.st->first + u.e;
        expert & x = experts[id];
        if (u.st->used_in != n_step) {
            u.st->used_in = n_step;
            of += u.st->n_expert*u.st->n_blocks;
        }
        if (x.step != n_step) {
            x.n = 0;
        }
        x.n += u.g0 == 0 ? u.n : 0;
        if (x.step == n_step) {
            continue;
        }
        x.step = n_step;
        n_used++;
        needed.push_back(id);
        used += u.st->n_blocks;
        const int8_t state = x.state.load(std::memory_order_relaxed);
        GGML_ASSERT(state != COMING);
        if (state == AWAY) {
            missing.push_back(id);
        }
    }
    // A prompt that needs much of the room or more than all of it, if the other layers are like this one: its experts would push out each
    // other and what the answers need. A short one is a part of the text like any other
    const bool scan_like = prompt && (double) used*n_blocks_all > 0.6*of*n_block;
    if (!scan_like) {
        last_step = -1;
    }
    if (!scan_like) {
        for (int32_t id : needed) {
            if (experts[id].state.load(std::memory_order_relaxed) == THERE) {
                unlink(id);
                to_front(id);
            }
        }
    }
    renew();
    if (missing.empty()) {
        if (scan_like) {
            keep_most_used(0.75*n_block*of/n_blocks_all);
            remember(uses[0].st->first);
        }
        return;
    }

    scan       = tail;
    n_landings = 0;
    const size_t had = max_done;
    for (int32_t id : missing) {
        take_room(id, scan_like);
        n_read  += 1;
        n_bytes += stacks[experts[id].stack]->groups*stacks[experts[id].stack]->file_group;
    }
    if (scan_like) {
        keep_most_used(0.75*n_block*of/n_blocks_all);
        remember(uses[0].st->first);
    }
    max_done = std::max(max_done, n_landings);
    if (max_done > had) {
        landings.reset(new landing[max_done]);
        done.reset(new std::atomic<int32_t>[max_done]);
    }

    // the reads in the order of their use
    jobs.clear();
    for (const use & u : uses) {
        const int32_t id = u.st->first + u.e;
        expert & x = experts[id];
        if (x.state.load(std::memory_order_relaxed) == THERE) {
            continue;
        }
        const int64_t each = u.st->step*u.st->per_read;
        for (int64_t r = u.g0/each; r*each < u.g1; r++) {
            if ((x.asked >> r & 1) == 0) {
                x.asked |= (uint64_t) 1 << r;
                jobs.push_back({ id, (int32_t) r });
            }
        }
    }
    GGML_ASSERT(jobs.size() == n_landings && "a step uses whole experts");
    for (size_t i = 0; i < jobs.size(); i++) {
        done[i].store(-1, std::memory_order_relaxed);
    }
    n_done.store(0, std::memory_order_relaxed);
    help_from.store(0, std::memory_order_relaxed);

    {
        std::lock_guard<std::mutex> lock(m);
        n_jobs = jobs.size();
        while ((int) readers.size() < n_readers) {
            readers.emplace_back([this] { reader(); });
        }
    }
    wake.notify_all();
}

// The experts that most tokens of a long prompt need, up to this number of blocks: the answer will need them, too
void memory::keep_most_used(double room) {
    std::stable_sort(needed.begin(), needed.end(), [&](int32_t a, int32_t b) { return experts[a].n > experts[b].n; });
    size_t n = 0;
    while (n < needed.size() && (room -= stacks[experts[needed[n]].stack]->n_blocks) >= 0) {
        n++;
    }
    while (n-- > 0) {
        unlink(needed[n]);
        to_front(needed[n]);
    }
}

// needed: of a step of a long prompt, the most used first
void memory::remember(int32_t key) {
    if (last_step >= 0) {
        long_steps[last_step].next = key;
    }
    long_steps[key].experts = needed;
    last_step = key;
}

// Behind a step of a long prompt: the threads that read go on with the experts of the next one
void memory::begin_ahead() {
    const auto it = long_steps.find(long_steps[last_step].next);
    if (!read_ahead || it == long_steps.end()) {
        return;
    }
    // the experts of the step that has ended may go, those of the next one stay
    n_step++;
    scan       = tail;
    n_landings = 0;
    std::vector<int32_t> ids;
    for (int32_t id : it->second.experts) {
        experts[id].step = n_step;
        if (experts[id].state.load(std::memory_order_relaxed) == AWAY) {
            ids.push_back(id);
        }
    }
    for (int32_t id : ids) {
        take_room(id, true);
    }
    {
        std::lock_guard<std::mutex> lock(m);
        ahead.swap(ids);
        next_ahead = 0;
        no_more_ahead.store(false, std::memory_order_relaxed);
    }
    wake.notify_all();
}

// The next step begins: what has been brought is there, and the rest gives its room back
void memory::end_ahead() {
    if (ahead.empty()) {
        return;
    }
    no_more_ahead.store(true, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lock(m);
        next_ahead = ahead.size();
    }
    while (n_active.load(std::memory_order_acquire) > 0) {
        relax();
    }
    for (int32_t id : ahead) {
        if (experts[id].state.load(std::memory_order_relaxed) == THERE) {
            const stack & st = *stacks[experts[id].stack];
            n_ahead += 1;
            n_read  += 1;
            n_bytes += st.groups*st.file_group;
        } else {
            drop(id);
        }
    }
    std::lock_guard<std::mutex> lock(m);
    ahead.clear();
    next_ahead = 0;
}

// all of an expert, and packs it
void memory::read_expert(int32_t id, uint8_t * buffer) {
    expert &      x  = experts[id];
    const stack & st = *stacks[x.stack];
    const int64_t e  = id - st.first;
    for (int r = 0; r < st.n_reads; r++) {
        if (no_more_ahead.load(std::memory_order_relaxed)) {
            return;
        }
        const int64_t  g0   = (int64_t) r*st.per_read*st.step, g1 = std::min<int64_t>(st.groups, g0 + st.per_read*st.step);
        const uint64_t beg  = st.offs + (uint64_t) (e*st.groups + g0)*st.file_group, from = beg/alignment*alignment;
        if (!st.read(st.file, from, GGML_PAD(beg + (g1 - g0)*st.file_group - from, alignment), buffer)) {
            GGML_ABORT("cannot read the experts of %s from the model file", st.name.c_str());
        }
        for (int64_t g = g0; g < g1; g++) {
            st.pack(buffer + (beg - from) + (g - g0)*st.file_group, place(st, e, g));
        }
    }
    x.state.store(THERE, std::memory_order_release);
}

// a thread that only reads
void memory::reader() {
    std::unique_lock<std::mutex> lock(m);
    for (;;) {
        wake.wait(lock, [&] { return stop || ((next_job < n_jobs || next_ahead < ahead.size()) && !empty.empty()); });
        if (stop) {
            return;
        }
        if (next_job >= n_jobs) {
            const int32_t id = ahead[next_ahead++];
            const int32_t b  = empty.back();
            empty.pop_back();
            n_active.fetch_add(1, std::memory_order_relaxed);
            lock.unlock();
            read_expert(id, (uint8_t *) GGML_PAD((uintptr_t) buffers, alignment) + b*buffer_size);
            lock.lock();
            empty.push_back(b);
            n_active.fetch_sub(1, std::memory_order_release);
            continue;
        }
        const int32_t i = (int32_t) next_job++;
        const job     j = jobs[i];
        const int32_t b = empty.back();
        empty.pop_back();
        n_active.fetch_add(1, std::memory_order_relaxed);
        lock.unlock();

        expert &      x  = experts[j.expert];
        const stack & st = *stacks[x.stack];
        const int     p0 = j.read*st.per_read, p1 = std::min(st.n_pieces, p0 + st.per_read);
        // from the multiple of the alignment before the first byte to the one behind the last
        const uint64_t expert_at = st.offs + (uint64_t) (j.expert - st.first)*st.groups*st.file_group;
        const uint64_t beg  = expert_at + p0*st.step*st.file_group;
        const uint64_t end  = expert_at + std::min(st.groups, p1*st.step)*st.file_group;
        const uint64_t from = beg/alignment*alignment;
        uint8_t * dst = (uint8_t *) GGML_PAD((uintptr_t) buffers, alignment) + b*buffer_size;
        if (!st.read(st.file, from, GGML_PAD(end - from, alignment), dst)) {
            GGML_ABORT("cannot read the experts of %s from the model file", st.name.c_str());
        }
        landing & l = landings[x.first_read + j.read];
        l.at     = dst + (beg - from);
        l.buffer = b;
        l.left.store(p1 - p0, std::memory_order_relaxed);
        n_full.fetch_add(1, std::memory_order_relaxed);
        x.read.fetch_or(bits(p0, p1), std::memory_order_release);
        done[n_done.fetch_add(1, std::memory_order_relaxed)].store(i, std::memory_order_release);
        n_active.fetch_sub(1, std::memory_order_release);

        lock.lock();
    }
}

// piece p of an expert, which this thread has taken
void memory::pack(expert & x, const stack & st, int64_t e, int p) {
    landing & l = landings[x.first_read + p/st.per_read];
    const int64_t first = p/st.per_read*st.per_read*st.step;
    for (int64_t g = p*st.step; g < std::min(st.groups, (p + 1)*st.step); g++) {
        st.pack(l.at + (g - first)*st.file_group, place(st, e, g));
    }
    const uint64_t bit = (uint64_t) 1 << p;
    if ((x.packed.fetch_or(bit, std::memory_order_acq_rel) | bit) == bits(0, st.n_pieces)) {
        x.state.store(THERE, std::memory_order_release);
    }
    if (l.left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        n_full.fetch_sub(1, std::memory_order_relaxed);
        bool more;
        {
            std::lock_guard<std::mutex> lock(m);
            empty.push_back(l.buffer);
            more = next_job < n_jobs;
        }
        if (more) {
            wake.notify_one();
        }
    }
}

// Packs the piece that waits longest. false: none does
bool memory::help() {
    int32_t i = help_from.load(std::memory_order_relaxed);
    while (i < (int32_t) jobs.size()) {
        const int32_t j = done[i].load(std::memory_order_acquire);
        if (j < 0) {
            return false;
        }
        const job &   r  = jobs[j];
        expert &      x  = experts[r.expert];
        const stack & st = *stacks[x.stack];
        for (int p = r.read*st.per_read; p < std::min(st.n_pieces, (r.read + 1)*st.per_read); p++) {
            const uint64_t bit = (uint64_t) 1 << p;
            if ((x.taken.load(std::memory_order_relaxed) & bit) == 0 && (x.taken.fetch_or(bit, std::memory_order_acq_rel) & bit) == 0) {
                pack(x, st, r.expert - st.first, p);
                return true;
            }
        }
        // no piece of this read is left
        if (help_from.compare_exchange_strong(i, i + 1, std::memory_order_relaxed)) {
            i++;
        }
    }
    return false;
}

// until piece p of an expert is packed: by this thread, if it has been read and no other one does it
void memory::wait(const stack & st, int64_t e, int p) {
    expert & x = experts[st.first + e];
    const uint64_t bit = (uint64_t) 1 << p;
    int64_t since = 0;
    while ((x.packed.load(std::memory_order_acquire) & bit) == 0) {
        if ((x.read.load(std::memory_order_acquire) & bit) != 0 && (x.taken.load(std::memory_order_relaxed) & bit) == 0 &&
            (x.taken.fetch_or(bit, std::memory_order_acq_rel) & bit) == 0) {
            pack(x, st, e, p);
            break;
        }
        // in the meantime pieces that wait for a thread, so that their buffers are free for the next reads
        if (help()) {
            continue;
        }
        GGML_ASSERT(x.state.load(std::memory_order_relaxed) != AWAY && "an expert that the step has not asked for");
        if (since == 0) {
            since = ggml_time_us();
        }
        relax();
    }
    if (since > 0) {
        waited.fetch_add(ggml_time_us() - since, std::memory_order_relaxed);
    }
}

bool memory::try_get(const stack & st, size_t offs, size_t size, uint8_t * dst) {
    const size_t bytes = st.groups*st.file_group; // of an expert
    GGML_ASSERT(size > 0 && offs + size <= st.n_expert*bytes);
    if (base == nullptr || !st.unpack) {
        return false;
    }
    const int64_t e0 = offs/bytes, e1 = (offs + size - 1)/bytes + 1;
    int64_t e   = e0;
    bool    all = true;
    while (all && e < e1) {
        expert & x = experts[st.first + e++];
        x.copies.fetch_add(1);
        all = x.state.load() == THERE;
    }
    if (all && dst != nullptr) {
        std::vector<uint8_t> group(st.file_group);
        for (size_t at = offs, n; at < offs + size; at += n, dst += n) {
            const size_t skip = at % bytes % st.file_group;
            n = std::min(offs + size - at, st.file_group - skip);
            st.unpack(place(st, at/bytes, at % bytes/st.file_group), group.data());
            copy_out(dst, group.data() + skip, n);
        }
        copy_out_end();
    }
    while (e > e0) {
        experts[st.first + --e].copies.fetch_sub(1, std::memory_order_release);
    }
    return all;
}

ggml_cpu_experts_stats memory::stats() const {
    ggml_cpu_experts_stats s;
    s.n_used    = n_used;
    s.n_read    = n_read;
    s.n_bytes   = n_bytes;
    s.t_wait_us = waited.load(std::memory_order_relaxed);
    s.n_ahead   = n_ahead;
    return s;
}

}  // namespace ggml::cpu::experts

// ----------------------------------------------------------------------------------------------------------------------
// the buffer type

struct ggml_backend_cpu_experts_buffer_context {
    // the threads that read ahead use the stacks
    ~ggml_backend_cpu_experts_buffer_context() { mem.end(); }

    ggml::cpu::experts::memory mem;
    // of its tensors: their traits, and the stacks in them
    std::vector<std::pair<std::unique_ptr<ggml::cpu::tensor_traits>, ggml::cpu::experts::stack *>> tensors;

    static ggml::cpu::experts::stack & stack_of(const struct ggml_tensor * tensor) {
        GGML_ASSERT(tensor->buffer != nullptr && tensor->buffer->buft == ggml_backend_cpu_experts_buffer_type());
        for (auto & [traits, st] : ((ggml_backend_cpu_experts_buffer_context *) tensor->buffer->context)->tensors) {
            if (traits.get() == tensor->extra) {
                return *st;
            }
        }
        GGML_ABORT("%s is no stack of its buffer", tensor->name);
    }
};

static void ggml_backend_cpu_experts_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    delete (ggml_backend_cpu_experts_buffer_context *) buffer->context;
}

static void * ggml_backend_cpu_experts_buffer_get_base(ggml_backend_buffer_t buffer) {
    // there is no memory behind the addresses of the tensors
    return (void *) (uintptr_t) 0x1000;

    GGML_UNUSED(buffer);
}

static enum ggml_status ggml_backend_cpu_experts_buffer_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
    auto * ctx = (ggml_backend_cpu_experts_buffer_context *) buffer->context;
    tensor->extra = nullptr;
    if (tensor->view_src != nullptr) {
        return GGML_STATUS_SUCCESS;
    }
    ggml::cpu::experts::stack * st = nullptr;
    auto traits = ggml_repack_fork_new_experts(tensor, &st);
    if (!traits) {
        GGML_LOG_ERROR("%s: %s is no stack of experts that the kernels take\n", __func__, tensor->name);
        return GGML_STATUS_FAILED;
    }
    tensor->extra = traits.get();
    ctx->mem.add(st);
    ctx->tensors.emplace_back(std::move(traits), st);
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cpu_experts_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor,
                                                       const void * data, size_t offset, size_t size) {
    GGML_ASSERT(size == 0 && "experts in this buffer are read from the model file");
    GGML_UNUSED(buffer);
    GGML_UNUSED(tensor);
    GGML_UNUSED(data);
    GGML_UNUSED(offset);
}

static void ggml_backend_cpu_experts_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_UNUSED(buffer);
    GGML_UNUSED(value);
}

static const struct ggml_backend_buffer_i ggml_backend_cpu_experts_buffer_i = {
    /* .free_buffer   = */ ggml_backend_cpu_experts_buffer_free_buffer,
    /* .get_base      = */ ggml_backend_cpu_experts_buffer_get_base,
    /* .init_tensor   = */ ggml_backend_cpu_experts_buffer_init_tensor,
    /* .memset_tensor = */ nullptr,
    /* .set_tensor    = */ ggml_backend_cpu_experts_buffer_set_tensor,
    /* .get_tensor    = */ nullptr,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ nullptr,
    /* .clear         = */ ggml_backend_cpu_experts_buffer_clear,
    /* .reset         = */ nullptr,
    /* .set_tensor_n  = */ nullptr,
    /* .get_tensor_n  = */ nullptr,
    /* .cpy_tensor_n  = */ nullptr,
};

static const char * ggml_backend_cpu_experts_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU_EXPERTS";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_t ggml_backend_cpu_experts_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    return ggml_backend_buffer_init(buft, ggml_backend_cpu_experts_buffer_i, new ggml_backend_cpu_experts_buffer_context, size);
}

static size_t ggml_backend_cpu_experts_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return TENSOR_ALIGNMENT;

    GGML_UNUSED(buft);
}

namespace ggml::cpu::experts {
class extra_buffer_type : ggml::cpu::extra_buffer_type {
    bool supports_op(ggml_backend_dev_t, const struct ggml_tensor * op) override {
        const struct ggml_tensor * x = op->src[1];
        return op->op == GGML_OP_MUL_MAT_ID && ggml_repack_fork_takes_experts(op->src[0]) && x->type == GGML_TYPE_F32 &&
               op->type == GGML_TYPE_F32 && (x->buffer == nullptr || ggml_backend_buft_is_host(x->buffer->buft));
    }

    ggml::cpu::tensor_traits * get_tensor_traits(const struct ggml_tensor * op) override {
        const struct ggml_tensor * w = op->op == GGML_OP_MUL_MAT_ID ? op->src[0] : nullptr;
        if (w == nullptr || w->buffer == nullptr || w->buffer->buft != ggml_backend_cpu_experts_buffer_type()) {
            return nullptr;
        }
        GGML_ASSERT(w->extra != nullptr && "a view of a stack in CPU_EXPERTS");
        return (ggml::cpu::tensor_traits *) w->extra;
    }
};
}  // namespace ggml::cpu::experts

ggml_backend_buffer_type_t ggml_backend_cpu_experts_buffer_type(void) {
    static struct ggml_backend_buffer_type buft = {
        /* .iface    = */ {
                           /* .get_name         = */ ggml_backend_cpu_experts_buffer_type_get_name,
                           /* .alloc_buffer     = */ ggml_backend_cpu_experts_buffer_type_alloc_buffer,
                           /* .alloc_buffer_n   = */ nullptr,
                           /* .get_alignment    = */ ggml_backend_cpu_experts_buffer_type_get_alignment,
                           /* .get_max_size     = */ nullptr,  // defaults to SIZE_MAX
                           /* .get_alloc_size   = */ nullptr,  // defaults to ggml_nbytes
                           /* .get_alloc_size_n = */ nullptr,
                           /* .is_host          = */ nullptr,
                           },
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ new ggml::cpu::experts::extra_buffer_type(),
    };

    return &buft;
}

void ggml_backend_cpu_experts_set_source(struct ggml_tensor * tensor, ggml_cpu_experts_read_t read, void * file, uint64_t offs, int layer) {
    ggml::cpu::experts::stack & st = ggml_backend_cpu_experts_buffer_context::stack_of(tensor);
    st.read  = read;
    st.file  = file;
    st.offs  = offs;
    st.layer = layer;
}

bool ggml_backend_cpu_experts_start(ggml_backend_buffer_t buffer, const struct ggml_cpu_experts_params * params) {
    GGML_ASSERT(buffer->buft == ggml_backend_cpu_experts_buffer_type());
    return ((ggml_backend_cpu_experts_buffer_context *) buffer->context)->mem.start(*params);
}

void ggml_backend_cpu_experts_get_stats(ggml_backend_buffer_t buffer, struct ggml_cpu_experts_stats * stats) {
    GGML_ASSERT(buffer->buft == ggml_backend_cpu_experts_buffer_type());
    *stats = ((ggml_backend_cpu_experts_buffer_context *) buffer->context)->mem.stats();
}

bool ggml_backend_cpu_experts_try_get(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    const ggml::cpu::experts::stack & st = ggml_backend_cpu_experts_buffer_context::stack_of(tensor);
    return st.mem->try_get(st, offset, size, (uint8_t *) data);
}
