#pragma once

// An experiment, not a feature: the experts of a large batch that a device computes, read from the model files with direct I/O.
//
// The form is that of moe_cache_reader in upstream's src/llama-moe-cache.cpp (ggml-org/llama.cpp#33698): threads read pieces of
// 2 MiB into pinned memory of the device, and each piece is uploaded as soon as it is there. What is different:
// - a queue: the experts of later products are announced as soon as they are chosen, and read while the device computes
// - it works without the MoE cache, so for experts in two stacks as well
// - it reads weights that are not mapped: those of ggml-cpu/experts-tier.h, which knows their places in the files
// - experts that the experts tier has in RAM come from there, through a queue of their own, so that they hold up no read
//
//   LLAMA_EXPERTS_DIRECT_IO=1   experts in a mapped file are read this way as well (default 0: through the mapping)
//   LLAMA_EXPERTS_AHEAD=0       only the experts of the product that starts are read (default 1)
//   LLAMA_EXPERTS_GUESS=1       when all chosen experts are on their way, the first ones of the next layer are read before they are
//                               chosen: a large batch uses most of them (default 0)
//   LLAMA_EXPERTS_RAM=0         experts are read from the drive even if the experts tier has them in RAM (default 1)
//   LLAMA_EXPERTS_PINNED_MIB=N  pinned memory of a device for the pieces (default 512)
//   LLAMA_EXPERTS_PIECE_KIB=N   the size of one read (default 2048)
//   LLAMA_EXPERTS_IO=N          threads that read (default 8)
//   LLAMA_EXPERTS_COPY=N        threads that copy from RAM (default 4)

#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#    include <fcntl.h>
#    include <sys/stat.h>
#    include <unistd.h>
#elif defined(_WIN32)
#    define WIN32_LEAN_AND_MEAN
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#    include <io.h>
#endif

// the CPU backend's "ggml_backend_cpu_experts_place": the file and the place in it of a tensor whose experts are not loaded, and the
// size of a group of rows; its "ggml_backend_cpu_experts_read": some groups of experts that are in RAM, false if they are not. dst ==
// nullptr is only the question
typedef bool (*llama_experts_place_t)(const ggml_tensor * t, int * fd, uint64_t * offs, size_t * group);
typedef bool (*llama_experts_read_t) (const ggml_tensor * t, size_t offs, size_t size, void * dst);

struct moe_cache_reader {
    static constexpr size_t  n_queued  = 8;              // uploads that stay in the queue of the device while an older one is waited for
    static constexpr size_t  max_pad   = 512;            // of a range

#ifdef _WIN32
    using native_file = HANDLE; // opened for overlapped I/O, so that the reads of the threads run concurrently
#else
    using native_file = int;
#endif

    struct file {
        const uint8_t * addr;
        size_t size;
        size_t align;
        std::unique_ptr<llama_file> f;
        native_file fd;
    };

    // where the data of a tensor lies
    struct place {
        native_file     fd;
        size_t          offs;
        size_t          file_size;
        size_t          align;
        const uint8_t * src;    // in a mapping, nullptr if there is none
        size_t          expert; // the size of one
        const ggml_tensor * w     = nullptr; // for the experts that are in RAM, nullptr: there are none
        size_t              group = 0;
    };

    // some experts of a tensor, and bytes behind them that have to be numbers as well
    struct range {
        size_t offs;
        size_t size;
        size_t pad;
    };

    // a read into a slot and the upload from it
    struct piece {
        native_file     fd;
        size_t          offs;     // aligned
        size_t          size;     // aligned
        size_t          n_need;   // bytes that must be read, less than size at the end of the file
        size_t          align;
        size_t          dst_offs;
        const uint8_t * src;      // in a mapping, nullptr if there is none
        size_t          skew;     // of the first byte in the slot
        size_t          n;        // bytes uploaded
        const ggml_tensor * w     = nullptr; // copied from RAM, nullptr: read
        size_t              n_ram = 0;       // so many bytes, and zeros behind them
        int32_t         i_slot = -1;
        uint8_t       * buf    = nullptr; // the slot
        int32_t         state  = 0;       // 0 = pending, 1 = read, 2 = failed
    };

    // where the pieces come from
    enum { DRIVE, RAM, N_LANES };

    // the pieces of one product
    struct product {
        const ggml_tensor * node;
        size_t              n_pieces[N_LANES];
        std::vector<bool>   guessed; // the experts that are read before the ones of the product are chosen, empty if they are chosen
    };

    struct slot {
        uint8_t            * data;
        ggml_backend_event_t event; // recorded after the upload from the slot, nullptr if the device has no events
        bool                 held;  // a piece is in it, or will be
        bool                 busy;  // the upload from it may not be over
    };

    struct ring {
        std::vector<slot> slots;
        size_t next   = 0; // slot of the next piece
        size_t n_busy = 0;
    };

    struct stage {
        ggml_backend_buffer_ptr buf;
        ring rings[N_LANES];
    };

    // pieces in the order of their uploads. The first n_ready have a slot; of those the ones that no thread has taken are in todo as well
    struct lane {
        std::deque<piece>        pieces;
        size_t                   n_ready = 0;
        std::deque<piece *>      todo;
        int                      n_taken = 0; // by a thread, and not finished
        std::condition_variable  cv;
        std::vector<std::thread> threads;
    };

    std::vector<file> files;
    std::unordered_map<ggml_backend_t, stage> stages;
    std::unordered_map<int, size_t> file_sizes; // of the files that are not mapped
    llama_experts_place_t cpu_place = nullptr;
    llama_experts_read_t  cpu_read  = nullptr;
    bool   ok        = true; // false after a failed read, then the uploads read through mmap
    bool   ahead     = true;
    bool   guess     = false;
    int    n_threads[N_LANES] = { 8, 4 };
    size_t pinned    = 512ull*1024*1024;
    size_t slot_size = 2ull*1024*1024; // per read

    // the products that were announced and not uploaded yet, and their pieces
    std::deque<product> products;
    lane lanes[N_LANES];
    bool stop = false;

    std::mutex mutex;
    std::condition_variable cv_done;

    // of the current graph
    size_t  n_products = 0; // uploaded
    size_t  n_ahead    = 0; // of those the ones that were announced before their turn
    size_t  n_pieces   = 0;
    size_t  n_there    = 0; // of the pieces the ones that were read before their turn
    size_t  bytes[N_LANES] = {};
    size_t  n_guessed  = 0; // bytes read before the experts were chosen
    size_t  n_vain     = 0; // of those the ones of experts that were not chosen
    int64_t t_wait_us  = 0; // the calling thread waited for reads
    int64_t t_idle_us  = 0; // no read was on its way
    int64_t t_idle     = 0; // since when, 0 if there is one
    int64_t t_begin    = 0;

    static int64_t env(const char * name, int64_t def) {
        const char * e = getenv(name);
        return e != nullptr && *e != '\0' ? atoll(e) : def;
    }

    moe_cache_reader(const llama_model & model, llama_experts_place_t place_fn, llama_experts_read_t read_fn, bool mapped) : cpu_place(place_fn) {
        ahead     = env("LLAMA_EXPERTS_AHEAD", 1) != 0;
        guess     = env("LLAMA_EXPERTS_GUESS", 0) != 0;
        cpu_read  = env("LLAMA_EXPERTS_RAM", 1) != 0 ? read_fn : nullptr;
        n_threads[DRIVE] = (int) std::clamp<int64_t>(env("LLAMA_EXPERTS_IO", 8), 1, 64);
        n_threads[RAM]   = cpu_read == nullptr ? 0 : (int) std::clamp<int64_t>(env("LLAMA_EXPERTS_COPY", 4), 1, 64);
        slot_size = GGML_PAD((size_t) std::max<int64_t>(4, env("LLAMA_EXPERTS_PIECE_KIB", 2048))*1024, 65536);
        pinned    = std::max((size_t) env("LLAMA_EXPERTS_PINNED_MIB", 512)*1024*1024, slot_size);
#if defined(__linux__) || defined(_WIN32) || defined(__APPLE__)
        if (mapped) {
            for (const auto & m : model.get_mappings()) {
                add_file(m);
            }
            if (files.empty()) {
                LLAMA_LOG_WARN("%s: the experts are not mmap'd from the model files, direct I/O is not used\n", __func__);
            }
        }
        if (files.empty() && cpu_place == nullptr) {
            return;
        }
        for (int k : { DRIVE, RAM }) {
            for (int i = 0; i < n_threads[k]; ++i) {
                lanes[k].threads.emplace_back([this, k] { worker(k); });
            }
        }
#else
        GGML_UNUSED(model);
        GGML_UNUSED(mapped);
#endif
    }

    ~moe_cache_reader() {
        drop();
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        for (lane & l : lanes) {
            l.cv.notify_all();
            for (auto & t : l.threads) {
                t.join();
            }
        }
        // the backends may already be freed, the events belong to the devices
        for (auto & it : stages) {
            for (ring & r : it.second.rings) {
                for (slot & s : r.slots) {
                    if (s.event) {
                        if (s.busy) {
                            ggml_backend_event_synchronize(s.event);
                        }
                        ggml_backend_event_free(s.event);
                    }
                }
            }
        }
#ifdef _WIN32
        for (const file & f : files) {
            CloseHandle(f.fd);
        }
#endif
    }

    moe_cache_reader(const moe_cache_reader &) = delete;
    moe_cache_reader & operator=(const moe_cache_reader &) = delete;

    void add_file(const llama_model::mapping & m) {
#if defined(__linux__) || defined(_WIN32) || defined(__APPLE__)
#if defined(__APPLE__)
        // no O_DIRECT: F_NOCACHE skips the page cache, the reads stay page aligned
        auto f = std::make_unique<llama_file>(m.path.c_str(), "rb", false);
        const size_t align  = (size_t) sysconf(_SC_PAGESIZE);
        const bool   direct = fcntl(f->file_id(), F_NOCACHE, 1) != -1;
#else
        auto f = std::make_unique<llama_file>(m.path.c_str(), "rb", true);
        const size_t align  = f->read_alignment();
        const bool   direct = f->has_direct_io();
#endif
        if (!direct || f->size() != m.size || align == 0 || (align & (align - 1)) != 0 || align > slot_size) {
            LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
            return;
        }
#ifdef _WIN32
        const HANDLE fd = ReOpenFile((HANDLE) _get_osfhandle(f->file_id()), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED);
        if (fd == INVALID_HANDLE_VALUE) {
            LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
            return;
        }
#else
        const int fd = f->file_id();
#endif
        files.push_back({ (const uint8_t *) m.addr, m.size, align, std::move(f), fd });
#else
        GGML_UNUSED(m);
#endif
    }

    // whether the bytes of this tensor are in a file only: neither loaded nor mapped
    bool only_in_file(const ggml_tensor * w) const {
        int      fd;
        uint64_t offs;
        size_t   group;
        return cpu_place != nullptr && cpu_place(w, &fd, &offs, &group);
    }

    bool find(const ggml_tensor * w, place & p) {
#if defined(__linux__)
        int      fd;
        uint64_t offs;
        size_t   group;
        if (cpu_place != nullptr && cpu_place(w, &fd, &offs, &group)) {
            size_t & size = file_sizes[fd];
            if (size == 0) {
                struct stat st;
                GGML_ASSERT(fstat(fd, &st) == 0);
                size = (size_t) st.st_size;
            }
            p = { fd, (size_t) offs, size, 4096, nullptr, w->nb[2], cpu_read != nullptr ? w : nullptr, group };
            return true;
        }
#endif
        const uint8_t * data = (const uint8_t *) w->data;
        const size_t    size = ggml_nbytes(w);
        for (const file & f : files) {
            if (ok && data >= f.addr && data + size <= f.addr + f.size) {
                p = { f.fd, (size_t) (data - f.addr), f.size, f.align, data, w->nb[2] };
                return true;
            }
        }
        return false;
    }

    // the slots of a device, taken when they are needed for the first time; nullptr if there is no memory for them
    stage * stage_of(ggml_backend_t backend) {
        const auto it = stages.find(backend);
        if (it != stages.end()) {
            return it->second.buf ? &it->second : nullptr;
        }
        size_t align = 4096;
        for (const file & f : files) {
            align = std::max(align, f.align);
        }
        stage & st = stages[backend];
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
        size_t pad = 0;
        if (buft == nullptr) {
            // no pinned host buffer type (e.g. unified memory, where the device reads a CPU buffer directly)
            buft = ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
            pad  = align;
        }
        const size_t n_slots[N_LANES] = { pinned/slot_size, cpu_read != nullptr ? std::max<size_t>(1, pinned/slot_size/4) : 0 };
        ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(buft, (n_slots[DRIVE] + n_slots[RAM])*slot_size + pad));
        uint8_t * base = buf ? (uint8_t *) ggml_backend_buffer_get_base(buf.get()) : nullptr;
        if (base != nullptr && pad > 0) {
            base = (uint8_t *) GGML_PAD((uintptr_t) base, align);
        }
        if (base == nullptr || (uintptr_t) base % align != 0) {
            LLAMA_LOG_WARN("%s: no pinned buffer for %s\n", __func__, ggml_backend_name(backend));
            return nullptr;
        }
        st.buf = std::move(buf);
        for (int k : { DRIVE, RAM }) {
            for (size_t i = 0; i < n_slots[k]; ++i) {
                st.rings[k].slots.push_back({ base, ggml_backend_event_new(dev), false, false });
                base += slot_size;
            }
        }
        fprintf(stderr, "experts reader: the experts of large batches are read with direct I/O, %d threads, %zu pinned slots of %zu KiB for %s; "
                "from RAM: %d threads, %zu slots\n",
                n_threads[DRIVE], n_slots[DRIVE], slot_size/1024, ggml_backend_name(backend), n_threads[RAM], n_slots[RAM]);
        return &st;
    }

    // a short read continues at an aligned offset
    static bool read_piece(const piece & p) {
#if defined(__linux__) || defined(_WIN32) || defined(__APPLE__)
        size_t done = 0;
        while (done < p.n_need) {
#ifdef _WIN32
            const uint64_t offs = p.offs + done;
            OVERLAPPED ov = {};
            ov.Offset     = (DWORD) offs;
            ov.OffsetHigh = (DWORD) (offs >> 32);
            ov.hEvent     = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (ov.hEvent == nullptr) {
                return false;
            }
            DWORD n = 0;
            const bool res = (ReadFile(p.fd, p.buf + done, (DWORD) (p.size - done), nullptr, &ov) || GetLastError() == ERROR_IO_PENDING) &&
                GetOverlappedResult(p.fd, &ov, &n, TRUE);
            CloseHandle(ov.hEvent);
            if (!res || n == 0) {
                return false;
            }
#else
            const ssize_t n = pread(p.fd, p.buf + done, p.size - done, (off_t) (p.offs + done));
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                return false;
            }
#endif
            if (done + (size_t) n >= p.n_need) {
                break;
            }
            const size_t next = (done + (size_t) n) & ~(p.align - 1);
            if (next <= done) {
                return false;
            }
            done = next;
        }
        return true;
#else
        GGML_UNUSED(p);
        return false;
#endif
    }

    // whether an expert is in RAM, in groups of rows that fit into a slot
    bool in_ram(const place & at, size_t offs) const {
        return at.w != nullptr && at.group + 2*at.align + max_pad <= slot_size && cpu_read(at.w, offs, at.expert, nullptr);
    }

    bool copy_piece(piece & p) const {
        if (!cpu_read(p.w, p.dst_offs, p.n_ram, p.buf)) {
            return false;
        }
        memset(p.buf + p.n_ram, 0, p.n - p.n_ram);
        p.skew = 0;
        return true;
    }

    void worker(int k) {
        lane & l = lanes[k];
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            l.cv.wait(lock, [&] { return stop || !l.todo.empty(); });
            if (stop) {
                return;
            }
            piece & p = *l.todo.front(); // stays where it is until its state is set
            l.todo.pop_front();
            if (l.n_taken++ == 0 && k == DRIVE && t_idle != 0) {
                t_idle_us += ggml_time_us() - t_idle;
                t_idle     = 0;
            }
            lock.unlock();
            bool res = k == RAM && copy_piece(p);
            if (!res) {
                p.w = nullptr; // an expert that left the RAM in the meantime
                res = read_piece(p);
            }
            lock.lock();
            p.state = res ? 1 : 2;
            if (--l.n_taken == 0 && k == DRIVE && l.todo.empty()) {
                t_idle = ggml_time_us();
            }
            cv_done.notify_all();
        }
    }

    // gives the next pieces a slot each, in the order of the slots
    void fill(ggml_backend_t backend, stage & st) {
        for (int k : { DRIVE, RAM }) {
            lane & l = lanes[k];
            ring & r = st.rings[k];
            while (l.n_ready < l.pieces.size()) {
                slot & s = r.slots[r.next];
                if (s.held) {
                    break;
                }
                if (s.busy) {
                    if (r.n_busy <= n_queued && l.n_ready > 0) {
                        break;
                    }
                    if (s.event) {
                        ggml_backend_event_synchronize(s.event);
                        s.busy = false;
                        r.n_busy--;
                    } else {
                        ggml_backend_synchronize(backend);
                        synced(backend);
                    }
                }
                s.held = true;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    piece & p = l.pieces[l.n_ready++];
                    p.i_slot = (int32_t) r.next;
                    p.buf    = s.data;
                    l.todo.push_back(&p);
                }
                l.cv.notify_one();
                r.next = (r.next + 1) % r.slots.size();
            }
        }
    }

    // the device has done all that was queued
    void synced(ggml_backend_t backend) {
        const auto it = stages.find(backend);
        if (it != stages.end()) {
            for (ring & r : it->second.rings) {
                for (slot & s : r.slots) {
                    s.busy = false;
                }
                r.n_busy = 0;
            }
        }
    }

    bool is_next(const ggml_tensor * node) const {
        return !products.empty() && products.front().node == node;
    }

    // the parts of its weights that a product needs. They are read in the order of the announcements, as far ahead as there are slots
    void announce(ggml_backend_t backend, stage & st, const ggml_tensor * node, const place & at, const std::vector<range> & ranges, const std::vector<bool> & guessed = {}) {
        products.push_back({ node, {}, guessed });
        add(backend, st, at, ranges);
    }

    // more parts for the product that was announced last
    void add(ggml_backend_t backend, stage & st, const place & at, const std::vector<range> & ranges) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            for (const range & r : ranges) {
                GGML_ASSERT(r.size % at.expert == 0 && r.pad <= max_pad);
                // experts that are all in RAM or all not
                for (size_t done = 0; done < r.size; ) {
                    const bool there = in_ram(at, r.offs + done);
                    size_t n = at.expert;
                    while (done + n < r.size && in_ram(at, r.offs + done + n) == there) {
                        n += at.expert;
                    }
                    add_pieces(at, r.offs + done, n, done + n == r.size ? r.pad : 0, there);
                    done += n;
                }
            }
        }
        fill(backend, st);
    }

    void add_pieces(const place & at, size_t begin, size_t size, size_t pad, bool there) {
        const int k = there ? RAM : DRIVE;
        const size_t most = there ? (slot_size - 2*at.align - max_pad)/at.group*at.group : 0;
        size += there ? 0 : pad;
        for (size_t done = 0; done < size; ) {
            const size_t offs   = at.offs + begin + done;
            const size_t skew   = offs & (at.align - 1);
            const size_t n      = std::min(size - done, there ? most : slot_size - skew);
            const size_t zeros  = there && done + n == size ? pad : 0;
            const size_t n_read = GGML_PAD(skew + n + zeros, at.align);
            piece p;
            p.fd       = at.fd;
            p.offs     = offs - skew;
            p.size     = n_read;
            p.n_need   = std::min(n_read, at.file_size - p.offs);
            p.align    = at.align;
            p.dst_offs = begin + done;
            p.src      = at.src != nullptr ? at.src + p.dst_offs : nullptr;
            p.skew     = skew;
            p.n        = n + zeros;
            p.w        = there ? at.w : nullptr;
            p.n_ram    = there ? n : 0;
            lanes[k].pieces.push_back(p);
            products.back().n_pieces[k]++;
            done += n;
        }
    }

    // uploads the pieces of the product that was announced first, each as soon as it is there
    void upload(ggml_backend_t backend, stage & st, ggml_tensor * dst) {
        size_t (& left)[N_LANES] = products.front().n_pieces;
        n_products++;
        n_pieces += left[DRIVE] + left[RAM];
        while (left[DRIVE] + left[RAM] > 0) {
            fill(backend, st);
            int k = -1;
            {
                std::unique_lock<std::mutex> lock(mutex);
                auto next = [&] {
                    // rather one from the drive, whose slot the next read needs
                    for (int i : { RAM, DRIVE }) {
                        if (left[i] > 0 && lanes[i].pieces.front().state != 0) {
                            k = i;
                        }
                    }
                    return k >= 0;
                };
                if (!next()) {
                    const int64_t t0 = ggml_time_us();
                    cv_done.wait(lock, next);
                    t_wait_us += ggml_time_us() - t0;
                } else {
                    n_there++;
                }
            }
            lane  & l = lanes[k];
            ring  & r = st.rings[k];
            piece & p = l.pieces.front();
            slot  & s = r.slots[p.i_slot];
            if (p.state == 1) {
                ggml_backend_tensor_set_async(backend, dst, p.buf + p.skew, p.dst_offs, p.n);
                if (s.event) {
                    ggml_backend_event_record(s.event, backend);
                }
                s.busy = true;
                r.n_busy++;
                bytes[p.w != nullptr ? RAM : DRIVE] += p.n;
            } else {
                if (p.src == nullptr) {
                    GGML_ABORT("the experts of a large batch could not be read from the model file");
                }
                if (ok) {
                    LLAMA_LOG_WARN("%s: direct I/O read failed, reading the experts through mmap from now on\n", __func__);
                    ok = false;
                }
                ggml_backend_tensor_set_async(backend, dst, p.src, p.dst_offs, p.n);
            }
            s.held = false;
            left[k]--;
            std::lock_guard<std::mutex> lock(mutex);
            l.pieces.pop_front();
            l.n_ready--;
        }
        products.pop_front();
    }

    // forgets what was announced and not uploaded, e.g. for a graph that was stopped
    void drop() {
        std::unique_lock<std::mutex> lock(mutex);
        for (lane & l : lanes) {
            l.todo.clear();
            cv_done.wait(lock, [&] { return l.n_taken == 0; });
            l.pieces.clear();
            l.n_ready = 0;
        }
        products.clear();
        for (auto & it : stages) {
            for (ring & r : it.second.rings) {
                for (slot & s : r.slots) {
                    s.held = false;
                }
            }
        }
    }

    void begin_graph() {
        std::lock_guard<std::mutex> lock(mutex);
        n_products = 0;
        n_ahead    = 0;
        n_pieces   = 0;
        n_there    = 0;
        bytes[DRIVE] = bytes[RAM] = 0;
        n_guessed  = 0;
        n_vain     = 0;
        t_wait_us  = 0;
        t_idle_us  = 0;
        t_idle     = 0;
        t_begin    = ggml_time_us();
    }

    // nothing stays on its way: when the processor computes with experts, no thread may copy some
    void end_graph(int64_t n_tokens) {
        drop();
        if (bytes[DRIVE] + bytes[RAM] > 0) {
            std::lock_guard<std::mutex> lock(mutex);
            fprintf(stderr, "experts reader: %lld tokens in %.2f s, %.3f GB read and %.3f GB from RAM, waited %.2f s for them, %.2f s without a read on its way; "
                    "%zu of %zu products announced ahead, %zu of %zu pieces there in time, %.3f GB guessed, %.3f in vain\n",
                    (long long) n_tokens, (ggml_time_us() - t_begin)*1e-6, bytes[DRIVE]*1e-9, bytes[RAM]*1e-9, t_wait_us*1e-6, t_idle_us*1e-6,
                    n_ahead, n_products, n_there, n_pieces, n_guessed*1e-9, n_vain*1e-9);
        }
    }
};
