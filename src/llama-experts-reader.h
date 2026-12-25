#pragma once

// An experiment, not a feature: the experts of a large batch that a device computes, read from the model files with direct I/O.
//
// The form is that of moe_cache_reader in upstream's src/llama-moe-cache.cpp (ggml-org/llama.cpp#33698): threads read pieces of
// 2 MiB into pinned memory of the device, and each piece is uploaded as soon as it is there. What is different:
// - a queue: the experts of later products are announced as soon as they are chosen, and read while the device computes
// - it works without the MoE cache, so for experts in two stacks as well
// - it reads weights that are not mapped: those of ggml-cpu/experts-tier.h, which knows their places in the files
//
//   LLAMA_EXPERTS_DIRECT_IO=1   experts in a mapped file are read this way as well (default 0: through the mapping)
//   LLAMA_EXPERTS_AHEAD=0       only the experts of the product that starts are read (default 1)
//   LLAMA_EXPERTS_GUESS=1       when all chosen experts are on their way, the first ones of the next layer are read before they are
//                               chosen: a large batch uses most of them (default 0)
//   LLAMA_EXPERTS_PINNED_MIB=N  pinned memory of a device for the pieces (default 512)
//   LLAMA_EXPERTS_PIECE_KIB=N   the size of one read (default 2048)
//   LLAMA_EXPERTS_IO=N          threads that read (default 8)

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

// the CPU backend's "ggml_backend_cpu_experts_place": the file and the place in it of a tensor whose experts are not loaded
typedef bool (*llama_experts_place_t)(const ggml_tensor * t, int * fd, uint64_t * offs);

struct moe_cache_reader {
    static constexpr size_t  n_queued  = 8;              // uploads that stay in the queue of the device while an older one is waited for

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
    };

    // a part of a tensor
    struct range {
        size_t offs;
        size_t size;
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
        int32_t         i_slot = -1;
        uint8_t       * buf    = nullptr; // the slot
        int32_t         state  = 0;       // 0 = pending, 1 = read, 2 = failed
    };

    // the pieces of one product
    struct product {
        const ggml_tensor * node;
        size_t              n_pieces;
        size_t              guessed; // bytes at the start of its weights that are read before its experts are chosen, 0 if they are
    };

    struct slot {
        uint8_t            * data;
        ggml_backend_event_t event; // recorded after the upload from the slot, nullptr if the device has no events
        bool                 held;  // a piece is in it, or will be
        bool                 busy;  // the upload from it may not be over
    };

    struct stage {
        ggml_backend_buffer_ptr buf;
        std::vector<slot> slots;
        size_t next   = 0; // slot of the next piece
        size_t n_busy = 0;
    };

    std::vector<file> files;
    std::unordered_map<ggml_backend_t, stage> stages;
    std::unordered_map<int, size_t> file_sizes; // of the files that are not mapped
    llama_experts_place_t cpu_place = nullptr;
    bool   ok        = true; // false after a failed read, then the uploads read through mmap
    bool   ahead     = true;
    bool   guess     = false;
    int    n_threads = 8;
    size_t pinned    = 512ull*1024*1024;
    size_t slot_size = 2ull*1024*1024; // per read

    // the products that were announced and not uploaded yet, and their pieces, in the order of the uploads. The first n_ready pieces
    // have a slot, the first n_taken of those were taken by a thread
    std::deque<product> products;
    std::deque<piece>   pieces;
    size_t n_ready = 0;
    size_t n_taken = 0;
    bool   stop    = false;

    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable cv_work;
    std::condition_variable cv_done;

    // of the current graph
    size_t  n_products = 0; // uploaded
    size_t  n_ahead    = 0; // of those the ones that were announced before their turn
    size_t  n_pieces   = 0;
    size_t  n_there    = 0; // of the pieces the ones that were read before their turn
    size_t  bytes      = 0;
    size_t  n_guessed  = 0; // bytes read before the experts were chosen
    size_t  n_vain     = 0; // of those the ones of experts that were not chosen
    int64_t t_wait_us  = 0; // the calling thread waited for reads
    int64_t t_idle_us  = 0; // no read was on its way
    int64_t t_idle     = 0; // since when, 0 if there is one
    int32_t n_reading  = 0;
    int64_t t_begin    = 0;

    static int64_t env(const char * name, int64_t def) {
        const char * e = getenv(name);
        return e != nullptr && *e != '\0' ? atoll(e) : def;
    }

    moe_cache_reader(const llama_model & model, llama_experts_place_t place_fn, bool mapped) : cpu_place(place_fn) {
        ahead     = env("LLAMA_EXPERTS_AHEAD", 1) != 0;
        guess     = env("LLAMA_EXPERTS_GUESS", 0) != 0;
        n_threads = (int) std::clamp<int64_t>(env("LLAMA_EXPERTS_IO", 8), 1, 64);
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
        for (int i = 0; i < n_threads; ++i) {
            workers.emplace_back([this] { worker(); });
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
        cv_work.notify_all();
        for (auto & t : workers) {
            t.join();
        }
        // the backends may already be freed, the events belong to the devices
        for (auto & it : stages) {
            for (slot & s : it.second.slots) {
                if (s.event) {
                    if (s.busy) {
                        ggml_backend_event_synchronize(s.event);
                    }
                    ggml_backend_event_free(s.event);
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
        return cpu_place != nullptr && cpu_place(w, &fd, &offs);
    }

    bool find(const ggml_tensor * w, place & p) {
#if defined(__linux__)
        int      fd;
        uint64_t offs;
        if (cpu_place != nullptr && cpu_place(w, &fd, &offs)) {
            size_t & size = file_sizes[fd];
            if (size == 0) {
                struct stat st;
                GGML_ASSERT(fstat(fd, &st) == 0);
                size = (size_t) st.st_size;
            }
            p = { fd, (size_t) offs, size, 4096, nullptr };
            return true;
        }
#endif
        const uint8_t * data = (const uint8_t *) w->data;
        const size_t    size = ggml_nbytes(w);
        for (const file & f : files) {
            if (ok && data >= f.addr && data + size <= f.addr + f.size) {
                p = { f.fd, (size_t) (data - f.addr), f.size, f.align, data };
                return true;
            }
        }
        return false;
    }

    // the slots of a device, taken when they are needed for the first time; nullptr if there is no memory for them
    stage * stage_of(ggml_backend_t backend) {
        const auto it = stages.find(backend);
        if (it != stages.end()) {
            return it->second.slots.empty() ? nullptr : &it->second;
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
        const size_t n_slots = pinned/slot_size;
        ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(buft, n_slots*slot_size + pad));
        uint8_t * base = buf ? (uint8_t *) ggml_backend_buffer_get_base(buf.get()) : nullptr;
        if (base != nullptr && pad > 0) {
            base = (uint8_t *) GGML_PAD((uintptr_t) base, align);
        }
        if (base == nullptr || (uintptr_t) base % align != 0) {
            LLAMA_LOG_WARN("%s: no pinned buffer for %s\n", __func__, ggml_backend_name(backend));
            return nullptr;
        }
        st.buf = std::move(buf);
        for (size_t i = 0; i < n_slots; ++i) {
            st.slots.push_back({ base + i*slot_size, ggml_backend_event_new(dev), false, false });
        }
        fprintf(stderr, "experts reader: the experts of large batches are read with direct I/O, %d threads, %zu pinned slots of %zu KiB for %s\n",
                n_threads, n_slots, slot_size/1024, ggml_backend_name(backend));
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

    void worker() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            cv_work.wait(lock, [this] { return stop || n_taken < n_ready; });
            if (stop) {
                return;
            }
            piece & p = pieces[n_taken++]; // stays where it is until its state is set
            if (n_reading++ == 0 && t_idle != 0) {
                t_idle_us += ggml_time_us() - t_idle;
                t_idle     = 0;
            }
            lock.unlock();
            const bool res = read_piece(p);
            lock.lock();
            p.state = res ? 1 : 2;
            if (--n_reading == 0 && n_taken == n_ready) {
                t_idle = ggml_time_us();
            }
            cv_done.notify_all();
        }
    }

    // gives the next pieces a slot each, in the order of the slots
    void fill(ggml_backend_t backend, stage & st) {
        while (n_ready < pieces.size()) {
            slot & s = st.slots[st.next];
            if (s.held) {
                break;
            }
            if (s.busy) {
                if (st.n_busy <= n_queued && n_ready > 0) {
                    break;
                }
                if (s.event) {
                    ggml_backend_event_synchronize(s.event);
                    s.busy = false;
                    st.n_busy--;
                } else {
                    ggml_backend_synchronize(backend);
                    synced(backend);
                }
            }
            s.held = true;
            {
                std::lock_guard<std::mutex> lock(mutex);
                pieces[n_ready].i_slot = (int32_t) st.next;
                pieces[n_ready].buf    = s.data;
                n_ready++;
            }
            cv_work.notify_one();
            st.next = (st.next + 1) % st.slots.size();
        }
    }

    // the device has done all that was queued
    void synced(ggml_backend_t backend) {
        const auto it = stages.find(backend);
        if (it != stages.end()) {
            for (slot & s : it->second.slots) {
                s.busy = false;
            }
            it->second.n_busy = 0;
        }
    }

    bool is_next(const ggml_tensor * node) const {
        return !products.empty() && products.front().node == node;
    }

    // the parts of its weights that a product needs. They are read in the order of the announcements, as far ahead as there are slots
    void announce(ggml_backend_t backend, stage & st, const ggml_tensor * node, const place & at, const std::vector<range> & ranges, size_t guessed = 0) {
        products.push_back({ node, 0, guessed });
        add(backend, st, at, ranges);
    }

    // more parts for the product that was announced last
    void add(ggml_backend_t backend, stage & st, const place & at, const std::vector<range> & ranges) {
        product & pr = products.back();
        {
            std::lock_guard<std::mutex> lock(mutex);
            for (const range & r : ranges) {
                for (size_t done = 0; done < r.size; ) {
                    const size_t offs   = at.offs + r.offs + done;
                    const size_t skew   = offs & (at.align - 1);
                    const size_t n      = std::min(r.size - done, slot_size - skew);
                    const size_t n_read = GGML_PAD(skew + n, at.align);
                    piece p;
                    p.fd       = at.fd;
                    p.offs     = offs - skew;
                    p.size     = n_read;
                    p.n_need   = std::min(n_read, at.file_size - p.offs);
                    p.align    = at.align;
                    p.dst_offs = r.offs + done;
                    p.src      = at.src != nullptr ? at.src + p.dst_offs : nullptr;
                    p.skew     = skew;
                    p.n        = n;
                    pieces.push_back(p);
                    pr.n_pieces++;
                    done += n;
                }
            }
        }
        fill(backend, st);
    }

    // uploads the pieces of the product that was announced first, each as soon as it is read
    void upload(ggml_backend_t backend, stage & st, ggml_tensor * dst) {
        n_products++;
        n_pieces += products.front().n_pieces;
        for (size_t i = 0; i < products.front().n_pieces; ++i) {
            fill(backend, st);
            piece & p = pieces.front();
            {
                std::unique_lock<std::mutex> lock(mutex);
                if (p.state == 0) {
                    const int64_t t0 = ggml_time_us();
                    cv_done.wait(lock, [&] { return p.state != 0; });
                    t_wait_us += ggml_time_us() - t0;
                } else {
                    n_there++;
                }
            }
            slot & s = st.slots[p.i_slot];
            if (p.state == 1) {
                ggml_backend_tensor_set_async(backend, dst, p.buf + p.skew, p.dst_offs, p.n);
                if (s.event) {
                    ggml_backend_event_record(s.event, backend);
                }
                s.busy = true;
                st.n_busy++;
                bytes += p.n;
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
            {
                std::lock_guard<std::mutex> lock(mutex);
                pieces.pop_front();
                n_ready--;
                n_taken--;
            }
        }
        products.pop_front();
    }

    // forgets what was announced and not uploaded, e.g. for a graph that was stopped
    void drop() {
        std::unique_lock<std::mutex> lock(mutex);
        n_ready = n_taken;
        cv_done.wait(lock, [this] {
            return std::all_of(pieces.begin(), pieces.begin() + n_taken, [](const piece & p) { return p.state != 0; });
        });
        pieces.clear();
        products.clear();
        n_ready = 0;
        n_taken = 0;
        for (auto & it : stages) {
            for (slot & s : it.second.slots) {
                s.held = false;
            }
        }
    }

    void begin_graph() {
        drop();
        std::lock_guard<std::mutex> lock(mutex);
        n_products = 0;
        n_ahead    = 0;
        n_pieces   = 0;
        n_there    = 0;
        bytes      = 0;
        n_guessed  = 0;
        n_vain     = 0;
        t_wait_us  = 0;
        t_idle_us  = 0;
        t_idle     = 0;
        t_begin    = ggml_time_us();
    }

    void end_graph(int64_t n_tokens) {
        if (bytes > 0) {
            std::lock_guard<std::mutex> lock(mutex);
            fprintf(stderr, "experts reader: %lld tokens in %.2f s, %.3f GB read, waited %.2f s for them, %.2f s without a read on its way; "
                    "%zu of %zu products announced ahead, %zu of %zu pieces there in time, %.3f GB guessed, %.3f in vain\n",
                    (long long) n_tokens, (ggml_time_us() - t_begin)*1e-6, bytes*1e-9, t_wait_us*1e-6, t_idle_us*1e-6,
                    n_ahead, n_products, n_there, n_pieces, n_guessed*1e-9, n_vain*1e-9);
        }
    }
};
