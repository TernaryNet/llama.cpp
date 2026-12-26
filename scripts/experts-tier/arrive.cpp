// How long until the missing parts of an expert are there? (For ggml-cpu/experts-tier.h, an experiment. Linux.)
//
//   g++ -O2 -std=c++17 -pthread arrive.cpp -o arrive
//   ./arrive FILE [BUSY] [REQUESTS]   FILE: large, e.g. a model; BUSY: threads that compute meanwhile (default 0);
//                                     REQUESTS: so many for a line (default 200)
//
// One thread asks for 1, 3 or 9 parts of 2.4 MB at random places of the file, around Linux's file cache (O_DIRECT), and waits
// for them awake; 1.5 ms later it asks again. The parts are read in pieces of 256 KiB, of 1 MiB or whole,
//   by 1 to 32 threads that sleep between the requests,
//   by threads that wait for them awake,
//   or by the kernel itself (io_submit), without any thread: "async", or "async 4" where four threads hand the pieces over.
// A line gives microseconds from the request until the first part and until all parts are there (the middle of all requests and
// the slowest tenth), and the speed that the middle one amounts to.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <linux/aio_abi.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

static constexpr size_t BLOCK     = 4096;
static constexpr size_t PART      = 608*BLOCK;
static constexpr int    MOST      = 9;    // parts of one request
static constexpr double PAUSE     = 1.5e-3;

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void relax() {
#if defined(__x86_64__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ volatile("yield");
#endif
}

static void fail(const char * what) {
    perror(what);
    exit(1);
}

struct piece { uint64_t offs; size_t size; uint8_t * dst; int part; };

static int                fd = -1;
static std::vector<piece> pieces;
static std::atomic<int>   next_piece { 0 };
static std::atomic<int>   left[MOST]; // pieces of each part
static std::atomic<int>   parts_left { 0 };

static void arrived(const piece & p) {
    if (left[p.part].fetch_sub(1, std::memory_order_acq_rel) == 1) {
        parts_left.fetch_sub(1, std::memory_order_acq_rel);
    }
}

// threads that read
struct readers {
    std::mutex               m;
    std::condition_variable  cv;
    std::atomic<uint64_t>    round { 0 };
    std::atomic<int>         idle { 0 };
    bool                     awake = false;
    bool                     stop  = false;
    std::vector<std::thread> threads;

    readers(int n, bool awake) : awake(awake) {
        for (int i = 0; i < n; i++) {
            threads.emplace_back([this] { loop(); });
        }
    }
    ~readers() {
        {
            std::lock_guard<std::mutex> lock(m);
            stop = true;
            round++;
        }
        cv.notify_all();
        for (auto & t : threads) {
            t.join();
        }
    }
    void loop() {
        for (uint64_t seen = 0;;) {
            idle++;
            if (awake) {
                while (round.load(std::memory_order_acquire) == seen) {
                    relax();
                }
            } else {
                std::unique_lock<std::mutex> lock(m);
                cv.wait(lock, [&] { return round.load(std::memory_order_acquire) != seen; });
            }
            idle--;
            seen = round;
            if (stop) {
                return;
            }
            for (int i; (i = next_piece.fetch_add(1)) < (int) pieces.size();) {
                const piece & p = pieces[i];
                if (pread(fd, p.dst, p.size, p.offs) != (ssize_t) p.size) {
                    fail("pread");
                }
                arrived(p);
            }
        }
    }
    void go() {
        {
            std::lock_guard<std::mutex> lock(m);
            round++;
        }
        if (!awake) {
            cv.notify_all();
        }
    }
    void rest() { // until all of them wait again: `pieces` is about to change
        while (idle.load(std::memory_order_acquire) < (int) threads.size()) {
            relax();
        }
    }
};

// the kernel reads, and the thread that waits looks into the ring of finished reads, which lies in its own memory
struct ring_head { unsigned id, nr; std::atomic<unsigned> head, tail; unsigned magic, compat, incompat, header; };
static aio_context_t     ctx = 0;
static std::vector<iocb> cbs;
static bool              ring_ok = false;

static void submit(int beg, int end) {
    std::vector<iocb *> list;
    for (int i = beg; i < end; i++) {
        iocb & c = cbs[i];
        memset(&c, 0, sizeof(c));
        c.aio_lio_opcode = IOCB_CMD_PREAD;
        c.aio_fildes     = fd;
        c.aio_buf        = (uint64_t) (uintptr_t) pieces[i].dst;
        c.aio_nbytes     = pieces[i].size;
        c.aio_offset     = pieces[i].offs;
        c.aio_data       = i;
        list.push_back(&c);
    }
    for (size_t done = 0; done < list.size();) {
        const long n = syscall(SYS_io_submit, ctx, (long) (list.size() - done), list.data() + done);
        if (n < 0) {
            fail("io_submit");
        }
        done += n;
    }
}

static void reap() {
    ring_head * r = (ring_head *) (uintptr_t) ctx;
    if (ring_ok) {
        unsigned head = r->head.load(std::memory_order_relaxed);
        const unsigned tail = r->tail.load(std::memory_order_acquire);
        while (head != tail) {
            const io_event e = ((const io_event *) ((const char *) r + r->header))[head];
            if (e.res != (int64_t) pieces[e.data].size) {
                fail("asynchronous read");
            }
            arrived(pieces[e.data]);
            head = (head + 1) % r->nr;
            r->head.store(head, std::memory_order_release);
        }
        return;
    }
    io_event e[64];
    timespec none = { 0, 0 };
    const long n = syscall(SYS_io_getevents, ctx, 0L, 64L, e, &none);
    for (long i = 0; i < n; i++) {
        if (e[i].res != (int64_t) pieces[e[i].data].size) {
            fail("asynchronous read");
        }
        arrived(pieces[e[i].data]);
    }
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s FILE [BUSY] [REQUESTS]\n", argv[0]);
        return 2;
    }
    const int busy     = argc > 2 ? atoi(argv[2]) : 0;
    const int requests = argc > 3 ? atoi(argv[3]) : 200;
    fd = open(argv[1], O_RDONLY | O_DIRECT);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0 || (size_t) st.st_size < 100*PART) {
        fail(argv[1]);
    }
    const uint64_t n_parts = st.st_size/PART;
    const size_t large = 2u << 20;
    uint8_t * mem = (uint8_t *) mmap(nullptr, MOST*PART + 2*large, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) {
        fail("mmap");
    }
    mem = (uint8_t *) (((uintptr_t) mem + large - 1) & ~(uintptr_t) (large - 1));
    madvise(mem, MOST*PART + large, MADV_HUGEPAGE);
    memset(mem, 1, MOST*PART);

    if (syscall(SYS_io_setup, 256, &ctx) != 0) {
        printf("io_setup is refused here: no asynchronous reads\n");
        ctx = 0;
    } else {
        const ring_head * r = (const ring_head *) (uintptr_t) ctx;
        ring_ok = r->magic == 0xa10a10a1 && r->incompat == 0;
    }

    std::atomic<bool> stop { false };
    std::vector<std::thread> others;
    for (int i = 0; i < busy; i++) {
        others.emplace_back([&] {
            // vectors that stay in the cache, as a product's
            std::vector<float> a(4096, 1.0f), b(4096, 1e-3f);
            while (!stop.load(std::memory_order_relaxed)) {
                for (int k = 0; k < 64; k++) {
                    for (size_t j = 0; j < a.size(); j++) {
                        a[j] = a[j]*0.999f + b[j];
                    }
                }
                __asm__ volatile("" : : "r"(a.data()) : "memory");
            }
        });
    }

    struct way { const char * name; int n; bool awake; };
    const way ways[] = {
        { "asleep", 1, false }, { "asleep", 4, false }, { "asleep", 8, false }, { "asleep", 16, false }, { "asleep", 32, false },
        { "awake",  8, true  }, { "awake", 16, true  }, { "async",  0, false }, { "async",   4, false },
    };
    printf("%.1f GB file, %d busy threads, %u processors; us until the first part | all parts | the slowest tenth of the requests, GB/s\n",
            st.st_size/1e9, busy, std::thread::hardware_concurrency());
    uint64_t x = 88172645463325252ull ^ (uint64_t) getpid();
    for (const int parts : { 1, 3, 9 }) {
        for (const size_t size : { (size_t) 256*1024, (size_t) 1024*1024, PART }) {
            for (const way & w : ways) {
                const bool async = strcmp(w.name, "async") == 0;
                if (async && ctx == 0) {
                    continue;
                }
                std::vector<double> first, all;
                {
                    readers R(async ? 0 : w.n, w.awake);
                    // four threads that hand over the asynchronous reads: the one that waits and three that are awake
                    std::atomic<uint64_t> give { 0 };
                    std::atomic<int>      given { 0 };
                    std::atomic<bool>     end { false };
                    std::vector<std::thread> helpers;
                    for (int h = 1; async && h < w.n; h++) {
                        helpers.emplace_back([&, h] {
                            for (uint64_t seen = 0;;) {
                                while (give.load(std::memory_order_acquire) == seen && !end) {
                                    relax();
                                }
                                if (end) {
                                    return;
                                }
                                seen = give;
                                submit((int) pieces.size()*h/w.n, (int) pieces.size()*(h + 1)/w.n);
                                given++;
                            }
                        });
                    }
                    for (int r = 0; r < requests; r++) {
                        R.rest();
                        pieces.clear();
                        for (int p = 0; p < parts; p++) {
                            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                            const uint64_t at = (x % n_parts)*PART;
                            int n = 0;
                            for (size_t o = 0; o < PART; o += size, n++) {
                                pieces.push_back({ at + o, std::min(size, PART - o), mem + p*PART + o, p });
                            }
                            left[p] = n;
                        }
                        cbs.resize(pieces.size());
                        parts_left = parts;
                        const double pause = now() + PAUSE;
                        while (now() < pause) {
                            relax();
                        }
                        next_piece = 0;
                        const double t0 = now();
                        if (!async) {
                            R.go();
                        } else if (w.n > 1) {
                            given = 0;
                            give++;
                            submit(0, (int) pieces.size()/w.n);
                        } else {
                            submit(0, (int) pieces.size());
                        }
                        double t1 = 0;
                        for (int l; (l = parts_left.load(std::memory_order_acquire)) > 0;) {
                            if (t1 == 0 && l < parts) {
                                t1 = now();
                            }
                            if (async) {
                                reap();
                            } else {
                                relax();
                            }
                        }
                        const double t2 = now();
                        while (async && w.n > 1 && given < w.n - 1) {
                            relax();
                        }
                        first.push_back((t1 == 0 ? t2 : t1) - t0);
                        all.push_back(t2 - t0);
                    }
                    end = true;
                    for (auto & h : helpers) {
                        h.join();
                    }
                }
                std::sort(first.begin(), first.end());
                std::sort(all.begin(), all.end());
                const double mid = all[all.size()/2];
                printf("%d parts, pieces of %4zu KiB, %-6s %2d: %6.0f | %6.0f | %6.0f   %5.2f\n", parts, size/1024, w.name, w.n,
                        first[first.size()/2]*1e6, mid*1e6, all[all.size()*9/10]*1e6, parts*PART/mid/1e9);
                fflush(stdout);
            }
        }
    }
    stop = true;
    for (auto & t : others) {
        t.join();
    }
    return 0;
}
