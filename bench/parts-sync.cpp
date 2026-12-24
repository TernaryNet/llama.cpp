// What it costs n threads to meet, as they do after every node of a graph.
//
//   omp:      the barrier of the OpenMP runtime this build is linked with (builds without OpenMP leave it out)
//   counter:  one counter that every thread adds to, and a second word that the last thread changes for the others to go
//             on: the barrier of the backend's own thread pool
//   flags:    a word a thread, each in a cache line of its own; the first thread reads them all and lets the others go
//   tree 4:   the same words, read by fours: a thread waits for the four below it before it reports
//   rounds:   in round r a thread tells the one 2^r places on and waits for the one 2^r places back; nobody waits for a
//             common word
//
// Threads that arrive together ("empty"), and with one thread that computes for about half a microsecond first ("one works"),
// as in the node of a single row. Best and median time of a meeting over the rounds, in nanoseconds; for "one works" the work
// itself is in it. A build with -DBENCH_PARTS=sync compiles this file into the CPU backend, whose flags it gets.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif
#if defined(_OPENMP)
#include <omp.h>
#endif

void bench_parts(const char * label);

namespace {

// the processors this process may use
int processors() {
#if defined(__linux__)
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        return CPU_COUNT(&set);
    }
#endif
    return (int) std::thread::hardware_concurrency();
}

double now_ns() {
    return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline void relax() {
#if defined(__aarch64__)
    __asm__ volatile("yield");
#elif defined(__x86_64__)
    __builtin_ia32_pause();
#endif
}

// two lines of 64 bytes: processors that fetch lines by pairs, and those with lines of 128
struct alignas(128) word {
    std::atomic<int> v{0};
};

constexpr int MAX_THREADS = 256;

struct meeting {
    int  n;
    word count;
    word passed;
    word flag[MAX_THREADS];
    word mail[8][MAX_THREADS];
    int  turn[MAX_THREADS][32] = {}; // a thread's own count of its meetings, not shared
};

struct by_counter {
    static constexpr const char * name = "counter";
    static void wait(meeting & m, int) {
        const int before = m.passed.v.load(std::memory_order_relaxed);
        if (m.count.v.fetch_add(1, std::memory_order_seq_cst) == m.n - 1) {
            m.count.v.store(0, std::memory_order_relaxed);
            m.passed.v.fetch_add(1, std::memory_order_seq_cst);
            return;
        }
        while (m.passed.v.load(std::memory_order_relaxed) == before) {
            relax();
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
};

struct by_flags {
    static constexpr const char * name = "flags";
    static void wait(meeting & m, int ith) {
        const int turn = ++m.turn[ith][0];
        if (ith == 0) {
            for (int i = 1; i < m.n; i++) {
                while (m.flag[i].v.load(std::memory_order_acquire) != turn) {
                    relax();
                }
            }
            m.passed.v.store(turn, std::memory_order_release);
        } else {
            m.flag[ith].v.store(turn, std::memory_order_release);
            while (m.passed.v.load(std::memory_order_acquire) != turn) {
                relax();
            }
        }
    }
};

struct by_tree {
    static constexpr const char * name = "tree 4";
    static void wait(meeting & m, int ith) {
        const int turn = ++m.turn[ith][0];
        for (int c = 4*ith + 1; c <= 4*ith + 4 && c < m.n; c++) {
            while (m.flag[c].v.load(std::memory_order_acquire) != turn) {
                relax();
            }
        }
        if (ith == 0) {
            m.passed.v.store(turn, std::memory_order_release);
        } else {
            m.flag[ith].v.store(turn, std::memory_order_release);
            while (m.passed.v.load(std::memory_order_acquire) != turn) {
                relax();
            }
        }
    }
};

struct by_rounds {
    static constexpr const char * name = "rounds";
    static void wait(meeting & m, int ith) {
        const int turn = ++m.turn[ith][0];
        for (int r = 0, step = 1; step < m.n; r++, step *= 2) {
            m.mail[r][(ith + step) % m.n].v.store(turn, std::memory_order_release);
            while (m.mail[r][ith].v.load(std::memory_order_acquire) - turn < 0) {
                relax();
            }
        }
    }
};

// about half a microsecond of arithmetic that nothing removes
double work(double x, int steps) {
    for (int i = 0; i < steps; i++) {
        x = x*0.999 + 0.001;
#if defined(__aarch64__)
        __asm__ volatile("" : "+w"(x));
#elif defined(__x86_64__)
        __asm__ volatile("" : "+x"(x));
#endif
    }
    return x;
}

constexpr int MEETINGS = 2000;

void print(const char * label, const char * name, int n, int steps, double work_ns, std::vector<double> & t) {
    std::sort(t.begin(), t.end());
    printf("SYNC %s thr=%-2d %-8s %-9s best %.0f median %.0f ns (the work %.0f)\n", label, n, name, steps ? "one works" : "empty", t[0],
           t[t.size()/2], steps ? work_ns : 0.0);
    fflush(stdout);
}

template <class B>
void time_own(const char * label, int n, int steps, double work_ns, int rounds) {
    static meeting m;
    m.n = n;
    m.count.v  = 0;
    m.passed.v = 0;
    for (int i = 0; i < MAX_THREADS; i++) {
        m.flag[i].v = 0;
        m.turn[i][0] = 0;
        for (auto & r : m.mail) {
            r[i].v = 0;
        }
    }
    std::vector<double> took;
    auto run = [&](int ith) {
        double x = 1.0;
        for (int round = -1; round < rounds; round++) {
            const double t0 = now_ns();
            for (int i = 0; i < MEETINGS; i++) {
                if (ith == 0 && steps) {
                    x = work(x, steps);
                }
                B::wait(m, ith);
            }
            if (ith == 0 && round >= 0) {
                took.push_back((now_ns() - t0)/MEETINGS);
            }
        }
        if (x < 0.0) {
            abort();
        }
    };
    std::vector<std::thread> pool;
    for (int i = 1; i < n; i++) {
        pool.emplace_back(run, i);
    }
    run(0);
    for (std::thread & t : pool) {
        t.join();
    }
    print(label, B::name, n, steps, work_ns, took);
}

#if defined(_OPENMP)
void time_omp(const char * label, int n, int steps, double work_ns, int rounds) {
    std::vector<double> took;
    double sum = 0.0;
#pragma omp parallel num_threads(n) reduction(+ : sum)
    {
        const int ith = omp_get_thread_num();
        double x = 1.0;
        for (int round = -1; round < rounds; round++) {
            const double t0 = now_ns();
            for (int i = 0; i < MEETINGS; i++) {
                if (ith == 0 && steps) {
                    x = work(x, steps);
                }
#pragma omp barrier
            }
            if (ith == 0 && round >= 0) {
                took.push_back((now_ns() - t0)/MEETINGS);
            }
        }
        sum += x;
    }
    if (sum < 0.0) {
        abort();
    }
    print(label, "omp", n, steps, work_ns, took);
}
#endif

} // namespace

void bench_parts(const char * label) {
    const int all = std::min(MAX_THREADS, std::max(1, processors()));
    std::vector<int> counts;
#if defined(BENCH_PARTS_THREADS)
    counts = { BENCH_PARTS_THREADS };
#else
    for (const int n : { 2, 3, 4, 8, 16, 32, 48, 64 }) {
        if (n <= all) {
            counts.push_back(n);
        }
    }
    if (std::find(counts.begin(), counts.end(), all) == counts.end() && all > 1) {
        counts.push_back(all);
    }
#endif
    // the steps of work that take about half a microsecond here
    const int probe = 200000;
    double best = 1e30;
    for (int i = 0; i < 9; i++) {
        const double t0 = now_ns();
        if (work(1.0, probe) < 0.0) {
            abort();
        }
        best = std::min(best, (now_ns() - t0)/probe);
    }
    const int    steps   = std::max(1, (int) (500.0/best));
    const double work_ns = steps*best;

    const int rounds = 60;
    for (const int n : counts) {
        for (const int s : { 0, steps }) {
#if defined(_OPENMP)
            time_omp(label, n, s, work_ns, rounds);
#endif
            time_own<by_counter>(label, n, s, work_ns, rounds);
            time_own<by_flags>(label, n, s, work_ns, rounds);
            time_own<by_tree>(label, n, s, work_ns, rounds);
            time_own<by_rounds>(label, n, s, work_ns, rounds);
        }
    }
}
