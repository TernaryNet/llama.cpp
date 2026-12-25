// barrier.cpp: what it costs the threads of an x86 processor to wait for each other, by the kind of barrier. A generated token of T-Qwen4 has about 3300 of them.
//   g++ -O2 -march=native -fopenmp barrier.cpp -o barrier && ./barrier <threads,threads,...> [<processors to run on: 0,2,4,...>]
#include <immintrin.h>
#include <linux/futex.h>
#include <omp.h>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static std::vector<int> numbers(const char * s) {
    std::vector<int> r;
    for (const char * p = s; p && *p; ) { r.push_back(atoi(p)); p = strchr(p, ','); if (p) { p++; } }
    return r;
}
static void bind_to(int cpu) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s); pthread_setaffinity_np(pthread_self(), sizeof(s), &s); }

struct alignas(128) line { std::atomic<int> v{0}; };
static line count_in, count_out, go, arrived[1024], stage[1024][10];

// every wait looks again after a pause; a thread that has waited for a long time gives its processor away
template <typename F> static inline void wait_until(const F & done, bool pause) {
    for (long n = 1; !done(); n++) { if (n % (1 << 16) == 0) { sched_yield(); } if (pause) { _mm_pause(); } }
}
// one counter that every thread adds to (what ggml does in builds without OpenMP)
static void counter(int, int n, bool pause) {
    const int passed = count_out.v.load(std::memory_order_relaxed);
    if (count_in.v.fetch_add(1) == n - 1) { count_in.v.store(0, std::memory_order_relaxed); count_out.v.fetch_add(1); return; }
    wait_until([&] { return count_out.v.load(std::memory_order_relaxed) != passed; }, pause);
    std::atomic_thread_fence(std::memory_order_seq_cst);
}
// a line for each thread, which the first thread reads; then one line for all. fan > 0: the first thread of every fan threads collects for them
static void flags(int i, int n, bool pause, int fan) {
    const int g = arrived[i].v.load(std::memory_order_relaxed) + 1;
    auto wait_for = [&](int k) { wait_until([&] { return arrived[k].v.load(std::memory_order_acquire) == g; }, pause); };
    if (fan > 0) {
        if (i % fan == 0) { for (int k = i + 1; k < std::min(n, i + fan); k++) { wait_for(k); } }
        if (i == 0) { for (int k = fan; k < n; k += fan) { wait_for(k); } }
    } else if (i == 0) {
        for (int k = 1; k < n; k++) { wait_for(k); }
    }
    arrived[i].v.store(g, std::memory_order_release);
    if (i == 0) { go.v.store(g, std::memory_order_release); return; }
    wait_until([&] { return go.v.load(std::memory_order_acquire) == g; }, pause);
}
// log2(n) rounds, in round r thread i tells thread i + 2^r and hears from i - 2^r
static void rounds(int i, int n, bool pause) {
    const int g = arrived[i].v.load(std::memory_order_relaxed) + 1;
    arrived[i].v.store(g, std::memory_order_relaxed);
    for (int r = 0; (1 << r) < n; r++) {
        stage[(i + (1 << r)) % n][r].v.store(g, std::memory_order_release);
        wait_until([&] { return stage[i][r].v.load(std::memory_order_acquire) >= g; }, pause);
    }
}

int main(int argc, char ** argv) {
    const std::vector<int> counts = numbers(argc > 1 ? argv[1] : "2"), cpus = numbers(argc > 2 ? argv[2] : nullptr);
    {
        int word = 0; const int N = 200000; const double t = now();
        for (int i = 0; i < N; i++) { syscall(SYS_futex, &word, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0); }
        printf("a futex wake that finds nobody (OpenMP's barrier has one): %.0f ns\n", (now() - t)/N*1e9);
    }
    {
        // from one processor to another and back
        cpu_set_t s; sched_getaffinity(0, sizeof(s), &s);
        std::vector<int> all; for (int c = 0; c < CPU_SETSIZE && all.size() < 32; c++) { if (CPU_ISSET(c, &s)) { all.push_back(c); } }
        for (int a : { all.front(), all.back() }) {
            printf("a line from processor %d to another, ns:", a);
            for (int b : all) {
                if (a == b) { continue; }
                static line x, y; x.v = 0; y.v = 0; const int N = 20000;
                std::thread t([&] { bind_to(b); for (int i = 1; i <= N; i++) { while (x.v.load(std::memory_order_acquire) != i) {} y.v.store(i, std::memory_order_release); } });
                double dt = 0;
                std::thread u([&] { bind_to(a); double t0 = 0; for (int i = 1; i <= N; i++) { if (i == N/4) { t0 = now(); } x.v.store(i, std::memory_order_release); while (y.v.load(std::memory_order_acquire) != i) {} } dt = now() - t0; });
                t.join(); u.join();
                printf(" %d:%.0f", b, dt/(N - N/4)/2*1e9);
            }
            printf("\n");
        }
    }
    struct kind { const char * name; int k; bool pause; int fan; };
    const kind kinds[] = {
        { "OpenMP's",                     0, true,  0 }, { "one counter",             1, true,  0 }, { "one counter, no pause",  1, false, 0 }, { "a line a thread",        2, true,  0 },
        { "a line a thread, no pause",    2, false, 0 }, { "by fours",                2, true,  4 }, { "by fours, no pause",     2, false, 4 }, { "in rounds",              3, true,  0 },
        { "in rounds, no pause",          3, false, 0 },
    };
    for (int work : { 0, 1 }) {
        printf("ns a barrier%s%s, the least of 5\n%-30s", work ? " with a short piece of work of each thread before it (512 floats; one thread's time for it is taken off)" : "", cpus.empty() ? "" : ", threads bound to processors", "");
        for (int n : counts) { printf(" %5d thr", n); }
        printf("\n");
        for (const kind & k : kinds) {
            printf("%-30s", k.name);
            for (int n : counts) {
                double best = 1e9, alone = 1e9;
                for (int rep = 0; rep < 5; rep++) {
                    for (auto & a : arrived) { a.v = 0; } for (auto & a : stage) { for (auto & b : a) { b.v = 0; } } go.v = 0; count_in.v = 0; count_out.v = 0;
                    const int N = 20000; double t = 0, t1 = 0;
                    #pragma omp parallel num_threads(n)
                    {
                        const int i = omp_get_thread_num();
                        cpu_set_t before; sched_getaffinity(0, sizeof(before), &before);
                        if (!cpus.empty()) { bind_to(cpus[i % cpus.size()]); }
                        alignas(64) float x[512]; for (float & v : x) { v = 1.0f; }
                        auto piece = [&] { if (work) { for (int j = 0; j < 512; j += 8) { _mm256_store_ps(x + j, _mm256_mul_ps(_mm256_load_ps(x + j), _mm256_set1_ps(1.0001f))); } __asm__ __volatile__("" : : "r"(x) : "memory"); } };
                        #pragma omp barrier
                        if (i == 0) { const double s = now(); for (int j = 0; j < N; j++) { piece(); } t1 = now() - s; }
                        #pragma omp barrier
                        const double s = now();
                        for (int j = 0; j < N; j++) {
                            piece();
                            if (k.k == 0) {
                                #pragma omp barrier
                            } else if (k.k == 1) { counter(i, n, k.pause); } else if (k.k == 2) { flags(i, n, k.pause, k.fan); } else { rounds(i, n, k.pause); }
                        }
                        if (i == 0) { t = now() - s; }
                        #pragma omp barrier
                        sched_setaffinity(0, sizeof(before), &before);
                    }
                    best = std::min(best, t/N); alone = std::min(alone, t1/N);
                }
                printf(" %9.0f", (best - (work ? alone : 0))*1e9);
                fflush(stdout);
            }
            printf("\n");
        }
    }
    return 0;
}
