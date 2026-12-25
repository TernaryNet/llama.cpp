// memory.cpp: how fast the threads of an x86 processor get weights out of memory: read as one stream, read by a kernel that works on what it reads, with and without requests ahead of time, and in short pieces
//   g++ -O2 -march=native -pthread memory.cpp -o memory && ./memory <threads,threads,...> [<processors to run on: 0,2,4,...>]
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static constexpr size_t BLOCK = 512;        // what a kernel decodes at a time
static constexpr size_t PIECE = 32*1024;    // a thread's part of one expert's matrix

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static std::vector<int> numbers(const char * s) {
    std::vector<int> r;
    for (const char * p = s; p && *p; ) { r.push_back(atoi(p)); p = strchr(p, ','); if (p) { p++; } }
    return r;
}

// the lines of [p, p + n)
static uint64_t stream(const uint8_t * p, size_t n) {
    __m256i a = _mm256_setzero_si256(), b = a, c = a, d = a;
    for (size_t i = 0; i + 256 <= n; i += 256) {
        a = _mm256_xor_si256(a, _mm256_load_si256((const __m256i *) (p + i)));       b = _mm256_xor_si256(b, _mm256_load_si256((const __m256i *) (p + i + 64)));
        c = _mm256_xor_si256(c, _mm256_load_si256((const __m256i *) (p + i + 128))); d = _mm256_xor_si256(d, _mm256_load_si256((const __m256i *) (p + i + 192)));
    }
    a = _mm256_xor_si256(_mm256_xor_si256(a, b), _mm256_xor_si256(c, d));
    return (uint64_t) _mm256_extract_epi64(a, 0) ^ (uint64_t) _mm256_extract_epi64(a, 3);
}

// a stand-in for the product of one token: about ten operations for every 32 bytes. near, far: bytes ahead, into L1 and into L2 (0: no request)
static uint64_t kernel(const uint8_t * p, size_t n, size_t near_, size_t far_) {
    const __m256i lo = _mm256_set1_epi8(15), x = _mm256_set1_epi8(3), one = _mm256_set1_epi16(1);
    __m256i s[4] = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };
    for (size_t i = 0; i + BLOCK <= n; i += BLOCK) {
        if (near_) { for (size_t l = 0; l < BLOCK; l += 64) { _mm_prefetch((const char *) p + i + near_ + l, _MM_HINT_T0); } }
        if (far_)  { for (size_t l = 0; l < BLOCK; l += 64) { _mm_prefetch((const char *) p + i + far_  + l, _MM_HINT_T1); } }
        for (size_t k = 0; k < BLOCK; k += 32) {
            const __m256i v = _mm256_load_si256((const __m256i *) (p + i + k));
            const __m256i a = _mm256_maddubs_epi16(_mm256_and_si256(v, lo), x), b = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(v, 4), lo), x);
            s[k/32 % 4] = _mm256_add_epi32(s[k/32 % 4], _mm256_madd_epi16(_mm256_add_epi16(a, b), one));
        }
    }
    const __m256i t = _mm256_add_epi32(_mm256_add_epi32(s[0], s[1]), _mm256_add_epi32(s[2], s[3]));
    return (uint64_t) _mm256_extract_epi64(t, 0) ^ (uint64_t) _mm256_extract_epi64(t, 3);
}

int main(int argc, char ** argv) {
    const std::vector<int> counts = numbers(argc > 1 ? argv[1] : "1"), cpus = numbers(argc > 2 ? argv[2] : nullptr);
    const int most = *std::max_element(counts.begin(), counts.end());
    const size_t each = std::min<size_t>((size_t) 4096*1024*1024/most, (size_t) 512*1024*1024) & ~(size_t) 4095;
    uint8_t * data = (uint8_t *) aligned_alloc(4096, each*most + 65536);
    if (!data) { return 1; }

    struct form { const char * name; int kind; size_t near_, far_; };
    const form forms[] = {
        { "one stream",                              0, 0,    0 },
        { "kernel",                                  1, 0,    0 },
        { "kernel, 2 KB ahead",                      1, 2048, 0 },
        { "kernel, 2 KB and 8 KB ahead",             1, 2048, 8192 },
        { "kernel, 4 KB and 16 KB ahead",            1, 4096, 16384 },
        { "kernel, 8 KB and 32 KB ahead",            1, 8192, 32768 },
        { "kernel, pieces of 32 KB",                 2, 0,    0 },
        { "kernel, pieces of 32 KB, 2 KB and 8 KB",  2, 2048, 8192 },
    };
    std::atomic<uint64_t> sink{0};
    auto run = [&](int n, auto && fn) {
        std::atomic<int> ready{0}; std::atomic<bool> go{false};
        std::vector<std::thread> t;
        for (int i = 0; i < n; i++) {
            t.emplace_back([&, i] {
                if (!cpus.empty()) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpus[i % cpus.size()], &s); pthread_setaffinity_np(pthread_self(), sizeof(s), &s); }
                ready++; while (!go) { _mm_pause(); }
                sink ^= fn(i);
            });
        }
        while (ready < n) { std::this_thread::yield(); }
        const double t0 = now(); go = true;
        for (auto & x : t) { x.join(); }
        return now() - t0;
    };
    run(most, [&](int i) { for (size_t k = 0; k < each; k += 8) { *(uint64_t *) (data + i*each + k) = k*0x9e3779b97f4a7c15ull; } return (uint64_t) 0; });

    // one line after another in a random order: the time until memory answers
    {
        const size_t n = std::min<size_t>(each*most, (size_t) 512*1024*1024)/64;
        std::vector<uint32_t> order(n);
        for (size_t i = 0; i < n; i++) { order[i] = (uint32_t) i; }
        uint64_t r = 88172645463325252ull;
        for (size_t i = n - 1; i > 0; i--) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; std::swap(order[i], order[r % i]); }
        std::vector<uint32_t> saved(n);
        for (size_t i = 0; i < n; i++) { memcpy(&saved[i], data + 64*(size_t) order[i], 4); }
        for (size_t i = 0; i < n; i++) { memcpy(data + 64*(size_t) order[i], &order[(i + 1) % n], 4); }
        const size_t steps = 4000000;
        const double t = run(1, [&](int) { uint32_t p = order[0]; for (size_t i = 0; i < steps; i++) { memcpy(&p, data + 64*(size_t) p, 4); } return (uint64_t) p; });
        for (size_t i = 0; i < n; i++) { memcpy(data + 64*(size_t) order[i], &saved[i], 4); }
        printf("memory answers after %.0f ns (one thread, random lines of %zu MB)\n", t/steps*1e9, n*64 >> 20);
    }
    printf("GB/s, best of 5%s\n%-42s", cpus.empty() ? "" : ", threads bound to processors", "");
    for (int n : counts) { printf(" %5d thr", n); }
    printf("\n");
    for (const form & f : forms) {
        printf("%-42s", f.name);
        for (int n : counts) {
            double best = 0;
            for (int rep = 0; rep < 5; rep++) {
                const double t = run(n, [&](int i) {
                    const uint8_t * p = data + i*each;
                    if (f.kind == 0) { return stream(p, each); }
                    if (f.kind == 1) { return kernel(p, each, f.near_, f.far_); }
                    uint64_t s = 0;
                    const size_t np = each/PIECE;
                    for (size_t k = 0, at = 0; k < np; k++, at = (at + 7919) % np) { s ^= kernel(p + at*PIECE, PIECE, f.near_, f.far_); }
                    return s;
                });
                best = std::max(best, (double) each*n/t/1e9);
            }
            printf(" %9.1f", best);
            fflush(stdout);
        }
        printf("\n");
    }
    return sink == 42 ? 2 : 0;
}
