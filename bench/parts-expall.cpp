// The rows with an exponential of the CPU backend this file is compiled into, for every float there is: SILU, SWIGLU, the two
// quick GELUs and the exponentials of a soft-max with their sum. A line for each: a hash of all the values, which two builds
// with the same results share (every NaN counts as the same).
//
//   in order:  the 2^32 bit patterns one after the other, so neighbours are much alike
//   mixed:     in an order that puts small and large ones side by side
//   masked:    rows as an attention has them: values up to the row's largest, runs of -INFINITY that begin and end anywhere
//
// A build with -DBENCH_PARTS=expall compiles this file into the CPU backend. -DBENCH_DEFS=BENCH_PARTS_SMALL=1 takes every
// 4096th pattern, for an emulator.

#include "vec.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

void bench_parts(const char * label);

namespace {

#if defined(BENCH_PARTS_SMALL)
constexpr uint64_t STEP = 4096;
#else
constexpr uint64_t STEP = 1;
#endif

constexpr int N = 4096; // values of a row

const char * const names[] = { "silu", "swiglu", "gelu_quick", "geglu_quick", "soft_max" };

double run(int op, int n, float * y, const float * x, const float * g, float max) {
    switch (op) {
        case 0: ggml_vec_silu_f32(n, y, x);           return 0.0;
        case 1: ggml_vec_swiglu_f32(n, y, x, g);      return 0.0;
        case 2: ggml_vec_gelu_quick_f32(n, y, x);     return 0.0;
        case 3: ggml_vec_geglu_quick_f32(n, y, x, g); return 0.0;
        default: return ggml_vec_soft_max_f32(n, y, x, max);
    }
}

uint64_t mix(uint64_t h) {
    h ^= h >> 31;
    h *= 0x9e3779b97f4a7c15ull;
    return h ^ (h >> 29);
}

// four chains side by side
uint64_t hash_row(const float * y, int n, double sum, uint64_t seed) {
    uint64_t h[4] = { seed, seed + 1, seed + 2, seed + 3 };
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        for (int k = 0; k < 4; k++) {
            uint32_t u;
            memcpy(&u, y + i + k, 4);
            u = (u & 0x7fffffffu) > 0x7f800000u ? 0x7fc00000u : u;
            h[k] = (h[k] ^ u)*0x100000001b3ull;
        }
    }
    for (; i < n; i++) {
        uint32_t u;
        memcpy(&u, y + i, 4);
        u = (u & 0x7fffffffu) > 0x7f800000u ? 0x7fc00000u : u;
        h[0] = (h[0] ^ u)*0x100000001b3ull;
    }
    uint64_t s = 1;
    if (!std::isnan(sum)) {
        memcpy(&s, &sum, 8);
    }
    return mix(h[0]) + 3*mix(h[1]) + 5*mix(h[2]) + 7*mix(h[3]) + mix(s ^ seed);
}

struct line {
    uint64_t hash;
    double   seconds;
};

template <typename F>
line all_threads(uint64_t n_rows, const F & row) {
    const int n_threads = std::max(1, std::min(8, (int) std::thread::hardware_concurrency()));
    std::atomic<uint64_t> next{0};
    std::atomic<uint64_t> hash{0};
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> pool;
    for (int t = 0; t < n_threads; t++) {
        pool.emplace_back([&]() {
            std::vector<float> x(N), g(N), y(N);
            uint64_t h = 0;
            for (;;) {
                const uint64_t from = next.fetch_add(64);
                if (from >= n_rows) {
                    break;
                }
                for (uint64_t r = from; r < std::min(n_rows, from + 64); r++) {
                    h += row(r, x.data(), g.data(), y.data());
                }
            }
            hash += h;
        });
    }
    for (std::thread & t : pool) {
        t.join();
    }
    return { hash.load(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() };
}

} // namespace

void bench_parts(const char * label) {
    for (int op = 0; op < 5; op++) {
        for (const bool mixed : { false, true }) {
            const uint64_t n_rows = (1ull << 32)/STEP/N;
            const line l = all_threads(n_rows, [&](uint64_t r, float * x, float * g, float * y) {
                for (int i = 0; i < N; i++) {
                    const uint32_t at = (uint32_t) ((r*N + i)*STEP);
                    const uint32_t u  = mixed ? at*2654435761u : at;
                    memcpy(x + i, &u, 4);
                    g[i] = (float) (i % 17) - 7.5f;
                }
                const double sum = run(op, N, y, x, g, 0.0f);
                return hash_row(y, N, sum, r);
            });
            printf("ALL %s %-11s %-8s %016llx (%.0f million values, %.1f s)\n", label, names[op], mixed ? "mixed" : "in order",
                   (unsigned long long) l.hash, (double) n_rows*N*1e-6, l.seconds);
            fflush(stdout);
        }
    }
    const uint64_t n_rows = (1ull << 22)/std::min<uint64_t>(STEP, 256);
    const line l = all_threads(n_rows, [&](uint64_t r, float * x, float * g, float * y) {
        uint64_t s = mix(r + 77);
        auto rnd = [&](uint32_t n) { s = s*6364136223846793005ull + 1442695040888963407ull; return (uint32_t) ((s >> 33) % n); };
        const int n = 1 + (int) rnd(260);
        const float width = rnd(3) == 0 ? 60.0f : 12.0f;
        float max = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < n; i++) {
            x[i] = -width*(float) rnd(1 << 20)*0x1p-20f*(float) rnd(1 << 10)*0x1p-10f*2.0f;
        }
        for (uint32_t k = rnd(4); k > 0; k--) {
            const int from = (int) rnd(n);
            for (int i = from; i < std::min(n, from + (int) rnd(90)); i++) {
                x[i] = -std::numeric_limits<float>::infinity();
            }
        }
        for (int i = 0; i < n; i++) {
            max = std::max(max, x[i]);
        }
        (void) g;
        const double sum = run(4, n, y, x, g, max);
        return hash_row(y, n, sum, r);
    });
    printf("ALL %s %-11s %-8s %016llx (%.2f million rows, %.1f s)\n", label, "soft_max", "masked", (unsigned long long) l.hash,
           (double) n_rows*1e-6, l.seconds);
    fflush(stdout);
}
