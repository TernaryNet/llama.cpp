// tile3.cpp: the kernels of one column (one_<parts>_<scales>_<form>) and the tile of one product a sum, as clang makes them for Linux, with all pins (qall) and with pins_sums (qn1): nanoseconds
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <immintrin.h>
struct act { int32_t y[8]; int32_t start[4]; int32_t pad[3]; float d; };
#define ABI __attribute__((sysv_abi))
#define ONE(n) extern "C" void ABI n(const uint8_t *, int64_t, const act *, float *);
#define TILE(n) extern "C" void ABI n(const __m256i (*)[8][2], const act * const *, int64_t, int, int, const __m256 *, float *);
#include "tile3.inc"
#undef ONE
#undef TILE
alignas(4096) static uint8_t grp[16*1792];
alignas(4096) static act A[4][64];
alignas(4096) static __m256i W[4][8][2];
alignas(64) static float o[64];
template <typename F> static double timed(F f, int n) {
    double best = 1e9;
    for (int k = 0; k < 60; k++) { const auto t0 = std::chrono::steady_clock::now(); for (int i = 0; i < n; i++) f(); best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()/n); }
    return best*1e9;
}
static void fill(size_t sb, size_t scales) {
    uint32_t x = 1;
    for (auto & b : grp) { x = x*1664525u + 1013904223u; b = (uint8_t) ((x >> 24) % 243); }
    for (size_t s = 0; s < 8; s++) for (size_t i = 0; i + 1 < scales; i += 2) { grp[s*sb + i] = 0; grp[s*sb + i + 1] = 0x14; }
}
int main() {
    uint32_t x = 7;
    for (auto & c : A) for (auto & a : c) { for (int i = 0; i < 32; i++) { x = x*1664525u + 1013904223u; ((int8_t *) a.y)[i] = (int8_t) ((x >> 24) % 255 - 127); } a.start[0] = 0x4B400000 - 100; a.d = 1e-3f; }
    for (size_t i = 0; i < sizeof W; i++) ((uint8_t *) W)[i] = (uint8_t) (i*7 % 81);
    const act * act4[4] = { A[0], A[1], A[2], A[3] };
    const __m256 D[2] = { _mm256_set1_ps(1e-9f), _mm256_set1_ps(1e-9f) };
    float w0[16];
#define ONE(n) { sscanf(#n, "one_%d_%d", &p, &k); for (auto & z : S) if (z[0] == p && z[1] == k) fill(z[2], z[3]); n(grp, 8, A[0], o); if (!strstr(#n, "qn1")) memcpy(w0, o, sizeof w0); else if (memcmp(w0, o, sizeof w0)) printf("!! %s gives other sums\n", #n); printf("%-16s %8.1f ns\n", #n, timed([&] { n(grp, 8, A[0], o); }, 4000)); }
#define TILE(n) printf("%-16s %8.1f ns\n", #n, timed([&] { n(W, act4, 3, 0, 4, D, o); }, 4000));
    static const int S[][4] = {
#include "tile3.siz"
    };
    int p, k;
    for (int r = 0; r < 2; r++) {
#include "tile3.inc"
    }
    return 0;
}
