// tile5.cpp: cycles a chunk of one tile of the AVX2 kernel (4 columns, 16 rows, 8 code vectors) in several forms (tile5.s), with the stack at 16 places
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <immintrin.h>
#if defined(_WIN32)
#include <malloc.h>
#else
#include <alloca.h>
#endif
struct act { int8_t y[32]; int32_t start[4]; int32_t pad[3]; float d; };
static_assert(sizeof(act) == 64, "");
typedef void (__attribute__((sysv_abi)) * tile_fn)(const __m256i (*)[8][2], const act * const *, int64_t, int, int, const __m256 *, float *);
#define Y(n) extern "C" void __attribute__((ms_abi)) n(const __m256i (*)[8][2], const act * const *, int64_t, int, int, const __m256 *, float *); \
    static void __attribute__((sysv_abi)) n##_(const __m256i (* w)[8][2], const act * const * a, int64_t s, int c0, int c1, const __m256 * D, float * o) { n(w, a, s, c0, c1, D, o); }
#define X(n) extern "C" void __attribute__((sysv_abi)) n(const __m256i (*)[8][2], const act * const *, int64_t, int, int, const __m256 *, float *);
#include "tile5.inc"
#undef X
#undef Y
static double hz() {
    const auto t0 = std::chrono::steady_clock::now(); uint64_t x = 3; const long N = 24000000;
    for (long i = 0; i < N/8; i++) __asm__ volatile("imul %0,%0\nimul %0,%0\nimul %0,%0\nimul %0,%0\nimul %0,%0\nimul %0,%0\nimul %0,%0\nimul %0,%0\n" : "+r"(x));
    return 3.0*N/std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
alignas(4096) static __m256i W[4][8][2];
alignas(4096) static act A[4][64];
alignas(4096) static float o[64];
static __attribute__((noinline)) double run(tile_fn f, int shift) {
    volatile char * p = (volatile char *) alloca(64 + 256*shift); p[0] = 1;
    const act * a[4] = { A[0], A[1], A[2], A[3] };
    const __m256 D[2] = { _mm256_set1_ps(1e-9f), _mm256_set1_ps(1e-9f) };
    double best = 1e9;
    for (int k = 0; k < 12; k++) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 4000; i++) f(W, a, i & 15, 0, 4, D, o);
        best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    return best/16000;
}
int main() {
    for (size_t i = 0; i < sizeof W; i++) ((uint8_t *) W)[i] = (uint8_t) (i*7 % 9);
    for (int j = 0; j < 4; j++) for (int c = 0; c < 64; c++) { for (int i = 0; i < 32; i++) A[j][c].y[i] = (int8_t) ((i*37 + j*11 + c*5) % 255 - 127); A[j][c].start[0] = 0x4B400000 - 100; A[j][c].d = 1e-3f; }
    struct { const char * n; tile_fn f; } F[] = {
#define X(n) { #n, n },
#define Y(n) { #n, n##_ },
#include "tile5.inc"
    };
    float want[64]; int bad = 0;
    for (size_t k = 0; k < sizeof F/sizeof *F; k++) {
        const act * a[4] = { A[0], A[1], A[2], A[3] }; const __m256 D[2] = { _mm256_set1_ps(0.5f), _mm256_set1_ps(0.25f) };
        memset(o, 0, sizeof o); F[k].f(W, a, 3, 0, 4, D, o);
        if (k == 0) memcpy(want, o, sizeof o); else if (memcmp(want, o, sizeof o)) { printf("!! %s gives other sums\n", F[k].n); bad = 1; }
    }
    double least[64], most[64]; for (int i = 0; i < 64; i++) least[i] = 1e9, most[i] = 0;
    double sum[64] = { 0 };
    for (int r = 0; r < 2; r++) for (int s = 0; s < 16; s++) for (size_t k = 0; k < sizeof F/sizeof *F; k++) { const double t = run(F[k].f, s)*hz(); least[k] = std::min(least[k], t); most[k] = std::max(most[k], t); sum[k] += t/32; }
    for (size_t k = 0; k < sizeof F/sizeof *F; k++) printf("%-14s cycles a chunk: least %5.1f mean %5.1f most %5.1f\n", F[k].n, least[k], sum[k], most[k]);
    return bad;
}
