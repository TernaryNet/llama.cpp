// tile.cpp: cycles a chunk of the AVX2 tile of 4 columns, all data in L1: the kernel as it is, and by hand
#include "repack-fork.cpp"
#include <chrono>
#include <cstdio>
using namespace ggml::cpu::repack_fork;
#if defined(_MSC_VER) && !defined(__clang__)
static double hz() { return 1e9; }  // nanoseconds instead of cycles
#define NOINLINE __declspec(noinline)
#else
#define NOINLINE __attribute__((noinline))
static double hz() {  // core clock: a chain of multiplications of three cycles
    const auto t0 = std::chrono::steady_clock::now(); uint64_t x = 3; const long N = 40000000;
    for (long i = 0; i < N/8; i++) __asm__ volatile("imul %0,%0\nimul %0,%0\nimul %0,%0\nimul %0,%0\nimul %0,%0\nimul %0,%0\nimul %0,%0\nimul %0,%0\n" : "+r"(x));
    return 3.0*N/std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
// one pass over 4 chunks like MSVC's: a small loop over the 7 later code vectors
static __attribute__((noinline)) void hand_loop(const __m256i (*W)[8][2], const act_chunk * const * act, int64_t s, int c0, int c1, const __m256 * D, float * o) {
    const act_chunk * a[4]; for (int j = 0; j < 4; j++) a[j] = act[j] + 4*s;
    __m256 f[4][2]; for (int j = 0; j < 4; j++) f[j][0] = f[j][1] = _mm256_setzero_ps();
    const __m256i ones = _mm256_set1_epi16(1);
    for (int c = c0; c < c1; c++) {
        const uint8_t * w = (const uint8_t *) W[c]; const uint8_t * y0 = (const uint8_t *) &a[0][c], * y1 = (const uint8_t *) &a[1][c], * y2 = (const uint8_t *) &a[2][c], * y3 = (const uint8_t *) &a[3][c];
        register __m256i s0 __asm__("ymm6"), s1 __asm__("ymm7"), s2 __asm__("ymm8"), s3 __asm__("ymm9"), s4 __asm__("ymm10"), s5 __asm__("ymm11"), s6 __asm__("ymm12"), s7 __asm__("ymm5");
        int64_t i = 4;
        __asm__ volatile(
            "vpbroadcastd (%[y0]),%%ymm0\n vpbroadcastd (%[y1]),%%ymm1\n vmovdqu 32(%[w]),%%ymm5\n vmovdqu (%[w]),%%ymm4\n vpbroadcastd (%[y2]),%%ymm2\n vpbroadcastd (%[y3]),%%ymm3\n"
            "vpmaddubsw %%ymm0,%%ymm5,%%ymm7\n vpmaddubsw %%ymm1,%%ymm5,%%ymm9\n vpmaddubsw %%ymm2,%%ymm5,%%ymm11\n vpmaddubsw %%ymm3,%%ymm5,%%ymm5\n"
            "vpmaddubsw %%ymm0,%%ymm4,%%ymm6\n vpmaddubsw %%ymm1,%%ymm4,%%ymm8\n vpmaddubsw %%ymm2,%%ymm4,%%ymm10\n vpmaddubsw %%ymm3,%%ymm4,%%ymm12\n"
            ".p2align 5\n1:\n"
            "vpbroadcastd (%[y1],%[i]),%%ymm2\n vpbroadcastd (%[y0],%[i]),%%ymm1\n vmovdqu (%[w],%[i],8),%%ymm3\n vmovdqu 32(%[w],%[i],8),%%ymm4\n"
            "vpmaddubsw %%ymm1,%%ymm3,%%ymm0\n vpmaddubsw %%ymm1,%%ymm4,%%ymm1\n vpaddw %%ymm7,%%ymm1,%%ymm7\n vpmaddubsw %%ymm2,%%ymm4,%%ymm1\n vpaddw %%ymm6,%%ymm0,%%ymm6\n vpmaddubsw %%ymm2,%%ymm3,%%ymm0\n"
            "vpbroadcastd (%[y2],%[i]),%%ymm2\n vpaddw %%ymm9,%%ymm1,%%ymm9\n vpmaddubsw %%ymm2,%%ymm4,%%ymm1\n vpaddw %%ymm8,%%ymm0,%%ymm8\n vpmaddubsw %%ymm2,%%ymm3,%%ymm0\n"
            "vpbroadcastd (%[y3],%[i]),%%ymm2\n vpaddw %%ymm10,%%ymm0,%%ymm10\n vpaddw %%ymm11,%%ymm1,%%ymm11\n"
            "vpmaddubsw %%ymm2,%%ymm3,%%ymm0\n vpmaddubsw %%ymm2,%%ymm4,%%ymm1\n vpaddw %%ymm12,%%ymm0,%%ymm12\n vpaddw %%ymm5,%%ymm1,%%ymm5\n add $4,%[i]\n cmp $32,%[i]\n jne 1b\n"
            : [i] "+r"(i), "=x"(s0), "=x"(s1), "=x"(s2), "=x"(s3), "=x"(s4), "=x"(s5), "=x"(s6), "=x"(s7)
            : [w] "r"(w), [y0] "r"(y0), [y1] "r"(y1), [y2] "r"(y2), [y3] "r"(y3) : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "memory", "cc");
        const __m256i S[4][2] = { { s0, s1 }, { s2, s3 }, { s4, s5 }, { s6, s7 } };
        for (int j = 0; j < 4; j++) {
            const __m256 d = _mm256_set1_ps(a[j][c].d);
            for (int h = 0; h < 2; h++) f[j][h] = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_castsi256_ps(_mm256_add_epi32(_mm256_madd_epi16(S[j][h], ones), _mm256_set1_epi32(a[j][c].start[0]))), _mm256_set1_ps(SUM_BIAS)), d, f[j][h]);
        }
    }
    for (int j = 0; j < 4; j++) for (int h = 0; h < 2; h++) _mm256_store_ps(o + ROWS*j + 8*h, _mm256_fmadd_ps(f[j][h], D[h], _mm256_load_ps(o + ROWS*j + 8*h)));
}
static __attribute__((noinline)) void hand_flat(const __m256i (*W)[8][2], const act_chunk * const * act, int64_t s, int c0, int c1, const __m256 * D, float * o) {
    const act_chunk * a[4]; for (int j = 0; j < 4; j++) a[j] = act[j] + 4*s;
    __m256 f[4][2]; for (int j = 0; j < 4; j++) f[j][0] = f[j][1] = _mm256_setzero_ps();
    const __m256i ones = _mm256_set1_epi16(1);
    for (int c = c0; c < c1; c++) {
        const uint8_t * w = (const uint8_t *) W[c]; const uint8_t * y0 = (const uint8_t *) &a[0][c], * y1 = (const uint8_t *) &a[1][c], * y2 = (const uint8_t *) &a[2][c], * y3 = (const uint8_t *) &a[3][c];
        register __m256i s0 __asm__("ymm6"), s1 __asm__("ymm7"), s2 __asm__("ymm8"), s3 __asm__("ymm9"), s4 __asm__("ymm10"), s5 __asm__("ymm11"), s6 __asm__("ymm12"), s7 __asm__("ymm5");
        int64_t i = 4;
        __asm__ volatile(
            "vpbroadcastd (%[y0]),%%ymm0\n vpbroadcastd (%[y1]),%%ymm1\n vmovdqu 32(%[w]),%%ymm5\n vmovdqu (%[w]),%%ymm4\n vpbroadcastd (%[y2]),%%ymm2\n vpbroadcastd (%[y3]),%%ymm3\n"
            "vpmaddubsw %%ymm0,%%ymm5,%%ymm7\n vpmaddubsw %%ymm1,%%ymm5,%%ymm9\n vpmaddubsw %%ymm2,%%ymm5,%%ymm11\n vpmaddubsw %%ymm3,%%ymm5,%%ymm5\n"
            "vpmaddubsw %%ymm0,%%ymm4,%%ymm6\n vpmaddubsw %%ymm1,%%ymm4,%%ymm8\n vpmaddubsw %%ymm2,%%ymm4,%%ymm10\n vpmaddubsw %%ymm3,%%ymm4,%%ymm12\n"
            "vpbroadcastd 4(%[y1]),%%ymm2\n vpbroadcastd 4(%[y0]),%%ymm1\n vmovdqu 64(%[w]),%%ymm3\n vmovdqu 96(%[w]),%%ymm4\n"
            "vpmaddubsw %%ymm1,%%ymm3,%%ymm0\n vpmaddubsw %%ymm1,%%ymm4,%%ymm1\n vpaddw %%ymm7,%%ymm1,%%ymm7\n vpmaddubsw %%ymm2,%%ymm4,%%ymm1\n vpaddw %%ymm6,%%ymm0,%%ymm6\n vpmaddubsw %%ymm2,%%ymm3,%%ymm0\n"
            "vpbroadcastd 4(%[y2]),%%ymm2\n vpaddw %%ymm9,%%ymm1,%%ymm9\n vpmaddubsw %%ymm2,%%ymm4,%%ymm1\n vpaddw %%ymm8,%%ymm0,%%ymm8\n vpmaddubsw %%ymm2,%%ymm3,%%ymm0\n"
            "vpbroadcastd 4(%[y3]),%%ymm2\n vpaddw %%ymm10,%%ymm0,%%ymm10\n vpaddw %%ymm11,%%ymm1,%%ymm11\n"
            "vpmaddubsw %%ymm2,%%ymm3,%%ymm0\n vpmaddubsw %%ymm2,%%ymm4,%%ymm1\n vpaddw %%ymm12,%%ymm0,%%ymm12\n vpaddw %%ymm5,%%ymm1,%%ymm5\n"
            "vpbroadcastd 8(%[y1]),%%ymm2\n vpbroadcastd 8(%[y0]),%%ymm1\n vmovdqu 128(%[w]),%%ymm3\n vmovdqu 160(%[w]),%%ymm4\n"
            "vpmaddubsw %%ymm1,%%ymm3,%%ymm0\n vpmaddubsw %%ymm1,%%ymm4,%%ymm1\n vpaddw %%ymm7,%%ymm1,%%ymm7\n vpmaddubsw %%ymm2,%%ymm4,%%ymm1\n vpaddw %%ymm6,%%ymm0,%%ymm6\n vpmaddubsw %%ymm2,%%ymm3,%%ymm0\n"
            "vpbroadcastd 8(%[y2]),%%ymm2\n vpaddw %%ymm9,%%ymm1,%%ymm9\n vpmaddubsw %%ymm2,%%ymm4,%%ymm1\n vpaddw %%ymm8,%%ymm0,%%ymm8\n vpmaddubsw %%ymm2,%%ymm3,%%ymm0\n"
            "vpbroadcastd 8(%[y3]),%%ymm2\n vpaddw %%ymm10,%%ymm0,%%ymm10\n vpaddw %%ymm11,%%ymm1,%%ymm11\n"
            "vpmaddubsw %%ymm2,%%ymm3,%%ymm0\n vpmaddubsw %%ymm2,%%ymm4,%%ymm1\n vpaddw %%ymm12,%%ymm0,%%ymm12\n vpaddw %%ymm5,%%ymm1,%%ymm5\n"
            "vpbroadcastd 12(%[y1]),%%ymm2\n vpbroadcastd 12(%[y0]),%%ymm1\n vmovdqu 192(%[w]),%%ymm3\n vmovdqu 224(%[w]),%%ymm4\n"
            "vpmaddubsw %%ymm1,%%ymm3,%%ymm0\n vpmaddubsw %%ymm1,%%ymm4,%%ymm1\n vpaddw %%ymm7,%%ymm1,%%ymm7\n vpmaddubsw %%ymm2,%%ymm4,%%ymm1\n vpaddw %%ymm6,%%ymm0,%%ymm6\n vpmaddubsw %%ymm2,%%ymm3,%%ymm0\n"
            "vpbroadcastd 12(%[y2]),%%ymm2\n vpaddw %%ymm9,%%ymm1,%%ymm9\n vpmaddubsw %%ymm2,%%ymm4,%%ymm1\n vpaddw %%ymm8,%%ymm0,%%ymm8\n vpmaddubsw %%ymm2,%%ymm3,%%ymm0\n"
            "vpbroadcastd 12(%[y3]),%%ymm2\n vpaddw %%ymm10,%%ymm0,%%ymm10\n vpaddw %%ymm11,%%ymm1,%%ymm11\n"
            "vpmaddubsw %%ymm2,%%ymm3,%%ymm0\n vpmaddubsw %%ymm2,%%ymm4,%%ymm1\n vpaddw %%ymm12,%%ymm0,%%ymm12\n vpaddw %%ymm5,%%ymm1,%%ymm5\n"
            "vpbroadcastd 16(%[y1]),%%ymm2\n vpbroadcastd 16(%[y0]),%%ymm1\n vmovdqu 256(%[w]),%%ymm3\n vmovdqu 288(%[w]),%%ymm4\n"
            "vpmaddubsw %%ymm1,%%ymm3,%%ymm0\n vpmaddubsw %%ymm1,%%ymm4,%%ymm1\n vpaddw %%ymm7,%%ymm1,%%ymm7\n vpmaddubsw %%ymm2,%%ymm4,%%ymm1\n vpaddw %%ymm6,%%ymm0,%%ymm6\n vpmaddubsw %%ymm2,%%ymm3,%%ymm0\n"
            "vpbroadcastd 16(%[y2]),%%ymm2\n vpaddw %%ymm9,%%ymm1,%%ymm9\n vpmaddubsw %%ymm2,%%ymm4,%%ymm1\n vpaddw %%ymm8,%%ymm0,%%ymm8\n vpmaddubsw %%ymm2,%%ymm3,%%ymm0\n"
            "vpbroadcastd 16(%[y3]),%%ymm2\n vpaddw %%ymm10,%%ymm0,%%ymm10\n vpaddw %%ymm11,%%ymm1,%%ymm11\n"
            "vpmaddubsw %%ymm2,%%ymm3,%%ymm0\n vpmaddubsw %%ymm2,%%ymm4,%%ymm1\n vpaddw %%ymm12,%%ymm0,%%ymm12\n vpaddw %%ymm5,%%ymm1,%%ymm5\n"
            "vpbroadcastd 20(%[y1]),%%ymm2\n vpbroadcastd 20(%[y0]),%%ymm1\n vmovdqu 320(%[w]),%%ymm3\n vmovdqu 352(%[w]),%%ymm4\n"
            "vpmaddubsw %%ymm1,%%ymm3,%%ymm0\n vpmaddubsw %%ymm1,%%ymm4,%%ymm1\n vpaddw %%ymm7,%%ymm1,%%ymm7\n vpmaddubsw %%ymm2,%%ymm4,%%ymm1\n vpaddw %%ymm6,%%ymm0,%%ymm6\n vpmaddubsw %%ymm2,%%ymm3,%%ymm0\n"
            "vpbroadcastd 20(%[y2]),%%ymm2\n vpaddw %%ymm9,%%ymm1,%%ymm9\n vpmaddubsw %%ymm2,%%ymm4,%%ymm1\n vpaddw %%ymm8,%%ymm0,%%ymm8\n vpmaddubsw %%ymm2,%%ymm3,%%ymm0\n"
            "vpbroadcastd 20(%[y3]),%%ymm2\n vpaddw %%ymm10,%%ymm0,%%ymm10\n vpaddw %%ymm11,%%ymm1,%%ymm11\n"
            "vpmaddubsw %%ymm2,%%ymm3,%%ymm0\n vpmaddubsw %%ymm2,%%ymm4,%%ymm1\n vpaddw %%ymm12,%%ymm0,%%ymm12\n vpaddw %%ymm5,%%ymm1,%%ymm5\n"
            "vpbroadcastd 24(%[y1]),%%ymm2\n vpbroadcastd 24(%[y0]),%%ymm1\n vmovdqu 384(%[w]),%%ymm3\n vmovdqu 416(%[w]),%%ymm4\n"
            "vpmaddubsw %%ymm1,%%ymm3,%%ymm0\n vpmaddubsw %%ymm1,%%ymm4,%%ymm1\n vpaddw %%ymm7,%%ymm1,%%ymm7\n vpmaddubsw %%ymm2,%%ymm4,%%ymm1\n vpaddw %%ymm6,%%ymm0,%%ymm6\n vpmaddubsw %%ymm2,%%ymm3,%%ymm0\n"
            "vpbroadcastd 24(%[y2]),%%ymm2\n vpaddw %%ymm9,%%ymm1,%%ymm9\n vpmaddubsw %%ymm2,%%ymm4,%%ymm1\n vpaddw %%ymm8,%%ymm0,%%ymm8\n vpmaddubsw %%ymm2,%%ymm3,%%ymm0\n"
            "vpbroadcastd 24(%[y3]),%%ymm2\n vpaddw %%ymm10,%%ymm0,%%ymm10\n vpaddw %%ymm11,%%ymm1,%%ymm11\n"
            "vpmaddubsw %%ymm2,%%ymm3,%%ymm0\n vpmaddubsw %%ymm2,%%ymm4,%%ymm1\n vpaddw %%ymm12,%%ymm0,%%ymm12\n vpaddw %%ymm5,%%ymm1,%%ymm5\n"
            "vpbroadcastd 28(%[y1]),%%ymm2\n vpbroadcastd 28(%[y0]),%%ymm1\n vmovdqu 448(%[w]),%%ymm3\n vmovdqu 480(%[w]),%%ymm4\n"
            "vpmaddubsw %%ymm1,%%ymm3,%%ymm0\n vpmaddubsw %%ymm1,%%ymm4,%%ymm1\n vpaddw %%ymm7,%%ymm1,%%ymm7\n vpmaddubsw %%ymm2,%%ymm4,%%ymm1\n vpaddw %%ymm6,%%ymm0,%%ymm6\n vpmaddubsw %%ymm2,%%ymm3,%%ymm0\n"
            "vpbroadcastd 28(%[y2]),%%ymm2\n vpaddw %%ymm9,%%ymm1,%%ymm9\n vpmaddubsw %%ymm2,%%ymm4,%%ymm1\n vpaddw %%ymm8,%%ymm0,%%ymm8\n vpmaddubsw %%ymm2,%%ymm3,%%ymm0\n"
            "vpbroadcastd 28(%[y3]),%%ymm2\n vpaddw %%ymm10,%%ymm0,%%ymm10\n vpaddw %%ymm11,%%ymm1,%%ymm11\n"
            "vpmaddubsw %%ymm2,%%ymm3,%%ymm0\n vpmaddubsw %%ymm2,%%ymm4,%%ymm1\n vpaddw %%ymm12,%%ymm0,%%ymm12\n vpaddw %%ymm5,%%ymm1,%%ymm5\n"
            : [i] "+r"(i), "=x"(s0), "=x"(s1), "=x"(s2), "=x"(s3), "=x"(s4), "=x"(s5), "=x"(s6), "=x"(s7)
            : [w] "r"(w), [y0] "r"(y0), [y1] "r"(y1), [y2] "r"(y2), [y3] "r"(y3) : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "memory", "cc");
        const __m256i S[4][2] = { { s0, s1 }, { s2, s3 }, { s4, s5 }, { s6, s7 } };
        for (int j = 0; j < 4; j++) {
            const __m256 d = _mm256_set1_ps(a[j][c].d);
            for (int h = 0; h < 2; h++) f[j][h] = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_castsi256_ps(_mm256_add_epi32(_mm256_madd_epi16(S[j][h], ones), _mm256_set1_epi32(a[j][c].start[0]))), _mm256_set1_ps(SUM_BIAS)), d, f[j][h]);
        }
    }
    for (int j = 0; j < 4; j++) for (int h = 0; h < 2; h++) _mm256_store_ps(o + ROWS*j + 8*h, _mm256_fmadd_ps(f[j][h], D[h], _mm256_load_ps(o + ROWS*j + 8*h)));
}
#endif
int main() {
    alignas(64) static __m256i W[4][8][2]; alignas(64) static act_chunk A[4][64]; alignas(64) static float o[4*16]; __m256 D[2] = { _mm256_set1_ps(1e-9f), _mm256_set1_ps(1e-9f) };
    for (size_t i = 0; i < sizeof W; i++) ((uint8_t *) W)[i] = i*7 % 9;
    for (auto & x : A) for (auto & y : x) { memset(&y, 3, sizeof y); y.d = 1e-3f; y.start[0] = SUM_BIAS_BITS; }
    const act_chunk * act[4] = { A[0], A[1], A[2], A[3] };
    const double f = hz();
    typedef void (*fn)(const __m256i (*)[8][2], const act_chunk * const *, int64_t, int, int, const __m256 *, float *);
    struct { const char * n; fn f; } F[] = { { "kernel <4, 8>", digit_tile2<4, 8, false> }, { "kernel <4, 4>", digit_tile2<4, 4, false> }, 
#if !defined(_MSC_VER) || defined(__clang__)
        { "by hand, loop", hand_loop }, { "by hand, flat", hand_flat }
#endif
    };
    for (int r = 0; r < 2; r++) for (auto & x : F) {
        double best = 1e9;
        for (int k = 0; k < 30; k++) { const auto t0 = std::chrono::steady_clock::now(); for (int i = 0; i < 20000; i++) x.f(W, act, i & 15, 0, 4, D, o); best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()); }
        printf("%-16s %6.2f ns, %6.1f cycles a chunk\n", x.n, best*1e9/80000, best*f/80000); memset(o, 0, sizeof o);
    }
}
