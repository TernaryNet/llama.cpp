// ztile.cpp: cycles a step of a full tile of the float driver (ztile.s), the columns on a cache line (0) and 16 bytes past one (16), where the plan's work buffer puts them
#include <algorithm>
#include <cpuid.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#define S extern "C" void __attribute__((sysv_abi))
S z_bf16_old(const char *, size_t, const char *, size_t, int64_t, const float *, float *); S z_bf16_new(const char *, size_t, const char *, size_t, int64_t, const float *, float *);
S z_f32_old (const char *, size_t, const char *, size_t, int64_t, const float *, float *); S z_f32_new (const char *, size_t, const char *, size_t, int64_t, const float *, float *);
S a_f32_old (const char *, size_t, const char *, size_t, int64_t, const float *, float *); S a_f32_new (const char *, size_t, const char *, size_t, int64_t, const float *, float *);
typedef void (__attribute__((sysv_abi)) * fn)(const char *, size_t, const char *, size_t, int64_t, const float *, float *);
static double hz() {
    const auto t0 = std::chrono::steady_clock::now(); uint64_t x = 3; const long N = 24000000;
    for (long i = 0; i < N/8; i++) __asm__ volatile("imul %0,%0\nimul %0,%0\nimul %0,%0\nimul %0,%0\nimul %0,%0\nimul %0,%0\nimul %0,%0\nimul %0,%0\n" : "+r"(x));
    return 3.0*N/std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
alignas(4096) static char rows[4*4096 + 4096], cols[6*4096 + 4096];
alignas(64) static float o1[6*4*16], o2[6*4*16];
// AVX2, AVX-512F, AVX512_BF16 (and the system keeps the registers)
static bool can(int what) {
    unsigned a, b, c, d, lo, hi;
    if (!__get_cpuid_count(1, 0, &a, &b, &c, &d) || !(c & (1u << 27))) { return false; }
    __asm__("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    __get_cpuid_count(7, 0, &a, &b, &c, &d);
    if (what == 0) { return (b >> 5 & 1) && (lo & 6) == 6; }
    if (!(b >> 16 & 1) || (lo & 0xe6) != 0xe6) { return false; }
    if (what == 1) { return true; }
    __get_cpuid_count(7, 1, &a, &b, &c, &d);
    return a >> 5 & 1;
}
int main() {
    struct { const char * n; fn a, b; int step, prod; bool can; bool bf; } F[] = {
        { "Zen 4, BF16, 4 x 6", z_bf16_old, z_bf16_new, 64, 24, can(2), true },
        { "Zen 4, F32,  4 x 6", z_f32_old,  z_f32_new,  64, 24, can(1), false },
        { "Zen 3, F32,  4 x 3", a_f32_old,  a_f32_new,  32, 12, can(0), false },
    };
    int bad = 0;
    for (auto & f : F) {
        if (!f.can) { continue; }
        for (size_t i = 0; i < sizeof rows/4; i++) { ((float *) rows)[i] = (float) ((int) (i*2654435761u >> 20) - 2048)*1e-3f; }
        for (size_t i = 0; i < sizeof cols/4; i++) { ((float *) cols)[i] = (float) ((int) (i*1597334677u >> 20) - 2048)*1e-3f; }
        if (f.bf) { for (size_t i = 0; i < sizeof rows/2; i++) { ((uint16_t *) rows)[i] = (uint16_t) (0x3f00 + (i*40503u >> 9 & 0x80ff)); } for (size_t i = 0; i < sizeof cols/2; i++) { ((uint16_t *) cols)[i] = (uint16_t) (0x3e80 + (i*30011u >> 9 & 0x80ff)); } }
        const int bytes = 3072, steps = bytes/f.step;
        const int64_t n = bytes/(f.bf ? 2 : 4);
        for (int at : { 0, 16, 32 }) {
            double best[2] = { 1e9, 1e9 };
            // rows 2304 bytes apart as the encoder's are would overlap here: 3072 and whole lines
            for (int r = 0; r < 12; r++) for (int w = 0; w < 2; w++) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 3000; i++) { (w ? f.b : f.a)(rows, 3072, cols + at, 3072 + 64, n, nullptr, w ? o2 : o1); }
                best[w] = std::min(best[w], std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()*hz()/3000/steps);
            }
            if (memcmp(o1, o2, sizeof o1)) { printf("!! other sums\n"); bad = 1; }
            printf("%s, columns %2d past a line: old %5.1f new %5.1f cycles a step (%d products) %.3f\n", f.n, at, best[0], best[1], f.prod, best[1]/best[0]);
        }
    }
    return bad;
}
