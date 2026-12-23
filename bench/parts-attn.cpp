// The pieces of the attention's row kernels alone, everything in the first cache: the time of a piece over the least
// time the core could take for its multiply-adds (1.00: the core's best rate, measured with nothing else in the loop).
// A build with -DBENCH_PARTS=attn compiles this file into the CPU backend, with the simd-gemm.h of its tree.
#include "ggml-impl.h"
#include "ggml-cpu-impl.h"
#include "ggml-cpu.h"
#include "simd-mappings.h"
#include "vec.h"
#include "simd-gemm.h"
// the scores' maximum and exponentials, as in ops.cpp
#include "parts-attn-math.inc"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

void bench_parts(const char * label);

#if !defined(SIMD_GEMM_ROWS)

void bench_parts(const char * label) {
    printf("SKIP %s parts: a tree without the row kernels\n", label);
}

#else

template <class F>
static double parts_ns(F && f, int n) {
    double best = 1e18;
    for (int p = 0; p < 40; p++) {
        const auto a = std::chrono::steady_clock::now();
        for (int i = 0; i < n; i++) {
            f();
        }
        best = std::min(best, std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - a).count()/n);
    }
    return best;
}

#define PARTS_KEEP(x) __asm__ volatile("" : : "m"(x) : "memory")

void bench_parts(const char * label) {
    static constexpr int EPR = GEMM_F32_EPR;
    // the best the core does: 20 sums, nothing else in the loop
    static constexpr int NP = 20;
    alignas(64) float x0[16], y0[16], out[NP][16];
    for (int i = 0; i < 16; i++) {
        x0[i] = 1.0f + i*1e-7f;
        y0[i] = 1e-9f*i;
    }
    for (int i = 0; i < NP; i++) {
        for (int j = 0; j < 16; j++) {
            out[i][j] = 0.001f*(i*16 + j);
        }
    }
    const double peak = parts_ns([&] {
        PARTS_KEEP(x0); PARTS_KEEP(y0); PARTS_KEEP(out);
        const GEMM_F32_VEC x = GEMM_F32_VEC_LOAD(x0), y = GEMM_F32_VEC_LOAD(y0);
        // start values from memory: equal ones would let the compiler keep a single sum
        GEMM_F32_VEC s[NP];
        _Pragma("GCC unroll 20")
        for (int i = 0; i < NP; i++) { s[i] = GEMM_F32_VEC_LOAD(out[i]); }
        for (int k = 0; k < 1000; k++) {
            _Pragma("GCC unroll 20")
            for (int i = 0; i < NP; i++) { s[i] = GEMM_F32_VEC_FMA(s[i], x, y); }
        }
        _Pragma("GCC unroll 20")
        for (int i = 0; i < NP; i++) { GEMM_F32_VEC_STORE(out[i], s[i]); }
        PARTS_KEEP(out);
    }, 20)/(1000.0*NP);
    printf("PART %s ns a multiply-add of %d values at best %.4f\n", label, EPR, peak);

    alignas(64) static float A[8][512], C[8][1024], F[80][512];
    alignas(64) static ggml_fp16_t H[80][512];
    for (int r = 0; r < 80; r++) {
        for (int i = 0; i < 512; i++) {
            F[r][i] = ((r*7 + i*13) % 101 - 50)*0.01f;
            H[r][i] = ggml_fp32_to_fp16(F[r][i]);
        }
    }
    for (int r = 0; r < 8; r++) {
        for (int i = 0; i < 512; i++) {
            A[r][i] = ((r*5 + i*11) % 97 - 48)*0.001f;
            C[r][i] = 0.0f;
        }
    }
    float * c[8];
    const float * a[8];
    const void * bf[80], * bh[80];
    for (int r = 0; r < 8; r++) { c[r] = C[r]; a[r] = A[r]; }
    for (int r = 0; r < 80; r++) { bf[r] = F[r]; bh[r] = H[r]; }

    auto line = [&](const char * what, double t, double fma) {
        printf("PART %s %-60s %8.3f\n", label, what, t/(fma*peak));
        fflush(stdout);
    };
    char s[128];
    for (const int D : { 128, 256 }) {
        for (const int M : { 4, 3, 2, 1 }) {
            for (const int f16 : { 0, 1 }) {
                // rows of K or V: 16 KB
                const int N = D == 256 ? 16 : 32;
                double t = parts_ns([&] { simd_gemm_rows_dot(c, a, f16 ? bh : bf, nullptr, 0, f16 != 0, M, D, N); PARTS_KEEP(C); }, 200);
                snprintf(s, sizeof(s), "scores: %d rows of q x %d of K, D = %d, %s", M, N, D, f16 ? "F16" : "F32");
                line(s, t, (double) M*N*D/EPR);
                t = parts_ns([&] { simd_gemm_rows_add(c, a, f16 ? bh : bf, nullptr, 0, false, f16 != 0, M, N, D); PARTS_KEEP(C); }, 200);
                snprintf(s, sizeof(s), "sums:   %d rows of q x %d of V, D = %d, %s", M, N, D, f16 ? "F16" : "F32");
                line(s, t, (double) M*N*D/EPR);
            }
        }
    }
    // 64 rows of scores
    alignas(64) static float X[64][80];
    const double t = parts_ns([&] {
        float z = 0.0f;
        for (int r = 0; r < 64; r++) {
            memcpy(X[r], F[r], 64*sizeof(float));
            const float m = ggml_fa_scale_max(X[r], 64, 0.1f);
            z += ggml_fa_exp(X[r], m);
        }
        PARTS_KEEP(z); PARTS_KEEP(X);
    }, 20)/64;
    line("maximum and exponentials of 64 scores, a vector of scores", t, 64.0/EPR);
}

#endif
