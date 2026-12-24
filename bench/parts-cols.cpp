// The inner loop of a product A[M x K] * B[K x N] that keeps its sums in registers, RM rows of A by RN vectors of a row
// of B, in fixed forms. The multiply-adds are written with their operands in place, so no compiler turns the factors
// round. A build with -DBENCH_PARTS=cols compiles this file into the CPU backend. aarch64 only.
//
//   form lane: a register holds four values of a row of A, used one lane after the other; a vector of B is loaded right
//              before its RM uses, as the first factor (Vn)
//   form one:  the RN vectors of a row of B first, then a value of each row of A in lane 0 of a register of its own,
//              loaded right before its RN uses, as the second factor (Vm)
//   form dup:  the same, but the load copies the value into all lanes
//
// Two shapes, as attention over 64 cells has them, everything in the first level cache: 60 rows by K = 72 and up to 64
// columns (scores), 60 rows by K = 64 and up to 72 columns (sums).
//
// Printed: cycles for 24 multiply-adds of four values. Two of them a cycle make 12.0, four make 6.0.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

void bench_parts(const char * label);

#if defined(__aarch64__) && defined(__ARM_NEON)

#include <arm_neon.h>

#if defined(__clang__)
#define COLS_UNROLL _Pragma("clang loop unroll(full)")
#else
#define COLS_UNROLL _Pragma("GCC unroll 16")
#endif

namespace {

enum { LANE, ONE, DUP };

double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// nanoseconds of a cycle, by a chain of additions
double cycle_ns() {
    double best = 1e9;
    for (int r = 0; r < 9; r++) {
        uint64_t x = 1;
        uint64_t n = 200000;
        const double t0 = now();
        __asm__ volatile(
            "1:\n\t"
            "add %0, %0, #1\n\tadd %0, %0, #1\n\tadd %0, %0, #1\n\tadd %0, %0, #1\n\tadd %0, %0, #1\n\t"
            "add %0, %0, #1\n\tadd %0, %0, #1\n\tadd %0, %0, #1\n\tadd %0, %0, #1\n\tadd %0, %0, #1\n\t"
            "subs %1, %1, #1\n\t"
            "b.ne 1b\n\t"
            : "+r"(x), "+r"(n) : : "cc");
        best = std::min(best, (now() - t0)*1e9/(200000*10));
    }
    return best;
}

template <int L>
inline void fma_lane(float32x4_t & acc, float32x4_t b, float32x4_t a) {
    __asm__("fmla %0.4s, %1.4s, %2.s[%3]" : "+w"(acc) : "w"(b), "w"(a), "i"(L));
}
inline void fma_all(float32x4_t & acc, float32x4_t b, float32x4_t a) {
    __asm__("fmla %0.4s, %1.4s, %2.4s" : "+w"(acc) : "w"(b), "w"(a));
}
inline float32x4_t load_one(const float * p) {
    float32x4_t a;
    __asm__("ldr %s0, %1" : "=w"(a) : "m"(*p));
    return a;
}

template <int FORM, int RM, int RN>
__attribute__((noinline)) void kernel(float * const * C, const float * const * A, const float * B, int64_t stride, int K, int64_t j) {
    float32x4_t acc[RM][RN];
    COLS_UNROLL
    for (int i = 0; i < RM; i++) {
        COLS_UNROLL
        for (int r = 0; r < RN; r++) {
            acc[i][r] = vdupq_n_f32(0.0f);
        }
    }
    B += j;
    if constexpr (FORM == LANE) {
        for (int k = 0; k < K; k += 4) {
            float32x4_t a[RM];
            COLS_UNROLL
            for (int i = 0; i < RM; i++) {
                a[i] = vld1q_f32(A[i] + k);
            }
            #define COLS_STEP(l) \
                COLS_UNROLL \
                for (int r = 0; r < RN; r++) { \
                    const float32x4_t b = vld1q_f32(B + (k + l)*stride + 4*r); \
                    COLS_UNROLL \
                    for (int i = 0; i < RM; i++) { \
                        fma_lane<l>(acc[i][r], b, a[i]); \
                    } \
                }
            COLS_STEP(0)
            COLS_STEP(1)
            COLS_STEP(2)
            COLS_STEP(3)
            #undef COLS_STEP
        }
    } else {
        for (int k = 0; k < K; k++) {
            float32x4_t b[RN];
            COLS_UNROLL
            for (int r = 0; r < RN; r++) {
                b[r] = vld1q_f32(B + k*stride + 4*r);
            }
            COLS_UNROLL
            for (int i = 0; i < RM; i++) {
                const float32x4_t a = FORM == ONE ? load_one(A[i] + k) : vld1q_dup_f32(A[i] + k);
                COLS_UNROLL
                for (int r = 0; r < RN; r++) {
                    if (FORM == ONE) {
                        fma_lane<0>(acc[i][r], b[r], a);
                    } else {
                        fma_all(acc[i][r], b[r], a);
                    }
                }
            }
        }
    }
    COLS_UNROLL
    for (int i = 0; i < RM; i++) {
        COLS_UNROLL
        for (int r = 0; r < RN; r++) {
            vst1q_f32(C[i] + j + 4*r, acc[i][r]);
        }
    }
}

const int M = 60;

struct place {
    float * a, * b, * c;
};

// cycles for 24 multiply-adds; the sums' own total comes back for the comparison of the forms
template <int FORM, int RM, int RN>
double run(const place & p, double ns, int K, int N, int64_t stride, double & total) {
    const float * A[M];
    float       * C[M];
    for (int i = 0; i < M; i++) {
        A[i] = p.a + i*88;
        C[i] = p.c + i*88;
    }
    const int nv = N/(4*RN)*RN, m = M/RM*RM;
    double best = 1e18;
    for (int r = 0; r < 60; r++) {
        const double t0 = now();
        for (int n = 0; n < 10; n++) {
            for (int i = 0; i < m; i += RM) {
                for (int v = 0; v < nv; v += RN) {
                    kernel<FORM, RM, RN>(C + i, A + i, p.b, stride, K, 4*v);
                }
            }
        }
        best = std::min(best, (now() - t0)/10);
    }
    total = 0.0;
    for (int i = 0; i < 24; i++) {
        for (int j = 0; j < 48; j++) {
            total += C[i][j];
        }
    }
    return best*1e9/ns/((double) m*nv*K)*24;
}

template <int RM, int RN>
void shape(const char * label, const place & p, double ns) {
    double t[3], cycles[2][3];
    int    other = 0;
    for (int s = 0; s < 2; s++) {
        const int K = s ? 64 : 72, N = s ? 72 : 64, stride = s ? 88 : 64;
        cycles[s][LANE] = run<LANE, RM, RN>(p, ns, K, N, stride, t[LANE]);
        cycles[s][ONE]  = run<ONE,  RM, RN>(p, ns, K, N, stride, t[ONE]);
        cycles[s][DUP]  = run<DUP,  RM, RN>(p, ns, K, N, stride, t[DUP]);
        other += (t[LANE] != t[ONE]) + (t[LANE] != t[DUP]);
    }
    printf("PART %s %d rows by %d vectors | scores lane %5.2f one %5.2f dup %5.2f | sums lane %5.2f one %5.2f dup %5.2f | other results %d\n",
           label, RM, RN, cycles[0][LANE], cycles[0][ONE], cycles[0][DUP], cycles[1][LANE], cycles[1][ONE], cycles[1][DUP], other);
    fflush(stdout);
}

} // namespace

void bench_parts(const char * label) {
    // 60 rows of 88 values, and 72 rows of 88
    float * m = (float *) aligned_alloc(4096, 1 << 17);
    for (int i = 0; i < (1 << 15); i++) {
        m[i] = 1e-3f*(float) (i*37 % 97 - 48);
    }
    const place  p  = { m, m + 8192, m + 16384 + 64 };
    const double ns = cycle_ns();
    printf("PART %s clock %.3f GHz; cycles for 24 multiply-adds of four values\n", label, 1.0/ns);
    shape<6, 4>(label, p, ns);
    shape<5, 5>(label, p, ns);
    shape<4, 6>(label, p, ns);
    shape<5, 4>(label, p, ns);
    shape<4, 4>(label, p, ns);
    shape<8, 3>(label, p, ns);
    shape<6, 2>(label, p, ns);
    free(m);
}

#else

void bench_parts(const char * label) {
    printf("SKIP %s parts: no aarch64\n", label);
}

#endif
