// What the order of the two factors of a multiply-accumulate instruction and the start address of the loop cost: the inner
// loop of a tile of four rows by six columns as the compilers write it, in fixed forms. The loops are written out in
// assembly, so the compiler does not change them. A build with -DBENCH_PARTS=fmla compiles this file into the CPU
// backend. aarch64 only.
//
//   form late:   four rows at the top of the loop, a column right before its four instructions (GCC 15)
//   form top:    the same with the address steps in between (clang 21)
//   form rows:   six columns at the top of the loop, a row right before its six instructions
//   order m:     the value loaded last is the second factor (Vm); order n: it is the first factor (Vn)
//   data:        L1 = everything in the first level cache; cf = a matrix by a matrix with the rows moving on inside, the
//                columns staying; rf = the columns moving on inside; 0 / 1 = the two matrices at the same offset in a
//                page or half a page apart
//
// Printed: cycles for one pass of the loop, 24 instructions of one kind. Two of them a cycle make 12.0, four make 6.0.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

void bench_parts(const char * label);

#if defined(__aarch64__) && defined(__ARM_NEON)

#include <arm_neon.h>

namespace {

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

#define CLOBBERS                                                                                                       \
    "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",         \
    "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "cc",       \
    "memory"

// the sums: v0 - v7 and v16 - v31, column by column
#define CLEAR                                                                                                          \
    "movi v0.16b, #0\n\tmovi v1.16b, #0\n\tmovi v2.16b, #0\n\tmovi v3.16b, #0\n\t"                                       \
    "movi v4.16b, #0\n\tmovi v5.16b, #0\n\tmovi v6.16b, #0\n\tmovi v7.16b, #0\n\t"                                       \
    "movi v16.16b, #0\n\tmovi v17.16b, #0\n\tmovi v18.16b, #0\n\tmovi v19.16b, #0\n\t"                                   \
    "movi v20.16b, #0\n\tmovi v21.16b, #0\n\tmovi v22.16b, #0\n\tmovi v23.16b, #0\n\t"                                   \
    "movi v24.16b, #0\n\tmovi v25.16b, #0\n\tmovi v26.16b, #0\n\tmovi v27.16b, #0\n\t"                                   \
    "movi v28.16b, #0\n\tmovi v29.16b, #0\n\tmovi v30.16b, #0\n\tmovi v31.16b, #0\n\t"
#define KEEP                                                                                                           \
    "stp q0, q1, [%[s]]\n\tstp q2, q3, [%[s], #32]\n\tstp q4, q5, [%[s], #64]\n\tstp q6, q7, [%[s], #96]\n\t"            \
    "stp q16, q17, [%[s], #128]\n\tstp q18, q19, [%[s], #160]\n\tstp q20, q21, [%[s], #192]\n\t"                         \
    "stp q22, q23, [%[s], #224]\n\tstp q24, q25, [%[s], #256]\n\tstp q26, q27, [%[s], #288]\n\t"                         \
    "stp q28, q29, [%[s], #320]\n\tstp q30, q31, [%[s], #352]\n\t"
// the loop starts PAD instructions after a multiple of 64 bytes
#define START ".p2align 6\n\t.rept %c[pad]\n\tnop\n\t.endr\n\t1:\n\t"

// one instruction: sum d, row register r, column register c; M_: the column is the second factor, N_: the first
#define M_(op, t, d, r, c) op " v" #d ".4s, v" #r "." t ", v" #c "." t "\n\t"
#define N_(op, t, d, r, c) op " v" #d ".4s, v" #c "." t ", v" #r "." t "\n\t"

typedef void (*loop_t)(const uint8_t * a, size_t as, const uint8_t * b, size_t bs, size_t bytes, float * s);

#define FOUR(I, op, t, d0, d1, d2, d3) I(op, t, d0, 15, 11) I(op, t, d1, 14, 11) I(op, t, d2, 13, 11) I(op, t, d3, 12, 11)

#define LATE(NAME, I, op, t)                                                                                           \
    template <int PAD> void NAME(const uint8_t * a, size_t as, const uint8_t * b, size_t bs, size_t bytes, float * s) { \
        size_t i = 0;                                                                                                  \
        __asm__ volatile(                                                                                              \
            CLEAR START                                                                                                \
            "ldr q15, [%[a0], %[i]]\n\tldr q14, [%[a1], %[i]]\n\tldr q13, [%[a2], %[i]]\n\tldr q12, [%[a3], %[i]]\n\t"   \
            "ldr q11, [%[b0], %[i]]\n\t" FOUR(I, op, t, 0, 1, 2, 3)                                                     \
            "ldr q11, [%[b1], %[i]]\n\t" FOUR(I, op, t, 4, 5, 6, 7)                                                     \
            "ldr q11, [%[b2], %[i]]\n\t" FOUR(I, op, t, 16, 17, 18, 19)                                                 \
            "ldr q11, [%[b3], %[i]]\n\t" FOUR(I, op, t, 20, 21, 22, 23)                                                 \
            "ldr q11, [%[b4], %[i]]\n\t" FOUR(I, op, t, 24, 25, 26, 27)                                                 \
            "ldr q11, [%[b5], %[i]]\n\tadd %[i], %[i], #16\n\t" FOUR(I, op, t, 28, 29, 30, 31)                          \
            "cmp %[i], %[e]\n\tb.ne 1b\n\t" KEEP                                                                       \
            : [i] "+r"(i)                                                                                              \
            : [a0] "r"(a), [a1] "r"(a + as), [a2] "r"(a + 2*as), [a3] "r"(a + 3*as), [b0] "r"(b), [b1] "r"(b + bs),     \
              [b2] "r"(b + 2*bs), [b3] "r"(b + 3*bs), [b4] "r"(b + 4*bs), [b5] "r"(b + 5*bs), [e] "r"(bytes),           \
              [s] "r"(s), [pad] "i"(PAD)                                                                               \
            : CLOBBERS);                                                                                               \
    }

#define TOP(NAME, I, op, t)                                                                                            \
    template <int PAD> void NAME(const uint8_t * a, size_t as, const uint8_t * b, size_t bs, size_t bytes, float * s) { \
        size_t k = 0;                                                                                                  \
        const uint8_t * p;                                                                                             \
        __asm__ volatile(                                                                                              \
            CLEAR START                                                                                                \
            "ldr q14, [%[a], %[a1]]\n\tldr q13, [%[a], %[a2]]\n\tldr q11, [%[b]]\n\tldr q12, [%[a], %[a3]]\n\t"          \
            "ldr q15, [%[a]], #16\n\tadd %[p], %[b], %[bs]\n\tadd %[k], %[k], #16\n\tadd %[b], %[b], #16\n\t"            \
            "cmp %[k], %[e]\n\t" FOUR(I, op, t, 0, 1, 2, 3)                                                             \
            "ldr q11, [%[p]]\n\tadd %[p], %[p], %[bs]\n\t" FOUR(I, op, t, 4, 5, 6, 7)                                   \
            "ldr q11, [%[p]]\n\tadd %[p], %[p], %[bs]\n\t" FOUR(I, op, t, 16, 17, 18, 19)                               \
            "ldr q11, [%[p]]\n\tadd %[p], %[p], %[bs]\n\t" FOUR(I, op, t, 20, 21, 22, 23)                               \
            "ldr q11, [%[p]]\n\t" FOUR(I, op, t, 24, 25, 26, 27)                                                        \
            "ldr q11, [%[p], %[bs]]\n\t" FOUR(I, op, t, 28, 29, 30, 31)                                                 \
            "b.ne 1b\n\t" KEEP                                                                                         \
            : [k] "+r"(k), [a] "+r"(a), [b] "+r"(b), [p] "=&r"(p)                                                       \
            : [a1] "r"(as), [a2] "r"(2*as), [a3] "r"(3*as), [bs] "r"(bs), [e] "r"(bytes), [s] "r"(s), [pad] "i"(PAD)     \
            : CLOBBERS);                                                                                               \
    }

// a row's six instructions: the sums of row r are the registers r of each column's four; the row is in v14
#define SIX(I, op, t, d0, d1, d2, d3, d4, d5)                                                                          \
    I(op, t, d0, 8, 14) I(op, t, d1, 9, 14) I(op, t, d2, 10, 14) I(op, t, d3, 11, 14) I(op, t, d4, 12, 14)               \
    I(op, t, d5, 13, 14)

#define ROWS(NAME, I, op, t)                                                                                           \
    template <int PAD> void NAME(const uint8_t * a, size_t as, const uint8_t * b, size_t bs, size_t bytes, float * s) { \
        size_t i = 0;                                                                                                  \
        __asm__ volatile(                                                                                              \
            CLEAR START                                                                                                \
            "ldr q8, [%[b0], %[i]]\n\tldr q9, [%[b1], %[i]]\n\tldr q10, [%[b2], %[i]]\n\tldr q11, [%[b3], %[i]]\n\t"     \
            "ldr q12, [%[b4], %[i]]\n\tldr q13, [%[b5], %[i]]\n\t"                                                      \
            "ldr q14, [%[a0], %[i]]\n\t" SIX(I, op, t, 0, 4, 16, 20, 24, 28)                                            \
            "ldr q14, [%[a1], %[i]]\n\t" SIX(I, op, t, 1, 5, 17, 21, 25, 29)                                            \
            "ldr q14, [%[a2], %[i]]\n\t" SIX(I, op, t, 2, 6, 18, 22, 26, 30)                                            \
            "ldr q14, [%[a3], %[i]]\n\tadd %[i], %[i], #16\n\t" SIX(I, op, t, 3, 7, 19, 23, 27, 31)                     \
            "cmp %[i], %[e]\n\tb.ne 1b\n\t" KEEP                                                                       \
            : [i] "+r"(i)                                                                                              \
            : [a0] "r"(a), [a1] "r"(a + as), [a2] "r"(a + 2*as), [a3] "r"(a + 3*as), [b0] "r"(b), [b1] "r"(b + bs),     \
              [b2] "r"(b + 2*bs), [b3] "r"(b + 3*bs), [b4] "r"(b + 4*bs), [b5] "r"(b + 5*bs), [e] "r"(bytes),           \
              [s] "r"(s), [pad] "i"(PAD)                                                                               \
            : CLOBBERS);                                                                                               \
    }

#define ALL_FORMS(N, op, t)                                                                                            \
    LATE(N##_late_m, M_, op, t) LATE(N##_late_n, N_, op, t) TOP(N##_top_m, M_, op, t) TOP(N##_top_n, N_, op, t)          \
    ROWS(N##_rows_m, M_, op, t) ROWS(N##_rows_n, N_, op, t)

ALL_FORMS(fmla, "fmla", "4s")
#if defined(__ARM_FEATURE_DOTPROD)
ALL_FORMS(sdot, "sdot", "16b")
#endif
#if defined(__ARM_FEATURE_MATMUL_INT8)
ALL_FORMS(smmla, "smmla", "16b")
#endif
#if defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
ALL_FORMS(bfdot, "bfdot", "8h")
#endif

constexpr int PADS[] = { 0, 2, 4, 6, 8, 10, 12, 14 };

struct loop {
    const char * op;
    const char * form;
    const char * order;
    loop_t at[8];
};

#define AT(f) { f<0>, f<2>, f<4>, f<6>, f<8>, f<10>, f<12>, f<14> }
#define SIX_LOOPS(N)                                                                                                   \
    { #N, "late", "m", AT(N##_late_m) }, { #N, "late", "n", AT(N##_late_n) }, { #N, "top", "m", AT(N##_top_m) },         \
    { #N, "top", "n", AT(N##_top_n) }, { #N, "rows", "m", AT(N##_rows_m) }, { #N, "rows", "n", AT(N##_rows_n) },

const loop LOOPS[] = {
    SIX_LOOPS(fmla)
#if defined(__ARM_FEATURE_DOTPROD)
    SIX_LOOPS(sdot)
#endif
#if defined(__ARM_FEATURE_MATMUL_INT8)
    SIX_LOOPS(smmla)
#endif
#if defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
    SIX_LOOPS(bfdot)
#endif
};

// every form gives the sums of a plain loop: small whole numbers, no rounding
int check(const uint8_t * a, const uint8_t * b, size_t len) {
    int bad = 0;
    std::vector<float> s(24*4);
    for (const loop & l : LOOPS) {
        if (strcmp(l.op, "fmla") != 0) {
            continue;
        }
        for (loop_t f : l.at) {
            f(a, len*4, b, len*4, 256, s.data());
            for (int c = 0; c < 6; c++) {
                for (int r = 0; r < 4; r++) {
                    float want = 0;
                    for (int i = 0; i < 64; i++) {
                        want += ((const float *) a)[r*len + i]*((const float *) b)[c*len + i];
                    }
                    const float * v = &s[(c*4 + r)*4];
                    bad += v[0] + v[1] + v[2] + v[3] != want;
                }
            }
        }
    }
    return bad;
}

}  // namespace

void bench_parts(const char * label) {
    constexpr size_t LEN = 2048;
    constexpr size_t M = 32;
    constexpr size_t N = 66;
    // both matrices at the start of 32 KB; the second one of the offsets moves the columns half a page and some lines on
    const size_t need = (M + N)*LEN*4 + (4 << 15);
    uint8_t * mem = (uint8_t *) malloc(need);
    uint8_t * a = (uint8_t *) (((uintptr_t) mem + 32767) & ~(uintptr_t) 32767);
    uint8_t * b0 = a + M*LEN*4;
    for (size_t i = 0; i < (M + N)*LEN + 8192; i++) {
        ((float *) a)[i] = (float) ((int) (i*7919 % 13) - 6);
    }
    std::vector<float> s(24*4 + 16);
    float * sums = (float *) (((uintptr_t) s.data() + 63) & ~(uintptr_t) 63);
    const double ns = cycle_ns();
    printf("PART %s clock %.3f GHz, wrong sums: %d\n", label, 1.0/ns, check(a, b0, LEN));
    printf("PART %s cycles a pass of 24 instructions; the columns: the loop starts so many bytes after a multiple of 64\n", label);
    printf("PART %s %-6s %-5s %-5s %-4s", label, "op", "form", "order", "data");
    for (int p : PADS) {
        printf(" %6d", p*4);
    }
    printf("\n");
    for (const loop & l : LOOPS) {
        const bool all = strcmp(l.op, "fmla") == 0;
        for (int data = 0; data < (all ? 5 : 1); data++) {
            static const char * NAMES[] = { "L1", "cf0", "rf0", "cf1", "rf1" };
            printf("PART %s %-6s %-5s %-5s %-4s", label, l.op, l.form, l.order, NAMES[data]);
            for (loop_t f : l.at) {
                double best = 1e9;
                const uint8_t * b = b0 + (data >= 3 ? 2048 + 5*64 : 0);
                double passes = 0;
                const double until = now() + 0.004;
                for (int r = 0; r < 5 || now() < until; r++) {
                    const double t0 = now();
                    if (data == 0) {
                        // 10 streams of 2 KB
                        for (int k = 0; k < 64; k++) {
                            f(a, 2048, b, 2048, 2048, sums);
                        }
                        passes = 64*128;
                    } else {
                        const bool rows_first = data == 2 || data == 4;
                        const size_t outer = rows_first ? M/4 : N/6;
                        const size_t inner = rows_first ? N/6 : M/4;
                        for (size_t o = 0; o < outer; o++) {
                            for (size_t i = 0; i < inner; i++) {
                                const size_t row = 4*(rows_first ? o : i);
                                const size_t col = 6*(rows_first ? i : o);
                                f(a + row*LEN*4, LEN*4, b + col*LEN*4, LEN*4, LEN*4, sums);
                            }
                        }
                        passes = (double) (M/4*(N/6))*(LEN/4);
                    }
                    best = std::min(best, (now() - t0)*1e9/passes);
                }
                printf(" %6.2f", best/ns);
            }
            printf("\n");
        }
    }
    fflush(stdout);
    free(mem);
}

#else

void bench_parts(const char * label) {
    printf("PART %s: aarch64 only\n", label);
}

#endif
