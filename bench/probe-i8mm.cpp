// The probe's chains of the int8 matrix multiply-accumulate (smmla). A file of its own: it is compiled for the
// extension, and bench-cpu-ops calls it only on a processor that has it.
#if defined(__aarch64__)

#include <arm_neon.h>

#include <cstdint>

#define BENCH_ACCS(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15)

// n rounds of one smmla on each of C accumulators (separate locals, so that each stays in a register)
template <int C>
static int32_t smmla_chains(int64_t n) {
    int8x16_t a = vdupq_n_s8(3);
    int8x16_t b = vdupq_n_s8(-5);
#define BENCH_DECL(k) int32x4_t acc##k = vdupq_n_s32(k);
    BENCH_ACCS(BENCH_DECL)
#undef BENCH_DECL
    for (int64_t i = 0; i < n; i++) {
        // the operand is unknown to the compiler in every round
        __asm__ volatile("" : "+w"(b));
#define BENCH_STEP(k) if (C > k) { acc##k = vmmlaq_s32(acc##k, a, b); }
        BENCH_ACCS(BENCH_STEP)
#undef BENCH_STEP
    }
    int32x4_t s = vdupq_n_s32(0);
#define BENCH_SUM(k) if (C > k) { s = vaddq_s32(s, acc##k); }
    BENCH_ACCS(BENCH_SUM)
#undef BENCH_SUM
    return vgetq_lane_s32(s, 0);
}

int32_t bench_smmla_chains(int chains, int64_t n) {
    switch (chains) {
        case 1:  return smmla_chains<1>(n);
        case 2:  return smmla_chains<2>(n);
        case 4:  return smmla_chains<4>(n);
        case 6:  return smmla_chains<6>(n);
        case 8:  return smmla_chains<8>(n);
        case 12: return smmla_chains<12>(n);
        default: return smmla_chains<16>(n);
    }
}

#endif
