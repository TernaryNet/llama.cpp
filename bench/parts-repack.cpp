// The pieces of the packed weights' kernels one by one, everything they touch in the first cache, in cycles of the
// core's add chain. A build with -DBENCH_PARTS=repack compiles this file into the CPU backend: the tree's kernel file a
// second time under other names, so that its functions are in reach.
//
// Two texts of the kernel file have the same pieces under the same names here: BENCH_PARTS_TEXT=1, which decodes a
// sub-block by row quad and sorts the codes for the int8 matrix multiply afterwards, and 2, which stores each code
// vector once in the order of its tile (-DBENCH_DEFS=BENCH_PARTS_TEXT=2). Text 3 is text 2 with the requests for the
// weights ahead: its decoders take a function that sends them (here one that does nothing).

#ifndef BENCH_PARTS_TEXT
#define BENCH_PARTS_TEXT 1
#endif

#define repack_fork                    repack_fork_parts
#define ggml_repack_fork_alloc_size    ggml_repack_fork_alloc_size_parts
#define ggml_repack_fork_mul_mat_stack ggml_repack_fork_mul_mat_stack_parts
#define ggml_repack_fork_get_traits    ggml_repack_fork_get_traits_parts
#include "repack-fork.cpp"
#undef repack_fork

#include <chrono>
#include <cstdio>
#include <random>

void bench_parts(const char * label);

#if !defined(GGML_FORK_REPACK_NEON)

void bench_parts(const char * label) {
    printf("SKIP %s parts: not a build with the NEON kernels\n", label);
}

#else

using namespace ggml::cpu::repack_fork_parts;

#define PARTS_KEEP(x) __asm__ volatile("" : : "r"(x) : "memory")
#if BENCH_PARTS_TEXT >= 3
#define PARTS_NO_ASK , [](int) {}
#else
#define PARTS_NO_ASK
#endif

static double parts_ns() {
    return (double) std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

static double g_ns_cycle = 0.0;

static uint64_t parts_add_chain(int64_t n) {
    uint64_t x = 1, y = 3;
    __asm__ volatile("" : "+r"(y));
    for (int64_t i = 0; i < n; i++) {
        x += y;
        __asm__ volatile("" : "+r"(x));
    }
    return x;
}

// the least time of f over many passes, in cycles, over the number of units a call has
template <class F>
static double parts_cycles(double units, F && f) {
    double t0 = parts_ns();
    f();
    const double once = std::max(parts_ns() - t0, 20.0);
    const int n = (int) std::max(1.0, 100000.0/once);
    double best = 1e30;
    for (int rep = 0; rep < 60; rep++) {
        t0 = parts_ns();
        for (int i = 0; i < n; i++) {
            f();
        }
        best = std::min(best, (parts_ns() - t0)/n);
    }
    return best/g_ns_cycle/units;
}

static void parts_line(const char * label, const char * what, double cycles) {
    printf("PART %s %-64s %9.2f\n", label, what, cycles);
    fflush(stdout);
}

struct parts_data {
    static constexpr int COLS = 64, SUBS = 16;
    alignas(64) uint8_t      sb[8192];                      // sub-blocks one after another
#if BENCH_PARTS_TEXT == 1
    alignas(64) uint8x16_t   W[4][8][4];                    // codes by row quad
    alignas(64) uint8x16_t   Wo[4][4][8];                   // codes by row pair
#else
    alignas(64) quad_codes   W;
    alignas(64) pair_codes   Wo;
#endif
    alignas(64) act_chunk    act[COLS][4*SUBS + 1];
    alignas(64) float        acc[COLS][ROWS];
    alignas(64) float        x[COLS*32*4];
    alignas(64) float        out[COLS][8*ROWS];
    alignas(64) uint8_t      grp[8*SUBS*4096];
    float32x4_t              D[2][4], Dp[2][8];
    const act_chunk *        a[COLS];
    float *                  o[COLS];
#if defined(GGML_FORK_REPACK_MMLA)
    alignas(64) act_pair     pairs[PAIR_CHUNKS];
#endif
};
static parts_data g;

// What stores of vector registers cost beside vector operations: groups of 8 zips, whose results go to memory by single
// stores, by store pairs, by st1 of two and of four registers, or nowhere. Everything in the first cache, no result
// used twice, so a group's time counts the slots its instructions take.
static void parts_stores(const char * label) {
    alignas(64) static uint8_t mem[4096 + 64];
#define PARTS_ZIPS "zip1 v0.4s, v16.4s, v17.4s\n\t" "zip2 v1.4s, v16.4s, v17.4s\n\t" "zip1 v2.4s, v18.4s, v19.4s\n\t" "zip2 v3.4s, v18.4s, v19.4s\n\t" \
                   "zip1 v4.4s, v20.4s, v21.4s\n\t" "zip2 v5.4s, v20.4s, v21.4s\n\t" "zip1 v6.4s, v22.4s, v23.4s\n\t" "zip2 v7.4s, v22.4s, v23.4s\n\t"
#define PARTS_ASM(body) parts_cycles(16, [&] { \
        uint8_t * p = mem; \
        __asm__ volatile(".rept 16\n\t" body ".endr\n\t" : "+r"(p) : : "memory", \
            "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23"); })
    parts_line(label, "8 zips", PARTS_ASM(PARTS_ZIPS));
    parts_line(label, "8 zips, 8 stores, single", PARTS_ASM(PARTS_ZIPS
        "str q0, [%0]\n\t" "str q1, [%0, #64]\n\t" "str q2, [%0, #128]\n\t" "str q3, [%0, #192]\n\t"
        "str q4, [%0, #16]\n\t" "str q5, [%0, #80]\n\t" "str q6, [%0, #144]\n\t" "str q7, [%0, #208]\n\t" "add %0, %0, #256\n\t"));
    parts_line(label, "8 zips, 8 stores, single, addresses in order", PARTS_ASM(PARTS_ZIPS
        "str q0, [%0]\n\t" "str q1, [%0, #16]\n\t" "str q2, [%0, #32]\n\t" "str q3, [%0, #48]\n\t"
        "str q4, [%0, #64]\n\t" "str q5, [%0, #80]\n\t" "str q6, [%0, #96]\n\t" "str q7, [%0, #112]\n\t" "add %0, %0, #128\n\t"));
    parts_line(label, "8 zips, 8 stores in 4 pairs", PARTS_ASM(PARTS_ZIPS
        "stp q0, q1, [%0]\n\t" "stp q2, q3, [%0, #32]\n\t" "stp q4, q5, [%0, #64]\n\t" "stp q6, q7, [%0, #96]\n\t" "add %0, %0, #128\n\t"));
    parts_line(label, "8 zips, 8 stores in 4 st1 of two", PARTS_ASM(PARTS_ZIPS
        "st1 {v0.16b, v1.16b}, [%0], #32\n\t" "st1 {v2.16b, v3.16b}, [%0], #32\n\t" "st1 {v4.16b, v5.16b}, [%0], #32\n\t" "st1 {v6.16b, v7.16b}, [%0], #32\n\t"));
    parts_line(label, "8 zips, 8 stores in 2 st1 of four", PARTS_ASM(PARTS_ZIPS
        "st1 {v0.16b-v3.16b}, [%0], #64\n\t" "st1 {v4.16b-v7.16b}, [%0], #64\n\t"));
    parts_line(label, "8 stores, single", PARTS_ASM(
        "str q0, [%0]\n\t" "str q1, [%0, #16]\n\t" "str q2, [%0, #32]\n\t" "str q3, [%0, #48]\n\t"
        "str q4, [%0, #64]\n\t" "str q5, [%0, #80]\n\t" "str q6, [%0, #96]\n\t" "str q7, [%0, #112]\n\t" "add %0, %0, #128\n\t"));
    parts_line(label, "8 stores in 4 pairs", PARTS_ASM(
        "stp q0, q1, [%0]\n\t" "stp q2, q3, [%0, #32]\n\t" "stp q4, q5, [%0, #64]\n\t" "stp q6, q7, [%0, #96]\n\t" "add %0, %0, #128\n\t"));
    // table look-ups by the number of table registers, and the multiplies that can take their place
    parts_line(label, "8 look-ups, tables of one register", PARTS_ASM(
        "tbl v0.16b, {v16.16b}, v17.16b\n\t" "tbl v1.16b, {v16.16b}, v18.16b\n\t" "tbl v2.16b, {v16.16b}, v19.16b\n\t" "tbl v3.16b, {v16.16b}, v20.16b\n\t"
        "tbl v4.16b, {v16.16b}, v21.16b\n\t" "tbl v5.16b, {v16.16b}, v22.16b\n\t" "tbl v6.16b, {v16.16b}, v23.16b\n\t" "tbl v7.16b, {v16.16b}, v17.16b\n\t"));
    parts_line(label, "8 look-ups, tables of two registers", PARTS_ASM(
        "tbl v0.16b, {v16.16b, v17.16b}, v18.16b\n\t" "tbl v1.16b, {v16.16b, v17.16b}, v19.16b\n\t" "tbl v2.16b, {v16.16b, v17.16b}, v20.16b\n\t" "tbl v3.16b, {v16.16b, v17.16b}, v21.16b\n\t"
        "tbl v4.16b, {v16.16b, v17.16b}, v22.16b\n\t" "tbl v5.16b, {v16.16b, v17.16b}, v23.16b\n\t" "tbl v6.16b, {v16.16b, v17.16b}, v18.16b\n\t" "tbl v7.16b, {v16.16b, v17.16b}, v19.16b\n\t"));
    parts_line(label, "8 look-ups, tables of two registers, loaded for each", PARTS_ASM(
        "ld1 {v16.16b, v17.16b}, [%0]\n\t" "tbl v0.16b, {v16.16b, v17.16b}, v18.16b\n\t" "ld1 {v16.16b, v17.16b}, [%0]\n\t" "tbl v1.16b, {v16.16b, v17.16b}, v19.16b\n\t"
        "ld1 {v16.16b, v17.16b}, [%0]\n\t" "tbl v2.16b, {v16.16b, v17.16b}, v20.16b\n\t" "ld1 {v16.16b, v17.16b}, [%0]\n\t" "tbl v3.16b, {v16.16b, v17.16b}, v21.16b\n\t"
        "ld1 {v16.16b, v17.16b}, [%0]\n\t" "tbl v4.16b, {v16.16b, v17.16b}, v22.16b\n\t" "ld1 {v16.16b, v17.16b}, [%0]\n\t" "tbl v5.16b, {v16.16b, v17.16b}, v23.16b\n\t"
        "ld1 {v16.16b, v17.16b}, [%0]\n\t" "tbl v6.16b, {v16.16b, v17.16b}, v18.16b\n\t" "ld1 {v16.16b, v17.16b}, [%0]\n\t" "tbl v7.16b, {v16.16b, v17.16b}, v19.16b\n\t"));
    parts_line(label, "8 look-ups, tables of three registers", PARTS_ASM(
        "tbl v0.16b, {v16.16b-v18.16b}, v18.16b\n\t" "tbl v1.16b, {v16.16b-v18.16b}, v19.16b\n\t" "tbl v2.16b, {v16.16b-v18.16b}, v20.16b\n\t" "tbl v3.16b, {v16.16b-v18.16b}, v21.16b\n\t"
        "tbl v4.16b, {v16.16b-v18.16b}, v22.16b\n\t" "tbl v5.16b, {v16.16b-v18.16b}, v23.16b\n\t" "tbl v6.16b, {v16.16b-v18.16b}, v18.16b\n\t" "tbl v7.16b, {v16.16b-v18.16b}, v19.16b\n\t"));
    parts_line(label, "4 byte multiplies and 4 zips", PARTS_ASM(
        "mul v0.16b, v16.16b, v17.16b\n\t" "zip1 v1.4s, v16.4s, v17.4s\n\t" "mul v2.16b, v18.16b, v19.16b\n\t" "zip2 v3.4s, v18.4s, v19.4s\n\t"
        "mul v4.16b, v20.16b, v21.16b\n\t" "zip1 v5.4s, v20.4s, v21.4s\n\t" "mul v6.16b, v22.16b, v23.16b\n\t" "zip2 v7.4s, v22.4s, v23.4s\n\t"));
    parts_line(label, "4 zip pairs by st2 of half registers", PARTS_ASM(
        "st2 {v0.4h, v1.4h}, [%0], #16\n\t" "st2 {v2.4h, v3.4h}, [%0], #16\n\t" "st2 {v4.4h, v5.4h}, [%0], #16\n\t" "st2 {v6.4h, v7.4h}, [%0], #16\n\t"));
#undef PARTS_ASM
#undef PARTS_ZIPS
}

// What the core can do with the operations of the tile by row pair (three column pairs by four row pairs, a chunk: 48
// matrix multiplies into 12 sums): two chunks' multiplies alone, with the loads of their operands as single loads and as
// loads of register pairs; then a whole chunk, with its starts and with the subtraction and the product that it ends with.
// Cycles for 32 multiplies, which is a chunk by a column pair for all 16 rows, the unit of the tile's lines.
static void parts_mmla([[maybe_unused]] const char * label) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
    alignas(64) static uint8_t mem[8192];
    memset(mem, 1, sizeof(mem));
#define PM_M(t, w, y) "smmla v" #t ".4s, v" #w ".16b, v" #y ".16b\n\t"
#define PM_12(w0, w1, w2, w3, x, y, z) \
    PM_M(0, w0, x) PM_M(1, w1, x) PM_M(4, w0, y) PM_M(5, w1, y) PM_M(8, w0, z) PM_M(9, w1, z) \
    PM_M(2, w2, x) PM_M(3, w3, x) PM_M(6, w2, y) PM_M(7, w3, y) PM_M(10, w2, z) PM_M(11, w3, z)
#define PM_12_LDP(at, x, y, z) \
    "ldp q30, q31, [%[p], #" #at "]\n\t" \
    PM_M(0, 30, x) PM_M(1, 31, x) PM_M(4, 30, y) PM_M(5, 31, y) PM_M(8, 30, z) PM_M(9, 31, z) \
    "ldp q30, q31, [%[p], #" #at "+32]\n\t" \
    PM_M(2, 30, x) PM_M(3, 31, x) PM_M(6, 30, y) PM_M(7, 31, y) PM_M(10, 30, z) PM_M(11, 31, z)
#define PM_12_LDR(at, x, y, z) \
    "ldr q30, [%[p], #" #at "]\n\t" "ldr q31, [%[p], #" #at "+16]\n\t" \
    PM_M(0, 30, x) PM_M(1, 31, x) PM_M(4, 30, y) PM_M(5, 31, y) PM_M(8, 30, z) PM_M(9, 31, z) \
    "ldr q30, [%[p], #" #at "+32]\n\t" "ldr q31, [%[p], #" #at "+48]\n\t" \
    PM_M(2, 30, x) PM_M(3, 31, x) PM_M(6, 30, y) PM_M(7, 31, y) PM_M(10, 30, z) PM_M(11, 31, z)
#define PM_Y(at) "ldp q24, q25, [%[p], #" #at "]\n\t" "ldp q26, q27, [%[p], #" #at "+32]\n\t" "ldp q28, q29, [%[p], #" #at "+64]\n\t"
#define PM_START \
    "ldp q0, q1, [%[p], #0]\n\t" "ldp q2, q3, [%[p], #0]\n\t" "ldp q4, q5, [%[p], #32]\n\t" \
    "ldp q6, q7, [%[p], #32]\n\t" "ldp q8, q9, [%[p], #64]\n\t" "ldp q10, q11, [%[p], #64]\n\t"
#define PM_END1(t) "fsub v" #t ".4s, v" #t ".4s, v24.4s\n\t"
#define PM_END2(f, t) "fmla v" #f ".4s, v" #t ".4s, v25.4s\n\t"
#define PM_CLOBBER "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", \
    "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "memory"
#define PM_LINE(what, chunks, body) parts_line(label, what, parts_cycles(3*8*(chunks), [&] { \
        const uint8_t * p = mem; \
        int n = 16; \
        __asm__ volatile("1:\n\t" body "subs %w[n], %w[n], #1\n\t" "b.ne 1b\n\t" : [n] "+r"(n) : [p] "r"(p) : "cc", PM_CLOBBER); \
    }))
    PM_LINE("96 matrix multiplies into 12 sums, registers only", 2,
            PM_12(28, 29, 30, 31, 24, 25, 26) PM_12(28, 29, 30, 31, 24, 25, 26) PM_12(28, 29, 30, 31, 24, 25, 26) PM_12(28, 29, 30, 31, 24, 25, 26)
            PM_12(28, 29, 30, 31, 24, 25, 26) PM_12(28, 29, 30, 31, 24, 25, 26) PM_12(28, 29, 30, 31, 24, 25, 26) PM_12(28, 29, 30, 31, 24, 25, 26));
    PM_LINE("the same with loads, one register each for the codes", 2,
            PM_Y(512) PM_12_LDR(0, 24, 26, 28) PM_12_LDR(64, 25, 27, 29) PM_Y(608) PM_12_LDR(128, 24, 26, 28) PM_12_LDR(192, 25, 27, 29)
            PM_Y(704) PM_12_LDR(256, 24, 26, 28) PM_12_LDR(320, 25, 27, 29) PM_Y(800) PM_12_LDR(384, 24, 26, 28) PM_12_LDR(448, 25, 27, 29));
    PM_LINE("the same with loads of register pairs", 2,
            PM_Y(512) PM_12_LDP(0, 24, 26, 28) PM_12_LDP(64, 25, 27, 29) PM_Y(608) PM_12_LDP(128, 24, 26, 28) PM_12_LDP(192, 25, 27, 29)
            PM_Y(704) PM_12_LDP(256, 24, 26, 28) PM_12_LDP(320, 25, 27, 29) PM_Y(800) PM_12_LDP(384, 24, 26, 28) PM_12_LDP(448, 25, 27, 29));
    PM_LINE("a whole chunk: starts, loads of register pairs, 48 multiplies, end", 1,
            PM_START
            PM_Y(512) PM_12_LDP(0, 24, 26, 28) PM_12_LDP(64, 25, 27, 29) PM_Y(608) PM_12_LDP(128, 24, 26, 28) PM_12_LDP(192, 25, 27, 29)
            "movi v24.4s, #0\n\t" "movi v25.4s, #0\n\t"
            PM_END1(0) PM_END1(1) PM_END1(2) PM_END1(3) PM_END1(4) PM_END1(5) PM_END1(6) PM_END1(7) PM_END1(8) PM_END1(9) PM_END1(10) PM_END1(11)
            PM_END2(12, 0) PM_END2(13, 1) PM_END2(14, 2) PM_END2(15, 3) PM_END2(16, 4) PM_END2(17, 5)
            PM_END2(18, 6) PM_END2(19, 7) PM_END2(20, 8) PM_END2(21, 9) PM_END2(22, 10) PM_END2(23, 11));
#endif
}

// the codes of the sub-block at sb by row quad
template <int NPARTS, int SCALE>
static inline void codes_by_quad(const uint8_t * sb) {
    if constexpr (NPARTS == P5) {
        decode_sub_p5_neon<SCALE>(sb, g.W);
    } else if constexpr (NPARTS == U5) {
        decode_sub_u5s_neon<SCALE>(sb, g.W PARTS_NO_ASK);
    } else {
        decode_sub_neon<NPARTS, SCALE>(sb, g.W PARTS_NO_ASK);
    }
}

#if defined(GGML_FORK_REPACK_MMLA)
// the same by row pair
template <int NPARTS, int SCALE>
static inline void codes_by_pair(const uint8_t * sb) {
#if BENCH_PARTS_TEXT == 1
    codes_by_quad<NPARTS, SCALE>(sb);
    octets_neon(g.W, g.Wo);
#else
    decode_sub<NPARTS, SCALE>(sb, g.Wo PARTS_NO_ASK);
#endif
}

template <int SCALE>
static inline void scales_by_pair(const uint8_t * sb) {
#if BENCH_PARTS_TEXT == 1
    sub_scales_neon<SCALE>(sb, g.D);
    pair_scales_neon(g.D, g.Dp);
#else
    pair_scales_neon<SCALE>(sb, g.Dp);
#endif
}
#endif

template <int NPARTS, int SCALE>
static void parts_decode(const char * label, const char * type) {
    char what[128];
    snprintf(what, sizeof(what), "codes of a sub-block %s, by row quad", type);
    parts_line(label, what, parts_cycles(1, [&] { codes_by_quad<NPARTS, SCALE>(g.sb); PARTS_KEEP(g.W); }));
#if defined(GGML_FORK_REPACK_MMLA)
    snprintf(what, sizeof(what), "codes of a sub-block %s, by row pair", type);
    parts_line(label, what, parts_cycles(1, [&] { codes_by_pair<NPARTS, SCALE>(g.sb); PARTS_KEEP(g.Wo); }));
#endif
}

// a type's whole kernel: 8 groups of rows 2048 wide, per chunk and two columns
template <int NPARTS, int SCALE>
static void parts_block(const char * label, const char * type) {
    char what[128];
    const size_t gbytes = parts_data::SUBS*(scale_bytes(SCALE) + part_bytes(NPARTS) + pad_bytes(NPARTS));
    // plain scales in the groups, so that no sum is a denormal or not a number
    if (SCALE != SC_GRID) {
        const ggml_fp16_t one = ggml_fp32_to_fp16(0.01f);
        const size_t sb_bytes = gbytes/parts_data::SUBS;
        for (size_t off = 0; off + sb_bytes <= sizeof(g.grp); off += sb_bytes) {
            for (size_t i = 0; i < scale_bytes(SCALE); i += 2) {
                memcpy(g.grp + off + i, &one, 2);
            }
        }
    }
    snprintf(what, sizeof(what), "whole kernel %s, 1 column by the one-column form", type);
    parts_line(label, what, parts_cycles(8.0*parts_data::SUBS*4/2, [&] {
        for (int i = 0; i < 8; i++) {
            // the form a product of one column takes in this text
            float * const o = g.out[0] + ROWS*i;
            group_dot_n<NPARTS, SCALE>(1, g.grp + i*gbytes, parts_data::SUBS, g.a, &o);
        }
        PARTS_KEEP(g.out);
    }));
    for (int nc : { 1, 2, 3, 4, 5, 8, 10, 16, 32, 64 }) {
        snprintf(what, sizeof(what), "whole kernel %s, %d column%s by the digit form", type, nc, nc > 1 ? "s" : "");
        parts_line(label, what, parts_cycles(8.0*parts_data::SUBS*4*nc/2, [&] {
            groups_dot_digits<NPARTS, SCALE>(nc, 8, g.grp, gbytes, parts_data::SUBS, g.a, g.o);
            PARTS_KEEP(g.out);
        }));
    }
}

void bench_parts(const char * label) {
    {
        const int64_t n = 20000000;
        double best = 1e30;
        volatile uint64_t sink = 0;
        for (int rep = 0; rep < 9; rep++) {
            const double t0 = parts_ns();
            sink = sink + parts_add_chain(n);
            best = std::min(best, (parts_ns() - t0)/n);
        }
        g_ns_cycle = best;
        printf("PART %s clock %.3f GHz; everything below in cycles\n", label, 1.0/best);
    }
    std::mt19937 rng(1);
    for (uint8_t & b : g.sb)  { b = (uint8_t) rng(); }
    for (uint8_t & b : g.grp) { b = (uint8_t) rng(); }
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float & v : g.x) { v = nd(rng); }
    for (int j = 0; j < parts_data::COLS; j++) {
        for (int s = 0; s < parts_data::SUBS; s++) {
            act_row<1>(g.x + 128*j, g.act[j] + 4*s, 128);
        }
        g.a[j] = g.act[j];
        g.o[j] = g.out[j];
    }

    parts_stores(label);
    parts_mmla(label);

    // a sub-block (128 weights of 16 rows): codes and scales
    parts_decode<1, SC_GRID>(label, "T3");
    parts_decode<2, SC_F16>(label, "U9");
    parts_decode<4, SC_F16>(label, "U81");
    parts_decode<P5, SC_F16>(label, "P5");
    parts_decode<U5, SC_F16>(label, "U27");
    parts_line(label, "scales of a sub-block by row quad, grid", parts_cycles(1, [&] { sub_scales_neon<SC_GRID>(g.sb, g.D); PARTS_KEEP(g.D); }));
    parts_line(label, "scales of a sub-block by row quad, fp16", parts_cycles(1, [&] { sub_scales_neon<SC_F16>(g.sb, g.D); PARTS_KEEP(g.D); }));
#if defined(GGML_FORK_REPACK_MMLA)
    parts_line(label, "scales of a sub-block by row pair, grid", parts_cycles(1, [&] { scales_by_pair<SC_GRID>(g.sb); PARTS_KEEP(g.Dp); }));
    parts_line(label, "scales of a sub-block by row pair, fp16", parts_cycles(1, [&] { scales_by_pair<SC_F16>(g.sb); PARTS_KEEP(g.Dp); }));
#endif

    // the packing of a column, a chunk of 32 values
    parts_line(label, "pack a column, a chunk", parts_cycles(64, [&] {
        act_row<1>(g.x, g.act[0], 64*32);
        PARTS_KEEP(g.act);
    }));
    {
        alignas(16) static block_q8_0 b[64];
        parts_line(label, "quantize_row_q8_0, a chunk", parts_cycles(64, [&] {
            quantize_row_q8_0(g.x, b, 64*32);
            PARTS_KEEP(b);
        }));
    }
    for (int s = 0; s < parts_data::SUBS; s++) {
        act_row<1>(g.x, g.act[0] + 4*s, 128);
    }

    // the tiles, a chunk of 2 columns
    for (int h = 0; h < 2; h++) {
        for (int k = 0; k < 4; k++) {
            g.D[h][k] = vdupq_n_f32(0.01f + 0.001f*k);
        }
        for (int k = 0; k < 8; k++) {
            g.Dp[h][k] = vdupq_n_f32(0.01f + 0.001f*k);
        }
    }
    codes_by_quad<1, SC_GRID>(g.sb);
    memset(g.acc, 0, sizeof(g.acc));
    parts_line(label, "tile by row quad, 32 of 2 columns", parts_cycles(32*4, [&] {
        for (int p = 0; p < 32; p++) {
#if BENCH_PARTS_TEXT == 1
            digit_tile_neon<2, false>(g.W, 1, g.a + 2*p, 0, g.D, g.acc[2*p]);
#else
            digit_tile_neon<2, false>(g.W, g.a + 2*p, 0, g.D, g.acc[2*p]);
#endif
        }
        PARTS_KEEP(g.acc);
    }));
#if defined(GGML_FORK_REPACK_MMLA)
    codes_by_pair<1, SC_GRID>(g.sb);
    parts_line(label, "column pairs of a sub-block, 32 pairs", parts_cycles(32*4, [&] {
#if BENCH_PARTS_TEXT == 1
        act_pairs_neon(g.a, 32, 0, 1, g.pairs);
#else
        act_pairs_neon(g.a, 64, 0, g.pairs);
#endif
        PARTS_KEEP(g.pairs);
    }));
    memset(g.acc, 0, sizeof(g.acc));
    parts_line(label, "tile by row pair, 32 column pairs", parts_cycles(32*4, [&] {
#if BENCH_PARTS_TEXT == 1
        for (int p = 0; p < 32; p++) {
            mmla_tile_neon<false>(g.Wo, g.pairs + 4*p, g.Dp, g.acc[2*p]);
        }
#else
        for (int p = 0; p < 32; p += 2) {
            pair_tile_neon<2, 4, false>(g.Wo, 0, g.pairs + 4*p, g.Dp, (float (*)[2*ROWS]) g.acc[2*p]);
            pair_tile_neon<2, 4, false>(g.Wo, 4, g.pairs + 4*p, g.Dp, (float (*)[2*ROWS]) g.acc[2*p]);
        }
#endif
        PARTS_KEEP(g.acc);
    }));
#if defined(FORK_PAIR_TILE) && FORK_PAIR_TILE
    // the same tile in assembly, with loads of register pairs: two column pairs, then three (and a last two)
    memset(g.acc, 0, sizeof(g.acc));
    parts_line(label, "tile by row pair, assembly, 2 pairs, 32 column pairs", parts_cycles(32*4, [&] {
        for (int p = 0; p < 32; p += 2) {
            pair_tile_2x4<false>(g.Wo, 0, g.pairs + 4*p, g.Dp, (float (*)[2*ROWS]) g.acc[2*p]);
            pair_tile_2x4<false>(g.Wo, 4, g.pairs + 4*p, g.Dp, (float (*)[2*ROWS]) g.acc[2*p]);
        }
        PARTS_KEEP(g.acc);
    }));
    memset(g.acc, 0, sizeof(g.acc));
    parts_line(label, "tile by row pair, assembly, 3 pairs, 32 column pairs", parts_cycles(32*4, [&] {
        int p = 0;
        for (; p < 30; p += 3) {
            pair_tile_3x4<false>(g.Wo, 0, g.pairs + 4*p, g.Dp, (float (*)[2*ROWS]) g.acc[2*p]);
            pair_tile_3x4<false>(g.Wo, 4, g.pairs + 4*p, g.Dp, (float (*)[2*ROWS]) g.acc[2*p]);
        }
        pair_tile_2x4<false>(g.Wo, 0, g.pairs + 4*p, g.Dp, (float (*)[2*ROWS]) g.acc[2*p]);
        pair_tile_2x4<false>(g.Wo, 4, g.pairs + 4*p, g.Dp, (float (*)[2*ROWS]) g.acc[2*p]);
        PARTS_KEEP(g.acc);
    }));
#endif
    parts_line(label, "store a pair's 16 rows, a pair", parts_cycles(32, [&] {
        for (int p = 0; p < 32; p++) {
            pair_store_neon(g.acc[2*p], g.o[2*p], g.o[2*p + 1]);
        }
        PARTS_KEEP(g.out);
    }));
#else
    printf("SKIP %s parts: no int8 matrix multiply in this build\n", label);
#endif

    parts_block<1, SC_GRID>(label, "T3");
    parts_block<P5, SC_F16>(label, "P5");
    parts_block<2, SC_F16>(label, "U9");
    parts_block<4, SC_F16>(label, "U81");
    parts_block<U5, SC_F16>(label, "U27");
}

#endif
