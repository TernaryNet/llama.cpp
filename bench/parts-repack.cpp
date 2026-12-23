// The pieces of the packed weights' kernels one by one, everything they touch in the first cache, in cycles of the
// core's add chain. A build with -DBENCH_PARTS=repack compiles this file into the CPU backend: the tree's kernel file a
// second time under other names, so that its functions are in reach.
//
// Two texts of the kernel file have the same pieces under the same names here: BENCH_PARTS_TEXT=1, which decodes a
// sub-block by row quad and sorts the codes for the int8 matrix multiply afterwards, and 2, which stores each code
// vector once in the order of its tile (-DBENCH_DEFS=BENCH_PARTS_TEXT=2).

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
    alignas(64) uint8x16_t   W[4][8][4];                    // codes by row quad
    alignas(64) uint8x16_t   Wo[4][4][8];                   // codes by row pair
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

// the codes of the sub-block at sb by row quad
template <int NPARTS, int SCALE>
static inline void codes_by_quad(const uint8_t * sb) {
    if constexpr (NPARTS == P5) {
        decode_sub_p5_neon<SCALE>(sb, g.W);
    } else if constexpr (NPARTS == U5) {
        decode_sub_u5s_neon<SCALE>(sb, g.W);
    } else {
        decode_sub_neon<NPARTS, SCALE>(sb, g.W);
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
    decode_sub<NPARTS, SCALE>(sb, g.Wo);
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
            const uint8_t * grp = g.grp + i*gbytes;
            if constexpr (NPARTS == P5) {
                group_dot1_p5_neon<SCALE>(grp, parts_data::SUBS, g.a[0], g.out[0] + ROWS*i);
            } else if constexpr (NPARTS == U5) {
                group_dot1_u5_neon<SCALE>(grp, parts_data::SUBS, g.a[0], g.out[0] + ROWS*i);
            } else {
                group_dot1_neon<NPARTS, SCALE>(grp, parts_data::SUBS, g.a[0], g.out[0] + ROWS*i);
            }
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
