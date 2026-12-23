// The pieces of the packed weights' kernels one by one, everything they touch in the first cache, in cycles of the
// core's add chain. A build with -DBENCH_PARTS=repack compiles this file into the CPU backend: the tree's kernel file a
// second time under other names, so that its functions are in reach, and beside them other forms of the same pieces.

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
#define PARTS_UNROLL _Pragma("GCC unroll 16")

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

//
// other forms
//

// The digits by table. The high byte of 27 b is the number of a byte's first three trits (0 .. 26), the low byte the
// fraction of the other two; the high byte of 9 times that is their number (0 .. 8). Exact for every byte value.
alignas(16) static const uint8_t k_t3[3][32] = {
    { 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0 },
    { 0, 0, 0, 1, 1, 1, 2, 2, 2, 0, 0, 0, 1, 1, 1, 2, 2, 2, 0, 0, 0, 1, 1, 1, 2, 2, 2, 0, 0, 0, 0, 0 },
    { 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 0, 0, 0, 0 },
};
alignas(16) static const uint8_t k_t2[2][16] = {
    { 0, 0, 0, 1, 1, 1, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0 },
    { 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 0, 0, 0, 0, 0, 0 },
};

struct trit_tables {
    uint8x16x2_t a, b, c;
    uint8x16_t   d, e;
    explicit trit_tables(int m) {
        const uint8x16_t v = vdupq_n_u8((uint8_t) m);
        a.val[0] = vmulq_u8(vld1q_u8(k_t3[0]), v); a.val[1] = vmulq_u8(vld1q_u8(k_t3[0] + 16), v);
        b.val[0] = vmulq_u8(vld1q_u8(k_t3[1]), v); b.val[1] = vmulq_u8(vld1q_u8(k_t3[1] + 16), v);
        c.val[0] = vmulq_u8(vld1q_u8(k_t3[2]), v); c.val[1] = vmulq_u8(vld1q_u8(k_t3[2] + 16), v);
        d = vmulq_u8(vld1q_u8(k_t2[0]), v);
        e = vmulq_u8(vld1q_u8(k_t2[1]), v);
    }
};

// the high and the low bytes of x times m
struct prod_u8 { uint8x16_t hi, lo; };
static inline prod_u8 mul_wide(uint8x16_t x, uint8x16_t m) {
    const uint8x16_t l = vreinterpretq_u8_u16(vmull_u8(vget_low_u8(x), vget_low_u8(m)));
    const uint8x16_t h = vreinterpretq_u8_u16(vmull_high_u8(x, m));
    return { vuzp2q_u8(l, h), vuzp1q_u8(l, h) };
}
// the high byte of 9 x: x + x/8 halved, then the top four bits
static inline uint8x16_t hi9(uint8x16_t x) {
    return vshrq_n_u8(vhaddq_u8(x, vshrq_n_u8(x, 3)), 4);
}

// a byte's five digits by table: set for the first part, added for the others
template <bool FIRST>
static inline void trits5(uint8x16_t x, uint8x16_t m27, const trit_tables & T, uint8x16_t D[5]) {
    const prod_u8 p = mul_wide(x, m27);
    const uint8x16_t q = hi9(p.lo);
    const uint8x16_t v[5] = { vqtbl2q_u8(T.a, p.hi), vqtbl2q_u8(T.b, p.hi), vqtbl2q_u8(T.c, p.hi), vqtbl1q_u8(T.d, q), vqtbl1q_u8(T.e, q) };
    PARTS_UNROLL
    for (int n = 0; n < 5; n++) {
        D[n] = FIRST ? v[n] : vaddq_u8(D[n], v[n]);
    }
}

// the same with one-register tables: two digits, two, one
template <bool FIRST>
static inline void trits5_1r(uint8x16_t x, uint8x16_t m9, const trit_tables & T, uint8x16_t D[5]) {
    const prod_u8 p = mul_wide(x, m9);
    const uint8x16_t q = hi9(p.lo);
    const uint8x16_t r = digit_neon(vmulq_u8(p.lo, m9));
    const uint8x16_t v[5] = { vqtbl1q_u8(T.d, p.hi), vqtbl1q_u8(T.e, p.hi), vqtbl1q_u8(T.d, q), vqtbl1q_u8(T.e, q), vqtbl1q_u8(T.e, r) };
    PARTS_UNROLL
    for (int n = 0; n < 5; n++) {
        D[n] = FIRST ? v[n] : vaddq_u8(D[n], v[n]);
    }
}

template <int NPARTS, int SCALE, int FORM, bool FIRST>
static inline void decode_part_tab(const uint8_t * pd, int m, uint8x16_t W[4][8][4], uint8x16_t DP[4][2][5], uint8x16_t DQ[4][2]) {
    const trit_tables T(m);
    const uint8x16_t mw = vdupq_n_u8(FORM == 0 ? 27 : 9);
    // the qh bytes hold a digit a chunk
    PARTS_UNROLL
    for (int h = 0; h < 2; h++) {
        const uint8x16_t x = vld1q_u8(pd + 16*h);
        const uint8x16_t p = hi9(x), q = hi9(vmulq_u8(x, vdupq_n_u8(9)));
        const uint8x16_t v[4] = { vqtbl1q_u8(T.d, p), vqtbl1q_u8(T.e, p), vqtbl1q_u8(T.d, q), vqtbl1q_u8(T.e, q) };
        PARTS_UNROLL
        for (int c = 0; c < 4; c++) {
            DQ[c][h] = FIRST ? v[c] : vaddq_u8(DQ[c][h], v[c]);
        }
    }
    for (int c = 0; c < 4; c++) {
        const uint8_t * quad = pd + 32 + 96*c;
        PARTS_UNROLL
        for (int k = 0; k < 4; k++) {
            uint8x16_t D[5];
            if (!FIRST) {
                PARTS_UNROLL
                for (int n = 0; n < 5; n++) { D[n] = W[c][n][k]; }
            }
            if (FORM == 0) { trits5<FIRST>(vld1q_u8(quad + 16*k), mw, T, D); } else { trits5_1r<FIRST>(vld1q_u8(quad + 16*k), mw, T, D); }
            PARTS_UNROLL
            for (int n = 0; n < 5; n++) { W[c][n][k] = D[n]; }
        }
        PARTS_UNROLL
        for (int h = 0; h < 2; h++) {
            if (FORM == 0) { trits5<FIRST>(vld1q_u8(quad + 64 + 16*h), mw, T, DP[c][h]); } else { trits5_1r<FIRST>(vld1q_u8(quad + 64 + 16*h), mw, T, DP[c][h]); }
        }
    }
}

// decode_sub_neon with the digits by table (FORM 0: three digits a look-up in two registers; 1: two in one)
template <int NPARTS, int SCALE, int FORM>
static void decode_sub_tab(const uint8_t * sb, uint8x16_t W[4][8][4]) {
    uint8x16_t DP[4][2][5];
    uint8x16_t DQ[4][2];
    decode_part_tab<NPARTS, SCALE, FORM, true>(sb + scale_bytes(SCALE), part_mult(NPARTS, 0), W, DP, DQ);
    for (int p = 1; p < NPARTS; p++) {
        decode_part_tab<NPARTS, SCALE, FORM, false>(sb + scale_bytes(SCALE) + p*PART_BYTES, part_mult(NPARTS, p), W, DP, DQ);
    }
    for (int c = 0; c < 4; c++) {
        PARTS_UNROLL
        for (int h = 0; h < 2; h++) {
            const uint16x8_t d0 = vreinterpretq_u16_u8(DP[c][h][0]), d1 = vreinterpretq_u16_u8(DP[c][h][1]);
            const uint16x8_t d2 = vreinterpretq_u16_u8(DP[c][h][2]), d3 = vreinterpretq_u16_u8(DP[c][h][3]);
            const uint16x8_t d4 = vreinterpretq_u16_u8(DP[c][h][4]), dq = vreinterpretq_u16_u8(DQ[c][h]);
            W[c][5][2*h]     = vreinterpretq_u8_u16(vzip1q_u16(d0, d1));
            W[c][5][2*h + 1] = vreinterpretq_u8_u16(vzip2q_u16(d0, d1));
            W[c][6][2*h]     = vreinterpretq_u8_u16(vzip1q_u16(d2, d3));
            W[c][6][2*h + 1] = vreinterpretq_u8_u16(vzip2q_u16(d2, d3));
            W[c][7][2*h]     = vreinterpretq_u8_u16(vzip1q_u16(d4, dq));
            W[c][7][2*h + 1] = vreinterpretq_u8_u16(vzip2q_u16(d4, dq));
        }
    }
}

#if defined(GGML_FORK_REPACK_MMLA)

// NP column pairs by NR row pairs at a time: the codes are loaded once for the NP pairs, the activations once for the
// NR row pairs. START 0: a load a sum; 1: a load a column pair, copied
template <int NP, int NR, int START>
FORK_TILE_FN void pair_tile(const uint8x16_t Wo[4][4][8], const act_pair * ap, const float32x4_t Dp[2][8], float * o) {
    for (int r = 0; r < 8; r += NR) {
        float32x4_t fsum[NP][NR];
        PARTS_UNROLL
        for (int p = 0; p < NP; p++) {
            PARTS_UNROLL
            for (int i = 0; i < NR; i++) {
                fsum[p][i] = vdupq_n_f32(0.0f);
            }
        }
        for (int c = 0; c < 4; c++) {
            int32x4_t t[NP][NR];
            PARTS_UNROLL
            for (int p = 0; p < NP; p++) {
                const int32x4_t s = vld1q_s32(ap[4*p + c].t0);
                PARTS_UNROLL
                for (int i = 0; i < NR; i++) {
                    t[p][i] = START == 0 ? vld1q_s32(own_load(ap[4*p + c].t0)) : s;
                }
            }
            PARTS_UNROLL
            for (int e = 0; e < 4; e++) {
                int8x16_t y[NP];
                PARTS_UNROLL
                for (int p = 0; p < NP; p++) {
                    y[p] = vld1q_s8(ap[4*p + c].y[e]);
                }
                PARTS_UNROLL
                for (int i = 0; i < NR; i++) {
                    const int8x16_t w = s8(Wo[c][e][r + i]);
                    PARTS_UNROLL
                    for (int p = 0; p < NP; p++) {
                        t[p][i] = vmmlaq_s32(t[p][i], w, y[p]);
                    }
                }
            }
            PARTS_UNROLL
            for (int p = 0; p < NP; p++) {
                const float32x4_t d = vld1q_f32(ap[4*p + c].d);
                PARTS_UNROLL
                for (int i = 0; i < NR; i++) {
                    fsum[p][i] = vfmaq_f32(fsum[p][i], sum_f32(t[p][i]), d);
                }
            }
        }
        PARTS_UNROLL
        for (int p = 0; p < NP; p++) {
            PARTS_UNROLL
            for (int i = 0; i < NR; i++) {
                float * q = o + 2*ROWS*p + 4*(r + i);
                vst1q_f32(q, vfmaq_f32(vld1q_f32(q), fsum[p][i], Dp[1][r + i]));
            }
        }
    }
}

// the pair tile's integer part alone: no float step (what the 16 float operations and the start cost)
FORK_TILE_FN void pair_tile_int(const uint8x16_t Wo[4][4][8], const act_pair * ap, float * o) {
    int32x4_t t[8];
    PARTS_UNROLL
    for (int i = 0; i < 8; i++) {
        t[i] = vld1q_s32((const int32_t *) o + 4*i);
    }
    for (int c = 0; c < 4; c++) {
        PARTS_UNROLL
        for (int e = 0; e < 4; e++) {
            const int8x16_t y = vld1q_s8(ap[c].y[e]);
            PARTS_UNROLL
            for (int i = 0; i < 8; i++) {
                t[i] = vmmlaq_s32(t[i], s8(Wo[c][e][i]), y);
            }
        }
    }
    PARTS_UNROLL
    for (int i = 0; i < 8; i++) {
        vst1q_s32((int32_t *) o + 4*i, t[i]);
    }
}

#endif

//
// the measurements
//

struct parts_data {
    static constexpr int COLS = 64, SUBS = 16;
    alignas(64) uint8_t      sb[8192];                      // sub-blocks one after another
    alignas(64) uint8x16_t   W[4][8][4];
    alignas(64) uint8x16_t   Wo[4][4][8];
    alignas(64) uint8x16_t   W2[4][8][4];
    alignas(64) act_chunk    act[COLS][4*SUBS + 1];
    alignas(64) float        acc[COLS][ROWS];
    alignas(64) float        ref[COLS][ROWS];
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

template <int NPARTS, int SCALE>
static void parts_decode(const char * label, const char * type, void (*f)(const uint8_t *, uint8x16_t (*)[8][4]), const char * form) {
    char what[128];
    memset((void *) g.W, 0, sizeof(g.W));
    f(g.sb, g.W);
    snprintf(what, sizeof(what), "decode a sub-block %s, %s", type, form);
    parts_line(label, what, parts_cycles(1, [&] { f(g.sb, g.W); PARTS_KEEP(g.W); }));
}

template <int NPARTS, int SCALE>
static void parts_block(const char * label, const char * type) {
    char what[128];
    const size_t gbytes = parts_data::SUBS*(scale_bytes(SCALE) + part_bytes(NPARTS) + pad_bytes(NPARTS));
    for (int nc : { 4, 8, 10, 16, 32, 64 }) {
        snprintf(what, sizeof(what), "digit form %s, 8 groups of 2048, %d columns, a chunk of 2", type, nc);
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
    // scales of trained size in the groups: every other fp16 a sub-block could read as a scale stays random, so give
    // the sums plain ones here (no denormals, no infinities in the timed arithmetic)
    for (int h = 0; h < 2; h++) {
        for (int k = 0; k < 4; k++) {
            g.D[h][k] = vdupq_n_f32(0.01f + 0.001f*k);
        }
    }

    // decode
    parts_decode<1, SC_GRID>(label, "T3", decode_sub_neon<1, SC_GRID>, "as it is");
    parts_decode<1, SC_GRID>(label, "T3", decode_sub_tab<1, SC_GRID, 0>, "tables of 27");
    parts_decode<1, SC_GRID>(label, "T3", decode_sub_tab<1, SC_GRID, 1>, "tables of 9");
    parts_decode<2, SC_F16>(label, "U9", decode_sub_neon<2, SC_F16>, "as it is");
    parts_decode<2, SC_F16>(label, "U9", decode_sub_tab<2, SC_F16, 0>, "tables of 27");
    parts_decode<2, SC_F16>(label, "U9", decode_sub_tab<2, SC_F16, 1>, "tables of 9");
    parts_decode<4, SC_F16>(label, "U81", decode_sub_neon<4, SC_F16>, "as it is");
    parts_decode<4, SC_F16>(label, "U81", decode_sub_tab<4, SC_F16, 0>, "tables of 27");
    parts_decode<4, SC_F16>(label, "U81", decode_sub_tab<4, SC_F16, 1>, "tables of 9");
    parts_decode<P5, SC_F16>(label, "P5", decode_sub_p5_neon<SC_F16>, "as it is");
    parts_decode<U5, SC_F16>(label, "U27 (5-bit codes)", decode_sub_u5s_neon<SC_F16>, "as it is");
    // the forms give the same digits
    {
        bool same = true;
        for (int s = 0; s + 2048 <= (int) sizeof(g.sb); s += 256) {
            decode_sub_neon<1, SC_GRID>(g.sb + s, g.W);
            decode_sub_tab<1, SC_GRID, 0>(g.sb + s, g.W2);
            same = same && memcmp((const void *) g.W, (const void *) g.W2, sizeof(g.W)) == 0;
            decode_sub_tab<1, SC_GRID, 1>(g.sb + s, g.W2);
            same = same && memcmp((const void *) g.W, (const void *) g.W2, sizeof(g.W)) == 0;
            decode_sub_neon<4, SC_F16>(g.sb + s, g.W);
            decode_sub_tab<4, SC_F16, 0>(g.sb + s, g.W2);
            same = same && memcmp((const void *) g.W, (const void *) g.W2, sizeof(g.W)) == 0;
            decode_sub_tab<4, SC_F16, 1>(g.sb + s, g.W2);
            same = same && memcmp((const void *) g.W, (const void *) g.W2, sizeof(g.W)) == 0;
        }
        printf("PART %s the decoders agree: %s\n", label, same ? "yes" : "NO");
    }
    parts_line(label, "scales of a sub-block, grid", parts_cycles(1, [&] { sub_scales_neon<SC_GRID>(g.sb, g.D); PARTS_KEEP(g.D); }));
    for (int h = 0; h < 2; h++) {
        for (int k = 0; k < 4; k++) {
            g.D[h][k] = vdupq_n_f32(0.01f + 0.001f*k);
        }
    }

    // the dot product tile, a chunk of 2 columns
    decode_sub_neon<1, SC_GRID>(g.sb, g.W);
    parts_line(label, "dot tile of 2 columns, 32 of them, a chunk of 2", parts_cycles(32*4, [&] {
        for (int p = 0; p < 32; p++) {
            digit_tile_neon<2, false>(g.W, 1, g.a + 2*p, 0, g.D, g.acc[2*p]);
        }
        PARTS_KEEP(g.acc);
    }));

    // the packing of a column, a chunk
    parts_line(label, "pack a column, a chunk", parts_cycles(64, [&] {
        act_row<1>(g.x, g.act[0], 64*32);
        PARTS_KEEP(g.act);
    }));
    for (int s = 0; s < parts_data::SUBS; s++) {
        act_row<1>(g.x, g.act[0] + 4*s, 128);
    }
    {
        alignas(16) static block_q8_0 b[64];
        parts_line(label, "quantize_row_q8_0, a chunk", parts_cycles(64, [&] {
            quantize_row_q8_0(g.x, b, 64*32);
            PARTS_KEEP(b);
        }));
    }

#if defined(GGML_FORK_REPACK_MMLA)
    parts_line(label, "octets of a sub-block", parts_cycles(1, [&] { octets_neon(g.W, g.Wo); PARTS_KEEP(g.Wo); }));
    parts_line(label, "scales by row pair", parts_cycles(1, [&] { pair_scales_neon(g.D, g.Dp); PARTS_KEEP(g.Dp); }));
    parts_line(label, "column pairs of a sub-block, 32 pairs, a chunk of 2", parts_cycles(32*4, [&] { act_pairs_neon(g.a, 32, 0, 1, g.pairs); PARTS_KEEP(g.pairs); }));
    parts_line(label, "store a pair's 16 rows, 32 pairs, a pair", parts_cycles(32, [&] {
        for (int p = 0; p < 32; p++) {
            pair_store_neon(g.acc[2*p], g.o[2*p], g.o[2*p + 1]);
        }
        PARTS_KEEP(g.out);
    }));
    memset(g.acc, 0, sizeof(g.acc));
    for (int p = 0; p < 32; p++) {
        mmla_tile_neon<false>(g.Wo, g.pairs + 4*p, g.Dp, g.acc[2*p]);
    }
    memcpy(g.ref, g.acc, sizeof(g.acc));
    auto tile = [&](const char * what, int per, auto && f) {
        memset(g.acc, 0, sizeof(g.acc));
        for (int p = 0; p + per <= 32; p += per) {
            f(p);
        }
        const bool same = memcmp(g.ref, g.acc, (size_t) (32/per*per)*2*sizeof(g.acc[0])) == 0;
        char line[160];
        snprintf(line, sizeof(line), "%s, a chunk of 2%s", what, same ? "" : " (OTHER BITS)");
        parts_line(label, line, parts_cycles(32/per*per*4, [&] {
            for (int p = 0; p + per <= 32; p += per) {
                f(p);
            }
            PARTS_KEEP(g.acc);
        }));
    };
    tile("pair tile as it is, 32 pairs", 1, [&](int p) { mmla_tile_neon<false>(g.Wo, g.pairs + 4*p, g.Dp, g.acc[2*p]); });
    tile("1 pair by 8, a load a sum", 1, [&](int p) { pair_tile<1, 8, 0>(g.Wo, g.pairs + 4*p, g.Dp, g.acc[2*p]); });
    tile("1 pair by 8, a copy a sum", 1, [&](int p) { pair_tile<1, 8, 1>(g.Wo, g.pairs + 4*p, g.Dp, g.acc[2*p]); });
    tile("2 pairs by 4, a load a sum", 2, [&](int p) { pair_tile<2, 4, 0>(g.Wo, g.pairs + 4*p, g.Dp, g.acc[2*p]); });
    tile("2 pairs by 4, a copy a sum", 2, [&](int p) { pair_tile<2, 4, 1>(g.Wo, g.pairs + 4*p, g.Dp, g.acc[2*p]); });
    tile("4 pairs by 2, a load a sum", 4, [&](int p) { pair_tile<4, 2, 0>(g.Wo, g.pairs + 4*p, g.Dp, g.acc[2*p]); });
    tile("4 pairs by 2, a copy a sum", 4, [&](int p) { pair_tile<4, 2, 1>(g.Wo, g.pairs + 4*p, g.Dp, g.acc[2*p]); });
    tile("2 pairs by 2, a load a sum", 2, [&](int p) { pair_tile<2, 2, 0>(g.Wo, g.pairs + 4*p, g.Dp, g.acc[2*p]); });
    tile("1 pair by 4, a load a sum", 1, [&](int p) { pair_tile<1, 4, 0>(g.Wo, g.pairs + 4*p, g.Dp, g.acc[2*p]); });
    memset(g.acc, 0, sizeof(g.acc));
    parts_line(label, "the integer part alone, 32 pairs, a chunk of 2", parts_cycles(32*4, [&] {
        for (int p = 0; p < 32; p++) {
            pair_tile_int(g.Wo, g.pairs + 4*p, g.acc[2*p]);
        }
        PARTS_KEEP(g.acc);
    }));
    parts_line(label, "the integer part alone, one pair again and again", parts_cycles(32*4, [&] {
        for (int p = 0; p < 32; p++) {
            pair_tile_int(g.Wo, g.pairs, g.acc[0]);
        }
        PARTS_KEEP(g.acc);
    }));
#else
    printf("SKIP %s parts: no int8 matrix multiply in this build\n", label);
#endif

    // plain scales in the groups, so that no sum is a denormal or not a number
    const ggml_fp16_t one = ggml_fp32_to_fp16(0.01f);
    auto scales = [&](size_t sb_bytes, size_t n) {
        for (size_t off = 0; off + sb_bytes <= sizeof(g.grp); off += sb_bytes) {
            for (size_t i = 0; i < n; i += 2) {
                memcpy(g.grp + off + i, &one, 2);
            }
        }
    };
    scales(scale_bytes(SC_GRID) + part_bytes(1), 0);
    parts_block<1, SC_GRID>(label, "T3");
    scales(scale_bytes(SC_F16) + part_bytes(U5), scale_bytes(SC_F16));
    parts_block<U5, SC_F16>(label, "U27 (5-bit codes)");
    scales(scale_bytes(SC_F16) + part_bytes(P5), scale_bytes(SC_F16));
    parts_block<P5, SC_F16>(label, "P5");
}

#endif
