// fork: CPU_REPACK for the base-3 types T3_2, T3_3, U27_1 and U81_1, the five-level P5_1 and the 5-bit U27_2.
//
// Layout. Rows are taken 16 at a time. A 16-row group holds, for each 128-weight sub-block of its rows in order, the
// 16 rows' scales (T3_2: the grid codes k, 16 bytes; U27_1, U81_1: the fp16 d, 32 bytes; T3_3: the fp16 d[0] of the 16
// rows, then their d[1], 64 bytes), then each base-3 part of the sub-block (T3: one; U27_1: a, b, c; U81_1: a, b, c, e;
// U81_1's sub-block ends with 32 zero bytes, its rows' pad) as 416 bytes:
//   qh   32 bytes  row r at 2r: the part's eight qh trits, re-encoded chunk-major as two 4-trit bytes; digit c of the
//                  first byte is weight 32c + 30, of the second weight 32c + 31
//   then for each chunk c = 0..3 of 32 weights:
//   quad 64 bytes  row r at 4r: qs[4c..4c+3], whose digit n is weight 32c + 4n + i (i the byte)
//   pair 32 bytes  row r at 2r: qs[16+2c], qs[17+2c], digit n < 4 is weight 32c + 20 + n / 32c + 24 + n, digit 4 is
//                  32c + 28 / 32c + 29
// P5_1's sub-block is its 32 scale bytes (as U27_1's) and one five-level part of 608 bytes, for each chunk c:
//   A      64 bytes  row r at 4r: code word 2c, qs[8c..8c+3]; byte j holds weights 32c + j, + 4 + j, + 8 + j as the
//                    base-5 digits 0, 1, 2 of the fraction byte & 0xFE, and bit 0 is bit 0 of pair j
//   B      64 bytes  row r at 4r: code word 2c + 1, weights 32c + 12 + j, + 16 + j, + 20 + j, and bit 1 of pair j
//   masks  24 bytes  three 64-bit masks; bit k of pair j's three bits from the 48-bit field is bit lane(r, j) of mask
//                    k: 4r + j (AVX-512 builds) or the AVX2 row-half byte lane of row r (AVX2 builds)
//   Pair j (5 bits) is the fraction byte P << 3 of weights 32c + 24 + j (digit 0) and 32c + 28 + j (digit 1).
// A group is 16 times the bytes of a row and every row keeps its scale and codes, so the tensor keeps its size and
// strides (an expert of a 3-d tensor starts where it did).
//
// Kernels (AVX-512 VNNI, AVX2 with FMA and F16C, or aarch64 NEON with dotprod: see its section). The activations
// are the Q8_0 blocks the vec_dot path uses (same quantize_row_q8_0), rearranged per 32-chunk (act_chunk); every
// integer chunk sum equals the vec_dot's. A digit of byte b is d_n = ((3^n b mod 256) * 3) >> 8.
//   quads: with x_n = 3^n b mod 256, 256 d_n = 3 x_n - x_{n+1}, so sum_n d_n y_n = (3 sum_{n<5} x_n y_n -
//          sum_{n=1..5} x_n y_{n-1}) / 256: x_{n+1} is two byte adds, and both sums are vpdpbusd of the bytes against
//          4 contiguous activation bytes, 16 rows a lane
//   pairs, qh: 16-bit lanes, x << 8 times 3 per digit, the digit by vpmulhuw(x, 3), vpdpwssd against two activations
// The float part: per chunk the integer sum times the Q8_0 scale, summed over the sub-block's chunks, times the row's
// sub-block scale (the generic's order, as vec_dot); for T3_3 summed over chunks 0, 1 times d[0], then over chunks 2, 3
// times d[1] (the order of the x86 vec_dot).
// From a few columns on (DIGIT_MIN) a sub-block is instead decoded once to code bytes, 16 rows by 4 weights a vector,
// and each column costs 8 vpdpbusd a chunk (groups_dot_digits): the same integer sums and float order. Its loops are
// blocked over columns and groups (COL_BLOCK, GROUP_BLOCK) so that the activations in use stay in cache.
// AVX2 takes the digit form (group_dot_n of the AVX2 section), with vpmaddubsw (vpdpbusd with AVX-VNNI); with AVX-VNNI
// one column (decode) takes the telescoped form instead (group_dot1_t2).
// P5_1 is the same in base 5: d_n = (5 x_n) >> 8 with x_n = 5^n f mod 256, so 256 d_n = 5 x_n - x_{n+1}, two vpdpbusd
// chains for few columns (group_dot_p5); the digit form decodes in 16-bit lanes, where 5 x = (d_n << 8) | x_{n+1}.
// aarch64 with SME (Apple M4, Arm C1): from SME_MIN columns, one thread takes groups through the SME unit's fp32 outer
// products (group_dot_sme: the group decoded to a panel of floats, the columns packed to blocks of 16 floats) while
// the others take groups in the NEON digit form, from a shared counter. The SME sums are the same terms in fp32.

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "ggml-backend-impl.h"

#include "ggml-impl.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "simd-mappings.h"
#include "traits.h"
#include "repack.h"
#include "repack-fork.h"

#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <cstring>
#include <thread>
#include <utility>
#include <vector>

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
#define GGML_FORK_REPACK 1
#define GGML_FORK_REPACK_512 1
#include <immintrin.h>
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#define GGML_FORK_REPACK 1
#define GGML_FORK_REPACK_AVX2 1
#include <immintrin.h>
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
// NEON with sdot
#define GGML_FORK_REPACK 1
#define GGML_FORK_REPACK_NEON 1
#include <arm_neon.h>
#if defined(__ARM_FEATURE_MATMUL_INT8) && !defined(FORK_NEON_NO_MMLA) && (!defined(__APPLE__) || defined(FORK_NEON_MMLA))
// and the int8 matrix multiply (smmla) for the digit form: two rows by two columns an instruction. A build for Apple
// silicon (the extension is there from the M2 on) keeps the dot product forms, the ones timed on an M1: an earlier smmla
// tile measured 15 to 30 % slower than the dot product tile on an M4, and these forms have not been timed there.
// FORK_NEON_MMLA turns them on to time them; FORK_NEON_NO_MMLA turns them off on any processor.
#define GGML_FORK_REPACK_MMLA 1
#endif
#if defined(__ARM_FEATURE_SME)
// and the SME unit (Apple M4 and later, Arm C1): fp32 outer products for the prompt's many columns
#define GGML_FORK_REPACK_SME 1
#include <arm_sme.h>
#endif
#endif

#if defined(GGML_FORK_REPACK)

extern "C" {
void quantize_row_q8_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);
extern const float ggml_cpu_t3_2_grid[256];
}

namespace ggml::cpu::repack_fork {

static constexpr int ROWS       = 16;
static constexpr int SUB        = 128;  // weights of a sub-block
static constexpr int PART_BYTES = 416;  // one base-3 part of a sub-block, 16 rows

// P5_1, the five-level type, is NPARTS P5: its sub-block is one part of 4 chunks of 152 bytes (A words, B words, the
// pair field as three bit masks; see the layout notes above)
static constexpr int P5            = 0;
static constexpr int P5_CHUNK      = 152;
static constexpr int P5_PART_BYTES = 4*P5_CHUNK;

// U27_2 is NPARTS U5: one 5-bit code a weight (level + 13, 0..26; a damaged file's field can hold 27..31, which every
// path decodes as code - 13, as the reference does, and which the AVX2 int16 bound covers). Its sub-block is the 32
// scale bytes (as U27_1's) and for each chunk c = 0..3 (U5_CHUNK bytes):
//   nibbles  8 x 32 bytes  for q = 0..7, code vector q (64 codes, row r at 4r: row r's weights 32c + 4q .. 4q + 3) as
//                          nibbles: byte j holds code j & 15, and code j + 32 & 15 in its high nibble
//   bit 4    64 bytes      byte j: bit q is bit 4 of code j of vector q
// Each architecture reads its code vectors straight off it: NEON's row quads are bytes 0-15 / 16-31 of the low, then the
// high nibbles; AVX-512's 64 codes are the low nibbles, then the high; AVX2's row halves (rows 0-3 and 8-11, 4-7 and
// 12-15) are the low and high nibbles of bytes 0-15, then of 16-31.
static constexpr int U5            = 5;
static constexpr int U5_CHUNK      = 8*32 + 64;
static constexpr int U5_PART_BYTES = 4*U5_CHUNK;

static constexpr size_t part_bytes(int nparts) {
    return nparts == P5 ? P5_PART_BYTES : nparts == U5 ? U5_PART_BYTES : nparts*PART_BYTES;
}

// bytes after a sub-block's parts that keep the plain stride: U81_1's two pad bytes a row (108 bytes a block)
static constexpr size_t pad_bytes(int nparts) {
    return nparts == 4 ? 2*ROWS : 0;
}

// code = digit sum - offset: T3 -1..1, U9 -4..4, U27 -13..13, U81 -40..40, P5 -2..2
static constexpr int code_offset(int nparts) {
    return nparts == P5 ? 2 : nparts == 1 ? 1 : nparts == 2 ? 4 : nparts == 3 || nparts == U5 ? 13 : 40;
}

// the multiplier of base-3 part p of an NPARTS-part code: 3^(NPARTS - 1 - p) (part a is the most significant)
static constexpr int part_mult(int nparts, int p) {
    return p >= nparts ? 0 : p == nparts - 1 ? 1 : 3*part_mult(nparts, p + 1);
}
static_assert(part_mult(4, 0) == 27 && part_mult(4, 3) == 1 && part_mult(3, 0) == 9 && part_mult(1, 0) == 1, "part_mult");

// the scales of a sub-block: a grid code k (T3_2), an fp16 d (U27_1), or two fp16, of weights 0..63 and 64..127 (T3_3)
enum scale_kind { SC_GRID = 0, SC_F16 = 1, SC_F16X2 = 2 };

static constexpr size_t scale_bytes(int sc) {
    return sc == SC_GRID ? ROWS : sc == SC_F16 ? 2*ROWS : 4*ROWS;
}

// a 32-weight chunk of one activation column, from its Q8_0 block
struct act_chunk {
    int32_t y4[8];    // y[4n .. 4n+3] (the quads' activations), n = 0..4; then the digit form's weights 20 .. 31:
                      // (20, 24, 21, 25), (22, 26, 23, 27), (28 .. 31); P5: 20 .. 31 in order
    int32_t p[6];     // int16 pairs: the pair slot's digits 0..4 ((y[20+n], y[24+n]), then (y[28], y[29])), qh (y[30], y[31])
    int32_t ysum;     // sum of y[0..31]
    float   d;        // the Q8_0 scale
};
static_assert(sizeof(act_chunk) == 64, "act_chunk is a cache line");

static inline int32_t pk16(int lo, int hi) {
    return (int32_t) ((uint32_t) (uint16_t) (int16_t) lo | ((uint32_t) (uint16_t) (int16_t) hi << 16));
}

// natural: y4[5..7] hold y[20..31] in order (P5) instead of the trit types' digit-form order
static void act_row(const float * x, act_chunk * a, int64_t K, bool natural) {
    for (int64_t g = 0; g < K/QK8_0; g++) {
        block_q8_0 b;
        quantize_row_q8_0(x + g*QK8_0, &b, QK8_0);
        act_chunk & c = a[g];
        const int8_t * y = b.qs;
        memcpy(c.y4, y, 20);
        for (int n = 0; n < 4; n++) {
            c.p[n] = pk16(y[20 + n], y[24 + n]);
        }
        c.p[4] = pk16(y[28], y[29]);
        c.p[5] = pk16(y[30], y[31]);
        int s = 0;
        for (int i = 0; i < QK8_0; i++) {
            s += y[i];
        }
        c.ysum = s;
        c.d    = GGML_CPU_FP16_TO_FP32(b.d);
        static constexpr int yh_order[12] = {20, 24, 21, 25, 22, 26, 23, 27, 28, 29, 30, 31};
        int8_t yh[12];
        for (int i = 0; i < 12; i++) {
            yh[i] = y[natural ? 20 + i : yh_order[i]];
        }
        memcpy(c.y4 + 5, yh, sizeof(yh));
    }
}

// ----------------------------------------------------------------------------------------------------------------------
// the source layout of a sub-block

// act_chunks from one column's activations to the next: one more than its chunks. Rows of K = 2048 would be 4096 bytes
// apart and a column block's chunks would all land in the same L1 sets (64 lines on 8 or 12 ways); an odd number of
// lines apart, they spread over all of them.
static constexpr int64_t act_stride(int64_t K) {
    return K/32 + 1;
}

// The digit forms (several columns): COL_BLOCK columns share one decode of a sub-block, and GROUP_BLOCK groups take
// turns on one sub-block of the block's activations (COL_BLOCK x 256 bytes = 16 KB), which then come from L1 or L2
// for all but the first of them instead of every group streaming all the columns' activations again (for a 512-token
// prompt of 2048-wide rows that is 2 MB a group). The block's sums are kept in a scratch (GROUP_BLOCK x COL_BLOCK x
// 64 bytes) and stored once: the outputs' own columns are a multiple of 4096 bytes apart for the usual row counts and
// would share L1 sets. A block whose activations fit in L1 whole (a few columns, short rows) keeps one group a pass:
// nothing to gain, and the weights stay one stream.
// Measured on a Golden Cove server core (L1 48 KB, L2 2 MB), one thread, U27_2 [2048 -> 2048], 512 tokens: 8 groups
// 14.7 ms, 4 groups 14.9, 16 groups 15.0; blocks of 32 or 128 columns 15.2 - 15.8; one group a pass (and the columns
// 4096 bytes apart) 18.3 - 19.0.
#ifndef FORK_COL_BLOCK
#define FORK_COL_BLOCK 64
#endif
#ifndef FORK_GROUP_BLOCK
#define FORK_GROUP_BLOCK 8
#endif
static constexpr int    COL_BLOCK    = FORK_COL_BLOCK;
static constexpr int    GROUP_BLOCK  = FORK_GROUP_BLOCK;
static constexpr size_t GROUP_L1_ACT = 16*1024;
static inline int64_t group_block(int nc_block, int64_t nsub) {
    return (size_t) nc_block*nsub*4*64 <= GROUP_L1_ACT ? 1 : GROUP_BLOCK;
}

struct type_desc {
    ggml_type type;
    int       nparts;
    int       scale;  // scale_kind
};

struct sub_src {
    const uint8_t * qs[4];
    const uint8_t * qh[4];
    const uint8_t * scale;  // the k byte, the fp16 d, or the fp16 d[0], d[1]
};

static void get_sub(ggml_type type, const uint8_t * row, int64_t s, sub_src & o) {
    switch (type) {
        case GGML_TYPE_T3_2: {
            const uint8_t * blk = row + (s/4)*sizeof(block_t3_2);
            const int j = (int) (s % 4);
            o.scale = blk + offsetof(block_t3_2, k) + j;
            o.qh[0] = blk + offsetof(block_t3_2, qh) + 2*j;
            o.qs[0] = blk + offsetof(block_t3_2, qs) + 24*j;
        } break;
        case GGML_TYPE_P5_1: {
            const uint8_t * blk = row + s*sizeof(block_p5_1);
            o.scale = blk + offsetof(block_p5_1, d);
            o.qs[0] = blk + offsetof(block_p5_1, qs);
        } break;
        case GGML_TYPE_T3_3: {
            const uint8_t * blk = row + s*sizeof(block_t3_3);
            o.scale = blk + offsetof(block_t3_3, d);
            o.qh[0] = blk + offsetof(block_t3_3, qh);
            o.qs[0] = blk + offsetof(block_t3_3, qs);
        } break;
        case GGML_TYPE_U27_1: {
            const uint8_t * blk = row + s*sizeof(block_u27_1);
            o.scale = blk + offsetof(block_u27_1, d);
            o.qh[0] = blk + offsetof(block_u27_1, qha);
            o.qs[0] = blk + offsetof(block_u27_1, qsa);
            o.qh[1] = blk + offsetof(block_u27_1, qhb);
            o.qs[1] = blk + offsetof(block_u27_1, qsb);
            o.qh[2] = blk + offsetof(block_u27_1, qhc);
            o.qs[2] = blk + offsetof(block_u27_1, qsc);
        } break;
        case GGML_TYPE_U27_2: {
            const uint8_t * blk = row + s*sizeof(block_u27_2);
            o.scale = blk + offsetof(block_u27_2, d);
            o.qs[0] = blk + offsetof(block_u27_2, q);
        } break;
        case GGML_TYPE_U81_1: {
            const uint8_t * blk = row + s*sizeof(block_u81_1);
            o.scale = blk + offsetof(block_u81_1, d);
            o.qh[0] = blk + offsetof(block_u81_1, qha);
            o.qs[0] = blk + offsetof(block_u81_1, qsa);
            o.qh[1] = blk + offsetof(block_u81_1, qhb);
            o.qs[1] = blk + offsetof(block_u81_1, qsb);
            o.qh[2] = blk + offsetof(block_u81_1, qhc);
            o.qs[2] = blk + offsetof(block_u81_1, qsc);
            o.qh[3] = blk + offsetof(block_u81_1, qhe);
            o.qs[3] = blk + offsetof(block_u81_1, qse);
        } break;
        default:
            GGML_ABORT("fork repack: unexpected type");
    }
}

static int trit_digit(int b, int n) {
    static const int pw[5] = {1, 3, 9, 27, 81};
    return (((b * pw[n]) & 0xFF) * 3) >> 8;
}

// a 4-trit byte holding digits t[0..3] (digit 0 most significant), as the format stores it
static uint8_t trit_enc4(const int t[4]) {
    const int q = t[0]*27 + t[1]*9 + t[2]*3 + t[3];
    return (uint8_t) ((256*q + 80) / 81);
}

// (qh[0] | qh[1] << 8) -> the chunk-major pair (first | second << 8); every byte value decodes as the kernels decode it
static const uint16_t * qh_lut() {
    static const std::vector<uint16_t> lut = [] {
        std::vector<uint16_t> l(65536);
        for (int v = 0; v < 65536; v++) {
            int t[4][2];
            for (int h = 0; h < 2; h++) {
                const int b = (v >> (8*h)) & 0xFF;
                for (int d = 0; d < 4; d++) {
                    t[2*h + d/2][d % 2] = trit_digit(b, d);
                }
            }
            const int a[4] = {t[0][0], t[1][0], t[2][0], t[3][0]};
            const int e[4] = {t[0][1], t[1][1], t[2][1], t[3][1]};
            l[v] = (uint16_t) (trit_enc4(a) | (trit_enc4(e) << 8));
        }
        // the re-encoding keeps every digit
        for (int q = 0; q < 81; q++) {
            const int t[4] = {q/27, (q/9) % 3, (q/3) % 3, q % 3};
            const uint8_t b = trit_enc4(t);
            for (int d = 0; d < 4; d++) {
                GGML_ASSERT(trit_digit(b, d) == t[d]);
            }
        }
        return l;
    }();
    return lut.data();
}

// the bit of a P5 chunk's masks that holds pair j of row r: the kernels' byte lane of weights 24 + j / 28 + j of row r
static int p5_lane(int r, int j) {
#if defined(GGML_FORK_REPACK_512) || defined(GGML_FORK_REPACK_NEON)
    return 4*r + j;
#else
    // the AVX2 row halves: rows 0-3 and 8-11, then rows 4-7 and 12-15
    return 32*((r >> 2) & 1) + 16*(r >> 3) + 4*(r & 3) + j;
#endif
}

// row r of a P5_1 sub-block (its 38 code bytes) into the 16-row part at pd
static void repack_p5_row(uint8_t * pd, int r, const uint8_t * qs) {
    uint64_t h = 0;
    memcpy(&h, qs + 32, 6);
    for (int c = 0; c < 4; c++) {
        uint8_t * cd = pd + P5_CHUNK*c;
        memcpy(cd + 4*r,      qs + 8*c,     4);
        memcpy(cd + 64 + 4*r, qs + 8*c + 4, 4);
        for (int j = 0; j < 4; j++) {
            const int t = (int) ((h >> (12*c + 3*j)) & 7);
            const int l = p5_lane(r, j);
            for (int k = 0; k < 3; k++) {
                uint8_t & b = cd[128 + 8*k + l/8];
                b = (uint8_t) ((b & ~(1 << (l % 8))) | (((t >> k) & 1) << (l % 8)));
            }
        }
    }
}

// the 128 codes (0..31) of a U27_2 block's little-endian 5-bit stream
static void u27_2_codes(const uint8_t * q, uint8_t codes[128]) {
    for (int j = 0; j < 128; j++) {
        const int p = 5*j;
        const uint32_t v = (uint32_t) q[p >> 3] | ((uint32_t) q[(p >> 3) + 1] << 8);
        codes[j] = (uint8_t) ((v >> (p & 7)) & 31u);
    }
}

// the 128 codes (9a + 3b + c, 0..26) of a U27_1 block, from its three parts (qs[0..2], qh[0..2]: a, b, c), in weight
// order (ggml-common.h: chunk c, weight 4i + k digit i of qs[4c + k] (i < 5), 20 + k / 24 + k digit k of qs[16 + 2c] /
// qs[17 + 2c], 28 / 29 their digit 4, 30 / 31 digits 2 (c % 2), 2 (c % 2) + 1 of qh[c / 2])
static void u27_1_codes(const sub_src & ss, uint8_t codes[128]) {
    for (int j = 0; j < 128; j++) {
        codes[j] = 0;
    }
    static const int mult[3] = { 9, 3, 1 };
    for (int p = 0; p < 3; p++) {
        const uint8_t * qs = ss.qs[p];
        const uint8_t * qh = ss.qh[p];
        for (int c = 0; c < 4; c++) {
            int t[32];
            for (int i = 0; i < 5; i++) {
                for (int k = 0; k < 4; k++) {
                    t[4*i + k] = trit_digit(qs[4*c + k], i);
                }
            }
            for (int k = 0; k < 4; k++) {
                t[20 + k] = trit_digit(qs[16 + 2*c], k);
                t[24 + k] = trit_digit(qs[17 + 2*c], k);
            }
            t[28] = trit_digit(qs[16 + 2*c], 4);
            t[29] = trit_digit(qs[17 + 2*c], 4);
            t[30] = trit_digit(qh[c >> 1], 2*(c & 1));
            t[31] = trit_digit(qh[c >> 1], 2*(c & 1) + 1);
            for (int w = 0; w < 32; w++) {
                codes[32*c + w] = (uint8_t) (codes[32*c + w] + mult[p]*t[w]);
            }
        }
    }
}

// row r's 128 codes into a U5 sub-block part (see U5_CHUNK)
static void repack_u5_row(uint8_t * pd, int r, const uint8_t codes[128]) {
    for (int c = 0; c < 4; c++) {
        uint8_t * cd = pd + U5_CHUNK*c;
        for (int q = 0; q < 8; q++) {
            uint8_t * nib = cd + 32*q;
            for (int i = 0; i < 4; i++) {
                const int j = 4*r + i;
                const uint8_t u = codes[32*c + 4*q + i];
                if (j < 32) {
                    nib[j] = (uint8_t) ((nib[j] & 0xF0) | (u & 15));
                } else {
                    nib[j - 32] = (uint8_t) ((nib[j - 32] & 0x0F) | ((u & 15) << 4));
                }
                uint8_t & h = cd[256 + j];
                h = (uint8_t) ((h & ~(1 << q)) | (((u >> 4) & 1) << q));
            }
        }
    }
}

static int repack_tensor(const type_desc & td, ggml_tensor * t, const void * data, size_t data_size) {
    GGML_ASSERT(data_size == ggml_nbytes(t));
    const int64_t K     = t->ne[0];
    const int64_t nrows = ggml_nrows(t);
    const int64_t nsub  = K / SUB;
    const size_t  rsz   = ggml_row_size(t->type, K);
    const size_t  sc_bytes = scale_bytes(td.scale);
    const size_t  sb_bytes = sc_bytes + part_bytes(td.nparts) + pad_bytes(td.nparts);
    // the repacked row: the source row, or more when the layout grows (a 2-D U27_1 in U27_2's groups, 82 bytes a
    // block instead of 80: ggml_repack_fork_alloc_size gave the tensor the room)
    const size_t  rsz_dst = (size_t) nsub*sb_bytes/ROWS;
    // a row count that is not a multiple of 16 only in two dimensions: the last group is padded with zero rows (the
    // room is ggml_repack_fork_alloc_size's; their outputs are never written)
    GGML_ASSERT(K % SUB == 0 && (nrows % ROWS == 0 || (t->ne[2] == 1 && t->ne[3] == 1)));
    GGML_ASSERT((size_t) nsub*sb_bytes == ROWS*rsz_dst && rsz_dst >= rsz);
    // the room the buffer gave the tensor (ggml_repack_fork_alloc_size) holds the repacked layout
    GGML_ASSERT(t->buffer == nullptr ||
                ggml_backend_buffer_get_alloc_size(t->buffer, t) >= (size_t) ((nrows + ROWS - 1)/ROWS*ROWS)*rsz_dst);

    const uint16_t * lut = qh_lut();
    const uint8_t * src = (const uint8_t *) data;
    uint8_t * dst = (uint8_t *) t->data;
    const int64_t ngroup = (nrows + ROWS - 1)/ROWS;
    // in place and grown, a group's destination runs into the next group's source: one thread, the last group first
    const bool backward = rsz_dst != rsz && src == dst;
    // groups are independent: split them over threads (an expert tensor is ~1 GB; one thread does ~1.5 GB/s)
    const int64_t nth = backward ? 1 : std::max<int64_t>(1, std::min<int64_t>({ (int64_t) std::thread::hardware_concurrency()/2,
                                                                                 (int64_t) 16, ngroup/64 }));
    auto work = [&](int64_t g0, int64_t g1) {
        std::vector<uint8_t> tmp(ROWS*rsz);
        for (int64_t i = g0; i < g1; i++) {
            const int64_t g = backward ? g1 - 1 - (i - g0) : i;
            // the group's rows may alias its destination (data == t->data is allowed): work from a copy, zero rows
            // past the last
            const int64_t rows_g = std::min<int64_t>(ROWS, nrows - g*ROWS);
            memcpy(tmp.data(), src + g*ROWS*rsz, rows_g*rsz);
            memset(tmp.data() + rows_g*rsz, 0, (ROWS - rows_g)*rsz);
            uint8_t * gd = dst + g*ROWS*rsz_dst;
            for (int64_t s = 0; s < nsub; s++) {
                uint8_t * sb = gd + s*sb_bytes;
                memset(sb + sc_bytes + part_bytes(td.nparts), 0, pad_bytes(td.nparts));
                for (int r = 0; r < ROWS; r++) {
                    sub_src ss;
                    get_sub(t->type, tmp.data() + r*rsz, s, ss);
                    switch (td.scale) {
                        case SC_GRID:
                            sb[r] = ss.scale[0];
                            break;
                        case SC_F16:
                            memcpy(sb + 2*r, ss.scale, 2);
                            break;
                        default:
                            memcpy(sb + 2*r,          ss.scale,     2);
                            memcpy(sb + 2*ROWS + 2*r, ss.scale + 2, 2);
                            break;
                    }
                    if (td.nparts == P5) {
                        repack_p5_row(sb + sc_bytes, r, ss.qs[0]);
                    }
                    if (td.nparts == U5) {
                        uint8_t codes[128];
                        if (t->type == GGML_TYPE_U27_1) {
                            u27_1_codes(ss, codes);
                        } else {
                            u27_2_codes(ss.qs[0], codes);
                        }
                        repack_u5_row(sb + sc_bytes, r, codes);
                        continue;
                    }
                    for (int p = 0; p < td.nparts; p++) {
                        uint8_t * pd = sb + sc_bytes + p*PART_BYTES;
                        const uint8_t * qs = ss.qs[p];
                        const uint16_t qh = lut[ss.qh[p][0] | (ss.qh[p][1] << 8)];
                        pd[2*r]     = (uint8_t) (qh & 0xFF);
                        pd[2*r + 1] = (uint8_t) (qh >> 8);
                        for (int c = 0; c < 4; c++) {
                            uint8_t * quad = pd + 32 + 96*c;
                            uint8_t * pair = quad + 64;
                            memcpy(quad + 4*r, qs + 4*c, 4);
                            pair[2*r]     = qs[16 + 2*c];
                            pair[2*r + 1] = qs[17 + 2*c];
                        }
                    }
                }
            }
        }
    };
    std::vector<std::thread> threads;
    for (int64_t i = 1; i < nth; i++) {
        threads.emplace_back(work, (i*ngroup)/nth, ((i + 1)*ngroup)/nth);
    }
    work(0, ngroup/nth);
    for (auto & th : threads) {
        th.join();
    }
    return 0;
}

// ----------------------------------------------------------------------------------------------------------------------
// kernels: NC activation columns against one 16-row group

#if defined(GGML_FORK_REPACK_512)

// 3^c << 8: digit c of a qh byte
static const int16_t k_qh_mul[4] = {256, 768, 2304, 6912};

// the 16 rows' scales of a sub-block: D[0] applies to chunks 0, 1 and D[1] to chunks 2, 3 (the same unless SC_F16X2)
template <int SCALE>
static inline void sub_scales(const uint8_t * sb, __m512 D[2]) {
    if constexpr (SCALE == SC_GRID) {
        D[0] = _mm512_i32gather_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *) sb)), ggml_cpu_t3_2_grid, 4);
    } else {
        D[0] = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) sb));
    }
    if constexpr (SCALE == SC_F16X2) {
        D[1] = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (sb + 2*ROWS)));
    } else {
        D[1] = D[0];
    }
}

// out[j][0..15] = the 16 rows' dot products with column j
template <int NPARTS, int SCALE, int NC>
static void group_dot(const uint8_t * grp, int64_t nsub, const act_chunk * const * act, float * const * out) {
    constexpr size_t SCALE_BYTES = scale_bytes(SCALE);
    constexpr size_t SB_BYTES    = SCALE_BYTES + part_bytes(NPARTS) + pad_bytes(NPARTS);
    // code = sum_p mult[p] digit_p - offset
    constexpr int mult[4] = { part_mult(NPARTS, 0), part_mult(NPARTS, 1), part_mult(NPARTS, 2), part_mult(NPARTS, 3) };
    constexpr int offset  = code_offset(NPARTS);

    const __m512i three16 = _mm512_set1_epi16(3);
    __m512 rowacc[NC];
    for (int j = 0; j < NC; j++) {
        rowacc[j] = _mm512_setzero_ps();
    }
    for (int64_t s = 0; s < nsub; s++) {
        const uint8_t * sb = grp + s*SB_BYTES;
        __m512 D[2];
        sub_scales<SCALE>(sb, D);
        __m512 fsum[NC];
        for (int j = 0; j < NC; j++) {
            fsum[j] = _mm512_setzero_ps();
        }
        for (int c = 0; c < 4; c++) {
            __m512i tot[NC];
            for (int j = 0; j < NC; j++) {
                tot[j] = _mm512_set1_epi32(-offset*act[j][4*s + c].ysum);
            }
            for (int p = 0; p < NPARTS; p++) {
                const uint8_t * pd = sb + SCALE_BYTES + p*PART_BYTES;
                const uint8_t * quad = pd + 32 + 96*c;
                // quads: x_n = 3^n b (mod 256), n = 0..5
                __m512i x[6];
                x[0] = _mm512_loadu_si512((const void *) quad);
                for (int n = 1; n < 6; n++) {
                    x[n] = _mm512_add_epi8(x[n - 1], _mm512_add_epi8(x[n - 1], x[n - 1]));
                }
                // pairs: digits 0..4; qh: digit c
                __m512i dp[5];
                __m512i xp = _mm512_slli_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *) (quad + 64))), 8);
                for (int n = 0; n < 5; n++) {
                    dp[n] = _mm512_mulhi_epu16(xp, three16);
                    if (n < 4) {
                        xp = _mm512_add_epi16(xp, _mm512_add_epi16(xp, xp));
                    }
                }
                const __m512i bqh = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *) pd));
                const __m512i dq  = _mm512_mulhi_epu16(_mm512_mullo_epi16(bqh, _mm512_set1_epi16(k_qh_mul[c])), three16);
                for (int j = 0; j < NC; j++) {
                    const act_chunk & a = act[j][4*s + c];
                    __m512i A = _mm512_dpbusd_epi32(_mm512_setzero_si512(), x[0], _mm512_set1_epi32(a.y4[0]));
                    __m512i B = _mm512_dpbusd_epi32(_mm512_setzero_si512(), x[1], _mm512_set1_epi32(a.y4[0]));
                    __m512i P = _mm512_dpwssd_epi32(_mm512_setzero_si512(), dq, _mm512_set1_epi32(a.p[5]));
                    for (int n = 1; n < 5; n++) {
                        A = _mm512_dpbusd_epi32(A, x[n], _mm512_set1_epi32(a.y4[n]));
                        B = _mm512_dpbusd_epi32(B, x[n + 1], _mm512_set1_epi32(a.y4[n]));
                    }
                    for (int n = 0; n < 5; n++) {
                        P = _mm512_dpwssd_epi32(P, dp[n], _mm512_set1_epi32(a.p[n]));
                    }
                    // (3 A - B) is a multiple of 256: the quads' digit sum
                    __m512i S = _mm512_add_epi32(_mm512_srai_epi32(_mm512_sub_epi32(_mm512_add_epi32(A, _mm512_add_epi32(A, A)), B), 8), P);
                    if (mult[p] == 3) {
                        S = _mm512_add_epi32(S, _mm512_add_epi32(S, S));
                    } else if (mult[p] == 9) {
                        S = _mm512_add_epi32(S, _mm512_slli_epi32(S, 3));
                    } else if (mult[p] == 27) {
                        S = _mm512_sub_epi32(_mm512_sub_epi32(_mm512_slli_epi32(S, 5), _mm512_slli_epi32(S, 2)), S);
                    }
                    tot[j] = _mm512_add_epi32(tot[j], S);
                }
            }
            for (int j = 0; j < NC; j++) {
                fsum[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(tot[j]), _mm512_set1_ps(act[j][4*s + c].d), fsum[j]);
            }
            if (SCALE == SC_F16X2 && c == 1) {
                for (int j = 0; j < NC; j++) {
                    rowacc[j] = _mm512_fmadd_ps(fsum[j], D[0], rowacc[j]);
                    fsum[j]   = _mm512_setzero_ps();
                }
            }
        }
        for (int j = 0; j < NC; j++) {
            rowacc[j] = _mm512_fmadd_ps(fsum[j], D[1], rowacc[j]);
        }
    }
    for (int j = 0; j < NC; j++) {
        _mm512_storeu_ps(out[j], rowacc[j]);
    }
}

// ----------------------------------------------------------------------------------------------------------------------
// digit form, for many columns: a sub-block is decoded once to its codes plus the offset as bytes, then every column is
// 8 vpdpbusd a chunk. W[c][q] lane r holds row r's weights 32c + 4q .. 32c + 4q + 3 for q < 5, then (20, 24, 21, 25),
// (22, 26, 23, 27), (28 .. 31) (act_chunk::y4[5..7]). Every digit is (x >= 86) + (x >= 171) = (3 x) >> 8 of x = 3^n b mod 256
// in bytes, added in times the part's multiplier; pair and qh bytes of two chunks share a vector, and their (digit,
// digit) words are put side by side with vpermt2w. The integer chunk sums and the float order are group_dot's.

// acc += m * digit 0 of every byte of x
static inline __m512i add_digit(__m512i acc, __m512i x, __m512i m) {
    acc = _mm512_mask_add_epi8(acc, _mm512_cmpge_epu8_mask(x, _mm512_set1_epi8((char) 86)), acc, m);
    return _mm512_mask_add_epi8(acc, _mm512_cmpge_epu8_mask(x, _mm512_set1_epi8((char) 171)), acc, m);
}

static inline __m512i times3(__m512i x) {
    return _mm512_add_epi8(x, _mm512_add_epi8(x, x));
}

// dword r of chunk h of a two-chunk vector pair: word 16h + r of the first source, then of the second
struct pair_gather_idx {
    alignas(64) uint16_t v[2][32];
    constexpr pair_gather_idx() : v{} {
        for (int h = 0; h < 2; h++) {
            for (int r = 0; r < 16; r++) {
                v[h][2*r]     = (uint16_t) (16*h + r);
                v[h][2*r + 1] = (uint16_t) (32 + 16*h + r);
            }
        }
    }
};
static constexpr pair_gather_idx k_pair_gather;

template <int NPARTS, int SCALE>
static void decode_sub(const uint8_t * sb, __m512i W[4][8]) {
    constexpr size_t SCALE_BYTES = scale_bytes(SCALE);
    constexpr int mult[4] = { part_mult(NPARTS, 0), part_mult(NPARTS, 1), part_mult(NPARTS, 2), part_mult(NPARTS, 3) };
    const __mmask64 upper = 0xFFFFFFFF00000000ull;

    // D[k][n]: digit n of the pair bytes of chunks 2k (low 32 bytes) and 2k+1; DQ[k]: their qh digits
    __m512i D[2][5];
    __m512i DQ[2];
    for (int k = 0; k < 2; k++) {
        DQ[k] = _mm512_setzero_si512();
        for (int n = 0; n < 5; n++) {
            D[k][n] = _mm512_setzero_si512();
        }
    }
    for (int c = 0; c < 4; c++) {
        for (int n = 0; n < 5; n++) {
            W[c][n] = _mm512_setzero_si512();
        }
    }
    for (int p = 0; p < NPARTS; p++) {
        const uint8_t * pd = sb + SCALE_BYTES + p*PART_BYTES;
        const __m512i   m  = _mm512_set1_epi8((char) mult[p]);
        for (int c = 0; c < 4; c++) {
            __m512i x = _mm512_loadu_si512((const void *) (pd + 32 + 96*c));
            for (int n = 0; n < 5; n++) {
                W[c][n] = add_digit(W[c][n], x, m);
                if (n < 4) {
                    x = times3(x);
                }
            }
        }
        for (int k = 0; k < 2; k++) {
            __m512i x = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) (pd + 32 + 96*(2*k) + 64))),
                                           _mm256_loadu_si256((const __m256i *) (pd + 32 + 96*(2*k + 1) + 64)), 1);
            for (int n = 0; n < 5; n++) {
                D[k][n] = add_digit(D[k][n], x, m);
                if (n < 4) {
                    x = times3(x);
                }
            }
        }
        // qh (one 4-trit pair a row for all chunks): digit c for chunk c, so (qh, 3 qh), then (9 qh, 27 qh)
        const __m256i q = _mm256_loadu_si256((const __m256i *) pd);
        __m512i x = _mm512_inserti64x4(_mm512_castsi256_si512(q), q, 1);
        x = _mm512_mask_add_epi8(x, upper, x, _mm512_add_epi8(x, x));
        DQ[0] = add_digit(DQ[0], x, m);
        DQ[1] = add_digit(DQ[1], times3(times3(x)), m);
    }
    for (int c = 0; c < 4; c++) {
        const int     k  = c >> 1;
        const __m512i ix = _mm512_load_si512((const void *) k_pair_gather.v[c & 1]);
        W[c][5] = _mm512_permutex2var_epi16(D[k][0], ix, D[k][1]);
        W[c][6] = _mm512_permutex2var_epi16(D[k][2], ix, D[k][3]);
        W[c][7] = _mm512_permutex2var_epi16(D[k][4], ix, DQ[k]);
    }
}

// NT columns against a decoded sub-block s: column j's 16 sums at o + 16 j += (sum over chunks of sumi * d8) * D (D[0]
// for chunks 0, 1 and D[1] for chunks 2, 3 when HALVES)
template <int NT, bool HALVES>
static void digit_tile(const __m512i W[4][8], int offset, const act_chunk * const * act, int64_t s, const __m512 * D, float * o) {
    __m512 fsum[NT];
    for (int j = 0; j < NT; j++) {
        fsum[j] = _mm512_setzero_ps();
    }
    for (int c = 0; c < 4; c++) {
        __m512i tot[NT];
        for (int j = 0; j < NT; j++) {
            tot[j] = _mm512_set1_epi32(-offset*act[j][4*s + c].ysum);
        }
        for (int q = 0; q < 8; q++) {
            const __m512i w = W[c][q];
            for (int j = 0; j < NT; j++) {
                const act_chunk & a = act[j][4*s + c];
                tot[j] = _mm512_dpbusd_epi32(tot[j], w, _mm512_set1_epi32(a.y4[q]));
            }
        }
        for (int j = 0; j < NT; j++) {
            fsum[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(tot[j]), _mm512_set1_ps(act[j][4*s + c].d), fsum[j]);
        }
        if (HALVES && c == 1) {
            for (int j = 0; j < NT; j++) {
                _mm512_store_ps(o + ROWS*j, _mm512_fmadd_ps(fsum[j], D[0], _mm512_load_ps(o + ROWS*j)));
                fsum[j] = _mm512_setzero_ps();
            }
        }
    }
    for (int j = 0; j < NT; j++) {
        _mm512_store_ps(o + ROWS*j, _mm512_fmadd_ps(fsum[j], D[1], _mm512_load_ps(o + ROWS*j)));
    }
}

// ----------------------------------------------------------------------------------------------------------------------
// P5: a five-level digit of a fraction byte f is d_n = (5 x_n) >> 8 with x_n = 5^n f mod 256. A chunk's weights 4q ..
// 4q + 3 are digit q of the A bytes (q < 3), digit q - 3 of the B bytes (q < 6), then digit q - 6 of the pair bytes;
// the activations are in order (act_row natural).

// x * 5 (mod 256) in every byte
static inline __m512i times5(__m512i x) {
    const __m512i x2 = _mm512_add_epi8(x, x);
    return _mm512_add_epi8(x, _mm512_add_epi8(x2, x2));
}

// the pair bytes P << 3 of a P5 chunk at cd (row r at 4r): bit 3 from bit 0 of the A byte, bit 4 from the B byte's,
// bits 5..7 from the three masks
static inline __m512i p5_pairs(const uint8_t * cd, __m512i a, __m512i b) {
    const __m512i one = _mm512_set1_epi8(1);
    uint64_t pl[3];
    memcpy(pl, cd + 128, sizeof(pl));
    __m512i p = _mm512_maskz_mov_epi8(_mm512_test_epi8_mask(a, one), _mm512_set1_epi8(0x08));
    p = _mm512_mask_add_epi8(p, _mm512_test_epi8_mask(b, one), p, _mm512_set1_epi8(0x10));
    p = _mm512_mask_add_epi8(p, _cvtu64_mask64(pl[0]), p, _mm512_set1_epi8(0x20));
    p = _mm512_mask_add_epi8(p, _cvtu64_mask64(pl[1]), p, _mm512_set1_epi8(0x40));
    return _mm512_mask_add_epi8(p, _cvtu64_mask64(pl[2]), p, _mm512_set1_epi8((char) 0x80));
}

// out[j][0..15] = the 16 rows' dot products with column j, without decoding: sum_n d_n y_n = (5 sum x_n y_n -
// sum x_{n+1} y_n) / 256, two vpdpbusd chains on the fraction bytes (the trit group_dot's telescoping, in base 5)
template <int SCALE, int NC>
static void group_dot_p5(const uint8_t * grp, int64_t nsub, const act_chunk * const * act, float * const * out) {
    constexpr size_t SCALE_BYTES = scale_bytes(SCALE);
    constexpr size_t SB_BYTES    = SCALE_BYTES + P5_PART_BYTES;
    const __m512i kfe = _mm512_set1_epi8((char) 0xFE);
    __m512 rowacc[NC];
    for (int j = 0; j < NC; j++) {
        rowacc[j] = _mm512_setzero_ps();
    }
    for (int64_t s = 0; s < nsub; s++) {
        const uint8_t * sb = grp + s*SB_BYTES;
        __m512 D[2];
        sub_scales<SCALE>(sb, D);
        __m512 fsum[NC];
        for (int j = 0; j < NC; j++) {
            fsum[j] = _mm512_setzero_ps();
        }
        for (int c = 0; c < 4; c++) {
            const uint8_t * cd = sb + SCALE_BYTES + P5_CHUNK*c;
            const __m512i a = _mm512_loadu_si512((const void *) cd);
            const __m512i b = _mm512_loadu_si512((const void *) (cd + 64));
            // x[q][0], x[q][1]: x_n and x_{n+1} of the bytes of weights 4q .. 4q+3
            __m512i x[8][2];
            for (int k = 0; k < 2; k++) {
                __m512i t = _mm512_and_si512(k == 0 ? a : b, kfe);
                for (int n = 0; n < 3; n++) {
                    x[3*k + n][0] = t;
                    t = times5(t);
                    x[3*k + n][1] = t;
                }
            }
            __m512i t = p5_pairs(cd, a, b);
            for (int n = 0; n < 2; n++) {
                x[6 + n][0] = t;
                t = times5(t);
                x[6 + n][1] = t;
            }
            for (int j = 0; j < NC; j++) {
                const act_chunk & ac = act[j][4*s + c];
                __m512i A = _mm512_setzero_si512();
                __m512i B = _mm512_setzero_si512();
                for (int q = 0; q < 8; q++) {
                    const __m512i yq = _mm512_set1_epi32(ac.y4[q]);
                    A = _mm512_dpbusd_epi32(A, x[q][0], yq);
                    B = _mm512_dpbusd_epi32(B, x[q][1], yq);
                }
                // (5 A - B) / 256 is the digit sum; the codes are digit - 2
                const __m512i S = _mm512_srai_epi32(_mm512_sub_epi32(_mm512_add_epi32(A, _mm512_slli_epi32(A, 2)), B), 8);
                const __m512i tot = _mm512_sub_epi32(S, _mm512_set1_epi32(2*ac.ysum));
                fsum[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(tot), _mm512_set1_ps(ac.d), fsum[j]);
            }
            if (SCALE == SC_F16X2 && c == 1) {
                for (int j = 0; j < NC; j++) {
                    rowacc[j] = _mm512_fmadd_ps(fsum[j], D[0], rowacc[j]);
                    fsum[j]   = _mm512_setzero_ps();
                }
            }
        }
        for (int j = 0; j < NC; j++) {
            rowacc[j] = _mm512_fmadd_ps(fsum[j], D[1], rowacc[j]);
        }
    }
    for (int j = 0; j < NC; j++) {
        _mm512_storeu_ps(out[j], rowacc[j]);
    }
}

// W[n] = digit n of every byte of the fractions v, n < ND: in 16-bit lanes 5 x is (digit << 8) | the next fraction
template <int ND>
static inline void p5_digits(__m512i v, __m512i * W) {
    const __m512i lo8 = _mm512_set1_epi16(0x00FF);
    const __m512i hi8 = _mm512_set1_epi16((short) 0xFF00);
    const __m512i k5  = _mm512_set1_epi16(5);
    __m512i lo = _mm512_and_si512(v, lo8);
    __m512i hi = _mm512_srli_epi16(v, 8);
    for (int n = 0; n < ND; n++) {
        const __m512i tl = _mm512_mullo_epi16(lo, k5);
        const __m512i th = _mm512_mullo_epi16(hi, k5);
        // (th & 0xFF00) | (tl >> 8): the low bytes' digit in the low byte, the high bytes' in the high byte
        W[n] = _mm512_ternarylogic_epi32(th, hi8, _mm512_srli_epi16(tl, 8), 0xEA);
        if (n + 1 < ND) {
            lo = _mm512_and_si512(tl, lo8);
            hi = _mm512_and_si512(th, lo8);
        }
    }
}

// a P5 sub-block's digits, W[c][q] lane r = row r's weights 32c + 4q .. 32c + 4q + 3 (in order)
template <int SCALE>
static void decode_sub_p5(const uint8_t * sb, __m512i W[4][8]) {
    const __m512i kfe = _mm512_set1_epi8((char) 0xFE);
    for (int c = 0; c < 4; c++) {
        const uint8_t * cd = sb + scale_bytes(SCALE) + P5_CHUNK*c;
        const __m512i a = _mm512_loadu_si512((const void *) cd);
        const __m512i b = _mm512_loadu_si512((const void *) (cd + 64));
        p5_digits<3>(_mm512_and_si512(a, kfe), &W[c][0]);
        p5_digits<3>(_mm512_and_si512(b, kfe), &W[c][3]);
        p5_digits<2>(p5_pairs(cd, a, b), &W[c][6]);
    }
}

typedef void (*digit_tile_fn)(const __m512i W[4][8], int, const act_chunk * const *, int64_t, const __m512 *, float *);

static constexpr int DIGIT_TILE  = 8;

// fn[n - 1] = digit_tile<n>, n = 1 .. DIGIT_TILE
template <bool HALVES>
struct digit_tiles {
    digit_tile_fn fn[DIGIT_TILE];
    template <size_t... I>
    constexpr digit_tiles(std::index_sequence<I...>) : fn{ digit_tile<(int) I + 1, HALVES>... } {}
    constexpr digit_tiles() : digit_tiles(std::make_index_sequence<DIGIT_TILE>{}) {}
};
// U5: code vector q of chunk c = its nibble array's low nibbles (codes 0-31), then the high (32-63), with bit 4 from the
// bit-4 bytes (bit q of each byte). 16-bit shifts are safe here: after the mask, bit 4 of a byte only ever comes from
// its own byte for the shifts 4 - q (q <= 4) and q - 4 (q > 4).
template <int SCALE>
static void decode_sub_u5(const uint8_t * sb, __m512i W[4][8]) {
    const __m256i lo4 = _mm256_set1_epi8(0x0F);
    const __m512i b4  = _mm512_set1_epi8(0x10);
    for (int c = 0; c < 4; c++) {
        const uint8_t * cd = sb + scale_bytes(SCALE) + U5_CHUNK*c;
        const __m512i   hb = _mm512_loadu_si512((const void *) (cd + 256));
        for (int q = 0; q < 8; q++) {
            const __m256i nib = _mm256_loadu_si256((const __m256i *) (cd + 32*q));
            const __m512i n = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(nib, lo4)),
                                                 _mm256_and_si256(_mm256_srli_epi16(nib, 4), lo4), 1);
            const __m512i h = q <= 4 ? _mm512_sll_epi16(hb, _mm_cvtsi32_si128(4 - q)) : _mm512_srl_epi16(hb, _mm_cvtsi32_si128(q - 4));
            W[c][q] = _mm512_or_si512(n, _mm512_and_si512(h, b4));
        }
    }
}

// ng groups (gbytes apart) against nc columns; out[j] + g*ROWS are group g's 16 rows of column j. The blocks: see
// COL_BLOCK. Each (group, column) sum is formed in the same order whatever the block sizes.
template <int NPARTS, int SCALE>
static void groups_dot_digits(int nc, int64_t ng, const uint8_t * grp, size_t gbytes, int64_t nsub, const act_chunk * const * act, float * const * out) {
    constexpr size_t SCALE_BYTES = scale_bytes(SCALE);
    constexpr size_t SB_BYTES    = SCALE_BYTES + part_bytes(NPARTS) + pad_bytes(NPARTS);
    constexpr int offset = code_offset(NPARTS);
    static constexpr digit_tiles<SCALE == SC_F16X2> tiles;
    alignas(64) __m512i W[4][8];
    alignas(64) float acc[GROUP_BLOCK][COL_BLOCK][ROWS];
    const int64_t GB = group_block(std::min(nc, COL_BLOCK), nsub);
    for (int64_t gb = 0; gb < ng; gb += GB) {
        const int64_t ge = std::min(ng, gb + GB);
        for (int jb = 0; jb < nc; jb += COL_BLOCK) {
            const int je = std::min(nc, jb + COL_BLOCK);
            for (int64_t g = gb; g < ge; g++) {
                for (int j = jb; j < je; j++) {
                    _mm512_store_ps(acc[g - gb][j - jb], _mm512_setzero_ps());
                }
            }
            for (int64_t s = 0; s < nsub; s++) {
                for (int64_t g = gb; g < ge; g++) {
                    const uint8_t * sb = grp + g*gbytes + s*SB_BYTES;
                    __m512 D[2];
                    sub_scales<SCALE>(sb, D);
                    if constexpr (NPARTS == P5) {
                        decode_sub_p5<SCALE>(sb, W);
                    } else if constexpr (NPARTS == U5) {
                        decode_sub_u5<SCALE>(sb, W);
                    } else {
                        decode_sub<NPARTS, SCALE>(sb, W);
                    }
                    for (int j0 = jb; j0 < je; j0 += DIGIT_TILE) {
                        const int n = std::min(DIGIT_TILE, je - j0);
                        tiles.fn[n - 1](W, offset, act + j0, s, D, acc[g - gb][j0 - jb]);
                    }
                }
            }
            for (int64_t g = gb; g < ge; g++) {
                for (int j = jb; j < je; j++) {
                    _mm512_storeu_ps(out[j] + g*ROWS, _mm512_load_ps(acc[g - gb][j - jb]));
                }
            }
        }
    }
}

typedef void (*group_dot_fn)(const uint8_t *, int64_t, const act_chunk * const *, float * const *);

// columns at which the digit form takes over, by parts (measured on the T3 and U types: the decode costs about one
// column of group_dot, a digit column about half of one for T3, a quarter or less for two and three parts)
static constexpr int DIGIT_MIN[4] = {4, 3, 3, 3};
static constexpr int DIGIT_MIN_P5 = 4;

template <int NPARTS, int SCALE, int NC>
static constexpr group_dot_fn group_dot_of() {
    if constexpr (NPARTS == P5) {
        return group_dot_p5<SCALE, NC>;
    } else {
        return group_dot<NPARTS, SCALE, NC>;
    }
}

// whether nc columns take the digit form
template <int NPARTS>
static constexpr bool digit_form(int nc) {
    // U5's codes cost a few operations a vector to unpack: the digit form from one column
    return NPARTS == U5 || nc >= (NPARTS == P5 ? DIGIT_MIN_P5 : DIGIT_MIN[NPARTS == P5 || NPARTS == U5 ? 0 : NPARTS - 1]);
}

template <int NPARTS, int SCALE>
static void group_dot_n(int nc, const uint8_t * grp, int64_t nsub, const act_chunk * const * act, float * const * out) {
    if (digit_form<NPARTS>(nc)) {
        groups_dot_digits<NPARTS, SCALE>(nc, 1, grp, 0, nsub, act, out);
    } else if constexpr (NPARTS != U5) {
        static const group_dot_fn fns[4] = {
            group_dot_of<NPARTS, SCALE, 1>(), group_dot_of<NPARTS, SCALE, 2>(),
            group_dot_of<NPARTS, SCALE, 3>(), group_dot_of<NPARTS, SCALE, 4>(),
        };
        for (int j0 = 0; j0 < nc; j0 += 4) {
            const int n = nc - j0 < 4 ? nc - j0 : 4;
            fns[n - 1](grp, nsub, act + j0, out + j0);
        }
    }
}

#elif defined(GGML_FORK_REPACK_NEON)

// NEON with sdot. The 16 rows of a group are four row quads: a 16-byte vector of a quad region (row r at 4r) holds rows
// 4k .. 4k+3, so one sdot by element multiplies every row's 4 bytes with the same 4 activation bytes.
// One column (decode) telescopes as the AVX-512 group_dot: with x_n = 3^n b mod 256, 3 x_n - x_{n+1} = 256 d_n, so the
// two chains A = sum of x_n y and B = sum of x_{n+1} y give a part's sum of d y exactly, as (3 A - B) / 256. With the
// int8 matrix multiply extension the bytes go in as they are (usdot, unsigned by signed) and the codes' offset comes
// off with the activations' sum, as in the digit form. Without it the signed dot takes the bytes biased by 128: 3^n is
// odd, so (b ^ 128) 3^n = x_n + 128 (mod 256), and 3 (x_n - 128) - (x_{n+1} - 128) = 256 (d_n - 1): the chains then
// give the sum of (d - 1) y, the part's code, with no offset to take off. The pair and qh
// bytes go in as per-row lanes (P0, P1, P0, P1) and (P0, P1, Q0, Q1) with a multiplier per byte, against the digit
// form's activation order (act_chunk::y4[5..7]): weights (20, 24, 21, 25), (22, 26, 23, 27), (28, 29, 30, 31).
// Many columns: the digit form, the codes plus the offset as bytes (at most 80, so int8), 8 vectors a chunk per row
// quad, one sdot by element each per column.

// Trial switches of a timing build; 0 is the form before. FORK_TRY_A turns on the four that do not depend on the
// core.
#if defined(FORK_TRY_A)
#define FORK_TRY_MASKS 1
#define FORK_TRY_U5S 1
#define FORK_TRY_P5TBL 1
#define FORK_TRY_ZCOMB 1
#endif
#ifndef FORK_TRY_MASKS
#define FORK_TRY_MASKS 0
#endif
#ifndef FORK_TRY_U5S
#define FORK_TRY_U5S 0
#endif
#ifndef FORK_TRY_P5TBL
#define FORK_TRY_P5TBL 0
#endif
#ifndef FORK_TRY_ZCOMB
#define FORK_TRY_ZCOMB 0
#endif
#ifndef FORK_TRY_REG
#define FORK_TRY_REG 0
#endif
#ifndef FORK_TRY_TILE_MEM
#define FORK_TRY_TILE_MEM 0
#endif
#ifndef FORK_TRY_SPLIT
#define FORK_TRY_SPLIT 0
#endif
#ifndef FORK_TRY_INLINE
#define FORK_TRY_INLINE 0
#endif
#if FORK_TRY_INLINE
#define FORK_TILE_FN static inline __attribute__((always_inline))
#else
#define FORK_TILE_FN static
#endif

// a chunk's activations as two vectors: y[0..15] (lanes = digits 0..3 of the quads), then y[16..19] and the digit
// form's weights 20 .. 31
static inline void act_vecs(const act_chunk & a, int8x16_t & y0, int8x16_t & y1) {
    y0 = vld1q_s8((const int8_t *) a.y4);
    y1 = vld1q_s8((const int8_t *) (a.y4 + 4));
}

// the 16 rows' scales of a sub-block as row quads: D[0][k] for chunks 0, 1 and D[1][k] for chunks 2, 3
template <int SCALE>
static inline void sub_scales_neon(const uint8_t * sb, float32x4_t D[2][4]) {
    for (int k = 0; k < 4; k++) {
        if constexpr (SCALE == SC_GRID) {
            const float d[4] = { ggml_cpu_t3_2_grid[sb[4*k]], ggml_cpu_t3_2_grid[sb[4*k + 1]],
                                 ggml_cpu_t3_2_grid[sb[4*k + 2]], ggml_cpu_t3_2_grid[sb[4*k + 3]] };
            D[0][k] = vld1q_f32(d);
        } else {
            D[0][k] = vcvt_f32_f16(vreinterpret_f16_u8(vld1_u8(sb + 8*k)));
        }
        D[1][k] = SCALE == SC_F16X2 ? vcvt_f32_f16(vreinterpret_f16_u8(vld1_u8(sb + 2*ROWS + 8*k))) : D[0][k];
    }
}

// rows 4k .. 4k+3 of a pair or qh region (row r at 2r) as 4 words
static inline uint16x8_t row_words(const uint8_t * p, int k) {
    const uint16x4_t w = vreinterpret_u16_u8(vld1_u8(p + 8*k));
#if FORK_TRY_ZCOMB
    // only the low half is used (the zips of the low halves): zeros above it cost no operation, a copy of it does
    return vcombine_u16(w, vdup_n_u16(0));
#else
    return vcombine_u16(w, w);
#endif
}

// the per-byte multipliers of the pair lanes, [A or B chain]: (P0, P1, P0, P1) digits (0, 1), then (2, 3)
static const uint8_t k_pp_mul[2][2][16] = {
    {{ 1, 1, 3, 3,  1, 1, 3, 3,  1, 1, 3, 3,  1, 1, 3, 3}, { 9, 9,27,27,  9, 9,27,27,  9, 9,27,27,  9, 9,27,27}},
    {{ 3, 3, 9, 9,  3, 3, 9, 9,  3, 3, 9, 9,  3, 3, 9, 9}, {27,27,81,81, 27,27,81,81, 27,27,81,81, 27,27,81,81}},
};
// (P0, P1, Q0, Q1): digit 4 of the pair bytes, digit c of the qh bytes; [c][A or B chain]
static const uint8_t k_pq_mul[4][2][16] = {
    {{ 81, 81,  1,  1,  81, 81,  1,  1,  81, 81,  1,  1,  81, 81,  1,  1}, {243,243,  3,  3, 243,243,  3,  3, 243,243,  3,  3, 243,243,  3,  3}},
    {{ 81, 81,  3,  3,  81, 81,  3,  3,  81, 81,  3,  3,  81, 81,  3,  3}, {243,243,  9,  9, 243,243,  9,  9, 243,243,  9,  9, 243,243,  9,  9}},
    {{ 81, 81,  9,  9,  81, 81,  9,  9,  81, 81,  9,  9,  81, 81,  9,  9}, {243,243, 27, 27, 243,243, 27, 27, 243,243, 27, 27, 243,243, 27, 27}},
    {{ 81, 81, 27, 27,  81, 81, 27, 27,  81, 81, 27, 27,  81, 81, 27, 27}, {243,243, 81, 81, 243,243, 81, 81, 243,243, 81, 81, 243,243, 81, 81}},
};

static inline int8x16_t s8(uint8x16_t v) { return vreinterpretq_s8_u8(v); }

// A chunk's integer sum t as a float without a conversion. The sum starts at the bits of the float 2^23 + 2^22; with
// |t| < 2^22 its bits are then the float 2^23 + 2^22 + t, and taking the bias off is exact: the value a conversion
// gives, and so the same bits in every result. A conversion of 4 floats (scvtf) is two operations of the one unit that
// converts on Neoverse N2 and V3 (measured: one every two cycles); a subtract is one operation of either unit.
static constexpr int32_t SUM_BIAS_BITS = 0x4B400000;
static constexpr float   SUM_BIAS      = 12582912.0f;
// the largest sum: 32 weights, codes to 40, activations to 127 (128 would fit too)
static_assert(32*40*128 < (1 << 22), "a chunk's sum fits under the bias");
static inline float32x4_t sum_f32(int32x4_t t) {
    return vsubq_f32(vreinterpretq_f32_s32(t), vdupq_n_f32(SUM_BIAS));
}

// The address p, hidden from the compiler, so that a load from it is a load of its own. For registers that start at
// the same value: left to itself the compiler loads (or makes) the value once and copies the register, and on Neoverse
// N2 a copy of a vector register is an operation of a vector unit like any other (measured: 2 a cycle, 2 cycles; the
// compiled pair tile had 9 to 10 of them a pair of chunks, a sixth of its operations). A load takes no vector unit.
template <typename T>
static inline const T * own_load(const T * p) {
#if defined(__GNUC__)
    __asm__ volatile("" : "+r"(p));
#endif
    return p;
}
alignas(16) static const float k_zero_f32[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
// a float register that starts at zero
static inline float32x4_t zero_f32() {
#if FORK_TRY_REG
    return vdupq_n_f32(0.0f);
#else
    return vld1q_f32(own_load(k_zero_f32));
#endif
}
alignas(16) static const int32_t k_zero_s32[4] = { 0, 0, 0, 0 };
static inline int32x4_t zero_s32() {
#if FORK_TRY_REG
    return vdupq_n_s32(0);
#else
    return vld1q_s32(own_load(k_zero_s32));
#endif
}

// A value that several registers start at: stored once and loaded by each of them (own_load), or with FORK_TRY_REG
// made in one register and copied (a processor that renames a copy; there the loads and the store are the cost).
#if FORK_TRY_REG
typedef int32x4_t start_s32;
static inline void start_set(start_s32 & s, int32_t x) {
    s = vdupq_n_s32(x);
}
static inline int32x4_t start_get(const start_s32 & s) {
    return s;
}
#else
struct start_s32 {
    alignas(16) int32_t m[4];
};
static inline void start_set(start_s32 & s, int32_t x) {
    vst1q_s32(s.m, vdupq_n_s32(x));
}
static inline int32x4_t start_get(const start_s32 & s) {
    return vld1q_s32(own_load(s.m));
}
#endif

// The multipliers 3 and 5 (M = 0, 1), loaded so that the compiler does not know them: a multiply by one of them then
// stays one multiply. Knowing the 3, the compiler writes x 3 as a shift and an add: two operations for one, in
// kernels that the count of their vector operations bounds on Neoverse N2 and V3 (2 a cycle; a shift by a constant
// measured one a cycle on the N2).
alignas(16) static const uint8_t k_mul_u8[2][16] = {
    { 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3 }, { 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5 },
};
alignas(16) static const int32_t k_mul_s32[2][4] = { { 3, 3, 3, 3 }, { 5, 5, 5, 5 } };
template <int M>
static inline uint8x16_t mul_u8() {
    return vld1q_u8(own_load(k_mul_u8[M]));
}
template <int M>
static inline int32x4_t mul_s32() {
    return vld1q_s32(own_load(k_mul_s32[M]));
}

// Byte masks: row b < 8 has the bit b in every byte, then the low nibble, all ones and 0xFE. With FORK_TRY_MASKS they
// are loaded (own_load), so that the compiler does not know their values.
#define FORK_MASK_ROW(v) { v, v, v, v, v, v, v, v, v, v, v, v, v, v, v, v }
alignas(16) static const uint8_t k_byte_mask[11][16] = {
    FORK_MASK_ROW(0x01), FORK_MASK_ROW(0x02), FORK_MASK_ROW(0x04), FORK_MASK_ROW(0x08), FORK_MASK_ROW(0x10),
    FORK_MASK_ROW(0x20), FORK_MASK_ROW(0x40), FORK_MASK_ROW(0x80), FORK_MASK_ROW(0x0F), FORK_MASK_ROW(0xFF),
    FORK_MASK_ROW(0xFE),
};
#undef FORK_MASK_ROW
static constexpr int MASK_LOW = 8, MASK_ONES = 9, MASK_FE = 10;
static inline uint8x16_t byte_mask(int b) {
#if FORK_TRY_MASKS
    return vld1q_u8(own_load(k_byte_mask[b]));
#else
    return vld1q_u8(k_byte_mask[b]);
#endif
}

// The bytes of a telescoped chain and their dot product with lane LANE of y (a sum a row): unsigned as they are with
// the int8 matrix multiply extension, biased by 128 as signed bytes without it.
#if defined(GGML_FORK_REPACK_MMLA)
static constexpr bool TELE_UNSIGNED = true;
static inline uint8x16_t tele_bytes(uint8x16_t b) {
    return b;
}
template <int LANE>
static inline int32x4_t tele_dot(int32x4_t acc, uint8x16_t x, int8x16_t y) {
    return vusdotq_laneq_s32(acc, x, y, LANE);
}
#else
static constexpr bool TELE_UNSIGNED = false;
static inline uint8x16_t tele_bytes(uint8x16_t b) {
    return veorq_u8(b, vdupq_n_u8(0x80));
}
template <int LANE>
static inline int32x4_t tele_dot(int32x4_t acc, uint8x16_t x, int8x16_t y) {
    return vdotq_laneq_s32(acc, s8(x), y, LANE);
}
#endif

// A chunk's two chains end as B - m A = -256 S, S the chunk's sum of codes (m = 3; 5 for P5). A one-part type takes
// S from that as a float without a shift or a conversion: B starts at the bits of the float 2^15 + 2^14, whose last
// bit is 1/256, so that B - m A is the bits of the float 2^15 + 2^14 - S for |S| < 2^14, and taking that from
// 2^15 + 2^14 is exact: the value a conversion of S gives, and so the same bits in every result.
static constexpr int32_t TELE_BIAS_BITS = 0x47400000;
static constexpr float   TELE_BIAS      = 49152.0f;
// the largest sum: 32 weights, codes to 2 either way, activations to 127
static_assert(32*2*128 < (1 << 14), "a one-part chunk's sum of codes fits under the bias");
static inline float32x4_t tele_f32(int32x4_t q) {
    return vsubq_f32(vdupq_n_f32(TELE_BIAS), vreinterpretq_f32_s32(q));
}

// One level of a telescoped sum, the 4 row quads side by side: A += x y, x *= m, B += x y, against lane LANE of y.
// A row quad's sums are chains of dot products and its x is a chain of multiplies. Written a level at a time over the
// 4 quads, a core has 8 dot products and 4 multiplies to run at any time. Against quad by quad, one column of T3_2,
// T3_3, P5_1 and U81_1 measured 1.00 to 1.10 on Neoverse N2 (GCC 13.3 and 15.2, clang 21) and 0.96 to 1.05 on Apple
// M1. (A dot product passes its sum on in 1 cycle on Neoverse N2 and V3, which run 2 a cycle, and in 3 on the M1,
// which runs 4.)
template <int LANE>
static inline void telescope_level_neon(uint8x16_t x[4], uint8x16_t m, int8x16_t y, int32x4_t A[4], int32x4_t B[4]) {
    for (int k = 0; k < 4; k++) {
        A[k] = tele_dot<LANE>(A[k], x[k], y);
    }
    for (int k = 0; k < 4; k++) {
        x[k] = vmulq_u8(x[k], m);
    }
    for (int k = 0; k < 4; k++) {
        B[k] = tele_dot<LANE>(B[k], x[k], y);
    }
}

// the same for bytes with a multiplier a lane: A += (x ma) y, B += (x mb) y
template <int LANE>
static inline void scaled_level_neon(const uint8x16_t x[4], uint8x16_t ma, uint8x16_t mb, int8x16_t y, int32x4_t A[4], int32x4_t B[4]) {
    for (int k = 0; k < 4; k++) {
        A[k] = tele_dot<LANE>(A[k], vmulq_u8(x[k], ma), y);
    }
    for (int k = 0; k < 4; k++) {
        B[k] = tele_dot<LANE>(B[k], vmulq_u8(x[k], mb), y);
    }
}

// one column: out[0..15] = the 16 rows' dot products, telescoped (no per-digit decode). Every register that starts at
// a value loads it (own_load).
template <int NPARTS, int SCALE>
static void group_dot1_neon(const uint8_t * grp, int64_t nsub, const act_chunk * act, float * out) {
    constexpr size_t SCALE_BYTES = scale_bytes(SCALE);
    constexpr size_t SB_BYTES    = SCALE_BYTES + part_bytes(NPARTS) + pad_bytes(NPARTS);
    constexpr int mult[4] = { part_mult(NPARTS, 0), part_mult(NPARTS, 1), part_mult(NPARTS, 2), part_mult(NPARTS, 3) };
    // what the unsigned chains leave to take off: the codes' offset times the activations' sum
    constexpr int offset = TELE_UNSIGNED ? code_offset(NPARTS) : 0;
    const uint8x16_t three   = mul_u8<0>();
    const int32x4_t  three32 = mul_s32<0>();
    float32x4_t acc[4];
    for (int k = 0; k < 4; k++) {
        acc[k] = zero_f32();
    }
    for (int64_t s = 0; s < nsub; s++) {
        const uint8_t * sb = grp + s*SB_BYTES;
        float32x4_t D[2][4];
        sub_scales_neon<SCALE>(sb, D);
        float32x4_t fsum[4];
        for (int k = 0; k < 4; k++) {
            fsum[k] = zero_f32();
        }
        for (int c = 0; c < 4; c++) {
            const act_chunk & a = act[4*s + c];
            int8x16_t y0, y1;
            act_vecs(a, y0, y1);
            // one part: B's start, the float's bits (tele_f32) with the offset; more parts: the start of the codes' sum
            start_s32 start;
            start_set(start, NPARTS == 1 ? TELE_BIAS_BITS + 256*offset*a.ysum : SUM_BIAS_BITS - offset*a.ysum);
            int32x4_t tot[4];
            if constexpr (NPARTS != 1) {
                for (int k = 0; k < 4; k++) {
                    tot[k] = start_get(start);
                }
            }
            for (int p = 0; p < NPARTS; p++) {
                const uint8_t * pd   = sb + SCALE_BYTES + p*PART_BYTES;
                const uint8_t * quad = pd + 32 + 96*c;
                // quads: x_n = b 3^n, n = 0..5 (tele_bytes); pairs and qh: per-row lanes (P0, P1, P0, P1) and
                // (P0, P1, Q0, Q1). The 4 row quads go level by level (see telescope_level_neon)
                uint8x16_t x[4], pp[4], pq[4];
                int32x4_t  A[4], B[4];
                for (int k = 0; k < 4; k++) {
                    x[k] = tele_bytes(vld1q_u8(quad + 16*k));
                    const uint16x8_t pw = row_words(quad + 64, k);
                    pp[k] = tele_bytes(vreinterpretq_u8_u16(vzip1q_u16(pw, pw)));
                    pq[k] = tele_bytes(vreinterpretq_u8_u16(vzip1q_u16(pw, row_words(pd, k))));
                    A[k]  = zero_s32();
                    B[k]  = NPARTS == 1 ? start_get(start) : zero_s32();
                }
                telescope_level_neon<0>(x, three, y0, A, B);
                telescope_level_neon<1>(x, three, y0, A, B);
                telescope_level_neon<2>(x, three, y0, A, B);
                telescope_level_neon<3>(x, three, y0, A, B);
                telescope_level_neon<0>(x, three, y1, A, B);
                scaled_level_neon<1>(pp, vld1q_u8(k_pp_mul[0][0]), vld1q_u8(k_pp_mul[1][0]), y1, A, B);
                scaled_level_neon<2>(pp, vld1q_u8(k_pp_mul[0][1]), vld1q_u8(k_pp_mul[1][1]), y1, A, B);
                scaled_level_neon<3>(pq, vld1q_u8(k_pq_mul[c][0]), vld1q_u8(k_pq_mul[c][1]), y1, A, B);
                for (int k = 0; k < 4; k++) {
                    // B - 3 A = -256 S, S the part's sum of codes, exact
                    const int32x4_t q = vmlsq_s32(B[k], A[k], three32);
                    if constexpr (NPARTS == 1) {
                        fsum[k] = vfmaq_n_f32(fsum[k], tele_f32(q), a.d);
                    } else {
                        tot[k] = vmlsq_n_s32(tot[k], vshrq_n_s32(q, 8), mult[p]);
                    }
                }
            }
            if constexpr (NPARTS != 1) {
                for (int k = 0; k < 4; k++) {
                    fsum[k] = vfmaq_n_f32(fsum[k], sum_f32(tot[k]), a.d);
                }
            }
            if (SCALE == SC_F16X2 && c == 1) {
                for (int k = 0; k < 4; k++) {
                    acc[k]  = vfmaq_f32(acc[k], fsum[k], D[0][k]);
                    fsum[k] = zero_f32();
                }
            }
        }
        for (int k = 0; k < 4; k++) {
            acc[k] = vfmaq_f32(acc[k], fsum[k], D[1][k]);
        }
    }
    for (int k = 0; k < 4; k++) {
        vst1q_f32(out + 4*k, acc[k]);
    }
}

// digit 0 of every byte of x, (x >= 86) + (x >= 171), as (3 x) >> 8: x + x/2 halved (the halving add keeps the ninth
// bit), then the top two bits. Three operations for a digit; the two compares took six with their masks and adds
static inline uint8x16_t digit_neon(uint8x16_t x) {
    return vshrq_n_u8(vhaddq_u8(x, vshrq_n_u8(x, 1)), 6);
}

// a sub-block decoded to codes plus the offset: W[c][q][k] = row quad k, lane = row's weights 32c + 4q .. 4q + 3
// (q < 5), then (20, 24, 21, 25), (22, 26, 23, 27), (28, 29, 30, 31)
template <int NPARTS, int SCALE>
static void decode_sub_neon(const uint8_t * sb, uint8x16_t W[4][8][4]) {
    constexpr size_t SCALE_BYTES = scale_bytes(SCALE);
    const uint8x16_t three = mul_u8<0>();
    // DP[c][h][n]: digit n of the pair bytes of chunk c, rows 8h .. 8h+7 (two bytes a row); DQ[c][h]: their qh digit
    uint8x16_t DP[4][2][5];
    uint8x16_t DQ[4][2];
    // a code plus its offset is the parts' digits in base 3, part 0 the most significant: 3 * (the parts so far) + digit
    for (int p = 0; p < NPARTS; p++) {
        const uint8_t * pd = sb + SCALE_BYTES + p*PART_BYTES;
        for (int c = 0; c < 4; c++) {
            const uint8_t * quad = pd + 32 + 96*c;
            for (int k = 0; k < 4; k++) {
                uint8x16_t x = vld1q_u8(quad + 16*k);
                for (int n = 0; n < 5; n++) {
                    const uint8x16_t d = digit_neon(x);
                    W[c][n][k] = p == 0 ? d : vmlaq_u8(d, W[c][n][k], three);
                    if (n < 4) {
                        x = vmulq_u8(x, three);
                    }
                }
            }
            for (int h = 0; h < 2; h++) {
                uint8x16_t x = vld1q_u8(quad + 64 + 16*h);
                for (int n = 0; n < 5; n++) {
                    const uint8x16_t d = digit_neon(x);
                    DP[c][h][n] = p == 0 ? d : vmlaq_u8(d, DP[c][h][n], three);
                    if (n < 4) {
                        x = vmulq_u8(x, three);
                    }
                }
                uint8x16_t qx = vld1q_u8(pd + 16*h);
                for (int i = 0; i < c; i++) {
                    qx = vmulq_u8(qx, three);
                }
                const uint8x16_t d = digit_neon(qx);
                DQ[c][h] = p == 0 ? d : vmlaq_u8(d, DQ[c][h], three);
            }
        }
    }
    for (int c = 0; c < 4; c++) {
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

// one level of the digit form: code vectors q of the 4 row quads against lane q of every column's activations: a code
// vector is loaded once for the tile's columns
template <int NT, int Q>
static inline void digit_level_neon(const uint8x16_t Wc[8][4], const int8x16_t * y, int32x4_t t[NT][4]) {
    for (int k = 0; k < 4; k++) {
        const int8x16_t w = s8(Wc[Q][k]);
        for (int j = 0; j < NT; j++) {
            t[j][k] = vdotq_laneq_s32(t[j][k], w, y[j], Q & 3);
        }
    }
}

// NT columns against a decoded sub-block s: column j's 16 sums at o + 16 j += (sum over chunks of sumi * d8) * D (D[0]
// for chunks 0, 1 and D[1] for chunks 2, 3 when HALVES).
// A chunk's 4 NT integer sums are 8 dot products each. They are taken level by level over all the sums, not sum by
// sum, and a column's activations are two plain loads (see DIGIT_TILE_NEON for the timings).
template <int NT, bool HALVES>
FORK_TILE_FN void digit_tile_neon(const uint8x16_t W[4][8][4], int offset, const act_chunk * const * act, int64_t s,
                            const float32x4_t D[2][4], float * o) {
    float32x4_t fsum[NT][4];
    for (int j = 0; j < NT; j++) {
        for (int k = 0; k < 4; k++) {
            fsum[j][k] = zero_f32();
        }
    }
    for (int c = 0; c < 4; c++) {
        int8x16_t y0[NT], y1[NT];
        int32x4_t t[NT][4];
        // a column's start value is stored once and loaded into its 4 sums (own_load)
        start_s32 start[NT];
        for (int j = 0; j < NT; j++) {
            const act_chunk & a = act[j][4*s + c];
            act_vecs(a, y0[j], y1[j]);
            start_set(start[j], SUM_BIAS_BITS - offset*a.ysum);
            for (int k = 0; k < 4; k++) {
                t[j][k] = start_get(start[j]);
            }
        }
        digit_level_neon<NT, 0>(W[c], y0, t);
        digit_level_neon<NT, 1>(W[c], y0, t);
        digit_level_neon<NT, 2>(W[c], y0, t);
        digit_level_neon<NT, 3>(W[c], y0, t);
#if FORK_TRY_SPLIT
        // the last four levels in sums of their own, added at the end: two chains of four dot products a sum
        int32x4_t u[NT][4];
        for (int j = 0; j < NT; j++) {
            for (int k = 0; k < 4; k++) {
                u[j][k] = zero_s32();
            }
        }
        digit_level_neon<NT, 4>(W[c], y1, u);
        digit_level_neon<NT, 5>(W[c], y1, u);
        digit_level_neon<NT, 6>(W[c], y1, u);
        digit_level_neon<NT, 7>(W[c], y1, u);
        for (int j = 0; j < NT; j++) {
            for (int k = 0; k < 4; k++) {
                t[j][k] = vaddq_s32(t[j][k], u[j][k]);
            }
        }
#else
        digit_level_neon<NT, 4>(W[c], y1, t);
        digit_level_neon<NT, 5>(W[c], y1, t);
        digit_level_neon<NT, 6>(W[c], y1, t);
        digit_level_neon<NT, 7>(W[c], y1, t);
#endif
        for (int j = 0; j < NT; j++) {
            const float d = act[j][4*s + c].d;
            for (int k = 0; k < 4; k++) {
                fsum[j][k] = vfmaq_n_f32(fsum[j][k], sum_f32(t[j][k]), d);
            }
        }
        if (HALVES && c == 1) {
            for (int j = 0; j < NT; j++) {
                for (int k = 0; k < 4; k++) {
                    vst1q_f32(o + ROWS*j + 4*k, vfmaq_f32(vld1q_f32(o + ROWS*j + 4*k), fsum[j][k], D[0][k]));
                    fsum[j][k] = zero_f32();
                }
            }
        }
    }
    for (int j = 0; j < NT; j++) {
        for (int k = 0; k < 4; k++) {
            vst1q_f32(o + ROWS*j + 4*k, vfmaq_f32(vld1q_f32(o + ROWS*j + 4*k), fsum[j][k], D[1][k]));
        }
    }
}

// The same sums for a wider tile: the float sums stay in memory between the chunks (a load and a store a sum and
// chunk), so that the registers hold a chunk's 4 NT integer sums and the columns' activations: with NT = 4 that is 16
// chains of dot products side by side. Every float step is the one of digit_tile_neon, in its order.
// Chunk i of the columns: FIRST starts the float sums (at zero), LAST ends them into the output with the scales Dh.
template <int NT, bool FIRST, bool LAST>
static inline __attribute__((always_inline)) void digit_chunk_mem_neon(const uint8x16_t Wc[8][4], int offset, const act_chunk * const * act,
                                                                       int64_t i, const float32x4_t Dh[4], float fs[][ROWS], float * o) {
    int8x16_t y0[NT], y1[NT];
    int32x4_t t[NT][4];
    start_s32 start[NT];
    for (int j = 0; j < NT; j++) {
        const act_chunk & a = act[j][i];
        act_vecs(a, y0[j], y1[j]);
        start_set(start[j], SUM_BIAS_BITS - offset*a.ysum);
        for (int k = 0; k < 4; k++) {
            t[j][k] = start_get(start[j]);
        }
    }
    digit_level_neon<NT, 0>(Wc, y0, t);
    digit_level_neon<NT, 1>(Wc, y0, t);
    digit_level_neon<NT, 2>(Wc, y0, t);
    digit_level_neon<NT, 3>(Wc, y0, t);
#if FORK_TRY_SPLIT
    int32x4_t u[NT][4];
    for (int j = 0; j < NT; j++) {
        for (int k = 0; k < 4; k++) {
            u[j][k] = zero_s32();
        }
    }
    digit_level_neon<NT, 4>(Wc, y1, u);
    digit_level_neon<NT, 5>(Wc, y1, u);
    digit_level_neon<NT, 6>(Wc, y1, u);
    digit_level_neon<NT, 7>(Wc, y1, u);
    for (int j = 0; j < NT; j++) {
        for (int k = 0; k < 4; k++) {
            t[j][k] = vaddq_s32(t[j][k], u[j][k]);
        }
    }
#else
    digit_level_neon<NT, 4>(Wc, y1, t);
    digit_level_neon<NT, 5>(Wc, y1, t);
    digit_level_neon<NT, 6>(Wc, y1, t);
    digit_level_neon<NT, 7>(Wc, y1, t);
#endif
    for (int j = 0; j < NT; j++) {
        const float d = act[j][i].d;
        for (int k = 0; k < 4; k++) {
            float32x4_t f;
            if constexpr (FIRST) {
                f = zero_f32();
            } else {
                f = vld1q_f32(fs[j] + 4*k);
            }
            f = vfmaq_n_f32(f, sum_f32(t[j][k]), d);
            if constexpr (LAST) {
                vst1q_f32(o + ROWS*j + 4*k, vfmaq_f32(vld1q_f32(o + ROWS*j + 4*k), f, Dh[k]));
            } else {
                vst1q_f32(fs[j] + 4*k, f);
            }
        }
    }
}

template <int NT, bool HALVES>
FORK_TILE_FN void digit_tile_mem_neon(const uint8x16_t W[4][8][4], int offset, const act_chunk * const * act, int64_t s,
                                const float32x4_t D[2][4], float * o) {
    alignas(64) float fs[NT][ROWS];
    // two halves: chunk 1 ends the first sums (scales D[0]) and chunk 2 starts the second ones
    digit_chunk_mem_neon<NT, true,   false >(W[0], offset, act, 4*s + 0, D[0], fs, o);
    digit_chunk_mem_neon<NT, false,  HALVES>(W[1], offset, act, 4*s + 1, D[0], fs, o);
    digit_chunk_mem_neon<NT, HALVES, false >(W[2], offset, act, 4*s + 2, D[1], fs, o);
    digit_chunk_mem_neon<NT, false,  true  >(W[3], offset, act, 4*s + 3, D[1], fs, o);
}

#if defined(GGML_FORK_REPACK_MMLA)

// The digit form with smmla. One smmla multiplies 8 codes of each of two rows with 8 activations of each of two
// columns and adds the four sums to the lanes (r, j), (r, j+1), (r+1, j), (r+1, j+1) of its accumulator: the 32
// products of two dot products in one operation of the same cost (Neoverse N2 and V3 run 2 of either a cycle). The
// columns go in pairs, the codes of a chunk by octet: the weights 8e .. 8e+7 of the digit form's order, e < 4.

// a chunk of two columns: the activations by octet (column j in bytes 0..7, column j+1 in bytes 8..15), and what each
// column brings to a sum, in the order of a sum's lanes (j, j+1, j, j+1): the integer sum's start and the chunk scale
struct act_pair {
    int8_t  y[4][16];
    int32_t t0[4];
    float   d[4];
};
// the pairs of chunks a block holds: COL_BLOCK columns of one sub-block, or every sub-block of a block that fits in L1
static constexpr int PAIR_CHUNKS = std::max((COL_BLOCK/2)*4, (int) (GROUP_L1_ACT/(4*64)/2*4));
// The pairs of a block of n columns: none under MMLA_MIN columns, which go in the dot product tiles. A decoded
// sub-block's octets are 128 zips, about what one pair saves: with 2 or 3 columns a decode (an expert of a 64-token
// batch) the pair tile measured 0.97 to 0.99 of the dot product tile on Neoverse N2.
static constexpr int MMLA_MIN = 4;
static constexpr int mmla_pairs(int n) {
    return n >= MMLA_MIN ? n/2 : 0;
}
static_assert(GROUP_L1_ACT/(4*64)/2*4 <= (size_t) PAIR_CHUNKS, "the pairs of a block that fits in L1");

// sub-block s of np column pairs: o[4p + c] = chunk c of columns 2p and 2p+1
static inline void act_pairs_neon(const act_chunk * const * act, int np, int64_t s, int offset, act_pair * o) {
    for (int p = 0; p < np; p++) {
        for (int c = 0; c < 4; c++) {
            const act_chunk & a = act[2*p][4*s + c];
            const act_chunk & b = act[2*p + 1][4*s + c];
            act_pair & q = o[4*p + c];
            int8x16_t a0, a1, b0, b1;
            act_vecs(a, a0, a1);
            act_vecs(b, b0, b1);
            const int64x2_t a0d = vreinterpretq_s64_s8(a0), a1d = vreinterpretq_s64_s8(a1);
            const int64x2_t b0d = vreinterpretq_s64_s8(b0), b1d = vreinterpretq_s64_s8(b1);
            vst1q_s8(q.y[0], vreinterpretq_s8_s64(vzip1q_s64(a0d, b0d)));
            vst1q_s8(q.y[1], vreinterpretq_s8_s64(vzip2q_s64(a0d, b0d)));
            vst1q_s8(q.y[2], vreinterpretq_s8_s64(vzip1q_s64(a1d, b1d)));
            vst1q_s8(q.y[3], vreinterpretq_s8_s64(vzip2q_s64(a1d, b1d)));
            q.t0[0] = q.t0[2] = SUM_BIAS_BITS - offset*a.ysum;
            q.t0[1] = q.t0[3] = SUM_BIAS_BITS - offset*b.ysum;
            q.d[0] = q.d[2] = a.d;
            q.d[1] = q.d[3] = b.d;
        }
    }
}

// the decoded codes by octet: Wo[c][e][2k + h] = rows 4k + 2h and 4k + 2h + 1, each row's levels 2e and 2e + 1
static inline void octets_neon(const uint8x16_t W[4][8][4], uint8x16_t Wo[4][4][8]) {
    for (int c = 0; c < 4; c++) {
        for (int e = 0; e < 4; e++) {
            for (int k = 0; k < 4; k++) {
                const uint32x4_t lo = vreinterpretq_u32_u8(W[c][2*e][k]), hi = vreinterpretq_u32_u8(W[c][2*e + 1][k]);
                Wo[c][e][2*k]     = vreinterpretq_u8_u32(vzip1q_u32(lo, hi));
                Wo[c][e][2*k + 1] = vreinterpretq_u8_u32(vzip2q_u32(lo, hi));
            }
        }
    }
}

// the rows' scales in the order of a sum's lanes: Dp[h][2k + i] = rows 4k + 2i (twice) and 4k + 2i + 1 (twice)
static inline void pair_scales_neon(const float32x4_t D[2][4], float32x4_t Dp[2][8]) {
    for (int h = 0; h < 2; h++) {
        for (int k = 0; k < 4; k++) {
            Dp[h][2*k]     = vzip1q_f32(D[h][k], D[h][k]);
            Dp[h][2*k + 1] = vzip2q_f32(D[h][k], D[h][k]);
        }
    }
}

// A column pair (its 4 chunks at ap) against a decoded sub-block: the 16 rows' sums of the two columns at o, as 8
// vectors by row pair in the lane order above. Every (row, column) sum is formed as digit_tile_neon forms it: the
// integer sums are exact, and the float steps are the same in the same order.
template <bool HALVES>
FORK_TILE_FN void mmla_tile_neon(const uint8x16_t Wo[4][4][8], const act_pair * ap, const float32x4_t Dp[2][8], float * o) {
    float32x4_t fsum[8];
    for (int i = 0; i < 8; i++) {
        fsum[i] = zero_f32();
    }
    for (int c = 0; c < 4; c++) {
        const act_pair & a = ap[c];
        // each sum loads its start (own_load)
        int32x4_t t[8];
#if FORK_TRY_REG
        const int32x4_t t0 = vld1q_s32(a.t0);
#endif
        for (int i = 0; i < 8; i++) {
#if FORK_TRY_REG
            t[i] = t0;
#else
            t[i] = vld1q_s32(own_load(a.t0));
#endif
        }
        for (int e = 0; e < 4; e++) {
            const int8x16_t y = vld1q_s8(a.y[e]);
            for (int i = 0; i < 8; i++) {
                t[i] = vmmlaq_s32(t[i], s8(Wo[c][e][i]), y);
            }
        }
        const float32x4_t d = vld1q_f32(a.d);
        for (int i = 0; i < 8; i++) {
            fsum[i] = vfmaq_f32(fsum[i], sum_f32(t[i]), d);
        }
        if (HALVES && c == 1) {
            for (int i = 0; i < 8; i++) {
                vst1q_f32(o + 4*i, vfmaq_f32(vld1q_f32(o + 4*i), fsum[i], Dp[0][i]));
                fsum[i] = zero_f32();
            }
        }
    }
    for (int i = 0; i < 8; i++) {
        vst1q_f32(o + 4*i, vfmaq_f32(vld1q_f32(o + 4*i), fsum[i], Dp[1][i]));
    }
}

// a pair's sums at a (8 vectors by row pair) to the two columns' 16 rows
static inline void pair_store_neon(const float * a, float * o0, float * o1) {
    for (int k = 0; k < 4; k++) {
        const float32x4_t f0 = vld1q_f32(a + 8*k), f1 = vld1q_f32(a + 8*k + 4);
        vst1q_f32(o0 + 4*k, vuzp1q_f32(f0, f1));
        vst1q_f32(o1 + 4*k, vuzp2q_f32(f0, f1));
    }
}

#endif  // GGML_FORK_REPACK_MMLA

// P5 (five levels): fraction bytes f (a code byte & 0xFE, or a pair byte P << 3), digit n = (5 x_n) >> 8 with
// x_n = 5^n f mod 256. Biased, 5 (x_n - 128) - (x_{n+1} - 128) = 256 (d_n - 2), so the two chains give the codes' sum;
// unsigned (tele_bytes), 5 x_n - x_{n+1} = 256 d_n and the offset 2 comes off with the activations' sum.
// Weights 4q .. 4q+3 of a chunk: digit q of the A bytes (q < 3), digit q - 3 of the B bytes (q < 6), digit q - 6 of the
// pair bytes; the activations are in order (act_row natural), so lane q of (y0, y1) as for the base-3 types.

// the three masks of the chunk at cd
struct p5_masks {
#if FORK_TRY_P5TBL
    // mask m in the bytes 8..15 of its vector: the 16 bytes that end with the mask, a read inside the chunk
    uint8x16_t m[3];
    explicit p5_masks(const uint8_t * cd) {
        for (int i = 0; i < 3; i++) {
            m[i] = vld1q_u8(cd + 120 + 8*i);
        }
    }
#else
    const uint8_t * cd;
    explicit p5_masks(const uint8_t * cd_) : cd(cd_) {}
#endif
};
static_assert(120 + 8*2 + 16 == P5_CHUNK, "the last mask ends the chunk");

// the pair bytes P << 3 of row quad k of a P5 chunk: bit 3 from bit 0 of the A byte, bit 4 from the B byte's,
// bits 5..7 from the three masks (bit 4r + j of mask m is bit m of row r's pair j's high field)
static inline uint8x16_t p5_pairs_neon(const p5_masks & pm, uint8x16_t a, uint8x16_t b, int k) {
    static const uint8_t k_bits[16] = { 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128 };
#if FORK_TRY_P5TBL
    // bytes 8 + 2k and 9 + 2k of a mask's vector, eight times each: its bits 16k .. 16k+15, a byte for every bit
    static const uint8_t k_idx[4][16] = {
        {  8,  8,  8,  8,  8,  8,  8,  8,  9,  9,  9,  9,  9,  9,  9,  9 },
        { 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11 },
        { 12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13 },
        { 14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15 },
    };
#else
    static const uint8_t k_idx[16]  = { 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1 };
#endif
    // bit 0 of a under b, moved up 3: bits 3 and 4. Bits 5 to 7 hold bits of b until the masks' bits replace them.
    uint8x16_t p = vshlq_n_u8(vsliq_n_u8(a, b, 1), 3);
    for (int m = 0; m < 3; m++) {
#if FORK_TRY_P5TBL
        const uint8x16_t bytes = vqtbl1q_u8(pm.m[m], vld1q_u8(k_idx[k]));
#else
        // the mask's bits 16k .. 16k+15 (two bytes: a wider read could pass the end of the tensor)
        uint16_t v;
        memcpy(&v, pm.cd + 128 + 8*m + 2*k, sizeof(v));
        const uint8x8_t  h     = vreinterpret_u8_u16(vdup_n_u16(v));
        const uint8x16_t bytes = vqtbl1q_u8(vcombine_u8(h, h), vld1q_u8(k_idx));
#endif
        const uint8x16_t bm = vtstq_u8(bytes, vld1q_u8(k_bits));
        // bit 5 + m from the mask (all ones or zero a byte), the other bits as they are
        p = vbslq_u8(byte_mask(5 + m), bm, p);
    }
    return p;
}

// one column of a P5 group, telescoped
template <int SCALE>
static void group_dot1_p5_neon(const uint8_t * grp, int64_t nsub, const act_chunk * act, float * out) {
    constexpr size_t SCALE_BYTES = scale_bytes(SCALE);
    constexpr size_t SB_BYTES    = SCALE_BYTES + P5_PART_BYTES;
    constexpr int offset = TELE_UNSIGNED ? code_offset(P5) : 0;
    const uint8x16_t kfe    = byte_mask(MASK_FE);
    const uint8x16_t five   = mul_u8<1>();
    const int32x4_t  five32 = mul_s32<1>();
    float32x4_t acc[4];
    for (int k = 0; k < 4; k++) {
        acc[k] = zero_f32();
    }
    for (int64_t s = 0; s < nsub; s++) {
        const uint8_t * sb = grp + s*SB_BYTES;
        float32x4_t D[2][4];
        sub_scales_neon<SCALE>(sb, D);
        float32x4_t fsum[4];
        for (int k = 0; k < 4; k++) {
            fsum[k] = zero_f32();
        }
        for (int c = 0; c < 4; c++) {
            const act_chunk & ac = act[4*s + c];
            int8x16_t y0, y1;
            act_vecs(ac, y0, y1);
            const uint8_t * cd = sb + SCALE_BYTES + P5_CHUNK*c;
            // B's start: the float's bits (tele_f32) with the offset
            start_s32 start;
            start_set(start, TELE_BIAS_BITS + 256*offset*ac.ysum);
            const p5_masks pm(cd);
            // x_n, n = 0..3 (A, B bytes) and 0..2 (pairs), as tele_bytes; the 4 row quads level by level
            uint8x16_t xa[4], xb[4], xp[4];
            int32x4_t  A[4], B[4];
            for (int k = 0; k < 4; k++) {
                const uint8x16_t a = vld1q_u8(cd + 16*k);
                const uint8x16_t b = vld1q_u8(cd + 64 + 16*k);
                xa[k] = tele_bytes(vandq_u8(a, kfe));
                xb[k] = tele_bytes(vandq_u8(b, kfe));
                xp[k] = tele_bytes(p5_pairs_neon(pm, a, b, k));
                A[k]  = zero_s32();
                B[k]  = start_get(start);
            }
            telescope_level_neon<0>(xa, five, y0, A, B);
            telescope_level_neon<1>(xa, five, y0, A, B);
            telescope_level_neon<2>(xa, five, y0, A, B);
            telescope_level_neon<3>(xb, five, y0, A, B);
            telescope_level_neon<0>(xb, five, y1, A, B);
            telescope_level_neon<1>(xb, five, y1, A, B);
            telescope_level_neon<2>(xp, five, y1, A, B);
            telescope_level_neon<3>(xp, five, y1, A, B);
            for (int k = 0; k < 4; k++) {
                // B - 5 A = -256 S, S the codes' sum, exact
                fsum[k] = vfmaq_n_f32(fsum[k], tele_f32(vmlsq_s32(B[k], A[k], five32)), ac.d);
            }
            if (SCALE == SC_F16X2 && c == 1) {
                for (int k = 0; k < 4; k++) {
                    acc[k]  = vfmaq_f32(acc[k], fsum[k], D[0][k]);
                    fsum[k] = zero_f32();
                }
            }
        }
        for (int k = 0; k < 4; k++) {
            acc[k] = vfmaq_f32(acc[k], fsum[k], D[1][k]);
        }
    }
    for (int k = 0; k < 4; k++) {
        vst1q_f32(out + 4*k, acc[k]);
    }
}

// digit 0 of every fraction byte x (0..4), (x >= 52) + (x >= 103) + (x >= 154) + (x >= 205), as (5 x) >> 8: x + x/4
// halved, then the top three bits (three operations; the four compares took eight)
static inline uint8x16_t p5_digit_neon(uint8x16_t x) {
    return vshrq_n_u8(vhaddq_u8(x, vshrq_n_u8(x, 2)), 5);
}

// a P5 sub-block's digits (codes plus 2), W[c][q][k] as decode_sub_neon's, weights 4q .. 4q+3 in order
template <int SCALE>
static void decode_sub_p5_neon(const uint8_t * sb, uint8x16_t W[4][8][4]) {
    const uint8x16_t kfe  = byte_mask(MASK_FE);
    const uint8x16_t five = mul_u8<1>();
    for (int c = 0; c < 4; c++) {
        const uint8_t * cd = sb + scale_bytes(SCALE) + P5_CHUNK*c;
        const p5_masks pm(cd);
        for (int k = 0; k < 4; k++) {
            const uint8x16_t a = vld1q_u8(cd + 16*k);
            const uint8x16_t b = vld1q_u8(cd + 64 + 16*k);
            uint8x16_t xa = vandq_u8(a, kfe), xb = vandq_u8(b, kfe), xp = p5_pairs_neon(pm, a, b, k);
            for (int n = 0; n < 3; n++) {
                W[c][n][k]     = p5_digit_neon(xa);
                W[c][3 + n][k] = p5_digit_neon(xb);
                xa = vmulq_u8(xa, five);
                xb = vmulq_u8(xb, five);
            }
            W[c][6][k] = p5_digit_neon(xp);
            W[c][7][k] = p5_digit_neon(vmulq_u8(xp, five));
        }
    }
}

// U5: row quad k of code vector q of chunk c = the low (k < 2) or high nibbles of bytes 16 (k % 2) .. of its nibble array, with
// bit 4 from bit q of bit-4 bytes 16k .. 16k+15: a test of that bit gives all ones or zero, and a bit select takes
// its bit 4 and the nibble's other bits (three operations with the nibble's)
static inline uint8x16_t u5_codes_neon(const uint8_t * cd, int q, int k, uint8x16_t hb) {
    const uint8x16_t nib = vld1q_u8(cd + 32*q + 16*(k & 1));
    const uint8x16_t n   = k < 2 ? vandq_u8(nib, vdupq_n_u8(0x0F)) : vshrq_n_u8(nib, 4);
    const uint8x16_t h   = vtstq_u8(hb, vdupq_n_u8((uint8_t) (1 << q)));
    return vbslq_u8(vdupq_n_u8(0x10), h, n);
}

template <int SCALE>
static void decode_sub_u5_neon(const uint8_t * sb, uint8x16_t W[4][8][4]) {
    for (int c = 0; c < 4; c++) {
        const uint8_t * cd = sb + scale_bytes(SCALE) + U5_CHUNK*c;
        for (int k = 0; k < 4; k++) {
            const uint8x16_t hb = vld1q_u8(cd + 256 + 16*k);
            for (int q = 0; q < 8; q++) {
                W[c][q][k] = u5_codes_neon(cd, q, k, hb);
            }
        }
    }
}

// One column takes a 5-bit field u as the signed byte u - 16: the field's nibble under a high nibble of ones when bit
// 4 is clear. That is two operations a vector (a test of the inverted bit 4, then a bit select for the low nibbles or
// a shift-insert for the high ones) where the code u takes three. The level u - 13 is that byte + 3, and the 3 goes
// with the activations' sum into the start of the chunk's sum (U5_ONE_OFFSET): the same integer sum.
static constexpr int U5_ONE_OFFSET = 16 - code_offset(U5);

// vectors Q of the 4 row quads of a U5 chunk (nhb: the inverted bit-4 bytes) against lane Q of one column, side by side
// (one column of U27_1 and U27_2 against quad by quad: 1.04 to 1.10 on Neoverse N2, 1.01 to 1.03 on Apple M1)
template <int Q>
static inline void u5_level_neon(const uint8_t * cd, const uint8x16_t nhb[4], uint8x16_t low, int8x16_t y, int32x4_t t[4]) {
    const uint8x16_t bit = byte_mask(Q);
    for (int k = 0; k < 4; k++) {
        const uint8x16_t nib = vld1q_u8(cd + 32*Q + 16*(k & 1));
        const uint8x16_t top = vtstq_u8(nhb[k], bit);
        const uint8x16_t w   = k < 2 ? vbslq_u8(low, nib, top) : vsriq_n_u8(top, nib, 4);
        t[k] = vdotq_laneq_s32(t[k], s8(w), y, Q & 3);
    }
}

// The same signed bytes for the digit form (several columns): W[c][q][k] = u - 16, two operations a code vector where
// the code u takes three. The tiles then take -U5_ONE_OFFSET as the codes' offset: the same integer sums.
template <int SCALE>
static void decode_sub_u5s_neon(const uint8_t * sb, uint8x16_t W[4][8][4]) {
    for (int c = 0; c < 4; c++) {
        const uint8_t * cd = sb + scale_bytes(SCALE) + U5_CHUNK*c;
        const uint8x16_t ones = byte_mask(MASK_ONES), low = byte_mask(MASK_LOW);
        uint8x16_t nhb[4];
        for (int k = 0; k < 4; k++) {
            nhb[k] = veorq_u8(vld1q_u8(cd + 256 + 16*k), ones);
        }
        for (int q = 0; q < 8; q++) {
            const uint8x16_t bit = byte_mask(q);
            for (int k = 0; k < 4; k++) {
                const uint8x16_t nib = vld1q_u8(cd + 32*q + 16*(k & 1));
                const uint8x16_t top = vtstq_u8(nhb[k], bit);
                W[c][q][k] = k < 2 ? vbslq_u8(low, nib, top) : vsriq_n_u8(top, nib, 4);
            }
        }
    }
}

// one column of a U5 group: each row quad's 8 vectors unpacked into registers and used at once (the digit form's
// sums and float order)
template <int SCALE>
static void group_dot1_u5_neon(const uint8_t * grp, int64_t nsub, const act_chunk * act, float * out) {
    constexpr size_t SB_BYTES = scale_bytes(SCALE) + U5_PART_BYTES;
    float32x4_t acc[4];
    for (int k = 0; k < 4; k++) {
        acc[k] = zero_f32();
    }
    for (int64_t s = 0; s < nsub; s++) {
        const uint8_t * sb = grp + s*SB_BYTES;
        float32x4_t D[2][4];
        sub_scales_neon<SCALE>(sb, D);
        float32x4_t fsum[4];
        for (int k = 0; k < 4; k++) {
            fsum[k] = zero_f32();
        }
        for (int c = 0; c < 4; c++) {
            const act_chunk & a = act[4*s + c];
            int8x16_t y0, y1;
            act_vecs(a, y0, y1);
            const uint8_t * cd = sb + scale_bytes(SCALE) + U5_CHUNK*c;
            // the sums' start is stored once and loaded by each (own_load)
            start_s32 start;
            start_set(start, SUM_BIAS_BITS + U5_ONE_OFFSET*a.ysum);
            // the bit-4 bytes inverted: by an exclusive or with ones that the compiler does not know (FORK_TRY_MASKS)
            const uint8x16_t ones = byte_mask(MASK_ONES), low = byte_mask(MASK_LOW);
            uint8x16_t hb[4];
            int32x4_t  t[4];
            for (int k = 0; k < 4; k++) {
                hb[k] = veorq_u8(vld1q_u8(cd + 256 + 16*k), ones);
                t[k]  = start_get(start);
            }
            u5_level_neon<0>(cd, hb, low, y0, t);
            u5_level_neon<1>(cd, hb, low, y0, t);
            u5_level_neon<2>(cd, hb, low, y0, t);
            u5_level_neon<3>(cd, hb, low, y0, t);
            u5_level_neon<4>(cd, hb, low, y1, t);
            u5_level_neon<5>(cd, hb, low, y1, t);
            u5_level_neon<6>(cd, hb, low, y1, t);
            u5_level_neon<7>(cd, hb, low, y1, t);
            for (int k = 0; k < 4; k++) {
                fsum[k] = vfmaq_n_f32(fsum[k], sum_f32(t[k]), a.d);
            }
            if (SCALE == SC_F16X2 && c == 1) {
                for (int k = 0; k < 4; k++) {
                    acc[k]  = vfmaq_f32(acc[k], fsum[k], D[0][k]);
                    fsum[k] = zero_f32();
                }
            }
        }
        for (int k = 0; k < 4; k++) {
            acc[k] = vfmaq_f32(acc[k], fsum[k], D[1][k]);
        }
    }
    for (int k = 0; k < 4; k++) {
        vst1q_f32(out + 4*k, acc[k]);
    }
}

// columns at which the digit form takes over, measured on Neoverse V2 (Graviton4), T-Qwen4 [2048 -> 512], 8 experts:
// one-part types (T3, P5) 3 (two columns: telescoped 697 / 970 us against the digit form's 869 / 1010), more parts 2
// (U27_1, two columns: 1791 digit against 2099 telescoped; U81_1 2249 against 2779)
static constexpr int digit_min_neon(int nparts) {
    return nparts == P5 || nparts == 1 ? 3 : 2;
}
// (U5 takes its unpacked codes from one column: group_dot1_u5_neon, then the digit form)
// The columns of a tile: 2 (a last odd column goes alone). Measured against the sum-by-sum form on U27_1
// [2048 -> 12288], 512 columns, one thread, for widths 1 / 2 / 3 / 4: Neoverse N2 with GCC 15.2 1.07 / 1.18 / 1.17 /
// 1.15, with GCC 13.3 1.01 / 1.11 / 1.13 / 1.12, with clang 21 1.02 / 1.11 / 1.11 / 1.04; Apple M1 with Apple clang 21
// 0.85 / 1.17 / 1.05 / 0.97. A build can set another width to time it.
#ifndef FORK_NEON_TILE
#define FORK_NEON_TILE 2
#endif
static constexpr int DIGIT_TILE_NEON  = FORK_NEON_TILE;

// whether nc columns take the digit form
template <int NPARTS>
static constexpr bool digit_form(int nc) {
    return NPARTS == U5 ? nc > 1 : nc >= digit_min_neon(NPARTS);
}

// ng groups (gbytes apart) against nc columns; out[j] + g*ROWS are group g's 16 rows of column j. The blocks: see
// COL_BLOCK. Each (group, column) sum is formed in the same order whatever the block sizes.
template <int NPARTS, int SCALE>
static void groups_dot_digits(int nc, int64_t ng, const uint8_t * grp, size_t gbytes, int64_t nsub, const act_chunk * const * act, float * const * out) {
    constexpr size_t SCALE_BYTES = scale_bytes(SCALE);
    constexpr size_t SB_BYTES    = SCALE_BYTES + part_bytes(NPARTS) + pad_bytes(NPARTS);
#if FORK_TRY_U5S
    constexpr int offset = NPARTS == U5 ? -U5_ONE_OFFSET : code_offset(NPARTS);
#else
    constexpr int offset = code_offset(NPARTS);
#endif
    uint8x16_t W[4][8][4];
    alignas(64) float acc[GROUP_BLOCK][COL_BLOCK][ROWS];
    const int64_t GB = group_block(std::min(nc, COL_BLOCK), nsub);
#if defined(GGML_FORK_REPACK_MMLA)
    // The columns of a block go in pairs (mmla_pairs; a last odd column alone, with sdot); a pair's sums are kept by
    // row pair in the scratch and sorted into the two columns when the block is stored. A block's pairs are made once
    // for its groups: for the sub-block at hand, or (a block that fits in L1, one group a pass) for every sub-block
    // before the first group.
    uint8x16_t Wo[4][4][8];
    alignas(64) act_pair pairs[PAIR_CHUNKS];
    const bool whole = GB == 1 && nc <= COL_BLOCK;
    if (whole) {
        for (int64_t s = 0; s < nsub; s++) {
            act_pairs_neon(act, mmla_pairs(nc), s, offset, pairs + s*mmla_pairs(nc)*4);
        }
    }
#endif
    for (int64_t gb = 0; gb < ng; gb += GB) {
        const int64_t ge = std::min(ng, gb + GB);
        for (int jb = 0; jb < nc; jb += COL_BLOCK) {
            const int je = std::min(nc, jb + COL_BLOCK);
            memset(acc, 0, (size_t) (ge - gb)*sizeof(acc[0]));
#if defined(GGML_FORK_REPACK_MMLA)
            const int np = mmla_pairs(je - jb);
#endif
            for (int64_t s = 0; s < nsub; s++) {
#if defined(GGML_FORK_REPACK_MMLA)
                const act_pair * ap = pairs;
                if (whole) {
                    ap = pairs + s*np*4;
                } else {
                    act_pairs_neon(act + jb, np, s, offset, pairs);
                }
#endif
                for (int64_t g = gb; g < ge; g++) {
                    const uint8_t * sb = grp + g*gbytes + s*SB_BYTES;
                    float32x4_t D[2][4];
                    sub_scales_neon<SCALE>(sb, D);
                    if constexpr (NPARTS == P5) {
                        decode_sub_p5_neon<SCALE>(sb, W);
                    } else if constexpr (NPARTS == U5) {
#if FORK_TRY_U5S
                        decode_sub_u5s_neon<SCALE>(sb, W);
#else
                        decode_sub_u5_neon<SCALE>(sb, W);
#endif
                    } else {
                        decode_sub_neon<NPARTS, SCALE>(sb, W);
                    }
                    int j0 = jb;
#if defined(GGML_FORK_REPACK_MMLA)
                    if (np > 0) {
                        float32x4_t Dp[2][8];
                        octets_neon(W, Wo);
                        pair_scales_neon(D, Dp);
                        for (int p = 0; p < np; p++) {
                            mmla_tile_neon<SCALE == SC_F16X2>(Wo, ap + 4*p, Dp, acc[g - gb][2*p]);
                        }
                        j0 += 2*np;
                    }
#endif
                    for (; j0 + DIGIT_TILE_NEON <= je; j0 += DIGIT_TILE_NEON) {
#if FORK_TRY_TILE_MEM
                        digit_tile_mem_neon<DIGIT_TILE_NEON, SCALE == SC_F16X2>(W, offset, act + j0, s, D, acc[g - gb][j0 - jb]);
#else
                        digit_tile_neon<DIGIT_TILE_NEON, SCALE == SC_F16X2>(W, offset, act + j0, s, D, acc[g - gb][j0 - jb]);
#endif
                    }
                    if constexpr (DIGIT_TILE_NEON > 2) {
                        for (; j0 + 2 <= je; j0 += 2) {
                            digit_tile_neon<2, SCALE == SC_F16X2>(W, offset, act + j0, s, D, acc[g - gb][j0 - jb]);
                        }
                    }
                    if (j0 < je) {
                        digit_tile_neon<1, SCALE == SC_F16X2>(W, offset, act + j0, s, D, acc[g - gb][j0 - jb]);
                    }
                }
            }
            for (int64_t g = gb; g < ge; g++) {
                int j = jb;
#if defined(GGML_FORK_REPACK_MMLA)
                for (; j < jb + 2*np; j += 2) {
                    pair_store_neon(acc[g - gb][j - jb], out[j] + g*ROWS, out[j + 1] + g*ROWS);
                }
#endif
                for (; j < je; j++) {
                    memcpy(out[j] + g*ROWS, acc[g - gb][j - jb], ROWS*sizeof(float));
                }
            }
        }
    }
}

template <int NPARTS, int SCALE>
static void group_dot_n(int nc, const uint8_t * grp, int64_t nsub, const act_chunk * const * act, float * const * out) {
    if (digit_form<NPARTS>(nc)) {
        groups_dot_digits<NPARTS, SCALE>(nc, 1, grp, 0, nsub, act, out);
        return;
    }
    for (int j = 0; j < nc; j++) {
        if constexpr (NPARTS == P5) {
            group_dot1_p5_neon<SCALE>(grp, nsub, act[j], out[j]);
        } else if constexpr (NPARTS == U5) {
            group_dot1_u5_neon<SCALE>(grp, nsub, act[j], out[j]);
        } else {
            group_dot1_neon<NPARTS, SCALE>(grp, nsub, act[j], out[j]);
        }
    }
}

#if defined(GGML_FORK_REPACK_SME)

// SME, from SME_MIN columns (the prompt). The SME unit's fp32 outer product (FMOPA) adds a 16-row by 16-column block
// of products a weight: the rows from a vector of the 16 rows' weights, the columns from a vector of 16 columns'
// activations. Both operands are the digit form's factors as exact floats: the code times the row's scale (at most
// 7 + 11 significant bits; T3_2's grid values times -1, 0, 1) and the Q8_0 activation times its scale (8 + 11 bits).
// Each product is rounded once and the sums run over the whole row in fp32 (ZA), where the NEON digit form sums each
// chunk in int32 first: the same terms, another rounding and float order. A 16-row group is decoded once (NEON) to a panel of these
// floats, weight-major; the columns are converted once per product and thread to blocks of 16 (pack_sme); four ZA
// tiles take 64 columns a pass, or split K for fewer columns so that consecutive products do not wait on one tile.
// columns from which the SME thread takes a product or an expert (Apple M4: T3_2 / P5_1 / U27_1 [2048 -> 512] at 16
// columns 1545 / 1665 / 2128 us against the NEON digit form's 1526 / 1119 / 1463, at 32 1736 / 1855 / 2275 against
// 1884 / 2012 / 2370). The SME unit is shared by a cluster's cores and one thread keeps it busy, so one thread (the
// first) takes the SME path while the others take groups in the NEON digit form. The split is fixed for a given thread
// count (sme_share), so outputs are bitwise reproducible for a given thread count; another thread count changes which
// groups take the SME path, and so their float order.
static constexpr int SME_MIN = 32;

// one thread on the SME unit does about the work of SME_SPEED threads in the NEON digit form (M4, [2048 -> 2048] x 512
// columns: 4.4 against ~20 ms a thread); with nth threads it takes this share of nt tasks
static constexpr int SME_SPEED = 5;
static int64_t sme_share(int64_t nt, int nth) {
    return nth <= 1 ? nt : nt*SME_SPEED/(SME_SPEED + nth - 1);
}

// the SME code takes a 512-bit streaming vector (16 floats: the 16-row tiles, the 16-column blocks); the architecture
// allows 128 .. 2048 bits. sme_ok() reads the length once, on the first thread that asks, and any other length takes
// the NEON paths. On Linux the length is per thread (prctl PR_SME_SET_VL): mopa_sme checks it again on its own thread
// and aborts on another length (a thread whose length changed after that first read).
__arm_locally_streaming static uint64_t sme_vector_words() {
    return svcntsw();
}
static bool sme_ok() {
    static const bool ok = sme_vector_words() == 16;
    return ok;
}

// weight t of a chunk in the digit form's order (lane t of act_vecs's y0, y1) as 4 column floats a vector, 4 columns
// at a time: A[(b*K + t)*16 + j % 16] for the columns of block b; columns nc .. of the last block are zero. Columns
// j0 .. j1 (multiples of 4) of the (nc + 15)/16 blocks.
static void pack_sme(int nc, const act_chunk * const * act, int64_t nchunk, float * A, int jb, int je) {
    const int64_t K = nchunk*QK8_0;
    for (int j0 = jb; j0 < je; j0 += 4) {
        float * dst = A + (size_t) (j0/16)*K*16 + (j0 % 16);
        for (int64_t g = 0; g < nchunk; g++) {
            // v[j][m]: column j0 + j, act-order weights 4m .. 4m+3
            float32x4_t v[4][8];
            for (int j = 0; j < 4; j++) {
                if (j0 + j >= nc) {
                    for (int m = 0; m < 8; m++) {
                        v[j][m] = vdupq_n_f32(0.0f);
                    }
                    continue;
                }
                const act_chunk & a = act[j0 + j][g];
                int8x16_t y0, y1;
                act_vecs(a, y0, y1);
                const int16x8_t h[4] = { vmovl_s8(vget_low_s8(y0)), vmovl_high_s8(y0), vmovl_s8(vget_low_s8(y1)),
                                         vmovl_high_s8(y1) };
                for (int m = 0; m < 8; m++) {
                    const int16x8_t hm = h[m/2];
                    const int32x4_t w  = m % 2 ? vmovl_high_s16(hm) : vmovl_s16(vget_low_s16(hm));
                    v[j][m] = vmulq_n_f32(vcvtq_f32_s32(w), a.d);
                }
            }
            for (int m = 0; m < 8; m++) {
                // transpose: column j's weights 4m .. 4m+3 -> weight 4m + i's columns j0 .. j0+3
                const float32x4_t t01a = vtrn1q_f32(v[0][m], v[1][m]), t01b = vtrn2q_f32(v[0][m], v[1][m]);
                const float32x4_t t23a = vtrn1q_f32(v[2][m], v[3][m]), t23b = vtrn2q_f32(v[2][m], v[3][m]);
                const float64x2_t a0 = vreinterpretq_f64_f32(t01a), a1 = vreinterpretq_f64_f32(t01b);
                const float64x2_t b0 = vreinterpretq_f64_f32(t23a), b1 = vreinterpretq_f64_f32(t23b);
                float * o = dst + (g*QK8_0 + 4*m)*16;
                vst1q_f32(o + 0*16, vreinterpretq_f32_f64(vzip1q_f64(a0, b0)));
                vst1q_f32(o + 1*16, vreinterpretq_f32_f64(vzip1q_f64(a1, b1)));
                vst1q_f32(o + 2*16, vreinterpretq_f32_f64(vzip2q_f64(a0, b0)));
                vst1q_f32(o + 3*16, vreinterpretq_f32_f64(vzip2q_f64(a1, b1)));
            }
        }
    }
}

// a group's weights as floats, weight-major in the digit form's order: P[t*16 + r], t = 128 s + 32 c + 4 q + i
template <int NPARTS, int SCALE>
static void panel_sme(const uint8_t * grp, int64_t nsub, float * P) {
    constexpr size_t SCALE_BYTES = scale_bytes(SCALE);
    constexpr size_t SB_BYTES    = NPARTS == P5 ? SCALE_BYTES + P5_PART_BYTES
                                                : SCALE_BYTES + part_bytes(NPARTS) + pad_bytes(NPARTS);
    constexpr int offset = code_offset(NPARTS);
    // byte i of each row of a row quad, zero-extended to the row's 32-bit lane
    static const uint8_t k_col[4][16] = {
        { 0, 255, 255, 255, 4, 255, 255, 255,  8, 255, 255, 255, 12, 255, 255, 255 },
        { 1, 255, 255, 255, 5, 255, 255, 255,  9, 255, 255, 255, 13, 255, 255, 255 },
        { 2, 255, 255, 255, 6, 255, 255, 255, 10, 255, 255, 255, 14, 255, 255, 255 },
        { 3, 255, 255, 255, 7, 255, 255, 255, 11, 255, 255, 255, 15, 255, 255, 255 },
    };
    const uint8x16_t col[4] = { vld1q_u8(k_col[0]), vld1q_u8(k_col[1]), vld1q_u8(k_col[2]), vld1q_u8(k_col[3]) };
    uint8x16_t W[4][8][4];
    for (int64_t s = 0; s < nsub; s++) {
        const uint8_t * sb = grp + s*SB_BYTES;
        float32x4_t D[2][4];
        sub_scales_neon<SCALE>(sb, D);
        if constexpr (NPARTS == P5) {
            decode_sub_p5_neon<SCALE>(sb, W);
        } else if constexpr (NPARTS == U5) {
            decode_sub_u5_neon<SCALE>(sb, W);
        } else {
            decode_sub_neon<NPARTS, SCALE>(sb, W);
        }
        for (int c = 0; c < 4; c++) {
            for (int k = 0; k < 4; k++) {
                const float32x4_t dk = D[c < 2 ? 0 : 1][k];
                // (u - offset) d = u d - offset d, exact
                const float32x4_t nk = vmulq_n_f32(dk, (float) -offset);
                for (int q = 0; q < 8; q++) {
                    const uint8x16_t v = W[c][q][k];
                    float * o = P + (s*SUB + 32*c + 4*q)*16 + 4*k;
                    for (int i = 0; i < 4; i++) {
                        const float32x4_t u = vcvtq_f32_u32(vreinterpretq_u32_u8(vqtbl1q_u8(v, col[i])));
                        vst1q_f32(o + i*16, vfmaq_f32(nk, u, dk));
                    }
                }
            }
        }
    }
}

// the products of a panel and NB blocks of 16 packed columns (block stride K*16 floats); out[j] gets the 16 rows of
// column j < nvalid. NB 4: tile b is block b. NB 2: tiles b and b + 2 take the even and odd weights of block b. NB 1:
// tile t % 4 takes weight t. Every SME_KB weights the tiles are added to the outputs (the first time stored) and
// cleared: a float sum of K one-rounded products drifts by up to K rounding steps when the terms share a sign (T3_2
// K = 5120, codes and activations all +1, 2560 a tile: nmse 1.2e-10 against the exact sum), so no chain in a tile is
// longer than SME_KB. The flushes cost about 4 % (M4, U27_1 [2048 -> 2048], 512 columns: 4.55 against 4.37 ms).
// The loops are written as the compiler schedules them best here: loading the operands of two steps ahead of their
// products measured 22 % slower (5.34 ms).
static constexpr int64_t SME_KB = 512;

template <int NB>
__arm_new("za") __arm_locally_streaming
static void mopa_sme(const float * P, const float * A, int64_t K, float * const * out, int nvalid) {
    GGML_ASSERT(svcntsw() == 16);
    const svbool_t pg = svptrue_b32();
    const svfloat32_t z = svdup_n_f32(0.0f);
    const float * A0 = A;
    const float * A1 = A + K*16;
    const float * A2 = A + 2*K*16;
    const float * A3 = A + 3*K*16;
    for (int64_t k0 = 0; k0 < K; k0 += SME_KB) {
        const int64_t k1 = std::min(K, k0 + SME_KB);
        const bool first = k0 == 0;
        svzero_za();
        if constexpr (NB == 4) {
            for (int64_t t = k0; t < k1; t++) {
                const svfloat32_t w = svld1_f32(pg, P + 16*t);
                svmopa_za32_f32_m(0, pg, pg, w, svld1_f32(pg, A0 + 16*t));
                svmopa_za32_f32_m(1, pg, pg, w, svld1_f32(pg, A1 + 16*t));
                svmopa_za32_f32_m(2, pg, pg, w, svld1_f32(pg, A2 + 16*t));
                svmopa_za32_f32_m(3, pg, pg, w, svld1_f32(pg, A3 + 16*t));
            }
            for (int c = 0; c < 16; c++) {
                for (int b = 0; b < 4; b++) {
                    const int j = 16*b + c;
                    if (j < nvalid) {
                        const svfloat32_t v = b == 0 ? svread_ver_za32_f32_m(z, pg, 0, c)
                                            : b == 1 ? svread_ver_za32_f32_m(z, pg, 1, c)
                                            : b == 2 ? svread_ver_za32_f32_m(z, pg, 2, c)
                                                     : svread_ver_za32_f32_m(z, pg, 3, c);
                        svst1_f32(pg, out[j], first ? v : svadd_f32_x(pg, svld1_f32(pg, out[j]), v));
                    }
                }
            }
        } else if constexpr (NB == 2) {
            for (int64_t t = k0; t < k1; t += 2) {
                const svfloat32_t w0 = svld1_f32(pg, P + 16*t);
                const svfloat32_t w1 = svld1_f32(pg, P + 16*(t + 1));
                svmopa_za32_f32_m(0, pg, pg, w0, svld1_f32(pg, A0 + 16*t));
                svmopa_za32_f32_m(1, pg, pg, w0, svld1_f32(pg, A1 + 16*t));
                svmopa_za32_f32_m(2, pg, pg, w1, svld1_f32(pg, A0 + 16*(t + 1)));
                svmopa_za32_f32_m(3, pg, pg, w1, svld1_f32(pg, A1 + 16*(t + 1)));
            }
            for (int c = 0; c < 16; c++) {
                if (c < nvalid) {
                    const svfloat32_t v = svadd_f32_x(pg, svread_ver_za32_f32_m(z, pg, 0, c), svread_ver_za32_f32_m(z, pg, 2, c));
                    svst1_f32(pg, out[c], first ? v : svadd_f32_x(pg, svld1_f32(pg, out[c]), v));
                }
                if (16 + c < nvalid) {
                    const svfloat32_t v = svadd_f32_x(pg, svread_ver_za32_f32_m(z, pg, 1, c), svread_ver_za32_f32_m(z, pg, 3, c));
                    svst1_f32(pg, out[16 + c], first ? v : svadd_f32_x(pg, svld1_f32(pg, out[16 + c]), v));
                }
            }
        } else {
            for (int64_t t = k0; t < k1; t += 4) {
                svmopa_za32_f32_m(0, pg, pg, svld1_f32(pg, P + 16*t),       svld1_f32(pg, A0 + 16*t));
                svmopa_za32_f32_m(1, pg, pg, svld1_f32(pg, P + 16*(t + 1)), svld1_f32(pg, A0 + 16*(t + 1)));
                svmopa_za32_f32_m(2, pg, pg, svld1_f32(pg, P + 16*(t + 2)), svld1_f32(pg, A0 + 16*(t + 2)));
                svmopa_za32_f32_m(3, pg, pg, svld1_f32(pg, P + 16*(t + 3)), svld1_f32(pg, A0 + 16*(t + 3)));
            }
            for (int c = 0; c < 16 && c < nvalid; c++) {
                const svfloat32_t s01 = svadd_f32_x(pg, svread_ver_za32_f32_m(z, pg, 0, c), svread_ver_za32_f32_m(z, pg, 1, c));
                const svfloat32_t s23 = svadd_f32_x(pg, svread_ver_za32_f32_m(z, pg, 2, c), svread_ver_za32_f32_m(z, pg, 3, c));
                const svfloat32_t v   = svadd_f32_x(pg, s01, s23);
                svst1_f32(pg, out[c], first ? v : svadd_f32_x(pg, svld1_f32(pg, out[c]), v));
            }
        }
    }
}

// one group against nc packed columns
template <int NPARTS, int SCALE>
static void group_dot_sme(int nc, const uint8_t * grp, int64_t nsub, const float * A, float * const * out) {
    static thread_local std::vector<float> panel;
    const int64_t K = nsub*SUB;
    panel.resize((size_t) K*ROWS);
    panel_sme<NPARTS, SCALE>(grp, nsub, panel.data());
    for (int j0 = 0; j0 < nc; ) {
        const int rem = nc - j0;
        const float * Aj = A + (size_t) (j0/16)*K*16;
        // four blocks only while four are left; 33 .. 48 columns take 2 + 1
        if (rem > 48) {
            mopa_sme<4>(panel.data(), Aj, K, out + j0, rem);
            j0 += 64;
        } else if (rem > 16) {
            mopa_sme<2>(panel.data(), Aj, K, out + j0, rem);
            j0 += 32;
        } else {
            mopa_sme<1>(panel.data(), Aj, K, out + j0, rem);
            j0 += 16;
        }
    }
}

#endif  // GGML_FORK_REPACK_SME

#else  // GGML_FORK_REPACK_AVX2

// AVX2: always the digit form (without VNNI, vpmaddubsw would saturate on group_dot's full bytes; on codes of at most
// 26, or U27_2's 5-bit fields of at most 31, it cannot: the group depths G and their static_assert in chunk_dot2).
// A 16-row vector is two ymm row halves, rows 0-3 and 8-11 (half 0), 4-7 and 12-15 (half 1): what vpunpck{l,h}wd make
// of a vector of the 16 rows' (digit, digit) words. Digits as in the AVX-512 decode, on bytes biased by 128
// (x ^ 128 = x - 128 as int8; 3^n stays odd, so 3 (x ^ 128) = 3 x ^ 128 (mod 256)) for signed compares.
// Code vectors as the AVX-512 digit form's (act_chunk::y4[5..7]); the integer chunk sums and the float order are its too.

static inline __m256i add_digit2(__m256i acc, __m256i xb, int m) {
    // x >= 86, x >= 171
    const __m256i m1 = _mm256_cmpgt_epi8(xb, _mm256_set1_epi8(-43));
    const __m256i m2 = _mm256_cmpgt_epi8(xb, _mm256_set1_epi8(42));
    if (m == 1) {
        return _mm256_sub_epi8(_mm256_sub_epi8(acc, m1), m2);
    }
    const __m256i mv = _mm256_set1_epi8((char) m);
    return _mm256_add_epi8(acc, _mm256_add_epi8(_mm256_and_si256(m1, mv), _mm256_and_si256(m2, mv)));
}

static inline __m256i times3_2(__m256i x) {
    return _mm256_add_epi8(x, _mm256_add_epi8(x, x));
}

// row half h of 16 rows of 4 bytes: rows 4h .. 4h+3, then 8+4h .. 11+4h
static inline __m256i load_half(const uint8_t * p, int h) {
    return _mm256_loadu2_m128i((const __m128i *) (p + 32 + 16*h), (const __m128i *) (p + 16*h));
}

// P5 (see the AVX-512 notes): byte i of the result is 0xFF where bit i of m is set
static inline __m256i bits_to_bytes2(uint32_t m) {
    const __m256i idx = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                                         2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i sel = _mm256_set1_epi64x(0x8040201008040201ll);
    return _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int) m), idx), sel), sel);
}

// Wc[q0 + n][h] = digit n of every byte of the fractions v, n < ND (5 x in 16-bit lanes: digit << 8 | next fraction)
template <int ND>
static inline void p5_digits2(__m256i v, __m256i Wc[8][2], int q0, int h) {
    const __m256i lo8 = _mm256_set1_epi16(0x00FF);
    const __m256i hi8 = _mm256_set1_epi16((short) 0xFF00);
    const __m256i k5  = _mm256_set1_epi16(5);
    __m256i lo = _mm256_and_si256(v, lo8);
    __m256i hi = _mm256_srli_epi16(v, 8);
    for (int n = 0; n < ND; n++) {
        const __m256i tl = _mm256_mullo_epi16(lo, k5);
        const __m256i th = _mm256_mullo_epi16(hi, k5);
        Wc[q0 + n][h] = _mm256_or_si256(_mm256_srli_epi16(tl, 8), _mm256_and_si256(th, hi8));
        if (n + 1 < ND) {
            lo = _mm256_and_si256(tl, lo8);
            hi = _mm256_and_si256(th, lo8);
        }
    }
}

// chunk c of a P5 sub-block, as 8 digit vectors of two row halves (weights in order)
template <int SCALE>
static inline void decode_chunk2_p5(const uint8_t * sb, int c, __m256i Wc[8][2]) {
    const uint8_t * cd = sb + scale_bytes(SCALE) + P5_CHUNK*c;
    const __m256i kfe = _mm256_set1_epi8((char) 0xFE);
    const __m256i one = _mm256_set1_epi8(1);
    uint64_t pl[3];
    memcpy(pl, cd + 128, sizeof(pl));
    for (int h = 0; h < 2; h++) {
        const __m256i a = load_half(cd, h);
        const __m256i b = load_half(cd + 64, h);
        // P << 3: bit 0 of the A byte to bit 3, of the B byte to bit 4 (16-bit shifts; no bit crosses a byte), the
        // masks' bits (half h: bits 32h ..) to bits 5..7
        __m256i p = _mm256_slli_epi16(_mm256_or_si256(_mm256_and_si256(a, one), _mm256_slli_epi16(_mm256_and_si256(b, one), 1)), 3);
        p = _mm256_or_si256(p, _mm256_and_si256(bits_to_bytes2((uint32_t) (pl[0] >> (32*h))), _mm256_set1_epi8(0x20)));
        p = _mm256_or_si256(p, _mm256_and_si256(bits_to_bytes2((uint32_t) (pl[1] >> (32*h))), _mm256_set1_epi8(0x40)));
        p = _mm256_or_si256(p, _mm256_and_si256(bits_to_bytes2((uint32_t) (pl[2] >> (32*h))), _mm256_set1_epi8((char) 0x80)));
        p5_digits2<3>(_mm256_and_si256(a, kfe), Wc, 0, h);
        p5_digits2<3>(_mm256_and_si256(b, kfe), Wc, 3, h);
        p5_digits2<2>(p, Wc, 6, h);
    }
}

// U5: row half h of code vector q = the low nibbles of bytes 16h .. 16h+15 of its nibble array (rows 4h .. 4h+3), then their
// high nibbles (rows 8+4h .. 11+4h), with bit 4 from bytes 16h .. and 32+16h .. of the bit-4 bytes (see decode_sub_u5)
template <int SCALE>
static inline void decode_chunk2_u5(const uint8_t * sb, int c, __m256i Wc[8][2]) {
    const uint8_t * cd  = sb + scale_bytes(SCALE) + U5_CHUNK*c;
    const __m128i   lo4 = _mm_set1_epi8(0x0F);
    const __m256i   b4  = _mm256_set1_epi8(0x10);
    for (int h = 0; h < 2; h++) {
        const __m256i hb = _mm256_loadu2_m128i((const __m128i *) (cd + 256 + 32 + 16*h), (const __m128i *) (cd + 256 + 16*h));
        for (int q = 0; q < 8; q++) {
            const __m128i nib = _mm_loadu_si128((const __m128i *) (cd + 32*q + 16*h));
            const __m256i n = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(nib, 4), lo4), _mm_and_si128(nib, lo4));
            const __m256i x = q <= 4 ? _mm256_sll_epi16(hb, _mm_cvtsi32_si128(4 - q)) : _mm256_srl_epi16(hb, _mm_cvtsi32_si128(q - 4));
            Wc[q][h] = _mm256_or_si256(n, _mm256_and_si256(x, b4));
        }
    }
}

// chunk c of a sub-block, as 8 code vectors of two row halves
template <int NPARTS, int SCALE>
static inline void decode_chunk2(const uint8_t * sb, int c, __m256i Wc[8][2]) {
    if constexpr (NPARTS == P5) {
        decode_chunk2_p5<SCALE>(sb, c, Wc);
        return;
    } else if constexpr (NPARTS == U5) {
        decode_chunk2_u5<SCALE>(sb, c, Wc);
        return;
    }
    constexpr size_t SCALE_BYTES = scale_bytes(SCALE);
    constexpr int mult[4] = { part_mult(NPARTS, 0), part_mult(NPARTS, 1), part_mult(NPARTS, 2), part_mult(NPARTS, 3) };
    const __m256i k80 = _mm256_set1_epi8((char) 0x80);
    {
        __m256i D[5];
        __m256i DQ = _mm256_setzero_si256();
        for (int n = 0; n < 5; n++) {
            D[n] = _mm256_setzero_si256();
            Wc[n][0] = _mm256_setzero_si256();
            Wc[n][1] = _mm256_setzero_si256();
        }
        for (int p = 0; p < NPARTS; p++) {
            const uint8_t * pd   = sb + SCALE_BYTES + p*PART_BYTES;
            const uint8_t * quad = pd + 32 + 96*c;
            for (int h = 0; h < 2; h++) {
                __m256i x = _mm256_xor_si256(load_half(quad, h), k80);
                for (int n = 0; n < 5; n++) {
                    Wc[n][h] = add_digit2(Wc[n][h], x, mult[p]);
                    if (n < 4) {
                        x = times3_2(x);
                    }
                }
            }
            __m256i x = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) (quad + 64)), k80);
            for (int n = 0; n < 5; n++) {
                D[n] = add_digit2(D[n], x, mult[p]);
                if (n < 4) {
                    x = times3_2(x);
                }
            }
            // qh: digit c
            __m256i q = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) pd), k80);
            for (int i = 0; i < c; i++) {
                q = times3_2(q);
            }
            DQ = add_digit2(DQ, q, mult[p]);
        }
        Wc[5][0] = _mm256_unpacklo_epi16(D[0], D[1]);
        Wc[5][1] = _mm256_unpackhi_epi16(D[0], D[1]);
        Wc[6][0] = _mm256_unpacklo_epi16(D[2], D[3]);
        Wc[6][1] = _mm256_unpackhi_epi16(D[2], D[3]);
        Wc[7][0] = _mm256_unpacklo_epi16(D[4], DQ);
        Wc[7][1] = _mm256_unpackhi_epi16(D[4], DQ);
    }
}

template <int NPARTS, int SCALE>
static void decode_sub2(const uint8_t * sb, __m256i W[4][8][2]) {
    for (int c = 0; c < 4; c++) {
        decode_chunk2<NPARTS, SCALE>(sb, c, W[c]);
    }
}

// the 16 rows' sub-block scales, as the two row halves: D[k][h], k = 0 for chunks 0, 1 and 1 for chunks 2, 3 (the same
// unless SC_F16X2)
template <int SCALE>
static inline void sub_scales2(const uint8_t * sb, __m256 D[2][2]) {
    for (int k = 0; k < (SCALE == SC_F16X2 ? 2 : 1); k++) {
        for (int h = 0; h < 2; h++) {
            if constexpr (SCALE == SC_GRID) {
                int32_t lo, hi;
                memcpy(&lo, sb + 4*h, 4);
                memcpy(&hi, sb + 8 + 4*h, 4);
                D[k][h] = _mm256_i32gather_ps(ggml_cpu_t3_2_grid, _mm256_cvtepu8_epi32(_mm_set_epi32(0, 0, hi, lo)), 4);
            } else {
                int64_t lo, hi;
                memcpy(&lo, sb + 2*ROWS*k + 8*h, 8);
                memcpy(&hi, sb + 2*ROWS*k + 16 + 8*h, 8);
                D[k][h] = _mm256_cvtph_ps(_mm_set_epi64x(hi, lo));
            }
        }
    }
    if constexpr (SCALE != SC_F16X2) {
        D[1][0] = D[0][0];
        D[1][1] = D[0][1];
    }
}

// tot[j][h] = the integer sums of chunk vectors Wc against NT columns' chunks a[j]
template <int NT, int NPARTS>
static inline void chunk_dot2(const __m256i Wc[8][2], const act_chunk * const * a, int offset, __m256i tot[NT][2]) {
    for (int j = 0; j < NT; j++) {
        tot[j][0] = tot[j][1] = _mm256_set1_epi32(-offset*a[j]->ysum);
    }
#if defined(__AVXVNNI__)
    for (int q = 0; q < 8; q++) {
        for (int j = 0; j < NT; j++) {
            const __m256i yb = _mm256_set1_epi32(a[j]->y4[q]);
            for (int h = 0; h < 2; h++) {
                tot[j][h] = _mm256_dpbusd_avx_epi32(tot[j][h], Wc[q][h], yb);
            }
        }
    }
#else
    // int16 sums of G vpmaddubsw stay below 2^15: |y| <= 127, codes <= 2, 8, 26, 80 (two products a vpmaddubsw lane);
    // U5's 5-bit fields reach 31 (27 .. 31 are never written, but a field can hold them): 4 x 2 x 31 x 127 < 2^15
    constexpr int G = NPARTS == 4 ? 1 : NPARTS == 3 || NPARTS == U5 ? 4 : 8;
    static_assert(G*2*127*(NPARTS == P5 ? 4 : NPARTS == 1 ? 2 : NPARTS == 2 ? 8 : NPARTS == 3 ? 26 : NPARTS == U5 ? 31 : 80) < 32768,
                  "the vpmaddubsw int16 sums of a group overflow");
    const __m256i ones = _mm256_set1_epi16(1);
    for (int q0 = 0; q0 < 8; q0 += G) {
        __m256i s16[NT][2];
        for (int j = 0; j < NT; j++) {
            s16[j][0] = s16[j][1] = _mm256_setzero_si256();
        }
        for (int q = q0; q < q0 + G; q++) {
            for (int j = 0; j < NT; j++) {
                const __m256i yb = _mm256_set1_epi32(a[j]->y4[q]);
                for (int h = 0; h < 2; h++) {
                    s16[j][h] = _mm256_add_epi16(s16[j][h], _mm256_maddubs_epi16(Wc[q][h], yb));
                }
            }
        }
        for (int j = 0; j < NT; j++) {
            for (int h = 0; h < 2; h++) {
                tot[j][h] = _mm256_add_epi32(tot[j][h], _mm256_madd_epi16(s16[j][h], ones));
            }
        }
    }
#endif
}

// NT columns against a decoded sub-block s: column j's sums at o + 16 j (row halves) += (sum over chunks of sumi * d8)
// * D (D[0] for chunks 0, 1 and D[1] for chunks 2, 3 when HALVES)
template <int NT, int NPARTS, bool HALVES>
static void digit_tile2(const __m256i W[4][8][2], int offset, const act_chunk * const * act, int64_t s, const __m256 D[2][2], float * o) {
    __m256 fsum[NT][2];
    for (int j = 0; j < NT; j++) {
        fsum[j][0] = fsum[j][1] = _mm256_setzero_ps();
    }
    for (int c = 0; c < 4; c++) {
        const act_chunk * a[NT];
        for (int j = 0; j < NT; j++) {
            a[j] = &act[j][4*s + c];
        }
        __m256i tot[NT][2];
        chunk_dot2<NT, NPARTS>(W[c], a, offset, tot);
        for (int j = 0; j < NT; j++) {
            const __m256 d8 = _mm256_set1_ps(a[j]->d);
            for (int h = 0; h < 2; h++) {
                fsum[j][h] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot[j][h]), d8, fsum[j][h]);
            }
        }
        if (HALVES && c == 1) {
            for (int j = 0; j < NT; j++) {
                for (int h = 0; h < 2; h++) {
                    _mm256_store_ps(o + ROWS*j + 8*h, _mm256_fmadd_ps(fsum[j][h], D[0][h], _mm256_load_ps(o + ROWS*j + 8*h)));
                    fsum[j][h] = _mm256_setzero_ps();
                }
            }
        }
    }
    for (int j = 0; j < NT; j++) {
        for (int h = 0; h < 2; h++) {
            _mm256_store_ps(o + ROWS*j + 8*h, _mm256_fmadd_ps(fsum[j][h], D[1][h], _mm256_load_ps(o + ROWS*j + 8*h)));
        }
    }
}

// one column (decode): each chunk decoded into registers and used at once
template <int NPARTS, int SCALE>
static void group_dot1_2(const uint8_t * grp, int64_t nsub, const act_chunk * act, float * out) {
    constexpr size_t SCALE_BYTES = scale_bytes(SCALE);
    constexpr size_t SB_BYTES    = SCALE_BYTES + part_bytes(NPARTS) + pad_bytes(NPARTS);
    constexpr int offset = code_offset(NPARTS);
    __m256 acc[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
    for (int64_t s = 0; s < nsub; s++) {
        const uint8_t * sb = grp + s*SB_BYTES;
        __m256 D[2][2];
        sub_scales2<SCALE>(sb, D);
        __m256 fsum[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
        for (int c = 0; c < 4; c++) {
            __m256i Wc[8][2];
            decode_chunk2<NPARTS, SCALE>(sb, c, Wc);
            const act_chunk * a = &act[4*s + c];
            __m256i tot[1][2];
            chunk_dot2<1, NPARTS>(Wc, &a, offset, tot);
            const __m256 d8 = _mm256_set1_ps(a->d);
            for (int h = 0; h < 2; h++) {
                fsum[h] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot[0][h]), d8, fsum[h]);
            }
            if (SCALE == SC_F16X2 && c == 1) {
                for (int h = 0; h < 2; h++) {
                    acc[h]  = _mm256_fmadd_ps(fsum[h], D[0][h], acc[h]);
                    fsum[h] = _mm256_setzero_ps();
                }
            }
        }
        for (int h = 0; h < 2; h++) {
            acc[h] = _mm256_fmadd_ps(fsum[h], D[1][h], acc[h]);
        }
    }
    _mm256_storeu_ps(out,     _mm256_permute2f128_ps(acc[0], acc[1], 0x20));
    _mm256_storeu_ps(out + 8, _mm256_permute2f128_ps(acc[0], acc[1], 0x31));
}

#if defined(__AVXVNNI__)
// one column with AVX-VNNI: the AVX-512 group_dot's telescoped digit sums (see the AVX-512 section) in the two row
// halves, with no per-digit decode. vpdpbusd has no int16 stage, so the full bytes x_n = 3^n b (mod 256) cannot
// saturate. Measured on a Golden Cove core, one column: 3-8 % faster than the digit form on T3_2, about even on U9;
// from two columns on the digit form is faster, so this serves decode only. P5 keeps the digit form.
static const int16_t k_qh_mul2[4] = {256, 768, 2304, 6912};

// the pair or qh bytes (row r at 2r) of row half h -- rows 4h .. 4h+3 at 8h, rows 8+4h .. 11+4h at 16+8h -- as words
static inline __m256i half_words2(const uint8_t * p, int h) {
    int64_t lo, hi;
    memcpy(&lo, p + 8*h, 8);
    memcpy(&hi, p + 16 + 8*h, 8);
    return _mm256_cvtepu8_epi16(_mm_set_epi64x(hi, lo));
}

template <int NPARTS, int SCALE>
static void group_dot1_t2(const uint8_t * grp, int64_t nsub, const act_chunk * act, float * out) {
    static_assert(NPARTS >= 1 && NPARTS <= 4, "base-3 parts only");
    constexpr size_t SCALE_BYTES = scale_bytes(SCALE);
    constexpr size_t SB_BYTES    = SCALE_BYTES + part_bytes(NPARTS) + pad_bytes(NPARTS);
    constexpr int mult[4] = { part_mult(NPARTS, 0), part_mult(NPARTS, 1), part_mult(NPARTS, 2), part_mult(NPARTS, 3) };
    constexpr int offset  = code_offset(NPARTS);
    const __m256i three16 = _mm256_set1_epi16(3);
    __m256 acc[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
    for (int64_t s = 0; s < nsub; s++) {
        const uint8_t * sb = grp + s*SB_BYTES;
        __m256 D[2][2];
        sub_scales2<SCALE>(sb, D);
        __m256 fsum[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
        for (int c = 0; c < 4; c++) {
            const act_chunk & a = act[4*s + c];
            __m256i tot[2] = { _mm256_set1_epi32(-offset*a.ysum), _mm256_set1_epi32(-offset*a.ysum) };
            for (int p = 0; p < NPARTS; p++) {
                const uint8_t * pd   = sb + SCALE_BYTES + p*PART_BYTES;
                const uint8_t * quad = pd + 32 + 96*c;
                for (int h = 0; h < 2; h++) {
                    // quads: x_n = 3^n b (mod 256), n = 0..5
                    __m256i x[6];
                    x[0] = load_half(quad, h);
                    for (int n = 1; n < 6; n++) {
                        x[n] = times3_2(x[n - 1]);
                    }
                    // pairs: digits 0..4 of (b << 8) 3^n (mod 2^16); qh: digit c
                    __m256i dp[5];
                    __m256i xp = _mm256_slli_epi16(half_words2(quad + 64, h), 8);
                    for (int n = 0; n < 5; n++) {
                        dp[n] = _mm256_mulhi_epu16(xp, three16);
                        if (n < 4) {
                            xp = _mm256_add_epi16(xp, _mm256_add_epi16(xp, xp));
                        }
                    }
                    const __m256i dq = _mm256_mulhi_epu16(_mm256_mullo_epi16(half_words2(pd, h), _mm256_set1_epi16(k_qh_mul2[c])), three16);
                    __m256i A = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), x[0], _mm256_set1_epi32(a.y4[0]));
                    __m256i B = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), x[1], _mm256_set1_epi32(a.y4[0]));
                    __m256i P = _mm256_dpwssd_avx_epi32(_mm256_setzero_si256(), dq, _mm256_set1_epi32(a.p[5]));
                    for (int n = 1; n < 5; n++) {
                        A = _mm256_dpbusd_avx_epi32(A, x[n], _mm256_set1_epi32(a.y4[n]));
                        B = _mm256_dpbusd_avx_epi32(B, x[n + 1], _mm256_set1_epi32(a.y4[n]));
                    }
                    for (int n = 0; n < 5; n++) {
                        P = _mm256_dpwssd_avx_epi32(P, dp[n], _mm256_set1_epi32(a.p[n]));
                    }
                    // (3 A - B) is a multiple of 256: the quads' digit sum
                    __m256i S = _mm256_add_epi32(_mm256_srai_epi32(_mm256_sub_epi32(_mm256_add_epi32(A, _mm256_add_epi32(A, A)), B), 8), P);
                    if (mult[p] == 3) {
                        S = _mm256_add_epi32(S, _mm256_add_epi32(S, S));
                    } else if (mult[p] == 9) {
                        S = _mm256_add_epi32(S, _mm256_slli_epi32(S, 3));
                    } else if (mult[p] == 27) {
                        S = _mm256_sub_epi32(_mm256_sub_epi32(_mm256_slli_epi32(S, 5), _mm256_slli_epi32(S, 2)), S);
                    }
                    tot[h] = _mm256_add_epi32(tot[h], S);
                }
            }
            const __m256 d8 = _mm256_set1_ps(a.d);
            for (int h = 0; h < 2; h++) {
                fsum[h] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot[h]), d8, fsum[h]);
            }
            if (SCALE == SC_F16X2 && c == 1) {
                for (int h = 0; h < 2; h++) {
                    acc[h]  = _mm256_fmadd_ps(fsum[h], D[0][h], acc[h]);
                    fsum[h] = _mm256_setzero_ps();
                }
            }
        }
        for (int h = 0; h < 2; h++) {
            acc[h] = _mm256_fmadd_ps(fsum[h], D[1][h], acc[h]);
        }
    }
    _mm256_storeu_ps(out,     _mm256_permute2f128_ps(acc[0], acc[1], 0x20));
    _mm256_storeu_ps(out + 8, _mm256_permute2f128_ps(acc[0], acc[1], 0x31));
}

// one P5 column with AVX-VNNI: the AVX-512 group_dot_p5's telescoping in base 5 (sum_n d_n y_n = (5 sum x_n y_n -
// sum x_{n+1} y_n) / 256 on the fraction bytes), in the two row halves; the pair bytes as decode_chunk2_p5 builds them
template <int SCALE>
static void group_dot1_p5_t2(const uint8_t * grp, int64_t nsub, const act_chunk * act, float * out) {
    constexpr size_t SCALE_BYTES = scale_bytes(SCALE);
    constexpr size_t SB_BYTES    = SCALE_BYTES + P5_PART_BYTES;
    const __m256i kfe = _mm256_set1_epi8((char) 0xFE);
    const __m256i one = _mm256_set1_epi8(1);
    auto times5 = [](__m256i x) { const __m256i x2 = _mm256_add_epi8(x, x); return _mm256_add_epi8(x, _mm256_add_epi8(x2, x2)); };
    __m256 acc[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
    for (int64_t s = 0; s < nsub; s++) {
        const uint8_t * sb = grp + s*SB_BYTES;
        __m256 D[2][2];
        sub_scales2<SCALE>(sb, D);
        __m256 fsum[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
        for (int c = 0; c < 4; c++) {
            const act_chunk & a = act[4*s + c];
            const uint8_t * cd = sb + SCALE_BYTES + P5_CHUNK*c;
            uint64_t pl[3];
            memcpy(pl, cd + 128, sizeof(pl));
            // the activations of weights 4q .. 4q+3 (act_row natural)
            __m256i yq[8];
            for (int q = 0; q < 8; q++) {
                yq[q] = _mm256_set1_epi32(a.y4[q]);
            }
            for (int h = 0; h < 2; h++) {
                const __m256i av = load_half(cd, h);
                const __m256i bv = load_half(cd + 64, h);
                __m256i p = _mm256_slli_epi16(_mm256_or_si256(_mm256_and_si256(av, one), _mm256_slli_epi16(_mm256_and_si256(bv, one), 1)), 3);
                p = _mm256_or_si256(p, _mm256_and_si256(bits_to_bytes2((uint32_t) (pl[0] >> (32*h))), _mm256_set1_epi8(0x20)));
                p = _mm256_or_si256(p, _mm256_and_si256(bits_to_bytes2((uint32_t) (pl[1] >> (32*h))), _mm256_set1_epi8(0x40)));
                p = _mm256_or_si256(p, _mm256_and_si256(bits_to_bytes2((uint32_t) (pl[2] >> (32*h))), _mm256_set1_epi8((char) 0x80)));
                __m256i A = _mm256_setzero_si256();
                __m256i B = _mm256_setzero_si256();
                __m256i x = _mm256_and_si256(av, kfe);
                for (int n = 0; n < 3; n++) {
                    const __m256i x1 = times5(x);
                    A = _mm256_dpbusd_avx_epi32(A, x, yq[n]);
                    B = _mm256_dpbusd_avx_epi32(B, x1, yq[n]);
                    x = x1;
                }
                x = _mm256_and_si256(bv, kfe);
                for (int n = 0; n < 3; n++) {
                    const __m256i x1 = times5(x);
                    A = _mm256_dpbusd_avx_epi32(A, x, yq[3 + n]);
                    B = _mm256_dpbusd_avx_epi32(B, x1, yq[3 + n]);
                    x = x1;
                }
                x = p;
                for (int n = 0; n < 2; n++) {
                    const __m256i x1 = times5(x);
                    A = _mm256_dpbusd_avx_epi32(A, x, yq[6 + n]);
                    B = _mm256_dpbusd_avx_epi32(B, x1, yq[6 + n]);
                    x = x1;
                }
                // (5 A - B) / 256 is the digit sum; the codes are digit - 2
                const __m256i S = _mm256_srai_epi32(_mm256_sub_epi32(_mm256_add_epi32(A, _mm256_slli_epi32(A, 2)), B), 8);
                const __m256i tot = _mm256_sub_epi32(S, _mm256_set1_epi32(2*a.ysum));
                fsum[h] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot), _mm256_set1_ps(a.d), fsum[h]);
            }
            if (SCALE == SC_F16X2 && c == 1) {
                for (int h = 0; h < 2; h++) {
                    acc[h]  = _mm256_fmadd_ps(fsum[h], D[0][h], acc[h]);
                    fsum[h] = _mm256_setzero_ps();
                }
            }
        }
        for (int h = 0; h < 2; h++) {
            acc[h] = _mm256_fmadd_ps(fsum[h], D[1][h], acc[h]);
        }
    }
    _mm256_storeu_ps(out,     _mm256_permute2f128_ps(acc[0], acc[1], 0x20));
    _mm256_storeu_ps(out + 8, _mm256_permute2f128_ps(acc[0], acc[1], 0x31));
}
#endif

// columns a tile. Measured on a Golden Cove core, one thread, U27_2 [2048 -> 2048], 512 tokens, ms: with AVX-VNNI 2
// columns 24.4, 3 22.8, 4 21.5, 6 22.5; without 2 columns 32.4, 3 30.4, 4 30.3 (the tile's sums stay in the 16
// registers up to 4 columns with AVX-VNNI)
static constexpr int DIGIT_TILE2  = 4;

typedef void (*digit_tile2_fn)(const __m256i (*)[8][2], int, const act_chunk * const *, int64_t, const __m256 (*)[2], float *);

// fn[n - 1] = digit_tile2<n>, n = 1 .. DIGIT_TILE2
template <int NPARTS, bool HALVES>
struct digit_tiles2 {
    digit_tile2_fn fn[DIGIT_TILE2];
    template <size_t... I>
    constexpr digit_tiles2(std::index_sequence<I...>) : fn{ digit_tile2<(int) I + 1, NPARTS, HALVES>... } {}
    constexpr digit_tiles2() : digit_tiles2(std::make_index_sequence<DIGIT_TILE2>{}) {}
};

// whether nc columns take the digit form
template <int NPARTS>
static constexpr bool digit_form(int nc) {
    return nc > 1;
}

// ng groups (gbytes apart) against nc columns; out[j] + g*ROWS are group g's 16 rows of column j (see the AVX-512
// groups_dot_digits for the block order)
template <int NPARTS, int SCALE>
static void groups_dot_digits(int nc, int64_t ng, const uint8_t * grp, size_t gbytes, int64_t nsub, const act_chunk * const * act, float * const * out) {
    constexpr size_t SCALE_BYTES = scale_bytes(SCALE);
    constexpr size_t SB_BYTES    = SCALE_BYTES + part_bytes(NPARTS) + pad_bytes(NPARTS);
    constexpr int offset = code_offset(NPARTS);
    constexpr bool H = SCALE == SC_F16X2;
    static constexpr digit_tiles2<NPARTS, H> tiles;
    alignas(32) __m256i W[4][8][2];
    alignas(32) float acc[GROUP_BLOCK][COL_BLOCK][ROWS];
    const int64_t GB = group_block(std::min(nc, COL_BLOCK), nsub);
    for (int64_t gb = 0; gb < ng; gb += GB) {
        const int64_t ge = std::min(ng, gb + GB);
        for (int jb = 0; jb < nc; jb += COL_BLOCK) {
            const int je = std::min(nc, jb + COL_BLOCK);
            for (int64_t g = gb; g < ge; g++) {
                for (int j = jb; j < je; j++) {
                    _mm256_store_ps(acc[g - gb][j - jb], _mm256_setzero_ps());
                    _mm256_store_ps(acc[g - gb][j - jb] + 8, _mm256_setzero_ps());
                }
            }
            for (int64_t s = 0; s < nsub; s++) {
                for (int64_t g = gb; g < ge; g++) {
                    const uint8_t * sb = grp + g*gbytes + s*SB_BYTES;
                    __m256 D[2][2];
                    sub_scales2<SCALE>(sb, D);
                    decode_sub2<NPARTS, SCALE>(sb, W);
                    int j0 = jb;
                    for (; j0 + DIGIT_TILE2 <= je; j0 += DIGIT_TILE2) {
                        digit_tile2<DIGIT_TILE2, NPARTS, H>(W, offset, act + j0, s, D, acc[g - gb][j0 - jb]);
                    }
                    if (j0 < je) {
                        tiles.fn[je - j0 - 1](W, offset, act + j0, s, D, acc[g - gb][j0 - jb]);
                    }
                }
            }
            // row halves -> rows
            for (int64_t g = gb; g < ge; g++) {
                for (int j = jb; j < je; j++) {
                    const __m256 h0 = _mm256_load_ps(acc[g - gb][j - jb]);
                    const __m256 h1 = _mm256_load_ps(acc[g - gb][j - jb] + 8);
                    _mm256_storeu_ps(out[j] + g*ROWS,     _mm256_permute2f128_ps(h0, h1, 0x20));
                    _mm256_storeu_ps(out[j] + g*ROWS + 8, _mm256_permute2f128_ps(h0, h1, 0x31));
                }
            }
        }
    }
}

template <int NPARTS, int SCALE>
static void group_dot_n(int nc, const uint8_t * grp, int64_t nsub, const act_chunk * const * act, float * const * out) {
    if (nc == 1) {
#if defined(__AVXVNNI__)
        if constexpr (NPARTS == P5) {
            group_dot1_p5_t2<SCALE>(grp, nsub, act[0], out[0]);
            return;
        } else if constexpr (NPARTS != U5) {
            group_dot1_t2<NPARTS, SCALE>(grp, nsub, act[0], out[0]);
            return;
        }
#endif
        group_dot1_2<NPARTS, SCALE>(grp, nsub, act[0], out[0]);
        return;
    }
    groups_dot_digits<NPARTS, SCALE>(nc, 1, grp, 0, nsub, act, out);
}

#endif  // GGML_FORK_REPACK_512

// ----------------------------------------------------------------------------------------------------------------------

// ng whole groups (gbytes apart) against nc columns: out[j] + g*ROWS are group g's 16 rows of column j
static constexpr int FEW_COLS = 4;  // more columns than this are always in the digit form
template <int NPARTS, int SCALE>
static void groups_dot_n(int nc, int64_t ng, const uint8_t * grp, size_t gbytes, int64_t nsub, const act_chunk * const * act, float * const * out) {
    if (digit_form<NPARTS>(nc)) {
        groups_dot_digits<NPARTS, SCALE>(nc, ng, grp, gbytes, nsub, act, out);
        return;
    }
    GGML_ASSERT(nc <= FEW_COLS);
    float * o[FEW_COLS];
    for (int64_t g = 0; g < ng; g++) {
        for (int j = 0; j < nc; j++) {
            o[j] = out[j] + g*ROWS;
        }
        group_dot_n<NPARTS, SCALE>(nc, grp + g*gbytes, nsub, act, o);
    }
}

template <int NPARTS, int SCALE>
class tensor_traits : public ggml::cpu::repack::tensor_traits_base {
    const type_desc td;

  public:
    explicit tensor_traits(ggml_type type) : td{type, NPARTS, SCALE} {}

    static size_t act_row_size(int64_t K) { return (size_t) act_stride(K)*sizeof(act_chunk); }

    // a repacked row: nb[1], except for a layout that grows (a 2-D U27_1 in U27_2's groups)
    static size_t row_bytes(int64_t nsub) {
        return (size_t) nsub*(scale_bytes(SCALE) + part_bytes(NPARTS) + pad_bytes(NPARTS))/ROWS;
    }

    // the outputs of group g of the product's i12-th matrix for its ne11 columns: the destination's rows, or for the
    // last group of a weight padded to 16 rows, a scratch block of 16 rows a column. Returns the rows to copy from the
    // scratch afterwards (flush_tail), 0 for none
    static int64_t group_outs(ggml_tensor * dst, int64_t i12, int64_t g, std::vector<float *> & outs,
                              std::vector<float> & tail) {
        const int64_t rem = dst->ne[0] - g*ROWS;
        const int64_t ne11 = (int64_t) outs.size();
        if (rem >= ROWS) {
            for (int64_t i11 = 0; i11 < ne11; i11++) {
                outs[i11] = (float *) ((char *) dst->data + i11*dst->nb[1] + i12*dst->nb[2]) + g*ROWS;
            }
            return 0;
        }
        tail.resize((size_t) ne11*ROWS);
        for (int64_t i11 = 0; i11 < ne11; i11++) {
            outs[i11] = tail.data() + i11*ROWS;
        }
        return rem;
    }
    static void flush_tail(ggml_tensor * dst, int64_t i12, int64_t g, int64_t rem, const std::vector<float> & tail) {
        const int64_t ne11 = (int64_t) tail.size()/ROWS;
        for (int64_t i11 = 0; i11 < ne11; i11++) {
            memcpy((float *) ((char *) dst->data + i11*dst->nb[1] + i12*dst->nb[2]) + g*ROWS, tail.data() + i11*ROWS,
                   (size_t) rem*sizeof(float));
        }
    }

    // MUL_MAT_ID: the outputs of group g already in outs (one a routed slot); for the last group of a weight padded to
    // 16 rows, swap them for a scratch block of 16 rows a slot and keep them in real. Returns the rows to copy back
    // (slot_tail_flush), 0 for none
    static int64_t slot_tail(int64_t ne01, int64_t g, std::vector<float *> & outs, std::vector<float *> & real,
                             std::vector<float> & tail) {
        const int64_t rem = ne01 - g*ROWS;
        if (rem >= ROWS) {
            return 0;
        }
        real = outs;
        tail.resize(outs.size()*ROWS);
        for (size_t k = 0; k < outs.size(); k++) {
            outs[k] = tail.data() + k*ROWS;
        }
        return rem;
    }
    static void slot_tail_flush(int64_t rem, const std::vector<float *> & real, const std::vector<float> & tail) {
        for (size_t k = 0; k < real.size(); k++) {
            memcpy(real[k], tail.data() + k*ROWS, (size_t) rem*sizeof(float));
        }
    }

    // from one 16-row group of a repacked weight to the next: 16 of the rows of the weight a view comes from (a column
    // prefix keeps the whole rows)
    static size_t group_bytes(const ggml_tensor * w) {
        const ggml_tensor * base = w->view_src != nullptr ? w->view_src : w;
        return ROWS*row_bytes(base->ne[0]/SUB);
    }

    bool work_size(int /* n_threads */, const struct ggml_tensor * op, size_t & size) override {
        const ggml_tensor * src1 = op->src[1];
        const size_t act = act_row_size(src1->ne[0])*ggml_nrows(src1) + 64;
        switch (op->op) {
            case GGML_OP_MUL_MAT:
                size = act;
#if defined(GGML_FORK_REPACK_SME)
                if (src1->ne[1] >= SME_MIN && sme_ok()) {
                    size += sme_cols_floats(src1->ne[1], src1->ne[0])*src1->ne[2]*sizeof(float) + 64;
                }
#endif
                return true;
            case GGML_OP_MUL_MAT_ID: {
                const int64_t n_as = op->src[0]->ne[2];
                const int64_t ne12 = src1->ne[2];
                const int64_t n_ids = op->src[2]->ne[0];
                // per expert: a count, then (id, token) of each routed slot
                size = act + sizeof(int64_t)*n_as + sizeof(int32_t)*2*n_as*ne12*n_ids + 64;
                return true;
            }
            default:
                break;
        }
        return false;
    }

    bool compute_forward(struct ggml_compute_params * params, struct ggml_tensor * op) override {
        switch (op->op) {
            case GGML_OP_MUL_MAT:
                forward_mul_mat(params, op);
                return true;
            case GGML_OP_MUL_MAT_ID:
                forward_mul_mat_id(params, op);
                return true;
            default:
                break;
        }
        return false;
    }

    int repack(struct ggml_tensor * t, const void * data, size_t data_size) override {
        GGML_LOG_DEBUG("%s: repack tensor %s with %s_16rows\n", __func__, t->name, ggml_type_name(t->type));
        return repack_tensor(td, t, data, data_size);
    }

  private:
#if defined(GGML_FORK_REPACK_SME)
    // the SME path's columns as float blocks of 16 (pack_sme), in this thread's buffer: once per product (or expert)
    static std::vector<float> & pack_buf() {
        static thread_local std::vector<float> buf;
        return buf;
    }
    static const float * pack_thread(int nc, const act_chunk * const * act, int64_t nchunk) {
        std::vector<float> & buf = pack_buf();
        const int n16 = (nc + 15)/16*16;
        buf.resize((size_t) n16*nchunk*QK8_0);
        pack_sme(nc, act, nchunk, buf.data(), 0, n16);
        return buf.data();
    }

    // floats of one i12's packed columns, and the SME path's extra work buffer for MUL_MAT
    static size_t sme_cols_floats(int64_t ne11, int64_t K) { return (size_t) (ne11 + 15)/16*16*K; }

    // MUL_MAT with at least SME_MIN columns: the columns packed once (by all threads), then the groups: the first
    // sme_share of them by SME on the first thread, the rest in the digit form split over the others
    void forward_mul_mat_sme(ggml_compute_params * params, ggml_tensor * op, act_chunk * act) {
        const ggml_tensor * src0 = op->src[0];
        const ggml_tensor * src1 = op->src[1];
        ggml_tensor *       dst  = op;
        GGML_TENSOR_BINARY_OP_LOCALS

        const int64_t nchunk = ne00/QK8_0;
        const int64_t nsub   = ne00/SUB;
        const size_t  gbytes = group_bytes(src0);
        // the last group of a 2-D weight padded to 16 rows included
        const int64_t ngroup = (ne01 + ROWS - 1)/ROWS;
        const int64_t r2     = ne12/ne02;
        const size_t  ncf    = sme_cols_floats(ne11, ne00);
        float * A = (float *) GGML_PAD((uintptr_t) (act + ggml_nrows(src1)*act_stride(ne00)), 64);
        std::vector<const act_chunk *> acols(ne11);
        std::vector<float *> outs(ne11);
        std::vector<float> tail;

        ggml_barrier(params->threadpool);
        const int64_t nq = (int64_t) ncf/ne00/4;  // column quads an i12
        for (int64_t task = params->ith; task < ne12*nq; task += params->nth) {
            const int64_t i12 = task/nq, q = task % nq;
            for (int64_t i11 = 0; i11 < ne11; i11++) {
                acols[i11] = act + (i11 + i12*ne11)*act_stride(ne00);
            }
            pack_sme((int) ne11, acols.data(), nchunk, A + i12*ncf, (int) (4*q), (int) (4*q + 4));
        }
        ggml_barrier(params->threadpool);

        const int     nth   = params->nth;
        const int64_t nt    = ne12*ngroup;
        const int64_t n_sme = sme_share(nt, nth);
        int64_t t0 = 0, t1 = n_sme;
        if (params->ith > 0) {
            t0 = n_sme + (params->ith - 1)*(nt - n_sme)/(nth - 1);
            t1 = n_sme + params->ith*(nt - n_sme)/(nth - 1);
        }
        int64_t last_i12 = -1;
        for (int64_t cur = t0; cur < t1; cur++) {
            const int64_t i12 = cur/ngroup, g = cur % ngroup;
            const uint8_t * w = (const uint8_t *) src0->data + (i12/r2)*nb02 + g*gbytes;
            if (i12 != last_i12) {
                for (int64_t i11 = 0; i11 < ne11; i11++) {
                    acols[i11] = act + (i11 + i12*ne11)*act_stride(ne00);
                }
                last_i12 = i12;
            }
            const int64_t rem = group_outs(dst, i12, g, outs, tail);
            if (params->ith == 0) {
                group_dot_sme<NPARTS, SCALE>((int) ne11, w, nsub, A + i12*ncf, outs.data());
            } else {
                group_dot_n<NPARTS, SCALE>((int) ne11, w, nsub, acols.data(), outs.data());
            }
            if (rem) {
                flush_tail(dst, i12, g, rem, tail);
            }
        }
    }
#endif

    // the activations of every column of src1 (contiguous rows of floats), by the threads
    static act_chunk * convert_src1(ggml_compute_params * params, const ggml_tensor * src1) {
        act_chunk * act = (act_chunk *) GGML_PAD((uintptr_t) params->wdata, 64);
        const int64_t K = src1->ne[0];
        const int64_t ncols = ggml_nrows(src1);
        const int64_t nchunk = K/QK8_0;
        const int64_t stride = act_stride(K);
        auto col_x = [&](int64_t col) {
            const int64_t i11 = col % src1->ne[1];
            const int64_t i12 = (col / src1->ne[1]) % src1->ne[2];
            const int64_t i13 = col / (src1->ne[1]*src1->ne[2]);
            return (const float *) ((const char *) src1->data + i11*src1->nb[1] + i12*src1->nb[2] + i13*src1->nb[3]);
        };
        if (ncols >= params->nth) {
            for (int64_t col = params->ith; col < ncols; col += params->nth) {
                act_row(col_x(col), act + col*stride, K, NPARTS == P5 || NPARTS == U5);
            }
        } else {
            // fewer columns than threads (decode): every thread converts its slice of each column's chunks, instead of
            // one thread converting a whole column while the rest wait at the caller's barrier
            const int64_t c0 = (params->ith*nchunk)/params->nth;
            const int64_t c1 = ((params->ith + 1)*nchunk)/params->nth;
            for (int64_t col = 0; col < ncols && c0 < c1; col++) {
                act_row(col_x(col) + c0*QK8_0, act + col*stride + c0, (c1 - c0)*QK8_0, NPARTS == P5 || NPARTS == U5);
            }
        }
        return act;
    }

    void forward_mul_mat(ggml_compute_params * params, ggml_tensor * op) {
        const ggml_tensor * src0 = op->src[0];
        const ggml_tensor * src1 = op->src[1];
        ggml_tensor *       dst  = op;
        GGML_TENSOR_BINARY_OP_LOCALS

        GGML_ASSERT(src1->type == GGML_TYPE_F32 && nb10 == sizeof(float));
        GGML_ASSERT(nb0 == sizeof(float));
        GGML_ASSERT(ne03 == 1 && ne13 == 1 && ne12 % ne02 == 0);

        act_chunk * act = convert_src1(params, src1);
#if defined(GGML_FORK_REPACK_SME)
        if (ne11 >= SME_MIN && sme_ok()) {
            forward_mul_mat_sme(params, op, act);
            return;
        }
#endif
        ggml_barrier(params->threadpool);

        const int64_t nsub   = ne00/SUB;
        const size_t  gbytes = group_bytes(src0);
        // the last group of a 2-D weight padded to 16 rows included
        const int64_t ngroup = (ne01 + ROWS - 1)/ROWS;
        const int64_t r2     = ne12/ne02;
        const int64_t g0 = (params->ith*ngroup)/params->nth;
        const int64_t g1 = ((params->ith + 1)*ngroup)/params->nth;
        // this thread's whole groups end at gw; a weight padded to 16 rows has one more group, the last thread's
        const int64_t gw = std::min(g1, ne01/ROWS);
        std::vector<const act_chunk *> acols(ne11);
        std::vector<float *> outs(ne11);
        std::vector<float> tail;
        for (int64_t i12 = 0; i12 < ne12; i12++) {
            const uint8_t * w = (const uint8_t *) src0->data + (i12/r2)*nb02;
            for (int64_t i11 = 0; i11 < ne11; i11++) {
                acols[i11] = act + (i11 + i12*ne11)*act_stride(ne00);
                outs[i11]  = (float *) ((char *) dst->data + i11*nb1 + i12*nb2) + g0*ROWS;
            }
            if (g0 < gw) {
                groups_dot_n<NPARTS, SCALE>((int) ne11, gw - g0, w + g0*gbytes, gbytes, nsub, acols.data(), outs.data());
            }
            if (gw < g1) {
                const int64_t rem = group_outs(dst, i12, gw, outs, tail);
                group_dot_n<NPARTS, SCALE>((int) ne11, w + gw*gbytes, nsub, acols.data(), outs.data());
                if (rem) {
                    flush_tail(dst, i12, gw, rem, tail);
                }
            }
        }
    }

    void forward_mul_mat_id(ggml_compute_params * params, ggml_tensor * op) {
        const ggml_tensor * src0 = op->src[0];
        const ggml_tensor * src1 = op->src[1];
        const ggml_tensor * ids  = op->src[2];
        ggml_tensor *       dst  = op;
        GGML_TENSOR_BINARY_OP_LOCALS

        GGML_ASSERT(src1->type == GGML_TYPE_F32 && nb10 == sizeof(float));
        GGML_ASSERT(nb0 == sizeof(float));
        GGML_ASSERT(ne03 == 1 && ne13 == 1);

        const int64_t n_ids  = ids->ne[0];
        const int64_t n_as   = ne02;
        const int64_t nsub   = ne00/SUB;
        const size_t  gbytes = group_bytes(src0);
        // the last group of a 2-D weight padded to 16 rows included (MUL_MAT_ID on it: one expert)
        const int64_t ngroup = (ne01 + ROWS - 1)/ROWS;

        act_chunk * act = convert_src1(params, src1);
        int64_t * counts = (int64_t *) GGML_PAD((uintptr_t) (act + ggml_nrows(src1)*act_stride(ne00)), 64);
        int32_t * slots  = (int32_t *) (counts + n_as);  // [n_as][ne12*n_ids] of (id, token)
        const int64_t cap = ne12*n_ids;

        if (params->ith == 0) {
            memset(counts, 0, n_as*sizeof(int64_t));
            for (int64_t t = 0; t < ids->ne[1]; t++) {
                for (int64_t id = 0; id < n_ids; id++) {
                    const int32_t e = *(const int32_t *) ((const char *) ids->data + t*ids->nb[1] + id*ids->nb[0]);
                    // every id < 0 skips the slot, as in the plain CPU product
                    GGML_ASSERT(e < n_as);
                    if (e < 0) {
                        memset((char *) dst->data + id*nb1 + t*nb2, 0, ne0*sizeof(float));
                        continue;
                    }
                    int32_t * sl = slots + 2*(e*cap + counts[e]);
                    sl[0] = (int32_t) id;
                    sl[1] = (int32_t) t;
                    counts[e]++;
                }
            }
        }
        ggml_barrier(params->threadpool);

#if defined(GGML_FORK_REPACK_SME)
        // experts with SME_MIN columns or more (the prompt): their (expert, group) tasks, in expert order, the first
        // sme_share of them by SME on the first thread (its packed columns kept while it stays on an expert); the other
        // threads split the rest and the tasks of the smaller experts, in the digit form
        std::vector<int32_t> big, small;
        for (int64_t e = 0; e < n_as; e++) {
            if (counts[e] >= SME_MIN) {
                big.push_back((int32_t) e);
            } else if (counts[e] > 0) {
                small.push_back((int32_t) e);
            }
        }
        if (!big.empty() && sme_ok()) {
            const int     nth   = params->nth;
            const int64_t nbig  = (int64_t) big.size()*ngroup;
            const int64_t nt    = nbig + (int64_t) small.size()*ngroup;
            const int64_t n_sme = sme_share(nbig, nth);
            int64_t t0 = 0, t1 = nth == 1 ? nt : n_sme;
            if (params->ith > 0) {
                t0 = n_sme + (params->ith - 1)*(nt - n_sme)/(nth - 1);
                t1 = n_sme + params->ith*(nt - n_sme)/(nth - 1);
            }
            std::vector<const act_chunk *> acols;
            std::vector<float *> outs, real;
            std::vector<float> tail;
            const float * A = nullptr;
            int64_t last_e = -1;
            for (int64_t cur = t0; cur < t1; cur++) {
                const int64_t e = cur < nbig ? big[cur/ngroup] : small[(cur - nbig)/ngroup], g = cur % ngroup, cnt = counts[e];
                if (e != last_e) {
                    acols.resize(cnt);
                    outs.resize(cnt);
                    for (int64_t k = 0; k < cnt; k++) {
                        const int32_t * sl = slots + 2*(e*cap + k);
                        acols[k] = act + ((sl[0] % ne11) + sl[1]*ne11)*act_stride(ne00);
                    }
                    // the SME tasks are the first thread's before n_sme (with one thread: every big expert's)
                    A = params->ith == 0 && cur < n_sme ? pack_thread((int) cnt, acols.data(), ne00/QK8_0) : nullptr;
                    last_e = e;
                }
                for (int64_t k = 0; k < cnt; k++) {
                    const int32_t * sl = slots + 2*(e*cap + k);
                    outs[k] = (float *) ((char *) dst->data + sl[0]*nb1 + sl[1]*nb2) + g*ROWS;
                }
                const uint8_t * w = (const uint8_t *) src0->data + e*nb02 + g*gbytes;
                const int64_t rem = slot_tail(ne01, g, outs, real, tail);
                if (A) {
                    group_dot_sme<NPARTS, SCALE>((int) cnt, w, nsub, A, outs.data());
                } else {
                    group_dot_n<NPARTS, SCALE>((int) cnt, w, nsub, acols.data(), outs.data());
                }
                if (rem) {
                    slot_tail_flush(rem, real, tail);
                }
            }
            // the packed columns (up to the batch's tokens x K floats) are not kept past the op
            if (params->ith == 0) {
                std::vector<float>().swap(pack_buf());
            }
            return;
        }
#endif

        const int64_t g0 = (params->ith*ngroup)/params->nth;
        const int64_t g1 = ((params->ith + 1)*ngroup)/params->nth;
        // this thread's whole groups end at gw; a weight padded to 16 rows has one more group, the last thread's
        const int64_t gw = std::min(g1, ne01/ROWS);
        std::vector<const act_chunk *> acols;
        std::vector<float *> outs, real;
        std::vector<float> tail;
        for (int64_t e = 0; e < n_as; e++) {
            const int64_t cnt = counts[e];
            if (cnt == 0 || g0 >= g1) {
                continue;
            }
            acols.resize(cnt);
            outs.resize(cnt);
            const uint8_t * w = (const uint8_t *) src0->data + e*nb02;
            for (int64_t k = 0; k < cnt; k++) {
                const int32_t * sl = slots + 2*(e*cap + k);
                const int64_t id = sl[0], t = sl[1];
                acols[k] = act + ((id % ne11) + t*ne11)*act_stride(ne00);
                outs[k]  = (float *) ((char *) dst->data + id*nb1 + t*nb2) + g0*ROWS;
            }
            if (g0 < gw) {
                groups_dot_n<NPARTS, SCALE>((int) cnt, gw - g0, w + g0*gbytes, gbytes, nsub, acols.data(), outs.data());
            }
            if (gw < g1) {
                for (int64_t k = 0; k < cnt; k++) {
                    outs[k] += (gw - g0)*ROWS;
                }
                const int64_t rem = slot_tail(ne01, gw, outs, real, tail);
                group_dot_n<NPARTS, SCALE>((int) cnt, w + gw*gbytes, nsub, acols.data(), outs.data());
                if (rem) {
                    slot_tail_flush(rem, real, tail);
                }
            }
        }
    }
};

// the types this repack takes
static bool fork_repack_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_T3_2:
        case GGML_TYPE_T3_3:
        case GGML_TYPE_U27_1:
        case GGML_TYPE_U81_1:
        case GGML_TYPE_U27_2:
        case GGML_TYPE_P5_1:
            return true;
        default:
            return false;
    }
}

// a 2-D U27_1 that the layout fits is repacked into U27_2's groups (82 bytes a block of 128 instead of 80): decided by
// the tensor a view comes from, the one allocated
static bool u27_1_is_grown(const struct ggml_tensor * cur) {
    const struct ggml_tensor * t = cur->view_src != nullptr ? cur->view_src : cur;
    return t->type == GGML_TYPE_U27_1 && t->ne[2] == 1 && t->ne[3] == 1 && t->ne[0] % SUB == 0;
}

}  // namespace ggml::cpu::repack_fork

size_t ggml_repack_fork_alloc_size(const struct ggml_tensor * t) {
    using namespace ggml::cpu::repack_fork;
    // a 2-D weight of these types: its rows padded to a multiple of 16 (the last group's zero rows), and a U27_1 grown
    if (t->view_src == nullptr && fork_repack_type(t->type) && t->ne[0] % SUB == 0 && t->ne[2] == 1 && t->ne[3] == 1) {
        const size_t rows = (size_t) ((t->ne[1] + ROWS - 1)/ROWS*ROWS);
        const size_t row  = u27_1_is_grown(t) ? (size_t) (t->ne[0]/SUB)*sizeof(block_u27_2) : ggml_row_size(t->type, t->ne[0]);
        return rows*row;
    }
    return ggml_nbytes(t);
}

const ggml::cpu::tensor_traits * ggml_repack_fork_get_traits(const struct ggml_tensor * cur) {
    using namespace ggml::cpu::repack_fork;
    static const tensor_traits<1, SC_GRID>  t3_2(GGML_TYPE_T3_2);
    static const tensor_traits<1, SC_F16X2> t3_3(GGML_TYPE_T3_3);
    static const tensor_traits<3, SC_F16>   u27_1(GGML_TYPE_U27_1);
    static const tensor_traits<4, SC_F16>   u81_1(GGML_TYPE_U81_1);
    static const tensor_traits<U5, SC_F16>  u27_2(GGML_TYPE_U27_2);
    // a 2-D U27_1 (dense weights; expert stacks keep their parts) in U27_2's groups: about 3 times faster to decode
    static const tensor_traits<U5, SC_F16>  u27_1_u5(GGML_TYPE_U27_1);
    static const tensor_traits<P5, SC_F16>   p5_1(GGML_TYPE_P5_1);
    if (cur->ne[0] % SUB != 0) {
        return nullptr;
    }
    // a row count that is not a multiple of 16: only a weight in two dimensions (its last group padded with zero rows:
    // ggml_repack_fork_alloc_size), or a view of all of it
    if (cur->ne[1] % ROWS != 0) {
        const ggml_tensor * base = cur->view_src != nullptr ? cur->view_src : cur;
        if (cur->ne[2] != 1 || cur->ne[3] != 1 || base->ne[2] != 1 || base->ne[3] != 1 ||
                (cur->view_src != nullptr && (cur->view_offs != 0 || cur->ne[1] != base->ne[1]))) {
            return nullptr;
        }
    }
    // a view of a repacked weight: the rows of the weight it comes from (the same nb[1]; no wider: a column prefix at
    // most), from a group of 16 rows, and its higher dimensions (where longer than 1) whole groups apart; anything else
    // (another row stride, nb[1] == 0, rows running into the next row's sub-blocks) has no traits
    if (cur->view_src != nullptr) {
        const size_t gb = ROWS*cur->view_src->nb[1];
        if (gb == 0 || cur->nb[1] != cur->view_src->nb[1] || cur->ne[0] > cur->view_src->ne[0] ||
                cur->view_offs % gb != 0 || (cur->ne[2] > 1 && cur->nb[2] % gb != 0) ||
                (cur->ne[3] > 1 && cur->nb[3] % gb != 0)) {
            return nullptr;
        }
    }
    // a grown U27_1 has no rows nb[1] apart: a view of it only from its first row, in two dimensions
    const bool u27_1_grown = u27_1_is_grown(cur);
    if (cur->view_src != nullptr && u27_1_grown && (cur->view_offs != 0 || cur->ne[2] != 1 || cur->ne[3] != 1)) {
        return nullptr;
    }
    switch (cur->type) {
        case GGML_TYPE_T3_2:  return &t3_2;
        case GGML_TYPE_T3_3:  return &t3_3;
        case GGML_TYPE_U27_1:
            if (u27_1_grown) {
                return &u27_1_u5;
            }
            return &u27_1;
        case GGML_TYPE_U81_1: return &u81_1;
        case GGML_TYPE_U27_2: return &u27_2;
        case GGML_TYPE_P5_1:  return &p5_1;
        default:              return nullptr;
    }
}

#else

size_t ggml_repack_fork_alloc_size(const struct ggml_tensor * t) {
    return ggml_nbytes(t);
}

const ggml::cpu::tensor_traits * ggml_repack_fork_get_traits(const struct ggml_tensor * cur) {
    GGML_UNUSED(cur);
    return nullptr;
}

#endif
