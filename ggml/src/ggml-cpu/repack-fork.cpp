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
// integer chunk sum equals the vec_dot's. A digit of byte b is d_n = ((3^n b mod 256) * 3) >> 8; of a P5_1 fraction
// byte f, (5 x_n) >> 8 with x_n = 5^n f mod 256.
// Digit form: a sub-block is decoded once to code bytes, 16 rows by 4 weights a vector, and each column costs 8
// dot-product instructions a chunk (groups_dot_digits). Its loops are blocked over columns and groups (COL_BLOCK,
// GROUP_BLOCK) so that the activations in use stay in cache. x86 takes this form for any number of columns (AVX2 with
// vpmaddubsw, or vpdpbusd where there is AVX-VNNI), NEON for more than a few.
// Telescoped form, for few columns on NEON: no digit is decoded. With x_n = 3^n b mod 256, 256 d_n = 3 x_n - x_{n+1}, so
// sum_n d_n y_n = (3 sum_{n<5} x_n y_n - sum_{n=1..5} x_n y_{n-1}) / 256: two sums of products of whole bytes. P5_1 is
// the same in base 5, 256 d_n = 5 x_n - x_{n+1}.
// The float part: per chunk the integer sum times the Q8_0 scale, summed over the sub-block's chunks, times the row's
// sub-block scale (the generic's order, as vec_dot); for T3_3 summed over chunks 0, 1 times d[0], then over chunks 2, 3
// times d[1] (the order of the x86 vec_dot).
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
#include "ops.h"
#include "traits.h"
#include "repack.h"
#include "repack-fork.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <algorithm>
#include <atomic>
#include <cstring>
#include <new>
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
#if defined(__ARM_FEATURE_SME)
// and the SME unit (Apple M4 and later, Arm C1): fp32 outer products for the prompt's many columns
#define GGML_FORK_REPACK_SME 1
#include <arm_sme.h>
#endif
#endif

#if defined(GGML_FORK_REPACK_512) || defined(GGML_FORK_REPACK_AVX2)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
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

// An integer sum that starts at the bits of the float 2^23 + 2^22 is, read as a float, that number plus the sum, exactly
// for a sum under 2^22 in size: a subtraction converts it.
static constexpr int32_t SUM_BIAS_BITS = 0x4B400000;
[[maybe_unused]] static constexpr float SUM_BIAS = 12582912.0f;

// the offset of a weight's code inside the start of a chunk's sum: what the many-column tiles of this build subtract
static constexpr int start_offset(int nparts) {
    return code_offset(nparts);
}

// a 32-weight chunk of one activation column, from its Q8_0 block
struct act_chunk {
    int32_t y4[8];     // y[4q .. 4q+3], q = 0..4; then weights 20 .. 31 in the digit form's order: (20, 24, 21, 25),
                       // (22, 26, 23, 27), (28 .. 31); P5 and U5: 20 .. 31 in order
    int32_t start[4];  // each SUM_BIAS_BITS - start_offset*ysum: where a tile's sum of digits times activations starts, to
                       // end as the sum of codes times activations
    int32_t unused[2];
    int32_t ysum;      // sum of y[0..31]
    float   d;         // the Q8_0 scale
};
static_assert(sizeof(act_chunk) == 64, "act_chunk is a cache line");
static_assert(32*40*128 < (1 << 22), "a chunk's sum of codes fits under the bias");

// the activations of K weights for a product with a type of kind NPARTS
template <int NPARTS>
static void act_row(const float * x, act_chunk * a, int64_t K) {
    constexpr bool natural = NPARTS == P5 || NPARTS == U5;
#if defined(GGML_FORK_REPACK_512) || defined(GGML_FORK_REPACK_AVX2)
    const __m256i order = _mm256_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                                           0, 1, 2, 3, 4, 8, 5, 9, 6, 10, 7, 11, 12, 13, 14, 15);
    constexpr int NB = 16;
    block_q8_0 b[NB];
    for (int64_t g0 = 0; g0 < K/QK8_0; g0 += NB) {
        const int nb = (int) std::min<int64_t>(NB, K/QK8_0 - g0);
        quantize_row_q8_0(x + g0*QK8_0, b, nb*QK8_0);
        for (int g = 0; g < nb; g++) {
            act_chunk & c = a[g0 + g];
            const __m256i y = _mm256_loadu_si256((const __m256i *) b[g].qs);
            _mm256_storeu_si256((__m256i *) c.y4, natural ? y : _mm256_shuffle_epi8(y, order));
            // the bytes + 128, unsigned, added up
            const __m256i s4 = _mm256_sad_epu8(_mm256_xor_si256(y, _mm256_set1_epi8((char) 0x80)), _mm256_setzero_si256());
            const __m128i s2 = _mm_add_epi64(_mm256_castsi256_si128(s4), _mm256_extracti128_si256(s4, 1));
            c.ysum = _mm_cvtsi128_si32(_mm_add_epi64(s2, _mm_unpackhi_epi64(s2, s2))) - 32*128;
            c.d    = GGML_CPU_FP16_TO_FP32(b[g].d);
            _mm_storeu_si128((__m128i *) c.start, _mm_set1_epi32(SUM_BIAS_BITS - start_offset(NPARTS)*c.ysum));
        }
    }
#else
    for (int64_t g = 0; g < K/QK8_0; g++) {
        block_q8_0 b;
        quantize_row_q8_0(x + g*QK8_0, &b, QK8_0);
        act_chunk & c = a[g];
        const int8_t * y = b.qs;
        int s = 0;
        for (int i = 0; i < QK8_0; i++) {
            s += y[i];
        }
        c.ysum = s;
        c.d    = GGML_CPU_FP16_TO_FP32(b.d);
        for (int i = 0; i < 4; i++) {
            c.start[i] = SUM_BIAS_BITS - start_offset(NPARTS)*s;
        }
        static constexpr int yh_order[12] = {20, 24, 21, 25, 22, 26, 23, 27, 28, 29, 30, 31};
        int8_t yh[12];
        for (int i = 0; i < 12; i++) {
            yh[i] = y[natural ? 20 + i : yh_order[i]];
        }
        memcpy(c.y4, y, 20);
        memcpy(c.y4 + 5, yh, sizeof(yh));
    }
#endif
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
static constexpr int    COL_BLOCK    = 64;
static constexpr int    GROUP_BLOCK  = 8;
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

// the first of the 4 bits of a P5 chunk's masks that hold the pairs of row r: the kernels' byte lane of its weight 24 / 28
static int p5_lane(int r) {
#if defined(GGML_FORK_REPACK_512) || defined(GGML_FORK_REPACK_NEON)
    return 4*r;
#else
    // the AVX2 row halves: rows 0-3 and 8-11, then rows 4-7 and 12-15
    return 32*((r >> 2) & 1) + 16*(r >> 3) + 4*(r & 3);
#endif
}

// sub-block s of 16 rows of P5_1 (the first at row0, rsz bytes each) into the P5 sub-block at sb
static void repack_p5_sub(const uint8_t * row0, size_t rsz, int64_t s, uint8_t * sb) {
    uint8_t * pd = sb + scale_bytes(SC_F16);
    uint64_t mask[3][4] = {};
    for (int r = 0; r < ROWS; r++) {
        sub_src ss;
        get_sub(GGML_TYPE_P5_1, row0 + r*rsz, s, ss);
        memcpy(sb + 2*r, ss.scale, 2);
        const uint8_t * qs = ss.qs[0];
        for (int c = 0; c < 4; c++) {
            memcpy(pd + P5_CHUNK*c + 4*r,      qs + 8*c,     4);
            memcpy(pd + P5_CHUNK*c + 64 + 4*r, qs + 8*c + 4, 4);
        }
        // 16 pairs of 3 bits, four a chunk
        uint32_t h0;
        uint16_t h1;
        memcpy(&h0, qs + 32, 4);
        memcpy(&h1, qs + 36, 2);
        const uint64_t h = h0 | (uint64_t) h1 << 32;
        for (int k = 0; k < 3; k++) {
            // bit k of every pair: those of chunk c go to bits 12c .. 12c + 3
            uint64_t x = (h >> k) & 0x249249249249ull;
            x = (x | x >> 2) & 0x0C30C30C30C3ull;
            x = (x | x >> 4) & 0x00F00F00F00Full;
            for (int c = 0; c < 4; c++) {
                mask[k][c] |= ((x >> 12*c) & 15) << p5_lane(r);
            }
        }
    }
    for (int c = 0; c < 4; c++) {
        for (int k = 0; k < 3; k++) {
            memcpy(pd + P5_CHUNK*c + 128 + 8*k, &mask[k][c], 8);
        }
    }
}

// the codes of a chunk (32 weights) in 16 rows as they go into a U5 chunk: lane 4r + k of vector q is weight 4q + k of row r
typedef uint16_t u5_codes[8][4*ROWS];

// chunk c of 16 rows of U27_2: codes 0..31, the block's little-endian 5-bit stream
static void u27_2_codes(const sub_src rows[ROWS], int c, u5_codes codes) {
    for (int r = 0; r < ROWS; r++) {
        for (int q = 0; q < 8; q++) {
            // 20 bits: they start with a byte or in the middle of one
            const uint8_t * b = rows[r].qs[0] + 20*c + 5*q/2;
            const uint32_t v = ((uint32_t) b[0] | (uint32_t) b[1] << 8 | (uint32_t) b[2] << 16) >> (q % 2 ? 4 : 0);
            for (int k = 0; k < 4; k++) {
                codes[q][4*r + k] = (uint16_t) ((v >> 5*k) & 31u);
            }
        }
    }
}

// chunk c of 16 rows of U27_1: codes 9a + 3b + c, 0..26, from the block's three parts (qs[0..2], qh[0..2]: a, b, c;
// ggml-common.h: chunk c, weight 4i + k digit i of qs[4c + k] (i < 5), 20 + k / 24 + k digit k of qs[16 + 2c] /
// qs[17 + 2c], 28 / 29 their digit 4, 30 / 31 digits 2 (c % 2), 2 (c % 2) + 1 of qh[c / 2])
static void u27_1_codes(const sub_src rows[ROWS], int c, u5_codes codes) {
    // digit n of a byte b is (x*3) >> 8 with x = b 3^n mod 256. x[p][i]: the x of weights 4q .. 4q + 3 in part p, for
    // q = 0 (the digits after them are q = 1 .. 4), 5, 6, 7
    uint16_t x[3][4][4*ROWS];
    // a byte times this: the byte times 1, 3, 9, 27, a lane each
    const uint64_t pow3 = 1 | 3 << 16 | 9ull << 32 | 27ull << 48;
    for (int p = 0; p < 3; p++) {
        for (int r = 0; r < ROWS; r++) {
            const uint8_t * qs = rows[r].qs[p];
            const uint64_t a = qs[16 + 2*c];
            const uint64_t b = qs[17 + 2*c];
            const uint64_t h = rows[r].qh[p][c/2]*(c % 2 ? 9 : 1);
            const uint64_t v[4] = {
                qs[4*c] | (uint64_t) qs[4*c + 1] << 16 | (uint64_t) qs[4*c + 2] << 32 | (uint64_t) qs[4*c + 3] << 48,
                a*pow3,
                b*pow3,
                (81*a) | (81*b) << 16 | h << 32 | (3*h) << 48,
            };
            for (int i = 0; i < 4; i++) {
                memcpy(&x[p][i][4*r], &v[i], sizeof(v[i]));
            }
        }
    }
    for (int q = 0; q < 8; q++) {
        const int i = q < 5 ? 0 : q - 4;
        uint16_t * xa = x[0][i];
        uint16_t * xb = x[1][i];
        uint16_t * xc = x[2][i];
        for (int j = 0; j < 4*ROWS; j++) {
            xa[j] = (uint16_t) ((xa[j] & 0xFF)*3);
            xb[j] = (uint16_t) ((xb[j] & 0xFF)*3);
            xc[j] = (uint16_t) ((xc[j] & 0xFF)*3);
            codes[q][j] = (uint16_t) ((xa[j] >> 8)*9 + (xb[j] >> 8)*3 + (xc[j] >> 8));
        }
    }
}

// 16 rows' codes into the U5 chunk at cd (see U5_CHUNK)
static void repack_u5_chunk(uint8_t * GGML_RESTRICT cd, const u5_codes codes) {
    uint16_t high[4*ROWS] = {};
    for (int q = 0; q < 8; q++) {
        for (int j = 0; j < 32; j++) {
            cd[32*q + j] = (uint8_t) ((codes[q][j] & 15) | (codes[q][32 + j] & 15) << 4);
        }
        for (int j = 0; j < 4*ROWS; j++) {
            high[j] = (uint16_t) (high[j] | ((codes[q][j] >> 4) & 1) << q);
        }
    }
    for (int j = 0; j < 4*ROWS; j++) {
        cd[256 + j] = (uint8_t) high[j];
    }
}

// sub-block s of 16 rows of U27_1 or U27_2 (the first at row0, rsz bytes each) into the U5 sub-block at sb
static void repack_u5_sub(ggml_type type, const uint8_t * row0, size_t rsz, int64_t s, uint8_t * sb) {
    sub_src rows[ROWS];
    for (int r = 0; r < ROWS; r++) {
        get_sub(type, row0 + r*rsz, s, rows[r]);
        memcpy(sb + 2*r, rows[r].scale, 2);
    }
    for (int c = 0; c < 4; c++) {
        u5_codes codes;
        if (type == GGML_TYPE_U27_1) {
            u27_1_codes(rows, c, codes);
        } else {
            u27_2_codes(rows, c, codes);
        }
        repack_u5_chunk(sb + scale_bytes(SC_F16) + U5_CHUNK*c, codes);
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
                if (td.nparts == P5) {
                    repack_p5_sub(tmp.data(), rsz, s, sb);
                    continue;
                }
                if (td.nparts == U5) {
                    repack_u5_sub(t->type, tmp.data(), rsz, s, sb);
                    continue;
                }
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

#if defined(GGML_FORK_REPACK_512) || defined(GGML_FORK_REPACK_AVX2)

// x86, both sections: the loops over a tile's groups, columns and code vectors, whose counts are template arguments
#if defined(__clang__)
#define FORK_UNROLL _Pragma("clang loop unroll(full)")
#elif defined(__GNUC__)
#define FORK_UNROLL _Pragma("GCC unroll 16")
#else
#define FORK_UNROLL
#endif

#if defined(_MSC_VER)
#define FORK_INLINE __forceinline
#define FORK_NOINLINE __declspec(noinline)
#else
#define FORK_INLINE inline __attribute__((always_inline))
#define FORK_NOINLINE __attribute__((noinline))
#endif

// the compiler must have v in a register here: it neither loads it again at each use nor reorders a chain of additions
// that passes through it
#if defined(__GNUC__)
#define FORK_IN_REG(v) __asm__("" : "+v"(v))
#else
#define FORK_IN_REG(v) (void) 0
#endif

// The next tile's size out of left groups or columns: the most a tile takes, and the last three tiles even (at 4 a tile,
// 9 columns are 3 + 3 + 3, not 4 + 4 + 1: a tile of one group or column has too few sums to keep the multipliers busy).
static inline int tile_step(int left, int most) {
    return left >= 3*most ? most : left > 2*most ? (left + 2)/3 : left > most ? (left + 1)/2 : left;
}

// The weights of a product with few columns come from memory, and the kernels know what they read next: they ask for it
// AHEAD_L1 bytes before they read it and, where they take weights faster than that alone brings them (AVX-512; with 256-bit
// vectors the dense 27-level types), then for what they read AHEAD_L2 bytes later, into L2. Measured on a Golden Cove server
// core, one to eight threads, 0.5 GB of weights: 2 to 8 KB are equally good for AHEAD_L1, and with the two requests in the
// other order the pair is slower than the near one alone.
static constexpr int64_t AHEAD_L1 = 2048;
static constexpr int64_t AHEAD_L2 = 8192;

static bool cpu_is_intel() {
    static const bool intel = [] {
#if defined(_MSC_VER)
        int v[4];
        __cpuid(v, 0);
        return v[1] == 0x756e6547;  // "Genu"
#else
        unsigned a = 0, b = 0, c = 0, d = 0;
        return __get_cpuid(0, &a, &b, &c, &d) != 0 && b == 0x756e6547;  // "Genu"
#endif
    }();
    return intel;
}

// Whether a dense product of nc columns asks for its weights. A Zen 5 core reads one long stream with its own prefetchers as
// fast as the memory gives it, and requests beside them cost it 2 to 7 % (one to eight threads). So a core that is not Intel's
// asks only where the weights are taken slowly: up to so many bytes of a sub-block a column. The groups of an expert
// (MUL_MAT_ID) are a short stream: every core asks for them.
static bool asks_ahead(size_t sb_bytes, int64_t nc) {
#if defined(GGML_FORK_REPACK_512)
    constexpr int64_t SLOW = 512;
#else
    constexpr int64_t SLOW = 1024;
#endif
    return cpu_is_intel() || (int64_t) sb_bytes <= SLOW*nc;
}

// How a thread reads its weights: ng groups of nsub sub-blocks, nb groups at a time, a sub-block of each in turn; then the
// groups at then (null: not known).
struct read_order {
    // from a sub-block of the i-th of the nb groups to the one that is read n sub-blocks later
    struct lead {
        int64_t bytes[GROUP_BLOCK];
        int64_t subs [GROUP_BLOCK];  // how much further that one is in its own group
        FORK_INLINE lead(int64_t n, int64_t gbytes, int64_t nb, int64_t sbytes) {
            for (int64_t i = 0; i < nb; i++) {
                subs [i] = (i + n)/nb;
                bytes[i] = ((i + n) % nb - i)*gbytes + subs[i]*sbytes;
            }
        }
    };
    lead            l1, l2;
    int64_t         nsub;
    int64_t         skip;  // from the end of a group to the start of the one nb further
    const uint8_t * end;
    const uint8_t * then;

    FORK_INLINE read_order(const uint8_t * grp, int64_t gbytes, int64_t ng, int64_t nb, int64_t nsub, int64_t sbytes, const uint8_t * then) :
        l1((AHEAD_L1 + sbytes - 1)/sbytes, gbytes, nb, sbytes), l2((AHEAD_L2 + sbytes - 1)/sbytes, gbytes, nb, sbytes),
        nsub(nsub), skip(nb*gbytes - nsub*sbytes), end(grp + ng*gbytes), then(then) {}

    // sb: sub-block s of the i-th of the nb groups; null: not known
    FORK_INLINE const uint8_t * after(const lead & l, const uint8_t * sb, int64_t i, int64_t s) const {
        const uint8_t * p = sb + l.bytes[i] + (s + l.subs[i] < nsub ? 0 : skip);
        return p < end ? p : then != nullptr ? then + (p - end) : nullptr;
    }
};

// What a thread asks for while it reads sub-block s of the i-th of the nb groups, sb. A request holds one of the core's buffers
// for lines on their way to L1 (16 in a Golden Cove core), and the loads behind it wait when all of them are taken. So the
// kernels ask in each step of a sub-block's work for a part of the lines; up to 16 lines they ask for in the first step.
template <size_t SB_BYTES, bool L2>
struct lines_ahead {
    const uint8_t * p1 = nullptr;
    const uint8_t * p2 = nullptr;

    FORK_INLINE lines_ahead() {}
    FORK_INLINE lines_ahead(const read_order & o, const uint8_t * sb, int64_t i, int64_t s) :
        p1(o.after(o.l1, sb, i, s)), p2(L2 ? o.after(o.l2, sb, i, s) : nullptr) {}

    // in step k of n
    FORK_INLINE void ask(int k, int n) const {
        constexpr int LINES = (int) ((SB_BYTES + 63)/64);
        const int parts = LINES > 16 ? n : 1;
        const int l0 = LINES*std::min(k, parts)/parts, l1 = LINES*std::min(k + 1, parts)/parts;
        if (p1 != nullptr) {
            for (int l = l0; l < l1; l++) {
                _mm_prefetch((const char *) p1 + 64*l, _MM_HINT_T0);
            }
        }
        if (p2 != nullptr) {
            for (int l = l0; l < l1; l++) {
                _mm_prefetch((const char *) p2 + 64*l, _MM_HINT_T1);
            }
        }
    }
};

// The sums of a block of groups and columns are stored when the block is done, a few lines each to places that are far
// apart. A tile (n_g groups from g, n columns) asks for its lines when it computes the block's first sub-block
static FORK_INLINE void fetch_outs(float * const * out, int64_t g, int n_g, int n) {
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < n_g; i++) {
            _mm_prefetch((const char *) (out[j] + (g + i)*ROWS), _MM_HINT_T0);
        }
    }
}

#else

// NEON's kernels do not ask
static bool asks_ahead(size_t /* sb_bytes */, int64_t /* nc */) { return false; }

#endif

#if defined(GGML_FORK_REPACK_512)

// AVX-512: the digit form for any number of columns. A sub-block is decoded once to its codes plus the offset as bytes,
// then every column is 8 vpdpbusd a chunk. W[c][q] lane r holds row r's weights 32c + 4q .. 32c + 4q + 3 for q < 5, then
// (20, 24, 21, 25), (22, 26, 23, 27), (28 .. 31) (act_chunk::y4[5..7]); P5 and U5 have all their weights in order.

static FORK_INLINE __m512i load64(const void * p) { return _mm512_loadu_si512(p); }

// Digits come several at a time. mul_bytes gives both halves of a byte vector as 16-bit products with m < 128
// (vpmaddubsw takes it signed): l holds the even bytes', h the odd bytes'. A product with 3^n (5^n for P5) has the first
// n digits of the fraction, as one number, in its high byte and the fraction after them in its low byte: mul_next reads
// that low byte, the high byte is multiplied by 0.
struct prod { __m512i l, h; };
static FORK_INLINE prod mul_bytes(__m512i x, int m) {
    return { _mm512_maddubs_epi16(x, _mm512_set1_epi16((short) m)), _mm512_maddubs_epi16(x, _mm512_set1_epi16((short) (m << 8))) };
}
static FORK_INLINE prod mul_next(prod t, int m) {
    const __m512i k = _mm512_set1_epi16((short) m);
    return { _mm512_maddubs_epi16(t.l, k), _mm512_maddubs_epi16(t.h, k) };
}
// the high bytes of the products, in the order of the bytes multiplied: (l >> 8) | (h & 0xFF00)
static FORK_INLINE __m512i high_bytes(prod t) {
    return _mm512_ternarylogic_epi32(_mm512_srli_epi16(t.l, 8), t.h, _mm512_set1_epi16((short) 0xFF00), 0xF8);
}

// the number of two trits (0 .. 8) or, for vpermb, of three (0 .. 26) to each of its trits, times the part's multiplier
template <int M>
struct trit_tables {
    alignas(64) uint8_t two[2][64];
    alignas(64) uint8_t qh[64];     // the first trit in the lower half's lanes, the second in the upper's
    alignas(64) uint8_t three[3][64];
    constexpr trit_tables() : two{}, qh{}, three{} {
        for (int i = 0; i < 64; i++) {
            const int p = i % 16;
            two[0][i]   = (uint8_t) (p < 9 ? M*(p/3) : 0);
            two[1][i]   = (uint8_t) (p < 9 ? M*(p % 3) : 0);
            qh[i]       = i < 32 ? two[0][i] : two[1][i];
            three[0][i] = (uint8_t) (i < 27 ? M*(i/9) : 0);
            three[1][i] = (uint8_t) (i < 27 ? M*(i/3 % 3) : 0);
            three[2][i] = (uint8_t) (i < 27 ? M*(i % 3) : 0);
        }
    }
};
template <int M> static constexpr trit_tables<M> k_trits;

template <bool FIRST>
static FORK_INLINE void put(__m512i & d, __m512i v) {
    d = FIRST ? v : _mm512_add_epi8(d, v);
}

// the five digits of every byte of b, times the part's multiplier M, set (the first part) or added to D[0 .. 4]
template <int M, bool FIRST>
static FORK_INLINE void trits(__m512i b, __m512i D[5]) {
    const trit_tables<M> & T = k_trits<M>;
    prod t = mul_bytes(b, 9);
    __m512i p = high_bytes(t);
    put<FIRST>(D[0], _mm512_shuffle_epi8(load64(T.two[0]), p));
    put<FIRST>(D[1], _mm512_shuffle_epi8(load64(T.two[1]), p));
#if defined(__AVX512VBMI__)
    p = high_bytes(mul_next(t, 27));
    put<FIRST>(D[2], _mm512_permutexvar_epi8(p, load64(T.three[0])));
    put<FIRST>(D[3], _mm512_permutexvar_epi8(p, load64(T.three[1])));
    put<FIRST>(D[4], _mm512_permutexvar_epi8(p, load64(T.three[2])));
#else
    t = mul_next(t, 9);
    p = high_bytes(t);
    put<FIRST>(D[2], _mm512_shuffle_epi8(load64(T.two[0]), p));
    put<FIRST>(D[3], _mm512_shuffle_epi8(load64(T.two[1]), p));
    // one trit left (0 .. 2): the second table's first entries
    put<FIRST>(D[4], _mm512_shuffle_epi8(load64(T.two[1]), high_bytes(mul_next(t, 3))));
#endif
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

// parts P .. NPARTS - 1 of chunks 2k and 2k + 1 of a base-3 sub-block, added up: the quads' digits W[c][0 .. 4], the
// pair bytes' digits D[n] (chunk 2k in the low 32 bytes, 2k + 1 in the high) and the qh bytes' DQ (the same halves)
template <int NPARTS, int P, size_t SCALE_BYTES>
static FORK_INLINE void trit_parts(const uint8_t * sb, int k, __m512i W[2][8], __m512i D[5], __m512i & DQ) {
    if constexpr (P < NPARTS) {
        constexpr int M = part_mult(NPARTS, P);
        const uint8_t * pd = sb + SCALE_BYTES + P*PART_BYTES;
        const uint8_t * cd = pd + 32 + 2*96*k;
        trits<M, P == 0>(load64(cd), W[0]);
        trits<M, P == 0>(load64(cd + 96), W[1]);
        trits<M, P == 0>(_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) (cd + 64))),
                                            _mm256_loadu_si256((const __m256i *) (cd + 96 + 64)), 1), D);
        // qh (one 4-trit byte pair a row for all chunks): digit c for chunk c
        prod t = mul_bytes(_mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *) pd)), 9);
        if (k == 1) {
            t = mul_next(t, 9);
        }
        put<P == 0>(DQ, _mm512_shuffle_epi8(load64(k_trits<M>.qh), high_bytes(t)));
        trit_parts<NPARTS, P + 1, SCALE_BYTES>(sb, k, W, D, DQ);
    }
}

// chunks 2k and 2k + 1 of a sub-block, as 8 code vectors each
template <int NPARTS, int SCALE>
static FORK_INLINE void decode_trits(const uint8_t * sb, int k, __m512i W[2][8]) {
    __m512i D[5];
    __m512i DQ;
    trit_parts<NPARTS, 0, scale_bytes(SCALE)>(sb, k, W, D, DQ);
    // the (digit, digit) words of a row side by side
    for (int c = 0; c < 2; c++) {
        const __m512i ix = load64(k_pair_gather.v[c]);
        W[c][5] = _mm512_permutex2var_epi16(D[0], ix, D[1]);
        W[c][6] = _mm512_permutex2var_epi16(D[2], ix, D[3]);
        W[c][7] = _mm512_permutex2var_epi16(D[4], ix, DQ);
    }
}

// P5: a five-level digit of a fraction byte f is d_n = (5 x_n) >> 8 with x_n = 5^n f mod 256. A chunk's weights 4q ..
// 4q + 3 are digit q of the A bytes (q < 3), digit q - 3 of the B bytes (q < 6), then digit q - 6 of the pair fields.
#if defined(__AVX512VBMI__)
// the three digits of a 7-bit fraction (a byte's upper bits), and the two of a 5-bit pair field (repeated: vpermb reads
// six bits of the index)
struct p5_tables {
    alignas(64) uint8_t byte[3][2][64];
    alignas(64) uint8_t pair[2][64];
    constexpr p5_tables() : byte{}, pair{} {
        for (int i = 0; i < 128; i++) {
            int x = 2*i;
            for (int n = 0; n < 3; n++) {
                byte[n][i/64][i % 64] = (uint8_t) ((5*x) >> 8);
                x = (5*x) & 255;
            }
        }
        for (int i = 0; i < 64; i++) {
            const int x = (i & 31) << 3;
            pair[0][i] = (uint8_t) ((5*x) >> 8);
            pair[1][i] = (uint8_t) ((5*((5*x) & 255)) >> 8);
        }
    }
};
static constexpr p5_tables k_p5;
#endif

// W[n] = digit n of every byte of the fractions v, n < ND
template <int ND>
static FORK_INLINE void p5_digits(__m512i v, __m512i * W) {
    prod t = mul_bytes(v, 5);
    W[0] = high_bytes(t);
    for (int n = 1; n < ND; n++) {
        t = mul_next(t, 5);
        W[n] = high_bytes(t);
    }
}

template <int SCALE>
static FORK_INLINE void decode_p5(const uint8_t * sb, int k, __m512i W[2][8]) {
    for (int c = 0; c < 2; c++) {
        const uint8_t * cd = sb + scale_bytes(SCALE) + P5_CHUNK*(2*k + c);
        const __m512i a = load64(cd);
        const __m512i b = load64(cd + 64);
        uint64_t m[3];
        memcpy(m, cd + 128, sizeof(m));
        // the pair fields: bit 0 from the A byte, bit 1 from the B byte's bit 0, bits 2 .. 4 from the three masks
        __m512i g = _mm512_maskz_mov_epi8(_cvtu64_mask64(m[0]), _mm512_set1_epi8(4));
        g = _mm512_mask_add_epi8(g, _cvtu64_mask64(m[1]), g, _mm512_set1_epi8(8));
        g = _mm512_mask_add_epi8(g, _cvtu64_mask64(m[2]), g, _mm512_set1_epi8(16));
        // bit 0 of a and the bits above it of 2 b, then the bits above bit 1 from g
        g = _mm512_ternarylogic_epi32(_mm512_ternarylogic_epi32(a, _mm512_add_epi8(b, b), _mm512_set1_epi8(1), 0xE4), g, _mm512_set1_epi8(3), 0xE4);
#if defined(__AVX512VBMI__)
        // vpermi2b reads the low 7 bits of its index
        const __m512i ia = _mm512_srli_epi16(a, 1), ib = _mm512_srli_epi16(b, 1);
        for (int n = 0; n < 3; n++) {
            const __m512i t0 = load64(k_p5.byte[n][0]), t1 = load64(k_p5.byte[n][1]);
            W[c][n]     = _mm512_permutex2var_epi8(t0, ia, t1);
            W[c][3 + n] = _mm512_permutex2var_epi8(t0, ib, t1);
        }
        W[c][6] = _mm512_permutexvar_epi8(g, load64(k_p5.pair[0]));
        W[c][7] = _mm512_permutexvar_epi8(g, load64(k_p5.pair[1]));
#else
        const __m512i kfe = _mm512_set1_epi8((char) 0xFE);
        p5_digits<3>(_mm512_and_si512(a, kfe), &W[c][0]);
        p5_digits<3>(_mm512_and_si512(b, kfe), &W[c][3]);
        // the fields are below 32: no bit crosses a byte
        p5_digits<2>(_mm512_slli_epi16(g, 3), &W[c][6]);
#endif
    }
}

// U5: code vector q of chunk c = its nibble array's low nibbles (codes 0-31), then the high (32-63), with bit 4 from the
// bit-4 bytes (bit q of each byte). 16-bit shifts are safe here: after the mask, bit 4 of a byte only ever comes from
// its own byte for the shifts 4 - q (q <= 4) and q - 4 (q > 4).
template <int SCALE>
static FORK_INLINE void decode_u5(const uint8_t * sb, int k, __m512i W[2][8]) {
    const __m512i lo4 = _mm512_set1_epi8(0x0F);
    const __m512i lo5 = _mm512_set1_epi8(0x1F);
    // the 32 bytes in both halves, the upper half shifted down by a nibble
    const __m512i sh  = _mm512_setr_epi64(0, 0, 0, 0, 4, 4, 4, 4);
    for (int c = 0; c < 2; c++) {
        const uint8_t * cd = sb + scale_bytes(SCALE) + U5_CHUNK*(2*k + c);
        __m512i hb = load64(cd + 256);
        FORK_IN_REG(hb);
        FORK_UNROLL
        for (int q = 0; q < 8; q++) {
            const __m512i n = _mm512_srlv_epi64(_mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *) (cd + 32*q))), sh);
            const __m512i h = q <= 4 ? _mm512_slli_epi16(hb, q <= 4 ? 4 - q : 0) : _mm512_srli_epi16(hb, q > 4 ? q - 4 : 0);
            // bits 0 .. 3 of n, bit 4 of h
            W[c][q] = _mm512_and_si512(_mm512_ternarylogic_epi32(n, h, lo4, 0xE4), lo5);
        }
    }
}

// W[c] = the code vectors of chunk 2k + c of a sub-block
template <int NPARTS, int SCALE>
static FORK_INLINE void decode_pair(const uint8_t * sb, int k, __m512i W[2][8]) {
    if constexpr (NPARTS == P5) {
        decode_p5<SCALE>(sb, k, W);
    } else if constexpr (NPARTS == U5) {
        decode_u5<SCALE>(sb, k, W);
    } else {
        decode_trits<NPARTS, SCALE>(sb, k, W);
    }
}

// The scales of 16 grid codes. The grid doubles every 32 codes (D[k + 32] = 2 D[k] exactly for k > 0), so D[k] is
// D[32 + k % 32] with k / 32 - 1 added to its exponent, and D[0] = 0. A gather of 16 lanes takes 13 to 26 cycles on Zen 4,
// Zen 5 and Rocket Lake.
static FORK_INLINE __m512 grid_scales(__m128i k8) {
    const __m512i k = _mm512_cvtepu8_epi32(k8);
    // vpermi2d reads the low 5 bits of its index
    const __m512i d = _mm512_permutex2var_epi32(load64(ggml_cpu_t3_2_grid + 32), k, load64(ggml_cpu_t3_2_grid + 48));
    const __m512i e = _mm512_slli_epi32(_mm512_sub_epi32(_mm512_srli_epi32(k, 5), _mm512_set1_epi32(1)), 23);
    return _mm512_castsi512_ps(_mm512_maskz_add_epi32(_mm512_test_epi32_mask(k, k), d, e));
}

// the 16 rows' scales of a sub-block: D[0] applies to chunks 0, 1 and D[1] to chunks 2, 3 (the same unless SC_F16X2)
template <int SCALE>
static FORK_INLINE void sub_scales(const uint8_t * sb, __m512 D[2]) {
    if constexpr (SCALE == SC_GRID) {
        D[0] = grid_scales(_mm_loadu_si128((const __m128i *) sb));
    } else {
        D[0] = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) sb));
    }
    if constexpr (SCALE == SC_F16X2) {
        D[1] = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (sb + 2*ROWS)));
    } else {
        D[1] = D[0];
    }
}

// groups a tile, at most and for a number of columns, and columns a tile by its groups: up to 15 sums. Two multipliers of
// 5 cycles' latency need 10 at the least, and 16 sums with their floats leave a compiler too few registers: GCC's code for
// Zen 4 then loads a code vector again for every column (on Zen 5 the tiles of 16 sums take 1.2 times as long)
static constexpr int TILE_NG = 4;
static constexpr int tile_groups(int nc) { return nc < 4 || nc == 6 ? TILE_NG : 3; }
static constexpr int tile_cols(int ng) { return 15/ng; }

// fsum[j][g] += (the sum over chunk c's 32 weights of code times activation) * d8, for NG groups' code vectors W[g][c]
// and NT columns' activations a[j][c]. One broadcast of an activation word serves all the groups, one load of a code
// vector all the columns.
template <int NG, int NT, int NC>
static FORK_INLINE void chunk_dot(const __m512i (*W)[NC][8], const act_chunk * const * a, int c, __m512 fsum[NT][NG]) {
    // with few sums, two a (group, column), of the even and the odd q: the products of one wait for each other
    constexpr int NS = NG*NT <= 4 ? 2 : 1;
    __m512i tot[NT][NG][NS];
    FORK_UNROLL
    for (int j = 0; j < NT; j++) {
        const __m512i t = _mm512_set1_epi32(a[j][c].start[0]);
        FORK_UNROLL
        for (int g = 0; g < NG; g++) {
            tot[j][g][NS - 1] = _mm512_setzero_si512();
            tot[j][g][0]      = t;
        }
    }
    FORK_UNROLL
    for (int q = 0; q < 8; q++) {
        __m512i w[NG];
        FORK_UNROLL
        for (int g = 0; g < NG; g++) {
            w[g] = W[g][c][q];
        }
        FORK_UNROLL
        for (int j = 0; j < NT; j++) {
            const __m512i y = _mm512_set1_epi32(a[j][c].y4[q]);
            FORK_UNROLL
            for (int g = 0; g < NG; g++) {
                tot[j][g][q % NS] = _mm512_dpbusd_epi32(tot[j][g][q % NS], w[g], y);
            }
        }
    }
    FORK_UNROLL
    for (int j = 0; j < NT; j++) {
        const __m512 d8 = _mm512_set1_ps(a[j][c].d);
        FORK_UNROLL
        for (int g = 0; g < NG; g++) {
            const __m512i t = NS == 1 ? tot[j][g][0] : _mm512_add_epi32(tot[j][g][0], tot[j][g][NS - 1]);
            const __m512  f = _mm512_sub_ps(_mm512_castsi512_ps(t), _mm512_set1_ps(SUM_BIAS));
            fsum[j][g] = _mm512_fmadd_ps(f, d8, fsum[j][g]);
        }
    }
}

// NG groups x NT columns against chunks c0 .. c1 - 1 of the groups' decoded sub-block s: the rows' sums at
// o + (g COL_BLOCK + j) ROWS += (the chunks' sums) * D[g]
template <int NG, int NT>
static void digit_tile(const __m512i (*W)[4][8], const act_chunk * const * act, int64_t s, int c0, int c1, const __m512 * D, float * o) {
    __m512 fsum[NT][NG];
    const act_chunk * a[NT];
    FORK_UNROLL
    for (int j = 0; j < NT; j++) {
        a[j] = act[j] + 4*s;
        FORK_UNROLL
        for (int g = 0; g < NG; g++) {
            fsum[j][g] = _mm512_setzero_ps();
        }
    }
    for (int c = c0; c < c1; c++) {
        chunk_dot<NG, NT, 4>(W, a, c, fsum);
    }
    FORK_UNROLL
    for (int j = 0; j < NT; j++) {
        FORK_UNROLL
        for (int g = 0; g < NG; g++) {
            float * p = o + (g*COL_BLOCK + j)*ROWS;
            _mm512_store_ps(p, _mm512_fmadd_ps(fsum[j][g], D[g], _mm512_load_ps(p)));
        }
    }
}

// one group against one column (decode): a chunk pair's code vectors are used once, straight from the registers
template <int NPARTS, int SCALE, bool ASK>
static FORK_NOINLINE void group_dot1(const uint8_t * grp, int64_t nsub, const act_chunk * act, float * out, const read_order & order) {
    constexpr size_t SB_BYTES = scale_bytes(SCALE) + part_bytes(NPARTS) + pad_bytes(NPARTS);
    __m512 acc = _mm512_setzero_ps();
    for (int64_t s = 0; s < nsub; s++) {
        const uint8_t * sb = grp + s*SB_BYTES;
        lines_ahead<SB_BYTES, true> ahead;
        if constexpr (ASK) {
            ahead = { order, sb, 0, s };
        }
        __m512 D[2];
        sub_scales<SCALE>(sb, D);
        __m512 fsum[1][1] = { { _mm512_setzero_ps() } };
        FORK_UNROLL
        for (int k = 0; k < 2; k++) {
            const act_chunk * a = act + 4*s + 2*k;
            __m512i W[1][2][8];
            ahead.ask(2*k, 4);
            decode_pair<NPARTS, SCALE>(sb, k, W[0]);
            chunk_dot<1, 1, 2>(W, &a, 0, fsum);
            ahead.ask(2*k + 1, 4);
            chunk_dot<1, 1, 2>(W, &a, 1, fsum);
            if (k == 1 || SCALE == SC_F16X2) {
                acc        = _mm512_fmadd_ps(fsum[0][0], D[k], acc);
                fsum[0][0] = _mm512_setzero_ps();
            }
        }
    }
    _mm512_storeu_ps(out, acc);
}

typedef void (*digit_tile_fn)(const __m512i (*)[4][8], const act_chunk * const *, int64_t, int, int, const __m512 *, float *);

// fn[n - 1] = digit_tile<NG, n>, n = 1 .. tile_cols(NG)
template <int NG>
struct digit_tiles_of {
    digit_tile_fn fn[tile_cols(NG)];
    template <size_t... I>
    constexpr digit_tiles_of(std::index_sequence<I...>) : fn{ digit_tile<NG, (int) I + 1>... } {}
    constexpr digit_tiles_of() : digit_tiles_of(std::make_index_sequence<tile_cols(NG)>{}) {}
};
struct digit_tiles {
    digit_tiles_of<1> g1;
    digit_tiles_of<2> g2;
    digit_tiles_of<3> g3;
    digit_tiles_of<4> g4;
    const digit_tile_fn * of(int ng) const { return ng == 1 ? g1.fn : ng == 2 ? g2.fn : ng == 3 ? g3.fn : g4.fn; }
};
static constexpr digit_tiles k_tiles;

// ng groups (gbytes apart) against nc columns; out[j] + g*ROWS are group g's 16 rows of column j. The blocks: see
// COL_BLOCK. Each (group, column) sum is formed in the same order whatever the block and tile sizes. then: see read_order;
// ask: whether to ask for the weights ahead of time.
template <int NPARTS, int SCALE>
static void groups_dot_digits(int nc, int64_t ng, const uint8_t * grp, size_t gbytes, int64_t nsub, const act_chunk * const * act, float * const * out,
                              const uint8_t * then = nullptr, bool ask = true) {
    constexpr size_t SB_BYTES = scale_bytes(SCALE) + part_bytes(NPARTS) + pad_bytes(NPARTS);
    if (nc == 1) {
        const read_order order(grp, gbytes, ng, 1, nsub, SB_BYTES, then);
        for (int64_t g = 0; g < ng; g++) {
            if (ask) {
                group_dot1<NPARTS, SCALE, true>(grp + g*gbytes, nsub, act[0], out[0] + g*ROWS, order);
            } else {
                group_dot1<NPARTS, SCALE, false>(grp + g*gbytes, nsub, act[0], out[0] + g*ROWS, order);
            }
        }
        return;
    }
    alignas(64) __m512i W[TILE_NG][4][8];
    alignas(64) float acc[GROUP_BLOCK][COL_BLOCK][ROWS];
    // at least a tile's groups a pass
    const int     ntg = tile_groups(nc);
    const int64_t GB  = std::max<int64_t>(ntg, group_block(std::min(nc, COL_BLOCK), nsub));
    // blocks of about the same size: none of a single group or column beside full ones
    const int64_t ngb = (ng + GB - 1)/GB;
    const int     ncb = (nc + COL_BLOCK - 1)/COL_BLOCK;
    for (int64_t ib = 0; ib < ngb; ib++) {
        const int64_t gb = ng*ib/ngb, ge = ng*(ib + 1)/ngb;
        const read_order order(grp, gbytes, ng, ge - gb, nsub, SB_BYTES, then);
        for (int kb = 0; kb < ncb; kb++) {
            const int jb = (int) ((int64_t) nc*kb/ncb), je = (int) ((int64_t) nc*(kb + 1)/ncb);
            for (int64_t g = gb; g < ge; g++) {
                for (int j = jb; j < je; j++) {
                    _mm512_store_ps(acc[g - gb][j - jb], _mm512_setzero_ps());
                }
            }
            for (int64_t s = 0; s < nsub; s++) {
                for (int64_t g = gb; g < ge; ) {
                    const int n_g = tile_step((int) (ge - g), ntg);
                    __m512 D[2][TILE_NG];
                    for (int i = 0; i < n_g; i++) {
                        const uint8_t * sb = grp + (g + i)*gbytes + s*SB_BYTES;
                        lines_ahead<SB_BYTES, true> ahead;
                        if (kb == 0 && ask) {
                            ahead = { order, sb, g + i - gb, s };
                        }
                        __m512 d[2];
                        sub_scales<SCALE>(sb, d);
                        D[0][i] = d[0];
                        D[1][i] = d[1];
                        ahead.ask(0, 2);
                        decode_pair<NPARTS, SCALE>(sb, 0, W[i]);
                        ahead.ask(1, 2);
                        decode_pair<NPARTS, SCALE>(sb, 1, W[i] + 2);
                    }
                    const digit_tile_fn * fn = k_tiles.of(n_g);
                    for (int j = jb; j < je; ) {
                        const int n = tile_step(je - j, tile_cols(n_g));
                        float * o = acc[g - gb][j - jb];
                        if (SCALE == SC_F16X2) {
                            fn[n - 1](W, act + j, s, 0, 2, D[0], o);
                            fn[n - 1](W, act + j, s, 2, 4, D[1], o);
                        } else {
                            fn[n - 1](W, act + j, s, 0, 4, D[1], o);
                        }
                        if (s == 0) {
                            fetch_outs(out + j, g, n_g, n);
                        }
                        j += n;
                    }
                    g += n_g;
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

// whether nc columns take the digit form: always
template <int NPARTS>
static constexpr bool digit_form(int /* nc */) {
    return true;
}

template <int NPARTS, int SCALE>
static void group_dot_n(int nc, const uint8_t * grp, int64_t nsub, const act_chunk * const * act, float * const * out) {
    groups_dot_digits<NPARTS, SCALE>(nc, 1, grp, 0, nsub, act, out);
}

#elif defined(GGML_FORK_REPACK_NEON)

// NEON with sdot. The 16 rows of a group are four row quads: a 16-byte vector of a quad region (row r at 4r) holds rows
// 4k .. 4k+3, so one sdot by element multiplies every row's 4 bytes with the same 4 activation bytes.
// One column (decode) telescopes (see the top of the file), on bytes biased by 128 so the signed dot applies: 3^n is
// odd, so (b ^ 128) 3^n = x_n + 128 (mod 256), and 3 (x_n - 128) - (x_{n+1} - 128) = 256 (d_n - 1). The two chains
// then give a part's sum of (d - 1) y exactly, which is the part's code: no activation-sum offset. The pair and qh
// bytes go in as per-row lanes (P0, P1, P0, P1) and (P0, P1, Q0, Q1) with a multiplier per byte, against the digit
// form's activation order (act_chunk::y4[5..7]): weights (20, 24, 21, 25), (22, 26, 23, 27), (28, 29, 30, 31).
// Many columns: the digit form, the codes plus the offset as bytes (at most 80, so int8), 8 vectors a chunk per row
// quad, one sdot by element each per column.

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
    return vcombine_u16(w, w);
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

// one column: out[0..15] = the 16 rows' dot products, telescoped (no per-digit decode)
template <int NPARTS, int SCALE>
static void group_dot1_neon(const uint8_t * grp, int64_t nsub, const act_chunk * act, float * out) {
    constexpr size_t SCALE_BYTES = scale_bytes(SCALE);
    constexpr size_t SB_BYTES    = SCALE_BYTES + part_bytes(NPARTS) + pad_bytes(NPARTS);
    constexpr int mult[4] = { part_mult(NPARTS, 0), part_mult(NPARTS, 1), part_mult(NPARTS, 2), part_mult(NPARTS, 3) };
    const uint8x16_t k80   = vdupq_n_u8(0x80);
    const uint8x16_t three = vdupq_n_u8(3);
    float32x4_t acc[4];
    for (int k = 0; k < 4; k++) {
        acc[k] = vdupq_n_f32(0.0f);
    }
    for (int64_t s = 0; s < nsub; s++) {
        const uint8_t * sb = grp + s*SB_BYTES;
        float32x4_t D[2][4];
        sub_scales_neon<SCALE>(sb, D);
        float32x4_t fsum[4];
        for (int k = 0; k < 4; k++) {
            fsum[k] = vdupq_n_f32(0.0f);
        }
        for (int c = 0; c < 4; c++) {
            const act_chunk & a = act[4*s + c];
            int8x16_t y0, y1;
            act_vecs(a, y0, y1);
            int32x4_t tot[4];
            for (int k = 0; k < 4; k++) {
                tot[k] = vdupq_n_s32(0);
            }
            for (int p = 0; p < NPARTS; p++) {
                const uint8_t * pd   = sb + SCALE_BYTES + p*PART_BYTES;
                const uint8_t * quad = pd + 32 + 96*c;
                for (int k = 0; k < 4; k++) {
                    // quads: x_n - 128 = (b ^ 128) 3^n as int8, n = 0..5
                    uint8x16_t x[6];
                    x[0] = veorq_u8(vld1q_u8(quad + 16*k), k80);
                    for (int n = 1; n < 6; n++) {
                        x[n] = vmulq_u8(x[n - 1], three);
                    }
                    int32x4_t A = vdupq_n_s32(0);
                    int32x4_t B = vdupq_n_s32(0);
                    A = vdotq_laneq_s32(A, s8(x[0]), y0, 0); B = vdotq_laneq_s32(B, s8(x[1]), y0, 0);
                    A = vdotq_laneq_s32(A, s8(x[1]), y0, 1); B = vdotq_laneq_s32(B, s8(x[2]), y0, 1);
                    A = vdotq_laneq_s32(A, s8(x[2]), y0, 2); B = vdotq_laneq_s32(B, s8(x[3]), y0, 2);
                    A = vdotq_laneq_s32(A, s8(x[3]), y0, 3); B = vdotq_laneq_s32(B, s8(x[4]), y0, 3);
                    A = vdotq_laneq_s32(A, s8(x[4]), y1, 0); B = vdotq_laneq_s32(B, s8(x[5]), y1, 0);
                    // pairs and qh: per-row lanes (P0, P1, P0, P1) and (P0, P1, Q0, Q1), biased
                    const uint16x8_t pw = row_words(quad + 64, k);
                    const uint8x16_t pp = veorq_u8(vreinterpretq_u8_u16(vzip1q_u16(pw, pw)), k80);
                    const uint8x16_t pq = veorq_u8(vreinterpretq_u8_u16(vzip1q_u16(pw, row_words(pd, k))), k80);
                    A = vdotq_laneq_s32(A, s8(vmulq_u8(pp, vld1q_u8(k_pp_mul[0][0]))), y1, 1);
                    B = vdotq_laneq_s32(B, s8(vmulq_u8(pp, vld1q_u8(k_pp_mul[1][0]))), y1, 1);
                    A = vdotq_laneq_s32(A, s8(vmulq_u8(pp, vld1q_u8(k_pp_mul[0][1]))), y1, 2);
                    B = vdotq_laneq_s32(B, s8(vmulq_u8(pp, vld1q_u8(k_pp_mul[1][1]))), y1, 2);
                    A = vdotq_laneq_s32(A, s8(vmulq_u8(pq, vld1q_u8(k_pq_mul[c][0]))), y1, 3);
                    B = vdotq_laneq_s32(B, s8(vmulq_u8(pq, vld1q_u8(k_pq_mul[c][1]))), y1, 3);
                    // the part's sum of (d - 1) y, exact: (3 A - B) / 256
                    const int32x4_t S = vshrq_n_s32(vsubq_s32(vmulq_n_s32(A, 3), B), 8);
                    tot[k] = vmlaq_n_s32(tot[k], S, mult[p]);
                }
            }
            for (int k = 0; k < 4; k++) {
                fsum[k] = vfmaq_n_f32(fsum[k], vcvtq_f32_s32(tot[k]), a.d);
            }
            if (SCALE == SC_F16X2 && c == 1) {
                for (int k = 0; k < 4; k++) {
                    acc[k]  = vfmaq_f32(acc[k], fsum[k], D[0][k]);
                    fsum[k] = vdupq_n_f32(0.0f);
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

// acc += m * digit 0 of every byte of x: (x >= 86) + (x >= 171)
static inline uint8x16_t add_digit_neon(uint8x16_t acc, uint8x16_t x, uint8x16_t m) {
    acc = vaddq_u8(acc, vandq_u8(vcgeq_u8(x, vdupq_n_u8(86)), m));
    return vaddq_u8(acc, vandq_u8(vcgeq_u8(x, vdupq_n_u8(171)), m));
}

// a sub-block decoded to codes plus the offset: W[c][q][k] = row quad k, lane = row's weights 32c + 4q .. 4q + 3
// (q < 5), then (20, 24, 21, 25), (22, 26, 23, 27), (28, 29, 30, 31)
template <int NPARTS, int SCALE>
static void decode_sub_neon(const uint8_t * sb, uint8x16_t W[4][8][4]) {
    constexpr size_t SCALE_BYTES = scale_bytes(SCALE);
    constexpr int mult[4] = { part_mult(NPARTS, 0), part_mult(NPARTS, 1), part_mult(NPARTS, 2), part_mult(NPARTS, 3) };
    const uint8x16_t three = vdupq_n_u8(3);
    // DP[c][h][n]: digit n of the pair bytes of chunk c, rows 8h .. 8h+7 (two bytes a row); DQ[c][h]: their qh digit
    uint8x16_t DP[4][2][5];
    uint8x16_t DQ[4][2];
    for (int c = 0; c < 4; c++) {
        for (int q = 0; q < 5; q++) {
            for (int k = 0; k < 4; k++) {
                W[c][q][k] = vdupq_n_u8(0);
            }
        }
        for (int h = 0; h < 2; h++) {
            DQ[c][h] = vdupq_n_u8(0);
            for (int n = 0; n < 5; n++) {
                DP[c][h][n] = vdupq_n_u8(0);
            }
        }
    }
    for (int p = 0; p < NPARTS; p++) {
        const uint8_t *  pd = sb + SCALE_BYTES + p*PART_BYTES;
        const uint8x16_t m  = vdupq_n_u8((uint8_t) mult[p]);
        for (int c = 0; c < 4; c++) {
            const uint8_t * quad = pd + 32 + 96*c;
            for (int k = 0; k < 4; k++) {
                uint8x16_t x = vld1q_u8(quad + 16*k);
                for (int n = 0; n < 5; n++) {
                    W[c][n][k] = add_digit_neon(W[c][n][k], x, m);
                    if (n < 4) {
                        x = vmulq_u8(x, three);
                    }
                }
            }
            for (int h = 0; h < 2; h++) {
                uint8x16_t x = vld1q_u8(quad + 64 + 16*h);
                for (int n = 0; n < 5; n++) {
                    DP[c][h][n] = add_digit_neon(DP[c][h][n], x, m);
                    if (n < 4) {
                        x = vmulq_u8(x, three);
                    }
                }
                uint8x16_t qx = vld1q_u8(pd + 16*h);
                for (int i = 0; i < c; i++) {
                    qx = vmulq_u8(qx, three);
                }
                DQ[c][h] = add_digit_neon(DQ[c][h], qx, m);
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

// NT columns against a decoded sub-block s: column j's 16 sums at o + 16 j += (sum over chunks of sumi * d8) * D (D[0]
// for chunks 0, 1 and D[1] for chunks 2, 3 when HALVES)
template <int NT, bool HALVES>
static void digit_tile_neon(const uint8x16_t W[4][8][4], int offset, const act_chunk * const * act, int64_t s,
                            const float32x4_t D[2][4], float * o) {
    float32x4_t fsum[NT][4];
    for (int j = 0; j < NT; j++) {
        for (int k = 0; k < 4; k++) {
            fsum[j][k] = vdupq_n_f32(0.0f);
        }
    }
    for (int c = 0; c < 4; c++) {
        for (int j = 0; j < NT; j++) {
            const act_chunk & a = act[j][4*s + c];
            int8x16_t y0, y1;
            act_vecs(a, y0, y1);
            for (int k = 0; k < 4; k++) {
                int32x4_t t = vdupq_n_s32(-offset*a.ysum);
                t = vdotq_laneq_s32(t, s8(W[c][0][k]), y0, 0);
                t = vdotq_laneq_s32(t, s8(W[c][1][k]), y0, 1);
                t = vdotq_laneq_s32(t, s8(W[c][2][k]), y0, 2);
                t = vdotq_laneq_s32(t, s8(W[c][3][k]), y0, 3);
                t = vdotq_laneq_s32(t, s8(W[c][4][k]), y1, 0);
                t = vdotq_laneq_s32(t, s8(W[c][5][k]), y1, 1);
                t = vdotq_laneq_s32(t, s8(W[c][6][k]), y1, 2);
                t = vdotq_laneq_s32(t, s8(W[c][7][k]), y1, 3);
                fsum[j][k] = vfmaq_n_f32(fsum[j][k], vcvtq_f32_s32(t), a.d);
            }
        }
        if (HALVES && c == 1) {
            for (int j = 0; j < NT; j++) {
                for (int k = 0; k < 4; k++) {
                    vst1q_f32(o + ROWS*j + 4*k, vfmaq_f32(vld1q_f32(o + ROWS*j + 4*k), fsum[j][k], D[0][k]));
                    fsum[j][k] = vdupq_n_f32(0.0f);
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

// P5 (five levels): fraction bytes f (a code byte & 0xFE, or a pair byte P << 3), digit n = (5 x_n) >> 8 with
// x_n = 5^n f mod 256. Biased, 5 (x_n - 128) - (x_{n+1} - 128) = 256 (d_n - 2), so the two chains give the codes' sum.
// Weights 4q .. 4q+3 of a chunk: digit q of the A bytes (q < 3), digit q - 3 of the B bytes (q < 6), digit q - 6 of the
// pair bytes; the activations are in order (act_row natural), so lane q of (y0, y1) as for the base-3 types.

// the pair bytes P << 3 of row quad k of the P5 chunk at cd: bit 3 from bit 0 of the A byte, bit 4 from the B byte's,
// bits 5..7 from the three masks (bit 4r + j of mask m is bit m of row r's pair j's high field)
static inline uint8x16_t p5_pairs_neon(const uint8_t * cd, uint8x16_t a, uint8x16_t b, int k) {
    static const uint8_t k_idx[16]  = { 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1 };
    static const uint8_t k_bits[16] = { 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128 };
    const uint8x16_t one = vdupq_n_u8(1);
    uint8x16_t p = vorrq_u8(vshlq_n_u8(vandq_u8(a, one), 3), vshlq_n_u8(vandq_u8(b, one), 4));
    for (int m = 0; m < 3; m++) {
        // the mask's bits 16k .. 16k+15 (two bytes: a wider read could pass the end of the tensor)
        uint16_t v;
        memcpy(&v, cd + 128 + 8*m + 2*k, sizeof(v));
        const uint8x8_t  h  = vreinterpret_u8_u16(vdup_n_u16(v));
        const uint8x16_t bm = vtstq_u8(vqtbl1q_u8(vcombine_u8(h, h), vld1q_u8(k_idx)), vld1q_u8(k_bits));
        p = vorrq_u8(p, vandq_u8(bm, vdupq_n_u8((uint8_t) (0x20 << m))));
    }
    return p;
}

// one column of a P5 group, telescoped
template <int SCALE>
static void group_dot1_p5_neon(const uint8_t * grp, int64_t nsub, const act_chunk * act, float * out) {
    constexpr size_t SCALE_BYTES = scale_bytes(SCALE);
    constexpr size_t SB_BYTES    = SCALE_BYTES + P5_PART_BYTES;
    const uint8x16_t kfe  = vdupq_n_u8(0xFE);
    const uint8x16_t k80  = vdupq_n_u8(0x80);
    const uint8x16_t five = vdupq_n_u8(5);
    float32x4_t acc[4];
    for (int k = 0; k < 4; k++) {
        acc[k] = vdupq_n_f32(0.0f);
    }
    for (int64_t s = 0; s < nsub; s++) {
        const uint8_t * sb = grp + s*SB_BYTES;
        float32x4_t D[2][4];
        sub_scales_neon<SCALE>(sb, D);
        float32x4_t fsum[4];
        for (int k = 0; k < 4; k++) {
            fsum[k] = vdupq_n_f32(0.0f);
        }
        for (int c = 0; c < 4; c++) {
            const act_chunk & ac = act[4*s + c];
            int8x16_t y0, y1;
            act_vecs(ac, y0, y1);
            const uint8_t * cd = sb + SCALE_BYTES + P5_CHUNK*c;
            for (int k = 0; k < 4; k++) {
                const uint8x16_t a = vld1q_u8(cd + 16*k);
                const uint8x16_t b = vld1q_u8(cd + 64 + 16*k);
                // x_n - 128 as int8, n = 0..3 (A, B) and 0..2 (pairs)
                uint8x16_t xa[4], xb[4], xp[3];
                xa[0] = veorq_u8(vandq_u8(a, kfe), k80);
                xb[0] = veorq_u8(vandq_u8(b, kfe), k80);
                xp[0] = veorq_u8(p5_pairs_neon(cd, a, b, k), k80);
                for (int n = 1; n < 4; n++) {
                    xa[n] = vmulq_u8(xa[n - 1], five);
                    xb[n] = vmulq_u8(xb[n - 1], five);
                }
                for (int n = 1; n < 3; n++) {
                    xp[n] = vmulq_u8(xp[n - 1], five);
                }
                int32x4_t A = vdupq_n_s32(0);
                int32x4_t B = vdupq_n_s32(0);
                A = vdotq_laneq_s32(A, s8(xa[0]), y0, 0); B = vdotq_laneq_s32(B, s8(xa[1]), y0, 0);
                A = vdotq_laneq_s32(A, s8(xa[1]), y0, 1); B = vdotq_laneq_s32(B, s8(xa[2]), y0, 1);
                A = vdotq_laneq_s32(A, s8(xa[2]), y0, 2); B = vdotq_laneq_s32(B, s8(xa[3]), y0, 2);
                A = vdotq_laneq_s32(A, s8(xb[0]), y0, 3); B = vdotq_laneq_s32(B, s8(xb[1]), y0, 3);
                A = vdotq_laneq_s32(A, s8(xb[1]), y1, 0); B = vdotq_laneq_s32(B, s8(xb[2]), y1, 0);
                A = vdotq_laneq_s32(A, s8(xb[2]), y1, 1); B = vdotq_laneq_s32(B, s8(xb[3]), y1, 1);
                A = vdotq_laneq_s32(A, s8(xp[0]), y1, 2); B = vdotq_laneq_s32(B, s8(xp[1]), y1, 2);
                A = vdotq_laneq_s32(A, s8(xp[1]), y1, 3); B = vdotq_laneq_s32(B, s8(xp[2]), y1, 3);
                // the codes' sum, exact: (5 A - B) / 256
                const int32x4_t S = vshrq_n_s32(vsubq_s32(vmulq_n_s32(A, 5), B), 8);
                fsum[k] = vfmaq_n_f32(fsum[k], vcvtq_f32_s32(S), ac.d);
            }
            if (SCALE == SC_F16X2 && c == 1) {
                for (int k = 0; k < 4; k++) {
                    acc[k]  = vfmaq_f32(acc[k], fsum[k], D[0][k]);
                    fsum[k] = vdupq_n_f32(0.0f);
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

// digit 0 of every fraction byte x (0..4): (x >= 52) + (x >= 103) + (x >= 154) + (x >= 205)
static inline uint8x16_t p5_digit_neon(uint8x16_t x) {
    uint8x16_t d = vsubq_u8(vdupq_n_u8(0), vcgeq_u8(x, vdupq_n_u8(52)));
    d = vsubq_u8(d, vcgeq_u8(x, vdupq_n_u8(103)));
    d = vsubq_u8(d, vcgeq_u8(x, vdupq_n_u8(154)));
    return vsubq_u8(d, vcgeq_u8(x, vdupq_n_u8(205)));
}

// a P5 sub-block's digits (codes plus 2), W[c][q][k] as decode_sub_neon's, weights 4q .. 4q+3 in order
template <int SCALE>
static void decode_sub_p5_neon(const uint8_t * sb, uint8x16_t W[4][8][4]) {
    const uint8x16_t kfe  = vdupq_n_u8(0xFE);
    const uint8x16_t five = vdupq_n_u8(5);
    for (int c = 0; c < 4; c++) {
        const uint8_t * cd = sb + scale_bytes(SCALE) + P5_CHUNK*c;
        for (int k = 0; k < 4; k++) {
            const uint8x16_t a = vld1q_u8(cd + 16*k);
            const uint8x16_t b = vld1q_u8(cd + 64 + 16*k);
            uint8x16_t xa = vandq_u8(a, kfe), xb = vandq_u8(b, kfe), xp = p5_pairs_neon(cd, a, b, k);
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
// bit 4 from bit q of bit-4 bytes 16k .. 16k+15 (shifted to bit 4 by 4 - q, a negative count shifting right)
static inline uint8x16_t u5_codes_neon(const uint8_t * cd, int q, int k, uint8x16_t hb) {
    const uint8x16_t nib = vld1q_u8(cd + 32*q + 16*(k & 1));
    const uint8x16_t n   = k < 2 ? vandq_u8(nib, vdupq_n_u8(0x0F)) : vshrq_n_u8(nib, 4);
    const uint8x16_t h   = vandq_u8(vshlq_u8(hb, vdupq_n_s8((int8_t) (4 - q))), vdupq_n_u8(0x10));
    return vorrq_u8(n, h);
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

// one column of a U5 group: each row quad's 8 code vectors unpacked into registers and used at once (the digit form's
// sums and float order)
template <int SCALE>
static void group_dot1_u5_neon(const uint8_t * grp, int64_t nsub, const act_chunk * act, float * out) {
    constexpr size_t SB_BYTES = scale_bytes(SCALE) + U5_PART_BYTES;
    constexpr int offset = code_offset(U5);
    float32x4_t acc[4];
    for (int k = 0; k < 4; k++) {
        acc[k] = vdupq_n_f32(0.0f);
    }
    for (int64_t s = 0; s < nsub; s++) {
        const uint8_t * sb = grp + s*SB_BYTES;
        float32x4_t D[2][4];
        sub_scales_neon<SCALE>(sb, D);
        float32x4_t fsum[4];
        for (int k = 0; k < 4; k++) {
            fsum[k] = vdupq_n_f32(0.0f);
        }
        for (int c = 0; c < 4; c++) {
            const act_chunk & a = act[4*s + c];
            int8x16_t y0, y1;
            act_vecs(a, y0, y1);
            const uint8_t * cd = sb + scale_bytes(SCALE) + U5_CHUNK*c;
            for (int k = 0; k < 4; k++) {
                const uint8x16_t hb = vld1q_u8(cd + 256 + 16*k);
                int32x4_t t = vdupq_n_s32(-offset*a.ysum);
                t = vdotq_laneq_s32(t, s8(u5_codes_neon(cd, 0, k, hb)), y0, 0);
                t = vdotq_laneq_s32(t, s8(u5_codes_neon(cd, 1, k, hb)), y0, 1);
                t = vdotq_laneq_s32(t, s8(u5_codes_neon(cd, 2, k, hb)), y0, 2);
                t = vdotq_laneq_s32(t, s8(u5_codes_neon(cd, 3, k, hb)), y0, 3);
                t = vdotq_laneq_s32(t, s8(u5_codes_neon(cd, 4, k, hb)), y1, 0);
                t = vdotq_laneq_s32(t, s8(u5_codes_neon(cd, 5, k, hb)), y1, 1);
                t = vdotq_laneq_s32(t, s8(u5_codes_neon(cd, 6, k, hb)), y1, 2);
                t = vdotq_laneq_s32(t, s8(u5_codes_neon(cd, 7, k, hb)), y1, 3);
                fsum[k] = vfmaq_n_f32(fsum[k], vcvtq_f32_s32(t), a.d);
            }
            if (SCALE == SC_F16X2 && c == 1) {
                for (int k = 0; k < 4; k++) {
                    acc[k]  = vfmaq_f32(acc[k], fsum[k], D[0][k]);
                    fsum[k] = vdupq_n_f32(0.0f);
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
static constexpr int DIGIT_TILE_NEON  = 2;

// whether nc columns take the digit form
template <int NPARTS>
static constexpr bool digit_form(int nc) {
    return NPARTS == U5 ? nc > 1 : nc >= digit_min_neon(NPARTS);
}

// ng groups (gbytes apart) against nc columns; out[j] + g*ROWS are group g's 16 rows of column j. The blocks: see
// COL_BLOCK. Each (group, column) sum is formed in the same order whatever the block sizes.
template <int NPARTS, int SCALE>
static void groups_dot_digits(int nc, int64_t ng, const uint8_t * grp, size_t gbytes, int64_t nsub, const act_chunk * const * act, float * const * out,
                              const uint8_t * /* then */ = nullptr, bool /* ask */ = false) {
    constexpr size_t SCALE_BYTES = scale_bytes(SCALE);
    constexpr size_t SB_BYTES    = SCALE_BYTES + part_bytes(NPARTS) + pad_bytes(NPARTS);
    constexpr int offset = code_offset(NPARTS);
    uint8x16_t W[4][8][4];
    alignas(64) float acc[GROUP_BLOCK][COL_BLOCK][ROWS];
    const int64_t GB = group_block(std::min(nc, COL_BLOCK), nsub);
    for (int64_t gb = 0; gb < ng; gb += GB) {
        const int64_t ge = std::min(ng, gb + GB);
        for (int jb = 0; jb < nc; jb += COL_BLOCK) {
            const int je = std::min(nc, jb + COL_BLOCK);
            memset(acc, 0, (size_t) (ge - gb)*sizeof(acc[0]));
            for (int64_t s = 0; s < nsub; s++) {
                for (int64_t g = gb; g < ge; g++) {
                    const uint8_t * sb = grp + g*gbytes + s*SB_BYTES;
                    float32x4_t D[2][4];
                    sub_scales_neon<SCALE>(sb, D);
                    if constexpr (NPARTS == P5) {
                        decode_sub_p5_neon<SCALE>(sb, W);
                    } else if constexpr (NPARTS == U5) {
                        decode_sub_u5_neon<SCALE>(sb, W);
                    } else {
                        decode_sub_neon<NPARTS, SCALE>(sb, W);
                    }
                    int j0 = jb;
                    for (; j0 + DIGIT_TILE_NEON <= je; j0 += DIGIT_TILE_NEON) {
                        digit_tile_neon<DIGIT_TILE_NEON, SCALE == SC_F16X2>(W, offset, act + j0, s, D, acc[g - gb][j0 - jb]);
                    }
                    if (j0 < je) {
                        digit_tile_neon<1, SCALE == SC_F16X2>(W, offset, act + j0, s, D, acc[g - gb][j0 - jb]);
                    }
                }
            }
            for (int64_t g = gb; g < ge; g++) {
                for (int j = jb; j < je; j++) {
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

// AVX2: the digit form for any number of columns, with vpdpbusd (AVX-VNNI) or vpmaddubsw.
// A 16-row vector is two ymm row halves, rows 0-3 and 8-11 (half 0), 4-7 and 12-15 (half 1): what vpunpck{l,h}wd make
// of a vector of the 16 rows' (digit, digit) words. Code vectors as the AVX-512 section's (act_chunk::y4[5..7]); the
// integer chunk sums and the float order are its too.

// digits several at a time: see mul_bytes of the AVX-512 section
struct prod2 { __m256i l, h; };
static FORK_INLINE prod2 mul_bytes2(__m256i x, int m) {
    return { _mm256_maddubs_epi16(x, _mm256_set1_epi16((short) m)), _mm256_maddubs_epi16(x, _mm256_set1_epi16((short) (m << 8))) };
}
static FORK_INLINE prod2 mul_next2(prod2 t, int m) {
    const __m256i k = _mm256_set1_epi16((short) m);
    return { _mm256_maddubs_epi16(t.l, k), _mm256_maddubs_epi16(t.h, k) };
}
// the high bytes of the products, in the order of the bytes multiplied
static FORK_INLINE __m256i high_bytes2(prod2 t) {
    return _mm256_or_si256(_mm256_srli_epi16(t.l, 8), _mm256_and_si256(t.h, _mm256_set1_epi16((short) 0xFF00)));
}

// the number of two trits (0 .. 8) to the first and to the second, times the part's multiplier
struct trit_tables2 {
    __m256i d, e;
    explicit trit_tables2(int m) {
        const char a = (char) m, b = (char) (2*m);
        d = _mm256_setr_epi8(0, 0, 0, a, a, a, b, b, b, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, a, a, a, b, b, b, 0, 0, 0, 0, 0, 0, 0);
        e = _mm256_setr_epi8(0, a, b, 0, a, b, 0, a, b, 0, 0, 0, 0, 0, 0, 0, 0, a, b, 0, a, b, 0, a, b, 0, 0, 0, 0, 0, 0, 0);
    }
};

// the five digits of every byte of b, times the part's multiplier, set (the first part) or added to D[0 .. 4]
template <bool FIRST>
static FORK_INLINE void trits2(__m256i b, const trit_tables2 & T, __m256i D[5]) {
    __m256i v[5];
    prod2 t = mul_bytes2(b, 9);
    __m256i p = high_bytes2(t);
    v[0] = _mm256_shuffle_epi8(T.d, p);
    v[1] = _mm256_shuffle_epi8(T.e, p);
    t = mul_next2(t, 9);
    p = high_bytes2(t);
    v[2] = _mm256_shuffle_epi8(T.d, p);
    v[3] = _mm256_shuffle_epi8(T.e, p);
    // one trit left (0 .. 2): the second table's first entries
    v[4] = _mm256_shuffle_epi8(T.e, high_bytes2(mul_next2(t, 3)));
    for (int n = 0; n < 5; n++) {
        D[n] = FIRST ? v[n] : _mm256_add_epi8(D[n], v[n]);
    }
}

// row half h of 16 rows of 4 bytes: rows 4h .. 4h+3, then 8+4h .. 11+4h
static FORK_INLINE __m256i load_half(const uint8_t * p, int h) {
    return _mm256_loadu2_m128i((const __m128i *) (p + 32 + 16*h), (const __m128i *) (p + 16*h));
}

// Wc[q0 + n][h] = digit n of every byte of the P5 fractions v, n < ND
template <int ND>
static FORK_INLINE void p5_digits2(__m256i v, __m256i Wc[8][2], int q0, int h) {
    prod2 t = mul_bytes2(v, 5);
    Wc[q0][h] = high_bytes2(t);
    for (int n = 1; n < ND; n++) {
        t = mul_next2(t, 5);
        Wc[q0 + n][h] = high_bytes2(t);
    }
}

// the pair bytes P << 3 of row half h of the P5 chunk at cd, whose A and B bytes are a and b: bit 0 of the A byte to
// bit 3, of the B byte to bit 4, the three masks' bits (half h: bits 32h ..) to bits 5 .. 7
static FORK_INLINE __m256i p5_pairs2(const uint8_t * cd, int h, __m256i a, __m256i b) {
    const __m256i one = _mm256_set1_epi8(1);
    const __m256i idx = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                                         2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i sel = _mm256_set1_epi64x(0x8040201008040201ll);
    // 16-bit shifts; no bit crosses a byte
    __m256i p = _mm256_slli_epi16(_mm256_or_si256(_mm256_and_si256(a, one), _mm256_slli_epi16(_mm256_and_si256(b, one), 1)), 3);
    for (int k = 0; k < 3; k++) {
        int32_t m;
        memcpy(&m, cd + 128 + 8*k + 4*h, 4);
        const __m256i bits = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(m), idx), sel);
        p = _mm256_or_si256(p, _mm256_and_si256(_mm256_cmpeq_epi8(bits, sel), _mm256_set1_epi8((char) (0x20 << k))));
    }
    return p;
}

// chunk c of a P5 sub-block, as 8 code vectors of two row halves (weights in order)
template <int SCALE>
static FORK_INLINE void decode_chunk2_p5(const uint8_t * sb, int c, __m256i Wc[8][2]) {
    const uint8_t * cd = sb + scale_bytes(SCALE) + P5_CHUNK*c;
    const __m256i kfe = _mm256_set1_epi8((char) 0xFE);
    for (int h = 0; h < 2; h++) {
        const __m256i a = load_half(cd, h);
        const __m256i b = load_half(cd + 64, h);
        p5_digits2<3>(_mm256_and_si256(a, kfe), Wc, 0, h);
        p5_digits2<3>(_mm256_and_si256(b, kfe), Wc, 3, h);
        p5_digits2<2>(p5_pairs2(cd, h, a, b), Wc, 6, h);
    }
}

// U5: row half h of code vector q = the low nibbles of bytes 16h .. 16h+15 of its nibble array (rows 4h .. 4h+3), then their
// high nibbles (rows 8+4h .. 11+4h), with bit 4 from bytes 16h .. and 32+16h .. of the bit-4 bytes (see decode_u5)
template <int SCALE>
static FORK_INLINE void decode_chunk2_u5(const uint8_t * sb, int c, __m256i Wc[8][2]) {
    const uint8_t * cd  = sb + scale_bytes(SCALE) + U5_CHUNK*c;
    const __m256i   lo4 = _mm256_set1_epi8(0x0F);
    const __m256i   b4  = _mm256_set1_epi8(0x10);
    // the 16 bytes in both lanes, the upper lane shifted down by a nibble
    const __m256i   sh  = _mm256_setr_epi64x(0, 0, 4, 4);
    for (int h = 0; h < 2; h++) {
        __m256i hb = load_half(cd + 256, h);
        FORK_IN_REG(hb);
        FORK_UNROLL
        for (int q = 0; q < 8; q++) {
            const __m256i n = _mm256_srlv_epi64(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (cd + 32*q + 16*h))), sh);
            const __m256i x = q <= 4 ? _mm256_slli_epi16(hb, q <= 4 ? 4 - q : 0) : _mm256_srli_epi16(hb, q > 4 ? q - 4 : 0);
            Wc[q][h] = _mm256_or_si256(_mm256_and_si256(n, lo4), _mm256_and_si256(x, b4));
        }
    }
}

// parts P .. NPARTS - 1 of chunk c of a base-3 sub-block, added up: the quads' digits of the two row halves, the pair
// bytes' digits and qh's digit c
template <int NPARTS, int P, size_t SCALE_BYTES>
static FORK_INLINE void trit_parts2(const uint8_t * sb, int c, __m256i W0[5], __m256i W1[5], __m256i D[5], __m256i & DQ) {
    if constexpr (P < NPARTS) {
        const trit_tables2 T(part_mult(NPARTS, P));
        const uint8_t * pd   = sb + SCALE_BYTES + P*PART_BYTES;
        const uint8_t * quad = pd + 32 + 96*c;
        trits2<P == 0>(load_half(quad, 0), T, W0);
        trits2<P == 0>(load_half(quad, 1), T, W1);
        trits2<P == 0>(_mm256_loadu_si256((const __m256i *) (quad + 64)), T, D);
        prod2 t = mul_bytes2(_mm256_loadu_si256((const __m256i *) pd), 9);
        if (c >= 2) {
            t = mul_next2(t, 9);
        }
        const __m256i dq = _mm256_shuffle_epi8(c & 1 ? T.e : T.d, high_bytes2(t));
        DQ = P == 0 ? dq : _mm256_add_epi8(DQ, dq);
        trit_parts2<NPARTS, P + 1, SCALE_BYTES>(sb, c, W0, W1, D, DQ);
    }
}

// chunk c of a sub-block, as 8 code vectors of two row halves
template <int NPARTS, int SCALE>
static FORK_INLINE void decode_chunk2(const uint8_t * sb, int c, __m256i Wc[8][2]) {
    if constexpr (NPARTS == P5) {
        decode_chunk2_p5<SCALE>(sb, c, Wc);
    } else if constexpr (NPARTS == U5) {
        decode_chunk2_u5<SCALE>(sb, c, Wc);
    } else {
        __m256i D[5], W0[5], W1[5];
        __m256i DQ = _mm256_setzero_si256();
        trit_parts2<NPARTS, 0, scale_bytes(SCALE)>(sb, c, W0, W1, D, DQ);
        for (int n = 0; n < 5; n++) {
            Wc[n][0] = W0[n];
            Wc[n][1] = W1[n];
        }
        Wc[5][0] = _mm256_unpacklo_epi16(D[0], D[1]);
        Wc[5][1] = _mm256_unpackhi_epi16(D[0], D[1]);
        Wc[6][0] = _mm256_unpacklo_epi16(D[2], D[3]);
        Wc[6][1] = _mm256_unpackhi_epi16(D[2], D[3]);
        Wc[7][0] = _mm256_unpacklo_epi16(D[4], DQ);
        Wc[7][1] = _mm256_unpackhi_epi16(D[4], DQ);
    }
}

// the 16 rows' sub-block scales, as the two row halves: D[k][h], k = 0 for chunks 0, 1 and 1 for chunks 2, 3 (the same
// unless SC_F16X2)
template <int SCALE>
static FORK_INLINE void sub_scales2(const uint8_t * sb, __m256 D[2][2]) {
    for (int k = 0; k < (SCALE == SC_F16X2 ? 2 : 1); k++) {
        for (int h = 0; h < 2; h++) {
            if constexpr (SCALE == SC_GRID) {
                // eight loads: a gather is slower on Zen 2 and on the Intel cores whose microcode guards it
                const uint8_t * r = sb + 4*h;
                const float   * t = ggml_cpu_t3_2_grid;
                D[k][h] = _mm256_setr_ps(t[r[0]], t[r[1]], t[r[2]], t[r[3]], t[r[8]], t[r[9]], t[r[10]], t[r[11]]);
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

// the products of code vectors and activations that are added up in 16 bits: with vpmaddubsw a lane is two codes times
// activations of at most 128 in size, and G of them must not reach 2^15. Codes before the offset are at most twice it,
// a U5 field 31 (a damaged file's).
static constexpr int depth16(int nparts) {
#if defined(__AVXVNNI__)
    return nparts >= 0 ? 8 : 0;
#else
    return nparts == 4 ? 1 : nparts == 3 || nparts == U5 ? 4 : 8;
#endif
}
static constexpr int max_digits(int nparts) {
    return nparts == U5 ? 31 : 2*code_offset(nparts);
}

// fsum[j][h] += (the sum over a chunk's 32 weights of code times activation) * d8, for the code vectors Wc of the chunk
// and NT columns' activations a[j][c]. G: the products of a 16-bit sum (depth16)
template <int NT, int G>
static FORK_INLINE void chunk_dot2(const __m256i Wc[8][2], const act_chunk * const * a, int c, __m256 fsum[NT][2]) {
    __m256i tot[NT][2];
    FORK_UNROLL
    for (int j = 0; j < NT; j++) {
        tot[j][0] = tot[j][1] = _mm256_set1_epi32(a[j][c].start[0]);
    }
#if defined(__AVXVNNI__)
    FORK_UNROLL
    for (int q = 0; q < 8; q++) {
        const __m256i w0 = Wc[q][0], w1 = Wc[q][1];
        FORK_UNROLL
        for (int j = 0; j < NT; j++) {
            const __m256i y = _mm256_set1_epi32(a[j][c].y4[q]);
            tot[j][0] = _mm256_dpbusd_avx_epi32(tot[j][0], w0, y);
            tot[j][1] = _mm256_dpbusd_avx_epi32(tot[j][1], w1, y);
        }
    }
#else
    const __m256i ones = _mm256_set1_epi16(1);
    FORK_UNROLL
    for (int q0 = 0; q0 < 8; q0 += G) {
        __m256i s16[NT][2];
        FORK_UNROLL
        for (int q = q0; q < q0 + G; q++) {
            const __m256i w0 = Wc[q][0], w1 = Wc[q][1];
            FORK_UNROLL
            for (int j = 0; j < NT; j++) {
                const __m256i y  = _mm256_set1_epi32(a[j][c].y4[q]);
                const __m256i p0 = _mm256_maddubs_epi16(w0, y), p1 = _mm256_maddubs_epi16(w1, y);
                s16[j][0] = q == q0 ? p0 : _mm256_add_epi16(s16[j][0], p0);
                s16[j][1] = q == q0 ? p1 : _mm256_add_epi16(s16[j][1], p1);
                // added in this order: GCC would widen the chain and spill the products
                FORK_IN_REG(s16[j][0]);
                FORK_IN_REG(s16[j][1]);
            }
        }
        FORK_UNROLL
        for (int j = 0; j < NT; j++) {
            tot[j][0] = _mm256_add_epi32(tot[j][0], _mm256_madd_epi16(s16[j][0], ones));
            tot[j][1] = _mm256_add_epi32(tot[j][1], _mm256_madd_epi16(s16[j][1], ones));
            FORK_IN_REG(tot[j][0]);
            FORK_IN_REG(tot[j][1]);
        }
    }
#endif
    FORK_UNROLL
    for (int j = 0; j < NT; j++) {
        const __m256 d8 = _mm256_set1_ps(a[j][c].d);
        FORK_UNROLL
        for (int h = 0; h < 2; h++) {
            const __m256 t = _mm256_sub_ps(_mm256_castsi256_ps(tot[j][h]), _mm256_set1_ps(SUM_BIAS));
            fsum[j][h] = _mm256_fmadd_ps(t, d8, fsum[j][h]);
        }
    }
}

// NT columns against chunks c0 .. c1 - 1 of a group's decoded sub-block s: the rows' sums at o + j ROWS (in row
// halves) += (the chunks' sums) * D
template <int NT, int G>
static void digit_tile2(const __m256i (*W)[8][2], const act_chunk * const * act, int64_t s, int c0, int c1, const __m256 * D, float * o) {
    const act_chunk * a[NT];
    __m256 fsum[NT][2];
    FORK_UNROLL
    for (int j = 0; j < NT; j++) {
        a[j] = act[j] + 4*s;
        fsum[j][0] = fsum[j][1] = _mm256_setzero_ps();
    }
    for (int c = c0; c < c1; c++) {
        chunk_dot2<NT, G>(W[c], a, c, fsum);
    }
    FORK_UNROLL
    for (int j = 0; j < NT; j++) {
        FORK_UNROLL
        for (int h = 0; h < 2; h++) {
            _mm256_store_ps(o + ROWS*j + 8*h, _mm256_fmadd_ps(fsum[j][h], D[h], _mm256_load_ps(o + ROWS*j + 8*h)));
        }
    }
}

// row halves -> rows
static FORK_INLINE void store_rows2(float * out, __m256 h0, __m256 h1) {
    _mm256_storeu_ps(out,     _mm256_permute2f128_ps(h0, h1, 0x20));
    _mm256_storeu_ps(out + 8, _mm256_permute2f128_ps(h0, h1, 0x31));
}

// one group against one column (decode): each chunk's code vectors are used once, straight from the registers
template <int NPARTS, int SCALE, bool ASK>
static FORK_NOINLINE void group_dot1_2(const uint8_t * grp, int64_t nsub, const act_chunk * act, float * out, const read_order & order) {
    constexpr size_t SB_BYTES = scale_bytes(SCALE) + part_bytes(NPARTS) + pad_bytes(NPARTS);
    __m256 acc[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
    for (int64_t s = 0; s < nsub; s++) {
        const act_chunk * a = act + 4*s;
        lines_ahead<SB_BYTES, NPARTS == U5> ahead;
        if constexpr (ASK) {
            ahead = { order, grp + s*SB_BYTES, 0, s };
        }
        __m256 D[2][2];
        sub_scales2<SCALE>(grp + s*SB_BYTES, D);
        __m256 fsum[1][2] = { { _mm256_setzero_ps(), _mm256_setzero_ps() } };
        for (int c = 0; c < 4; c++) {
            __m256i Wc[8][2];
            ahead.ask(c, 4);
            decode_chunk2<NPARTS, SCALE>(grp + s*SB_BYTES, c, Wc);
            chunk_dot2<1, depth16(NPARTS)>(Wc, &a, c, fsum);
            if (c == 3 || (SCALE == SC_F16X2 && c == 1)) {
                for (int h = 0; h < 2; h++) {
                    acc[h]     = _mm256_fmadd_ps(fsum[0][h], D[c >> 1][h], acc[h]);
                    fsum[0][h] = _mm256_setzero_ps();
                }
            }
        }
    }
    store_rows2(out, acc[0], acc[1]);
}

// columns a tile at most: 12 sums, a code vector's two halves and an activation word in the 16 registers; without
// AVX-VNNI a product needs a register before it is added: 8 sums
#if defined(__AVXVNNI__)
static constexpr int DIGIT_TILE2 = 6;
#else
static constexpr int DIGIT_TILE2 = 4;
#endif

typedef void (*digit_tile2_fn)(const __m256i (*)[8][2], const act_chunk * const *, int64_t, int, int, const __m256 *, float *);

// fn[n - 1] = digit_tile2<n, G>, n = 1 .. DIGIT_TILE2
template <int G>
struct digit_tiles2 {
    digit_tile2_fn fn[DIGIT_TILE2];
    template <size_t... I>
    constexpr digit_tiles2(std::index_sequence<I...>) : fn{ digit_tile2<(int) I + 1, G>... } {}
    constexpr digit_tiles2() : digit_tiles2(std::make_index_sequence<DIGIT_TILE2>{}) {}
};
template <int G> static constexpr digit_tiles2<G> k_tiles2;

// whether nc columns take the digit form: always
template <int NPARTS>
static constexpr bool digit_form(int /* nc */) {
    return true;
}

// ng groups (gbytes apart) against nc columns; out[j] + g*ROWS are group g's 16 rows of column j (see the AVX-512
// groups_dot_digits for the block order)
template <int NPARTS, int SCALE>
static void groups_dot_digits(int nc, int64_t ng, const uint8_t * grp, size_t gbytes, int64_t nsub, const act_chunk * const * act, float * const * out,
                              const uint8_t * then = nullptr, bool ask = true) {
    constexpr size_t SB_BYTES = scale_bytes(SCALE) + part_bytes(NPARTS) + pad_bytes(NPARTS);
#if !defined(__AVXVNNI__)
    static_assert(depth16(NPARTS)*2*128*max_digits(NPARTS) < 32768, "a 16-bit sum of products fits");
#endif
    if (nc == 1) {
        const read_order order(grp, gbytes, ng, 1, nsub, SB_BYTES, then);
        for (int64_t g = 0; g < ng; g++) {
            if (ask) {
                group_dot1_2<NPARTS, SCALE, true>(grp + g*gbytes, nsub, act[0], out[0] + g*ROWS, order);
            } else {
                group_dot1_2<NPARTS, SCALE, false>(grp + g*gbytes, nsub, act[0], out[0] + g*ROWS, order);
            }
        }
        return;
    }
    const digit_tile2_fn * fn = k_tiles2<depth16(NPARTS)>.fn;
    alignas(32) __m256i W[4][8][2];
    alignas(32) float acc[GROUP_BLOCK][COL_BLOCK][ROWS];
    const int64_t GB = group_block(std::min(nc, COL_BLOCK), nsub);
    const int64_t ngb = (ng + GB - 1)/GB;
    const int     ncb = (nc + COL_BLOCK - 1)/COL_BLOCK;
    for (int64_t ib = 0; ib < ngb; ib++) {
        const int64_t gb = ng*ib/ngb, ge = ng*(ib + 1)/ngb;
        const read_order order(grp, gbytes, ng, ge - gb, nsub, SB_BYTES, then);
        for (int kb = 0; kb < ncb; kb++) {
            const int jb = (int) ((int64_t) nc*kb/ncb), je = (int) ((int64_t) nc*(kb + 1)/ncb);
            for (int64_t g = gb; g < ge; g++) {
                for (int j = jb; j < je; j++) {
                    _mm256_store_ps(acc[g - gb][j - jb], _mm256_setzero_ps());
                    _mm256_store_ps(acc[g - gb][j - jb] + 8, _mm256_setzero_ps());
                }
            }
            for (int64_t s = 0; s < nsub; s++) {
                for (int64_t g = gb; g < ge; g++) {
                    const uint8_t * sb = grp + g*gbytes + s*SB_BYTES;
                    lines_ahead<SB_BYTES, NPARTS == U5> ahead;
                    if (kb == 0 && ask) {
                        ahead = { order, sb, g - gb, s };
                    }
                    __m256 D[2][2];
                    sub_scales2<SCALE>(sb, D);
                    for (int c = 0; c < 4; c++) {
                        ahead.ask(c, 4);
                        decode_chunk2<NPARTS, SCALE>(sb, c, W[c]);
                    }
                    for (int j = jb; j < je; ) {
                        const int n = tile_step(je - j, DIGIT_TILE2);
                        float * o = acc[g - gb][j - jb];
                        if (SCALE == SC_F16X2) {
                            fn[n - 1](W, act + j, s, 0, 2, D[0], o);
                            fn[n - 1](W, act + j, s, 2, 4, D[1], o);
                        } else {
                            fn[n - 1](W, act + j, s, 0, 4, D[1], o);
                        }
                        if (s == 0) {
                            fetch_outs(out + j, g, 1, n);
                        }
                        j += n;
                    }
                }
            }
            for (int64_t g = gb; g < ge; g++) {
                for (int j = jb; j < je; j++) {
                    store_rows2(out[j] + g*ROWS, _mm256_load_ps(acc[g - gb][j - jb]), _mm256_load_ps(acc[g - gb][j - jb] + 8));
                }
            }
        }
    }
}

template <int NPARTS, int SCALE>
static void group_dot_n(int nc, const uint8_t * grp, int64_t nsub, const act_chunk * const * act, float * const * out) {
    groups_dot_digits<NPARTS, SCALE>(nc, 1, grp, 0, nsub, act, out);
}

#endif  // GGML_FORK_REPACK_512

// ----------------------------------------------------------------------------------------------------------------------

// ng whole groups (gbytes apart) against nc columns: out[j] + g*ROWS are group g's 16 rows of column j. The thread goes on
// with the groups at then (null: not known). ask: whether to ask for the weights ahead of time.
static constexpr int FEW_COLS = 4;  // more columns than this are always in the digit form
template <int NPARTS, int SCALE>
static void groups_dot_n(int nc, int64_t ng, const uint8_t * grp, size_t gbytes, int64_t nsub, const act_chunk * const * act, float * const * out,
                         const uint8_t * then = nullptr, bool ask = true) {
    if (digit_form<NPARTS>(nc)) {
        groups_dot_digits<NPARTS, SCALE>(nc, ng, grp, gbytes, nsub, act, out, then, ask);
        return;
    }
    GGML_ASSERT(nc <= FEW_COLS);
    float * o[FEW_COLS] = {};
    for (int64_t g = 0; g < ng; g++) {
        for (int j = 0; j < nc; j++) {
            o[j] = out[j] + g*ROWS;
        }
        group_dot_n<NPARTS, SCALE>(nc, grp + g*gbytes, nsub, act, o);
    }
}

// How the threads divide the groups of a product (those of all its matrices, one matrix after the other) and its columns.
// Groups that do not divide evenly, such as 17 for 16 threads, are shared by nc threads, a part of the columns each, if that
// makes the largest part cheaper. Which thread computes an output does not change it.
struct division {
    struct part {
        int64_t g0, g1, c0, c1;  // the groups g0 .. g1 - 1 for the columns c0 .. c1 - 1
    };

    const int64_t ngroup, ncol, nth;
    int64_t       nc = 1;

    division(int64_t ngroup, int64_t ncol, int64_t nth) : ngroup(ngroup), ncol(ncol), nth(nth) {
        // twice the cost of the largest part, in products of a group and a column: to read and decode a group costs about as
        // much as 8 columns of it, to read a column as much as half a group of it
        auto largest = [&](int64_t n) {
            const int64_t g = (ngroup*n + nth - 1)/nth, c = (ncol + n - 1)/n;
            return 2*g*c + 16*g + c;
        };
        for (int64_t n = 2; n <= std::min(nth, ncol); n++) {
            if (nth % n == 0 && largest(n) < largest(nc)) {
                nc = n;
            }
        }
    }

    part of(int64_t ith) const {
        const int64_t r = ith/nc, c = ith % nc;
        return { r*ngroup*nc/nth, (r + 1)*ngroup*nc/nth, c*ncol/nc, (c + 1)*ncol/nc };
    }
};

// The threads of a product are not equally fast: there are efficiency cores, and cores that other processes use too. A thread
// that is slow opens its share, its part of the product, to the others. The share is then cut in pieces: the first half is for
// the thread alone, of the rest it takes the first piece left, and a thread that is done with its own share the last. The
// outputs do not depend on who computes them.
// To hand out a piece costs an atomic addition, which on x86 waits for the loads and stores before it. Equally fast threads
// do not pay that: in 2 products of PERIOD all shares are open, to find the slow threads. In the others only theirs are. No
// thread looks at a share that is closed: its line is in the cache of the thread that has just written it.
// Where a thread's part takes long enough, all shares are open (all).
class shares {
  public:
    struct piece {
        int t;  // of this thread's share; < 0: no piece
        int i;  // its number
        int n;  // of so many
    };

  private:
    // written by several threads: no two in a cache line, which has up to 128 bytes
    struct alignas(128) share {
        std::atomic<uint64_t> taken;  // pieces of the second half: by its thread and, in the upper 32 bits, by others
        bool                  open;
    };
    static constexpr uint32_t PERIOD  = 31;  // a prime: not always the same products of a graph
    static constexpr auto     relaxed = std::memory_order_relaxed;
    // of all products, those of graphs that are computed at the same time too: which shares are open is a matter of speed only
    struct alignas(128) common {
        // read in every product, written in few. A bit for a thread, threads 64 apart have the same
        std::atomic<uint64_t> open;  // whose shares
        std::atomic<uint64_t> slow;  // the threads that others have helped since all shares were open last
        alignas(128) std::atomic<uint32_t> products;
    };
    static common & now() {
        static common s;
        return s;
    }
    static uint64_t bit(int t) { return (uint64_t) 1 << (t % 64); }

    share * const c;  // [nth], in the work buffer
    const int     ith;
    const int     nth;
    const bool    all;      // every share is open, whoever needs it
    int           k   = 0;  // shares seen, its own first
    int           own = 0;  // pieces taken of its own first half

  public:
    static size_t size(int n_threads) { return ((size_t) n_threads + 1)*sizeof(share); }

    // before a barrier
    shares(const ggml_compute_params * params, void * mem, bool all = false) :
        c((share *) GGML_PAD((uintptr_t) mem, alignof(share))), ith(params->ith), nth(params->nth), all(all) {
        renew();
    }

    // before a barrier, when no thread takes pieces any more: for the next product
    void renew() {
        k   = 0;
        own = 0;
        if (ith == 0 && !all) {
            // the other threads may see a change one product later
            const uint32_t i = now().products.fetch_add(1, relaxed) % PERIOD;
            if (i == 0) {
                now().slow.store(0, relaxed);
                now().open.store(~(uint64_t) 0, relaxed);
            } else if (i == 2) {
                now().open.store(now().slow.load(relaxed), relaxed);
            }
        }
        const bool open = (all || (now().open.load(relaxed) & bit(ith)) != 0) && nth > 1 && !ggml_is_numa();
        new (&c[ith]) share{{0}, open};
    }

    // whether this thread most likely takes the piece behind p next
    bool goes_on(const piece & p) const { return p.t == ith && p.i + 1 < p.n; }

    // after it: this thread's next piece. An open share has m of them, a closed one is a single piece
    piece next(int m) {
        for (; k <= nth; k++) {
            int t = ith;
            if (k > 0) {
                const uint64_t open = all ? ~(uint64_t) 0 : now().open.load(relaxed);
                if (open == 0) {
                    break;
                }
                for (t += nth/2 + k - 1; t >= nth; ) {
                    t -= nth;
                }
                if ((open & bit(t)) == 0) {
                    continue;
                }
            }
            share & s = c[t];
            const int n = s.open ? m : 1, half = s.open ? (n + 1)/2 : n;
            if (k == 0 && own < half) {
                return { t, own++, n };
            }
            if (half == n) {
                continue;
            }
            auto left = [&](uint64_t x) { return n - half - (int) (x & UINT32_MAX) - (int) (x >> 32); };
            uint64_t x = s.taken.load(relaxed);
            // the last piece is left to the share's thread, which is about to take it, unless that one is slow: then it
            // has taken none of the second half yet, or others have
            const bool keep = k > 0 && x != 0 && x <= UINT32_MAX;
            if (left(x) > (keep ? 1 : 0)) {
                x = s.taken.fetch_add(k == 0 ? 1 : (uint64_t) 1 << 32, relaxed);
                if (left(x) > 0) {
                    return { t, k == 0 ? half + (int) (x & UINT32_MAX) : n - 1 - (int) (x >> 32), n };
                }
            }
            if (k == 0 && !all && x > UINT32_MAX && (now().slow.load(relaxed) & bit(ith)) == 0) {
                now().slow.fetch_or(bit(ith), relaxed);
            }
        }
        return { -1, 0, 0 };
    }
};

// what the step for the experts of a layer (expert_block) needs of the kernels of a stack
class expert_traits : public ggml::cpu::repack::tensor_traits_base {
  public:
    // K floats converted for a product; kernels of the same kind read the same form
    virtual int  act_kind() const = 0;
    virtual void to_act(const float * x, act_chunk * act, int64_t K) const = 0;
    // groups g0 .. g1 - 1 of expert e against n columns, the outputs from out[j]. then: the groups that the thread goes on with
    virtual void dot(const ggml_tensor * w, int64_t e, int64_t g0, int64_t g1, int n, const act_chunk * const * act, float * const * out, const uint8_t * then) const = 0;
    virtual const uint8_t * group_at(const ggml_tensor * w, int64_t e, int64_t g) const = 0;

    size_t fused_size(int n_threads, const struct ggml_cgraph * cgraph, int node_n) override;
    int    fused_compute(ggml_compute_params * params, const struct ggml_cgraph * cgraph, int node_n, ggml_cpu_forward_t forward) override;
};

template <int NPARTS, int SCALE>
class tensor_traits : public expert_traits {
    const type_desc td;

  public:
    explicit tensor_traits(ggml_type type) : td{type, NPARTS, SCALE} {}

    static size_t act_row_size(int64_t K) { return (size_t) act_stride(K)*sizeof(act_chunk); }

    // a repacked row: nb[1], except for a layout that grows (a 2-D U27_1 in U27_2's groups)
    static size_t row_bytes(int64_t nsub) {
        return (size_t) nsub*(scale_bytes(SCALE) + part_bytes(NPARTS) + pad_bytes(NPARTS))/ROWS;
    }

    // the outputs of group g of the product's i12-th matrix for its columns j0 .. j0 + outs.size() - 1: the destination's
    // rows, or for the last group of a weight padded to 16 rows, a scratch block of 16 rows a column. Returns the rows to
    // copy from the scratch afterwards (flush_tail), 0 for none
    static int64_t group_outs(ggml_tensor * dst, int64_t i12, int64_t g, std::vector<float *> & outs,
                              std::vector<float> & tail, int64_t j0 = 0) {
        const int64_t rem = dst->ne[0] - g*ROWS;
        const int64_t ne11 = (int64_t) outs.size();
        if (rem >= ROWS) {
            for (int64_t i11 = 0; i11 < ne11; i11++) {
                outs[i11] = (float *) ((char *) dst->data + (j0 + i11)*dst->nb[1] + i12*dst->nb[2]) + g*ROWS;
            }
            return 0;
        }
        tail.resize((size_t) ne11*ROWS);
        for (int64_t i11 = 0; i11 < ne11; i11++) {
            outs[i11] = tail.data() + i11*ROWS;
        }
        return rem;
    }
    static void flush_tail(ggml_tensor * dst, int64_t i12, int64_t g, int64_t rem, const std::vector<float> & tail,
                           int64_t j0 = 0) {
        const int64_t ne11 = (int64_t) tail.size()/ROWS;
        for (int64_t i11 = 0; i11 < ne11; i11++) {
            memcpy((float *) ((char *) dst->data + (j0 + i11)*dst->nb[1] + i12*dst->nb[2]) + g*ROWS, tail.data() + i11*ROWS,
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

    // from one matrix of a stack to the next: the 16-row groups that nb[2] spans, in repacked bytes. nb[2] itself for
    // a layout that keeps its size; more for one that grows (a U27_1 stack in U27_2's groups)
    static size_t matrix_bytes(const ggml_tensor * w) {
        return w->nb[2]/(ROWS*w->nb[1])*group_bytes(w);
    }

    bool work_size(int n_threads, const struct ggml_tensor * op, size_t & size) override {
        const ggml_tensor * src1 = op->src[1];
        const size_t act = act_row_size(src1->ne[0])*ggml_nrows(src1) + shares::size(n_threads) + 64;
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
                // where each expert's slots begin, the experts in use, two numbers a slot
                size = act + sizeof(int32_t)*(1 + 2*(n_as + 1 + ne12*n_ids)) + 64;
                return true;
            }
            default:
                break;
        }
        return false;
    }

    bool keeps_skipped() const override { return true; }

    int  act_kind() const override { return NPARTS; }
    void to_act(const float * x, act_chunk * act, int64_t K) const override { act_row<NPARTS>(x, act, K); }
    void dot(const ggml_tensor * w, int64_t e, int64_t g0, int64_t g1, int n, const act_chunk * const * act, float * const * out, const uint8_t * then) const override {
        groups_dot_n<NPARTS, SCALE>(n, g1 - g0, group_at(w, e, g0), group_bytes(w), w->ne[0]/SUB, act, out, then);
    }
    const uint8_t * group_at(const ggml_tensor * w, int64_t e, int64_t g) const override {
        return (const uint8_t *) w->data + e*matrix_bytes(w) + g*group_bytes(w);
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
        const size_t  mbytes = matrix_bytes(src0);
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
            const uint8_t * w = (const uint8_t *) src0->data + (i12/r2)*mbytes + g*gbytes;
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
    template <typename F>
    static act_chunk * convert_src1(ggml_compute_params * params, const ggml_tensor * src1, const F & in_use) {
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
                if (in_use(col)) {
                    act_row<NPARTS>(col_x(col), act + col*stride, K);
                }
            }
        } else {
            // fewer columns than threads (decode): every thread converts its slice of each column's chunks, instead of
            // one thread converting a whole column while the rest wait at the caller's barrier
            const int64_t c0 = (params->ith*nchunk)/params->nth;
            const int64_t c1 = ((params->ith + 1)*nchunk)/params->nth;
            for (int64_t col = 0; col < ncols && c0 < c1; col++) {
                if (in_use(col)) {
                    act_row<NPARTS>(col_x(col) + c0*QK8_0, act + col*stride + c0, (c1 - c0)*QK8_0);
                }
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

        act_chunk * act = convert_src1(params, src1, [](int64_t) { return true; });
#if defined(GGML_FORK_REPACK_SME)
        if (ne11 >= SME_MIN && sme_ok()) {
            forward_mul_mat_sme(params, op, act);
            return;
        }
#endif
        const int64_t nsub   = ne00/SUB;
        const size_t  gbytes = group_bytes(src0);
        const size_t  mbytes = matrix_bytes(src0);
        // the last group of a 2-D weight padded to 16 rows included
        const int64_t ngroup = (ne01 + ROWS - 1)/ROWS;
        const int64_t r2     = ne12/ne02;
        shares work(params, act + ggml_nrows(src1)*act_stride(ne00));
        ggml_barrier(params->threadpool);

        // the groups of all matrices are one line. An open share's pieces: runs of up to GROUP_BLOCK groups, 8 or more if it has
        // the groups, against blocks of up to COL_BLOCK columns
        const division div(ne12*ngroup, ne11, params->nth);
        const int nrow = (int) ((div.ngroup*div.nc + div.nth - 1)/div.nth), ncol = (int) ((ne11 + div.nc - 1)/div.nc);
        const int cols = (ncol + COL_BLOCK - 1)/COL_BLOCK;
        const int runs = std::min(nrow, std::max((nrow + GROUP_BLOCK - 1)/GROUP_BLOCK, (8 + cols - 1)/cols));
        auto group_at = [&](int64_t u) { return (const uint8_t *) src0->data + (u/ngroup/r2)*mbytes + (u % ngroup)*gbytes; };

        const bool ask = asks_ahead(gbytes/nsub, ne11);
        std::vector<const act_chunk *> acols;
        std::vector<float *> outs;
        std::vector<float> tail;
        const uint8_t * last = nullptr;
        for (shares::piece p; (p = work.next(runs*cols)).t >= 0; ) {
            const auto part = div.of(p.t);
            const int nk = p.n > 1 ? cols : 1, nr = p.n/nk, kb = p.i % nk, r = p.i/nk;
            const int64_t c0 = part.c0 + kb*(part.c1 - part.c0)/nk, nc = part.c0 + (kb + 1)*(part.c1 - part.c0)/nk - c0;
            const int64_t u1 = part.g0 + (r + 1)*(part.g1 - part.g0)/nr;
            acols.resize(nc);
            outs.resize(nc);
            for (int64_t u = part.g0 + r*(part.g1 - part.g0)/nr, n; u < u1; u += n) {
                const int64_t i12 = u/ngroup, g0 = u % ngroup, g1 = std::min(ngroup, g0 + u1 - u);
                n = g1 - g0;
                // the whole groups end at gw; a weight padded to 16 rows has one more group
                const int64_t gw = std::min(g1, ne01/ROWS);
                const uint8_t * w = group_at(u);
                for (int64_t j = 0; j < nc; j++) {
                    acols[j] = act + (c0 + j + i12*ne11)*act_stride(ne00);
                }
                if (g0 < gw) {
                    group_outs(dst, i12, g0, outs, tail, c0);
                    // the next run of its own share; and nothing if it has just read these groups, for other columns
                    groups_dot_n<NPARTS, SCALE>((int) nc, gw - g0, w, gbytes, nsub, acols.data(), outs.data(),
                                                p.t == params->ith && u + n < part.g1 ? group_at(u + n) : nullptr, ask && (nk == 1 || w != last));
                    last = w;
                }
                if (gw < g1) {
                    const int64_t rem = group_outs(dst, i12, gw, outs, tail, c0);
                    group_dot_n<NPARTS, SCALE>((int) nc, w + (gw - g0)*gbytes, nsub, acols.data(), outs.data());
                    if (rem) {
                        flush_tail(dst, i12, gw, rem, tail, c0);
                    }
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
        const size_t  mbytes = matrix_bytes(src0);
        // the last group of a 2-D weight padded to 16 rows included (MUL_MAT_ID on it: one expert)
        const int64_t ngroup = (ne01 + ROWS - 1)/ROWS;

        const int64_t nslot  = ids->ne[1]*n_ids;
        GGML_ASSERT(nb2 == ne1*nb1);

        auto expert = [&](int64_t t, int64_t id) {
            return *(const int32_t *) ((const char *) ids->data + t*ids->nb[1] + id*ids->nb[0]);
        };
        // a skipped slot's own column is not read
        act_chunk * act = convert_src1(params, src1, [&](int64_t col) { return ne11 < n_ids || expert(col/ne11, col % ne11) >= 0; });
        // the slots by expert, as (column of src1, row of dst): expert e's are number first[e] .. first[e + 1] - 1, after the
        // skipped ones from first[-1]
        int32_t * first = (int32_t *) GGML_PAD((uintptr_t) (act + ggml_nrows(src1)*act_stride(ne00)), 64) + 1;
        int32_t * used  = first + n_as + 1;  // the experts in use, after their number
        int32_t * slots = used + 1 + n_as;

        shares work(params, slots + 2*nslot);

        // every id < 0 skips the slot, as in the plain CPU product: a row of zeros. The threads share them: where the experts
        // of a layer are split over two stacks, every slot is skipped in one of the two products
        for (int64_t i = params->ith*nslot/params->nth; !params->keep_skipped && i < (params->ith + 1)*nslot/params->nth; i++) {
            const int64_t t = i/n_ids, id = i % n_ids;
            if (expert(t, id) < 0) {
                memset((char *) dst->data + id*nb1 + t*nb2, 0, ne0*sizeof(float));
            }
        }

        if (params->ith == 0) {
            // count, add up, fill from the back
            memset(first - 1, 0, (n_as + 2)*sizeof(int32_t));
            for (int64_t t = 0; t < ids->ne[1]; t++) {
                for (int64_t id = 0; id < n_ids; id++) {
                    const int32_t e = expert(t, id);
                    GGML_ASSERT(e < n_as);
                    first[std::max(e, -1)]++;
                }
            }
            for (int64_t e = -1; e < n_as; e++) {
                first[e + 1] += first[e];
            }
            for (int64_t t = ids->ne[1] - 1; t >= 0; t--) {
                for (int64_t id = n_ids - 1, j = ne11 - 1; id >= 0; id--, j = j > 0 ? j - 1 : ne11 - 1) {
                    int32_t * sl = slots + 2*--first[std::max(expert(t, id), -1)];
                    sl[0] = (int32_t) (t*ne11 + j);
                    sl[1] = (int32_t) (t*n_ids + id);
                }
            }
            used[0] = 0;
            for (int64_t e = 0; e < n_as; e++) {
                if (first[e] < first[e + 1]) {
                    used[++used[0]] = (int32_t) e;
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
            const int64_t cnt = first[e + 1] - first[e];
            if (cnt >= SME_MIN) {
                big.push_back((int32_t) e);
            } else if (cnt > 0) {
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
                const int64_t e = cur < nbig ? big[cur/ngroup] : small[(cur - nbig)/ngroup], g = cur % ngroup, cnt = first[e + 1] - first[e];
                if (e != last_e) {
                    acols.resize(cnt);
                    outs.resize(cnt);
                    for (int64_t k = 0; k < cnt; k++) {
                        acols[k] = act + slots[2*(first[e] + k)]*act_stride(ne00);
                    }
                    // the SME tasks are the first thread's before n_sme (with one thread: every big expert's)
                    A = params->ith == 0 && cur < n_sme ? pack_thread((int) cnt, acols.data(), ne00/QK8_0) : nullptr;
                    last_e = e;
                }
                for (int64_t k = 0; k < cnt; k++) {
                    outs[k] = (float *) ((char *) dst->data + slots[2*(first[e] + k) + 1]*nb1) + g*ROWS;
                }
                const uint8_t * w = (const uint8_t *) src0->data + e*mbytes + g*gbytes;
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

        std::vector<const act_chunk *> acols;
        std::vector<float *> outs, real;
        std::vector<float> tail;
        // Every expert's groups are divided among the threads, turned by one thread from one expert in use to the next: the
        // larger parts of an uneven division are not always the same threads'. An open share's pieces: an expert each
        const int64_t nth = params->nth, nused = used[0];
        for (shares::piece p; (p = work.next((int) nused)).t >= 0; ) {
            for (int64_t i = p.i*nused/p.n; i < (p.i + 1)*nused/p.n; i++) {
                const int64_t e = used[1 + i], cnt = first[e + 1] - first[e], q = (p.t + i) % nth;
                const int64_t g0 = q*ngroup/nth, g1 = (q + 1)*ngroup/nth;
                if (g0 >= g1) {
                    continue;
                }
                // the whole groups end at gw; a weight padded to 16 rows has one more group
                const int64_t gw = std::min(g1, ne01/ROWS);
                acols.resize(cnt);
                outs.resize(cnt);
                const uint8_t * w = (const uint8_t *) src0->data + e*mbytes;
                for (int64_t k = 0; k < cnt; k++) {
                    const int32_t * sl = slots + 2*(first[e] + k);
                    acols[k] = act + sl[0]*act_stride(ne00);
                    outs[k]  = (float *) ((char *) dst->data + sl[1]*nb1) + g0*ROWS;
                }
                if (g0 < gw) {
                    // the thread goes on with its part of the next expert
                    const bool more = p.t == params->ith && i + 1 < nused;
                    groups_dot_n<NPARTS, SCALE>((int) cnt, gw - g0, w + g0*gbytes, gbytes, nsub, acols.data(), outs.data(),
                                                more ? (const uint8_t *) src0->data + used[2 + i]*mbytes + (q + 1) % nth*ngroup/nth*gbytes : nullptr);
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
    }
};

// ----------------------------------------------------------------------------------------------------------------------

// The experts of a layer in one step: the nodes of llm_graph_context::build_moe_ffn from the products with the up (and the
// gate) weights, through their activation and the product with the down weights, to the weighted sum of the experts'
// outputs. One by one, these nodes write tens of MB of floats for the tokens of a prompt, which the next node reads once.
// In one step the floats stay in the caches:
//   up and gate in rounds of some slots (a slot is an expert of a token) in the order of the experts: the products, then
//   the activation, whose rows are converted for the product with down
//   down in rounds of some groups of rows, for all slots: the products, then these rows of the tokens' weighted sums
// The activation is what the graph has there, computed by the functions of its nodes, some rows at a time. The output has
// the bits that the nodes give one by one.
// On Arm this is no faster than the nodes one by one (four cores of a Neoverse N2, a Neoverse V3 or an Apple M1). There it
// takes GGML_CPU_EXPERT_STEP=1 in the environment.
class expert_block {
    static constexpr int     MAX_INNER = 24;          // outputs of up and gate, and nodes of their activation
    static constexpr int     MAX_OTHER = 16;          // nodes between them that read none of them
    static constexpr int     MAX_USED  = 32;          // experts of a token
    static constexpr int     UNIT      = 4*COL_BLOCK; // slots of a unit, at most
    static constexpr int     READ_COST = 8;           // to read and decode a group costs as much as so many columns of it
    static constexpr int64_t ROUND     = 8*1024*1024; // bytes of the outputs of a round

    // the product with a stack of experts, or with two whose outputs are added
    struct product {
        const ggml_tensor * op[2];
        int                 n;
        const ggml_tensor * out;

        const expert_traits * kern(int s) const {
            return static_cast<const expert_traits *>(static_cast<const ggml::cpu::tensor_traits *>(op[s]->src[0]->extra));
        }
    };

    // the output of up or gate, or a node of the activation
    struct inner_node {
        const ggml_tensor * t;
        int                 node;    // its number in the graph
        int                 uses;    // times that nodes of the block read it
        int                 src[2];  // the inner nodes among its first two sources, -1: not one
        int                 front;   // front product with this output, -1: a node of the activation
        int                 place;   // of its rows: a buffer, or the output of front product -1 - place
        bool                alone;   // they have a single reader
    };

    // slots with the same experts: number first .. first + cnt - 1 of their order. cost: of the units before
    struct unit {
        int32_t first, cnt;
        int64_t cost;
    };

    product             front[2];
    product             down;
    int                 n_front = 0;
    inner_node          inner[MAX_INNER];
    int                 n_inner = 0;
    int                 n_places = 0;       // buffers
    int                 x_down;             // the inner node that down's product reads
    const ggml_tensor * other[MAX_OTHER];
    int                 n_other = 0;
    int                 seq[MAX_OTHER + 2]; // both in the graph's order: other[i], or front product -1 - i
    int                 n_seq = 0;
    const ggml_tensor * weights;            // the router's
    const ggml_tensor * sum;
    int                 n_nodes;            // nodes after the first, 0: this is no such block
    int                 n_before;           // those before down's product
    int64_t             F, D, U, T, ns;     // floats of a row of up's and of down's output, slots a token, tokens, slots

    static bool overlap(const ggml_tensor * a, const ggml_tensor * b) {
        const char * pa = (const char *) a->data;
        const char * pb = (const char *) b->data;
        return pa < pb + ggml_nbytes(b) && pb < pa + ggml_nbytes(a);
    }

    int find(const ggml_tensor * t) const {
        for (int k = 0; k < n_inner; k++) {
            if (inner[k].t == t) {
                return k;
            }
        }
        return -1;
    }

    // a product that the kernels here take
    static bool takes(const ggml_tensor * op) {
        const ggml_tensor * w     = op->src[0];
        const ggml_tensor * scale = op->src[3];
        const ggml::cpu::tensor_traits * kern = ggml_repack_fork_get_traits(w);
        return kern != nullptr && w->extra == (const void *) kern && w->ne[1] % ROWS == 0 &&
               (scale == nullptr || scale->nb[0] == sizeof(float));
    }

    // the product that begins with node i: the number of its nodes, or 0
    static int match_product(const ggml_cgraph * cgraph, int i, product & p) {
        const ggml_tensor * a = cgraph->nodes[i];
        if (!takes(a)) {
            return 0;
        }
        p = { { a, nullptr }, 1, a };
        if (i + 2 >= cgraph->n_nodes) {
            return 1;
        }
        const ggml_tensor * b = cgraph->nodes[i + 1];
        const ggml_tensor * c = cgraph->nodes[i + 2];
        if (b->op != GGML_OP_MUL_MAT_ID || c->op != GGML_OP_ADD || c->src[0] != a || c->src[1] != b) {
            return 1;
        }
        if (!takes(b) || !ggml_are_same_shape(a, b) || c->view_src != nullptr ||
            !(b->flags & c->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            !ggml_node_has_n_uses(cgraph, i, 1) || !ggml_node_has_n_uses(cgraph, i + 1, 1)) {
            return 0;
        }
        p = { { a, b }, 2, c };
        return 3;
    }

    // whether each row of a node is a function of the same rows of its inner sources
    static bool by_rows(const ggml_tensor * t, const int src[2]) {
        if (t->view_src != nullptr && t->op != GGML_OP_RESHAPE) {
            return false;
        }
        switch (t->op) {
            case GGML_OP_RESHAPE:
            case GGML_OP_SCALE:
            case GGML_OP_SQR:
            case GGML_OP_UNARY:
                return true;
            case GGML_OP_GLU:
                return src[0] >= 0 && src[1] >= 0;
            case GGML_OP_MUL:
                // by another inner node, or each row by the same numbers
                return src[0] >= 0 && (src[1] >= 0 || ggml_nrows(t->src[1]) == 1);
            case GGML_OP_MUL_MAT:
                // a transform of the rows, which does not read the matrix
                return src[0] < 0 && ggml_get_op_params_i32(t, 1) == GGML_HINT_SRC0_IS_HADAMARD;
            default:
                return false;
        }
    }

    // The weighted sum that begins with node i, a MUL of the experts' outputs [D, U, T] with a weight each [1, U, T]: a view of
    // every expert's rows in the products and the sums ((view 0 + view 1) + view 2) + ..., none of them read by anything
    // else. The number of its nodes after the MUL, or 0
    static int match_sum(const ggml_cgraph * cgraph, const int i) {
        const ggml_tensor * mul = cgraph->nodes[i];
        const ggml_tensor * w   = mul->src[1];
        const ggml_tensor * view[MAX_USED];

        const int64_t U = mul->ne[1], T = mul->ne[2];
        const int64_t last = i + 2*U - 1; // U views and U - 1 sums
        if (U > MAX_USED || last >= cgraph->n_nodes || w->type != GGML_TYPE_F32 ||
            w->ne[0] != 1 || w->ne[1] != U || w->ne[2] != T || !(mul->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            !ggml_node_has_n_uses(cgraph, i, (int32_t) U)) {
            return 0;
        }

        const ggml_tensor * so_far = nullptr;
        int n_view = 0, n_sum = 0;
        for (int k = i + 1; k <= last; k++) {
            const ggml_tensor * t = cgraph->nodes[k];
            if (t->op == GGML_OP_VIEW) {
                // the rows of the next expert
                if (t->src[0] != mul || t->view_offs != n_view*mul->nb[1] ||
                    t->ne[0] != mul->ne[0] || t->ne[1] != T || ggml_nrows(t) != T || t->nb[1] != mul->nb[2]) {
                    return 0;
                }
                view[n_view++] = t;
            } else {
                // the sum so far and the rows of the next expert
                if (t->op != GGML_OP_ADD || t->view_src != nullptr || n_sum + 1 >= n_view ||
                    t->src[0] != (n_sum > 0 ? so_far : view[0]) || t->src[1] != view[n_sum + 1]) {
                    return 0;
                }
                so_far = t;
                n_sum++;
            }
            if (!(t->flags & GGML_TENSOR_FLAG_COMPUTE) ||
                (k < last && (ggml_node_get_use_count(cgraph, k) != 1 || (t->flags & GGML_TENSOR_FLAG_OUTPUT)))) {
                return 0;
            }
        }
        return (int) (last - i);
    }

    static bool enabled() {
#if defined(__aarch64__) || defined(_M_ARM64)
        static const bool on = [] {
            const char * env = getenv("GGML_CPU_EXPERT_STEP");
            return env && atoi(env) == 1;
        }();
        return on;
#else
        return true;
#endif
    }

    int match(const ggml_cgraph * cgraph, const int node_n) {
        if (!enabled()) {
            return 0;
        }
        // up and gate and their activation, to down's product
        int i = node_n;
        for (;; i++) {
            if (i >= cgraph->n_nodes || n_inner == MAX_INNER || n_other == MAX_OTHER || !(cgraph->nodes[i]->flags & GGML_TENSOR_FLAG_COMPUTE)) {
                return 0;
            }
            const ggml_tensor * t = cgraph->nodes[i];
            if (t->op == GGML_OP_MUL_MAT_ID) {
                product p;
                const int n = match_product(cgraph, i, p);
                if (n == 0) {
                    return 0;
                }
                const int x = find(t->src[1]);
                if (x >= 0) {
                    if (p.op[p.n - 1]->src[1] != t->src[1]) {
                        return 0;
                    }
                    inner[x].uses += p.n;
                    x_down   = x;
                    down     = p;
                    n_before = i - 1 - node_n;
                    i += n;
                    break;
                }
                if (n_front == 2) {
                    return 0;
                }
                i += n - 1;
                seq[n_seq++]     = -1 - n_front;
                inner[n_inner++] = { p.out, i, 0, { -1, -1 }, n_front, 0, false };
                front[n_front++] = p;
                continue;
            }
            int  src[2] = { -1, -1 };
            bool reads  = false;
            for (int k = 0; k < GGML_MAX_SRC; k++) {
                const int j = t->src[k] != nullptr ? find(t->src[k]) : -1;
                if (j >= 0) {
                    if (k < 2) {
                        src[k] = j;
                    }
                    inner[j].uses++;
                    reads = true;
                }
            }
            if (reads) {
                if (!by_rows(t, src)) {
                    return 0;
                }
                inner[n_inner++] = { t, i, 0, { src[0], src[1] }, -1, 0, false };
            } else if (t->op == GGML_OP_GET_ROWS || t->op == GGML_OP_CPY || t->op == GGML_OP_CONT || t->op == GGML_OP_DUP) {
                // a lookup of ids
                seq[n_seq++]     = n_other;
                other[n_other++] = t;
            } else if (!ggml_op_is_empty(t->op)) {
                return 0;
            }
        }

        // the weighted sum, the only reader of down's output
        if (i >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_MUL || cgraph->nodes[i]->src[0] != down.out ||
            !ggml_node_has_n_uses(cgraph, i - 1, 1)) {
            return 0;
        }
        const int n = match_sum(cgraph, i);
        if (n == 0) {
            return 0;
        }
        weights = cgraph->nodes[i]->src[1];
        sum     = cgraph->nodes[i + n];

        F  = front[0].out->ne[0];
        U  = front[0].out->ne[1];
        T  = front[0].out->ne[2];
        D  = down.out->ne[0];
        ns = U*T;
        if (ns == 0) {
            // a batch that asks for no output leaves the last layer without a slot
            return 0;
        }
        for (int k = 0; k < n_inner; k++) {
            inner_node & in = inner[k];
            // the same slots, whole rows, and no reader outside of the block
            if ((in.front >= 0 && !ggml_are_same_shape(in.t, front[0].out)) || F % in.t->ne[0] != 0 ||
                ggml_node_get_use_count(cgraph, in.node) != in.uses || (in.t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                return 0;
            }
            // the rows go where a source's rows are that nothing else reads, if the op can do that
            int from = in.t->op == GGML_OP_RESHAPE ? in.src[0] : -1;
            for (int j = 0; j < 2 && from < 0 && in.front < 0 && ggml_op_can_inplace(in.t->op); j++) {
                from = in.src[j] >= 0 && inner[in.src[j]].alone ? in.src[j] : -1;
            }
            in.place = in.front >= 0 ? -1 - in.front : from >= 0 ? inner[from].place : n_places++;
            in.alone = in.uses == 1 && (in.t->op != GGML_OP_RESHAPE || inner[from].alone);
        }
        if (down.out->ne[1] != U || down.out->ne[2] != T) {
            return 0;
        }

        // what the block reads later than its nodes would: not in memory that it has written by then
        auto written = [&](const ggml_tensor * t) {
            bool w = overlap(t, sum) || (down.n > 1 && overlap(t, inner[x_down].t));
            for (int k = 0; k < n_other; k++) {
                w = w || overlap(t, other[k]);
            }
            return w;
        };
        for (const product * p : { &front[0], &front[n_front - 1], &down }) {
            for (int s = 0; s < p->n; s++) {
                if (p->op[s]->src[3] != nullptr && written(p->op[s]->src[3])) {
                    return 0;
                }
            }
        }
        for (int k = 0; k < n_inner; k++) {
            if (inner[k].t->op == GGML_OP_MUL && inner[k].src[1] < 0 && written(inner[k].t->src[1])) {
                return 0;
            }
        }
#if defined(GGML_FORK_REPACK_SME)
        // the products take the SME path
        if (T >= SME_MIN && sme_ok()) {
            return 0;
        }
#endif
        return i + n - node_n;
    }

    // the parts of the work buffer
    struct memory {
        const ggml_tensor   * x[4];      // the inputs of up and gate, converted once for the kernels that read the same form of them
        const expert_traits * x_kern[4];
        act_chunk           * x_act[4];
        int                   n_x;
        int                   x_of[2][2]; // of front product p, stack s
        act_chunk           * act;        // the input of down's product, a row a slot
        int32_t             * ids[3][2];  // the experts by slot, -1: skipped; up, gate, down
        int32_t             * order[2];   // the slots by expert: up and gate, down
        unit                * units[2];   // one more than there are: the cost of all
        int32_t             * first[2];   // for the sorting
        int64_t             * n_units;    // [2]
        int64_t             * n_both;     // slots with an expert in both of down's stacks
        float               * w;          // the router's weights
        void                * work;       // the threads' shares
        float               * own;        // own_size floats a thread
        float               * out;        // the outputs of a round
        int64_t               own_size, out_size, rows, slots, groups;  // rows of the activation, slots and groups of a round
        size_t                size;
    };

    memory place(int nth, void * base) const {
        memory m;
        uintptr_t at = GGML_PAD((uintptr_t) base, 64);
        auto take = [&](size_t n) {
            const uintptr_t p = at;
            at += GGML_PAD(n, 64);
            return (void *) p;
        };
        m.n_x = 0;
        for (int p = 0; p < n_front; p++) {
            for (int s = 0; s < front[p].n; s++) {
                const ggml_tensor   * x    = front[p].op[s]->src[1];
                const expert_traits * kern = front[p].kern(s);
                int k = 0;
                while (k < m.n_x && (m.x[k] != x || m.x_kern[k]->act_kind() != kern->act_kind())) {
                    k++;
                }
                if (k == m.n_x) {
                    m.x[k]      = x;
                    m.x_kern[k] = kern;
                    m.x_act[k]  = (act_chunk *) take(ggml_nrows(x)*act_stride(x->ne[0])*sizeof(act_chunk));
                    m.n_x++;
                }
                m.x_of[p][s] = k;
            }
        }
        m.act = (act_chunk *) take(ns*act_stride(F)*sizeof(act_chunk));
        for (auto & ids : m.ids) {
            ids[0] = (int32_t *) take(ns*sizeof(int32_t));
            ids[1] = (int32_t *) take(ns*sizeof(int32_t));
        }
        for (int i = 0; i < 2; i++) {
            const product & p = i == 0 ? front[0] : down;
            m.order[i] = (int32_t *) take(ns*sizeof(int32_t));
            m.units[i] = (unit *)    take((ns + 1)*sizeof(unit));
            m.first[i] = (int32_t *) take((p.op[0]->src[0]->ne[2] + p.op[p.n - 1]->src[0]->ne[2] + 2)*sizeof(int32_t));
        }
        m.n_units  = (int64_t *) take(3*sizeof(int64_t));
        m.n_both   = m.n_units + 2;
        m.w        = (float *) take(ns*sizeof(float));
        m.work     = take(shares::size(nth) + 128);
        m.rows     = std::max<int64_t>(1, 2048/F);
        m.own_size = std::max<int64_t>(m.rows*F*n_places, UNIT*ROWS);
        m.own      = (float *) take(nth*m.own_size*sizeof(float));
        // a round has a unit at least, and the groups that the kernels take at a time
        const int64_t row = n_front*F*sizeof(float), col = ns*ROWS*sizeof(float), ng = D/ROWS;
        m.slots    = std::min<int64_t>(ns, std::max<int64_t>(UNIT, ROUND/row));
        m.groups   = std::min<int64_t>(ng, std::max<int64_t>(GROUP_BLOCK, ROUND/col/GROUP_BLOCK*GROUP_BLOCK));
        m.out_size = std::max(m.slots*row, m.groups*col);
        // the other nodes use it as their work buffer
        for (int i = 0; i < n_other; i++) {
            m.out_size = std::max<int64_t>(m.out_size, nth*(other[i]->ne[0] + CACHE_LINE_SIZE_F32)*sizeof(float));
        }
        m.out      = (float *) take(m.out_size);
        m.size     = at - (uintptr_t) base;
        return m;
    }

    // this thread's part of the conversion of input k of up and gate
    static void convert(const memory & m, int k, int ith, int nth) {
        const ggml_tensor * x = m.x[k];
        GGML_ASSERT(x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float));
        const int64_t nc = x->ne[0]/QK8_0, n = ggml_nrows(x)*nc, c1 = n*(ith + 1)/nth;
        for (int64_t c = n*ith/nth, l; c < c1; c += l) {
            const int64_t i = c/nc, c0 = c % nc;
            l = std::min(nc - c0, c1 - c);
            const char * row = (const char *) x->data + i % x->ne[1]*x->nb[1] + i/x->ne[1]*x->nb[2];
            m.x_kern[k]->to_act((const float *) row + c0*QK8_0, m.x_act[k] + i*act_stride(x->ne[0]) + c0, l*QK8_0);
        }
    }

    void take_ids(const product & p, int32_t * const ids[2]) const {
        for (int s = 0; s < p.n; s++) {
            const ggml_tensor * t = p.op[s]->src[2];
            for (int64_t i = 0; i < ns; i++) {
                const int32_t e = *(const int32_t *) ((const char *) t->data + i/U*t->nb[1] + i % U*t->nb[0]);
                GGML_ASSERT(e < p.op[s]->src[0]->ne[2]);
                ids[s][i] = std::max(e, -1);
            }
        }
    }

    // the slots by the experts of the first of np products, cut into units with the same experts in all of them
    int64_t sort(const product * p, int np, int32_t * const (*ids)[2], int32_t * first, int32_t * order, unit * units) const {
        const int32_t n0 = (int32_t) p->op[0]->src[0]->ne[2], n1 = p->n > 1 ? (int32_t) p->op[1]->src[0]->ne[2] : 0;
        auto key = [&](int64_t i) {
            return ids[0][0][i] >= 0 ? 1 + ids[0][0][i] : n1 > 0 && ids[0][1][i] >= 0 ? 1 + n0 + ids[0][1][i] : 0;
        };
        // first[k]: the number of slots with a key below k, then the place of the next one with the key k
        memset(first, 0, (n0 + n1 + 2)*sizeof(int32_t));
        for (int64_t i = 0; i < ns; i++) {
            first[key(i) + 1]++;
        }
        for (int32_t k = 0; k <= n0 + n1; k++) {
            first[k + 1] += first[k];
        }
        for (int64_t i = 0; i < ns; i++) {
            order[first[key(i)]++] = (int32_t) i;
        }
        auto same = [&](int32_t a, int32_t b) {
            bool s = true;
            for (int q = 0; q < np; q++) {
                for (int j = 0; j < p[q].n; j++) {
                    s = s && ids[q][j][a] == ids[q][j][b];
                }
            }
            return s;
        };
        int64_t n = 0, cost = 0;
        for (int64_t i = 0, j; i < ns; i = j) {
            for (j = i + 1; j < ns && j < i + UNIT && same(order[i], order[j]); j++) {}
            units[n++] = { (int32_t) i, (int32_t) (j - i), cost };
            cost += j - i + READ_COST;
        }
        units[n] = { (int32_t) ns, 0, cost };
        return n;
    }

    // rows r0 .. r0 + n - 1 of cnt outputs of expert e: times the scale of the weights, as ggml_compute_forward_mul_mat_id_scale
    static void scale_rows(const ggml_tensor * op, bool added, int64_t e, int64_t r0, int64_t n, int cnt, float * const * out) {
        const ggml_tensor * scale = op->src[3];
        if (scale == nullptr) {
            return;
        }
        const int64_t n_as = op->src[0]->ne[2];
        const bool    rows = scale->ne[0] == op->ne[0] && scale->ne[1] == n_as;
        const float * v    = (const float *) scale->data;
        if (rows) {
            v = (const float *) ((const char *) v + e*scale->nb[1]) + r0;
        } else if (ggml_nelements(scale) == n_as) {
            v += e;
        }
        for (int j = 0; j < cnt; j++) {
            float * GGML_RESTRICT o = out[j];
            if (rows) {
                for (int64_t i = 0; i < n; i++) {
                    o[i] *= v[i];
                }
            } else {
                const float f = *v;
                for (int64_t i = 0; i < n; i++) {
                    o[i] *= f;
                }
            }
            if (added) {
                // the other stack's row of zeros: -0.0 becomes 0.0
                for (int64_t i = 0; i < n; i++) {
                    o[i] += 0.0f;
                }
            }
        }
    }

    // np products for the same units
    struct side {
        const product         * p;
        int                     np;
        int32_t * const      (* ids)[2];
        const int32_t         * order;
        const unit            * units;
        const act_chunk       * act[2][2];
        bool                    by_slot;    // the outputs' rows are in the order of the slots, else of the units
    };

    // Groups g0 .. g1 - 1 of the products for units u0 .. u1 - 1, one product's outputs after the other's in out. All threads
    // together: the cells (unit, product, group) are one line, of which each has an equal share by their costs
    void products(const side & a, shares & work, int nth, int64_t u0, int64_t u1, int64_t g0, int64_t g1, float * out, float * own) const {
        const unit  * u = a.units;
        const int64_t G = g1 - g0, R = G*ROWS, cells = a.np*G, first = u[u0].first, n_rows = a.by_slot ? ns : u[u1].first - first;
        const int64_t total = (u[u1].cost - u[u0].cost)*cells;
        auto start = [&](int64_t k) { return (u[k].cost - u[u0].cost)*cells; };
        // the cells of unit k that end by c, to the nearest one
        auto cut = [&](int64_t c, int64_t k) {
            const int64_t each = u[k].cnt + READ_COST;
            return std::min(cells, std::max<int64_t>(0, (c - start(k) + each/2)/each));
        };
        auto expert = [&](int64_t k, int q, int s) { return a.ids[q][s][a.order[u[k].first]]; };
        // the weights of cell r of unit k; of the next unit's first cell if unit k ends there
        auto weights_at = [&](int64_t k, int64_t r) -> const uint8_t * {
            if (r == cells) {
                k++;
                r = 0;
            }
            const int q = (int) (r/G);
            for (int s = 0; k < u1 && s < a.p[q].n; s++) {
                if (expert(k, q, s) >= 0) {
                    return a.p[q].kern(s)->group_at(a.p[q].op[s]->src[0], expert(k, q, s), g0 + r % G);
                }
            }
            return nullptr;
        };
        const act_chunk * act[UNIT];
        float           * to[UNIT], * tmp[UNIT];
        // The pieces of a share: some tens of microseconds each (2^24 multiply-adds, with the reading of the weights), 16 at least
        // and 64 at most. A thread goes from one to the next as if the share were not cut: it has asked for the weights there
        const int64_t mul_adds = total/nth*ROWS*a.p[0].op[0]->src[0]->ne[0];
        const int     pieces   = (int) std::min<int64_t>(64, std::max<int64_t>(16, mul_adds >> 24));
        for (shares::piece pc; (pc = work.next(pieces)).t >= 0; ) {
            const int64_t s0 = total*pc.t/nth, s1 = total*(pc.t + 1)/nth;
            const int64_t c0 = s0 + (s1 - s0)*pc.i/pc.n, c1 = s0 + (s1 - s0)*(pc.i + 1)/pc.n;
            // the first unit that ends after c0
            int64_t k = u0;
            for (int64_t hi = u1; k < hi; ) {
                const int64_t mid = (k + hi)/2;
                if (start(mid + 1) > c0) {
                    hi = mid;
                } else {
                    k = mid + 1;
                }
            }
            for (; k < u1 && start(k) < c1; k++) {
                const int64_t   r0 = cut(c0, k), r1 = cut(c1, k);
                const int32_t * sl = a.order + u[k].first;
                const int       n  = u[k].cnt;
                for (int q = (int) (r0/G); q < a.np && q*G < r1; q++) {
                    const int64_t b = std::max<int64_t>(0, r0 - q*G), e = std::min(G, r1 - q*G);
                    const product & p = a.p[q];
                    for (int j = 0; j < n; j++) {
                        to[j] = out + (q*n_rows + (a.by_slot ? sl[j] : u[k].first - first + j))*R + b*ROWS;
                    }
                    // what it reads next: in this piece, or in the next one of its own share
                    const int64_t   after = q*G + e;
                    const bool      more  = after < r1 || (after == cells && k + 1 < u1 && start(k + 1) < c1) || work.goes_on(pc);
                    const uint8_t * then  = more ? weights_at(k, after) : nullptr;
                    int stacks = 0;
                    for (int s = 0; s < p.n; s++) {
                        const int32_t x = expert(k, q, s);
                        if (x < 0) {
                            continue;
                        }
                        const ggml_tensor * op = p.op[s];
                        const int64_t stride = act_stride(op->src[1]->ne[0]), ne11 = op->src[1]->ne[1];
                        for (int j = 0; j < n; j++) {
                            act[j] = a.act[q][s] + (sl[j]/U*ne11 + sl[j] % U % ne11)*stride;
                        }
                        if (stacks++ == 0) {
                            p.kern(s)->dot(op->src[0], x, g0 + b, g0 + e, n, act, to, then);
                            scale_rows(op, p.n > 1, x, (g0 + b)*ROWS, (e - b)*ROWS, n, to);
                            continue;
                        }
                        // an expert in both stacks: the sum of the two
                        for (int64_t g = b; g < e; g++) {
                            for (int j = 0; j < n; j++) {
                                tmp[j] = own + j*ROWS;
                            }
                            p.kern(s)->dot(op->src[0], x, g0 + g, g0 + g + 1, n, act, tmp, nullptr);
                            scale_rows(op, false, x, (g0 + g)*ROWS, ROWS, n, tmp);
                            for (int j = 0; j < n; j++) {
                                for (int i = 0; i < ROWS; i++) {
                                    to[j][(g - b)*ROWS + i] += tmp[j][i];
                                }
                            }
                        }
                    }
                    if (stacks == 0) {
                        // slots that are skipped
                        for (int j = 0; j < n; j++) {
                            memset(to[j], 0, (e - b)*ROWS*sizeof(float));
                        }
                    }
                }
            }
        }
    }

  public:
    expert_block(const ggml_cgraph * cgraph, int node_n) { n_nodes = match(cgraph, node_n); }

    size_t work_size(int nth) const { return n_nodes > 0 ? place(nth, nullptr).size + 64 : 0; }

    // the number of nodes after the first that are done
    int compute(ggml_compute_params * params, ggml_cpu_forward_t forward) const {
        const int ith = params->ith, nth = params->nth;
        if (n_nodes == 0) {
            return 0;
        }
        const memory m = place(nth, params->wdata);
        if (m.size > params->wsize) {
            return 0;
        }
        ggml_compute_params one = *params;
        one.wdata = m.out;
        one.wsize = m.out_size;

        // The inputs and the ids of up and gate, and the other nodes, in the graph's order: a node may write where an earlier
        // one has read
        bool read  = false; // since the last barrier: inputs or ids
        int  wrote = 0;     // and nodes computed: 1 by the first thread, 2 by all
        auto sync = [&]() {
            ggml_barrier(params->threadpool);
            read  = false;
            wrote = 0;
        };
        for (int i = 0, n = 0; i < n_seq; i++) {
            if (seq[i] < 0) {
                const int p = -1 - seq[i];
                if (wrote > 0) {
                    sync();
                }
                for (int s = 0; s < front[p].n; s++) {
                    if (m.x_of[p][s] == n) {
                        convert(m, n++, ith, nth);
                    }
                }
                if (ith == 0) {
                    take_ids(front[p], m.ids[p]);
                }
                read = true;
                continue;
            }
            ggml_tensor * t = const_cast<ggml_tensor *>(other[seq[i]]);
            const bool all = ggml_nelements(t) >= 1024;
            if (read || wrote == 2 || (wrote == 1 && all)) {
                sync();
            }
            one.ith = all ? ith : 0;
            one.nth = all ? nth : 1;
            if (all || ith == 0) {
                forward(&one, t);
            }
            wrote = all ? 2 : 1;
        }

        // The slots by expert, down's by another thread if there are many. What the first thread has computed alone, only that
        // one reads: down's ids are as many as the slots
        const int second = ns >= 1024 ? 1 % nth : 0;
        if (wrote == 2) {
            sync();
        }
        if (ith == 0) {
            m.n_units[0] = sort(front, n_front, m.ids, m.first[0], m.order[0], m.units[0]);
            for (int64_t i = 0; i < ns; i++) {
                m.w[i] = *(const float *) ((const char *) weights->data + i % U*weights->nb[1] + i/U*weights->nb[2]);
            }
        }
        if (ith == second) {
            take_ids(down, m.ids[2]);
            m.n_units[1] = sort(&down, 1, m.ids + 2, m.first[1], m.order[1], m.units[1]);
            int64_t both = 0;
            for (int64_t i = 0; down.n > 1 && i < ns; i++) {
                both += m.ids[2][0][i] >= 0 && m.ids[2][1][i] >= 0;
            }
            *m.n_both = both;
        }
        // a thread's part of a layer is long: every share is open
        shares work(params, m.work, true);
        sync();

        float * own = m.own + ith*m.own_size;
        one.ith   = 0;
        one.nth   = 1;
        one.wdata = nullptr;
        one.wsize = 0;

        // up, gate and the activation
        {
            side a = { front, n_front, m.ids, m.order[0], m.units[0], {}, false };
            for (int p = 0; p < n_front; p++) {
                for (int s = 0; s < front[p].n; s++) {
                    a.act[p][s] = m.x_act[m.x_of[p][s]];
                }
            }
            // the inner nodes for some rows
            ggml_tensor rows[MAX_INNER];
            for (int k = 0; k < n_inner; k++) {
                rows[k] = *inner[k].t;
                for (int s = 0; s < 2; s++) {
                    if (inner[k].src[s] >= 0) {
                        rows[k].src[s] = &rows[inner[k].src[s]];
                    }
                }
            }
            const int64_t n_units = m.n_units[0];
            for (int64_t u0 = 0, u1; u0 < n_units; u0 = u1) {
                const int64_t i0 = a.units[u0].first;
                for (u1 = u0 + 1; u1 < n_units && a.units[u1 + 1].first - i0 <= m.slots; u1++) {}
                const int64_t n = a.units[u1].first - i0;
                products(a, work, nth, u0, u1, 0, F/ROWS, m.out, own);
                ggml_barrier(params->threadpool);
                for (int64_t i = n*ith/nth, i1 = n*(ith + 1)/nth, l; i < i1; i += l) {
                    l = std::min(m.rows, i1 - i);
                    for (int k = 0; k < n_inner; k++) {
                        const inner_node & in = inner[k];
                        ggml_tensor & t = rows[k];
                        t.ne[1] = l*F/t.ne[0];
                        t.ne[2] = t.ne[3] = 1;
                        t.nb[2] = t.nb[3] = t.ne[1]*t.nb[1];
                        t.data  = in.place < 0 ? m.out + ((-1 - in.place)*n + i)*F : own + in.place*m.rows*F;
                        if (in.front < 0 && t.op != GGML_OP_RESHAPE) {
                            forward(&one, &t);
                        }
                    }
                    for (int64_t j = 0; j < l; j++) {
                        const int64_t slot = a.order[i0 + i + j];
                        const float * y    = (const float *) rows[x_down].data + j*F;
                        if (*m.n_both > 0) {
                            memcpy((float *) inner[x_down].t->data + slot*F, y, F*sizeof(float));
                            continue;
                        }
                        for (int s = 0; s < down.n; s++) {
                            if (m.ids[2][s][slot] >= 0) {
                                down.kern(s)->to_act(y, m.act + slot*act_stride(F), F);
                            }
                        }
                    }
                }
                if (u1 < n_units || *m.n_both == 0) {
                    work.renew();
                    ggml_barrier(params->threadpool);
                }
            }
            if (*m.n_both > 0) {
                // the sum of two experts for a slot: the nodes from down's product on, one by one
                return n_before;
            }
        }

        // down and the weighted sums
        const side a = { &down, 1, m.ids + 2, m.order[1], m.units[1], { { m.act, m.act } }, true };
        const int64_t ng = D/ROWS, n_round = (ng + m.groups - 1)/m.groups;
        for (int64_t r = 0; r < n_round; r++) {
            const int64_t g0 = ng*r/n_round, g1 = ng*(r + 1)/n_round, R = (g1 - g0)*ROWS;
            products(a, work, nth, 0, m.n_units[1], g0, g1, m.out, own);
            ggml_barrier(params->threadpool);
            // the tokens' rows in pieces that are not divided
            const int64_t P = 64, np = (R + P - 1)/P;
            for (int64_t i = T*np*ith/nth, i1 = T*np*(ith + 1)/nth, l; i < i1; i += l) {
                const int64_t t = i/np, p0 = i % np;
                l = std::min(np - p0, i1 - i);
                ggml_vec_expert_sum_f32(std::min(R, (p0 + l)*P) - p0*P, U, (float *) ((char *) sum->data + t*sum->nb[1]) + g0*ROWS + p0*P,
                                        (const char *) (m.out + t*U*R + p0*P), R*sizeof(float), (const char *) (m.w + t*U), sizeof(float));
            }
            if (r + 1 < n_round) {
                work.renew();
                ggml_barrier(params->threadpool);
            }
        }
        return n_nodes;
    }
};

size_t expert_traits::fused_size(int n_threads, const struct ggml_cgraph * cgraph, int node_n) {
    return expert_block(cgraph, node_n).work_size(n_threads);
}

int expert_traits::fused_compute(ggml_compute_params * params, const struct ggml_cgraph * cgraph, int node_n, ggml_cpu_forward_t forward) {
    return expert_block(cgraph, node_n).compute(params, forward);
}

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

// a U27_1 that the layout fits is repacked into U27_2's groups (82 bytes a block of 128 instead of 80): a weight in two
// dimensions, or a stack of matrices of whole groups (three dimensions: an expert stack, a weight in groups). Decided
// by the tensor a view comes from, the one allocated
static bool u27_1_is_grown(const struct ggml_tensor * cur) {
    const struct ggml_tensor * t = cur->view_src != nullptr ? cur->view_src : cur;
    return t->type == GGML_TYPE_U27_1 && t->ne[3] == 1 && t->ne[0] % SUB == 0 && (t->ne[2] == 1 || t->ne[1] % ROWS == 0);
}

}  // namespace ggml::cpu::repack_fork

size_t ggml_repack_fork_alloc_size(const struct ggml_tensor * t) {
    using namespace ggml::cpu::repack_fork;
    // a 2-D weight of these types: its rows padded to a multiple of 16 (the last group's zero rows), and a U27_1 grown,
    // in two dimensions or as a stack (whose matrices are whole groups)
    if (t->view_src == nullptr && fork_repack_type(t->type) && t->ne[0] % SUB == 0 && t->ne[3] == 1 &&
            (t->ne[2] == 1 || u27_1_is_grown(t))) {
        const size_t rows = (size_t) ((t->ne[1] + ROWS - 1)/ROWS*ROWS)*t->ne[2];
        const size_t row  = u27_1_is_grown(t) ? (size_t) (t->ne[0]/SUB)*sizeof(block_u27_2) : ggml_row_size(t->type, t->ne[0]);
        return rows*row;
    }
    return ggml_nbytes(t);
}

bool ggml_repack_fork_mul_mat_stack(const struct ggml_tensor * op) {
    using namespace ggml::cpu::repack_fork;
    const struct ggml_tensor * w = op->src[0];
    const struct ggml_tensor * b = op->src[1];
    // what forward_mul_mat asserts of the two
    return fork_repack_type(w->type) && ggml_n_dims(w) == 3 && b->ne[3] == 1 && b->ne[2] % w->ne[2] == 0;
}

const ggml::cpu::tensor_traits * ggml_repack_fork_get_traits(const struct ggml_tensor * cur) {
    using namespace ggml::cpu::repack_fork;
    static const tensor_traits<1, SC_GRID>  t3_2(GGML_TYPE_T3_2);
    static const tensor_traits<1, SC_F16X2> t3_3(GGML_TYPE_T3_3);
    static const tensor_traits<3, SC_F16>   u27_1(GGML_TYPE_U27_1);
    static const tensor_traits<4, SC_F16>   u81_1(GGML_TYPE_U81_1);
    static const tensor_traits<U5, SC_F16>  u27_2(GGML_TYPE_U27_2);
    // a U27_1 in two dimensions or a stack of whole groups, in U27_2's groups: about 3 times faster to decode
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
    // a grown U27_1 has no rows nb[1] apart: a view of it only from its first row, in two dimensions or with the
    // matrices of the stack it comes from (the same nb[2]: matrix_bytes steps by the groups it spans)
    const bool u27_1_grown = u27_1_is_grown(cur);
    if (cur->view_src != nullptr && u27_1_grown &&
            (cur->view_offs != 0 || cur->ne[3] != 1 || (cur->ne[2] != 1 && cur->nb[2] != cur->view_src->nb[2]))) {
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

bool ggml_repack_fork_mul_mat_stack(const struct ggml_tensor * op) {
    GGML_UNUSED(op);
    return false;
}

const ggml::cpu::tensor_traits * ggml_repack_fork_get_traits(const struct ggml_tensor * cur) {
    GGML_UNUSED(cur);
    return nullptr;
}

#endif
