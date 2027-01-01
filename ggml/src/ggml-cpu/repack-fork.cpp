// fork: CPU_REPACK for the base-3 types T3_1, T3_2, T3_3, T3_4, T3_7, U9_1, U9_2, U27_1 and U81_1, the five-level P5_1, P5_2
// and P5_4 and the 5-bit U27_2.
//
// Layout. Rows are taken 16 at a time. A 16-row group holds, for each 128-weight sub-block of its rows in order, the
// 16 rows' scales (T3_2: the grid codes k, 16 bytes; T3_1, U9_1, U27_1, U81_1: the fp16 d, 32 bytes; T3_3: the fp16 d[0] of the
// 16 rows, then their d[1], 64 bytes), then each base-3 part of the sub-block (T3: one; U9_1: a, b; U27_1: a, b, c; U81_1: a, b, c, e;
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
// P5_2 is P5_1 with two scales, of weights 0..63 and 64..127 (64 scale bytes, as T3_3's). P5_4 and T3_7 are repacked as
// P5_2 and T3_3 (see t3_7_sub).
// On Arm a P5_1, P5_2 or P5_4 of whole groups is stored as numbers of two digits instead, 5 bits each (V5 below), and a type of
// one base-3 part as numbers of three digits (V3), one of two parts as numbers of two (V9).
// A U81_1 of whole groups is stored with whole codes instead, after its 32 scale bytes: as bytes on Arm (Q8 below), with 7 bits
// on x86 (U7).
// A group is 16 times the bytes of a row and every row keeps its scale and codes, so the tensor keeps its size and
// strides (an expert of a 3-d tensor starts where it did). The types that grow have longer rows: see is_grown.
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
// aarch64 with SME2 (Apple M4, Arm C1): from SME_MIN columns, one thread takes groups through the SME unit's fp32 outer
// products (group_dot_sme: the group and the columns as floats, weight by weight) while the others take groups in the NEON
// digit form, from a shared counter. The SME sums are the same terms in fp32. With more threads than fast cores the unit is left
// out: see sme_threads.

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
#include "expert-memory.h"

#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <thread>
#include <type_traits>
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
#elif (defined(__x86_64__) || defined(_M_X64)) && (defined(__SSE4_1__) || defined(__AVX__) || defined(GGML_SSE42))
// the AVX2 section with two vectors of 128 bits in place of each of 256 (GGML_SSE42: CMake's word for SSE4.2, which Microsoft's
// compiler does not define itself)
#define GGML_FORK_REPACK 1
#define GGML_FORK_REPACK_AVX2 1
#define GGML_FORK_REPACK_SSE 1
#include "repack-fork-sse.h"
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
#if defined(__ARM_FEATURE_SME2)
// and the SME unit (Apple M4 and later, Arm C1): fp32 outer products for the prompt's many columns. Processors with SME but
// without SME2 (Qualcomm's Oryon 3) take the NEON kernels: nobody has timed the unit there
#define GGML_FORK_REPACK_SME 1
#include <arm_sme.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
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
// Weights 24 .. 31 of a P5 chunk. In a group: as pairs, whose bits lie in the A and B bytes and in masks. In a copy of plain rows for
// one column, which is read once, behind the sub-block: the pairs' upper bits as bytes (P5_1), or the codes themselves (P5_4)
enum p5_form { P5_MASKS = 0, P5_PAIRS = 1, P5_CODES = 2 };
static constexpr p5_form copy_form(ggml_type type)   { return type == GGML_TYPE_P5_1 ? P5_PAIRS : type == GGML_TYPE_P5_4 ? P5_CODES : P5_MASKS; }
static constexpr size_t  copy_extra(ggml_type type)  { return (size_t) copy_form(type)*4*64; }  // bytes behind each sub-block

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

// Two of upstream's types: their blocks are 32 weights with a scale of their own, so a sub-block is four of them and
// starts with 128 scale bytes, the fp16 d of the 16 rows for chunk 0, then for chunks 1, 2 and 3 (SC_F16X4). A row whose length is
// no multiple of 128 is filled up with weights of zero.
// Q5_0 is NPARTS Q5: its fields 0 .. 31, for the weights (field - 16) d, lie as U5's codes do.
// Q8_0 is NPARTS Q8: for each chunk 8 x 64 bytes, code vector q with row r at 4r: row r's weights 32c + 4q .. 4q + 3. Plus 128 for
// vpdpbusd, which takes the weights as unsigned bytes; as they are for vpmaddubsw, which would saturate with them.
// NEON has the same bytes in the order its tile reads them, so that nothing is left to decode: quad_codes, or pair_codes where
// the tile multiplies matrices.
static constexpr int Q5            = 6;
static constexpr int Q8            = 8;
static constexpr int Q8_CHUNK      = 8*64;
static constexpr int Q8_PART_BYTES = 4*Q8_CHUNK;
#if defined(GGML_FORK_REPACK_NEON) || (defined(GGML_FORK_REPACK_AVX2) && !defined(__AVXVNNI__))
static constexpr int Q8_OFFSET     = 0;
#else
static constexpr int Q8_OFFSET     = 128;
#endif

// U7 is U81_1 on x86: its codes 0 .. 80 with 7 bits. For each chunk 7 x 64 bytes: byte j of vector q = 0 .. 6 is code j of code
// vector q, and its bit 7 is bit q of code j of vector 7. A row's 128 weights take 114 bytes, its four base-3 parts 108, whole bytes 130.
static constexpr int U7            = 7;
static constexpr int U7_CHUNK      = 7*64;
static constexpr int U7_PART_BYTES = 4*U7_CHUNK;

// V5 is P5 on Arm: every 8 weights of a row that four bytes of a code vector hold, as the numbers N = 5 d + e of their digits d, e
// (codes plus 2), 0 .. 24, of 5 bits. For each chunk c (V5_CHUNK bytes), with j = 4r + i for weights 32c + 4n + i of row r:
//   64 bytes  byte j: bits 0 .. 4 N0 (n = 0, 1), bits 5 .. 7 the upper three bits of N3 (n = 6, 7)
//   64 bytes  byte j: bits 0 .. 4 N1 (n = 2, 3), bit 5 the top bit of N2 (n = 4, 5), bits 6, 7 the lower two of N3
//   32 bytes  the lower four bits of N2 as nibbles: byte j holds that of j, and of j + 32 in its high half
// A row's 128 weights take 40 bytes and the scales, P5's 38.
static constexpr int V5            = 9;
static constexpr int V5_CHUNK      = 160;
static constexpr int V5_PART_BYTES = 4*V5_CHUNK;

// V3 is a type of one base-3 part on Arm: the 8 weights of a row's chunk that lie 4 apart, as two numbers 9 d + 3 e + f of three
// digits (codes plus 1), 0 .. 26, and one 3 d + e of two, 0 .. 8. For each chunk c (V3_CHUNK bytes), with j = 4r + i for weights
// 32c + 4n + i of row r:
//   64 bytes  byte j: bits 0 .. 4 N0 (n = 0, 1, 2), bits 5 .. 7 the upper three bits of N1 (n = 3, 4, 5)
//   32 bytes  N2 (n = 6, 7) as nibbles: byte j holds that of j, and of j + 32 in its high half
//   16 bytes  the lower two bits of N1: byte j % 16 holds those of j in its bits 2 (j / 16) and 2 (j / 16) + 1
// A row's 128 weights take 28 bytes and the scales, one part 26.
static constexpr int V3            = 10;
static constexpr int V3_CHUNK      = 112;
static constexpr int V3_PART_BYTES = 4*V3_CHUNK;

// V9 is a type of two base-3 parts on Arm: every 8 weights of a row's chunk that lie 4 apart, as four numbers N = 9 d + e of their codes
// d, e (plus 4), 0 .. 80, of 7 bits. For each chunk c (V9_CHUNK bytes), with j = 4r + i for weights 32c + 4n + i of row r:
//   3 x 64 bytes  byte j of the m-th: bits 0 .. 6 Nm (n = 2m, 2m + 1), bit 7 bit 4 + m of N3 (n = 6, 7)
//   32 bytes      the lower four bits of N3 as nibbles: byte j holds that of j, and of j + 32 in its high half
// A row's 128 weights take 56 bytes and the scale, two parts 52.
static constexpr int V9            = 11;
static constexpr int V9_CHUNK      = 224;
static constexpr int V9_PART_BYTES = 4*V9_CHUNK;

static constexpr size_t part_bytes(int nparts) {
    return nparts == V9 ? V9_PART_BYTES : nparts == V3 ? V3_PART_BYTES : nparts == V5 ? V5_PART_BYTES : nparts == U7 ? U7_PART_BYTES : nparts == P5 ? P5_PART_BYTES : nparts == U5 || nparts == Q5 ? U5_PART_BYTES : nparts == Q8 ? Q8_PART_BYTES : nparts*PART_BYTES;
}

// bytes after a sub-block's parts that keep the plain stride: U81_1's two pad bytes a row (108 bytes a block)
static constexpr size_t pad_bytes(int nparts) {
    return nparts == 4 ? 2*ROWS : 0;
}

// code = digit sum - offset: T3 -1..1, U9 -4..4, U27 -13..13, U81 -40..40, P5 -2..2
static constexpr int code_offset(int nparts) {
    return nparts == P5 || nparts == V5 ? 2 : nparts == 1 || nparts == V3 ? 1 : nparts == 2 || nparts == V9 ? 4 : nparts == 3 || nparts == U5 ? 13 : nparts == Q5 ? 16 : nparts == Q8 ? Q8_OFFSET : 40;
}

// the multiplier of base-3 part p of an NPARTS-part code: 3^(NPARTS - 1 - p) (part a is the most significant)
static constexpr int part_mult(int nparts, int p) {
    return p >= nparts ? 0 : p == nparts - 1 ? 1 : 3*part_mult(nparts, p + 1);
}
static_assert(part_mult(4, 0) == 27 && part_mult(4, 3) == 1 && part_mult(3, 0) == 9 && part_mult(1, 0) == 1, "part_mult");

// the scales of a sub-block: a grid code k (T3_2), an fp16 d (U27_1), two fp16, of weights 0..63 and 64..127 (T3_3), or four, of 32
// weights each (Q5_0, Q8_0)
enum scale_kind { SC_GRID = 0, SC_F16 = 1, SC_F16X2 = 2, SC_F16X4 = 3 };

static constexpr size_t scale_bytes(int sc) {
    return sc == SC_GRID ? ROWS : sc == SC_F16 ? 2*ROWS : sc == SC_F16X2 ? 4*ROWS : 8*ROWS;
}

// An integer sum that starts at the bits of the float 2^23 + 2^22 is, read as a float, that number plus the sum, exactly
// for a sum under 2^22 in size: a subtraction converts it.
static constexpr int32_t SUM_BIAS_BITS = 0x4B400000;
[[maybe_unused]] static constexpr float SUM_BIAS = 12582912.0f;

// the offset of a weight's code inside the start of a chunk's sum: what the many-column tiles of this build subtract
static constexpr int start_offset(int nparts) {
#if defined(GGML_FORK_REPACK_NEON)
    // NEON takes a 5-bit code u as the signed byte u - 16 (decode_sub_u5s_neon)
    if (nparts == U5 || nparts == Q5) {
        return code_offset(nparts) - 16;
    }
#endif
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

// the activations of K weights for a product with a type of kind NPARTS. NUMBERS: weights 24 .. 31 of a chunk in the order of
// p5_4_numbers
template <int NPARTS, bool NUMBERS = false>
static void act_row(const float * x, act_chunk * a, int64_t K) {
    constexpr bool natural = NPARTS == P5 || NPARTS == V5 || NPARTS == V3 || NPARTS == V9 || NPARTS == U5 || NPARTS == U7 || NPARTS == Q5 || NPARTS == Q8;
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
    // NEON: the same steps
    static const uint8_t k_order[2][16] = {
        { 0, 1, 2, 3, 4, 8, 5, 9, 6, 10, 7, 11, 12, 13, 14, 15 }, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 9, 11, 13, 15 },
    };
    const uint8x16_t order = vld1q_u8(k_order[NUMBERS]);
    const int8x16_t  ones  = vdupq_n_s8(1);
    constexpr int NB = 16;
    block_q8_0 b[NB];
    for (int64_t g0 = 0; g0 < K/QK8_0; g0 += NB) {
        const int nb = (int) std::min<int64_t>(NB, K/QK8_0 - g0);
        quantize_row_q8_0(x + g0*QK8_0, b, nb*QK8_0);
        for (int g = 0; g < nb; g++) {
            act_chunk & c = a[g0 + g];
            const int8x16_t y0 = vld1q_s8(b[g].qs), y1 = vld1q_s8(b[g].qs + 16);
            vst1q_s8((int8_t *) c.y4, y0);
            vst1q_s8((int8_t *) (c.y4 + 4), natural && !NUMBERS ? y1 : vqtbl1q_s8(y1, order));
            c.ysum = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), y0, ones), y1, ones));
            c.d    = GGML_CPU_FP16_TO_FP32(b[g].d);
            vst1q_s32(c.start, vdupq_n_s32(SUM_BIAS_BITS - start_offset(NPARTS)*c.ysum));
        }
    }
#endif
}

// ----------------------------------------------------------------------------------------------------------------------
// the source layout of a sub-block

// act_chunks from one column's activations to the next: one more than the chunks of its sub-blocks. Rows of K = 2048 would be 4096 bytes
// apart and a column block's chunks would all land in the same L1 sets (64 lines on 8 or 12 ways); an odd number of
// lines apart, they spread over all of them.
static constexpr int64_t act_stride(int64_t K) {
    return (K + SUB - 1)/SUB*4 + 1;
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
        case GGML_TYPE_T3_4: {
            const uint8_t * blk = row + (s/2)*sizeof(block_t3_4);
            const int j = (int) (s % 2);
            o.scale = blk + offsetof(block_t3_4, k) + j;
            o.qh[0] = blk + offsetof(block_t3_4, qh) + 2*j;
            o.qs[0] = blk + offsetof(block_t3_4, qs) + 24*j;
        } break;
        case GGML_TYPE_U9_2: {
            const uint8_t * blk = row + (s/2)*sizeof(block_u9_2);
            const int j = (int) (s % 2);
            const uint8_t * sub = blk + offsetof(block_u9_2, s) + j*sizeof(block_u9_2_sub);
            o.scale = blk + offsetof(block_u9_2, k) + j;
            o.qh[0] = sub + offsetof(block_u9_2_sub, qha);
            o.qs[0] = sub + offsetof(block_u9_2_sub, qsa);
            o.qh[1] = sub + offsetof(block_u9_2_sub, qhb);
            o.qs[1] = sub + offsetof(block_u9_2_sub, qsb);
        } break;
        case GGML_TYPE_P5_1: {
            const uint8_t * blk = row + s*sizeof(block_p5_1);
            o.scale = blk + offsetof(block_p5_1, d);
            o.qs[0] = blk + offsetof(block_p5_1, qs);
        } break;
        case GGML_TYPE_P5_2: {
            const uint8_t * blk = row + s*sizeof(block_p5_2);
            o.scale = blk + offsetof(block_p5_2, d);
            o.qs[0] = blk + offsetof(block_p5_2, qs);
        } break;
        case GGML_TYPE_T3_1: {
            const uint8_t * blk = row + s*sizeof(block_t3_1);
            o.scale = blk + offsetof(block_t3_1, d);
            o.qh[0] = blk + offsetof(block_t3_1, qh);
            o.qs[0] = blk + offsetof(block_t3_1, qs);
        } break;
        case GGML_TYPE_U9_1: {
            const uint8_t * blk = row + s*sizeof(block_u9_1);
            o.scale = blk + offsetof(block_u9_1, d);
            o.qh[0] = blk + offsetof(block_u9_1, qha);
            o.qs[0] = blk + offsetof(block_u9_1, qsa);
            o.qh[1] = blk + offsetof(block_u9_1, qhb);
            o.qs[1] = blk + offsetof(block_u9_1, qsb);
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

// the room for a sub-block of a 640-weight block, written out as a block of 128
struct sub_room {
    block_p5_2 p5_2;
    block_t3_3 t3_3;
};
// get_sub for every type; o may point into room
static void get_sub_of(ggml_type type, const uint8_t * row, int64_t s, sub_room & room, sub_src & o);

// sub-block s of 16 rows of P5_1, P5_2 or P5_4 (the first at row0, rsz bytes each) into the P5 sub-block at sb
static void repack_p5_sub(ggml_type type, const uint8_t * row0, size_t rsz, int64_t s, uint8_t * sb) {
    const bool two = type != GGML_TYPE_P5_1;  // scales
    uint8_t * pd = sb + scale_bytes(two ? SC_F16X2 : SC_F16);
    uint64_t mask[3][4] = {};
    for (int r = 0; r < ROWS; r++) {
        sub_room room;
        sub_src ss;
        get_sub_of(type, row0 + r*rsz, s, room, ss);
        memcpy(sb + 2*r, ss.scale, 2);
        if (two) {
            memcpy(sb + 2*ROWS + 2*r, ss.scale + 2, 2);
        }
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

#if defined(GGML_FORK_REPACK_NEON)
// the same into the V5 sub-block at sb
static void repack_v5_sub(ggml_type type, const uint8_t * row0, size_t rsz, int64_t s, uint8_t * sb) {
    const bool two = type != GGML_TYPE_P5_1;  // scales
    uint8_t * pd = sb + scale_bytes(two ? SC_F16X2 : SC_F16);
    memset(pd, 0, V5_PART_BYTES);
    // the first count digits of the fraction f
    const auto digits = [](uint32_t f, int count, uint32_t * d) {
        for (int n = 0; n < count; n++) {
            d[n] = 5*f >> 8;
            f    = 5*f & 0xFF;
        }
    };
    for (int r = 0; r < ROWS; r++) {
        sub_room room;
        sub_src ss;
        get_sub_of(type, row0 + r*rsz, s, room, ss);
        memcpy(sb + 2*r, ss.scale, 2);
        if (two) {
            memcpy(sb + 2*ROWS + 2*r, ss.scale + 2, 2);
        }
        const uint8_t * qs = ss.qs[0];
        uint64_t h = 0;
        for (int i = 0; i < 6; i++) {
            h |= (uint64_t) qs[32 + i] << 8*i;
        }
        for (int c = 0; c < 4; c++) {
            for (int i = 0; i < 4; i++) {
                const uint32_t a = qs[8*c + i], b = qs[8*c + 4 + i];
                const uint32_t P = (a & 1) | (b & 1) << 1 | (uint32_t) (h >> (12*c + 3*i) & 7) << 2;
                uint32_t d[8], n[4];
                digits(a & 0xFE, 3, d);
                digits(b & 0xFE, 3, d + 3);
                digits(P << 3, 2, d + 6);
                for (int k = 0; k < 4; k++) {
                    n[k] = 5*d[2*k] + d[2*k + 1];
                }
                uint8_t * cd = pd + V5_CHUNK*c;
                const int j  = 4*r + i;
                cd[j]            = (uint8_t) (n[0] | n[3] >> 2 << 5);
                cd[64 + j]       = (uint8_t) (n[1] | n[2] >> 4 << 5 | (n[3] & 3) << 6);
                cd[128 + j % 32] = (uint8_t) (cd[128 + j % 32] | (n[2] & 15) << (j < 32 ? 0 : 4));
            }
        }
    }
}
#endif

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

// chunk c of 16 rows of U27_1 (NP 3): codes 9a + 3b + c, 0..26, from the block's three parts (qs[0..2], qh[0..2]: a, b, c;
// ggml-common.h: chunk c, weight 4i + k digit i of qs[4c + k] (i < 5), 20 + k / 24 + k digit k of qs[16 + 2c] /
// qs[17 + 2c], 28 / 29 their digit 4, 30 / 31 digits 2 (c % 2), 2 (c % 2) + 1 of qh[c / 2]). NP 4: those of U81_1, 0..80, from four
template <int NP>
static void base3_codes(const sub_src rows[ROWS], int c, u5_codes codes) {
    // digit n of a byte b is (x*3) >> 8 with x = b 3^n mod 256. x[p][i]: the x of weights 4q .. 4q + 3 in part p, for
    // q = 0 (the digits after them are q = 1 .. 4), 5, 6, 7
    uint16_t x[NP][4][4*ROWS];
    // a byte times this: the byte times 1, 3, 9, 27, a lane each
    const uint64_t pow3 = 1 | 3 << 16 | 9ull << 32 | 27ull << 48;
    for (int p = 0; p < NP; p++) {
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
        for (int p = 0; p < NP; p++) {
            uint16_t * xp = x[p][i];
            for (int j = 0; j < 4*ROWS; j++) {
                xp[j] = (uint16_t) ((xp[j] & 0xFF)*3);
                codes[q][j] = (uint16_t) ((p > 0 ? codes[q][j]*3 : 0) + (xp[j] >> 8));
            }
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
            base3_codes<3>(rows, c, codes);
        } else {
            u27_2_codes(rows, c, codes);
        }
        repack_u5_chunk(sb + scale_bytes(SC_F16) + U5_CHUNK*c, codes);
    }
}

#if defined(GGML_FORK_REPACK_NEON)
// where sub-block s of 16 rows of a base-3 type is, and its scales into the sub-block at sb; returns their bytes
static size_t repack_scales(const type_desc & td, const uint8_t * row0, size_t rsz, int64_t s, uint8_t * sb, sub_room room[ROWS], sub_src rows[ROWS]) {
    const size_t sc = scale_bytes(td.scale)/ROWS;  // a row's, in two bytes a scale, or the one byte of SC_GRID
    for (int r = 0; r < ROWS; r++) {
        get_sub_of(td.type, row0 + r*rsz, s, room[r], rows[r]);
        for (size_t i = 0; i < sc; i++) {
            sb[(i/2*ROWS + r)*(sc < 2 ? 1 : 2) + i % 2] = rows[r].scale[i];
        }
    }
    return sc*ROWS;
}

// sub-block s of 16 rows of a type of two base-3 parts into the V9 sub-block at sb
static void repack_v9_sub(const type_desc & td, const uint8_t * row0, size_t rsz, int64_t s, uint8_t * sb) {
    sub_room room[ROWS];
    sub_src  rows[ROWS];
    uint8_t * cd = sb + repack_scales(td, row0, rsz, s, sb, room, rows);
    memset(cd, 0, V9_PART_BYTES);
    for (int c = 0; c < 4; c++, cd += V9_CHUNK) {
        u5_codes d;
        base3_codes<2>(rows, c, d);
        for (int j = 0; j < 4*ROWS; j++) {
            const int n3 = 9*d[6][j] + d[7][j];
            for (int m = 0; m < 3; m++) {
                cd[64*m + j] = (uint8_t) ((9*d[2*m][j] + d[2*m + 1][j]) | (n3 >> (4 + m) & 1) << 7);
            }
            cd[192 + j % 32] = (uint8_t) (cd[192 + j % 32] | (n3 & 15) << (j < 32 ? 0 : 4));
        }
    }
}

// sub-block s of 16 rows of a type of one base-3 part into the V3 sub-block at sb
static void repack_v3_sub(const type_desc & td, const uint8_t * row0, size_t rsz, int64_t s, uint8_t * sb) {
    sub_room room[ROWS];
    sub_src  rows[ROWS];
    uint8_t * cd = sb + repack_scales(td, row0, rsz, s, sb, room, rows);
    memset(cd, 0, V3_PART_BYTES);
    for (int c = 0; c < 4; c++, cd += V3_CHUNK) {
        u5_codes d;
        base3_codes<1>(rows, c, d);
        for (int j = 0; j < 4*ROWS; j++) {
            const int n0 = 9*d[0][j] + 3*d[1][j] + d[2][j], n1 = 9*d[3][j] + 3*d[4][j] + d[5][j], n2 = 3*d[6][j] + d[7][j];
            cd[j]           = (uint8_t) (n0 | n1 >> 2 << 5);
            cd[64 + j % 32] = (uint8_t) (cd[64 + j % 32] | n2 << (j < 32 ? 0 : 4));
            cd[96 + j % 16] = (uint8_t) (cd[96 + j % 16] | (n1 & 3) << 2*(j/16));
        }
    }
}
#endif

// P5_4 and T3_7 have blocks of 640 weights. Sub-block s of a row (chunks 4j .. 4j + 3 of block s / 5, j = s % 5, scales d[2j],
// d[2j + 1]) is first written out as a block of P5_2 or T3_3 with the same codes and scales, and the row is repacked as one of
// those types. It gets a little longer: 42 bytes a 128 weights against 41.6, 30 against 29.6
static void t3_7_sub(const uint8_t * row, int64_t s, block_t3_3 & o) {
    const block_t3_7 * b = (const block_t3_7 *) (row + (s/5)*sizeof(block_t3_7));
    const int j = (int) (s % 5);
    o.d[0] = b->d[2*j];
    o.d[1] = b->d[2*j + 1];
    memcpy(o.qs,      b->qq + 16*j, 16);
    memcpy(o.qs + 16, b->qp + 8*j,  8);
    // weights 30, 31 of chunk c (trits m = 2 (4j + c) and m + 1 of qx, 5 a byte) to T3_3's qh: digits 2 (c % 2) and
    // 2 (c % 2) + 1 of qh[c / 2]
    for (int k = 0; k < 2; k++) {
        int t[4];
        for (int l = 0; l < 4; l++) {
            const int m = 2*(4*j + 2*k + l/2) + (l & 1);
            t[l] = trit_digit(b->qx[m/5], m % 5);
        }
        o.qh[k] = trit_enc4(t);
    }
}

static void p5_4_sub(const uint8_t * row, int64_t s, block_p5_2 & o) {
    const block_p5_4 * b = (const block_p5_4 *) (row + (s/5)*sizeof(block_p5_4));
    const int j = (int) (s % 5);
    o.d[0] = b->d[2*j];
    o.d[1] = b->d[2*j + 1];
    uint64_t h = 0;
    for (int c = 0; c < 4; c++) {
        const int cc = 4*j + c;
        const uint8_t * w = b->qs + 8*cc;
        // X: bit 0 of the chunk's 8 code bytes, then its 11 bits of qx; S's six digits are weights 24..29, P's two 30, 31
        uint32_t xb = 0;
        for (int k = 0; k < 8; k++) {
            xb |= (uint32_t) (w[k] & 1) << k;
        }
        const int bit = 11*cc;
        uint32_t hx = (uint32_t) b->qx[bit >> 3] | ((uint32_t) b->qx[(bit >> 3) + 1] << 8);
        if ((bit & 7) > 5) {
            hx |= (uint32_t) b->qx[(bit >> 3) + 2] << 16;
        }
        xb |= ((hx >> (bit & 7)) & 0x7FFu) << 8;
        int u[8];
        uint32_t f = xb & 0x3FFFu;
        for (int n = 0; n < 6; n++) {
            const uint32_t t = 5*f;
            u[n] = (int) (t >> 14);
            f = t & 0x3FFFu;
        }
        f = (xb >> 14) << 3;
        for (int n = 0; n < 2; n++) {
            const uint32_t t = 5*f;
            u[6 + n] = (int) (t >> 8);
            f = t & 0xFFu;
        }
        // P5_1's pairs: pair k holds weights 24 + k and 28 + k as P = ceil(32 p / 25), p = 5 u_a + u_b; its bits 0, 1
        // are bit 0 of A's and B's byte k, bits 2..4 those of the 48-bit field at 12c + 3k
        for (int k = 0; k < 4; k++) {
            const int P = (32*(5*u[k] + u[4 + k]) + 24)/25;
            o.qs[8*c + k]     = (uint8_t) ((w[k]     & 0xFE) | (P & 1));
            o.qs[8*c + 4 + k] = (uint8_t) ((w[4 + k] & 0xFE) | ((P >> 1) & 1));
            h |= (uint64_t) (P >> 2) << (12*c + 3*k);
        }
    }
    for (int k = 0; k < 6; k++) {
        o.qs[32 + k] = (uint8_t) (h >> (8*k));
    }
}

#if defined(GGML_FORK_REPACK_NEON)
// where a Q8 chunk has weights 4q .. 4q + 3 of row r: see quad_codes and pair_codes
static constexpr int q8_place(int q, int r) {
#if defined(GGML_FORK_REPACK_MMLA)
    return 16*(8*(q/2) + r/2) + 8*(r % 2) + 4*(q % 2);
#else
    return 16*(8*(q/2) + 2*(r/4) + q % 2) + 4*(r % 4);
#endif
}
static constexpr int U81_FORM = Q8;
#else
static constexpr int U81_FORM = U7;
#endif

// sub-block s of 16 rows of U81_1 (the first at row0, rsz bytes each) into the sub-block at sb whose codes need no decoding of digits:
// as bytes on Arm, with 7 bits on x86
static void repack_u81_sub(const uint8_t * row0, size_t rsz, int64_t s, uint8_t * sb) {
    sub_src rows[ROWS];
    for (int r = 0; r < ROWS; r++) {
        get_sub(GGML_TYPE_U81_1, row0 + r*rsz, s, rows[r]);
        memcpy(sb + 2*r, rows[r].scale, 2);
    }
    for (int c = 0; c < 4; c++) {
        uint8_t * cd = sb + scale_bytes(SC_F16) + part_bytes(U81_FORM)/4*c;
        u5_codes codes;
        base3_codes<4>(rows, c, codes);
#if defined(GGML_FORK_REPACK_NEON)
        for (int q = 0; q < 8; q++) {
            for (int j = 0; j < 4*ROWS; j++) {
                cd[q8_place(q, j/4) + j % 4] = (uint8_t) (codes[q][j] - code_offset(4));
            }
        }
#else
        for (int q = 0; q < 7; q++) {
            for (int j = 0; j < 4*ROWS; j++) {
                cd[64*q + j] = (uint8_t) (codes[q][j] | ((codes[7][j] >> q) & 1) << 7);
            }
        }
#endif
    }
}

// 16 rows of rsz bytes at row0, nsub sub-blocks each, into the group at grp by the vector code of the type; false: this build has
// none. The bytes are those of the code below
static bool pack_group(const type_desc & td, const uint8_t * row0, size_t rsz, int64_t nsub, uint8_t * grp);

// the same, whether there is vector code or not
static void repack_group(const type_desc & td, const uint8_t * row0, size_t rsz, int64_t nsub, uint8_t * grp) {
    if (pack_group(td, row0, rsz, nsub, grp)) {
        return;
    }
    const uint16_t * lut = qh_lut();
    const size_t sc_bytes = scale_bytes(td.scale);
    const size_t sb_bytes = sc_bytes + part_bytes(td.nparts) + pad_bytes(td.nparts);
    for (int64_t s = 0; s < nsub; s++) {
        uint8_t * sb = grp + s*sb_bytes;
        memset(sb + sc_bytes + part_bytes(td.nparts), 0, pad_bytes(td.nparts));
        if (td.nparts == P5) {
            repack_p5_sub(td.type, row0, rsz, s, sb);
            continue;
        }
#if defined(GGML_FORK_REPACK_NEON)
        if (td.nparts == V5) {
            repack_v5_sub(td.type, row0, rsz, s, sb);
            continue;
        }
        if (td.nparts == V3) {
            repack_v3_sub(td, row0, rsz, s, sb);
            continue;
        }
        if (td.nparts == V9) {
            repack_v9_sub(td, row0, rsz, s, sb);
            continue;
        }
#endif
        if (td.nparts == U5) {
            repack_u5_sub(td.type, row0, rsz, s, sb);
            continue;
        }
        if (td.nparts == U81_FORM) {
            repack_u81_sub(row0, rsz, s, sb);
            continue;
        }
        for (int r = 0; r < ROWS; r++) {
            sub_room room;
            sub_src ss;
            get_sub_of(td.type, row0 + r*rsz, s, room, ss);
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

static int repack_tensor(const type_desc & td, ggml_tensor * t, const void * data, size_t data_size) {
    GGML_ASSERT(data_size == ggml_nbytes(t));
    const int64_t K     = t->ne[0];
    const int64_t nrows = ggml_nrows(t);
    const int64_t nsub  = (K + SUB - 1)/SUB;
    const size_t  rsz   = ggml_row_size(t->type, K);
    const size_t  sb_bytes = scale_bytes(td.scale) + part_bytes(td.nparts) + pad_bytes(td.nparts);
    // the repacked row: the source row, or more when the layout grows (is_grown: ggml_repack_fork_alloc_size gave the
    // tensor the room)
    const size_t  rsz_dst = (size_t) nsub*sb_bytes/ROWS;
    // a row count that is not a multiple of 16 only in two dimensions: the last group is padded with zero rows (the
    // room is ggml_repack_fork_alloc_size's; their outputs are never written)
    GGML_ASSERT((K % SUB == 0 || td.scale == SC_F16X4) && (nrows % ROWS == 0 || (t->ne[2] == 1 && t->ne[3] == 1)));
    GGML_ASSERT((size_t) nsub*sb_bytes == ROWS*rsz_dst && rsz_dst >= rsz);
    // the room the buffer gave the tensor (ggml_repack_fork_alloc_size) holds the repacked layout
    GGML_ASSERT(t->buffer == nullptr ||
                ggml_backend_buffer_get_alloc_size(t->buffer, t) >= (size_t) ((nrows + ROWS - 1)/ROWS*ROWS)*rsz_dst);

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
            repack_group(td, tmp.data(), rsz, nsub, dst + g*ROWS*rsz_dst);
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

static void get_sub_of(ggml_type type, const uint8_t * row, int64_t s, sub_room & room, sub_src & o) {
    if (type == GGML_TYPE_P5_4) {
        p5_4_sub(row, s, room.p5_2);
        get_sub(GGML_TYPE_P5_2, (const uint8_t *) &room.p5_2, 0, o);
    } else if (type == GGML_TYPE_T3_7) {
        t3_7_sub(row, s, room.t3_3);
        get_sub(GGML_TYPE_T3_3, (const uint8_t *) &room.t3_3, 0, o);
    } else {
        get_sub(type, row, s, o);
    }
}

// ----------------------------------------------------------------------------------------------------------------------
// kernels: NC activation columns against one 16-row group

// plain_rows<TYPE>: a block of BYTES bytes of a row holds SUBS sub-blocks. pack: the blocks of 16 rows at p, rsz bytes apart, into
// their sub-blocks at sb, as repack_tensor's scalar code does. Types without a pack here keep that code, and their plain rows the
// plain kernels
template <ggml_type TYPE> struct plain_rows { static constexpr bool HAS = false; static constexpr int SUBS = 0; };

// Where the groups are copies of plain rows (plain_product), the rows that the thread copies next: it asks for them, instead of
// what it reads, a sub-block's bytes with each sub-block. No rows: it does not
struct next_rows {
    const uint8_t * p   = nullptr;
    const uint8_t * end = nullptr;
};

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
#define FORK_LAMBDA
#else
#define FORK_INLINE inline __attribute__((always_inline))
#define FORK_NOINLINE __attribute__((noinline))
#define FORK_LAMBDA __attribute__((always_inline))
#endif

// the compiler must have v in a register here: it neither loads it again at each use nor reorders a chain of additions
// that passes through it. (clang does not define __GNUC__ in a build for Windows with Microsoft's headers)
#if defined(GGML_FORK_REPACK_SSE)
#define FORK_IN_REG(v) fork256_in_reg(v)
#elif defined(__GNUC__) || defined(__clang__)
#define FORK_IN_REG(v) __asm__("" : "+v"(v))
#elif defined(_MSC_VER)
// Microsoft's compiler has no such means
#define FORK_IN_REG(v) (void) 0
#else
#error "FORK_IN_REG: this compiler needs a way to keep a vector in a register"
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

#if defined(GGML_FORK_REPACK_512)
// Whether one column's plain rows are first copied as they lie, 16 rows one after the other, and the next 16 asked for into L1.
// The repack's layout takes a block of each row in turn, and a Zen 5 core reads the rows more slowly in that order: without the
// copy a model's token takes 1.05 times as long with 8 threads on 8 cores, 1.02 times with 16. On Zen 4 and on Intel's cores the
// copy costs more than it gains. Zen 5 is the first core with AVX-512 and AVX-VNNI that is not Intel's
static bool rows_in_order() {
    static const bool in_order = [] {
        if (cpu_is_intel()) {
            return false;
        }
#if defined(_MSC_VER)
        int v[4];
        __cpuidex(v, 7, 1);
        return (v[0] >> 4 & 1) != 0;
#else
        unsigned a = 0, b = 0, c = 0, d = 0;
        return __get_cpuid_count(7, 1, &a, &b, &c, &d) != 0 && (a >> 4 & 1) != 0;
#endif
    }();
    return in_order;
}
#endif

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
    next_rows       next;
    int64_t         nb;

    FORK_INLINE read_order(const uint8_t * grp, int64_t gbytes, int64_t ng, int64_t nb, int64_t nsub, int64_t sbytes, const uint8_t * then,
                           const next_rows & next) :
        l1((AHEAD_L1 + sbytes - 1)/sbytes, gbytes, nb, sbytes), l2((AHEAD_L2 + sbytes - 1)/sbytes, gbytes, nb, sbytes),
        nsub(nsub), skip(nb*gbytes - nsub*sbytes), end(grp + ng*gbytes), then(then), next(next), nb(nb) {}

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
    FORK_INLINE lines_ahead(const read_order & o, const uint8_t * sb, int64_t i, int64_t s) {
        if (o.next.p != nullptr) {
            const uint8_t * p = o.next.p + (s*o.nb + i)*SB_BYTES;
            (L2 ? p2 : p1) = p < o.next.end ? p : nullptr;
            return;
        }
        p1 = o.after(o.l1, sb, i, s);
        p2 = L2 ? o.after(o.l2, sb, i, s) : nullptr;
    }

    static constexpr int  LINES    = (int) ((SB_BYTES + 63)/64);
    static constexpr bool IN_PARTS = LINES > 16;

#if defined(_MSC_VER) && !defined(__clang__)
    // Of a loop of fixed length that does nothing but ask, Microsoft's compiler makes ONE request. So N of them without a loop
    template <size_t... L>
    static FORK_INLINE void ask_l1(const char * p, std::index_sequence<L...>) { (_mm_prefetch(p + 64*L, _MM_HINT_T0), ...); }
    template <size_t... L>
    static FORK_INLINE void ask_l2(const char * p, std::index_sequence<L...>) { (_mm_prefetch(p + 64*L, _MM_HINT_T1), ...); }

    template <int N>
    FORK_INLINE void lines(int64_t first) const {
        if (p1 != nullptr) {
            ask_l1((const char *) p1 + 64*first, std::make_index_sequence<N>{});
        }
        if (p2 != nullptr) {
            ask_l2((const char *) p2 + 64*first, std::make_index_sequence<N>{});
        }
    }
#else
    template <int N>
    FORK_INLINE void lines(int64_t first) const {
        // loops of a fixed length: with the bounds of a step in variables, clang's code for them cost the kernel up to a fifth of
        // its time
        if (p1 != nullptr) {
            FORK_UNROLL
            for (int l = 0; l < N; l++) {
                _mm_prefetch((const char *) p1 + 64*(first + l), _MM_HINT_T0);
            }
        }
        if (p2 != nullptr) {
            FORK_UNROLL
            for (int l = 0; l < N; l++) {
                _mm_prefetch((const char *) p2 + 64*(first + l), _MM_HINT_T1);
            }
        }
    }
#endif

    // before the first step
    FORK_INLINE void ask() const {
        if constexpr (!IN_PARTS) {
            lines<LINES>(0);
        }
    }
    // in step k of N, each as many lines: one may be asked for twice, or be the first behind the sub-block
    template <int N>
    FORK_INLINE void ask_part(int k) const {
        if constexpr (IN_PARTS) {
            constexpr int EACH = (LINES + N - 1)/N;
            lines<EACH>((int64_t) k*((LINES - EACH + N - 2)/(N - 1)));
        }
    }
};

// sub-block s of the 16 rows at row0: in the copy of its block, which is made for the block's first one
template <ggml_type TYPE>
static FORK_INLINE const uint8_t * copy_of(const uint8_t * row0, size_t rsz, int64_t s, size_t sb_bytes, uint8_t * copy) {
    using rows = plain_rows<TYPE>;
    if (s % rows::SUBS == 0) {
        const uint8_t * p = row0 + s/rows::SUBS*rows::BYTES;
        if constexpr (copy_form(TYPE) != P5_MASKS) {
            rows::template pack<true>(p, rsz, copy);
        } else {
            rows::pack(p, rsz, copy);
        }
    }
    return copy + s % rows::SUBS*(sb_bytes + copy_extra(TYPE));
}

// The sums of a block of groups and columns are stored when the block is done, a few lines each to places that are far
// apart. A tile (n_g groups from g, n columns) asks for its lines with sub-block outs_at of the block.
// AVX-512: with the last one, and for writing. Asked for to be read, the lines cost time where several threads write a few
// lines each of the same rows. (Every CPU with AVX-512 has PREFETCHW, but not every build's flags have it.)
#if defined(GGML_FORK_REPACK_512)
static FORK_INLINE int64_t outs_at(int64_t nsub) { return nsub - 1; }
#else
static FORK_INLINE int64_t outs_at(int64_t /* nsub */) { return 0; }
#endif
static FORK_INLINE void fetch_outs(float * const * out, int64_t g, int n_g, int n) {
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < n_g; i++) {
            const float * line = out[j] + (g + i)*ROWS;
#if defined(GGML_FORK_REPACK_512) && defined(_MSC_VER) && !defined(__clang__)
            _m_prefetchw(line);
#elif defined(GGML_FORK_REPACK_512)
            __asm__ volatile("prefetchw %0" : : "m" (*line));
#else
            _mm_prefetch((const char *) line, _MM_HINT_T0);
#endif
        }
    }
}

#else

// NEON's kernels ask in their own way (AHEAD)
static bool asks_ahead(size_t /* sb_bytes */, int64_t /* nc */) { return true; }

#endif

#if defined(GGML_FORK_REPACK_512)

// AVX-512: the digit form for any number of columns. A sub-block is decoded once to its codes plus the offset as bytes,
// then every column is 8 vpdpbusd a chunk. W[c][q] lane r holds row r's weights 32c + 4q .. 32c + 4q + 3 for q < 5, then
// (20, 24, 21, 25), (22, 26, 23, 27), (28 .. 31) (act_chunk::y4[5..7]); P5 and U5 have all their weights in order.

static FORK_INLINE __m512i load64(const void * p) { return _mm512_loadu_si512(p); }

// a word of four activations in every lane. Microsoft's compiler takes the integer through a general register, and that uses a
// port which the products need; the float it takes from memory
static FORK_INLINE __m512i all_lanes(const int32_t & w) {
#if defined(_MSC_VER) && !defined(__clang__)
    return _mm512_castps_si512(_mm512_set1_ps(reinterpret_cast<const float &>(w)));
#else
    return _mm512_set1_epi32(w);
#endif
}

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

// FORM: how weights 24 .. 31 of a chunk are there (p5_form)
template <int SCALE, int FORM>
static FORK_INLINE void decode_p5(const uint8_t * sb, int c, __m512i W[8]) {
    const uint8_t * cd = sb + scale_bytes(SCALE) + P5_CHUNK*c;
    const __m512i a = load64(cd);
    const __m512i b = load64(cd + 64);
    // the pair fields: bit 0 from the A byte, bit 1 from the B byte's bit 0, bits 2 .. 4 from the three masks
    __m512i g = _mm512_setzero_si512();
    if constexpr (FORM == P5_CODES) {
        W[6] = load64(sb + scale_bytes(SCALE) + P5_PART_BYTES + 128*c);
        W[7] = load64(sb + scale_bytes(SCALE) + P5_PART_BYTES + 128*c + 64);
    } else if constexpr (FORM == P5_PAIRS) {
        g = load64(sb + scale_bytes(SCALE) + P5_PART_BYTES + 64*c);
    } else {
        uint64_t m[3];
        memcpy(m, cd + 128, sizeof(m));
        g = _mm512_maskz_mov_epi8(_cvtu64_mask64(m[0]), _mm512_set1_epi8(4));
        g = _mm512_mask_add_epi8(g, _cvtu64_mask64(m[1]), g, _mm512_set1_epi8(8));
        g = _mm512_mask_add_epi8(g, _cvtu64_mask64(m[2]), g, _mm512_set1_epi8(16));
    }
    if constexpr (FORM != P5_CODES) {
        // bit 0 of a and the bits above it of 2 b, then the bits above bit 1 from g
        g = _mm512_ternarylogic_epi32(_mm512_ternarylogic_epi32(a, _mm512_add_epi8(b, b), _mm512_set1_epi8(1), 0xE4), g, _mm512_set1_epi8(3), 0xE4);
    }
#if defined(__AVX512VBMI__)
    // vpermi2b reads the low 7 bits of its index
    const __m512i ia = _mm512_srli_epi16(a, 1), ib = _mm512_srli_epi16(b, 1);
    for (int n = 0; n < 3; n++) {
        const __m512i t0 = load64(k_p5.byte[n][0]), t1 = load64(k_p5.byte[n][1]);
        W[n]     = _mm512_permutex2var_epi8(t0, ia, t1);
        W[3 + n] = _mm512_permutex2var_epi8(t0, ib, t1);
    }
    if constexpr (FORM != P5_CODES) {
        W[6] = _mm512_permutexvar_epi8(g, load64(k_p5.pair[0]));
        W[7] = _mm512_permutexvar_epi8(g, load64(k_p5.pair[1]));
    }
#else
    const __m512i kfe = _mm512_set1_epi8((char) 0xFE);
    p5_digits<3>(_mm512_and_si512(a, kfe), &W[0]);
    p5_digits<3>(_mm512_and_si512(b, kfe), &W[3]);
    if constexpr (FORM != P5_CODES) {
        // the fields are below 32: no bit crosses a byte
        p5_digits<2>(_mm512_slli_epi16(g, 3), &W[6]);
    }
#endif
}

// U5: code vector q of chunk c = its nibble array's low nibbles (codes 0-31), then the high (32-63), with bit 4 from the
// bit-4 bytes (bit q of each byte). 16-bit shifts are safe here: after the mask, bit 4 of a byte only ever comes from
// its own byte for the shifts 4 - q (q <= 4) and q - 4 (q > 4).
template <int Q>
static FORK_INLINE __m512i u5_codes_of(const uint8_t * cd, __m512i hb) {
    // the 32 bytes in both halves, the upper half shifted down by a nibble
    const __m512i n = _mm512_srlv_epi64(_mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *) (cd + 32*Q))), _mm512_setr_epi64(0, 0, 0, 0, 4, 4, 4, 4));
    const __m512i h = Q <= 4 ? _mm512_slli_epi16(hb, Q <= 4 ? 4 - Q : 0) : _mm512_srli_epi16(hb, Q > 4 ? Q - 4 : 0);
    // bits 0 .. 3 of n, bit 4 of h
    return _mm512_and_si512(_mm512_ternarylogic_epi32(n, h, _mm512_set1_epi8(0x0F), 0xE4), _mm512_set1_epi8(0x1F));
}
template <int SCALE>
static FORK_INLINE void decode_u5(const uint8_t * sb, int c, __m512i W[8]) {
    const uint8_t * cd = sb + scale_bytes(SCALE) + U5_CHUNK*c;
    __m512i hb = load64(cd + 256);
    FORK_IN_REG(hb);
    W[0] = u5_codes_of<0>(cd, hb);
    W[1] = u5_codes_of<1>(cd, hb);
    W[2] = u5_codes_of<2>(cd, hb);
    W[3] = u5_codes_of<3>(cd, hb);
    W[4] = u5_codes_of<4>(cd, hb);
    W[5] = u5_codes_of<5>(cd, hb);
    W[6] = u5_codes_of<6>(cd, hb);
    W[7] = u5_codes_of<7>(cd, hb);
}

// U7: vectors 0 .. 6 are the low 7 bits; the top bits, shifted in one after the other, are vector 7. (A shift of 16-bit lanes carries
// nothing from byte to byte: the bits that would cross are still zero.)
template <int SCALE>
static FORK_INLINE void decode_u7(const uint8_t * sb, int c, __m512i W[8]) {
    const __m512i low = _mm512_set1_epi8(0x7F), top = _mm512_set1_epi8((char) 0x80);
    __m512i t = _mm512_setzero_si512();
    FORK_UNROLL
    for (int q = 0; q < 7; q++) {
        __m512i v = load64(sb + scale_bytes(SCALE) + U7_CHUNK*c + 64*q);
        FORK_IN_REG(v);
        W[q] = _mm512_and_si512(v, low);
        t = _mm512_ternarylogic_epi32(_mm512_srli_epi16(t, 1), v, top, 0xF8);  // a | (b & c)
    }
    W[7] = _mm512_srli_epi16(t, 1);
}

// W[c] = the code vectors of chunk 2k + c of a sub-block
template <int NPARTS, int SCALE, int FORM = P5_MASKS>
static FORK_INLINE void decode_pair(const uint8_t * sb, int k, __m512i W[2][8]) {
    if constexpr (NPARTS == P5) {
        decode_p5<SCALE, FORM>(sb, 2*k,     W[0]);
        decode_p5<SCALE, FORM>(sb, 2*k + 1, W[1]);
    } else if constexpr (NPARTS == U5 || NPARTS == Q5) {
        decode_u5<SCALE>(sb, 2*k,     W[0]);
        decode_u5<SCALE>(sb, 2*k + 1, W[1]);
    } else if constexpr (NPARTS == U7) {
        decode_u7<SCALE>(sb, 2*k,     W[0]);
        decode_u7<SCALE>(sb, 2*k + 1, W[1]);
    } else if constexpr (NPARTS == Q8) {
        FORK_UNROLL
        for (int q = 0; q < 16; q++) {
            W[q/8][q % 8] = load64(sb + scale_bytes(SCALE) + 2*Q8_CHUNK*k + 64*q);
        }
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

// the scales of a sub-block that the kernels hold
static constexpr int n_scales(int sc) { return sc == SC_F16X4 ? 4 : 2; }

// the 16 rows' scales of a sub-block: D[0] applies to chunks 0, 1 and D[1] to chunks 2, 3 (the same unless SC_F16X2); with
// SC_F16X4 D[c] to chunk c
template <int SCALE>
static FORK_INLINE void sub_scales(const uint8_t * sb, __m512 D[n_scales(SCALE)]) {
    if constexpr (SCALE == SC_F16X4) {
        FORK_UNROLL
        for (int c = 0; c < 4; c++) {
            D[c] = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (sb + 2*ROWS*c)));
        }
        return;
    }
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
// vector all the columns. EACH: times D[g] too, the rows' scales of this chunk
template <int NG, int NT, int NC, bool EACH = false>
static FORK_INLINE void chunk_dot(const __m512i (*W)[NC][8], const act_chunk * const * a, int c, __m512 fsum[NT][NG], const __m512 * D = nullptr) {
    // with few sums, two a (group, column), of the even and the odd q: the products of one wait for each other
    constexpr int NS = NG*NT <= 4 ? 2 : 1;
    __m512i tot[NT][NG][NS];
    FORK_UNROLL
    for (int j = 0; j < NT; j++) {
        const __m512i t = all_lanes(a[j][c].start[0]);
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
            const __m512i y = all_lanes(a[j][c].y4[q]);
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
            fsum[j][g] = _mm512_fmadd_ps(f, EACH ? _mm512_mul_ps(d8, D[EACH ? g : 0]) : d8, fsum[j][g]);
        }
    }
}

// NG groups x NT columns against chunks c0 .. c1 - 1 of the groups' decoded sub-block s: the rows' sums at
// o + (g COL_BLOCK + j) ROWS += (the chunks' sums) * D[g]; EACH: each chunk's sum * D[c TILE_NG + g], added one after the other
template <int NG, int NT, bool EACH>
static void digit_tile(const __m512i (*W)[4][8], const act_chunk * const * act, int64_t s, int c0, int c1, const __m512 * D, float * o) {
    __m512 fsum[NT][NG];
    const act_chunk * a[NT];
    FORK_UNROLL
    for (int j = 0; j < NT; j++) {
        a[j] = act[j] + 4*s;
        FORK_UNROLL
        for (int g = 0; g < NG; g++) {
            fsum[j][g] = EACH ? _mm512_load_ps(o + (g*COL_BLOCK + j)*ROWS) : _mm512_setzero_ps();
        }
    }
    for (int c = c0; c < c1; c++) {
        chunk_dot<NG, NT, 4, EACH>(W, a, c, fsum, D + (EACH ? c*TILE_NG : 0));
    }
    FORK_UNROLL
    for (int j = 0; j < NT; j++) {
        FORK_UNROLL
        for (int g = 0; g < NG; g++) {
            float * p = o + (g*COL_BLOCK + j)*ROWS;
            _mm512_store_ps(p, EACH ? fsum[j][g] : _mm512_fmadd_ps(fsum[j][g], D[g], _mm512_load_ps(p)));
        }
    }
}

// one group against one column (decode): a chunk pair's code vectors are used once, straight from the registers
// ROWS_OF: grp is the first of 16 plain rows of that type, rsz bytes apart. The copy of a block is made when its turn comes: it
// stays in L1 with the rows, where a whole group's, 7 to 20 KB, would not beside another thread on the same core
// NEAR_ROWS: the rows that come next are asked for into L1 (see rows_in_order), not into L2
template <int NPARTS, int SCALE, bool ASK, ggml_type ROWS_OF = GGML_TYPE_COUNT, bool NEAR_ROWS = false>
static FORK_NOINLINE void group_dot1(const uint8_t * grp, int64_t nsub, const act_chunk * act, float * out, const read_order & order, size_t rsz = 0) {
    constexpr size_t SB_BYTES = scale_bytes(SCALE) + part_bytes(NPARTS) + pad_bytes(NPARTS);
    using rows = plain_rows<ROWS_OF>;
    alignas(64) uint8_t copy[rows::SUBS*(SB_BYTES + copy_extra(ROWS_OF)) + 1];
    __m512 acc = _mm512_setzero_ps();
    for (int64_t s = 0; s < nsub; s++) {
        const uint8_t * sb = grp + s*SB_BYTES;
        lines_ahead<SB_BYTES, !NEAR_ROWS> ahead;
        if constexpr (ASK) {
            ahead = { order, sb, 0, s };
        }
        if constexpr (ROWS_OF != GGML_TYPE_COUNT) {
            sb = copy_of<ROWS_OF>(grp, rsz, s, SB_BYTES, copy);
        }
        constexpr bool EACH = SCALE == SC_F16X4;
        __m512 D[n_scales(SCALE)];
        sub_scales<SCALE>(sb, D);
        __m512 fsum[1][1] = { { EACH ? acc : _mm512_setzero_ps() } };
        ahead.ask();
        FORK_UNROLL
        for (int k = 0; k < 2; k++) {
            const act_chunk * a = act + 4*s + 2*k;
            __m512i W[1][2][8];
            ahead.template ask_part<4>(2*k);
            decode_pair<NPARTS, SCALE, copy_form(ROWS_OF)>(sb, k, W[0]);
            chunk_dot<1, 1, 2, EACH>(W, &a, 0, fsum, D + (EACH ? 2*k : 0));
            ahead.template ask_part<4>(2*k + 1);
            chunk_dot<1, 1, 2, EACH>(W, &a, 1, fsum, D + (EACH ? 2*k + 1 : 0));
            if (EACH) {
                acc = fsum[0][0];
            } else if (k == 1 || SCALE == SC_F16X2) {
                acc        = _mm512_fmadd_ps(fsum[0][0], D[k], acc);
                fsum[0][0] = _mm512_setzero_ps();
            }
        }
    }
    _mm512_storeu_ps(out, acc);
}

typedef void (*digit_tile_fn)(const __m512i (*)[4][8], const act_chunk * const *, int64_t, int, int, const __m512 *, float *);

// fn[n - 1] = digit_tile<NG, n, EACH>, n = 1 .. tile_cols(NG)
template <int NG, bool EACH>
struct digit_tiles_of {
    digit_tile_fn fn[tile_cols(NG)];
    template <size_t... I>
    constexpr digit_tiles_of(std::index_sequence<I...>) : fn{ digit_tile<NG, (int) I + 1, EACH>... } {}
    constexpr digit_tiles_of() : digit_tiles_of(std::make_index_sequence<tile_cols(NG)>{}) {}
};
template <bool EACH>
struct digit_tiles {
    digit_tiles_of<1, EACH> g1;
    digit_tiles_of<2, EACH> g2;
    digit_tiles_of<3, EACH> g3;
    digit_tiles_of<4, EACH> g4;
    const digit_tile_fn * of(int ng) const { return ng == 1 ? g1.fn : ng == 2 ? g2.fn : ng == 3 ? g3.fn : g4.fn; }
};
template <bool EACH> static constexpr digit_tiles<EACH> k_tiles;

// ng groups (gbytes apart) against nc columns; out[j] + g*ROWS are group g's 16 rows of column j. The blocks: see
// COL_BLOCK. Each (group, column) sum is formed in the same order whatever the block and tile sizes. then: see read_order;
// ask: whether to ask for the weights ahead of time. PLAIN: only the NEON kernels have a use for it (PLAIN_FORM).
template <int NPARTS, int SCALE, bool PLAIN = false>
static void groups_dot_digits(int nc, int64_t ng, const uint8_t * grp, size_t gbytes, int64_t nsub, const act_chunk * const * act, float * const * out,
                              const uint8_t * then = nullptr, bool ask = true, const next_rows & next = {}) {
    constexpr size_t SB_BYTES = scale_bytes(SCALE) + part_bytes(NPARTS) + pad_bytes(NPARTS);
    if (nc == 1) {
        const read_order order(grp, gbytes, ng, 1, nsub, SB_BYTES, then, next);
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
        const read_order order(grp, gbytes, ng, ge - gb, nsub, SB_BYTES, then, next);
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
                    __m512 D[n_scales(SCALE)][TILE_NG];
                    for (int i = 0; i < n_g; i++) {
                        const uint8_t * sb = grp + (g + i)*gbytes + s*SB_BYTES;
                        lines_ahead<SB_BYTES, true> ahead;
                        if (kb == 0 && ask) {
                            ahead = { order, sb, g + i - gb, s };
                        }
                        __m512 d[n_scales(SCALE)];
                        sub_scales<SCALE>(sb, d);
                        for (int k = 0; k < n_scales(SCALE); k++) {
                            D[k][i] = d[k];
                        }
                        ahead.ask();
                        ahead.template ask_part<2>(0);
                        decode_pair<NPARTS, SCALE>(sb, 0, W[i]);
                        ahead.template ask_part<2>(1);
                        decode_pair<NPARTS, SCALE>(sb, 1, W[i] + 2);
                    }
                    const digit_tile_fn * fn = k_tiles<SCALE == SC_F16X4>.of(n_g);
                    for (int j = jb; j < je; ) {
                        const int n = tile_step(je - j, tile_cols(n_g));
                        float * o = acc[g - gb][j - jb];
                        if (SCALE == SC_F16X2) {
                            fn[n - 1](W, act + j, s, 0, 2, D[0], o);
                            fn[n - 1](W, act + j, s, 2, 4, D[1], o);
                        } else {
                            fn[n - 1](W, act + j, s, 0, 4, SCALE == SC_F16X4 ? D[0] : D[1], o);
                        }
                        if (s == outs_at(nsub)) {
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

#elif defined(GGML_FORK_REPACK_NEON)

// NEON with sdot. The 16 rows of a group are four row quads: a 16-byte vector of a quad region (row r at 4r) holds rows
// 4k .. 4k+3, so one sdot by element multiplies every row's 4 bytes with the same 4 activation bytes.
// The base-3 types are decoded by table to codes plus the offset as bytes (at most 80, so int8), 8 vectors a chunk per
// row quad, in the digit form's activation order (act_chunk::y4[5..7]): weights (20, 24, 21, 25), (22, 26, 23, 27),
// (28, 29, 30, 31). Many columns: a sub-block's codes are stored once and each vector is multiplied with every column.
// One column: the codes go from the decoder into the dot products (column_dot). U5 has a one-column kernel of its own,
// and so has P5 in builds without SVE2.

// The tiles are compiled into their caller. As functions of their own they cost 5 to 6 % of a 512-token product on
// Neoverse N2 with GCC 13.3 and 15.2 (clang 21.1 inlines them by itself).
// FORK_NEON_ASM: the assembly below can be used. (clang does not define __GNUC__ in a build for Windows with Microsoft's headers)
#if defined(__GNUC__) || defined(__clang__)
#define FORK_INLINE   __attribute__((always_inline))
#define FORK_NOINLINE __attribute__((noinline))
#define FORK_TILE_FN  static inline FORK_INLINE
#define FORK_NEON_ASM 1
#elif defined(_MSC_VER)
// Microsoft's compiler has no such assembly
#define FORK_INLINE
#define FORK_NOINLINE __declspec(noinline)
#define FORK_TILE_FN  static inline
#define FORK_NEON_ASM 0
#else
#error "FORK_NEON_ASM: say whether this compiler takes the assembly below"
#endif

// 1: the processor renames a copy of a vector register, so a copy costs no operation (Apple's cores). The one-column
// kernels then make a start value in one register and copy it; with 0 each register loads its start (own_load).
#ifndef FORK_NEON_COPY_FREE
#if defined(__APPLE__)
#define FORK_NEON_COPY_FREE 1
#else
#define FORK_NEON_COPY_FREE 0
#endif
#endif

// a chunk's activations as two vectors: y[0..15] (lanes = digits 0..3 of the quads), then y[16..19] and the digit
// form's weights 20 .. 31
static inline void act_vecs(const act_chunk & a, int8x16_t & y0, int8x16_t & y1) {
    y0 = vld1q_s8((const int8_t *) a.y4);
    y1 = vld1q_s8((const int8_t *) (a.y4 + 4));
}

// the 16 rows' scales of a sub-block as row quads: D[0][k] for chunks 0, 1 and D[1][k] for chunks 2, 3, or D[c][k] for chunk c
static constexpr int n_scales(int sc) { return sc == SC_F16X4 ? 4 : 2; }
template <int SCALE>
static inline void sub_scales_neon(const uint8_t * sb, float32x4_t D[n_scales(SCALE)][4]) {
    if constexpr (SCALE == SC_F16X4) {
        for (int i = 0; i < 16; i++) {
            D[i/4][i % 4] = vcvt_f32_f16(vreinterpret_f16_u8(vld1_u8(sb + 8*i)));
        }
        return;
    }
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

static inline int8x16_t s8(uint8x16_t v) { return vreinterpretq_s8_u8(v); }

// A chunk's integer sum, started at SUM_BIAS_BITS, as a float: taking the bias off is exact, so it is the value a
// conversion gives, and the same bits in every result. A conversion of 4 floats (scvtf) is two operations of the one
// unit that converts on Neoverse N2 and V3 (measured: one every two cycles); a subtract is one operation of either unit.
static inline float32x4_t sum_f32(int32x4_t t) {
    return vsubq_f32(vreinterpretq_f32_s32(t), vdupq_n_f32(SUM_BIAS));
}

// The address p, hidden from the compiler, so that a load from it is a load of its own. For registers that start at
// the same value: left to itself the compiler loads (or makes) the value once and copies the register, and on Neoverse
// N2 a copy of a vector register is an operation of a vector unit like any other (measured: 2 a cycle, 2 cycles; the
// compiled pair tile had 9 to 10 of them a pair of chunks, a sixth of its operations). A load takes no vector unit.
template <typename T>
static inline const T * own_load(const T * p) {
#if FORK_NEON_ASM
    __asm__ volatile("" : "+r"(p));
#endif
    return p;
}
// a register that starts at zero
#if FORK_NEON_COPY_FREE
static inline float32x4_t zero_f32() { return vdupq_n_f32(0.0f); }
static inline int32x4_t   zero_s32() { return vdupq_n_s32(0); }
#else
alignas(16) static const float   k_zero_f32[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
alignas(16) static const int32_t k_zero_s32[4] = { 0, 0, 0, 0 };
static inline float32x4_t zero_f32() { return vld1q_f32(own_load(k_zero_f32)); }
static inline int32x4_t   zero_s32() { return vld1q_s32(own_load(k_zero_s32)); }
#endif

// A value that several registers start at: stored once and loaded by each of them (own_load), or, where a copy is free,
// made in one register and copied (there the loads and the store are the cost: one token of the 5-bit types is 4 to
// 5 % faster on Apple M1 with the copies, and 1 to 2 % slower on Neoverse N2 with GCC 13.3).
#if FORK_NEON_COPY_FREE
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

// The weights of a product with few columns come from memory, and the prefetchers of a Neoverse core bring them slower than
// the kernels take them. So the kernels of the 5-bit types and of the base-3 types of one part ask for them AHEAD bytes
// before they read them, or one round of a block's groups before. The requests go out a quarter of a sub-block with each
// chunk: all its lines at once cost more than they bring. U27_1 out of 0.5 GB on Neoverse N2: 1.45 times as fast with one
// column, 1.3 with two, 1.2 with four, 1.1 to 1.3 with 8 to 64; on V3 1.0 to 1.08 with one, 1.2 to 1.3 with two, 1.15 to
// 1.2 with four. 4 to 32 KB ahead are equally good. (The types of several parts read theirs 400 bytes apart, which brings
// the next lines by itself; Apple's cores read one stream faster on their own.)
// A thread that reads one group after the other (one column, or a few of short rows: group_block) asks for them into the
// third level cache. Into the second they come no faster, and there they push out what the core uses again, such as the
// small tensors between the products of a token: on the N2 (1 MB), after 2 MB of weights, a line out of 512 KB of other
// data took 23 to 28 ns with one thread and 27 to 29 with four, against 5 to 6 and 9 to 11 with the requests into the
// third level or with none. Groups side by side are asked for into the second level: from the third they were 3 to 6 %
// slower on the N2, and 5 to 8 % where the weights were in that cache already.
#ifndef FORK_NEON_AHEAD
#if defined(__APPLE__)
#define FORK_NEON_AHEAD 0
#else
#define FORK_NEON_AHEAD 8192
#endif
#endif
static constexpr int64_t AHEAD = FORK_NEON_AHEAD;
// whether a product with plain rows asks for the rows that it copies next
#ifndef FORK_NEON_ASK_ROWS
#define FORK_NEON_ASK_ROWS 1
#endif

// how a thread reads its weights: groups of nsub sub-blocks up to end, nb groups at a time, a sub-block of each in turn;
// then the groups at then (null: not known)
struct read_order {
    int64_t         gbytes, nb, nsub;
    const uint8_t * end;
    const uint8_t * then;
    next_rows       next;
};

// The requests that go with one sub-block: K lines with each chunk, the others before the first. COLUMN: from a kernel
// for one column. PLAIN: the groups are copies of plain rows, and the requests are for the rows that are copied next
template <int NPARTS, size_t SB_BYTES, bool COLUMN = false, bool PLAIN = false>
struct ask_lines {
    static constexpr bool PLAIN_ROWS = PLAIN;
    static constexpr bool ON = PLAIN ? FORK_NEON_ASK_ROWS != 0 :
        AHEAD > 0 && (NPARTS == U5 || NPARTS == Q5 || NPARTS == V5 || NPARTS == V3 || NPARTS == V9 || NPARTS == 1);
    static constexpr int  N  = (SB_BYTES + 63)/64, K = N/4;
    const uint8_t * p;  // where the sub-block is that comes so much later; not known: the one at hand
    const bool one;     // one group after the other

    // g: the number of the sub-block's group
    FORK_INLINE ask_lines(const read_order & o, const uint8_t * sb, int64_t s, int64_t g = 0) : p(sb), one(!PLAIN && (COLUMN || o.nb == 1)) {
        if constexpr (ON && PLAIN) {
            // a sub-block's bytes with each sub-block, one after the other
            const int64_t at = (o.nb == 1 ? g*o.nsub + s : s*o.nb + g)*(int64_t) SB_BYTES;
            p = at < o.next.end - o.next.p ? o.next.p + at : sb;
            ask(4*K, N);
        } else if constexpr (ON) {
            constexpr int64_t n = (AHEAD + SB_BYTES - 1)/SB_BYTES*SB_BYTES;
            const uint8_t * q = one ? sb + n : sb + SB_BYTES + (s + 1 < o.nsub ? 0 : (o.nb - 1)*o.gbytes);
            p = q < o.end ? q : o.then != nullptr ? o.then + (q - o.end) : sb;
            ask(4*K, N);
        }
    }
    FORK_INLINE void operator()(int c) const {
        if constexpr (ON) {
            ask(K*c, K*(c + 1));
        }
    }
    FORK_INLINE void ask(int i, int end) const {
        if (one) {
            for (; i < end; i++) {
                __builtin_prefetch(p + 64*i, 0, 1);  // prfm pldl3keep
            }
        } else {
            for (; i < end; i++) {
                __builtin_prefetch(p + 64*i, 0, 2);  // prfm pldl2keep
            }
        }
    }
};
// a decoder's place for them where there are none
template <bool PLAIN = false>
struct ask_nothing {
    static constexpr bool PLAIN_ROWS = PLAIN;
    FORK_INLINE void operator()(int) const {}
};

// Byte multipliers, and 5 for 32-bit sums, loaded so that the compiler does not know them: a multiply by one of them
// then stays one multiply. Knowing a 3 or a 5, the compiler writes a shift and an add: two operations for one, in
// kernels that the count of their vector operations bounds on Neoverse N2 and V3 (2 a cycle; a shift by a constant
// measured one a cycle on the N2).
enum mul_row { MUL_3, MUL_5, MUL_9, MUL_25, MUL_27, MUL_57 };
#define FORK_ROW_16(v) { v, v, v, v, v, v, v, v, v, v, v, v, v, v, v, v }
alignas(16) static const uint8_t k_mul_u8[6][16] = {
    FORK_ROW_16(3), FORK_ROW_16(5), FORK_ROW_16(9), FORK_ROW_16(25), FORK_ROW_16(27), FORK_ROW_16(57),
};
alignas(16) static const int32_t k_five_s32[4] = { 5, 5, 5, 5 };
template <mul_row M>
static inline uint8x16_t mul_u8() {
    return vld1q_u8(own_load(k_mul_u8[M]));
}

// SVE2 has a multiply that gives the high bytes of the products of bytes. For the decoders below it is one operation in
// the place of three, and it works on the NEON registers: they are the low 16 bytes of the SVE registers, of whatever
// length. GCC 13 has no way to write a NEON operand as an SVE register, so the instruction goes in as its code, umulh
// z<0>.b, z<1>.b, z<2>.b, the operands' numbers by symbols for v0 .. v31.
#if defined(__ARM_FEATURE_SVE2) && FORK_NEON_ASM && !defined(FORK_NEON_NO_MUL_HIGH)
static constexpr bool MUL_HIGH = true;
static inline uint8x16_t mul_high(uint8x16_t x, uint8x16_t m) {
    uint8x16_t hi;
    __asm__(".irp n,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31\n\t"
            ".equ .Lfork_v\\n, \\n\n\t"
            ".endr\n\t"
            ".inst 0x04206c00 + (.Lfork_%2 << 16) + (.Lfork_%1 << 5) + .Lfork_%0"
            : "=w"(hi) : "w"(x), "w"(m));
    return hi;
}
#else
static constexpr bool MUL_HIGH = false;
static inline uint8x16_t mul_high(uint8x16_t x, uint8x16_t m) {
    return vuzp2q_u8(vreinterpretq_u8_u16(vmull_u8(vget_low_u8(x), vget_low_u8(m))), vreinterpretq_u8_u16(vmull_high_u8(x, m)));
}
#endif

// Byte masks: row b < 8 has the bit b in every byte, then the low nibble, all ones and 0xFE. They are loaded
// (own_load), so that the compiler does not know their values. Knowing them, it rebuilds a mask where one is used
// (GCC 15.2: a mask of bit b as a compare of a shifted copy, and the inverted bytes as a compare with zero; clang
// 21.1 and Apple clang likewise), and the one-column 5-bit chunk had 164 (GCC 15.2) and 137 (clang) operations for
// the 110 of GCC 13.3: one token of U27_1 is 1.39 to 1.44 times faster with GCC 15.2 on Neoverse N2 with the loads,
// 1.09 to 1.11 times with clang 21.1, 1.19 to 1.29 times with Apple clang on M1.
alignas(16) static const uint8_t k_byte_mask[13][16] = {
    FORK_ROW_16(0x01), FORK_ROW_16(0x02), FORK_ROW_16(0x04), FORK_ROW_16(0x08), FORK_ROW_16(0x10), FORK_ROW_16(0x20),
    FORK_ROW_16(0x40), FORK_ROW_16(0x80), FORK_ROW_16(0x0F), FORK_ROW_16(0xFF), FORK_ROW_16(0xFE),
    FORK_ROW_16(0x1F), FORK_ROW_16(0x7F),
};
#undef FORK_ROW_16
static constexpr int MASK_LOW = 8, MASK_ONES = 9, MASK_FE = 10, MASK_LOW5 = 11, MASK_LOW7 = 12;
static inline uint8x16_t byte_mask(int b) {
    return vld1q_u8(own_load(k_byte_mask[b]));
}
// The bits of y where the mask is set, those of x elsewhere, in one operation. clang 21 takes the select's intrinsic
// apart: it moves the inverted mask out of the loop and is left with two ands and an or.
static inline uint8x16_t insert_bits(uint8x16_t x, uint8x16_t y, uint8x16_t mask) {
#if defined(__clang__)
    __asm__("bit %0.16b, %1.16b, %2.16b" : "+w"(x) : "w"(y), "w"(mask));
    return x;
#else
    return vbslq_u8(mask, y, x);
#endif
}

// A decoded sub-block, in the order its tile takes the codes.
// By row quad, for the dot product's tile (and the SME panel): [c][q/2][k][q%2] = rows 4k .. 4k+3 of chunk c, lane = the
// row's weights 4q .. 4q+3 (q < 5), then (20, 24, 21, 25), (22, 26, 23, 27), (28, 29, 30, 31) for the base-3 types and
// 20 .. 31 in order for P5 and U5: the levels of act_vecs's activations.
typedef uint8x16_t quad_codes[4][4][4][2];
// By row pair, for the int8 matrix multiply's tile: [c][e][i] = rows 2i and 2i+1, of each its levels 2e and 2e+1.
typedef uint8x16_t pair_codes[4][4][8];

// a and b to p[0] and p[1] by one instruction. On the Neoverse cores a store takes a slot of the vector units, as an
// operation does, and a pair of stores takes one as well (N2 and V3: 8 zips and 8 stores 8 cycles, with the stores in
// pairs 6). Written out, because clang 21 makes other instructions of the zips and their stores; those are the better
// ones on Apple's cores, whose stores have units of their own.
static inline void store_two(uint8x16_t * p, uint8x16_t a, uint8x16_t b) {
#if FORK_NEON_ASM && !defined(__APPLE__)
    __asm__("stp %q2, %q3, [%1]" : "=m"(*(uint8x16_t (*)[2]) p) : "r"(p), "w"(a), "w"(b));
#else
    p[0] = a;
    p[1] = b;
#endif
}

static inline uint8x16_t zip1_u16(uint8x16_t a, uint8x16_t b) {
    return vreinterpretq_u8_u16(vzip1q_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b)));
}
static inline uint8x16_t zip2_u16(uint8x16_t a, uint8x16_t b) {
    return vreinterpretq_u8_u16(vzip2q_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b)));
}
static inline uint8x16_t zip1_u32(uint8x16_t a, uint8x16_t b) {
    return vreinterpretq_u8_u32(vzip1q_u32(vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(b)));
}
static inline uint8x16_t zip2_u32(uint8x16_t a, uint8x16_t b) {
    return vreinterpretq_u8_u32(vzip2q_u32(vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(b)));
}

// Levels 2e and 2e+1 of row quad k. Each code vector is stored once, in its tile's order.
template <int E>
static inline void put_levels(quad_codes & W, int c, int k, uint8x16_t lo, uint8x16_t hi) {
    store_two(W[c][E][k], lo, hi);
}
template <int E>
static inline void put_levels(pair_codes & W, int c, int k, uint8x16_t lo, uint8x16_t hi) {
    store_two(W[c][E] + 2*k, zip1_u32(lo, hi), zip2_u32(lo, hi));
}

// f(0) .. f(N - 1), each number a constant of its call: for loops over rows whose sums are to stay in registers
template <int N, typename F>
FORK_TILE_FN void unrolled(const F & f) {
    if constexpr (N > 0) {
        unrolled<N - 1>(f);
        f(std::integral_constant<int, N - 1>());
    }
}

// Where a decoder begins and ends a chunk, and in it N row quads from quad K on: nothing for codes that are stored.
template <typename CODES> static inline void chunk_begin(CODES &, int) {}
template <typename CODES> static inline void chunk_end(CODES &, int) {}
template <int K, int N, typename CODES> static inline void quads_begin(CODES &, int) {}
template <int K, int N, typename CODES> static inline void quads_end(CODES &, int) {}

// One column takes the codes as they come: in place of the code vectors, the column's sums. A chunk's integer sums and
// the float steps are those of the tiles, in the same order.
template <int SCALE>
struct column_dot {
    const uint8_t *   sb;       // the sub-block
    const act_chunk * a;        // the activations of its 4 chunks
    int8x16_t         y0, y1;   // the chunk's
    int32x4_t         t[4];     // the chunk's sums
    float32x4_t       fsum[4];  // the sums of the chunks so far that share a scale
    float32x4_t       acc[4];   // the rows' sums
};
template <int E, int SCALE>
static inline void put_levels(column_dot<SCALE> & S, int, int k, uint8x16_t lo, uint8x16_t hi) {
    const int8x16_t y = E < 2 ? S.y0 : S.y1;
    S.t[k] = vdotq_laneq_s32(S.t[k], s8(lo), y, 2*(E & 1));
    S.t[k] = vdotq_laneq_s32(S.t[k], s8(hi), y, 2*(E & 1) + 1);
}
// the sums so far times the scales of chunks 2h and 2h + 1
template <int SCALE>
static inline void scale_sums(column_dot<SCALE> & S, int h) {
    float32x4_t D[2][4];
    sub_scales_neon<SCALE>(S.sb, D);
    for (int k = 0; k < 4; k++) {
        S.acc[k]  = vfmaq_f32(S.acc[k], S.fsum[k], D[h][k]);
        S.fsum[k] = zero_f32();
    }
}
template <int SCALE>
static inline void chunk_begin(column_dot<SCALE> & S, int c) {
    act_vecs(S.a[c], S.y0, S.y1);
}
template <int SCALE>
static inline void chunk_end(column_dot<SCALE> & S, int c) {
    if (c == 3 || (SCALE == SC_F16X2 && c == 1)) {
        scale_sums(S, c >> 1);
    }
}
template <int K, int N, int SCALE>
static inline void quads_begin(column_dot<SCALE> & S, int c) {
    for (int k = K; k < K + N; k++) {
        S.t[k] = vld1q_s32(own_load(S.a[c].start));
    }
}
// (the empty asm keeps the row quads one after the other: clang works on a chunk's four at once otherwise and runs out of
// registers, 7 stores a quad of P5)
template <int K, int N, int SCALE>
static inline void quads_end(column_dot<SCALE> & S, int c) {
    for (int k = K; k < K + N; k++) {
        S.fsum[k] = vfmaq_n_f32(S.fsum[k], sum_f32(S.t[k]), S.a[c].d);
#if defined(__clang__)
        __asm__ volatile("" : "+w"(S.fsum[k]));
#endif
    }
}

// The digits of base-3 bytes by table. 27 b = 256 N + f: N is the number of a byte's first three digits (0 .. 26) and f
// the fraction of the other two, whose number (0 .. 8) is the high byte of 9 f. That is exact for every byte value, and
// 12 operations for the five digits of 16 bytes (8 with SVE2) where a digit at a time takes 19.
struct trit_table {
    uint8_t d3[3][32];  // the digits of 0 .. 26
    uint8_t d2[2][16];  // the digits of 0 .. 8
    uint8_t p3[32];     // the first two digits of 0 .. 26 in one byte, the second in the high half
    uint8_t p2[16];     // the two digits of 0 .. 8 likewise
};
// each digit times m
static constexpr trit_table make_trit_table(int m) {
    trit_table t = {};
    for (int i = 0; i < 27; i++) {
        t.d3[0][i] = (uint8_t) (m*(i/9));
        t.d3[1][i] = (uint8_t) (m*(i/3 % 3));
        t.d3[2][i] = (uint8_t) (m*(i % 3));
        t.p3[i]    = (uint8_t) (t.d3[0][i] + 16*t.d3[1][i]);
    }
    for (int i = 0; i < 9; i++) {
        t.d2[0][i] = (uint8_t) (m*(i/3));
        t.d2[1][i] = (uint8_t) (m*(i % 3));
        t.p2[i]    = (uint8_t) (t.d2[0][i] + 16*t.d2[1][i]);
    }
    return t;
}
alignas(16) static constexpr trit_table k_trits[2] = { make_trit_table(1), make_trit_table(3) };

// A table of two registers is loaded where it is used: held in registers, GCC copies the pairs about, and a copy is an
// operation.
static inline uint8x16x2_t table2(const uint8_t * p) {
    return vld1q_u8_x2(own_load(p));
}

// the high and the low bytes of x m
static inline void mul_hi_lo(uint8x16_t x, uint8x16_t m, uint8x16_t & hi, uint8x16_t & lo) {
    if constexpr (MUL_HIGH) {
        hi = mul_high(x, m);
        lo = vmulq_u8(x, m);
    } else {
        const uint8x16_t a = vreinterpretq_u8_u16(vmull_u8(vget_low_u8(x), vget_low_u8(m)));
        const uint8x16_t b = vreinterpretq_u8_u16(vmull_high_u8(x, m));
        hi = vuzp2q_u8(a, b);
        lo = vuzp1q_u8(a, b);
    }
}

// the number of the first two digits of every byte of x, (9 x) >> 8 (m9: nines). Without the multiply: x + x/8 halved
// (the halving add keeps the ninth bit), then the top four bits
static inline uint8x16_t trits2_neon(uint8x16_t x, uint8x16_t m9) {
    return MUL_HIGH ? mul_high(x, m9) : vshrq_n_u8(vhaddq_u8(x, vshrq_n_u8(x, 3)), 4);
}

// The tables of the numbers 0 .. 8 that a decoder of NPARTS parts takes: in registers for one and two parts, where they
// save a load a look-up, and loaded where they are used for more, which need the registers.
template <int NPARTS>
struct small_tables {
    static constexpr bool HELD = NPARTS <= 2;
    uint8x16_t t[2];
    small_tables() {
        for (int i = 0; i < 2 && HELD; i++) {
            t[i] = vld1q_u8(own_load(NPARTS == 1 ? k_trits[0].d2[i] : k_trits[i].p2));
        }
    }
    // the two digits in one byte, times 1 or 3
    uint8x16_t packed(int times3) const { return HELD ? t[times3] : vld1q_u8(own_load(k_trits[times3].p2)); }
    // digit n alone, times 1
    uint8x16_t digit(int n) const { return HELD && NPARTS == 1 ? t[n] : vld1q_u8(own_load(k_trits[0].d2[n])); }
};

// Two digits of the numbers idx[p], one number a part, as codes plus their offset: the parts' digits in base 3, part 0 the
// most significant. BIG numbers are 0 .. 26 (their first two digits), the others 0 .. 8. The digits of two parts add up
// in one byte for both digits (3 * 2 + 2 = 8 is the most) and are split afterwards: five operations for the two code
// vectors of a pair of parts where a table a digit takes six. Digit by digit and not part by part, too few values are
// alive at a time for GCC to run out of registers (four parts, part by part: 350 stores a sub-block).
template <int NPARTS, bool BIG>
FORK_TILE_FN void two_digits(const uint8x16_t * idx, const small_tables<NPARTS> & small, uint8x16_t nine, uint8x16_t & w0, uint8x16_t & w1) {
    const auto packed = [&](int p, int times3) FORK_INLINE {
        return BIG ? vqtbl2q_u8(table2(k_trits[times3].p3), idx[p]) : vqtbl1q_u8(small.packed(times3), idx[p]);
    };
    const auto digit = [&](int p, int n) FORK_INLINE {
        return BIG ? vqtbl2q_u8(table2(k_trits[0].d3[n]), idx[p]) : vqtbl1q_u8(small.digit(n), idx[p]);
    };
    if constexpr (NPARTS == 1) {
        w0 = digit(0, 0);
        w1 = digit(0, 1);
    } else {
        const uint8x16_t low = byte_mask(MASK_LOW), s = vaddq_u8(packed(0, 1), packed(1, 0));
        w0 = vandq_u8(s, low);
        w1 = vshrq_n_u8(s, 4);
        if constexpr (NPARTS == 3) {
            w0 = vmlaq_u8(digit(2, 0), w0, mul_u8<MUL_3>());
            w1 = vmlaq_u8(digit(2, 1), w1, mul_u8<MUL_3>());
        }
        if constexpr (NPARTS == 4) {
            const uint8x16_t r = vaddq_u8(packed(2, 1), packed(3, 0));
            w0 = vmlaq_u8(vandq_u8(r, low), w0, nine);
            w1 = vmlaq_u8(vshrq_n_u8(r, 4), w1, nine);
        }
    }
}

// the third digit of the numbers 0 .. 26, likewise
template <int NPARTS>
FORK_TILE_FN uint8x16_t third_digit(const uint8x16_t * idx, uint8x16_t nine) {
    const auto digit = [&](int p, int times3) FORK_INLINE {
        return vqtbl2q_u8(table2(k_trits[times3].d3[2]), idx[p]);
    };
    if constexpr (NPARTS == 1) {
        return digit(0, 0);
    } else {
        uint8x16_t s = vaddq_u8(digit(0, 1), digit(1, 0));
        if constexpr (NPARTS == 3) {
            s = vmlaq_u8(digit(2, 0), s, mul_u8<MUL_3>());
        }
        if constexpr (NPARTS == 4) {
            s = vmlaq_u8(vaddq_u8(digit(2, 1), digit(3, 0)), s, nine);
        }
        return s;
    }
}

// a sub-block of a base-3 type decoded to codes plus the offset
template <int NPARTS, int SCALE, typename CODES, typename ASK>
FORK_TILE_FN void decode_sub_neon(const uint8_t * sb, CODES & W, const ASK & ask) {
    const uint8_t * pd = sb + scale_bytes(SCALE);
    const uint8x16_t m9 = mul_u8<MUL_9>(), m27 = mul_u8<MUL_27>();
    const small_tables<NPARTS> small;
    // Q[c][h]: digit c of the qh bytes of rows 8h .. 8h+7, two a row
    uint8x16_t Q[4][2];
    for (int h = 0; h < 2; h++) {
        uint8x16_t a[NPARTS], b[NPARTS];
        for (int p = 0; p < NPARTS; p++) {
            const uint8x16_t x = vld1q_u8(pd + p*PART_BYTES + 16*h);
            a[p] = trits2_neon(x, m9);
            b[p] = trits2_neon(vmulq_u8(x, m9), m9);
        }
        two_digits<NPARTS, false>(a, small, m9, Q[0][h], Q[1][h]);
        two_digits<NPARTS, false>(b, small, m9, Q[2][h], Q[3][h]);
        if constexpr (ASK::PLAIN_ROWS) {
            // a copy has a row's two bytes as its block has them: digits 0 and 1 of the first are chunk 0's, 2 and 3 chunk 1's,
            // those of the second chunk 2's and 3's
            const uint8x16_t d0 = Q[0][h], d1 = Q[1][h], d2 = Q[2][h], d3 = Q[3][h];
            Q[0][h] = vtrn1q_u8(d0, d1);
            Q[2][h] = vtrn2q_u8(d0, d1);
            Q[1][h] = vtrn1q_u8(d2, d3);
            Q[3][h] = vtrn2q_u8(d2, d3);
        }
    }
    for (int c = 0; c < 4; c++) {
        ask(c);
        chunk_begin(W, c);
        const uint8_t * quad = pd + 32 + 96*c;
        // the codes of the five digits of 16 bytes
        const auto codes5 = [&](const uint8_t * x, uint8x16_t * w) FORK_INLINE {
            uint8x16_t n3[NPARTS], n2[NPARTS];
            for (int p = 0; p < NPARTS; p++) {
                uint8x16_t f;
                mul_hi_lo(vld1q_u8(x + p*PART_BYTES), m27, n3[p], f);
                n2[p] = trits2_neon(f, m9);
            }
            two_digits<NPARTS, false>(n2, small, m9, w[3], w[4]);
            two_digits<NPARTS, true>(n3, small, m9, w[0], w[1]);
            w[2] = third_digit<NPARTS>(n3, m9);
        };
        unrolled<2>([&](auto half) FORK_INLINE {
            constexpr int h = decltype(half)::value;
            quads_begin<2*h, 2>(W, c);
            // the pair bytes of rows 8h .. 8h+7, two a row: digits 0 and 1 make level 5, 2 and 3 level 6, 4 and the qh
            // digit level 7
            uint8x16_t w[5];
            codes5(quad + 64 + 16*h, w);
            put_levels<3>(W, c, 2*h,     zip1_u16(w[2], w[3]), zip1_u16(w[4], Q[c][h]));
            put_levels<3>(W, c, 2*h + 1, zip2_u16(w[2], w[3]), zip2_u16(w[4], Q[c][h]));
            const uint8x16_t l5[2] = { zip1_u16(w[0], w[1]), zip2_u16(w[0], w[1]) };
            unrolled<2>([&](auto second) FORK_INLINE {
                constexpr int i = decltype(second)::value, k = 2*h + i;
                codes5(quad + 16*k, w);
                put_levels<0>(W, c, k, w[0], w[1]);
                put_levels<1>(W, c, k, w[2], w[3]);
                put_levels<2>(W, c, k, w[4], l5[i]);
            });
            quads_end<2*h, 2>(W, c);
        });
        chunk_end(W, c);
    }
}

// one level of the digit form: code vectors q of the 4 row quads against lane q of every column's activations: a code
// vector is loaded once for the tile's columns
template <int NT, int Q>
static inline void digit_level_neon(const uint8x16_t (&Wc)[4][4][2], const int8x16_t * y, int32x4_t t[NT][4]) {
    for (int k = 0; k < 4; k++) {
        const int8x16_t w = s8(Wc[Q/2][k][Q % 2]);
        for (int j = 0; j < NT; j++) {
            t[j][k] = vdotq_laneq_s32(t[j][k], w, y[j], Q & 3);
        }
    }
}

// NT columns against a decoded sub-block s: column j's 16 sums at o + 16 j += (sum over chunks of sumi * d8) * D (D[0]
// for chunks 0, 1 and D[1] for chunks 2, 3 of SC_F16X2). With a scale a chunk (SC_F16X4) each chunk's sumi * (D[c] * d8) is
// added to them.
// A chunk's 4 NT integer sums are 8 dot products each. They are taken level by level over all the sums, not sum by
// sum, and a column's activations are two plain loads (see DIGIT_TILE_NEON for the timings).
template <int NT, int SCALE>
FORK_TILE_FN void digit_tile_neon(const quad_codes & W, const act_chunk * const * act, int64_t s,
                            const float32x4_t D[n_scales(SCALE)][4], float * o) {
    float32x4_t fsum[NT][4];
    for (int j = 0; j < NT; j++) {
        for (int k = 0; k < 4; k++) {
            fsum[j][k] = SCALE == SC_F16X4 ? vld1q_f32(o + ROWS*j + 4*k) : vdupq_n_f32(0.0f);
        }
    }
    for (int c = 0; c < 4; c++) {
        int8x16_t y0[NT], y1[NT];
        int32x4_t t[NT][4];
        // A column's 4 sums start as copies of one register, and the float sums at a zero made in the register. Against
        // starts that each register loads (own_load, as the one-column kernels do where a copy is an operation) the
        // 2-column tile is 2 to 5 % faster on Neoverse N2 with three compilers, although its copies are operations
        // there: it is 55 instructions shorter (GCC 13.3: 166 for 221). About 10 % on Apple M1.
        for (int j = 0; j < NT; j++) {
            const act_chunk & a = act[j][4*s + c];
            act_vecs(a, y0[j], y1[j]);
            const int32x4_t start = vld1q_s32(a.start);
            for (int k = 0; k < 4; k++) {
                t[j][k] = start;
            }
        }
        digit_level_neon<NT, 0>(W[c], y0, t);
        digit_level_neon<NT, 1>(W[c], y0, t);
        digit_level_neon<NT, 2>(W[c], y0, t);
        digit_level_neon<NT, 3>(W[c], y0, t);
        digit_level_neon<NT, 4>(W[c], y1, t);
        digit_level_neon<NT, 5>(W[c], y1, t);
        digit_level_neon<NT, 6>(W[c], y1, t);
        digit_level_neon<NT, 7>(W[c], y1, t);
        for (int j = 0; j < NT; j++) {
            const float d = act[j][4*s + c].d;
            for (int k = 0; k < 4; k++) {
                if constexpr (SCALE == SC_F16X4) {
                    fsum[j][k] = vfmaq_f32(fsum[j][k], sum_f32(t[j][k]), vmulq_n_f32(D[c][k], d));
                } else {
                    fsum[j][k] = vfmaq_n_f32(fsum[j][k], sum_f32(t[j][k]), d);
                }
            }
        }
        if (SCALE == SC_F16X2 && c == 1) {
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
            float * q = o + ROWS*j + 4*k;
            vst1q_f32(q, SCALE == SC_F16X4 ? fsum[j][k] : vfmaq_f32(vld1q_f32(q), fsum[j][k], D[1][k]));
        }
    }
}

#if defined(GGML_FORK_REPACK_MMLA)

// The digit form with smmla. One smmla multiplies 8 codes of each of two rows with 8 activations of each of two
// columns and adds the four sums to the lanes (r, j), (r, j+1), (r+1, j), (r+1, j+1) of its accumulator: the 32
// products of two dot products in one operation of the same cost (Neoverse N2 and V3 run 2 of either a cycle). The
// columns go in pairs, an odd last one with itself (its second set of sums is dropped: a tile of one column by the dot
// product would need the codes a second time, by row quad), the codes by row pair (pair_codes).

// a chunk of two columns: the activations by two levels (column j in bytes 0..7, column j+1 in bytes 8..15), and what each
// column brings to a sum, in the order of a sum's lanes (j, j+1, j, j+1): the integer sum's start and the chunk scale
struct act_pair {
    int8_t  y[4][16];
    int32_t t0[4];
    float   d[4];
};
// The pairs of n columns. The most chunks of them that a block holds: one sub-block of COL_BLOCK columns, or every
// sub-block of a block that fits in L1 (group_block).
static constexpr int col_pairs(int n) {
    return (n + 1)/2;
}
static constexpr int pair_chunks_max() {
    constexpr int l1 = (int) (GROUP_L1_ACT/(4*sizeof(act_chunk)));
    int m = col_pairs(COL_BLOCK);
    for (int n = 1; n <= COL_BLOCK; n++) {
        m = std::max(m, col_pairs(n)*(l1/n));
    }
    return 4*m;
}
static constexpr int PAIR_CHUNKS = pair_chunks_max();

// two 32-bit values as one word: what a vector gets through general registers takes no slot of the vector units, where
// a load of a lane and a zip take one each
static inline uint64_t two_words(const void * a, const void * b) {
    uint32_t x, y;
    memcpy(&x, a, sizeof(x));
    memcpy(&y, b, sizeof(y));
    return x | (uint64_t) y << 32;
}
static inline void put_two(void * o, uint64_t lo, uint64_t hi) {
    memcpy(o, &lo, sizeof(lo));
    memcpy((char *) o + sizeof(lo), &hi, sizeof(hi));
}

// sub-block s of nc columns by pairs: o[4p + c] = chunk c of columns 2p and 2p+1
static inline void act_pairs_neon(const act_chunk * const * act, int nc, int64_t s, act_pair * o) {
    for (int p = 0; p < col_pairs(nc); p++) {
        const act_chunk * a = act[2*p] + 4*s;
        const act_chunk * b = act[std::min(2*p + 1, nc - 1)] + 4*s;
        for (int c = 0; c < 4; c++) {
            act_pair & q = o[4*p + c];
            int8x16_t a0, a1, b0, b1;
            act_vecs(a[c], a0, a1);
            act_vecs(b[c], b0, b1);
            const int64x2_t a0d = vreinterpretq_s64_s8(a0), a1d = vreinterpretq_s64_s8(a1);
            const int64x2_t b0d = vreinterpretq_s64_s8(b0), b1d = vreinterpretq_s64_s8(b1);
            vst1q_s8(q.y[0], vreinterpretq_s8_s64(vzip1q_s64(a0d, b0d)));
            vst1q_s8(q.y[1], vreinterpretq_s8_s64(vzip2q_s64(a0d, b0d)));
            vst1q_s8(q.y[2], vreinterpretq_s8_s64(vzip1q_s64(a1d, b1d)));
            vst1q_s8(q.y[3], vreinterpretq_s8_s64(vzip2q_s64(a1d, b1d)));
            const uint64_t t0 = two_words(a[c].start, b[c].start), d = two_words(&a[c].d, &b[c].d);
            put_two(q.t0, t0, t0);
            put_two(q.d, d, d);
        }
    }
}

// a sub-block's scales in the order of a pair's sums: Dp[h][i] = row 2i's twice, then row 2i+1's twice; h = 1 for the
// chunks 2, 3 of SC_F16X2 and for all chunks of the others (their Dp[0] is not set), but the chunk's number for SC_F16X4
template <int SCALE>
static inline void pair_scales_neon(const uint8_t * sb, float32x4_t Dp[n_scales(SCALE)][8]) {
    if constexpr (SCALE == SC_GRID) {
        for (int i = 0; i < ROWS/2; i++) {
            const float * a = &ggml_cpu_t3_2_grid[sb[2*i]], * b = &ggml_cpu_t3_2_grid[sb[2*i + 1]];
            put_two(&Dp[1][i], two_words(a, a), two_words(b, b));
        }
    } else {
        constexpr int first = SCALE == SC_F16 ? 1 : 0;
        for (int h = first; h < n_scales(SCALE); h++) {
            const uint8_t * p = sb + 2*ROWS*(h - first);
            for (int j = 0; j < 2; j++) {
                const uint8x16_t x = vld1q_u8(p + 16*j);
                const float16x8_t a = vreinterpretq_f16_u8(zip1_u16(x, x)), b = vreinterpretq_f16_u8(zip2_u16(x, x));
                Dp[h][4*j]     = vcvt_f32_f16(vget_low_f16(a));
                Dp[h][4*j + 1] = vcvt_high_f32_f16(a);
                Dp[h][4*j + 2] = vcvt_f32_f16(vget_low_f16(b));
                Dp[h][4*j + 3] = vcvt_high_f32_f16(b);
            }
        }
    }
}

// NP column pairs against the row pairs r .. r + NR-1 of a decoded sub-block: pair p's four chunks at ap + 4p, its sums
// at o[p] as 8 vectors by row pair, in the lane order above. Every (row, column) sum is formed as digit_tile_neon forms
// it: the integer sums are exact, and the float steps are the same in the same order.
// Two pairs by four row pairs keep 8 integer and 8 float sums in registers, as one pair by eight does, and load each
// vector of codes once for both pairs: 34 loads a chunk of two columns for 45. The operations are the same 52 or so.
// Measured in L1: Neoverse V3 with clang 29.8 cycles for 34.3, N2 with GCC 13.3 and 15.2 29.0 and 29.9 for 29.4 and 31.1.
template <int NP, int NR, int SCALE>
FORK_TILE_FN void pair_tile_neon(const pair_codes & W, int r, const act_pair * ap, const float32x4_t Dp[n_scales(SCALE)][8], float (* o)[2*ROWS]) {
    // (SC_F16X4: the sums themselves, to which every chunk's is added)
    constexpr bool EACH = SCALE == SC_F16X4;
    float32x4_t fsum[NP][NR];
    const auto flush = [&](const float32x4_t * D) {
        for (int p = 0; p < NP; p++) {
            for (int i = 0; i < NR; i++) {
                float * q = o[p] + 4*(r + i);
                vst1q_f32(q, EACH ? fsum[p][i] : vfmaq_f32(vld1q_f32(q), fsum[p][i], D[r + i]));
            }
        }
    };
    const auto clear = [&] {
        for (int p = 0; p < NP; p++) {
            for (int i = 0; i < NR; i++) {
                fsum[p][i] = EACH ? vld1q_f32(o[p] + 4*(r + i)) : zero_f32();
            }
        }
    };
    clear();
    for (int c = 0; c < 4; c++) {
        // each sum loads its start (own_load): copies of one loaded register are 4 to 6 % of the tile's time on
        // Neoverse N2, where a copy is an operation
        int32x4_t t[NP][NR];
        for (int p = 0; p < NP; p++) {
            for (int i = 0; i < NR; i++) {
                t[p][i] = vld1q_s32(own_load(ap[4*p + c].t0));
            }
        }
        for (int e = 0; e < 4; e++) {
            int8x16_t y[NP];
            for (int p = 0; p < NP; p++) {
                y[p] = vld1q_s8(ap[4*p + c].y[e]);
            }
            for (int i = 0; i < NR; i++) {
                const int8x16_t w = s8(W[c][e][r + i]);
                for (int p = 0; p < NP; p++) {
                    t[p][i] = vmmlaq_s32(t[p][i], w, y[p]);
                }
            }
        }
        for (int p = 0; p < NP; p++) {
            const float32x4_t d = vld1q_f32(ap[4*p + c].d);
            for (int i = 0; i < NR; i++) {
                if constexpr (EACH) {
                    fsum[p][i] = vfmaq_f32(fsum[p][i], sum_f32(t[p][i]), vmulq_f32(Dp[c][r + i], d));
                } else {
                    fsum[p][i] = vfmaq_f32(fsum[p][i], sum_f32(t[p][i]), d);
                }
            }
        }
        if (SCALE == SC_F16X2 && c == 1) {
            flush(Dp[0]);
            clear();
        }
    }
    flush(Dp[1]);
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
// x_n = 5^n f mod 256. One column takes the telescoped form, without a digit, where bytes have no multiply for the high
// half (MUL_HIGH; with it the digits are as cheap): 5 x_n - x_{n+1} = 256 d_n, so the two
// chains A = sum of x_n y and B = sum of x_{n+1} y give the sum of d y exactly, as (5 A - B) / 256, and the offset 2
// comes off with the activations' sum. Without the int8 matrix multiply extension the bytes go in biased by 128, as
// signed bytes (tele_bytes): 5 (x_n - 128) - (x_{n+1} - 128) = 256 (d_n - 2), so the chains give the codes' sum.
// Weights 4q .. 4q+3 of a chunk: digit q of the A bytes (q < 3), digit q - 3 of the B bytes (q < 6), digit q - 6 of the
// pair bytes; the activations are in order (act_row natural), so lane q of (y0, y1) as for the base-3 types.

// the three masks of the chunk at cd
struct p5_masks {
    // mask m in the bytes 8..15 of its vector: the 16 bytes that end with the mask, a read inside the chunk
    uint8x16_t m[3];
    explicit p5_masks(const uint8_t * cd) {
        for (int i = 0; i < 3; i++) {
            m[i] = vld1q_u8(cd + 120 + 8*i);
        }
    }
};
static_assert(120 + 8*2 + 16 == P5_CHUNK, "the last mask ends the chunk");

alignas(16) static const uint8_t k_pair_mask[16] = {
    0xE0, 0xE0, 0xE0, 0xE0, 0xE0, 0xE0, 0xE0, 0xE0, 0xE0, 0xE0, 0xE0, 0xE0, 0xE0, 0xE0, 0xE0, 0xE0,
};
// the pair bytes P << 3 of row quad k of a P5 chunk: bit 3 from bit 0 of the A byte, bit 4 from the B byte's,
// bits 5..7 from the three masks (bit 4r + j of mask m is bit m of row r's pair j's high field)
static inline uint8x16_t p5_pairs_neon(const p5_masks & pm, uint8x16_t a, uint8x16_t b, int k) {
    static const uint8_t k_bits[16] = { 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128 };
    // bytes 8 + 2k and 9 + 2k of a mask's vector, eight times each: its bits 16k .. 16k+15, a byte for every bit
    static const uint8_t k_idx[4][16] = {
        {  8,  8,  8,  8,  8,  8,  8,  8,  9,  9,  9,  9,  9,  9,  9,  9 },
        { 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11 },
        { 12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13 },
        { 14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15 },
    };
    // bit 0 of a under b, moved up 3: bits 3 and 4. Bits 5 to 7 hold bits of b until the masks' bits replace them.
    uint8x16_t p = vshlq_n_u8(vsliq_n_u8(a, b, 1), 3);
    for (int m = 0; m < 3; m++) {
        const uint8x16_t bytes = vqtbl1q_u8(pm.m[m], vld1q_u8(k_idx[k]));
        const uint8x16_t bm = vtstq_u8(bytes, vld1q_u8(k_bits));
        // bit 5 + m from the mask (all ones or zero a byte), the other bits as they are
        p = insert_bits(p, bm, byte_mask(5 + m));
    }
    return p;
}

// A copy of plain rows has the rows' pair fields as they are, 48 bits a row and 12 of them a chunk, in the place of the masks:
// those of row quad k with chunk k, the rows' first 32 bits, then their last 16. The 3 bits of row quad k's pairs in chunk c, in
// bits 5..7 of their bytes, other bits below them
static inline uint8x16_t p5_field_bits(const uint8_t * pd, int c, int k) {
    static const uint8_t k_idx[16]   = { 0, 0, 16, 1, 4, 4, 20, 5, 8, 8, 24, 9, 12, 12, 28, 13 };
    static const int8_t  k_shift[16] = { 5, 2, 0, 4, 5, 2, 0, 4, 5, 2, 0, 4, 5, 2, 0, 4 };
    const uint8_t * f = pd + P5_CHUNK*k + 128;
    // the chunk's 12 bits at the bottom of the rows' lanes, others above them
    uint32x4_t x = vreinterpretq_u32_u8(vld1q_u8(f));
    if (c >= 2) {
        const uint16x4_t last = vreinterpret_u16_u8(vld1_u8(f + 16));
        x = c == 2 ? vsraq_n_u32(vshll_n_u16(last, 8), x, 24) : vshrq_n_u32(vmovl_u16(last), 4);
    } else if (c == 1) {
        x = vshrq_n_u32(x, 12);
    }
    // pair 2 lies across two bytes, and in one of the lane shifted by a bit
    const uint8x16x2_t t = { { vreinterpretq_u8_u32(x), vreinterpretq_u8_u32(vshrq_n_u32(x, 1)) } };
    return vshlq_u8(vqtbl2q_u8(t, vld1q_u8(k_idx)), vld1q_s8(k_shift));
}
// the pair bytes from it
static inline uint8x16_t p5_pairs_plain(const uint8_t * pd, uint8x16_t a, uint8x16_t b, int c, int k) {
    return insert_bits(vshlq_n_u8(vsliq_n_u8(a, b, 1), 3), p5_field_bits(pd, c, k), vld1q_u8(own_load(k_pair_mask)));
}

// P5_4 keeps weights 24 .. 31 of a chunk in 19 bits X: bit 0 of its 8 code bytes, then 11 bits of the block's field. A copy of
// plain rows has a row's 44 bits of a sub-block where P5_1's has the pair field, and the code bytes as they are. X's low 14 bits
// are the fraction S of six digits, the other 5 the pair P of the last two.
// The numbers of two digits, 5 d + e, of row quad k of chunk c, four bytes a row: weights 24, 25 | 26, 27 | 28, 29 | 30, 31. So the
// first digits are weights 24, 26, 28, 30 and the second ones 25, 27, 29, 31, and the activations have that order (act_row)
FORK_TILE_FN uint8x16_t p5_4_numbers(const uint8_t * pd, uint8x16_t a, uint8x16_t b, int c, int k) {
    alignas(16) static const uint32_t k_num[4][4] = {
        { 0x08040201, 0x08040201, 0x08040201, 0x08040201 },  // the weights of a code byte's bit
        { 0x04E20002, 0x04E20002, 0x04E20002, 0x04E20002 },  // 2 and 2*5^4
        { 0x0007FF00, 0x0007FF00, 0x0007FF00, 0x0007FF00 },  // the field's bits of X
        { 0x7C007FFF, 0x7C007FFF, 0x7C007FFF, 0x7C007FFF },
    };
    const auto num = [&](int i) FORK_INLINE { return vld1q_u32(own_load(k_num[i])); };
    // the chunk's 11 bits in bits 8 .. 18, others around them
    const uint8_t * f = pd + P5_CHUNK*k + 128;
    uint32x4_t x;
    if (c < 2) {
        x = vreinterpretq_u32_u8(vld1q_u8(f));
        x = c == 0 ? vshlq_n_u32(x, 8) : vshrq_n_u32(x, 3);
    } else {
        const uint32x4_t last = vmovl_u16(vreinterpret_u16_u8(vld1_u8(f + 16)));
        x = c == 2 ? vsliq_n_u32(vshrq_n_u32(vreinterpretq_u32_u8(vld1q_u8(f)), 14), last, 18) : vshlq_n_u32(last, 7);
    }
    const uint8x16_t low = vandq_u8(vsliq_n_u8(a, b, 4), vdupq_n_u8(0x11));
    x = vdotq_u32(vandq_u32(x, num(2)), low, vreinterpretq_u8_u32(num(0)));
    // fractions of 15 bits: S and 625 S, what is left of S behind four digits. Doubled products' high halves are their digits
    const int16x8_t  m25 = vdupq_n_s16(25);
    const uint16x8_t xx  = vreinterpretq_u16_u32(x);
    const uint16x8_t s0  = vandq_u16(vmulq_u16(vtrn1q_u16(xx, xx), vreinterpretq_u16_u32(num(1))), vdupq_n_u16(0x7FFF));
    const int16x8_t  n0  = vqdmulhq_s16(vreinterpretq_s16_u16(s0), m25);
    // S behind two digits, and P in the upper halves
    const uint32x4_t s1  = vreinterpretq_u32_u16(vmulq_u16(s0, vreinterpretq_u16_s16(m25)));
    const uint32x4_t sp  = vandq_u32(vsliq_n_u32(s1, vshrq_n_u32(x, 4), 16), num(3));
    const int16x8_t  n1  = vqdmulhq_s16(vreinterpretq_s16_u32(sp), m25);
    return vreinterpretq_u8_s16(vsliq_n_s16(n0, n1, 8));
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

// A chunk's two chains end as B - 5 A = -256 S, S the chunk's sum of codes. S comes from that as a float without a shift
// or a conversion: B starts at the bits of the float 2^15 + 2^14, whose last bit is 1/256, so that B - 5 A is the bits
// of the float 2^15 + 2^14 - S for |S| < 2^14, and taking that from 2^15 + 2^14 is exact: the value a conversion of S
// gives, and so the same bits in every result.
static constexpr int32_t TELE_BIAS_BITS = 0x47400000;
static constexpr float   TELE_BIAS      = 49152.0f;
// the largest sum: 32 weights, codes to 2 either way, activations to 127
static_assert(32*2*128 < (1 << 14), "a P5 chunk's sum of codes fits under the bias");
static inline float32x4_t tele_f32(int32x4_t q) {
    return vsubq_f32(vdupq_n_f32(TELE_BIAS), vreinterpretq_f32_s32(q));
}

// One level of a telescoped sum, the 4 row quads side by side: A += x y, x *= m, B += x y, against lane LANE of y.
// A row quad's sums are chains of dot products and its x is a chain of multiplies. Written a level at a time over the
// 4 quads, a core has 8 dot products and 4 multiplies to run at any time. Against quad by quad, one column measured
// 1.00 to 1.10 on Neoverse N2 (GCC 13.3 and 15.2, clang 21) and 0.96 to 1.05 on Apple M1. (A dot product passes its sum
// on in 1 cycle on Neoverse N2 and V3, which run 2 a cycle, and in 3 on the M1, which runs 4.)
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

// the two digits of the numbers 0 .. 24, less by an offset
struct pent_table {
    uint8_t d[2][32];
};
static constexpr pent_table make_pent_table(int offset) {
    pent_table t = {};
    for (int i = 0; i < 25; i++) {
        t.d[0][i] = (uint8_t) (i/5 - offset);
        t.d[1][i] = (uint8_t) (i % 5 - offset);
    }
    return t;
}
alignas(16) static constexpr pent_table k_pents      = make_pent_table(0);
alignas(16) static constexpr pent_table k_pent_codes = make_pent_table(2);

// one column of a P5 group, telescoped
template <int SCALE, bool PLAIN>
static FORK_NOINLINE void group_dot1_p5_neon(const uint8_t * grp, int64_t nsub, const act_chunk * act, float * out, const read_order & order) {
    constexpr size_t SCALE_BYTES = scale_bytes(SCALE);
    constexpr size_t SB_BYTES    = SCALE_BYTES + P5_PART_BYTES;
    constexpr int offset = TELE_UNSIGNED ? code_offset(P5) : 0;
    // copies of P5_4's rows: the last 8 weights of a chunk as digits, with the offset that the chains leave
    constexpr bool NUMBERS = PLAIN && SCALE == SC_F16X2;
    const pent_table & pents = TELE_UNSIGNED ? k_pents : k_pent_codes;
    const uint8x16_t kfe    = byte_mask(MASK_FE);
    const uint8x16_t five   = mul_u8<MUL_5>();
    const int32x4_t  five32 = vld1q_s32(own_load(k_five_s32));
    float32x4_t acc[4];
    for (int k = 0; k < 4; k++) {
        acc[k] = zero_f32();
    }
    for (int64_t s = 0; s < nsub; s++) {
        const uint8_t * sb = grp + s*SB_BYTES;
        const ask_lines<P5, SB_BYTES, true, PLAIN> ask(order, sb, s);
        float32x4_t D[2][4];
        sub_scales_neon<SCALE>(sb, D);
        float32x4_t fsum[4];
        for (int k = 0; k < 4; k++) {
            fsum[k] = zero_f32();
        }
        for (int c = 0; c < 4; c++) {
            ask(c);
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
                xp[k] = NUMBERS ? p5_4_numbers(sb + SCALE_BYTES, a, b, c, k) :
                        tele_bytes(PLAIN ? p5_pairs_plain(sb + SCALE_BYTES, a, b, c, k) : p5_pairs_neon(pm, a, b, k));
                A[k]  = zero_s32();
                B[k]  = start_get(start);
            }
            telescope_level_neon<0>(xa, five, y0, A, B);
            telescope_level_neon<1>(xa, five, y0, A, B);
            telescope_level_neon<2>(xa, five, y0, A, B);
            telescope_level_neon<3>(xb, five, y0, A, B);
            telescope_level_neon<0>(xb, five, y1, A, B);
            telescope_level_neon<1>(xb, five, y1, A, B);
            if constexpr (NUMBERS) {
                for (int k = 0; k < 4; k++) {
                    int32x4_t t = vdotq_laneq_s32(zero_s32(), s8(vqtbl2q_u8(table2(pents.d[0]), xp[k])), y1, 2);
                    t    = vdotq_laneq_s32(t, s8(vqtbl2q_u8(table2(pents.d[1]), xp[k])), y1, 3);
                    B[k] = vsubq_s32(B[k], vshlq_n_s32(t, 8));
                }
            } else {
                telescope_level_neon<2>(xp, five, y1, A, B);
                telescope_level_neon<3>(xp, five, y1, A, B);
            }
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

// The digits of P5's fraction bytes: 25 x = 256 N + f, N the number of the first two digits (0 .. 24), split by table, and
// f the fraction of the third: its digit is (5 f) >> 8, without SVE2's multiply f + f/4 halved, then the top three bits.
// Nine operations for three digits (five with SVE2) where a digit at a time takes eleven. (k_pents)
// a P5 sub-block's digits (codes plus 2)
template <int SCALE, typename CODES, typename ASK>
FORK_TILE_FN void decode_sub_p5_neon(const uint8_t * sb, CODES & W, const ASK & ask) {
    const uint8x16_t kfe = byte_mask(MASK_FE), m25 = mul_u8<MUL_25>(), m5 = MUL_HIGH ? mul_u8<MUL_5>() : m25;
    for (int c = 0; c < 4; c++) {
        ask(c);
        chunk_begin(W, c);
        const uint8_t * cd = sb + scale_bytes(SCALE) + P5_CHUNK*c;
        const p5_masks pm(cd);
        unrolled<4>([&](auto quad) FORK_INLINE {
            constexpr int k = decltype(quad)::value;
            quads_begin<k, 1>(W, c);
            const uint8x16_t a = vld1q_u8(cd + 16*k), b = vld1q_u8(cd + 64 + 16*k);
            // d[0 .. 2]: weights 4n .. 4n+3 of the A bytes; d[3 .. 5]: 12 + 4n .. of the B bytes
            uint8x16_t d[6];
            for (int i = 0; i < 2; i++) {
                uint8x16_t n2, f;
                mul_hi_lo(vandq_u8(i ? b : a, kfe), m25, n2, f);
                d[3*i]     = vqtbl2q_u8(table2(k_pents.d[0]), n2);
                d[3*i + 1] = vqtbl2q_u8(table2(k_pents.d[1]), n2);
                d[3*i + 2] = MUL_HIGH ? mul_high(f, m5) : vshrq_n_u8(vhaddq_u8(f, vshrq_n_u8(f, 2)), 5);
            }
            const uint8x16_t n2 = ASK::PLAIN_ROWS && SCALE == SC_F16X2 ? p5_4_numbers(sb + scale_bytes(SCALE), a, b, c, k) :
                mul_high(ASK::PLAIN_ROWS ? p5_pairs_plain(sb + scale_bytes(SCALE), a, b, c, k) : p5_pairs_neon(pm, a, b, k), m25);
            put_levels<0>(W, c, k, d[0], d[1]);
            put_levels<1>(W, c, k, d[2], d[3]);
            put_levels<2>(W, c, k, d[4], d[5]);
            put_levels<3>(W, c, k, vqtbl2q_u8(table2(k_pents.d[0]), n2), vqtbl2q_u8(table2(k_pents.d[1]), n2));
            quads_end<k, 1>(W, c);
        });
        chunk_end(W, c);
    }
}

// The four numbers of row quad K of the V5 chunk at cd, seven operations, and their digits, two a number: d by table, e = N - 5 d.
template <int K>
static inline void v5_numbers(const uint8_t * cd, uint8x16_t low5, uint8x16_t low4, uint8x16_t bit4, uint8x16_t n[4]) {
    const uint8x16_t p = vld1q_u8(cd + 16*K), q = vld1q_u8(cd + 64 + 16*K), h = vld1q_u8(cd + 128 + 16*(K & 1));
    n[0] = vandq_u8(p, low5);
    n[1] = vandq_u8(q, low5);
    n[2] = insert_bits(K < 2 ? vandq_u8(h, low4) : vshrq_n_u8(h, 4), vshrq_n_u8(q, 1), bit4);
    n[3] = vshrq_n_u8(vsriq_n_u8(p, q, 3), 3);
}
template <int SCALE, typename CODES, typename ASK>
FORK_TILE_FN void decode_sub_v5_neon(const uint8_t * sb, CODES & W, const ASK & ask) {
    const uint8x16_t low5 = byte_mask(MASK_LOW5), low4 = byte_mask(MASK_LOW), bit4 = byte_mask(4), five = mul_u8<MUL_5>();
    const uint8x16x2_t fifth = table2(k_pents.d[0]);
    for (int c = 0; c < 4; c++) {
        ask(c);
        chunk_begin(W, c);
        const uint8_t * cd = sb + scale_bytes(SCALE) + V5_CHUNK*c;
        unrolled<4>([&](auto quad) FORK_INLINE {
            constexpr int k = decltype(quad)::value;
            quads_begin<k, 1>(W, c);
            uint8x16_t n[4];
            v5_numbers<k>(cd, low5, low4, bit4, n);
            unrolled<4>([&](auto pair) FORK_INLINE {
                constexpr int i = decltype(pair)::value;
                const uint8x16_t d = vqtbl2q_u8(fifth, n[i]);
                put_levels<i>(W, c, k, d, vmlsq_u8(n[i], d, five));
            });
            quads_end<k, 1>(W, c);
        });
        chunk_end(W, c);
    }
}

// The three numbers of row quad K of the V3 chunk at cd, five operations (four for the last), and their digits by table.
template <int K>
static inline void v3_numbers(const uint8_t * cd, uint8x16_t low5, uint8x16_t low4, uint8x16_t n[3]) {
    const uint8x16_t p = vld1q_u8(cd + 16*K), h = vld1q_u8(cd + 64 + 16*(K & 1)), q = vld1q_u8(cd + 96);
    n[0] = vandq_u8(p, low5);
    n[1] = vshrq_n_u8(vsriq_n_u8(p, K < 3 ? vshlq_n_u8(q, 6 - 2*K) : q, 3), 3);
    n[2] = K < 2 ? vandq_u8(h, low4) : vshrq_n_u8(h, 4);
}
template <int SCALE, typename CODES, typename ASK>
FORK_TILE_FN void decode_sub_v3_neon(const uint8_t * sb, CODES & W, const ASK & ask) {
    const uint8x16_t low5 = byte_mask(MASK_LOW5), low4 = byte_mask(MASK_LOW);
    const uint8x16x2_t t0 = table2(k_trits[0].d3[0]), t1 = table2(k_trits[0].d3[1]), t2 = table2(k_trits[0].d3[2]);
    const uint8x16_t   s0 = vld1q_u8(own_load(k_trits[0].d2[0])), s1 = vld1q_u8(own_load(k_trits[0].d2[1]));
    for (int c = 0; c < 4; c++) {
        ask(c);
        chunk_begin(W, c);
        const uint8_t * cd = sb + scale_bytes(SCALE) + V3_CHUNK*c;
        unrolled<4>([&](auto quad) FORK_INLINE {
            constexpr int k = decltype(quad)::value;
            quads_begin<k, 1>(W, c);
            uint8x16_t n[3];
            v3_numbers<k>(cd, low5, low4, n);
            put_levels<0>(W, c, k, vqtbl2q_u8(t0, n[0]), vqtbl2q_u8(t1, n[0]));
            put_levels<1>(W, c, k, vqtbl2q_u8(t2, n[0]), vqtbl2q_u8(t0, n[1]));
            put_levels<2>(W, c, k, vqtbl2q_u8(t1, n[1]), vqtbl2q_u8(t2, n[1]));
            put_levels<3>(W, c, k, vqtbl1q_u8(s0, n[2]), vqtbl1q_u8(s1, n[2]));
            quads_end<k, 1>(W, c);
        });
        chunk_end(W, c);
    }
}

// The four numbers of row quad K of the V9 chunk at cd, seven or eight operations, and their codes: d = 57 N >> 9, e = N - 9 d.
template <int K>
static inline void v9_numbers(const uint8_t * cd, uint8x16_t low7, uint8x16_t n[4]) {
    const uint8x16_t p = vld1q_u8(cd + 16*K), q = vld1q_u8(cd + 64 + 16*K), r = vld1q_u8(cd + 128 + 16*K), h = vld1q_u8(cd + 192 + 16*(K & 1));
    n[0] = vandq_u8(p, low7);
    n[1] = vandq_u8(q, low7);
    n[2] = vandq_u8(r, low7);
    n[3] = vsriq_n_u8(vshrq_n_u8(vsriq_n_u8(r, vsriq_n_u8(q, p, 1), 1), 1), K < 2 ? vshlq_n_u8(h, 4) : h, 4);
}
template <int SCALE, typename CODES, typename ASK>
FORK_TILE_FN void decode_sub_v9_neon(const uint8_t * sb, CODES & W, const ASK & ask) {
    const uint8x16_t low7 = byte_mask(MASK_LOW7), nine = mul_u8<MUL_9>(), m57 = mul_u8<MUL_57>();
    for (int c = 0; c < 4; c++) {
        ask(c);
        chunk_begin(W, c);
        const uint8_t * cd = sb + scale_bytes(SCALE) + V9_CHUNK*c;
        unrolled<4>([&](auto quad) FORK_INLINE {
            constexpr int k = decltype(quad)::value;
            quads_begin<k, 1>(W, c);
            uint8x16_t n[4];
            v9_numbers<k>(cd, low7, n);
            unrolled<4>([&](auto pair) FORK_INLINE {
                constexpr int i = decltype(pair)::value;
                const uint8x16_t d = vshrq_n_u8(mul_high(n[i], m57), 1);
                put_levels<i>(W, c, k, d, vmlsq_u8(n[i], d, nine));
            });
            quads_end<k, 1>(W, c);
        });
        chunk_end(W, c);
    }
}

// U5: row quad k of code vector q of chunk c = the low (k < 2) or high nibbles of bytes 16 (k % 2) .. of its nibble array, with
// bit 4 from bit q of bit-4 bytes 16k .. 16k+15: a test of that bit gives all ones or zero, and a bit select takes
// its bit 4 and the nibble's other bits (three operations with the nibble's)
static inline uint8x16_t u5_codes_neon(const uint8_t * cd, int q, int k, uint8x16_t hb) {
    const uint8x16_t nib = vld1q_u8(cd + 32*q + 16*(k & 1));
    const uint8x16_t n   = k < 2 ? vandq_u8(nib, vdupq_n_u8(0x0F)) : vshrq_n_u8(nib, 4);
    const uint8x16_t h   = vtstq_u8(hb, vdupq_n_u8((uint8_t) (1 << q)));
    return insert_bits(n, h, vdupq_n_u8(0x10));
}

template <int SCALE>
static void decode_sub_u5_neon(const uint8_t * sb, quad_codes & W) {
    for (int c = 0; c < 4; c++) {
        const uint8_t * cd = sb + scale_bytes(SCALE) + U5_CHUNK*c;
        for (int k = 0; k < 4; k++) {
            const uint8x16_t hb = vld1q_u8(cd + 256 + 16*k);
            for (int q = 0; q < 8; q++) {
                W[c][q/2][k][q % 2] = u5_codes_neon(cd, q, k, hb);
            }
        }
    }
}

// One column takes a 5-bit field u as the signed byte u - 16: the field's nibble under a high nibble of ones when bit
// 4 is clear. That is two operations a vector (a test of the inverted bit 4, then a bit select for the low nibbles or
// a shift-insert for the high ones) where the code u takes three. The level u - 13 is that byte + 3, and the 3 goes
// with the activations' sum into the start of the chunk's sum (start_offset): the same integer sum. Q5_0's u - 16 is that byte.

// vectors Q of the 4 row quads of a U5 chunk (nhb: the inverted bit-4 bytes) against lane Q of one column, side by side
// (one column of U27_1 and U27_2 against quad by quad: 1.04 to 1.10 on Neoverse N2, 1.01 to 1.03 on Apple M1)
template <int Q>
static inline void u5_level_neon(const uint8_t * cd, const uint8x16_t nhb[4], uint8x16_t low, int8x16_t y, int32x4_t t[4]) {
    const uint8x16_t bit = byte_mask(Q);
    for (int k = 0; k < 4; k++) {
        const uint8x16_t nib = vld1q_u8(cd + 32*Q + 16*(k & 1));
        const uint8x16_t top = vtstq_u8(nhb[k], bit);
        const uint8x16_t w   = k < 2 ? insert_bits(top, nib, low) : vsriq_n_u8(top, nib, 4);
        t[k] = vdotq_laneq_s32(t[k], s8(w), y, Q & 3);
    }
}

// The same signed bytes for the digit form (several columns): u - 16, two operations a code vector where the code u
// takes three. The tiles' sums then start with start_offset(U5): the same integer sums.
template <int SCALE, typename ASK>
static void decode_sub_u5s_neon(const uint8_t * sb, quad_codes & W, const ASK & ask) {
    for (int c = 0; c < 4; c++) {
        ask(c);
        const uint8_t * cd = sb + scale_bytes(SCALE) + U5_CHUNK*c;
        const uint8x16_t ones = byte_mask(MASK_ONES), low = byte_mask(MASK_LOW);
        uint8x16_t nhb[4];
        for (int k = 0; k < 4; k++) {
            nhb[k] = veorq_u8(vld1q_u8(cd + 256 + 16*k), ones);
        }
        for (int e = 0; e < 4; e++) {
            const uint8x16_t bit[2] = { byte_mask(2*e), byte_mask(2*e + 1) };
            for (int k = 0; k < 4; k++) {
                uint8x16_t w[2];
                for (int i = 0; i < 2; i++) {
                    const uint8x16_t nib = vld1q_u8(cd + 64*e + 32*i + 16*(k & 1));
                    const uint8x16_t top = vtstq_u8(nhb[k], bit[i]);
                    w[i] = k < 2 ? insert_bits(top, nib, low) : vsriq_n_u8(top, nib, 4);
                }
                store_two(W[c][e][k], w[0], w[1]);
            }
        }
    }
}

// The same by row pair. The nibble bytes of two levels go side by side before they are split into low and high, so a zip
// serves two row quads, and a row's bit-4 byte stands under both levels, where the test takes another bit of it.
template <int SCALE, typename ASK>
static void decode_sub_u5s_neon(const uint8_t * sb, pair_codes & W, const ASK & ask) {
    // bit 2e under a row's level 2e, bit 2e+1 under its level 2e+1
    alignas(16) static const uint8_t k_level_bits[4][16] = {
        {  1,  1,  1,  1,   2,   2,   2,   2,  1,  1,  1,  1,   2,   2,   2,   2 },
        {  4,  4,  4,  4,   8,   8,   8,   8,  4,  4,  4,  4,   8,   8,   8,   8 },
        { 16, 16, 16, 16,  32,  32,  32,  32, 16, 16, 16, 16,  32,  32,  32,  32 },
        { 64, 64, 64, 64, 128, 128, 128, 128, 64, 64, 64, 64, 128, 128, 128, 128 },
    };
    const uint8x16_t ones = byte_mask(MASK_ONES), low = byte_mask(MASK_LOW);
    for (int c = 0; c < 4; c++) {
        ask(c);
        const uint8_t * cd = sb + scale_bytes(SCALE) + U5_CHUNK*c;
        uint8x16_t nhb[8];
        for (int k = 0; k < 4; k++) {
            const uint8x16_t b = veorq_u8(vld1q_u8(cd + 256 + 16*k), ones);
            nhb[2*k]     = zip1_u32(b, b);
            nhb[2*k + 1] = zip2_u32(b, b);
        }
        for (int e = 0; e < 4; e++) {
            const uint8x16_t bit = vld1q_u8(own_load(k_level_bits[e]));
            // rows 4m .. 4m+3 are the low nibbles of these bytes, rows 4m+8 .. 4m+11 the high ones
            for (int m = 0; m < 2; m++) {
                const uint8x16_t a = vld1q_u8(cd + 64*e + 16*m), b = vld1q_u8(cd + 64*e + 32 + 16*m);
                const uint8x16_t nib[2] = { zip1_u32(a, b), zip2_u32(a, b) };
                uint8x16_t w[2], v[2];
                for (int h = 0; h < 2; h++) {
                    w[h] = insert_bits(vtstq_u8(nhb[2*m + h], bit), nib[h], low);
                    v[h] = vsriq_n_u8(vtstq_u8(nhb[4 + 2*m + h], bit), nib[h], 4);
                }
                store_two(W[c][e] + 2*m, w[0], w[1]);
                store_two(W[c][e] + 4 + 2*m, v[0], v[1]);
            }
        }
    }
}

// the scales of row quad k of chunk c where every chunk has its own (SC_F16X4), times a column's
static inline float32x4_t chunk_scale_neon(const uint8_t * sb, int c, int k, float d) {
    return vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u8(vld1_u8(sb + 2*ROWS*c + 8*k))), d);
}

// one column of a U5 or Q5 group: each row quad's 8 vectors unpacked into registers and used at once (the digit form's
// sums and float order)
template <int NPARTS, int SCALE, bool PLAIN>
static FORK_NOINLINE void group_dot1_u5_neon(const uint8_t * grp, int64_t nsub, const act_chunk * act, float * out, const read_order & order) {
    constexpr size_t SB_BYTES = scale_bytes(SCALE) + U5_PART_BYTES;
    float32x4_t acc[4];
    for (int k = 0; k < 4; k++) {
        acc[k] = zero_f32();
    }
    for (int64_t s = 0; s < nsub; s++) {
        const uint8_t * sb = grp + s*SB_BYTES;
        const ask_lines<NPARTS, SB_BYTES, true, PLAIN> ask(order, sb, s);
        float32x4_t D[2][4];
        if constexpr (SCALE != SC_F16X4) {
            sub_scales_neon<SCALE>(sb, D);
        }
        float32x4_t fsum[4];
        for (int k = 0; k < 4; k++) {
            fsum[k] = zero_f32();
        }
        for (int c = 0; c < 4; c++) {
            ask(c);
            const act_chunk & a = act[4*s + c];
            int8x16_t y0, y1;
            act_vecs(a, y0, y1);
            const uint8_t * cd = sb + scale_bytes(SCALE) + U5_CHUNK*c;
            // the sums' start is stored once and loaded by each (own_load)
            start_s32 start;
            start_set(start, SUM_BIAS_BITS - start_offset(NPARTS)*a.ysum);
            // the bit-4 bytes inverted: by an exclusive or with ones that the compiler does not know (byte_mask)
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
                if constexpr (SCALE == SC_F16X4) {
                    acc[k] = vfmaq_f32(acc[k], sum_f32(t[k]), chunk_scale_neon(sb, c, k, a.d));
                } else {
                    fsum[k] = vfmaq_n_f32(fsum[k], sum_f32(t[k]), a.d);
                }
            }
            if (SCALE == SC_F16X2 && c == 1) {
                for (int k = 0; k < 4; k++) {
                    acc[k]  = vfmaq_f32(acc[k], fsum[k], D[0][k]);
                    fsum[k] = zero_f32();
                }
            }
        }
        for (int k = 0; k < 4 && SCALE != SC_F16X4; k++) {
            acc[k] = vfmaq_f32(acc[k], fsum[k], D[1][k]);
        }
    }
    for (int k = 0; k < 4; k++) {
        vst1q_f32(out + 4*k, acc[k]);
    }
}

// The codes of a Q8 sub-block, which lie as the tile reads them
#if defined(GGML_FORK_REPACK_MMLA)
typedef pair_codes tile_codes;
#else
typedef quad_codes tile_codes;
#endif
static_assert(sizeof(tile_codes) == Q8_PART_BYTES, "a Q8 sub-block's weights are its codes");
template <int SCALE>
static inline const tile_codes & q8_codes(const uint8_t * sb) {
    return *(const tile_codes *) (sb + scale_bytes(SCALE));
}

#if defined(GGML_FORK_REPACK_MMLA)
// where the two halves of a row's sum start (start_offset(Q8) is 0), for two rows
alignas(16) static const int32_t k_pair_start[4] = { SUM_BIAS_BITS, 0, SUM_BIAS_BITS, 0 };
static_assert(start_offset(Q8) == 0, "the weights as they are");
#endif

// one column of a Q8 group
template <int SCALE, bool PLAIN>
static FORK_NOINLINE void group_dot1_q8_neon(const uint8_t * grp, int64_t nsub, const act_chunk * act, float * out, const read_order & order) {
    static_assert(SCALE == SC_F16X4 || SCALE == SC_F16, "a scale for each chunk or for the sub-block");
    constexpr size_t SB_BYTES = scale_bytes(SCALE) + Q8_PART_BYTES;
    float32x4_t acc[4];
    for (int k = 0; k < 4; k++) {
        acc[k] = zero_f32();
    }
    for (int64_t s = 0; s < nsub; s++) {
        const uint8_t * sb = grp + s*SB_BYTES;
        const ask_lines<Q8, SB_BYTES, true, PLAIN> ask(order, sb, s);
        const tile_codes & W = q8_codes<SCALE>(sb);
        float32x4_t D[2][4], fsum[4];
        if constexpr (SCALE != SC_F16X4) {
            sub_scales_neon<SCALE>(sb, D);
            for (int k = 0; k < 4; k++) {
                fsum[k] = zero_f32();
            }
        }
        for (int c = 0; c < 4; c++) {
            ask(c);
            const act_chunk & a = act[4*s + c];
            int32x4_t t[4];
#if defined(GGML_FORK_REPACK_MMLA)
            // two sums a row, of the first and the last four of every eight weights
            int32x4_t u[8];
            for (int i = 0; i < 8; i++) {
                u[i] = vld1q_s32(own_load(k_pair_start));
            }
            for (int e = 0; e < 4; e++) {
                const int8x16_t y = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (a.y4 + 2*e)));
                for (int i = 0; i < 8; i++) {
                    u[i] = vdotq_s32(u[i], s8(W[c][e][i]), y);
                }
            }
            for (int k = 0; k < 4; k++) {
                t[k] = vpaddq_s32(u[2*k], u[2*k + 1]);
            }
#else
            int8x16_t y0, y1;
            act_vecs(a, y0, y1);
            for (int k = 0; k < 4; k++) {
                t[k] = vld1q_s32(own_load(a.start));
            }
            digit_level_neon<1, 0>(W[c], &y0, &t);
            digit_level_neon<1, 1>(W[c], &y0, &t);
            digit_level_neon<1, 2>(W[c], &y0, &t);
            digit_level_neon<1, 3>(W[c], &y0, &t);
            digit_level_neon<1, 4>(W[c], &y1, &t);
            digit_level_neon<1, 5>(W[c], &y1, &t);
            digit_level_neon<1, 6>(W[c], &y1, &t);
            digit_level_neon<1, 7>(W[c], &y1, &t);
#endif
            for (int k = 0; k < 4; k++) {
                if constexpr (SCALE == SC_F16X4) {
                    acc[k] = vfmaq_f32(acc[k], sum_f32(t[k]), chunk_scale_neon(sb, c, k, a.d));
                } else {
                    fsum[k] = vfmaq_n_f32(fsum[k], sum_f32(t[k]), a.d);
                }
            }
        }
        for (int k = 0; k < 4 && SCALE != SC_F16X4; k++) {
            acc[k] = vfmaq_f32(acc[k], fsum[k], D[1][k]);
        }
    }
    for (int k = 0; k < 4; k++) {
        vst1q_f32(out + 4*k, acc[k]);
    }
}

// a sub-block's codes for the digit form's tile
template <int NPARTS, int SCALE, typename CODES, typename ASK>
FORK_TILE_FN void decode_sub(const uint8_t * sb, CODES & W, const ASK & ask) {
    if constexpr (NPARTS == P5) {
        decode_sub_p5_neon<SCALE>(sb, W, ask);
    } else if constexpr (NPARTS == V5) {
        decode_sub_v5_neon<SCALE>(sb, W, ask);
    } else if constexpr (NPARTS == V3) {
        decode_sub_v3_neon<SCALE>(sb, W, ask);
    } else if constexpr (NPARTS == V9) {
        decode_sub_v9_neon<SCALE>(sb, W, ask);
    } else if constexpr (NPARTS == U5 || NPARTS == Q5) {
        decode_sub_u5s_neon<SCALE>(sb, W, ask);
    } else {
        decode_sub_neon<NPARTS, SCALE>(sb, W, ask);
    }
}
// the same, or where the codes are already
template <int NPARTS, int SCALE, typename CODES, typename ASK>
FORK_TILE_FN const CODES & sub_codes(const uint8_t * sb, CODES & W, const ASK & ask) {
    if constexpr (NPARTS == Q8) {
        for (int c = 0; c < 4; c++) {
            ask(c);
        }
        return q8_codes<SCALE>(sb);
    } else {
        decode_sub<NPARTS, SCALE>(sb, W, ask);
        return W;
    }
}

// one column of a group, the codes from the decoder into the sums: out[0..15] = the 16 rows' dot products
template <int NPARTS, int SCALE, bool PLAIN>
static FORK_NOINLINE void group_dot1_neon(const uint8_t * grp, int64_t nsub, const act_chunk * act, float * out, const read_order & order) {
    constexpr size_t SB_BYTES = scale_bytes(SCALE) + part_bytes(NPARTS) + pad_bytes(NPARTS);
    // (the sums are values of this function: in the struct GCC kept them in memory between the sub-blocks)
    float32x4_t acc[4];
    for (int k = 0; k < 4; k++) {
        acc[k] = zero_f32();
    }
    for (int64_t s = 0; s < nsub; s++) {
        column_dot<SCALE> S;
        S.sb = grp + s*SB_BYTES;
        S.a  = act + 4*s;
        for (int k = 0; k < 4; k++) {
            S.acc[k]  = acc[k];
            S.fsum[k] = zero_f32();
        }
        decode_sub<NPARTS, SCALE>(S.sb, S, ask_lines<NPARTS, SB_BYTES, true, PLAIN>(order, S.sb, s));
        for (int k = 0; k < 4; k++) {
            acc[k] = S.acc[k];
        }
    }
    for (int k = 0; k < 4; k++) {
        vst1q_f32(out + 4*k, acc[k]);
    }
}

// ng groups (gbytes apart) against one column. Its kernels are functions of their own: compiled into groups_dot_digits,
// where GCC puts them by itself, they get fewer registers (3 to 8 % of a product whose weights are in the cache).
// Two columns already pay for storing a sub-block's codes: against two passes of these kernels (cycles a chunk in L1,
// Neoverse V3 with GCC 13.3) T3 109 for 131, P5 125 for 167, U9 150 for 212, U81 258 for 395, U27 96 for 119; on Apple M1
// 46 for 65, 54 for 80, 62 for 109, 111 for 210 and 40 for 50.
template <int NPARTS, int SCALE, bool PLAIN>
static void groups_dot1_neon(int64_t ng, const uint8_t * grp, size_t gbytes, int64_t nsub, const act_chunk * act, float * out, const read_order & order) {
    for (int64_t g = 0; g < ng; g++) {
        if constexpr (NPARTS == P5 && !MUL_HIGH) {
            group_dot1_p5_neon<SCALE, PLAIN>(grp + g*gbytes, nsub, act, out + g*ROWS, order);
        } else if constexpr (NPARTS == U5 || NPARTS == Q5) {
            group_dot1_u5_neon<NPARTS, SCALE, PLAIN>(grp + g*gbytes, nsub, act, out + g*ROWS, order);
        } else if constexpr (NPARTS == Q8) {
            group_dot1_q8_neon<SCALE, PLAIN>(grp + g*gbytes, nsub, act, out + g*ROWS, order);
        } else {
            group_dot1_neon<NPARTS, SCALE, PLAIN>(grp + g*gbytes, nsub, act, out + g*ROWS, order);
        }
    }
}

// ng groups (gbytes apart) against nc columns; out[j] + g*ROWS are group g's 16 rows of column j. The blocks: see
// COL_BLOCK. Each (group, column) sum is formed in the same order whatever the block sizes.
// PLAIN: the groups are copies of plain rows (pack_rows), GROUP_BLOCK at the most
#if defined(GGML_FORK_REPACK_MMLA)
template <int NPARTS, int SCALE, bool PLAIN = false>
static void groups_dot_digits(int nc, int64_t ng, const uint8_t * grp, size_t gbytes, int64_t nsub, const act_chunk * const * act, float * const * out,
                              const uint8_t * then = nullptr, bool ask = true, const next_rows & next = {}) {
    constexpr size_t SB_BYTES = scale_bytes(SCALE) + part_bytes(NPARTS) + pad_bytes(NPARTS);
    const int64_t GB = nc == 1 ? 1 : group_block(std::min(nc, COL_BLOCK), nsub);
    const read_order order = { (int64_t) gbytes, PLAIN && GB > 1 ? ng : GB, nsub, ask ? grp + (ng - 1)*gbytes + nsub*SB_BYTES : grp, ask ? then : nullptr, next };
    if (nc == 1) {
        groups_dot1_neon<NPARTS, SCALE, PLAIN>(ng, grp, gbytes, nsub, act[0], out[0], order);
        return;
    }
    pair_codes  W;
    float32x4_t Dp[n_scales(SCALE)][8];
    // a block's sums, a pair's by row pair: they are sorted into the two columns when the block is stored
    alignas(64) float acc[GROUP_BLOCK][COL_BLOCK/2][2*ROWS];
    float dropped[ROWS];
    // A block's activations by pairs are made once for its groups: for the sub-block at hand, or (a block that fits in
    // L1, one group a pass) for every sub-block before the first group.
    alignas(64) act_pair pairs[PAIR_CHUNKS];
    const bool whole = GB == 1 && nc <= COL_BLOCK;
    if (whole) {
        for (int64_t s = 0; s < nsub; s++) {
            act_pairs_neon(act, nc, s, pairs + s*col_pairs(nc)*4);
        }
    }
    for (int64_t gb = 0; gb < ng; gb += GB) {
        const int64_t ge = std::min(ng, gb + GB);
        for (int jb = 0; jb < nc; jb += COL_BLOCK) {
            const int n  = std::min(nc - jb, COL_BLOCK);
            const int np = col_pairs(n);
            for (int64_t g = gb; g < ge; g++) {
                memset(acc[g - gb], 0, np*sizeof(acc[0][0]));
            }
            for (int64_t s = 0; s < nsub; s++) {
                const act_pair * ap = whole ? pairs + s*np*4 : pairs;
                if (!whole) {
                    act_pairs_neon(act + jb, n, s, pairs);
                }
                for (int64_t g = gb; g < ge; g++) {
                    const uint8_t * sb = grp + g*gbytes + s*SB_BYTES;
                    pair_scales_neon<SCALE>(sb, Dp);
                    const ask_lines<NPARTS, SB_BYTES, false, PLAIN> ask(order, sb, s, g);
                    const pair_codes & w = sub_codes<NPARTS, SCALE>(sb, W, ask);
                    int p = 0;
                    for (; p + 2 <= np; p += 2) {
                        pair_tile_neon<2, 4, SCALE>(w, 0, ap + 4*p, Dp, acc[g - gb] + p);
                        pair_tile_neon<2, 4, SCALE>(w, 4, ap + 4*p, Dp, acc[g - gb] + p);
                    }
                    if (p < np) {
                        pair_tile_neon<1, 8, SCALE>(w, 0, ap + 4*p, Dp, acc[g - gb] + p);
                    }
                }
            }
            for (int64_t g = gb; g < ge; g++) {
                for (int p = 0; p < np; p++) {
                    const int j = jb + 2*p;
                    pair_store_neon(acc[g - gb][p], out[j] + g*ROWS, j + 1 < nc ? out[j + 1] + g*ROWS : dropped);
                }
            }
        }
    }
}
#else
// The columns of a tile: 2 (a last odd column goes alone). Measured against the sum-by-sum form on U27_1
// [2048 -> 12288], 512 columns, one thread, for widths 1 / 2 / 3 / 4: Neoverse N2 with GCC 15.2 1.07 / 1.18 / 1.17 /
// 1.15, with GCC 13.3 1.01 / 1.11 / 1.13 / 1.12, with clang 21 1.02 / 1.11 / 1.11 / 1.04; Apple M1 with Apple clang 21
// 0.85 / 1.17 / 1.05 / 0.97. A build can set another width to time it.
#ifndef FORK_NEON_TILE
#define FORK_NEON_TILE 2
#endif
static constexpr int DIGIT_TILE_NEON  = FORK_NEON_TILE;
template <int NPARTS, int SCALE, bool PLAIN = false>
static void groups_dot_digits(int nc, int64_t ng, const uint8_t * grp, size_t gbytes, int64_t nsub, const act_chunk * const * act, float * const * out,
                              const uint8_t * then = nullptr, bool ask = true, const next_rows & next = {}) {
    constexpr size_t SB_BYTES = scale_bytes(SCALE) + part_bytes(NPARTS) + pad_bytes(NPARTS);
    const int64_t GB = nc == 1 ? 1 : group_block(std::min(nc, COL_BLOCK), nsub);
    const read_order order = { (int64_t) gbytes, PLAIN && GB > 1 ? ng : GB, nsub, ask ? grp + (ng - 1)*gbytes + nsub*SB_BYTES : grp, ask ? then : nullptr, next };
    if (nc == 1) {
        groups_dot1_neon<NPARTS, SCALE, PLAIN>(ng, grp, gbytes, nsub, act[0], out[0], order);
        return;
    }
    quad_codes W;
    alignas(64) float acc[GROUP_BLOCK][COL_BLOCK][ROWS];
    for (int64_t gb = 0; gb < ng; gb += GB) {
        const int64_t ge = std::min(ng, gb + GB);
        for (int jb = 0; jb < nc; jb += COL_BLOCK) {
            const int je = std::min(nc, jb + COL_BLOCK);
            for (int64_t g = gb; g < ge; g++) {
                memset(acc[g - gb], 0, (je - jb)*sizeof(acc[0][0]));
            }
            for (int64_t s = 0; s < nsub; s++) {
                for (int64_t g = gb; g < ge; g++) {
                    const uint8_t * sb = grp + g*gbytes + s*SB_BYTES;
                    float32x4_t D[n_scales(SCALE)][4];
                    sub_scales_neon<SCALE>(sb, D);
                    const ask_lines<NPARTS, SB_BYTES, false, PLAIN> ask(order, sb, s, g);
                    const quad_codes & w = sub_codes<NPARTS, SCALE>(sb, W, ask);
                    int j0 = jb;
                    for (; j0 + DIGIT_TILE_NEON <= je; j0 += DIGIT_TILE_NEON) {
                        digit_tile_neon<DIGIT_TILE_NEON, SCALE>(w, act + j0, s, D, acc[g - gb][j0 - jb]);
                    }
                    if constexpr (DIGIT_TILE_NEON > 2) {
                        for (; j0 + 2 <= je; j0 += 2) {
                            digit_tile_neon<2, SCALE>(w, act + j0, s, D, acc[g - gb][j0 - jb]);
                        }
                    }
                    if (j0 < je) {
                        digit_tile_neon<1, SCALE>(w, act + j0, s, D, acc[g - gb][j0 - jb]);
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
#endif

#if defined(GGML_FORK_REPACK_SME)

// SME2, from SME_MIN columns (the prompt). The SME unit's fp32 outer product (FMOPA) adds a 16-row by 16-column block of
// products a weight: the rows from a vector of the 16 rows' weights, the columns from a vector of 16 columns' activations. Both
// operands are the digit form's factors as exact floats: the code times the row's scale (at most 7 + 11 significant bits; T3_2's
// grid values times -1, 0, 1) and the Q8_0 activation times its scale (8 + 11 bits). Each product is rounded once and the sums
// run over the whole row in fp32 (ZA), where the NEON digit form sums each chunk in int32 first: the same terms, another
// rounding and float order.
// The unit does an outer product a cycle when four tiles take turns, and it loads four vectors at a time as fast as one. So the
// columns are taken in passes of 64 (a tile for 16 of them), 32 or 16 (the tiles split the weights), and both operands lie
// weight by weight: a load brings the 16 rows of four weights (panel_sme), or a pass's columns for one weight, two or four
// (pack_sme). The unit is shared by a cluster's cores and one thread keeps it busy, so only the first thread uses it
// (sme_tasks says for how many groups); the other threads, and the first when it is done, compute the rest in the digit form.
static constexpr int SME_MIN = 32;
// so many columns are packed and in use at a time: 4 MB of floats at K = 2048
static constexpr int64_t SME_COLS = 512;
// to decode a group for SME costs as much as SME_DECODE of its columns, and a column takes 1/SME_SPEED of the time of a fast core
// in the digit form (Apple M4: 82 .. 116 and 3.6 .. 4.2 by the weight type)
static constexpr double SME_DECODE = 84;
static constexpr double SME_SPEED  = 3.7;

// the largest number of threads that the unit works beside: as many as there are fast cores. Beyond that the first thread is on a
// slow core at times (macOS moves the threads around), and the unit's groups are late. Measured on an Apple M4, a prompt of 512
// tokens with a model whose experts get about 16 columns each: 179 tokens a second with 4 threads, 146 without the unit; with 10
// threads 161, 175 without. Not measured on other processors: there the unit works for one thread alone.
// GGML_FORK_SME_THREADS on the compiler's command line sets the number
static int sme_threads() {
#if defined(GGML_FORK_SME_THREADS)
    return GGML_FORK_SME_THREADS;
#elif defined(__APPLE__)
    static const int fast = [] {
        int n = 0;
        size_t size = sizeof(n);
        return sysctlbyname("hw.perflevel0.physicalcpu", &n, &size, nullptr, 0) == 0 ? n : 1;
    }();
    return fast;
#else
    return 1;
#endif
}

// this code takes a 512-bit streaming vector (16 floats: the 16-row tiles, the 16-column blocks); the architecture allows 128 ..
// 2048 bits. sme_ok() reads the length once, on the first thread that asks, and any other length takes the NEON paths. On Linux
// the length is per thread (prctl PR_SME_SET_VL): passes_sme checks it again on its own thread and aborts on another length
__arm_locally_streaming static uint64_t sme_vector_words() {
    return svcntsw();
}
static bool sme_ok() {
    static const bool ok = sme_vector_words() == 16;
    return ok;
}
static bool sme_takes(int nth) {
    return nth <= std::max(1, sme_threads()) && sme_ok();
}

// the columns of the pass that starts at column j0 of nc: 33 .. 48 columns take 32 + 16
static int sme_width(int nc, int64_t j0) {
    return nc - j0 > 48 ? 64 : nc - j0 > 16 ? 32 : 16;
}
static size_t sme_columns(int64_t nc) { return (size_t) (nc + 15)/16*16; }

// the activations of a pass, columns j0 .. j0 + w - 1 (zero from nc on), as floats: weight t of column j0 + j in o[t*w + j], the
// weights in the digit form's order (lane t of act_vecs's y0, y1). The chunks c0 .. c1 - 1
static void pack_sme(int nc, const act_chunk * const * act, int64_t j0, int w, int64_t c0, int64_t c1, float * o) {
    for (int64_t c = c0; c < c1; c++) {
        for (int jq = 0; jq < w; jq += 4) {
            // v[j][m]: column j0 + jq + j, weights 4m .. 4m + 3
            float32x4_t v[4][8];
            for (int j = 0; j < 4; j++) {
                if (j0 + jq + j >= nc) {
                    for (int m = 0; m < 8; m++) {
                        v[j][m] = vdupq_n_f32(0.0f);
                    }
                    continue;
                }
                const act_chunk & a = act[j0 + jq + j][c];
                int8x16_t y0, y1;
                act_vecs(a, y0, y1);
                const int16x8_t h[4] = { vmovl_s8(vget_low_s8(y0)), vmovl_high_s8(y0), vmovl_s8(vget_low_s8(y1)),
                                         vmovl_high_s8(y1) };
                for (int m = 0; m < 8; m++) {
                    const int16x8_t hm = h[m/2];
                    const int32x4_t x  = m % 2 ? vmovl_high_s16(hm) : vmovl_s16(vget_low_s16(hm));
                    v[j][m] = vmulq_n_f32(vcvtq_f32_s32(x), a.d);
                }
            }
            for (int m = 0; m < 8; m++) {
                // transpose: each column's weights 4m .. 4m + 3 -> each weight's four columns
                const float32x4_t t01a = vtrn1q_f32(v[0][m], v[1][m]), t01b = vtrn2q_f32(v[0][m], v[1][m]);
                const float32x4_t t23a = vtrn1q_f32(v[2][m], v[3][m]), t23b = vtrn2q_f32(v[2][m], v[3][m]);
                const float64x2_t a0 = vreinterpretq_f64_f32(t01a), a1 = vreinterpretq_f64_f32(t01b);
                const float64x2_t b0 = vreinterpretq_f64_f32(t23a), b1 = vreinterpretq_f64_f32(t23b);
                float * p = o + (c*QK8_0 + 4*m)*w + jq;
                vst1q_f32(p + 0*w, vreinterpretq_f32_f64(vzip1q_f64(a0, b0)));
                vst1q_f32(p + 1*w, vreinterpretq_f32_f64(vzip1q_f64(a1, b1)));
                vst1q_f32(p + 2*w, vreinterpretq_f32_f64(vzip2q_f64(a0, b0)));
                vst1q_f32(p + 3*w, vreinterpretq_f32_f64(vzip2q_f64(a1, b1)));
            }
        }
    }
}

// a group's weights as floats, weight by weight in the digit form's order: P[t*16 + r], t = 128 s + 32 c + 4 q + i
template <int NPARTS, int SCALE>
static void panel_sme(const uint8_t * grp, int64_t nsub, float * P) {
    constexpr size_t SCALE_BYTES = scale_bytes(SCALE);
    constexpr size_t SB_BYTES    = NPARTS == P5 ? SCALE_BYTES + P5_PART_BYTES
                                                : SCALE_BYTES + part_bytes(NPARTS) + pad_bytes(NPARTS);
    constexpr int offset = NPARTS == Q8 ? 128 : code_offset(NPARTS);
    // byte i of each row of a row quad, zero-extended to the row's 32-bit lane
    static const uint8_t k_col[4][16] = {
        { 0, 255, 255, 255, 4, 255, 255, 255,  8, 255, 255, 255, 12, 255, 255, 255 },
        { 1, 255, 255, 255, 5, 255, 255, 255,  9, 255, 255, 255, 13, 255, 255, 255 },
        { 2, 255, 255, 255, 6, 255, 255, 255, 10, 255, 255, 255, 14, 255, 255, 255 },
        { 3, 255, 255, 255, 7, 255, 255, 255, 11, 255, 255, 255, 15, 255, 255, 255 },
    };
    const uint8x16_t col[4] = { vld1q_u8(k_col[0]), vld1q_u8(k_col[1]), vld1q_u8(k_col[2]), vld1q_u8(k_col[3]) };
    quad_codes W;
    for (int64_t s = 0; s < nsub; s++) {
        const uint8_t * sb = grp + s*SB_BYTES;
        float32x4_t D[2][4];
        sub_scales_neon<SCALE>(sb, D);
        if constexpr (NPARTS == P5) {
            decode_sub_p5_neon<SCALE>(sb, W, ask_nothing<>());
        } else if constexpr (NPARTS == V5) {
            decode_sub_v5_neon<SCALE>(sb, W, ask_nothing<>());
        } else if constexpr (NPARTS == V3) {
            decode_sub_v3_neon<SCALE>(sb, W, ask_nothing<>());
        } else if constexpr (NPARTS == V9) {
            decode_sub_v9_neon<SCALE>(sb, W, ask_nothing<>());
        } else if constexpr (NPARTS == U5) {
            decode_sub_u5_neon<SCALE>(sb, W);
        } else if constexpr (NPARTS == Q8) {
            // bytes with a sign: + 128, which is the offset below
            const uint8x16_t sign = vdupq_n_u8(128);
            for (int c = 0; c < 4; c++) {
                for (int q = 0; q < 8; q++) {
                    for (int k = 0; k < 4; k++) {
#if defined(GGML_FORK_REPACK_MMLA)
                        const uint32x4_t a = vreinterpretq_u32_u8(q8_codes<SCALE>(sb)[c][q/2][2*k]), b = vreinterpretq_u32_u8(q8_codes<SCALE>(sb)[c][q/2][2*k + 1]);
                        const uint8x16_t v = vreinterpretq_u8_u32(q % 2 ? vuzp2q_u32(a, b) : vuzp1q_u32(a, b));
#else
                        const uint8x16_t v = q8_codes<SCALE>(sb)[c][q/2][k][q % 2];
#endif
                        W[c][q/2][k][q % 2] = veorq_u8(v, sign);
                    }
                }
            }
        } else {
            decode_sub_neon<NPARTS, SCALE>(sb, W, ask_nothing<>());
        }
        for (int c = 0; c < 4; c++) {
            for (int k = 0; k < 4; k++) {
                const float32x4_t dk = D[c < 2 ? 0 : 1][k];
                // (u - offset) d = u d - offset d, exact
                const float32x4_t nk = vmulq_n_f32(dk, (float) -offset);
                for (int q = 0; q < 8; q++) {
                    const uint8x16_t v = W[c][q/2][k][q % 2];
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

// Every SME_KB weights the tiles are read and cleared: a float sum of K one-rounded products drifts by up to K rounding steps
// when the terms share a sign (T3_2 K = 5120, codes and activations all +1, 2560 a tile: nmse 1.2e-10 against the exact sum), so
// no chain in a tile is longer than SME_KB
static constexpr int64_t SME_KB = 512;

// tiles += the products of n weights and a pass of NB x 16 columns. NB 4: tile b has the columns 16b .. NB 2: tiles b and b + 2
// have the columns 16b .. for the even and the odd weights. NB 1: tile i has the weights 4k + i
template <int NB>
static inline void products_sme(const float * P, const float * A, int64_t n) __arm_streaming __arm_inout("za") {
    const svbool_t  pg = svptrue_b32();
    const svcount_t pn = svptrue_c32();
    for (int64_t t = 0; t < n; t += 4) {
        const svfloat32x4_t w = svld1_f32_x4(pn, P + 16*t);
        const svfloat32x4_t a = svld1_f32_x4(pn, A + 16*NB*t);
        if constexpr (NB == 4) {
            svmopa_za32_f32_m(0, pg, pg, svget4_f32(w, 0), svget4_f32(a, 0));
            svmopa_za32_f32_m(1, pg, pg, svget4_f32(w, 0), svget4_f32(a, 1));
            svmopa_za32_f32_m(2, pg, pg, svget4_f32(w, 0), svget4_f32(a, 2));
            svmopa_za32_f32_m(3, pg, pg, svget4_f32(w, 0), svget4_f32(a, 3));
            const svfloat32x4_t b = svld1_f32_x4(pn, A + 64*t + 64);
            svmopa_za32_f32_m(0, pg, pg, svget4_f32(w, 1), svget4_f32(b, 0));
            svmopa_za32_f32_m(1, pg, pg, svget4_f32(w, 1), svget4_f32(b, 1));
            svmopa_za32_f32_m(2, pg, pg, svget4_f32(w, 1), svget4_f32(b, 2));
            svmopa_za32_f32_m(3, pg, pg, svget4_f32(w, 1), svget4_f32(b, 3));
            const svfloat32x4_t c = svld1_f32_x4(pn, A + 64*t + 128);
            svmopa_za32_f32_m(0, pg, pg, svget4_f32(w, 2), svget4_f32(c, 0));
            svmopa_za32_f32_m(1, pg, pg, svget4_f32(w, 2), svget4_f32(c, 1));
            svmopa_za32_f32_m(2, pg, pg, svget4_f32(w, 2), svget4_f32(c, 2));
            svmopa_za32_f32_m(3, pg, pg, svget4_f32(w, 2), svget4_f32(c, 3));
            const svfloat32x4_t d = svld1_f32_x4(pn, A + 64*t + 192);
            svmopa_za32_f32_m(0, pg, pg, svget4_f32(w, 3), svget4_f32(d, 0));
            svmopa_za32_f32_m(1, pg, pg, svget4_f32(w, 3), svget4_f32(d, 1));
            svmopa_za32_f32_m(2, pg, pg, svget4_f32(w, 3), svget4_f32(d, 2));
            svmopa_za32_f32_m(3, pg, pg, svget4_f32(w, 3), svget4_f32(d, 3));
        } else if constexpr (NB == 2) {
            svmopa_za32_f32_m(0, pg, pg, svget4_f32(w, 0), svget4_f32(a, 0));
            svmopa_za32_f32_m(1, pg, pg, svget4_f32(w, 0), svget4_f32(a, 1));
            svmopa_za32_f32_m(2, pg, pg, svget4_f32(w, 1), svget4_f32(a, 2));
            svmopa_za32_f32_m(3, pg, pg, svget4_f32(w, 1), svget4_f32(a, 3));
            const svfloat32x4_t b = svld1_f32_x4(pn, A + 32*t + 64);
            svmopa_za32_f32_m(0, pg, pg, svget4_f32(w, 2), svget4_f32(b, 0));
            svmopa_za32_f32_m(1, pg, pg, svget4_f32(w, 2), svget4_f32(b, 1));
            svmopa_za32_f32_m(2, pg, pg, svget4_f32(w, 3), svget4_f32(b, 2));
            svmopa_za32_f32_m(3, pg, pg, svget4_f32(w, 3), svget4_f32(b, 3));
        } else {
            svmopa_za32_f32_m(0, pg, pg, svget4_f32(w, 0), svget4_f32(a, 0));
            svmopa_za32_f32_m(1, pg, pg, svget4_f32(w, 1), svget4_f32(a, 1));
            svmopa_za32_f32_m(2, pg, pg, svget4_f32(w, 2), svget4_f32(a, 2));
            svmopa_za32_f32_m(3, pg, pg, svget4_f32(w, 3), svget4_f32(a, 3));
        }
    }
}

// a panel times a pass. s: room for the tiles' columns, 64 of 16 rows every SME_KB weights. They are added up in ZA, which adds
// four vectors at a time. out[j] gets the 16 rows of column j, for the first nc columns
template <int NB>
static inline void pass_sme(const float * P, const float * A, int64_t K, float * s, float * const * out, int nc) __arm_streaming __arm_inout("za") {
    const svbool_t  pg = svptrue_b32();
    const svcount_t pn = svptrue_c32();
    int64_t ns = 0;
    for (int64_t k = 0; k < K; k += SME_KB, ns += 64) {
        svzero_za();
        products_sme<NB>(P + 16*k, A + 16*NB*k, std::min(SME_KB, K - k));
        float * o = s + 16*ns;
        for (int c = 0; c < 16; c += 4) {
            svst1_f32_x4(pn, o + 16*c,        svread_ver_za32_f32_vg4(0, c));
            svst1_f32_x4(pn, o + 16*c + 256,  svread_ver_za32_f32_vg4(1, c));
            svst1_f32_x4(pn, o + 16*c + 512,  svread_ver_za32_f32_vg4(2, c));
            svst1_f32_x4(pn, o + 16*c + 768,  svread_ver_za32_f32_vg4(3, c));
        }
    }
    for (int j = 0; j < nc; j += 4) {
        svwrite_za32_f32_vg1x4(j/4, svld1_f32_x4(pn, s + 16*j));
        for (int64_t i = 16*NB + j; i < ns; i += 16*NB) {
            svadd_za32_f32_vg1x4(j/4, svld1_f32_x4(pn, s + 16*i));
        }
    }
    for (int j = 0; j < nc; j += 4) {
        const svfloat32x4_t v = svread_za32_f32_vg1x4(j/4);
        svst1_f32(pg, out[j], svget4_f32(v, 0));
        if (j + 1 < nc) {
            svst1_f32(pg, out[j + 1], svget4_f32(v, 1));
        }
        if (j + 2 < nc) {
            svst1_f32(pg, out[j + 2], svget4_f32(v, 2));
        }
        if (j + 3 < nc) {
            svst1_f32(pg, out[j + 3], svget4_f32(v, 3));
        }
    }
}

// a panel times nc packed columns
__arm_new("za") __arm_locally_streaming
static void passes_sme(int nc, const float * P, const float * A, int64_t K, float * s, float * const * out) {
    GGML_ASSERT(svcntsw() == 16);
    for (int j0 = 0, w; j0 < nc; j0 += w) {
        w = sme_width(nc, j0);
        const float * a = A + j0*K;
        if (w == 64) {
            pass_sme<4>(P, a, K, s, out + j0, std::min(w, nc - j0));
        } else if (w == 32) {
            pass_sme<2>(P, a, K, s, out + j0, std::min(w, nc - j0));
        } else {
            pass_sme<1>(P, a, K, s, out + j0, std::min(w, nc - j0));
        }
    }
}

// room for n floats in a buffer of the thread's own, from an address that is a multiple of 128
static float * room_sme(std::vector<float> & buf, size_t n) {
    if (buf.size() < n + 32) {
        buf.resize(n + 32);
    }
    return (float *) GGML_PAD((uintptr_t) buf.data(), 128);
}

// one group against nc packed columns
template <int NPARTS, int SCALE>
static void group_dot_sme(int nc, const uint8_t * grp, int64_t nsub, const float * A, float * const * out) {
    static thread_local std::vector<float> buf;
    const int64_t K = nsub*SUB;
    float * P = room_sme(buf, (size_t) K*ROWS + (K + SME_KB - 1)/SME_KB*64*ROWS);
    panel_sme<NPARTS, SCALE>(grp, nsub, P);
    passes_sme(nc, P, A, K, P + K*ROWS, out);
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

// the number of two trits (0 .. 8) to the first and to the second, times the part's multiplier M
template <int M>
struct trit_bytes2 {
    alignas(32) uint8_t d[32];
    alignas(32) uint8_t e[32];
    constexpr trit_bytes2() : d{}, e{} {
        for (int i = 0; i < 32; i++) {
            const int p = i % 16;
            d[i] = (uint8_t) (p < 9 ? M*(p/3) : 0);
            e[i] = (uint8_t) (p < 9 ? M*(p % 3) : 0);
        }
    }
};
template <int M> static constexpr trit_bytes2<M> k_trits2;

struct trit_tables2 {
    __m256i d, e;
    template <int M>
    explicit FORK_INLINE trit_tables2(const trit_bytes2<M> & t) :
        d(_mm256_loadu_si256((const __m256i *) t.d)), e(_mm256_loadu_si256((const __m256i *) t.e)) {}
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
// bit 3, of the B byte to bit 4, the three masks' bits (half h: bits 32h ..) to bits 5 .. 7. pairs, if not null: these three
// bits as the bytes have them
static FORK_INLINE __m256i p5_pairs2(const uint8_t * cd, int h, __m256i a, __m256i b, const uint8_t * pairs) {
    const __m256i one = _mm256_set1_epi8(1);
    const __m256i idx = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                                         2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i sel = _mm256_set1_epi64x(0x8040201008040201ll);
    // 16-bit shifts; no bit crosses a byte
    __m256i p = _mm256_slli_epi16(_mm256_or_si256(_mm256_and_si256(a, one), _mm256_slli_epi16(_mm256_and_si256(b, one), 1)), 3);
    if (pairs != nullptr) {
        return _mm256_or_si256(p, _mm256_loadu_si256((const __m256i *) (pairs + 32*h)));
    }
    for (int k = 0; k < 3; k++) {
        int32_t m;
        memcpy(&m, cd + 128 + 8*k + 4*h, 4);
        const __m256i bits = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(m), idx), sel);
        p = _mm256_or_si256(p, _mm256_and_si256(_mm256_cmpeq_epi8(bits, sel), _mm256_set1_epi8((char) (0x20 << k))));
    }
    return p;
}

// chunk c of a P5 sub-block, as 8 code vectors of two row halves (weights in order)
// FORM: see the AVX-512 decode_p5
template <int SCALE, int FORM>
static FORK_INLINE void decode_half2_p5(const uint8_t * sb, int c, int h, __m256i Wc[8][2]) {
    const uint8_t * cd = sb + scale_bytes(SCALE) + P5_CHUNK*c;
    const uint8_t * pairs = FORM == P5_PAIRS ? sb + scale_bytes(SCALE) + P5_PART_BYTES + 64*c : nullptr;
    const __m256i kfe = _mm256_set1_epi8((char) 0xFE);
    const __m256i a = load_half(cd, h);
    const __m256i b = load_half(cd + 64, h);
    p5_digits2<3>(_mm256_and_si256(a, kfe), Wc, 0, h);
    p5_digits2<3>(_mm256_and_si256(b, kfe), Wc, 3, h);
    if constexpr (FORM == P5_CODES) {
        const uint8_t * codes = sb + scale_bytes(SCALE) + P5_PART_BYTES + 128*c + 32*h;
        Wc[6][h] = _mm256_loadu_si256((const __m256i *) codes);
        Wc[7][h] = _mm256_loadu_si256((const __m256i *) (codes + 64));
    } else {
        p5_digits2<2>(p5_pairs2(cd, h, a, b, pairs), Wc, 6, h);
    }
}

// U5: row half h of code vector q = the low nibbles of bytes 16h .. 16h+15 of its nibble array (rows 4h .. 4h+3), then their
// high nibbles (rows 8+4h .. 11+4h), with bit 4 from bytes 16h .. and 32+16h .. of the bit-4 bytes (see decode_u5)
template <int Q>
static FORK_INLINE __m256i u5_codes_of2(const uint8_t * cd, int h, __m256i hb) {
    // the 16 bytes in both lanes, the upper lane shifted down by a nibble
    const __m256i n = _mm256_srlv_epi64(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (cd + 32*Q + 16*h))), _mm256_setr_epi64x(0, 0, 4, 4));
    const __m256i x = Q <= 4 ? _mm256_slli_epi16(hb, Q <= 4 ? 4 - Q : 0) : _mm256_srli_epi16(hb, Q > 4 ? Q - 4 : 0);
    return _mm256_or_si256(_mm256_and_si256(n, _mm256_set1_epi8(0x0F)), _mm256_and_si256(x, _mm256_set1_epi8(0x10)));
}
static FORK_INLINE void decode_half2_u5(const uint8_t * cd, int h, __m256i Wc[8][2]) {
    __m256i hb = load_half(cd + 256, h);
    FORK_IN_REG(hb);
    Wc[0][h] = u5_codes_of2<0>(cd, h, hb);
    Wc[1][h] = u5_codes_of2<1>(cd, h, hb);
    Wc[2][h] = u5_codes_of2<2>(cd, h, hb);
    Wc[3][h] = u5_codes_of2<3>(cd, h, hb);
    Wc[4][h] = u5_codes_of2<4>(cd, h, hb);
    Wc[5][h] = u5_codes_of2<5>(cd, h, hb);
    Wc[6][h] = u5_codes_of2<6>(cd, h, hb);
    Wc[7][h] = u5_codes_of2<7>(cd, h, hb);
}

// U7: row half h of the chunk at cd, see decode_u7 of the AVX-512 section
static FORK_INLINE void decode_half2_u7(const uint8_t * cd, int h, __m256i Wc[8][2]) {
    const __m256i low = _mm256_set1_epi8(0x7F), top = _mm256_set1_epi8((char) 0x80);
    __m256i t = _mm256_setzero_si256();
    FORK_UNROLL
    for (int q = 0; q < 7; q++) {
        __m256i v = load_half(cd + 64*q, h);
        FORK_IN_REG(v);
        Wc[q][h] = _mm256_and_si256(v, low);
        t = _mm256_or_si256(_mm256_srli_epi16(t, 1), _mm256_and_si256(v, top));
    }
    Wc[7][h] = _mm256_srli_epi16(t, 1);
}

// parts P .. NPARTS - 1 of chunk c of a base-3 sub-block, added up: the quads' digits of the two row halves, the pair
// bytes' digits and qh's digit c
template <int NPARTS, int P, size_t SCALE_BYTES>
static FORK_INLINE void trit_parts2(const uint8_t * sb, int c, __m256i W0[5], __m256i W1[5], __m256i D[5], __m256i & DQ) {
    if constexpr (P < NPARTS) {
        const trit_tables2 T(k_trits2<part_mult(NPARTS, P)>);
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
template <int NPARTS, int SCALE, int FORM = P5_MASKS>
static FORK_INLINE void decode_chunk2(const uint8_t * sb, int c, __m256i Wc[8][2]) {
    if constexpr (NPARTS == P5) {
        decode_half2_p5<SCALE, FORM>(sb, c, 0, Wc);
        decode_half2_p5<SCALE, FORM>(sb, c, 1, Wc);
    } else if constexpr (NPARTS == U5 || NPARTS == Q5) {
        const uint8_t * cd = sb + scale_bytes(SCALE) + U5_CHUNK*c;
        decode_half2_u5(cd, 0, Wc);
        decode_half2_u5(cd, 1, Wc);
    } else if constexpr (NPARTS == U7) {
        decode_half2_u7(sb + scale_bytes(SCALE) + U7_CHUNK*c, 0, Wc);
        decode_half2_u7(sb + scale_bytes(SCALE) + U7_CHUNK*c, 1, Wc);
    } else if constexpr (NPARTS == Q8) {
        FORK_UNROLL
        for (int q = 0; q < 8; q++) {
            const uint8_t * p = sb + scale_bytes(SCALE) + Q8_CHUNK*c + 64*q;
            Wc[q][0] = load_half(p, 0);
            Wc[q][1] = load_half(p, 1);
        }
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

// the scales of a sub-block that the kernels hold
static constexpr int n_scales(int sc) { return sc == SC_F16X4 ? 4 : 2; }

// the 16 rows' sub-block scales, as the two row halves: D[k][h], k = 0 for chunks 0, 1 and 1 for chunks 2, 3 (the same
// unless SC_F16X2); with SC_F16X4 k is the chunk
template <int SCALE>
static FORK_INLINE void sub_scales2(const uint8_t * sb, __m256 D[n_scales(SCALE)][2]) {
    for (int k = 0; k < (SCALE == SC_F16X4 ? 4 : SCALE == SC_F16X2 ? 2 : 1); k++) {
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
    if constexpr (SCALE != SC_F16X2 && SCALE != SC_F16X4) {
        D[1][0] = D[0][0];
        D[1][1] = D[0][1];
    }
}

// the products of code vectors and activations that are added up in 16 bits: with vpmaddubsw a lane is two codes times
// activations of at most 128 in size, and G of them must not reach 2^15. Codes before the offset are at most twice it,
// a U5 field 31 (a damaged file's). 0: the codes of Q8 are signed bytes there. Each vector's sizes are multiplied with the
// activations that have taken its signs: two products are at most 2*128*127 (act_row's activations are never -128)
static constexpr int depth16(int nparts) {
#if defined(__AVXVNNI__)
    return nparts >= 0 ? 8 : 0;
#else
    return nparts == Q8 ? 0 : nparts == 4 || nparts == U7 ? 1 : nparts == 3 || nparts == U5 || nparts == Q5 ? 4 : 8;
#endif
}
static constexpr int max_digits(int nparts) {
    return nparts == U5 || nparts == Q5 ? 31 : 2*code_offset(nparts);
}

#if !defined(__AVXVNNI__)
// Whether the 16-bit sums are held in registers by FORK_IN_REG. With one column, or one product a sum, clang needs the registers
// for other things: held there, one column of U27_1 took 1.1 to 1.2 times as long on Zen 3 and Zen 4 (build for Windows)
static constexpr bool pins_sums(int nt, int g) {
#if defined(__clang__)
    return nt > 1 && g > 1;
#else
    return nt >= 1 && g >= 1;
#endif
}

// the 16-bit sums of one column: the code vectors N .. G - 1 at W, whose activations start at y4[q0]
template <int N, int G>
static FORK_INLINE void products2(const __m256i W[][2], const act_chunk & a, int q0, __m256i s16[2]) {
    if constexpr (N < G) {
        const __m256i y  = _mm256_set1_epi32(a.y4[q0 + N]);
        const __m256i p0 = _mm256_maddubs_epi16(W[N][0], y), p1 = _mm256_maddubs_epi16(W[N][1], y);
        s16[0] = N == 0 ? p0 : _mm256_add_epi16(s16[0], p0);
        s16[1] = N == 0 ? p1 : _mm256_add_epi16(s16[1], p1);
        if constexpr (pins_sums(1, G)) {
            FORK_IN_REG(s16[0]);
            FORK_IN_REG(s16[1]);
        }
        products2<N + 1, G>(W, a, q0, s16);
    }
}
#endif

// fsum[j][h] += (the sum over a chunk's 32 weights of code times activation) * d8, for the code vectors Wc of the chunk
// and NT columns' activations a[j][c]. G: the products of a 16-bit sum (depth16). EACH: times D[h] too, the rows' scales of this
// chunk
template <int NT, int G, bool EACH = false>
static FORK_INLINE void chunk_dot2(const __m256i Wc[8][2], const act_chunk * const * a, int c, __m256 fsum[NT][2], const __m256 * D = nullptr) {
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
    if constexpr (G == 0) {
        FORK_UNROLL
        for (int q = 0; q < 8; q++) {
            const __m256i w0 = Wc[q][0], w1 = Wc[q][1];
            const __m256i a0 = _mm256_abs_epi8(w0), a1 = _mm256_abs_epi8(w1);
            FORK_UNROLL
            for (int j = 0; j < NT; j++) {
                const __m256i y = _mm256_set1_epi32(a[j][c].y4[q]);
                tot[j][0] = _mm256_add_epi32(tot[j][0], _mm256_madd_epi16(_mm256_maddubs_epi16(a0, _mm256_sign_epi8(y, w0)), ones));
                tot[j][1] = _mm256_add_epi32(tot[j][1], _mm256_madd_epi16(_mm256_maddubs_epi16(a1, _mm256_sign_epi8(y, w1)), ones));
                FORK_IN_REG(tot[j][0]);
                FORK_IN_REG(tot[j][1]);
            }
        }
    } else
    FORK_UNROLL
    for (int q0 = 0; q0 < 8; q0 += G) {
        __m256i s16[NT][2];
        if constexpr (NT == 1) {
            products2<0, G>(Wc + q0, a[0][c], q0, s16[0]);
        } else {
            FORK_UNROLL
            for (int j = 0; j < NT; j++) {
                const __m256i y = _mm256_set1_epi32(a[j][c].y4[q0]);
                s16[j][0] = _mm256_maddubs_epi16(Wc[q0][0], y);
                s16[j][1] = _mm256_maddubs_epi16(Wc[q0][1], y);
                if constexpr (pins_sums(NT, G)) {
                    FORK_IN_REG(s16[j][0]);
                    FORK_IN_REG(s16[j][1]);
                }
            }
            FORK_UNROLL
            for (int q = q0 + 1; q < q0 + G; q++) {
                const __m256i w0 = Wc[q][0], w1 = Wc[q][1];
                FORK_UNROLL
                for (int j = 0; j < NT; j++) {
                    const __m256i y = _mm256_set1_epi32(a[j][c].y4[q]);
                    s16[j][0] = _mm256_add_epi16(s16[j][0], _mm256_maddubs_epi16(w0, y));
                    s16[j][1] = _mm256_add_epi16(s16[j][1], _mm256_maddubs_epi16(w1, y));
                    // added in this order: GCC would widen the chain and spill the products
                    if constexpr (pins_sums(NT, G)) {
                        FORK_IN_REG(s16[j][0]);
                        FORK_IN_REG(s16[j][1]);
                    }
                }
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
            fsum[j][h] = _mm256_fmadd_ps(t, EACH ? _mm256_mul_ps(d8, D[EACH ? h : 0]) : d8, fsum[j][h]);
        }
    }
}

// NT columns against chunks c0 .. c1 - 1 of a group's decoded sub-block s: the rows' sums at o + j ROWS (in row
// halves) += (the chunks' sums) * D; EACH: each chunk's sum * D[2c + h], added one after the other
template <int NT, int G, bool EACH>
static void digit_tile2(const __m256i (*W)[8][2], const act_chunk * const * act, int64_t s, int c0, int c1, const __m256 * D, float * o) {
    const act_chunk * a[NT];
    __m256 fsum[NT][2];
    FORK_UNROLL
    for (int j = 0; j < NT; j++) {
        a[j] = act[j] + 4*s;
        FORK_UNROLL
        for (int h = 0; h < 2; h++) {
            fsum[j][h] = EACH ? _mm256_load_ps(o + ROWS*j + 8*h) : _mm256_setzero_ps();
        }
    }
    for (int c = c0; c < c1; c++) {
        chunk_dot2<NT, G, EACH>(W[c], a, c, fsum, D + (EACH ? 2*c : 0));
    }
    FORK_UNROLL
    for (int j = 0; j < NT; j++) {
        FORK_UNROLL
        for (int h = 0; h < 2; h++) {
            _mm256_store_ps(o + ROWS*j + 8*h, EACH ? fsum[j][h] : _mm256_fmadd_ps(fsum[j][h], D[h], _mm256_load_ps(o + ROWS*j + 8*h)));
        }
    }
}

// row halves -> rows
static FORK_INLINE void store_rows2(float * out, __m256 h0, __m256 h1) {
    _mm256_storeu_ps(out,     _mm256_permute2f128_ps(h0, h1, 0x20));
    _mm256_storeu_ps(out + 8, _mm256_permute2f128_ps(h0, h1, 0x31));
}

// one group against one column (decode): each chunk's code vectors are used once, straight from the registers
// ROWS_OF: see the AVX-512 group_dot1
template <int NPARTS, int SCALE, bool ASK, ggml_type ROWS_OF = GGML_TYPE_COUNT>
static FORK_NOINLINE void group_dot1_2(const uint8_t * grp, int64_t nsub, const act_chunk * act, float * out, const read_order & order, size_t rsz = 0) {
    constexpr size_t SB_BYTES = scale_bytes(SCALE) + part_bytes(NPARTS) + pad_bytes(NPARTS);
    using rows = plain_rows<ROWS_OF>;
    alignas(32) uint8_t copy[rows::SUBS*(SB_BYTES + copy_extra(ROWS_OF)) + 1];
    __m256 acc[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
    for (int64_t s = 0; s < nsub; s++) {
        const act_chunk * a = act + 4*s;
        const uint8_t * sb = grp + s*SB_BYTES;
        lines_ahead<SB_BYTES, NPARTS == U5 || NPARTS == U7 || NPARTS == Q5 || NPARTS == Q8> ahead;
        if constexpr (ASK) {
            ahead = { order, sb, 0, s };
        }
        if constexpr (ROWS_OF != GGML_TYPE_COUNT) {
            sb = copy_of<ROWS_OF>(grp, rsz, s, SB_BYTES, copy);
        }
        constexpr bool EACH = SCALE == SC_F16X4;
        __m256 D[n_scales(SCALE)][2];
        sub_scales2<SCALE>(sb, D);
        __m256 fsum[1][2] = { { EACH ? acc[0] : _mm256_setzero_ps(), EACH ? acc[1] : _mm256_setzero_ps() } };
        ahead.ask();
        for (int c = 0; c < 4; c++) {
            __m256i Wc[8][2];
            ahead.template ask_part<4>(c);
            decode_chunk2<NPARTS, SCALE, copy_form(ROWS_OF)>(sb, c, Wc);
            chunk_dot2<1, depth16(NPARTS), EACH>(Wc, &a, c, fsum, D[EACH ? c : 0]);
            if (EACH) {
                acc[0] = fsum[0][0];
                acc[1] = fsum[0][1];
            } else if (c == 3 || (SCALE == SC_F16X2 && c == 1)) {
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

// fn[n - 1] = digit_tile2<n, G, EACH>, n = 1 .. DIGIT_TILE2
template <int G, bool EACH>
struct digit_tiles2 {
    digit_tile2_fn fn[DIGIT_TILE2];
    template <size_t... I>
    constexpr digit_tiles2(std::index_sequence<I...>) : fn{ digit_tile2<(int) I + 1, G, EACH>... } {}
    constexpr digit_tiles2() : digit_tiles2(std::make_index_sequence<DIGIT_TILE2>{}) {}
};
template <int G, bool EACH> static constexpr digit_tiles2<G, EACH> k_tiles2;

// ng groups (gbytes apart) against nc columns; out[j] + g*ROWS are group g's 16 rows of column j (see the AVX-512
// groups_dot_digits for the block order)
template <int NPARTS, int SCALE, bool PLAIN = false>
static void groups_dot_digits(int nc, int64_t ng, const uint8_t * grp, size_t gbytes, int64_t nsub, const act_chunk * const * act, float * const * out,
                              const uint8_t * then = nullptr, bool ask = true, const next_rows & next = {}) {
    constexpr size_t SB_BYTES = scale_bytes(SCALE) + part_bytes(NPARTS) + pad_bytes(NPARTS);
#if !defined(__AVXVNNI__)
    static_assert(depth16(NPARTS)*2*128*max_digits(NPARTS) < 32768, "a 16-bit sum of products fits");
#endif
    if (nc == 1) {
        const read_order order(grp, gbytes, ng, 1, nsub, SB_BYTES, then, next);
        for (int64_t g = 0; g < ng; g++) {
            if (ask) {
                group_dot1_2<NPARTS, SCALE, true>(grp + g*gbytes, nsub, act[0], out[0] + g*ROWS, order);
            } else {
                group_dot1_2<NPARTS, SCALE, false>(grp + g*gbytes, nsub, act[0], out[0] + g*ROWS, order);
            }
        }
        return;
    }
    const digit_tile2_fn * fn = k_tiles2<depth16(NPARTS), SCALE == SC_F16X4>.fn;
    alignas(32) __m256i W[4][8][2];
    alignas(32) float acc[GROUP_BLOCK][COL_BLOCK][ROWS];
    const int64_t GB = group_block(std::min(nc, COL_BLOCK), nsub);
    const int64_t ngb = (ng + GB - 1)/GB;
    const int     ncb = (nc + COL_BLOCK - 1)/COL_BLOCK;
    for (int64_t ib = 0; ib < ngb; ib++) {
        const int64_t gb = ng*ib/ngb, ge = ng*(ib + 1)/ngb;
        const read_order order(grp, gbytes, ng, ge - gb, nsub, SB_BYTES, then, next);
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
                    lines_ahead<SB_BYTES, NPARTS == U5 || NPARTS == U7 || NPARTS == Q5 || NPARTS == Q8> ahead;
                    if (kb == 0 && ask) {
                        ahead = { order, sb, g - gb, s };
                    }
                    __m256 D[n_scales(SCALE)][2];
                    sub_scales2<SCALE>(sb, D);
                    ahead.ask();
                    for (int c = 0; c < 4; c++) {
                        ahead.template ask_part<4>(c);
                        decode_chunk2<NPARTS, SCALE>(sb, c, W[c]);
                    }
                    for (int j = jb; j < je; ) {
                        const int n = tile_step(je - j, DIGIT_TILE2);
                        float * o = acc[g - gb][j - jb];
                        if (SCALE == SC_F16X2) {
                            fn[n - 1](W, act + j, s, 0, 2, D[0], o);
                            fn[n - 1](W, act + j, s, 2, 4, D[1], o);
                        } else {
                            fn[n - 1](W, act + j, s, 0, 4, SCALE == SC_F16X4 ? D[0] : D[1], o);
                        }
                        if (s == outs_at(nsub)) {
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

#endif  // GGML_FORK_REPACK_512

// ----------------------------------------------------------------------------------------------------------------------
// 16 plain rows into a group, by vectors

// whether the copies have a form of their own, which the kernels have to know (their PLAIN)
#if defined(GGML_FORK_REPACK_NEON)
static constexpr bool PLAIN_FORM = true;
#else
static constexpr bool PLAIN_FORM = false;
#endif

#if defined(GGML_FORK_REPACK_512) || defined(GGML_FORK_REPACK_AVX2)

// A dword of each of the 16 rows, row r in lane r
#if defined(GGML_FORK_REPACK_512)
struct row_lanes { __m512i v; };  // a dword of each of the 16 rows

// v[i], i < 4: dword i of the 16 bytes at p + r*stride
static FORK_INLINE void rows_dwords(const uint8_t * p, size_t stride, row_lanes v[4]) {
    __m512i z[4];
    FORK_UNROLL
    for (int i = 0; i < 4; i++) {
        // rows i, i + 4, i + 8, i + 12
        auto at = [&](int r) { return _mm_loadu_si128((const __m128i *) (p + r*stride)); };
        z[i] = _mm512_castsi128_si512(at(i));
        z[i] = _mm512_mask_broadcast_i32x4(z[i], 0x00F0, at(i + 4));
        z[i] = _mm512_mask_broadcast_i32x4(z[i], 0x0F00, at(i + 8));
        z[i] = _mm512_mask_broadcast_i32x4(z[i], 0xF000, at(i + 12));
    }
    const __m512i a = _mm512_unpacklo_epi32(z[0], z[1]), b = _mm512_unpackhi_epi32(z[0], z[1]);
    const __m512i c = _mm512_unpacklo_epi32(z[2], z[3]), d = _mm512_unpackhi_epi32(z[2], z[3]);
    v[0].v = _mm512_unpacklo_epi64(a, c);
    v[1].v = _mm512_unpackhi_epi64(a, c);
    v[2].v = _mm512_unpacklo_epi64(b, d);
    v[3].v = _mm512_unpackhi_epi64(b, d);
}
static FORK_INLINE void store_dwords(uint8_t * p, row_lanes x) { _mm512_storeu_si512(p, x.v); }
// the low words of the lanes to p, the high words to q
static FORK_INLINE void store_words(uint8_t * p, uint8_t * q, row_lanes x) {
    const __m512i by_lane = _mm512_shuffle_epi8(x.v, _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15)));
    const __m512i w = _mm512_permutexvar_epi64(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), by_lane);
    _mm256_storeu_si256((__m256i *) p, _mm512_castsi512_si256(w));
    _mm256_storeu_si256((__m256i *) q, _mm512_extracti64x4_epi64(w, 1));
}
static FORK_INLINE void store_low_words(uint8_t * p, row_lanes x)  { _mm256_storeu_si256((__m256i *) p, _mm512_cvtepi32_epi16(x.v)); }
// bytes + Q8_OFFSET
static FORK_INLINE row_lanes add_offset(row_lanes x) { return { _mm512_xor_si512(x.v, _mm512_set1_epi8((char) Q8_OFFSET)) }; }
// the low nibbles of rows 0 .. 7 under those of rows 8 .. 15 to p, the high nibbles to q
static FORK_INLINE void store_nibbles(uint8_t * p, uint8_t * q, row_lanes x) {
    const __m256i a = _mm512_castsi512_si256(x.v), b = _mm512_extracti64x4_epi64(x.v, 1), low = _mm256_set1_epi8(15);
    _mm256_storeu_si256((__m256i *) p, _mm256_or_si256(_mm256_and_si256(a, low), _mm256_slli_epi16(_mm256_and_si256(b, low), 4)));
    _mm256_storeu_si256((__m256i *) q, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a, 4), low), _mm256_andnot_si256(low, b)));
}
// a dword from the high half of lo and the low half of hi, then its bit 4q + k, the fifth bit of weight 4q + k, to bit q of byte k
static FORK_INLINE row_lanes fifth_bits(row_lanes lo, row_lanes hi) {
    __m512i x = _mm512_or_si512(_mm512_srli_epi32(lo.v, 16), _mm512_slli_epi32(hi.v, 16));
    const auto swap = [&](int n, uint32_t mask) {
        const __m128i k = _mm_cvtsi32_si128(n);
        const __m512i t = _mm512_ternarylogic_epi32(x, _mm512_srl_epi32(x, k), _mm512_set1_epi32((int) mask), 0x28);
        x = _mm512_ternarylogic_epi32(x, t, _mm512_sll_epi32(t, k), 0x96);
    };
    FORK_UNROLL
    for (int i = 0; i < 2; i++) {
        swap(1, 0x22222222u);
        swap(2, 0x0C0C0C0Cu);
        swap(4, 0x00F000F0u);
        swap(8, 0x0000FF00u);
    }
    return { x };
}
static FORK_INLINE void store_high_words(uint8_t * p, row_lanes x) { _mm256_storeu_si256((__m256i *) p, _mm512_cvtepi32_epi16(_mm512_srli_epi32(x.v, 16))); }
// byte b of the lanes to p + b*step
static FORK_INLINE void store_bytes(uint8_t * p, size_t step, row_lanes x) {
    const __m512i by_lane = _mm512_shuffle_epi8(x.v, _mm512_broadcast_i32x4(_mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15)));
    const __m512i w = _mm512_permutexvar_epi32(_mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15), by_lane);
    _mm_storeu_si128((__m128i *) p,            _mm512_castsi512_si128(w));
    _mm_storeu_si128((__m128i *) (p + step),   _mm512_extracti32x4_epi32(w, 1));
    _mm_storeu_si128((__m128i *) (p + 2*step), _mm512_extracti32x4_epi32(w, 2));
    _mm_storeu_si128((__m128i *) (p + 3*step), _mm512_extracti32x4_epi32(w, 3));
}

// The qh bytes of a part (qh[0] | qh[1] << 8, one part in each half of a lane) as the two chunk-major bytes of qh_lut. With
// b = ceil(256 q / 81), (9 b) >> 8 is the number of the byte's first two trits, and 9 times what is left below gives the number of
// the other two
static FORK_INLINE row_lanes qh_chunks(row_lanes h) {
    const prod t1 = mul_bytes(h.v, 9), t2 = mul_next(t1, 9);
    const __m512i p02 = high_bytes(t1);  // chunks 0 and 2, in bytes 0 and 1 of a half
    const __m512i p13 = high_bytes(t2);  // chunks 1 and 3
    auto number = [&](__m128i digit) {
        const __m512i T = _mm512_broadcast_i32x4(digit);
        const __m512i q = _mm512_add_epi16(_mm512_maddubs_epi16(_mm512_shuffle_epi8(T, p02), _mm512_set1_epi16(3 << 8 | 27)),
                                           _mm512_maddubs_epi16(_mm512_shuffle_epi8(T, p13), _mm512_set1_epi16(1 << 8 | 9)));
        // ceil(256 q / 81) for q = 0 .. 80
        return _mm512_srli_epi16(_mm512_mulhi_epu16(_mm512_add_epi16(_mm512_slli_epi16(q, 8), _mm512_set1_epi16(80)), _mm512_set1_epi16(25891)), 5);
    };
    const __m512i first  = number(_mm_setr_epi8(0, 0, 0, 1, 1, 1, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0));
    const __m512i second = number(_mm_setr_epi8(0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 0, 0, 0, 0, 0, 0));
    return { _mm512_or_si512(first, _mm512_slli_epi16(second, 8)) };
}
// (lo >> N) | (hi << (32 - N)) of the lanes
template <int N>
static FORK_INLINE row_lanes shift_in(row_lanes lo, row_lanes hi) { return { _mm512_or_si512(_mm512_srli_epi32(lo.v, N), _mm512_slli_epi32(hi.v, 32 - N)) }; }
// the pair fields of a P5 chunk, pair j's three bits in bits 3j .. 3j + 2 of a row's lane: in bits 0 .. 2 of byte j
static FORK_INLINE __m512i pair_bytes(__m512i f) {
    const __m512i s01 = _mm512_ternarylogic_epi32(_mm512_set1_epi32(0x0000FF00), _mm512_slli_epi32(f, 5),  f, 0xCA);
    const __m512i s23 = _mm512_ternarylogic_epi32(_mm512_set1_epi32((int) 0xFF000000), _mm512_slli_epi32(f, 15), _mm512_slli_epi32(f, 10), 0xCA);
    return _mm512_ternarylogic_epi32(_mm512_set1_epi32((int) 0xFFFF0000), s23, s01, 0xCA);
}
// for decode_p5<SCALE, P5_PAIRS>
static FORK_INLINE void store_pair_bytes(uint8_t * p, row_lanes f) {
    _mm512_storeu_si512(p, _mm512_and_si512(_mm512_slli_epi32(pair_bytes(f.v), 2), _mm512_set1_epi8(7 << 2)));
}
// their three masks: bit k of pair j at bit p5_lane(r) + j of mask k
static FORK_INLINE void store_pair_masks(uint8_t * p, row_lanes f) {
    const __m512i x = pair_bytes(f.v);
    FORK_UNROLL
    for (int k = 0; k < 3; k++) {
        const uint64_t m = _cvtmask64_u64(_mm512_test_epi8_mask(x, _mm512_set1_epi8((char) (1 << k))));
        memcpy(p + 8*k, &m, 8);
    }
}
#else
struct row_lanes { __m256i lo, hi; };  // a dword of rows 0 .. 7 and of rows 8 .. 15

static FORK_INLINE void rows_dwords(const uint8_t * p, size_t stride, row_lanes v[4]) {
    __m256i o[2][4];
    FORK_UNROLL
    for (int h = 0; h < 2; h++) {
        __m256i z[4];
        FORK_UNROLL
        for (int i = 0; i < 4; i++) {
            const uint8_t * q = p + (8*h + i)*stride;  // rows i and i + 4 of the eight
            z[i] = _mm256_loadu2_m128i((const __m128i *) (q + 4*stride), (const __m128i *) q);
        }
        const __m256i a = _mm256_unpacklo_epi32(z[0], z[1]), b = _mm256_unpackhi_epi32(z[0], z[1]);
        const __m256i c = _mm256_unpacklo_epi32(z[2], z[3]), d = _mm256_unpackhi_epi32(z[2], z[3]);
        o[h][0] = _mm256_unpacklo_epi64(a, c);
        o[h][1] = _mm256_unpackhi_epi64(a, c);
        o[h][2] = _mm256_unpacklo_epi64(b, d);
        o[h][3] = _mm256_unpackhi_epi64(b, d);
    }
    FORK_UNROLL
    for (int i = 0; i < 4; i++) {
        v[i] = { o[0][i], o[1][i] };
    }
}
static FORK_INLINE void store_dwords(uint8_t * p, row_lanes x) {
    _mm256_storeu_si256((__m256i *) p, x.lo);
    _mm256_storeu_si256((__m256i *) (p + 32), x.hi);
}
// bytes + Q8_OFFSET
static FORK_INLINE row_lanes add_offset(row_lanes x) {
    const __m256i k = _mm256_set1_epi8((char) Q8_OFFSET);
    return { _mm256_xor_si256(x.lo, k), _mm256_xor_si256(x.hi, k) };
}
// the low nibbles of rows 0 .. 7 under those of rows 8 .. 15 to p, the high nibbles to q
static FORK_INLINE void store_nibbles(uint8_t * p, uint8_t * q, row_lanes x) {
    const __m256i low = _mm256_set1_epi8(15);
    _mm256_storeu_si256((__m256i *) p, _mm256_or_si256(_mm256_and_si256(x.lo, low), _mm256_slli_epi16(_mm256_and_si256(x.hi, low), 4)));
    _mm256_storeu_si256((__m256i *) q, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(x.lo, 4), low), _mm256_andnot_si256(low, x.hi)));
}
// a dword from the high half of lo and the low half of hi, then its bit 4q + k, the fifth bit of weight 4q + k, to bit q of byte k
static FORK_INLINE row_lanes fifth_bits(row_lanes lo, row_lanes hi) {
    const auto half = [](__m256i a, __m256i b) {
        __m256i x = _mm256_or_si256(_mm256_srli_epi32(a, 16), _mm256_slli_epi32(b, 16));
        const auto swap = [&](int n, uint32_t mask) {
            const __m128i k = _mm_cvtsi32_si128(n);
            const __m256i t = _mm256_and_si256(_mm256_xor_si256(x, _mm256_srl_epi32(x, k)), _mm256_set1_epi32((int) mask));
            x = _mm256_xor_si256(x, _mm256_xor_si256(t, _mm256_sll_epi32(t, k)));
        };
        FORK_UNROLL
        for (int i = 0; i < 2; i++) {
            swap(1, 0x22222222u);
            swap(2, 0x0C0C0C0Cu);
            swap(4, 0x00F000F0u);
            swap(8, 0x0000FF00u);
        }
        return x;
    };
    return { half(lo.lo, hi.lo), half(lo.hi, hi.hi) };
}
static FORK_INLINE void store_words(uint8_t * p, uint8_t * q, row_lanes x) {
    const __m256i ix = _mm256_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15, 0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15);
    const __m256i a = _mm256_shuffle_epi8(x.lo, ix), b = _mm256_shuffle_epi8(x.hi, ix);
    // quads: rows 0-3 and 4-7 | 8-11 and 12-15
    _mm256_storeu_si256((__m256i *) p, _mm256_permute4x64_epi64(_mm256_unpacklo_epi64(a, b), 0xD8));
    _mm256_storeu_si256((__m256i *) q, _mm256_permute4x64_epi64(_mm256_unpackhi_epi64(a, b), 0xD8));
}
static FORK_INLINE void store_low_words(uint8_t * p, row_lanes x) {
    const __m256i m = _mm256_set1_epi32(0xFFFF);
    _mm256_storeu_si256((__m256i *) p, _mm256_permute4x64_epi64(_mm256_packus_epi32(_mm256_and_si256(x.lo, m), _mm256_and_si256(x.hi, m)), 0xD8));
}
static FORK_INLINE void store_high_words(uint8_t * p, row_lanes x) {
    _mm256_storeu_si256((__m256i *) p, _mm256_permute4x64_epi64(_mm256_packus_epi32(_mm256_srli_epi32(x.lo, 16), _mm256_srli_epi32(x.hi, 16)), 0xD8));
}
static FORK_INLINE void store_bytes(uint8_t * p, size_t step, row_lanes x) {
    const __m256i ix = _mm256_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m256i a = _mm256_shuffle_epi8(x.lo, ix), b = _mm256_shuffle_epi8(x.hi, ix);
    // dwords: byte 0 of rows 0-3, byte 1, 2, 3 | the same of rows 4-7
    const __m256i t0 = _mm256_unpacklo_epi32(a, b), t1 = _mm256_unpackhi_epi32(a, b);  // (byte 0: rows 0-3, 8-11; byte 1: ..) | (4-7, 12-15; ..)
    const __m256i u0 = _mm256_permute4x64_epi64(t0, 0xD8), u1 = _mm256_permute4x64_epi64(t1, 0xD8);  // byte 0 whole, byte 1 whole
    const __m256i order = _mm256_setr_epi8(0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15, 0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15);
    const __m256i w0 = _mm256_shuffle_epi8(u0, order), w1 = _mm256_shuffle_epi8(u1, order);
    _mm_storeu_si128((__m128i *) p,            _mm256_castsi256_si128(w0));
    _mm_storeu_si128((__m128i *) (p + step),   _mm256_extracti128_si256(w0, 1));
    _mm_storeu_si128((__m128i *) (p + 2*step), _mm256_castsi256_si128(w1));
    _mm_storeu_si128((__m128i *) (p + 3*step), _mm256_extracti128_si256(w1, 1));
}
static FORK_INLINE __m256i qh_chunks_half(__m256i h) {
    const prod2 t1 = mul_bytes2(h, 9), t2 = mul_next2(t1, 9);
    const __m256i p02 = high_bytes2(t1), p13 = high_bytes2(t2);
    auto number = [&](__m128i digit) {
        const __m256i T = _mm256_broadcastsi128_si256(digit);
        const __m256i q = _mm256_add_epi16(_mm256_maddubs_epi16(_mm256_shuffle_epi8(T, p02), _mm256_set1_epi16(3 << 8 | 27)),
                                           _mm256_maddubs_epi16(_mm256_shuffle_epi8(T, p13), _mm256_set1_epi16(1 << 8 | 9)));
        return _mm256_srli_epi16(_mm256_mulhi_epu16(_mm256_add_epi16(_mm256_slli_epi16(q, 8), _mm256_set1_epi16(80)), _mm256_set1_epi16(25891)), 5);
    };
    const __m256i first  = number(_mm_setr_epi8(0, 0, 0, 1, 1, 1, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0));
    const __m256i second = number(_mm_setr_epi8(0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 0, 0, 0, 0, 0, 0));
    return _mm256_or_si256(first, _mm256_slli_epi16(second, 8));
}
static FORK_INLINE row_lanes qh_chunks(row_lanes h) { return { qh_chunks_half(h.lo), qh_chunks_half(h.hi) }; }
template <int N>
static FORK_INLINE row_lanes shift_in(row_lanes lo, row_lanes hi) {
    return { _mm256_or_si256(_mm256_srli_epi32(lo.lo, N), _mm256_slli_epi32(hi.lo, 32 - N)), _mm256_or_si256(_mm256_srli_epi32(lo.hi, N), _mm256_slli_epi32(hi.hi, 32 - N)) };
}
static FORK_INLINE __m256i pair_bytes_half(__m256i f) {
    const __m256i even = _mm256_set1_epi16(0x00FF);
    const __m256i s01 = _mm256_or_si256(_mm256_and_si256(f, even), _mm256_andnot_si256(even, _mm256_slli_epi32(f, 5)));
    const __m256i s23 = _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi32(f, 10), even), _mm256_andnot_si256(even, _mm256_slli_epi32(f, 15)));
    // the upper words of the lanes from s23: there 10 and 15 bits put pairs 2 and 3
    return _mm256_blend_epi16(s01, s23, 0xAA);
}
// for p5_pairs2
static FORK_INLINE void store_pair_bytes(uint8_t * p, row_lanes f) {
    const __m256i m = _mm256_set1_epi8((char) (7 << 5));
    const __m256i a = _mm256_and_si256(_mm256_slli_epi32(pair_bytes_half(f.lo), 5), m), b = _mm256_and_si256(_mm256_slli_epi32(pair_bytes_half(f.hi), 5), m);
    _mm256_storeu_si256((__m256i *) p,        _mm256_permute2x128_si256(a, b, 0x20));
    _mm256_storeu_si256((__m256i *) (p + 32), _mm256_permute2x128_si256(a, b, 0x31));
}
static FORK_INLINE void store_pair_masks(uint8_t * p, row_lanes f) {
    const __m256i a = pair_bytes_half(f.lo), b = pair_bytes_half(f.hi);
    // the row halves of p5_lane
    const __m256i h0 = _mm256_permute2x128_si256(a, b, 0x20), h1 = _mm256_permute2x128_si256(a, b, 0x31);
    FORK_UNROLL
    for (int k = 0; k < 3; k++) {
        const int32_t m0 = _mm256_movemask_epi8(_mm256_slli_epi16(h0, 7 - k)), m1 = _mm256_movemask_epi8(_mm256_slli_epi16(h1, 7 - k));
        memcpy(p + 8*k,     &m0, 4);
        memcpy(p + 8*k + 4, &m1, 4);
    }
}
#endif

// upstream's types: blocks of 32 weights. Only for many columns (plain_product): one column takes less time than the copy
template <> struct plain_rows<GGML_TYPE_Q8_0> {
    static constexpr bool   HAS   = true;
    static constexpr int    SUBS  = 1;
    static constexpr size_t BYTES = 4*sizeof(block_q8_0);
    static FORK_INLINE void pack(const uint8_t * p, size_t rsz, uint8_t * sb) {
        FORK_UNROLL
        for (int c = 0; c < 4; c++) {
            const uint8_t * b = p + c*sizeof(block_q8_0);
            row_lanes d[4], v[8];
            rows_dwords(b, rsz, d);
            rows_dwords(b + offsetof(block_q8_0, qs),      rsz, v);
            rows_dwords(b + offsetof(block_q8_0, qs) + 16, rsz, v + 4);
            store_low_words(sb + 2*ROWS*c, d[0]);
            FORK_UNROLL
            for (int q = 0; q < 8; q++) {
                store_dwords(sb + scale_bytes(SC_F16X4) + Q8_CHUNK*c + 64*q, add_offset(v[q]));
            }
        }
    }
};
template <> struct plain_rows<GGML_TYPE_Q5_0> {
    static constexpr bool   HAS   = true;
    static constexpr int    SUBS  = 1;
    static constexpr size_t BYTES = 4*sizeof(block_q5_0);
    static FORK_INLINE void pack(const uint8_t * p, size_t rsz, uint8_t * sb) {
        static_assert(offsetof(block_q5_0, qh) == 2 && offsetof(block_q5_0, qs) == 6, "d, qh, qs");
        FORK_UNROLL
        for (int c = 0; c < 4; c++) {
            const uint8_t * b = p + c*sizeof(block_q5_0);
            uint8_t * cd = sb + scale_bytes(SC_F16X4) + U5_CHUNK*c;
            row_lanes d[4], v[4];
            rows_dwords(b, rsz, d);
            rows_dwords(b + offsetof(block_q5_0, qs), rsz, v);
            store_low_words(sb + 2*ROWS*c, d[0]);
            FORK_UNROLL
            for (int q = 0; q < 4; q++) {
                store_nibbles(cd + 32*q, cd + 32*(4 + q), v[q]);
            }
            store_dwords(cd + 256, fifth_bits(d[0], d[1]));
        }
    }
};

// The 24 qs bytes of a base-3 part, dwords q[0 .. 5]
static FORK_INLINE void store_part_qs(uint8_t * pd, const row_lanes * q) {
    FORK_UNROLL
    for (int c = 0; c < 4; c++) {
        store_dwords(pd + 32 + 96*c, q[c]);
    }
    store_words(pd + 32 + 64,        pd + 32 + 96 + 64,   q[4]);
    store_words(pd + 32 + 2*96 + 64, pd + 32 + 3*96 + 64, q[5]);
}

// N dwords (a multiple of 4) of the rows from byte p on
// byte 0 of every row to p, byte 1 to q
static FORK_INLINE void store_two_bytes(uint8_t * p, uint8_t * q, row_lanes x) {
    uint8_t t[4*ROWS];
    store_bytes(t, ROWS, x);
    memcpy(p, t,        ROWS);
    memcpy(q, t + ROWS, ROWS);
}

template <int N>
static FORK_INLINE void rows_dwords_n(const uint8_t * p, size_t stride, row_lanes * v) {
    FORK_UNROLL
    for (int i = 0; i < N/4; i++) {
        rows_dwords(p + 16*i, stride, v + 4*i);
    }
}

template <> struct plain_rows<GGML_TYPE_T3_2> {
    static constexpr bool   HAS   = true;
    static constexpr int    SUBS  = 4;
    static constexpr size_t BYTES = sizeof(block_t3_2);
    static FORK_INLINE void pack(const uint8_t * p, size_t rsz, uint8_t * sb) {
        constexpr size_t SB = ROWS + PART_BYTES;
        row_lanes v[28];
        rows_dwords_n<24>(p, rsz, v);
        rows_dwords(p + BYTES - 16, rsz, v + 24);  // dwords 23 .. 26
        store_bytes(sb, SB, v[0]);
        const row_lanes h01 = qh_chunks(v[1]), h23 = qh_chunks(v[2]);
        store_words(sb + ROWS,        sb + ROWS + SB,   h01);
        store_words(sb + ROWS + 2*SB, sb + ROWS + 3*SB, h23);
        v[24] = v[25];  // dwords 24, 25, 26
        v[25] = v[26];
        v[26] = v[27];
        FORK_UNROLL
        for (int s = 0; s < 4; s++) {
            store_part_qs(sb + ROWS + s*SB, v + 3 + 6*s);
        }
    }
};

template <> struct plain_rows<GGML_TYPE_T3_1> {
    static constexpr bool   HAS   = true;
    static constexpr int    SUBS  = 1;
    static constexpr size_t BYTES = sizeof(block_t3_1);
    static FORK_INLINE void pack(const uint8_t * p, size_t rsz, uint8_t * sb) {
        row_lanes v[8];
        rows_dwords(p, rsz, v);           // d, qh | qs[0 .. 11]
        rows_dwords(p + 12, rsz, v + 4);  // qs[8 .. 23]
        store_low_words(sb, v[0]);
        store_high_words(sb + 2*ROWS, qh_chunks(v[0]));
        const row_lanes qs[6] = { v[1], v[2], v[3], v[5], v[6], v[7] };
        store_part_qs(sb + 2*ROWS, qs);
    }
};

template <> struct plain_rows<GGML_TYPE_U9_1> {
    static constexpr bool   HAS   = true;
    static constexpr int    SUBS  = 1;
    static constexpr size_t BYTES = sizeof(block_u9_1);
    static FORK_INLINE void pack(const uint8_t * p, size_t rsz, uint8_t * sb) {
        row_lanes v[16];
        rows_dwords_n<12>(p, rsz, v);
        rows_dwords(p + BYTES - 16, rsz, v + 12);  // the last: qsb[22, 23], qhb
        uint8_t * pd = sb + 2*ROWS;
        store_low_words(sb, v[0]);
        store_high_words(pd,              qh_chunks(v[0]));
        store_high_words(pd + PART_BYTES, qh_chunks(v[15]));
        store_part_qs(pd, v + 1);
        const row_lanes qs[6] = { v[7], v[8], v[9], v[10], v[11], shift_in<16>(v[14], v[15]) };
        store_part_qs(pd + PART_BYTES, qs);
    }
};

template <> struct plain_rows<GGML_TYPE_T3_3> {
    static constexpr bool   HAS   = true;
    static constexpr int    SUBS  = 1;
    static constexpr size_t BYTES = sizeof(block_t3_3);
    static FORK_INLINE void pack(const uint8_t * p, size_t rsz, uint8_t * sb) {
        row_lanes v[8];
        rows_dwords(p, rsz, v);           // d[0], d[1] | qh, qs[0 .. 1] | qs[2 .. 5] | qs[6 .. 9]
        rows_dwords(p + 14, rsz, v + 4);  // qs[8 .. 23]
        store_words(sb, sb + 2*ROWS, v[0]);
        store_low_words(sb + 4*ROWS, qh_chunks(v[1]));
        const row_lanes qs[6] = { shift_in<16>(v[1], v[2]), shift_in<16>(v[2], v[3]), v[4], v[5], v[6], v[7] };
        store_part_qs(sb + 4*ROWS, qs);
    }
};

template <> struct plain_rows<GGML_TYPE_T3_4> {
    static constexpr bool   HAS   = true;
    static constexpr int    SUBS  = 2;
    static constexpr size_t BYTES = sizeof(block_t3_4);
    static FORK_INLINE void pack(const uint8_t * p, size_t rsz, uint8_t * sb) {
        constexpr size_t SB = ROWS + PART_BYTES;
        row_lanes v[16];
        rows_dwords(p,              rsz, v);       // k[0], k[1], qh[0] | qh[1], qs[0][0 .. 1] | qs[0][2 .. 9]
        rows_dwords(p + 14,         rsz, v + 4);   // qs[0][8 .. 23]
        rows_dwords(p + 30,         rsz, v + 8);   // qs[1][0 .. 15]
        rows_dwords(p + BYTES - 16, rsz, v + 12);  // qs[1][8 .. 23]
        store_two_bytes(sb, sb + SB, v[0]);
        store_high_words(sb + ROWS,     qh_chunks(v[0]));
        store_low_words(sb + ROWS + SB, qh_chunks(v[1]));
        const row_lanes q0[6] = { shift_in<16>(v[1], v[2]), shift_in<16>(v[2], v[3]), v[4], v[5], v[6], v[7] };
        const row_lanes q1[6] = { v[8], v[9], v[10], v[11], v[14], v[15] };
        store_part_qs(sb + ROWS,      q0);
        store_part_qs(sb + ROWS + SB, q1);
    }
};

template <> struct plain_rows<GGML_TYPE_U9_2> {
    static constexpr bool   HAS   = true;
    static constexpr int    SUBS  = 2;
    static constexpr size_t BYTES = sizeof(block_u9_2);
    static FORK_INLINE void pack(const uint8_t * p, size_t rsz, uint8_t * sb) {
        constexpr size_t SB = ROWS + 2*PART_BYTES;
        row_lanes v[28];
        rows_dwords_n<24>(p, rsz, v);
        rows_dwords(p + BYTES - 16, rsz, v + 24);  // the last: s[1].qsb[22, 23], s[1].qhb
        uint8_t * p0 = sb + ROWS, * p1 = p0 + SB;
        store_two_bytes(sb, sb + SB, v[0]);
        store_high_words(p0,             qh_chunks(v[0]));
        store_words(p0 + PART_BYTES, p1, qh_chunks(v[13]));
        store_high_words(p1 + PART_BYTES, qh_chunks(v[27]));
        store_part_qs(p0,              v + 1);
        store_part_qs(p0 + PART_BYTES, v + 7);
        store_part_qs(p1,              v + 14);
        const row_lanes qs[6] = { v[20], v[21], v[22], v[23], shift_in<16>(v[25], v[26]), shift_in<16>(v[26], v[27]) };
        store_part_qs(p1 + PART_BYTES, qs);
    }
};

template <> struct plain_rows<GGML_TYPE_U27_1> {
    static constexpr bool   HAS   = true;
    static constexpr int    SUBS  = 1;
    static constexpr size_t BYTES = sizeof(block_u27_1);
    static FORK_INLINE void pack(const uint8_t * p, size_t rsz, uint8_t * sb) {
        row_lanes v[20];
        rows_dwords_n<20>(p, rsz, v);
        uint8_t * pd = sb + 2*ROWS;
        store_low_words(sb, v[0]);
        store_high_words(pd, qh_chunks(v[0]));
        store_words(pd + PART_BYTES, pd + 2*PART_BYTES, qh_chunks(v[13]));
        store_part_qs(pd,                v + 1);
        store_part_qs(pd + PART_BYTES,   v + 7);
        store_part_qs(pd + 2*PART_BYTES, v + 14);
    }
};

template <> struct plain_rows<GGML_TYPE_U81_1> {
    static constexpr bool   HAS   = true;
    static constexpr int    SUBS  = 1;
    static constexpr size_t BYTES = sizeof(block_u81_1);
    static FORK_INLINE void pack(const uint8_t * p, size_t rsz, uint8_t * sb) {
        row_lanes v[28];
        rows_dwords_n<24>(p, rsz, v);
        rows_dwords(p + BYTES - 16, rsz, v + 24);  // dwords 23 .. 26
        uint8_t * pd = sb + 2*ROWS;
        store_low_words(sb, v[0]);
        store_high_words(pd, qh_chunks(v[0]));
        store_words(pd + PART_BYTES, pd + 2*PART_BYTES, qh_chunks(v[13]));
        store_low_words(pd + 3*PART_BYTES, qh_chunks(v[27]));
        store_part_qs(pd,                v + 1);
        store_part_qs(pd + PART_BYTES,   v + 7);
        store_part_qs(pd + 2*PART_BYTES, v + 14);
        const row_lanes qs[6] = { v[20], v[21], v[22], v[23], v[25], v[26] };
        store_part_qs(pd + 3*PART_BYTES, qs);
        memset(pd + 4*PART_BYTES, 0, 2*ROWS);
    }
};

template <> struct plain_rows<GGML_TYPE_P5_1> {
    static constexpr bool   HAS   = true;
    static constexpr int    SUBS  = 1;
    static constexpr size_t BYTES = sizeof(block_p5_1);
    // PAIRS: the pair fields as bytes behind the sub-block, in the place of the masks (decode_p5)
    template <bool PAIRS = false>
    static FORK_INLINE void pack(const uint8_t * p, size_t rsz, uint8_t * sb) {
        row_lanes v[12];
        rows_dwords_n<8>(p, rsz, v);
        rows_dwords(p + BYTES - 16, rsz, v + 8);  // dwords 6 .. 9
        store_high_words(sb, v[11]);
        uint8_t * pd = sb + 2*ROWS;
        FORK_UNROLL
        for (int c = 0; c < 4; c++) {
            store_dwords(pd + P5_CHUNK*c,      v[2*c]);
            store_dwords(pd + P5_CHUNK*c + 64, v[2*c + 1]);
        }
        // the 48 bits of the pair field, 12 a chunk
        const row_lanes h0 = v[10], h1 = v[11];
        const row_lanes f[4] = { h0, shift_in<12>(h0, h1), shift_in<24>(h0, h1), shift_in<4>(h1, h1) };
        FORK_UNROLL
        for (int c = 0; c < 4; c++) {
            if constexpr (PAIRS) {
                store_pair_bytes(pd + P5_PART_BYTES + 64*c, f[c]);
            } else {
                store_pair_masks(pd + 128 + P5_CHUNK*c, f[c]);
            }
        }
    }
};

// Blocks of 640 weights (T3_7, P5_4): the vector form of t3_7_sub and p5_4_sub, 16 rows at a time. One text for both vector
// lengths: `lanes` are the rows of a register, a dword each
#if defined(GGML_FORK_REPACK_512)
typedef __m512i lanes;
static FORK_INLINE lanes all8(int x)                      { return _mm512_set1_epi8((char) x); }
static FORK_INLINE lanes all16(int x)                     { return _mm512_set1_epi16((short) x); }
static FORK_INLINE lanes all32(int x)                     { return _mm512_set1_epi32(x); }
static FORK_INLINE lanes both(lanes a, lanes b)           { return _mm512_and_si512(a, b); }
static FORK_INLINE lanes either(lanes a, lanes b)         { return _mm512_or_si512(a, b); }
static FORK_INLINE lanes choose(lanes m, lanes a, lanes b) { return _mm512_ternarylogic_epi32(m, a, b, 0xCA); }  // m ? a : b
static FORK_INLINE lanes add8(lanes a, lanes b)           { return _mm512_add_epi8(a, b); }
static FORK_INLINE lanes add8_sat(lanes a, lanes b)       { return _mm512_adds_epu8(a, b); }
static FORK_INLINE lanes add16(lanes a, lanes b)          { return _mm512_add_epi16(a, b); }
static FORK_INLINE lanes madd8(lanes a, lanes b)          { return _mm512_maddubs_epi16(a, b); }
static FORK_INLINE lanes madd16(lanes a, lanes b)         { return _mm512_madd_epi16(a, b); }
static FORK_INLINE lanes mul16_high(lanes a, lanes b)     { return _mm512_mulhi_epu16(a, b); }
static FORK_INLINE lanes mul16_low(lanes a, lanes b)      { return _mm512_mullo_epi16(a, b); }
template <int N> static FORK_INLINE lanes left16(lanes a) { return _mm512_slli_epi16(a, N); }
template <int N> static FORK_INLINE lanes right16(lanes a) { return _mm512_srli_epi16(a, N); }
static FORK_INLINE lanes left32(lanes a, int n)           { return _mm512_sll_epi32(a, _mm_cvtsi32_si128(n)); }
template <int N> static FORK_INLINE lanes left32(lanes a) { return _mm512_slli_epi32(a, N); }
static FORK_INLINE lanes right32(lanes a, int n)          { return _mm512_srl_epi32(a, _mm_cvtsi32_si128(n)); }
template <int N> static FORK_INLINE lanes right32(lanes a) { return _mm512_srli_epi32(a, N); }
static FORK_INLINE lanes look(__m128i table, lanes i)     { return _mm512_shuffle_epi8(_mm512_broadcast_i32x4(table), i); }
static FORK_INLINE lanes shuffle8(lanes a, __m128i i)     { return _mm512_shuffle_epi8(a, _mm512_broadcast_i32x4(i)); }
typedef prod lanes_prod;
static FORK_INLINE lanes_prod mul8(lanes a, int m)        { return mul_bytes(a, m); }
static FORK_INLINE lanes_prod mul8_next(lanes_prod a, int m) { return mul_next(a, m); }
static FORK_INLINE lanes high8(lanes_prod a)              { return high_bytes(a); }
template <typename F, typename... X>
static FORK_INLINE row_lanes each_lanes(const F & f, const X & ... x) { return { f(x.v...) }; }
// weights 30 and 31 of a P5_4 chunk, in bytes 2 and 3, from P = 0 .. 31 (the bits above it are not read)
struct p5_4_last_table {
    alignas(64) int32_t of[32];
    constexpr p5_4_last_table() : of{} {
        for (int P = 0; P < 32; P++) {
            const int x = P << 3;
            of[P] = (5*x >> 8) << 16 | (5*(5*x & 255) >> 8) << 24;
        }
    }
};
static constexpr p5_4_last_table k_p5_4_last;
static FORK_INLINE lanes p5_4_last(lanes P) { return _mm512_permutex2var_epi32(load64(k_p5_4_last.of), P, load64(k_p5_4_last.of + 16)); }
// the five-level pairs P (a byte each): their upper three bits as three masks
static FORK_INLINE void store_pairs_as_masks(uint8_t * p, row_lanes x) {
    FORK_UNROLL
    for (int k = 0; k < 3; k++) {
        const uint64_t m = _cvtmask64_u64(_mm512_test_epi8_mask(x.v, all8(4 << k)));
        memcpy(p + 8*k, &m, 8);
    }
}
#else
typedef __m256i lanes;
static FORK_INLINE lanes all8(int x)                      { return _mm256_set1_epi8((char) x); }
static FORK_INLINE lanes all16(int x)                     { return _mm256_set1_epi16((short) x); }
static FORK_INLINE lanes all32(int x)                     { return _mm256_set1_epi32(x); }
static FORK_INLINE lanes both(lanes a, lanes b)           { return _mm256_and_si256(a, b); }
static FORK_INLINE lanes either(lanes a, lanes b)         { return _mm256_or_si256(a, b); }
static FORK_INLINE lanes choose(lanes m, lanes a, lanes b) { return _mm256_or_si256(_mm256_and_si256(m, a), _mm256_andnot_si256(m, b)); }
static FORK_INLINE lanes add8(lanes a, lanes b)           { return _mm256_add_epi8(a, b); }
static FORK_INLINE lanes add8_sat(lanes a, lanes b)       { return _mm256_adds_epu8(a, b); }
static FORK_INLINE lanes add16(lanes a, lanes b)          { return _mm256_add_epi16(a, b); }
static FORK_INLINE lanes madd8(lanes a, lanes b)          { return _mm256_maddubs_epi16(a, b); }
static FORK_INLINE lanes madd16(lanes a, lanes b)         { return _mm256_madd_epi16(a, b); }
static FORK_INLINE lanes mul16_high(lanes a, lanes b)     { return _mm256_mulhi_epu16(a, b); }
static FORK_INLINE lanes mul16_low(lanes a, lanes b)      { return _mm256_mullo_epi16(a, b); }
template <int N> static FORK_INLINE lanes left16(lanes a) { return _mm256_slli_epi16(a, N); }
template <int N> static FORK_INLINE lanes right16(lanes a) { return _mm256_srli_epi16(a, N); }
static FORK_INLINE lanes left32(lanes a, int n)           { return _mm256_sll_epi32(a, _mm_cvtsi32_si128(n)); }
template <int N> static FORK_INLINE lanes left32(lanes a) { return _mm256_slli_epi32(a, N); }
static FORK_INLINE lanes right32(lanes a, int n)          { return _mm256_srl_epi32(a, _mm_cvtsi32_si128(n)); }
template <int N> static FORK_INLINE lanes right32(lanes a) { return _mm256_srli_epi32(a, N); }
static FORK_INLINE lanes look(__m128i table, lanes i)     { return _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(table), i); }
static FORK_INLINE lanes shuffle8(lanes a, __m128i i)     { return _mm256_shuffle_epi8(a, _mm256_broadcastsi128_si256(i)); }
typedef prod2 lanes_prod;
static FORK_INLINE lanes_prod mul8(lanes a, int m)        { return mul_bytes2(a, m); }
static FORK_INLINE lanes_prod mul8_next(lanes_prod a, int m) { return mul_next2(a, m); }
static FORK_INLINE lanes high8(lanes_prod a)              { return high_bytes2(a); }
template <typename F, typename... X>
static FORK_INLINE row_lanes each_lanes(const F & f, const X & ... x) { return { f(x.lo...), f(x.hi...) }; }
static FORK_INLINE lanes p5_4_last(lanes P) {
    const lanes k = all16(5), f = left32<11>(P);
    return either(left32<16>(mul16_high(f, k)), left32<24>(mul16_high(mul16_low(f, k), k)));
}
static FORK_INLINE void store_pairs_as_masks(uint8_t * p, row_lanes x) {
    const lanes h0 = _mm256_permute2x128_si256(x.lo, x.hi, 0x20), h1 = _mm256_permute2x128_si256(x.lo, x.hi, 0x31);
    FORK_UNROLL
    for (int k = 0; k < 3; k++) {
        const int32_t m0 = _mm256_movemask_epi8(_mm256_sll_epi16(h0, _mm_cvtsi32_si128(5 - k))), m1 = _mm256_movemask_epi8(_mm256_sll_epi16(h1, _mm_cvtsi32_si128(5 - k)));
        memcpy(p + 8*k,     &m0, 4);
        memcpy(p + 8*k + 4, &m1, 4);
    }
}
#endif
// bytes A .. D of each row's dword, -1: 0
template <int A, int B, int C, int D>
static FORK_INLINE lanes pick(lanes x) {
    constexpr auto at = [](int row, int i) { return (char) (i < 0 ? -128 : 4*row + i); };
    return shuffle8(x, _mm_setr_epi8(at(0, A), at(0, B), at(0, C), at(0, D), at(1, A), at(1, B), at(1, C), at(1, D),
                                     at(2, A), at(2, B), at(2, C), at(2, D), at(3, A), at(3, B), at(3, C), at(3, D)));
}

// T3_7: weights 30 and 31 of the block's 20 chunks are the trits m = 2c and 2c + 1 of qx's 40, five a byte. A sub-block's qh in
// the group has the numbers 27 t_0 + 9 t_1 + 3 t_2 + t_3 of its chunks' weights 30 (OF = 0) and 31 (OF = 1), as qh_chunks makes
// them. Of digit N of the bytes in half H of qx: which go into sub-blocks 2G (low words) and 2G + 1 (high words), and with what
struct trit_step { int at[4]; int by[4]; bool any; };
static constexpr trit_step qx_step(int g, int of, int h, int n) {
    trit_step r = { { -1, -1, -1, -1 }, { 0, 0, 0, 0 }, false };
    for (int w = 0; w < 2 && 2*g + w < 5; w++) {
        int k = 2*w, by = 27;
        for (int c = 0; c < 4; c++, by /= 3) {
            const int m = 8*(2*g + w) + 2*c + of;
            if (m/20 == h && m % 5 == n) {
                r.at[k] = m/5 % 4;
                r.by[k] = by;
                r.any   = true;
                k++;
            }
        }
    }
    return r;
}
template <int G, int OF, int H, int N>
static FORK_INLINE void qx_add(lanes & q, const lanes d[2][5]) {
    constexpr trit_step S = qx_step(G, OF, H, N);
    if constexpr (S.any) {
        q = add16(q, madd8(pick<S.at[0], S.at[1], S.at[2], S.at[3]>(d[H][N]), all32(S.by[0] | S.by[1] << 8 | S.by[2] << 16 | S.by[3] << 24)));
    }
}
template <int G, int OF, size_t... I>
static FORK_INLINE lanes qx_number(const lanes d[2][5], std::index_sequence<I...>) {
    lanes q = all8(0);
    (qx_add<G, OF, (int) I/5, (int) I % 5>(q, d), ...);
    // ceil(256 q / 81) for q = 0 .. 80
    return right16<5>(mul16_high(add16(left16<8>(q), all16(80)), all16(25891)));
}
// qh of sub-blocks 2G and 2G + 1, in the low and high words
template <int G>
static FORK_INLINE lanes qx_words(lanes x0, lanes x1) {
    lanes d[2][5];
    lanes_prod t0 = mul8(x0, 3), t1 = mul8(x1, 3);
    FORK_UNROLL
    for (int n = 0; n < 5; n++) {
        d[0][n] = high8(t0);
        d[1][n] = high8(t1);
        t0 = mul8_next(t0, 3);
        t1 = mul8_next(t1, 3);
    }
    return either(qx_number<G, 0>(d, std::make_index_sequence<10>{}), left16<8>(qx_number<G, 1>(d, std::make_index_sequence<10>{})));
}

template <> struct plain_rows<GGML_TYPE_T3_7> {
    static constexpr bool   HAS   = true;
    static constexpr int    SUBS  = 5;
    static constexpr size_t BYTES = sizeof(block_t3_7);
    static FORK_INLINE void pack(const uint8_t * p, size_t rsz, uint8_t * sb) {
        constexpr size_t SB = 4*ROWS + PART_BYTES;
        row_lanes d[8], x[4];
        rows_dwords(p, rsz, d);
        rows_dwords(p + 4, rsz, d + 4);
        d[4] = d[7];  // dword 4
        rows_dwords(p + BYTES - 16, rsz, x);  // qx in the last two
        uint8_t * qh = sb + 4*ROWS;
        store_words(qh,        qh + SB,   each_lanes([](lanes a, lanes b) FORK_LAMBDA { return qx_words<0>(a, b); }, x[2], x[3]));
        store_words(qh + 2*SB, qh + 3*SB, each_lanes([](lanes a, lanes b) FORK_LAMBDA { return qx_words<1>(a, b); }, x[2], x[3]));
        store_low_words(qh + 4*SB,        each_lanes([](lanes a, lanes b) FORK_LAMBDA { return qx_words<2>(a, b); }, x[2], x[3]));
        FORK_UNROLL
        for (int s = 0; s < 5; s++) {
            store_words(sb + s*SB, sb + s*SB + 2*ROWS, d[s]);
            row_lanes qs[8];
            rows_dwords(p + offsetof(block_t3_7, qq) + 16*s, rsz, qs);
            rows_dwords(p + offsetof(block_t3_7, qp) + 8*s,  rsz, qs + 4);  // (the first two)
            store_part_qs(sb + s*SB + 4*ROWS, qs);
        }
    }
};

// P5_4: weights 24 .. 27 (u) and 28 .. 31 (v) of a chunk as codes 0 .. 4, from its words A and B and the 11 bits x of qx (p5_4_sub).
// A digit of a fraction f in 16 bits is the high half of 5 f, and the low half is the fraction of the next one
static FORK_INLINE void p5_4_codes(lanes a, lanes b, lanes x, lanes & u, lanes & v) {
    // the 19 bits: bit 0 of the 8 code bytes, then x
    const lanes low = madd16(madd8(either(both(a, all8(1)), both(left32<4>(b), all8(16))), all32(1 | 2 << 8 | 4 << 16 | 8 << 24)), all16(1));
    const lanes all = either(low, left32<8>(both(x, all32(0x7FF))));
    // S's six digits, two at a time: 125 S begins with the fourth
    const lanes S = both(all, all32(0x3FFF));
    lanes f = either(left32<2>(S), left32<18>(madd16(S, all32(125))));
    const lanes k = all16(5);
    const lanes d03 = mul16_high(f, k);
    f = mul16_low(f, k);
    const lanes d14 = mul16_high(f, k);
    f = mul16_low(f, k);
    const lanes d25 = mul16_high(f, k);
    const lanes e = either(d03, left32<8>(d14));  // digits 0, 1, 3, 4
    u = either(pick<0, 1, -1, 2>(e), pick<-1, -1, 0, -1>(d25));
    v = either(either(pick<3, -1, -1, -1>(e), pick<-1, 2, -1, -1>(d25)), p5_4_last(right32<14>(all)));
}
// the pairs P of the chunk, P5_1's, a byte each: ceil(32 p / 25), p = 5 u + v = 0 .. 24
static FORK_INLINE lanes p5_4_pairs(lanes u, lanes v) {
    const lanes p = add8(add8(u, left32<2>(u)), v);
    return either(look(_mm_setr_epi8(0, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 15, 16, 17, 18, 20), add8_sat(p, all8(112))),
                  look(_mm_setr_epi8(21, 22, 24, 25, 26, 27, 29, 30, 31, 0, 0, 0, 0, 0, 0, 0), add8(p, all8(-16))));
}

#if defined(GGML_FORK_REPACK_512)
static FORK_INLINE void p5_4_codes_of(row_lanes a, row_lanes b, row_lanes x, row_lanes & u, row_lanes & v) { p5_4_codes(a.v, b.v, x.v, u.v, v.v); }
static FORK_INLINE void store_row_halves(uint8_t * p, row_lanes x) { store_dwords(p, x); }
#else
static FORK_INLINE void p5_4_codes_of(row_lanes a, row_lanes b, row_lanes x, row_lanes & u, row_lanes & v) {
    p5_4_codes(a.lo, b.lo, x.lo, u.lo, v.lo);
    p5_4_codes(a.hi, b.hi, x.hi, u.hi, v.hi);
}
// the row halves of a code vector (load_half)
static FORK_INLINE void store_row_halves(uint8_t * p, row_lanes x) {
    _mm256_storeu_si256((__m256i *) p,        _mm256_permute2x128_si256(x.lo, x.hi, 0x20));
    _mm256_storeu_si256((__m256i *) (p + 32), _mm256_permute2x128_si256(x.lo, x.hi, 0x31));
}
#endif

template <> struct plain_rows<GGML_TYPE_P5_4> {
    static constexpr bool   HAS   = true;
    static constexpr int    SUBS  = 5;
    static constexpr size_t BYTES = sizeof(block_p5_4);
    // CODES: weights 24 .. 31 of each chunk as codes, behind the sub-block they belong to, in the place of the pairs (decode_p5)
    template <bool CODES = false>
    static FORK_INLINE void pack(const uint8_t * p, size_t rsz, uint8_t * sb) {
        constexpr size_t SB = 4*ROWS + P5_PART_BYTES + (CODES ? copy_extra(GGML_TYPE_P5_4) : 0);
        row_lanes d[8], x[8];
        rows_dwords(p, rsz, d);
        rows_dwords(p + 4, rsz, d + 4);
        d[4] = d[7];  // dword 4
        rows_dwords(p + BYTES - 28, rsz, x);
        rows_dwords(p + BYTES - 16, rsz, x + 3);
        x[7] = x[6];
        FORK_UNROLL
        for (int s = 0; s < 5; s++) {
            uint8_t * pd = sb + s*SB + 4*ROWS;
            store_words(sb + s*SB, sb + s*SB + 2*ROWS, d[s]);
            row_lanes w[8];
            rows_dwords(p + offsetof(block_p5_4, qs) + 32*s,      rsz, w);
            rows_dwords(p + offsetof(block_p5_4, qs) + 32*s + 16, rsz, w + 4);
            FORK_UNROLL
            for (int c = 0; c < 4; c++) {
                const int bit = 11*(4*s + c), i = bit/32, n = bit % 32;
                // (a shift by 32 or more gives 0)
                const row_lanes f = each_lanes([n](lanes lo, lanes hi) FORK_LAMBDA { return either(right32(lo, n), left32(hi, 32 - n)); }, x[i], x[i + 1]);
                row_lanes u, v;
                p5_4_codes_of(w[2*c], w[2*c + 1], f, u, v);
                if constexpr (CODES) {
                    store_dwords(pd + P5_CHUNK*c,                    w[2*c]);
                    store_dwords(pd + P5_CHUNK*c + 64,               w[2*c + 1]);
                    store_row_halves(pd + P5_PART_BYTES + 128*c,      u);
                    store_row_halves(pd + P5_PART_BYTES + 128*c + 64, v);
                } else {
                    const row_lanes P = each_lanes([](lanes y, lanes z) FORK_LAMBDA { return p5_4_pairs(y, z); }, u, v);
                    store_dwords(pd + P5_CHUNK*c,      each_lanes([](lanes a, lanes y) FORK_LAMBDA { return choose(all8(1), y, a); }, w[2*c], P));
                    store_dwords(pd + P5_CHUNK*c + 64, each_lanes([](lanes b, lanes y) FORK_LAMBDA { return choose(all8(1), right32<1>(y), b); }, w[2*c + 1], P));
                    store_pairs_as_masks(pd + 128 + P5_CHUNK*c, P);
                }
            }
        }
    }
};

#elif defined(GGML_FORK_REPACK_NEON)

// NEON: a copy keeps the qh bytes as the rows have them, and of the five-level type a row's pair field. The decoders take them
// like that (PLAIN), which costs them a few operations a sub-block; the repack brings them into the group's form (repacked_form)

// halfword i of the 8 bytes at p + r*rsz of 8 rows in v[i]
FORK_TILE_FN void rows_halves(const uint8_t * p, size_t rsz, uint8x16_t v[4]) {
    const auto two = [&](int r) FORK_INLINE {
        return zip1_u16(vcombine_u8(vld1_u8(p + r*rsz), vdup_n_u8(0)), vcombine_u8(vld1_u8(p + (r + 1)*rsz), vdup_n_u8(0)));
    };
    const uint8x16_t a = two(0), b = two(2), c = two(4), d = two(6);
    const uint64x2_t e = vreinterpretq_u64_u8(zip1_u32(a, b)), f = vreinterpretq_u64_u8(zip2_u32(a, b));
    const uint64x2_t g = vreinterpretq_u64_u8(zip1_u32(c, d)), h = vreinterpretq_u64_u8(zip2_u32(c, d));
    v[0] = vreinterpretq_u8_u64(vzip1q_u64(e, g));
    v[1] = vreinterpretq_u8_u64(vzip2q_u64(e, g));
    v[2] = vreinterpretq_u8_u64(vzip1q_u64(f, h));
    v[3] = vreinterpretq_u8_u64(vzip2q_u64(f, h));
}
// dword i of the 16 bytes at p + r*rsz of 4 rows in v[i]
FORK_TILE_FN void rows_dwords(const uint8_t * p, size_t rsz, uint8x16_t v[4]) {
    const uint8x16_t r0 = vld1q_u8(p), r1 = vld1q_u8(p + rsz), r2 = vld1q_u8(p + 2*rsz), r3 = vld1q_u8(p + 3*rsz);
    const uint8x16_t a = zip1_u32(r0, r2), b = zip2_u32(r0, r2), c = zip1_u32(r1, r3), d = zip2_u32(r1, r3);
    v[0] = zip1_u32(a, c);
    v[1] = zip2_u32(a, c);
    v[2] = zip1_u32(b, d);
    v[3] = zip2_u32(b, d);
}
// The 24 qs bytes of 16 rows, 16 at qs and 8 at qp, into the base-3 part at pd. Eight rows at a time: their code vectors go out in
// pairs
FORK_TILE_FN void pack_qs(const uint8_t * qs, const uint8_t * qp, size_t rsz, uint8_t * pd) {
    unrolled<2>([&](auto half) FORK_INLINE {
        constexpr int h = decltype(half)::value;
        const uint8_t * p = qs + 8*h*rsz;
        uint8x16_t a[4], b[4], w[4];
        rows_dwords(p,         rsz, a);
        rows_dwords(p + 4*rsz, rsz, b);
        unrolled<4>([&](auto chunk) FORK_INLINE {
            constexpr int c = decltype(chunk)::value;
            store_two((uint8x16_t *) (pd + 32 + 96*c + 32*h), a[c], b[c]);
        });
        rows_halves(qp + 8*h*rsz, rsz, w);
        unrolled<4>([&](auto chunk) FORK_INLINE {
            constexpr int c = decltype(chunk)::value;
            vst1q_u8(pd + 32 + 96*c + 64 + 16*h, w[c]);
        });
    });
}
FORK_TILE_FN void pack_qs(const uint8_t * qs, size_t rsz, uint8_t * pd) { pack_qs(qs, qs + 16, rsz, pd); }

template <> struct plain_rows<GGML_TYPE_T3_2> {
    static constexpr bool   HAS   = true;
    static constexpr int    SUBS  = 4;
    static constexpr size_t BYTES = sizeof(block_t3_2);
    static FORK_INLINE void pack(const uint8_t * p, size_t rsz, uint8_t * sb) {
        constexpr size_t SB = ROWS + PART_BYTES;
        uint8x16_t k[2][2];
        unrolled<2>([&](auto half) FORK_INLINE {
            constexpr int h = decltype(half)::value;
            uint8x16_t v[4], w[4];
            rows_halves(p + 8*h*rsz,     rsz, v);  // k[0 .. 1], k[2 .. 3], qh[0], qh[1]
            rows_halves(p + 8*h*rsz + 8, rsz, w);  // qh[2], qh[3]
            k[0][h] = v[0];
            k[1][h] = v[1];
            vst1q_u8(sb + ROWS + 16*h,        v[2]);
            vst1q_u8(sb + ROWS + 16*h + SB,   v[3]);
            vst1q_u8(sb + ROWS + 16*h + 2*SB, w[0]);
            vst1q_u8(sb + ROWS + 16*h + 3*SB, w[1]);
        });
        vst1q_u8(sb,        vuzp1q_u8(k[0][0], k[0][1]));
        vst1q_u8(sb + SB,   vuzp2q_u8(k[0][0], k[0][1]));
        vst1q_u8(sb + 2*SB, vuzp1q_u8(k[1][0], k[1][1]));
        vst1q_u8(sb + 3*SB, vuzp2q_u8(k[1][0], k[1][1]));
        for (int s = 0; s < 4; s++) {
            pack_qs(p + offsetof(block_t3_2, qs) + 24*s, rsz, sb + s*SB + ROWS);
        }
    }
};

template <> struct plain_rows<GGML_TYPE_T3_1> {
    static constexpr bool   HAS   = true;
    static constexpr int    SUBS  = 1;
    static constexpr size_t BYTES = sizeof(block_t3_1);
    static FORK_INLINE void pack(const uint8_t * p, size_t rsz, uint8_t * sb) {
        unrolled<2>([&](auto half) FORK_INLINE {
            constexpr int h = decltype(half)::value;
            uint8x16_t v[4];
            rows_halves(p + 8*h*rsz, rsz, v);  // d, qh
            vst1q_u8(sb + 16*h,          v[0]);
            vst1q_u8(sb + 16*h + 2*ROWS, v[1]);
        });
        pack_qs(p + offsetof(block_t3_1, qs), rsz, sb + 2*ROWS);
    }
};

template <> struct plain_rows<GGML_TYPE_U9_1> {
    static constexpr bool   HAS   = true;
    static constexpr int    SUBS  = 1;
    static constexpr size_t BYTES = sizeof(block_u9_1);
    static FORK_INLINE void pack(const uint8_t * p, size_t rsz, uint8_t * sb) {
        uint8_t * pd = sb + 2*ROWS;
        unrolled<2>([&](auto half) FORK_INLINE {
            constexpr int h = decltype(half)::value;
            uint8x16_t v[4], w[4];
            rows_halves(p + 8*h*rsz,             rsz, v);  // d, qha
            rows_halves(p + 8*h*rsz + BYTES - 8, rsz, w);  // the last: qhb
            vst1q_u8(sb + 16*h, v[0]);
            vst1q_u8(pd + 16*h, v[1]);
            vst1q_u8(pd + 16*h + PART_BYTES, w[3]);
        });
        pack_qs(p + offsetof(block_u9_1, qsa), rsz, pd);
        pack_qs(p + offsetof(block_u9_1, qsb), rsz, pd + PART_BYTES);
    }
};

template <> struct plain_rows<GGML_TYPE_T3_3> {
    static constexpr bool   HAS   = true;
    static constexpr int    SUBS  = 1;
    static constexpr size_t BYTES = sizeof(block_t3_3);
    static FORK_INLINE void pack(const uint8_t * p, size_t rsz, uint8_t * sb) {
        unrolled<2>([&](auto half) FORK_INLINE {
            constexpr int h = decltype(half)::value;
            uint8x16_t v[4];
            rows_halves(p + 8*h*rsz, rsz, v);  // d[0], d[1], qh
            vst1q_u8(sb + 16*h,          v[0]);
            vst1q_u8(sb + 16*h + 2*ROWS, v[1]);
            vst1q_u8(sb + 16*h + 4*ROWS, v[2]);
        });
        pack_qs(p + offsetof(block_t3_3, qs), rsz, sb + 4*ROWS);
    }
};

template <> struct plain_rows<GGML_TYPE_T3_4> {
    static constexpr bool   HAS   = true;
    static constexpr int    SUBS  = 2;
    static constexpr size_t BYTES = sizeof(block_t3_4);
    static FORK_INLINE void pack(const uint8_t * p, size_t rsz, uint8_t * sb) {
        constexpr size_t SB = ROWS + PART_BYTES;
        uint8x16_t k[2];
        unrolled<2>([&](auto half) FORK_INLINE {
            constexpr int h = decltype(half)::value;
            uint8x16_t v[4];
            rows_halves(p + 8*h*rsz, rsz, v);  // k[0 .. 1], qh[0], qh[1]
            k[h] = v[0];
            vst1q_u8(sb + ROWS + 16*h,      v[1]);
            vst1q_u8(sb + ROWS + 16*h + SB, v[2]);
        });
        vst1q_u8(sb,      vuzp1q_u8(k[0], k[1]));
        vst1q_u8(sb + SB, vuzp2q_u8(k[0], k[1]));
        pack_qs(p + offsetof(block_t3_4, qs),      rsz, sb + ROWS);
        pack_qs(p + offsetof(block_t3_4, qs) + 24, rsz, sb + ROWS + SB);
    }
};

template <> struct plain_rows<GGML_TYPE_U9_2> {
    static constexpr bool   HAS   = true;
    static constexpr int    SUBS  = 2;
    static constexpr size_t BYTES = sizeof(block_u9_2);
    static FORK_INLINE void pack(const uint8_t * p, size_t rsz, uint8_t * sb) {
        constexpr size_t SB = ROWS + 2*PART_BYTES, S0 = offsetof(block_u9_2, s), S1 = S0 + sizeof(block_u9_2_sub);
        uint8_t * p0 = sb + ROWS, * p1 = p0 + SB;
        uint8x16_t k[2];
        unrolled<2>([&](auto half) FORK_INLINE {
            constexpr int h = decltype(half)::value;
            uint8x16_t v[4], w[4], x[4];
            rows_halves(p + 8*h*rsz,             rsz, v);  // k[0 .. 1], s[0].qha
            rows_halves(p + 8*h*rsz + S1 - 2,    rsz, w);  // s[0].qhb, s[1].qha
            rows_halves(p + 8*h*rsz + BYTES - 8, rsz, x);  // the last: s[1].qhb
            k[h] = v[0];
            vst1q_u8(p0 + 16*h,              v[1]);
            vst1q_u8(p0 + 16*h + PART_BYTES, w[0]);
            vst1q_u8(p1 + 16*h,              w[1]);
            vst1q_u8(p1 + 16*h + PART_BYTES, x[3]);
        });
        vst1q_u8(sb,      vuzp1q_u8(k[0], k[1]));
        vst1q_u8(sb + SB, vuzp2q_u8(k[0], k[1]));
        pack_qs(p + S0 + offsetof(block_u9_2_sub, qsa), rsz, p0);
        pack_qs(p + S0 + offsetof(block_u9_2_sub, qsb), rsz, p0 + PART_BYTES);
        pack_qs(p + S1 + offsetof(block_u9_2_sub, qsa), rsz, p1);
        pack_qs(p + S1 + offsetof(block_u9_2_sub, qsb), rsz, p1 + PART_BYTES);
    }
};

template <> struct plain_rows<GGML_TYPE_U27_1> {
    static constexpr bool   HAS   = true;
    static constexpr int    SUBS  = 1;
    static constexpr size_t BYTES = sizeof(block_u27_1);
    static FORK_INLINE void pack(const uint8_t * p, size_t rsz, uint8_t * sb) {
        uint8_t * pd = sb + 2*ROWS;
        unrolled<2>([&](auto half) FORK_INLINE {
            constexpr int h = decltype(half)::value;
            uint8x16_t v[4], w[4];
            rows_halves(p + 8*h*rsz,                              rsz, v);  // d, qha
            rows_halves(p + 8*h*rsz + offsetof(block_u27_1, qhb), rsz, w);  // qhb, qhc
            vst1q_u8(sb + 16*h, v[0]);
            vst1q_u8(pd + 16*h, v[1]);
            vst1q_u8(pd + 16*h + PART_BYTES,   w[0]);
            vst1q_u8(pd + 16*h + 2*PART_BYTES, w[1]);
        });
        pack_qs(p + offsetof(block_u27_1, qsa), rsz, pd);
        pack_qs(p + offsetof(block_u27_1, qsb), rsz, pd + PART_BYTES);
        pack_qs(p + offsetof(block_u27_1, qsc), rsz, pd + 2*PART_BYTES);
    }
};

template <> struct plain_rows<GGML_TYPE_U81_1> {
    static constexpr bool   HAS   = true;
    static constexpr int    SUBS  = 1;
    static constexpr size_t BYTES = sizeof(block_u81_1);
    static FORK_INLINE void pack(const uint8_t * p, size_t rsz, uint8_t * sb) {
        uint8_t * pd = sb + 2*ROWS;
        unrolled<2>([&](auto half) FORK_INLINE {
            constexpr int h = decltype(half)::value;
            uint8x16_t v[4], w[4], x[4];
            rows_halves(p + 8*h*rsz,                              rsz, v);  // d, qha
            rows_halves(p + 8*h*rsz + offsetof(block_u81_1, qhb), rsz, w);  // qhb, qhc
            rows_halves(p + 8*h*rsz + BYTES - 8,                  rsz, x);  // the last four: qhe, pad
            vst1q_u8(sb + 16*h, v[0]);
            vst1q_u8(pd + 16*h, v[1]);
            vst1q_u8(pd + 16*h + PART_BYTES,   w[0]);
            vst1q_u8(pd + 16*h + 2*PART_BYTES, w[1]);
            vst1q_u8(pd + 16*h + 3*PART_BYTES, x[2]);
        });
        pack_qs(p + offsetof(block_u81_1, qsa), rsz, pd);
        pack_qs(p + offsetof(block_u81_1, qsb), rsz, pd + PART_BYTES);
        pack_qs(p + offsetof(block_u81_1, qsc), rsz, pd + 2*PART_BYTES);
        pack_qs(p + offsetof(block_u81_1, qse), rsz, pd + 3*PART_BYTES);
    }
};

template <> struct plain_rows<GGML_TYPE_P5_1> {
    static constexpr bool   HAS   = true;
    static constexpr int    SUBS  = 1;
    static constexpr size_t BYTES = sizeof(block_p5_1);
    static FORK_INLINE void pack(const uint8_t * p, size_t rsz, uint8_t * sb) {
        uint8_t * pd = sb + 2*ROWS;
        unrolled<2>([&](auto half) FORK_INLINE {
            constexpr int h = decltype(half)::value;
            const uint8_t * q = p + 8*h*rsz;
            // the A and B words of chunks 0 and 1, then of 2 and 3
            unrolled<2>([&](auto two) FORK_INLINE {
                constexpr int t = decltype(two)::value;
                uint8x16_t a[4], b[4];
                rows_dwords(q + 16*t,         rsz, a);
                rows_dwords(q + 16*t + 4*rsz, rsz, b);
                unrolled<4>([&](auto word) FORK_INLINE {
                    constexpr int i = decltype(word)::value;
                    store_two((uint8x16_t *) (pd + P5_CHUNK*(2*t + i/2) + 64*(i % 2) + 32*h), a[i], b[i]);
                });
            });
            // the pair field in three halfwords, and the scale
            uint8x16_t v[4];
            rows_halves(q + 32, rsz, v);
            vst1q_u8(pd + P5_CHUNK*2*h + 128,                  zip1_u16(v[0], v[1]));
            vst1q_u8(pd + P5_CHUNK*(2*h + 1) + 128,            zip2_u16(v[0], v[1]));
            vst1_u8 (pd + P5_CHUNK*2*h + 128 + 16,             vget_low_u8(v[2]));
            vst1_u8 (pd + P5_CHUNK*(2*h + 1) + 128 + 16,       vget_high_u8(v[2]));
            vst1q_u8(sb + 16*h, v[3]);
        });
    }
};
static_assert(offsetof(block_p5_1, d) == 38, "the pair field's 6 bytes and the scale end a block");

// Types with blocks of 640 weights: the scales of 16 rows' blocks, of sub-block s at sb + s*sb_bytes
FORK_TILE_FN void pack_scales10(const uint8_t * p, size_t rsz, uint8_t * sb, size_t sb_bytes) {
    unrolled<2>([&](auto half) FORK_INLINE {
        constexpr int h = decltype(half)::value;
        unrolled<3>([&](auto four) FORK_INLINE {
            constexpr int i = decltype(four)::value;
            uint8x16_t v[4];
            rows_halves(p + 8*h*rsz + 8*i, rsz, v);
            for (int j = 0; j < (i < 2 ? 4 : 2); j++) {
                const int n = 4*i + j;
                vst1q_u8(sb + n/2*sb_bytes + 2*ROWS*(n % 2) + 16*h, v[j]);
            }
        });
    });
}

// A byte with four trits, of the number q = 0 .. 80, has to be 256 q/81 or above and below 256 (q + 1)/81
static inline uint8x16_t trits4_byte(uint8x16_t q) {
    return vsraq_n_u8(vmlaq_u8(vdupq_n_u8(2), q, mul_u8<MUL_3>()), vsraq_n_u8(q, q, 2), 3);
}

template <> struct plain_rows<GGML_TYPE_T3_7> {
    static constexpr bool   HAS   = true;
    static constexpr int    SUBS  = 5;
    static constexpr size_t BYTES = sizeof(block_t3_7);
    static FORK_INLINE void pack(const uint8_t * p, size_t rsz, uint8_t * sb) {
        constexpr size_t SB = 4*ROWS + PART_BYTES;
        pack_scales10(p, rsz, sb, SB);
        for (int s = 0; s < 5; s++) {
            pack_qs(p + offsetof(block_t3_7, qq) + 16*s, p + offsetof(block_t3_7, qp) + 8*s, rsz, sb + s*SB + 4*ROWS);
        }
        // Weights 30 and 31 of the 20 chunks are 40 trits, 5 a byte. A copy has T3_3's two bytes a sub-block, with trits 8s .. 8s+3 and
        // 8s+4 .. 8s+7. A byte is a fraction, so times 3^n it begins with trit n: four trits of one byte are ready after that.
        // The others lie across two bytes, in the same three ways in bytes 0 .. 3 and in bytes 4 .. 7
        const uint8x16_t m3 = mul_u8<MUL_3>(), m9 = mul_u8<MUL_9>(), m27 = mul_u8<MUL_27>();
        unrolled<2>([&](auto half) FORK_INLINE {
            constexpr int h = decltype(half)::value;
            uint8x16_t v[4];
            rows_halves(p + 8*h*rsz + offsetof(block_t3_7, qx), rsz, v);
            // bytes i and i + 4 of 8 rows
            const uint8x16_t b0 = vtrn1q_u8(v[0], v[2]), b1 = vtrn2q_u8(v[0], v[2]), b2 = vtrn1q_u8(v[1], v[3]), b3 = vtrn2q_u8(v[1], v[3]);
            const auto first = [&](uint8x16_t b) FORK_INLINE { return vshrq_n_u8(vhaddq_u8(b, vshrq_n_u8(b, 1)), 6); };  // 3 b >> 8
            uint8x16_t n1, f1;
            mul_hi_lo(b1, m27, n1, f1);
            const uint8x16_t t0 = first(vmulq_u8(vmulq_u8(b0, m27), m3));
            const uint8x16_t x0 = trits4_byte(vmlaq_u8(n1, t0, m27));                                                    // 4 | 0 1 2
            const uint8x16_t x1 = trits4_byte(vmlaq_u8(trits2_neon(b2, m9), trits2_neon(f1, m9), m9));                      // 3 4 | 0 1
            const uint8x16_t x2 = trits4_byte(vmlaq_u8(first(b3), mul_high(vmulq_u8(b2, m9), m27), m3));                    // 2 3 4 | 0
            const uint8x16_t x3 = vmulq_u8(b3, m3);                                                                         // 1 2 3 4
            uint8_t * qh = sb + 4*ROWS + 16*h;
            vst1q_u8(qh,        vtrn1q_u8(b0, x0));
            vst1q_u8(qh + SB,   vtrn1q_u8(x1, x2));
            vst1q_u8(qh + 2*SB, vbslq_u8(vreinterpretq_u8_u16(vdupq_n_u16(0x00FF)), x3, b0));
            vst1q_u8(qh + 3*SB, vtrn2q_u8(x0, x1));
            vst1q_u8(qh + 4*SB, vtrn2q_u8(x2, x3));
        });
    }
};

template <> struct plain_rows<GGML_TYPE_P5_4> {
    static constexpr bool   HAS   = true;
    static constexpr int    SUBS  = 5;
    static constexpr size_t BYTES = sizeof(block_p5_4);
    static FORK_INLINE void pack(const uint8_t * p, size_t rsz, uint8_t * sb) {
        constexpr size_t SB = 4*ROWS + P5_PART_BYTES;
        pack_scales10(p, rsz, sb, SB);
        unrolled<5>([&](auto sub) FORK_INLINE {
            constexpr int s = decltype(sub)::value;
            uint8_t * pd = sb + s*SB + 4*ROWS;
            // the A and B words of chunks 0 and 1, then of 2 and 3
            unrolled<4>([&](auto part) FORK_INLINE {
                constexpr int h = decltype(part)::value/2, t = decltype(part)::value % 2;
                const uint8_t * q = p + offsetof(block_p5_4, qs) + 32*s + 8*h*rsz + 16*t;
                uint8x16_t a[4], b[4];
                rows_dwords(q,         rsz, a);
                rows_dwords(q + 4*rsz, rsz, b);
                unrolled<4>([&](auto word) FORK_INLINE {
                    constexpr int i = decltype(word)::value;
                    store_two((uint8x16_t *) (pd + P5_CHUNK*(2*t + i/2) + 64*(i % 2) + 32*h), a[i], b[i]);
                });
            });
            // the sub-block's 44 bits of the field from bit 44 s on, as a row's first 32 bits and the next 16. The last ones are read
            // from two bytes before them, inside the block
            constexpr int at = s < 4 ? 44*s/8 : 20, shift = 44*s - 8*at;
            static_assert(at + 8 <= (int) sizeof(((block_p5_4 *) nullptr)->qx), "inside the field");
            unrolled<4>([&](auto quad) FORK_INLINE {
                constexpr int k = decltype(quad)::value;
                const uint8_t * q = p + offsetof(block_p5_4, qx) + at + 4*k*rsz;
                const auto two = [&](int r) FORK_INLINE {
                    const uint64x2_t x = vreinterpretq_u64_u8(vcombine_u8(vld1_u8(q + r*rsz), vld1_u8(q + (r + 1)*rsz)));
                    if constexpr (shift > 0) {
                        return vreinterpretq_u32_u64(vshrq_n_u64(x, shift));
                    } else {
                        return vreinterpretq_u32_u64(x);
                    }
                };
                const uint32x4_t a = two(0), b = two(2);
                vst1q_u8(pd + P5_CHUNK*k + 128,      vreinterpretq_u8_u32(vuzp1q_u32(a, b)));
                vst1_u8 (pd + P5_CHUNK*k + 128 + 16, vreinterpret_u8_u16(vmovn_u32(vuzp2q_u32(a, b))));
            });
        });
    }
};

// upstream's types: blocks of 32 weights. Their copies are in the group's form
template <> struct plain_rows<GGML_TYPE_Q8_0> {
    static constexpr bool   HAS   = true;
    static constexpr int    SUBS  = 1;
    static constexpr size_t BYTES = 4*sizeof(block_q8_0);
    static FORK_INLINE void pack(const uint8_t * p, size_t rsz, uint8_t * sb) {
        tile_codes & W = *(tile_codes *) (sb + scale_bytes(SC_F16X4));
        for (int c = 0; c < 4; c++) {
            const uint8_t * b = p + c*sizeof(block_q8_0);
            unrolled<ROWS>([&](auto row) FORK_INLINE {
                constexpr int r = decltype(row)::value;
                memcpy(sb + 2*ROWS*c + 2*r, b + r*rsz + offsetof(block_q8_0, d), 2);
            });
            unrolled<4>([&](auto quad) FORK_INLINE {
                constexpr int k = decltype(quad)::value;
                const uint8_t * q = b + 4*k*rsz + offsetof(block_q8_0, qs);
                unrolled<2>([&](auto half) FORK_INLINE {
                    constexpr int h = decltype(half)::value;
#if defined(GGML_FORK_REPACK_MMLA)
                    // eight weights of two rows a vector
                    const uint64x2_t r0 = vreinterpretq_u64_u8(vld1q_u8(q + 16*h)),         r1 = vreinterpretq_u64_u8(vld1q_u8(q + rsz + 16*h));
                    const uint64x2_t r2 = vreinterpretq_u64_u8(vld1q_u8(q + 2*rsz + 16*h)), r3 = vreinterpretq_u64_u8(vld1q_u8(q + 3*rsz + 16*h));
                    store_two(W[c][2*h] + 2*k,     vreinterpretq_u8_u64(vzip1q_u64(r0, r1)), vreinterpretq_u8_u64(vzip1q_u64(r2, r3)));
                    store_two(W[c][2*h + 1] + 2*k, vreinterpretq_u8_u64(vzip2q_u64(r0, r1)), vreinterpretq_u8_u64(vzip2q_u64(r2, r3)));
#else
                    // four weights of four rows
                    uint8x16_t v[4];
                    rows_dwords(q + 16*h, rsz, v);
                    store_two(W[c][2*h][k],     v[0], v[1]);
                    store_two(W[c][2*h + 1][k], v[2], v[3]);
#endif
                });
            });
        }
    }
};

// The fifth bits of 4 rows' 32 weights, weight j's in bit j of a row's dword, as U5's groups have them: bit q of byte i of a
// row is that of weight 4q + i. As numbers of 5 bits, a bit's place goes from q2 q1 q0 i1 i0 to i1 i0 q2 q1 q0.
static inline uint8x16_t fifth_bits(uint8x16_t x) {
    // i0 with q0 and i1 with q2: bits 7 and 14 places apart change places
    const uint32x4_t a = vreinterpretq_u32_u8(x);
    const uint32x4_t b = vbslq_u32(vdupq_n_u32(0x00AA00AA), vshrq_n_u32(a, 7),  vbslq_u32(vdupq_n_u32(0x55005500), vshlq_n_u32(a, 7),  a));
    const uint32x4_t d = vbslq_u32(vdupq_n_u32(0x0000CCCC), vshrq_n_u32(b, 14), vbslq_u32(vdupq_n_u32(0x33330000), vshlq_n_u32(b, 14), b));
    // and in each byte q1 q2 q0 to q2 q1 q0
    const uint8x16_t e = vreinterpretq_u8_u32(d);
    static const uint8_t k_low[16]  = { 0, 1, 4, 5, 16, 17, 20, 21, 64, 65, 68, 69, 80, 81, 84, 85 };
    static const uint8_t k_high[16] = { 0, 2, 8, 10, 32, 34, 40, 42, 128, 130, 136, 138, 160, 162, 168, 170 };
    return vorrq_u8(vqtbl1q_u8(vld1q_u8(k_low), vandq_u8(e, byte_mask(MASK_LOW))), vqtbl1q_u8(vld1q_u8(k_high), vshrq_n_u8(e, 4)));
}

template <> struct plain_rows<GGML_TYPE_Q5_0> {
    static constexpr bool   HAS   = true;
    static constexpr int    SUBS  = 1;
    static constexpr size_t BYTES = 4*sizeof(block_q5_0);
    static FORK_INLINE void pack(const uint8_t * p, size_t rsz, uint8_t * sb) {
        static_assert(offsetof(block_q5_0, qh) == 2 && offsetof(block_q5_0, qs) == 6, "d, qh, qs");
        for (int c = 0; c < 4; c++) {
            const uint8_t * b = p + c*sizeof(block_q5_0);
            uint8_t * cd = sb + scale_bytes(SC_F16X4) + U5_CHUNK*c;
            unrolled<2>([&](auto half) FORK_INLINE {
                constexpr int h = decltype(half)::value;
                // rows 4h .. 4h+3 for the low nibbles, 4h+8 .. 4h+11 for the high ones
                uint8x16_t v[4], w[4];
                rows_dwords(b + 4*h*rsz + offsetof(block_q5_0, qs),       rsz, v);
                rows_dwords(b + (4*h + 8)*rsz + offsetof(block_q5_0, qs), rsz, w);
                unrolled<4>([&](auto word) FORK_INLINE {
                    constexpr int q = decltype(word)::value;
                    vst1q_u8(cd + 32*q + 16*h,       vsliq_n_u8(v[q], w[q], 4));
                    vst1q_u8(cd + 32*(4 + q) + 16*h, vsriq_n_u8(w[q], v[q], 4));
                });
                // the scale and the two halves of qh of rows 8h .. 8h+7
                uint8x16_t x[4];
                rows_halves(b + 8*h*rsz, rsz, x);
                vst1q_u8(sb + 2*ROWS*c + 16*h, x[0]);
                store_two((uint8x16_t *) (cd + 256 + 32*h), fifth_bits(zip1_u16(x[1], x[2])), fifth_bits(zip2_u16(x[1], x[2])));
            });
        }
    }
};

// Two qh bytes of each of 8 rows as the two chunk-major bytes of qh_lut
static inline uint8x16_t qh_chunks(uint8x16_t x) {
    // the numbers of a byte's digits 0, 1 and of its digits 2, 3
    const uint8x16_t m9 = mul_u8<MUL_9>();
    const uint8x16_t n01 = trits2_neon(x, m9), n23 = trits2_neon(vmulq_u8(x, m9), m9);
    const auto number = [&](int digit) {
        const uint8x16_t t  = vld1q_u8(k_trits[0].d2[digit]);
        const uint16x8_t ab = vreinterpretq_u16_u8(vmlaq_u8(vqtbl1q_u8(t, n23), vqtbl1q_u8(t, n01), mul_u8<MUL_3>()));
        const uint16x8_t q  = vmlaq_n_u16(vshrq_n_u16(ab, 8), vandq_u16(ab, vdupq_n_u16(0xFF)), 9);
        // ceil(256 q / 81) for q = 0 .. 80
        return vshrq_n_u16(vmlaq_n_u16(vdupq_n_u16(255), q, 809), 8);
    };
    return vreinterpretq_u8_u16(vsliq_n_u16(number(0), number(1), 8));
}
// Weights 24 .. 27 (u) and 28 .. 31 (v) of the rows of a quad, digits 0 .. 4, from P5_4's numbers of two (p5_4_numbers)
static inline void p5_4_last(uint8x16_t n, uint8x16_t & u, uint8x16_t & v) {
    const uint8x16_t d = vqtbl2q_u8(table2(k_pents.d[0]), n), e = vqtbl2q_u8(table2(k_pents.d[1]), n);
    // weights 24 .. 31 of rows 0 and 1, of rows 2 and 3, then 24 .. 27 and 28 .. 31 of the four
    const uint32x4_t r01 = vreinterpretq_u32_u8(vzip1q_u8(d, e)), r23 = vreinterpretq_u32_u8(vzip2q_u8(d, e));
    u = vreinterpretq_u8_u32(vuzp1q_u32(r01, r23));
    v = vreinterpretq_u8_u32(vuzp2q_u32(r01, r23));
}
// The pair bytes P << 3 of row quad k of chunk c of P5_4, as P5_1 has them, bits 0 and 1 of P also in their place in the A and B bytes
static uint8x16_t p5_4_pairs(uint8_t * pd, int c, int k) {
    // ceil(32 p/25), p = 5 u + v = 0 .. 24
    static const uint8_t k_pair[32] = { 0, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 15, 16, 17, 18, 20, 21, 22, 24, 25, 26, 27, 29, 30, 31 };
    uint8_t * cd = pd + P5_CHUNK*c + 16*k;
    const uint8x16_t a = vld1q_u8(cd), b = vld1q_u8(cd + 64), n = p5_4_numbers(pd, a, b, c, k);
    uint8x16_t u, v;
    p5_4_last(n, u, v);
    const uint8x16_t P = vqtbl2q_u8(table2(k_pair), vmlaq_u8(v, u, mul_u8<MUL_5>()));
    vst1q_u8(cd,      vbslq_u8(vdupq_n_u8(1), P, a));
    vst1q_u8(cd + 64, vbslq_u8(vdupq_n_u8(1), vshrq_n_u8(P, 1), b));
    return vshlq_n_u8(P, 3);
}
// the pair field of 16 rows as the three masks of each chunk, in their place
static void p5_field_masks(uint8_t * pd, bool p5_4) {
    static const uint8_t k_bits[16] = { 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128 };
    const uint8x16_t bits = vld1q_u8(k_bits);
    uint8x16_t x[4][4];
    for (int c = 0; c < 4; c++) {
        for (int k = 0; k < 4; k++) {
            x[c][k] = p5_4 ? p5_4_pairs(pd, c, k) : p5_field_bits(pd, c, k);
        }
    }
    for (int c = 0; c < 4; c++) {
        for (int m = 0; m < 3; m++) {
            uint8x16_t t[4];
            for (int k = 0; k < 4; k++) {
                t[k] = vandq_u8(vtstq_u8(x[c][k], byte_mask(5 + m)), bits);
            }
            const uint8x16_t a = vpaddq_u8(vpaddq_u8(t[0], t[1]), vpaddq_u8(t[2], t[3]));
            vst1_u8(pd + P5_CHUNK*c + 128 + 8*m, vget_low_u8(vpaddq_u8(a, a)));
        }
    }
}
// nsub sub-blocks of 16 rows of P5_1 or P5_4 into a V5 group, by way of a copy of the rows: what repack_v5_sub writes
template <ggml_type TYPE>
static void pack_v5(const uint8_t * row0, size_t rsz, int64_t nsub, uint8_t * grp) {
    using plain = plain_rows<TYPE>;
    constexpr bool   P5_4 = TYPE == GGML_TYPE_P5_4;
    constexpr size_t SC   = scale_bytes(P5_4 ? SC_F16X2 : SC_F16), COPY = SC + P5_PART_BYTES;
    const uint8x16_t kfe  = byte_mask(MASK_FE), m5 = mul_u8<MUL_5>(), m25 = mul_u8<MUL_25>();
    alignas(64) uint8_t copy[plain::SUBS*COPY];
    for (int64_t s = 0; s < nsub; s++, grp += SC + V5_PART_BYTES) {
        const int64_t i = s % plain::SUBS;
        if (i == 0) {
            plain::pack(row0 + s/plain::SUBS*plain::BYTES, rsz, copy);
        }
        const uint8_t * pd = copy + i*COPY + SC;
        memcpy(grp, copy + i*COPY, SC);
        for (int c = 0; c < 4; c++) {
            uint8_t * cd = grp + SC + V5_CHUNK*c;
            uint8x16_t n2[4];
            for (int k = 0; k < 4; k++) {
                const uint8x16_t a = vld1q_u8(pd + P5_CHUNK*c + 16*k), b = vld1q_u8(pd + P5_CHUNK*c + 64 + 16*k);
                uint8x16_t n0, n3, d2, d3, f;
                mul_hi_lo(vandq_u8(a, kfe), m25, n0, f);
                d2 = mul_high(f, m5);
                mul_hi_lo(vandq_u8(b, kfe), m5, d3, f);
                n2[k] = mul_high(f, m25);
                if constexpr (P5_4) {
                    uint8x16_t u, v;
                    p5_4_last(p5_4_numbers(pd, a, b, c, k), u, v);
                    n3 = vmlaq_u8(v, u, m5);
                } else {
                    n3 = mul_high(p5_pairs_plain(pd, a, b, c, k), m25);
                }
                vst1q_u8(cd + 16*k,      vsliq_n_u8(n0, vshrq_n_u8(n3, 2), 5));
                vst1q_u8(cd + 64 + 16*k, vsliq_n_u8(vmlaq_u8(d3, d2, m5), vsliq_n_u8(vshrq_n_u8(n2[k], 4), n3, 1), 5));
            }
            vst1q_u8(cd + 128, vsliq_n_u8(n2[0], n2[2], 4));
            vst1q_u8(cd + 144, vsliq_n_u8(n2[1], n2[3], 4));
        }
    }
}
// levels 5 and 6 of a row, weights 20 .. 27, in order (quad_codes has them as 20, 24, 21, 25 and 22, 26, 23, 27)
static const uint8_t k_order[2][16] = {
    { 0, 2, 16, 18, 4, 6, 20, 22, 8, 10, 24, 26, 12, 14, 28, 30 }, { 1, 3, 17, 19, 5, 7, 21, 23, 9, 11, 25, 27, 13, 15, 29, 31 },
};
// nsub sub-blocks of 16 rows of a type of two base-3 parts into a V9 group, by way of a copy of the rows and its codes: what
// repack_v9_sub writes
template <ggml_type TYPE, int SCALE>
static void pack_v9(const uint8_t * row0, size_t rsz, int64_t nsub, uint8_t * grp) {
    using plain = plain_rows<TYPE>;
    constexpr size_t SC = scale_bytes(SCALE), COPY = SC + 2*PART_BYTES;
    const uint8x16_t o5 = vld1q_u8(k_order[0]), o6 = vld1q_u8(k_order[1]), m9 = mul_u8<MUL_9>();
    alignas(64) uint8_t copy[plain::SUBS*COPY + 1];
    for (int64_t s = 0; s < nsub; s++, grp += SC + V9_PART_BYTES) {
        const int64_t i = s % plain::SUBS;
        if (i == 0) {
            plain::pack(row0 + s/plain::SUBS*plain::BYTES, rsz, copy);
        }
        quad_codes W;
        decode_sub_neon<2, SCALE>(copy + i*COPY, W, ask_nothing<true>());
        memcpy(grp, copy + i*COPY, SC);
        for (int c = 0; c < 4; c++) {
            uint8_t * cd = grp + SC + V9_CHUNK*c;
            uint8x16_t n3[4];
            for (int k = 0; k < 4; k++) {
                const uint8x16x2_t l56 = { { W[c][2][k][1], W[c][3][k][0] } };
                n3[k] = vmlaq_u8(W[c][3][k][1], vqtbl2q_u8(l56, o6), m9);
                vst1q_u8(cd + 16*k,       vsliq_n_u8(vmlaq_u8(W[c][0][k][1],       W[c][0][k][0], m9), vshrq_n_u8(n3[k], 4), 7));
                vst1q_u8(cd + 64 + 16*k,  vsliq_n_u8(vmlaq_u8(W[c][1][k][1],       W[c][1][k][0], m9), vshrq_n_u8(n3[k], 5), 7));
                vst1q_u8(cd + 128 + 16*k, vsliq_n_u8(vmlaq_u8(vqtbl2q_u8(l56, o5), W[c][2][k][0], m9), vshrq_n_u8(n3[k], 6), 7));
            }
            vst1q_u8(cd + 192, vsliq_n_u8(n3[0], n3[2], 4));
            vst1q_u8(cd + 208, vsliq_n_u8(n3[1], n3[3], 4));
        }
    }
}
// nsub sub-blocks of 16 rows of a type of one base-3 part into a V3 group, by way of a copy of the rows and its codes: what
// repack_v3_sub writes
template <ggml_type TYPE, int SCALE>
static void pack_v3(const uint8_t * row0, size_t rsz, int64_t nsub, uint8_t * grp) {
    using plain = plain_rows<TYPE>;
    constexpr size_t SC = scale_bytes(SCALE), COPY = SC + PART_BYTES;
    const uint8x16_t o5 = vld1q_u8(k_order[0]), o6 = vld1q_u8(k_order[1]), m3 = mul_u8<MUL_3>(), m9 = mul_u8<MUL_9>();
    alignas(64) uint8_t copy[plain::SUBS*COPY + 1];
    for (int64_t s = 0; s < nsub; s++, grp += SC + V3_PART_BYTES) {
        const int64_t i = s % plain::SUBS;
        if (i == 0) {
            plain::pack(row0 + s/plain::SUBS*plain::BYTES, rsz, copy);
        }
        quad_codes W;
        decode_sub_neon<1, SCALE>(copy + i*COPY, W, ask_nothing<true>());
        memcpy(grp, copy + i*COPY, SC);
        for (int c = 0; c < 4; c++) {
            uint8_t * cd = grp + SC + V3_CHUNK*c;
            uint8x16_t n1[4], n2[4];
            for (int k = 0; k < 4; k++) {
                const uint8x16x2_t l56 = { { W[c][2][k][1], W[c][3][k][0] } };
                const uint8x16_t n0 = vmlaq_u8(vmlaq_u8(W[c][1][k][0], W[c][0][k][1], m3), W[c][0][k][0], m9);
                n1[k] = vmlaq_u8(vmlaq_u8(vqtbl2q_u8(l56, o5), W[c][2][k][0], m3), W[c][1][k][1], m9);
                n2[k] = vmlaq_u8(W[c][3][k][1], vqtbl2q_u8(l56, o6), m3);
                vst1q_u8(cd + 16*k, vsliq_n_u8(n0, vshrq_n_u8(n1[k], 2), 5));
            }
            vst1q_u8(cd + 64, vsliq_n_u8(n2[0], n2[2], 4));
            vst1q_u8(cd + 80, vsliq_n_u8(n2[1], n2[3], 4));
            vst1q_u8(cd + 96, vsliq_n_u8(vsliq_n_u8(vsliq_n_u8(n1[0], n1[1], 2), n1[2], 4), n1[3], 6));
        }
    }
}
// nsub sub-blocks of copied rows into the group's form
static void repacked_form(const type_desc & td, int64_t nsub, uint8_t * grp) {
    const size_t sc_bytes = scale_bytes(td.scale), sb_bytes = sc_bytes + part_bytes(td.nparts) + pad_bytes(td.nparts);
    if (td.nparts == Q5 || td.nparts == Q8) {
        return;
    }
    for (int64_t s = 0; s < nsub; s++) {
        uint8_t * pd = grp + s*sb_bytes + sc_bytes;
        if (td.nparts == P5) {
            p5_field_masks(pd, td.type == GGML_TYPE_P5_4);
            continue;
        }
        for (int p = 0; p < td.nparts; p++) {
            for (int h = 0; h < 2; h++) {
                vst1q_u8(pd + p*PART_BYTES + 16*h, qh_chunks(vld1q_u8(pd + p*PART_BYTES + 16*h)));
            }
        }
        memset(pd + part_bytes(td.nparts), 0, pad_bytes(td.nparts));
    }
}

#endif

// nsub sub-blocks of 16 rows, one after the other. bytes: a row's, if it may end inside its last sub-block
template <ggml_type TYPE>
static void pack_rows(const uint8_t * row0, size_t rsz, int64_t nsub, size_t sb_bytes, uint8_t * grp, size_t bytes = SIZE_MAX) {
    using plain = plain_rows<TYPE>;
    if (bytes < nsub/plain::SUBS*plain::BYTES) {
        nsub -= plain::SUBS;
        const size_t whole = nsub/plain::SUBS*plain::BYTES;
        uint8_t last[ROWS*plain::BYTES + 1] = {};
        for (int r = 0; r < ROWS; r++) {
            memcpy(last + r*plain::BYTES, row0 + r*rsz + whole, bytes - whole);
        }
        plain::pack(last, plain::BYTES, grp + nsub*sb_bytes);
    }
    for (int64_t s = 0; s < nsub; s += plain::SUBS) {
        plain::pack(row0 + s/plain::SUBS*plain::BYTES, rsz, grp + s*sb_bytes);
    }
}

static bool pack_group(const type_desc & td, const uint8_t * row0, size_t rsz, int64_t nsub, uint8_t * grp) {
    const size_t sb_bytes = scale_bytes(td.scale) + part_bytes(td.nparts) + pad_bytes(td.nparts);
#if defined(GGML_FORK_REPACK_NEON)
    if (td.nparts == V5) {
        if (td.type == GGML_TYPE_P5_1) {
            pack_v5<GGML_TYPE_P5_1>(row0, rsz, nsub, grp);
        } else if (td.type == GGML_TYPE_P5_4) {
            pack_v5<GGML_TYPE_P5_4>(row0, rsz, nsub, grp);
        }
        return td.type != GGML_TYPE_P5_2;
    }
    if (td.nparts == V9) {
        if (td.type == GGML_TYPE_U9_1) {
            pack_v9<GGML_TYPE_U9_1, SC_F16>(row0, rsz, nsub, grp);
        } else {
            pack_v9<GGML_TYPE_U9_2, SC_GRID>(row0, rsz, nsub, grp);
        }
        return true;
    }
    if (td.nparts == V3) {
        switch (td.type) {
            case GGML_TYPE_T3_1: pack_v3<GGML_TYPE_T3_1, SC_F16>(row0, rsz, nsub, grp);   return true;
            case GGML_TYPE_T3_2: pack_v3<GGML_TYPE_T3_2, SC_GRID>(row0, rsz, nsub, grp);  return true;
            case GGML_TYPE_T3_3: pack_v3<GGML_TYPE_T3_3, SC_F16X2>(row0, rsz, nsub, grp); return true;
            case GGML_TYPE_T3_4: pack_v3<GGML_TYPE_T3_4, SC_GRID>(row0, rsz, nsub, grp);  return true;
            case GGML_TYPE_T3_7: pack_v3<GGML_TYPE_T3_7, SC_F16X2>(row0, rsz, nsub, grp); return true;
            default:             return false;
        }
    }
#endif
    auto pack = [&](auto type, int nparts) {
        constexpr ggml_type TYPE = decltype(type)::value;
        if constexpr (plain_rows<TYPE>::HAS) {
            // a U27_1 that is repacked into U27_2's groups is no copy of its rows
            if (td.type == TYPE && td.nparts == nparts) {
                pack_rows<TYPE>(row0, rsz, nsub, sb_bytes, grp, rsz);
#if defined(GGML_FORK_REPACK_NEON)
                repacked_form(td, nsub, grp);
#endif
                return true;
            }
        }
        return false;
    };
    if (pack(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>(), Q8) || pack(std::integral_constant<ggml_type, GGML_TYPE_Q5_0>(), Q5)) {
        return true;
    }
    return pack(std::integral_constant<ggml_type, GGML_TYPE_T3_4>(), 1) || pack(std::integral_constant<ggml_type, GGML_TYPE_U9_2>(), 2) ||
           pack(std::integral_constant<ggml_type, GGML_TYPE_T3_2>(), 1) || pack(std::integral_constant<ggml_type, GGML_TYPE_T3_3>(), 1) ||
           pack(std::integral_constant<ggml_type, GGML_TYPE_T3_1>(), 1) || pack(std::integral_constant<ggml_type, GGML_TYPE_U9_1>(), 2) ||
           pack(std::integral_constant<ggml_type, GGML_TYPE_U27_1>(), 3) || pack(std::integral_constant<ggml_type, GGML_TYPE_U81_1>(), 4) ||
           pack(std::integral_constant<ggml_type, GGML_TYPE_P5_1>(), P5) || pack(std::integral_constant<ggml_type, GGML_TYPE_T3_7>(), 1) ||
           pack(std::integral_constant<ggml_type, GGML_TYPE_P5_4>(), P5);
}

// The other way round. 4 arrays with n bytes of each of 16 rows (4: words, 2: pairs): each row's 4n bytes to a row of dst
#if defined(GGML_FORK_REPACK_NEON)
FORK_TILE_FN void words_to_rows(const uint8_t * a, const uint8_t * b, const uint8_t * c, const uint8_t * d, uint8_t * dst, size_t rsz) {
    for (int r = 0; r < ROWS; r += 4) {
        const uint32x4_t v0 = vreinterpretq_u32_u8(vld1q_u8(a + 4*r)), v1 = vreinterpretq_u32_u8(vld1q_u8(b + 4*r));
        const uint32x4_t v2 = vreinterpretq_u32_u8(vld1q_u8(c + 4*r)), v3 = vreinterpretq_u32_u8(vld1q_u8(d + 4*r));
        const uint64x2_t l0 = vreinterpretq_u64_u32(vzip1q_u32(v0, v1)), h0 = vreinterpretq_u64_u32(vzip2q_u32(v0, v1));
        const uint64x2_t l1 = vreinterpretq_u64_u32(vzip1q_u32(v2, v3)), h1 = vreinterpretq_u64_u32(vzip2q_u32(v2, v3));
        vst1q_u8(dst + r*rsz,       vreinterpretq_u8_u64(vzip1q_u64(l0, l1)));
        vst1q_u8(dst + (r + 1)*rsz, vreinterpretq_u8_u64(vzip2q_u64(l0, l1)));
        vst1q_u8(dst + (r + 2)*rsz, vreinterpretq_u8_u64(vzip1q_u64(h0, h1)));
        vst1q_u8(dst + (r + 3)*rsz, vreinterpretq_u8_u64(vzip2q_u64(h0, h1)));
    }
}
FORK_TILE_FN void pairs_to_rows(const uint8_t * a, const uint8_t * b, const uint8_t * c, const uint8_t * d, uint8_t * dst, size_t rsz) {
    for (int r = 0; r < ROWS; r += 8) {
        const uint16x8_t v0 = vreinterpretq_u16_u8(vld1q_u8(a + 2*r)), v1 = vreinterpretq_u16_u8(vld1q_u8(b + 2*r));
        const uint16x8_t v2 = vreinterpretq_u16_u8(vld1q_u8(c + 2*r)), v3 = vreinterpretq_u16_u8(vld1q_u8(d + 2*r));
        const uint32x4_t l0 = vreinterpretq_u32_u16(vzip1q_u16(v0, v1)), h0 = vreinterpretq_u32_u16(vzip2q_u16(v0, v1));
        const uint32x4_t l1 = vreinterpretq_u32_u16(vzip1q_u16(v2, v3)), h1 = vreinterpretq_u32_u16(vzip2q_u16(v2, v3));
        const uint8x16_t x[4] = { vreinterpretq_u8_u32(vzip1q_u32(l0, l1)), vreinterpretq_u8_u32(vzip2q_u32(l0, l1)),
                                  vreinterpretq_u8_u32(vzip1q_u32(h0, h1)), vreinterpretq_u8_u32(vzip2q_u32(h0, h1)) };
        for (int i = 0; i < 4; i++) {
            vst1_u8(dst + (r + 2*i)*rsz,     vget_low_u8(x[i]));
            vst1_u8(dst + (r + 2*i + 1)*rsz, vget_high_u8(x[i]));
        }
    }
}
#else
static FORK_INLINE void words_to_rows(const uint8_t * a, const uint8_t * b, const uint8_t * c, const uint8_t * d, uint8_t * dst, size_t rsz) {
    for (int r = 0; r < ROWS; r += 4) {
        const __m128i v0 = _mm_loadu_si128((const __m128i *) (a + 4*r)), v1 = _mm_loadu_si128((const __m128i *) (b + 4*r));
        const __m128i v2 = _mm_loadu_si128((const __m128i *) (c + 4*r)), v3 = _mm_loadu_si128((const __m128i *) (d + 4*r));
        const __m128i l0 = _mm_unpacklo_epi32(v0, v1), h0 = _mm_unpackhi_epi32(v0, v1);
        const __m128i l1 = _mm_unpacklo_epi32(v2, v3), h1 = _mm_unpackhi_epi32(v2, v3);
        _mm_storeu_si128((__m128i *) (dst + r*rsz),       _mm_unpacklo_epi64(l0, l1));
        _mm_storeu_si128((__m128i *) (dst + (r + 1)*rsz), _mm_unpackhi_epi64(l0, l1));
        _mm_storeu_si128((__m128i *) (dst + (r + 2)*rsz), _mm_unpacklo_epi64(h0, h1));
        _mm_storeu_si128((__m128i *) (dst + (r + 3)*rsz), _mm_unpackhi_epi64(h0, h1));
    }
}
static FORK_INLINE void pairs_to_rows(const uint8_t * a, const uint8_t * b, const uint8_t * c, const uint8_t * d, uint8_t * dst, size_t rsz) {
    for (int r = 0; r < ROWS; r += 8) {
        const __m128i v0 = _mm_loadu_si128((const __m128i *) (a + 2*r)), v1 = _mm_loadu_si128((const __m128i *) (b + 2*r));
        const __m128i v2 = _mm_loadu_si128((const __m128i *) (c + 2*r)), v3 = _mm_loadu_si128((const __m128i *) (d + 2*r));
        const __m128i l0 = _mm_unpacklo_epi16(v0, v1), h0 = _mm_unpackhi_epi16(v0, v1);
        const __m128i l1 = _mm_unpacklo_epi16(v2, v3), h1 = _mm_unpackhi_epi16(v2, v3);
        const __m128i x[4] = { _mm_unpacklo_epi32(l0, l1), _mm_unpackhi_epi32(l0, l1), _mm_unpacklo_epi32(h0, h1), _mm_unpackhi_epi32(h0, h1) };
        for (int i = 0; i < 4; i++) {
            _mm_storel_epi64((__m128i *) (dst + (r + 2*i)*rsz),     x[i]);
            _mm_storel_epi64((__m128i *) (dst + (r + 2*i + 1)*rsz), _mm_unpackhi_epi64(x[i], x[i]));
        }
    }
}
#endif

// the chunk-major pair (first | second << 8) -> (qh[0] | qh[1] << 8)
static const uint16_t * qh_lut_back() {
    static const std::vector<uint16_t> lut = [] {
        std::vector<uint16_t> l(65536);
        for (int v = 0; v < 65536; v++) {
            int t[8]; // chunk c has the digits 2c and 2c + 1
            for (int c = 0; c < 4; c++) {
                t[2*c]     = trit_digit(v & 0xFF, c);
                t[2*c + 1] = trit_digit(v >> 8, c);
            }
            l[v] = (uint16_t) (trit_enc4(t) | (trit_enc4(t + 4) << 8));
        }
        return l;
    }();
    return lut.data();
}

// not for the weights whose digits are codes in a group: that would be slower than to read them from a drive. Nor for the types whose
// blocks are written in another type's form first
static bool can_unpack(const type_desc & td) {
    return td.nparts <= 4 && td.type != GGML_TYPE_P5_4 && td.type != GGML_TYPE_T3_7;
}

// The 16 rows of a group as they were before repack_group, rsz bytes apart. A byte with 4 digits may be another one with the same digits
static void unpack_group(const type_desc & td, const uint8_t * grp, int64_t nsub, uint8_t * row0, size_t rsz) {
    const uint16_t * lut = qh_lut_back();
    const size_t sc_bytes = scale_bytes(td.scale);
    const size_t sb_bytes = sc_bytes + part_bytes(td.nparts) + pad_bytes(td.nparts);
    for (int64_t s = 0; s < nsub; s++) {
        const uint8_t * sb = grp + s*sb_bytes, * pd = sb + sc_bytes;
        sub_src ss;
        get_sub(td.type, row0, s, ss);
        // the same place in the rows of dst
        auto at = [&](const uint8_t * p) { return row0 + (p - row0); };
        uint8_t * scale = at(ss.scale);
        for (int r = 0; r < ROWS; r++) {
            if (td.scale == SC_GRID) {
                scale[r*rsz] = sb[r];
            } else {
                memcpy(scale + r*rsz, sb + 2*r, 2);
            }
            if (td.scale == SC_F16X2) {
                memcpy(scale + r*rsz + 2, sb + 2*ROWS + 2*r, 2);
            }
        }
        if (td.nparts == P5) {
            uint8_t * qs = at(ss.qs[0]);
            for (int c = 0; c < 4; c += 2) {
                const uint8_t * cd = pd + c*P5_CHUNK;
                words_to_rows(cd, cd + 64, cd + P5_CHUNK, cd + P5_CHUNK + 64, qs + 8*c, rsz);
            }
            // bit j of 4 as bit 3j
            static const uint16_t apart[16] = { 0, 01, 010, 011, 0100, 0101, 0110, 0111, 01000, 01001, 01010, 01011, 01100, 01101, 01110, 01111 };
            for (int r = 0; r < ROWS; r++) {
                const int l = p5_lane(r); // its four pairs are in one half of a byte
                uint64_t h = 0;
                for (int c = 0; c < 4; c++) {
                    const uint8_t * m = pd + c*P5_CHUNK + 128 + l/8;
                    for (int k = 0; k < 3; k++) {
                        h |= (uint64_t) apart[(m[8*k] >> (l % 8)) & 15] << (12*c + k);
                    }
                }
                memcpy(qs + r*rsz + 32, &h, 6);
            }
        }
        for (int p = 0; p < td.nparts; p++, pd += PART_BYTES) {
            uint8_t * qh = at(ss.qh[p]), * qs = at(ss.qs[p]);
            words_to_rows(pd + 32, pd + 32 + 96, pd + 32 + 2*96, pd + 32 + 3*96, qs, rsz);
            pairs_to_rows(pd + 96, pd + 96 + 96, pd + 96 + 2*96, pd + 96 + 3*96, qs + 16, rsz);
            for (int r = 0; r < ROWS; r++) {
                const uint16_t v = lut[pd[2*r] | (pd[2*r + 1] << 8)];
                qh[r*rsz]     = (uint8_t) (v & 0xFF);
                qh[r*rsz + 1] = (uint8_t) (v >> 8);
            }
        }
        for (int r = 0; td.type == GGML_TYPE_U81_1 && r < ROWS; r++) {
            memset(row0 + r*rsz + s*sizeof(block_u81_1) + offsetof(block_u81_1, pad), 0, sizeof(block_u81_1::pad));
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------------

// one group against nc columns: out[j] are its 16 rows of column j
template <int NPARTS, int SCALE, bool PLAIN = false>
static void group_dot_n(int nc, const uint8_t * grp, int64_t nsub, const act_chunk * const * act, float * const * out) {
    groups_dot_digits<NPARTS, SCALE, PLAIN>(nc, 1, grp, 0, nsub, act, out);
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
    // whether the products of a layer that begin with one of these weights are computed in one step
    virtual bool in_one_step() const;
    // for experts that come from a drive when they are needed (expert-memory.h)
    virtual const experts::stack * stack() const { return nullptr; }

    size_t fused_size(int n_threads, const struct ggml_cgraph * cgraph, int node_n) override;
    int    fused_compute(ggml_compute_params * params, const struct ggml_cgraph * cgraph, int node_n, ggml_cpu_forward_t forward) override;
};

// Products with repacked weights or, with the TYPE of its rows, with a plain one: there each thread copies the 16 rows of a group
// into a scratch, as the repack would have stored them, before it computes with them. A copy costs about a third of one column's
// product, and the thread asks for the next rows in the meantime
template <int NPARTS, int SCALE, ggml_type TYPE = GGML_TYPE_COUNT>
class tensor_traits : public expert_traits {
    static constexpr bool   PLAIN    = TYPE != GGML_TYPE_COUNT;
    static constexpr bool   NUMBERS  = PLAIN_FORM && TYPE == GGML_TYPE_P5_4;  // (act_row)
    static constexpr size_t SB_BYTES = scale_bytes(SCALE) + part_bytes(NPARTS) + pad_bytes(NPARTS);
    const type_desc td;

  public:
    explicit tensor_traits(ggml_type type) : td{type, NPARTS, SCALE} {}

    // whether rows may end inside a sub-block, which are not read as a sub-block is then
    static constexpr bool   OPEN_END = SCALE == SC_F16X4;
    // whether the SME unit takes many columns of it. (Not a type with a scale for every 32 weights, whose panel is not written)
    [[maybe_unused]] static constexpr bool WITH_SME = !PLAIN && SCALE != SC_F16X4;

    // groups that a thread copies at a time for nc columns: one for a single column; else as many as the kernels take turns on, if
    // they fit in 256 KB
    static int64_t copied_groups(int64_t nc, size_t gbytes) {
        return nc == 1 ? 1 : std::max<int64_t>(1, std::min<int64_t>(GROUP_BLOCK, 256*1024/gbytes));
    }
    // a thread's scratch: the copies, or one and the rows of a last group that is not whole
    static size_t scratch_size(int64_t K) {
        const size_t gbytes = subs(K)*SB_BYTES;
        return PLAIN ? GGML_PAD(std::max<int64_t>(2, copied_groups(2, gbytes))*gbytes, 64) : 0;
    }

    // ng whole groups of the weight at w against nc columns. then: the groups that the thread goes on with (null: not known)
    static void groups_dot(int nc, int64_t ng, const uint8_t * w, size_t gbytes, int64_t nsub, const act_chunk * const * act, float * const * out,
                           const uint8_t * then, bool ask, uint8_t * scratch, size_t row) {
        if constexpr (PLAIN) {
            const size_t  rsz = gbytes/ROWS, copy = nsub*SB_BYTES;
#if defined(GGML_FORK_REPACK_512) || defined(GGML_FORK_REPACK_AVX2)
            if (nc == 1 && !OPEN_END) {
                for (int64_t g = 0; g < ng; g++) {
                    const uint8_t * rows = w + g*gbytes;
                    size_t          each = rsz;
                    // the rows that come next, if they are known
                    const uint8_t * p = g + 1 < ng ? w + (g + 1)*gbytes : then;
                    const read_order order(w, gbytes, ng, 1, nsub, SB_BYTES, nullptr, { p, p != nullptr ? p + gbytes : nullptr });
#if defined(GGML_FORK_REPACK_512)
                    auto * dot = p != nullptr ? group_dot1<NPARTS, SCALE, true, TYPE> : group_dot1<NPARTS, SCALE, false, TYPE>;
                    if (rows_in_order()) {
                        each = nsub/plain_rows<TYPE>::SUBS*plain_rows<TYPE>::BYTES;
                        for (int r = 0; r < ROWS; r++) {
                            memcpy(scratch + r*each, rows + r*rsz, each);
                        }
                        rows = scratch;
                        if (p != nullptr) {
                            dot = group_dot1<NPARTS, SCALE, true, TYPE, true>;
                        }
                    }
#else
                    auto * dot = p != nullptr ? group_dot1_2<NPARTS, SCALE, true, TYPE> : group_dot1_2<NPARTS, SCALE, false, TYPE>;
#endif
                    dot(rows, nsub, act[0], out[0] + g*ROWS, order, each);
                }
                return;
            }
#endif
            const int64_t GB  = copied_groups(nc, copy);
            float * o[COL_BLOCK];
            std::vector<float *> more;
            float ** outs = o;
            if (nc > COL_BLOCK) {
                more.resize(nc);
                outs = more.data();
            }
            for (int64_t g = 0, n; g < ng; g += n) {
                n = std::min(GB, ng - g);
                for (int64_t i = 0; i < n; i++) {
                    pack_rows<TYPE>(w + (g + i)*gbytes, rsz, nsub, SB_BYTES, scratch + i*copy, row);
                }
                for (int j = 0; j < nc; j++) {
                    outs[j] = out[j] + g*ROWS;
                }
                const uint8_t * p = g + n < ng ? w + (g + n)*gbytes : then;
                const int64_t   m = g + n < ng ? std::min(GB, ng - g - n) : 1;
                next_rows next;
                if (p != nullptr) {
                    next = { p, p + m*gbytes };
                }
                groups_dot_digits<NPARTS, SCALE, PLAIN_FORM>(nc, n, scratch, copy, nsub, act, outs, nullptr, next.p != nullptr, next);
            }
        } else {
            GGML_UNUSED(scratch);
            GGML_UNUSED(row);
            groups_dot_digits<NPARTS, SCALE>(nc, ng, w, gbytes, nsub, act, out, then, ask);
        }
    }

    // the last group of a weight, number g, of nrow < 16 rows: a repacked one is whole, padded with zero rows. Plain rows take the
    // ones before them to make it whole, since a row has the same result in every place of a group; only a weight of less than 16
    // rows needs a copy with zero rows. row: the bytes of a plain one
    static void last_group_dot(int nc, int64_t g, int64_t nrow, const uint8_t * w, size_t gbytes, int64_t nsub, const act_chunk * const * act,
                               float * const * out, uint8_t * scratch, size_t row) {
        if constexpr (PLAIN) {
            if (g > 0) {
                groups_dot(nc, 1, w - (ROWS - nrow)*(gbytes/ROWS), gbytes, nsub, act, out, nullptr, false, scratch, row);
                for (int j = 0; j < nc; j++) {
                    memmove(out[j], out[j] + ROWS - nrow, nrow*sizeof(float));
                }
                return;
            }
            const size_t rsz = nsub/plain_rows<TYPE>::SUBS*plain_rows<TYPE>::BYTES;
            uint8_t * rows = scratch + nsub*SB_BYTES;
            memset(rows, 0, ROWS*rsz);
            for (int64_t r = 0; r < nrow; r++) {
                memcpy(rows + r*rsz, w + r*(gbytes/ROWS), row);
            }
            pack_rows<TYPE>(rows, rsz, nsub, SB_BYTES, scratch);
            w = scratch;
        } else {
            GGML_UNUSED(g);
            GGML_UNUSED(nrow);
            GGML_UNUSED(gbytes);
            GGML_UNUSED(scratch);
            GGML_UNUSED(row);
        }
        group_dot_n<NPARTS, SCALE, PLAIN && PLAIN_FORM>(nc, w, nsub, act, out);
    }

    static size_t act_row_size(int64_t K) { return (size_t) act_stride(K)*sizeof(act_chunk); }

    // the sub-blocks of a row of K weights. Only a type with blocks of 32 weights may leave the last one unfinished
    static int64_t subs(int64_t K) { return (K + SUB - 1)/SUB; }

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
        if constexpr (PLAIN) {
            return ROWS*w->nb[1];
        }
        const ggml_tensor * base = w->view_src != nullptr ? w->view_src : w;
        return ROWS*row_bytes(subs(base->ne[0]));
    }

    // from one matrix of a stack to the next: the 16-row groups that nb[2] spans, in repacked bytes. nb[2] itself for
    // a layout that keeps its size; more for one that grows (a U27_1 stack in U27_2's groups)
    static size_t matrix_bytes(const ggml_tensor * w) {
        if constexpr (PLAIN) {
            return w->nb[2];
        }
        return w->nb[2]/(ROWS*w->nb[1])*group_bytes(w);
    }

    // with the threads' scratches at the end
    bool work_size(int n_threads, const struct ggml_tensor * op, size_t & size) override {
        if (!shared_size(n_threads, op, size)) {
            return false;
        }
        const size_t each = scratch_size(op->src[0]->ne[0]);
        if (each > 0) {
            size = GGML_PAD(size, 64) + 64 + n_threads*each;
        }
        return true;
    }
    static uint8_t * scratch_of(const ggml_compute_params * params, const ggml_tensor * op) {
        size_t size = 0;
        shared_size(params->nth, op, size);
        return (uint8_t *) GGML_PAD((uintptr_t) params->wdata + GGML_PAD(size, 64), 64) + params->ith*scratch_size(op->src[0]->ne[0]);
    }

    // what the threads share
    static bool shared_size(int n_threads, const struct ggml_tensor * op, size_t & size) {
        const ggml_tensor * src1 = op->src[1];
        const size_t act = act_row_size(src1->ne[0])*ggml_nrows(src1) + shares::size(n_threads) + 64;
        switch (op->op) {
            case GGML_OP_MUL_MAT:
                size = act;
#if defined(GGML_FORK_REPACK_SME)
                // (whatever the plan's threads: the product may get fewer of them)
                if (WITH_SME && src1->ne[1] >= SME_MIN && sme_ok()) {
                    size += sme_columns(src1->ne[1])*src1->ne[0]*src1->ne[2]*src1->ne[3]*sizeof(float) + 128;
                }
#endif
                return true;
            case GGML_OP_MUL_MAT_ID: {
                const int64_t n_as = op->src[0]->ne[2];
                const int64_t ne12 = src1->ne[2];
                const int64_t n_ids = op->src[2]->ne[0];
                // where each expert's slots begin, the experts in use, two numbers a slot
                size = act + sizeof(int32_t)*(1 + 2*(n_as + 1 + ne12*n_ids)) + 64;
#if defined(GGML_FORK_REPACK_SME)
                if (WITH_SME && ne12*n_ids >= SME_MIN && sme_ok()) {
                    size += sme_columns(std::min(SME_COLS, ne12*n_ids))*src1->ne[0]*sizeof(float) + 256;
                }
#endif
                return true;
            }
            default:
                break;
        }
        return false;
    }

    bool keeps_skipped() const override { return true; }

    int  act_kind() const override { return NPARTS; }
    void to_act(const float * x, act_chunk * act, int64_t K) const override { act_row<NPARTS, NUMBERS>(x, act, K); }
    void dot(const ggml_tensor * w, int64_t e, int64_t g0, int64_t g1, int n, const act_chunk * const * act, float * const * out, const uint8_t * then) const override {
        GGML_ASSERT(!PLAIN);  // the step takes repacked stacks only
        groups_dot_digits<NPARTS, SCALE>(n, g1 - g0, group_at(w, e, g0), group_bytes(w), subs(w->ne[0]), act, out, then);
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
    // Groups for the SME unit. tasks(t) are the groups of one weight (an expert) that has cols(t) columns, those with the most
    // columns first; per_task groups a task. The result: the first thread takes so many groups from the front. It is fixed for a
    // number of threads, so the outputs are the same bit for bit in every run; with another number of threads other groups take
    // the SME path and its order of the float sums. The costs are in products of a group and a column by a fast core in the digit
    // form (SME_SPEED, SME_DECODE)
    template <typename F>
    static int64_t sme_tasks(int64_t ntask, int64_t per_task, int nth, const F & cols) {
        if (nth == 1) {
            int64_t t = 0;
            while (t < ntask && cols(t) >= SME_MIN) {
                t++;
            }
            return t*per_task;
        }
        auto digits = [&](int64_t t) { return (double) cols(t) + 8.0*((cols(t) + COL_BLOCK - 1)/COL_BLOCK); };
        auto sme    = [&](int64_t t) { return (sme_columns(cols(t)) + SME_DECODE*((cols(t) + SME_COLS - 1)/SME_COLS))/SME_SPEED; };
        const double others = nth - 1;
        double rest = 0, mine = 0;
        for (int64_t t = 0; t < ntask; t++) {
            rest += digits(t);
        }
        int64_t t = 0;
        for (; t < ntask && cols(t) >= SME_MIN; t++) {
            // x of this task's groups: mine + x sme = (rest - x digits)/others
            const double x = (rest/others - mine)/(sme(t) + digits(t)/others);
            if (x < 1) {
                return t*per_task + (int64_t) (x*per_task);
            }
            mine += sme(t);
            rest -= digits(t);
        }
        // the tasks from t on have too few columns
        return t*per_task;
    }

    // MUL_MAT with at least SME_MIN columns: the threads pack the columns, the first thread takes its groups by SME, and what is
    // left goes in the digit form to whoever is free, in runs of groups against blocks of columns
    void forward_mul_mat_sme(ggml_compute_params * params, ggml_tensor * op, act_chunk * act, int64_t n_sme) {
        const ggml_tensor * src0 = op->src[0];
        const ggml_tensor * src1 = op->src[1];
        ggml_tensor *       dst  = op;
        GGML_TENSOR_BINARY_OP_LOCALS

        const int     nth    = params->nth;
        const int64_t nchunk = ne00/QK8_0;
        const int64_t nsub   = subs(ne00);
        const size_t  gbytes = group_bytes(src0);
        const size_t  mbytes = matrix_bytes(src0);
        // the last group of a 2-D weight padded to 16 rows included
        const int64_t ngroup = (ne01 + ROWS - 1)/ROWS;
        const int64_t r2     = ne12/ne02;
        const int64_t nmat   = ne12*ne13;  // the matrices of src1, one behind the other (i12 below)
        const size_t  ncf    = sme_columns(ne11)*ne00;
        float * A = (float *) GGML_PAD((uintptr_t) (act + ggml_nrows(src1)*act_stride(ne00)), 128);
        std::vector<const act_chunk *> acols;
        std::vector<float *> outs;
        std::vector<float> tail;

        ggml_barrier(params->threadpool);
        // the chunks of all passes of all matrices are one line
        int64_t npass = 0;
        for (int64_t j0 = 0; j0 < ne11; j0 += sme_width((int) ne11, j0)) {
            npass++;
        }
        const int64_t nu = nmat*npass*nchunk, u1 = (params->ith + 1)*nu/nth;
        for (int64_t u = params->ith*nu/nth; u < u1; ) {
            const int64_t i12 = u/(npass*nchunk), c0 = u % nchunk, c1 = std::min(nchunk, c0 + u1 - u);
            int64_t j0 = 0;
            for (int64_t p = u/nchunk % npass; p > 0; p--) {
                j0 += sme_width((int) ne11, j0);
            }
            columns(acols, act, i12*ne11, ne11, ne00);
            pack_sme((int) ne11, acols.data(), j0, sme_width((int) ne11, j0), c0, c1, A + i12*ncf + j0*ne00);
            u += c1 - c0;
        }
        if (params->ith == 0) {
            ggml_threadpool_chunk_set(params->threadpool, 0);
        }
        ggml_barrier(params->threadpool);

        const int64_t nt = nmat*ngroup;
        auto group_at = [&](int64_t u) { return (const uint8_t *) src0->data + (u/ngroup % ne12/r2)*mbytes + (u % ngroup)*gbytes; };
        if (params->ith == 0) {
            for (int64_t u = 0, n; u < n_sme; u += n) {
                // the groups of one matrix, for SME_COLS columns after the others
                const int64_t i12 = u/ngroup;
                n = std::min(n_sme, (i12 + 1)*ngroup) - u;
                for (int64_t c0 = 0; c0 < ne11; c0 += SME_COLS) {
                    outs.resize(std::min(SME_COLS, ne11 - c0));
                    for (int64_t g = u % ngroup; g < u % ngroup + n; g++) {
                        const int64_t rem = group_outs(dst, i12, g, outs, tail, c0);
                        group_dot_sme<NPARTS, SCALE>((int) outs.size(), group_at(i12*ngroup + g), nsub, A + i12*ncf + c0*ne00, outs.data());
                        if (rem) {
                            flush_tail(dst, i12, g, rem, tail, c0);
                        }
                    }
                }
            }
        }
        const int64_t rest = nt - n_sme, blocks = (ne11 + COL_BLOCK - 1)/COL_BLOCK;
        // 8 pieces a thread if there are the groups
        const int64_t run    = std::min<int64_t>(GROUP_BLOCK, std::max<int64_t>(1, rest*blocks/(8*nth)));
        const int64_t npiece = (rest + run - 1)/run*blocks;
        for (int64_t i; (i = ggml_threadpool_chunk_add(params->threadpool, 1)) < npiece; ) {
            const int64_t c0 = i % blocks*COL_BLOCK, nc = std::min<int64_t>(COL_BLOCK, ne11 - c0);
            const int64_t e  = std::min(nt, n_sme + (i/blocks + 1)*run);
            outs.resize(nc);
            for (int64_t u = n_sme + i/blocks*run, n; u < e; u += n) {
                // the groups of one matrix; the last one of a padded weight alone
                const int64_t i12 = u/ngroup, g = u % ngroup, whole = ne01/ROWS - g;
                n = whole > 0 ? std::min(e - u, whole) : 1;
                columns(acols, act, i12*ne11 + c0, nc, ne00);
                const int64_t rem = group_outs(dst, i12, g, outs, tail, c0);
                groups_dot((int) nc, n, group_at(u), gbytes, nsub, acols.data(), outs.data(), nullptr, true, nullptr, ggml_row_size(src0->type, ne00));
                if (rem) {
                    flush_tail(dst, i12, g, rem, tail, c0);
                }
            }
        }
    }

    // the converted columns number first .. first + n - 1 of a product with rows of K weights
    static void columns(std::vector<const act_chunk *> & acols, const act_chunk * act, int64_t first, int64_t n, int64_t K) {
        acols.resize(n);
        for (int64_t j = 0; j < n; j++) {
            acols[j] = act + (first + j)*act_stride(K);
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
        // behind a row that ends inside its last sub-block: activations with a scale of zero
        auto fill = [&](int64_t col) { std::fill(act + col*stride + nchunk, act + col*stride + 4*subs(K), act_chunk{}); };
        if (ncols >= params->nth) {
            for (int64_t col = params->ith; col < ncols; col += params->nth) {
                if (in_use(col)) {
                    act_row<NPARTS, NUMBERS>(col_x(col), act + col*stride, K);
                    fill(col);
                }
            }
        } else {
            // fewer columns than threads (decode): every thread converts its slice of each column's chunks, instead of
            // one thread converting a whole column while the rest wait at the caller's barrier
            const int64_t c0 = (params->ith*nchunk)/params->nth;
            const int64_t c1 = ((params->ith + 1)*nchunk)/params->nth;
            for (int64_t col = 0; col < ncols && c0 < c1; col++) {
                if (in_use(col)) {
                    act_row<NPARTS, NUMBERS>(col_x(col) + c0*QK8_0, act + col*stride + c0, (c1 - c0)*QK8_0);
                    if (c1 == nchunk) {
                        fill(col);
                    }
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
        GGML_ASSERT(ne03 == 1 && ne12 % ne02 == 0 && nb3 == ne2*nb2);

        act_chunk * act = convert_src1(params, src1, [](int64_t) { return true; });
#if defined(GGML_FORK_REPACK_SME)
        if constexpr (WITH_SME) {
            const int64_t n_sme = ne11 < SME_MIN || !sme_takes(params->nth) ? 0 :
                sme_tasks(1, ne12*ne13*((ne01 + ROWS - 1)/ROWS), params->nth, [&](int64_t) { return ne11; });
            if (n_sme > 0) {
                forward_mul_mat_sme(params, op, act, n_sme);
                return;
            }
        }
#endif
        const int64_t nsub   = subs(ne00);
        const size_t  gbytes = group_bytes(src0);
        const size_t  mbytes = matrix_bytes(src0);
        // the last group of a 2-D weight padded to 16 rows included
        const int64_t ngroup = (ne01 + ROWS - 1)/ROWS;
        const int64_t r2     = ne12/ne02;
        const int64_t nmat   = ne12*ne13;  // the matrices of src1, one behind the other (i12 below)
        shares work(params, act + ggml_nrows(src1)*act_stride(ne00));
        ggml_barrier(params->threadpool);

        // the groups of all matrices are one line. An open share's pieces: runs of up to GROUP_BLOCK groups, 8 or more if it has
        // the groups, against blocks of up to COL_BLOCK columns
        const division div(nmat*ngroup, ne11, params->nth);
        const int nrow = (int) ((div.ngroup*div.nc + div.nth - 1)/div.nth), ncol = (int) ((ne11 + div.nc - 1)/div.nc);
        const int cols = (ncol + COL_BLOCK - 1)/COL_BLOCK;
        const int runs = std::min(nrow, std::max((nrow + GROUP_BLOCK - 1)/GROUP_BLOCK, (8 + cols - 1)/cols));
        auto group_at = [&](int64_t u) { return (const uint8_t *) src0->data + (u/ngroup % ne12/r2)*mbytes + (u % ngroup)*gbytes; };

        const bool ask = asks_ahead(gbytes/nsub, ne11);
        std::vector<const act_chunk *> acols;
        std::vector<float *> outs;
        std::vector<float> tail;
        uint8_t * scratch = scratch_of(params, op);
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
                    groups_dot((int) nc, gw - g0, w, gbytes, nsub, acols.data(), outs.data(),
                               p.t == params->ith && u + n < part.g1 ? group_at(u + n) : nullptr, ask && (nk == 1 || w != last), scratch,
                               ggml_row_size(src0->type, ne00));
                    last = w;
                }
                if (gw < g1) {
                    const int64_t rem = group_outs(dst, i12, gw, outs, tail, c0);
                    last_group_dot((int) nc, gw, ne01 - gw*ROWS, w + (gw - g0)*gbytes, gbytes, nsub, acols.data(), outs.data(), scratch,
                                   ggml_row_size(src0->type, ne00));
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
        const int64_t nsub   = subs(ne00);
        const size_t  gbytes = group_bytes(src0);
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
#if defined(GGML_FORK_REPACK_SME)
            // for the SME path those with the most columns first
            std::stable_sort(used + 1, used + 1 + used[0], [&](int32_t a, int32_t b) { return first[a + 1] - first[a] > first[b + 1] - first[b]; });
            ggml_threadpool_chunk_set(params->threadpool, 0);
#endif
        }
        ggml_barrier(params->threadpool);

#if defined(GGML_FORK_REPACK_SME)
        // the columns of expert number i in use
        auto count = [&](int64_t i) { return (int64_t) (first[used[1 + i] + 1] - first[used[1 + i]]); };
        // the experts' groups in runs, one expert after the other: the first thread takes its runs by SME, what is left goes in the
        // digit form to whoever is free
        constexpr int64_t RUN = GROUP_BLOCK;
        const int64_t runs  = (ngroup + RUN - 1)/RUN;
        const int64_t n_sme = WITH_SME && sme_takes(params->nth) ? sme_tasks(used[0], runs, params->nth, count) : 0;
        if (n_sme > 0) {
            const int64_t nused = used[0];
            std::vector<const act_chunk *> acols;
            std::vector<float *> outs, real;
            std::vector<float> tail;
            // columns c0 .. c0 + n - 1 of expert number i, and their outputs of group g
            auto take = [&](int64_t i, int64_t c0, int64_t n, int64_t g) {
                const int32_t * sl = slots + 2*(first[used[1 + i]] + c0);
                acols.resize(n);
                outs.resize(n);
                for (int64_t k = 0; k < n; k++, sl += 2) {
                    acols[k] = act + sl[0]*act_stride(ne00);
                    outs[k]  = (float *) ((char *) dst->data + sl[1]*nb1) + g*ROWS;
                }
            };
            if (params->ith == 0) {
                // after the shares, which this path does not use
                float * A = (float *) GGML_PAD((uintptr_t) (slots + 2*nslot) + shares::size(params->nth) + 128, 128);
                for (int64_t i = 0; i*runs < n_sme; i++) {
                    const int64_t cnt = count(i), g1 = std::min(ngroup, (n_sme - i*runs)*RUN);
                    for (int64_t c0 = 0; c0 < cnt; c0 += SME_COLS) {
                        const int nc = (int) std::min(SME_COLS, cnt - c0);
                        take(i, c0, nc, 0);
                        for (int64_t j0 = 0; j0 < nc; j0 += sme_width(nc, j0)) {
                            pack_sme(nc, acols.data(), j0, sme_width(nc, j0), 0, ne00/QK8_0, A + j0*ne00);
                        }
                        for (int64_t g = 0; g < g1; g++) {
                            take(i, c0, nc, g);
                            const int64_t rem = slot_tail(ne01, g, outs, real, tail);
                            if constexpr (WITH_SME) {
                                group_dot_sme<NPARTS, SCALE>(nc, group_at(src0, used[1 + i], g), nsub, A, outs.data());
                            }
                            if (rem) {
                                slot_tail_flush(rem, real, tail);
                            }
                        }
                    }
                }
            }
            for (int64_t p; (p = n_sme + ggml_threadpool_chunk_add(params->threadpool, 1)) < nused*runs; ) {
                const int64_t i = p/runs, g1 = std::min(ngroup, (p % runs + 1)*RUN);
                for (int64_t g = p % runs*RUN, n; g < g1; g += n) {
                    // the last group of a padded weight alone
                    const int64_t whole = ne01/ROWS - g;
                    n = whole > 0 ? std::min(g1 - g, whole) : 1;
                    take(i, 0, count(i), g);
                    const int64_t rem = slot_tail(ne01, g, outs, real, tail);
                    groups_dot((int) count(i), n, group_at(src0, used[1 + i], g), gbytes, nsub, acols.data(), outs.data(), nullptr, true, nullptr,
                               ggml_row_size(src0->type, ne00));
                    if (rem) {
                        slot_tail_flush(rem, real, tail);
                    }
                }
            }
            return;
        }
#endif

        std::vector<const act_chunk *> acols;
        std::vector<float *> outs, real;
        std::vector<float> tail;
        uint8_t * scratch = scratch_of(params, op);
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
                for (int64_t k = 0; k < cnt; k++) {
                    const int32_t * sl = slots + 2*(first[e] + k);
                    acols[k] = act + sl[0]*act_stride(ne00);
                    outs[k]  = (float *) ((char *) dst->data + sl[1]*nb1) + g0*ROWS;
                }
                if (g0 < gw) {
                    // the thread goes on with its part of the next expert
                    const bool more = p.t == params->ith && i + 1 < nused;
                    groups_dot((int) cnt, gw - g0, group_at(src0, e, g0), gbytes, nsub, acols.data(), outs.data(),
                               more ? group_at(src0, used[2 + i], (q + 1) % nth*ngroup/nth) : nullptr, true, scratch, ggml_row_size(src0->type, ne00));
                }
                if (gw < g1) {
                    for (int64_t k = 0; k < cnt; k++) {
                        outs[k] += (gw - g0)*ROWS;
                    }
                    const int64_t rem = slot_tail(ne01, gw, outs, real, tail);
                    last_group_dot((int) cnt, gw, ne01 - gw*ROWS, group_at(src0, e, gw), gbytes, nsub, acols.data(), outs.data(), scratch,
                                   ggml_row_size(src0->type, ne00));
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
class expert_block {
  public:
    static constexpr int     UNIT      = 4*COL_BLOCK; // slots of a unit, at most

  private:
    static constexpr int     MAX_INNER = 24;          // outputs of up and gate, and nodes of their activation
    static constexpr int     MAX_OTHER = 16;          // nodes between them that read none of them
    static constexpr int     MAX_USED  = 32;          // experts of a token
    static constexpr int     READ_COST = 8;           // to read and decode a group costs as much as so many columns of it
    static constexpr int64_t ROUND     = 8*1024*1024; // bytes of the outputs of a round
    static constexpr int64_t DOWN      = 48;          // groups of down a round, at least: each round reads the activations of all slots again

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
        // where experts come from a drive: whether one of these was not there when the step began, and the runs that begin before it
        int32_t late, run;
    };
    // late units u0 .. u1 - 1, with the same experts
    struct run {
        int32_t u0, u1;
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
    experts::memory   * mem = nullptr;      // of experts that come from a drive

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
        const bool drive = w->buffer != nullptr && w->buffer->buft == ggml_backend_cpu_experts_buffer_type();
        return kern != nullptr && (w->extra == (const void *) kern || (drive && w->extra != nullptr)) && w->ne[1] % ROWS == 0 &&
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

    int match(const ggml_cgraph * cgraph, const int node_n) {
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
        for (const product * p : { &front[0], &front[n_front - 1], &down }) {
            for (int s = 0; s < p->n; s++) {
                const experts::stack * st = p->kern(s)->stack();
                if (st != nullptr && mem != nullptr && st->mem != mem) {
                    return 0;
                }
                mem = st != nullptr ? st->mem : mem;
            }
        }
#if defined(GGML_FORK_REPACK_SME)
        // the products take the SME path
        if (T >= SME_MIN && mem == nullptr && sme_ok()) {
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
        run                 * runs[2];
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
            m.runs[i]  = (run *)     take(mem != nullptr ? ns*sizeof(run) : 0);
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
        // and whole pieces of experts that come from a drive
        const int64_t block = std::max<int64_t>(GROUP_BLOCK, piece(ng)), least = (DOWN + block - 1)/block*block;
        m.slots    = std::min<int64_t>(ns, std::max<int64_t>(UNIT, ROUND/row));
        m.groups   = std::min<int64_t>(ng, std::max<int64_t>(least, ROUND/col/block*block));
        m.out_size = std::max(m.slots*row, m.groups*col);
        // the other nodes use it as their work buffer
        for (int i = 0; i < n_other; i++) {
            m.out_size = std::max<int64_t>(m.out_size, nth*(other[i]->ne[0] + CACHE_LINE_SIZE_F32)*sizeof(float));
        }
        m.out      = (float *) take(m.out_size);
        m.size     = at - (uintptr_t) base;
        return m;
    }

    // the parts for a product alone
    memory place_one(void * base) const {
        memory m = {};
        uintptr_t at = GGML_PAD((uintptr_t) base, 64);
        auto take = [&](size_t n) {
            const uintptr_t p = at;
            at += GGML_PAD(n, 64);
            return (void *) p;
        };
        const ggml_tensor * x = down.op[0]->src[1];
        m.n_x        = 1;
        m.x[0]       = x;
        m.x_kern[0]  = down.kern(0);
        m.x_act[0]   = (act_chunk *) take(ggml_nrows(x)*act_stride(x->ne[0])*sizeof(act_chunk));
        m.ids[2][0]  = (int32_t *)   take(ns*sizeof(int32_t));
        m.order[1]   = (int32_t *)   take(ns*sizeof(int32_t));
        m.units[1]   = (unit *)      take((ns + 1)*sizeof(unit));
        m.runs[1]    = (run *)       take(ns*sizeof(run));
        m.first[1]   = (int32_t *)   take((down.op[0]->src[0]->ne[2] + 2)*sizeof(int32_t));
        m.n_units    = (int64_t *)   take(3*sizeof(int64_t));
        m.groups     = D/ROWS;
        m.size       = at - (uintptr_t) base;
        return m;
    }

    // groups of an expert that come together, or 1 where all experts are in memory
    int64_t piece(int64_t groups) const { return mem != nullptr ? experts::memory::piece_groups(groups) : 1; }

    // the first group of down's round r of n
    int64_t round_at(int64_t r, int64_t n) const {
        const int64_t ng = D/ROWS, each = piece(ng);
        return std::min(ng, (ng + each - 1)/each*r/n*each);
    }
    int64_t rounds_of(const memory & m) const {
        const int64_t ng = D/ROWS, each = piece(ng);
        return m.groups >= ng ? 1 : ((ng + each - 1)/each*each + m.groups - 1)/m.groups;
    }

    // up and gate in rounds: the unit behind the one that begins with unit u0 of n
    static int64_t round_end(const memory & m, const unit * u, int64_t u0, int64_t n) {
        int64_t u1 = u0 + 1;
        while (u1 < n && u[u1 + 1].first - u[u0].first <= m.slots) {
            u1++;
        }
        return u1;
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
            units[n++] = { (int32_t) i, (int32_t) (j - i), cost, 0, 0 };
            cost += j - i + READ_COST;
        }
        units[n] = { (int32_t) ns, 0, cost, 0, 0 };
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
        const run             * runs;       // of late units
        bool                    alone;      // a product whose scale the caller applies,
        bool                    keep;       // and that leaves the rows of skipped slots as they are
    };

    int32_t expert(const side & a, int64_t k, int q, int s) const { return a.ids[q][s][a.order[a.units[k].first]]; }

    // the experts of unit k that come from a drive
    template <typename F> void each_expert(const side & a, int64_t k, F && f) const {
        for (int q = 0; q < a.np; q++) {
            for (int s = 0; s < a.p[q].n; s++) {
                const experts::stack * st = a.p[q].kern(s)->stack();
                const int32_t x = expert(a, k, q, s);
                if (st != nullptr && x >= 0) {
                    f(*st, x);
                }
            }
        }
    }

    bool same_experts(const side & a, int64_t k, int64_t l) const {
        bool same = true;
        for (int q = 0; q < a.np; q++) {
            for (int s = 0; s < a.p[q].n; s++) {
                same = same && expert(a, k, q, s) == expert(a, l, q, s);
            }
        }
        return same;
    }

    // The first thread, for experts that come from a drive: asks for all of the step, in the order in which the threads need them. The
    // units of those that are not there are no part of the line that the threads share (products). up: null for a product alone.
    // dn: null if down's product is not computed here
    void request(const memory & m, const side * up, const side * dn) const {
        std::vector<experts::memory::use> & uses = mem->uses;
        uses.clear();
        // the outputs of unit k and of those behind it with the same experts
        auto outputs = [&](const side & a, int64_t k, int64_t n_units) {
            int32_t n = 0;
            for (int64_t l = k; l < n_units && same_experts(a, k, l); l++) {
                n += a.units[l].cnt;
            }
            return n;
        };
        if (up != nullptr) {
            for (int64_t k = 0; k < m.n_units[0]; k++) {
                if (k == 0 || !same_experts(*up, k - 1, k)) {
                    const int32_t n = outputs(*up, k, m.n_units[0]);
                    each_expert(*up, k, [&](const experts::stack & st, int32_t x) { uses.push_back({ &st, x, 0, (int32_t) st.groups, n }); });
                }
            }
        }
        const int64_t n_round = rounds_of(m);
        for (int64_t r = 0; dn != nullptr && r < n_round; r++) {
            const int32_t g0 = (int32_t) round_at(r, n_round), g1 = (int32_t) round_at(r + 1, n_round);
            for (int64_t k = 0; k < m.n_units[1]; k++) {
                if (k == 0 || !same_experts(*dn, k - 1, k)) {
                    const int32_t n = outputs(*dn, k, m.n_units[1]);
                    each_expert(*dn, k, [&](const experts::stack & st, int32_t x) { uses.push_back({ &st, x, g0, g1, n }); });
                }
            }
        }
        mem->begin(T > 16);

        for (int i = 0; i < 2; i++) {
            const side * a = i == 0 ? up : dn;
            if (a == nullptr) {
                continue;
            }
            unit * u = m.units[i];
            int64_t cost  = 0;
            int32_t n_run = 0;
            for (int64_t u0 = 0, u1; u0 < m.n_units[i]; u0 = u1) {
                u1 = i == 0 ? round_end(m, u, u0, m.n_units[0]) : m.n_units[1];
                for (int64_t k = u0; k < u1; k++) {
                    bool late = false;
                    each_expert(*a, k, [&](const experts::stack & st, int32_t x) { late = late || !mem->there(st, x); });
                    u[k].late = late;
                    u[k].cost = cost;
                    u[k].run  = n_run;
                    if (!late) {
                        cost += u[k].cnt + READ_COST;
                    } else if (k > u0 && u[k - 1].late && same_experts(*a, k - 1, k)) {
                        m.runs[i][n_run - 1].u1 = (int32_t) k + 1;
                    } else {
                        m.runs[i][n_run++] = { (int32_t) k, (int32_t) k + 1 };
                    }
                }
            }
            u[m.n_units[i]].cost = cost;
            u[m.n_units[i]].run  = n_run;
        }
    }

    // Groups g0 .. g1 - 1 of the products for units u0 .. u1 - 1, one product's outputs after the other's in out. All threads
    // together: the cells (unit, product, group) are one line, of which each has an equal share by their costs. Where experts come
    // from a drive, the threads take parts of the line while they wait for the others, which are computed piece by piece as they come
    void products(const side & a, shares * work, int nth, int64_t u0, int64_t u1, int64_t g0, int64_t g1, float * out, float * own) const {
        const unit  * u = a.units;
        const int64_t G = g1 - g0, R = G*ROWS, cells = a.np*G, first = u[u0].first, n_rows = a.by_slot ? ns : u[u1].first - first;
        const int64_t total = (u[u1].cost - u[u0].cost)*cells;
        auto start = [&](int64_t k) { return (u[k].cost - u[u0].cost)*cells; };
        // the cells of unit k that end by c, to the nearest one
        auto cut = [&](int64_t c, int64_t k) {
            const int64_t each = u[k].cnt + READ_COST;
            return std::min(cells, std::max<int64_t>(0, (c - start(k) + each/2)/each));
        };
        // the weights of cell r of unit k; of the next unit's first cell if unit k ends there
        auto weights_at = [&](int64_t k, int64_t r) -> const uint8_t * {
            if (r == cells) {
                k++;
                r = 0;
            }
            const int q = (int) (r/G);
            for (int s = 0; k < u1 && !u[k].late && s < a.p[q].n; s++) {
                if (expert(a, k, q, s) >= 0) {
                    return a.p[q].kern(s)->group_at(a.p[q].op[s]->src[0], expert(a, k, q, s), g0 + r % G);
                }
            }
            return nullptr;
        };
        const act_chunk * act[UNIT];
        float           * to[UNIT], * tmp[UNIT];
        // groups b .. e - 1 of product q for unit k. then: the weights that the thread reads next
        auto compute = [&](int64_t k, int q, int64_t b, int64_t e, const uint8_t * then) {
            const product & p  = a.p[q];
            const int32_t * sl = a.order + u[k].first;
            const int       n  = u[k].cnt;
            for (int j = 0; j < n; j++) {
                to[j] = out + (q*n_rows + (a.by_slot ? sl[j] : u[k].first - first + j))*R + b*ROWS;
            }
            int stacks = 0;
            for (int s = 0; s < p.n; s++) {
                const int32_t x = expert(a, k, q, s);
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
                    if (!a.alone) {
                        scale_rows(op, p.n > 1, x, (g0 + b)*ROWS, (e - b)*ROWS, n, to);
                    }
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
            if (stacks == 0 && !a.keep) {
                // slots that are skipped
                for (int j = 0; j < n; j++) {
                    memset(to[j], 0, (e - b)*ROWS*sizeof(float));
                }
            }
        };
        // the cells from c0 to c1. on: the thread goes on behind them
        auto line = [&](int64_t c0, int64_t c1, bool on) {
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
                if (u[k].late) {
                    continue;
                }
                const int64_t r0 = cut(c0, k), r1 = cut(c1, k);
                for (int q = (int) (r0/G); q < a.np && q*G < r1; q++) {
                    const int64_t b = std::max<int64_t>(0, r0 - q*G), e = std::min(G, r1 - q*G);
                    // what it reads next: in this piece, or in the next one of its own share
                    const int64_t   after = q*G + e;
                    const bool      more  = after < r1 || (after == cells && k + 1 < u1 && start(k + 1) < c1) || on;
                    compute(k, q, b, e, more ? weights_at(k, after) : nullptr);
                }
            }
        };

        if (mem != nullptr) {
            // the late runs, product by product, in the pieces in which their experts come
            const int64_t each = piece(a.p[0].out->ne[0]/ROWS), np = (G + each - 1)/each, of_run = a.np*np;
            const run * runs = a.runs + u[u0].run;
            auto arrived = [&](int64_t i) {
                const int q = (int) (i/np % a.np);
                for (int s = 0; s < a.p[q].n; s++) {
                    const experts::stack * st = a.p[q].kern(s)->stack();
                    const int32_t x = expert(a, runs[i/of_run].u0, q, s);
                    if (st != nullptr && x >= 0 && !mem->arrived(*st, x, g0 + i % np*each)) {
                        return false;
                    }
                }
                return true;
            };
            auto late = [&](int64_t i) {
                const int64_t b = i % np*each;
                for (int64_t k = runs[i/of_run].u0; k < runs[i/of_run].u1; k++) {
                    compute(k, (int) (i/np % a.np), b, std::min(G, b + each), nullptr);
                }
            };
            mem->as_it_comes((u[u1].run - u[u0].run)*of_run, total, 2*(1 + READ_COST), nth, arrived, late,
                             [&](int64_t c0, int64_t c1) { line(c0, c1, false); });
            return;
        }

        // The pieces of a share: some tens of microseconds each (2^24 multiply-adds, with the reading of the weights), 16 at least
        // and 64 at most. A thread goes from one to the next as if the share were not cut: it has asked for the weights there
        const int64_t mul_adds = total/nth*ROWS*a.p[0].op[0]->src[0]->ne[0];
        const int     pieces   = (int) std::min<int64_t>(64, std::max<int64_t>(16, mul_adds >> 24));
        for (shares::piece pc; (pc = work->next(pieces)).t >= 0; ) {
            const int64_t s0 = total*pc.t/nth, s1 = total*(pc.t + 1)/nth;
            line(s0 + (s1 - s0)*pc.i/pc.n, s0 + (s1 - s0)*(pc.i + 1)/pc.n, work->goes_on(pc));
        }
    }

  public:
    expert_block(const ggml_cgraph * cgraph, int node_n) { n_nodes = match(cgraph, node_n); }

    size_t work_size(int nth) const { return n_nodes > 0 ? place(nth, nullptr).size + 64 : 0; }

    // a product alone, whose experts come from a drive
    explicit expert_block(const ggml_tensor * op) : n_nodes(0) {
        down = { { op, nullptr }, 1, op };
        mem  = down.kern(0)->stack()->mem;
        D    = op->ne[0];
        U    = op->ne[1];
        T    = op->ne[2];
        ns   = U*T;
    }

    size_t one_size() const { return place_one(nullptr).size + 64; }

    void compute_one(ggml_compute_params * params) const {
        const ggml_tensor * op = down.op[0];
        const int ith = params->ith, nth = params->nth;
        const memory m = place_one(params->wdata);
        GGML_ASSERT(m.size <= params->wsize && op->nb[1] == D*sizeof(float) && op->nb[2] == U*op->nb[1]);

        convert(m, 0, ith, nth);
        const side a = { &down, 1, m.ids + 2, m.order[1], m.units[1], { { m.x_act[0] } }, true, m.runs[1], true, params->keep_skipped };
        if (ith == 0) {
            mem->enter();
            take_ids(down, m.ids[2]);
            m.n_units[1] = sort(&down, 1, m.ids + 2, m.first[1], m.order[1], m.units[1]);
            request(m, nullptr, &a);
        }
        ggml_barrier(params->threadpool);
        products(a, nullptr, nth, 0, m.n_units[1], 0, D/ROWS, (float *) op->data, nullptr);
        mem->leave(nth);
    }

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
        side up = { front, n_front, m.ids, m.order[0], m.units[0], {}, false, m.runs[0], false, false };
        for (int p = 0; p < n_front; p++) {
            for (int s = 0; s < front[p].n; s++) {
                up.act[p][s] = m.x_act[m.x_of[p][s]];
            }
        }
        const side dn = { &down, 1, m.ids + 2, m.order[1], m.units[1], { { m.act, m.act } }, true, m.runs[1], false, false };
        if (mem != nullptr) {
            if (second != 0) {
                sync();
            }
            if (ith == 0) {
                mem->enter();
                // the sum of two experts for a slot is not computed here
                request(m, &up, *m.n_both > 0 ? nullptr : &dn);
            }
        }
        // a thread's part of a layer is long: every share is open
        shares work(params, m.work, true);
        auto next_product = [&]() {
            work.renew();
            if (mem != nullptr && ith == 0) {
                mem->renew();
            }
            ggml_barrier(params->threadpool);
        };
        sync();

        float * own = m.own + ith*m.own_size;
        one.ith   = 0;
        one.nth   = 1;
        one.wdata = nullptr;
        one.wsize = 0;

        // up, gate and the activation
        {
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
                const int64_t i0 = up.units[u0].first;
                u1 = round_end(m, up.units, u0, n_units);
                const int64_t n = up.units[u1].first - i0;
                products(up, &work, nth, u0, u1, 0, F/ROWS, m.out, own);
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
                        const int64_t slot = up.order[i0 + i + j];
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
                    next_product();
                }
            }
            if (*m.n_both > 0) {
                // the sum of two experts for a slot: the nodes from down's product on, one by one
                if (mem != nullptr) {
                    mem->leave(nth);
                }
                return n_before;
            }
        }

        // down and the weighted sums
        const int64_t n_round = rounds_of(m);
        for (int64_t r = 0; r < n_round; r++) {
            const int64_t g0 = round_at(r, n_round), g1 = round_at(r + 1, n_round), R = (g1 - g0)*ROWS;
            products(dn, &work, nth, 0, m.n_units[1], g0, g1, m.out, own);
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
                next_product();
            }
        }
        if (mem != nullptr) {
            mem->leave(nth);
        }
        return n_nodes;
    }
};

// weights in memory: the step is faster than the products one by one on x86 and not on Arm (Neoverse N2), where
// GGML_CPU_FUSE_EXPERTS=1 asks for it
bool expert_traits::in_one_step() const {
#if defined(__aarch64__) || defined(_M_ARM64)
    static const bool asked = []() {
        const char * env = getenv("GGML_CPU_FUSE_EXPERTS");
        return env != nullptr && atoi(env) == 1;
    }();
    return asked;
#else
    return true;
#endif
}

// Products with experts that come from a drive when they are needed: an object for each stack
template <int NPARTS, int SCALE>
class drive_traits : public tensor_traits<NPARTS, SCALE> {
    using base = tensor_traits<NPARTS, SCALE>;
    static constexpr int MOST = expert_block::UNIT; // columns of a unit

  public:
    experts::stack st;

    explicit drive_traits(ggml_type type) : base(type) {}

    const experts::stack * stack() const override { return &st; }
    // the reads of all products are known before the first one
    bool in_one_step() const override { return true; }

    const uint8_t * group_at(const ggml_tensor * w, int64_t e, int64_t g) const override {
        GGML_UNUSED(w);
        return st.mem->place(st, e, g);
    }
    void dot(const ggml_tensor * w, int64_t e, int64_t g0, int64_t g1, int n, const act_chunk * const * act, float * const * out, const uint8_t * then) const override {
        float * o[MOST];
        GGML_ASSERT(n <= MOST);
        for (int64_t g = g0, end; g < g1; g = end) {
            const uint8_t * at = st.mem->get(st, e, g, end);
            end = std::min(end, g1);
            for (int j = 0; j < n; j++) {
                o[j] = out[j] + (g - g0)*ROWS;
            }
            groups_dot_digits<NPARTS, SCALE>(n, end - g, at, st.mem_group, (w->ne[0] + SUB - 1)/SUB, act, o, end < g1 ? st.mem->place(st, e, end) : then);
        }
    }

    bool work_size(int n_threads, const struct ggml_tensor * op, size_t & size) override {
        GGML_UNUSED(n_threads);
        size = expert_block(op).one_size();
        return true;
    }
    bool compute_forward(struct ggml_compute_params * params, struct ggml_tensor * op) override {
        expert_block(op).compute_one(params);
        return true;
    }
    int repack(struct ggml_tensor * t, const void * data, size_t data_size) override {
        GGML_ABORT("the experts of %s are packed when they are read", t->name);
        GGML_UNUSED(data);
        GGML_UNUSED(data_size);
    }
};

size_t expert_traits::fused_size(int n_threads, const struct ggml_cgraph * cgraph, int node_n) {
    return in_one_step() ? expert_block(cgraph, node_n).work_size(n_threads) : 0;
}

int expert_traits::fused_compute(ggml_compute_params * params, const struct ggml_cgraph * cgraph, int node_n, ggml_cpu_forward_t forward) {
    return in_one_step() ? expert_block(cgraph, node_n).compute(params, forward) : 0;
}

// Whether Q8_0 is repacked: where there is vpdpbusd. With AVX2 alone one column of repacked weights that come from memory takes up to
// 1.1 times as long as with the kernel that goes through the rows one after the other (EPYC 7B13, 1 to 16 threads), and for many
// columns the copies of plain rows are nearly as fast as repacked ones. So the weights stay as they are there.
// On Arm upstream's own repack takes them. This one would be faster on average (1.3 to 1.55 times over 40 products on Neoverse N2 and
// V3), but not for 4 and 8 columns of weights that come from memory on N2 (0.7 to 1.0)
#if defined(GGML_FORK_REPACK_512) || (defined(GGML_FORK_REPACK_AVX2) && defined(__AVXVNNI__))
#define FORK_REPACK_Q8_0
#endif

// the parts of a group that has grown: three, nine and five levels as numbers of digits on Arm
#if defined(GGML_FORK_REPACK_NEON)
static constexpr int T3_FORM = V3, U9_FORM = V9, P5_FORM = V5;
#else
static constexpr int T3_FORM = 1, U9_FORM = 2, P5_FORM = P5;
#endif

// the types this repack takes, with the parts of a chunk and the scales of their groups: X(type, parts, scale). A type that can grow
// (grown_bytes) is here with the form that it has then
#define FORK_REPACK_TYPES_X(X)              \
    X(GGML_TYPE_T3_1,  T3_FORM,  SC_F16)    \
    X(GGML_TYPE_T3_2,  T3_FORM,  SC_GRID)   \
    X(GGML_TYPE_T3_3,  T3_FORM,  SC_F16X2)  \
    X(GGML_TYPE_T3_4,  T3_FORM,  SC_GRID)   \
    X(GGML_TYPE_T3_7,  T3_FORM,  SC_F16X2)  \
    X(GGML_TYPE_U9_1,  U9_FORM,  SC_F16)    \
    X(GGML_TYPE_U9_2,  U9_FORM,  SC_GRID)   \
    X(GGML_TYPE_U27_1, U5,       SC_F16)    \
    X(GGML_TYPE_U27_2, U5,       SC_F16)    \
    X(GGML_TYPE_U81_1, U81_FORM, SC_F16)    \
    X(GGML_TYPE_P5_1,  P5_FORM,  SC_F16)    \
    X(GGML_TYPE_P5_2,  P5_FORM,  SC_F16X2)  \
    X(GGML_TYPE_P5_4,  P5_FORM,  SC_F16X2)  \
    X(GGML_TYPE_Q5_0,  Q5,       SC_F16X4)
#if defined(FORK_REPACK_Q8_0)
#define FORK_REPACK_TYPES(X) FORK_REPACK_TYPES_X(X) X(GGML_TYPE_Q8_0, Q8, SC_F16X4)
#else
#define FORK_REPACK_TYPES(X) FORK_REPACK_TYPES_X(X)
#endif

static bool fork_repack_type(ggml_type type) {
    switch (type) {
#define FORK_TYPE(type, nparts, scale) case type:
        FORK_REPACK_TYPES(FORK_TYPE)
#undef FORK_TYPE
            return true;
        default:
            return false;
    }
}

// whether rows of K weights of the type fit the sub-blocks. Those of Q5_0 and Q8_0 may be filled up, if that adds at most a quarter
static bool row_fits(ggml_type type, int64_t K) {
    return K % SUB == 0 || ((type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q8_0) && K % 32 == 0 && 4*((K + SUB - 1)/SUB*SUB) <= 5*K);
}

#if defined(GGML_FORK_REPACK_NEON)
// the scales of a type of one base-3 part; -1: another type
static int one_part_scale(ggml_type type) {
    switch (type) {
        case GGML_TYPE_T3_1: return SC_F16;
        case GGML_TYPE_T3_2:
        case GGML_TYPE_T3_4: return SC_GRID;
        case GGML_TYPE_T3_3:
        case GGML_TYPE_T3_7: return SC_F16X2;
        default:             return -1;
    }
}
#endif

// the bytes of 128 weights of a row whose repack makes it longer: a U27_1 in U27_2's groups (instead of 80), a U81_1 with whole codes
// (instead of 108), a P5_4 and a T3_7 as P5_2 and T3_3 (instead of 41.6 and 29.6), on Arm the five-level types in pairs (42 instead of
// 40 for P5_1, 44 for P5_2 and P5_4), the types of one base-3 part in numbers of three digits (2 more: 30 for T3_1, 29 for T3_2 and
// T3_4, 32 for T3_3 and T3_7) and those of two in numbers of two (4 more: 58 for U9_1, 57 for U9_2), a Q5_0 and a Q8_0 whose rows are
// filled up. 0: the other types
static size_t grown_bytes(ggml_type type) {
    if (type == GGML_TYPE_U81_1) {
        return (scale_bytes(SC_F16) + part_bytes(U81_FORM))/ROWS;
    }
#if defined(GGML_FORK_REPACK_NEON)
    if (type == GGML_TYPE_P5_1 || type == GGML_TYPE_P5_2 || type == GGML_TYPE_P5_4) {
        return (scale_bytes(type == GGML_TYPE_P5_1 ? SC_F16 : SC_F16X2) + V5_PART_BYTES)/ROWS;
    }
    if (type == GGML_TYPE_U9_1 || type == GGML_TYPE_U9_2) {
        return (scale_bytes(type == GGML_TYPE_U9_1 ? SC_F16 : SC_GRID) + V9_PART_BYTES)/ROWS;
    }
    if (one_part_scale(type) >= 0) {
        return (scale_bytes(one_part_scale(type)) + V3_PART_BYTES)/ROWS;
    }
#endif
    return type == GGML_TYPE_U27_1 ? sizeof(block_u27_2) : type == GGML_TYPE_P5_4 ? sizeof(block_p5_2) : type == GGML_TYPE_T3_7 ? sizeof(block_t3_3) :
           type == GGML_TYPE_Q5_0 ? 4*sizeof(block_q5_0) : type == GGML_TYPE_Q8_0 ? 4*sizeof(block_q8_0) : 0;
}

// a weight of these types that the layout fits grows: a weight in two dimensions, or a stack of matrices of whole groups
// (three dimensions: an expert stack, a weight in groups). Decided by the tensor a view comes from, the one allocated.
// Otherwise a U27_1 keeps its three parts, a U81_1 its four, and P5_4 and T3_7 are not repacked
static bool is_grown(const struct ggml_tensor * cur) {
    const struct ggml_tensor * t = cur->view_src != nullptr ? cur->view_src : cur;
    if ((t->type == GGML_TYPE_Q5_0 || t->type == GGML_TYPE_Q8_0) && t->ne[0] % SUB == 0) {
        return false;
    }
    return grown_bytes(t->type) > 0 && t->ne[3] == 1 && row_fits(t->type, t->ne[0]) && (t->ne[2] == 1 || t->ne[1] % ROWS == 0);
}

// The numbers of columns, and of tokens for experts, for which plain Q8_0 and Q5_0 rows are not copied: with so few the kernels that
// take one row after the other are faster. Times faster on a Golden Cove server core with 2, 3, 4 and 8 columns: Q8_0 0.98, 1.29,
// 1.54, 2.26 with AVX-512, 0.71, 0.98, 1.21, 1.77 with AVX-VNNI, 0.63, 0.83, 0.92, 1.17 with AVX2; Q5_0 from three on at least 1.46.
// On Arm with the matrix instruction (the lowest of Neoverse N2 and V3): Q8_0 0.79, 1.41, 1.24, 1.70, Q5_0 1.26, 1.64, 2.16, 3.28;
// without it (Apple M1): Q8_0 0.61, 0.73, 1.01, 1.25, Q5_0 1.45, 1.91, 2.30, 3.21. Where 48 threads (Neoverse V2) read a large weight
// from memory, Q8_0 gets 0.84 with 4 columns and 1.29 with 8. Experts, 8 of 64 a token, with 8, 16 and 64 tokens: Q8_0 0.95, 1.31,
// 2.61, Q5_0 1.06, 1.42, 3.22; without it Q8_0 0.73, 0.93, 1.62, Q5_0 1.00, 1.20, 2.82.
// A model that takes its input in steps of some columns computes the last ones in another number, and should get the same bits for
// them: AVX2 alone starts at 4 columns for that, although it is faster only with more. Upstream's Q8_0 kernel for the matrix
// instruction takes rows and columns in pairs and adds as the kernels here do, so 2 and 4 columns can stay with it; the kernels for a
// single row and column add in another order
static constexpr bool few_columns(ggml_type type, int64_t n) {
#if defined(GGML_FORK_REPACK_512)
    GGML_UNUSED(type);
    return n < 3;
#elif defined(GGML_FORK_REPACK_MMLA)
    return type == GGML_TYPE_Q8_0 ? n < 3 || n == 4 : n < 2;
#elif defined(GGML_FORK_REPACK_NEON)
    return n < (type == GGML_TYPE_Q8_0 ? 4 : 2);
#else
    return n < (type == GGML_TYPE_Q8_0 ? 4 : 3);
#endif
}
static constexpr bool few_tokens(ggml_type type, int64_t n) {
#if defined(GGML_FORK_REPACK_MMLA)
    return n < (type == GGML_TYPE_Q8_0 ? 16 : 8);
#elif defined(GGML_FORK_REPACK_NEON)
    return n < (type == GGML_TYPE_Q8_0 ? 64 : 16);
#else
    GGML_UNUSED(type);
    return n < 8;
#endif
}

// the kernels that take 16 plain rows of this MUL_MAT's or MUL_MAT_ID's weight at a time; null: none, the plain kernels do. Any
// distance between the rows will do. Only for a node of the graph, whose work memory is planned for the copies: the convolutions call
// MUL_MAT from inside, with their own values in that memory (their dst has no op)
static ggml::cpu::tensor_traits * plain_product(const struct ggml_tensor * op) {
    if (op->op != GGML_OP_MUL_MAT && op->op != GGML_OP_MUL_MAT_ID) {
        return nullptr;
    }
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    // (a device that takes a part of the rows' weights may get none of them: its sums are zeros)
    if (w->ne[1] < ROWS || w->ne[0] == 0 || w->ne[3] != 1 || x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return nullptr;
    }
    if (w->type == GGML_TYPE_Q8_0 || w->type == GGML_TYPE_Q5_0) {
        const bool few = op->op == GGML_OP_MUL_MAT_ID ? few_tokens(w->type, op->src[2]->ne[1]) : few_columns(w->type, x->ne[1]);
        if (few || !row_fits(w->type, w->ne[0])) {
            return nullptr;
        }
    }
    auto traits = [&](auto type, auto nparts, auto scale) -> ggml::cpu::tensor_traits * {
        constexpr ggml_type TYPE = decltype(type)::value;
        if constexpr (plain_rows<TYPE>::HAS) {
            static tensor_traits<decltype(nparts)::value, decltype(scale)::value, TYPE> t(TYPE);
            return &t;
        }
        return nullptr;
    };
#define FORK_PLAIN(type, nparts, scale) case type: return traits(std::integral_constant<ggml_type, type>(), std::integral_constant<int, nparts>(), std::integral_constant<int, scale>())
    switch (w->type) {
        FORK_PLAIN(GGML_TYPE_T3_1,  1,  SC_F16);
        FORK_PLAIN(GGML_TYPE_T3_2,  1,  SC_GRID);
        FORK_PLAIN(GGML_TYPE_T3_3,  1,  SC_F16X2);
        FORK_PLAIN(GGML_TYPE_U9_1,  2,  SC_F16);
        FORK_PLAIN(GGML_TYPE_T3_4,  1,  SC_GRID);
        FORK_PLAIN(GGML_TYPE_U9_2,  2,  SC_GRID);
        FORK_PLAIN(GGML_TYPE_U27_1, 3,  SC_F16);
        FORK_PLAIN(GGML_TYPE_U81_1, 4,  SC_F16);
        FORK_PLAIN(GGML_TYPE_P5_1,  P5, SC_F16);
        FORK_PLAIN(GGML_TYPE_T3_7,  1,  SC_F16X2);
        FORK_PLAIN(GGML_TYPE_P5_4,  P5, SC_F16X2);
        FORK_PLAIN(GGML_TYPE_Q8_0,  Q8, SC_F16X4);
        FORK_PLAIN(GGML_TYPE_Q5_0,  Q5, SC_F16X4);
        default: return nullptr;
    }
#undef FORK_PLAIN
}

}  // namespace ggml::cpu::repack_fork

size_t ggml_mul_mat_plain_rows_size(int n_threads, const struct ggml_tensor * op) {
    ggml::cpu::tensor_traits * t = ggml::cpu::repack_fork::plain_product(op);
    size_t size = 0;
    return t != nullptr && t->work_size(n_threads, op, size) ? size : 0;
}

bool ggml_compute_forward_mul_mat_plain_rows(const struct ggml_compute_params * params, struct ggml_tensor * op) {
    ggml::cpu::tensor_traits * t = ggml::cpu::repack_fork::plain_product(op);
    if (t == nullptr) {
        return false;
    }
    struct ggml_compute_params p = *params;
    return t->compute_forward(&p, op);
}

bool ggml_repack_fork_takes_experts(const struct ggml_tensor * w) {
    using namespace ggml::cpu::repack_fork;
    // whole groups of rows, one expert behind the other
    return fork_repack_type(w->type) && w->view_src == nullptr && row_fits(w->type, w->ne[0]) && w->ne[1] % ROWS == 0 && w->ne[3] == 1 && ggml_is_contiguous(w);
}

std::unique_ptr<ggml::cpu::tensor_traits> ggml_repack_fork_new_experts(const struct ggml_tensor * w, ggml::cpu::experts::stack ** st) {
    using namespace ggml::cpu::repack_fork;
    if (!ggml_repack_fork_takes_experts(w)) {
        return nullptr;
    }
    auto make = [&](auto nparts, auto scale) -> std::unique_ptr<ggml::cpu::tensor_traits> {
        constexpr int NPARTS = decltype(nparts)::value, SCALE = decltype(scale)::value;
        auto t = std::make_unique<drive_traits<NPARTS, SCALE>>(w->type);
        const type_desc td   = { w->type, NPARTS, SCALE };
        const int64_t   nsub = (w->ne[0] + SUB - 1)/SUB;
        const size_t    rsz  = w->nb[1];
        t->st.name       = w->name;
        t->st.n_expert   = w->ne[2];
        t->st.groups     = w->ne[1]/ROWS;
        t->st.file_group = ROWS*rsz;
        t->st.mem_group  = nsub*(scale_bytes(SCALE) + part_bytes(NPARTS) + pad_bytes(NPARTS));
        t->st.pack       = [=](const uint8_t * src, uint8_t * dst) { repack_group(td, src, rsz, nsub, dst); };
        if (can_unpack(td)) {
            t->st.unpack = [=](const uint8_t * src, uint8_t * dst) { unpack_group(td, src, nsub, dst, rsz); };
        }
        *st = &t->st;
        return t;
    };
#define FORK_EXPERTS(type, nparts, scale) case type: return make(std::integral_constant<int, nparts>(), std::integral_constant<int, scale>());
    switch (w->type) {
        FORK_REPACK_TYPES(FORK_EXPERTS)
        default: return nullptr;
    }
#undef FORK_EXPERTS
}

size_t ggml_repack_fork_alloc_size(const struct ggml_tensor * t) {
    using namespace ggml::cpu::repack_fork;
    // a 2-D weight of these types: its rows padded to a multiple of 16 (the last group's zero rows), and a type that grows,
    // in two dimensions or as a stack (whose matrices are whole groups)
    if (t->view_src == nullptr && fork_repack_type(t->type) && row_fits(t->type, t->ne[0]) && t->ne[3] == 1 &&
            (t->ne[2] == 1 || is_grown(t))) {
        const size_t rows = (size_t) ((t->ne[1] + ROWS - 1)/ROWS*ROWS)*t->ne[2];
        const size_t row  = is_grown(t) ? (size_t) ((t->ne[0] + SUB - 1)/SUB)*grown_bytes(t->type) : ggml_row_size(t->type, t->ne[0]);
        return rows*row;
    }
    return ggml_nbytes(t);
}

bool ggml_repack_fork_mul_mat_stack(const struct ggml_tensor * op) {
    using namespace ggml::cpu::repack_fork;
    const struct ggml_tensor * w = op->src[0];
    const struct ggml_tensor * b = op->src[1];
    // what forward_mul_mat asserts of the two
    return fork_repack_type(w->type) && ggml_n_dims(w) == 3 && b->ne[2] % w->ne[2] == 0;
}

const ggml::cpu::tensor_traits * ggml_repack_fork_get_traits(const struct ggml_tensor * cur) {
    using namespace ggml::cpu::repack_fork;

    if (!row_fits(cur->type, cur->ne[0])) {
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
    // a weight that has grown has no rows nb[1] apart: a view of it only from its first row, in two dimensions or with the
    // matrices of the stack it comes from (the same nb[2]: matrix_bytes steps by the groups it spans)
    const bool grown = is_grown(cur);
    if (cur->view_src != nullptr && grown &&
            (cur->view_offs != 0 || cur->ne[3] != 1 || (cur->ne[2] != 1 && cur->nb[2] != cur->view_src->nb[2]))) {
        return nullptr;
    }
    // rows that are filled up: only in a weight that can grow
    if (cur->ne[0] % SUB != 0 && !grown) {
        return nullptr;
    }
    // the weights that can grow and have not
    if (!grown) {
        static const tensor_traits<3, SC_F16> u27_1(GGML_TYPE_U27_1);
        static const tensor_traits<4, SC_F16> u81_1(GGML_TYPE_U81_1);
#if defined(GGML_FORK_REPACK_NEON)
        static const tensor_traits<1, SC_F16>    t3_1(GGML_TYPE_T3_1);
        static const tensor_traits<1, SC_GRID>   t3_2(GGML_TYPE_T3_2);
        static const tensor_traits<1, SC_F16X2>  t3_3(GGML_TYPE_T3_3);
        static const tensor_traits<1, SC_GRID>   t3_4(GGML_TYPE_T3_4);
        static const tensor_traits<2, SC_F16>    u9_1(GGML_TYPE_U9_1);
        static const tensor_traits<2, SC_GRID>   u9_2(GGML_TYPE_U9_2);
        static const tensor_traits<P5, SC_F16>   p5_1(GGML_TYPE_P5_1);
        static const tensor_traits<P5, SC_F16X2> p5_2(GGML_TYPE_P5_2);
#endif
        switch (cur->type) {
#if defined(GGML_FORK_REPACK_NEON)
            case GGML_TYPE_T3_1:  return &t3_1;
            case GGML_TYPE_T3_2:  return &t3_2;
            case GGML_TYPE_T3_3:  return &t3_3;
            case GGML_TYPE_T3_4:  return &t3_4;
            case GGML_TYPE_U9_1:  return &u9_1;
            case GGML_TYPE_U9_2:  return &u9_2;
            case GGML_TYPE_P5_1:  return &p5_1;
            case GGML_TYPE_P5_2:  return &p5_2;
#endif
            case GGML_TYPE_U27_1: return &u27_1;
            case GGML_TYPE_U81_1: return &u81_1;
            case GGML_TYPE_P5_4:
            case GGML_TYPE_T3_7:  return nullptr;
            default:              break;
        }
    }
#define FORK_TRAITS(type, nparts, scale) case type: { static const tensor_traits<nparts, scale> traits(type); return &traits; }
    switch (cur->type) {
        FORK_REPACK_TYPES(FORK_TRAITS)
        default: return nullptr;
    }
#undef FORK_TRAITS
}

#else

size_t ggml_mul_mat_plain_rows_size(int /* n_threads */, const struct ggml_tensor * /* op */) {
    return 0;
}

bool ggml_compute_forward_mul_mat_plain_rows(const struct ggml_compute_params * /* params */, struct ggml_tensor * /* op */) {
    return false;
}

bool ggml_repack_fork_takes_experts(const struct ggml_tensor * w) {
    GGML_UNUSED(w);
    return false;
}

std::unique_ptr<ggml::cpu::tensor_traits> ggml_repack_fork_new_experts(const struct ggml_tensor * w, ggml::cpu::experts::stack ** st) {
    GGML_UNUSED(w);
    GGML_UNUSED(st);
    return nullptr;
}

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
