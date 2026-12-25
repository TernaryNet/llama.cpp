#if !defined(FORK_TYPES_COMP)
#define FORK_TYPES_COMP

// fork: the block types of this fork (layouts: ggml-common.h), read as 32-bit words, or as 16-bit words where the size of a
// block is no multiple of 4 bytes (T3_3, U9_1). Each type X has
//   block_X              the words w[] of a block, QUANT_K_X weights
//   X_CODES(BLK, J)      the signed codes of the weights 4J .. 4J + 3, a byte each
//   X_SCALE(BLK, J)      the scale of these weights
//   X_SCALE_BITS(BLK)    the scale of a block that has one, as the bits of a half
//   X_OFFSET, X_SUMS(BLK, C, SUM)  a statement: SUM[0..7] = the codes of chunk C + X_OFFSET (measurement only)
//   X_UNPACK(BLK, C, Q)  a statement: Q[0..7] = the codes of chunk C, the weights 32C .. 32C + 31; fewer operations a weight
//                        than X_CODES
// They are macros because BLK is a block in a buffer: a function would copy the block.
// This file is included without a condition and guards itself: the build records the includes of one variant of a shader only,
// and would miss a change of a file that this variant does not include.
#if defined(MULMAT_QUANT) || defined(DATA_A_P5_0) || defined(DATA_A_T3_1) || defined(DATA_A_P5_1) || defined(DATA_A_U9_1) || \
    defined(DATA_A_U27_1) || defined(DATA_A_T3_2) || defined(DATA_A_U81_1) || defined(DATA_A_T3_3) || \
    defined(DATA_A_U27_2)

// A byte b holds digits of base B: digit n is ((b B^n) % 256) B / 256. Four such bytes are decoded at once, the lanes 0..3 of
// an int (four weights). x: (b B^n) % 256 of the lanes 0, 2 (x.x) and 1, 3 (x.y), 16 bits a lane.
uvec2 fork_lanes(const uint b) { return uvec2(b, b >> 8u) & 0x00FF00FFu; }
// The digits, a byte a lane
uint fork_digits(const uvec2 x, const uint base) {
    const uvec2 y = x * base;
    return ((y.x >> 8u) & 0x00FF00FFu) | (y.y & 0xFF00FF00u);
}
// The signed bytes q - offset of unsigned bytes q < 128
int32_t fork_signed(const uint q, const uint offset) {
    return int32_t(((q | 0x80808080u) - offset * 0x01010101u) ^ 0x80808080u);
}
void fork_signed_chunk(const uint sum[8], const uint offset, out int32_t q[8]) {
    [[unroll]] for (uint i = 0; i < 8; ++i) {
        q[i] = fork_signed(sum[i], offset);
    }
}
#define FORK_ZERO_CHUNK uint[8](0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u)
#define FORK_ZERO_WORDS uint[9](0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u)

// measurement only: 0: a digit at a time; 1: prefixes of the digits, merged with masks; 2: merged as byte vectors;
// 99: wrong on purpose, to see that the number arrives
layout (constant_id = 100) const uint FORK_DECODE = 0;
// measurement only: 0: a skipped slot is multiplied with expert 0, and the result dropped (one column)
layout (constant_id = 103) const uint FORK_SKIP = 1;
// The upper bytes of the 16-bit lanes: e has the lanes 0, 2, o the lanes 1, 3
uint fork_merge(const uint e, const uint o) {
    if (FORK_DECODE == 99) {
        return 0u;
    }
    if (FORK_DECODE == 2) {
        return pack32(u8vec4(unpack8(e).y, unpack8(o).y, unpack8(e).w, unpack8(o).w));
    }
    return ((e >> 8u) & 0x00FF00FFu) | (o & 0xFF00FF00u);
}

// ---- base 3: the trits of a 128-weight part, laid out as qs[24] / qh[2] of the 28-byte ternary type (id 63). Weight
// 32c + 4i + k (chunk c, int i, lane k): i <= 4: qs[4c + k], digit i; i = 5, 6: qs[16 + 2c + i - 5], digit k; i = 7:
// k = 0, 1: qs[16 + 2c + k], digit 4; k = 2, 3: qh[c / 2], digit 2 (c % 2) + k - 2.

// x of int i of chunk c. lo: qs[4c .. 4c + 3]; hi: qs[16 + 2c], qs[17 + 2c]; h: qh[c / 2].
uvec2 t3_lanes(const uint lo, const uint hi, const uint h, const uint c, const uint i) {
    uvec2 x;
    if (i < 5u) {
        const uint pow3 = i < 4u ? (0x1B090301u >> (8u * i)) & 0xFFu : 81u;
        x = fork_lanes(lo) * pow3;
    } else if (i < 7u) {
        x = ((hi >> (8u * (i - 5u))) & 0xFFu) * uvec2(0x00090001u, 0x001B0003u);
    } else {
        const uint t = h * ((c & 1u) != 0u ? 9u : 1u);
        x = uvec2((hi & 0xFFu) * 81u | (t << 16u), (hi >> 8u) * 81u | ((3u * t) << 16u));
    }
    return x & 0x00FF00FFu;
}
// hi from the 32-bit word 4 + c / 2 of qs; h from the two bytes of qh (the bits above them do not matter)
uint t3_hi(const uint word, const uint c) { return (word >> (16u * (c & 1u))) & 0xFFFFu; }
uint t3_h(const uint qh, const uint c) { return (qh >> (8u * (c >> 1u))) & 0xFFu; }
// The trits of int i of chunk c, a byte a lane
uint t3_trits(const uint lo, const uint hi, const uint qh, const uint c, const uint i) {
    return fork_digits(t3_lanes(lo, hi, t3_h(qh, c), c, i), 3u);
}
// sum = 3 sum + trit for the 32 weights of chunk c
void t3_add_chunk(inout uint sum[8], const uint lo, const uint hi, const uint qh, const uint c) {
    const uint h = t3_h(qh, c);
    uvec2 x = fork_lanes(lo);
    [[unroll]] for (uint i = 0; i < 5; ++i) {
        sum[i] = 3u * sum[i] + fork_digits(x, 3u);
        x = (x * 3u) & 0x00FF00FFu;
    }
    [[unroll]] for (uint i = 5; i < 8; ++i) {
        sum[i] = 3u * sum[i] + fork_digits(t3_lanes(lo, hi, h, c, i), 3u);
    }
}

// The prefixes P(i) = floor(b 3^(i + 1) / 256) have digit i = P(i) - 3 P(i - 1). It is linear in them, so that the parts of a code are
// summed first (exact modulo 2^32, a byte a lane). Words 0 .. 4: P(i) of qs[4c + k]; 5, 6: P(k) of qs[16 + 2c + i - 5];
// 7, 8: of the int 7 the prefixes and the ones before them.
void t3_add_words(inout uint sum[9], const uint lo, const uint hi, const uint qh, const uint c) {
    uint e = lo & 0x00FF00FFu;
    uint o = (lo >> 8u) & 0x00FF00FFu;
    [[unroll]] for (uint i = 0; i < 5; ++i) {
        e *= 3u;
        o *= 3u;
        sum[i] = 3u * sum[i] + fork_merge(e, o);
    }
    // the lanes b 3, b 27 and b 9, b 81
    const uint e5 = (hi & 0xFFu) * 0x001B0003u, o5 = 3u * e5;
    const uint e6 = (hi >> 8u)   * 0x001B0003u, o6 = 3u * e6;
    sum[5] = 3u * sum[5] + fork_merge(e5, o5);
    sum[6] = 3u * sum[6] + fork_merge(e6, o6);
    const uint t  = t3_h(qh, c) * ((c & 1u) != 0u ? 9u : 1u);
    const uint e7 = (o5 >> 16u) | (t << 16u);
    const uint o7 = (o6 >> 16u) | ((3u * t) << 16u);
    sum[7] = 3u * sum[7] + fork_merge(3u * e7, 3u * o7);
    sum[8] = 3u * sum[8] + fork_merge(e7, o7);
}
void t3_sums(const uint words[9], out uint sum[8]) {
    sum[0] = words[0];
    [[unroll]] for (uint i = 1; i < 5; ++i) {
        sum[i] = words[i] - 3u * words[i - 1];
    }
    // words - ((3 words) << 8)
    sum[5] = words[5] * 0xFFFFFD01u;
    sum[6] = words[6] * 0xFFFFFD01u;
    sum[7] = words[7] - 3u * words[8];
}

// U27_1, 27 levels: code = 9a + 3b + c - 13, the trits a, b, c of three parts P
#define QUANT_K_U27_1 128
struct block_u27_1
{
    uint32_t w[20]; // half d; qha[2]; qsa[24]; qsb[24]; qhb[2]; qhc[2]; qsc[24]
};
#define U27_1_QS(BLK, P, I) BLK.w[6u * (P) + (P) / 2u + 1u + (I)]
#define U27_1_HI(BLK, P, C) t3_hi(U27_1_QS(BLK, P, 4u + ((C) >> 1u)), C)
#define U27_1_QH(BLK, P) (BLK.w[(P) == 0u ? 0u : 13u] >> ((P) == 1u ? 0u : 16u))
#define U27_1_TRITS(BLK, P, J) \
    t3_trits(U27_1_QS(BLK, P, (J) >> 3u), U27_1_HI(BLK, P, (J) >> 3u), U27_1_QH(BLK, P), (J) >> 3u, (J) & 7u)
#define U27_1_SUM(BLK, J) (9u * U27_1_TRITS(BLK, 0u, J) + 3u * U27_1_TRITS(BLK, 1u, J) + U27_1_TRITS(BLK, 2u, J))
#define U27_1_CODES(BLK, J) fork_signed(U27_1_SUM(BLK, J), 13u)
#define U27_1_SCALE(BLK, J) unpackHalf2x16(BLK.w[0]).x
#define U27_1_SCALE_BITS(BLK) (BLK.w[0] & 0xFFFFu)
#define U27_1_OFFSET 13u
#define U27_1_SUMS(BLK, C, SUM) \
    if (FORK_DECODE == 0) { \
        SUM = FORK_ZERO_CHUNK; \
        [[unroll]] for (uint part = 0; part < 3; ++part) { \
            t3_add_chunk(SUM, U27_1_QS(BLK, part, C), U27_1_HI(BLK, part, C), U27_1_QH(BLK, part), C); \
        } \
    } else { \
        uint words[9] = FORK_ZERO_WORDS; \
        [[unroll]] for (uint part = 0; part < 3; ++part) { \
            t3_add_words(words, U27_1_QS(BLK, part, C), U27_1_HI(BLK, part, C), U27_1_QH(BLK, part), C); \
        } \
        t3_sums(words, SUM); \
    }
#define U27_1_UNPACK(BLK, C, Q) { uint sum[8]; U27_1_SUMS(BLK, C, sum) fork_signed_chunk(sum, U27_1_OFFSET, Q); }

// U81_1, 81 levels: code = 3 (9a + 3b + c) + e - 40, the trits a, b, c as in U27_1, e of a fourth part
#define QUANT_K_U81_1 128
struct block_u81_1
{
    uint32_t w[27]; // w[20] as in U27_1; qse[24]; qhe[2]; pad[2]
};
#define U81_1_HI(BLK, C) t3_hi(BLK.w[24u + ((C) >> 1u)], C)
#define U81_1_CODES(BLK, J) \
    fork_signed(3u * U27_1_SUM(BLK, J) + \
                t3_trits(BLK.w[20u + ((J) >> 3u)], U81_1_HI(BLK, (J) >> 3u), BLK.w[26], (J) >> 3u, (J) & 7u), 40u)
#define U81_1_SCALE(BLK, J) unpackHalf2x16(BLK.w[0]).x
#define U81_1_SCALE_BITS(BLK) (BLK.w[0] & 0xFFFFu)
#define U81_1_OFFSET 40u
#define U81_1_SUMS(BLK, C, SUM) \
    if (FORK_DECODE == 0) { \
        SUM = FORK_ZERO_CHUNK; \
        [[unroll]] for (uint part = 0; part < 3; ++part) { \
            t3_add_chunk(SUM, U27_1_QS(BLK, part, C), U27_1_HI(BLK, part, C), U27_1_QH(BLK, part), C); \
        } \
        t3_add_chunk(SUM, BLK.w[20u + (C)], U81_1_HI(BLK, C), BLK.w[26], C); \
    } else { \
        uint words[9] = FORK_ZERO_WORDS; \
        [[unroll]] for (uint part = 0; part < 3; ++part) { \
            t3_add_words(words, U27_1_QS(BLK, part, C), U27_1_HI(BLK, part, C), U27_1_QH(BLK, part), C); \
        } \
        t3_add_words(words, BLK.w[20u + (C)], U81_1_HI(BLK, C), BLK.w[26], C); \
        t3_sums(words, SUM); \
    }
#define U81_1_UNPACK(BLK, C, Q) { uint sum[8]; U81_1_SUMS(BLK, C, sum) fork_signed_chunk(sum, U81_1_OFFSET, Q); }

// T3_2, three levels: four sub-blocks S of 128 weights, each with a part and the scale D[k[S]]
#define QUANT_K_T3_2 512
struct block_t3_2
{
    uint32_t w[27]; // k[4]; qh[4][2]; qs[4][24]
};
// D[0] = 0, D[k] = 2^((k - 328) / 32). exp2 is within a few units in the last place of the decoder's table.
float t3_2_scale(const uint k) { return k == 0u ? 0.0f : exp2(float(k) / 32.0f - 10.25f); }
#define T3_2_QS(BLK, S, I) BLK.w[3u + 6u * (S) + (I)]
#define T3_2_HI(BLK, S, C) t3_hi(T3_2_QS(BLK, S, 4u + ((C) >> 1u)), C)
#define T3_2_QH(BLK, S) (BLK.w[1u + ((S) >> 1u)] >> (16u * ((S) & 1u)))
#define T3_2_CODES(BLK, J) \
    fork_signed(t3_trits(T3_2_QS(BLK, (J) >> 5u, ((J) >> 3u) & 3u), T3_2_HI(BLK, (J) >> 5u, ((J) >> 3u) & 3u), \
                         T3_2_QH(BLK, (J) >> 5u), ((J) >> 3u) & 3u, (J) & 7u), 1u)
#define T3_2_SCALE(BLK, J) t3_2_scale((BLK.w[0] >> (8u * ((J) >> 5u))) & 0xFFu)
#define T3_2_OFFSET 1u
#define T3_2_SUMS(BLK, C, SUM) \
    if (FORK_DECODE == 0) { \
        SUM = FORK_ZERO_CHUNK; \
        t3_add_chunk(SUM, T3_2_QS(BLK, (C) >> 2u, (C) & 3u), T3_2_HI(BLK, (C) >> 2u, (C) & 3u), \
                          T3_2_QH(BLK, (C) >> 2u), (C) & 3u); \
    } else { \
        uint words[9] = FORK_ZERO_WORDS; \
        t3_add_words(words, T3_2_QS(BLK, (C) >> 2u, (C) & 3u), T3_2_HI(BLK, (C) >> 2u, (C) & 3u), \
                            T3_2_QH(BLK, (C) >> 2u), (C) & 3u); \
        t3_sums(words, SUM); \
    }
#define T3_2_UNPACK(BLK, C, Q) { uint sum[8]; T3_2_SUMS(BLK, C, sum) fork_signed_chunk(sum, T3_2_OFFSET, Q); }

// T3_1, three levels: a part and a scale
#define QUANT_K_T3_1 128
struct block_t3_1
{
    uint32_t w[7]; // half d; qh[2]; qs[24]
};
#define T3_1_HI(BLK, C) t3_hi(BLK.w[5u + ((C) >> 1u)], C)
#define T3_1_CODES(BLK, J) \
    fork_signed(t3_trits(BLK.w[1u + ((J) >> 3u)], T3_1_HI(BLK, (J) >> 3u), BLK.w[0] >> 16u, (J) >> 3u, (J) & 7u), 1u)
#define T3_1_SCALE(BLK, J) unpackHalf2x16(BLK.w[0]).x
#define T3_1_OFFSET 1u
#define T3_1_SUMS(BLK, C, SUM) { \
    SUM = FORK_ZERO_CHUNK; \
    t3_add_chunk(SUM, BLK.w[1u + (C)], T3_1_HI(BLK, C), BLK.w[0] >> 16u, C); }
#define T3_1_UNPACK(BLK, C, Q) { uint sum[8]; T3_1_SUMS(BLK, C, sum) fork_signed_chunk(sum, T3_1_OFFSET, Q); }

// The 32-bit word at the 16-bit word I
#define FORK_U32(BLK, I) (uint(BLK.w[I]) | (uint(BLK.w[(I) + 1u]) << 16u))

// T3_3, three levels: a part and two scales, for the weights 0 .. 63 and 64 .. 127
#define QUANT_K_T3_3 128
struct block_t3_3
{
    uint16_t w[15]; // half d[2]; qh[2]; qs[24]
};
#define T3_3_LO(BLK, C) FORK_U32(BLK, 3u + 2u * (C))
#define T3_3_HI(BLK, C) uint(BLK.w[11u + (C)])
#define T3_3_CODES(BLK, J) \
    fork_signed(t3_trits(T3_3_LO(BLK, (J) >> 3u), T3_3_HI(BLK, (J) >> 3u), uint(BLK.w[2]), (J) >> 3u, (J) & 7u), 1u)
#define T3_3_SCALE(BLK, J) unpackHalf2x16(uint(BLK.w[(J) >> 4u])).x
#define T3_3_OFFSET 1u
#define T3_3_SUMS(BLK, C, SUM) { \
    SUM = FORK_ZERO_CHUNK; \
    t3_add_chunk(SUM, T3_3_LO(BLK, C), T3_3_HI(BLK, C), uint(BLK.w[2]), C); }
#define T3_3_UNPACK(BLK, C, Q) { uint sum[8]; T3_3_SUMS(BLK, C, sum) fork_signed_chunk(sum, T3_3_OFFSET, Q); }

// U9_1, nine levels: code = 3a + b - 4, the trits a, b of two parts P
#define QUANT_K_U9_1 128
struct block_u9_1
{
    uint16_t w[27]; // half d; qha[2]; qsa[24]; qsb[24]; qhb[2]
};
#define U9_1_LO(BLK, P, C) FORK_U32(BLK, 12u * (P) + 2u + 2u * (C))
#define U9_1_HI(BLK, P, C) uint(BLK.w[12u * (P) + 10u + (C)])
#define U9_1_QH(BLK, P) uint(BLK.w[(P) == 0u ? 1u : 26u])
#define U9_1_TRITS(BLK, P, J) \
    t3_trits(U9_1_LO(BLK, P, (J) >> 3u), U9_1_HI(BLK, P, (J) >> 3u), U9_1_QH(BLK, P), (J) >> 3u, (J) & 7u)
#define U9_1_CODES(BLK, J) fork_signed(3u * U9_1_TRITS(BLK, 0u, J) + U9_1_TRITS(BLK, 1u, J), 4u)
#define U9_1_SCALE(BLK, J) unpackHalf2x16(uint(BLK.w[0])).x
#define U9_1_OFFSET 4u
#define U9_1_SUMS(BLK, C, SUM) { \
    SUM = FORK_ZERO_CHUNK; \
    [[unroll]] for (uint part = 0; part < 2; ++part) { \
        t3_add_chunk(SUM, U9_1_LO(BLK, part, C), U9_1_HI(BLK, part, C), U9_1_QH(BLK, part), C); \
    } }
#define U9_1_UNPACK(BLK, C, Q) { uint sum[8]; U9_1_SUMS(BLK, C, sum) fork_signed_chunk(sum, U9_1_OFFSET, Q); }

// ---- base 5: P5_1, five levels. Chunk c has the words a = w[2c], b = w[2c + 1] and the bits 12c .. 12c + 11 of the field H =
// w[8], w[9]. The upper seven bits of a's bytes hold the ints 0, 1, 2 of the chunk, those of b's bytes the ints 3, 4, 5; the
// ints 6, 7 are in the five upper bits of four more bytes: a's bit 0, b's bit 0, three bits of H (lowest first).
#define QUANT_K_P5_1 128
struct block_p5_1
{
    uint32_t w[10]; // qs[38]; half d
};
// The bits of H for chunk c (the bits above the twelfth do not matter)
uint p5_1_h(const uint lo, const uint hi, const uint c) {
    const uint x = c < 2u ? lo : (lo >> 16u) | (hi << 16u);
    return x >> (12u * c - (c < 2u ? 0u : 16u));
}
// The bytes of the ints 6, 7
uint p5_1_pairs(const uint a, const uint b, const uint h) {
    const uint x = (h & 0x3Fu) | ((h & 0xFC0u) << 10u);
    return ((a & 0x01010101u) << 3u) | ((b & 0x01010101u) << 4u) | (((x | (x << 5u)) & 0x07070707u) << 5u);
}
// The digits of int i, a byte a lane
uint p5_1_digits(const uint a, const uint b, const uint h, const uint i) {
    const uint f = i < 3u ? a & 0xFEFEFEFEu : (i < 6u ? b & 0xFEFEFEFEu : p5_1_pairs(a, b, h));
    const uint n = i < 3u ? i : (i < 6u ? i - 3u : i - 6u);
    return fork_digits((fork_lanes(f) * ((0x190501u >> (8u * n)) & 0xFFu)) & 0x00FF00FFu, 5u);
}
#define P5_1_CODES(BLK, J) \
    fork_signed(p5_1_digits(BLK.w[2u * ((J) >> 3u)], BLK.w[2u * ((J) >> 3u) + 1u], \
                            p5_1_h(BLK.w[8], BLK.w[9], (J) >> 3u), (J) & 7u), 2u)
#define P5_1_SCALE(BLK, J) unpackHalf2x16(BLK.w[9]).y
#define P5_1_SCALE_BITS(BLK) (BLK.w[9] >> 16u)
void p5_1_sums(const uint a, const uint b, const uint h, out uint q[8]) {
    uvec2 x = fork_lanes(a & 0xFEFEFEFEu);
    uvec2 y = fork_lanes(b & 0xFEFEFEFEu);
    uvec2 z = fork_lanes(p5_1_pairs(a, b, h));
    if (FORK_DECODE == 0) {
        [[unroll]] for (uint i = 0; i < 3; ++i) {
            q[i]      = fork_digits(x, 5u);
            q[3u + i] = fork_digits(y, 5u);
            x = (x * 5u) & 0x00FF00FFu;
            y = (y * 5u) & 0x00FF00FFu;
        }
        q[6] = fork_digits(z, 5u);
        q[7] = fork_digits((z * 5u) & 0x00FF00FFu, 5u);
    } else {
        // as t3_add_words with base 5
        uint px = 0u, py = 0u;
        [[unroll]] for (uint i = 0; i < 3; ++i) {
            x *= 5u;
            y *= 5u;
            const uint nx = fork_merge(x.x, x.y);
            const uint ny = fork_merge(y.x, y.y);
            q[i]      = nx - 5u * px;
            q[3u + i] = ny - 5u * py;
            px = nx;
            py = ny;
        }
        z *= 5u;
        q[6] = fork_merge(z.x, z.y);
        z *= 5u;
        q[7] = fork_merge(z.x, z.y) - 5u * q[6];
    }
}
#define P5_1_OFFSET 2u
#define P5_1_SUMS(BLK, C, SUM) p5_1_sums(BLK.w[2u * (C)], BLK.w[2u * (C) + 1u], p5_1_h(BLK.w[8], BLK.w[9], C), SUM);
#define P5_1_UNPACK(BLK, C, Q) { uint sum[8]; P5_1_SUMS(BLK, C, sum) fork_signed_chunk(sum, P5_1_OFFSET, Q); }

// ---- base 5: P5_0, five levels. Byte k of a chunk's 11 bytes holds the digits of its weights 3k .. 3k + 2, so that four bytes
// are three ints. The two chunks begin at the bytes 2 and 13 of the block.
#define QUANT_K_P5_0 64
struct block_p5_0
{
    uint32_t w[6]; // half d; qs[2][11]
};
// The bytes 4g .. 4g + 3 of chunk c. g = 2 has three; the fourth, which belongs to no weight, is then any other of the block.
#define P5_0_BYTES(BLK, C, G) \
    ((BLK.w[3u * (C) + (G)] >> (16u - 8u * (C))) | (BLK.w[min(3u * (C) + (G) + 1u, 5u)] << (16u + 8u * (C))))
// x of int m of the three ints in the bytes b
uvec2 p5_0_lanes(const uint b, const uint m) {
    const uint b1 = (b >> 8u) & 0xFFu;
    const uint b2 = (b >> 16u) & 0xFFu;
    uvec2 x;
    if (m == 0u) {
        x = uvec2((b & 0xFFu) * 0x00190001u, (b & 0xFFu) * 5u + (b1 << 16u));
    } else if (m == 1u) {
        x = (b1 * 5u + (b2 << 16u)) * uvec2(1u, 5u);
    } else {
        x = uvec2(b2 * 25u + (b >> 24u) * 0x00050000u, (b >> 24u) * 0x00190001u);
    }
    return x & 0x00FF00FFu;
}
#define P5_0_CODES(BLK, J) \
    fork_signed(fork_digits(p5_0_lanes(P5_0_BYTES(BLK, (J) >> 3u, ((J) & 7u) / 3u), ((J) & 7u) % 3u), 5u), 2u)
#define P5_0_SCALE(BLK, J) unpackHalf2x16(BLK.w[0]).x
#define P5_0_OFFSET 2u
#define P5_0_SUMS(BLK, C, SUM) { \
    const uint bytes[3] = uint[3](P5_0_BYTES(BLK, C, 0u), P5_0_BYTES(BLK, C, 1u), P5_0_BYTES(BLK, C, 2u)); \
    [[unroll]] for (uint i = 0; i < 8; ++i) { \
        SUM[i] = fork_digits(p5_0_lanes(bytes[i / 3u], i % 3u), 5u); \
    } }
#define P5_0_UNPACK(BLK, C, Q) { uint sum[8]; P5_0_SUMS(BLK, C, sum) fork_signed_chunk(sum, P5_0_OFFSET, Q); }

// ---- 5-bit codes in groups: U27_1 and U27_2 as a repack buffer holds them (ggml-vulkan-repack.cpp), the codes + 13 (0..26) of
// 256 weights and their two scales. Weight 32c + 4i + k (chunk c: 0..7): the low 4 bits of its code at bit 8k + 4 (i % 2) of
// w[5c + i / 2], the fifth bit at bit 8k + i of w[5c + 4]. The scale of the weights 0..127 is the low half of w[40].
#define QUANT_K_U27_2 256
struct block_u27_2
{
    uint32_t w[41];
};
// The codes + 13 of int i, a byte a lane. lo: w[5c + i / 2]; hi: w[5c + 4].
uint u27_2_lanes(const uint lo, const uint hi, const uint i) {
    return ((lo >> (4u * (i & 1u))) & 0x0F0F0F0Fu) | ((i < 5u ? hi << (4u - i) : hi >> (i - 4u)) & 0x10101010u);
}
#define U27_2_CODES(BLK, J) \
    fork_signed(u27_2_lanes(BLK.w[5u * ((J) >> 3u) + (((J) & 7u) >> 1u)], BLK.w[5u * ((J) >> 3u) + 4u], (J) & 7u), 13u)
#define U27_2_SCALE(BLK, J) unpackHalf2x16(BLK.w[40])[(J) >> 5u]
#define U27_2_OFFSET 13u
#define U27_2_SUMS(BLK, C, SUM) { \
    const uint hi = BLK.w[5u * (C) + 4u]; \
    [[unroll]] for (uint i = 0; i < 8; ++i) { \
        SUM[i] = u27_2_lanes(BLK.w[5u * (C) + (i >> 1u)], hi, i); \
    } }
#define U27_2_UNPACK(BLK, C, Q) { uint sum[8]; U27_2_SUMS(BLK, C, sum) fork_signed_chunk(sum, U27_2_OFFSET, Q); }

// ---- the type of source 0 in a shader for one type
#if defined(DATA_A_P5_0)
#define QUANT_K QUANT_K_P5_0
#define A_TYPE block_p5_0
#define FORK_CODES(BLK, J) P5_0_CODES(BLK, J)
#define FORK_SCALE(BLK, J) P5_0_SCALE(BLK, J)
#define FORK_UNPACK(BLK, C, Q) P5_0_UNPACK(BLK, C, Q)
#elif defined(DATA_A_T3_1)
#define QUANT_K QUANT_K_T3_1
#define A_TYPE block_t3_1
#define FORK_CODES(BLK, J) T3_1_CODES(BLK, J)
#define FORK_SCALE(BLK, J) T3_1_SCALE(BLK, J)
#define FORK_UNPACK(BLK, C, Q) T3_1_UNPACK(BLK, C, Q)
#elif defined(DATA_A_U9_1)
#define QUANT_K QUANT_K_U9_1
#define A_TYPE block_u9_1
#define FORK_CODES(BLK, J) U9_1_CODES(BLK, J)
#define FORK_SCALE(BLK, J) U9_1_SCALE(BLK, J)
#define FORK_UNPACK(BLK, C, Q) U9_1_UNPACK(BLK, C, Q)
#elif defined(DATA_A_T3_3)
#define QUANT_K QUANT_K_T3_3
#define A_TYPE block_t3_3
#define FORK_CODES(BLK, J) T3_3_CODES(BLK, J)
#define FORK_SCALE(BLK, J) T3_3_SCALE(BLK, J)
#define FORK_UNPACK(BLK, C, Q) T3_3_UNPACK(BLK, C, Q)
#elif defined(DATA_A_P5_1)
#define QUANT_K QUANT_K_P5_1
#define A_TYPE block_p5_1
#define FORK_CODES(BLK, J) P5_1_CODES(BLK, J)
#define FORK_SCALE(BLK, J) P5_1_SCALE(BLK, J)
#define FORK_SCALE_BITS(BLK) P5_1_SCALE_BITS(BLK)
#define FORK_UNPACK(BLK, C, Q) P5_1_UNPACK(BLK, C, Q)
#elif defined(DATA_A_U27_2)
#define QUANT_K QUANT_K_U27_2
#define A_TYPE block_u27_2
#define FORK_CODES(BLK, J) U27_2_CODES(BLK, J)
#define FORK_SCALE(BLK, J) U27_2_SCALE(BLK, J)
#define FORK_UNPACK(BLK, C, Q) U27_2_UNPACK(BLK, C, Q)
#elif defined(DATA_A_U27_1)
#define QUANT_K QUANT_K_U27_1
#define A_TYPE block_u27_1
#define FORK_CODES(BLK, J) U27_1_CODES(BLK, J)
#define FORK_SCALE(BLK, J) U27_1_SCALE(BLK, J)
#define FORK_SCALE_BITS(BLK) U27_1_SCALE_BITS(BLK)
#define FORK_UNPACK(BLK, C, Q) U27_1_UNPACK(BLK, C, Q)
#elif defined(DATA_A_T3_2)
#define QUANT_K QUANT_K_T3_2
#define A_TYPE block_t3_2
#define FORK_CODES(BLK, J) T3_2_CODES(BLK, J)
#define FORK_SCALE(BLK, J) T3_2_SCALE(BLK, J)
#define FORK_UNPACK(BLK, C, Q) T3_2_UNPACK(BLK, C, Q)
#elif defined(DATA_A_U81_1)
#define QUANT_K QUANT_K_U81_1
#define A_TYPE block_u81_1
#define FORK_CODES(BLK, J) U81_1_CODES(BLK, J)
#define FORK_SCALE(BLK, J) U81_1_SCALE(BLK, J)
#define FORK_SCALE_BITS(BLK) U81_1_SCALE_BITS(BLK)
#define FORK_UNPACK(BLK, C, Q) U81_1_UNPACK(BLK, C, Q)
#endif
#if defined(FORK_CODES)
#define QUANT_R 1
#endif

#endif // the block types
#endif // !defined(FORK_TYPES_COMP)
