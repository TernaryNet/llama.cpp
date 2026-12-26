#if !defined(FORK_TYPES_COMP)
#define FORK_TYPES_COMP

// fork: the block types of this fork (layouts: ggml-common.h), read as 32-bit words, or as smaller words where the size of a
// block is no multiple of 4 bytes. Each type X has
//   block_X              the words w[] of a block, QUANT_K_X weights
//   X_CODES(BLK, J)      the signed codes of the weights 4J .. 4J + 3, a byte each
//   X_SCALE(BLK, J)      the scale of these weights
//   X_UNPACK(BLK, C, Q)  a statement: Q[0..7] = the codes of chunk C, the weights 32C .. 32C + 31; fewer operations a weight
//                        than X_CODES
// They are macros because BLK is a block in a buffer: a function would copy the block.
// A new type: its section below, its line in the list, its name in vulkan-shaders-gen.cpp (fork_type_names) and in
// ggml-vulkan.cpp (FOR_EACH_FORK_TYPE).
// This file is included without a condition and guards itself: the build records the includes of one variant of a shader only,
// and would miss a change of a file that this variant does not include.
#if defined(MULMAT_QUANT) || defined(FORK_TYPE)

// The list: X(TYPE, name, number in ggml.h, alignment of a block in bytes). The shaders for all types (MULMAT_QUANT) are made
// from it.
#define FOR_EACH_FORK_TYPE(X) \
    X(P5_0,  p5_0,  60u, 4) \
    X(T3_1,  t3_1,  63u, 4) \
    X(P5_1,  p5_1,  64u, 4) \
    X(U9_1,  u9_1,  65u, 2) \
    X(U27_1, u27_1, 66u, 4) \
    X(T3_2,  t3_2,  67u, 4) \
    X(U81_1, u81_1, 68u, 4) \
    X(T3_3,  t3_3,  69u, 2) \
    X(T3_4,  t3_4,  72u, 2) \
    X(U9_2,  u9_2,  73u, 2) \
    X(T3_6,  t3_6,  77u, 2) \
    X(U9_3,  u9_3,  78u, 1) \
    X(P5_2,  p5_2,  74u, 2) \
    X(P5_4,  p5_4,  79u, 4) \
    X(T3_7,  t3_7,  80u, 4)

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
#define U27_1_UNPACK(BLK, C, Q) { \
    uint sum[8] = FORK_ZERO_CHUNK; \
    [[unroll]] for (uint part = 0; part < 3; ++part) { \
        t3_add_chunk(sum, U27_1_QS(BLK, part, C), U27_1_HI(BLK, part, C), U27_1_QH(BLK, part), C); \
    } \
    fork_signed_chunk(sum, 13u, Q); }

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
#define U81_1_UNPACK(BLK, C, Q) { \
    uint sum[8] = FORK_ZERO_CHUNK; \
    [[unroll]] for (uint part = 0; part < 3; ++part) { \
        t3_add_chunk(sum, U27_1_QS(BLK, part, C), U27_1_HI(BLK, part, C), U27_1_QH(BLK, part), C); \
    } \
    t3_add_chunk(sum, BLK.w[20u + (C)], U81_1_HI(BLK, C), BLK.w[26], C); \
    fork_signed_chunk(sum, 40u, Q); }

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
#define T3_2_UNPACK(BLK, C, Q) { \
    uint sum[8] = FORK_ZERO_CHUNK; \
    t3_add_chunk(sum, T3_2_QS(BLK, (C) >> 2u, (C) & 3u), T3_2_HI(BLK, (C) >> 2u, (C) & 3u), T3_2_QH(BLK, (C) >> 2u), (C) & 3u); \
    fork_signed_chunk(sum, 1u, Q); }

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
#define T3_1_UNPACK(BLK, C, Q) { \
    uint sum[8] = FORK_ZERO_CHUNK; \
    t3_add_chunk(sum, BLK.w[1u + (C)], T3_1_HI(BLK, C), BLK.w[0] >> 16u, C); \
    fork_signed_chunk(sum, 1u, Q); }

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
#define T3_3_UNPACK(BLK, C, Q) { \
    uint sum[8] = FORK_ZERO_CHUNK; \
    t3_add_chunk(sum, T3_3_LO(BLK, C), T3_3_HI(BLK, C), uint(BLK.w[2]), C); \
    fork_signed_chunk(sum, 1u, Q); }

// T3_4, three levels: two sub-blocks S of 128 weights, each with a part and the scale D[k[S]], as T3_2
#define QUANT_K_T3_4 256
struct block_t3_4
{
    uint16_t w[27]; // k[2]; qh[2][2]; qs[2][24]
};
#define T3_4_LO(BLK, S, C) FORK_U32(BLK, 12u * (S) + 3u + 2u * (C))
#define T3_4_HI(BLK, S, C) uint(BLK.w[12u * (S) + 11u + (C)])
#define T3_4_QH(BLK, S) uint(BLK.w[1u + (S)])
#define T3_4_CODES(BLK, J) \
    fork_signed(t3_trits(T3_4_LO(BLK, (J) >> 5u, ((J) >> 3u) & 3u), T3_4_HI(BLK, (J) >> 5u, ((J) >> 3u) & 3u), \
                         T3_4_QH(BLK, (J) >> 5u), ((J) >> 3u) & 3u, (J) & 7u), 1u)
#define T3_4_SCALE(BLK, J) t3_2_scale((uint(BLK.w[0]) >> (8u * ((J) >> 5u))) & 0xFFu)
#define T3_4_UNPACK(BLK, C, Q) { \
    uint sum[8] = FORK_ZERO_CHUNK; \
    t3_add_chunk(sum, T3_4_LO(BLK, (C) >> 2u, (C) & 3u), T3_4_HI(BLK, (C) >> 2u, (C) & 3u), T3_4_QH(BLK, (C) >> 2u), (C) & 3u); \
    fork_signed_chunk(sum, 1u, Q); }

// T3_7, three levels: 20 chunks and ten scales, one for 64 weights. The chunks are those of a part, but for the weights 30, 31:
// in chunk c they are the digits 2c, 2c + 1 of the field qx, five a byte.
#define QUANT_K_T3_7 640
struct block_t3_7
{
    uint32_t w[37]; // half d[10]; the bytes qs[4c .. 4c + 3] of the chunks c; the bytes qs[16 + 2c], qs[17 + 2c]; qx[8]
};
// The trits of the weights 30, 31 in the lanes 2, 3. x0, x1: the words of qx
uint t3_7_last(const uint x0, const uint x1, const uint c) {
    uvec2 x;
    [[unroll]] for (uint i = 0; i < 2; ++i) {
        const uint n = 2u * c + i;
        const uint b = (13u * n) >> 6u; // n / 5
        const uint d = n - 5u * b;
        const uint pow3 = d < 4u ? (0x1B090301u >> (8u * d)) & 0xFFu : 81u;
        x[i] = (((b < 4u ? x0 : x1) >> (8u * (b & 3u))) & 0xFFu) * pow3;
    }
    return fork_digits((x << 16u) & 0x00FF0000u, 3u);
}
#define T3_7_LO(BLK, C) BLK.w[5u + (C)]
#define T3_7_HI(BLK, C) t3_hi(BLK.w[25u + ((C) >> 1u)], C)
// with 0 for the byte that the weights 30, 31 of a part have
#define T3_7_CODES(BLK, J) \
    fork_signed(t3_trits(T3_7_LO(BLK, (J) >> 3u), T3_7_HI(BLK, (J) >> 3u), 0u, 0u, (J) & 7u) + \
                (((J) & 7u) == 7u ? t3_7_last(BLK.w[35], BLK.w[36], (J) >> 3u) : 0u), 1u)
#define T3_7_SCALE(BLK, J) unpackHalf2x16(BLK.w[(J) >> 5u] >> ((J) & 16u)).x
#define T3_7_UNPACK(BLK, C, Q) { \
    uint sum[8] = FORK_ZERO_CHUNK; \
    t3_add_chunk(sum, T3_7_LO(BLK, C), T3_7_HI(BLK, C), 0u, 0u); \
    sum[7] += t3_7_last(BLK.w[35], BLK.w[36], C); \
    fork_signed_chunk(sum, 1u, Q); }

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
#define U9_1_UNPACK(BLK, C, Q) { \
    uint sum[8] = FORK_ZERO_CHUNK; \
    [[unroll]] for (uint part = 0; part < 2; ++part) { \
        t3_add_chunk(sum, U9_1_LO(BLK, part, C), U9_1_HI(BLK, part, C), U9_1_QH(BLK, part), C); \
    } \
    fork_signed_chunk(sum, 4u, Q); }

// U9_2, nine levels: two sub-blocks S of 128 weights, each with the parts P of a U9_1 block and the scale D[k[S]]
#define QUANT_K_U9_2 256
struct block_u9_2
{
    uint16_t w[53]; // k[2]; for each S: qha[2]; qsa[24]; qsb[24]; qhb[2]
};
#define U9_2_LO(BLK, S, P, C) FORK_U32(BLK, 26u * (S) + 12u * (P) + 2u + 2u * (C))
#define U9_2_HI(BLK, S, P, C) uint(BLK.w[26u * (S) + 12u * (P) + 10u + (C)])
#define U9_2_QH(BLK, S, P) uint(BLK.w[26u * (S) + ((P) == 0u ? 1u : 26u)])
#define U9_2_TRITS(BLK, P, J) \
    t3_trits(U9_2_LO(BLK, (J) >> 5u, P, ((J) >> 3u) & 3u), U9_2_HI(BLK, (J) >> 5u, P, ((J) >> 3u) & 3u), \
             U9_2_QH(BLK, (J) >> 5u, P), ((J) >> 3u) & 3u, (J) & 7u)
#define U9_2_CODES(BLK, J) fork_signed(3u * U9_2_TRITS(BLK, 0u, J) + U9_2_TRITS(BLK, 1u, J), 4u)
#define U9_2_SCALE(BLK, J) t3_2_scale((uint(BLK.w[0]) >> (8u * ((J) >> 5u))) & 0xFFu)
#define U9_2_UNPACK(BLK, C, Q) { \
    uint sum[8] = FORK_ZERO_CHUNK; \
    [[unroll]] for (uint part = 0; part < 2; ++part) { \
        t3_add_chunk(sum, U9_2_LO(BLK, (C) >> 2u, part, (C) & 3u), U9_2_HI(BLK, (C) >> 2u, part, (C) & 3u), \
                     U9_2_QH(BLK, (C) >> 2u, part), (C) & 3u); \
    } \
    fork_signed_chunk(sum, 4u, Q); }

// T3_6, three levels: the chunks 0 and 1 of a part, whose bytes 16.. follow the bytes 0 .. 7, and the scale D[k]
#define QUANT_K_T3_6 64
struct block_t3_6
{
    uint16_t w[7]; // k; qh; qs[12]
};
#define T3_6_LO(BLK, C) FORK_U32(BLK, 1u + 2u * (C))
#define T3_6_HI(BLK, C) uint(BLK.w[5u + (C)])
#define T3_6_QH(BLK) (uint(BLK.w[0]) >> 8u)
#define T3_6_CODES(BLK, J) \
    fork_signed(t3_trits(T3_6_LO(BLK, (J) >> 3u), T3_6_HI(BLK, (J) >> 3u), T3_6_QH(BLK), (J) >> 3u, (J) & 7u), 1u)
#define T3_6_SCALE(BLK, J) t3_2_scale(uint(BLK.w[0]) & 0xFFu)
#define T3_6_UNPACK(BLK, C, Q) { \
    uint sum[8] = FORK_ZERO_CHUNK; \
    t3_add_chunk(sum, T3_6_LO(BLK, C), T3_6_HI(BLK, C), T3_6_QH(BLK), C); \
    fork_signed_chunk(sum, 1u, Q); }

// U9_3, nine levels: code = 3a + b - 4, the trits a, b of two parts P as T3_6's, and the scale D[k]. The block has 27 bytes.
#define QUANT_K_U9_3 64
struct block_u9_3
{
    uint8_t w[27]; // k; qha; qsa[12]; qsb[12]; qhb
};
#define U9_3_U16(BLK, I) (uint(BLK.w[I]) | (uint(BLK.w[(I) + 1u]) << 8u))
#define U9_3_LO(BLK, P, C) \
    (U9_3_U16(BLK, 12u * (P) + 2u + 4u * (C)) | (U9_3_U16(BLK, 12u * (P) + 4u + 4u * (C)) << 16u))
#define U9_3_HI(BLK, P, C) U9_3_U16(BLK, 12u * (P) + 10u + 2u * (C))
#define U9_3_QH(BLK, P) uint(BLK.w[(P) == 0u ? 1u : 26u])
#define U9_3_TRITS(BLK, P, J) \
    t3_trits(U9_3_LO(BLK, P, (J) >> 3u), U9_3_HI(BLK, P, (J) >> 3u), U9_3_QH(BLK, P), (J) >> 3u, (J) & 7u)
#define U9_3_CODES(BLK, J) fork_signed(3u * U9_3_TRITS(BLK, 0u, J) + U9_3_TRITS(BLK, 1u, J), 4u)
#define U9_3_SCALE(BLK, J) t3_2_scale(uint(BLK.w[0]))
#define U9_3_UNPACK(BLK, C, Q) { \
    uint sum[8] = FORK_ZERO_CHUNK; \
    [[unroll]] for (uint part = 0; part < 2; ++part) { \
        t3_add_chunk(sum, U9_3_LO(BLK, part, C), U9_3_HI(BLK, part, C), U9_3_QH(BLK, part), C); \
    } \
    fork_signed_chunk(sum, 4u, Q); }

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
void p5_1_chunk(const uint a, const uint b, const uint h, out int32_t q[8]) {
    uvec2 x = fork_lanes(a & 0xFEFEFEFEu);
    uvec2 y = fork_lanes(b & 0xFEFEFEFEu);
    [[unroll]] for (uint i = 0; i < 3; ++i) {
        q[i]      = fork_signed(fork_digits(x, 5u), 2u);
        q[3u + i] = fork_signed(fork_digits(y, 5u), 2u);
        x = (x * 5u) & 0x00FF00FFu;
        y = (y * 5u) & 0x00FF00FFu;
    }
    const uvec2 z = fork_lanes(p5_1_pairs(a, b, h));
    q[6] = fork_signed(fork_digits(z, 5u), 2u);
    q[7] = fork_signed(fork_digits((z * 5u) & 0x00FF00FFu, 5u), 2u);
}
#define P5_1_UNPACK(BLK, C, Q) p5_1_chunk(BLK.w[2u * (C)], BLK.w[2u * (C) + 1u], p5_1_h(BLK.w[8], BLK.w[9], C), Q);

// P5_2, five levels: P5_1's words and field H, and two scales, for the weights 0 .. 63 and 64 .. 127
#define QUANT_K_P5_2 128
struct block_p5_2
{
    uint16_t w[21]; // qs[38]; half d[2]
};
#define P5_2_A(BLK, C) FORK_U32(BLK, 4u * (C))
#define P5_2_B(BLK, C) FORK_U32(BLK, 4u * (C) + 2u)
#define P5_2_H(BLK, C) (FORK_U32(BLK, 16u + ((3u * (C)) >> 2u)) >> ((12u * (C)) & 15u))
#define P5_2_CODES(BLK, J) \
    fork_signed(p5_1_digits(P5_2_A(BLK, (J) >> 3u), P5_2_B(BLK, (J) >> 3u), P5_2_H(BLK, (J) >> 3u), (J) & 7u), 2u)
#define P5_2_SCALE(BLK, J) unpackHalf2x16(uint(BLK.w[19u + ((J) >> 4u)])).x
#define P5_2_UNPACK(BLK, C, Q) p5_1_chunk(P5_2_A(BLK, C), P5_2_B(BLK, C), P5_2_H(BLK, C), Q);

// P5_4, five levels: 20 chunks and ten scales, one for 64 weights. The ints 0 .. 5 of a chunk are in two words a, b as P5_1's.
// The ints 6, 7 are in x = S | P << 14: six digits of the fraction S / 2^14, then two of P / 2^5. Bit k < 8 of x is bit 0 of
// byte k of a, b; the bits 8 .. 18 are the bits 11c .. 11c + 10 of the field qx.
#define QUANT_K_P5_4 640
struct block_p5_4
{
    uint32_t w[52]; // half d[10]; a, b of the chunks 0 .. 19; qx[28]
};
// h: the bits of qx (those above the eleventh do not matter)
uint p5_4_x(const uint a, const uint b, const uint h) {
    // the product collects bit 0 of the eight bytes in its upper byte
    return ((((a & 0x01010101u) | ((b & 0x01010101u) << 4u)) * 0x01020408u) >> 24u) | ((h & 0x7FFu) << 8u);
}
// The digits of int 6 or 7, a byte a lane
uint p5_4_last(const uint x, const uint i) {
    const uint s = x & 0x3FFFu;
    const uint p = (x >> 5u) & 0x3E00u; // P / 2^5 as a fraction of 2^14
    const uvec4 f = i == 6u ? s * uvec4(1u, 5u, 25u, 125u) : uvec4(s * 625u, s * 3125u, p, p * 5u);
    const uvec4 d = ((f & 0x3FFFu) * 5u) >> 14u;
    return d.x | (d.y << 8u) | (d.z << 16u) | (d.w << 24u);
}
uint p5_4_digits(const uint a, const uint b, const uint h, const uint i) {
    return i < 6u ? p5_1_digits(a, b, 0u, i) : p5_4_last(p5_4_x(a, b, h), i);
}
void p5_4_chunk(const uint a, const uint b, const uint h, out int32_t q[8]) {
    // its ints 6, 7 are not used
    p5_1_chunk(a, b, 0u, q);
    const uint x = p5_4_x(a, b, h);
    q[6] = fork_signed(p5_4_last(x, 6u), 2u);
    q[7] = fork_signed(p5_4_last(x, 7u), 2u);
}
#define P5_4_A(BLK, C) BLK.w[5u + 2u * (C)]
#define P5_4_B(BLK, C) BLK.w[6u + 2u * (C)]
#define P5_4_H(BLK, C) \
    ((BLK.w[45u + ((11u * (C)) >> 5u)] >> ((11u * (C)) & 31u)) | \
     ((BLK.w[min(46u + ((11u * (C)) >> 5u), 51u)] << 1u) << (31u - ((11u * (C)) & 31u))))
#define P5_4_CODES(BLK, J) \
    fork_signed(p5_4_digits(P5_4_A(BLK, (J) >> 3u), P5_4_B(BLK, (J) >> 3u), P5_4_H(BLK, (J) >> 3u), (J) & 7u), 2u)
#define P5_4_SCALE(BLK, J) unpackHalf2x16(BLK.w[(J) >> 5u] >> ((J) & 16u)).x
#define P5_4_UNPACK(BLK, C, Q) p5_4_chunk(P5_4_A(BLK, C), P5_4_B(BLK, C), P5_4_H(BLK, C), Q);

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
#define P5_0_UNPACK(BLK, C, Q) { \
    const uint bytes[3] = uint[3](P5_0_BYTES(BLK, C, 0u), P5_0_BYTES(BLK, C, 1u), P5_0_BYTES(BLK, C, 2u)); \
    [[unroll]] for (uint i = 0; i < 8; ++i) { \
        Q[i] = fork_signed(fork_digits(p5_0_lanes(bytes[i / 3u], i % 3u), 5u), 2u); \
    } }

// ---- the type of source 0 in a shader for one type: vulkan-shaders-gen defines FORK_TYPE as X, FORK_BLOCK as block_X
#if defined(FORK_TYPE)
#define FORK_JOIN_(A, B) A##B
#define FORK_JOIN(A, B) FORK_JOIN_(A, B)
#define QUANT_K FORK_JOIN(QUANT_K_, FORK_TYPE)
#define QUANT_R 1
#define A_TYPE FORK_BLOCK
#define FORK_CODES(BLK, J)     FORK_JOIN(FORK_TYPE, _CODES)(BLK, J)
#define FORK_SCALE(BLK, J)     FORK_JOIN(FORK_TYPE, _SCALE)(BLK, J)
#define FORK_UNPACK(BLK, C, Q) FORK_JOIN(FORK_TYPE, _UNPACK)(BLK, C, Q)
#endif

#endif // the block types
#endif // !defined(FORK_TYPES_COMP)
