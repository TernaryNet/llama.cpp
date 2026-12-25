#if !defined(FORK_TYPES_COMP)
#define FORK_TYPES_COMP

// fork: the block types of this fork (layouts: ggml-common.h).
// The files fork_*.glsl are included without a condition and guard themselves: the build records the includes of one variant
// of a shader only, and would miss a change of a file that this variant does not include.
#if defined(MULMAT_QUANT) || defined(DATA_A_U27_1) || defined(DATA_A_U27_2)

// The trits of a 128-weight part, laid out as qs / qh of the 28-byte ternary type (id 63). Weight w = 32c + 4i + k (chunk
// c, int i, lane k): i <= 4: qs[4c + k], digit i; i = 5, 6: qs[16 + 2c + i - 5], digit k; i = 7: k = 0, 1:
// qs[16 + 2c + k], digit 4; k = 2, 3: qh[c / 2], digit 2 (c % 2) + k - 2. Digit j of a byte b: ((b 3^j) % 256) 3 / 256.

// One weight. The byte: 0..23 = qs, 24 and 25 = qh.
uint t3_byte_of(uint w) {
    const uint c = w >> 5u;
    const uint i = (w >> 2u) & 7u;
    const uint k = w & 3u;
    if (i <= 4u) {
        return 4u * c + k;
    }
    if (i <= 6u) {
        return 16u + 2u * c + i - 5u;
    }
    return k < 2u ? 16u + 2u * c + k : 24u + (c >> 1u);
}
// The digit in that byte; tq1_0_trit() reads it.
uint t3_digit_of(uint w) {
    const uint c = w >> 5u;
    const uint i = (w >> 2u) & 7u;
    const uint k = w & 3u;
    if (i <= 4u) {
        return i;
    }
    if (i <= 6u) {
        return k;
    }
    return k < 2u ? 4u : 2u * (c & 1u) + k - 2u;
}

// Four weights, the lanes 0..3 of an int. x: (b 3^j) % 256 of the lanes 0, 2 (x.x) and 1, 3 (x.y), 16 bits a lane.
// The digits, a byte a lane:
uint t3_digits(const uvec2 x) {
    const uvec2 y = x * 3u;
    return ((y.x >> 8u) & 0x00FF00FFu) | (y.y & 0xFF00FF00u);
}
// x of int i of chunk c. lo: qs[4c .. 4c + 3]; hi: qs[16 + 2c], qs[17 + 2c]; h: qh[c / 2].
uvec2 t3_lanes(const uint lo, const uint hi, const uint h, const uint c, const uint i) {
    uvec2 x;
    if (i < 5u) {
        const uint pow3 = i < 4u ? (0x1B090301u >> (8u * i)) & 0xFFu : 81u;
        x = (uvec2(lo, lo >> 8u) & 0x00FF00FFu) * pow3;
    } else if (i < 7u) {
        x = ((hi >> (8u * (i - 5u))) & 0xFFu) * uvec2(0x00090001u, 0x001B0003u);
    } else {
        const uint t = h * ((c & 1u) != 0u ? 9u : 1u);
        x = uvec2((hi & 0xFFu) * 81u | (t << 16u), (hi >> 8u) * 81u | ((3u * t) << 16u));
    }
    return x & 0x00FF00FFu;
}
// hi and h from the 32-bit word 4 + c / 2 of qs and the 16 bits of qh
uint t3_hi(const uint word, const uint c) { return (word >> (16u * (c & 1u))) & 0xFFFFu; }
uint t3_h(const uint qh, const uint c) { return (qh >> (8u * (c >> 1u))) & 0xFFu; }

// The signed bytes q - offset of unsigned bytes q < 128
int32_t t3_signed(const uint q, const uint offset) {
    return int32_t(((q | 0x80808080u) - offset * 0x01010101u) ^ 0x80808080u);
}

#define QUANT_K_U27_1 128

// 27 levels: code = 9a + 3b + c - 13, the trits a, b, c of three parts
struct block_u27_1
{
    float16_t d;
    uint8_t qha[2];
    uint8_t qsa[24];
    uint8_t qsb[24];
    uint8_t qhb[2];
    uint8_t qhc[2];
    uint8_t qsc[24];
};
struct block_u27_1_packed32
{
    uint32_t w[20];
};

// The code (-13..13) of weight W of the block BLK (a macro: the block is a buffer reference in some shaders).
#define U27_1_BYTE(BLK, P, B) uint((B) < 24u ? BLK.qs##P[(B)] : BLK.qh##P[(B) - 24u])
#define U27_1_CODE(BLK, W) \
    (int(9u * tq1_0_trit(U27_1_BYTE(BLK, a, t3_byte_of(W)), t3_digit_of(W)) + \
         3u * tq1_0_trit(U27_1_BYTE(BLK, b, t3_byte_of(W)), t3_digit_of(W)) + \
              tq1_0_trit(U27_1_BYTE(BLK, c, t3_byte_of(W)), t3_digit_of(W))) - 13)
// Word J (0..5) of qs and the 16 bits of qh of part P (0..2), from a block_u27_1_packed32
#define U27_1_QS(BLK, P, J) BLK.w[6u * (P) + (P) / 2u + 1u + (J)]
#define U27_1_QH(BLK, P) ((BLK.w[(P) == 0u ? 0u : 13u] >> ((P) == 1u ? 0u : 16u)) & 0xFFFFu)

#if defined(DATA_A_U27_1)
#define QUANT_K QUANT_K_U27_1
#define QUANT_R 1
#define A_TYPE block_u27_1
#define A_TYPE_PACKED32 block_u27_1_packed32
#define FORK_CODE(BLK, W) U27_1_CODE(BLK, W)
// for fork_unpack.glsl: a type of base-3 parts
#define FORK_PARTS 3
#define FORK_OFFSET 13
#define FORK_QS(IB, P, J) U27_1_QS(data_a_packed32[IB], P, J)
#define FORK_QH(IB, P) U27_1_QH(data_a_packed32[IB], P)
#define FORK_SCALE(IB, C) float(data_a[IB].d)
#endif

#define QUANT_K_U27_2 256

// 27 levels as a repack buffer holds them (ggml-vulkan-repack.cpp): the codes + 13 (0..26) of 256 weights and their two
// scales. Weight w = 32c + 4i + k (chunk c: 0..7): the low 4 bits of its code at bit 8k + 4 (i % 2) of w[5c + i / 2], the
// fifth bit at bit 8k + i of w[5c + 4]. d[0] is the scale of weights 0..127, d[1] of 128..255.
struct block_u27_2
{
    uint32_t w[40];
    float16_t d[2];
};

// The codes + 13 of four weights, a byte a lane. lo: w[5c + i / 2]; hi: w[5c + 4].
uint u27_2_lanes(const uint lo, const uint hi, const uint i) {
    return ((lo >> (4u * (i & 1u))) & 0x0F0F0F0Fu) | ((i < 5u ? hi << (4u - i) : hi >> (i - 4u)) & 0x10101010u);
}
// The signed codes of weights 4J .. 4J + 3 of the block BLK, a byte each.
#define U27_2_CODES(BLK, J) \
    t3_signed(u27_2_lanes(BLK.w[5u * ((J) >> 3u) + (((J) & 7u) >> 1u)], BLK.w[5u * ((J) >> 3u) + 4u], (J) & 7u), 13)

#if defined(DATA_A_U27_2)
#define QUANT_K QUANT_K_U27_2
#define QUANT_R 1
#define A_TYPE block_u27_2
#define FORK_CODE(BLK, W) int(unpack8(U27_2_CODES(BLK, (W) >> 2u))[(W) & 3u])
#define FORK_SCALE(IB, C) float(data_a[IB].d[(C) >> 2u])
#endif

#endif // the block types
#endif // !defined(FORK_TYPES_COMP)
