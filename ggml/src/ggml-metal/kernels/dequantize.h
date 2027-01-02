#pragma once

#include "common.h"

#define GGML_COMMON_DECL_METAL
#define GGML_COMMON_IMPL_METAL
#if defined(GGML_METAL_EMBED_LIBRARY)
__embed_ggml-common.h__
#else
#include "ggml-common.h"
#endif

#define QK_NL 16 // shared by mul_mm and get_rows_q instantiations

// NOTE: this is not dequantizing - we are simply fitting the template
template <typename type4x4>
void dequantize_f32(device const float4x4 * src, short il, thread type4x4 & reg) {
    reg = (type4x4)(*src);
}

template <typename type4>
void dequantize_f32_t4(device const float4 * src, short il, thread type4 & reg) {
    reg = (type4)(*src);
}

template <typename type4x4>
void dequantize_f16(device const half4x4 * src, short il, thread type4x4 & reg) {
    reg = (type4x4)(*src);
}

template <typename type4>
void dequantize_f16_t4(device const half4 * src, short il, thread type4 & reg) {
    reg = (type4)(*(src));
}

#if defined(GGML_METAL_HAS_BF16)
template <typename type4x4>
void dequantize_bf16(device const bfloat4x4 * src, short il, thread type4x4 & reg) {
    reg = (type4x4)(*src);
}

template <typename type4>
void dequantize_bf16_t4(device const bfloat4 * src, short il, thread type4 & reg) {
    reg = (type4)(*(src));
}
#endif

#define QK_F8_E4M3 32
typedef struct {
    uint8_t qs[QK_F8_E4M3];
} block_f8_e4m3;

template <typename type4x4>
void dequantize_f8_e4m3(device const block_f8_e4m3 * xb, short il, thread type4x4 & reg) {
    device const uint8_t * q = xb->qs + 16*il;

    half4x4 reg_h;

    for (int i = 0; i < 4; ++i) {
        reg_h[i] = half4(
            f8_e4m3_to_fp16(q[4*i + 0]),
            f8_e4m3_to_fp16(q[4*i + 1]),
            f8_e4m3_to_fp16(q[4*i + 2]),
            f8_e4m3_to_fp16(q[4*i + 3]));
    }

    reg = (type4x4) reg_h;
}

template <typename type4>
void dequantize_f8_e4m3_t4(device const block_f8_e4m3 * xb, short il, thread type4 & reg) {
    device const uint8_t * q = xb->qs + 4*il;

    reg = (type4) half4(
        f8_e4m3_to_fp16(q[0]),
        f8_e4m3_to_fp16(q[1]),
        f8_e4m3_to_fp16(q[2]),
        f8_e4m3_to_fp16(q[3]));
}

template <typename type4x4>
void dequantize_q1_0(device const block_q1_0 * xb, short il, thread type4x4 & reg) {
    device const uint8_t * qs = xb->qs;
    const float d = xb->d;
    const float neg_d = -d;

    const int byte_offset = il * 2;  // il*16 bits = il*2 bytes
    const uint8_t b0 = qs[byte_offset];
    const uint8_t b1 = qs[byte_offset + 1];

    float4x4 reg_f;

    reg_f[0][0] = select(neg_d, d, bool(b0 & 0x01));
    reg_f[0][1] = select(neg_d, d, bool(b0 & 0x02));
    reg_f[0][2] = select(neg_d, d, bool(b0 & 0x04));
    reg_f[0][3] = select(neg_d, d, bool(b0 & 0x08));
    reg_f[1][0] = select(neg_d, d, bool(b0 & 0x10));
    reg_f[1][1] = select(neg_d, d, bool(b0 & 0x20));
    reg_f[1][2] = select(neg_d, d, bool(b0 & 0x40));
    reg_f[1][3] = select(neg_d, d, bool(b0 & 0x80));

    reg_f[2][0] = select(neg_d, d, bool(b1 & 0x01));
    reg_f[2][1] = select(neg_d, d, bool(b1 & 0x02));
    reg_f[2][2] = select(neg_d, d, bool(b1 & 0x04));
    reg_f[2][3] = select(neg_d, d, bool(b1 & 0x08));
    reg_f[3][0] = select(neg_d, d, bool(b1 & 0x10));
    reg_f[3][1] = select(neg_d, d, bool(b1 & 0x20));
    reg_f[3][2] = select(neg_d, d, bool(b1 & 0x40));
    reg_f[3][3] = select(neg_d, d, bool(b1 & 0x80));

    reg = (type4x4) reg_f;
}

template <typename type4>
void dequantize_q1_0_t4(device const block_q1_0 * xb, short il, thread type4 & reg) {
    const float d = xb->d;
    const float neg_d = -d;
    const int base = il * 4;
    const uint8_t byte = xb->qs[base / 8];
    const int s = base % 8;

    float4 reg_f;
    reg_f[0] = select(neg_d, d, bool((byte >> (s    )) & 1));
    reg_f[1] = select(neg_d, d, bool((byte >> (s + 1)) & 1));
    reg_f[2] = select(neg_d, d, bool((byte >> (s + 2)) & 1));
    reg_f[3] = select(neg_d, d, bool((byte >> (s + 3)) & 1));

    reg = (type4) reg_f;
}

template <typename type4x4>
void dequantize_q2_0(device const block_q2_0 * xb, short il, thread type4x4 & reg) {
    device const uint8_t * qs = xb->qs;
    const float d = xb->d;

    const int byte_offset = il * 4;  // il*16 elements = il*4 bytes (4 elements per byte)
    float4x4 reg_f;

    for (int i = 0; i < 4; i++) {
        const uint8_t b = qs[byte_offset + i];
        reg_f[i][0] = ((float)((b >> 0) & 3) - 1.0f) * d;
        reg_f[i][1] = ((float)((b >> 2) & 3) - 1.0f) * d;
        reg_f[i][2] = ((float)((b >> 4) & 3) - 1.0f) * d;
        reg_f[i][3] = ((float)((b >> 6) & 3) - 1.0f) * d;
    }

    reg = (type4x4) reg_f;
}

template <typename type4>
void dequantize_q2_0_t4(device const block_q2_0 * xb, short il, thread type4 & reg) {
    const float d = xb->d;
    const uint8_t b = xb->qs[il];

    float4 reg_f;
    reg_f[0] = ((float)((b >> 0) & 3) - 1.0f) * d;
    reg_f[1] = ((float)((b >> 2) & 3) - 1.0f) * d;
    reg_f[2] = ((float)((b >> 4) & 3) - 1.0f) * d;
    reg_f[3] = ((float)((b >> 6) & 3) - 1.0f) * d;

    reg = (type4) reg_f;
}

template <typename type4x4>
void dequantize_q4_0(device const block_q4_0 * xb, short il, thread type4x4 & reg) {
    device const uint16_t * qs = ((device const uint16_t *)xb + 1);
    const float d1 = il ? (xb->d / 16.h) : xb->d;
    const float d2 = d1 / 256.f;
    const float md = -8.h * xb->d;
    const ushort mask0 = il ? 0x00F0 : 0x000F;
    const ushort mask1 = mask0 << 8;

    float4x4 reg_f;

    for (int i = 0; i < 8; i++) {
        reg_f[i/2][2*(i%2) + 0] = d1 * (qs[i] & mask0) + md;
        reg_f[i/2][2*(i%2) + 1] = d2 * (qs[i] & mask1) + md;
    }

    reg = (type4x4) reg_f;
}

template <typename type4>
void dequantize_q4_0_t4(device const block_q4_0 * xb, short il, thread type4 & reg) {
    device const uint16_t * qs = ((device const uint16_t *)xb + 1);
    const float d1 = (il/4) ? (xb->d / 16.h) : xb->d;
    const float d2 = d1 / 256.f;
    const float md = -8.h * xb->d;
    const ushort mask0 = (il/4) ? 0x00F0 : 0x000F;
    const ushort mask1 = mask0 << 8;

    for (int i = 0; i < 2; i++) {
        reg[2*i + 0] = d1 * (qs[2*(il%4) + i] & mask0) + md;
        reg[2*i + 1] = d2 * (qs[2*(il%4) + i] & mask1) + md;
    }
}



template <typename type4x4>
void dequantize_q4_1(device const block_q4_1 * xb, short il, thread type4x4 & reg) {
    device const uint16_t * qs = ((device const uint16_t *)xb + 2);
    const float d1 = il ? (xb->d / 16.h) : xb->d;
    const float d2 = d1 / 256.f;
    const float  m = xb->m;
    const ushort mask0 = il ? 0x00F0 : 0x000F;
    const ushort mask1 = mask0 << 8;

    float4x4 reg_f;

    for (int i = 0; i < 8; i++) {
        reg_f[i/2][2*(i%2) + 0] = ((qs[i] & mask0) * d1) + m;
        reg_f[i/2][2*(i%2) + 1] = ((qs[i] & mask1) * d2) + m;
    }

    reg = (type4x4) reg_f;
}

template <typename type4>
void dequantize_q4_1_t4(device const block_q4_1 * xb, short il, thread type4 & reg) {
    device const uint16_t * qs = ((device const uint16_t *)xb + 2);
    const float d1 = (il/4) ? (xb->d / 16.h) : xb->d;
    const float d2 = d1 / 256.f;
    const float  m = xb->m;
    const ushort mask0 = (il/4) ? 0x00F0 : 0x000F;
    const ushort mask1 = mask0 << 8;

    for (int i = 0; i < 2; i++) {
        reg[2*i + 0] = d1 * (qs[2*(il%4) + i] & mask0) + m;
        reg[2*i + 1] = d2 * (qs[2*(il%4) + i] & mask1) + m;
    }
}

template <typename type4x4>
void dequantize_q5_0(device const block_q5_0 * xb, short il, thread type4x4 & reg) {
    device const uint16_t * qs = ((device const uint16_t *)xb + 3);
    const float d = xb->d;
    const float md = -16.h * xb->d;
    const ushort mask = il ? 0x00F0 : 0x000F;

    const uint32_t qh = *((device const uint32_t *)xb->qh);

    const int x_mv = il ? 4 : 0;

    const int gh_mv = il ? 12 : 0;
    const int gh_bk = il ?  0 : 4;

    float4x4 reg_f;

    for (int i = 0; i < 8; i++) {
        // extract the 5-th bits for x0 and x1
        const uint8_t xh_0 = ((qh >> (gh_mv + 2*i  )) << gh_bk) & 0x10;
        const uint8_t xh_1 = ((qh >> (gh_mv + 2*i+1)) << gh_bk) & 0x10;

        // combine the 4-bits from qs with the 5th bit
        const int32_t x0 = ((((qs[i]     ) & mask) >> x_mv) | xh_0);
        const int32_t x1 = ((((qs[i] >> 8) & mask) >> x_mv) | xh_1);

        reg_f[i/2][2*(i%2) + 0] = d * x0 + md;
        reg_f[i/2][2*(i%2) + 1] = d * x1 + md;
    }

    reg = (type4x4) reg_f;
}

template <typename type4>
void dequantize_q5_0_t4(device const block_q5_0 * xb, short il, thread type4 & reg) {
    device const uint16_t * qs = ((device const uint16_t *)xb + 3);
    const float d = xb->d;
    const float md = -16.h * xb->d;
    const ushort mask = (il/4) ? 0x00F0 : 0x000F;

    const uint32_t qh = *((device const uint32_t *)xb->qh);

    const int x_mv = (il/4) ? 4 : 0;

    const int gh_mv = (il/4) ? 12 : 0;
    const int gh_bk = (il/4) ?  0 : 4;

    for (int ii = 0; ii < 2; ii++) {
        int i = 2*(il%4) + ii;

        // extract the 5-th bits for x0 and x1
        const uint8_t xh_0 = ((qh >> (gh_mv + 2*i  )) << gh_bk) & 0x10;
        const uint8_t xh_1 = ((qh >> (gh_mv + 2*i+1)) << gh_bk) & 0x10;

        // combine the 4-bits from qs with the 5th bit
        const int32_t x0 = ((((qs[i]     ) & mask) >> x_mv) | xh_0);
        const int32_t x1 = ((((qs[i] >> 8) & mask) >> x_mv) | xh_1);

        reg[2*ii + 0] = d * x0 + md;
        reg[2*ii + 1] = d * x1 + md;
    }
}

template <typename type4x4>
void dequantize_q5_1(device const block_q5_1 * xb, short il, thread type4x4 & reg) {
    device const uint16_t * qs = ((device const uint16_t *)xb + 4);
    const float d = xb->d;
    const float m = xb->m;
    const ushort mask = il ? 0x00F0 : 0x000F;

    const uint32_t qh = *((device const uint32_t *)xb->qh);

    const int x_mv = il ? 4 : 0;

    const int gh_mv = il ? 12 : 0;
    const int gh_bk = il ?  0 : 4;

    float4x4 reg_f;

    for (int i = 0; i < 8; i++) {
        // extract the 5-th bits for x0 and x1
        const uint8_t xh_0 = ((qh >> (gh_mv + 2*i  )) << gh_bk) & 0x10;
        const uint8_t xh_1 = ((qh >> (gh_mv + 2*i+1)) << gh_bk) & 0x10;

        // combine the 4-bits from qs with the 5th bit
        const int32_t x0 = ((((qs[i]     ) & mask) >> x_mv) | xh_0);
        const int32_t x1 = ((((qs[i] >> 8) & mask) >> x_mv) | xh_1);

        reg_f[i/2][2*(i%2) + 0] = d * x0 + m;
        reg_f[i/2][2*(i%2) + 1] = d * x1 + m;
    }

    reg = (type4x4) reg_f;
}

template <typename type4>
void dequantize_q5_1_t4(device const block_q5_1 * xb, short il, thread type4 & reg) {
    device const uint16_t * qs = ((device const uint16_t *)xb + 4);
    const float d = xb->d;
    const float m = xb->m;
    const ushort mask = (il/4) ? 0x00F0 : 0x000F;

    const uint32_t qh = *((device const uint32_t *)xb->qh);

    const int x_mv = (il/4) ? 4 : 0;

    const int gh_mv = (il/4) ? 12 : 0;
    const int gh_bk = (il/4) ?  0 : 4;

    for (int ii = 0; ii < 2; ii++) {
        int i = 2*(il%4) + ii;

        // extract the 5-th bits for x0 and x1
        const uint8_t xh_0 = ((qh >> (gh_mv + 2*i  )) << gh_bk) & 0x10;
        const uint8_t xh_1 = ((qh >> (gh_mv + 2*i+1)) << gh_bk) & 0x10;

        // combine the 4-bits from qs with the 5th bit
        const int32_t x0 = ((((qs[i]     ) & mask) >> x_mv) | xh_0);
        const int32_t x1 = ((((qs[i] >> 8) & mask) >> x_mv) | xh_1);

        reg[2*ii + 0] = d * x0 + m;
        reg[2*ii + 1] = d * x1 + m;
    }
}

template <typename type4x4>
void dequantize_q8_0(device const block_q8_0 *xb, short il, thread type4x4 & reg) {
    device const packed_char4 * qs = (device const packed_char4 *) xb->qs;
    const float d = xb->d;

    float4x4 reg_f;

    for (int i = 0; i < 4; ++i) {
        reg_f[i] = float4(qs[4*il + i]) * d;
    }

    reg = (type4x4) reg_f;
}

template <typename type4>
void dequantize_q8_0_t4(device const block_q8_0 *xb, short il, thread type4 & reg) {
    device const packed_char4 * qs = (device const packed_char4 *) xb->qs;
    const float d = xb->d;

    reg = (type4) (float4(qs[il]) * d);
}

template <typename type4x4>
void dequantize_mxfp4(device const block_mxfp4 * xb, short il, thread type4x4 & reg) {
    device const uint8_t * q2 = (device const uint8_t *)xb->qs;

    const float d = e8m0_to_fp32(xb->e);
    const uint8_t shr = il >= 1 ? 4 : 0;

    float4x4 reg_f;

    for (int i = 0; i < 4; ++i) {
        reg_f[i][0] = d * kvalues_mxfp4_f[(q2[4*i + 0] >> shr) & 0x0F];
        reg_f[i][1] = d * kvalues_mxfp4_f[(q2[4*i + 1] >> shr) & 0x0F];
        reg_f[i][2] = d * kvalues_mxfp4_f[(q2[4*i + 2] >> shr) & 0x0F];
        reg_f[i][3] = d * kvalues_mxfp4_f[(q2[4*i + 3] >> shr) & 0x0F];
    }

    reg = (type4x4) reg_f;
}

template <typename type4>
void dequantize_mxfp4_t4(device const block_mxfp4 * xb, short il, thread type4 & reg) {
    device const uint8_t * q2 = (device const uint8_t *)xb->qs;

    const float d = e8m0_to_fp32(xb->e);
    const short il4 = il%4;

    const uint8_t shr = il >= 4 ? 4 : 0;

    reg[0] = d * kvalues_mxfp4_f[(q2[4*il4 + 0] >> shr) & 0x0F];
    reg[1] = d * kvalues_mxfp4_f[(q2[4*il4 + 1] >> shr) & 0x0F];
    reg[2] = d * kvalues_mxfp4_f[(q2[4*il4 + 2] >> shr) & 0x0F];
    reg[3] = d * kvalues_mxfp4_f[(q2[4*il4 + 3] >> shr) & 0x0F];
}

// NVFP4: 64 weights per block split into four 16-weight sub-blocks, each with its own UE4M3 scale.
// the 16 weights of a sub-block are the low nibbles of its 8 bytes followed by the high nibbles
template <typename type4x4>
void dequantize_nvfp4(device const block_nvfp4 * xb, short il, thread type4x4 & reg) {
    device const uint8_t * q = (device const uint8_t *)xb->qs + 8*il;

    const float d = ue4m3_to_fp32(xb->d[il]);

    float4x4 reg_f;

    for (int i = 0; i < 4; ++i) {
        device const uint8_t * qb = q + 4*(i % 2);
        const uint8_t shr = i < 2 ? 0 : 4;

        reg_f[i][0] = d * kvalues_mxfp4_f[(qb[0] >> shr) & 0x0F];
        reg_f[i][1] = d * kvalues_mxfp4_f[(qb[1] >> shr) & 0x0F];
        reg_f[i][2] = d * kvalues_mxfp4_f[(qb[2] >> shr) & 0x0F];
        reg_f[i][3] = d * kvalues_mxfp4_f[(qb[3] >> shr) & 0x0F];
    }

    reg = (type4x4) reg_f;
}

template <typename type4>
void dequantize_nvfp4_t4(device const block_nvfp4 * xb, short il, thread type4 & reg) {
    const short s   = il/4; // sub-block
    const short il4 = il%4; // 4-weight chunk within the sub-block

    device const uint8_t * q = (device const uint8_t *)xb->qs + 8*s + 4*(il4 % 2);

    const float d = ue4m3_to_fp32(xb->d[s]);
    const uint8_t shr = il4 >= 2 ? 4 : 0;

    reg[0] = d * kvalues_mxfp4_f[(q[0] >> shr) & 0x0F];
    reg[1] = d * kvalues_mxfp4_f[(q[1] >> shr) & 0x0F];
    reg[2] = d * kvalues_mxfp4_f[(q[2] >> shr) & 0x0F];
    reg[3] = d * kvalues_mxfp4_f[(q[3] >> shr) & 0x0F];
}

template <typename type4x4>
void dequantize_q2_K(device const block_q2_K *xb, short il, thread type4x4 & reg) {
    const float d = xb->d;
    const float min = xb->dmin;
    device const uint8_t * q = (device const uint8_t *)xb->qs;
    float dl, ml;
    uint8_t sc = xb->scales[il];

    q = q + 32*(il/8) + 16*(il&1);
    il = (il/2)%4;

    half  coef = il>1 ? (il>2 ? 1/64.h : 1/16.h) : (il>0 ? 1/4.h : 1.h);
    uchar mask = il>1 ? (il>2 ? 192    : 48)     : (il>0 ? 12    : 3);
    dl = d * (sc & 0xF) * coef, ml = min * (sc >> 4);
    for (int i = 0; i < 16; ++i) {
        reg[i/4][i%4] = (typename value_type<type4x4>::type) (dl * (q[i] & mask) - ml);
    }
}

template <typename type4x4>
void dequantize_q3_K(device const block_q3_K *xb, short il, thread type4x4 & reg) {
    const half d_all = xb->d;
    device const uint8_t * q = (device const uint8_t *)xb->qs;
    device const uint8_t * h = (device const uint8_t *)xb->hmask;
    device const int8_t * scales = (device const int8_t *)xb->scales;

    q = q + 32 * (il/8) + 16 * (il&1);
    h = h + 16 * (il&1);
    uint8_t m = 1 << (il/2);
    uint16_t kmask1 = (il/4)>1 ? ((il/4)>2 ? 192 : 48) : \
                                 ((il/4)>0 ? 12  : 3);
    uint16_t kmask2 = il/8 ? 0xF0 : 0x0F;
    uint16_t scale_2 = scales[il%8], scale_1 = scales[8 + il%4];
    int16_t  dl_int = (il/4)&1 ? (scale_2&kmask2) | ((scale_1&kmask1) << 2)
                               : (scale_2&kmask2) | ((scale_1&kmask1) << 4);
    float dl = il<8 ? d_all * (dl_int - 32.f) : d_all * (dl_int / 16.f - 32.f);
    const float ml = 4.f * dl;

    il = (il/2) & 3;
    const half    coef = il>1 ? (il>2 ? 1/64.h : 1/16.h) : (il>0 ? 1/4.h : 1.h);
    const uint8_t mask = il>1 ? (il>2 ? 192    : 48)     : (il>0 ? 12    : 3);
    dl *= coef;

    for (int i = 0; i < 16; ++i) {
        reg[i/4][i%4] = (typename value_type<type4x4>::type) (dl * (q[i] & mask) - (h[i] & m ? 0 : ml));
    }
}

static inline uchar2 get_scale_min_k4_just2(int j, int k, device const uchar * q) {
    return j < 4 ? uchar2{uchar(q[j+0+k] & 63), uchar(q[j+4+k] & 63)}
                 : uchar2{uchar((q[j+4+k] & 0xF) | ((q[j-4+k] & 0xc0) >> 2)), uchar((q[j+4+k] >> 4) | ((q[j-0+k] & 0xc0) >> 2))};
}

template <typename type4x4>
void dequantize_q4_K(device const block_q4_K * xb, short il, thread type4x4 & reg) {
    device const uchar * q = xb->qs;

    short is = (il/4) * 2;
    q = q + (il/4) * 32 + 16 * (il&1);
    il = il & 3;
    const uchar2 sc = get_scale_min_k4_just2(is, il/2, xb->scales);
    const float d   = il < 2 ? xb->d : xb->d / 16.h;
    const float min = xb->dmin;
    const float dl = d * sc[0];
    const float ml = min * sc[1];

    const ushort mask = il < 2 ? 0x0F : 0xF0;
    for (int i = 0; i < 16; ++i) {
        reg[i/4][i%4] = (typename value_type<type4x4>::type) (dl * (q[i] & mask) - ml);
    }
}

template <typename type4x4>
void dequantize_q5_K(device const block_q5_K *xb, short il, thread type4x4 & reg) {
    device const uint8_t * q  = xb->qs;
    device const uint8_t * qh = xb->qh;

    short is = (il/4) * 2;
    q  = q + 32 * (il/4) + 16 * (il&1);
    qh = qh + 16 * (il&1);
    uint8_t ul = 1 << (il/2);
    il = il & 3;
    const uchar2 sc = get_scale_min_k4_just2(is, il/2, xb->scales);
    const float d = il < 2 ? xb->d : xb->d / 16.f;
    const float min = xb->dmin;
    const float dl = d * sc[0];
    const float ml = min * sc[1];

    const ushort mask  = il<2 ? 0x0F : 0xF0;
    const float qh_val = il<2 ? 16.f : 256.f;
    for (int i = 0; i < 16; ++i) {
        reg[i/4][i%4] = (typename value_type<type4x4>::type) (dl * ((q[i] & mask) + (qh[i] & ul ? qh_val : 0)) - ml);
    }
}

template <typename type4x4>
void dequantize_q6_K(device const block_q6_K *xb, short il, thread type4x4 & reg) {
    const half d_all = xb->d;
    device const uint16_t * ql = (device const uint16_t *)xb->ql;
    device const uint16_t * qh = (device const uint16_t *)xb->qh;
    device const int8_t * scales = (device const int8_t *)xb->scales;

    ql = ql + 32*(il/8) + 16*((il/2)&1) + 8*(il&1);
    qh = qh + 16*(il/8) + 8*(il&1);
    float sc = scales[(il%2) + 2 * ((il/2))];
    il = (il/2) & 3;

    const uint32_t kmask1 = il>1 ? (il>2 ? 0xC0C0C0C0 : 0x30303030) : (il>0 ? 0x0C0C0C0C : 0x03030303);
    const uint32_t kmask2 = il>1 ? 0xF0F0F0F0                       : 0x0F0F0F0F;
    const float ml = d_all * sc * 32.f;
    const float dl0 = d_all * sc;
    const float dl1 = dl0 / 256.f;
    const float dl2 = dl0 / (256.f * 256.f);
    const float dl3 = dl0 / (256.f * 256.f * 256.f);
    const uint8_t shr_h = il>2 ? 2 : 0;
    const uint8_t shl_h = il>1 ? 0 : (il>0 ? 2 : 4);
    const uint8_t shr_l = il>1 ? 4 : 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t  low = (ql[2*i] | (uint32_t)(ql[2*i+1] << 16)) & kmask2;
        const uint32_t high = (qh[2*i] | (uint32_t)(qh[2*i+1] << 16)) & kmask1;
        const uint32_t q = ((high << shl_h) >> shr_h) | (low >> shr_l);
        reg[i][0] = (typename value_type<type4x4>::type) (dl0 *  ((half)(q & 0xFF))       - ml);
        reg[i][1] = (typename value_type<type4x4>::type) (dl1 * ((float)(q & 0xFF00))     - ml);
        reg[i][2] = (typename value_type<type4x4>::type) (dl2 * ((float)(q & 0xFF0000))   - ml);
        reg[i][3] = (typename value_type<type4x4>::type) (dl3 * ((float)(q & 0xFF000000)) - ml);
    }
}

template <typename type4x4>
void dequantize_iq2_xxs(device const block_iq2_xxs * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const float d = xb->d;
    const int ib32 = il/2;
    il = il%2;
    // il = 0 or 1. il = 0 processes the first 16 quants in a block of 32, il = 1 the second 16
    // each block of 32 needs 2 uint32_t's for the quants & scale, so 4 uint16_t's.
    device const uint16_t * q2 = xb->qs + 4*ib32;
    const uint32_t aux32_g = q2[0] | (q2[1] << 16);
    const uint32_t aux32_s = q2[2] | (q2[3] << 16);
    thread const uint8_t * aux8 = (thread const uint8_t *)&aux32_g;
    const float dl = d * (0.5f + (aux32_s >> 28)) * 0.25f;
    constant uint8_t * grid = (constant uint8_t *)(iq2xxs_grid + aux8[2*il+0]);
    uint8_t signs = ksigns_iq2xs[(aux32_s >> 14*il) & 127];
    for (int i = 0; i < 8; ++i) {
        reg[i/4][i%4] = (typename value_type<type4x4>::type) (dl * grid[i] * (signs & kmask_iq2xs[i] ? -1.f : 1.f));
    }
    grid = (constant uint8_t *)(iq2xxs_grid + aux8[2*il+1]);
    signs = ksigns_iq2xs[(aux32_s >> (14*il+7)) & 127];
    for (int i = 0; i < 8; ++i) {
        reg[2+i/4][i%4] = (typename value_type<type4x4>::type) (dl * grid[i] * (signs & kmask_iq2xs[i] ? -1.f : 1.f));
    }
}

template <typename type4x4>
void dequantize_iq2_xs(device const block_iq2_xs * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const float d = xb->d;
    const int ib32 = il/2;
    il = il%2;
    // il = 0 or 1. il = 0 processes the first 16 quants in a block of 32, il = 1 the second 16
    device const uint16_t * q2 = xb->qs + 4*ib32;
    const float dl = d * (0.5f + ((xb->scales[ib32] >> 4*il) & 0xf)) * 0.25f;
    constant uint8_t * grid = (constant uint8_t *)(iq2xs_grid + (q2[2*il+0] & 511));
    uint8_t signs = ksigns_iq2xs[q2[2*il+0] >> 9];
    for (int i = 0; i < 8; ++i) {
        reg[i/4][i%4] = (typename value_type<type4x4>::type) (dl * grid[i] * (signs & kmask_iq2xs[i] ? -1.f : 1.f));
    }
    grid = (constant uint8_t *)(iq2xs_grid + (q2[2*il+1] & 511));
    signs = ksigns_iq2xs[q2[2*il+1] >> 9];
    for (int i = 0; i < 8; ++i) {
        reg[2+i/4][i%4] = (typename value_type<type4x4>::type) (dl * grid[i] * (signs & kmask_iq2xs[i] ? -1.f : 1.f));
    }
}

template <typename type4x4>
void dequantize_iq3_xxs(device const block_iq3_xxs * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const float d = xb->d;
    const int ib32 = il/2;
    il = il%2;
    // il = 0 or 1. il = 0 processes the first 16 quants in a block of 32, il = 1 the second 16
    device const uint8_t * q3 = xb->qs + 8*ib32;
    device const uint16_t * gas = (device const uint16_t *)(xb->qs + QK_K/4) + 2*ib32;
    const uint32_t aux32 = gas[0] | (gas[1] << 16);
    const float dl = d * (0.5f + (aux32 >> 28)) * 0.5f;
    constant uint8_t * grid1 = (constant uint8_t *)(iq3xxs_grid + q3[4*il+0]);
    constant uint8_t * grid2 = (constant uint8_t *)(iq3xxs_grid + q3[4*il+1]);
    uint8_t signs = ksigns_iq2xs[(aux32 >> 14*il) & 127];
    for (int i = 0; i < 4; ++i) {
        reg[0][i] = (typename value_type<type4x4>::type) (dl * grid1[i] * (signs & kmask_iq2xs[i+0] ? -1.f : 1.f));
        reg[1][i] = (typename value_type<type4x4>::type) (dl * grid2[i] * (signs & kmask_iq2xs[i+4] ? -1.f : 1.f));
    }
    grid1 = (constant uint8_t *)(iq3xxs_grid + q3[4*il+2]);
    grid2 = (constant uint8_t *)(iq3xxs_grid + q3[4*il+3]);
    signs = ksigns_iq2xs[(aux32 >> (14*il+7)) & 127];
    for (int i = 0; i < 4; ++i) {
        reg[2][i] = (typename value_type<type4x4>::type) (dl * grid1[i] * (signs & kmask_iq2xs[i+0] ? -1.f : 1.f));
        reg[3][i] = (typename value_type<type4x4>::type) (dl * grid2[i] * (signs & kmask_iq2xs[i+4] ? -1.f : 1.f));
    }
}

template <typename type4x4>
void dequantize_iq3_s(device const block_iq3_s * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const float d = xb->d;
    const int ib32 = il/2;
    il = il%2;
    // il = 0 or 1. il = 0 processes the first 16 quants in a block of 32, il = 1 the second 16
    device const uint8_t * qs = xb->qs + 8*ib32;
    device const uint8_t * signs = xb->signs + 4*ib32 + 2*il;
    const uint8_t qh = xb->qh[ib32] >> 4*il;
    const float dl = d * (1 + 2*((xb->scales[ib32/2] >> 4*(ib32%2)) & 0xf));
    constant uint8_t * grid1 = (constant uint8_t *)(iq3s_grid + (qs[4*il+0] | ((qh << 8) & 256)));
    constant uint8_t * grid2 = (constant uint8_t *)(iq3s_grid + (qs[4*il+1] | ((qh << 7) & 256)));
    for (int i = 0; i < 4; ++i) {
        reg[0][i] = (typename value_type<type4x4>::type) (dl * grid1[i] * select(1, -1, signs[0] & kmask_iq2xs[i+0]));
        reg[1][i] = (typename value_type<type4x4>::type) (dl * grid2[i] * select(1, -1, signs[0] & kmask_iq2xs[i+4]));
    }
    grid1 = (constant uint8_t *)(iq3s_grid + (qs[4*il+2] | ((qh << 6) & 256)));
    grid2 = (constant uint8_t *)(iq3s_grid + (qs[4*il+3] | ((qh << 5) & 256)));
    for (int i = 0; i < 4; ++i) {
        reg[2][i] = (typename value_type<type4x4>::type) (dl * grid1[i] * select(1, -1, signs[1] & kmask_iq2xs[i+0]));
        reg[3][i] = (typename value_type<type4x4>::type) (dl * grid2[i] * select(1, -1, signs[1] & kmask_iq2xs[i+4]));
    }
}

template <typename type4x4>
void dequantize_iq2_s(device const block_iq2_s * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const float d = xb->d;
    const int ib32 = il/2;
    il = il%2;
    // il = 0 or 1. il = 0 processes the first 16 quants in a block of 32, il = 1 the second 16
    device const uint8_t * qs = xb->qs + 4*ib32 + 2*il;
    device const uint8_t * signs = qs + QK_K/8;
    const uint8_t qh = xb->qh[ib32] >> 4*il;
    const float dl = d * (0.5f + ((xb->scales[ib32] >> 4*il) & 0xf)) * 0.25f;
    constant uint8_t * grid1 = (constant uint8_t *)(iq2s_grid + (qs[0] | ((qh << 8) & 0x300)));
    constant uint8_t * grid2 = (constant uint8_t *)(iq2s_grid + (qs[1] | ((qh << 6) & 0x300)));
    for (int i = 0; i < 8; ++i) {
        reg[i/4+0][i%4] = (typename value_type<type4x4>::type) (dl * grid1[i] * select(1, -1, signs[0] & kmask_iq2xs[i]));
        reg[i/4+2][i%4] = (typename value_type<type4x4>::type) (dl * grid2[i] * select(1, -1, signs[1] & kmask_iq2xs[i]));
    }
}

template <typename type4x4>
void dequantize_iq1_s(device const block_iq1_s * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const int ib32 = il/2;
    il = il%2;
    const float d = xb->d;
    device const uint8_t  * qs = xb->qs + 4*ib32 + 2*il;
    device const uint16_t * qh = xb->qh;
    const float dl = d * (2*((qh[ib32] >> 12) & 7) + 1);
    const float ml = dl * (qh[ib32] & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA);
    const uint16_t h = qh[ib32] >> 6*il;
    constant uint8_t * grid1 = (constant uint8_t *)(iq1s_grid_gpu + (qs[0] | ((h << 8) & 0x700)));
    constant uint8_t * grid2 = (constant uint8_t *)(iq1s_grid_gpu + (qs[1] | ((h << 5) & 0x700)));
    for (int i = 0; i < 4; ++i) {
        reg[0][i] = (typename value_type<type4x4>::type) (dl * (grid1[i] & 0xf) + ml);
        reg[1][i] = (typename value_type<type4x4>::type) (dl * (grid1[i] >>  4) + ml);
        reg[2][i] = (typename value_type<type4x4>::type) (dl * (grid2[i] & 0xf) + ml);
        reg[3][i] = (typename value_type<type4x4>::type) (dl * (grid2[i] >>  4) + ml);
    }
}

template <typename type4x4>
void dequantize_iq1_m(device const block_iq1_m * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const int ib32 = il/2;
    il = il%2;
    device const uint16_t * sc = (device const uint16_t *)xb->scales;

    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const float d = scale.f16;

    device const uint8_t * qs = xb->qs + 4*ib32 + 2*il;
    device const uint8_t * qh = xb->qh + 2*ib32 + il;

    const float dl  = d * (2*((sc[ib32/2] >> (6*(ib32%2)+3*il)) & 7) + 1);
    const float ml1 = dl * (qh[0] & 0x08 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);
    const float ml2 = dl * (qh[0] & 0x80 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);
    constant uint8_t * grid1 = (constant uint8_t *)(iq1s_grid_gpu + (qs[0] | ((qh[0] << 8) & 0x700)));
    constant uint8_t * grid2 = (constant uint8_t *)(iq1s_grid_gpu + (qs[1] | ((qh[0] << 4) & 0x700)));
    for (int i = 0; i < 4; ++i) {
        reg[0][i] = (typename value_type<type4x4>::type) (dl * (grid1[i] & 0xf) + ml1);
        reg[1][i] = (typename value_type<type4x4>::type) (dl * (grid1[i] >>  4) + ml1);
        reg[2][i] = (typename value_type<type4x4>::type) (dl * (grid2[i] & 0xf) + ml2);
        reg[3][i] = (typename value_type<type4x4>::type) (dl * (grid2[i] >>  4) + ml2);
    }
}

template <typename type4x4>
void dequantize_iq4_nl(device const block_iq4_nl * xb, short il, thread type4x4 & reg) {
    device const uint16_t * q4 = (device const uint16_t *)xb->qs;
    const float d = xb->d;
    uint32_t aux32;
    thread const uint8_t * q8 = (thread const uint8_t *)&aux32;
    for (int i = 0; i < 4; ++i) {
        aux32 = ((q4[2*i] | (q4[2*i+1] << 16)) >> 4*il) & 0x0f0f0f0f;
        reg[i][0] = (typename value_type<type4x4>::type) (d * kvalues_iq4nl_f[q8[0]]);
        reg[i][1] = (typename value_type<type4x4>::type) (d * kvalues_iq4nl_f[q8[1]]);
        reg[i][2] = (typename value_type<type4x4>::type) (d * kvalues_iq4nl_f[q8[2]]);
        reg[i][3] = (typename value_type<type4x4>::type) (d * kvalues_iq4nl_f[q8[3]]);
    }
}

template <typename type4>
void dequantize_iq4_nl_t4(device const block_iq4_nl * xb, short il, thread type4 & reg) {
    device const uint16_t * q4 = (device const uint16_t *)xb->qs;
    const float d = xb->d;
    uint32_t aux32;
    thread const uint8_t * q8 = (thread const uint8_t *)&aux32;
    aux32 = ((q4[2*(il%4)] | (q4[2*(il%4)+1] << 16)) >> 4*(il/4)) & 0x0f0f0f0f;
    reg[0] = d * kvalues_iq4nl_f[q8[0]];
    reg[1] = d * kvalues_iq4nl_f[q8[1]];
    reg[2] = d * kvalues_iq4nl_f[q8[2]];
    reg[3] = d * kvalues_iq4nl_f[q8[3]];
}

template <typename type4x4>
void dequantize_iq4_xs(device const block_iq4_xs * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const int ib32 = il/2;
    il = il%2;
    // il = 0 or 1. il = 0 processes the first 16 quants in a block of 32, il = 1 the second 16
    device const uint32_t * q4 = (device const uint32_t *)xb->qs + 4*ib32;
    const int ls = ((xb->scales_l[ib32/2] >> 4*(ib32%2)) & 0xf) | (((xb->scales_h >> 2*ib32) & 3) << 4);
    const float d = (float)xb->d * (ls - 32);
    uint32_t aux32;
    thread const uint8_t * q8 = (thread const uint8_t *)&aux32;
    for (int i = 0; i < 4; ++i) {
        aux32 = (q4[i] >> 4*il) & 0x0f0f0f0f;
        reg[i][0] = (typename value_type<type4x4>::type) (d * kvalues_iq4nl_f[q8[0]]);
        reg[i][1] = (typename value_type<type4x4>::type) (d * kvalues_iq4nl_f[q8[1]]);
        reg[i][2] = (typename value_type<type4x4>::type) (d * kvalues_iq4nl_f[q8[2]]);
        reg[i][3] = (typename value_type<type4x4>::type) (d * kvalues_iq4nl_f[q8[3]]);
    }
}

template <typename type4x4>
void dequantize_tq1_0(device const block_tq1_0 * xb, short il, thread type4x4 & reg) {
    const float d = xb->d;
    const int pow3[5] = {1, 3, 9, 27, 81};
    float4x4 reg_f;
    const int base = il * 16;
    for (int k = 0; k < 16; k++) {
        const int r = base + k;
        int trit;
        if (r < 160) {
            const int n = r >> 5;   // group of 32 elements (0..4)
            const int j = r & 31;
            const uint8_t q = (uint8_t)((int) xb->qs[j] * pow3[n]);
            trit = (((int) q * 3) >> 8) - 1;
        } else if (r < 240) {
            const int s = r - 160;
            const int n = s >> 4;   // group of 16 elements (0..4)
            const int j = s & 15;
            const uint8_t q = (uint8_t)((int) xb->qs[32 + j] * pow3[n]);
            trit = (((int) q * 3) >> 8) - 1;
        } else {
            const int s = r - 240;
            const int n = s >> 2;   // group of 4 elements (0..3)
            const int j = s & 3;
            const uint8_t q = (uint8_t)((int) xb->qh[j] * pow3[n]);
            trit = (((int) q * 3) >> 8) - 1;
        }
        reg_f[k/4][k%4] = d * (float) trit;
    }
    reg = (type4x4) reg_f;
}

template <typename type4x4>
void dequantize_tq2_0(device const block_tq2_0 * xb, short il, thread type4x4 & reg) {
    device const uint8_t * qs = xb->qs;
    const float d = xb->d;

    float4x4 reg_f;

    // 2 bits per element, 4 elements per byte, 128 elements per 32-byte group
    const short base = il * 16;
    for (int k = 0; k < 16; k++) {
        const int i = base + k;
        const int byte = ((i >> 7) & 1) * 32 + (i & 31);
        const int l = (i >> 5) & 3;
        reg_f[k/4][k%4] = d * (float)(((qs[byte] >> (2*l)) & 3) - 1);
    }

    reg = (type4x4) reg_f;
}

// U27_1: the 16 trits (0..2) of half h (0, 1) of chunk c (0..3) of one part (qs: its 24 five-trit bytes, qh: its 2
// four-trit bytes), in weight order: lane k of t[i] is weight 32c + 16h + 4i + k of the part (see ggml-common.h).
// The state b * 3^j of a byte stays in a lane: a multiply by 3 leaves digit j in bits 8-9.
static inline float4 u27_1_trits(thread uint4 & m) {
    const uint4 p = m*3u;
    m = p & 255u;
    return float4(p >> 8);
}

static inline void u27_1_part_half(device const uint8_t * qs, device const uint8_t * qh, short c, short h, thread float4 * t) {
    device const uint8_t * w = qs + 4*c;
    uint4 m = uint4(w[0], w[1], w[2], w[3]);
    if (h == 0) {
        // weights 4i + k (i = 0..3): digit i of w[k]
        t[0] = u27_1_trits(m);
        t[1] = u27_1_trits(m);
        t[2] = u27_1_trits(m);
        t[3] = u27_1_trits(m);
    } else {
        // weights 16 + 4i + k: digit 4 of w[k] (i = 0), digit k of qs[16 + 2c] (i = 1) and of qs[17 + 2c] (i = 2),
        // digit 4 of qs[16 + 2c + k] (i = 3, k = 0, 1) and digit 2(c%2) + k - 2 of qh[c/2] (i = 3, k = 2, 3)
        const uint x0 = qs[16 + 2*c];
        const uint x1 = qs[17 + 2*c];
        const uint s  = qh[c/2];
        const uint ms = c%2 == 0 ? 1 : 9;

        uint4 m0 = (m*81u) & 255u;
        uint4 m1 = (uint4(x0)*uint4(1u, 3u, 9u, 27u)) & 255u;
        uint4 m2 = (uint4(x1)*uint4(1u, 3u, 9u, 27u)) & 255u;
        uint4 m3 = (uint4(x0, x1, s, s)*uint4(81u, 81u, ms, 3u*ms)) & 255u;

        t[0] = u27_1_trits(m0);
        t[1] = u27_1_trits(m1);
        t[2] = u27_1_trits(m2);
        t[3] = u27_1_trits(m3);
    }
}

template <typename type4x4>
void dequantize_u27_1(device const block_u27_1 * xb, short il, thread type4x4 & reg) {
    // il is 0...7 for QK_U27_1 = 128 => chunk of 32 is il/2, its first or second 16 weights il%2
    const short c = il/2;
    const short h = il%2;
    const float d = xb->d;

    float4 ta[4];
    float4 tb[4];
    float4 tc[4];
    u27_1_part_half(xb->qsa, xb->qha, c, h, ta);
    u27_1_part_half(xb->qsb, xb->qhb, c, h, tb);
    u27_1_part_half(xb->qsc, xb->qhc, c, h, tc);

    float4x4 reg_f;

    // the code -13..13 (exact in fp32) times d: one fp32 product, as dequantize_row_u27_1
    for (int i = 0; i < 4; i++) {
        reg_f[i] = (9.0f*ta[i] + 3.0f*tb[i] + tc[i] - 13.0f) * d;
    }

    reg = (type4x4) reg_f;
}

template <typename type4x4>
void dequantize_u27_2(device const block_u27_2 * xb, short il, thread type4x4 & reg) {
    // il is 0...7 for QK_U27_2 = 128 => chunk of 32 is il/2, its first or second 16 weights il%2
    const short c = il/2;
    const short h = il%2;
    const float d = xb->d;

    // the 160 bits of the chunk; float4 i of it (weights 4i..4i+3) is bits 20i..20i+19, four 5-bit fields
    device const ushort * q = xb->q + 10*c;

    const uint q0 = (uint) q[0] | ((uint) q[1] << 16);
    const uint q1 = (uint) q[2] | ((uint) q[3] << 16);
    const uint q2 = (uint) q[4] | ((uint) q[5] << 16);
    const uint q3 = (uint) q[6] | ((uint) q[7] << 16);
    const uint q4 = (uint) q[8] | ((uint) q[9] << 16);

    const uint4 s5 = uint4(0u, 5u, 10u, 15u);

    float4x4 reg_f;

    // the code -13..13 (exact in fp32) times d: one fp32 product, as dequantize_row_u27_2
    if (h == 0) {
        reg_f[0] = (float4((uint4(q0) >> s5) & 31u) - 13.0f) * d;
        reg_f[1] = (float4((uint4((q0 >> 20) | (q1 << 12)) >> s5) & 31u) - 13.0f) * d;
        reg_f[2] = (float4((uint4(q1 >> 8) >> s5) & 31u) - 13.0f) * d;
        reg_f[3] = (float4((uint4((q1 >> 28) | (q2 << 4)) >> s5) & 31u) - 13.0f) * d;
    } else {
        reg_f[0] = (float4((uint4((q2 >> 16) | (q3 << 16)) >> s5) & 31u) - 13.0f) * d;
        reg_f[1] = (float4((uint4(q3 >> 4) >> s5) & 31u) - 13.0f) * d;
        reg_f[2] = (float4((uint4((q3 >> 24) | (q4 << 8)) >> s5) & 31u) - 13.0f) * d;
        reg_f[3] = (float4((uint4(q4 >> 12) >> s5) & 31u) - 13.0f) * d;
    }

    reg = (type4x4) reg_f;
}

template <typename type4x4>
void dequantize_u81_1(device const block_u81_1 * xb, short il, thread type4x4 & reg) {
    // il is 0...7 for QK_U81_1 = 128 => chunk of 32 is il/2, its first or second 16 weights il%2
    const short c = il/2;
    const short h = il%2;
    const float d = xb->d;

    float4 ta[4];
    float4 tb[4];
    float4 tc[4];
    float4 te[4];
    u27_1_part_half(xb->qsa, xb->qha, c, h, ta);
    u27_1_part_half(xb->qsb, xb->qhb, c, h, tb);
    u27_1_part_half(xb->qsc, xb->qhc, c, h, tc);
    u27_1_part_half(xb->qse, xb->qhe, c, h, te);

    float4x4 reg_f;

    // the code -40..40 (exact in fp32) times d: one fp32 product, as dequantize_row_u81_1
    for (int i = 0; i < 4; i++) {
        reg_f[i] = (27.0f*ta[i] + 9.0f*tb[i] + 3.0f*tc[i] + te[i] - 40.0f) * d;
    }

    reg = (type4x4) reg_f;
}

template <typename type4x4>
void dequantize_t3_2(device const block_t3_2 * xb, short il, thread type4x4 & reg) {
    // il is 0...31 for QK_T3_2 = 512 => sub-block of 128 is il/8, chunk of 32 in it (il%8)/2, its first or second 16
    // weights il%2; a sub-block's trits are laid out as a part of U27_1 (see ggml-common.h)
    const short s = il/8;
    const short c = (il%8)/2;
    const short h = il%2;
    const float d = t3_2_grid[xb->k[s]];

    float4 t[4];
    u27_1_part_half(xb->qs[s], xb->qh[s], c, h, t);

    float4x4 reg_f;

    // the code -1..1 times D[k]: one fp32 product, as dequantize_row_t3_2
    for (int i = 0; i < 4; i++) {
        reg_f[i] = (t[i] - 1.0f) * d;
    }

    reg = (type4x4) reg_f;
}

template <typename type4x4>
void dequantize_p5_1(device const block_p5_1 * xb, short il, thread type4x4 & reg) {
    // il is 0...7 for QK_P5_1 = 128 => chunk of 32 is il/2, its first or second 16 weights il%2
    const short c = il/2;
    const short h = il%2;
    const float d = xb->d;

    // weight 32c + 4i + k (lane k) is digit i of byte k of word A (i = 0..2), digit i - 3 of byte k of word B
    // (i = 3..5) or digit i - 6 of the pair P_k (i = 6, 7), each digit u = code + 2 (see ggml-common.h)
    device const uint8_t * qa = xb->qs + 8*c;
    device const uint8_t * qb = xb->qs + 8*c + 4;

    // the fraction bytes of the four lanes; a multiply by 5 leaves the next digit in bits 8-10
    const uint4 a4 = uint4(qa[0], qa[1], qa[2], qa[3]);
    const uint4 b4 = uint4(qb[0], qb[1], qb[2], qb[3]);

    uint4 fa = a4 & 0xFEu;
    uint4 fb = b4 & 0xFEu;

    float4 u[4];
    if (h == 0) {
        // weights 4i + k: digits 0, 1, 2 of A_k (i = 0..2), digit 0 of B_k (i = 3)
        for (int i = 0; i < 3; i++) {
            const uint4 t = fa*5u;
            u[i] = float4(t >> 8);
            fa = t & 255u;
        }
        u[3] = float4((fb*5u) >> 8);
    } else {
        // weights 16 + 4i + k: digits 1, 2 of B_k (i = 0, 1), digits 0, 1 of P_k (i = 2, 3); P_k is bit 0 of A_k, bit 0
        // of B_k and, as bits 2..4, bits 12c + 3k .. 12c + 3k + 2 of the 48-bit little-endian field qs[32..37]
        const int  o  = 12*c;
        const uint hw = ((uint) xb->qs[32 + o/8] | ((uint) xb->qs[33 + o/8] << 8)) >> (o%8);

        uint4 fp = ((a4 & 1u) | ((b4 & 1u) << 1) | (((uint4(hw) >> uint4(0u, 3u, 6u, 9u)) & 7u) << 2)) << 3;

        fb = (fb*5u) & 255u;
        for (int i = 0; i < 2; i++) {
            const uint4 t = fb*5u;
            u[i] = float4(t >> 8);
            fb = t & 255u;
        }
        for (int i = 2; i < 4; i++) {
            const uint4 t = fp*5u;
            u[i] = float4(t >> 8);
            fp = t & 255u;
        }
    }

    float4x4 reg_f;

    // the code -2..2 times d: one fp32 product, as dequantize_row_p5_1
    for (int i = 0; i < 4; i++) {
        reg_f[i] = (u[i] - 2.0f) * d;
    }

    reg = (type4x4) reg_f;
}

template <typename type4x4>
void dequantize_u9_1(device const block_u9_1 * xb, short il, thread type4x4 & reg) {
    // il is 0...7 for QK_U9_1 = 128 => chunk of 32 is il/2, its first or second 16 weights il%2; the two parts are
    // laid out as those of U27_1 (see ggml-common.h)
    const short c = il/2;
    const short h = il%2;
    const float d = xb->d;

    float4 ta[4];
    float4 tb[4];
    u27_1_part_half(xb->qsa, xb->qha, c, h, ta);
    u27_1_part_half(xb->qsb, xb->qhb, c, h, tb);

    float4x4 reg_f;

    // the code -4..4 (exact in fp32) times d: one fp32 product, as dequantize_row_u9_1
    for (int i = 0; i < 4; i++) {
        reg_f[i] = (3.0f*ta[i] + tb[i] - 4.0f) * d;
    }

    reg = (type4x4) reg_f;
}

template <typename type4x4>
void dequantize_t3_1(device const block_t3_1 * xb, short il, thread type4x4 & reg) {
    // il is 0...7 for QK_T3_1 = 128 => chunk of 32 is il/2, its first or second 16 weights il%2; the trits are laid
    // out as a part of U27_1 (see ggml-common.h)
    const short c = il/2;
    const short h = il%2;
    const float d = xb->d;

    float4 t[4];
    u27_1_part_half(xb->qs, xb->qh, c, h, t);

    float4x4 reg_f;

    // the code -1..1 times d: one fp32 product, as dequantize_row_t3_1
    for (int i = 0; i < 4; i++) {
        reg_f[i] = (t[i] - 1.0f) * d;
    }

    reg = (type4x4) reg_f;
}

// The packed ternary and five-level types. A stored number b of K bits holds digits in base B = 3 or 5, the first the most significant: digit j
// is ((b B^j mod 2^K) B) >> K, and the codes are c_j = digit j - (B - 1)/2.
//
// The matrix kernels need the 16 codes of a type4x4 one by one; those of T3_4, U9_2, T3_7 and P5_4 take them from that rule. A mat-vec does not
// need them: with p_m = c_0 B^(m-1) + ... + c_(m-1), the first m codes as one number,
//     sum_j c_j y_j = sum_(m = 1..n) p_m (y_(m-1) - B y_m),   y_n = 0,
// where the brackets are the same for all rows of weights, and p_m is one rounding: the integer nearest to (b / 2^K - 1/2) B^m + 1/512,
// for every b of up to 8 bits. As the codes are centred, |p_m| of a byte is at most 121, and fp32 sums keep more than enough digits.

static inline float4 fork_v(uchar4 b) { return float4(b)*(1.0f/256.0f) - 0.5f; }

// the integer nearest to v pw + 1/512, for |v pw| < 511: the sum is exact, and an fp16 from 1024 to 2047 has no bits for a fraction, so that
// the conversion rounds
#define FORK_ROUND_FN(N) \
static inline float##N fork_round(float##N v, float##N pw) { \
    _Pragma("METAL fp math_mode(safe)") \
    return float##N(half##N(fma(v, pw, float##N(1536.0f + 1.0f/512.0f))) - 1536.0h); \
}
FORK_ROUND_FN(2)
FORK_ROUND_FN(4)
#undef FORK_ROUND_FN

// digit j of the four bytes whose b B^j mod 256 is m, and m for digit j + 1
template <short B>
static inline float4 fork_digit(thread ushort4 & m) {
    const ushort4 p = m*ushort4(B);
    m = p & ushort4(255);
    return float4(p >> ushort4(8));
}

// bytes at any address
static inline uchar4 fork_u8x4(device const uint8_t * p) { return uchar4(*(device const packed_uchar4 *) p); }
static inline uchar3 fork_u8x3(device const uint8_t * p) { return uchar3(*(device const packed_uchar3 *) p); }
static inline uchar2 fork_u8x2(device const uint8_t * p) { return uchar2(*(device const packed_uchar2 *) p); }

// a chunk of 32 weights in base 3, as T3_1 has them: weight 4i + k (i = 0..4) is digit i of byte w[k]; 20 + k and 24 + k are digit k of
// x[0] and x[1]; 28 and 29 digit 4 of x[0] and x[1]; 30 + k is digit j of a byte y[k], with s[k] = 3^j
struct fork_base3 {
    struct chunk {
        uchar4 w;
        uchar2 x;
        uchar2 y;
        float2 s;
    };

    // p_m of the chunk, one for each weight, and in p[8].xy the two before the weights 30 and 31
    static void prefixes(thread const chunk & b, thread float4 * p) {
        const float4 pw = float4(3.0f, 9.0f, 27.0f, 81.0f);
        const float4 w  = fork_v(b.w);
        const float4 v  = fork_v(uchar4(b.x, b.y));
        const float2 h  = v.zw*b.s;
        p[0]    = fork_round(w, float4(3.0f));
        p[1]    = fork_round(w, float4(9.0f));
        p[2]    = fork_round(w, float4(27.0f));
        p[3]    = fork_round(w, float4(81.0f));
        p[4]    = fork_round(w, float4(243.0f));
        p[5]    = fork_round(float4(v.x), pw);
        p[6]    = fork_round(float4(v.y), pw);
        p[7]    = fork_round(float4(v.xy, h), float4(243.0f, 243.0f, 3.0f, 3.0f));
        p[8]    = 0.0f;
        p[8].xy = fork_round(h, float2(1.0f));
    }

    // the brackets for the 32 values y
    static void inputs(thread const float4 * y, thread float4 * z) {
        z[0]    = y[0] - 3.0f*y[1];
        z[1]    = y[1] - 3.0f*y[2];
        z[2]    = y[2] - 3.0f*y[3];
        z[3]    = y[3] - 3.0f*y[4];
        z[4]    = y[4];
        z[5]    = y[5] - 3.0f*float4(y[5].yzw, y[7].x);
        z[6]    = y[6] - 3.0f*float4(y[6].yzw, y[7].y);
        z[7]    = y[7];
        z[8]    = 0.0f;
        z[8].xy = -3.0f*y[7].zw;
    }

    static float product(thread const float4 * p, thread const float4 * z) {
        float4 s = p[0]*z[0];
        FOR_UNROLL (short i = 1; i < 8; ++i) {
            s += p[i]*z[i];
        }
        s.xy += p[8].xy*z[8].xy;
        return s.x + s.y + s.z + s.w;
    }

    // the codes of the weights 16h .. 16h + 15
    static void codes(thread const chunk & b, short h, thread float4 * q) {
        const ushort4 w = ushort4(b.w);
        if (h == 0) {
            ushort4 m = w;
            FOR_UNROLL (short i = 0; i < 4; ++i) {
                q[i] = fork_digit<3>(m) - 1.0f;
            }
        } else {
            const ushort4 pw = ushort4(1, 3, 9, 27);
            ushort4 m0 = (w*ushort4(81)) & ushort4(255);
            ushort4 m1 = (ushort4(b.x.x)*pw) & ushort4(255);
            ushort4 m2 = (ushort4(b.x.y)*pw) & ushort4(255);
            ushort4 m3 = (ushort4(uchar4(b.x, b.y))*ushort4(float4(81.0f, 81.0f, b.s))) & ushort4(255);
            q[0] = fork_digit<3>(m0) - 1.0f;
            q[1] = fork_digit<3>(m1) - 1.0f;
            q[2] = fork_digit<3>(m2) - 1.0f;
            q[3] = fork_digit<3>(m3) - 1.0f;
        }
    }
};

// a chunk of a 128-weight ternary part: its bytes w, its bytes x, and the four-trit byte it shares with its neighbour, which holds the
// weights 30 and 31 as digits 0 and 1 of an even chunk (o = 0) and as digits 2 and 3 of an odd one
static inline fork_base3::chunk fork_part(device const uint8_t * w, device const uint8_t * x, uint8_t qh, short o) {
    fork_base3::chunk b;
    b.w = fork_u8x4(w);
    b.x = fork_u8x2(x);
    b.y = uchar2(qh);
    b.s = o == 0 ? float2(1.0f, 3.0f) : float2(9.0f, 27.0f);
    return b;
}

// the first 24 weights of a chunk in base 5 as P5_1 has them: weight 4i + k is digit i of byte a[k] (i = 0..2), digit i - 3 of b[k]
// (i = 3..5), bit 0 of the bytes apart
struct fork_base5_ab {
    static void prefixes(uchar4 a, uchar4 b, thread float4 * p) {
        const float4 va = fork_v(a & uchar4(0xFE));
        const float4 vb = fork_v(b & uchar4(0xFE));
        p[0] = fork_round(va, float4(5.0f));
        p[1] = fork_round(va, float4(25.0f));
        p[2] = fork_round(va, float4(125.0f));
        p[3] = fork_round(vb, float4(5.0f));
        p[4] = fork_round(vb, float4(25.0f));
        p[5] = fork_round(vb, float4(125.0f));
    }

    static void inputs(thread const float4 * y, thread float4 * z) {
        z[0] = y[0] - 5.0f*y[1];
        z[1] = y[1] - 5.0f*y[2];
        z[2] = y[2];
        z[3] = y[3] - 5.0f*y[4];
        z[4] = y[4] - 5.0f*y[5];
        z[5] = y[5];
    }

    static float product(thread const float4 * p, thread const float4 * z) {
        float4 s = p[0]*z[0];
        FOR_UNROLL (short i = 1; i < 8; ++i) {
            s += p[i]*z[i];
        }
        return s.x + s.y + s.z + s.w;
    }

    // the codes of the weights 0..15, or of 16..23
    static void codes(uchar4 a, uchar4 b, short h, thread float4 * q) {
        ushort4 ma = ushort4(a & uchar4(0xFE));
        ushort4 mb = ushort4(b & uchar4(0xFE));
        if (h == 0) {
            q[0] = fork_digit<5>(ma) - 2.0f;
            q[1] = fork_digit<5>(ma) - 2.0f;
            q[2] = fork_digit<5>(ma) - 2.0f;
            q[3] = fork_digit<5>(mb) - 2.0f;
        } else {
            mb = (mb*ushort4(5)) & ushort4(255);
            q[0] = fork_digit<5>(mb) - 2.0f;
            q[1] = fork_digit<5>(mb) - 2.0f;
        }
    }
};

// a chunk of 32 weights in base 5, as P5_1 has them: the weights 24 + k and 28 + k are the two digits of the five-bit number t[k]
struct fork_base5 {
    struct chunk {
        uchar4  a;
        uchar4  b;
        ushort4 t;
    };

    static void prefixes(thread const chunk & b, thread float4 * p) {
        fork_base5_ab::prefixes(b.a, b.b, p);
        const float4 vt = float4(b.t)*(1.0f/32.0f) - 0.5f;
        p[6] = fork_round(vt, float4(5.0f));
        p[7] = fork_round(vt, float4(25.0f));
        p[8] = 0.0f;
    }

    static void inputs(thread const float4 * y, thread float4 * z) {
        fork_base5_ab::inputs(y, z);
        z[6] = y[6] - 5.0f*y[7];
        z[7] = y[7];
        z[8] = 0.0f;
    }

    static float product(thread const float4 * p, thread const float4 * z) {
        return fork_base5_ab::product(p, z);
    }
};

// P5_1's code bytes: a and b are the chunk's bytes 0..3 and 4..7, and the pair t[k] is bit 0 of byte k, bit 0 of byte 4 + k, and the bits
// 12c + 3k .. 12c + 3k + 2 of the 48-bit field in qs[32..37] (lowest first)
static inline fork_base5::chunk fork_p5_1_chunk(device const uint8_t * qs, short c) {
    fork_base5::chunk b;
    b.a = fork_u8x4(qs + 8*c);
    b.b = fork_u8x4(qs + 8*c + 4);
    const short  o  = 12*c;
    const uchar2 h  = fork_u8x2(qs + 32 + o/8);
    const uint   hw = ((uint) h.x | ((uint) h.y << 8)) >> (o%8);
    // three bits at 3k, moved to the bits 2..4
    b.t = (ushort4(hw << 2, hw >> 1, hw >> 4, hw >> 7) & ushort4(28)) | ushort4(b.a & uchar4(1)) | (ushort4(b.b & uchar4(1)) << 1);
    return b;
}

// a chunk of 32 weights of a type Q: its codes are sums of Q::parts parts, each three times the next
template <typename Q>
static inline void fork_prefixes(device const typename Q::block * xb, short c, thread float4 * p) {
    Q::layout::prefixes(Q::load(xb, c, 0), p);
    FOR_UNROLL (short i = 1; i < Q::parts; ++i) {
        float4 r[9];
        Q::layout::prefixes(Q::load(xb, c, i), r);
        FOR_UNROLL (short j = 0; j < 9; ++j) {
            p[j] = 3.0f*p[j] + r[j];
        }
    }
}

template <typename Q, typename type4x4>
static inline void fork_dequantize(device const typename Q::block * xb, short il, thread type4x4 & reg) {
    // il counts groups of 16 weights
    const short c = il/2;
    const short h = il%2;

    float4 q[4];
    Q::layout::codes(Q::load(xb, c, 0), h, q);
    FOR_UNROLL (short i = 1; i < Q::parts; ++i) {
        float4 r[4];
        Q::layout::codes(Q::load(xb, c, i), h, r);
        FOR_UNROLL (short j = 0; j < 4; ++j) {
            q[j] = 3.0f*q[j] + r[j];
        }
    }

    const float d = Q::scale(xb, c);

    float4x4 reg_f;
    // the codes are exact, times d: one fp32 product, as the CPU's dequantize_row
    FOR_UNROLL (short j = 0; j < 4; ++j) {
        reg_f[j] = q[j]*d;
    }

    reg = (type4x4) reg_f;
}

struct fork_t3_4 {
    typedef block_t3_4 block;
    typedef fork_base3 layout;
    enum { chunks = QK_T3_4/32, parts = 1 };
    static float scale(device const block * xb, short c) { return t3_2_grid[xb->k[c/4]]; }
    static fork_base3::chunk load(device const block * xb, short c, short) {
        const short s = c/4;
        const short e = c%4;
        return fork_part(xb->qs[s] + 4*e, xb->qs[s] + 16 + 2*e, xb->qh[s][e/2], e%2);
    }
};

struct fork_t3_1 {
    typedef block_t3_1 block;
    typedef fork_base3 layout;
    enum { chunks = QK_T3_1/32, parts = 1 };
    static float scale(device const block * xb, short) { return xb->d; }
    static fork_base3::chunk load(device const block * xb, short c, short) {
        return fork_part(xb->qs + 4*c, xb->qs + 16 + 2*c, xb->qh[c/2], c%2);
    }
};

struct fork_t3_2 {
    typedef block_t3_2 block;
    typedef fork_base3 layout;
    enum { chunks = QK_T3_2/32, parts = 1 };
    static float scale(device const block * xb, short c) { return t3_2_grid[xb->k[c/4]]; }
    static fork_base3::chunk load(device const block * xb, short c, short) {
        const short s = c/4;
        const short e = c%4;
        return fork_part(xb->qs[s] + 4*e, xb->qs[s] + 16 + 2*e, xb->qh[s][e/2], e%2);
    }
};

struct fork_p5_1 {
    typedef block_p5_1 block;
    typedef fork_base5 layout;
    enum { chunks = QK_P5_1/32, parts = 1 };
    static float scale(device const block * xb, short) { return xb->d; }
    static fork_base5::chunk load(device const block * xb, short c, short) { return fork_p5_1_chunk(xb->qs, c); }
};

struct fork_u9_1 {
    typedef block_u9_1 block;
    typedef fork_base3 layout;
    enum { chunks = QK_U9_1/32, parts = 2 };
    static float scale(device const block * xb, short) { return xb->d; }
    static fork_base3::chunk load(device const block * xb, short c, short part) {
        return part == 0 ? fork_part(xb->qsa + 4*c, xb->qsa + 16 + 2*c, xb->qha[c/2], c%2) :
                           fork_part(xb->qsb + 4*c, xb->qsb + 16 + 2*c, xb->qhb[c/2], c%2);
    }
};

struct fork_u27_1 {
    typedef block_u27_1 block;
    typedef fork_base3 layout;
    enum { chunks = QK_U27_1/32, parts = 3 };
    static float scale(device const block * xb, short) { return xb->d; }
    static fork_base3::chunk load(device const block * xb, short c, short part) {
        return part == 0 ? fork_part(xb->qsa + 4*c, xb->qsa + 16 + 2*c, xb->qha[c/2], c%2) :
               part == 1 ? fork_part(xb->qsb + 4*c, xb->qsb + 16 + 2*c, xb->qhb[c/2], c%2) :
                           fork_part(xb->qsc + 4*c, xb->qsc + 16 + 2*c, xb->qhc[c/2], c%2);
    }
};

struct fork_u81_1 {
    typedef block_u81_1 block;
    typedef fork_base3 layout;
    enum { chunks = QK_U81_1/32, parts = 4 };
    static float scale(device const block * xb, short) { return xb->d; }
    static fork_base3::chunk load(device const block * xb, short c, short part) {
        return part == 0 ? fork_part(xb->qsa + 4*c, xb->qsa + 16 + 2*c, xb->qha[c/2], c%2) :
               part == 1 ? fork_part(xb->qsb + 4*c, xb->qsb + 16 + 2*c, xb->qhb[c/2], c%2) :
               part == 2 ? fork_part(xb->qsc + 4*c, xb->qsc + 16 + 2*c, xb->qhc[c/2], c%2) :
                           fork_part(xb->qse + 4*c, xb->qse + 16 + 2*c, xb->qhe[c/2], c%2);
    }
};

struct fork_u9_2 {
    typedef block_u9_2 block;
    typedef fork_base3 layout;
    enum { chunks = QK_U9_2/32, parts = 2 };
    static float scale(device const block * xb, short c) { return t3_2_grid[xb->k[c/4]]; }
    static fork_base3::chunk load(device const block * xb, short c, short part) {
        device const block_u9_2_sub * s = xb->s + c/4;
        const short e = c%4;
        return part == 0 ? fork_part(s->qsa + 4*e, s->qsa + 16 + 2*e, s->qha[e/2], e%2) :
                           fork_part(s->qsb + 4*e, s->qsb + 16 + 2*e, s->qhb[e/2], e%2);
    }
};

constexpr constant static float fork_pow3[5] = { 1.0f, 3.0f, 9.0f, 27.0f, 81.0f };

struct fork_t3_7 {
    typedef block_t3_7 block;
    typedef fork_base3 layout;
    enum { chunks = QK_T3_7/32, parts = 1 };
    static float scale(device const block * xb, short c) { return xb->d[c/2]; }
    static fork_base3::chunk load(device const block * xb, short c, short) {
        // the weights 30 and 31 are the digits n % 5 of the bytes n / 5 of qx, n = 2c, 2c + 1
        const short2 n = short2(2*c, 2*c + 1);
        const short2 k = n/short2(5);
        const short2 j = n - short2(5)*k;

        fork_base3::chunk b;
        b.w = fork_u8x4(xb->qq + 4*c);
        b.x = fork_u8x2(xb->qp + 2*c);
        b.y = uchar2(xb->qx[k.x], xb->qx[k.y]);
        b.s = float2(fork_pow3[j.x], fork_pow3[j.y]);
        return b;
    }
};

// P5_4's chunk: the weights 24..29 are the six digits of the 14-bit number s, 30 and 31 the two of the five-bit number t
struct fork_base5_six {
    struct chunk {
        uchar4 a;
        uchar4 b;
        uint   s;
        uint   t;
    };

    static void prefixes(thread const chunk & b, thread float4 * p) {
        fork_base5_ab::prefixes(b.a, b.b, p);
        // of s: p_6 by an integer multiplication, and p_m the integer nearest to p_6 / 5^(6 - m)
        const float p6 = (float) ((b.s*15625u) >> 14) - 7812.0f;
        const float v  = (float) b.t*(1.0f/32.0f) - 0.5f;
        p[6] = rint(p6*float4(1.0f/3125.0f, 1.0f/625.0f, 1.0f/125.0f, 1.0f/25.0f));
        p[7] = float4(rint(p6*(1.0f/5.0f)), p6, fork_round(float2(v), float2(5.0f, 25.0f)));
        p[8] = 0.0f;
    }

    static void inputs(thread const float4 * y, thread float4 * z) {
        fork_base5_ab::inputs(y, z);
        z[6] = y[6] - 5.0f*float4(y[6].yzw, y[7].x);
        z[7] = float4(y[7].x - 5.0f*y[7].y, y[7].y, y[7].z - 5.0f*y[7].w, y[7].w);
        z[8] = 0.0f;
    }

    static float product(thread const float4 * p, thread const float4 * z) {
        return fork_base5_ab::product(p, z);
    }

    static void codes(thread const chunk & b, short h, thread float4 * q) {
        fork_base5_ab::codes(b.a, b.b, h, q);
        if (h != 0) {
            const float  p6 = (float) ((b.s*15625u) >> 14) - 7812.0f;
            const float  p5 = rint(p6*(1.0f/5.0f));
            const float4 r  = rint(p6*float4(1.0f/3125.0f, 1.0f/625.0f, 1.0f/125.0f, 1.0f/25.0f));
            const float2 u  = float2((ushort2(b.t << 3, (b.t*40u) & 255u)*ushort2(5)) >> ushort2(8)) - 2.0f;
            q[2] = r - 5.0f*float4(0.0f, r.xyz);
            q[3] = float4(p5 - 5.0f*r.w, p6 - 5.0f*p5, u);
        }
    }
};

struct fork_p5_4 {
    typedef block_p5_4 block;
    typedef fork_base5_six layout;
    enum { chunks = QK_P5_4/32, parts = 1 };
    static float scale(device const block * xb, short c) { return xb->d[c/2]; }
    static fork_base5_six::chunk load(device const block * xb, short c, short) {
        fork_base5_six::chunk b;
        b.a = fork_u8x4(xb->qs + 8*c);
        b.b = fork_u8x4(xb->qs + 8*c + 4);
        // s | t << 14: bit k (k < 8) is bit 0 of byte k of the chunk, the bits 8..18 are the bits 11c .. 11c + 10 of qx (28 bytes).
        // The eleven bits begin at bit r of byte n and end before bit 18 from there; the last chunk's end with the last byte but one
        const short  o = 11*c;
        const uchar3 x = fork_u8x3(xb->qx + min(o/8, 25));
        const uint   u = (((uint) x.x | ((uint) x.y << 8) | ((uint) x.z << 16)) >> (o - 8*min(o/8, 25))) & 0x7FFu;
        const uint   l = dot(float4(b.a & uchar4(1)), float4(1.0f, 2.0f, 4.0f, 8.0f)) + dot(float4(b.b & uchar4(1)), float4(16.0f, 32.0f, 64.0f, 128.0f));
        b.s = l | ((u & 63u) << 8);
        b.t = u >> 6;
        return b;
    }
};

template <typename type4x4>
void dequantize_t3_4(device const block_t3_4 * xb, short il, thread type4x4 & reg) {
    fork_dequantize<fork_t3_4>(xb, il, reg);
}

template <typename type4x4>
void dequantize_u9_2(device const block_u9_2 * xb, short il, thread type4x4 & reg) {
    fork_dequantize<fork_u9_2>(xb, il, reg);
}

template <typename type4x4>
void dequantize_t3_7(device const block_t3_7 * xb, short il, thread type4x4 & reg) {
    fork_dequantize<fork_t3_7>(xb, il, reg);
}

template <typename type4x4>
void dequantize_p5_4(device const block_p5_4 * xb, short il, thread type4x4 & reg) {
    fork_dequantize<fork_p5_4>(xb, il, reg);
}

// The coded types C3_1, C5_1, C9_1 and C27_1 (fork). ggml-coded.h defines their bytes, digits and values: weight 8j + v of a chunk of 32 is lane j
// of vector v, and the weight before is the same lane of the vector before. A value depends on the digits of up to seven weights before, so they
// are decoded as integers, 16 weights at a time: half h of a chunk is its lanes 2h and 2h + 1, the two parts of a ushort2.

// x mod 3 and x mod 5 for x up to 11
static inline ushort2 coded_mod3(ushort2 x) { return x - ushort2(3)*((x*ushort2(43)) >> ushort2(7)); }
static inline ushort2 coded_mod5(ushort2 x) { return x - ushort2(5)*((x*ushort2(52)) >> ushort2(8)); }

// the next digit of the bytes whose b B^j mod 256 is m, and m for the digit after it
template <short B>
static inline ushort2 coded_digit(thread ushort2 & m) {
    const ushort2 p = m*ushort2(B);
    m = p & ushort2(255);
    return p >> ushort2(8);
}

// the trits of half h of chunk e of a sub-block, in one part: its bytes w in W, the pair x = V, the part's pair H
static inline void coded_trits(uchar2 w, uchar2 x, uchar2 qh, short e, short h, thread ushort2 * d) {
    ushort2 m = ushort2(w);
    d[4] = coded_digit<3>(m);
    d[5] = coded_digit<3>(m);
    d[6] = coded_digit<3>(m);
    d[7] = coded_digit<3>(m);
    d[3] = coded_digit<3>(m);
    const ushort2 v = ushort2(x);
    const ushort pe = e == 0 ? 1 : e == 1 ? 3 : e == 2 ? 9 : 27;
    ushort2 m0 = (v*ushort2(h == 0 ? 1 : 3)) & ushort2(255);
    ushort2 m1 = (v*ushort2(h == 0 ? 9 : 27)) & ushort2(255);
    ushort2 m2 = (h == 0 ? v*ushort2(81) : ushort2(qh)*ushort2(pe)) & ushort2(255);
    d[0] = coded_digit<3>(m0);
    d[1] = coded_digit<3>(m1);
    d[2] = coded_digit<3>(m2);
}

// four weights in a row: their values + 4 without the upper digits. sum and second: of the digits of the four before
static inline void coded_finger(thread const ushort2 * d, ushort2 sum, ushort2 second, thread ushort2 * q) {
    const ushort2 r = coded_mod3(sum);
    q[0] = ushort2(3)*d[0] + r;
    q[1] = ushort2(3)*coded_mod3(d[1] + ushort2(4) - second) + r;
    q[2] = ushort2(3)*d[2] + r;
    q[3] = ushort2(3)*coded_mod3(d[3] + r + ushort2(2)) + r;
}

// 2^(-k/n) for k < n
constexpr constant static float coded_octave_32[32] = {
    1.0f, 0.978572071f, 0.957603276f, 0.93708384f, 0.917004049f, 0.897354543f, 0.878126085f, 0.859309673f,
    0.840896428f, 0.822877765f, 0.805245161f, 0.787990451f, 0.771105409f, 0.754582226f, 0.738413095f, 0.722590387f,
    0.707106769f, 0.69195497f, 0.677127779f, 0.662618339f, 0.648419797f, 0.634525478f, 0.620928884f, 0.607623696f,
    0.594603539f, 0.58186245f, 0.56939429f, 0.557193398f, 0.545253873f, 0.53357023f, 0.522136867f, 0.510948598f,
};

constexpr constant static float coded_octave_48[48] = {
    1.0f, 0.985663176f, 0.971531928f, 0.957603276f, 0.9438743f, 0.930342197f, 0.917004049f, 0.903857112f,
    0.890898705f, 0.878126085f, 0.865536571f, 0.853127539f, 0.840896428f, 0.828840673f, 0.816957712f, 0.805245161f,
    0.793700516f, 0.782321393f, 0.771105409f, 0.760050237f, 0.749153554f, 0.738413095f, 0.727826595f, 0.717391908f,
    0.707106769f, 0.696969151f, 0.68697685f, 0.677127779f, 0.66741991f, 0.657851279f, 0.648419797f, 0.639123499f,
    0.629960537f, 0.620928884f, 0.612026751f, 0.603252292f, 0.594603539f, 0.586078823f, 0.577676356f, 0.56939429f,
    0.561231017f, 0.553184748f, 0.545253873f, 0.537436664f, 0.529731572f, 0.522136867f, 0.51465112f, 0.507272661f,
};

constexpr constant static float coded_octave_96[96] = {
    1.0f, 0.992805719f, 0.985663176f, 0.978572071f, 0.971531928f, 0.964542449f, 0.957603276f, 0.950713992f,
    0.9438743f, 0.93708384f, 0.930342197f, 0.923649013f, 0.917004049f, 0.910406888f, 0.903857112f, 0.897354543f,
    0.890898705f, 0.884489357f, 0.878126085f, 0.871808589f, 0.865536571f, 0.859309673f, 0.853127539f, 0.84698987f,
    0.840896428f, 0.834846795f, 0.828840673f, 0.822877765f, 0.816957712f, 0.811080277f, 0.805245161f, 0.799452007f,
    0.793700516f, 0.787990451f, 0.782321393f, 0.776693165f, 0.771105409f, 0.765557885f, 0.760050237f, 0.754582226f,
    0.749153554f, 0.743763924f, 0.738413095f, 0.733100712f, 0.727826595f, 0.722590387f, 0.717391908f, 0.712230742f,
    0.707106769f, 0.702019632f, 0.696969151f, 0.69195497f, 0.68697685f, 0.682034492f, 0.677127779f, 0.672256351f,
    0.66741991f, 0.662618339f, 0.657851279f, 0.653118491f, 0.648419797f, 0.64375484f, 0.639123499f, 0.634525478f,
    0.629960537f, 0.625428438f, 0.620928884f, 0.616461754f, 0.612026751f, 0.607623696f, 0.603252292f, 0.598912299f,
    0.594603539f, 0.590325832f, 0.586078823f, 0.58186245f, 0.577676356f, 0.573520362f, 0.56939429f, 0.565297961f,
    0.561231017f, 0.557193398f, 0.553184748f, 0.549205005f, 0.545253873f, 0.541331172f, 0.537436664f, 0.53357023f,
    0.529731572f, 0.52592051f, 0.522136867f, 0.518380463f, 0.51465112f, 0.510948598f, 0.507272661f, 0.503623188f,
};

constexpr constant static float coded_octave_256[256] = {
    1.0f, 0.997296035f, 0.994599402f, 0.9919101f, 0.98922801f, 0.986553192f, 0.983885586f, 0.981225252f,
    0.978572071f, 0.975926042f, 0.973287225f, 0.970655501f, 0.96803087f, 0.965413392f, 0.962802947f, 0.960199594f,
    0.957603276f, 0.95501399f, 0.952431679f, 0.949856341f, 0.947287977f, 0.944726586f, 0.94217211f, 0.939624488f,
    0.93708384f, 0.934549987f, 0.932023048f, 0.929502904f, 0.926989555f, 0.924483061f, 0.921983302f, 0.919490278f,
    0.917004049f, 0.914524496f, 0.912051678f, 0.909585536f, 0.907126069f, 0.904673278f, 0.902227104f, 0.899787486f,
    0.897354543f, 0.894928157f, 0.892508328f, 0.890094995f, 0.88768822f, 0.885288f, 0.882894218f, 0.880506933f,
    0.878126085f, 0.875751674f, 0.873383701f, 0.871022105f, 0.868666947f, 0.866318107f, 0.863975644f, 0.8616395f,
    0.859309673f, 0.856986105f, 0.854668856f, 0.852357924f, 0.850053191f, 0.847754657f, 0.845462382f, 0.843176305f,
    0.840896428f, 0.838622689f, 0.83635509f, 0.83409363f, 0.83183831f, 0.829589069f, 0.827345908f, 0.825108767f,
    0.822877765f, 0.820652723f, 0.818433702f, 0.816220701f, 0.81401372f, 0.811812639f, 0.809617579f, 0.80742842f,
    0.805245161f, 0.803067803f, 0.800896406f, 0.798730791f, 0.796571076f, 0.794417202f, 0.792269111f, 0.79012686f,
    0.787990451f, 0.785859764f, 0.783734798f, 0.781615674f, 0.779502213f, 0.777394474f, 0.775292456f, 0.773196101f,
    0.771105409f, 0.769020379f, 0.766941011f, 0.764867246f, 0.762799084f, 0.760736525f, 0.758679509f, 0.756628096f,
    0.754582226f, 0.75254184f, 0.750507057f, 0.748477697f, 0.746453881f, 0.744435489f, 0.742422581f, 0.740415096f,
    0.738413095f, 0.736416459f, 0.734425187f, 0.732439399f, 0.730458915f, 0.728483796f, 0.726513982f, 0.724549532f,
    0.722590387f, 0.720636547f, 0.718688011f, 0.716744721f, 0.714806676f, 0.712873876f, 0.710946321f, 0.709023952f,
    0.707106769f, 0.705194831f, 0.703288019f, 0.701386333f, 0.699489832f, 0.697598457f, 0.695712209f, 0.693831027f,
    0.69195497f, 0.690083921f, 0.688217998f, 0.686357081f, 0.684501231f, 0.682650387f, 0.680804491f, 0.678963661f,
    0.677127779f, 0.675296843f, 0.673470914f, 0.671649873f, 0.669833779f, 0.668022573f, 0.666216254f, 0.664414883f,
    0.662618339f, 0.660826623f, 0.659039795f, 0.657257795f, 0.655480623f, 0.65370822f, 0.651940644f, 0.650177836f,
    0.648419797f, 0.646666467f, 0.644917965f, 0.643174112f, 0.641435027f, 0.639700592f, 0.637970865f, 0.636245847f,
    0.634525478f, 0.632809758f, 0.631098688f, 0.629392207f, 0.627690375f, 0.625993133f, 0.62430048f, 0.622612417f,
    0.620928884f, 0.61924994f, 0.617575526f, 0.615905643f, 0.614240289f, 0.612579405f, 0.610922992f, 0.609271109f,
    0.607623696f, 0.605980694f, 0.604342163f, 0.602708042f, 0.601078391f, 0.599453092f, 0.597832203f, 0.596215665f,
    0.594603539f, 0.592995763f, 0.591392338f, 0.589793265f, 0.588198483f, 0.586608052f, 0.585021913f, 0.583440006f,
    0.58186245f, 0.580289125f, 0.578720033f, 0.577155232f, 0.575594604f, 0.574038267f, 0.572486043f, 0.57093811f,
    0.56939429f, 0.567854702f, 0.566319287f, 0.564787984f, 0.563260794f, 0.561737776f, 0.560218871f, 0.558704078f,
    0.557193398f, 0.555686772f, 0.554184198f, 0.552685738f, 0.55119127f, 0.549700916f, 0.548214555f, 0.546732187f,
    0.545253873f, 0.543779552f, 0.542309165f, 0.540842831f, 0.539380372f, 0.537921965f, 0.536467433f, 0.535016835f,
    0.53357023f, 0.53212744f, 0.530688584f, 0.529253662f, 0.527822614f, 0.52639538f, 0.524972022f, 0.523552537f,
    0.522136867f, 0.520725071f, 0.519317031f, 0.517912865f, 0.516512454f, 0.515115798f, 0.513722956f, 0.51233387f,
    0.510948598f, 0.509567022f, 0.508189142f, 0.506815016f, 0.505444646f, 0.504077971f, 0.502714932f, 0.501355648f,
};

// 2^(-k/n) for k < 3n
#define CODED_SCALE(n) \
static inline float coded_scale_##n(ushort k) { \
    const ushort o = k/(ushort) n; \
    return coded_octave_##n[k - (ushort) n*o]*(o == 0 ? 1.0f : o == 1 ? 0.5f : 0.25f); \
}
CODED_SCALE(32)
CODED_SCALE(48)
CODED_SCALE(96)
CODED_SCALE(256)
#undef CODED_SCALE

// the last trits of the n pairs of bytes at h as a number, the first the most significant
template <short N>
static inline ushort coded_step(device const uint8_t * h) {
    ushort k = 0;
    FOR_UNROLL (short i = 0; i < N; ++i) {
        const ushort2 b = ushort2(fork_u8x2(h + 2*i));
        const ushort2 t = ((b*ushort2(243)) >> ushort2(8)) - ushort2(3)*((b*ushort2(81)) >> ushort2(8));
        k = 9*k + 3*t.x + t.y;
    }
    return k;
}

// how a mat-vec takes a chunk: p[v] has the values of vector v, z[v] the activations of its four lanes
struct fork_coded {
    static void inputs(thread const float4 * y, thread float4 * z) {
        const float4x4 a = transpose(float4x4(y[0], y[2], y[4], y[6]));
        const float4x4 b = transpose(float4x4(y[1], y[3], y[5], y[7]));
        FOR_UNROLL (short i = 0; i < 4; ++i) {
            z[i]     = a[i];
            z[4 + i] = b[i];
        }
        z[8] = 0.0f;
    }

    static float product(thread const float4 * p, thread const float4 * z) {
        return fork_base5_ab::product(p, z);
    }
};

// C3_1, C9_1, C27_1: PARTS numbers in base 3, the lowest digits last
template <typename B, short PARTS>
struct fork_coded3 {
    typedef B block;
    typedef fork_coded layout;
    enum { chunks = 8, parts = PARTS };

    // where the pair H and the 24 bytes of part p of sub-block s are
    static short h_at(short s, short p) { return PARTS == 1 ? 2*s : PARTS == 2 ? 52*s + 2*p : 6*s + 2*p; }
    static short q_at(short s, short p) { return PARTS == 1 ? 4 + 24*s : PARTS == 2 ? 52*s + 4 + 24*p : 12 + 72*s + 24*p; }

    static float scale(device const block * xb, short c) {
        return PARTS == 1 ? coded_scale_48(coded_step<2>(xb->b)) :
               PARTS == 2 ? coded_scale_32(coded_step<2>(xb->b + h_at(c/4, 0))) : coded_scale_256(coded_step<3>(xb->b + h_at(c/4, 0)));
    }

    // q[v]: the values of the weights v and 8 + v of half h of chunk c
    static void values(device const block * xb, short c, short h, thread float2 * q) {
        const short s = c/4;
        const short e = c%4;

        ushort2 d[8];
        ushort2 u[8];
        FOR_UNROLL (short v = 0; v < 8; ++v) {
            u[v] = ushort2(0);
        }
        FOR_UNROLL (short p = 0; p < PARTS; ++p) {
            device const uint8_t * w = xb->b + q_at(s, p);
            coded_trits(fork_u8x2(w + 4*e + 2*h), fork_u8x2(w + 16 + 2*e), fork_u8x2(xb->b + h_at(s, p)), e, h, d);
            if (p < PARTS - 1) {
                FOR_UNROLL (short v = 0; v < 8; ++v) {
                    u[v] = ushort2(3)*u[v] + d[v];
                }
            }
        }

        // the four weights before the half: the first four digits of the byte before in the lowest part; zeros before a sub-block
        const short  o  = 4*e + 2*h;
        const ushort b  = o == 0 ? 0x7F : (ushort) xb->b[q_at(s, PARTS - 1) + o - 1];
        const ushort n1 = (b*3)  >> 8;
        const ushort n2 = (b*9)  >> 8;
        const ushort n3 = (b*27) >> 8;
        const ushort n4 = (b*81) >> 8;
        const ushort2 sa = d[0] + d[1] + d[2] + d[3];
        const ushort2 sb = d[4] + d[5] + d[6] + d[7];

        ushort2 r[8];
        coded_finger(d,     ushort2(n4 - 2*(n1 + n2 + n3), sb.x), ushort2(n2 - 3*n1, d[5].x), r);
        coded_finger(d + 4, sa, d[1], r + 4);

        const float offset = PARTS == 1 ? 4.0f : PARTS == 2 ? 13.0f : 40.0f;
        FOR_UNROLL (short v = 0; v < 8; ++v) {
            q[v] = float2(r[v] + ushort2(9)*u[v]) - offset;
        }
    }
};

typedef fork_coded3<block_c3_1,  1> fork_c3_1;
typedef fork_coded3<block_c9_1,  2> fork_c9_1;
typedef fork_coded3<block_c27_1, 3> fork_c27_1;

struct fork_c5_1 {
    typedef block_c5_1 block;
    typedef fork_coded layout;
    enum { chunks = 16, parts = 1 };

    static float scale(device const block * xb, short c) { return coded_scale_96(xb->b[c/4]); }

    // the value + 4 for x = s - s2 and y = s1 + s3, both + 2 mod 5: a table of 25 half bytes
    static ushort2 value(ushort2 x, ushort2 y) {
        const uint2 i = uint2(ushort2(5)*x + y);
        const uint2 w = select(select(uint2(0x14663524u), uint2(0x55048335u), i >= uint2(8)), select(uint2(0x63522473u), uint2(0x00000004u), i >= uint2(24)), i >= uint2(16));
        return ushort2((w >> (uint2(4)*(i & uint2(7)))) & uint2(15));
    }

    static void values(device const block * xb, short c, short h, thread float2 * q) {
        const short e = c%4;
        device const uint8_t * w = xb->b + 4 + 8*c;  // the chunk's bytes A, then B

        const ushort2 a = ushort2(fork_u8x2(w + 2*h));
        const ushort2 b = ushort2(fork_u8x2(w + 4 + 2*h));
        // the chunk's 12 bits of the pair field, three a lane: the bits 2 .. 4 of its pair, with bit 0 of A's and of B's byte below them
        const ushort2 f = ushort2(fork_u8x2(xb->b + 132 + (3*c)/2));
        const ushort  g = ((f.x | (f.y << 8)) >> (c%2 == 0 ? 0 : 4)) >> (6*h);
        ushort2 t = ((ushort2(g << 2, g >> 1) & ushort2(28)) | (a & ushort2(1)) | ((b & ushort2(1)) << ushort2(1)))*ushort2(5);

        // n[3 + v]: the digits + 2 of vector v
        ushort2 n[11];
        ushort2 m = a & ushort2(0xFE);
        n[3] = coded_digit<5>(m);
        n[4] = coded_digit<5>(m);
        n[5] = coded_digit<5>(m);
        n[6] = t >> ushort2(5);
        n[7] = ((t & ushort2(31))*ushort2(5)) >> ushort2(5);
        m = b & ushort2(0xFE);
        n[8]  = coded_digit<5>(m);
        n[9]  = coded_digit<5>(m);
        n[10] = coded_digit<5>(m);

        // the last three digits of the lane before; zeros before a sub-block
        const ushort z  = h != 0 ? (ushort) (w[5] & 0xFE) : e != 0 ? (ushort) (w[-1] & 0xFE) : (ushort) 0x80;
        const ushort z1 = (z*5)   >> 8;
        const ushort z2 = (z*25)  >> 8;
        const ushort z3 = (z*125) >> 8;
        n[0] = ushort2(z1,        n[8].x);
        n[1] = ushort2(z2 - 5*z1, n[9].x);
        n[2] = ushort2(z3 - 5*z2, n[10].x);

        FOR_UNROLL (short v = 0; v < 8; ++v) {
            q[v] = float2(value(coded_mod5(n[v + 3] + ushort2(7) - n[v + 1]), coded_mod5(n[v + 2] + n[v] + ushort2(3)))) - 4.0f;
        }
    }
};

template <typename Q>
static inline void coded_chunk(device const typename Q::block * xb, short c, thread float4 * p) {
    float2 q0[8];
    float2 q1[8];
    Q::values(xb, c, 0, q0);
    Q::values(xb, c, 1, q1);
    FOR_UNROLL (short v = 0; v < 8; ++v) {
        p[v] = float4(q0[v], q1[v]);
    }
    p[8] = 0.0f;
}

template <> inline void fork_prefixes<fork_c3_1> (device const block_c3_1  * xb, short c, thread float4 * p) { coded_chunk<fork_c3_1> (xb, c, p); }
template <> inline void fork_prefixes<fork_c5_1> (device const block_c5_1  * xb, short c, thread float4 * p) { coded_chunk<fork_c5_1> (xb, c, p); }
template <> inline void fork_prefixes<fork_c9_1> (device const block_c9_1  * xb, short c, thread float4 * p) { coded_chunk<fork_c9_1> (xb, c, p); }
template <> inline void fork_prefixes<fork_c27_1>(device const block_c27_1 * xb, short c, thread float4 * p) { coded_chunk<fork_c27_1>(xb, c, p); }

template <typename Q, typename type4x4>
static inline void coded_dequantize(device const typename Q::block * xb, short il, thread type4x4 & reg) {
    float2 q[8];
    Q::values(xb, il/2, il%2, q);

    const float d = Q::scale(xb, il/2);

    float4x4 reg_f;
    reg_f[0] = float4(q[0].x, q[1].x, q[2].x, q[3].x)*d;
    reg_f[1] = float4(q[4].x, q[5].x, q[6].x, q[7].x)*d;
    reg_f[2] = float4(q[0].y, q[1].y, q[2].y, q[3].y)*d;
    reg_f[3] = float4(q[4].y, q[5].y, q[6].y, q[7].y)*d;

    reg = (type4x4) reg_f;
}

template <typename type4x4>
void dequantize_c3_1(device const block_c3_1 * xb, short il, thread type4x4 & reg) {
    coded_dequantize<fork_c3_1>(xb, il, reg);
}

template <typename type4x4>
void dequantize_c5_1(device const block_c5_1 * xb, short il, thread type4x4 & reg) {
    coded_dequantize<fork_c5_1>(xb, il, reg);
}

template <typename type4x4>
void dequantize_c9_1(device const block_c9_1 * xb, short il, thread type4x4 & reg) {
    coded_dequantize<fork_c9_1>(xb, il, reg);
}

template <typename type4x4>
void dequantize_c27_1(device const block_c27_1 * xb, short il, thread type4x4 & reg) {
    coded_dequantize<fork_c27_1>(xb, il, reg);
}
