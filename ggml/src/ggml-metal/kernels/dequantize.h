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

// The packed ternary and five-level types below are read by rounding. A stored number b of K bits holds n digits in base
// B = 3 or 5, the first the most significant, as ceil(q 2^K / B^n). Let c_j = digit j - (B - 1)/2 be its codes, symmetric about 0. The number
// of the first m codes, p_m = c_0 B^(m-1) + ... + c_(m-1), is the integer nearest to v B^m with v = (b - beta) / 2^K, for
// every b and every m <= n, if beta lies just under 2^(K-1). So c_j = p_(j+1) - B p_j, and a product does not need the codes:
//     sum_j c_j y_j = sum_(m = 1..n) p_m (y_(m-1) - B y_m),   y_n = 0,
// where the brackets are the same for all rows of weights.

// v of bytes: 127.95 .. 127.99 are right for five and four trits, and for three base-5 digits in eight or in seven bits
// GGML_METAL_FORK_LOAD: 0: int to float   1: as the bits of an fp16 1024 + b   2: by the unpack function for four bytes
#ifndef GGML_METAL_FORK_LOAD
#define GGML_METAL_FORK_LOAD 0
#endif
#if GGML_METAL_FORK_LOAD == 1
#define FORK_V(N) (float##N(as_type<half##N>(ushort##N(b) | ushort##N(0x6400)))*(1.0f/256.0f) - (1024.0f + 127.97f)/256.0f)
#else
#define FORK_V(N) (float##N(b)*(1.0f/256.0f) - 127.97f/256.0f)
#endif
#if GGML_METAL_FORK_LOAD == 2
static inline float4 fork_v(uchar4 b) { return unpack_unorm4x8_to_float(as_type<uint>(b))*(255.0f/256.0f) - 127.97f/256.0f; }
#else
static inline float4 fork_v(uchar4 b) { return FORK_V(4); }
#endif
static inline float3 fork_v(uchar3 b) { return FORK_V(3); }

// bytes at any address
static inline uchar4 fork_u8x4(device const uint8_t * p) { return uchar4(*(device const packed_uchar4 *) p); }
static inline uchar3 fork_u8x3(device const uint8_t * p) { return uchar3(*(device const packed_uchar3 *) p); }
static inline uchar2 fork_u8x2(device const uint8_t * p) { return uchar2(*(device const packed_uchar2 *) p); }

// GGML_METAL_FORK_ROUND: how a product v B^m is rounded to the nearest integer (all are exact here)
//   0: rint   1: by adding 1.5 2^23 in fp32   2: by converting to fp16 with 1536 added   3: as 2, mat-vec without taking the 1536 off again
#ifndef GGML_METAL_FORK_ROUND
#define GGML_METAL_FORK_ROUND 0
#endif
#if GGML_METAL_FORK_ROUND == 3
#define FORK_BIAS 1536.0f
#else
#define FORK_BIAS 0.0f
#endif

#define FORK_ROUND_FN(N) \
static inline float##N fork_round_wide(float##N v, float##N pw) { \
    _Pragma("METAL fp math_mode(safe)") \
    const float big = 12582912.0f; \
    return GGML_METAL_FORK_ROUND == 0 ? rint(v*pw) : fma(v, pw, float##N(big)) - big; \
} \
static inline float##N fork_round(float##N v, float##N pw) { \
    _Pragma("METAL fp math_mode(safe)") \
    const float big = 12582912.0f; \
    return GGML_METAL_FORK_ROUND == 0 ? rint(v*pw) : \
           GGML_METAL_FORK_ROUND == 1 ? fma(v, pw, float##N(big)) - big : \
           float##N(half##N(fma(v, pw, float##N(1536.0f))) - 1536.0h); \
} \
/* p + FORK_BIAS */ \
static inline float##N fork_round_b(float##N v, float##N pw) { \
    _Pragma("METAL fp math_mode(safe)") \
    return GGML_METAL_FORK_ROUND == 3 ? float##N(half##N(fma(v, pw, float##N(1536.0f)))) : fork_round(v, pw); \
}
FORK_ROUND_FN(2)
FORK_ROUND_FN(3)
FORK_ROUND_FN(4)
#undef FORK_ROUND_FN

// the 32 weights of a chunk in base 3, by bytes: weight 4i + k (i = 0..4) is digit i of byte w[k]; 20 + k and 24 + k are digit k of x[0]
// and x[1]; 28 and 29 digit 4 of x[0] and x[1]; 30 + k is digit j of a byte whose v 3^j is h[k]
struct fork_base3 {
    struct state {
        float4 w;
        float2 x;
        float2 h;
    };

    // p_m of the chunk, one for each weight, and in p[8].xy the two before the weights 30 and 31
    static void prefixes(thread const state & s, thread float4 * p) {
        const float4 pw = float4(3.0f, 9.0f, 27.0f, 81.0f);
        p[0]    = fork_round_b(s.w, float4(3.0f));
        p[1]    = fork_round_b(s.w, float4(9.0f));
        p[2]    = fork_round_b(s.w, float4(27.0f));
        p[3]    = fork_round_b(s.w, float4(81.0f));
        p[4]    = fork_round_b(s.w, float4(243.0f));
        p[5]    = fork_round_b(float4(s.x.x), pw);
        p[6]    = fork_round_b(float4(s.x.y), pw);
        p[7]    = fork_round_b(float4(s.x, s.h), float4(243.0f, 243.0f, 3.0f, 3.0f));
        p[8]    = 0.0f;
        p[8].xy = fork_round_b(s.h, float2(1.0f));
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
    static void codes(thread const state & s, short h, thread float4 * q) {
        const float4 pw = float4(3.0f, 9.0f, 27.0f, 81.0f);
        if (h == 0) {
            const float4 p1 = fork_round(s.w, float4(3.0f));
            const float4 p2 = fork_round(s.w, float4(9.0f));
            const float4 p3 = fork_round(s.w, float4(27.0f));
            const float4 p4 = fork_round(s.w, float4(81.0f));
            q[0] = p1;
            q[1] = p2 - 3.0f*p1;
            q[2] = p3 - 3.0f*p2;
            q[3] = p4 - 3.0f*p3;
        } else {
            const float4 a = fork_round(float4(s.x.x), pw);
            const float4 b = fork_round(float4(s.x.y), pw);
            q[0] = fork_round(s.w, float4(243.0f)) - 3.0f*fork_round(s.w, float4(81.0f));
            q[1] = a - 3.0f*float4(0.0f, a.xyz);
            q[2] = b - 3.0f*float4(0.0f, b.xyz);
            q[3] = fork_round(float4(s.x, s.h), float4(243.0f, 243.0f, 3.0f, 3.0f)) - 3.0f*float4(a.w, b.w, fork_round(s.h, float2(1.0f)));
        }
    }
};

// a chunk of a 128-weight or 64-weight ternary part: its bytes w, its bytes x, and the four-trit byte it shares with its neighbour, which
// holds the weights 30 and 31 as digits 0 and 1 of an even chunk (o = 0) and as digits 2 and 3 of an odd one
static inline fork_base3::state fork_part(device const uint8_t * w, device const uint8_t * x, uint8_t qh, short o) {
    fork_base3::state s;
    s.w = fork_v(fork_u8x4(w));
    const float4 v = fork_v(uchar4(fork_u8x2(x), qh, qh));
    s.x = v.xy;
    s.h = v.zw*(o == 0 ? float2(1.0f, 3.0f) : float2(9.0f, 27.0f));
    return s;
}

// the first 24 weights of a chunk in base 5 as P5_1 has them: weight 4i + k is digit i of byte a[k] (i = 0..2), digit i - 3 of b[k] (i = 3..5)
struct fork_base5_ab {
    static void prefixes(float4 a, float4 b, thread float4 * p) {
        p[0] = fork_round_b(a, float4(5.0f));
        p[1] = fork_round_b(a, float4(25.0f));
        p[2] = fork_round_b(a, float4(125.0f));
        p[3] = fork_round_b(b, float4(5.0f));
        p[4] = fork_round_b(b, float4(25.0f));
        p[5] = fork_round_b(b, float4(125.0f));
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

    static void codes_0(float4 a, float4 b, thread float4 * q) {
        const float4 p1 = fork_round(a, float4(5.0f));
        const float4 p2 = fork_round(a, float4(25.0f));
        q[0] = p1;
        q[1] = p2 - 5.0f*p1;
        q[2] = fork_round(a, float4(125.0f)) - 5.0f*p2;
        q[3] = fork_round(b, float4(5.0f));
    }

    static void codes_1(float4 b, thread float4 * q) {
        const float4 p2 = fork_round(b, float4(25.0f));
        q[0] = p2 - 5.0f*fork_round(b, float4(5.0f));
        q[1] = fork_round(b, float4(125.0f)) - 5.0f*p2;
    }
};

// P5_1's chunk: the weights 24 + k and 28 + k are the two digits of the five-bit number p[k]
struct fork_base5_pairs {
    struct state {
        float4 a;
        float4 b;
        float4 p;
    };

    static void prefixes(thread const state & s, thread float4 * p) {
        fork_base5_ab::prefixes(s.a, s.b, p);
        p[6] = fork_round_b(s.p, float4(5.0f));
        p[7] = fork_round_b(s.p, float4(25.0f));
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

    static void codes(thread const state & s, short h, thread float4 * q) {
        if (h == 0) {
            fork_base5_ab::codes_0(s.a, s.b, q);
        } else {
            fork_base5_ab::codes_1(s.b, q);
            const float4 p1 = fork_round(s.p, float4(5.0f));
            q[2] = p1;
            q[3] = fork_round(s.p, float4(25.0f)) - 5.0f*p1;
        }
    }
};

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
    // il counts chunks of 16 weights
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

// what the forms of fork_round_b leave in a product: for each part FORK_BIAS, with the part's factor
template <typename Q>
static inline float fork_bias() {
    return Q::parts == 1 ? FORK_BIAS : Q::parts == 2 ? 4.0f*FORK_BIAS : Q::parts == 3 ? 13.0f*FORK_BIAS : 40.0f*FORK_BIAS;
}

constexpr constant static float fork_pow3[5] = { 1.0f, 3.0f, 9.0f, 27.0f, 81.0f };

// P5_0's chunk: weight 3k + i is digit i of byte k; the bytes 0..3, 4..7 and 8..10 are v0, v1 and v2
struct fork_base5_bytes {
    struct state {
        float4 v0;
        float4 v1;
        float3 v2;
    };

    static void prefixes(thread const state & s, thread float4 * p) {
        p[0]     = fork_round_b(s.v0, float4(5.0f));
        p[1]     = fork_round_b(s.v0, float4(25.0f));
        p[2]     = fork_round_b(s.v0, float4(125.0f));
        p[3]     = fork_round_b(s.v1, float4(5.0f));
        p[4]     = fork_round_b(s.v1, float4(25.0f));
        p[5]     = fork_round_b(s.v1, float4(125.0f));
        p[6]     = 0.0f;
        p[7]     = 0.0f;
        p[8]     = 0.0f;
        p[6].xyz = fork_round_b(s.v2, float3(5.0f));
        p[7].xyz = fork_round_b(s.v2, float3(25.0f));
        p[8].xy  = fork_round_b(s.v2.xy, float2(125.0f));
    }

    static void inputs(thread const float4 * y, thread float4 * z) {
        // the values of the digits 0, 1 and 2 of four bytes
        const float4 a0 = float4(y[0].x, y[0].w, y[1].z, y[2].y);
        const float4 a1 = float4(y[0].y, y[1].x, y[1].w, y[2].z);
        const float4 a2 = float4(y[0].z, y[1].y, y[2].x, y[2].w);
        const float4 b0 = float4(y[3].x, y[3].w, y[4].z, y[5].y);
        const float4 b1 = float4(y[3].y, y[4].x, y[4].w, y[5].z);
        const float4 b2 = float4(y[3].z, y[4].y, y[5].x, y[5].w);
        z[0] = a0 - 5.0f*a1;
        z[1] = a1 - 5.0f*a2;
        z[2] = a2;
        z[3] = b0 - 5.0f*b1;
        z[4] = b1 - 5.0f*b2;
        z[5] = b2;
        // the last byte has two weights
        z[6] = float4(y[6].x - 5.0f*y[6].y, y[6].w - 5.0f*y[7].x, y[7].z - 5.0f*y[7].w, 0.0f);
        z[7] = float4(y[6].y - 5.0f*y[6].z, y[7].x - 5.0f*y[7].y, y[7].w, 0.0f);
        z[8] = float4(y[6].z, y[7].y, 0.0f, 0.0f);
    }

    static float product(thread const float4 * p, thread const float4 * z) {
        float4 s = p[0]*z[0];
        FOR_UNROLL (short i = 1; i < 6; ++i) {
            s += p[i]*z[i];
        }
        s.xyz += p[6].xyz*z[6].xyz;
        s.xyz += p[7].xyz*z[7].xyz;
        s.xy  += p[8].xy *z[8].xy;
        return s.x + s.y + s.z + s.w;
    }

    static float4 digits(float4 v, float4 pw) {
        return fork_round(v, 5.0f*pw) - 5.0f*fork_round(v, pw);
    }

    static void codes(thread const state & s, short h, thread float4 * q) {
        // digit 0, 1 or 2 of a byte: 5^0, 5^1, 5^2
        const float4 pw0 = float4( 1.0f,  5.0f, 25.0f,  1.0f);
        const float4 pw1 = float4( 5.0f, 25.0f,  1.0f,  5.0f);
        const float4 pw2 = float4(25.0f,  1.0f,  5.0f, 25.0f);
        if (h == 0) {
            q[0] = digits(s.v0.xxxy, pw0);
            q[1] = digits(s.v0.yyzz, pw1);
            q[2] = digits(s.v0.zwww, pw2);
            q[3] = digits(float4(s.v1.xxx, s.v1.y), pw0);
        } else {
            q[0] = digits(s.v1.yyzz, pw1);
            q[1] = digits(s.v1.zwww, pw2);
            q[2] = digits(float4(s.v2.xxx, s.v2.y), pw0);
            q[3] = digits(s.v2.yyzz, pw1);
        }
    }
};

struct fork_p5_0 {
    typedef block_p5_0 block;
    typedef fork_base5_bytes layout;
    enum { chunks = QK_P5_0/32, parts = 1 };
    static float scale(device const block * xb, short) { return xb->d; }
    static fork_base5_bytes::state load(device const block * xb, short c, short) {
        device const uint8_t * b = xb->qs + P5_0_HALF_BYTES*c;
        fork_base5_bytes::state s;
        s.v0 = fork_v(fork_u8x4(b));
        s.v1 = fork_v(fork_u8x4(b + 4));
        s.v2 = fork_v(fork_u8x3(b + 8));
        return s;
    }
};

struct fork_t3_3 {
    typedef block_t3_3 block;
    typedef fork_base3 layout;
    enum { chunks = QK_T3_3/32, parts = 1 };
    static float scale(device const block * xb, short c) { return xb->d[c/2]; }
    static fork_base3::state load(device const block * xb, short c, short) {
        return fork_part(xb->qs + 4*c, xb->qs + 16 + 2*c, xb->qh[c/2], c%2);
    }
};

// P5_1's code bytes: a and b are the upper seven bits of the chunk's bytes 0..3 and 4..7, and the pair P_k is bit 0 of byte k, bit 0 of byte
// 4 + k, and the bits 12c + 3k .. 12c + 3k + 2 of the 48-bit field in qs[32..37] (lowest first)
static inline fork_base5_pairs::state fork_p5_1_chunk(device const uint8_t * qs, short c) {
    const uchar4 a  = fork_u8x4(qs + 8*c);
    const uchar4 b  = fork_u8x4(qs + 8*c + 4);
    const short  o  = 12*c;
    const uchar2 h  = fork_u8x2(qs + 32 + o/8);
    const uint   hw = ((uint) h.x | ((uint) h.y << 8)) >> (o%8);
    // three bits at 3k, moved to the bits 2..4
    const ushort4 p = (ushort4(hw << 2, hw >> 1, hw >> 4, hw >> 7) & ushort4(28)) | ushort4(a & uchar4(1)) | (ushort4(b & uchar4(1)) << 1);

    fork_base5_pairs::state s;
    s.a = fork_v(a & uchar4(0xFE));
    s.b = fork_v(b & uchar4(0xFE));
    s.p = float4(p)*(1.0f/32.0f) - 15.84f/32.0f;
    return s;
}

struct fork_p5_2 {
    typedef block_p5_2 block;
    typedef fork_base5_pairs layout;
    enum { chunks = QK_P5_2/32, parts = 1 };
    static float scale(device const block * xb, short c) { return xb->d[c/2]; }
    static fork_base5_pairs::state load(device const block * xb, short c, short) { return fork_p5_1_chunk(xb->qs, c); }
};

// P5_4's chunk: the weights 24..29 are the six digits of the 14-bit number whose v is s, 30 and 31 the two of the five-bit number of p
struct fork_base5_six {
    struct state {
        float4 a;
        float4 b;
        float  s;
        float  p;
    };

    static void prefixes(thread const state & s, thread float4 * p) {
        fork_base5_ab::prefixes(s.a, s.b, p);
        p[6] = fork_round_b(float4(s.s), float4(5.0f, 25.0f, 125.0f, 625.0f));
        p[7] = fork_round_wide(float4(s.s, s.s, s.p, s.p), float4(3125.0f, 15625.0f, 5.0f, 25.0f)) + FORK_BIAS;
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

    static void codes(thread const state & s, short h, thread float4 * q) {
        if (h == 0) {
            fork_base5_ab::codes_0(s.a, s.b, q);
        } else {
            fork_base5_ab::codes_1(s.b, q);
            const float4 r = fork_round(float4(s.s), float4(5.0f, 25.0f, 125.0f, 625.0f));
            const float4 t = fork_round_wide(float4(s.s, s.s, s.p, s.p), float4(3125.0f, 15625.0f, 5.0f, 25.0f));
            q[2] = r - 5.0f*float4(0.0f, r.xyz);
            q[3] = t - 5.0f*float4(r.w, t.x, 0.0f, t.z);
        }
    }
};

struct fork_p5_4 {
    typedef block_p5_4 block;
    typedef fork_base5_six layout;
    enum { chunks = QK_P5_4/32, parts = 1 };
    static float scale(device const block * xb, short c) { return xb->d[c/2]; }
    static fork_base5_six::state load(device const block * xb, short c, short) {
        const uchar4 a = fork_u8x4(xb->qs + 8*c);
        const uchar4 b = fork_u8x4(xb->qs + 8*c + 4);
        // X = S | P << 14: bit k (k < 8) is bit 0 of byte k of the chunk, the bits 8..18 are the bits 11c .. 11c + 10 of qx (28 bytes).
        // The eleven bits begin at bit r of byte n and end before bit 18: the last chunk's end with the last byte but one
        const short  o = 11*c;
        const uchar3 x = fork_u8x3(xb->qx + min(o/8, 25));
        const uint   u = (((uint) x.x | ((uint) x.y << 8) | ((uint) x.z << 16)) >> (o - 8*min(o/8, 25))) & 0x7FFu;
        const uint   l = dot(float4(a & uchar4(1)), float4(1.0f, 2.0f, 4.0f, 8.0f)) + dot(float4(b & uchar4(1)), float4(16.0f, 32.0f, 64.0f, 128.0f));

        fork_base5_six::state s;
        s.a = fork_v(a & uchar4(0xFE));
        s.b = fork_v(b & uchar4(0xFE));
        s.s = (float) (l | ((u & 63u) << 8))*(1.0f/16384.0f) - 8191.975f/16384.0f;
        s.p = (float) (u >> 6)*(1.0f/32.0f) - 15.84f/32.0f;
        return s;
    }
};

struct fork_t3_7 {
    typedef block_t3_7 block;
    typedef fork_base3 layout;
    enum { chunks = QK_T3_7/32, parts = 1 };
    static float scale(device const block * xb, short c) { return xb->d[c/2]; }
    static fork_base3::state load(device const block * xb, short c, short) {
        // the weights 30 and 31 are the digits n % 5 of the bytes n / 5 of qx, n = 2c, 2c + 1
        const short2 n = short2(2*c, 2*c + 1);
        const short2 b = n/short2(5);
        const short2 j = n - short2(5)*b;
        const float4 v = fork_v(uchar4(fork_u8x2(xb->qp + 2*c), xb->qx[b.x], xb->qx[b.y]));

        fork_base3::state s;
        s.w = fork_v(fork_u8x4(xb->qq + 4*c));
        s.x = v.xy;
        s.h = v.zw*float2(fork_pow3[j.x], fork_pow3[j.y]);
        return s;
    }
};

// the types that have kernels already, in the same form (for a comparison of the two forms)
struct fork_t3_1 {
    typedef block_t3_1 block;
    typedef fork_base3 layout;
    enum { chunks = QK_T3_1/32, parts = 1 };
    static float scale(device const block * xb, short) { return xb->d; }
    static fork_base3::state load(device const block * xb, short c, short) {
        return fork_part(xb->qs + 4*c, xb->qs + 16 + 2*c, xb->qh[c/2], c%2);
    }
};

struct fork_t3_2 {
    typedef block_t3_2 block;
    typedef fork_base3 layout;
    enum { chunks = QK_T3_2/32, parts = 1 };
    static float scale(device const block * xb, short c) { return t3_2_grid[xb->k[c/4]]; }
    static fork_base3::state load(device const block * xb, short c, short) {
        const short s = c/4;
        const short e = c%4;
        return fork_part(xb->qs[s] + 4*e, xb->qs[s] + 16 + 2*e, xb->qh[s][e/2], e%2);
    }
};

struct fork_p5_1 {
    typedef block_p5_1 block;
    typedef fork_base5_pairs layout;
    enum { chunks = QK_P5_1/32, parts = 1 };
    static float scale(device const block * xb, short) { return xb->d; }
    static fork_base5_pairs::state load(device const block * xb, short c, short) { return fork_p5_1_chunk(xb->qs, c); }
};

struct fork_u9_1 {
    typedef block_u9_1 block;
    typedef fork_base3 layout;
    enum { chunks = QK_U9_1/32, parts = 2 };
    static float scale(device const block * xb, short) { return xb->d; }
    static fork_base3::state load(device const block * xb, short c, short part) {
        return part == 0 ? fork_part(xb->qsa + 4*c, xb->qsa + 16 + 2*c, xb->qha[c/2], c%2) :
                           fork_part(xb->qsb + 4*c, xb->qsb + 16 + 2*c, xb->qhb[c/2], c%2);
    }
};

struct fork_u27_1 {
    typedef block_u27_1 block;
    typedef fork_base3 layout;
    enum { chunks = QK_U27_1/32, parts = 3 };
    static float scale(device const block * xb, short) { return xb->d; }
    static fork_base3::state load(device const block * xb, short c, short part) {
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
    static fork_base3::state load(device const block * xb, short c, short part) {
        return part == 0 ? fork_part(xb->qsa + 4*c, xb->qsa + 16 + 2*c, xb->qha[c/2], c%2) :
               part == 1 ? fork_part(xb->qsb + 4*c, xb->qsb + 16 + 2*c, xb->qhb[c/2], c%2) :
               part == 2 ? fork_part(xb->qsc + 4*c, xb->qsc + 16 + 2*c, xb->qhc[c/2], c%2) :
                           fork_part(xb->qse + 4*c, xb->qse + 16 + 2*c, xb->qhe[c/2], c%2);
    }
};

template <typename type4x4>
void dequantize_p5_0(device const block_p5_0 * xb, short il, thread type4x4 & reg) {
    fork_dequantize<fork_p5_0>(xb, il, reg);
}

template <typename type4x4>
void dequantize_t3_3(device const block_t3_3 * xb, short il, thread type4x4 & reg) {
    fork_dequantize<fork_t3_3>(xb, il, reg);
}

template <typename type4x4>
void dequantize_p5_2(device const block_p5_2 * xb, short il, thread type4x4 & reg) {
    fork_dequantize<fork_p5_2>(xb, il, reg);
}

template <typename type4x4>
void dequantize_p5_4(device const block_p5_4 * xb, short il, thread type4x4 & reg) {
    fork_dequantize<fork_p5_4>(xb, il, reg);
}

template <typename type4x4>
void dequantize_t3_7(device const block_t3_7 * xb, short il, thread type4x4 & reg) {
    fork_dequantize<fork_t3_7>(xb, il, reg);
}

template <typename type4x4>
void dequantize_fork_t3_1(device const block_t3_1 * xb, short il, thread type4x4 & reg) {
    fork_dequantize<fork_t3_1>(xb, il, reg);
}

template <typename type4x4>
void dequantize_fork_t3_2(device const block_t3_2 * xb, short il, thread type4x4 & reg) {
    fork_dequantize<fork_t3_2>(xb, il, reg);
}

template <typename type4x4>
void dequantize_fork_p5_1(device const block_p5_1 * xb, short il, thread type4x4 & reg) {
    fork_dequantize<fork_p5_1>(xb, il, reg);
}

template <typename type4x4>
void dequantize_fork_u9_1(device const block_u9_1 * xb, short il, thread type4x4 & reg) {
    fork_dequantize<fork_u9_1>(xb, il, reg);
}

template <typename type4x4>
void dequantize_fork_u27_1(device const block_u27_1 * xb, short il, thread type4x4 & reg) {
    fork_dequantize<fork_u27_1>(xb, il, reg);
}

template <typename type4x4>
void dequantize_fork_u81_1(device const block_u81_1 * xb, short il, thread type4x4 & reg) {
    fork_dequantize<fork_u81_1>(xb, il, reg);
}

// GGML_METAL_FORK_ALL: the types with kernels of their own take this form too
#if defined(GGML_METAL_FORK_ALL)
#define dequantize_t3_1 dequantize_fork_t3_1
#define dequantize_t3_2 dequantize_fork_t3_2
#define dequantize_p5_1 dequantize_fork_p5_1
#define dequantize_u9_1 dequantize_fork_u9_1
#define dequantize_u27_1 dequantize_fork_u27_1
#define dequantize_u81_1 dequantize_fork_u81_1
#endif
