#pragma once

// GGML_METAL_DEQUANTIZE_INK_ONLY: tests/test-ink-metal-decode compiles only the T3_1 / P5_1 / U9_1 section at the end
// of this file, as C++ against a shim of the Metal types (tests/ink-metal-shim). Everything up to it is Metal-only.
#ifndef GGML_METAL_DEQUANTIZE_INK_ONLY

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
        reg[i/4][i%4] = dl * (q[i] & mask) - ml;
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
        reg[i/4][i%4] = dl * (q[i] & mask) - (h[i] & m ? 0 : ml);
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
        reg[i/4][i%4] = dl * (q[i] & mask) - ml;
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
        reg[i/4][i%4] = dl * ((q[i] & mask) + (qh[i] & ul ? qh_val : 0)) - ml;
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
        reg[i][0] = dl0 *  ((half)(q & 0xFF))       - ml;
        reg[i][1] = dl1 * ((float)(q & 0xFF00))     - ml;
        reg[i][2] = dl2 * ((float)(q & 0xFF0000))   - ml;
        reg[i][3] = dl3 * ((float)(q & 0xFF000000)) - ml;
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
        reg[i/4][i%4] = dl * grid[i] * (signs & kmask_iq2xs[i] ? -1.f : 1.f);
    }
    grid = (constant uint8_t *)(iq2xxs_grid + aux8[2*il+1]);
    signs = ksigns_iq2xs[(aux32_s >> (14*il+7)) & 127];
    for (int i = 0; i < 8; ++i) {
        reg[2+i/4][i%4] = dl * grid[i] * (signs & kmask_iq2xs[i] ? -1.f : 1.f);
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
        reg[i/4][i%4] = dl * grid[i] * (signs & kmask_iq2xs[i] ? -1.f : 1.f);
    }
    grid = (constant uint8_t *)(iq2xs_grid + (q2[2*il+1] & 511));
    signs = ksigns_iq2xs[q2[2*il+1] >> 9];
    for (int i = 0; i < 8; ++i) {
        reg[2+i/4][i%4] = dl * grid[i] * (signs & kmask_iq2xs[i] ? -1.f : 1.f);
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
        reg[0][i] = dl * grid1[i] * (signs & kmask_iq2xs[i+0] ? -1.f : 1.f);
        reg[1][i] = dl * grid2[i] * (signs & kmask_iq2xs[i+4] ? -1.f : 1.f);
    }
    grid1 = (constant uint8_t *)(iq3xxs_grid + q3[4*il+2]);
    grid2 = (constant uint8_t *)(iq3xxs_grid + q3[4*il+3]);
    signs = ksigns_iq2xs[(aux32 >> (14*il+7)) & 127];
    for (int i = 0; i < 4; ++i) {
        reg[2][i] = dl * grid1[i] * (signs & kmask_iq2xs[i+0] ? -1.f : 1.f);
        reg[3][i] = dl * grid2[i] * (signs & kmask_iq2xs[i+4] ? -1.f : 1.f);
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
        reg[0][i] = dl * grid1[i] * select(1, -1, signs[0] & kmask_iq2xs[i+0]);
        reg[1][i] = dl * grid2[i] * select(1, -1, signs[0] & kmask_iq2xs[i+4]);
    }
    grid1 = (constant uint8_t *)(iq3s_grid + (qs[4*il+2] | ((qh << 6) & 256)));
    grid2 = (constant uint8_t *)(iq3s_grid + (qs[4*il+3] | ((qh << 5) & 256)));
    for (int i = 0; i < 4; ++i) {
        reg[2][i] = dl * grid1[i] * select(1, -1, signs[1] & kmask_iq2xs[i+0]);
        reg[3][i] = dl * grid2[i] * select(1, -1, signs[1] & kmask_iq2xs[i+4]);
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
        reg[i/4+0][i%4] = dl * grid1[i] * select(1, -1, signs[0] & kmask_iq2xs[i]);
        reg[i/4+2][i%4] = dl * grid2[i] * select(1, -1, signs[1] & kmask_iq2xs[i]);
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
        reg[0][i] = dl * (grid1[i] & 0xf) + ml;
        reg[1][i] = dl * (grid1[i] >>  4) + ml;
        reg[2][i] = dl * (grid2[i] & 0xf) + ml;
        reg[3][i] = dl * (grid2[i] >>  4) + ml;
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
        reg[0][i] = dl * (grid1[i] & 0xf) + ml1;
        reg[1][i] = dl * (grid1[i] >>  4) + ml1;
        reg[2][i] = dl * (grid2[i] & 0xf) + ml2;
        reg[3][i] = dl * (grid2[i] >>  4) + ml2;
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
        reg[i][0] = d * kvalues_iq4nl_f[q8[0]];
        reg[i][1] = d * kvalues_iq4nl_f[q8[1]];
        reg[i][2] = d * kvalues_iq4nl_f[q8[2]];
        reg[i][3] = d * kvalues_iq4nl_f[q8[3]];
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
        reg[i][0] = d * kvalues_iq4nl_f[q8[0]];
        reg[i][1] = d * kvalues_iq4nl_f[q8[1]];
        reg[i][2] = d * kvalues_iq4nl_f[q8[2]];
        reg[i][3] = d * kvalues_iq4nl_f[q8[3]];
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

// The mat-vec kernels of the packed ternary types and P5_1 do not take the codes one by one. A stored number b of K bits holds digits in base
// B = 3 or 5, the first the most significant, and the codes are c_j = digit j - (B - 1)/2. With p_m = c_0 B^(m-1) + ... + c_(m-1), the first m
// codes as one number,
//     sum_j c_j y_j = sum_(m = 1..n) p_m (y_(m-1) - B y_m),   y_n = 0,
// where the brackets are the same for all rows of weights, and p_m is one rounding: the integer nearest to (b / 2^K - 1/2) B^m + 1/512,
// for every b of up to 8 bits. As the codes are centred, |p_m| is at most 121, and fp32 sums keep more than enough digits.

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

// bytes at any address
static inline uchar4 fork_u8x4(device const uint8_t * p) { return uchar4(*(device const packed_uchar4 *) p); }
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

// a chunk of 32 weights in base 5, as P5_1 has them: weight 4i + k is digit i of byte a[k] (i = 0..2) and digit i - 3 of b[k] (i = 3..5), bit 0
// of the bytes apart; the weights 24 + k and 28 + k are the two digits of the five-bit number t[k]
struct fork_base5 {
    struct chunk {
        uchar4  a;
        uchar4  b;
        ushort4 t;
    };

    static void prefixes(thread const chunk & b, thread float4 * p) {
        const float4 va = fork_v(b.a & uchar4(0xFE));
        const float4 vb = fork_v(b.b & uchar4(0xFE));
        const float4 vt = float4(b.t)*(1.0f/32.0f) - 0.5f;
        p[0] = fork_round(va, float4(5.0f));
        p[1] = fork_round(va, float4(25.0f));
        p[2] = fork_round(va, float4(125.0f));
        p[3] = fork_round(vb, float4(5.0f));
        p[4] = fork_round(vb, float4(25.0f));
        p[5] = fork_round(vb, float4(125.0f));
        p[6] = fork_round(vt, float4(5.0f));
        p[7] = fork_round(vt, float4(25.0f));
        p[8] = 0.0f;
    }

    static void inputs(thread const float4 * y, thread float4 * z) {
        z[0] = y[0] - 5.0f*y[1];
        z[1] = y[1] - 5.0f*y[2];
        z[2] = y[2];
        z[3] = y[3] - 5.0f*y[4];
        z[4] = y[4] - 5.0f*y[5];
        z[5] = y[5];
        z[6] = y[6] - 5.0f*y[7];
        z[7] = y[7];
        z[8] = 0.0f;
    }

    static float product(thread const float4 * p, thread const float4 * z) {
        float4 s = p[0]*z[0];
        FOR_UNROLL (short i = 1; i < 8; ++i) {
            s += p[i]*z[i];
        }
        return s.x + s.y + s.z + s.w;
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

struct fork_t3_1 {
    typedef block_t3_1 block;
    typedef fork_base3 layout;
    enum { chunks = QK_T3_1/32, parts = 1 };
    static float scale(device const block * xb, short) { return xb->d; }
    static fork_base3::chunk load(device const block * xb, short c, short) {
        return fork_part(xb->qs + 4*c, xb->qs + 16 + 2*c, xb->qh[c/2], c%2);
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

#endif // GGML_METAL_DEQUANTIZE_INK_ONLY

// T3_1 (63), P5_1 (64), U9_1 (65): fork types of 128 weights a block, byte layouts in ggml-common.h, reference decode
// dequantize_row_* in ggml-quants.c. As for Q1_0, a block is 8 calls of 16 weights (nl = 8 wherever a template takes
// nl): call il (0..7) gives weights 16 il .. 16 il + 15 as reg[r][k] = weight 16 il + 4 r + k, i.e. one half
// (il & 1) of the 32-weight chunk il >> 1, the unit each layout decodes on its own. Every value is float(code) * d with
// d the block's half scale, as on the CPU. This section is also compiled as C++ by tests/test-ink-metal-decode.cpp and
// checked bit for bit against the CPU decode, so it keeps to integer arithmetic, no tables and no Metal built-ins.

// digit n (0..2) of a trit byte b, m = 3^n: TQ1_0's multiply-shift, the CPU's t3_1_digit / u9_1_digit
static inline uint t3_1_digit(uint b, uint m) {
    return (((b*m) & 0xFFu)*3u) >> 8;
}

// The 16 trits (0..2) of call il of one part in block_t3_1's qs / qh layout (T3_1 itself and each U9_1 part):
// t[4 r + k] is weight 16 il + 4 r + k. With c = il >> 1, weight 32 c + 4 i + k is stored as
//   i <= 4:  digit i of qs[4c + k]
//   i = 5,6: digit k of qs[16 + 2c] (i = 5), qs[17 + 2c] (i = 6)
//   i = 7:   k = 0, 1: digit 4 of qs[16 + 2c + k]; k = 2, 3: digit 2 (c & 1) + k - 2 of qh[c >> 1]
// The low half (i = 0..3) and the high half (i = 4..7) pick their byte and power by select, not by branch, so the
// threads of mul_mm that hold even and odd il run the same instructions.
static inline void t3_1_part_trits(device const uint8_t * qs, device const uint8_t * qh, short il, thread uint * t) {
    const short c  = il >> 1;
    const bool  hi = (il & 1) != 0;

    const uint w[4] = { qs[4*c + 0], qs[4*c + 1], qs[4*c + 2], qs[4*c + 3] };
    const uint x0 = qs[16 + 2*c];
    const uint x1 = qs[17 + 2*c];
    const uint s  = qh[c >> 1];
    const uint ms = (c & 1) ? 9u : 1u; // 3^(2 (c & 1))

    for (short k = 0; k < 4; ++k) {
        const uint mk = k == 0 ? 1u : (k == 1 ? 3u : (k == 2 ? 9u : 27u)); // 3^k
        // i = 0 | 4: digit 0 | 4 of w[k]
        t[0 + k] = t3_1_digit(w[k],           hi ? 81u : 1u);
        // i = 1 | 5: digit 1 of w[k] | digit k of x0
        t[4 + k] = t3_1_digit(hi ? x0 : w[k], hi ? mk  : 3u);
        // i = 2 | 6: digit 2 of w[k] | digit k of x1
        t[8 + k] = t3_1_digit(hi ? x1 : w[k], hi ? mk  : 9u);
    }
    // i = 3 | 7: digit 3 of w[k] | digit 4 of x0, digit 4 of x1, digits 2 (c & 1) and 2 (c & 1) + 1 of s
    t[12] = t3_1_digit(hi ? x0 : w[0], hi ? 81u   : 27u);
    t[13] = t3_1_digit(hi ? x1 : w[1], hi ? 81u   : 27u);
    t[14] = t3_1_digit(hi ? s  : w[2], hi ? ms    : 27u);
    t[15] = t3_1_digit(hi ? s  : w[3], hi ? 3u*ms : 27u);
}

template <typename type4x4>
void dequantize_t3_1(device const block_t3_1 * xb, short il, thread type4x4 & reg) {
    uint t[16];
    t3_1_part_trits(xb->qs, xb->qh, il, t);

    const float d = xb->d;

    float4x4 reg_f;

    for (short i = 0; i < 16; ++i) {
        reg_f[i/4][i%4] = float(int(t[i]) - 1) * d;
    }

    reg = (type4x4) reg_f;
}

// U9_1: two T3_1 trit parts sharing d; code = 3 a + b = 3 ta + tb - 4 with t = trit + 1
template <typename type4x4>
void dequantize_u9_1(device const block_u9_1 * xb, short il, thread type4x4 & reg) {
    uint ta[16];
    uint tb[16];
    t3_1_part_trits(xb->qsa, xb->qha, il, ta);
    t3_1_part_trits(xb->qsb, xb->qhb, il, tb);

    const float d = xb->d;

    float4x4 reg_f;

    for (short i = 0; i < 16; ++i) {
        reg_f[i/4][i%4] = float(int(3u*ta[i] + tb[i]) - 4) * d;
    }

    reg = (type4x4) reg_f;
}

// digit n (0..4) of an 8-bit base-5 fraction f, m = 5^n: the CPU's per-digit t = 5 f, digit = t >> 8, f = t & 0xFF
// taken n steps at once (f after n steps is f * 5^n mod 256)
static inline uint p5_1_digit(uint f, uint m) {
    return (((f*m) & 0xFFu)*5u) >> 8;
}

// P5_1, chunk c = il >> 1 (u_r = code_{32c + r} + 2): A = qs[8c .. 8c+3], B = qs[8c+4 .. 8c+7], and bits 12c .. 12c+11
// of the 48-bit field H = qs[32..37]. Byte j of A holds u_j, u_{4+j}, u_{8+j} as the fraction A_j & 0xFE, byte j of B
// u_{12+j}, u_{16+j}, u_{20+j}; the pair u_{24+j}, u_{28+j} is the fraction P_j << 3, P_j = (A_j & 1) | (B_j & 1) << 1
// | (H bits 12c+3j .. 12c+3j+2) << 2. Rows of the low half: A digits 0, 1, 2 and B digit 0; of the high half: B digits
// 1, 2 and pair digits 0, 1 (selected, not branched, as for T3_1).
template <typename type4x4>
void dequantize_p5_1(device const block_p5_1 * xb, short il, thread type4x4 & reg) {
    const short c  = il >> 1;
    const bool  hi = (il & 1) != 0;

    device const uint8_t * qa = xb->qs + 8*c;
    device const uint8_t * qb = xb->qs + 8*c + 4;

    // H bit 12c is bit 4 (c & 1) of byte 32 + 3c/2; the 12 bits from there are this chunk's
    const short hb = 32 + ((3*c) >> 1);
    const uint  h  = (uint(xb->qs[hb]) | (uint(xb->qs[hb + 1]) << 8)) >> (4*(c & 1));

    const float d = xb->d;

    float4x4 reg_f;

    for (short k = 0; k < 4; ++k) {
        const uint a  = qa[k];
        const uint b  = qb[k];
        const uint fa = a & 0xFEu;
        const uint fb = b & 0xFEu;
        const uint fp = ((a & 1u) | ((b & 1u) << 1) | (((h >> (3*k)) & 7u) << 2)) << 3;

        reg_f[0][k] = float(int(p5_1_digit(hi ? fb : fa, hi ? 5u  : 1u )) - 2) * d;
        reg_f[1][k] = float(int(p5_1_digit(hi ? fb : fa, hi ? 25u : 5u )) - 2) * d;
        reg_f[2][k] = float(int(p5_1_digit(hi ? fp : fa, hi ? 1u  : 25u)) - 2) * d;
        reg_f[3][k] = float(int(p5_1_digit(hi ? fp : fb, hi ? 5u  : 1u )) - 2) * d;
    }

    reg = (type4x4) reg_f;
}
