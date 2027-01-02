#pragma once

#include "common.cuh"
#include "common-float.cuh"
#include "convert.cuh"
#include "quantize-unpack.cuh"
#include "decode-coded.cuh"

typedef void (*dequantize_kernel_t)(const void * vx, const int64_t ib, const int iqs, float2 & v);

template<typename dst_t>
using dequantize_kq_t = void (*)(const void * vx, const int64_t ib, dst_t * y, const int tid);

static __device__ __forceinline__ void dequantize_q1_0(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q1_0 * x = (const block_q1_0 *) vx;

    const float d = x[ib].d;

    const int bit_index_0 = iqs;
    const int bit_index_1 = iqs + 1;

    const int byte_index_0 = bit_index_0 / 8;
    const int bit_offset_0 = bit_index_0 % 8;

    const int byte_index_1 = bit_index_1 / 8;
    const int bit_offset_1 = bit_index_1 % 8;

    // Extract bits: 1 = +d, 0 = -d (branchless)
    const int bit_0 = (x[ib].qs[byte_index_0] >> bit_offset_0) & 1;
    const int bit_1 = (x[ib].qs[byte_index_1] >> bit_offset_1) & 1;

    v.x = (2*bit_0 - 1) * d;
    v.y = (2*bit_1 - 1) * d;
}

// T3_1 (fork): code (-1..1) of weight j (0..127) of a block; its byte among qh[0..1] (0..1) / qs[0..23] (2..25) and
// digit as in ggml-common.h.
static __device__ __forceinline__ int t3_1_code(const block_t3_1 * x, const int j) {
    const int c = j >> 5;
    const int i = (j >> 2) & 7;
    const int k = j & 3;
    int b;
    int n;
    if (i <= 4) {
        b = 2 + 4*c + k;  n = i;
    } else if (i <= 6) {
        b = 2 + 16 + 2*c + (i - 5);  n = k;
    } else if (k < 2) {
        b = 2 + 16 + 2*c + k;  n = 4;
    } else {
        b = c >> 1;  n = 2*(c & 1) + (k - 2);
    }
    const int m = n == 0 ? 1 : (n == 1 ? 3 : (n == 2 ? 9 : (n == 3 ? 27 : 81)));
    const int v = ((const uint8_t *) x)[2 + b];
    return ((((v * m) & 0xFF) * 3) >> 8) - 1;
}

static __device__ __forceinline__ void dequantize_t3_1(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_t3_1 * x = (const block_t3_1 *) vx + ib;
    const float d = x->d;
    // weights iqs and iqs + 1 of the block (iqs even)
    v.x = (float) t3_1_code(x, iqs + 0) * d;
    v.y = (float) t3_1_code(x, iqs + 1) * d;
}

// T3_3 (fork): T3_1's code of weight j with the qh / qs bytes after the 4-byte scale pair
static __device__ __forceinline__ int t3_3_code(const block_t3_3 * x, const int j) {
    const int c = j >> 5;
    const int i = (j >> 2) & 7;
    const int k = j & 3;
    int b;
    int n;
    if (i <= 4) {
        b = 2 + 4*c + k;  n = i;
    } else if (i <= 6) {
        b = 2 + 16 + 2*c + (i - 5);  n = k;
    } else if (k < 2) {
        b = 2 + 16 + 2*c + k;  n = 4;
    } else {
        b = c >> 1;  n = 2*(c & 1) + (k - 2);
    }
    const int m = n == 0 ? 1 : (n == 1 ? 3 : (n == 2 ? 9 : (n == 3 ? 27 : 81)));
    const int v = ((const uint8_t *) x)[4 + b];
    return ((((v * m) & 0xFF) * 3) >> 8) - 1;
}

static __device__ __forceinline__ void dequantize_t3_3(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_t3_3 * x = (const block_t3_3 *) vx + ib;
    const float d = x->d[iqs >> 6];
    // weights iqs and iqs + 1 of the block (iqs even)
    v.x = (float) t3_3_code(x, iqs + 0) * d;
    v.y = (float) t3_3_code(x, iqs + 1) * d;
}

// U9_1 (fork): trit (0..2) of weight j (0..127) in one part (qs: its 24 five-trit bytes, qh: its 2 four-trit bytes)
static __device__ __forceinline__ int u9_1_trit(const uint8_t * qs, const uint8_t * qh, const int j) {
    const int c = j >> 5;
    const int i = (j >> 2) & 7;
    const int k = j & 3;
    int v;
    int n;
    if (i <= 4) {
        v = qs[4*c + k];  n = i;
    } else if (i <= 6) {
        v = qs[16 + 2*c + (i - 5)];  n = k;
    } else if (k < 2) {
        v = qs[16 + 2*c + k];  n = 4;
    } else {
        v = qh[c >> 1];  n = 2*(c & 1) + (k - 2);
    }
    const int m = n == 0 ? 1 : (n == 1 ? 3 : (n == 2 ? 9 : (n == 3 ? 27 : 81)));
    return (((v * m) & 0xFF) * 3) >> 8;
}

static __device__ __forceinline__ void dequantize_u9_1(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_u9_1 * x = (const block_u9_1 *) vx + ib;
    const float d = x->d;
    // weights iqs and iqs + 1 of the block (iqs even): code = 3 t_a + t_b - 4
    v.x = (float) (3*u9_1_trit(x->qsa, x->qha, iqs + 0) + u9_1_trit(x->qsb, x->qhb, iqs + 0) - 4) * d;
    v.y = (float) (3*u9_1_trit(x->qsa, x->qha, iqs + 1) + u9_1_trit(x->qsb, x->qhb, iqs + 1) - 4) * d;
}

// U27_1 (fork): trit (0..2) of weight j (0..127) in one part (qs: its 24 five-trit bytes, qh: its 2 four-trit bytes)
static __device__ __forceinline__ int u27_1_trit(const uint8_t * qs, const uint8_t * qh, const int j) {
    const int c = j >> 5;
    const int i = (j >> 2) & 7;
    const int k = j & 3;
    int v;
    int n;
    if (i <= 4) {
        v = qs[4*c + k];  n = i;
    } else if (i <= 6) {
        v = qs[16 + 2*c + (i - 5)];  n = k;
    } else if (k < 2) {
        v = qs[16 + 2*c + k];  n = 4;
    } else {
        v = qh[c >> 1];  n = 2*(c & 1) + (k - 2);
    }
    const int m = n == 0 ? 1 : (n == 1 ? 3 : (n == 2 ? 9 : (n == 3 ? 27 : 81)));
    return (((v * m) & 0xFF) * 3) >> 8;
}

static __device__ __forceinline__ int u27_1_code(const block_u27_1 * x, const int j) {
    return 9*u27_1_trit(x->qsa, x->qha, j) + 3*u27_1_trit(x->qsb, x->qhb, j) + u27_1_trit(x->qsc, x->qhc, j) - 13;
}

static __device__ __forceinline__ void dequantize_u27_1(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_u27_1 * x = (const block_u27_1 *) vx + ib;
    const float d = x->d;
    // weights iqs and iqs + 1 of the block (iqs even): the integer code times d, one fp32 multiply (exact)
    v.x = (float) u27_1_code(x, iqs + 0) * d;
    v.y = (float) u27_1_code(x, iqs + 1) * d;
}

// U27_2 (fork): the code -13..13 of weight j (0..127): the 5-bit field at bits 5j..5j+4 of the block, minus 13
static __device__ __forceinline__ int u27_2_code(const block_u27_2 * x, const int j) {
    const int p  = 5*j;
    const int sh = p & 15;
    uint32_t v = (uint32_t) x->q[p >> 4] >> sh;
    if (sh > 11) {
        v |= (uint32_t) x->q[(p >> 4) + 1] << (16 - sh);
    }
    return (int) (v & 31u) - 13;
}

static __device__ __forceinline__ void dequantize_u27_2(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_u27_2 * x = (const block_u27_2 *) vx + ib;
    const float d = x->d;
    // weights iqs and iqs + 1 of the block (iqs even): the integer code times d, one fp32 multiply (exact)
    v.x = (float) u27_2_code(x, iqs + 0) * d;
    v.y = (float) u27_2_code(x, iqs + 1) * d;
}

// U81_1 (fork): the code -40..40 of weight j (0..127): four parts, each laid out as a part of U27_1
static __device__ __forceinline__ int u81_1_code(const block_u81_1 * x, const int j) {
    return 27*u27_1_trit(x->qsa, x->qha, j) + 9*u27_1_trit(x->qsb, x->qhb, j) + 3*u27_1_trit(x->qsc, x->qhc, j) +
           u27_1_trit(x->qse, x->qhe, j) - 40;
}

static __device__ __forceinline__ void dequantize_u81_1(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_u81_1 * x = (const block_u81_1 *) vx + ib;
    const float d = x->d;

    v.x = (float) u81_1_code(x, iqs + 0) * d;
    v.y = (float) u81_1_code(x, iqs + 1) * d;
}

// T3_2 (fork): code (-1..1) of weight j (0..511) of a block: sub-block j / 128, then the 28-byte ternary type's (id 63)
// byte and digit (see ggml-common.h)
static __device__ __forceinline__ int t3_2_code(const block_t3_2 * x, const int j) {
    const int s = j >> 7;
    const int c = (j >> 5) & 3;
    const int i = (j >> 2) & 7;
    const int l = j & 3;
    const uint8_t * qs = x->qs[s];
    int v;
    int n;
    if (i <= 4) {
        v = qs[4*c + l];  n = i;
    } else if (i <= 6) {
        v = qs[16 + 2*c + (i - 5)];  n = l;
    } else if (l < 2) {
        v = qs[16 + 2*c + l];  n = 4;
    } else {
        v = x->qh[s][c >> 1];  n = 2*(c & 1) + (l - 2);
    }
    const int m = n == 0 ? 1 : (n == 1 ? 3 : (n == 2 ? 9 : (n == 3 ? 27 : 81)));
    return ((((v * m) & 0xFF) * 3) >> 8) - 1;
}

static __device__ __forceinline__ void dequantize_t3_2(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_t3_2 * x = (const block_t3_2 *) vx + ib;
    // weights iqs and iqs + 1 of the block (iqs even: the same sub-block): code * D[k], one exact fp32 product
    const float d = t3_2_grid[x->k[iqs >> 7]];
    v.x = (float) t3_2_code(x, iqs + 0) * d;
    v.y = (float) t3_2_code(x, iqs + 1) * d;
}

// T3_4 (fork): weights iqs and iqs + 1 (iqs even: the same sub-block) of a block; a sub-block's trit bytes are laid out
// as a U9_1 part's. Byte reads only: the blocks are 2-byte aligned.
static __device__ __forceinline__ void dequantize_t3_4(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_t3_4 * x = (const block_t3_4 *) vx + ib;
    const int s = iqs >> 7;
    const int j = iqs & 127;
    const float d = t3_2_grid[x->k[s]];
    v.x = (float) (u9_1_trit(x->qs[s], x->qh[s], j + 0) - 1) * d;
    v.y = (float) (u9_1_trit(x->qs[s], x->qh[s], j + 1) - 1) * d;
}

// U9_2 (fork): weights iqs and iqs + 1 (iqs even: the same sub-block) of a block: code = 3 t_a + t_b - 4 of the
// sub-block's U9_1 parts, times D[k]. Byte reads only: the blocks are 2-byte aligned.
static __device__ __forceinline__ void dequantize_u9_2(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_u9_2 * x = (const block_u9_2 *) vx + ib;
    const int s = iqs >> 7;
    const int j = iqs & 127;
    const block_u9_2_sub * xs = &x->s[s];
    const float d = t3_2_grid[x->k[s]];
    v.x = (float) (3*u9_1_trit(xs->qsa, xs->qha, j + 0) + u9_1_trit(xs->qsb, xs->qhb, j + 0) - 4) * d;
    v.y = (float) (3*u9_1_trit(xs->qsa, xs->qha, j + 1) + u9_1_trit(xs->qsb, xs->qhb, j + 1) - 4) * d;
}

// The coded types (fork): weights iqs and iqs + 1 (iqs even: the same chunk of 32). The whole chunk is decoded for the two, which the
// few rows of a token table bear
template <ggml_type type>
static __device__ __forceinline__ void dequantize_coded(const void * vx, const int64_t ib, const int iqs, float2 & v){
    int w[8];
    const float d = coded_decode_chunk_values<type>((const char *) vx + ib*ggml_cuda_type_traits<type>::bs, iqs >> 7, (iqs >> 5) & 3, w);
    const int8_t * c = (const int8_t *) w + (iqs & 31);
    v.x = (float) c[0] * d;
    v.y = (float) c[1] * d;
}

static __device__ __forceinline__ void dequantize_q2_0(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q2_0 * x = (const block_q2_0 *) vx;

    const float d = x[ib].d;

    // Q2_0: 2 bits per element, 4 elements per byte.
    // Stored code c in {0,1,2,3} maps to symbol s = c - 1 in {-1, 0, +1, +2}.
    const int byte_index_0 = iqs / 4;
    const int bit_offset_0 = (iqs % 4) * 2;

    const int byte_index_1 = (iqs + 1) / 4;
    const int bit_offset_1 = ((iqs + 1) % 4) * 2;

    const int c0 = (x[ib].qs[byte_index_0] >> bit_offset_0) & 0x3;
    const int c1 = (x[ib].qs[byte_index_1] >> bit_offset_1) & 0x3;

    v.x = (c0 - 1) * d;
    v.y = (c1 - 1) * d;
}

// P5_2 (fork): P5_1's scalar code (the code bytes are at the same offsets) with weight iqs's scale d[iqs / 64]
static __device__ __forceinline__ void dequantize_p5_2(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_p5_2 * x = (const block_p5_2 *) vx + ib;
    const float d = x->d[iqs >> 6];
    v.x = p5_1_code((const block_p5_1 *) x, iqs + 0) * d;
    v.y = p5_1_code((const block_p5_1 *) x, iqs + 1) * d;
}

// P5_4 / T3_7 (fork): ib a 128-weight unit of a row-contiguous tensor (5 to a block), iqs an even weight of the unit
static __device__ __forceinline__ void dequantize_p5_4(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const uint8_t * b = p5_4_block(vx, ib);
    const int w = 128*(int) (ib % 5) + iqs;
    int q[8];
    p5_4_unpack_chunk(b, w >> 5, q);
    const int r = w & 31;
    const float d = ((const half *) b)[w >> 6];
    v.x = (((q[r >> 2] >> (8*(r & 3))) & 0xFF) - 2) * d;
    v.y = (((q[(r + 1) >> 2] >> (8*((r + 1) & 3))) & 0xFF) - 2) * d;
}

static __device__ __forceinline__ void dequantize_t3_7(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const uint8_t * b = (const uint8_t *) vx + (size_t) (ib / 5) * sizeof(block_t3_7);
    const int w = 128*(int) (ib % 5) + iqs;
    int q[8];
    t3_7_decode_chunk<false>(b, w >> 5, q);
    const int r = w & 31;
    const float d = ((const half *) b)[w >> 6];
    v.x = (float) (((q[r >> 2] >> (8*(r & 3))) & 0xFF) - 1) * d;
    v.y = (float) (((q[(r + 1) >> 2] >> (8*((r + 1) & 3))) & 0xFF) - 1) * d;
}

static __device__ __forceinline__ void dequantize_p5_1(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_p5_1 * x = (const block_p5_1 *) vx + ib;
    const float d = x->d;
    // weights iqs and iqs + 1 of the block
    v.x = p5_1_code(x, iqs + 0) * d;
    v.y = p5_1_code(x, iqs + 1) * d;
}

static __device__ __forceinline__ void dequantize_p5_0(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_p5_0 * x = (const block_p5_0 *) vx;
    const float d = x[ib].d;
    // weights iqs and iqs + 1 of the block (iqs even, so both in the same half)
    const int h  = iqs / 32;
    const int j0 = iqs % 32;
    const int j1 = j0 + 1;
    v.x = p5_0_code(x[ib].qs[h*P5_0_HALF_BYTES + j0/3], j0 % 3) * d;
    v.y = p5_0_code(x[ib].qs[h*P5_0_HALF_BYTES + j1/3], j1 % 3) * d;
}

static __device__ __forceinline__ int tq1_0_symbol(const block_tq1_0 * x, const int e) {
    constexpr int pow3[5] = {1, 3, 9, 27, 81};
    int b;
    int n;

    if (e < 160) {
        b = x->qs[e % 32];
        n = e / 32;
    } else if (e < 240) {
        b = x->qs[32 + (e - 160) % 16];
        n = (e - 160) / 16;
    } else {
        b = x->qh[(e - 240) % 4];
        n = (e - 240) / 4;
    }

    const int y = (b * pow3[n]) & 0xFF;
    return ((y * 3) >> 8) - 1;
}

static __device__ __forceinline__ void dequantize_tq1_0(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_tq1_0 * x = (const block_tq1_0 *) vx;

    const float d = x[ib].d;

    v.x = tq1_0_symbol(x + ib, iqs + 0) * d;
    v.y = tq1_0_symbol(x + ib, iqs + 1) * d;
}

static __device__ __forceinline__ void dequantize_tq2_0(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_tq2_0 * x = (const block_tq2_0 *) vx;

    const float d = x[ib].d;
    const int shift = 2 * ((iqs >> 5) & 3);
    const int base  = 32 * (iqs >> 7) + (iqs & 31);

    v.x = (((x[ib].qs[base + 0] >> shift) & 3) - 1) * d;
    v.y = (((x[ib].qs[base + 1] >> shift) & 3) - 1) * d;
}

static __device__ __forceinline__ void dequantize_q4_0(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q4_0 * x = (const block_q4_0 *) vx;

    const float d = x[ib].d;

    const int vui = x[ib].qs[iqs];

    v.x = vui & 0xF;
    v.y = vui >> 4;

    v.x = (v.x - 8.0f) * d;
    v.y = (v.y - 8.0f) * d;
}

static __device__ __forceinline__ void dequantize_q4_1(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q4_1 * x = (const block_q4_1 *) vx;

    const float2 dm = __half22float2(x[ib].dm);

    const int vui = x[ib].qs[iqs];

    v.x = vui & 0xF;
    v.y = vui >> 4;

    v.x = (v.x * dm.x) + dm.y;
    v.y = (v.y * dm.x) + dm.y;
}

static __device__ __forceinline__ void dequantize_q5_0(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q5_0 * x = (const block_q5_0 *) vx;

    const float d = x[ib].d;

    uint32_t qh;
    memcpy(&qh, x[ib].qh, sizeof(qh));

    const int xh_0 = ((qh >> (iqs +  0)) << 4) & 0x10;
    const int xh_1 = ((qh >> (iqs + 12))     ) & 0x10;

    v.x = ((x[ib].qs[iqs] & 0xf) | xh_0);
    v.y = ((x[ib].qs[iqs] >>  4) | xh_1);

    v.x = (v.x - 16.0f) * d;
    v.y = (v.y - 16.0f) * d;
}

static __device__ __forceinline__ void dequantize_q5_1(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q5_1 * x = (const block_q5_1 *) vx;

    const float2 dm = __half22float2(x[ib].dm);

    uint32_t qh;
    memcpy(&qh, x[ib].qh, sizeof(qh));

    const int xh_0 = ((qh >> (iqs +  0)) << 4) & 0x10;
    const int xh_1 = ((qh >> (iqs + 12))     ) & 0x10;

    v.x = ((x[ib].qs[iqs] & 0xf) | xh_0);
    v.y = ((x[ib].qs[iqs] >>  4) | xh_1);

    v.x = (v.x * dm.x) + dm.y;
    v.y = (v.y * dm.x) + dm.y;
}

static __device__ __forceinline__ void dequantize_q8_0(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q8_0 * x = (const block_q8_0 *) vx;

    const float d = x[ib].d;

    v.x = x[ib].qs[iqs + 0];
    v.y = x[ib].qs[iqs + 1];

    v.x *= d;
    v.y *= d;
}

//================================== k-quants

// Each call dequantizes one super-block of QK_K values into y using the
// thread layout of the caller: 32 threads for q4_K, 64 threads otherwise.

template<typename dst_t>
static __device__ __forceinline__ void dequantize_q2_K(const void * vx, const int64_t ib, dst_t * yy, const int tid) {
    const block_q2_K * x = (const block_q2_K *) vx;

    const int64_t n   = tid/32;
    const int64_t l   = tid - 32*n;
    const int64_t is  = 8*n + l/16;

    const uint8_t q = x[ib].qs[32*n + l];
    dst_t * y = yy + 128*n;

    float dall = __low2half(x[ib].dm);
    float dmin = __high2half(x[ib].dm);
    y[l+ 0] = ggml_cuda_cast<dst_t>(dall * (x[ib].scales[is+0] & 0xF) * ((q >> 0) & 3) - dmin * (x[ib].scales[is+0] >> 4));
    y[l+32] = ggml_cuda_cast<dst_t>(dall * (x[ib].scales[is+2] & 0xF) * ((q >> 2) & 3) - dmin * (x[ib].scales[is+2] >> 4));
    y[l+64] = ggml_cuda_cast<dst_t>(dall * (x[ib].scales[is+4] & 0xF) * ((q >> 4) & 3) - dmin * (x[ib].scales[is+4] >> 4));
    y[l+96] = ggml_cuda_cast<dst_t>(dall * (x[ib].scales[is+6] & 0xF) * ((q >> 6) & 3) - dmin * (x[ib].scales[is+6] >> 4));
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_q3_K(const void * vx, const int64_t ib, dst_t * yy, const int tid) {
    const block_q3_K * x = (const block_q3_K *) vx;

    const int64_t r = tid/4;
    const int64_t t = r/2;
    const int64_t is0 = r%2;
    const int64_t l0 = 16*is0 + 4*(tid%4);
    const int64_t n = t / 4;
    const int64_t j = t - 4*n;

    uint8_t m = 1 << (4*n + j);
    int64_t is = 8*n + 2*j + is0;
    int shift = 2*j;

    int8_t us = is <  4 ? (x[ib].scales[is-0] & 0xF) | (((x[ib].scales[is+8] >> 0) & 3) << 4) :
                is <  8 ? (x[ib].scales[is-0] & 0xF) | (((x[ib].scales[is+4] >> 2) & 3) << 4) :
                is < 12 ? (x[ib].scales[is-8] >>  4) | (((x[ib].scales[is+0] >> 4) & 3) << 4) :
                          (x[ib].scales[is-8] >>  4) | (((x[ib].scales[is-4] >> 6) & 3) << 4);
    float d_all = x[ib].d;
    float dl = d_all * (us - 32);

    dst_t * y = yy + 128*n + 32*j;
    const uint8_t * q = x[ib].qs + 32*n;
    const uint8_t * hm = x[ib].hmask;

    for (int l = l0; l < l0+4; ++l) {
        y[l] = ggml_cuda_cast<dst_t>(dl * ((int8_t)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4)));
    }
}

static inline __device__ void get_scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63; m = q[j + 4] & 63;
    } else {
        d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
        m = (q[j+4] >>  4) | ((q[j-0] >> 6) << 4);
    }
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_q4_K(const void * vx, const int64_t ib, dst_t * yy, const int tid) {
    const block_q4_K * x = (const block_q4_K *) vx;

    // assume 32 threads
    const int64_t il  = tid/8;
    const int64_t ir  = tid%8;
    const int64_t is  = 2*il;
    const int64_t n   = 4;

    dst_t * y = yy + 64*il + n*ir;

    const float dall = __low2half(x[ib].dm);
    const float dmin = __high2half(x[ib].dm);

    const uint8_t * q = x[ib].qs + 32*il + n*ir;

    uint8_t sc, m;
    get_scale_min_k4(is + 0, x[ib].scales, sc, m);
    const float d1 = dall * sc; const float m1 = dmin * m;
    get_scale_min_k4(is + 1, x[ib].scales, sc, m);
    const float d2 = dall * sc; const float m2 = dmin * m;
    for (int l = 0; l < n; ++l) {
        y[l + 0] = ggml_cuda_cast<dst_t>(d1 * (q[l] & 0xF) - m1);
        y[l +32] = ggml_cuda_cast<dst_t>(d2 * (q[l] >>  4) - m2);
    }
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_q5_K(const void * vx, const int64_t ib, dst_t * yy, const int tid) {
    const block_q5_K * x = (const block_q5_K *) vx;

    // assume 64 threads - this is very slightly better than the one below
    const int64_t il  = tid/16;   // il is in 0...3
    const int64_t ir  = tid%16;   // ir is in 0...15
    const int64_t is  = 2*il;     // is is in 0...6

    dst_t * y = yy + 64*il + 2*ir;

    const float dall = __low2half(x[ib].dm);
    const float dmin = __high2half(x[ib].dm);

    const uint8_t * ql = x[ib].qs + 32*il + 2*ir;
    const uint8_t * qh = x[ib].qh + 2*ir;

    uint8_t sc, m;
    get_scale_min_k4(is + 0, x[ib].scales, sc, m);
    const float d1 = dall * sc; const float m1 = dmin * m;
    get_scale_min_k4(is + 1, x[ib].scales, sc, m);
    const float d2 = dall * sc; const float m2 = dmin * m;

    uint8_t   hm  = 1 << (2*il);
    y[ 0] = ggml_cuda_cast<dst_t>(d1 * ((ql[ 0] & 0xF) + (qh[ 0] & hm ? 16 : 0)) - m1);
    y[ 1] = ggml_cuda_cast<dst_t>(d1 * ((ql[ 1] & 0xF) + (qh[ 1] & hm ? 16 : 0)) - m1);
    hm <<= 1;
    y[32] = ggml_cuda_cast<dst_t>(d2 * ((ql[ 0] >>  4) + (qh[ 0] & hm ? 16 : 0)) - m2);
    y[33] = ggml_cuda_cast<dst_t>(d2 * ((ql[ 1] >>  4) + (qh[ 1] & hm ? 16 : 0)) - m2);
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_q6_K(const void * vx, const int64_t ib, dst_t * yy, const int tid) {
    const block_q6_K * x = (const block_q6_K *) vx;

    // assume 64 threads - this is very slightly better than the one below
    const int64_t ip  = tid/32;   // ip is 0 or 1
    const int64_t il  = tid - 32*ip; // 0...32
    const int64_t is  = 8*ip + il/16;

    dst_t * y = yy + 128*ip + il;

    const float d = x[ib].d;

    const uint8_t * ql = x[ib].ql + 64*ip + il;
    const uint8_t   qh = x[ib].qh[32*ip + il];
    const int8_t  * sc = x[ib].scales + is;

    y[ 0] = ggml_cuda_cast<dst_t>(d * sc[0] * ((int8_t)((ql[ 0] & 0xF) | (((qh >> 0) & 3) << 4)) - 32));
    y[32] = ggml_cuda_cast<dst_t>(d * sc[2] * ((int8_t)((ql[32] & 0xF) | (((qh >> 2) & 3) << 4)) - 32));
    y[64] = ggml_cuda_cast<dst_t>(d * sc[4] * ((int8_t)((ql[ 0]  >> 4) | (((qh >> 4) & 3) << 4)) - 32));
    y[96] = ggml_cuda_cast<dst_t>(d * sc[6] * ((int8_t)((ql[32]  >> 4) | (((qh >> 6) & 3) << 4)) - 32));
}

//================================== i-quants

// Each call dequantizes one super-block of QK_K values into y with 32
// threads; iq4_nl packs QK_K/QK4_NL sub-blocks per super-block.

template<typename dst_t>
static __device__ __forceinline__ void dequantize_iq2_xxs(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {

    const block_iq2_xxs * x = (const block_iq2_xxs  *) vx;

    const int64_t il = tid/8; // 0...3
    const int64_t ib = tid%8; // 0...7
    dst_t * y = yy + 32*ib + 8*il;
    const uint16_t * q2 = x[ibs].qs + 4*ib;
    const uint8_t  * aux8 = (const uint8_t *)q2;
    const uint8_t  * grid = (const uint8_t *)(iq2xxs_grid + aux8[il]);
    const uint32_t aux32 = q2[2] | (q2[3] << 16);
    const float d = (float)x[ibs].d * (0.5f + (aux32 >> 28)) * 0.25f;
    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7*il) & 127];
    for (int j = 0; j < 8; ++j) {
        y[j] = ggml_cuda_cast<dst_t>(d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
    }
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_iq2_xs(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {

    const block_iq2_xs * x = (const block_iq2_xs *) vx;

    const int64_t il = tid/8; // 0...3
    const int64_t ib = tid%8; // 0...7
    dst_t * y = yy + 32*ib + 8*il;
    const uint16_t * q2 = x[ibs].qs + 4*ib;
    const uint8_t  * grid = (const uint8_t *)(iq2xs_grid + (q2[il] & 511));
    const float d = (float)x[ibs].d * (0.5f + ((x[ibs].scales[ib] >> 4*(il/2)) & 0xf)) * 0.25f;
    const uint8_t signs = ksigns_iq2xs[q2[il] >> 9];
    for (int j = 0; j < 8; ++j) {
        y[j] = ggml_cuda_cast<dst_t>(d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
    }
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_iq2_s(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {

    const block_iq2_s * x = (const block_iq2_s *) vx;

    const int64_t il = tid/8; // 0...3
    const int64_t ib = tid%8; // 0...7
    dst_t * y = yy + 32*ib + 8*il;
    const uint8_t * grid = (const uint8_t *)(iq2s_grid + (x[ibs].qs[4*ib+il] | ((x[ibs].qh[ib] << (8-2*il)) & 0x300)));
    const float d = (float)x[ibs].d * (0.5f + ((x[ibs].scales[ib] >> 4*(il/2)) & 0xf)) * 0.25f;
    const uint8_t signs = x[ibs].qs[QK_K/8+4*ib+il];
    for (int j = 0; j < 8; ++j) {
        y[j] = ggml_cuda_cast<dst_t>(d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
    }
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_iq3_xxs(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {

    const block_iq3_xxs * x = (const block_iq3_xxs  *) vx;

    const int64_t il = tid/8; // 0...3
    const int64_t ib = tid%8; // 0...7
    dst_t * y = yy + 32*ib + 8*il;
    const uint8_t  * q3 = x[ibs].qs + 8*ib;
    const uint16_t * gas = (const uint16_t *)(x[ibs].qs + QK_K/4) + 2*ib;
    const uint8_t  * grid1 = (const uint8_t *)(iq3xxs_grid + q3[2*il+0]);
    const uint8_t  * grid2 = (const uint8_t *)(iq3xxs_grid + q3[2*il+1]);
    const uint32_t aux32 = gas[0] | (gas[1] << 16);
    const float d = (float)x[ibs].d * (0.5f + (aux32 >> 28)) * 0.5f;
    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7*il) & 127];
    for (int j = 0; j < 4; ++j) {
        y[j+0] = ggml_cuda_cast<dst_t>(d * grid1[j] * (signs & kmask_iq2xs[j+0] ? -1.f : 1.f));
        y[j+4] = ggml_cuda_cast<dst_t>(d * grid2[j] * (signs & kmask_iq2xs[j+4] ? -1.f : 1.f));
    }
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_iq3_s(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {

    const block_iq3_s * x = (const block_iq3_s *) vx;

    const int64_t il = tid/8; // 0...3
    const int64_t ib = tid%8; // 0...7
    dst_t * y = yy + 32*ib + 8*il;
    const uint8_t * qs = x[ibs].qs + 8*ib;
    const uint8_t * grid1 = (const uint8_t *)(iq3s_grid + (qs[2*il+0] | ((x[ibs].qh[ib] << (8-2*il)) & 256)));
    const uint8_t * grid2 = (const uint8_t *)(iq3s_grid + (qs[2*il+1] | ((x[ibs].qh[ib] << (7-2*il)) & 256)));
    const float d = (float)x[ibs].d * (1 + 2*((x[ibs].scales[ib/2] >> 4*(ib%2)) & 0xf));
    const uint8_t signs = x[ibs].signs[4*ib + il];
    for (int j = 0; j < 4; ++j) {
        y[j+0] = ggml_cuda_cast<dst_t>(d * grid1[j] * (signs & kmask_iq2xs[j+0] ? -1.f : 1.f));
        y[j+4] = ggml_cuda_cast<dst_t>(d * grid2[j] * (signs & kmask_iq2xs[j+4] ? -1.f : 1.f));
    }
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_iq1_s(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {

    const block_iq1_s * x = (const block_iq1_s  *) vx;

    const int64_t il = tid/8; // 0...3
    const int64_t ib = tid%8; // 0...7
    dst_t * y = yy + 32*ib + 8*il;
    const float delta = x[ibs].qh[ib] & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA;
    const float d = (float)x[ibs].d * (2*((x[ibs].qh[ib] >> 12) & 7) + 1);
    uint32_t grid32[2]; const int8_t * q = (const int8_t *)grid32;
    grid32[0] = iq1s_grid_gpu[x[ibs].qs[4*ib+il] | (((x[ibs].qh[ib] >> 3*il) & 7) << 8)];
    grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
    grid32[0] &= 0x0f0f0f0f;
    for (int j = 0; j < 8; ++j) {
        y[j] = ggml_cuda_cast<dst_t>(d * (q[j] + delta));
    }
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_iq1_m(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {

    const block_iq1_m * x = (const block_iq1_m  *) vx;

    const int64_t il = tid/8; // 0...3
    const int64_t ib = tid%8; // 0...7
    dst_t * y = yy + 32*ib + 8*il;
    const uint16_t * sc = (const uint16_t *)x[ibs].scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const int64_t ib16 = 2*ib + il/2; // sc[ib16/4] >> 3*(ib16%4) -> sc[ib/2] >> 3*((2*ib+il/2)%4);
    const float d = (float)scale.f16 * (2*((sc[ib16/4] >> 3*(ib16%4)) & 0x7) + 1);
    const float delta = x[ibs].qh[2*ib+il/2] & (0x08 << 4*(il%2)) ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA;
    uint32_t grid32[2]; const int8_t * q = (const int8_t *)grid32;
    grid32[0] = iq1s_grid_gpu[x[ibs].qs[4*ib+il] | (((x[ibs].qh[2*ib+il/2] >> 4*(il%2)) & 7) << 8)];
    grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
    grid32[0] &= 0x0f0f0f0f;
    for (int j = 0; j < 8; ++j) {
        y[j] = ggml_cuda_cast<dst_t>(d * (q[j] + delta));
    }
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_iq4_nl(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {

    const block_iq4_nl * x = (const block_iq4_nl *) vx + ibs*(QK_K/QK4_NL);

    const int64_t il = tid/8; // 0...3
    const int64_t ib = tid%8; // 0...7
    dst_t * y = yy + 32*ib + 4*il;
    const uint8_t  * q4 = x[ib].qs + 4*il;
    const float d = (float)x[ib].d;
    for (int j = 0; j < 4; ++j) {
        y[j+ 0] = ggml_cuda_cast<dst_t>(d * kvalues_iq4nl[q4[j] & 0xf]);
        y[j+16] = ggml_cuda_cast<dst_t>(d * kvalues_iq4nl[q4[j] >>  4]);
    }
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_iq4_xs(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {
    const block_iq4_xs * x = (const block_iq4_xs *)vx;

    const int64_t il = tid/8; // 0...3
    const int64_t ib = tid%8; // 0...7
    dst_t * y = yy + 32*ib + 4*il;
    const uint8_t  * q4 = x[ibs].qs + 16*ib + 4*il;
    const float d = (float)x[ibs].d * ((((x[ibs].scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((x[ibs].scales_h >> 2*ib) & 3) << 4)) - 32);
    for (int j = 0; j < 4; ++j) {
        y[j+ 0] = ggml_cuda_cast<dst_t>(d * kvalues_iq4nl[q4[j] & 0xf]);
        y[j+16] = ggml_cuda_cast<dst_t>(d * kvalues_iq4nl[q4[j] >>  4]);
    }
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_mxfp4(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {

    const block_mxfp4 * x = (const block_mxfp4 *) vx + ibs*(QK_K/QK_MXFP4);

    const int64_t il = tid/8; // 0...3
    const int64_t ib = tid%8; // 0...7
    dst_t * y = yy + 32*ib + 4*il;
    const uint8_t  * q4 = x[ib].qs + 4*il;
    const float d = ggml_cuda_e8m0_to_fp32(x[ib].e);
    for (int j = 0; j < 4; ++j) {
        y[j+ 0] = ggml_cuda_cast<dst_t>(d * kvalues_mxfp4[q4[j] & 0xf]*0.5f);
        y[j+16] = ggml_cuda_cast<dst_t>(d * kvalues_mxfp4[q4[j] >>  4]*0.5f);
    }
}
