#pragma once

#include "common-math.cuh"

#include <cstdint>
#include <type_traits>

static __device__ __forceinline__ int get_int_b1(const void * x, const int & i32) {
    const uint8_t * x8 = (const uint8_t *) x;

    int x32  = x8[4*i32 + 0] <<  0;
    x32     |= x8[4*i32 + 1] <<  8;
    x32     |= x8[4*i32 + 2] << 16;
    x32     |= x8[4*i32 + 3] << 24;

    return x32;
}

static __device__ __forceinline__ int get_int_b2(const void * x, const int & i32) {
    const uint16_t * x16 = (const uint16_t *) x; // assume at least 2 byte alignment

    int x32  = x16[2*i32 + 0] <<  0;
    x32     |= x16[2*i32 + 1] << 16;

    return x32;
}

static __device__ __forceinline__ int get_int_b4(const void * x, const int & i32) {
    return ((const int *) x)[i32]; // assume at least 4 byte alignment
}

// q4 contains 8 indices with 4 bit each.
// This function selects those bytes from table that are at those indices and returns them as int2.
// The first int contains the bytes with even indices in q4, the second int contains the bytes with odd indices in q4.
static __device__ __forceinline__ int2 get_int_from_table_16(const int & q4, const int8_t * table) {
#if defined(GGML_USE_HIP)
    // Load the 16-byte table into four 32-bit unsigned integers.
    const uint32_t *values = (const uint32_t *)table;

    const uint32_t q_even = q4;
    const uint32_t q_odd  = (q4 >> 4);

    // Perform lookups in the lower half of the table (indices 0-7).
    uint32_t v_even_low = ggml_hip_perm(values[1], values[0], q_even & 0x07070707);
    uint32_t v_odd_low  = ggml_hip_perm(values[1], values[0], q_odd & 0x07070707);

    // Perform lookups in the upper half of the table (indices 8-15).
    uint32_t v_even_high = ggml_hip_perm(values[3], values[2], q_even & 0x07070707);
    uint32_t v_odd_high  = ggml_hip_perm(values[3], values[2], q_odd & 0x07070707);

    // Select between the low and high results based on the MSB of each index nibble.
    uint32_t mask_even = 0x03020100 | ((q_even & 0x08080808) >> 1);
    uint32_t res_x     = ggml_hip_perm(v_even_high, v_even_low, mask_even);
    uint32_t mask_odd = 0x03020100 | ((q_odd & 0x08080808) >> 1);
    uint32_t res_y     = ggml_hip_perm(v_odd_high, v_odd_low, mask_odd);

    return make_int2(res_x, res_y);
#elif !defined(GGML_USE_MUSA)
    // CUDA does not have an instruction for selecting bytes with 4 bit indices.
    // However, __byte_perm is an instruction that selects bytes with 3 bit indices that can be used instead.
    const uint32_t * table32 = (const uint32_t *) table;

    // __byte_perm selects bytes based on the lower 16 bits in its third argument.
    // Therefore, do 2 iterations over the 32 bits in q4 with 0 and 16 shift.
    // To handle the fourth bit, first call _byte_perm both for the low and the high 64 bit of table, using the low 3 bits.
    // Then, call __byte_perm again to select from the low and high bytes based on the fourth bit.
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = (0x32103210 | ((q4 & 0x88888888) >> 1));
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;

        const uint32_t low  = __byte_perm(table32[0], table32[1], q4 >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
    }

    // tmp contains the bytes from tyble in the same order as the 4 bit indices in q4.
    // However, for the result we need ints with all even/odd 4 bit indices in q4.
    // Therefore, 2 more calls to __byte_perm to put the bytes in the correct order.
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
#else
    // Generic implementation.
    const int      q0_32  = (q4 >> 0) & 0x0F0F0F0F;
    const int8_t * q0_8   = (const int8_t *) &q0_32;
    const char4    val0_8 = make_char4(
        table[q0_8[0]], table[q0_8[1]], table[q0_8[2]], table[q0_8[3]]);

    const int      q1_32  = (q4 >> 4) & 0x0F0F0F0F;
    const int8_t * q1_8   = (const int8_t *) &q1_32;
    const char4    val1_8 = make_char4(
        table[q1_8[0]], table[q1_8[1]], table[q1_8[2]], table[q1_8[3]]);

    return make_int2(*((const int *) &val0_8), *((const int *) &val1_8));
#endif
}

static __device__ __forceinline__ uint32_t unpack_ksigns(const uint8_t v) {
    // v is a 7 bit int, with the 8th sign being encodable as popcnt
    // with xor we can "correct" the bit instead of having to mask
    const uint32_t p = __popc(v) & 1;
    const uint32_t s = v ^ p << 7;
    // broadcast over uint to allow for 0x08040201 / 0x80402010 as selectors
    return s * 0x01010101;
}

static __device__ __forceinline__ int ggml_cuda_tq1_0_pack_digits4(const int dlo, const int dhi) {
#if defined(GGML_USE_HIP)
    return ggml_hip_perm(dhi, dlo, 0x07030501);
#elif defined(GGML_USE_MUSA)
    return (((uint32_t) dlo >> 8) & 0x00FF00FF) | ((uint32_t) dhi & 0xFF00FF00);
#else
    return __byte_perm(dlo, dhi, 0x7351);
#endif // defined(GGML_USE_HIP)
}

// Extract four TQ1_0 base-3 digits (0..2) as packed bytes.
static __device__ __forceinline__ int ggml_cuda_tq1_0_digits4(const int b4, const int p3n) {
    const int wlo = ((b4     ) & 0x00FF00FF) * p3n;
    const int whi = ((b4 >> 8) & 0x00FF00FF) * p3n;

    const int dlo = (wlo & 0x00FF00FF) * 3;
    const int dhi = (whi & 0x00FF00FF) * 3;

    return ggml_cuda_tq1_0_pack_digits4(dlo, dhi);
}

static __device__ __forceinline__ int ggml_cuda_tq_funnelshift_r(
    const uint32_t lo, const uint32_t hi, const int odd) {
#if defined(GGML_USE_MUSA)
    return odd ? (int) ((lo >> 16) | (hi << 16)) : (int) lo;
#else
    return (int) __funnelshift_r(lo, hi, 16 * odd);
#endif // defined(GGML_USE_MUSA)
}

// Load 4 bytes from a 2-byte-aligned TQ block via 4-byte-aligned reads.
static __device__ __forceinline__ int ggml_cuda_tq_load_u32(
    const uint32_t * p, const int idx, const int odd) {
    const uint32_t p0 = p[idx];
    const uint32_t p1 = odd ? p[idx + 1] : 0u;
    return ggml_cuda_tq_funnelshift_r(p0, p1, odd);
}

static __device__ __forceinline__ int ggml_cuda_tq2_0_unpack4(const uint32_t q, const int shift) {
    const uint32_t indices = (q >> shift) & 0x03030303;
#ifdef GGML_USE_HIP
    return ggml_hip_perm(0x020100FF, 0x020100FF, indices);
#else
    return __vsub4(indices, 0x01010101);
#endif // GGML_USE_HIP
}

// The 6-bit scales 4*ksc .. 4*ksc + 3 of a q3_K block, minus 32, as int8.
static __device__ __forceinline__ int unpack_scales_q3_K(const uint8_t * scales, const int ksc) {
    const int sc_low  = (get_int_b2(scales, ksc % 2) >> (4 * (ksc / 2))) & 0x0F0F0F0F;
    const int sc_high = ((get_int_b2(scales, 2) >> (2 * ksc)) << 4) & 0x30303030;
    return __vsub4(sc_low | sc_high, 0x20202020);
}

static __device__ __forceinline__ int unpack_scales_q45_K(const int * scales, const int ksc) {
    // scale arrangement after the following two lines:
    //   - ksc == 0: sc0, sc1, sc2, sc3
    //   - ksc == 1: sc4, sc5, sc6, sc7
    //   - ksc == 2:  m0,  m1,  m2,  m3
    //   - ksc == 3:  m4,  m5,  m6,  m7
    return ((scales[(ksc%2) + (ksc!=0)] >> (4 * (ksc & (ksc/2)))) & 0x0F0F0F0F) | // lower 4 bits
           ((scales[ksc/2]              >> (2 * (ksc % 2)))       & 0x30303030);  // upper 2 bits
}

// T3_2 (fork): the fixed scale grid D[k] = fp32(2^((k - K0) / S)) * 2^-C, D[0] = 0 (S = 32, C = 0, K0 = 328: D[k] = fp32(2^((k - 328) / 32))), generated by
// t3_2_grid.py: the same literals as ggml-quants.c and ggml-cpu/quants.c (bit-identical). Plain device data, as the
// grids of the IQ types: a __constant__ array in this header gives every CUDA file of the backend a constant bank, and
// every kernel of the backend then runs longer, whether it reads the grid or not (H100: about 0.4 us a kernel, 4 % of
// a decode step of 1,300 kernels). Prefill with the MMQ tiles is not slower for it.
[[maybe_unused]] static const __device__ float t3_2_grid[256] = {
    0x0p+0f, 0x1.b7f770p-11f, 0x1.c199bep-11f, 0x1.cb720ep-11f, 0x1.d5818ep-11f, 0x1.dfc974p-11f,
    0x1.ea4afap-11f, 0x1.f50766p-11f, 0x1.000000p-10f, 0x1.059b0ep-10f, 0x1.0b5586p-10f, 0x1.11301ep-10f,
    0x1.172b84p-10f, 0x1.1d4874p-10f, 0x1.2387a6p-10f, 0x1.29e9e0p-10f, 0x1.306fe0p-10f, 0x1.371a74p-10f,
    0x1.3dea64p-10f, 0x1.44e086p-10f, 0x1.4bfdaep-10f, 0x1.5342b6p-10f, 0x1.5ab07ep-10f, 0x1.6247ecp-10f,
    0x1.6a09e6p-10f, 0x1.71f75ep-10f, 0x1.7a1148p-10f, 0x1.82589ap-10f, 0x1.8ace54p-10f, 0x1.93737cp-10f,
    0x1.9c4918p-10f, 0x1.a5503cp-10f, 0x1.ae89fap-10f, 0x1.b7f770p-10f, 0x1.c199bep-10f, 0x1.cb720ep-10f,
    0x1.d5818ep-10f, 0x1.dfc974p-10f, 0x1.ea4afap-10f, 0x1.f50766p-10f, 0x1.000000p-9f, 0x1.059b0ep-9f,
    0x1.0b5586p-9f, 0x1.11301ep-9f, 0x1.172b84p-9f, 0x1.1d4874p-9f, 0x1.2387a6p-9f, 0x1.29e9e0p-9f,
    0x1.306fe0p-9f, 0x1.371a74p-9f, 0x1.3dea64p-9f, 0x1.44e086p-9f, 0x1.4bfdaep-9f, 0x1.5342b6p-9f,
    0x1.5ab07ep-9f, 0x1.6247ecp-9f, 0x1.6a09e6p-9f, 0x1.71f75ep-9f, 0x1.7a1148p-9f, 0x1.82589ap-9f,
    0x1.8ace54p-9f, 0x1.93737cp-9f, 0x1.9c4918p-9f, 0x1.a5503cp-9f, 0x1.ae89fap-9f, 0x1.b7f770p-9f,
    0x1.c199bep-9f, 0x1.cb720ep-9f, 0x1.d5818ep-9f, 0x1.dfc974p-9f, 0x1.ea4afap-9f, 0x1.f50766p-9f,
    0x1.000000p-8f, 0x1.059b0ep-8f, 0x1.0b5586p-8f, 0x1.11301ep-8f, 0x1.172b84p-8f, 0x1.1d4874p-8f,
    0x1.2387a6p-8f, 0x1.29e9e0p-8f, 0x1.306fe0p-8f, 0x1.371a74p-8f, 0x1.3dea64p-8f, 0x1.44e086p-8f,
    0x1.4bfdaep-8f, 0x1.5342b6p-8f, 0x1.5ab07ep-8f, 0x1.6247ecp-8f, 0x1.6a09e6p-8f, 0x1.71f75ep-8f,
    0x1.7a1148p-8f, 0x1.82589ap-8f, 0x1.8ace54p-8f, 0x1.93737cp-8f, 0x1.9c4918p-8f, 0x1.a5503cp-8f,
    0x1.ae89fap-8f, 0x1.b7f770p-8f, 0x1.c199bep-8f, 0x1.cb720ep-8f, 0x1.d5818ep-8f, 0x1.dfc974p-8f,
    0x1.ea4afap-8f, 0x1.f50766p-8f, 0x1.000000p-7f, 0x1.059b0ep-7f, 0x1.0b5586p-7f, 0x1.11301ep-7f,
    0x1.172b84p-7f, 0x1.1d4874p-7f, 0x1.2387a6p-7f, 0x1.29e9e0p-7f, 0x1.306fe0p-7f, 0x1.371a74p-7f,
    0x1.3dea64p-7f, 0x1.44e086p-7f, 0x1.4bfdaep-7f, 0x1.5342b6p-7f, 0x1.5ab07ep-7f, 0x1.6247ecp-7f,
    0x1.6a09e6p-7f, 0x1.71f75ep-7f, 0x1.7a1148p-7f, 0x1.82589ap-7f, 0x1.8ace54p-7f, 0x1.93737cp-7f,
    0x1.9c4918p-7f, 0x1.a5503cp-7f, 0x1.ae89fap-7f, 0x1.b7f770p-7f, 0x1.c199bep-7f, 0x1.cb720ep-7f,
    0x1.d5818ep-7f, 0x1.dfc974p-7f, 0x1.ea4afap-7f, 0x1.f50766p-7f, 0x1.000000p-6f, 0x1.059b0ep-6f,
    0x1.0b5586p-6f, 0x1.11301ep-6f, 0x1.172b84p-6f, 0x1.1d4874p-6f, 0x1.2387a6p-6f, 0x1.29e9e0p-6f,
    0x1.306fe0p-6f, 0x1.371a74p-6f, 0x1.3dea64p-6f, 0x1.44e086p-6f, 0x1.4bfdaep-6f, 0x1.5342b6p-6f,
    0x1.5ab07ep-6f, 0x1.6247ecp-6f, 0x1.6a09e6p-6f, 0x1.71f75ep-6f, 0x1.7a1148p-6f, 0x1.82589ap-6f,
    0x1.8ace54p-6f, 0x1.93737cp-6f, 0x1.9c4918p-6f, 0x1.a5503cp-6f, 0x1.ae89fap-6f, 0x1.b7f770p-6f,
    0x1.c199bep-6f, 0x1.cb720ep-6f, 0x1.d5818ep-6f, 0x1.dfc974p-6f, 0x1.ea4afap-6f, 0x1.f50766p-6f,
    0x1.000000p-5f, 0x1.059b0ep-5f, 0x1.0b5586p-5f, 0x1.11301ep-5f, 0x1.172b84p-5f, 0x1.1d4874p-5f,
    0x1.2387a6p-5f, 0x1.29e9e0p-5f, 0x1.306fe0p-5f, 0x1.371a74p-5f, 0x1.3dea64p-5f, 0x1.44e086p-5f,
    0x1.4bfdaep-5f, 0x1.5342b6p-5f, 0x1.5ab07ep-5f, 0x1.6247ecp-5f, 0x1.6a09e6p-5f, 0x1.71f75ep-5f,
    0x1.7a1148p-5f, 0x1.82589ap-5f, 0x1.8ace54p-5f, 0x1.93737cp-5f, 0x1.9c4918p-5f, 0x1.a5503cp-5f,
    0x1.ae89fap-5f, 0x1.b7f770p-5f, 0x1.c199bep-5f, 0x1.cb720ep-5f, 0x1.d5818ep-5f, 0x1.dfc974p-5f,
    0x1.ea4afap-5f, 0x1.f50766p-5f, 0x1.000000p-4f, 0x1.059b0ep-4f, 0x1.0b5586p-4f, 0x1.11301ep-4f,
    0x1.172b84p-4f, 0x1.1d4874p-4f, 0x1.2387a6p-4f, 0x1.29e9e0p-4f, 0x1.306fe0p-4f, 0x1.371a74p-4f,
    0x1.3dea64p-4f, 0x1.44e086p-4f, 0x1.4bfdaep-4f, 0x1.5342b6p-4f, 0x1.5ab07ep-4f, 0x1.6247ecp-4f,
    0x1.6a09e6p-4f, 0x1.71f75ep-4f, 0x1.7a1148p-4f, 0x1.82589ap-4f, 0x1.8ace54p-4f, 0x1.93737cp-4f,
    0x1.9c4918p-4f, 0x1.a5503cp-4f, 0x1.ae89fap-4f, 0x1.b7f770p-4f, 0x1.c199bep-4f, 0x1.cb720ep-4f,
    0x1.d5818ep-4f, 0x1.dfc974p-4f, 0x1.ea4afap-4f, 0x1.f50766p-4f, 0x1.000000p-3f, 0x1.059b0ep-3f,
    0x1.0b5586p-3f, 0x1.11301ep-3f, 0x1.172b84p-3f, 0x1.1d4874p-3f, 0x1.2387a6p-3f, 0x1.29e9e0p-3f,
    0x1.306fe0p-3f, 0x1.371a74p-3f, 0x1.3dea64p-3f, 0x1.44e086p-3f, 0x1.4bfdaep-3f, 0x1.5342b6p-3f,
    0x1.5ab07ep-3f, 0x1.6247ecp-3f, 0x1.6a09e6p-3f, 0x1.71f75ep-3f, 0x1.7a1148p-3f, 0x1.82589ap-3f,
    0x1.8ace54p-3f, 0x1.93737cp-3f, 0x1.9c4918p-3f, 0x1.a5503cp-3f,
};

// P5_1 (fork): the high bytes of the four 16-bit lanes of te, to as [te.b1, to.b1, te.b3, to.b3] (one PRMT on CUDA;
// HIP / MUSA, untested, get the equivalent shift-and-mask, as stock code keeps __byte_perm off those builds).
static __device__ __forceinline__ uint32_t p5_1_hi_bytes(const uint32_t te, const uint32_t to) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return ((te >> 8) & 0x00FF00FFu) | (to & 0xFF00FF00u);
#else
    return __byte_perm(te, to, 0x7351);
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
}

// P5_1 (fork): the 32 codes of chunk c (0..3) as 8 ints of 4 unsigned digits u = code + 2 (0..4); int k holds chunk
// weights 4k..4k+3 (byte j = weight 4k+j), so it pairs with get_int_b4(q8_1.qs, k). SWAR: two 16-bit lanes a register,
// t = 5*f never carries across a lane, the digit is a lane's high byte. Needs the block 4-byte aligned (40-byte blocks).
static __device__ __forceinline__ void p5_1_unpack_chunk(const block_p5_1 * __restrict__ bp, const int c, int * __restrict__ out) {
    const uint32_t * w = (const uint32_t *) bp;
    const uint32_t ga = w[2*c + 0];
    const uint32_t gb = w[2*c + 1];
    const uint32_t h0 = w[8];
    const uint32_t h1 = w[9]; // bits 16..31 are d

    uint32_t e = ga & 0x00FE00FEu;
    uint32_t o = (ga >> 8) & 0x00FE00FEu;
#pragma unroll
    for (int n = 0; n < 3; ++n) {
        const uint32_t te = 5u*e;
        const uint32_t to = 5u*o;
        out[n] = (int) p5_1_hi_bytes(te, to);
        e = te & 0x00FF00FFu;
        o = to & 0x00FF00FFu;
    }
    e = gb & 0x00FE00FEu;
    o = (gb >> 8) & 0x00FE00FEu;
#pragma unroll
    for (int n = 0; n < 3; ++n) {
        const uint32_t te = 5u*e;
        const uint32_t to = 5u*o;
        out[3 + n] = (int) p5_1_hi_bytes(te, to);
        e = te & 0x00FF00FFu;
        o = to & 0x00FF00FFu;
    }
    // pairs: lane j = P_j << 3, P_j = bit 0 of byte j of A | bit 0 of byte j of B << 1 | 3 bits of H << 2
    const uint32_t hc = (uint32_t) ((((uint64_t) h1 << 32) | h0) >> (12*c));
    e = (((hc & 0x1C7u)*0x8020u) & 0x00E000E0u) | ((ga & 0x00010001u) << 3) | ((gb & 0x00010001u) << 4);
    o = (((hc & 0xE38u)*0x1004u) & 0x00E000E0u) | (((ga >> 8) & 0x00010001u) << 3) | (((gb >> 8) & 0x00010001u) << 4);
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint32_t te = 5u*e;
        const uint32_t to = 5u*o;
        out[6 + n] = (int) p5_1_hi_bytes(te, to);
        e = te & 0x00FF00FFu;
        o = to & 0x00FF00FFu;
    }
}

// P5_1 (fork): the signed code of weight i (0..127) of a block, scalar (dequantize / get_rows).
static __device__ __forceinline__ int p5_1_code(const block_p5_1 * __restrict__ bp, const int i) {
    const uint8_t * b = (const uint8_t *) bp;
    const int c = i / 32;
    const int r = i % 32;
    int f;
    int n;
    if (r < 24) {
        const int g  = r / 12;
        const int rr = r % 12;
        n = rr / 4;
        f = b[8*c + 4*g + rr % 4] & 0xFE;
    } else {
        const int j   = (r - 24) % 4;
        const int bit = 12*c + 3*j;
        const int hb  = (b[32 + bit/8] | (b[32 + bit/8 + 1] << 8)) >> (bit % 8);
        n = (r - 24) / 4;
        f = ((b[8*c + j] & 1) | ((b[8*c + 4 + j] & 1) << 1) | ((hb & 7) << 2)) << 3;
    }
    for (int k = 0; k < n; ++k) {
        f = (5*f) & 0xFF;
    }
    return ((5*f) >> 8) - 2;
}

// P5_2 (fork): P5_1's chunk unpack (the 32 codes of chunk c as 8 ints of 4 digits u = code + 2) on a 42-byte block,
// 2-byte aligned: P5_1's code words read as two 16-bit halves (qs at byte 0, d[0..1] at bytes 38..41). The pair field's
// top 16 bits (bytes 36, 37) are b16[18]; P5_1's h1 >> 16 (its scale) is never read by the pair decode.
static __device__ __forceinline__ void p5_2_unpack_chunk(const block_p5_2 * __restrict__ bp, const int c, int * __restrict__ out) {
    const uint16_t * b16 = (const uint16_t *) bp;
    const uint32_t ga = b16[4*c + 0] | ((uint32_t) b16[4*c + 1] << 16);
    const uint32_t gb = b16[4*c + 2] | ((uint32_t) b16[4*c + 3] << 16);
    const uint32_t h0 = b16[16] | ((uint32_t) b16[17] << 16);
    const uint32_t h1 = b16[18];

    uint32_t e = ga & 0x00FE00FEu;
    uint32_t o = (ga >> 8) & 0x00FE00FEu;
#pragma unroll
    for (int n = 0; n < 3; ++n) {
        const uint32_t te = 5u*e;
        const uint32_t to = 5u*o;
        out[n] = (int) p5_1_hi_bytes(te, to);
        e = te & 0x00FF00FFu;
        o = to & 0x00FF00FFu;
    }
    e = gb & 0x00FE00FEu;
    o = (gb >> 8) & 0x00FE00FEu;
#pragma unroll
    for (int n = 0; n < 3; ++n) {
        const uint32_t te = 5u*e;
        const uint32_t to = 5u*o;
        out[3 + n] = (int) p5_1_hi_bytes(te, to);
        e = te & 0x00FF00FFu;
        o = to & 0x00FF00FFu;
    }
    const uint32_t hc = (uint32_t) ((((uint64_t) h1 << 32) | h0) >> (12*c));
    e = (((hc & 0x1C7u)*0x8020u) & 0x00E000E0u) | ((ga & 0x00010001u) << 3) | ((gb & 0x00010001u) << 4);
    o = (((hc & 0xE38u)*0x1004u) & 0x00E000E0u) | (((ga >> 8) & 0x00010001u) << 3) | (((gb >> 8) & 0x00010001u) << 4);
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint32_t te = 5u*e;
        const uint32_t to = 5u*o;
        out[6 + n] = (int) p5_1_hi_bytes(te, to);
        e = te & 0x00FF00FFu;
        o = to & 0x00FF00FFu;
    }
}

// P5_4 (fork): the 208-byte block of unit u, and P5_2's chunk unpack (8 ints of 4 digits u = code + 2, the same lanes:
// int n holds weights 4n..4n+3) for chunk c (0..19) of a block. Blocks are 4-byte aligned: A, B (at 20 + 8c) and the
// side field (bytes 180..207, words 0..6) are read as aligned words, never past the block.
static __device__ __forceinline__ const uint8_t * p5_4_block(const void * vx, const int64_t u) {
    return (const uint8_t *) vx + (size_t) (u / 5) * sizeof(block_p5_4);
}

static __device__ __forceinline__ void p5_4_unpack_chunk(const uint8_t * __restrict__ b, const int c, int * __restrict__ out) {
    const uint32_t ga = *(const uint32_t *) (b + 20 + 8*c);
    const uint32_t gb = *(const uint32_t *) (b + 24 + 8*c);

    uint32_t e = ga & 0x00FE00FEu;
    uint32_t o = (ga >> 8) & 0x00FE00FEu;
#pragma unroll
    for (int n = 0; n < 3; ++n) {
        const uint32_t te = 5u*e;
        const uint32_t to = 5u*o;
        out[n] = (int) p5_1_hi_bytes(te, to);
        e = te & 0x00FF00FFu;
        o = to & 0x00FF00FFu;
    }
    e = gb & 0x00FE00FEu;
    o = (gb >> 8) & 0x00FE00FEu;
#pragma unroll
    for (int n = 0; n < 3; ++n) {
        const uint32_t te = 5u*e;
        const uint32_t to = 5u*o;
        out[3 + n] = (int) p5_1_hi_bytes(te, to);
        e = te & 0x00FF00FFu;
        o = to & 0x00FF00FFu;
    }
    // X: bit k (k < 8) = bit 0 of byte k of A, B; bits 8..18 = the chunk's 11-bit field at bit 11c of the side area
    const uint32_t * qx = (const uint32_t *) (b + 180);
    const int bit = 11*c;
    const int ow  = bit & 31;
    uint32_t h = qx[bit >> 5] >> ow;
    if (ow > 21) {
        h |= qx[(bit >> 5) + 1] << (32 - ow);
    }
    const uint32_t sp = (ga & 1u) | ((ga >> 7) & 2u) | ((ga >> 14) & 4u) | ((ga >> 21) & 8u) |
                        ((gb & 1u) << 4) | ((gb >> 3) & 0x20u) | ((gb >> 10) & 0x40u) | ((gb >> 17) & 0x80u);
    const uint32_t x = sp | ((h & 0x7FFu) << 8);
    // weights 24..29: digits of the 14-bit fraction S; weights 30, 31: P5_1's pair decode of P
    uint32_t f = x & 0x3FFFu;
    uint32_t d6[6];
#pragma unroll
    for (int n = 0; n < 6; ++n) {
        const uint32_t t = 5u*f;
        d6[n] = t >> 14;
        f = t & 0x3FFFu;
    }
    f = (x >> 14) << 3;
    const uint32_t t0 = 5u*f;
    const uint32_t p0 = t0 >> 8;
    const uint32_t t1 = 5u*(t0 & 0xFFu);
    const uint32_t p1 = t1 >> 8;
    out[6] = (int) (d6[0] | (d6[1] << 8) | (d6[2] << 16) | (d6[3] << 24));
    out[7] = (int) (d6[4] | (d6[5] << 8) | (p0 << 16) | (p1 << 24));
}

// T3_7 (fork): T3_3's chunk decode (the same 8 ints, the same lanes) for chunk c (0..19) of a 148-byte block: the quad
// word at 20 + 4c (4-byte aligned), the pair bytes at 100 + 2c, weights 30, 31 from the side bytes at 140 + (2c+j) / 5
template <bool signed_codes>
static __device__ __forceinline__ void t3_7_decode_chunk(const uint8_t * __restrict__ b, const int c, int * __restrict__ v) {
    const uint32_t W = *(const uint32_t *) (b + 20 + 4*c);
    const uint32_t V = *(const uint16_t *) (b + 100 + 2*c);
    uint32_t dw[8];
    const uint32_t e = W & 0x00FF00FFu;
    const uint32_t o = (W >> 8) & 0x00FF00FFu;
    uint32_t prev = 0;
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        const uint32_t m = i == 0 ? 3u : (i == 1 ? 9u : (i == 2 ? 27u : (i == 3 ? 81u : 243u)));
        const uint32_t p = __byte_perm(e*m, o*m, 0x7351);
        dw[i] = p - 3u*prev;
        prev = p;
    }
    const uint32_t x0 = V & 0xFFu;
    const uint32_t x1 = (V >> 8) & 0xFFu;
    dw[5] = __byte_perm(x0*(3u | (9u << 16)), x0*(27u | (81u << 16)), 0x7531) * 0xFFFFFD01u;
    dw[6] = __byte_perm(x1*(3u | (9u << 16)), x1*(27u | (81u << 16)), 0x7531) * 0xFFFFFD01u;
    // int 7: digit 4 of x0 and x1, then the chunk's two side trits
    const int l0 = 2*c;
    const int l1 = 2*c + 1;
    const uint32_t s0 = b[140 + l0 / 5];
    const uint32_t s1 = b[140 + l1 / 5];
    const uint32_t m0 = l0 % 5 == 0 ? 1u : (l0 % 5 == 1 ? 3u : (l0 % 5 == 2 ? 9u : (l0 % 5 == 3 ? 27u : 81u)));
    const uint32_t m1 = l1 % 5 == 0 ? 1u : (l1 % 5 == 1 ? 3u : (l1 % 5 == 2 ? 9u : (l1 % 5 == 3 ? 27u : 81u)));
    const uint32_t t28 = (((x0*81u) & 0xFFu)*3u) >> 8;
    const uint32_t t29 = (((x1*81u) & 0xFFu)*3u) >> 8;
    const uint32_t t30 = (((s0*m0) & 0xFFu)*3u) >> 8;
    const uint32_t t31 = (((s1*m1) & 0xFFu)*3u) >> 8;
    dw[7] = t28 | (t29 << 8) | (t30 << 16) | (t31 << 24);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = signed_codes ? (int) ((dw[i] + 0x7F7F7F7Fu) ^ 0x80808080u) : (int) dw[i];
    }
}

// P5_0 (fork): digit n of a packed byte b (see ggml-common.h), as a signed weight code -2..2.
static __device__ __forceinline__ int p5_0_code(const int b, const int n) {
    const int m = n == 0 ? 1 : (n == 1 ? 5 : 25);
    return ((((b * m) & 0xFF) * 5) >> 8) - 2;
}

// The 32 codes of one half (11 bytes) as 8 ints of 4 signed bytes each (code j in byte j%4 of int j/4).
static __device__ __forceinline__ void p5_0_unpack_half(const uint8_t * __restrict__ qs, int * __restrict__ out) {
    int c[33];
#pragma unroll
    for (int b = 0; b < P5_0_HALF_BYTES; ++b) {
        const int v = qs[b];
        c[3*b + 0] = p5_0_code(v, 0);
        c[3*b + 1] = p5_0_code(v, 1);
        c[3*b + 2] = p5_0_code(v, 2);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        out[k] = (c[4*k] & 0xFF) | ((c[4*k + 1] & 0xFF) << 8) | ((c[4*k + 2] & 0xFF) << 16) | ((c[4*k + 3] & 0xFF) << 24);
    }
}

// T3_1 (fork): the 8 dp4a operands of chunk c (0..3) of a block (layout in ggml-common.h), each 4 byte lanes of
// digits t = code + 1 (signed_codes = false) or of codes -1..1 as int8 (signed_codes = true). Byte lanes stay
// independent: every 16-bit slot product is below 2^16 and every digit word is exact per lane (0..2).
template <bool signed_codes>
static __device__ __forceinline__ void t3_1_decode_chunk(const block_t3_1 * __restrict__ bx, const int c, int * __restrict__ v) {
    const uint32_t * b32 = (const uint32_t *) bx;            // 28-byte blocks: 4-byte aligned
    const uint32_t w0 = b32[0];                             // d | qh[0] << 16 | qh[1] << 24
    const uint32_t W  = b32[1 + c];                         // qs[4c .. 4c+3]
    const uint32_t V  = b32[5 + (c >> 1)] >> (16*(c & 1));  // qs[16+2c] | qs[17+2c] << 8
    uint32_t dw[8];
    // ints 0..4: digit i of the four bytes of W: P_i = floor(b * 3^(i+1) / 256) per byte, digit = P_i - 3 P_(i-1)
    const uint32_t e = W & 0x00FF00FFu;
    const uint32_t o = (W >> 8) & 0x00FF00FFu;
    uint32_t prev = 0;
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        const uint32_t m = i == 0 ? 3u : (i == 1 ? 9u : (i == 2 ? 27u : (i == 3 ? 81u : 243u)));
        const uint32_t p = __byte_perm(e*m, o*m, 0x7351);
        dw[i] = p - 3u*prev;
        prev = p;
    }
    // ints 5, 6: digits 0..3 of one byte: [P0, P1, P2, P3] * (1 - 3*256) gives P_j - 3 P_(j-1) in lane j
    const uint32_t x0 = V & 0xFFu;
    const uint32_t x1 = (V >> 8) & 0xFFu;
    dw[5] = __byte_perm(x0*(3u | (9u << 16)), x0*(27u | (81u << 16)), 0x7531) * 0xFFFFFD01u;
    dw[6] = __byte_perm(x1*(3u | (9u << 16)), x1*(27u | (81u << 16)), 0x7531) * 0xFFFFFD01u;
    // int 7: digit 4 of x0 and x1, digits 2p and 2p+1 of s = qh[c/2] (p = c & 1)
    const uint32_t xx = x0 | (x1 << 16);
    const uint32_t s  = (w0 >> (16 + 8*(c >> 1))) & 0xFFu;
    const uint32_t m1 = (c & 1) ? (27u | (81u << 16)) : (3u | (9u << 16));
    const uint32_t m0 = (c & 1) ? ( 9u | (27u << 16)) : (1u | (3u << 16));
    dw[7] = __byte_perm(xx*243u, s*m1, 0x7531) - 3u*__byte_perm(xx*81u, s*m0, 0x7531);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        // lanes 0..2 -> int8 -1..1
        v[i] = signed_codes ? (int) ((dw[i] + 0x7F7F7F7Fu) ^ 0x80808080u) : (int) dw[i];
    }
}

// T3_3 (fork): T3_1's chunk decode with 16-bit loads (see ggml-common.h); chunk c takes d[c / 2]
template <bool signed_codes>
static __device__ __forceinline__ void t3_3_decode_chunk(const block_t3_3 * __restrict__ bx, const int c, int * __restrict__ v) {
    // T3_3: 30-byte blocks, 2-byte aligned: d[0..1] in halves 0, 1, qh in half 2, qs[j] at byte 6 + j
    const uint16_t * b16 = (const uint16_t *) bx;
    const uint32_t w0 = (uint32_t) b16[2] << 16;                         // qh[0] << 16 | qh[1] << 24, as T3_1's word 0
    const uint32_t W  = b16[3 + 2*c] | ((uint32_t) b16[4 + 2*c] << 16);  // qs[4c .. 4c+3]
    const uint32_t V  = b16[11 + c];                                      // qs[16+2c] | qs[17+2c] << 8
    uint32_t dw[8];
    // ints 0..4: digit i of the four bytes of W: P_i = floor(b * 3^(i+1) / 256) per byte, digit = P_i - 3 P_(i-1)
    const uint32_t e = W & 0x00FF00FFu;
    const uint32_t o = (W >> 8) & 0x00FF00FFu;
    uint32_t prev = 0;
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        const uint32_t m = i == 0 ? 3u : (i == 1 ? 9u : (i == 2 ? 27u : (i == 3 ? 81u : 243u)));
        const uint32_t p = __byte_perm(e*m, o*m, 0x7351);
        dw[i] = p - 3u*prev;
        prev = p;
    }
    // ints 5, 6: digits 0..3 of one byte: [P0, P1, P2, P3] * (1 - 3*256) gives P_j - 3 P_(j-1) in lane j
    const uint32_t x0 = V & 0xFFu;
    const uint32_t x1 = (V >> 8) & 0xFFu;
    dw[5] = __byte_perm(x0*(3u | (9u << 16)), x0*(27u | (81u << 16)), 0x7531) * 0xFFFFFD01u;
    dw[6] = __byte_perm(x1*(3u | (9u << 16)), x1*(27u | (81u << 16)), 0x7531) * 0xFFFFFD01u;
    // int 7: digit 4 of x0 and x1, digits 2p and 2p+1 of s = qh[c/2] (p = c & 1)
    const uint32_t xx = x0 | (x1 << 16);
    const uint32_t s  = (w0 >> (16 + 8*(c >> 1))) & 0xFFu;
    const uint32_t m1 = (c & 1) ? (27u | (81u << 16)) : (3u | (9u << 16));
    const uint32_t m0 = (c & 1) ? ( 9u | (27u << 16)) : (1u | (3u << 16));
    dw[7] = __byte_perm(xx*243u, s*m1, 0x7531) - 3u*__byte_perm(xx*81u, s*m0, 0x7531);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        // lanes 0..2 -> int8 -1..1
        v[i] = signed_codes ? (int) ((dw[i] + 0x7F7F7F7Fu) ^ 0x80808080u) : (int) dw[i];
    }
}

// U9_1 (fork): the P words of chunk c of one part (as the id-63 type decodes it), from W = qs[4c..4c+3], V = qs[16+2c] | qs[17+2c] << 8 and
// s = qh[c >> 1]: P[0..4] (ints 0..4: P_i = floor(b 3^(i+1) / 256) per byte lane), P[5], P[6] (ints 5, 6: [P0..P3] of
// one byte), P[7], P[8] (int 7: Pcur, Pprev). The part's digit word is P - 3 P' (ints 0..4, 7) or Pw * (1 - 3*256)
// (ints 5, 6). Every 16-bit slot product is below 2^16, so byte lanes stay independent.
static __device__ __forceinline__ void u9_1_part_p(const uint32_t W, const uint32_t V, const uint32_t s, const int c, uint32_t * __restrict__ P) {
    const uint32_t e = W & 0x00FF00FFu;
    const uint32_t o = (W >> 8) & 0x00FF00FFu;
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        const uint32_t m = i == 0 ? 3u : (i == 1 ? 9u : (i == 2 ? 27u : (i == 3 ? 81u : 243u)));
        P[i] = __byte_perm(e*m, o*m, 0x7351);
    }
    const uint32_t x0 = V & 0xFFu;
    const uint32_t x1 = (V >> 8) & 0xFFu;
    P[5] = __byte_perm(x0*(3u | (9u << 16)), x0*(27u | (81u << 16)), 0x7531);
    P[6] = __byte_perm(x1*(3u | (9u << 16)), x1*(27u | (81u << 16)), 0x7531);
    const uint32_t xx = x0 | (x1 << 16);
    const uint32_t m1 = (c & 1) ? (27u | (81u << 16)) : (3u | (9u << 16));
    const uint32_t m0 = (c & 1) ? ( 9u | (27u << 16)) : (1u | (3u << 16));
    P[7] = __byte_perm(xx*243u, s*m1, 0x7531);
    P[8] = __byte_perm(xx*81u, s*m0, 0x7531);
}

// U9_1: the 8 dp4a operands of chunk c (0..3) of a block, 4 byte lanes each: code + 4 (0..8; signed_codes = false) or
// the codes -4..4 as int8 (signed_codes = true). The block is 54 bytes (2-byte aligned): every 32-bit word is two 16-bit
// loads. The digit words are linear in the P words, so v = 3 Da + Db is formed on S = 3 Pa + Pb: lanes of S may exceed
// a byte, but the result is sum_k 256^k (code_k + 4) with every term 0..8, exact mod 2^32.
template <bool signed_codes>
static __device__ __forceinline__ void u9_1_decode_chunk(const block_u9_1 * __restrict__ bx, const int c, int * __restrict__ v) {
    const uint16_t * b16 = (const uint16_t *) bx;
    const uint32_t w0 = b16[0] | ((uint32_t) b16[1] << 16);                 // d | qha[0] << 16 | qha[1] << 24
    const uint32_t Wa = b16[2 + 2*c] | ((uint32_t) b16[3 + 2*c] << 16);     // qsa[4c .. 4c+3]
    const uint32_t Va = b16[10 + c];                                        // qsa[16+2c] | qsa[17+2c] << 8
    const uint32_t Wb = b16[14 + 2*c] | ((uint32_t) b16[15 + 2*c] << 16);   // qsb[4c .. 4c+3]
    const uint32_t Vb = b16[22 + c];                                        // qsb[16+2c] | qsb[17+2c] << 8
    const uint32_t hb = b16[26];                                            // qhb[0] | qhb[1] << 8
    uint32_t pa[9];
    uint32_t pb[9];
    u9_1_part_p(Wa, Va, (w0 >> (16 + 8*(c >> 1))) & 0xFFu, c, pa);
    u9_1_part_p(Wb, Vb, (hb >> (8*(c >> 1))) & 0xFFu, c, pb);
    uint32_t dw[8];
    uint32_t sp = 0;
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        const uint32_t S = 3u*pa[i] + pb[i];
        dw[i] = S - 3u*sp;
        sp = S;
    }
    dw[5] = (3u*pa[5] + pb[5]) * 0xFFFFFD01u;
    dw[6] = (3u*pa[6] + pb[6]) * 0xFFFFFD01u;
    dw[7] = (3u*pa[7] + pb[7]) - 3u*(3u*pa[8] + pb[8]);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        // lanes 0..8 -> int8 -4..4 (v + 124 <= 132: no carry between lanes)
        v[i] = signed_codes ? (int) ((dw[i] + 0x7C7C7C7Cu) ^ 0x80808080u) : (int) dw[i];
    }
}

// U27_1 (fork): the P words of chunk c of one part (as the id-63 type decodes it), from W = qs[4c..4c+3],
// x0 = qs[16+2c], x1 = qs[17+2c] and s = qh[c >> 1]: P[0..4] (ints 0..4: P_i = floor(b 3^(i+1) / 256) per byte lane),
// P[5], P[6] (ints 5, 6: [P0..P3] of one byte), P[7], P[8] (int 7: Pcur, Pprev). The part's digit word is P - 3 P'
// (ints 0..4, 7) or Pw * (1 - 3*256) (ints 5, 6). Every 16-bit slot product is below 2^16, so byte lanes stay
// independent.
static __device__ __forceinline__ void u27_1_part_p(const uint32_t W, const uint32_t x0, const uint32_t x1, const uint32_t s, const int c, uint32_t * __restrict__ P) {
    const uint32_t e = W & 0x00FF00FFu;
    const uint32_t o = (W >> 8) & 0x00FF00FFu;
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        const uint32_t m = i == 0 ? 3u : (i == 1 ? 9u : (i == 2 ? 27u : (i == 3 ? 81u : 243u)));
        P[i] = __byte_perm(e*m, o*m, 0x7351);
    }
    P[5] = __byte_perm(x0*(3u | (9u << 16)), x0*(27u | (81u << 16)), 0x7531);
    P[6] = __byte_perm(x1*(3u | (9u << 16)), x1*(27u | (81u << 16)), 0x7531);
    const uint32_t xx = x0 | (x1 << 16);
    const uint32_t m1 = (c & 1) ? (27u | (81u << 16)) : (3u | (9u << 16));
    const uint32_t m0 = (c & 1) ? ( 9u | (27u << 16)) : (1u | (3u << 16));
    P[7] = __byte_perm(xx*243u, s*m1, 0x7531);
    P[8] = __byte_perm(xx*81u, s*m0, 0x7531);
}

// U27_1: the 8 dp4a operands of chunk c (0..3) of a block: the codes -13..13 as int8 lanes. 80-byte blocks are 4-byte
// aligned, so every word is one aligned 32-bit load (8 per chunk: d | qha, qhb | qhc, and W / V of each part). The
// digit words are linear in the P words, so v = 9 Da + 3 Db + Dc is formed on S = 9 Pa + 3 Pb + Pc: lanes of S exceed a
// byte, but the result is sum_k 256^k (code_k + 13) with every term 0..26, exact mod 2^32; (v + 0x73737373) ^ 0x80808080
// then turns lanes 0..26 into int8 -13..13 (v + 115 <= 141: no carry between lanes). Returns word 0 (d | qha << 16).
static __device__ __forceinline__ uint32_t u27_1_decode_chunk(const block_u27_1 * __restrict__ bx, const int c, int * __restrict__ v) {
    const uint32_t * b32 = (const uint32_t *) bx;
    const int h  = c >> 1;
    const int sh = 16*(c & 1);
    const uint32_t w0 = b32[0];               // d | qha[0] << 16 | qha[1] << 24
    const uint32_t hh = b32[13];              // qhb[0] | qhb[1] << 8 | qhc[0] << 16 | qhc[1] << 24
    const uint32_t Va = b32[5 + h]  >> sh;    // qsa[16+2c] | qsa[17+2c] << 8 in the low 16 bits
    const uint32_t Vb = b32[11 + h] >> sh;    // qsb[16+2c] | qsb[17+2c] << 8
    const uint32_t Vc = b32[18 + h] >> sh;    // qsc[16+2c] | qsc[17+2c] << 8
    uint32_t pa[9];
    uint32_t pb[9];
    uint32_t pc[9];
    u27_1_part_p(b32[1 + c],  Va & 0xFFu, (Va >> 8) & 0xFFu, (w0 >> (16 + 8*h)) & 0xFFu, c, pa);
    u27_1_part_p(b32[7 + c],  Vb & 0xFFu, (Vb >> 8) & 0xFFu, (hh >> (8*h)) & 0xFFu,      c, pb);
    u27_1_part_p(b32[14 + c], Vc & 0xFFu, (Vc >> 8) & 0xFFu, (hh >> (16 + 8*h)) & 0xFFu, c, pc);
    uint32_t S[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        S[i] = 9u*pa[i] + 3u*pb[i] + pc[i];
    }
    uint32_t dw[8];
    dw[0] = S[0];
#pragma unroll
    for (int i = 1; i < 5; ++i) {
        dw[i] = S[i] - 3u*S[i - 1];
    }
    dw[5] = S[5] * 0xFFFFFD01u;
    dw[6] = S[6] * 0xFFFFFD01u;
    dw[7] = S[7] - 3u*S[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = (int) ((dw[i] + 0x73737373u) ^ 0x80808080u);
    }
    return w0;
}

// U81_1 (fork): the 8 dp4a operands of chunk c (0..3) of a block: the codes -40..40 as int8 lanes. A U27_1 block with
// a fourth part behind it (108 bytes, 4-byte aligned): 10 aligned 32-bit loads per chunk (d | qha, qhb | qhc, qhe and
// W / V of each part). As for U27_1 the sum S = 27 Pa + 9 Pb + 3 Pc + Pe gives sum_k 256^k (code_k + 40) with every
// term 0..80, exact mod 2^32; (v + 0x58585858) ^ 0x80808080 turns lanes 0..80 into int8 -40..40 (v + 88 <= 168: no
// carry between lanes). Returns word 0 (d | qha << 16).
static __device__ __forceinline__ uint32_t u81_1_decode_chunk(const block_u81_1 * __restrict__ bx, const int c, int * __restrict__ v) {
    const uint32_t * b32 = (const uint32_t *) bx;
    const int h  = c >> 1;
    const int sh = 16*(c & 1);
    const uint32_t w0 = b32[0];               // d | qha[0] << 16 | qha[1] << 24
    const uint32_t hh = b32[13];              // qhb[0] | qhb[1] << 8 | qhc[0] << 16 | qhc[1] << 24
    const uint32_t he = b32[26];              // qhe[0] | qhe[1] << 8 | pad
    const uint32_t Va = b32[5 + h]  >> sh;    // qsa[16+2c] | qsa[17+2c] << 8 in the low 16 bits
    const uint32_t Vb = b32[11 + h] >> sh;    // qsb[16+2c] | qsb[17+2c] << 8
    const uint32_t Vc = b32[18 + h] >> sh;    // qsc[16+2c] | qsc[17+2c] << 8
    const uint32_t Ve = b32[24 + h] >> sh;    // qse[16+2c] | qse[17+2c] << 8
    uint32_t pa[9];
    uint32_t pb[9];
    uint32_t pc[9];
    uint32_t pe[9];
    u27_1_part_p(b32[1 + c],  Va & 0xFFu, (Va >> 8) & 0xFFu, (w0 >> (16 + 8*h)) & 0xFFu, c, pa);
    u27_1_part_p(b32[7 + c],  Vb & 0xFFu, (Vb >> 8) & 0xFFu, (hh >> (8*h)) & 0xFFu,      c, pb);
    u27_1_part_p(b32[14 + c], Vc & 0xFFu, (Vc >> 8) & 0xFFu, (hh >> (16 + 8*h)) & 0xFFu, c, pc);
    u27_1_part_p(b32[20 + c], Ve & 0xFFu, (Ve >> 8) & 0xFFu, (he >> (8*h)) & 0xFFu,      c, pe);
    uint32_t S[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        S[i] = 27u*pa[i] + 9u*pb[i] + 3u*pc[i] + pe[i];
    }
    uint32_t dw[8];
    dw[0] = S[0];
#pragma unroll
    for (int i = 1; i < 5; ++i) {
        dw[i] = S[i] - 3u*S[i - 1];
    }
    dw[5] = S[5] * 0xFFFFFD01u;
    dw[6] = S[6] * 0xFFFFFD01u;
    dw[7] = S[7] - 3u*S[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = (int) ((dw[i] + 0x58585858u) ^ 0x80808080u);
    }
    return w0;
}

// the chunk decode of the two types with three and four parts, by block type
// U27_2 (fork): the 8 dp4a operands of chunk c (0..3) of a block: the codes -13..13 as int8 lanes. Operand i (weights
// 4i..4i+3 of the chunk) is bits 20i..20i+19 of the chunk's 160 bits, four 5-bit fields of code + 13: they are spread
// to byte lanes, and (v + 0x73737373) ^ 0x80808080 turns lanes 0..26 into int8 -13..13 (no carry between lanes). A block
// is 2-byte aligned (82 bytes), so the ten 16-bit words of the chunk are loaded one by one. Returns the scale (fp16) in
// the low 16 bits, as u27_1_decode_chunk.
static __device__ __forceinline__ uint32_t u27_2_spread(const uint32_t f) {
    const uint32_t y = (f & 0x000003FFu) | ((f << 6) & 0x03FF0000u);
    return (y & 0x001F001Fu) | ((y << 3) & 0x1F001F00u);
}

static __device__ __forceinline__ uint32_t u27_2_decode_chunk(const block_u27_2 * __restrict__ bx, const int c, int * __restrict__ v) {
    const uint16_t * b16 = (const uint16_t *) bx;
    const uint32_t q0 = b16[10*c + 0] | ((uint32_t) b16[10*c + 1] << 16);
    const uint32_t q1 = b16[10*c + 2] | ((uint32_t) b16[10*c + 3] << 16);
    const uint32_t q2 = b16[10*c + 4] | ((uint32_t) b16[10*c + 5] << 16);
    const uint32_t q3 = b16[10*c + 6] | ((uint32_t) b16[10*c + 7] << 16);
    const uint32_t q4 = b16[10*c + 8] | ((uint32_t) b16[10*c + 9] << 16);
    uint32_t f[8];
    f[0] = q0;
    f[1] = (q0 >> 20) | (q1 << 12);
    f[2] = q1 >> 8;
    f[3] = (q1 >> 28) | (q2 << 4);
    f[4] = (q2 >> 16) | (q3 << 16);
    f[5] = q3 >> 4;
    f[6] = (q3 >> 24) | (q4 << 8);
    f[7] = q4 >> 12;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = (int) ((u27_2_spread(f[i]) + 0x73737373u) ^ 0x80808080u);
    }
    return (uint32_t) b16[40];
}

static __device__ __forceinline__ uint32_t trit_parts_decode_chunk(const block_u27_1 * __restrict__ bx, const int c, int * __restrict__ v) {
    return u27_1_decode_chunk(bx, c, v);
}

static __device__ __forceinline__ uint32_t trit_parts_decode_chunk(const block_u27_2 * __restrict__ bx, const int c, int * __restrict__ v) {
    return u27_2_decode_chunk(bx, c, v);
}

static __device__ __forceinline__ uint32_t trit_parts_decode_chunk(const block_u81_1 * __restrict__ bx, const int c, int * __restrict__ v) {
    return u81_1_decode_chunk(bx, c, v);
}

// the block of the types that trit_parts_decode_chunk decodes
template <ggml_type type>
using trit_parts_block_t = typename std::conditional<type == GGML_TYPE_U81_1, block_u81_1,
        typename std::conditional<type == GGML_TYPE_U27_2, block_u27_2, block_u27_1>::type>::type;

// T3_2 (fork): the 8 dp4a operands of chunk c (0..3) of sub-block s (0..3) of a block (layout in ggml-common.h), each 4
// byte lanes of digits t = code + 1 (signed_codes = false) or of codes -1..1 as int8 (signed_codes = true). The trit
// arithmetic is the 28-byte ternary type's (id 63): every 16-bit slot product is below 2^16 and every digit word is exact
// per lane (0..2). 108-byte blocks are 4-byte aligned: three aligned 32-bit loads here (the scale code is the caller's).
template <bool signed_codes>
static __device__ __forceinline__ void t3_2_decode_chunk(const block_t3_2 * __restrict__ bx, const int s, const int c, int * __restrict__ v) {
    const uint32_t * b32 = (const uint32_t *) bx;
    const uint32_t h  = b32[1 + (s >> 1)];                         // the qh bytes of sub-blocks 2(s/2) and 2(s/2)+1
    const uint32_t W  = b32[3 + 6*s + c];                          // qs[s][4c .. 4c+3]
    const uint32_t V  = b32[7 + 6*s + (c >> 1)] >> (16*(c & 1));   // qs[s][16+2c] | qs[s][17+2c] << 8
    const uint32_t sh = (h >> (16*(s & 1) + 8*(c >> 1))) & 0xFFu;  // qh[s][c >> 1]
    uint32_t dw[8];
    // ints 0..4: digit i of the four bytes of W: P_i = floor(b * 3^(i+1) / 256) per byte, digit = P_i - 3 P_(i-1)
    const uint32_t e = W & 0x00FF00FFu;
    const uint32_t o = (W >> 8) & 0x00FF00FFu;
    uint32_t prev = 0;
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        const uint32_t m = i == 0 ? 3u : (i == 1 ? 9u : (i == 2 ? 27u : (i == 3 ? 81u : 243u)));
        const uint32_t p = __byte_perm(e*m, o*m, 0x7351);
        dw[i] = p - 3u*prev;
        prev = p;
    }
    // ints 5, 6: digits 0..3 of one byte: [P0, P1, P2, P3] * (1 - 3*256) gives P_j - 3 P_(j-1) in lane j
    const uint32_t x0 = V & 0xFFu;
    const uint32_t x1 = (V >> 8) & 0xFFu;
    dw[5] = __byte_perm(x0*(3u | (9u << 16)), x0*(27u | (81u << 16)), 0x7531) * 0xFFFFFD01u;
    dw[6] = __byte_perm(x1*(3u | (9u << 16)), x1*(27u | (81u << 16)), 0x7531) * 0xFFFFFD01u;
    // int 7: digit 4 of x0 and x1, digits 2p and 2p+1 of sh = qh[s][c/2] (p = c & 1)
    const uint32_t xx = x0 | (x1 << 16);
    const uint32_t m1 = (c & 1) ? (27u | (81u << 16)) : (3u | (9u << 16));
    const uint32_t m0 = (c & 1) ? ( 9u | (27u << 16)) : (1u | (3u << 16));
    dw[7] = __byte_perm(xx*243u, sh*m1, 0x7531) - 3u*__byte_perm(xx*81u, sh*m0, 0x7531);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        // lanes 0..2 -> int8 -1..1
        v[i] = signed_codes ? (int) ((dw[i] + 0x7F7F7F7Fu) ^ 0x80808080u) : (int) dw[i];
    }
}

// T3_4 (fork): the 8 dp4a operands of chunk c (0..3) of sub-block s (0..1) of a block, 4 byte lanes each: digits
// t = code + 1 (signed_codes = false) or the codes -1..1 as int8 (signed_codes = true). A sub-block's trit bytes are laid
// out as a U9_1 part's, decoded as U9_1 decodes one part. The block is 54 bytes (2-byte aligned): qs[s] starts at byte
// 6 + 24 s, so every 32-bit word is two 16-bit loads.
template <bool signed_codes>
static __device__ __forceinline__ void t3_4_decode_chunk(const block_t3_4 * __restrict__ bx, const int s, const int c, int * __restrict__ v) {
    const uint16_t * q16 = (const uint16_t *) bx->qs[s];
    const uint32_t W  = q16[2*c] | ((uint32_t) q16[2*c + 1] << 16);  // qs[s][4c .. 4c+3]
    const uint32_t V  = q16[8 + c];                                   // qs[s][16+2c] | qs[s][17+2c] << 8
    const uint32_t sh = bx->qh[s][c >> 1];
    uint32_t P[9];
    u9_1_part_p(W, V, sh, c, P);
    uint32_t dw[8];
    uint32_t prev = 0;
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        dw[i] = P[i] - 3u*prev;
        prev = P[i];
    }
    dw[5] = P[5] * 0xFFFFFD01u;
    dw[6] = P[6] * 0xFFFFFD01u;
    dw[7] = P[7] - 3u*P[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        // lanes 0..2 -> int8 -1..1
        v[i] = signed_codes ? (int) ((dw[i] + 0x7F7F7F7Fu) ^ 0x80808080u) : (int) dw[i];
    }
}

// U9_2 (fork): sub-block s of a block holds U9_1's two parts at byte 2 + 52 s, which is where a U9_1 block's parts start
// after its d: the sub-block decodes as a U9_1 block based two bytes before it (u9_1_decode_chunk reads those two bytes
// only as the low half of a word it shifts away), with 16-bit loads.
template <bool signed_codes>
static __device__ __forceinline__ void u9_2_decode_chunk(const block_u9_2 * __restrict__ bx, const int s, const int c, int * __restrict__ v) {
    u9_1_decode_chunk<signed_codes>((const block_u9_1 *) ((const uint16_t *) bx + 26*s), c, v);
}
