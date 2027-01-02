#pragma once

#include "quantize-types.cuh"

// The coded types C3_1, C5_1, C9_1 and C27_1 (fork): a chunk of 32 weights from its bytes to eight words of four signed bytes, as
// __dp4a takes them: word i holds weights 4i .. 4i + 3 of the chunk. ggml-coded.h is the definition of bytes, digits and values.
//
// In a chunk weight 8j + v is lane j (a byte of a word) of vector v, and the weight before is the same lane of the vector before.
// So "the digit before" is another register and takes no shifts, except for a chunk's first vectors, which need the lane before;
// for lane 0 that is the last lane of the chunk before, whose last digits lie in one byte: one more word is read. The digits are
// taken through the code in lanes of 4 bits, eight weights a register.

// __byte_perm takes three bits a byte; here bit 3 of a selector asks for the sign of the byte it names, in all eight bits
static __device__ __forceinline__ uint32_t coded_perm_sign(const uint32_t x, const uint32_t y, const uint32_t s) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    const uint32_t b    = __byte_perm(x, y, s & 0x7777u);
    const uint32_t sign = ((b >> 7) & 0x01010101u)*0xFFu;
    const uint32_t m    = (((s >> 3) & 1u) | ((s << 1) & 0x100u) | ((s << 5) & 0x10000u) | ((s << 9) & 0x1000000u))*0xFFu;
    return (b & ~m) | (sign & m);
#else
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(y), "r"(s));
    return r;
#endif
}

// ---- C5_1 ------------------------------------------------------------------------------------------------------------

// w - 5 in every 4-bit lane of 8 or more
static __device__ __forceinline__ uint32_t coded_less5(const uint32_t w) {
    return w - 5u*((w >> 3) & 0x11111111u);
}

// the three digits + 2 (0 .. 4) of the base-5 fractions in bits 1 .. 7 of the bytes of x: floor(5^n x / 256) is the number of the
// first n digits
static __device__ __forceinline__ void coded_digits5_3(const uint32_t x, uint32_t * __restrict__ d) {
    const uint32_t e  = x & 0x00FE00FEu;
    const uint32_t o  = (x >> 8) & 0x00FE00FEu;
    const uint32_t p0 = __byte_perm(e*5u,   o*5u,   0x7351);
    const uint32_t p1 = __byte_perm(e*25u,  o*25u,  0x7351);
    const uint32_t p2 = __byte_perm(e*125u, o*125u, 0x7351);
    d[0] = p0;
    d[1] = p1 - 5u*p0;
    d[2] = p2 - 5u*p1;
}

// Eight words by a table of eight signed bytes (lo: entries 0 .. 3, hi: 4 .. 7). x[p] holds the index for vectors 2p (low half) and
// 2p + 1 (high half) in each lane's byte; an index of 8 and more gives the sign of entry index - 8
static __device__ __forceinline__ void coded_look8(const uint32_t lo, const uint32_t hi, const uint32_t * __restrict__ x, int * __restrict__ v) {
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        // vectors 4g .. 4g + 3 of lanes 0, 1, then of lanes 2, 3
        const uint32_t s01 = __byte_perm(x[2*g], x[2*g + 1], 0x5140);
        const uint32_t s23 = __byte_perm(x[2*g], x[2*g + 1], 0x7362);
        v[0 + g] = (int) coded_perm_sign(lo, hi, s01);
        v[2 + g] = (int) coded_perm_sign(lo, hi, s01 >> 16);
        v[4 + g] = (int) coded_perm_sign(lo, hi, s23);
        v[6 + g] = (int) coded_perm_sign(lo, hi, s23 >> 16);
    }
}

// The values of chunk c of sub-block s as v[i] + u[i], byte by byte: take the products of both, or coded_add4. Returns the step k
static __device__ __forceinline__ int c5_1_decode_chunk(const block_c5_1 * __restrict__ bx, const int s, const int c,
        int * __restrict__ v, int * __restrict__ u) {
    const uint32_t * b32 = (const uint32_t *) bx;
    const uint32_t * w   = b32 + 1 + 8*s + 2*c;
    const uint32_t   a   = w[0];
    const uint32_t   b   = w[1];
    // the chunk's 12 bits of the pair field
    const int at = 12*(4*s + c);
    const int iw = at >> 5;
    const int is = at & 31;
    const uint32_t h = (b32[33 + iw] >> is) | (is > 20 ? b32[34 + iw] << (32 - is) : 0u);

    // n[3 + i]: the digits + 2 of vector i
    uint32_t n[11];
    coded_digits5_3(a, n + 3);
    coded_digits5_3(b, n + 8);
    // the pair of lane j in byte j: bits 0 and 1 from bit 0 of A's and of B's byte, bits 2 .. 4 from the field
    const uint32_t h0 = ((h & 0x1C7u)*0x1004u)  & 0x001C001Cu;
    const uint32_t h1 = ((h & 0xE38u)*0x20080u) & 0x1C001C00u;
    const uint32_t pp = ((h0 | h1) | ((a & 0x01010101u) | ((b + b) & 0x02020202u)))*5u;
    n[6] = (pp >> 5) & 0x07070707u;
    n[7] = (((pp & 0x1F1F1F1Fu)*5u) >> 5) & 0x07070707u;
    // the last three digits of the lane before; for lane 0 of the chunk before, at a sub-block's start three zeros
    const uint32_t t  = c == 0 ? 0x80u : (w[-1] >> 24) & 0xFEu;
    const uint32_t p0 = (5u*t)   >> 8;
    const uint32_t p1 = (25u*t)  >> 8;
    const uint32_t p2 = (125u*t) >> 8;
    n[0] = (n[8]  << 8) | p0;
    n[1] = (n[9]  << 8) | (p1 - 5u*p0);
    n[2] = (n[10] << 8) | (p2 - 5u*p1);

    // e[3 + i]: vectors i and i + 1, in the low and the high half of each byte
    uint32_t e[10];
#pragma unroll
    for (int i = 0; i < 10; ++i) {
        e[i] = n[i] + (n[i + 1] << 4);
    }

    uint32_t qs[4];
    uint32_t is4[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        // x = s - s2, y = s1 + s3 mod 5, as 3 .. 7
        const uint32_t x = coded_less5(e[2*p + 3] - e[2*p + 1] + 0x77777777u);
        const uint32_t y = coded_less5(e[2*p + 2] + e[2*p]     + 0x33333333u);
        // The value is one function of q = x - y mod 5 plus one of an index that a single logic operation makes of x - y, q and
        // 18 - x - q
        const uint32_t d = x - y + 0x88888888u;
        const uint32_t q = coded_less5(d);
        qs[p]  = q;
        is4[p] = (0x33333332u - x - q) & (d | ~q);
    }
    coded_look8(0x01000000u, 0xFF020003u, qs,  v);
    coded_look8(0x01FFFFFFu, 0xFFFFFEFDu, is4, u);

    return (b32[0] >> (8*s)) & 0xFF;
}

// the sums of four signed bytes each, lane by lane
static __device__ __forceinline__ int coded_add4(const int x, const int y) {
    const uint32_t a = (uint32_t) x;
    const uint32_t b = (uint32_t) y;
    return (int) (((a & 0x7F7F7F7Fu) + (b & 0x7F7F7F7Fu)) ^ ((a ^ b) & 0x80808080u));
}

// ---- C3_1, C9_1, C27_1 -----------------------------------------------------------------------------------------------

// The eight vectors of chunk c of one part of 128 trits, as bytes 0 .. 2. w: the chunk's word W; x: its pair V; h: the part's two bytes H
static __device__ __forceinline__ void coded_trits(const uint32_t w, const uint32_t x, const uint32_t h, const int c, uint32_t * __restrict__ d) {
    const uint32_t e = w & 0x00FF00FFu;
    const uint32_t o = (w >> 8) & 0x00FF00FFu;
    // floor(3^n b / 256): the number of the first n trits of a byte
    const uint32_t p0 = __byte_perm(e*3u,   o*3u,   0x7351);
    const uint32_t p1 = __byte_perm(e*9u,   o*9u,   0x7351);
    const uint32_t p2 = __byte_perm(e*27u,  o*27u,  0x7351);
    const uint32_t p3 = __byte_perm(e*81u,  o*81u,  0x7351);
    const uint32_t p4 = __byte_perm(e*243u, o*243u, 0x7351);
    d[4] = p0;
    d[5] = p1 - 3u*p0;
    d[6] = p2 - 3u*p1;
    d[7] = p3 - 3u*p2;
    d[3] = p4 - 3u*p3;
    const uint32_t xx = (x & 0xFFu) | ((x & 0xFF00u) << 8);
    const uint32_t hh = (h & 0xFFu) | ((h & 0xFF00u) << 8);
    const uint32_t m  = (0x1B090301u >> (8*c)) & 0xFFu;  // 3^c
    const uint32_t q0 = __byte_perm(xx*3u,  xx*9u,  0x7531);
    const uint32_t q1 = __byte_perm(xx*27u, xx*81u, 0x7531);
    d[0] = q0*0xFFFD0001u;  // lanes 2, 3 less three times lanes 0, 1
    d[1] = q1 - 3u*((q0 >> 16) | (q1 << 16));
    d[2] = __byte_perm(xx*243u, hh*(3u*m), 0x7531) - 3u*__byte_perm(q1, hh*m, 0x7532);
}

// The values without the upper trits, 3 (t + n) + r + 4 = 0 .. 8, from the lowest trits d. before: byte 3 of the word W (of the
// lowest trits) of the chunk before; coded_before0 at a sub-block's start: zeros
static constexpr uint32_t coded_before0 = 0x7Fu;
static __device__ __forceinline__ void coded_fingers(const uint32_t * __restrict__ d, const uint32_t before, uint32_t * __restrict__ v) {
    const uint32_t lanes = 0x33333333u;
    const uint32_t ones  = 0x11111111u;
    // f_i: digit i of the chunk's eight fingers, a finger in each half byte
    const uint32_t f0 = d[0] + (d[4] << 4);
    const uint32_t f1 = d[1] + (d[5] << 4);
    const uint32_t f2 = d[2] + (d[6] << 4);
    const uint32_t f3 = d[3] + (d[7] << 4);
    // the four digits of the finger before the chunk, as bytes
    const uint32_t z = __byte_perm(before*(3u | (9u << 16)), before*(27u | (81u << 16)), 0x7531)*0xFFFFFD01u;
    // of the finger before each finger: the sum of its digits, and its second digit
    const uint32_t s = ((f0 + f1 + f2 + f3) << 4) | ((z*0x10101010u) >> 28);
    const uint32_t g = (f1 << 4) | ((z >> 8) & 0xFu);
    // r + 1 = the sum mod 3
    uint32_t t = (s & lanes) + ((s >> 2) & lanes);
    const uint32_t r = t - 3u*(((t + ones) >> 2) & ones);
    // the second and the fourth digit corrected: 2 .. 6 mod 3
    uint32_t k = f1 - g + 4u*ones;
    t = (k & lanes) + ((k >> 2) & lanes);
    const uint32_t n1 = t - 3u*(t & (t >> 1) & ones);
    k = f3 + r + 2u*ones;
    t = (k & lanes) + ((k >> 2) & lanes);
    const uint32_t n3 = t - 3u*(t & (t >> 1) & ones);
    const uint32_t c0 = 3u*f0 + r;
    const uint32_t c1 = 3u*n1 + r;
    const uint32_t c2 = 3u*f2 + r;
    const uint32_t c3 = 3u*n3 + r;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        // the four digits of a finger side by side: lanes 2h and 2h + 1, a finger in each half of the bytes
        const uint32_t x = h ? __byte_perm(c0, c1, 0x7362) : __byte_perm(c0, c1, 0x5140);
        const uint32_t y = h ? __byte_perm(c2, c3, 0x7362) : __byte_perm(c2, c3, 0x5140);
        const uint32_t a = __byte_perm(x, y, 0x5410);
        const uint32_t b = __byte_perm(x, y, 0x7632);
        v[4*h + 0] = a & 0x0F0F0F0Fu;
        v[4*h + 1] = (a >> 4) & 0x0F0F0F0Fu;
        v[4*h + 2] = b & 0x0F0F0F0Fu;
        v[4*h + 3] = (b >> 4) & 0x0F0F0F0Fu;
    }
}

// v += 9 times the upper digits d (vectors, as bytes)
static __device__ __forceinline__ void coded_upper(const uint32_t * __restrict__ d, uint32_t * __restrict__ v) {
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const uint32_t x0 = __byte_perm(d[4*g],     d[4*g + 1], 0x5140);
        const uint32_t x1 = __byte_perm(d[4*g],     d[4*g + 1], 0x7362);
        const uint32_t y0 = __byte_perm(d[4*g + 2], d[4*g + 3], 0x5140);
        const uint32_t y1 = __byte_perm(d[4*g + 2], d[4*g + 3], 0x7362);
        v[0 + g] += 9u*__byte_perm(x0, y0, 0x5410);
        v[2 + g] += 9u*__byte_perm(x0, y0, 0x7632);
        v[4 + g] += 9u*__byte_perm(x1, y1, 0x5410);
        v[6 + g] += 9u*__byte_perm(x1, y1, 0x7632);
    }
}

// bytes 0 .. 2 offset as the signed bytes less offset (no carry: offset <= 40)
template <uint32_t offset>
static __device__ __forceinline__ void coded_signed(const uint32_t * __restrict__ x, int * __restrict__ v) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = (int) ((x[i] + (128u - offset)*0x01010101u) ^ 0x80808080u);
    }
}

// the last trits of the four bytes of h as a number, the first the most significant
static __device__ __forceinline__ int coded_last_trits(const uint32_t h) {
    const uint32_t e = h & 0x00FF00FFu;
    const uint32_t o = (h >> 8) & 0x00FF00FFu;
    const uint32_t t = __byte_perm(e*243u, o*243u, 0x7351) - 3u*__byte_perm(e*81u, o*81u, 0x7351);
    return ggml_cuda_dp4a((int) t, 0x0103091B, 0);
}

// chunk c (0 .. 3) of sub-block s (0, 1) of a block: the values as signed bytes; returns the step k
static __device__ __forceinline__ int c3_1_decode_chunk(const block_c3_1 * __restrict__ bx, const int s, const int c, int * __restrict__ v) {
    const uint32_t * b32 = (const uint32_t *) bx;
    const uint32_t * w   = b32 + 1 + 6*s;
    uint32_t d[8];
    uint32_t x[8];
    coded_trits(w[c], w[4 + (c >> 1)] >> (16*(c & 1)), b32[0] >> (16*s), c, d);
    coded_fingers(d, c == 0 ? coded_before0 : w[c - 1] >> 24, x);
    coded_signed<4>(x, v);
    return coded_last_trits(b32[0]);
}

static __device__ __forceinline__ int c9_1_decode_chunk(const block_c9_1 * __restrict__ bx, const int s, const int c, int * __restrict__ v) {
    const uint32_t * b32 = (const uint32_t *) bx + 13*s;  // word 0: H of the upper trits, H of the lowest
    const uint32_t * hi  = b32 + 1;
    const uint32_t * lo  = b32 + 7;
    uint32_t d[8];
    uint32_t x[8];
    coded_trits(lo[c], lo[4 + (c >> 1)] >> (16*(c & 1)), b32[0] >> 16, c, d);
    coded_fingers(d, c == 0 ? coded_before0 : lo[c - 1] >> 24, x);
    coded_trits(hi[c], hi[4 + (c >> 1)] >> (16*(c & 1)), b32[0], c, d);
    coded_upper(d, x);
    coded_signed<13>(x, v);
    return coded_last_trits(b32[0]);
}

static __device__ __forceinline__ int c27_1_decode_chunk(const block_c27_1 * __restrict__ bx, const int s, const int c, int * __restrict__ v) {
    const uint32_t * b32 = (const uint32_t *) bx;
    // H of sub-block s: bytes 6s .. 6s + 5, two a part, the upper part first
    const uint32_t h01 = s == 0 ? b32[0] : (b32[1] >> 16) | (b32[2] << 16);
    const uint32_t h2  = s == 0 ? b32[1] & 0xFFFFu : b32[2] >> 16;
    const uint32_t * p0 = b32 + 3 + 18*s;
    const uint32_t * p1 = p0 + 6;
    const uint32_t * p2 = p0 + 12;
    uint32_t d[8];
    uint32_t e[8];
    uint32_t x[8];
    coded_trits(p2[c], p2[4 + (c >> 1)] >> (16*(c & 1)), h2, c, d);
    coded_fingers(d, c == 0 ? coded_before0 : p2[c - 1] >> 24, x);
    coded_trits(p0[c], p0[4 + (c >> 1)] >> (16*(c & 1)), h01,       c, d);
    coded_trits(p1[c], p1[4 + (c >> 1)] >> (16*(c & 1)), h01 >> 16, c, e);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        d[i] = 3u*d[i] + e[i];
    }
    coded_upper(d, x);
    coded_signed<40>(x, v);
    return 9*coded_last_trits(h01) + coded_last_trits(h2 << 16);
}

// 2^(-k/n) rounded to fp32, n steps an octave: C3_1 48, C5_1 96, C9_1 32, C27_1 256. Plain device data, as t3_2_grid
[[maybe_unused]] static const __device__ float coded_scale_c3[81] = {
    0x1p+0f, 0x1.f8a8d8p-1f, 0x1.f16ca2p-1f, 0x1.ea4afap-1f, 0x1.e3437ep-1f, 0x1.dc55dp-1f, 0x1.d5818ep-1f, 0x1.cec65cp-1f,
    0x1.c823ep-1f, 0x1.c199bep-1f, 0x1.bb279cp-1f, 0x1.b4cd22p-1f, 0x1.ae89fap-1f, 0x1.a85dcep-1f, 0x1.a24848p-1f, 0x1.9c4918p-1f,
    0x1.965feap-1f, 0x1.908c6ep-1f, 0x1.8ace54p-1f, 0x1.85254ep-1f, 0x1.7f910ep-1f, 0x1.7a1148p-1f, 0x1.74a5bp-1f, 0x1.6f4dfep-1f,
    0x1.6a09e6p-1f, 0x1.64d924p-1f, 0x1.5fbb6ep-1f, 0x1.5ab07ep-1f, 0x1.55b81p-1f, 0x1.50d1e2p-1f, 0x1.4bfdaep-1f, 0x1.473b32p-1f,
    0x1.428a3p-1f, 0x1.3dea64p-1f, 0x1.395b92p-1f, 0x1.34dd7cp-1f, 0x1.306fep-1f, 0x1.2c1286p-1f, 0x1.27c532p-1f, 0x1.2387a6p-1f,
    0x1.1f59acp-1f, 0x1.1b3b08p-1f, 0x1.172b84p-1f, 0x1.132ae6p-1f, 0x1.0f38fap-1f, 0x1.0b5586p-1f, 0x1.07805ap-1f,
    0x1.03b93ep-1f, 0x1p-1f, 0x1.f8a8d8p-2f, 0x1.f16ca2p-2f, 0x1.ea4afap-2f, 0x1.e3437ep-2f, 0x1.dc55dp-2f, 0x1.d5818ep-2f,
    0x1.cec65cp-2f, 0x1.c823ep-2f, 0x1.c199bep-2f, 0x1.bb279cp-2f, 0x1.b4cd22p-2f, 0x1.ae89fap-2f, 0x1.a85dcep-2f, 0x1.a24848p-2f,
    0x1.9c4918p-2f, 0x1.965feap-2f, 0x1.908c6ep-2f, 0x1.8ace54p-2f, 0x1.85254ep-2f, 0x1.7f910ep-2f, 0x1.7a1148p-2f, 0x1.74a5bp-2f,
    0x1.6f4dfep-2f, 0x1.6a09e6p-2f, 0x1.64d924p-2f, 0x1.5fbb6ep-2f, 0x1.5ab07ep-2f, 0x1.55b81p-2f, 0x1.50d1e2p-2f, 0x1.4bfdaep-2f,
    0x1.473b32p-2f, 0x1.428a3p-2f,
};

[[maybe_unused]] static const __device__ float coded_scale_c5[256] = {
    0x1p+0f, 0x1.fc5108p-1f, 0x1.f8a8d8p-1f, 0x1.f50766p-1f, 0x1.f16ca2p-1f, 0x1.edd882p-1f, 0x1.ea4afap-1f, 0x1.e6c3fcp-1f,
    0x1.e3437ep-1f, 0x1.dfc974p-1f, 0x1.dc55dp-1f, 0x1.d8e886p-1f, 0x1.d5818ep-1f, 0x1.d220dap-1f, 0x1.cec65cp-1f, 0x1.cb720ep-1f,
    0x1.c823ep-1f, 0x1.c4dbcap-1f, 0x1.c199bep-1f, 0x1.be5db2p-1f, 0x1.bb279cp-1f, 0x1.b7f77p-1f, 0x1.b4cd22p-1f, 0x1.b1a8a8p-1f,
    0x1.ae89fap-1f, 0x1.ab710ap-1f, 0x1.a85dcep-1f, 0x1.a5503cp-1f, 0x1.a24848p-1f, 0x1.9f45eap-1f, 0x1.9c4918p-1f,
    0x1.9951c6p-1f, 0x1.965feap-1f, 0x1.93737cp-1f, 0x1.908c6ep-1f, 0x1.8daabap-1f, 0x1.8ace54p-1f, 0x1.87f734p-1f,
    0x1.85254ep-1f, 0x1.82589ap-1f, 0x1.7f910ep-1f, 0x1.7cceap-1f, 0x1.7a1148p-1f, 0x1.7758fap-1f, 0x1.74a5bp-1f, 0x1.71f75ep-1f,
    0x1.6f4dfep-1f, 0x1.6ca982p-1f, 0x1.6a09e6p-1f, 0x1.676f1ep-1f, 0x1.64d924p-1f, 0x1.6247ecp-1f, 0x1.5fbb6ep-1f, 0x1.5d33ap-1f,
    0x1.5ab07ep-1f, 0x1.5831fcp-1f, 0x1.55b81p-1f, 0x1.5342b6p-1f, 0x1.50d1e2p-1f, 0x1.4e658cp-1f, 0x1.4bfdaep-1f, 0x1.499a3cp-1f,
    0x1.473b32p-1f, 0x1.44e086p-1f, 0x1.428a3p-1f, 0x1.403828p-1f, 0x1.3dea64p-1f, 0x1.3ba0ep-1f, 0x1.395b92p-1f, 0x1.371a74p-1f,
    0x1.34dd7cp-1f, 0x1.32a4a2p-1f, 0x1.306fep-1f, 0x1.2e3f3p-1f, 0x1.2c1286p-1f, 0x1.29e9ep-1f, 0x1.27c532p-1f, 0x1.25a476p-1f,
    0x1.2387a6p-1f, 0x1.216ebcp-1f, 0x1.1f59acp-1f, 0x1.1d4874p-1f, 0x1.1b3b08p-1f, 0x1.193166p-1f, 0x1.172b84p-1f,
    0x1.15295cp-1f, 0x1.132ae6p-1f, 0x1.11301ep-1f, 0x1.0f38fap-1f, 0x1.0d4574p-1f, 0x1.0b5586p-1f, 0x1.09692ap-1f,
    0x1.07805ap-1f, 0x1.059b0ep-1f, 0x1.03b93ep-1f, 0x1.01dae6p-1f, 0x1p-1f, 0x1.fc5108p-2f, 0x1.f8a8d8p-2f, 0x1.f50766p-2f,
    0x1.f16ca2p-2f, 0x1.edd882p-2f, 0x1.ea4afap-2f, 0x1.e6c3fcp-2f, 0x1.e3437ep-2f, 0x1.dfc974p-2f, 0x1.dc55dp-2f, 0x1.d8e886p-2f,
    0x1.d5818ep-2f, 0x1.d220dap-2f, 0x1.cec65cp-2f, 0x1.cb720ep-2f, 0x1.c823ep-2f, 0x1.c4dbcap-2f, 0x1.c199bep-2f, 0x1.be5db2p-2f,
    0x1.bb279cp-2f, 0x1.b7f77p-2f, 0x1.b4cd22p-2f, 0x1.b1a8a8p-2f, 0x1.ae89fap-2f, 0x1.ab710ap-2f, 0x1.a85dcep-2f, 0x1.a5503cp-2f,
    0x1.a24848p-2f, 0x1.9f45eap-2f, 0x1.9c4918p-2f, 0x1.9951c6p-2f, 0x1.965feap-2f, 0x1.93737cp-2f, 0x1.908c6ep-2f,
    0x1.8daabap-2f, 0x1.8ace54p-2f, 0x1.87f734p-2f, 0x1.85254ep-2f, 0x1.82589ap-2f, 0x1.7f910ep-2f, 0x1.7cceap-2f, 0x1.7a1148p-2f,
    0x1.7758fap-2f, 0x1.74a5bp-2f, 0x1.71f75ep-2f, 0x1.6f4dfep-2f, 0x1.6ca982p-2f, 0x1.6a09e6p-2f, 0x1.676f1ep-2f, 0x1.64d924p-2f,
    0x1.6247ecp-2f, 0x1.5fbb6ep-2f, 0x1.5d33ap-2f, 0x1.5ab07ep-2f, 0x1.5831fcp-2f, 0x1.55b81p-2f, 0x1.5342b6p-2f, 0x1.50d1e2p-2f,
    0x1.4e658cp-2f, 0x1.4bfdaep-2f, 0x1.499a3cp-2f, 0x1.473b32p-2f, 0x1.44e086p-2f, 0x1.428a3p-2f, 0x1.403828p-2f, 0x1.3dea64p-2f,
    0x1.3ba0ep-2f, 0x1.395b92p-2f, 0x1.371a74p-2f, 0x1.34dd7cp-2f, 0x1.32a4a2p-2f, 0x1.306fep-2f, 0x1.2e3f3p-2f, 0x1.2c1286p-2f,
    0x1.29e9ep-2f, 0x1.27c532p-2f, 0x1.25a476p-2f, 0x1.2387a6p-2f, 0x1.216ebcp-2f, 0x1.1f59acp-2f, 0x1.1d4874p-2f, 0x1.1b3b08p-2f,
    0x1.193166p-2f, 0x1.172b84p-2f, 0x1.15295cp-2f, 0x1.132ae6p-2f, 0x1.11301ep-2f, 0x1.0f38fap-2f, 0x1.0d4574p-2f,
    0x1.0b5586p-2f, 0x1.09692ap-2f, 0x1.07805ap-2f, 0x1.059b0ep-2f, 0x1.03b93ep-2f, 0x1.01dae6p-2f, 0x1p-2f, 0x1.fc5108p-3f,
    0x1.f8a8d8p-3f, 0x1.f50766p-3f, 0x1.f16ca2p-3f, 0x1.edd882p-3f, 0x1.ea4afap-3f, 0x1.e6c3fcp-3f, 0x1.e3437ep-3f,
    0x1.dfc974p-3f, 0x1.dc55dp-3f, 0x1.d8e886p-3f, 0x1.d5818ep-3f, 0x1.d220dap-3f, 0x1.cec65cp-3f, 0x1.cb720ep-3f, 0x1.c823ep-3f,
    0x1.c4dbcap-3f, 0x1.c199bep-3f, 0x1.be5db2p-3f, 0x1.bb279cp-3f, 0x1.b7f77p-3f, 0x1.b4cd22p-3f, 0x1.b1a8a8p-3f, 0x1.ae89fap-3f,
    0x1.ab710ap-3f, 0x1.a85dcep-3f, 0x1.a5503cp-3f, 0x1.a24848p-3f, 0x1.9f45eap-3f, 0x1.9c4918p-3f, 0x1.9951c6p-3f,
    0x1.965feap-3f, 0x1.93737cp-3f, 0x1.908c6ep-3f, 0x1.8daabap-3f, 0x1.8ace54p-3f, 0x1.87f734p-3f, 0x1.85254ep-3f,
    0x1.82589ap-3f, 0x1.7f910ep-3f, 0x1.7cceap-3f, 0x1.7a1148p-3f, 0x1.7758fap-3f, 0x1.74a5bp-3f, 0x1.71f75ep-3f, 0x1.6f4dfep-3f,
    0x1.6ca982p-3f, 0x1.6a09e6p-3f, 0x1.676f1ep-3f, 0x1.64d924p-3f, 0x1.6247ecp-3f, 0x1.5fbb6ep-3f, 0x1.5d33ap-3f, 0x1.5ab07ep-3f,
    0x1.5831fcp-3f, 0x1.55b81p-3f, 0x1.5342b6p-3f, 0x1.50d1e2p-3f, 0x1.4e658cp-3f, 0x1.4bfdaep-3f, 0x1.499a3cp-3f, 0x1.473b32p-3f,
    0x1.44e086p-3f,
};

[[maybe_unused]] static const __device__ float coded_scale_c9[81] = {
    0x1p+0f, 0x1.f50766p-1f, 0x1.ea4afap-1f, 0x1.dfc974p-1f, 0x1.d5818ep-1f, 0x1.cb720ep-1f, 0x1.c199bep-1f, 0x1.b7f77p-1f,
    0x1.ae89fap-1f, 0x1.a5503cp-1f, 0x1.9c4918p-1f, 0x1.93737cp-1f, 0x1.8ace54p-1f, 0x1.82589ap-1f, 0x1.7a1148p-1f,
    0x1.71f75ep-1f, 0x1.6a09e6p-1f, 0x1.6247ecp-1f, 0x1.5ab07ep-1f, 0x1.5342b6p-1f, 0x1.4bfdaep-1f, 0x1.44e086p-1f,
    0x1.3dea64p-1f, 0x1.371a74p-1f, 0x1.306fep-1f, 0x1.29e9ep-1f, 0x1.2387a6p-1f, 0x1.1d4874p-1f, 0x1.172b84p-1f, 0x1.11301ep-1f,
    0x1.0b5586p-1f, 0x1.059b0ep-1f, 0x1p-1f, 0x1.f50766p-2f, 0x1.ea4afap-2f, 0x1.dfc974p-2f, 0x1.d5818ep-2f, 0x1.cb720ep-2f,
    0x1.c199bep-2f, 0x1.b7f77p-2f, 0x1.ae89fap-2f, 0x1.a5503cp-2f, 0x1.9c4918p-2f, 0x1.93737cp-2f, 0x1.8ace54p-2f, 0x1.82589ap-2f,
    0x1.7a1148p-2f, 0x1.71f75ep-2f, 0x1.6a09e6p-2f, 0x1.6247ecp-2f, 0x1.5ab07ep-2f, 0x1.5342b6p-2f, 0x1.4bfdaep-2f,
    0x1.44e086p-2f, 0x1.3dea64p-2f, 0x1.371a74p-2f, 0x1.306fep-2f, 0x1.29e9ep-2f, 0x1.2387a6p-2f, 0x1.1d4874p-2f, 0x1.172b84p-2f,
    0x1.11301ep-2f, 0x1.0b5586p-2f, 0x1.059b0ep-2f, 0x1p-2f, 0x1.f50766p-3f, 0x1.ea4afap-3f, 0x1.dfc974p-3f, 0x1.d5818ep-3f,
    0x1.cb720ep-3f, 0x1.c199bep-3f, 0x1.b7f77p-3f, 0x1.ae89fap-3f, 0x1.a5503cp-3f, 0x1.9c4918p-3f, 0x1.93737cp-3f, 0x1.8ace54p-3f,
    0x1.82589ap-3f, 0x1.7a1148p-3f, 0x1.71f75ep-3f, 0x1.6a09e6p-3f,
};

[[maybe_unused]] static const __device__ float coded_scale_c27[729] = {
    0x1p+0f, 0x1.fe9d96p-1f, 0x1.fd3c22p-1f, 0x1.fbdba4p-1f, 0x1.fa7c18p-1f, 0x1.f91d8p-1f, 0x1.f7bfdap-1f, 0x1.f66328p-1f,
    0x1.f50766p-1f, 0x1.f3ac94p-1f, 0x1.f252b4p-1f, 0x1.f0f9c2p-1f, 0x1.efa1bep-1f, 0x1.ee4aaap-1f, 0x1.ecf482p-1f,
    0x1.eb9f48p-1f, 0x1.ea4afap-1f, 0x1.e8f798p-1f, 0x1.e7a52p-1f, 0x1.e65392p-1f, 0x1.e502eep-1f, 0x1.e3b334p-1f, 0x1.e26462p-1f,
    0x1.e11676p-1f, 0x1.dfc974p-1f, 0x1.de7d56p-1f, 0x1.dd322p-1f, 0x1.dbe7cep-1f, 0x1.da9e6p-1f, 0x1.d955d8p-1f, 0x1.d80e32p-1f,
    0x1.d6c76ep-1f, 0x1.d5818ep-1f, 0x1.d43c8ep-1f, 0x1.d2f87p-1f, 0x1.d1b532p-1f, 0x1.d072d4p-1f, 0x1.cf3156p-1f, 0x1.cdf0b6p-1f,
    0x1.ccb0f2p-1f, 0x1.cb720ep-1f, 0x1.ca3406p-1f, 0x1.c8f6dap-1f, 0x1.c7ba88p-1f, 0x1.c67f12p-1f, 0x1.c54478p-1f,
    0x1.c40ab6p-1f, 0x1.c2d1cep-1f, 0x1.c199bep-1f, 0x1.c06286p-1f, 0x1.bf2c26p-1f, 0x1.bdf69cp-1f, 0x1.bcc1eap-1f,
    0x1.bb8e0cp-1f, 0x1.ba5b04p-1f, 0x1.b928dp-1f, 0x1.b7f77p-1f, 0x1.b6c6e2p-1f, 0x1.b59728p-1f, 0x1.b46842p-1f, 0x1.b33a2cp-1f,
    0x1.b20ce6p-1f, 0x1.b0e072p-1f, 0x1.afb4cep-1f, 0x1.ae89fap-1f, 0x1.ad5ff4p-1f, 0x1.ac36bcp-1f, 0x1.ab0e52p-1f,
    0x1.a9e6b6p-1f, 0x1.a8bfe6p-1f, 0x1.a799e2p-1f, 0x1.a674a8p-1f, 0x1.a5503cp-1f, 0x1.a42c98p-1f, 0x1.a309bep-1f,
    0x1.a1e7aep-1f, 0x1.a0c668p-1f, 0x1.9fa5e8p-1f, 0x1.9e8632p-1f, 0x1.9d6742p-1f, 0x1.9c4918p-1f, 0x1.9b2bb4p-1f,
    0x1.9a0f18p-1f, 0x1.98f33ep-1f, 0x1.97d82ap-1f, 0x1.96bddap-1f, 0x1.95a44cp-1f, 0x1.948b82p-1f, 0x1.93737cp-1f,
    0x1.925c36p-1f, 0x1.9145bp-1f, 0x1.902feep-1f, 0x1.8f1aeap-1f, 0x1.8e06a6p-1f, 0x1.8cf322p-1f, 0x1.8be05cp-1f, 0x1.8ace54p-1f,
    0x1.89bd0ap-1f, 0x1.88ac7ep-1f, 0x1.879caep-1f, 0x1.868d9ap-1f, 0x1.857f42p-1f, 0x1.8471a4p-1f, 0x1.8364c2p-1f,
    0x1.82589ap-1f, 0x1.814d2ap-1f, 0x1.804276p-1f, 0x1.7f3878p-1f, 0x1.7e2f34p-1f, 0x1.7d26a6p-1f, 0x1.7c1edp-1f, 0x1.7b17bp-1f,
    0x1.7a1148p-1f, 0x1.790b94p-1f, 0x1.780694p-1f, 0x1.77024cp-1f, 0x1.75feb6p-1f, 0x1.74fbd4p-1f, 0x1.73f9a4p-1f,
    0x1.72f828p-1f, 0x1.71f75ep-1f, 0x1.70f746p-1f, 0x1.6ff7ep-1f, 0x1.6ef92ap-1f, 0x1.6dfb24p-1f, 0x1.6cfdcep-1f, 0x1.6c0128p-1f,
    0x1.6b053p-1f, 0x1.6a09e6p-1f, 0x1.690f4cp-1f, 0x1.68155ep-1f, 0x1.671c1cp-1f, 0x1.662388p-1f, 0x1.652bap-1f, 0x1.643464p-1f,
    0x1.633dd2p-1f, 0x1.6247ecp-1f, 0x1.6152aep-1f, 0x1.605e1cp-1f, 0x1.5f6a32p-1f, 0x1.5e76f2p-1f, 0x1.5d845ap-1f,
    0x1.5c9268p-1f, 0x1.5ba12p-1f, 0x1.5ab07ep-1f, 0x1.59c082p-1f, 0x1.58d12ep-1f, 0x1.57e27ep-1f, 0x1.56f474p-1f, 0x1.56070ep-1f,
    0x1.551a4cp-1f, 0x1.542e3p-1f, 0x1.5342b6p-1f, 0x1.5257dep-1f, 0x1.516daap-1f, 0x1.508418p-1f, 0x1.4f9b28p-1f, 0x1.4eb2d8p-1f,
    0x1.4dcb2ap-1f, 0x1.4ce41cp-1f, 0x1.4bfdaep-1f, 0x1.4b17dep-1f, 0x1.4a32bp-1f, 0x1.494e1ep-1f, 0x1.486a2cp-1f, 0x1.4786d6p-1f,
    0x1.46a41ep-1f, 0x1.45c204p-1f, 0x1.44e086p-1f, 0x1.43ffa4p-1f, 0x1.431f5ep-1f, 0x1.423fb2p-1f, 0x1.4160a2p-1f,
    0x1.40822cp-1f, 0x1.3fa45p-1f, 0x1.3ec70ep-1f, 0x1.3dea64p-1f, 0x1.3d0e54p-1f, 0x1.3c32dcp-1f, 0x1.3b57fcp-1f, 0x1.3a7db4p-1f,
    0x1.39a402p-1f, 0x1.38cae6p-1f, 0x1.37f262p-1f, 0x1.371a74p-1f, 0x1.36431ap-1f, 0x1.356c56p-1f, 0x1.349626p-1f,
    0x1.33c08cp-1f, 0x1.32eb84p-1f, 0x1.32171p-1f, 0x1.31432ep-1f, 0x1.306fep-1f, 0x1.2f9d24p-1f, 0x1.2ecafap-1f, 0x1.2df962p-1f,
    0x1.2d285ap-1f, 0x1.2c57e4p-1f, 0x1.2b87fep-1f, 0x1.2ab8a6p-1f, 0x1.29e9ep-1f, 0x1.291ba8p-1f, 0x1.284dfep-1f, 0x1.2780e4p-1f,
    0x1.26b456p-1f, 0x1.25e858p-1f, 0x1.251ce4p-1f, 0x1.2452p-1f, 0x1.2387a6p-1f, 0x1.22bddap-1f, 0x1.21f49ap-1f, 0x1.212be4p-1f,
    0x1.2063b8p-1f, 0x1.1f9c18p-1f, 0x1.1ed502p-1f, 0x1.1e0e76p-1f, 0x1.1d4874p-1f, 0x1.1c82fap-1f, 0x1.1bbe08p-1f, 0x1.1af9ap-1f,
    0x1.1a35bep-1f, 0x1.197266p-1f, 0x1.18af94p-1f, 0x1.17ed48p-1f, 0x1.172b84p-1f, 0x1.166a46p-1f, 0x1.15a98cp-1f,
    0x1.14e95ap-1f, 0x1.1429aap-1f, 0x1.136a82p-1f, 0x1.12abdcp-1f, 0x1.11edbap-1f, 0x1.11301ep-1f, 0x1.107302p-1f,
    0x1.0fb66ap-1f, 0x1.0efa56p-1f, 0x1.0e3ec4p-1f, 0x1.0d83b2p-1f, 0x1.0cc922p-1f, 0x1.0c0f14p-1f, 0x1.0b5586p-1f,
    0x1.0a9c7ap-1f, 0x1.09e3ecp-1f, 0x1.092bep-1f, 0x1.087452p-1f, 0x1.07bd42p-1f, 0x1.0706b2p-1f, 0x1.0650ap-1f, 0x1.059b0ep-1f,
    0x1.04e5f8p-1f, 0x1.04315ep-1f, 0x1.037d42p-1f, 0x1.02c9a4p-1f, 0x1.021682p-1f, 0x1.0163dap-1f, 0x1.00b1bp-1f, 0x1p-1f,
    0x1.fe9d96p-2f, 0x1.fd3c22p-2f, 0x1.fbdba4p-2f, 0x1.fa7c18p-2f, 0x1.f91d8p-2f, 0x1.f7bfdap-2f, 0x1.f66328p-2f, 0x1.f50766p-2f,
    0x1.f3ac94p-2f, 0x1.f252b4p-2f, 0x1.f0f9c2p-2f, 0x1.efa1bep-2f, 0x1.ee4aaap-2f, 0x1.ecf482p-2f, 0x1.eb9f48p-2f,
    0x1.ea4afap-2f, 0x1.e8f798p-2f, 0x1.e7a52p-2f, 0x1.e65392p-2f, 0x1.e502eep-2f, 0x1.e3b334p-2f, 0x1.e26462p-2f, 0x1.e11676p-2f,
    0x1.dfc974p-2f, 0x1.de7d56p-2f, 0x1.dd322p-2f, 0x1.dbe7cep-2f, 0x1.da9e6p-2f, 0x1.d955d8p-2f, 0x1.d80e32p-2f, 0x1.d6c76ep-2f,
    0x1.d5818ep-2f, 0x1.d43c8ep-2f, 0x1.d2f87p-2f, 0x1.d1b532p-2f, 0x1.d072d4p-2f, 0x1.cf3156p-2f, 0x1.cdf0b6p-2f, 0x1.ccb0f2p-2f,
    0x1.cb720ep-2f, 0x1.ca3406p-2f, 0x1.c8f6dap-2f, 0x1.c7ba88p-2f, 0x1.c67f12p-2f, 0x1.c54478p-2f, 0x1.c40ab6p-2f,
    0x1.c2d1cep-2f, 0x1.c199bep-2f, 0x1.c06286p-2f, 0x1.bf2c26p-2f, 0x1.bdf69cp-2f, 0x1.bcc1eap-2f, 0x1.bb8e0cp-2f,
    0x1.ba5b04p-2f, 0x1.b928dp-2f, 0x1.b7f77p-2f, 0x1.b6c6e2p-2f, 0x1.b59728p-2f, 0x1.b46842p-2f, 0x1.b33a2cp-2f, 0x1.b20ce6p-2f,
    0x1.b0e072p-2f, 0x1.afb4cep-2f, 0x1.ae89fap-2f, 0x1.ad5ff4p-2f, 0x1.ac36bcp-2f, 0x1.ab0e52p-2f, 0x1.a9e6b6p-2f,
    0x1.a8bfe6p-2f, 0x1.a799e2p-2f, 0x1.a674a8p-2f, 0x1.a5503cp-2f, 0x1.a42c98p-2f, 0x1.a309bep-2f, 0x1.a1e7aep-2f,
    0x1.a0c668p-2f, 0x1.9fa5e8p-2f, 0x1.9e8632p-2f, 0x1.9d6742p-2f, 0x1.9c4918p-2f, 0x1.9b2bb4p-2f, 0x1.9a0f18p-2f,
    0x1.98f33ep-2f, 0x1.97d82ap-2f, 0x1.96bddap-2f, 0x1.95a44cp-2f, 0x1.948b82p-2f, 0x1.93737cp-2f, 0x1.925c36p-2f, 0x1.9145bp-2f,
    0x1.902feep-2f, 0x1.8f1aeap-2f, 0x1.8e06a6p-2f, 0x1.8cf322p-2f, 0x1.8be05cp-2f, 0x1.8ace54p-2f, 0x1.89bd0ap-2f,
    0x1.88ac7ep-2f, 0x1.879caep-2f, 0x1.868d9ap-2f, 0x1.857f42p-2f, 0x1.8471a4p-2f, 0x1.8364c2p-2f, 0x1.82589ap-2f,
    0x1.814d2ap-2f, 0x1.804276p-2f, 0x1.7f3878p-2f, 0x1.7e2f34p-2f, 0x1.7d26a6p-2f, 0x1.7c1edp-2f, 0x1.7b17bp-2f, 0x1.7a1148p-2f,
    0x1.790b94p-2f, 0x1.780694p-2f, 0x1.77024cp-2f, 0x1.75feb6p-2f, 0x1.74fbd4p-2f, 0x1.73f9a4p-2f, 0x1.72f828p-2f,
    0x1.71f75ep-2f, 0x1.70f746p-2f, 0x1.6ff7ep-2f, 0x1.6ef92ap-2f, 0x1.6dfb24p-2f, 0x1.6cfdcep-2f, 0x1.6c0128p-2f, 0x1.6b053p-2f,
    0x1.6a09e6p-2f, 0x1.690f4cp-2f, 0x1.68155ep-2f, 0x1.671c1cp-2f, 0x1.662388p-2f, 0x1.652bap-2f, 0x1.643464p-2f, 0x1.633dd2p-2f,
    0x1.6247ecp-2f, 0x1.6152aep-2f, 0x1.605e1cp-2f, 0x1.5f6a32p-2f, 0x1.5e76f2p-2f, 0x1.5d845ap-2f, 0x1.5c9268p-2f, 0x1.5ba12p-2f,
    0x1.5ab07ep-2f, 0x1.59c082p-2f, 0x1.58d12ep-2f, 0x1.57e27ep-2f, 0x1.56f474p-2f, 0x1.56070ep-2f, 0x1.551a4cp-2f, 0x1.542e3p-2f,
    0x1.5342b6p-2f, 0x1.5257dep-2f, 0x1.516daap-2f, 0x1.508418p-2f, 0x1.4f9b28p-2f, 0x1.4eb2d8p-2f, 0x1.4dcb2ap-2f,
    0x1.4ce41cp-2f, 0x1.4bfdaep-2f, 0x1.4b17dep-2f, 0x1.4a32bp-2f, 0x1.494e1ep-2f, 0x1.486a2cp-2f, 0x1.4786d6p-2f, 0x1.46a41ep-2f,
    0x1.45c204p-2f, 0x1.44e086p-2f, 0x1.43ffa4p-2f, 0x1.431f5ep-2f, 0x1.423fb2p-2f, 0x1.4160a2p-2f, 0x1.40822cp-2f, 0x1.3fa45p-2f,
    0x1.3ec70ep-2f, 0x1.3dea64p-2f, 0x1.3d0e54p-2f, 0x1.3c32dcp-2f, 0x1.3b57fcp-2f, 0x1.3a7db4p-2f, 0x1.39a402p-2f,
    0x1.38cae6p-2f, 0x1.37f262p-2f, 0x1.371a74p-2f, 0x1.36431ap-2f, 0x1.356c56p-2f, 0x1.349626p-2f, 0x1.33c08cp-2f,
    0x1.32eb84p-2f, 0x1.32171p-2f, 0x1.31432ep-2f, 0x1.306fep-2f, 0x1.2f9d24p-2f, 0x1.2ecafap-2f, 0x1.2df962p-2f, 0x1.2d285ap-2f,
    0x1.2c57e4p-2f, 0x1.2b87fep-2f, 0x1.2ab8a6p-2f, 0x1.29e9ep-2f, 0x1.291ba8p-2f, 0x1.284dfep-2f, 0x1.2780e4p-2f, 0x1.26b456p-2f,
    0x1.25e858p-2f, 0x1.251ce4p-2f, 0x1.2452p-2f, 0x1.2387a6p-2f, 0x1.22bddap-2f, 0x1.21f49ap-2f, 0x1.212be4p-2f, 0x1.2063b8p-2f,
    0x1.1f9c18p-2f, 0x1.1ed502p-2f, 0x1.1e0e76p-2f, 0x1.1d4874p-2f, 0x1.1c82fap-2f, 0x1.1bbe08p-2f, 0x1.1af9ap-2f, 0x1.1a35bep-2f,
    0x1.197266p-2f, 0x1.18af94p-2f, 0x1.17ed48p-2f, 0x1.172b84p-2f, 0x1.166a46p-2f, 0x1.15a98cp-2f, 0x1.14e95ap-2f,
    0x1.1429aap-2f, 0x1.136a82p-2f, 0x1.12abdcp-2f, 0x1.11edbap-2f, 0x1.11301ep-2f, 0x1.107302p-2f, 0x1.0fb66ap-2f,
    0x1.0efa56p-2f, 0x1.0e3ec4p-2f, 0x1.0d83b2p-2f, 0x1.0cc922p-2f, 0x1.0c0f14p-2f, 0x1.0b5586p-2f, 0x1.0a9c7ap-2f,
    0x1.09e3ecp-2f, 0x1.092bep-2f, 0x1.087452p-2f, 0x1.07bd42p-2f, 0x1.0706b2p-2f, 0x1.0650ap-2f, 0x1.059b0ep-2f, 0x1.04e5f8p-2f,
    0x1.04315ep-2f, 0x1.037d42p-2f, 0x1.02c9a4p-2f, 0x1.021682p-2f, 0x1.0163dap-2f, 0x1.00b1bp-2f, 0x1p-2f, 0x1.fe9d96p-3f,
    0x1.fd3c22p-3f, 0x1.fbdba4p-3f, 0x1.fa7c18p-3f, 0x1.f91d8p-3f, 0x1.f7bfdap-3f, 0x1.f66328p-3f, 0x1.f50766p-3f, 0x1.f3ac94p-3f,
    0x1.f252b4p-3f, 0x1.f0f9c2p-3f, 0x1.efa1bep-3f, 0x1.ee4aaap-3f, 0x1.ecf482p-3f, 0x1.eb9f48p-3f, 0x1.ea4afap-3f,
    0x1.e8f798p-3f, 0x1.e7a52p-3f, 0x1.e65392p-3f, 0x1.e502eep-3f, 0x1.e3b334p-3f, 0x1.e26462p-3f, 0x1.e11676p-3f, 0x1.dfc974p-3f,
    0x1.de7d56p-3f, 0x1.dd322p-3f, 0x1.dbe7cep-3f, 0x1.da9e6p-3f, 0x1.d955d8p-3f, 0x1.d80e32p-3f, 0x1.d6c76ep-3f, 0x1.d5818ep-3f,
    0x1.d43c8ep-3f, 0x1.d2f87p-3f, 0x1.d1b532p-3f, 0x1.d072d4p-3f, 0x1.cf3156p-3f, 0x1.cdf0b6p-3f, 0x1.ccb0f2p-3f, 0x1.cb720ep-3f,
    0x1.ca3406p-3f, 0x1.c8f6dap-3f, 0x1.c7ba88p-3f, 0x1.c67f12p-3f, 0x1.c54478p-3f, 0x1.c40ab6p-3f, 0x1.c2d1cep-3f,
    0x1.c199bep-3f, 0x1.c06286p-3f, 0x1.bf2c26p-3f, 0x1.bdf69cp-3f, 0x1.bcc1eap-3f, 0x1.bb8e0cp-3f, 0x1.ba5b04p-3f, 0x1.b928dp-3f,
    0x1.b7f77p-3f, 0x1.b6c6e2p-3f, 0x1.b59728p-3f, 0x1.b46842p-3f, 0x1.b33a2cp-3f, 0x1.b20ce6p-3f, 0x1.b0e072p-3f, 0x1.afb4cep-3f,
    0x1.ae89fap-3f, 0x1.ad5ff4p-3f, 0x1.ac36bcp-3f, 0x1.ab0e52p-3f, 0x1.a9e6b6p-3f, 0x1.a8bfe6p-3f, 0x1.a799e2p-3f,
    0x1.a674a8p-3f, 0x1.a5503cp-3f, 0x1.a42c98p-3f, 0x1.a309bep-3f, 0x1.a1e7aep-3f, 0x1.a0c668p-3f, 0x1.9fa5e8p-3f,
    0x1.9e8632p-3f, 0x1.9d6742p-3f, 0x1.9c4918p-3f, 0x1.9b2bb4p-3f, 0x1.9a0f18p-3f, 0x1.98f33ep-3f, 0x1.97d82ap-3f,
    0x1.96bddap-3f, 0x1.95a44cp-3f, 0x1.948b82p-3f, 0x1.93737cp-3f, 0x1.925c36p-3f, 0x1.9145bp-3f, 0x1.902feep-3f, 0x1.8f1aeap-3f,
    0x1.8e06a6p-3f, 0x1.8cf322p-3f, 0x1.8be05cp-3f, 0x1.8ace54p-3f, 0x1.89bd0ap-3f, 0x1.88ac7ep-3f, 0x1.879caep-3f,
    0x1.868d9ap-3f, 0x1.857f42p-3f, 0x1.8471a4p-3f, 0x1.8364c2p-3f, 0x1.82589ap-3f, 0x1.814d2ap-3f, 0x1.804276p-3f,
    0x1.7f3878p-3f, 0x1.7e2f34p-3f, 0x1.7d26a6p-3f, 0x1.7c1edp-3f, 0x1.7b17bp-3f, 0x1.7a1148p-3f, 0x1.790b94p-3f, 0x1.780694p-3f,
    0x1.77024cp-3f, 0x1.75feb6p-3f, 0x1.74fbd4p-3f, 0x1.73f9a4p-3f, 0x1.72f828p-3f, 0x1.71f75ep-3f, 0x1.70f746p-3f, 0x1.6ff7ep-3f,
    0x1.6ef92ap-3f, 0x1.6dfb24p-3f, 0x1.6cfdcep-3f, 0x1.6c0128p-3f, 0x1.6b053p-3f, 0x1.6a09e6p-3f, 0x1.690f4cp-3f, 0x1.68155ep-3f,
    0x1.671c1cp-3f, 0x1.662388p-3f, 0x1.652bap-3f, 0x1.643464p-3f, 0x1.633dd2p-3f, 0x1.6247ecp-3f, 0x1.6152aep-3f, 0x1.605e1cp-3f,
    0x1.5f6a32p-3f, 0x1.5e76f2p-3f, 0x1.5d845ap-3f, 0x1.5c9268p-3f, 0x1.5ba12p-3f, 0x1.5ab07ep-3f, 0x1.59c082p-3f, 0x1.58d12ep-3f,
    0x1.57e27ep-3f, 0x1.56f474p-3f, 0x1.56070ep-3f, 0x1.551a4cp-3f, 0x1.542e3p-3f, 0x1.5342b6p-3f, 0x1.5257dep-3f, 0x1.516daap-3f,
    0x1.508418p-3f, 0x1.4f9b28p-3f, 0x1.4eb2d8p-3f, 0x1.4dcb2ap-3f, 0x1.4ce41cp-3f, 0x1.4bfdaep-3f, 0x1.4b17dep-3f, 0x1.4a32bp-3f,
    0x1.494e1ep-3f, 0x1.486a2cp-3f, 0x1.4786d6p-3f, 0x1.46a41ep-3f, 0x1.45c204p-3f, 0x1.44e086p-3f, 0x1.43ffa4p-3f,
    0x1.431f5ep-3f, 0x1.423fb2p-3f, 0x1.4160a2p-3f, 0x1.40822cp-3f, 0x1.3fa45p-3f, 0x1.3ec70ep-3f, 0x1.3dea64p-3f, 0x1.3d0e54p-3f,
    0x1.3c32dcp-3f, 0x1.3b57fcp-3f, 0x1.3a7db4p-3f, 0x1.39a402p-3f, 0x1.38cae6p-3f, 0x1.37f262p-3f, 0x1.371a74p-3f,
    0x1.36431ap-3f, 0x1.356c56p-3f, 0x1.349626p-3f, 0x1.33c08cp-3f, 0x1.32eb84p-3f, 0x1.32171p-3f, 0x1.31432ep-3f, 0x1.306fep-3f,
    0x1.2f9d24p-3f, 0x1.2ecafap-3f, 0x1.2df962p-3f, 0x1.2d285ap-3f, 0x1.2c57e4p-3f, 0x1.2b87fep-3f, 0x1.2ab8a6p-3f, 0x1.29e9ep-3f,
    0x1.291ba8p-3f, 0x1.284dfep-3f, 0x1.2780e4p-3f, 0x1.26b456p-3f, 0x1.25e858p-3f, 0x1.251ce4p-3f, 0x1.2452p-3f, 0x1.2387a6p-3f,
    0x1.22bddap-3f, 0x1.21f49ap-3f, 0x1.212be4p-3f, 0x1.2063b8p-3f, 0x1.1f9c18p-3f, 0x1.1ed502p-3f, 0x1.1e0e76p-3f,
    0x1.1d4874p-3f,
};

// ---- for every kernel -------------------------------------------------------------------------------------------------

// Chunk c of sub-block s of block bx of a coded type: its values are v, for C5_1 v + u; returns the scale 2^(-k/n)
template <ggml_type type>
static __device__ __forceinline__ float coded_decode_chunk(const void * __restrict__ bx, const int s, const int c,
        int * __restrict__ v, [[maybe_unused]] int * __restrict__ u) {
    if constexpr (type == GGML_TYPE_C5_1) {
        return coded_scale_c5[c5_1_decode_chunk((const block_c5_1 *) bx, s, c, v, u)];
    } else if constexpr (type == GGML_TYPE_C3_1) {
        return coded_scale_c3[c3_1_decode_chunk((const block_c3_1 *) bx, s, c, v)];
    } else if constexpr (type == GGML_TYPE_C9_1) {
        return coded_scale_c9[c9_1_decode_chunk((const block_c9_1 *) bx, s, c, v)];
    } else {
        static_assert(type == GGML_TYPE_C27_1, "a coded type");
        return coded_scale_c27[c27_1_decode_chunk((const block_c27_1 *) bx, s, c, v)];
    }
}

// the same with the values in v alone
template <ggml_type type>
static __device__ __forceinline__ float coded_decode_chunk_values(const void * __restrict__ bx, const int s, const int c, int * __restrict__ v) {
    int u[8];
    const float d = coded_decode_chunk<type>(bx, s, c, v, u);
    if constexpr (type == GGML_TYPE_C5_1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = coded_add4(v[i], u[i]);
        }
    }
    return d;
}
