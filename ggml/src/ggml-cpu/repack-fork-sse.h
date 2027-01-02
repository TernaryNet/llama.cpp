// fork: x86 processors without AVX2 (Intel's Core before Haswell, its Celeron, Pentium and Atom lines up to 2020, AMD's before
// Excavator). The 256-bit instructions that the AVX2 section of repack-fork.cpp is written with, under their names, each made of
// two 128-bit ones, so that the section computes there as it stands. There is no kernel in this file.
// For repack-fork.cpp only, in builds with SSE4.1 and without AVX2.
#pragma once

#if defined(_MSC_VER)
#include <intrin.h>
#define FORK_X2 static __forceinline
#else
#include <immintrin.h>
#define FORK_X2 static inline __attribute__((always_inline))
#endif

struct fork_i256 { __m128i lo, hi; };
struct fork_f256 { __m128  lo, hi; };

// an operation on the two halves by themselves
#define FORK_X2_I(name)                                                                                  \
    FORK_X2 fork_i256 fork256_##name(fork_i256 a, fork_i256 b) { return { _mm_##name(a.lo, b.lo), _mm_##name(a.hi, b.hi) }; }
FORK_X2_I(and_si128)
FORK_X2_I(or_si128)
FORK_X2_I(xor_si128)
FORK_X2_I(add_epi8)
FORK_X2_I(add_epi16)
FORK_X2_I(add_epi32)
FORK_X2_I(madd_epi16)
FORK_X2_I(maddubs_epi16)
FORK_X2_I(sad_epu8)
FORK_X2_I(shuffle_epi8)
FORK_X2_I(unpacklo_epi16)
FORK_X2_I(unpackhi_epi16)
FORK_X2_I(unpacklo_epi32)
FORK_X2_I(unpackhi_epi32)
FORK_X2_I(unpacklo_epi64)
FORK_X2_I(unpackhi_epi64)
FORK_X2_I(cmpeq_epi8)
FORK_X2_I(andnot_si128)
FORK_X2_I(sign_epi8)
FORK_X2_I(sub_epi8)
FORK_X2_I(mulhi_epu16)
FORK_X2_I(packus_epi32)
#undef FORK_X2_I
FORK_X2 fork_i256 fork256_abs_epi8(fork_i256 a) { return { _mm_abs_epi8(a.lo), _mm_abs_epi8(a.hi) }; }
FORK_X2 fork_i256 fork256_cvtepu8_epi16(__m128i a) { return { _mm_cvtepu8_epi16(a), _mm_cvtepu8_epi16(_mm_srli_si128(a, 8)) }; }
FORK_X2 void      fork256_store_si256(fork_i256 * p, fork_i256 a) { _mm_store_si128(&p->lo, a.lo); _mm_store_si128(&p->hi, a.hi); }
FORK_X2 fork_i256 fork256_slli_epi16(fork_i256 a, int n) { return { _mm_slli_epi16(a.lo, n), _mm_slli_epi16(a.hi, n) }; }
FORK_X2 fork_i256 fork256_srli_epi16(fork_i256 a, int n) { return { _mm_srli_epi16(a.lo, n), _mm_srli_epi16(a.hi, n) }; }
FORK_X2 fork_i256 fork256_slli_epi32(fork_i256 a, int n) { return { _mm_slli_epi32(a.lo, n), _mm_slli_epi32(a.hi, n) }; }
FORK_X2 fork_i256 fork256_srli_epi32(fork_i256 a, int n) { return { _mm_srli_epi32(a.lo, n), _mm_srli_epi32(a.hi, n) }; }
FORK_X2 fork_i256 fork256_sll_epi32(fork_i256 a, __m128i n) { return { _mm_sll_epi32(a.lo, n), _mm_sll_epi32(a.hi, n) }; }
FORK_X2 fork_i256 fork256_sll_epi16(fork_i256 a, __m128i n) { return { _mm_sll_epi16(a.lo, n), _mm_sll_epi16(a.hi, n) }; }
FORK_X2 fork_i256 fork256_adds_epu8(fork_i256 a, fork_i256 b) { return { _mm_adds_epu8(a.lo, b.lo), _mm_adds_epu8(a.hi, b.hi) }; }
FORK_X2 fork_i256 fork256_mullo_epi16(fork_i256 a, fork_i256 b) { return { _mm_mullo_epi16(a.lo, b.lo), _mm_mullo_epi16(a.hi, b.hi) }; }
FORK_X2 fork_i256 fork256_srl_epi32(fork_i256 a, __m128i n) { return { _mm_srl_epi32(a.lo, n), _mm_srl_epi32(a.hi, n) }; }
// a count for each half, not for each 64-bit number: all that the section asks for
FORK_X2 fork_i256 fork256_srlv_epi64(fork_i256 a, fork_i256 n) { return { _mm_srl_epi64(a.lo, n.lo), _mm_srl_epi64(a.hi, n.hi) }; }

template <int K> FORK_X2 fork_i256 fork256_blend_epi16(fork_i256 a, fork_i256 b) { return { _mm_blend_epi16(a.lo, b.lo, K), _mm_blend_epi16(a.hi, b.hi, K) }; }
template <int K> FORK_X2 fork_i256 fork256_permute2x128_si256(fork_i256 a, fork_i256 b) {
    static_assert(K == 0x20 || K == 0x31, "no other is used");
    return K == 0x20 ? fork_i256{ a.lo, b.lo } : fork_i256{ a.hi, b.hi };
}
template <int K> FORK_X2 fork_i256 fork256_permute4x64_epi64(fork_i256 a) {
    static_assert(K == 0xD8, "no other is used");
    return { _mm_unpacklo_epi64(a.lo, a.hi), _mm_unpackhi_epi64(a.lo, a.hi) };
}
FORK_X2 int32_t   fork256_movemask_epi8(fork_i256 a) { return (int32_t) ((uint32_t) _mm_movemask_epi8(a.lo) | (uint32_t) _mm_movemask_epi8(a.hi) << 16); }

FORK_X2 fork_i256 fork256_both(__m128i x) { return { x, x }; }
FORK_X2 fork_i256 fork256_loadu2_m128i(const __m128i * hi, const __m128i * lo) { return { _mm_loadu_si128(lo), _mm_loadu_si128(hi) }; }
FORK_X2 fork_i256 fork256_loadu_si256(const fork_i256 * p) { return { _mm_loadu_si128(&p->lo), _mm_loadu_si128(&p->hi) }; }
FORK_X2 void      fork256_storeu_si256(fork_i256 * p, fork_i256 a) { _mm_storeu_si128(&p->lo, a.lo); _mm_storeu_si128(&p->hi, a.hi); }
FORK_X2 fork_i256 fork256_setr_epi64x(int64_t a, int64_t b, int64_t c, int64_t d) { return { _mm_set_epi64x(b, a), _mm_set_epi64x(d, c) }; }
FORK_X2 fork_i256 fork256_setr_epi8(char a0, char a1, char a2, char a3, char a4, char a5, char a6, char a7, char a8, char a9, char a10, char a11, char a12, char a13, char a14, char a15,
                                    char b0, char b1, char b2, char b3, char b4, char b5, char b6, char b7, char b8, char b9, char b10, char b11, char b12, char b13, char b14, char b15) {
    return { _mm_setr_epi8(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15), _mm_setr_epi8(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15) };
}

FORK_X2 fork_f256 fork256_set1_ps(float x) { return { _mm_set1_ps(x), _mm_set1_ps(x) }; }
FORK_X2 fork_f256 fork256_setr_ps(float a, float b, float c, float d, float e, float f, float g, float h) { return { _mm_setr_ps(a, b, c, d), _mm_setr_ps(e, f, g, h) }; }
FORK_X2 fork_f256 fork256_load_ps(const float * p) { return { _mm_load_ps(p), _mm_load_ps(p + 4) }; }
FORK_X2 void      fork256_store_ps(float * p, fork_f256 a) { _mm_store_ps(p, a.lo); _mm_store_ps(p + 4, a.hi); }
FORK_X2 void      fork256_storeu_ps(float * p, fork_f256 a) { _mm_storeu_ps(p, a.lo); _mm_storeu_ps(p + 4, a.hi); }
FORK_X2 fork_f256 fork256_mul_ps(fork_f256 a, fork_f256 b) { return { _mm_mul_ps(a.lo, b.lo), _mm_mul_ps(a.hi, b.hi) }; }
FORK_X2 fork_f256 fork256_sub_ps(fork_f256 a, fork_f256 b) { return { _mm_sub_ps(a.lo, b.lo), _mm_sub_ps(a.hi, b.hi) }; }
FORK_X2 fork_f256 fork256_castsi256_ps(fork_i256 a) { return { _mm_castsi128_ps(a.lo), _mm_castsi128_ps(a.hi) }; }
FORK_X2 fork_f256 fork256_permute2f128_ps(fork_f256 a, fork_f256 b, int k) { return k == 0x20 ? fork_f256{ a.lo, b.lo } : fork_f256{ a.hi, b.hi }; }  // 0x20 and 0x31 only
// two roundings: most of these processors have no fused multiply-add
FORK_X2 fork_f256 fork256_fmadd_ps(fork_f256 a, fork_f256 b, fork_f256 c) { return { _mm_add_ps(_mm_mul_ps(a.lo, b.lo), c.lo), _mm_add_ps(_mm_mul_ps(a.hi, b.hi), c.hi) }; }

// Finite fp16 numbers, exactly: the bits moved to their place in a float, and a product that puts the exponent right. Scales of
// weights only: an infinity would come out as a number.
FORK_X2 __m128 fork256_half(__m128i h) {
    const __m128 size = _mm_mul_ps(_mm_castsi128_ps(_mm_slli_epi32(_mm_and_si128(h, _mm_set1_epi32(0x7FFF)), 13)), _mm_castsi128_ps(_mm_set1_epi32((127 + 112) << 23)));
    return _mm_or_ps(size, _mm_castsi128_ps(_mm_slli_epi32(_mm_and_si128(h, _mm_set1_epi32(0x8000)), 16)));
}
FORK_X2 fork_f256 fork256_cvtph_ps(__m128i h) {
    return { fork256_half(_mm_unpacklo_epi16(h, _mm_setzero_si128())), fork256_half(_mm_unpackhi_epi16(h, _mm_setzero_si128())) };
}

// see FORK_IN_REG in repack-fork.cpp
FORK_X2 void fork256_in_reg(fork_i256 & v) {
#if defined(__GNUC__) || defined(__clang__)
    __asm__("" : "+x"(v.lo));
    __asm__("" : "+x"(v.hi));
#else
    (void) v;
#endif
}
#undef FORK_X2

// some compilers have these two as macros
#undef _mm256_extracti128_si256
#undef _mm256_permute2f128_ps
#undef _mm256_permute2x128_si256
#undef _mm256_permute4x64_epi64
#undef _mm256_blend_epi16
#undef _mm256_slli_epi32
#undef _mm256_srli_epi32
#define __m256i                        fork_i256
#define __m256                         fork_f256
#define _mm256_cvtepu8_epi16           fork256_cvtepu8_epi16
#define _mm256_store_si256             fork256_store_si256
#define _mm256_sub_epi8                fork256_sub_epi8
#define _mm256_and_si256               fork256_and_si128
#define _mm256_or_si256                fork256_or_si128
#define _mm256_xor_si256               fork256_xor_si128
#define _mm256_add_epi8                fork256_add_epi8
#define _mm256_add_epi16               fork256_add_epi16
#define _mm256_add_epi32               fork256_add_epi32
#define _mm256_madd_epi16              fork256_madd_epi16
#define _mm256_maddubs_epi16           fork256_maddubs_epi16
#define _mm256_sad_epu8                fork256_sad_epu8
#define _mm256_shuffle_epi8            fork256_shuffle_epi8
#define _mm256_unpacklo_epi16          fork256_unpacklo_epi16
#define _mm256_unpackhi_epi16          fork256_unpackhi_epi16
#define _mm256_unpacklo_epi32          fork256_unpacklo_epi32
#define _mm256_unpackhi_epi32          fork256_unpackhi_epi32
#define _mm256_unpacklo_epi64          fork256_unpacklo_epi64
#define _mm256_unpackhi_epi64          fork256_unpackhi_epi64
#define _mm256_cmpeq_epi8              fork256_cmpeq_epi8
#define _mm256_andnot_si256            fork256_andnot_si128
#define _mm256_sign_epi8               fork256_sign_epi8
#define _mm256_mulhi_epu16             fork256_mulhi_epu16
#define _mm256_packus_epi32            fork256_packus_epi32
#define _mm256_abs_epi8                fork256_abs_epi8
#define _mm256_slli_epi32              fork256_slli_epi32
#define _mm256_srli_epi32              fork256_srli_epi32
#define _mm256_sll_epi32               fork256_sll_epi32
#define _mm256_sll_epi16               fork256_sll_epi16
#define _mm256_adds_epu8               fork256_adds_epu8
#define _mm256_mullo_epi16             fork256_mullo_epi16
#define _mm256_srl_epi32               fork256_srl_epi32
#define _mm256_movemask_epi8           fork256_movemask_epi8
#define _mm256_blend_epi16(a, b, k)        fork256_blend_epi16<k>(a, b)
#define _mm256_permute2x128_si256(a, b, k) fork256_permute2x128_si256<k>(a, b)
#define _mm256_permute4x64_epi64(a, k)     fork256_permute4x64_epi64<k>(a)
#define _mm256_slli_epi16              fork256_slli_epi16
#define _mm256_srli_epi16              fork256_srli_epi16
#define _mm256_srlv_epi64              fork256_srlv_epi64
#define _mm256_broadcastsi128_si256    fork256_both
#define _mm256_set1_epi8(x)            fork256_both(_mm_set1_epi8(x))
#define _mm256_set1_epi16(x)           fork256_both(_mm_set1_epi16(x))
#define _mm256_set1_epi32(x)           fork256_both(_mm_set1_epi32(x))
#define _mm256_set1_epi64x(x)          fork256_both(_mm_set1_epi64x(x))
#define _mm256_setzero_si256()         fork256_both(_mm_setzero_si128())
#define _mm256_setr_epi8               fork256_setr_epi8
#define _mm256_setr_epi64x             fork256_setr_epi64x
#define _mm256_loadu2_m128i            fork256_loadu2_m128i
#define _mm256_loadu_si256             fork256_loadu_si256
#define _mm256_storeu_si256            fork256_storeu_si256
#define _mm256_castsi256_si128(a)      (a).lo
#define _mm256_extracti128_si256(a, k) ((k) ? (a).hi : (a).lo)
#define _mm256_castsi256_ps            fork256_castsi256_ps
#define _mm256_setzero_ps()            fork256_set1_ps(0.0f)
#define _mm256_set1_ps                 fork256_set1_ps
#define _mm256_setr_ps                 fork256_setr_ps
#define _mm256_load_ps                 fork256_load_ps
#define _mm256_store_ps                fork256_store_ps
#define _mm256_storeu_ps               fork256_storeu_ps
#define _mm256_mul_ps                  fork256_mul_ps
#define _mm256_sub_ps                  fork256_sub_ps
#define _mm256_fmadd_ps                fork256_fmadd_ps
#define _mm256_permute2f128_ps         fork256_permute2f128_ps
#define _mm256_cvtph_ps                fork256_cvtph_ps
