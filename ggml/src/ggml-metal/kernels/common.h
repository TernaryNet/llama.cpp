#pragma once

#include "ggml-metal-impl.h"

#include <metal_stdlib>

#ifdef GGML_METAL_HAS_TENSOR
#include <metal_tensor>

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

using namespace metal;

#define MAX(x, y) ((x) > (y) ? (x) : (y))
#define MIN(x, y) ((x) < (y) ? (x) : (y))
#define SWAP(x, y) { auto tmp = (x); (x) = (y); (y) = tmp; }

#define PAD2(x, n) (((x) + (n) - 1) & ~((n) - 1))

#define FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)

#define N_SIMDWIDTH 32 // assuming SIMD group size is 32

// ref: https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf
//
// cmd:
//   .../usr/bin/metal -dM -E -c                             ggml/src/ggml-metal/kernels/<src>.metal
//   .../usr/bin/metal -dM -E -c -target air64-apple-ios14.0 ggml/src/ggml-metal/kernels/<src>.metal
//
#if __METAL_VERSION__ < 310 && defined(GGML_METAL_HAS_BF16)
#undef GGML_METAL_HAS_BF16
#endif

#if defined(GGML_METAL_HAS_BF16)
typedef matrix<bfloat, 4, 4> bfloat4x4;
typedef matrix<bfloat, 2, 4> bfloat2x4;
#endif

constexpr constant static float kvalues_iq4nl_f[16] = {
    -127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f, 1.f, 13.f, 25.f, 38.f, 53.f, 69.f, 89.f, 113.f
};

// E2M1 values, shared by MXFP4 and NVFP4
constexpr constant static float kvalues_mxfp4_f[16] = {
    0, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f
};

// T3_2 (fork): the fixed scale grid D[k] = fp32(2^((k - 328) / 32)), D[0] = 0: the literals of t3_2_grid in
// ggml-quants.c, ggml-cpu/quants.c and ggml-cuda/common.cuh (bit-identical)
constexpr constant static float t3_2_grid[256] = {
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

static inline int best_index_int8(int n, constant float * val, float x) {
    if (x <= val[0]) return 0;
    if (x >= val[n-1]) return n-1;
    int ml = 0, mu = n-1;
    while (mu-ml > 1) {
        int mav = (ml+mu)/2;
        if (x < val[mav]) mu = mav; else ml = mav;
    }
    return x - val[mu-1] < val[mu] - x ? mu-1 : mu;
}

static inline float e8m0_to_fp32(uint8_t x) {
    uint32_t bits;

    if (x == 0) {
        bits = 0x00400000;
    } else {
        bits = (uint32_t) x << 23;
    }

    return as_type<float>(bits);
}

// UE4M3: unsigned, 4 exponent bits with bias 7, 3 mantissa bits - the NVFP4 sub-block scale
static inline float ue4m3_to_fp32(uint8_t x) {
    if (x == 0x7F) {
        return 0.0f;
    }

    const int e = (x >> 3) & 0xF;
    const int m = x & 0x7;

    return e == 0 ? m*(1.0f/512.0f) : as_type<float>((uint32_t) (((e + 120) << 23) | (m << 20)));
}

static inline float dot(float x, float y) {
    return x*y;
}

static inline float sum(float x) {
    return x;
}

static inline float sum(float4 x) {
    return x[0] + x[1] + x[2] + x[3];
}

enum ggml_sort_order {
    GGML_SORT_ORDER_ASC,
    GGML_SORT_ORDER_DESC,
};

constant float GELU_COEF_A     = 0.044715f;
constant float GELU_QUICK_COEF = -1.702f;
constant float SQRT_2_OVER_PI  = 0.79788456080286535587989211986876f;
constant float SQRT_2_INV      = 0.70710678118654752440084436210484f;

// based on Abramowitz and Stegun formula 7.1.26 or similar Hastings' approximation
// ref: https://www.johndcook.com/blog/python_erf/
constant float p_erf  = 0.3275911f;
constant float a1_erf = 0.254829592f;
constant float a2_erf = -0.284496736f;
constant float a3_erf = 1.421413741f;
constant float a4_erf = -1.453152027f;
constant float a5_erf = 1.061405429f;

template<typename T>
inline T erf_approx(T x) {
    T sign_x = sign(x);
    x = fabs(x);
    T t = 1.0f / (1.0f + p_erf * x);
    T y = 1.0f - (((((a5_erf * t + a4_erf) * t) + a3_erf) * t + a2_erf) * t + a1_erf) * t * exp(-x * x);
    return sign_x * y;
}

template <typename T> struct value_type;
template <> struct value_type<float4x4> { typedef float type; };
template <> struct value_type<half4x4>  { typedef half  type; };
#if defined(GGML_METAL_HAS_BF16)
template <> struct value_type<bfloat4x4> { typedef bfloat type; };
#endif

template <typename T> struct value_type_4x4;
template <> struct value_type_4x4<float>  { typedef float4x4 type; };
template <> struct value_type_4x4<half>   { typedef half4x4  type; };
#if defined(GGML_METAL_HAS_BF16)
template <> struct value_type_4x4<bfloat> { typedef bfloat4x4 type; };
#endif

template <typename T> struct value_type_2x4;
template <> struct value_type_2x4<float>  { typedef float2x4 type; };
template <> struct value_type_2x4<half>   { typedef half2x4  type; };
#if defined(GGML_METAL_HAS_BF16)
template <> struct value_type_2x4<bfloat> { typedef bfloat2x4 type; };
#endif

template <typename T> struct value_type_8x8;
template <> struct value_type_8x8<float>  { typedef simdgroup_float8x8 type; };
template <> struct value_type_8x8<half>   { typedef simdgroup_half8x8  type; };
#if defined(GGML_METAL_HAS_BF16)
template <> struct value_type_8x8<bfloat> { typedef simdgroup_bfloat8x8 type; };
#endif

template <typename T> struct value_type_4;
template <> struct value_type_4<float>  { typedef float4 type; };
template <> struct value_type_4<half>   { typedef half4  type; };
template <> struct value_type_4<int32_t> { typedef int4 type; };
#if defined(GGML_METAL_HAS_BF16)
template <> struct value_type_4<bfloat> { typedef bfloat4 type; };
#endif

template <typename T> struct value_type_2;
template <> struct value_type_2<float>  { typedef float2 type; };
template <> struct value_type_2<half>   { typedef half2  type; };
#if defined(GGML_METAL_HAS_BF16)
template <> struct value_type_2<bfloat> { typedef bfloat2 type; };
#endif
