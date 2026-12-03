// The Metal side of test-ink-metal-decode: the T3_1 / P5_1 / U9_1 section of ggml/src/ggml-metal/kernels/dequantize.h,
// the very source text the Metal library compiles, built here as C++ against ink-metal-shim/metal_stdlib. The block
// structs come from ggml-common.h in its Metal mode (ggml_half = half), as the Metal library sees them.
//
// This file is its own translation unit because ggml-common.h can be declared in one mode per translation unit; the
// test driver (test-ink-metal-decode.cpp) uses the CPU side through the public ggml API.

#include <cstddef>
#include <cstdint>
#include <cstring>

// the shim (tests/ink-metal-shim) and the Metal-mode block structs; GGML_COMMON_DECL_METAL includes <metal_stdlib>
#include <metal_stdlib>
#define GGML_COMMON_DECL_METAL
#include "ggml-common.h"

#define GGML_METAL_DEQUANTIZE_INK_ONLY
#include "dequantize.h"

// the byte layouts the decode relies on (ggml-common.h, LAYOUT.md)
static_assert(sizeof(block_t3_1) == 28 && offsetof(block_t3_1, d) == 0 && offsetof(block_t3_1, qh) == 2 &&
              offsetof(block_t3_1, qs) == 4, "block_t3_1 layout");
static_assert(sizeof(block_p5_1) == 40 && offsetof(block_p5_1, qs) == 0 && offsetof(block_p5_1, d) == 38,
              "block_p5_1 layout");
static_assert(sizeof(block_u9_1) == 54 && offsetof(block_u9_1, d) == 0 && offsetof(block_u9_1, qha) == 2 &&
              offsetof(block_u9_1, qsa) == 4 && offsetof(block_u9_1, qsb) == 28 && offsetof(block_u9_1, qhb) == 52,
              "block_u9_1 layout");

// the interface test-ink-metal-decode.cpp declares and calls
extern "C" {
void  ink_metal_dequantize_t3_1(const void * src, int il, float * dst);
void  ink_metal_dequantize_p5_1(const void * src, int il, float * dst);
void  ink_metal_dequantize_u9_1(const void * src, int il, float * dst);
float ink_metal_half_to_float(uint16_t h);
}

template <typename block_t, void (*dequantize_func)(const block_t *, short, float4x4 &)>
static void ink_run(const void * src, int il, float * dst) {
    // copy the bytes into a block object (no type punning of the caller's buffer)
    block_t blk;
    memcpy(&blk, src, sizeof(blk));

    float4x4 reg;
    dequantize_func(&blk, (short) il, reg);

    for (int i = 0; i < 16; ++i) {
        dst[i] = reg[i/4][i%4];
    }
}

// dst[0..15] = weights 16 il .. 16 il + 15 of the block at src, as the Metal decode produces them
extern "C" void ink_metal_dequantize_t3_1(const void * src, int il, float * dst) {
    ink_run<block_t3_1, dequantize_t3_1<float4x4>>(src, il, dst);
}

extern "C" void ink_metal_dequantize_p5_1(const void * src, int il, float * dst) {
    ink_run<block_p5_1, dequantize_p5_1<float4x4>>(src, il, dst);
}

extern "C" void ink_metal_dequantize_u9_1(const void * src, int il, float * dst) {
    ink_run<block_u9_1, dequantize_u9_1<float4x4>>(src, il, dst);
}

// the shim's model of reading a Metal half into a float
extern "C" float ink_metal_half_to_float(uint16_t h) {
    half x;
    x.bits = h;
    return x;
}
