// test-ink-metal-decode: the Metal decode of the fork's 128-weight types T3_1 (63), P5_1 (64) and U9_1 (65), i.e.
// dequantize_t3_1 / dequantize_p5_1 / dequantize_u9_1 in ggml/src/ggml-metal/kernels/dequantize.h, against the CPU
// decode dequantize_row_* (ggml-quants.c, reached through ggml_get_type_traits()->to_float), bit for bit on the float
// outputs. The Metal source text is compiled as C++ in test-ink-metal-decode-metal.cpp (no Metal device needed).
//
// Per format, every block is decoded by all 8 calls il = 0..7 (16 weights each; together every chunk index and both
// halves of each chunk, the whole block) and compared with the CPU's 128 floats:
//   (a) valid blocks from random codes and fp16 scales, including all-min / all-max / all-zero codes and zero, negative,
//       subnormal and +-65504 scales: each packed twice, once by this file's packer (written from the LAYOUT.md byte
//       tables; checked to decode to exactly code * d on the CPU) and once by the CPU reference quantizer
//       quantize_row_*_ref on x = code * d (where that quantizer keeps the codes, its bytes must equal the packer's);
//   (b) blocks of uniformly random bytes (the CPU decode is total; scales include infinities and NaNs);
//   (d) a sweep: for every byte position and every byte value, a block that is random elsewhere.
//
// usage: test-ink-metal-decode [blocks per section, default 200000] [seed]

#include "ggml.h"

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

extern "C" {
void  ink_metal_dequantize_t3_1(const void * src, int il, float * dst);
void  ink_metal_dequantize_p5_1(const void * src, int il, float * dst);
void  ink_metal_dequantize_u9_1(const void * src, int il, float * dst);
float ink_metal_half_to_float(uint16_t h);
}

static uint32_t f32_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static void put_u16(uint8_t * p, uint16_t v) {
    p[0] = (uint8_t) (v & 0xFF);
    p[1] = (uint8_t) (v >> 8);
}

// ---------------------------------------------------------------------------------------------------------------------
// packers, from the byte tables in dense_ggml/{t3,u9,p5}/LAYOUT.md (independent of the CPU decoder)

// one trit plane: t[w] in 0..2 for weight w = 32c + 4i + k  ->  qs[24] (5-trit bytes), qh[2] (4-trit bytes)
static void pack_trit_plane(const int * t, uint8_t * qs, uint8_t * qh) {
    int dg5[24][5];
    int dg4[2][4];
    memset(dg5, 0, sizeof(dg5));
    memset(dg4, 0, sizeof(dg4));
    for (int c = 0; c < 4; c++) {
        for (int i = 0; i < 8; i++) {
            for (int k = 0; k < 4; k++) {
                const int v = t[32*c + 4*i + k];
                if (i <= 4) {
                    dg5[4*c + k][i] = v;
                } else if (i == 5) {
                    dg5[16 + 2*c][k] = v;
                } else if (i == 6) {
                    dg5[17 + 2*c][k] = v;
                } else if (k < 2) {
                    dg5[16 + 2*c + k][4] = v;
                } else {
                    dg4[c >> 1][2*(c & 1) + k - 2] = v;
                }
            }
        }
    }
    // digit 0 most significant; stored ceil(256 q / 3^n)
    for (int b = 0; b < 24; b++) {
        int q = 0;
        for (int n = 0; n < 5; n++) {
            q = 3*q + dg5[b][n];
        }
        qs[b] = (uint8_t) ((256*q + 242) / 243);
    }
    for (int b = 0; b < 2; b++) {
        int q = 0;
        for (int n = 0; n < 4; n++) {
            q = 3*q + dg4[b][n];
        }
        qh[b] = (uint8_t) ((256*q + 80) / 81);
    }
}

// T3_1: d @0, qh[2] @2, qs[24] @4
static void pack_t3_1(const int * code, uint16_t d, uint8_t * blk) {
    int t[128];
    for (int j = 0; j < 128; j++) {
        t[j] = code[j] + 1;
    }
    put_u16(blk, d);
    pack_trit_plane(t, blk + 4, blk + 2);
}

// U9_1: d @0, qha[2] @2, qsa[24] @4, qsb[24] @28, qhb[2] @52; code + 4 = 3 ta + tb
static void pack_u9_1(const int * code, uint16_t d, uint8_t * blk) {
    int ta[128];
    int tb[128];
    for (int j = 0; j < 128; j++) {
        ta[j] = (code[j] + 4) / 3;
        tb[j] = (code[j] + 4) % 3;
    }
    put_u16(blk, d);
    pack_trit_plane(ta, blk + 4, blk + 2);
    pack_trit_plane(tb, blk + 28, blk + 52);
}

// P5_1: qs[38] @0 (words A, B of chunk c at 8c, 8c + 4; 48-bit field H at 32), d @38
static void pack_p5_1(const int * code, uint16_t d, uint8_t * blk) {
    uint64_t h = 0;
    for (int c = 0; c < 4; c++) {
        const int * u0 = code + 32*c;
        int u[32];
        for (int r = 0; r < 32; r++) {
            u[r] = u0[r] + 2;
        }
        for (int j = 0; j < 4; j++) {
            const int qa = 25*u[j]      + 5*u[4 + j]  + u[8 + j];
            const int qb = 25*u[12 + j] + 5*u[16 + j] + u[20 + j];
            const int p  =  5*u[24 + j] +   u[28 + j];
            const int ta = (128*qa + 124) / 125;
            const int tb = (128*qb + 124) / 125;
            const int pp = (32*p + 24) / 25;
            blk[8*c + j]     = (uint8_t) ((ta << 1) | (pp & 1));
            blk[8*c + 4 + j] = (uint8_t) ((tb << 1) | ((pp >> 1) & 1));
            h |= (uint64_t) (pp >> 2) << (12*c + 3*j);
        }
    }
    for (int b = 0; b < 6; b++) {
        blk[32 + b] = (uint8_t) (h >> (8*b));
    }
    put_u16(blk + 38, d);
}

// cases where quantize_row_*_ref on x = code * d keeps exactly these codes and d (so its bytes must equal the packer's)
static bool max_abs_is(const int * code, int v) {
    int m = 0;
    for (int j = 0; j < 128; j++) {
        m = abs(code[j]) > m ? abs(code[j]) : m;
    }
    return m == v;
}

static bool any_abs_is(const int * code, int v) {
    for (int j = 0; j < 128; j++) {
        if (abs(code[j]) == v) {
            return true;
        }
    }
    return false;
}

static bool canonical_t3_1(const int * code) { return !max_abs_is(code, 0); }
static bool canonical_p5_1(const int * code) { return max_abs_is(code, 1) || (max_abs_is(code, 2) && any_abs_is(code, 1)); }
static bool canonical_u9_1(const int * code) { return max_abs_is(code, 4); }

// ---------------------------------------------------------------------------------------------------------------------

struct format {
    const char * name;
    ggml_type    type;
    int          lim;  // codes are -lim..lim
    void (*metal)(const void *, int, float *);
    void (*pack)(const int *, uint16_t, uint8_t *);
    bool (*canonical)(const int *);
};

struct counts {
    uint64_t blocks      = 0;
    uint64_t bad_blocks  = 0;
    uint64_t bad_values  = 0;
};

static int g_printed = 0;

// decode blk with the CPU and with all 8 Metal calls; true when all 128 floats agree bit for bit
static bool check_block(const format & f, const uint8_t * blk, size_t size, counts & cnt, const char * section) {
    const ggml_type_traits * tt = ggml_get_type_traits(f.type);

    float ref[128];
    float got[128];
    tt->to_float(blk, ref, 128);
    for (int il = 0; il < 8; il++) {
        f.metal(blk, il, got + 16*il);
    }

    int bad = 0;
    for (int j = 0; j < 128; j++) {
        if (f32_bits(ref[j]) != f32_bits(got[j])) {
            if (g_printed < 12) {
                g_printed++;
                printf("  MISMATCH %s %s: weight %3d (il %d, chunk %d): cpu %08" PRIx32 " (%g)  metal %08" PRIx32 " (%g)  block",
                       f.name, section, j, j/16, j/32, f32_bits(ref[j]), ref[j], f32_bits(got[j]), got[j]);
                for (size_t b = 0; b < size; b++) {
                    printf(" %02x", blk[b]);
                }
                printf("\n");
            }
            bad++;
        }
    }
    cnt.blocks++;
    cnt.bad_blocks += bad != 0;
    cnt.bad_values += bad;
    return bad == 0;
}

static void gen_codes(std::mt19937_64 & rng, int lim, int * q) {
    const int mode = (int) (rng() % 8);
    int chunk_val[4];
    for (int c = 0; c < 4; c++) {
        chunk_val[c] = (int) (rng() % (2*lim + 1)) - lim;
    }
    for (int j = 0; j < 128; j++) {
        switch (mode) {
            case 0:  q[j] = (int) (rng() % (2*lim + 1)) - lim;                    break; // uniform
            case 1:  q[j] = -lim;                                                  break; // all min
            case 2:  q[j] =  lim;                                                  break; // all max
            case 3:  q[j] = 0;                                                     break; // all zero
            case 4:  q[j] = (j & 1) ? lim : -lim;                                  break; // alternating extremes
            case 5:  q[j] = rng() % 8 ? 0 : ((rng() & 1) ? lim : -lim);            break; // sparse extremes
            case 6:  q[j] = (rng() & 1) ? lim : -lim;                              break; // random extremes
            default: q[j] = chunk_val[j/32];                                       break; // constant per chunk
        }
    }
}

// fp16 scale bits: specials (signed zeros, +-1, smallest / largest subnormal, smallest normal, +-65504, ...) or a
// random finite pattern of either sign
static uint16_t gen_scale(std::mt19937_64 & rng) {
    static const uint16_t special[] = {
        0x0000, 0x8000, 0x3C00, 0xBC00, 0x0001, 0x8001, 0x03FF, 0x83FF, 0x0400, 0x8400,
        0x7BFF, 0xFBFF, 0x7800, 0xF800, 0x1400, 0x3555, 0x2E66, 0xAE66,
    };
    if (rng() % 4 == 0) {
        return special[rng() % (sizeof(special)/sizeof(special[0]))];
    }
    uint16_t h;
    do {
        h = (uint16_t) (rng() & 0xFFFF);
    } while (((h >> 10) & 0x1F) == 0x1F);
    return h;
}

int main(int argc, char ** argv) {
    const uint64_t n_blocks = argc > 1 ? strtoull(argv[1], nullptr, 10) : 200000;
    const uint64_t seed     = argc > 2 ? strtoull(argv[2], nullptr, 10) : 20261201;

    bool ok = true;

    // the shim's half -> float against the CPU's fp16 -> fp32, every bit pattern
    {
        int bad = 0;
        for (uint32_t h = 0; h < 65536; h++) {
            const float a = ggml_fp16_to_fp32((ggml_fp16_t) h);
            const float b = ink_metal_half_to_float((uint16_t) h);
            if (f32_bits(a) != f32_bits(b)) {
                if (bad < 4) {
                    printf("  half %04x: cpu %08" PRIx32 " shim %08" PRIx32 "\n", h, f32_bits(a), f32_bits(b));
                }
                bad++;
            }
        }
        printf("half -> float: 65536 patterns, %d differ from ggml_fp16_to_fp32\n", bad);
        ok = ok && bad == 0;
    }

    const format formats[] = {
        { "t3_1", GGML_TYPE_T3_1, 1, ink_metal_dequantize_t3_1, pack_t3_1, canonical_t3_1 },
        { "p5_1", GGML_TYPE_P5_1, 2, ink_metal_dequantize_p5_1, pack_p5_1, canonical_p5_1 },
        { "u9_1", GGML_TYPE_U9_1, 4, ink_metal_dequantize_u9_1, pack_u9_1, canonical_u9_1 },
    };

    for (const format & f : formats) {
        const ggml_type_traits * tt = ggml_get_type_traits(f.type);
        const size_t size = ggml_type_size(f.type);
        if (ggml_blck_size(f.type) != 128 || tt->to_float == nullptr || tt->from_float_ref == nullptr) {
            printf("%s: unexpected type traits\n", f.name);
            return 1;
        }

        std::mt19937_64 rng(seed ^ (uint64_t) f.type);
        std::vector<uint8_t> blk(size);
        std::vector<uint8_t> blk_ref(size);

        counts c_pack, c_ref, c_rand, c_sweep;
        uint64_t pack_bad = 0;      // packer blocks that the CPU does not decode to code * d
        uint64_t canon_n = 0;       // ref-quantized blocks expected byte-identical to the packer's
        uint64_t canon_bad = 0;

        int   code[128];
        float x[128];
        float ref[128];

        // (a) valid blocks: packer and reference quantizer
        for (uint64_t n = 0; n < n_blocks; n++) {
            gen_codes(rng, f.lim, code);
            const uint16_t dh = gen_scale(rng);
            const float    d  = ggml_fp16_to_fp32(dh);

            f.pack(code, dh, blk.data());
            tt->to_float(blk.data(), ref, 128);
            bool exact = true;
            for (int j = 0; j < 128; j++) {
                x[j] = (float) code[j] * d;
                exact = exact && f32_bits(ref[j]) == f32_bits(x[j]);
            }
            if (!exact) {
                if (pack_bad < 4) {
                    printf("  %s: packer block %" PRIu64 " does not decode to code * d on the CPU\n", f.name, n);
                }
                pack_bad++;
            }
            check_block(f, blk.data(), size, c_pack, "(a) packed");

            tt->from_float_ref(x, blk_ref.data(), 128);
            check_block(f, blk_ref.data(), size, c_ref, "(a) quantize_row_ref");

            if (d > 0.0f && f.canonical(code)) {
                canon_n++;
                if (memcmp(blk.data(), blk_ref.data(), size) != 0) {
                    if (canon_bad < 4) {
                        printf("  %s: block %" PRIu64 ": quantize_row_ref bytes differ from the packer's\n", f.name, n);
                    }
                    canon_bad++;
                }
            }
        }

        // (b) random bytes
        for (uint64_t n = 0; n < n_blocks; n++) {
            for (size_t b = 0; b < size; b++) {
                blk[b] = (uint8_t) (rng() & 0xFF);
            }
            check_block(f, blk.data(), size, c_rand, "(b) random bytes");
        }

        // (d) every byte position x every byte value, random elsewhere
        for (size_t pos = 0; pos < size; pos++) {
            for (int v = 0; v < 256; v++) {
                for (size_t b = 0; b < size; b++) {
                    blk[b] = (uint8_t) (rng() & 0xFF);
                }
                blk[pos] = (uint8_t) v;
                check_block(f, blk.data(), size, c_sweep, "(d) byte sweep");
            }
        }

        const uint64_t blocks = c_pack.blocks + c_ref.blocks + c_rand.blocks + c_sweep.blocks;
        const uint64_t bad_b  = c_pack.bad_blocks + c_ref.bad_blocks + c_rand.bad_blocks + c_sweep.bad_blocks;
        const uint64_t bad_v  = c_pack.bad_values + c_ref.bad_values + c_rand.bad_values + c_sweep.bad_values;

        printf("%s: %" PRIu64 " blocks x 8 calls: (a) packed %" PRIu64 " [%" PRIu64 " bad], quantize_row_ref %" PRIu64 " [%" PRIu64 " bad]"
               "; (b) random bytes %" PRIu64 " [%" PRIu64 " bad]; (d) byte sweep %" PRIu64 " [%" PRIu64 " bad]"
               " -> mismatching blocks %" PRIu64 ", values %" PRIu64 "\n",
               f.name, blocks, c_pack.blocks, c_pack.bad_blocks, c_ref.blocks, c_ref.bad_blocks,
               c_rand.blocks, c_rand.bad_blocks, c_sweep.blocks, c_sweep.bad_blocks, bad_b, bad_v);
        printf("%s: packer: %" PRIu64 " blocks not decoding to code * d; quantize_row_ref byte-identical to the packer in %" PRIu64 " of %" PRIu64 " expected cases\n",
               f.name, pack_bad, canon_n - canon_bad, canon_n);

        ok = ok && bad_b == 0 && pack_bad == 0 && canon_bad == 0 && canon_n > 0;
    }

    printf("%s\n", ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
}
