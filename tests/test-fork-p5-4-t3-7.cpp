// P5_4 and T3_7 (fork) against their layout, written out here from ggml-common.h's description (not the library's
// code), through the public API only:
//   1. every weight position of a block takes every code: blocks built by this file's encoder, dequantized by the
//      library, must give code * scale exactly, with a different scale for each of the ten 64-weight groups;
//   2. the reference quantizer on exact lattice inputs (code * scale) must write this file's encoder's bytes, and the
//      P5_2 / T3_3 quantization of the same input must dequantize to the same floats, bit for bit (a lossless
//      re-layout of the same codes and scales);
//   3. the CPU vec_dot against a double reference from the codes, the scales and the Q8_0 activations, over random and
//      +-127 activations: within TOL of the sum of |w * y| (rounding is ~1e-7 of it; one wrong weight or scale, ~1/n).
// Exit 1 on any failure.

#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static const double TOL = 2e-6;
static long g_checks = 0;
static long g_fail   = 0;

#define CHECK(cond, ...)                                                    \
    do {                                                                    \
        g_checks++;                                                         \
        if (!(cond)) {                                                      \
            if (g_fail < 20) {                                              \
                fprintf(stderr, "FAIL: ");                                  \
                fprintf(stderr, __VA_ARGS__);                               \
                fprintf(stderr, "\n");                                      \
            }                                                               \
            g_fail++;                                                       \
        }                                                                   \
    } while (0)

static void wr16(uint8_t * p, uint16_t v) { p[0] = (uint8_t) (v & 0xFF); p[1] = (uint8_t) (v >> 8); }

// ------------------------------------------------------------------------------------------- the layouts, from the text
// P5_4: d[10]; chunk c: qs[8c+j] (j < 4: A, weights j, 4+j, 8+j; j >= 4: B, weights 12+j', 16+j', 20+j') as
// ceil(q*128/125) << 1 | bit j of X; S = ceil(v*16384/15625) from weights 24..29, P = ceil(p*32/25) from 30, 31,
// X = S | P << 14, X bits 8..18 at bits 11c.. of qx (bytes 180..207)
static void p54_encode(const int * code, const uint16_t * d, uint8_t * blk) {
    memset(blk, 0, 208);
    for (int j = 0; j < 10; j++) wr16(blk + 2*j, d[j]);
    for (int c = 0; c < 20; c++) {
        int u[32];
        for (int i = 0; i < 32; i++) u[i] = code[32*c + i] + 2;
        int v = 0;
        for (int n = 0; n < 6; n++) v = v*5 + u[24 + n];
        const uint32_t S = (uint32_t) (((uint64_t) v*16384 + 15624) / 15625);
        const uint32_t P = (uint32_t) (((5*u[30] + u[31])*32 + 24) / 25);
        const uint32_t X = S | (P << 14);
        for (int j = 0; j < 8; j++) {
            const int a = j < 4 ? j : 12 + (j - 4);
            const int q = 25*u[a] + 5*u[a + 4] + u[a + 8];
            blk[20 + 8*c + j] = (uint8_t) ((((q*128 + 124) / 125) << 1) | ((X >> j) & 1));
        }
        for (int b = 0; b < 11; b++) {
            const int bit = 11*c + b;
            blk[180 + bit/8] |= (uint8_t) (((X >> (8 + b)) & 1) << (bit % 8));
        }
    }
}

// T3_7: d[10]; chunk c: qq[4c+i] digit n = weight 4n+i; qp[2c+j] digits 0..3 = weights 20+4j+n, digit 4 = 28+j;
// weight 30+j = digit (2c+j) % 5 of qx[(2c+j) / 5]; a byte of five trits t (digit 0 first) is ceil(256 q / 243)
static uint8_t enc5(const int * t) {
    int q = 0;
    for (int n = 0; n < 5; n++) q = q*3 + t[n];
    return (uint8_t) ((q*256 + 242) / 243);
}

static void t37_encode(const int * code, const uint16_t * d, uint8_t * blk) {
    memset(blk, 0, 148);
    for (int j = 0; j < 10; j++) wr16(blk + 2*j, d[j]);
    int side[40];
    for (int c = 0; c < 20; c++) {
        int t[32];
        for (int i = 0; i < 32; i++) t[i] = code[32*c + i] + 1;
        for (int i = 0; i < 4; i++) {
            int g[5];
            for (int n = 0; n < 5; n++) g[n] = t[4*n + i];
            blk[20 + 4*c + i] = enc5(g);
        }
        for (int j = 0; j < 2; j++) {
            int g[5];
            for (int n = 0; n < 4; n++) g[n] = t[20 + 4*j + n];
            g[4] = t[28 + j];
            blk[100 + 2*c + j] = enc5(g);
        }
        side[2*c]     = t[30];
        side[2*c + 1] = t[31];
    }
    for (int b = 0; b < 8; b++) blk[140 + b] = enc5(side + 5*b);
}

struct kind {
    ggml_type type;
    ggml_type twin;   // the 128-weight type holding the same codes and scales
    int       lim;    // codes -lim..lim
    size_t    bsz;
    void (*encode)(const int *, const uint16_t *, uint8_t *);
};

static const kind k_kinds[] = {
    { GGML_TYPE_P5_4, GGML_TYPE_P5_2, 2, 208, p54_encode },
    { GGML_TYPE_T3_7, GGML_TYPE_T3_3, 1, 148, t37_encode },
};

// ten distinct exact scales (powers of two), so a weight read with a neighbouring group's scale is off by 2x or more
static void group_scales(uint16_t * d, int shift) {
    for (int j = 0; j < 10; j++) d[j] = ggml_fp32_to_fp16(std::ldexp(1.0f, ((j + shift) % 10) - 4));
}

// 1. every position x every code, dequantized by the library
static void test_positions(const kind & k, std::mt19937 & rng) {
    const auto * tr = ggml_get_type_traits(k.type);
    std::uniform_int_distribution<int> code_d(-k.lim, k.lim);
    std::vector<uint8_t> blk(k.bsz);
    std::vector<float> out(640);
    int code[640];
    uint16_t d[10];
    for (int pos = 0; pos < 640; pos++) {
        for (int v = -k.lim; v <= k.lim; v++) {
            for (int i = 0; i < 640; i++) code[i] = code_d(rng);
            code[pos] = v;
            group_scales(d, pos);
            k.encode(code, d, blk.data());
            tr->to_float(blk.data(), out.data(), 640);
            int bad = 0;
            for (int i = 0; i < 640; i++) {
                const float want = (float) code[i] * ggml_fp16_to_fp32(d[i / 64]);
                bad += std::memcmp(&want, &out[i], sizeof(float)) != 0;
            }
            CHECK(bad == 0, "%s: position %d code %d: %d of 640 weights decode wrong", ggml_type_name(k.type), pos, v, bad);
        }
    }
}

// 2. the reference quantizer on lattice inputs: this file's bytes, and the twin type's floats
static void test_quantizer(const kind & k, std::mt19937 & rng) {
    const auto * tr = ggml_get_type_traits(k.type);
    const auto * tw = ggml_get_type_traits(k.twin);
    std::uniform_int_distribution<int> code_d(-k.lim, k.lim);
    const int nrow = 3;
    const int n = 640*nrow;
    std::vector<int> code(n);
    std::vector<uint16_t> d(10*nrow);
    std::vector<float> x(n), a(n), b(n);
    std::vector<uint8_t> mine(k.bsz*nrow), lib(k.bsz*nrow), twin(ggml_row_size(k.twin, n));
    for (int trial = 0; trial < 50; trial++) {
        for (int r = 0; r < nrow; r++) group_scales(&d[10*r], trial + r);
        for (int i = 0; i < n; i++) code[i] = code_d(rng);
        for (int g = 0; g < 10*nrow; g++) code[64*g + (trial + g) % 64] = (g & 1) ? k.lim : -k.lim;  // amax = lim*d
        for (int i = 0; i < n; i++) x[i] = (float) code[i] * ggml_fp16_to_fp32(d[i / 64]);
        for (int r = 0; r < nrow; r++) k.encode(&code[640*r], &d[10*r], &mine[k.bsz*r]);
        tr->from_float_ref(x.data(), lib.data(), n);
        CHECK(std::memcmp(mine.data(), lib.data(), mine.size()) == 0, "%s: trial %d: the reference quantizer's bytes differ from the layout's",
              ggml_type_name(k.type), trial);
        tw->from_float_ref(x.data(), twin.data(), n);
        tr->to_float(lib.data(), a.data(), n);
        tw->to_float(twin.data(), b.data(), n);
        CHECK(std::memcmp(a.data(), b.data(), n*sizeof(float)) == 0, "%s: trial %d: dequantization differs from %s's",
              ggml_type_name(k.type), trial, ggml_type_name(k.twin));
    }
}

// 3. the CPU vec_dot against a double reference
static void test_vec_dot(const kind & k, std::mt19937 & rng) {
    const auto * trc = ggml_get_type_traits_cpu(k.type);
    const auto * q8  = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    std::uniform_int_distribution<int> code_d(-k.lim, k.lim);
    std::uniform_real_distribution<float> act_d(-1.0f, 1.0f);
    for (int nblk : {1, 2, 4, 7}) {
        const int n = 640*nblk;
        std::vector<int> code(n);
        std::vector<uint16_t> d(10*nblk);
        std::vector<uint8_t> blk(k.bsz*nblk);
        std::vector<float> act(n);
        std::vector<uint8_t> y(ggml_row_size(GGML_TYPE_Q8_0, n));
        std::vector<float> yf(n);
        for (int trial = 0; trial < 20; trial++) {
            for (int b = 0; b < nblk; b++) group_scales(&d[10*b], trial + 3*b);
            for (int i = 0; i < n; i++) code[i] = code_d(rng);
            for (int b = 0; b < nblk; b++) k.encode(&code[640*b], &d[10*b], &blk[k.bsz*b]);
            const bool ext = trial % 4 == 3;  // every activation at +-127 after quantization
            for (int i = 0; i < n; i++) act[i] = ext ? (act_d(rng) < 0 ? -1.0f : 1.0f) : act_d(rng);
            q8->from_float(act.data(), y.data(), n);
            ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(y.data(), yf.data(), n);
            double ref = 0.0, mag = 0.0;
            for (int i = 0; i < n; i++) {
                const double w = (double) code[i] * ggml_fp16_to_fp32(d[i / 64]);
                ref += w * yf[i];
                mag += std::fabs(w * yf[i]);
            }
            float s = 0.0f;
            trc->vec_dot(n, &s, 0, blk.data(), 0, y.data(), 0, 1);
            CHECK(std::fabs((double) s - ref) <= TOL*mag + 1e-30, "%s: vec_dot n=%d trial %d: %.9g, reference %.9g (sum |w y| %.6g)",
                  ggml_type_name(k.type), n, trial, s, ref, mag);
        }
    }
}

int main() {
    ggml_cpu_init();
    std::mt19937 rng(20261220);
    for (const kind & k : k_kinds) {
        const long f0 = g_fail;
        const long c0 = g_checks;
        test_positions(k, rng);
        test_quantizer(k, rng);
        test_vec_dot(k, rng);
        printf("%-5s: %ld checks, %ld failed\n", ggml_type_name(k.type), g_checks - c0, g_fail - f0);
    }
    printf("%s: %ld checks, %ld failed\n", g_fail ? "FAIL" : "OK", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
