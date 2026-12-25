// Fork block types (T3_2, T3_3, T3_4, U9_2, T3_6, U9_3, P5_1, P5_2, U27_1, U81_1, U27_2, P5_4, T3_7) x Q8_0: the CPU backend's vec_dot (SIMD where
// the build has it, else the generic C) against a double-precision reference built from the base library's own dequantizers.
//
// The weights are random bytes, not quantizer output, so every byte value of every digit position is decoded (the
// dequantizer and the kernels share the digit formula, which is defined for any byte); the fp16 scales are random, and
// T3_2's grid codes are random bytes.
// The activations are random Q8_0 blocks over the whole int8 range, -128 included. A dot product passes when it is
// within TOL of the sum of |w * y|: rounding in the kernels' float accumulation is ~1e-7 of that sum, one wrong weight
// is ~1/n of it (>= 1e-4 for the lengths here). Every case also runs on buffers offset by 2 bytes, since T3_3, T3_4, U9_2,
// P5_2 and T3_6 rows are only 2-byte aligned. A U9_3 block is an odd number of bytes, so its rows start anywhere: its weights
// also run offset by 1 byte, with the activations at an even address (an odd offset of a Q8_0 block, or of a block that
// holds fp16 scales, would make a sanitizer flag the test, not a kernel). The 640-weight types (P5_4, T3_7) run at multiples of 640.

#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static const double TOL = 2e-6;

struct fork_type {
    ggml_type type;
    // byte offsets of the fp16 scales in a block (-1: none; up to ten, the 640-weight types' d[0..9])
    int fp16_scale_offset[10];
};

static const fork_type k_types[] = {
    { GGML_TYPE_T3_2,  { -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 } },
    { GGML_TYPE_T3_3,  {  0,  2, -1, -1, -1, -1, -1, -1, -1, -1 } },
    { GGML_TYPE_T3_4,  { -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 } },
    { GGML_TYPE_U9_2,  { -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 } },
    { GGML_TYPE_T3_6,  { -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 } },
    { GGML_TYPE_U9_3,  { -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 } },
    { GGML_TYPE_P5_1,  { 38, -1, -1, -1, -1, -1, -1, -1, -1, -1 } },
    { GGML_TYPE_U27_1, {  0, -1, -1, -1, -1, -1, -1, -1, -1, -1 } },
    { GGML_TYPE_U81_1, {  0, -1, -1, -1, -1, -1, -1, -1, -1, -1 } },
    { GGML_TYPE_U27_2, { 80, -1, -1, -1, -1, -1, -1, -1, -1, -1 } },
    { GGML_TYPE_P5_2,  { 38, 40, -1, -1, -1, -1, -1, -1, -1, -1 } },
    { GGML_TYPE_P5_4,  {  0,  2,  4,  6,  8, 10, 12, 14, 16, 18 } },
    { GGML_TYPE_T3_7,  {  0,  2,  4,  6,  8, 10, 12, 14, 16, 18 } },
};

static const std::vector<int64_t> k_lengths = { 64, 512, 768, 1536, 1856, 2304, 2688, 4096, 5120, 7168 };
static const std::vector<int64_t> k_lengths_640 = { 640, 2560, 5120, 7680 };

// random Q8_0 blocks: d in [2^-10, 2^-4), qs over the whole int8 range; ext = true makes every qs -128 or 127
static void fill_q8_0(std::vector<uint8_t> & buf, int64_t n, std::mt19937 & rng, bool ext) {
    const size_t bsz = ggml_type_size(GGML_TYPE_Q8_0);
    const int64_t nb = n / ggml_blck_size(GGML_TYPE_Q8_0);
    std::uniform_real_distribution<float> ud(-10.0f, -4.0f);
    for (int64_t i = 0; i < nb; i++) {
        uint8_t * b = buf.data() + i*bsz;
        const ggml_fp16_t d = ggml_fp32_to_fp16(std::exp2(ud(rng)));
        memcpy(b, &d, sizeof(d));
        for (size_t j = sizeof(d); j < bsz; j++) {
            b[j] = ext ? ((rng() & 1) ? 0x80 : 0x7F) : (uint8_t) rng();
        }
    }
}

static void fill_weights(std::vector<uint8_t> & buf, const fork_type & ft, int64_t n, std::mt19937 & rng) {
    for (auto & b : buf) {
        b = (uint8_t) rng();
    }
    const size_t bsz = ggml_type_size(ft.type);
    const int64_t nb = n / ggml_blck_size(ft.type);
    std::uniform_real_distribution<float> ud(-8.0f, 0.0f);
    for (int64_t i = 0; i < nb; i++) {
        for (int k = 0; k < 10; k++) {
            if (ft.fp16_scale_offset[k] < 0) {
                continue;
            }
            const float v = std::exp2(ud(rng)) * ((rng() & 1) ? 1.0f : -1.0f);
            const ggml_fp16_t d = ggml_fp32_to_fp16(v);
            memcpy(buf.data() + i*bsz + ft.fp16_scale_offset[k], &d, sizeof(d));
        }
    }
}

// returns the number of failures
static int run_case(const fork_type & ft, int64_t n, size_t off, bool ext, std::mt19937 & rng, bool verbose) {
    const auto * tt    = ggml_get_type_traits(ft.type);
    const auto * tr_q8 = ggml_get_type_traits(GGML_TYPE_Q8_0);
    const auto * cpu   = ggml_get_type_traits_cpu(ft.type);
    if (cpu->vec_dot == nullptr || cpu->vec_dot_type != GGML_TYPE_Q8_0) {
        printf("  %-6s: no vec_dot against Q8_0\n", ggml_type_name(ft.type));
        return 1;
    }
    const size_t wsz = ggml_row_size(ft.type, n);
    const size_t ysz = ggml_row_size(GGML_TYPE_Q8_0, n);
    // a Q8_0 block stays at an even address
    const size_t yoff = off & ~(size_t) 1;
    std::vector<uint8_t> wbuf(wsz + off), ybuf(ysz + yoff);
    std::vector<uint8_t> w(wsz), y(ysz);
    fill_weights(w, ft, n, rng);
    fill_q8_0(y, n, rng, ext);
    memcpy(wbuf.data() + off, w.data(), wsz);
    memcpy(ybuf.data() + yoff, y.data(), ysz);

    std::vector<float> wf(n), yf(n);
    tt->to_float(w.data(), wf.data(), n);
    tr_q8->to_float(y.data(), yf.data(), n);
    double ref = 0.0;
    double mag = 0.0;
    for (int64_t i = 0; i < n; i++) {
        ref += (double) wf[i] * (double) yf[i];
        mag += std::fabs((double) wf[i] * (double) yf[i]);
    }

    float got = 0.0f;
    cpu->vec_dot((int) n, &got, 0, wbuf.data() + off, 0, ybuf.data() + yoff, 0, 1);

    const double err = std::fabs((double) got - ref);
    const bool ok = std::isfinite(got) && err <= TOL*mag + 1e-30;
    if (!ok || verbose) {
        printf("  %-6s n=%-5lld off=%zu%s: got %.9g ref %.9g |err|/sum|wy| = %.3g  %s\n", ggml_type_name(ft.type),
               (long long) n, off, ext ? " ext" : "", got, ref, mag > 0 ? err/mag : err, ok ? "ok" : "FAIL");
    }
    return ok ? 0 : 1;
}

int main(int argc, char ** argv) {
    const bool verbose = argc > 1 && strcmp(argv[1], "-v") == 0;
    ggml_cpu_init();
    std::mt19937 rng(1234);
    int fails = 0;
    int cases = 0;
    for (const auto & ft : k_types) {
        int tfails = 0;
        int tcases = 0;
        const bool b640 = ggml_blck_size(ft.type) == 640;
        for (int64_t n : b640 ? k_lengths_640 : k_lengths) {
            if (n % ggml_blck_size(ft.type) != 0) {
                continue;
            }
            for (size_t off = 0; off <= 2; off++) {
                if (off == 1 && ggml_type_size(ft.type) % 2 == 0) {
                    continue;
                }
                for (int rep = 0; rep < 8; rep++) {
                    tfails += run_case(ft, n, off, rep == 0, rng, verbose && rep < 2);
                    tcases++;
                }
            }
        }
        printf("%-6s: %d / %d cases pass\n", ggml_type_name(ft.type), tcases - tfails, tcases);
        fails += tfails;
        cases += tcases;
    }
    printf("%s: %d / %d cases pass\n", fails ? "FAIL" : "OK", cases - fails, cases);
    return fails ? 1 : 0;
}
