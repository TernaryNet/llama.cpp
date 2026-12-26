// sme_probe: what the instructions of the SME2 unit cost, alone and in the loops of a matrix kernel. The loops are written out
// in assembly, so the compiler does not change them. For a processor with SME2 and streaming vectors of 512 bits.
//   c++ -O2 -std=c++17 -mcpu=native+sme2 sme_probe.cpp -o sme_probe && ./sme_probe [threads ...]
// Printed: cycles an instruction (of a core whose clock is measured by a chain of additions before each line), instructions a
// nanosecond, and for loads and stores GB a second. The least of 7 runs.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// nanoseconds of a cycle
static double cycle_ns() {
    double best = 1e9;
    for (int r = 0; r < 5; r++) {
        uint64_t x = 1, n = 40000;
        const double t0 = now();
        __asm__ volatile(
            "1:\n\t"
            "add %0, %0, #1\n\tadd %0, %0, #1\n\tadd %0, %0, #1\n\tadd %0, %0, #1\n\tadd %0, %0, #1\n\t"
            "add %0, %0, #1\n\tadd %0, %0, #1\n\tadd %0, %0, #1\n\tadd %0, %0, #1\n\tadd %0, %0, #1\n\t"
            "subs %1, %1, #1\n\t"
            "b.ne 1b\n\t"
            : "+r"(x), "+r"(n) : : "cc");
        best = std::min(best, (now() - t0)*1e9/(40000*10));
    }
    return best;
}

typedef void (*loop_fn)(const char * p, const char * q, int64_t n, int64_t r);

#define CLOBBERS                                                                                                                 \
    "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15", "v0", "v1", "v2", "v3", "v4", "v5", "v6", \
    "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24",     \
    "v25", "v26", "v27", "v28", "v29", "v30", "v31", "cc", "memory"

// r times: x3 = p, x4 = q, then n times the body
#define LOOP(fn, before, body, after)                                                                                             \
    static void fn(const char * p, const char * q, int64_t n, int64_t r) {                                                        \
        __asm__ volatile(                                                                                                         \
            before                                                                                                                \
            "mov w8, #0\n\tmov w12, #0\n\t"                                                                                       \
            ".p2align 6\n\t"                                                                                                      \
            "2:\n\tmov x3, %[p]\n\tmov x4, %[q]\n\tmov x5, %[n]\n\t"                                                              \
            "1:\n\t" body                                                                                                         \
            "subs x5, x5, #1\n\tb.ne 1b\n\t"                                                                                      \
            "subs %[r], %[r], #1\n\tb.ne 2b\n\t"                                                                                  \
            after                                                                                                                 \
            : [r] "+r"(r) : [p] "r"(p), [q] "r"(q), [n] "r"(n) : CLOBBERS);                                                       \
    }
#define PRED "ptrue p0.s\n\tptrue p1.s\n\tptrue p2.b\n\tptrue pn8.s\n\t"
#define SM(fn, body)   LOOP(fn, "smstart\n\t" PRED, body, "smstop\n\t")
#define NEON(fn, body) LOOP(fn, "", body, "")
#define I(x)   x "\n\t"
#define X2(x)  x x
#define X4(x)  X2(x) X2(x)
#define X8(x)  X4(x) X4(x)
#define X16(x) X8(x) X8(x)

// ---- outer products
SM(fmopa1, X16(I("fmopa za0.s, p0/m, p1/m, z0.s, z1.s")))
SM(fmopa2, X8(I("fmopa za0.s, p0/m, p1/m, z0.s, z1.s") I("fmopa za1.s, p0/m, p1/m, z0.s, z2.s")))
#define TILES4(op, a, b) I(op " za0.s, " a ", z0." b ", z4." b) I(op " za1.s, " a ", z0." b ", z5." b) I(op " za2.s, " a ", z0." b ", z6." b) I(op " za3.s, " a ", z0." b ", z7." b)
SM(fmopa4,  X4(TILES4("fmopa", "p0/m, p1/m", "s")))
SM(smopa4b, X4(TILES4("smopa", "p2/m, p2/m", "b")))
SM(usmopa4b, X4(TILES4("usmopa", "p2/m, p2/m", "b")))
SM(smopa2h, X4(TILES4("smopa", "p2/m, p2/m", "h")))
SM(bfmopa4, X4(TILES4("bfmopa", "p2/m, p2/m", "h")))
SM(fmopa4h, X4(TILES4("fmopa", "p2/m, p2/m", "h")))
SM(zero_za, X4(I("zero {za}")))

// ---- loads, 1024 bytes a body
SM(ld1_1, I("ld1w {z0.s}, p0/z, [x3]") I("ld1w {z1.s}, p0/z, [x3, #1, mul vl]") I("ld1w {z2.s}, p0/z, [x3, #2, mul vl]") I("ld1w {z3.s}, p0/z, [x3, #3, mul vl]")
          I("ld1w {z4.s}, p0/z, [x3, #4, mul vl]") I("ld1w {z5.s}, p0/z, [x3, #5, mul vl]") I("ld1w {z6.s}, p0/z, [x3, #6, mul vl]") I("ld1w {z7.s}, p0/z, [x3, #7, mul vl]")
          I("add x3, x3, #512")
          I("ld1w {z16.s}, p0/z, [x3]") I("ld1w {z17.s}, p0/z, [x3, #1, mul vl]") I("ld1w {z18.s}, p0/z, [x3, #2, mul vl]") I("ld1w {z19.s}, p0/z, [x3, #3, mul vl]")
          I("ld1w {z20.s}, p0/z, [x3, #4, mul vl]") I("ld1w {z21.s}, p0/z, [x3, #5, mul vl]") I("ld1w {z22.s}, p0/z, [x3, #6, mul vl]") I("ld1w {z23.s}, p0/z, [x3, #7, mul vl]")
          I("add x3, x3, #512"))
SM(ld1_2, I("ld1w {z0.s-z1.s}, pn8/z, [x3]") I("ld1w {z2.s-z3.s}, pn8/z, [x3, #2, mul vl]") I("ld1w {z4.s-z5.s}, pn8/z, [x3, #4, mul vl]") I("ld1w {z6.s-z7.s}, pn8/z, [x3, #6, mul vl]")
          I("ld1w {z16.s-z17.s}, pn8/z, [x3, #8, mul vl]") I("ld1w {z18.s-z19.s}, pn8/z, [x3, #10, mul vl]") I("ld1w {z20.s-z21.s}, pn8/z, [x3, #12, mul vl]") I("ld1w {z22.s-z23.s}, pn8/z, [x3, #14, mul vl]")
          I("add x3, x3, #1024"))
SM(ld1_4, I("ld1w {z0.s-z3.s}, pn8/z, [x3]") I("ld1w {z4.s-z7.s}, pn8/z, [x3, #4, mul vl]") I("ld1w {z16.s-z19.s}, pn8/z, [x3, #8, mul vl]") I("ld1w {z20.s-z23.s}, pn8/z, [x3, #12, mul vl]")
          I("add x3, x3, #1024"))
// four registers a load that lie four apart: the form a compiler takes when it wants the vectors spread
SM(ld1_4s, I("ld1w {z0.s, z4.s, z8.s, z12.s}, pn8/z, [x3]") I("ld1w {z1.s, z5.s, z9.s, z13.s}, pn8/z, [x3, #4, mul vl]") I("ld1w {z16.s, z20.s, z24.s, z28.s}, pn8/z, [x3, #8, mul vl]") I("ld1w {z17.s, z21.s, z25.s, z29.s}, pn8/z, [x3, #12, mul vl]")
           I("add x3, x3, #1024"))
SM(ld1_4b, I("ld1b {z0.b-z3.b}, pn8/z, [x3]") I("ld1b {z4.b-z7.b}, pn8/z, [x3, #4, mul vl]") I("ld1b {z16.b-z19.b}, pn8/z, [x3, #8, mul vl]") I("ld1b {z20.b-z23.b}, pn8/z, [x3, #12, mul vl]")
          I("add x3, x3, #1024"))
SM(ldr_za, I("ldr za[w12, 0], [x3]") I("ldr za[w12, 1], [x3, #1, mul vl]") I("ldr za[w12, 2], [x3, #2, mul vl]") I("ldr za[w12, 3], [x3, #3, mul vl]")
           I("ldr za[w12, 4], [x3, #4, mul vl]") I("ldr za[w12, 5], [x3, #5, mul vl]") I("ldr za[w12, 6], [x3, #6, mul vl]") I("ldr za[w12, 7], [x3, #7, mul vl]")
           I("ldr za[w12, 8], [x3, #8, mul vl]") I("ldr za[w12, 9], [x3, #9, mul vl]") I("ldr za[w12, 10], [x3, #10, mul vl]") I("ldr za[w12, 11], [x3, #11, mul vl]")
           I("ldr za[w12, 12], [x3, #12, mul vl]") I("ldr za[w12, 13], [x3, #13, mul vl]") I("ldr za[w12, 14], [x3, #14, mul vl]") I("ldr za[w12, 15], [x3, #15, mul vl]")
           I("add x3, x3, #1024"))
// ---- stores, 1024 bytes a body
SM(st1_1, I("st1w {z0.s}, p0, [x3]") I("st1w {z1.s}, p0, [x3, #1, mul vl]") I("st1w {z2.s}, p0, [x3, #2, mul vl]") I("st1w {z3.s}, p0, [x3, #3, mul vl]")
          I("st1w {z4.s}, p0, [x3, #4, mul vl]") I("st1w {z5.s}, p0, [x3, #5, mul vl]") I("st1w {z6.s}, p0, [x3, #6, mul vl]") I("st1w {z7.s}, p0, [x3, #7, mul vl]")
          I("add x3, x3, #512")
          I("st1w {z0.s}, p0, [x3]") I("st1w {z1.s}, p0, [x3, #1, mul vl]") I("st1w {z2.s}, p0, [x3, #2, mul vl]") I("st1w {z3.s}, p0, [x3, #3, mul vl]")
          I("st1w {z4.s}, p0, [x3, #4, mul vl]") I("st1w {z5.s}, p0, [x3, #5, mul vl]") I("st1w {z6.s}, p0, [x3, #6, mul vl]") I("st1w {z7.s}, p0, [x3, #7, mul vl]")
          I("add x3, x3, #512"))
SM(st1_4, I("st1w {z0.s-z3.s}, pn8, [x3]") I("st1w {z4.s-z7.s}, pn8, [x3, #4, mul vl]") I("st1w {z0.s-z3.s}, pn8, [x3, #8, mul vl]") I("st1w {z4.s-z7.s}, pn8, [x3, #12, mul vl]")
          I("add x3, x3, #1024"))

// ---- between ZA and the vectors, four vectors an instruction
SM(mova_ver, X2(I("mova {z0.s-z3.s}, za0v.s[w12, 0:3]") I("mova {z4.s-z7.s}, za1v.s[w12, 0:3]") I("mova {z16.s-z19.s}, za2v.s[w12, 0:3]") I("mova {z20.s-z23.s}, za3v.s[w12, 0:3]")
                I("mova {z0.s-z3.s}, za0v.s[w12, 0:3]") I("mova {z4.s-z7.s}, za1v.s[w12, 0:3]") I("mova {z16.s-z19.s}, za2v.s[w12, 0:3]") I("mova {z20.s-z23.s}, za3v.s[w12, 0:3]")))
SM(mova_hor, X4(I("mova {z0.s-z3.s}, za0h.s[w12, 0:3]") I("mova {z4.s-z7.s}, za1h.s[w12, 0:3]") I("mova {z16.s-z19.s}, za2h.s[w12, 0:3]") I("mova {z20.s-z23.s}, za3h.s[w12, 0:3]")))
SM(mova_arr, X4(I("mova {z0.d-z3.d}, za.d[w8, 0, vgx4]") I("mova {z4.d-z7.d}, za.d[w8, 1, vgx4]") I("mova {z16.d-z19.d}, za.d[w8, 2, vgx4]") I("mova {z20.d-z23.d}, za.d[w8, 3, vgx4]")))
SM(mova_in,  X4(I("mova za.d[w8, 0, vgx4], {z0.d-z3.d}") I("mova za.d[w8, 1, vgx4], {z0.d-z3.d}") I("mova za.d[w8, 2, vgx4], {z0.d-z3.d}") I("mova za.d[w8, 3, vgx4], {z0.d-z3.d}")))
SM(mova_1,   X4(I("mov z0.s, p0/m, za0v.s[w12, 0]") I("mov z1.s, p0/m, za1v.s[w12, 1]") I("mov z2.s, p0/m, za2v.s[w12, 2]") I("mov z3.s, p0/m, za3v.s[w12, 3]")))

// ---- sums in ZA, four vectors an instruction, eight groups of them in turn
#define ZA8(op, args) I(op " za.s[w8, 0, vgx4], " args) I(op " za.s[w8, 1, vgx4], " args) I(op " za.s[w8, 2, vgx4], " args) I(op " za.s[w8, 3, vgx4], " args) \
                      I(op " za.s[w8, 4, vgx4], " args) I(op " za.s[w8, 5, vgx4], " args) I(op " za.s[w8, 6, vgx4], " args) I(op " za.s[w8, 7, vgx4], " args)
SM(za_fadd,    X2(ZA8("fadd", "{z0.s-z3.s}")))
SM(za_fmla_1,  X2(ZA8("fmla", "{z0.s-z3.s}, z8.s")))
SM(za_fmla_4,  X2(ZA8("fmla", "{z0.s-z3.s}, {z4.s-z7.s}")))
SM(za_fmla_i,  X2(ZA8("fmla", "{z0.s-z3.s}, z8.s[1]")))
SM(za_sdot_1,  X2(ZA8("sdot", "{z0.b-z3.b}, z8.b")))
SM(za_sdot_4,  X2(ZA8("sdot", "{z0.b-z3.b}, {z4.b-z7.b}")))
SM(za_sdot_i,  X2(ZA8("sdot", "{z0.b-z3.b}, z8.b[1]")))
SM(za_usdot_i, X2(ZA8("usdot", "{z0.b-z3.b}, z8.b[1]")))
SM(za_sdot_1g, X16(I("sdot za.s[w8, 0, vgx4], {z0.b-z3.b}, z8.b[1]")))
SM(za_sdot_2g, X8(I("sdot za.s[w8, 0, vgx4], {z0.b-z3.b}, z8.b[1]") I("sdot za.s[w8, 1, vgx4], {z0.b-z3.b}, z8.b[1]")))
SM(za_sdot_4g, X4(I("sdot za.s[w8, 0, vgx4], {z0.b-z3.b}, z8.b[1]") I("sdot za.s[w8, 1, vgx4], {z0.b-z3.b}, z8.b[1]") I("sdot za.s[w8, 2, vgx4], {z0.b-z3.b}, z8.b[1]") I("sdot za.s[w8, 3, vgx4], {z0.b-z3.b}, z8.b[1]")))

// ---- table lookups from ZT0 and the conversions, four vectors an instruction (or as named)
SM(luti4_s4, X4(I("luti4 {z0.s-z3.s}, zt0, z8[0]") I("luti4 {z4.s-z7.s}, zt0, z8[1]") I("luti4 {z16.s-z19.s}, zt0, z8[0]") I("luti4 {z20.s-z23.s}, zt0, z8[1]")))
SM(luti4_b2, X4(I("luti4 {z0.b-z1.b}, zt0, z8[0]") I("luti4 {z2.b-z3.b}, zt0, z8[1]") I("luti4 {z4.b-z5.b}, zt0, z8[2]") I("luti4 {z6.b-z7.b}, zt0, z8[3]")))
SM(luti2_b4, X4(I("luti2 {z0.b-z3.b}, zt0, z8[0]") I("luti2 {z4.b-z7.b}, zt0, z8[1]") I("luti2 {z16.b-z19.b}, zt0, z8[2]") I("luti2 {z20.b-z23.b}, zt0, z8[3]")))
SM(luti2_s4, X4(I("luti2 {z0.s-z3.s}, zt0, z8[0]") I("luti2 {z4.s-z7.s}, zt0, z8[1]") I("luti2 {z16.s-z19.s}, zt0, z8[2]") I("luti2 {z20.s-z23.s}, zt0, z8[3]")))
SM(scvtf4,   X4(I("scvtf {z0.s-z3.s}, {z8.s-z11.s}") I("scvtf {z4.s-z7.s}, {z8.s-z11.s}") I("scvtf {z16.s-z19.s}, {z8.s-z11.s}") I("scvtf {z20.s-z23.s}, {z8.s-z11.s}")))
SM(sunpk_s4, X4(I("sunpk {z0.s-z3.s}, {z8.h-z9.h}") I("sunpk {z4.s-z7.s}, {z8.h-z9.h}") I("sunpk {z16.s-z19.s}, {z8.h-z9.h}") I("sunpk {z20.s-z23.s}, {z8.h-z9.h}")))
SM(add_b4,   X4(I("add {z0.b-z3.b}, {z0.b-z3.b}, z8.b") I("add {z4.b-z7.b}, {z4.b-z7.b}, z8.b") I("add {z16.b-z19.b}, {z16.b-z19.b}, z8.b") I("add {z20.b-z23.b}, {z20.b-z23.b}, z8.b")))

// ---- one vector at a time in streaming mode, eight results in turn
#define Z8(op, t, args) I(op " z0." t ", " args) I(op " z1." t ", " args) I(op " z2." t ", " args) I(op " z3." t ", " args) \
                        I(op " z4." t ", " args) I(op " z5." t ", " args) I(op " z6." t ", " args) I(op " z7." t ", " args)
#define ZR(op, t, args) I(op " z16." t ", " args) I(op " z17." t ", " args) I(op " z18." t ", " args) I(op " z19." t ", " args) \
                        I(op " z20." t ", " args) I(op " z21." t ", " args) I(op " z22." t ", " args) I(op " z23." t ", " args)
SM(z_fmla,  Z8("fmla", "s", "p0/m, z30.s, z31.s") ZR("fmla", "s", "p0/m, z30.s, z31.s"))
SM(z_fmul,  Z8("fmul", "s", "z30.s, z31.s") ZR("fmul", "s", "z30.s, z31.s"))
SM(z_fadd,  Z8("fadd", "s", "z30.s, z31.s") ZR("fadd", "s", "z30.s, z31.s"))
SM(z_add,   Z8("add", "b", "z30.b, z31.b") ZR("add", "b", "z30.b, z31.b"))
SM(z_and,   Z8("and", "d", "z30.d, z31.d") ZR("and", "d", "z30.d, z31.d"))
SM(z_lsr,   Z8("lsr", "b", "z30.b, #4") ZR("lsr", "b", "z30.b, #4"))
SM(z_mul,   Z8("mul", "b", "z30.b, z31.b") ZR("mul", "b", "z30.b, z31.b"))
SM(z_umulh, Z8("umulh", "b", "z30.b, z31.b") ZR("umulh", "b", "z30.b, z31.b"))
SM(z_tbl,   Z8("tbl", "b", "{z30.b}, z31.b") ZR("tbl", "b", "{z30.b}, z31.b"))
SM(z_uzp1,  Z8("uzp1", "b", "z30.b, z31.b") ZR("uzp1", "b", "z30.b, z31.b"))
SM(z_sdot,  Z8("sdot", "s", "z30.b, z31.b") ZR("sdot", "s", "z30.b, z31.b"))
SM(v_sdot_sm, X2(I("sdot v0.4s, v30.16b, v31.16b") I("sdot v1.4s, v30.16b, v31.16b") I("sdot v2.4s, v30.16b, v31.16b") I("sdot v3.4s, v30.16b, v31.16b")
                 I("sdot v4.4s, v30.16b, v31.16b") I("sdot v5.4s, v30.16b, v31.16b") I("sdot v6.4s, v30.16b, v31.16b") I("sdot v7.4s, v30.16b, v31.16b")))

// ---- NEON outside streaming mode, for comparison
#define V8(op, t, args) I(op " v0." t ", " args) I(op " v1." t ", " args) I(op " v2." t ", " args) I(op " v3." t ", " args) \
                        I(op " v4." t ", " args) I(op " v5." t ", " args) I(op " v6." t ", " args) I(op " v7." t ", " args)
#define VR(op, t, args) I(op " v16." t ", " args) I(op " v17." t ", " args) I(op " v18." t ", " args) I(op " v19." t ", " args) \
                        I(op " v20." t ", " args) I(op " v21." t ", " args) I(op " v22." t ", " args) I(op " v23." t ", " args)
NEON(v_fmla,  V8("fmla", "4s", "v30.4s, v31.4s") VR("fmla", "4s", "v30.4s, v31.4s"))
NEON(v_sdot,  V8("sdot", "4s", "v30.16b, v31.16b") VR("sdot", "4s", "v30.16b, v31.16b"))
NEON(v_smmla, V8("smmla", "4s", "v30.16b, v31.16b") VR("smmla", "4s", "v30.16b, v31.16b"))
NEON(v_bfdot, V8("bfdot", "4s", "v30.8h, v31.8h") VR("bfdot", "4s", "v30.8h, v31.8h"))
NEON(v_tbl,   V8("tbl", "16b", "{v30.16b}, v31.16b") VR("tbl", "16b", "{v30.16b}, v31.16b"))
NEON(v_ucvtf, V8("ucvtf", "4s", "v30.4s") VR("ucvtf", "4s", "v30.4s"))
NEON(v_add,   V8("add", "16b", "v30.16b, v31.16b") VR("add", "16b", "v30.16b, v31.16b"))

// ---- the switches, and whether the core goes on with NEON while the unit still works
NEON(start_stop,    I("smstart") I("smstop"))
LOOP(start_stop_sm, "smstart za\n\t", I("smstart sm") I("smstop sm"), "smstop za\n\t")
#define FMOPA64 X16(TILES4("fmopa", "p0/m, p1/m", "s"))
#define FMLA256 X16(V8("fmla", "4s", "v30.4s, v31.4s") VR("fmla", "4s", "v30.4s, v31.4s"))
LOOP(burst_sme,  "smstart za\n\t", I("smstart sm") PRED FMOPA64 FMOPA64 I("smstop sm"), "smstop za\n\t")
LOOP(burst_neon, "smstart za\n\t", FMLA256 X2(""), "smstop za\n\t")
LOOP(burst_both, "smstart za\n\t", I("smstart sm") PRED FMOPA64 FMOPA64 I("smstop sm") FMLA256, "smstop za\n\t")

// ---- the loop of a kernel: a panel of 2048 weights of 16 rows (p, 128 KB) against 64 columns (q, 512 KB): 8192 outer products
// one vector a load, the columns in four blocks of 128 KB one behind the other (x4, x6, x7, x9)
LOOP(k_single, "smstart\n\t" PRED "add x6, %[q], #32, lsl #12\n\tadd x7, %[q], #64, lsl #12\n\tadd x9, %[q], #96, lsl #12\n\t",
             I("ld1w {z0.s}, p0/z, [x3]") I("ld1w {z4.s}, p0/z, [x4]") I("ld1w {z5.s}, p0/z, [x6]") I("ld1w {z6.s}, p0/z, [x7]") I("ld1w {z7.s}, p0/z, [x9]") TILES4("fmopa", "p0/m, p1/m", "s")
             I("add x3, x3, #64") I("add x4, x4, #64") I("add x6, x6, #64") I("add x7, x7, #64") I("add x9, x9, #64"), "smstop\n\t")
#define T4(w, a, b, c, d) I("fmopa za0.s, p0/m, p1/m, z" #w ".s, z" #a ".s") I("fmopa za1.s, p0/m, p1/m, z" #w ".s, z" #b ".s") I("fmopa za2.s, p0/m, p1/m, z" #w ".s, z" #c ".s") I("fmopa za3.s, p0/m, p1/m, z" #w ".s, z" #d ".s")
#define LD4(a, b, base, off) I("ld1w {z" #a ".s-z" #b ".s}, pn8/z, [" base ", #" #off ", mul vl]")
// four vectors a load: four weights, then for each of them its 64 columns right before their products
SM(k_x4, LD4(0, 3, "x3", 0) LD4(4, 7, "x4", 0) T4(0, 4, 5, 6, 7) LD4(16, 19, "x4", 4) T4(1, 16, 17, 18, 19) LD4(20, 23, "x4", 8) T4(2, 20, 21, 22, 23) LD4(24, 27, "x4", 12) T4(3, 24, 25, 26, 27)
         I("add x3, x3, #256") I("add x4, x4, #1024"))
// the same with all loads first
SM(k_x4_first, LD4(0, 3, "x3", 0) LD4(4, 7, "x4", 0) LD4(16, 19, "x4", 4) LD4(20, 23, "x4", 8) LD4(24, 27, "x4", 12) T4(0, 4, 5, 6, 7) T4(1, 16, 17, 18, 19) T4(2, 20, 21, 22, 23) T4(3, 24, 25, 26, 27)
               I("add x3, x3, #256") I("add x4, x4, #1024"))
// the same with the four products of a load in another order of the tiles, so that a tile's next product comes sooner or later
SM(k_x4_rev, LD4(0, 3, "x3", 0) LD4(4, 7, "x4", 0) I("fmopa za3.s, p0/m, p1/m, z0.s, z7.s") I("fmopa za2.s, p0/m, p1/m, z0.s, z6.s") I("fmopa za1.s, p0/m, p1/m, z0.s, z5.s") I("fmopa za0.s, p0/m, p1/m, z0.s, z4.s")
             LD4(16, 19, "x4", 4) T4(1, 16, 17, 18, 19) LD4(20, 23, "x4", 8) T4(2, 20, 21, 22, 23) LD4(24, 27, "x4", 12) T4(3, 24, 25, 26, 27) I("add x3, x3, #256") I("add x4, x4, #1024"))
// four vectors a load in registers four apart, and one register list for all columns
#define LDS(a, b, c, d, base, off) I("ld1w {z" #a ".s, z" #b ".s, z" #c ".s, z" #d ".s}, pn8/z, [" base ", #" #off ", mul vl]")
SM(k_x4_spread, LDS(16, 20, 24, 28, "x3", 0) LDS(17, 21, 25, 29, "x4", 0) T4(16, 17, 21, 25, 29) LDS(17, 21, 25, 29, "x4", 4) T4(20, 17, 21, 25, 29) LDS(17, 21, 25, 29, "x4", 8) T4(24, 17, 21, 25, 29)
                LDS(17, 21, 25, 29, "x4", 12) T4(28, 17, 21, 25, 29) I("add x3, x3, #256") I("add x4, x4, #1024"))
// two groups of 16 rows against 32 columns: two loads for eight products (p: 32 rows a weight)
SM(k_2x2, X2(LD4(0, 3, "x3", 0) LD4(4, 7, "x4", 0)
          I("fmopa za0.s, p0/m, p1/m, z0.s, z4.s") I("fmopa za1.s, p0/m, p1/m, z0.s, z5.s") I("fmopa za2.s, p0/m, p1/m, z1.s, z4.s") I("fmopa za3.s, p0/m, p1/m, z1.s, z5.s")
          I("fmopa za0.s, p0/m, p1/m, z2.s, z6.s") I("fmopa za1.s, p0/m, p1/m, z2.s, z7.s") I("fmopa za2.s, p0/m, p1/m, z3.s, z6.s") I("fmopa za3.s, p0/m, p1/m, z3.s, z7.s")
          I("add x3, x3, #256") I("add x4, x4, #256")))
// four vectors a load and a request for the lines 2 KB further on
SM(k_x4_ask, I("prfm pldl2keep, [x4, #2048]") LD4(0, 3, "x3", 0) LD4(4, 7, "x4", 0) T4(0, 4, 5, 6, 7) I("prfm pldl2keep, [x4, #2304]") LD4(16, 19, "x4", 4) T4(1, 16, 17, 18, 19)
             I("prfm pldl2keep, [x4, #2560]") LD4(20, 23, "x4", 8) T4(2, 20, 21, 22, 23) I("prfm pldl2keep, [x4, #2816]") LD4(24, 27, "x4", 12) T4(3, 24, 25, 26, 27) I("add x3, x3, #256") I("add x4, x4, #1024"))

struct probe {
    const char * name;
    loop_fn      fn;
    double       per;    // instructions of the kind that counts, a body
    int          kind;   // 0 no memory; 1 1024 bytes a body from buffers of several sizes; 2 stores; 3 the kernel's loop; 4 k_2x2; 5 k_single
};
static const probe probes[] = {
    { "FMOPA f32, 1 tile",             fmopa1,       16, 0 }, { "FMOPA f32, 2 tiles in turn",   fmopa2,     16, 0 }, { "FMOPA f32, 4 tiles in turn",   fmopa4,  16, 0 },
    { "SMOPA i8 (4 a sum), 4 tiles",   smopa4b,      16, 0 }, { "USMOPA i8 (4 a sum), 4 tiles", usmopa4b,   16, 0 }, { "SMOPA i16 (2 a sum), 4 tiles", smopa2h, 16, 0 },
    { "BFMOPA (2 a sum), 4 tiles",     bfmopa4,      16, 0 }, { "FMOPA f16 (2 a sum), 4 tiles", fmopa4h,    16, 0 }, { "ZERO ZA",                      zero_za,  4, 0 },
    { "MOVA 4 columns of a tile out",  mova_ver,     16, 0 }, { "MOVA 4 rows of a tile out",    mova_hor,   16, 0 }, { "MOVA 4 ZA vectors out",        mova_arr, 16, 0 },
    { "MOVA 4 vectors into ZA",        mova_in,      16, 0 }, { "MOVA 1 column out",            mova_1,     16, 0 },
    { "FADD ZA, 4 vectors",            za_fadd,      16, 0 }, { "FMLA ZA, 4 by 1 vector",       za_fmla_1,  16, 0 }, { "FMLA ZA, 4 by 4 vectors",      za_fmla_4, 16, 0 },
    { "FMLA ZA, 4 by a lane",          za_fmla_i,    16, 0 }, { "SDOT ZA, 4 by 1 vector",       za_sdot_1,  16, 0 }, { "SDOT ZA, 4 by 4 vectors",      za_sdot_4, 16, 0 },
    { "SDOT ZA, 4 by a lane",          za_sdot_i,    16, 0 }, { "USDOT ZA, 4 by a lane",        za_usdot_i, 16, 0 }, { "SDOT ZA, lane, 1 sum",         za_sdot_1g, 16, 0 },
    { "SDOT ZA, lane, 2 sums in turn", za_sdot_2g,   16, 0 }, { "SDOT ZA, lane, 4 sums in turn", za_sdot_4g, 16, 0 },
    { "LUTI4 to 4 f32 vectors",        luti4_s4,     16, 0 }, { "LUTI4 to 2 i8 vectors",        luti4_b2,   16, 0 }, { "LUTI2 to 4 i8 vectors",        luti2_b4, 16, 0 },
    { "LUTI2 to 4 f32 vectors",        luti2_s4,     16, 0 }, { "SCVTF 4 vectors",              scvtf4,     16, 0 }, { "SUNPK i16 to 4 i32 vectors",   sunpk_s4, 16, 0 },
    { "ADD i8, 4 vectors and 1",       add_b4,       16, 0 },
    { "FMLA z",  z_fmla,  16, 0 }, { "FMUL z", z_fmul, 16, 0 }, { "FADD z", z_fadd, 16, 0 }, { "ADD i8 z", z_add, 16, 0 }, { "AND z", z_and, 16, 0 }, { "LSR i8 z", z_lsr, 16, 0 },
    { "MUL i8 z", z_mul, 16, 0 }, { "UMULH i8 z", z_umulh, 16, 0 }, { "TBL z", z_tbl, 16, 0 }, { "UZP1 z", z_uzp1, 16, 0 }, { "SDOT z", z_sdot, 16, 0 },
    { "SDOT v in streaming mode", v_sdot_sm, 16, 0 },
    { "NEON FMLA", v_fmla, 16, 0 }, { "NEON SDOT", v_sdot, 16, 0 }, { "NEON SMMLA", v_smmla, 16, 0 }, { "NEON BFDOT", v_bfdot, 16, 0 }, { "NEON TBL", v_tbl, 16, 0 },
    { "NEON UCVTF", v_ucvtf, 16, 0 }, { "NEON ADD", v_add, 16, 0 },
    { "SMSTART + SMSTOP",              start_stop,    1, 0 }, { "SMSTART SM + SMSTOP SM",       start_stop_sm, 1, 0 },
    { "128 FMOPA in and out",          burst_sme,     1, 0 }, { "256 NEON FMLA",                burst_neon, 1, 0 }, { "128 FMOPA, then 256 NEON FMLA", burst_both, 1, 0 },
    { "LD1W 1 vector",  ld1_1,  16, 1 }, { "LD1W 2 vectors", ld1_2, 8, 1 }, { "LD1W 4 vectors", ld1_4, 4, 1 }, { "LD1W 4 vectors, spread", ld1_4s, 4, 1 }, { "LD1B 4 vectors", ld1_4b, 4, 1 }, { "LDR ZA", ldr_za, 16, 1 },
    { "ST1W 1 vector",  st1_1,  16, 2 }, { "ST1W 4 vectors", st1_4, 4, 2 },
    { "kernel: 1 vector a load",            k_single,   4, 5 }, { "kernel: 4 vectors a load",      k_x4,     16, 3 }, { "kernel: 4, loads first",     k_x4_first, 16, 3 }, { "kernel: 4, spread registers", k_x4_spread, 16, 3 },
    { "kernel: 4, tiles turned",            k_x4_rev,  16, 3 }, { "kernel: 4, requests",           k_x4_ask, 16, 3 }, { "kernel: 2 groups, 2 blocks", k_2x2,      16, 4 },
};

// seconds of the least of 7 runs, each of about ms milliseconds
template <typename F>
static double least(const F & run, int64_t & reps, double ms) {
    reps = 1;
    double t = 0;
    for (;;) {
        const double t0 = now();
        run(reps);
        t = now() - t0;
        if (t > 2e-4 || reps > (int64_t) 1 << 40) {
            break;
        }
        reps *= 4;
    }
    reps = std::max<int64_t>(1, (int64_t) (reps*ms*1e-3/t));
    double best = 1e30;
    for (int r = 0; r < 7; r++) {
        const double t0 = now();
        run(reps);
        best = std::min(best, now() - t0);
    }
    return best;
}

// does the loop run here: once, in a process of its own (without FEAT_SME_FA64 the NEON dot product stops a program in streaming mode)
static bool runs(loop_fn fn, const char * p, const char * q) {
    fflush(stdout);
    const pid_t pid = fork();
    if (pid == 0) {
        fn(p, q, 4, 1);
        _exit(0);
    }
    int status = 0;
    return pid > 0 && waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

int main(int argc, char ** argv) {
    const double ms = getenv("PROBE_MS") ? atof(getenv("PROBE_MS")) : 2.0;
    const size_t room = 16*1024*1024;
    std::vector<char> pb(room + 4096), qb(room + 4096);
    char * p0 = (char *) (((uintptr_t) pb.data() + 4095)/4096*4096);
    char * q0 = (char *) (((uintptr_t) qb.data() + 4095)/4096*4096);
    for (size_t i = 0; i < room/4; i++) {
        ((float *) p0)[i] = 1.0f + (float) (i % 61)*0.01f;
        ((float *) q0)[i] = 0.5f + (float) (i % 53)*0.01f;
    }
    printf("SME one thread, cycle %.4f ns\n", cycle_ns());
    for (const probe & x : probes) {
        if (!runs(x.fn, p0, q0)) {
            printf("SME %-34s not on this processor\n", x.name);
            continue;
        }
        const size_t sizes[] = { 32*1024, 256*1024, 4*1024*1024, 12*1024*1024 };
        const int shifts[] = { 0, 64, 4 };
        const int nsize = x.kind == 1 || x.kind == 2 ? 4 : 1, nshift = x.kind == 1 ? 3 : 1;
        for (int i = 0; i < nsize; i++) {
            for (int s = 0; s < nshift; s++) {
                const double c = cycle_ns();
                int64_t reps = 0;
                double t = 0, count = 0;
                char what[64] = "";
                if (x.kind == 0) {
                    t = least([&](int64_t r) { x.fn(p0, q0, 100, r); }, reps, ms);
                    count = 100.0*reps*x.per;
                } else if (x.kind <= 2) {
                    const int64_t n = (int64_t) (sizes[i]/1024) - 1;
                    t = least([&](int64_t r) { x.fn(p0 + shifts[s], q0, n, r); }, reps, ms);
                    count = (double) n*reps*x.per;
                    snprintf(what, sizeof(what), ", %d KB%s", (int) (sizes[i]/1024), shifts[s] == 0 ? "" : shifts[s] == 64 ? " + 64 bytes" : " + 4 bytes");
                    printf("SME %-34s %8.3f cycles  %7.3f a ns  %8.1f GB/s\n", (std::string(x.name) + what).c_str(), t*1e9/c/count, count/(t*1e9), (double) n*reps*1024/t/1e9);
                    continue;
                } else {
                    // the panel stays, the columns' passes go on through 4 MB
                    const int64_t K = 2048, np = x.kind == 4 ? 16 : 8;
                    auto run = [&](int64_t r) {
                        for (int64_t k = 0; k < r; k++) {
                            const char * q = q0 + k % np*(4*1024*1024/np);
                            x.fn(p0, q, x.kind == 5 ? K : K/4, 1);
                        }
                    };
                    t = least(run, reps, ms);
                    count = (double) reps*(x.kind == 5 ? K : K/4)*x.per;
                }
                printf("SME %-34s %8.3f cycles  %7.3f a ns\n", x.name, t*1e9/c/count, count/(t*1e9));
            }
        }
        fflush(stdout);
    }

    // several threads: each runs the same loop, or the first the outer products and the others NEON
    for (int a = 1; a < argc; a++) {
        const int nt = atoi(argv[a]);
        struct { const char * name; loop_fn first, others; double per_first, per_others; } mixes[] = {
            { "all FMOPA",               fmopa4, fmopa4, 16, 16 }, { "all NEON FMLA",            v_fmla, v_fmla, 16, 16 }, { "all NEON SDOT", v_sdot, v_sdot, 16, 16 },
            { "FMOPA, others NEON SDOT", fmopa4, v_sdot, 16, 16 }, { "all SDOT ZA by a lane", za_sdot_i, za_sdot_i, 16, 16 },
        };
        for (const auto & m : mixes) {
            // so many bodies in so many seconds, by thread, all at the same time
            std::atomic<int> ready{0};
            std::atomic<bool> stop{false};
            std::vector<double> rate(nt);
            std::vector<std::thread> ts;
            for (int i = 0; i < nt; i++) {
                ts.emplace_back([&, i] {
                    const loop_fn f = i == 0 ? m.first : m.others;
                    ready++;
                    while (ready < nt) {}
                    const double t0 = now();
                    int64_t n = 0;
                    while (!stop.load(std::memory_order_relaxed)) {
                        f(p0, q0, 1000, 20);
                        n += 20000;
                    }
                    rate[i] = n*(i == 0 ? m.per_first : m.per_others)/(now() - t0)*1e-9;
                });
            }
            std::this_thread::sleep_for(std::chrono::milliseconds((int) (ms*75)));
            stop = true;
            for (auto & t : ts) {
                t.join();
            }
            double sum = 0;
            for (double r : rate) {
                sum += r;
            }
            std::sort(rate.begin() + 1, rate.end());
            printf("SME %2d threads, %-24s first %7.3f a ns, others %7.3f .. %7.3f, together %8.3f\n", nt, m.name, rate[0], nt > 1 ? rate[1] : 0.0, nt > 1 ? rate[nt - 1] : 0.0, sum);
            fflush(stdout);
        }
    }
    return 0;
}
