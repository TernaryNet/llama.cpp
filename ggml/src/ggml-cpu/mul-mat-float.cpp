// MUL_MAT with F32, F16 or BF16 weights and two or more F32 columns: all matrices of the node as one pool of jobs.
//
// The matrix kernel of llamafile/sgemm.cpp computes one matrix at a time, with two barriers each, and takes only
// columns that lie one after another in memory. A stack of small matrices (one a head) mostly waits there, the columns
// of a permuted view go to a dot product a row and a column, and in a large matrix the 72 columns of a job do not fit
// a core's second-level cache. Here
//  - a job is a block of rows by a block of columns of one matrix, and the jobs of all matrices come from one counter,
//    behind one barrier;
//  - a job works off a stretch of STRETCH bytes of all its rows and columns before the next stretch, in tiles of four
//    rows by a few columns, and all of the job's stretch fits in the second-level cache;
//  - a sum is formed as the matrix kernel forms it: the same vector of partial sums, added up in the same order. A
//    product that both take has the same bits from both.
// On x86 one column (a generated token) has a path of its own here, with the same sums.

#include "mul-mat-float.h"

#include "ggml-cpu-impl.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

// It goes with the matrix kernel, which keeps the products of a few columns: a build without that one has neither.
#if GGML_USE_LLAMAFILE
#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__) && defined(__F16C__))
#define MUL_MAT_FLOAT_X86
#elif defined(__SSE4_1__) || defined(__AVX__)
// processors before Haswell and small ones up to 2020: no FMA or half floats, so the weights are widened once for all columns
// of a job, and one column keeps the dot product
#define MUL_MAT_FLOAT_SSE
#elif defined(__aarch64__) && defined(__ARM_NEON) && !(defined(_MSC_VER) && !defined(__clang__))
#define MUL_MAT_FLOAT_NEON
#endif
#endif

#if defined(MUL_MAT_FLOAT_X86) || defined(MUL_MAT_FLOAT_SSE) || defined(MUL_MAT_FLOAT_NEON)

namespace {

// ---------------------------------------------------------------------------------------------------------------------
// vectors: W partial sums a register, TILE columns a tile (with four rows the sums fill three quarters of the registers),
// TAILS: whether rows may be of any length and number, or only what the matrix kernel takes (multiples of W and of 4)

#if defined(__AVX512F__)
typedef __m512 vec;
constexpr bool TAILS = true;
constexpr int  W     = 16;
constexpr int  TILE  = 6;
inline vec  vload (const float * p)     { return _mm512_loadu_ps(p); }
inline vec  vload (const ggml_fp16_t * p) { return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) p)); }
inline vec  vload (const ggml_bf16_t * p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *) p)), 16));
}
inline void vstore(float * p, vec v)    { _mm512_storeu_ps(p, v); }
inline vec  vfma  (vec a, vec b, vec c) { return _mm512_fmadd_ps(a, b, c); }
#elif defined(MUL_MAT_FLOAT_X86)
typedef __m256 vec;
constexpr bool TAILS = true;
constexpr int  W     = 8;
constexpr int  TILE  = 3;
inline vec  vload (const float * p)     { return _mm256_loadu_ps(p); }
inline vec  vload (const ggml_fp16_t * p) { return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) p)); }
inline vec  vload (const ggml_bf16_t * p) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *) p)), 16));
}
inline void vstore(float * p, vec v)    { _mm256_storeu_ps(p, v); }
inline vec  vfma  (vec a, vec b, vec c) { return _mm256_fmadd_ps(a, b, c); }
#elif defined(MUL_MAT_FLOAT_SSE)
// (a tile's sums, its four rows, the column and a product: 14 registers)
constexpr bool TAILS = true;
constexpr int  TILE  = 2;
#if defined(__AVX__)
typedef __m256 vec;
constexpr int  W     = 8;
inline vec  vload (const float * p)     { return _mm256_loadu_ps(p); }
inline void vstore(float * p, vec v)    { _mm256_storeu_ps(p, v); }
#if defined(__FMA__)
inline vec  vfma  (vec a, vec b, vec c) { return _mm256_fmadd_ps(a, b, c); }
#else
inline vec  vfma  (vec a, vec b, vec c) { return _mm256_add_ps(_mm256_mul_ps(a, b), c); }
#endif
#else
typedef __m128 vec;
constexpr int  W     = 4;
inline vec  vload (const float * p)     { return _mm_loadu_ps(p); }
inline void vstore(float * p, vec v)    { _mm_storeu_ps(p, v); }
inline vec  vfma  (vec a, vec b, vec c) { return _mm_add_ps(_mm_mul_ps(a, b), c); }
#endif
#else
typedef float32x4_t vec;
constexpr bool TAILS = false;
constexpr int  W     = 4;
constexpr int  TILE  = 6;
inline vec  vload (const float * p)     { return vld1q_f32(p); }
inline void vstore(float * p, vec v)    { vst1q_f32(p, v); }
// b, the value loaded last, has to be the instruction's second factor: as the first one it costs a Neoverse V3 up to two
// cycles of fourteen. clang writes the factors of the intrinsic the other way round.
#if defined(__clang__)
inline vec  vfma  (vec a, vec b, vec c) { return vfmaq_f32(c, b, a); }
#else
inline vec  vfma  (vec a, vec b, vec c) { return vfmaq_f32(c, a, b); }
#endif
#endif

// What a step of the kernel multiplies: STEP values X of a row and of a column.
struct f32_step {
    typedef float X;
    typedef vec   V;
    static constexpr int STEP = W;
    static inline vec madd(V a, V b, vec c) { return vfma(a, b, c); }
    template <typename Y>
    static inline V   load(const Y * p) { return vload(p); }
};

// Two exact products a sum and a step. Not on Intel's cores with AMX, where this instruction does half the products of
// the F32 kernel in the same time. Nor on Apple's, which start one such instruction a cycle and four of the F32 ones (M4).
#if defined(__AVX512BF16__) && !defined(__AMX_TILE__)
#define MUL_MAT_FLOAT_BFDOT
struct bf16_dot_step {
    typedef ggml_bf16_t X;
    typedef __m512bh    V;
    static constexpr int STEP = 2*W;
    static inline vec madd(V a, V b, vec c) { return _mm512_dpbf16_ps(c, a, b); }
    static inline V   load(const ggml_bf16_t * p) { return m512bh(_mm512_loadu_si512(p)); }
};
#elif defined(MUL_MAT_FLOAT_NEON) && defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC) && !defined(SGEMM_FORK_NO_BFDOT) && !defined(__APPLE__)
#define MUL_MAT_FLOAT_BFDOT
struct bf16_dot_step {
    typedef ggml_bf16_t  X;
    typedef bfloat16x8_t V;
    static constexpr int STEP = 2*W;
    static inline vec madd(V a, V b, vec c) { return vbfdotq_f32(c, a, b); }
    static inline V   load(const ggml_bf16_t * p) { return vld1q_bf16((const bfloat16_t *) p); }
};
#endif

// IN_REG(v): v is loaded once and stays in its register for all products that take it. GCC tuned for Zen reads it from memory
// for each of them: 28 loads of 64 bytes for the 24 products of a tile's step in place of 10, and a Zen 4 does one such load a
// cycle, or half of one where it crosses a cache line. clang with AVX2 loads more values ahead than there are registers and
// keeps two of the sums in memory.
#if defined(MUL_MAT_FLOAT_X86) && ((defined(__GNUC__) && !defined(__clang__)) || (defined(__clang__) && !defined(__AVX512F__)))
#define IN_REG(v) __asm__("" : "+v"(v))
#else
#define IN_REG(v) (void) 0
#endif

// ---------------------------------------------------------------------------------------------------------------------
// the tile: RM rows (`a`, `as` bytes apart) by RN columns (`b`, `bs` bytes apart), n values of each. The sums start
// from `in`, or from zero, and go to `out`: a column's four vectors, then the next column's.

// Every sum is a variable of its own: from arrays GCC keeps a part of them in memory on aarch64.
#define EACH_COLUMN(X) X(0) X(1) X(2) X(3) X(4) X(5)

template <class T, int RM, int RN>
void tile(const char * a, size_t as, const char * b, size_t bs, int64_t n, const float * in, float * out) {
    typedef typename T::X X;
    typedef typename T::V V;
    static_assert(RM >= 1 && RM <= 4 && RN >= 1 && RN <= 6, "no such tile");

#define ZERO(j) [[maybe_unused]] vec c##j##0 = {}, c##j##1 = {}, c##j##2 = {}, c##j##3 = {};
    EACH_COLUMN(ZERO)
#undef ZERO

    if (in) {
#define TAKE(j) \
        if constexpr (RN > j) { \
            c##j##0 = vload(in + (4*j + 0)*W); \
            if constexpr (RM > 1) { c##j##1 = vload(in + (4*j + 1)*W); } \
            if constexpr (RM > 2) { c##j##2 = vload(in + (4*j + 2)*W); } \
            if constexpr (RM > 3) { c##j##3 = vload(in + (4*j + 3)*W); } \
        }
        EACH_COLUMN(TAKE)
#undef TAKE
    }

    const X * a0 = (const X *) a;
    [[maybe_unused]] const X * a1 = (const X *) (a + 1*as);
    [[maybe_unused]] const X * a2 = (const X *) (a + 2*as);
    [[maybe_unused]] const X * a3 = (const X *) (a + 3*as);

#if defined(MUL_MAT_FLOAT_X86) && !defined(__AVX512F__)
    // 16 registers: the twelve sums, a step of the three columns, and one row at a time
    for (int64_t l = 0; l + T::STEP <= n; l += T::STEP) {
        V v0 = T::load((const X *) b + l);
        [[maybe_unused]] V v1 = v0, v2 = v0;
        IN_REG(v0);
        if constexpr (RN > 1) { v1 = T::load((const X *) (b + 1*bs) + l); IN_REG(v1); }
        if constexpr (RN > 2) { v2 = T::load((const X *) (b + 2*bs) + l); IN_REG(v2); }
#define STEP_OF(i) \
        if constexpr (RM > i) { \
            V r = T::load(a##i + l); \
            IN_REG(r); \
            c0##i = T::madd(r, v0, c0##i); \
            if constexpr (RN > 1) { c1##i = T::madd(r, v1, c1##i); } \
            if constexpr (RN > 2) { c2##i = T::madd(r, v2, c2##i); } \
        }
        STEP_OF(0) STEP_OF(1) STEP_OF(2) STEP_OF(3)
#undef STEP_OF
    }
#else
    for (int64_t l = 0; l + T::STEP <= n; l += T::STEP) {
        V r0 = T::load(a0 + l);
        [[maybe_unused]] V r1 = r0, r2 = r0, r3 = r0;
        IN_REG(r0);
        if constexpr (RM > 1) { r1 = T::load(a1 + l); IN_REG(r1); }
        if constexpr (RM > 2) { r2 = T::load(a2 + l); IN_REG(r2); }
        if constexpr (RM > 3) { r3 = T::load(a3 + l); IN_REG(r3); }
#define STEP_OF(j) \
        if constexpr (RN > j) { \
            V v = T::load((const X *) (b + j*bs) + l); \
            IN_REG(v); \
            c##j##0 = T::madd(r0, v, c##j##0); \
            if constexpr (RM > 1) { c##j##1 = T::madd(r1, v, c##j##1); } \
            if constexpr (RM > 2) { c##j##2 = T::madd(r2, v, c##j##2); } \
            if constexpr (RM > 3) { c##j##3 = T::madd(r3, v, c##j##3); } \
        }
        EACH_COLUMN(STEP_OF)
#undef STEP_OF
    }
#endif

#define GIVE(j) \
    if constexpr (RN > j) { \
        vstore(out + (4*j + 0)*W, c##j##0); \
        if constexpr (RM > 1) { vstore(out + (4*j + 1)*W, c##j##1); } \
        if constexpr (RM > 2) { vstore(out + (4*j + 2)*W, c##j##2); } \
        if constexpr (RM > 3) { vstore(out + (4*j + 3)*W, c##j##3); } \
    }
    EACH_COLUMN(GIVE)
#undef GIVE

    const int64_t rem = n % T::STEP;
    if (TAILS && rem) {
        // a last step of fewer values, the others zero
        alignas(64) X ra[RM*T::STEP] = {};
        alignas(64) X rb[RN*T::STEP] = {};
        for (int i = 0; i < RM; i++) {
            memcpy(ra + i*T::STEP, (const X *) (a + i*as) + n - rem, rem*sizeof(X));
        }
        for (int j = 0; j < RN; j++) {
            memcpy(rb + j*T::STEP, (const X *) (b + j*bs) + n - rem, rem*sizeof(X));
        }
        tile<T, RM, RN>((const char *) ra, T::STEP*sizeof(X), (const char *) rb, T::STEP*sizeof(X), T::STEP, out, out);
    }
}

typedef void (*tile_fn)(const char *, size_t, const char *, size_t, int64_t, const float *, float *);

template <class T>
tile_fn tile_of(int64_t rm, int64_t rn) {
#define UP_TO(m, n) tile<T, m, (n) < TILE ? (n) : TILE>
#define COLUMNS(m)  { UP_TO(m, 1), UP_TO(m, 2), UP_TO(m, 3), UP_TO(m, 4), UP_TO(m, 5), UP_TO(m, 6) }
    static const tile_fn tiles[4][6] = { COLUMNS(1), COLUMNS(2), COLUMNS(3), COLUMNS(4) };
#undef COLUMNS
#undef UP_TO
    return tiles[rm - 1][rn - 1];
}

// ---------------------------------------------------------------------------------------------------------------------
// the vectors of partial sums to the outputs, in the order of hsum of llamafile/sgemm.cpp. s holds four rows a column,
// d the outputs of the columns, ds bytes apart; rm rows are wanted.

// the first rm of the four outputs
#if defined(MUL_MAT_FLOAT_X86) || defined(MUL_MAT_FLOAT_SSE)
inline void put(char * d, int64_t rm, __m128 v) {
    if (rm == 4) {
        _mm_storeu_ps((float *) d, v);
    } else {
        float four[4];
        _mm_storeu_ps(four, v);
        memcpy(d, four, rm*sizeof(float));
    }
}
#endif

#if defined(__AVX512F__)
// x[i] + x[i + 8] of a and of b
inline vec halves(const float * a, const float * b) {
    const vec x = vload(a), y = vload(b);
    return _mm512_add_ps(_mm512_shuffle_f32x4(x, y, 0x44), _mm512_shuffle_f32x4(x, y, 0xEE));
}
// then x[i] + x[i + 4]: a 128-bit lane for each of the four
inline vec quarters(vec ab, vec cd) {
    return _mm512_add_ps(_mm512_shuffle_f32x4(ab, cd, 0x88), _mm512_shuffle_f32x4(ab, cd, 0xDD));
}
// then x[i] + x[i + 2]: in each lane two values of x and two of y
inline vec pairs(vec x, vec y) {
    return _mm512_add_ps(_mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(x), _mm512_castps_pd(y))),
                         _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(x), _mm512_castps_pd(y))));
}
// then x[0] + x[1]
inline vec singles(vec xy, vec zw) {
    return _mm512_add_ps(_mm512_shuffle_ps(xy, zw, 0x88), _mm512_shuffle_ps(xy, zw, 0xDD));
}

// n columns, at most four
void finish_some(const float * s, int64_t n, int64_t rm, char * d, size_t ds) {
    constexpr int R = W, C = 4*W;  // from a row to the next, from a column to the next
    if (n > 2) {
        alignas(64) static const float none[4*W] = {};
        const float * c0 = s, * c1 = s + C, * c2 = s + 2*C, * c3 = n > 3 ? s + 3*C : none;
        // a lane a column in each of the four
        const vec r0 = quarters(halves(c0 + 0*R, c1 + 0*R), halves(c2 + 0*R, c3 + 0*R));
        const vec r1 = quarters(halves(c0 + 1*R, c1 + 1*R), halves(c2 + 1*R, c3 + 1*R));
        const vec r2 = quarters(halves(c0 + 2*R, c1 + 2*R), halves(c2 + 2*R, c3 + 2*R));
        const vec r3 = quarters(halves(c0 + 3*R, c1 + 3*R), halves(c2 + 3*R, c3 + 3*R));
        const vec o  = singles(pairs(r0, r1), pairs(r2, r3));
        put(d + 0*ds, rm, _mm512_castps512_ps128(o));
        put(d + 1*ds, rm, _mm512_extractf32x4_ps(o, 1));
        put(d + 2*ds, rm, _mm512_extractf32x4_ps(o, 2));
        if (n > 3) {
            put(d + 3*ds, rm, _mm512_extractf32x4_ps(o, 3));
        }
    } else {
        const float * c0 = s, * c1 = n > 1 ? s + C : s;
        // lanes: column 0 and column 1 of row 0, then of row 1; the same of rows 2 and 3
        const vec x = quarters(halves(c0 + 0*R, c1 + 0*R), halves(c0 + 1*R, c1 + 1*R));
        const vec y = quarters(halves(c0 + 2*R, c1 + 2*R), halves(c0 + 3*R, c1 + 3*R));
        const vec p = pairs(x, y);
        const vec o = singles(p, p);
        put(d, rm, _mm_unpacklo_ps(_mm512_castps512_ps128(o), _mm512_extractf32x4_ps(o, 2)));
        if (n > 1) {
            put(d + ds, rm, _mm_unpacklo_ps(_mm512_extractf32x4_ps(o, 1), _mm512_extractf32x4_ps(o, 3)));
        }
    }
}
constexpr int64_t FINISH = 4;
#elif defined(__AVX__)
void finish_some(const float * s, int64_t /* n */, int64_t rm, char * d, size_t /* ds */) {
    const vec r0 = vload(s), r1 = vload(s + W), r2 = vload(s + 2*W), r3 = vload(s + 3*W);
    // x[i] + x[i + 4], then x[i] + x[i + 2], then x[0] + x[1]
    const vec p = _mm256_add_ps(_mm256_permute2f128_ps(r0, r2, 0x20), _mm256_permute2f128_ps(r0, r2, 0x31));
    const vec q = _mm256_add_ps(_mm256_permute2f128_ps(r1, r3, 0x20), _mm256_permute2f128_ps(r1, r3, 0x31));
    const vec t = _mm256_add_ps(_mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(p), _mm256_castps_pd(q))),
                                _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(p), _mm256_castps_pd(q))));
    const __m128 lo = _mm256_castps256_ps128(t), hi = _mm256_extractf128_ps(t, 1);
    put(d, rm, _mm_add_ps(_mm_shuffle_ps(lo, hi, 0x88), _mm_shuffle_ps(lo, hi, 0xDD)));
}
constexpr int64_t FINISH = 1;
#elif defined(MUL_MAT_FLOAT_SSE)
void finish_some(const float * s, int64_t /* n */, int64_t rm, char * d, size_t /* ds */) {
    const vec r0 = vload(s), r1 = vload(s + W), r2 = vload(s + 2*W), r3 = vload(s + 3*W);
    // x[i] + x[i + 2], then x[0] + x[1]
    const vec p = _mm_add_ps(_mm_unpacklo_ps(r0, r1), _mm_unpackhi_ps(r0, r1));
    const vec q = _mm_add_ps(_mm_unpacklo_ps(r2, r3), _mm_unpackhi_ps(r2, r3));
    put(d, rm, _mm_add_ps(_mm_movelh_ps(p, q), _mm_movehl_ps(q, p)));
}
constexpr int64_t FINISH = 1;
#else
void finish_some(const float * s, int64_t /* n */, int64_t /* rm */, char * d, size_t /* ds */) {
    vst1q_f32((float *) d, vpaddq_f32(vpaddq_f32(vload(s), vload(s + W)), vpaddq_f32(vload(s + 2*W), vload(s + 3*W))));
}
constexpr int64_t FINISH = 1;
#endif

void finish(const float * s, int64_t rn, int64_t rm, char * d, size_t ds) {
    for (int64_t j = 0; j < rn; j += FINISH) {
        finish_some(s + j*4*W, std::min(FINISH, rn - j), rm, d + j*ds, ds);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// a job

// STRETCH: bytes of a row or a column that are worked off before the next ones. MOST_ROWS, MOST_COLS: how much of the
// second-level cache the rows and the columns of a job take.
#if defined(MUL_MAT_FLOAT_SSE)
// (256 KB of it on most of these processors)
constexpr int64_t STRETCH   = 3072;
constexpr int64_t MOST_ROWS = 96 << 10;
constexpr int64_t MOST_COLS = 96 << 10;
#elif defined(MUL_MAT_FLOAT_X86)
// a tile's columns stay in the first-level cache
constexpr int64_t STRETCH   = 3072;
constexpr int64_t MOST_ROWS = 256 << 10;
constexpr int64_t MOST_COLS = 256 << 10;
#else
// A NEON tile takes no more than the second-level cache gives, and each stretch starts its ten streams anew: long ones.
constexpr int64_t STRETCH   = 12288;
constexpr int64_t MOST_ROWS = 256 << 10;
constexpr int64_t MOST_COLS = 512 << 10;
#endif
// so many columns are few
constexpr int64_t FEW_COLS = 12;
// values in a page
constexpr int64_t PAGE = 4096/sizeof(float);
// where a row is longer than a stretch the job keeps its sums between stretches, a vector each: at most so many of them
constexpr int64_t JOB_ROWS = 64;
constexpr int64_t JOB_COLS = 72;

template <class T>
constexpr int64_t stretch_values() {
    return STRETCH/(int64_t) sizeof(typename T::X);
}

inline void widen(const ggml_fp16_t * x, float * y, int64_t n) { ggml_cpu_fp16_to_fp32(x, y, n); }
inline void widen(const ggml_bf16_t * x, float * y, int64_t n) { ggml_cpu_bf16_to_fp32(x, y, n); }

inline float * aligned(std::vector<float> & buf, size_t n) {
    if (buf.size() < n + 16) {
        buf.resize(n + 16);
    }
    return (float *) (((uintptr_t) buf.data() + 63) & ~(uintptr_t) 63);
}

// m rows of k weights (`a`, `as` bytes apart) by n columns of k values (`x`, `xs` bytes apart) into the columns of d
// (`ds` bytes apart). Rows and columns of another type than the kernel's are widened to F32 a stretch at a time, just
// before the first tile that needs them.
template <class T, typename ROW, typename COL>
void job(const char * a, size_t as, const char * x, size_t xs, int64_t k, int64_t m, int64_t n, char * d, size_t ds) {
    typedef typename T::X X;
    // (static: MSVC takes others for variables in the lambda below)
    static constexpr bool WIDE_ROWS = !std::is_same<ROW, X>::value;
    static constexpr bool WIDE_COLS = !std::is_same<COL, X>::value;

    const int64_t tiles = (n + TILE - 1)/TILE;
    // Few columns stay in the first-level cache while the rows come by, four at a time. Of many a tile stays.
    const bool rows_first = n <= FEW_COLS;
    // the rows of a single tile are read from end to end
    const int64_t ks    = tiles == 1 && !WIDE_ROWS ? k : stretch_values<T>();
    // values from a widened row or column to the next: whole cache lines
    const int64_t kw    = (std::min(ks, k) + 15)/16*16;

    // the sums between stretches, the widened rows, and the widened columns (of a tile, or all where the rows come first)
    static thread_local std::vector<float> sums_buf, rows_buf, cols_buf;
    float * sums = k > ks    ? aligned(sums_buf, (size_t) ((m + 3)/4*4*n*W)) : nullptr;
    float * rows = WIDE_ROWS ? aligned(rows_buf, (size_t) ((rows_first ? 4 : m)*kw + PAGE)) : nullptr;
    float * cols = WIDE_COLS ? aligned(cols_buf, (size_t) ((rows_first ? n : TILE)*kw)) : nullptr;
    alignas(64) float last_sums[TILE*4*W];
    if constexpr (WIDE_ROWS) {
        // Rows and columns that are read at the same place of a page push each other out of the first-level cache: the
        // widened rows start half a page and some lines behind the place where the columns start.
        const uintptr_t at = (uintptr_t) (WIDE_COLS ? (const char *) cols : x)/64;
        rows += (at + PAGE/32 + 5 - (uintptr_t) rows/64) % (PAGE/16)*16;
    }

    for (int64_t k0 = 0; k0 < k; k0 += ks) {
        const int64_t nk   = std::min(ks, k - k0);
        const bool    last = k0 + nk == k;

        // four rows (or the last ones) from r by the columns of tile t; the sums lie in the order of the tiles
        float * s = sums;
        auto one_tile = [&](int64_t t, int64_t r) {
            const int64_t c0 = n*t/tiles;
            const int64_t rn = n*(t + 1)/tiles - c0;
            const int64_t rm = std::min((int64_t) 4, m - r);

            const char * b  = x + c0*xs + k0*sizeof(COL);
            size_t       bs = xs;
            if constexpr (WIDE_COLS) {
                float * y = cols + (rows_first ? c0*kw : 0);
                if (r == 0) {
                    for (int64_t j = 0; j < rn; j++) {
                        widen((const COL *) (b + j*xs), y + j*kw, nk);
                    }
                }
                b  = (const char *) y;
                bs = kw*sizeof(float);
            }
            const char * w  = a + r*as + k0*sizeof(ROW);
            size_t       wd = as;
            if constexpr (WIDE_ROWS) {
                float * y = rows + (rows_first ? 0 : r*kw);
                if (t == 0) {
                    for (int64_t i = 0; i < rm; i++) {
                        widen((const ROW *) (w + i*as), y + i*kw, nk);
                    }
                }
                w  = (const char *) y;
                wd = kw*sizeof(float);
            }

            // the sums of a stretch start where those of the one before it ended
            const float * in = k0 ? s : nullptr;
            if (last) {
                if (rm < 4) {
                    memset(last_sums, 0, sizeof(last_sums));
                }
                tile_of<T>(rm, rn)(w, wd, b, bs, nk, in, last_sums);
                finish(last_sums, rn, rm, d + c0*ds + r*sizeof(float), ds);
            } else {
                tile_of<T>(rm, rn)(w, wd, b, bs, nk, in, s);
            }
            if (s) {
                s += rn*4*W;
            }
        };
        if (rows_first) {
            for (int64_t r = 0; r < m; r += 4) {
                for (int64_t t = 0; t < tiles; t++) {
                    one_tile(t, r);
                }
            }
        } else {
            for (int64_t t = 0; t < tiles; t++) {
                for (int64_t r = 0; r < m; r += 4) {
                    one_tile(t, r);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// the cut of a node into jobs

struct cut {
    int64_t nr, nc;  // parts of the rows and of the columns of a matrix
    int64_t ur, uc;  // a part starts at a multiple of these

    int64_t row(int64_t i, int64_t m) const { return std::min(m, (m + ur - 1)/ur*i/nr*ur); }
    int64_t col(int64_t i, int64_t n) const { return std::min(n, (n + uc - 1)/uc*i/nc*uc); }
};

// stretch: bytes of a row that a job holds at a time; longer: a row has more than one stretch
cut cut_of(int64_t m, int64_t n, int64_t n_mat, int64_t nth, int64_t stretch, bool longer) {
    cut c;
    c.uc = TILE;
    const int64_t nu = (n + c.uc - 1)/c.uc;
    // whole cache lines of the output where there are rows enough for all threads
    c.ur = m >= 64 && (m + 15)/16*nu*n_mat >= nth ? 16 : 4;
    const int64_t mu = (m + c.ur - 1)/c.ur;

    // the largest job
    const int64_t most_m = MOST_ROWS/stretch;
    const int64_t most_n = MOST_COLS/stretch + c.uc - 1;
    const int64_t max_m  = std::max(c.ur, std::min(most_m, longer ? JOB_ROWS : most_m)/c.ur*c.ur);
    const int64_t max_n  = std::max(c.uc, std::min(most_n, longer ? JOB_COLS : most_n)/c.uc*c.uc);
    const int64_t min_r = std::min(mu, (m + max_m - 1)/max_m);
    const int64_t min_c = std::min(nu, (n + max_n - 1)/max_n);

    // The time of a cut: every thread computes its share of the jobs, a value of a row or a column that a job fetches
    // counts as FETCH products, and the wait for the last thread is up to half a job.
    constexpr double FETCH = 16.0;
    double best = INFINITY;
    c.nr = min_r;
    c.nc = min_c;
    for (int64_t turns = 1; turns <= 4; turns++) {
        const int64_t want = std::max(min_r*min_c, (turns*nth + n_mat - 1)/n_mat);  // jobs a matrix
        const int64_t mid  = (int64_t) std::sqrt((double) want*m/n);
        for (int64_t nr = mid; nr <= mid + 1; nr++) {
            const int64_t r = std::min(mu, std::max(min_r, nr));
            const int64_t q = std::min(nu, std::max(min_c, (want + r - 1)/r));
            const double  rows  = (double) std::min(m, (mu + r - 1)/r*c.ur);
            const double  cols  = (double) std::min(n, (nu + q - 1)/q*c.uc);
            const double  calls = (double) ((r*q*n_mat + nth - 1)/nth);
            const double  time  = (rows*cols + FETCH*(rows + cols))*(nth > 1 ? calls + 0.5 : calls);
            if (time < best) {
                best = time;
                c.nr = r;
                c.nc = q;
            }
        }
    }
    return c;
}

// ---------------------------------------------------------------------------------------------------------------------
// a node

// T: the kernel's step, ROW: the type of the weights, COL: that of the columns as the jobs read them
template <class T, typename ROW, typename COL>
void node(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    // as in ggml_compute_forward_mul_mat
    GGML_ASSERT(ne0 == ne01 && ne1 == ne11 && ne2 == ne12 && ne3 == ne13);
    GGML_ASSERT(nb00 == sizeof(ROW) && nb10 == sizeof(float) && nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1 && nb1 <= nb2 && nb2 <= nb3);

    const int64_t r2    = ne12/ne02;
    const int64_t r3    = ne13/ne03;
    const int64_t n_mat = ne12*ne13;
    constexpr int64_t KS = stretch_values<T>();

    const cut     c      = cut_of(ne01, ne11, n_mat, params->nth, std::min(ne00, KS)*(int64_t) sizeof(typename T::X), ne00 > KS);
    const int64_t n_jobs = c.nr*c.nc*n_mat;

    // F32 columns are read where they are. For BF16 weights they are rounded first, as the backend does it for these
    // weights, into the room that the graph's plan has for them.
    const char * x   = (const char *) src1->data;
    size_t       xs1 = nb11, xs2 = nb12, xs3 = nb13;
    if constexpr (!std::is_same<COL, float>::value) {
        xs1 = ne10*sizeof(COL);
        xs2 = xs1*ne11;
        xs3 = xs2*ne12;
        GGML_ASSERT(params->wsize >= xs3*ne13);
        const ggml_from_float_t from_float = ggml_get_type_traits_cpu(src0->type)->from_float;
        const int64_t n_cols = ne11*n_mat;
        for (int64_t i = n_cols*params->ith/params->nth; i < n_cols*(params->ith + 1)/params->nth; i++) {
            const int64_t i11 = i % ne11, i12 = i/ne11 % ne12, i13 = i/ne11/ne12;
            from_float((const float *) (x + i11*nb11 + i12*nb12 + i13*nb13), (char *) params->wdata + i*xs1, ne10);
        }
        x = (const char *) params->wdata;
    }

    // a thread starts with the job of its number, the counter goes on behind them
    if (params->ith == 0) {
        ggml_threadpool_chunk_set(params->threadpool, params->nth);
    }
    ggml_barrier(params->threadpool);

    for (int64_t i = params->ith; i < n_jobs; i = ggml_threadpool_chunk_add(params->threadpool, 1)) {
        const int64_t i12 = i/(c.nr*c.nc) % ne12;
        const int64_t i13 = i/(c.nr*c.nc)/ne12;
        const int64_t ir  = i % c.nr;
        const int64_t ic  = i/c.nr % c.nc;
        const int64_t m0  = c.row(ir, ne01), m1 = c.row(ir + 1, ne01);
        const int64_t n0  = c.col(ic, ne11), n1 = c.col(ic + 1, ne11);
        if (m0 == m1 || n0 == n1) {
            continue;
        }
        job<T, ROW, COL>((const char *) src0->data + m0*nb01 + i12/r2*nb02 + i13/r3*nb03, nb01,
                         x + n0*xs1 + i12*xs2 + i13*xs3, xs1,
                         ne00, m1 - m0, n1 - n0,
                         (char *) dst->data + m0*nb0 + n0*nb1 + i12*nb2 + i13*nb3, nb1);
    }
}

#if defined(MUL_MAT_FLOAT_X86)
// ---------------------------------------------------------------------------------------------------------------------
// One column: a generated token. (On Arm it goes to tinyBLAS::column of llamafile/sgemm.cpp.)
//
// Every weight is read once, and mostly from memory. Nothing is worth keeping in a cache, so there are no stretches: rows
// are read from end to end, eight at a time, and widened in the register. A sum is formed as in a tile, so a column has
// the same bits alone and among others.

#define EACH_ROW(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)

// RM rows of k weights (`a`, `as` bytes apart) by the column b, the outputs to d
template <class T, typename ROW, int RM>
inline void rows_by_column(const char * a, size_t as, const typename T::X * b, int64_t k, float * d) {
    typedef typename T::X X;
    typedef typename T::V V;
    static_assert(RM >= 1 && RM <= 8, "no such number of rows");

#define ZERO(i) [[maybe_unused]] vec c##i = {}; [[maybe_unused]] const ROW * a##i = (const ROW *) (a + (RM > i ? i : 0)*as);
    EACH_ROW(ZERO)
#undef ZERO

    int64_t l = 0;
    for (; l + T::STEP <= k; l += T::STEP) {
        const V v = T::load(b + l);
#define STEP_OF(i) if constexpr (RM > i) { c##i = T::madd(T::load(a##i + l), v, c##i); }
        EACH_ROW(STEP_OF)
#undef STEP_OF
    }
    if (l < k) {
        // a last step of fewer values, the others zero
        alignas(64) ROW ra[T::STEP] = {};
        alignas(64) X   rb[T::STEP] = {};
        memcpy(rb, b + l, (k - l)*sizeof(X));
        const V v = T::load(rb);
#define STEP_OF(i) if constexpr (RM > i) { memcpy(ra, a##i + l, (k - l)*sizeof(ROW)); c##i = T::madd(T::load(ra), v, c##i); }
        EACH_ROW(STEP_OF)
#undef STEP_OF
    }

    alignas(64) float s[(RM + 3)/4*4*W] = {};
#define GIVE(i) if constexpr (RM > i) { vstore(s + i*W, c##i); }
    EACH_ROW(GIVE)
#undef GIVE
    for (int i = 0; i < RM; i += 4) {
        finish_some(s + i*W, 1, std::min(4, RM - i), (char *) (d + i), 0);
    }
}

// m rows
template <class T, typename ROW>
void some_rows(const char * a, size_t as, const typename T::X * b, int64_t k, int64_t m, float * d) {
    int64_t r = 0;
    for (; r + 8 <= m; r += 8) {
        rows_by_column<T, ROW, 8>(a + r*as, as, b, k, d + r);
    }
    if (r + 4 <= m) {
        rows_by_column<T, ROW, 4>(a + r*as, as, b, k, d + r);
        r += 4;
    }
    switch (m - r) {
        case 3: rows_by_column<T, ROW, 3>(a + r*as, as, b, k, d + r); break;
        case 2: rows_by_column<T, ROW, 2>(a + r*as, as, b, k, d + r); break;
        case 1: rows_by_column<T, ROW, 1>(a + r*as, as, b, k, d + r); break;
        default: break;
    }
}

// The column x as the kernel takes it. For BF16 weights it is rounded to BF16 first, as the backend does it for them, by
// every thread for itself: that takes less time than to wait for the others.
template <class T, typename ROW>
const typename T::X * column_for(const float * x, int64_t k, std::vector<float> & buf) {
    if constexpr (std::is_same<ROW, ggml_bf16_t>::value) {
        const int64_t kw = (k + 15)/16*16;
        float       * y  = aligned(buf, (size_t) (2*kw));
        ggml_bf16_t * z  = (ggml_bf16_t *) (y + kw);
        ggml_get_type_traits_cpu(GGML_TYPE_BF16)->from_float(x, z, k);
        if constexpr (std::is_same<typename T::X, ggml_bf16_t>::value) {
            return z;
        } else {
            widen(z, y, k);
            return y;
        }
    } else {
        (void) k;
        (void) buf;
        return x;
    }
}

// products below which one more thread does not pay, and those of a job where the jobs come from the counter
constexpr int64_t COLUMN_SHARE = 4096;
constexpr int64_t COLUMN_JOB   = 64*2048;

template <class T, typename ROW>
void column_node(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    // as in ggml_compute_forward_mul_mat
    GGML_ASSERT(ne0 == ne01 && ne1 == ne11 && ne2 == ne12 && ne3 == ne13);
    GGML_ASSERT(nb00 == sizeof(ROW) && nb10 == sizeof(float) && nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1 && nb1 <= nb2 && nb2 <= nb3);

    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;
    // the rows of all matrices, one matrix behind the other
    const int64_t m  = ne01*ne12*ne13;

    static thread_local std::vector<float> col_buf;
    const typename T::X * b = nullptr;
    int64_t of = -1;  // the matrix whose column b is

    auto rows = [&](int64_t r0, int64_t r1) {
        while (r0 < r1) {
            const int64_t g   = r0/ne01;
            const int64_t r   = r0 % ne01;
            const int64_t n   = std::min(r1 - r0, ne01 - r);
            const int64_t i12 = g % ne12;
            const int64_t i13 = g/ne12;
            if (of != g) {
                b  = column_for<T, ROW>((const float *) ((const char *) src1->data + i12*nb12 + i13*nb13), ne00, col_buf);
                of = g;
            }
            some_rows<T, ROW>((const char *) src0->data + r*nb01 + i12/r2*nb02 + i13/r3*nb03, nb01, b, ne00, n,
                              (float *) ((char *) dst->data + r*nb0 + i12*nb2 + i13*nb3));
            r0 += n;
        }
    };

    const int64_t nth = params->nth;
    const int64_t ith = params->ith;

    // Where there are four jobs for every thread they come from the counter, so that cores of two speeds end together.
    const int64_t job    = std::max((int64_t) 8, COLUMN_JOB/ne00/8*8);
    const int64_t n_jobs = (m + job - 1)/job;
    if (nth > 1 && n_jobs >= 4*nth && !ggml_is_numa()) {
        if (ith == 0) {
            ggml_threadpool_chunk_set(params->threadpool, (int) nth);
        }
        ggml_barrier(params->threadpool);
        for (int64_t i = ith; i < n_jobs; i = ggml_threadpool_chunk_add(params->threadpool, 1)) {
            rows(i*job, std::min(m, (i + 1)*job));
        }
        return;
    }

    // Otherwise a share each, and no thread waits before the end of the node: in fours where there are rows enough.
    const int64_t n  = std::min(nth, std::max((int64_t) 1, m*ne00/COLUMN_SHARE));
    const int64_t u  = m >= 16*n ? 4 : 1;
    const int64_t mu = (m + u - 1)/u;
    if (ith < n) {
        rows(std::min(m, mu*ith/n*u), std::min(m, mu*(ith + 1)/n*u));
    }
}

bool one_column(const ggml_compute_params * params, ggml_tensor * dst) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            column_node<f32_step, float>(params, dst);
            return true;
        case GGML_TYPE_F16:
            column_node<f32_step, ggml_fp16_t>(params, dst);
            return true;
        case GGML_TYPE_BF16:
#if defined(MUL_MAT_FLOAT_BFDOT)
            column_node<bf16_dot_step, ggml_bf16_t>(params, dst);
#else
            column_node<f32_step, ggml_bf16_t>(params, dst);
#endif
            return true;
        default:
            return false;
    }
}
#endif

} // namespace

bool ggml_compute_forward_mul_mat_float(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    // One to three rows go to the dot product, at every number of columns: it is as fast as a tile there.
    if (params->use_ref || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || src0->ne[1] < 4 || src0->ne[0] == 0) {
        return false;
    }
#if defined(MUL_MAT_FLOAT_X86)
    if (src1->ne[1] == 1) {
        return one_column(params, dst);
    }
#endif
    if (src1->ne[1] < 2) {
        return false;
    }
    // Rows that the matrix kernel leaves to the dot product go there from here too, at every number of columns.
    if (!TAILS && (src0->ne[0] % W != 0 || src0->ne[1] % 4 != 0)) {
        return false;
    }
#if defined(MUL_MAT_FLOAT_SSE)
    const bool few = false;
#else
    // For a few columns side by side the matrix kernel is as fast, which widens the weights in every tile. It takes rows in fours.
    const bool few = src1->ne[1] <= FEW_COLS && ggml_is_contiguous(src1) && src0->ne[1] % 4 == 0;
#endif
    switch (src0->type) {
        case GGML_TYPE_F32:
#if defined(__ARM_FEATURE_SVE)
            // the SVE dot product where its registers are wider than NEON's
            if (ggml_cpu_get_sve_cnt() > 16) {
                return false;
            }
#endif
#if defined(MUL_MAT_FLOAT_SSE) && defined(__AVX__)
            // one matrix by columns side by side: the matrix kernel is as fast
            if (ggml_is_contiguous(src1) && src1->ne[2] == 1 && src1->ne[3] == 1) {
                return false;
            }
#endif
            node<f32_step, float, float>(params, dst);
            return true;
        case GGML_TYPE_F16:
            if (few) {
                return false;
            }
            node<f32_step, ggml_fp16_t, float>(params, dst);
            return true;
        case GGML_TYPE_BF16:
#if defined(MUL_MAT_FLOAT_BFDOT)
            if (TAILS || src0->ne[0] % bf16_dot_step::STEP == 0) {
                node<bf16_dot_step, ggml_bf16_t, ggml_bf16_t>(params, dst);
                return true;
            }
#endif
            if (few) {
                return false;
            }
            node<f32_step, ggml_bf16_t, ggml_bf16_t>(params, dst);
            return true;
        default:
            return false;
    }
}

#else

bool ggml_compute_forward_mul_mat_float(const struct ggml_compute_params * /* params */, struct ggml_tensor * /* dst */) {
    return false;
}

#endif
