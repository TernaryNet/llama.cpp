// forms.cpp: which way to write a loop over a constant number of steps does Visual Studio's compiler unroll, with its arrays of vectors in registers? FORM is the way
#include <immintrin.h>
#include <cstdint>
#include <type_traits>
#include <utility>

// 0: a loop. 3: every step a call of a lambda. 6: every step a copy of the text, with a constant
#if FORM == 0
#define EACH(v, n, ...) for (int v = 0; v < (n); v++) __VA_ARGS__
#elif FORM == 6
#define STEP(v, i, n, ...) if constexpr (i < (n)) { constexpr int v = i; __VA_ARGS__ }
#define EACH(v, n, ...) { STEP(v, 0, n, __VA_ARGS__) STEP(v, 1, n, __VA_ARGS__) STEP(v, 2, n, __VA_ARGS__) STEP(v, 3, n, __VA_ARGS__) \
                          STEP(v, 4, n, __VA_ARGS__) STEP(v, 5, n, __VA_ARGS__) STEP(v, 6, n, __VA_ARGS__) STEP(v, 7, n, __VA_ARGS__) }
#else
template <int N> struct each {
    template <typename F, int... I> static __forceinline void run(F && f, std::integer_sequence<int, I...>) {
        [[msvc::forceinline_calls]] { (f(std::integral_constant<int, I>{}), ...); }
    }
};
#define EACH(v, n, ...) each<n>::run([&](auto v) __VA_ARGS__, std::make_integer_sequence<int, n>{})
#endif

struct chunk { int8_t y[32]; int32_t start; float d; };

#if defined(__AVX512F__)
// one column: 16 code vectors out of eight nibble arrays, then their products
extern "C" __declspec(noinline) void one(const uint8_t * p, int64_t n, const chunk * a, float * out) {
    const __m512i lo4 = _mm512_set1_epi8(0x0F), lo5 = _mm512_set1_epi8(0x1F);
    const __m512i sh  = _mm512_setr_epi64(0, 0, 0, 0, 4, 4, 4, 4);
    __m512 acc = _mm512_setzero_ps();
    for (int64_t s = 0; s < n; s++, p += 640, a += 2) {
        __m512i W[2][8];
        EACH(c, 2, {
            const uint8_t * cd = p + 320*c;
            const __m512i hb = _mm512_loadu_si512(cd + 256);
            EACH(q, 8, {
                const __m512i n4 = _mm512_srlv_epi64(_mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *) (cd + 32*q))), sh);
                const __m512i h  = q <= 4 ? _mm512_slli_epi16(hb, q <= 4 ? 4 - q : 0) : _mm512_srli_epi16(hb, q > 4 ? q - 4 : 0);
                W[c][q] = _mm512_and_si512(_mm512_ternarylogic_epi32(n4, h, lo4, 0xE4), lo5);
            });
        });
        EACH(c, 2, {
            __m512i tot[2];
            tot[0] = _mm512_set1_epi32(a[c].start);
            tot[1] = _mm512_setzero_si512();
            EACH(q, 8, {
                tot[q % 2] = _mm512_dpbusd_epi32(tot[q % 2], W[c][q], _mm512_set1_epi32(((const int32_t *) a[c].y)[q]));
            });
            acc = _mm512_fmadd_ps(_mm512_castsi512_ps(_mm512_add_epi32(tot[0], tot[1])), _mm512_set1_ps(a[c].d), acc);
        });
    }
    _mm512_storeu_ps(out, acc);
}
// a tile of 3 groups and NT columns
template <int NT> __forceinline void tile_of(const __m512i (*W)[8], int64_t n, const chunk * const * a, float * out) {
    __m512 f[NT][3];
    EACH(j, NT, { EACH(g, 3, { f[j][g] = _mm512_setzero_ps(); }); });
    for (int64_t s = 0; s < n; s++) {
        __m512i tot[NT][3];
        EACH(j, NT, { EACH(g, 3, { tot[j][g] = _mm512_set1_epi32(a[j][s].start); }); });
        EACH(q, 8, {
            __m512i w[3];
            EACH(g, 3, { w[g] = W[3*s + g][q]; });
            EACH(j, NT, {
                const __m512i y = _mm512_set1_epi32(((const int32_t *) a[j][s].y)[q]);
                EACH(g, 3, { tot[j][g] = _mm512_dpbusd_epi32(tot[j][g], w[g], y); });
            });
        });
        EACH(j, NT, { EACH(g, 3, { f[j][g] = _mm512_fmadd_ps(_mm512_castsi512_ps(tot[j][g]), _mm512_set1_ps(a[j][s].d), f[j][g]); }); });
    }
    EACH(j, NT, { EACH(g, 3, { _mm512_storeu_ps(out + 16*(3*j + g), f[j][g]); }); });
}
#else
extern "C" __declspec(noinline) void one(const uint8_t * p, int64_t n, const chunk * a, float * out) {
    const __m256i lo4 = _mm256_set1_epi8(0x0F), b4 = _mm256_set1_epi8(0x10), ones = _mm256_set1_epi16(1);
    __m256 acc[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
    for (int64_t s = 0; s < n; s++, p += 320, a++) {
        __m256i W[8][2];
        EACH(h, 2, {
            const __m256i hb = _mm256_loadu_si256((const __m256i *) (p + 256 + 32*h));
            EACH(q, 8, {
                const __m256i x = q <= 4 ? _mm256_slli_epi16(hb, q <= 4 ? 4 - q : 0) : _mm256_srli_epi16(hb, q > 4 ? q - 4 : 0);
                W[q][h] = _mm256_or_si256(_mm256_and_si256(_mm256_loadu_si256((const __m256i *) (p + 32*q + 16*h)), lo4), _mm256_and_si256(x, b4));
            });
        });
        __m256i tot[2];
        tot[0] = tot[1] = _mm256_set1_epi32(a->start);
        EACH(k, 2, {
            __m256i s16[2];
            EACH(i, 4, {
                const __m256i y = _mm256_set1_epi32(((const int32_t *) a->y)[4*k + i]);
                EACH(h, 2, {
                    const __m256i t = _mm256_maddubs_epi16(W[4*k + i][h], y);
                    s16[h] = i == 0 ? t : _mm256_add_epi16(s16[h], t);
                });
            });
            EACH(h, 2, { tot[h] = _mm256_add_epi32(tot[h], _mm256_madd_epi16(s16[h], ones)); });
        });
        EACH(h, 2, { acc[h] = _mm256_fmadd_ps(_mm256_castsi256_ps(tot[h]), _mm256_set1_ps(a->d), acc[h]); });
    }
    _mm256_storeu_ps(out, acc[0]);
    _mm256_storeu_ps(out + 8, acc[1]);
}
template <int NT> __forceinline void tile_of(const __m256i (*W)[8], int64_t n, const chunk * const * a, float * out) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 f[NT][2];
    EACH(j, NT, { EACH(g, 2, { f[j][g] = _mm256_setzero_ps(); }); });
    for (int64_t s = 0; s < n; s++) {
        __m256i tot[NT][2];
        EACH(j, NT, { EACH(g, 2, { tot[j][g] = _mm256_set1_epi32(a[j][s].start); }); });
        EACH(q, 8, {
            const __m256i w0 = W[2*s][q], w1 = W[2*s + 1][q];
            EACH(j, NT, {
                const __m256i y = _mm256_set1_epi32(((const int32_t *) a[j][s].y)[q]);
                tot[j][0] = _mm256_add_epi32(tot[j][0], _mm256_madd_epi16(_mm256_maddubs_epi16(w0, y), ones));
                tot[j][1] = _mm256_add_epi32(tot[j][1], _mm256_madd_epi16(_mm256_maddubs_epi16(w1, y), ones));
            });
        });
        EACH(j, NT, { EACH(g, 2, { f[j][g] = _mm256_fmadd_ps(_mm256_castsi256_ps(tot[j][g]), _mm256_set1_ps(a[j][s].d), f[j][g]); }); });
    }
    EACH(j, NT, { EACH(g, 2, { _mm256_storeu_ps(out + 8*(2*j + g), f[j][g]); }); });
}
#endif
#if defined(__AVX512F__)
extern "C" __declspec(noinline) void tile(const __m512i (*W)[8], int64_t n, const chunk * const * a, float * out) { tile_of<TILE>(W, n, a, out); }
#else
extern "C" __declspec(noinline) void tile(const __m256i (*W)[8], int64_t n, const chunk * const * a, float * out) { tile_of<TILE>(W, n, a, out); }
#endif
