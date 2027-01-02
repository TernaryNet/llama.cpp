// The coded types C3_1, C5_1, C9_1 and C27_1 (fork) in the form of the 16-row kernels: included by repack-fork.cpp, inside its
// namespace, whose digit unpacking, products, tiles and read-ahead these kernels use. The types are defined in ggml-coded.h. Here: the
// step from digits to codes, for every kind of vector.
//
// A coded weight's value depends on its own digit and on a few before it in the sub-block of 128. Lane j of code vector v of a chunk
// of 32 holds weight 8j + v, so the digit before is the same lane of the vector before, and the four digits of a finger lie in four
// vectors, whose sum is the finger's sum in every lane. Lanes are shifted only where a chunk begins. The activations are put in the
// same order once (act_row).
//
// A sub-block of 16 rows holds the file's bytes in another order, so a weight does not grow:
//   C5_1                 16 bytes k, then the five-level part of P5_1 (4 chunks: words A, words B, pair masks)
//   C3_1, C9_1, C27_1    1, 2, 3 base-3 parts of T3_1's form, the upper digits first. The fifth trits of a part's first 32 bytes,
//                        which the plain types leave at 0, are those of k (C3_1: two sub-blocks share one)

#if defined(GGML_FORK_REPACK_NEON)
#define CODED_UNROLL
#define CODED_INLINE inline __attribute__((always_inline))
#else
#define CODED_UNROLL FORK_UNROLL
#define CODED_INLINE FORK_INLINE
#endif

enum coded_form { CT3 = 0, CP5 = 1, CU9 = 2, CU27 = 3 };  // = coded_kind
static constexpr int    coded_of(int nparts)     { return nparts - K3; }
static constexpr bool   coded_five(int t)        { return t == CP5; }
static constexpr int    coded_n_part(int t)      { return t == CU27 ? 3 : t == CU9 ? 2 : 1; }
static constexpr int    coded_offset(int t)      { return t == CU27 ? 40 : t == CU9 ? 13 : 4; }  // code bytes are value + offset
static constexpr int    coded_n_steps(int t)     { return t == CP5 ? 256 : t == CU27 ? 729 : 81; }
static constexpr int    coded_n_octave(int t)    { return t == CT3 ? 48 : t == CU9 ? 32 : t == CU27 ? 256 : 96; }
static constexpr size_t coded_sub_bytes(int t)   { return coded_five(t) ? ROWS + P5_PART_BYTES : coded_n_part(t)*PART_BYTES; }
static constexpr int  coded_depth16(int t)      { return t == CU27 ? 1 : t == CU9 ? 4 : 8; }    // as depth16: products that fit one 16-bit sum
static_assert(2*40*128*2*1 < 32768 && 2*13*128*2*4 < 32768 && 2*4*128*2*8 < 32768, "a 16-bit sum of products fits");

// Which vector v of a chunk the places of the bytes hold, in the order in which the unpacking gives them: P5 the three digits of a byte of A, of B, then the pair's two;
// base 3 the five digits of a quad byte, then the three vectors of the pair bytes. A byte holds neighbours, and what the next chunk needs of this one (its last three
// digits, its last finger) lies in one byte of it: a graphics card's thread, which takes a chunk alone, reads one word more and no more
static constexpr int P5_PLACE[8]   = { 0, 1, 2, 5, 6, 7, 3, 4 };
static constexpr int TRIT_PLACE[8] = { 4, 5, 6, 7, 3, 0, 1, 2 };
template <bool FIVE, typename V>
static CODED_INLINE void to_order(V W[8]) {
    V x[8];
    CODED_UNROLL
    for (int i = 0; i < 8; i++) {
        x[(FIVE ? P5_PLACE : TRIT_PLACE)[i]] = W[i];
    }
    CODED_UNROLL
    for (int i = 0; i < 8; i++) {
        W[i] = x[i];
    }
}

// 2^(-k/n) for every step
struct coded_grids {
    float of[CODED_KINDS][736];
    coded_grids() : of{} {
        for (int t = 0; t < CODED_KINDS; t++) {
            for (int k = 0; k < coded_n_steps(t); k++) {
                of[t][k] = coded_scale(t, k);
            }
        }
    }
};
static const coded_grids k_coded_grids;

// ----------------------------------------------------------------------------------------------------------------------
// the tables of the code step: indices are sums of digits + 1 (ternary) or digits + 2 (five levels)

static constexpr int cmod(int a, int m) { return ((a % m) + m) % m; }
static constexpr int bal5(int a) { return cmod(a + 2, 5) - 2; }
struct coded_tables {
    // the lowest digits after the sum of the finger before: u = r + 1 = (sum of the four digits + 1) mod 3; an index is 5u + 2 + (digit + 1), for the second digit less the one before it
    uint8_t k5[16], even[16], second[16], fourth[16];
    // table: an index is (s + 2) - (s2 + 2) + yrow[(s1 + 2) + (s3 + 2)]
    uint8_t yrow[16], f64[64];
    // the same for vectors of 16-entry tables: 5 x, y and a magnitude whose sign is that of 5 x + y
    int8_t x5[16], y1[16], mag[16];
    constexpr coded_tables() : k5{}, even{}, second{}, fourth{}, yrow{}, f64{}, x5{}, y1{}, mag{} {
        constexpr int F5[5][5] = {{0, -2, 1, -1, 2}, {2, 0, -3, 1, -1}, {-1, 4, 0, -4, 1}, {1, -1, 3, 0, -2}, {-2, 1, -1, 2, 0}};
        for (int s = 0; s < 16; s++) {
            k5[s] = (uint8_t) (5*(s % 3) + 2);
        }
        for (int u = 0; u < 3; u++) {
            for (int e = -2; e <= 2; e++) {
                const int i = 5*u + 2 + e;
                even[i]   = (uint8_t) (e >= 0 ? 3*e + u : 0);
                second[i] = (uint8_t) (3*cmod(e + 1, 3) + u);
                fourth[i] = (uint8_t) (e >= 0 ? 3*cmod(e + u - 1, 3) + u : 0);
            }
        }
        for (int b = 0; b < 9; b++) {
            yrow[b] = (uint8_t) (4 + 9*cmod(b + 1, 5));
            y1[b]   = (int8_t) bal5(b - 4);
            x5[b]   = (int8_t) (5*bal5(b - 4));
        }
        for (int i = 0; i < 45; i++) {
            f64[i] = (uint8_t) (F5[bal5(i % 9 - 4) + 2][bal5(i/9) + 2] + 4);
        }
        for (int x = -2; x <= 2; x++) {
            for (int y = -2; y <= 2; y++) {
                if (5*x + y >= 0) {
                    mag[5*x + y] = (int8_t) F5[x + 2][y + 2];
                }
            }
        }
    }
};
static constexpr coded_tables k_coded;

// ----------------------------------------------------------------------------------------------------------------------
// one vector of either width

#if defined(GGML_FORK_REPACK_512)
typedef __m512i cvec;
static constexpr int CVECS = 1;  // vectors for the 16 rows
static CODED_INLINE cvec cv_add(cvec a, cvec b) { return _mm512_add_epi8(a, b); }
static CODED_INLINE cvec cv_sub(cvec a, cvec b) { return _mm512_sub_epi8(a, b); }
static CODED_INLINE cvec cv_set(int x)          { return _mm512_set1_epi8((char) x); }
static CODED_INLINE cvec cv_look(const void * t16, cvec i) { return _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) t16)), i); }
// lane j of x's vector in lane j + 1, and lane 3 of the chunk before, before, in lane 0
static CODED_INLINE cvec cv_next_lane(cvec x, cvec before) {
#if defined(__AVX512VBMI2__)
    return _mm512_shldi_epi32(x, before, 8);
#else
    return _mm512_or_si512(_mm512_slli_epi32(x, 8), _mm512_srli_epi32(before, 24));
#endif
}
#elif defined(GGML_FORK_REPACK_NEON)
typedef uint8x16_t cvec;  // a row quad
static constexpr int CVECS = 4;
static inline cvec cv_add(cvec a, cvec b) { return vaddq_u8(a, b); }
static inline cvec cv_sub(cvec a, cvec b) { return vsubq_u8(a, b); }
static inline cvec cv_set(int x)          { return vdupq_n_u8((uint8_t) x); }
static inline cvec cv_look(const void * t16, cvec i) { return vqtbl1q_u8(vld1q_u8((const uint8_t *) t16), i); }
static inline cvec cv_next_lane(cvec x, cvec before) {
    return vreinterpretq_u8_u32(vsriq_n_u32(vshlq_n_u32(vreinterpretq_u32_u8(x), 8), vreinterpretq_u32_u8(before), 24));
}
#else
typedef __m256i cvec;
static constexpr int CVECS = 2;
static CODED_INLINE cvec cv_add(cvec a, cvec b) { return _mm256_add_epi8(a, b); }
static CODED_INLINE cvec cv_sub(cvec a, cvec b) { return _mm256_sub_epi8(a, b); }
static CODED_INLINE cvec cv_set(int x)          { return _mm256_set1_epi8((char) x); }
static CODED_INLINE cvec cv_look(const void * t16, cvec i) { return _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) t16)), i); }
static CODED_INLINE cvec cv_next_lane(cvec x, cvec before) { return _mm256_or_si256(_mm256_slli_epi32(x, 8), _mm256_srli_epi32(before, 24)); }
#endif

// what a chunk leaves for the next: the last finger's sum and second digit; the last three digits
struct coded_state { cvec a, b, c; };
template <int T>
static CODED_INLINE void coded_start(coded_state & st) {
    st.a = coded_five(T) ? cv_set(2) : cv_set(4);
    st.b = coded_five(T) ? cv_set(2) : cv_set(1);
    st.c = cv_set(2);
}

// The code step of a chunk: X = the digits (ternary + 1, five-level + 2) of its 8 vectors, becomes the code bytes (value + offset; for the
// base-3 types without the upper digits)
template <int T>
static CODED_INLINE void code_step(cvec X[8], coded_state & st) {
    if constexpr (coded_five(T)) {
        // e[3 + v] = vector v, before it the three vectors before
        const cvec e[11] = { cv_next_lane(X[5], st.a), cv_next_lane(X[6], st.b), cv_next_lane(X[7], st.c), X[0], X[1], X[2], X[3], X[4], X[5], X[6], X[7] };
        st = { X[5], X[6], X[7] };
        CODED_UNROLL
        for (int v = 0; v < 8; v++) {
            const cvec a = cv_sub(e[v + 3], e[v + 1]), y = cv_add(e[v + 2], e[v]);
#if defined(GGML_FORK_REPACK_512) && defined(__AVX512VBMI__)
            X[v] = _mm512_permutexvar_epi8(cv_add(a, cv_look(k_coded.yrow, y)), load64(k_coded.f64));
#elif defined(GGML_FORK_REPACK_NEON)
            X[v] = vqtbl3q_u8(vld1q_u8_x3(k_coded.f64), cv_add(a, cv_look(k_coded.yrow, y)));
#elif defined(GGML_FORK_REPACK_512)
            // 5 x + y from -12 to 12: the table is odd
            const cvec i = cv_add(cv_look(k_coded.x5, cv_add(a, cv_set(4))), cv_look(k_coded.y1, y));
            const cvec m = cv_look(k_coded.mag, _mm512_abs_epi8(i));
            X[v] = _mm512_mask_sub_epi8(cv_add(m, cv_set(4)), _mm512_movepi8_mask(i), cv_set(4), m);
#else
            const cvec i = cv_add(cv_look(k_coded.x5, cv_add(a, cv_set(4))), cv_look(k_coded.y1, y));
            X[v] = cv_add(_mm256_sign_epi8(cv_look(k_coded.mag, _mm256_abs_epi8(i)), i), cv_set(4));
#endif
        }
    } else {
        const cvec first = cv_add(cv_add(X[0], X[1]), cv_add(X[2], X[3])), last = cv_add(cv_add(X[4], X[5]), cv_add(X[6], X[7]));
        const cvec sum[2] = { cv_next_lane(last, st.a), first }, second[2] = { cv_next_lane(X[5], st.b), X[1] };
        st.a = last;
        st.b = X[5];
        CODED_UNROLL
        for (int f = 0; f < 2; f++) {
            const cvec k = cv_look(k_coded.k5, sum[f]);
            cvec * x = X + 4*f;
            x[0] = cv_look(k_coded.even,   cv_add(x[0], k));
            x[1] = cv_look(k_coded.second, cv_sub(cv_add(x[1], k), second[f]));
            x[2] = cv_look(k_coded.even,   cv_add(x[2], k));
            x[3] = cv_look(k_coded.fourth, cv_add(x[3], k));
        }
    }
}
