// fork: dot products with SSE4.1 for processors without AVX: Intel's Core before Sandy Bridge, its Celerons, Pentiums and Atoms up to
// 2020. Upstream has them for Q4_0 and leaves these types to plain C there. Included by quants.c, behind mul_sum_i8_pairs.
#pragma once

#if (defined(__SSE4_1__) || defined(GGML_SSE42)) && !defined(__AVX__)
#define GGML_FORK_DOT_SSE

static inline float fork_sum4(__m128 v) {
    v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    return _mm_cvtss_f32(_mm_add_ss(v, _mm_shuffle_ps(v, v, 1)));
}

static float fork_dot_q8_0_q8_0(int nb, const block_q8_0 * GGML_RESTRICT x, const block_q8_0 * GGML_RESTRICT y) {
    __m128 acc = _mm_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const __m128i * a = (const __m128i *) x[i].qs, * b = (const __m128i *) y[i].qs;
        const __m128i   p = _mm_add_epi32(mul_sum_i8_pairs(_mm_loadu_si128(a), _mm_loadu_si128(b)), mul_sum_i8_pairs(_mm_loadu_si128(a + 1), _mm_loadu_si128(b + 1)));
        const float     d = GGML_CPU_FP16_TO_FP32(x[i].d)*GGML_CPU_FP16_TO_FP32(y[i].d);
        acc = _mm_add_ps(acc, _mm_mul_ps(_mm_set1_ps(d), _mm_cvtepi32_ps(p)));
    }
    return fork_sum4(acc);
}

static float fork_dot_mxfp4_q8_0(int nb, const block_mxfp4 * GGML_RESTRICT x, const block_q8_0 * GGML_RESTRICT y) {
    const __m128i values = _mm_loadu_si128((const __m128i *) kvalues_fp4), low = _mm_set1_epi8(0x0F);
    __m128 acc = _mm_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const __m128i * b = (const __m128i *) y[i].qs;
        const __m128i   q = _mm_loadu_si128((const __m128i *) x[i].qs);
        const __m128i   p = _mm_add_epi32(mul_sum_i8_pairs(_mm_shuffle_epi8(values, _mm_and_si128(q, low)), _mm_loadu_si128(b)),
                                          mul_sum_i8_pairs(_mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(q, 4), low)), _mm_loadu_si128(b + 1)));
        const float     d = GGML_CPU_FP16_TO_FP32(y[i].d)*GGML_CPU_E8M0_TO_FP32_HALF(x[i].e);
        acc = _mm_add_ps(acc, _mm_mul_ps(_mm_set1_ps(d), _mm_cvtepi32_ps(p)));
    }
    return fork_sum4(acc);
}

// The weights are 0 .. 63 with an offset of 32, which the sums of 16 activations take off at the end. Eight vectors a half block:
// the low four bits from ql, the upper two from qh
static float fork_dot_q6_K_q8_K(int nb, const block_q6_K * GGML_RESTRICT x, const block_q8_K * GGML_RESTRICT y) {
    const __m128i low = _mm_set1_epi8(0x0F), two = _mm_set1_epi8(0x30);
    __m128 acc = _mm_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t * ql = x[i].ql, * qh = x[i].qh;
        const int8_t  * a  = y[i].qs;
        const __m128i   scales = _mm_loadu_si128((const __m128i *) x[i].scales);
        const __m128i   s0 = _mm_cvtepi8_epi16(scales), s1 = _mm_cvtepi8_epi16(_mm_srli_si128(scales, 8));
        const __m128i   offset = _mm_add_epi32(_mm_madd_epi16(_mm_loadu_si128((const __m128i *) y[i].bsums), s0),
                                               _mm_madd_epi16(_mm_loadu_si128((const __m128i *) y[i].bsums + 1), s1));
        __m128i sum = _mm_setzero_si128();
        for (int j = 0; j < QK_K/128; ++j, ql += 64, qh += 32) {
            for (int k = 0; k < 8; ++k, a += 16) {
                // vectors 0 .. 3: the low halves of ql's bytes and bits 0 .. 3 of qh's, 4 .. 7: the upper halves and bits 4 .. 7
                const __m128i h = _mm_srl_epi16(_mm_loadu_si128((const __m128i *) (qh + 16*(k & 1))), _mm_cvtsi32_si128(k & 6));
                const __m128i l = _mm_srl_epi16(_mm_loadu_si128((const __m128i *) (ql + 16*(k & 3))), _mm_cvtsi32_si128(k & 4));
                const __m128i q = _mm_or_si128(_mm_and_si128(l, low), _mm_and_si128(_mm_slli_epi16(h, 4), two));
                const __m128i p = _mm_maddubs_epi16(q, _mm_loadu_si128((const __m128i *) a));
                sum = _mm_add_epi32(sum, _mm_madd_epi16(p, _mm_set1_epi16(x[i].scales[8*j + k])));
            }
        }
        sum = _mm_sub_epi32(sum, _mm_slli_epi32(offset, 5));
        const float d = y[i].d*GGML_CPU_FP16_TO_FP32(x[i].d);
        acc = _mm_add_ps(acc, _mm_mul_ps(_mm_set1_ps(d), _mm_cvtepi32_ps(sum)));
    }
    return fork_sum4(acc);
}
#endif
