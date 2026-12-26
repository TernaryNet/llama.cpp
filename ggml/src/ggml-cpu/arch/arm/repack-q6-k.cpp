// Q6_K repacked for NEON with the dot product instructions, 8 rows together (fork).
//
// ggml's own repack (block_q6_Kx8) keeps the two halves of a code, four bits and two bits, where they are in the file, and putting them
// together takes more operations than the products. Here four vectors of 16 codes are stored in three: a code is six bits, the three
// vectors keep it in their upper six, and their lower two bits hold the codes of the fourth. 6 operations for 64 codes instead of 13,
// and the same number of bytes. A code is stored with its sign, times 4, so nothing has to be subtracted afterwards.
//
// The integer sums are those of ggml's repack. A block's sum is added to the output in one fused step, for one column as for many, so a
// column gets the same bits whatever the number of columns.

#define GGML_COMMON_IMPL_CPP
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "ggml-backend-impl.h"

#include "ggml-impl.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "simd-mappings.h"
#include "traits.h"

#include <cassert>
#include <cstring>

#define GGML_CPU_CLANG_WORKAROUND
#include "../../repack.h"

#if defined(GGML_Q6_K_DENSE)

static constexpr int N_GROUPS = QK_K/16;  // groups of 16 weights with a scale of their own

struct block_q6_K_dense {
    ggml_half d[8];
    int8_t    scales[N_GROUPS*8];     // group j of row r at 8j + r
    uint8_t   qs[N_GROUPS][2][3*16];  // group, rows 0 .. 3 or 4 .. 7: four vectors in three
};

static_assert(sizeof(block_q6_K_dense) == 8*sizeof(block_q6_K), "the dense form has the size of the rows");

// 8 rows of one block
static void pack_block(const block_q6_K * const * in, block_q6_K_dense & out) {
    int8_t c[8][QK_K];  // 4 (code - 32)
    for (int r = 0; r < 8; r++) {
        out.d[r] = in[r]->d;
        for (int j = 0; j < N_GROUPS; j++) {
            out.scales[8*j + r] = in[r]->scales[j];
        }
        for (int h = 0; h < 2; h++) {
            const uint8_t * ql = in[r]->ql + 64*h;
            const uint8_t * qh = in[r]->qh + 32*h;
            for (int i = 0; i < 32; i++) {
                c[r][128*h + i     ] = (int8_t) (4*(((ql[i     ] & 0xF) | ((qh[i] >> 0 & 3) << 4)) - 32));
                c[r][128*h + i + 32] = (int8_t) (4*(((ql[i + 32] & 0xF) | ((qh[i] >> 2 & 3) << 4)) - 32));
                c[r][128*h + i + 64] = (int8_t) (4*(((ql[i     ] >>  4) | ((qh[i] >> 4 & 3) << 4)) - 32));
                c[r][128*h + i + 96] = (int8_t) (4*(((ql[i + 32] >>  4) | ((qh[i] >> 6 & 3) << 4)) - 32));
            }
        }
    }
    for (int j = 0; j < N_GROUPS; j++) {
        for (int g = 0; g < 2; g++) {
            uint8_t v[4][16];  // v[k]: weights 4k .. 4k + 3 of the group, of four rows
            for (int k = 0; k < 4; k++) {
                for (int r = 0; r < 4; r++) {
                    memcpy(v[k] + 4*r, c[4*g + r] + 16*j + 4*k, 4);
                }
            }
            for (int i = 0; i < 16; i++) {
                out.qs[j][g][i     ] = v[0][i] | (v[3][i] >> 6);
                out.qs[j][g][i + 16] = v[1][i] | (v[3][i] >> 4 & 3);
                out.qs[j][g][i + 32] = v[2][i] | (v[3][i] >> 2 & 3);
            }
        }
    }
}

int ggml_repack_q6_K_dense(struct ggml_tensor * t, const void * data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q6_K);
    const int64_t nrow = ggml_nrows(t);
    const int64_t nb   = t->ne[0]/QK_K;
    GGML_ASSERT(data_size == nrow*nb*sizeof(block_q6_K));
    if (t->ne[1] % 8 != 0) {
        return -1;
    }
    const block_q6_K * src = (const block_q6_K *) data;
    block_q6_K_dense * dst = (block_q6_K_dense *) t->data;
    for (int64_t i = 0; i < nrow; i += 8) {
        for (int64_t b = 0; b < nb; b++) {
            const block_q6_K * in[8];
            for (int r = 0; r < 8; r++) {
                in[r] = src + (i + r)*nb + b;
            }
            pack_block(in, *dst++);
        }
    }
    return 0;
}

// the four vectors of codes, each times 4
static inline void codes(const uint8_t * p, int8x16_t W[4]) {
    const uint8x16_t top = vdupq_n_u8(0xFC);
    const uint8x16_t v0 = vld1q_u8(p);
    const uint8x16_t v1 = vld1q_u8(p + 16);
    const uint8x16_t v2 = vld1q_u8(p + 32);
    W[0] = vreinterpretq_s8_u8(vandq_u8(v0, top));
    W[1] = vreinterpretq_s8_u8(vandq_u8(v1, top));
    W[2] = vreinterpretq_s8_u8(vandq_u8(v2, top));
    // the lower two bits of v0, v1, v2, one after the other
    W[3] = vreinterpretq_s8_u8(vshlq_n_u8(vsliq_n_u8(vsliq_n_u8(v2, v1, 2), v0, 4), 2));
}

static inline float32x4_t row_scales(const block_q6_K_dense & w, int g) {
    return vcvt_f32_f16(vld1_f16((const __fp16 *) w.d + 4*g));
}

void ggml_gemv_q6_K_dense_q8_K(int n, float * GGML_RESTRICT s, size_t /* bs */, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int /* nr */, int nc) {
    const int nb = n/QK_K;
    assert(n % QK_K == 0);
    assert(nc % 8 == 0);
    const block_q8_K * GGML_RESTRICT a = (const block_q8_K *) vy;
    for (int x = 0; x < nc/8; x++) {
        const block_q6_K_dense * GGML_RESTRICT w = (const block_q6_K_dense *) vx + x*nb;
        float32x4_t f0 = vdupq_n_f32(0.0f);
        float32x4_t f1 = vdupq_n_f32(0.0f);
        for (int b = 0; b < nb; b++) {
            int32x4_t t0 = vdupq_n_s32(0);
            int32x4_t t1 = vdupq_n_s32(0);
            for (int j = 0; j < N_GROUPS; j++) {
                const int8x16_t y = vld1q_s8(a[b].qs + 16*j);
                int8x16_t W[4];
                codes(w[b].qs[j][0], W);
                int32x4_t u0 = vdotq_laneq_s32(vdupq_n_s32(0), W[0], y, 0);
                u0 = vdotq_laneq_s32(u0, W[1], y, 1);
                u0 = vdotq_laneq_s32(u0, W[2], y, 2);
                u0 = vdotq_laneq_s32(u0, W[3], y, 3);
                codes(w[b].qs[j][1], W);
                int32x4_t u1 = vdotq_laneq_s32(vdupq_n_s32(0), W[0], y, 0);
                u1 = vdotq_laneq_s32(u1, W[1], y, 1);
                u1 = vdotq_laneq_s32(u1, W[2], y, 2);
                u1 = vdotq_laneq_s32(u1, W[3], y, 3);
                const int16x8_t m = vmovl_s8(vld1_s8(w[b].scales + 8*j));
                t0 = vmlaq_s32(t0, u0, vmovl_s16(vget_low_s16(m)));
                t1 = vmlaq_s32(t1, u1, vmovl_high_s16(m));
            }
            // t is 4 times the sum, at most 2^29 in size
            const float32x4_t yd = vdupq_n_f32(a[b].d);
            const float32x4_t d0 = vmulq_f32(row_scales(w[b], 0), yd);
            const float32x4_t d1 = vmulq_f32(row_scales(w[b], 1), yd);
            f0 = vfmaq_f32(f0, vcvtq_n_f32_s32(t0, 2), d0);
            f1 = vfmaq_f32(f1, vcvtq_n_f32_s32(t1, 2), d1);
        }
        vst1q_f32(s + 8*x,     f0);
        vst1q_f32(s + 8*x + 4, f1);
    }
}

// The integer sums of one block, four rows by 4*NP columns, each 4 times the sum: T[column][row]. INTER: how many weights of a column
// lie together in the activations.
template <int INTER, int NP>
static inline void block_sums(const block_q6_K_dense & w, int g, const block_q8_Kx4 * const * a, int32x4_t T[4*NP]) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
    if constexpr (INTER == 8) {
        // t[p][c]: rows 2p, 2p + 1 by columns 2c, 2c + 1
        int32x4_t t[2][2*NP];
        for (int c = 0; c < 2*NP; c++) {
            t[0][c] = t[1][c] = vdupq_n_s32(0);
        }
        for (int j = 0; j < N_GROUPS; j++) {
            int8x16_t W[4];
            codes(w.qs[j][g], W);
            // rows by 8 weights
            const int32x4_t w0 = vreinterpretq_s32_s8(W[0]);
            const int32x4_t w1 = vreinterpretq_s32_s8(W[1]);
            const int32x4_t w2 = vreinterpretq_s32_s8(W[2]);
            const int32x4_t w3 = vreinterpretq_s32_s8(W[3]);
            const int8x16_t p0 = vreinterpretq_s8_s32(vzip1q_s32(w0, w1));
            const int8x16_t p1 = vreinterpretq_s8_s32(vzip2q_s32(w0, w1));
            const int8x16_t q0 = vreinterpretq_s8_s32(vzip1q_s32(w2, w3));
            const int8x16_t q1 = vreinterpretq_s8_s32(vzip2q_s32(w2, w3));
            const int32x4_t m  = vmovl_s16(vget_low_s16(vmovl_s8(vld1_s8(w.scales + 8*j + 4*g))));
            const int32x4_t m0 = vzip1q_s32(m, m);
            const int32x4_t m1 = vzip2q_s32(m, m);
            for (int c = 0; c < 2*NP; c++) {
                const int8_t * y  = a[c/2]->qs + 64*j + 16*(c%2);
                const int8x16_t y0 = vld1q_s8(y);
                const int8x16_t y1 = vld1q_s8(y + 32);
                t[0][c] = vmlaq_s32(t[0][c], vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), p0, y0), q0, y1), m0);
                t[1][c] = vmlaq_s32(t[1][c], vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), p1, y0), q1, y1), m1);
            }
        }
        for (int c = 0; c < 2*NP; c++) {
            T[2*c    ] = vuzp1q_s32(t[0][c], t[1][c]);
            T[2*c + 1] = vuzp2q_s32(t[0][c], t[1][c]);
        }
        return;
    }
#endif
    if constexpr (INTER == 4) {
        for (int c = 0; c < 4*NP; c++) {
            T[c] = vdupq_n_s32(0);
        }
        for (int j = 0; j < N_GROUPS; j++) {
            int8x16_t W[4];
            codes(w.qs[j][g], W);
            const int32x4_t m = vmovl_s16(vget_low_s16(vmovl_s8(vld1_s8(w.scales + 8*j + 4*g))));
            for (int p = 0; p < NP; p++) {
                const int8_t * y = a[p]->qs + 64*j;
                int32x4_t u[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
                for (int k = 0; k < 4; k++) {
                    const int8x16_t yk = vld1q_s8(y + 16*k);
                    u[0] = vdotq_laneq_s32(u[0], W[k], yk, 0);
                    u[1] = vdotq_laneq_s32(u[1], W[k], yk, 1);
                    u[2] = vdotq_laneq_s32(u[2], W[k], yk, 2);
                    u[3] = vdotq_laneq_s32(u[3], W[k], yk, 3);
                }
                for (int c = 0; c < 4; c++) {
                    T[4*p + c] = vmlaq_s32(T[4*p + c], u[c], m);
                }
            }
        }
    }
}

template <int INTER, int NP>
static void gemm_columns(int nb, float * GGML_RESTRICT s, size_t bs, const block_q6_K_dense * GGML_RESTRICT vx, const block_q8_Kx4 * GGML_RESTRICT vy, int nc) {
    for (int x = 0; x < nc/8; x++) {
        const block_q6_K_dense * GGML_RESTRICT w = vx + x*nb;
        float32x4_t f[2][4*NP];
        for (int c = 0; c < 4*NP; c++) {
            f[0][c] = f[1][c] = vdupq_n_f32(0.0f);
        }
        for (int b = 0; b < nb; b++) {
            const block_q8_Kx4 * a[NP];
            for (int p = 0; p < NP; p++) {
                a[p] = vy + p*nb + b;
            }
            for (int g = 0; g < 2; g++) {
                int32x4_t T[4*NP];
                block_sums<INTER, NP>(w[b], g, a, T);
                const float32x4_t wd = row_scales(w[b], g);
                for (int c = 0; c < 4*NP; c++) {
                    const float32x4_t d = vmulq_f32(wd, vdupq_n_f32(a[c/4]->d[c%4]));
                    f[g][c] = vfmaq_f32(f[g][c], vcvtq_n_f32_s32(T[c], 2), d);
                }
            }
        }
        for (int c = 0; c < 4*NP; c++) {
            vst1q_f32(s + c*bs + 8*x,     f[0][c]);
            vst1q_f32(s + c*bs + 8*x + 4, f[1][c]);
        }
    }
}

template <int INTER>
static void gemm(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int nb = n/QK_K;
    assert(n % QK_K == 0);
    assert(nr % 4 == 0);
    assert(nc % 8 == 0);
    const block_q6_K_dense * w = (const block_q6_K_dense *) vx;
    const block_q8_Kx4     * a = (const block_q8_Kx4 *) vy;
    int y = 0;
    for (; y + 8 <= nr; y += 8) {
        gemm_columns<INTER, 2>(nb, s + y*bs, bs, w, a + y/4*nb, nc);
    }
    if (y < nr) {
        gemm_columns<INTER, 1>(nb, s + y*bs, bs, w, a + y/4*nb, nc);
    }
}

void ggml_gemm_q6_K_dense_4_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    gemm<4>(n, s, bs, vx, vy, nr, nc);
}

#if defined(__ARM_FEATURE_MATMUL_INT8)
void ggml_gemm_q6_K_dense_8_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    gemm<8>(n, s, bs, vx, vy, nr, nc);
}
#endif

#endif  // GGML_Q6_K_DENSE
