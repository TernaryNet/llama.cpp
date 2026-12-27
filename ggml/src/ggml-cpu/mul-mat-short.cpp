#include "mul-mat-short.h"

#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

#if defined(_MSC_VER) && !defined(__clang__)
#define SHORT_INLINE __forceinline
#else
#define SHORT_INLINE inline __attribute__((always_inline))
#endif

// SHORT_TURN: four values, from l on, of each of EPR rows: value l + j of row r in lane r of c[j]
#if defined(__AVX512F__)
typedef __m512 short_vec;
static constexpr int EPR = 16; // values in a vector
static constexpr int NV  = 4;  // vectors of rows side by side
static constexpr int NC  = 6;  // columns side by side
static SHORT_INLINE short_vec short_zero() { return _mm512_setzero_ps(); }
static SHORT_INLINE short_vec short_load(const float * p) { return _mm512_loadu_ps(p); }
static SHORT_INLINE short_vec short_set1(const float * p) { return _mm512_set1_ps(*p); }
static SHORT_INLINE void      short_store(float * p, short_vec v) { _mm512_storeu_ps(p, v); }
static SHORT_INLINE short_vec short_madd(short_vec sum, short_vec a, short_vec b) { return _mm512_fmadd_ps(a, b, sum); }
static SHORT_INLINE void short_turn(const float * const * row, const int64_t l, short_vec * c) {
    short_vec x[4];
    for (int j = 0; j < 4; ++j) {
        x[j] = _mm512_castps128_ps512(_mm_loadu_ps(row[j] + l));
        x[j] = _mm512_insertf32x4(x[j], _mm_loadu_ps(row[j +  4] + l), 1);
        x[j] = _mm512_insertf32x4(x[j], _mm_loadu_ps(row[j +  8] + l), 2);
        x[j] = _mm512_insertf32x4(x[j], _mm_loadu_ps(row[j + 12] + l), 3);
    }
    const __m512d t0 = _mm512_castps_pd(_mm512_unpacklo_ps(x[0], x[1])), t1 = _mm512_castps_pd(_mm512_unpackhi_ps(x[0], x[1]));
    const __m512d t2 = _mm512_castps_pd(_mm512_unpacklo_ps(x[2], x[3])), t3 = _mm512_castps_pd(_mm512_unpackhi_ps(x[2], x[3]));
    c[0] = _mm512_castpd_ps(_mm512_unpacklo_pd(t0, t2));
    c[1] = _mm512_castpd_ps(_mm512_unpackhi_pd(t0, t2));
    c[2] = _mm512_castpd_ps(_mm512_unpacklo_pd(t1, t3));
    c[3] = _mm512_castpd_ps(_mm512_unpackhi_pd(t1, t3));
}
#elif defined(__AVX__)
typedef __m256 short_vec;
static constexpr int EPR = 8;
static constexpr int NV  = 4;
static constexpr int NC  = 3;
static SHORT_INLINE short_vec short_zero() { return _mm256_setzero_ps(); }
static SHORT_INLINE short_vec short_load(const float * p) { return _mm256_loadu_ps(p); }
static SHORT_INLINE short_vec short_set1(const float * p) { return _mm256_broadcast_ss(p); }
static SHORT_INLINE void      short_store(float * p, short_vec v) { _mm256_storeu_ps(p, v); }
static SHORT_INLINE short_vec short_madd(short_vec sum, short_vec a, short_vec b) {
#if defined(__FMA__)
    return _mm256_fmadd_ps(a, b, sum);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), sum);
#endif
}
static SHORT_INLINE void short_turn(const float * const * row, const int64_t l, short_vec * c) {
    short_vec x[4];
    for (int j = 0; j < 4; ++j) {
        x[j] = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(row[j] + l)), _mm_loadu_ps(row[j + 4] + l), 1);
    }
    const __m256d t0 = _mm256_castps_pd(_mm256_unpacklo_ps(x[0], x[1])), t1 = _mm256_castps_pd(_mm256_unpackhi_ps(x[0], x[1]));
    const __m256d t2 = _mm256_castps_pd(_mm256_unpacklo_ps(x[2], x[3])), t3 = _mm256_castps_pd(_mm256_unpackhi_ps(x[2], x[3]));
    c[0] = _mm256_castpd_ps(_mm256_unpacklo_pd(t0, t2));
    c[1] = _mm256_castpd_ps(_mm256_unpackhi_pd(t0, t2));
    c[2] = _mm256_castpd_ps(_mm256_unpacklo_pd(t1, t3));
    c[3] = _mm256_castpd_ps(_mm256_unpackhi_pd(t1, t3));
}
#elif defined(__ARM_NEON) && defined(__aarch64__)
#define SHORT_LANES 4 // a multiply-add can take its second factor from one of so many lanes
typedef float32x4_t short_vec;
static constexpr int EPR = 4;
static constexpr int NV  = 8;
static constexpr int NC  = 2;
static SHORT_INLINE short_vec short_zero() { return vdupq_n_f32(0.0f); }
static SHORT_INLINE short_vec short_load(const float * p) { return vld1q_f32(p); }
static SHORT_INLINE short_vec short_set1(const float * p) { return vld1q_dup_f32(p); }
static SHORT_INLINE void      short_store(float * p, short_vec v) { vst1q_f32(p, v); }
static SHORT_INLINE short_vec short_madd(short_vec sum, short_vec a, short_vec b) { return vfmaq_f32(sum, a, b); }
static SHORT_INLINE void short_turn(const float * const * row, const int64_t l, short_vec * c) {
    const float32x4_t x0 = vld1q_f32(row[0] + l), x1 = vld1q_f32(row[1] + l), x2 = vld1q_f32(row[2] + l), x3 = vld1q_f32(row[3] + l);
    const float32x4_t t0 = vzip1q_f32(x0, x2), t1 = vzip2q_f32(x0, x2), t2 = vzip1q_f32(x1, x3), t3 = vzip2q_f32(x1, x3);
    c[0] = vzip1q_f32(t0, t2);
    c[1] = vzip2q_f32(t0, t2);
    c[2] = vzip1q_f32(t1, t3);
    c[3] = vzip2q_f32(t1, t3);
}
#else
static constexpr int EPR = 8;
static constexpr int NV  = 2;
static constexpr int NC  = 2;
struct short_vec { float v[EPR]; };
static SHORT_INLINE short_vec short_zero() { return {}; }
static SHORT_INLINE short_vec short_load(const float * p) { short_vec a; memcpy(a.v, p, sizeof(a.v)); return a; }
static SHORT_INLINE short_vec short_set1(const float * p) { short_vec a; for (float & x : a.v) { x = *p; } return a; }
static SHORT_INLINE void      short_store(float * p, const short_vec & a) { memcpy(p, a.v, sizeof(a.v)); }
static SHORT_INLINE short_vec short_madd(short_vec sum, const short_vec & a, const short_vec & b) {
    for (int r = 0; r < EPR; ++r) {
        sum.v[r] = a.v[r]*b.v[r] + sum.v[r];
    }
    return sum;
}
static SHORT_INLINE void short_turn(const float * const * row, const int64_t l, short_vec * c) {
    for (int j = 0; j < 4; ++j) {
        for (int r = 0; r < EPR; ++r) {
            c[j].v[r] = row[r][l + j];
        }
    }
}
#endif

static constexpr int64_t MAX_LEN   = 32;      // values in a row
static constexpr int64_t MIN_ROWS  = 16;
static constexpr int64_t PANEL     = NV*EPR;  // rows of a tile
static constexpr int64_t ROW_UNIT  = 128;     // the threads share out multiples of so many rows ..
static constexpr int64_t BY_ROWS   = 48;      // .. if there are no more columns than this
static constexpr int64_t COL_UNIT  = 6;       // else multiples of so many columns, ..
static constexpr int64_t MOST_COLS = 192;     // .. about so many at once at most
static constexpr int64_t MOST      = 1024*16; // values of the rows that are turned at once
static_assert(ROW_UNIT % PANEL == 0 && COL_UNIT % NC == 0, "whole tiles in a share");

// a and the columns' values y, or lane L of them if L is not -1
template <int L>
static SHORT_INLINE short_vec short_term(const short_vec sum, const short_vec a, const short_vec y) {
#if defined(SHORT_LANES)
    if constexpr (L >= 0) {
        return vfmaq_laneq_f32(sum, a, y, L);
    }
#endif
    return short_madd(sum, a, y);
}

// The products of one value of the rows, V vectors of them, with the C columns' values. Written out by templates: with loops some
// compilers keep the sums in memory.
template <int V, int C, int L, int v, int c>
static SHORT_INLINE void short_columns(short_vec (& sum)[V][C], const short_vec a, const short_vec (& y)[C]) {
    if constexpr (c < C) {
        sum[v][c] = short_term<L>(sum[v][c], a, y[c]);
        short_columns<V, C, L, v, c + 1>(sum, a, y);
    }
}
template <int V, int C, int L, int v>
static SHORT_INLINE void short_rows(short_vec (& sum)[V][C], const float * a, const short_vec (& y)[C]) {
    if constexpr (v < V) {
        short_columns<V, C, L, v, 0>(sum, short_load(a + v*EPR), y);
        short_rows<V, C, L, v + 1>(sum, a, y);
    }
}

// z[c][r] = the sum over l of a[l*stride + r]*y[c][l], for V vectors of rows and C columns
template <int V, int C>
static void short_tile(const float * a, const int64_t stride, const int64_t len, const float * const * y, float * const * z) {
    short_vec sum[V][C];
    for (int v = 0; v < V; ++v) {
        for (int c = 0; c < C; ++c) {
            sum[v][c] = short_zero();
        }
    }
    int64_t   l = 0;
    short_vec yl[C];
#if defined(SHORT_LANES)
    // (a load of one value into all lanes would cost an operation more)
    for (; l + SHORT_LANES <= len; l += SHORT_LANES) {
        for (int c = 0; c < C; ++c) {
            yl[c] = short_load(y[c] + l);
        }
        short_rows<V, C, 0, 0>(sum, a + l*stride,       yl);
        short_rows<V, C, 1, 0>(sum, a + (l + 1)*stride, yl);
        short_rows<V, C, 2, 0>(sum, a + (l + 2)*stride, yl);
        short_rows<V, C, 3, 0>(sum, a + (l + 3)*stride, yl);
    }
#endif
    for (; l < len; ++l) {
        for (int c = 0; c < C; ++c) {
            yl[c] = short_set1(y[c] + l);
        }
        short_rows<V, C, -1, 0>(sum, a + l*stride, yl);
    }
    for (int c = 0; c < C; ++c) {
        for (int v = 0; v < V; ++v) {
            short_store(z[c] + v*EPR, sum[v][c]);
        }
    }
}

// n rows, at most a panel, against C columns: a tile of NV vectors, or smaller ones of NV/2, NV/4 .. 1. Rows past n are computed and
// thrown away.
template <int V, int C>
static void short_panel(const float * a, const int64_t stride, const int64_t n, const int64_t len, const float * const * y, float * const * z) {
    int64_t r = 0;
    if (n >= V*EPR) {
        short_tile<V, C>(a, stride, len, y, z);
        r = V*EPR;
    }
    if (r == n) {
        return;
    }
    float * zr[C];
    if constexpr (V > 1) {
        for (int c = 0; c < C; ++c) {
            zr[c] = z[c] + r;
        }
        short_panel<V/2, C>(a + r, stride, n - r, len, y, zr);
    } else {
        float last[C][EPR];
        for (int c = 0; c < C; ++c) {
            zr[c] = last[c];
        }
        short_tile<1, C>(a + r, stride, len, y, zr);
        for (int c = 0; c < C; ++c) {
            memcpy(z[c] + r, last[c], (n - r)*sizeof(float));
        }
    }
}

// value l of row r at a[l*stride + r], stride a multiple of EPR. The rows past n are the last one again.
static void short_turned(const char * x, const size_t nbx, const int64_t n, const int64_t len, const int64_t stride, float * a) {
    for (int64_t r = 0; r < n; r += EPR) {
        const float * row[EPR];
        for (int j = 0; j < EPR; ++j) {
            row[j] = (const float *) (x + std::min(r + j, n - 1)*nbx);
        }
        short_vec c[4];
        int64_t l = 0;
        for (; l + 4 <= len; l += 4) {
            short_turn(row, l, c);
            for (int j = 0; j < 4; ++j) {
                short_store(a + (l + j)*stride + r, c[j]);
            }
        }
        if (l < len) {
            float rest[EPR][4] = {};
            for (int j = 0; j < EPR; ++j) {
                memcpy(rest[j], row[j] + l, (len - l)*sizeof(float));
                row[j] = rest[j];
            }
            short_turn(row, 0, c);
            for (int j = 0; j < len - l; ++j) {
                short_store(a + (l + j)*stride + r, c[j]);
            }
        }
    }
}

// Whether the product is of this kind. The graph asks for it with a hint, so no other product changes its order of the sums. It has to
// be a node of the graph: CONV_2D and CONV_3D call MUL_MAT from inside, with their values and the output in the work memory, where the
// turned rows would go on top of them. (Their dst has no op.)
static bool short_product(const struct ggml_tensor * dst) {
    const struct ggml_tensor * w = dst->src[0];
    const struct ggml_tensor * x = dst->src[1];
    return dst->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(dst, 1) == GGML_HINT_SRC0_SHORT_ROWS &&
        dst->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 &&
        w->nb[0] == sizeof(float) && x->nb[0] == sizeof(float) &&
        w->ne[0] >= 1 && w->ne[0] <= MAX_LEN && w->ne[1] >= MIN_ROWS && w->ne[2] == 1 && w->ne[3] == 1;
}

// The rows that a thread turns at once: units, and what is left of the last one goes with the unit before
static int64_t short_block(const int64_t len) {
    return MOST/len/ROW_UNIT*ROW_UNIT;
}
static size_t short_turned_size(const int64_t rows, const int64_t len) {
    return GGML_PAD(std::min(rows, short_block(len) + ROW_UNIT), PANEL)*len*sizeof(float) + 64;
}

size_t ggml_compute_forward_mul_mat_short_work_size(const struct ggml_tensor * dst, int n_tasks) {
    return short_product(dst) ? n_tasks*short_turned_size(dst->src[0]->ne[1], dst->src[0]->ne[0]) : 0;
}

bool ggml_compute_forward_mul_mat_short(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    if (!short_product(dst)) {
        return false;
    }

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const size_t size = short_turned_size(ne01, ne00);
    GGML_ASSERT(params->wsize >= nth*size);
    float * a = (float *) GGML_PAD((uintptr_t) params->wdata + ith*size, 64);

    // A few columns: a share of the rows for each thread. More of them: the threads take whole columns, one share after the other,
    // since threads that write to different parts of a column get in each other's way.
    const int64_t n_col  = ne11*ne12*ne13;
    const int64_t n_unit = (n_col + COL_UNIT - 1)/COL_UNIT;
    int64_t rows = short_block(ne00);
    int64_t n_c  = 1;
    if (n_col <= BY_ROWS) {
        rows = std::min(rows, std::max<int64_t>(1, (ne01/nth + ROW_UNIT - 1)/ROW_UNIT)*ROW_UNIT);
    } else {
        n_c = std::min(n_unit, std::max<int64_t>(2*nth, n_col/MOST_COLS));
    }
    const int64_t n_r     = std::max<int64_t>(1, (ne01 + rows - ROW_UNIT)/rows);
    const int64_t n_chunk = n_r*n_c;

    const bool dynamic = n_chunk > nth && !ggml_is_numa();
    if (dynamic) {
        if (ith == 0) {
            ggml_threadpool_chunk_set(params->threadpool, nth);
        }
        ggml_barrier(params->threadpool);
    }

    int64_t turned = -1; // the rows that are in a
    for (int64_t chunk = ith; chunk < n_chunk; chunk = dynamic ? ggml_threadpool_chunk_add(params->threadpool, 1) : chunk + nth) {
        const int64_t i_r = chunk / n_c;
        const int64_t i_c = chunk % n_c;
        const int64_t r0  = i_r*rows;
        const int64_t r1  = i_r + 1 == n_r ? ne01 : r0 + rows;
        const int64_t c0  = i_c*n_unit/n_c*COL_UNIT;
        const int64_t c1  = std::min((i_c + 1)*n_unit/n_c*COL_UNIT, n_col);

        if (i_r != turned) {
            for (int64_t r = r0; r < r1; r += PANEL) {
                short_turned((const char *) src0->data + r*nb01, nb01, std::min(PANEL, r1 - r), ne00, PANEL, a + (r - r0)*ne00);
            }
            turned = i_r;
        }

        for (int64_t c = c0; c < c1; ) {
            const int     nc = c1 - c >= NC ? NC : 1;
            const float * y[NC];
            float       * z[NC];
            for (int j = 0; j < nc; ++j) {
                const int64_t i1 = (c + j) % ne11;
                const int64_t i2 = (c + j) / ne11 % ne12;
                const int64_t i3 = (c + j) / ne11 / ne12;
                y[j] = (const float *) ((const char *) src1->data + i1*nb11 + i2*nb12 + i3*nb13);
                z[j] = (float *) ((char *) dst->data + i1*nb1 + i2*nb2 + i3*nb3) + r0;
            }
            for (int64_t r = r0; r < r1; r += PANEL) {
                const int64_t n = std::min(PANEL, r1 - r);
                if (nc == NC) {
                    short_panel<NV, NC>(a + (r - r0)*ne00, PANEL, n, ne00, y, z);
                } else {
                    short_panel<NV, 1>(a + (r - r0)*ne00, PANEL, n, ne00, y, z);
                }
                for (int j = 0; j < nc; ++j) {
                    z[j] += n;
                }
            }
            c += nc;
        }
    }
    return true;
}
