#include "conv-step.h"

#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "vec.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

// SSM_CONV's sums have the bits of fused multiply-adds in these builds. The others compute the nodes one by one.
#if defined(__AVX512F__)
#define CONV_STEP_EPR 16
typedef __m512 conv_vec;
static inline conv_vec conv_zero() { return _mm512_setzero_ps(); }
static inline conv_vec conv_load(const float * p) { return _mm512_loadu_ps(p); }
static inline void     conv_store(float * p, conv_vec v) { _mm512_storeu_ps(p, v); }
static inline conv_vec conv_madd(conv_vec sum, conv_vec a, conv_vec b) { return _mm512_fmadd_ps(a, b, sum); }
#elif defined(__AVX2__) && defined(__FMA__)
#define CONV_STEP_EPR 8
typedef __m256 conv_vec;
static inline conv_vec conv_zero() { return _mm256_setzero_ps(); }
static inline conv_vec conv_load(const float * p) { return _mm256_loadu_ps(p); }
static inline void     conv_store(float * p, conv_vec v) { _mm256_storeu_ps(p, v); }
static inline conv_vec conv_madd(conv_vec sum, conv_vec a, conv_vec b) { return _mm256_fmadd_ps(a, b, sum); }
#elif defined(__ARM_NEON) && defined(__aarch64__)
#define CONV_STEP_EPR 4
typedef float32x4_t conv_vec;
static inline conv_vec conv_zero() { return vdupq_n_f32(0.0f); }
static inline conv_vec conv_load(const float * p) { return vld1q_f32(p); }
static inline void     conv_store(float * p, conv_vec v) { vst1q_f32(p, v); }
static inline conv_vec conv_madd(conv_vec sum, conv_vec a, conv_vec b) { return vfmaq_f32(sum, a, b); }
#endif

#if defined(CONV_STEP_EPR)

static constexpr int     MAX_TAPS   = 4;
static constexpr int     TILE       = 4;    // tokens side by side
static constexpr int64_t BLOCK      = 1024; // channels whose tokens are worked off together
static constexpr int64_t UNIT       = 16;   // a thread's channels start at a multiple of it: whole vectors in every build
static constexpr int64_t MIN_TOKENS = 8;    // with fewer, or in smaller chunks, the nodes one by one may be as fast
static constexpr int     MAX_NODES  = 64;   // nodes after the CONCAT among which its SSM_CONV is looked for

static inline const float * at(const float * p, const size_t bytes) { return (const float *) ((const char *) p + bytes); }
static inline float       * at(float * p, const size_t bytes)       { return (float *) ((char *) p + bytes); }

//
// the sums
//
// A thread takes a range of the channels and goes through the tokens from the last one to the first. An output may lie where the
// input of its own token lay then: the outputs still to come need earlier tokens only. No thread writes what another one reads.
//
// An output that lies on the inputs of other tokens is computed in chunks of tokens, and the threads meet after each: see
// output_fits().
//

// one sequence; distances in bytes
struct conv_args {
    const float * cat;    // {taps - 1 + n_t, channels}: the first taps - 1 columns
    size_t        cat_nb; // to the next channel
    const float * x;      // {channels, n_t}
    size_t        x_nb;   // to the next token
    const float * w;      // {taps, channels}
    size_t        w_nb;   // to the next channel
    float       * y;      // {channels, n_t}: x itself with the same distance of the tokens, or apart from all that is read
    size_t        y_nb;   // to the next token
    bool          silu;
};

// The terms of row R of the inputs in the sums of T tokens: tap R - J of sum J. Written out by templates: with loops some
// compilers keep the sums in memory.
template <int NC, int T, int R, int J>
static inline void conv_terms(conv_vec * sum, const conv_vec v, const conv_vec * tap) {
    if constexpr (J < T) {
        if constexpr (R >= J && R - J < NC) {
            sum[J] = conv_madd(sum[J], v, tap[R - J]);
        }
        conv_terms<NC, T, R, J + 1>(sum, v, tap);
    }
}

// a row after the other: each of the sums takes its taps in order
template <int NC, int T, int R>
static inline void conv_rows(conv_vec * sum, const float * const * x, const int64_t c, const conv_vec * tap) {
    if constexpr (R < NC - 1 + T) {
        conv_terms<NC, T, R, 0>(sum, conv_load(x[R] + c), tap);
        conv_rows<NC, T, R + 1>(sum, x, c, tap);
    }
}

// T tokens of n channels: y[j] = the sum over the taps k of x[j + k]*w[k]. x has NC - 1 + T rows, the oldest first.
template <int NC, int T>
static void conv_tile(const int64_t n, const float * const * x, const float * const * w, float * const * y) {
    int64_t c = 0;
    for (; c + CONV_STEP_EPR <= n; c += CONV_STEP_EPR) {
        conv_vec tap[NC];
        for (int k = 0; k < NC; ++k) {
            tap[k] = conv_load(w[k] + c);
        }
        conv_vec sum[T];
        for (int j = 0; j < T; ++j) {
            sum[j] = conv_zero();
        }
        conv_rows<NC, T, 0>(sum, x, c, tap);
        for (int j = 0; j < T; ++j) {
            conv_store(y[j] + c, sum[j]);
        }
    }
    for (; c < n; ++c) {
        float sum[T];
        for (int j = 0; j < T; ++j) {
            sum[j] = 0.0f;
            for (int k = 0; k < NC; ++k) {
                sum[j] = fmaf(x[j + k][c], w[k][c], sum[j]);
            }
        }
        for (int j = 0; j < T; ++j) {
            y[j][c] = sum[j];
        }
    }
}

// n channels from c0 on, at most a block, of the tokens t0 .. t1
template <int NC>
static void conv_channels(const conv_args & a, const int64_t c0, const int64_t n, const int64_t t0, const int64_t t1) {
    // the taps and the state of these channels turned round: a row a tap, a row a token before the first
    alignas(64) float taps[NC][BLOCK];
    alignas(64) float past[NC - 1][BLOCK];
    for (int64_t c = 0; c < n; ++c) {
        const float * w = at(a.w, (c0 + c)*a.w_nb);
        for (int k = 0; k < NC; ++k) {
            taps[k][c] = w[k];
        }
    }
    for (int64_t c = 0; c < n && t0 < NC - 1; ++c) {
        const float * h = at(a.cat, (c0 + c)*a.cat_nb);
        for (int k = 0; k < NC - 1; ++k) {
            past[k][c] = h[k];
        }
    }
    const float * w[NC];
    for (int k = 0; k < NC; ++k) {
        w[k] = taps[k];
    }

    for (int64_t t = t1; t > t0; ) {
        const int nt = (int) std::min<int64_t>(TILE, t - t0);
        t -= nt;
        // the inputs of the tokens t - (NC - 1) to t + nt - 1
        const float * x[NC - 1 + TILE];
        float       * y[TILE];
        for (int r = 0; r < NC - 1 + nt; ++r) {
            const int64_t i = t - (NC - 1) + r;
            x[r] = i < 0 ? past[i + NC - 1] : at(a.x, i*a.x_nb) + c0;
        }
        for (int j = 0; j < nt; ++j) {
            y[j] = at(a.y, (t + j)*a.y_nb) + c0;
        }
        if (nt == TILE) {
            conv_tile<NC, TILE>(n, x, w, y);
        } else {
            for (int j = nt - 1; j >= 0; --j) {
                conv_tile<NC, 1>(n, x + j, w, y + j);
            }
        }
        if (a.silu) {
            for (int j = 0; j < nt; ++j) {
                ggml_vec_silu_f32((int) n, y[j], y[j]);
            }
        }
    }
}

// the channels c0 .. c1 of thread ith of nth
static void conv_share(const int64_t n_ch, const int ith, const int nth, int64_t & c0, int64_t & c1) {
    const int64_t n_unit = (n_ch + UNIT - 1)/UNIT;
    // (rounded up: a single unit is the first thread's, as ggml_cpu_first_thread_alone says of a CONCAT of one row)
    c0 = std::min(n_ch, (n_unit*ith       + nth - 1)/nth*UNIT);
    c1 = std::min(n_ch, (n_unit*(ith + 1) + nth - 1)/nth*UNIT);
}

//
// the step in a graph
//

struct conv_step {
    const ggml_tensor * cat;
    const ggml_tensor * conv;
    float *             y;       // where the output goes: the place of conv or, if the step has the SILU too, of that
    int                 i_conv;  // the node conv
    int                 n_more;  // nodes behind conv that need nothing more: those up to the SILU, or one without work
    bool                silu;
    int64_t             chunk;   // tokens (of all sequences, one after the other) that the threads compute before they meet
    bool                up;      // the first chunk first, else the last one
};

static bool overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * pa = (const char *) a->data;
    const char * pb = (const char *) b->data;
    return pa < pb + ggml_nbytes(b) && pb < pa + ggml_nbytes(a);
}

static bool is_computed(const ggml_tensor * t) {
    return (t->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
}

// whether there is nothing to do for node i of the graph
static bool is_idle(const ggml_cgraph * cgraph, const int i) {
    return i < cgraph->n_nodes && (ggml_op_is_empty(cgraph->nodes[i]->op) || !is_computed(cgraph->nodes[i]));
}

// whether a view of cat has nothing but elements of its last n columns
static bool in_last_columns(const ggml_tensor * view, const ggml_tensor * cat, const int64_t n) {
    if (view->type != cat->type || view->nb[0] != cat->nb[0]) {
        return false;
    }
    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
        if (view->ne[d] != 1 && view->nb[d] % cat->nb[1] != 0) {
            return false;
        }
    }
    const int64_t first = (int64_t) (view->view_offs % cat->nb[1]/cat->nb[0]);
    return first >= cat->ne[0] - n && first + view->ne[0] <= cat->ne[0];
}

// whether the output may go to the place of y, conv or the SILU of it, while x, the state in cat and w are read, and in which chunks
static bool output_fits(conv_step & s, const ggml_tensor * y) {
    const ggml_tensor * x = s.cat->src[1];
    if (!ggml_is_contiguous(y) || overlap(y, s.cat) || overlap(y, s.conv->src[1])) {
        return false;
    }
    s.y     = (float *) y->data;
    s.chunk = s.conv->ne[1]*s.conv->ne[2];
    s.up    = false;
    // (the outputs of all tokens lie one after the other)
    const int64_t row  = s.conv->nb[1];
    const bool    same = (int64_t) x->nb[0] == row && (x->ne[2] == 1 || x->nb[2] == s.conv->nb[2]);
    if (!overlap(y, x) || (y->data == x->data && same)) {
        return true;
    }

    // The memory of x is free after the CONCAT, and what is free next to it joins it: y may begin some tokens before x, or after
    // it. With d whole tokens between them the output of token t lies on the inputs of t - d - 1 and t - d in the first case, on
    // those of t + d and t + d + 1 in the second. The outputs of a chunk that is short enough are on no input that the chunk
    // reads. They are on none that is still to be read if the first tokens come first in the one case, the last in the other.
    if (!same) {
        return false;
    }
    const int64_t diff = (const char *) y->data - (const char *) x->data;
    s.up    = diff < 0;
    s.chunk = s.up ? -diff/row - s.cat->src[0]->ne[0] : diff/row;
    s.chunk -= s.chunk % TILE;
    return s.chunk >= MIN_TOKENS;
}

// the step that the CONCAT at node i begins
static bool find_step(const ggml_cgraph * cgraph, const int i, conv_step & s) {
    const ggml_tensor * cat = cgraph->nodes[i];
    if (cat->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cat, 0) != 0 || cat->view_src || (cat->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        !is_computed(cat) || !is_idle(cgraph, i + 1)) {
        return false;
    }
    const ggml_tensor * state = cat->src[0];
    const ggml_tensor * x     = cat->src[1]; // {n_t, channels, sequences}, the channels of a token side by side
    const int64_t       n     = state->ne[0];
    if (n < 1 || n > MAX_TAPS - 1 || x->ne[0] < MIN_TOKENS || cat->ne[3] != 1 ||
        cat->type != GGML_TYPE_F32 || state->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 ||
        cat->nb[0] != sizeof(float) || state->nb[0] != sizeof(float) || x->nb[1] != sizeof(float)) {
        return false;
    }

    // Nobody but SSM_CONV may read the columns that are not written, and x has to stay as it is until then: its memory may be
    // free for another node after the CONCAT.
    int       n_use  = ggml_node_get_use_count(cgraph, i);
    int       n_seen = 0;
    int       j      = i + 1;
    const int end    = std::min(cgraph->n_nodes, i + 1 + MAX_NODES);
    for (; j < end; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        bool reads_cat = false;
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            const ggml_tensor * src = node->src[k];
            reads_cat = reads_cat || src == cat;
            n_seen += src && (src == cat || src->view_src == cat);
        }
        if (node->op == GGML_OP_SSM_CONV && node->src[0] == cat) {
            break;
        }
        if (node->view_src == cat) {
            if (!ggml_op_is_empty(node->op) || !in_last_columns(node, cat, n)) {
                return false;
            }
            n_use += ggml_node_get_use_count(cgraph, j);
        } else if (reads_cat || (!ggml_op_is_empty(node->op) && overlap(node, x))) {
            return false;
        }
    }
    if (j == end || n_seen != n_use) {
        return false;
    }

    const ggml_tensor * conv = cgraph->nodes[j];
    const ggml_tensor * w    = conv->src[1];
    if (!is_computed(conv) || w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) || w->ne[0] != n + 1) {
        return false;
    }

    s.cat    = cat;
    s.conv   = conv;
    s.i_conv = j;

    // the SILU of conv, or of a RESHAPE of it, if nobody else reads what is between
    if (ggml_node_has_n_uses(cgraph, j, 1)) {
        const ggml_tensor * sum = conv;
        int                 i1  = j + 1;
        if (i1 < cgraph->n_nodes && cgraph->nodes[i1]->op == GGML_OP_RESHAPE && cgraph->nodes[i1]->src[0] == conv &&
            !(cgraph->nodes[i1]->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(cgraph, i1) == 1) {
            sum = cgraph->nodes[i1++];
        }
        const ggml_tensor * y = i1 < cgraph->n_nodes ? cgraph->nodes[i1] : nullptr;
        if (y && y->op == GGML_OP_UNARY && ggml_get_unary_op(y) == GGML_UNARY_OP_SILU && y->src[0] == sum && is_computed(y) && output_fits(s, y)) {
            s.n_more = i1 - j;
            s.silu   = true;
            return true;
        }
    }
    s.n_more = 1;
    s.silu   = false;
    return is_idle(cgraph, j + 1) && output_fits(s, conv);
}

// in the place of the CONCAT: the columns that the rest of the step and the views read
static void forward_concat(const ggml_compute_params * params, const conv_step & s) {
    const ggml_tensor * cat   = s.cat;
    const ggml_tensor * state = cat->src[0];
    const ggml_tensor * x     = cat->src[1];
    const int64_t       n     = state->ne[0];
    const int64_t       n_t   = x->ne[0]; // (more than n)

    int64_t c0, c1;
    conv_share(cat->ne[1], params->ith, params->nth, c0, c1);
    for (int64_t q = 0; q < cat->ne[2]; ++q) {
        for (int64_t c = c0; c < c1; ++c) {
            const float * h = at((const float *) state->data, q*state->nb[2] + c*state->nb[1]);
            const float * v = at((const float *) x->data,     q*x->nb[2]     + c*x->nb[1]);
            float       * d = at((float *) cat->data,         q*cat->nb[2]   + c*cat->nb[1]);
            for (int64_t k = 0; k < n; ++k) {
                d[k] = h[k];
            }
            for (int64_t t = n_t - n; t < n_t; ++t) {
                d[n + t] = *at(v, t*x->nb[0]);
            }
        }
    }
}

// the tokens t0 .. t1 of sequence q, the channels c0 .. c1
static void conv_tokens(const conv_step & s, const int64_t q, const int64_t t0, const int64_t t1, const int64_t c0, const int64_t c1) {
    const ggml_tensor * cat = s.cat;
    const ggml_tensor * x   = cat->src[1];
    const ggml_tensor * w   = s.conv->src[1];

    const conv_args a = {
        /*.cat    =*/ at((const float *) cat->data, q*cat->nb[2]),
        /*.cat_nb =*/ cat->nb[1],
        /*.x      =*/ at((const float *) x->data, q*x->nb[2]),
        /*.x_nb   =*/ x->nb[0],
        /*.w      =*/ (const float *) w->data,
        /*.w_nb   =*/ w->nb[1],
        /*.y      =*/ at(s.y, q*s.conv->nb[2]),
        /*.y_nb   =*/ s.conv->nb[1],
        /*.silu   =*/ s.silu,
    };
    for (int64_t c = c0; c < c1; c += BLOCK) {
        const int64_t n = std::min(BLOCK, c1 - c);
        switch (w->ne[0]) {
            case 2: conv_channels<2>(a, c, n, t0, t1); break;
            case 3: conv_channels<3>(a, c, n, t0, t1); break;
            case 4: conv_channels<4>(a, c, n, t0, t1); break;
            default: GGML_ABORT("fatal error");
        }
    }
}

// in the place of SSM_CONV and of the other nodes of the step
static void forward_conv(const ggml_compute_params * params, const conv_step & s) {
    const int64_t n_t   = s.conv->ne[1];
    const int64_t n_all = s.conv->ne[2]*n_t;

    int64_t c0, c1;
    conv_share(s.cat->ne[1], params->ith, params->nth, c0, c1);
    for (int64_t done = 0; done < n_all; done += s.chunk) {
        if (done > 0) {
            ggml_barrier(params->threadpool);
        }
        const int64_t first = s.up ? done : std::max<int64_t>(0, n_all - done - s.chunk);
        const int64_t last  = s.up ? std::min(n_all, done + s.chunk) : n_all - done;
        for (int64_t q = first/n_t; q*n_t < last; ++q) {
            conv_tokens(s, q, std::max<int64_t>(0, first - q*n_t), std::min(n_t, last - q*n_t), c0, c1);
        }
    }
}

int ggml_compute_forward_conv_step(const ggml_compute_params * params, const ggml_cgraph * cgraph, const int node_n) {
    const ggml_tensor * node = cgraph->nodes[node_n];
    conv_step s;
    if (node->op == GGML_OP_CONCAT) {
        if (!find_step(cgraph, node_n, s)) {
            return 0;
        }
        forward_concat(params, s);
        return 1;
    }
    if (node->op == GGML_OP_SSM_CONV && node->ne[1] >= MIN_TOKENS) {
        for (int i = node_n - 1; i >= 0 && i >= node_n - MAX_NODES; --i) {
            if (cgraph->nodes[i] == node->src[0]) {
                if (!find_step(cgraph, i, s) || s.i_conv != node_n) {
                    return 0;
                }
                forward_conv(params, s);
                return s.n_more;
            }
        }
    }
    return 0;
}

#else

int ggml_compute_forward_conv_step(const ggml_compute_params * params, const ggml_cgraph * cgraph, const int node_n) {
    GGML_UNUSED(params);
    GGML_UNUSED(cgraph);
    GGML_UNUSED(node_n);
    return 0;
}

#endif // CONV_STEP_EPR
