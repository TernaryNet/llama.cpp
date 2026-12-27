// GGML_OP_SHORT_CONV: Inkling's convolve() in one kernel, plus the layer residual that follows two of its uses.
//
// It replaces this CUDA node chain (src/models/inkling2.cpp convolve(), and the residual ggml_add at its call sites),
// for every channel c and token t of sequence s, n_conv = 4, xx = concat(past, x) along time:
//
//   CONCAT     xx[c, k] = k < 3 ? past[k, c, s] : x[c, s*nst + k - 3]      concat (a copy)
//   CPY        new state = xx[c, nst .. nst+2]                              cpy (a copy; the builder keeps this one)
//   SSM_CONV   y = sum_j xx[c, t+j]*w[j, c] (+ b = 0)                       ssm_conv_f32 / ssm_conv_long_token_f32
//   taps, for lag = 0..3 (full-attention K and V only):
//     CONT       win = xx[c, t + 3 - lag]                                   cont (a copy)
//     MUL        m   = win * tap[lag, c/(C/H), t]                           binbcast op_mul
//     ADD        y   = y + m                                                binbcast op_add
//   ADD        v = x[c, t] + y                                              binbcast op_add
//   SCALE      v = scale*v + 0                                              scale_f32 (scale*x + bias)
//   ADD        v = r[c, t] + v                                              binbcast op_add   (only with a residual)
//
// Bit for bit with that chain under the tree's -use_fast_math, because:
//   - the conv dot product is the ssm_conv kernels' own code, `sumf += x*w` over j = 0..3 then `sumf += b` with b a
//     runtime 0.0f (bias pointer null), so nvcc contracts it the same way (checked on the SASS);
//   - every later former node boundary is pinned: the tap product and add are __fmul_rn / __fadd_rn (else they would
//     contract into one FFMA), the conv residual add is __fadd_rn, the SCALE node is one __fmaf_rn(scale, v, 0.0f) as
//     scale_f32 compiles, and the layer residual add is __fadd_rn (else it would contract with the scale multiply);
//   - there is no cross-thread reduction: one thread owns one channel and walks its tokens in order.
//
// Thread mapping: 128 threads per block, one channel per thread; grid (n_seqs, ceil(C/128), ceil(nst/32)); a thread
// walks up to 32 tokens of one sequence with the 4-column window in registers (the layout of ssm_conv_f32 /
// ssm_conv_long_token_f32, without the concat buffer). The z == 0 blocks also write the new state.
//
// Output: dst [C, T + 3*n_seqs] f32: the first C*T values are the result [C, T], then the new state
// [3, C, n_seqs] (time fastest, the conv-state cache's layout), as ggml_ssm_scan returns y then the state.
// The taps are read as ggml_short_conv defines them: tap[l, h] of token t at element h*n_conv + l of the token's row.

#include "common-launch.cuh"
#include "short-conv.cuh"

#include <climits>
#include <cstdio>
#include <cstdlib>

template <int d_conv, bool has_taps, bool has_res>
static __global__ void short_conv_f32(
        const char * past, const char * x, const char * w, const float * bias,
        const char * taps, const char * res, float * dst,
        const int C, const int nst, const int split_n_t,
        const int64_t past_nb1, const int64_t past_nb2, const int64_t x_nb1, const int64_t w_nb1,
        const int64_t taps_nb0, const int64_t taps_nb1, const int64_t taps_nb2, const int ch_per_head,
        const int64_t res_nb1, const float scale, const float scale_bias, float * state_dst, const int64_t state_nb1,
        float * snap_dst, const int32_t * snap_ids, const int snap_kw,
        const int64_t snap_nb1, const int64_t snap_nb2, const int64_t snap_nb3) {
    ggml_cuda_pdl_lc();
    const int s  = blockIdx.x;
    const int c  = blockIdx.y*blockDim.x + threadIdx.x;
    const int t0 = blockIdx.z*split_n_t;

    // no __syncthreads below: threads past the last channel may leave
    if (c >= C) {
        return;
    }
    const int t1 = min(t0 + split_n_t, nst);

    const float * p_c = (const float *) (past + c*past_nb1 + s*past_nb2);
    const char  * x_s = x + (int64_t) s*nst*x_nb1;

    // column k of concat(past, x) for channel c of sequence s: the former CONCAT node, read in place
    auto xx = [&](const int k) -> float {
        return k < d_conv - 1 ? p_c[k] : ((const float *) (x_s + (int64_t) (k - (d_conv - 1))*x_nb1))[c];
    };

    ggml_cuda_pdl_sync();

    float wv[d_conv];
#pragma unroll
    for (int j = 0; j < d_conv; ++j) {
        wv[j] = ((const float *) (w + c*w_nb1))[j];
    }

    // ssm_conv's bias term: null here, so b is a runtime 0.0f as in the old kernel
    const float b = bias != nullptr ? bias[c] : 0.0f;

    float xw[d_conv];
#pragma unroll
    for (int j = 0; j < d_conv - 1; ++j) {
        xw[j] = xx(t0 + j);
    }

    const int h = has_taps ? c / ch_per_head : 0;

    for (int t = t0; t < t1; ++t) {
        xw[d_conv - 1] = xx(t + d_conv - 1);

        // ---- the former SSM_CONV node: ssm_conv_f32's own expressions ----
        float sumf = 0.0f;
#pragma unroll
        for (int j = 0; j < d_conv; ++j) {
            sumf += xw[j] * wv[j];
        }
        sumf += b;

        const int64_t tok = (int64_t) s*nst + t;

        // ---- the former taps: CONT (a copy), MUL, ADD per lag, in lag order ----
        float y = sumf;
        if (has_taps) {
            const char * tp = taps + h*taps_nb1 + tok*taps_nb2;
#pragma unroll
            for (int lag = 0; lag < d_conv; ++lag) {
                const float tap = *(const float *) (tp + lag*taps_nb0);
                y = __fadd_rn(y, __fmul_rn(xw[d_conv - 1 - lag], tap));
            }
        }

        // ---- the former ADD (cur + out), SCALE and residual ADD nodes ----
        float v = __fadd_rn(xw[d_conv - 1], y);
        v = __fmaf_rn(scale, v, scale_bias);
        if (has_res) {
            v = __fadd_rn(((const float *) (res + tok*res_nb1))[c], v);
        }
        dst[tok*C + c] = v;

#pragma unroll
        for (int j = 0; j < d_conv - 1; ++j) {
            xw[j] = xw[j + 1];
        }
    }

    // ---- the new state (the former CPY's source): the last d_conv - 1 columns of concat(past, x) ----
    if (blockIdx.z == 0) {
        float * st = dst + (int64_t) C*nst*gridDim.x + ((int64_t) s*C + c)*(d_conv - 1);
#pragma unroll
        for (int j = 0; j < d_conv - 1; ++j) {
            st[j] = xx(nst + j);
        }
        // and the state store's copy into the cache row of sequence s, when fused. The row may be the past itself: only this
        // thread reads the channel's values there (the blocks z > 0 read x alone), and it has read the last of them above
        if (state_dst) {
            float * sc = state_dst + s*state_nb1 + (int64_t) c*(d_conv - 1);
#pragma unroll
            for (int j = 0; j < d_conv - 1; ++j) {
                sc[j] = st[j];
            }
        }
        // and the rollback snapshots, when fused: window wdw is columns nst - (snap_kw - 1) + wdw .. + d_conv - 2 of
        // concat(past, x) (the former CONCAT, read in place) and goes to rollback slot snap_ids[wdw] (the former
        // SET_ROWS): the state after the last, the last but one, ... token of the ubatch
        if (snap_dst) {
            for (int wdw = 0; wdw < snap_kw; ++wdw) {
                float * sd = snap_dst + (int64_t) snap_ids[wdw]*snap_nb1 + (int64_t) c*snap_nb2 + (int64_t) s*snap_nb3;
#pragma unroll
                for (int j = 0; j < d_conv - 1; ++j) {
                    sd[j] = xx(nst - (snap_kw - 1) + wdw + j);
                }
            }
        }
    }
}

struct short_conv_args {
    const char * past; const char * x; const char * w; const char * taps; const char * res; float * dst;
    int C, nst, n_seqs, d_conv, ch_per_head;
    int64_t past_nb1, past_nb2, x_nb1, w_nb1, taps_nb0, taps_nb1, taps_nb2, res_nb1;
    float scale;
    float * state_dst; int64_t state_nb1; // the fused state store: the cache rows, the row stride in floats
    // the fused rollback snapshots: the slots view, the slot of each window, the windows, the slot / channel / sequence
    // strides in floats
    float * snap_dst; const int32_t * snap_ids; int snap_kw; int64_t snap_nb1, snap_nb2, snap_nb3;
};

template <int d_conv>
static void short_conv_f32_cuda(const short_conv_args & a, cudaStream_t stream) {
    const int threads   = 128;
    const int split_n_t = 32;

    const dim3 blocks(a.n_seqs, (a.C + threads - 1)/threads, (a.nst + split_n_t - 1)/split_n_t);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, dim3(threads, 1, 1), 0, stream);

    static const bool debug = getenv("GGML_CUDA_FUSE_DEBUG") != nullptr;
    if (debug) {
        fprintf(stderr, "%s: C = %d, nst = %d, n_seqs = %d, taps = %d, res = %d, grid = (%u, %u, %u)\n", __func__,
                a.C, a.nst, a.n_seqs, a.taps != nullptr, a.res != nullptr, blocks.x, blocks.y, blocks.z);
    }

    // the SCALE node's bias, 0, as a runtime value like scale_f32's parameter
    const float scale_bias = 0.0f;
    const float * bias = nullptr;

#define SHORT_CONV_LAUNCH(TAPS, RES) \
    ggml_cuda_kernel_launch(short_conv_f32<d_conv, TAPS, RES>, launch_params, a.past, a.x, a.w, bias, a.taps, a.res, a.dst, \
            a.C, a.nst, split_n_t, a.past_nb1, a.past_nb2, a.x_nb1, a.w_nb1, a.taps_nb0, a.taps_nb1, a.taps_nb2, \
            a.ch_per_head, a.res_nb1, a.scale, scale_bias, a.state_dst, a.state_nb1, \
            a.snap_dst, a.snap_ids, a.snap_kw, a.snap_nb1, a.snap_nb2, a.snap_nb3)

    if (a.taps && a.res) {
        SHORT_CONV_LAUNCH(true, true);
    } else if (a.taps) {
        SHORT_CONV_LAUNCH(true, false);
    } else if (a.res) {
        SHORT_CONV_LAUNCH(false, true);
    } else {
        SHORT_CONV_LAUNCH(false, false);
    }
#undef SHORT_CONV_LAUNCH
}

// ---------------------------------------------------------------------------------------------------------------------
// DEFINITION BINDING: the only part that depends on the op definition (src slots, op_params layout, output layout).
//   src[0] = past     [n_conv - 1, C, n_seqs] f32, a view of the conv state (any strides, nb0 == 4)
//   src[1] = x        [C, T] f32, T = n_seq_tokens*n_seqs, rows contiguous
//   src[2] = w        [n_conv, C] f32
//   src[3] = taps     nullable [n_conv*H, T] f32 (nb[0] == 4, any row stride): tap[l, h] of token t at element
//                     h*n_conv + l of row t; H divides C (Inkling: the conv_proj matmul output, H = 8)
//   src[4] = residual nullable [C, T] f32 (nb[0] == 4, any row stride)
//   op_params (f32): [0] scale
//   dst = [C, T + (n_conv - 1)*n_seqs] f32 contiguous: y, then the new state [n_conv - 1, C, n_seqs]
// (ggml.h, ggml_short_conv)

static void ggml_cuda_op_short_conv_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * state_store,
        const ggml_tensor * snapshots);

void ggml_cuda_op_short_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * state_store) {
    ggml_cuda_op_short_conv_impl(ctx, dst, state_store, nullptr);
}

void ggml_cuda_op_short_conv_snapshots(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * set_rows) {
    ggml_cuda_op_short_conv_impl(ctx, dst, nullptr, set_rows);
}

static void ggml_cuda_op_short_conv_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * state_store,
        const ggml_tensor * snapshots) {
    GGML_ASSERT(ggml_cuda_short_conv_supported(dst));
    GGML_ASSERT(state_store == nullptr || ggml_cuda_short_conv_state_store_matches(dst, state_store));

    const ggml_tensor * past = dst->src[0];
    const ggml_tensor * x    = dst->src[1];
    const ggml_tensor * w    = dst->src[2];
    const ggml_tensor * taps = dst->src[3];
    const ggml_tensor * res  = dst->src[4];

    short_conv_args a = {};
    a.past     = (const char *) past->data;
    a.x        = (const char *) x->data;
    a.w        = (const char *) w->data;
    a.taps     = taps ? (const char *) taps->data : nullptr;
    a.res      = res  ? (const char *) res->data  : nullptr;
    a.dst      = (float *) dst->data;
    a.d_conv   = (int) w->ne[0];
    a.C        = (int) x->ne[0];
    a.n_seqs   = (int) past->ne[2];
    a.nst      = (int) (x->ne[1] / past->ne[2]);
    a.past_nb1 = past->nb[1];
    a.past_nb2 = past->nb[2];
    a.x_nb1    = x->nb[1];
    a.w_nb1    = w->nb[1];
    if (taps) {
        // tap[l, h] of token t at element h*n_conv + l of row t
        const int64_t H = taps->ne[0] / a.d_conv;
        a.taps_nb0    = taps->nb[0];
        a.taps_nb1    = a.d_conv*taps->nb[0];
        a.taps_nb2    = taps->nb[1];
        a.ch_per_head = (int) (x->ne[0] / H);
    } else {
        a.ch_per_head = 1;
    }
    a.res_nb1  = res ? res->nb[1] : 0;
    a.scale    = ggml_get_op_params_f32(dst, 0);
    a.state_dst = state_store ? (float *) state_store->data : nullptr;
    a.state_nb1 = state_store ? (int64_t) (state_store->nb[1] / sizeof(float)) : 0;
    if (snapshots) {
        // the SET_ROWS: src[0] the windows [n_conv - 1, Kw, C, n_seqs], src[1] the slot of each window, its own data and
        // strides the slots view [n_conv - 1, K, C, n_seqs] of the cache
        a.snap_dst = (float *) snapshots->data;
        a.snap_ids = (const int32_t *) snapshots->src[1]->data;
        a.snap_kw  = (int) snapshots->src[0]->ne[1];
        a.snap_nb1 = (int64_t) (snapshots->nb[1] / sizeof(float));
        a.snap_nb2 = (int64_t) (snapshots->nb[2] / sizeof(float));
        a.snap_nb3 = (int64_t) (snapshots->nb[3] / sizeof(float));
    }

    switch (a.d_conv) {
        case 4: short_conv_f32_cuda<4>(a, ctx.stream()); break;
        default: GGML_ABORT("short_conv: n_conv %d not instantiated", a.d_conv);
    }
}

static bool short_conv_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

bool ggml_cuda_short_conv_state_store_matches(const ggml_tensor * dst, const ggml_tensor * cpy) {
    if (cpy == nullptr || cpy->op != GGML_OP_CPY || cpy->type != GGML_TYPE_F32 || (cpy->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    const ggml_tensor * src = cpy->src[0];
    const ggml_tensor * x   = dst->src[1];
    const ggml_tensor * w   = dst->src[2];
    if (src == nullptr || src->type != GGML_TYPE_F32 || src->view_src != dst || !ggml_is_contiguous(src)) {
        return false;
    }
    const int64_t n_conv = w->ne[0];
    const int64_t C      = x->ne[0];
    const int64_t n_seqs = dst->src[0]->ne[2];
    // the whole new state, [n_conv - 1, C, n_seqs] after the y part of dst, in its order
    if (src->view_offs != (size_t) ggml_row_size(GGML_TYPE_F32, C*x->ne[1]) || ggml_nelements(src) != (n_conv - 1)*C*n_seqs) {
        return false;
    }
    // copied in that order into the cache rows: [(n_conv - 1)*C, n_seqs] (a row per sequence, any row stride)
    if (cpy->ne[0] != (n_conv - 1)*C || cpy->ne[1] != n_seqs || cpy->ne[2] != 1 || cpy->ne[3] != 1 ||
            cpy->nb[0] != sizeof(float) || cpy->nb[1] % sizeof(float) != 0 || cpy->data == nullptr) {
        return false;
    }
    // the rows are the past itself, value for value (a thread reads its channel before it writes it), or apart from it: a
    // thread may not write what another one has yet to read
    const ggml_tensor * past = dst->src[0];
    const bool in_place = past->data == cpy->data && past->nb[1] == (size_t) (n_conv - 1)*sizeof(float) &&
        (n_seqs == 1 || past->nb[2] == cpy->nb[1]);
    return in_place || !short_conv_overlap(past, cpy);
}

bool ggml_cuda_short_conv_snapshots_match(const ggml_tensor * dst, const ggml_tensor * xc, const ggml_tensor * concat,
        const ggml_tensor * set_rows) {
    if (xc == nullptr || concat == nullptr || set_rows == nullptr || concat->op != GGML_OP_CONCAT || set_rows->op != GGML_OP_SET_ROWS ||
            concat->type != GGML_TYPE_F32 || set_rows->type != GGML_TYPE_F32 ||
            ((concat->flags | set_rows->flags) & GGML_TENSOR_FLAG_OUTPUT) || ggml_get_op_params_i32(concat, 0) != 0) {
        return false;
    }
    const ggml_tensor * past = dst->src[0];
    const ggml_tensor * x    = dst->src[1];
    const ggml_tensor * w    = dst->src[2];
    const int64_t n_conv = w->ne[0];
    const int64_t C      = x->ne[0];
    const int64_t n_seqs = past->ne[2];
    const int64_t nst    = x->ne[1] / n_seqs;

    // xc holds x's values contiguously: x itself, or its contiguous copy. The one row of one token can be a view of a row of a
    // stacked product, whose row stride says nothing
    const bool one_row = x->ne[1] == 1;
    if (xc->type != GGML_TYPE_F32 || xc->ne[0] != C || xc->ne[1] != x->ne[1] || xc->ne[2] != 1 || xc->ne[3] != 1 ||
            xc->nb[0] != sizeof(float) || (!one_row && xc->nb[1] != (size_t) C*sizeof(float)) || xc->data == nullptr) {
        return false;
    }
    if (xc != x && (xc->op != GGML_OP_CONT || xc->src[0] != x || (xc->flags & GGML_TENSOR_FLAG_OUTPUT))) {
        return false;
    }
    // the join: the op's own past, then xc as [nst, C, n_seqs] (its transposed reshape, a view)
    const ggml_tensor * xt = concat->src[1];
    if (concat->src[0] != past || xt == nullptr || xt->type != GGML_TYPE_F32 || xt->data == nullptr || xt->data != xc->data ||
            xt->ne[0] != nst || xt->ne[1] != C || xt->ne[2] != n_seqs || xt->ne[3] != 1 ||
            xt->nb[1] != sizeof(float) || (!one_row && (xt->nb[0] != xc->nb[1] || xt->nb[2] != (size_t) nst*xc->nb[1]))) {
        return false;
    }
    if (concat->ne[0] != n_conv - 1 + nst || concat->ne[1] != C || concat->ne[2] != n_seqs || concat->ne[3] != 1 ||
            !ggml_is_contiguous(concat)) {
        return false;
    }

    // the windows: Kw overlapping windows of n_conv - 1 columns of the join, one element apart, ending at its end
    const ggml_tensor * win = set_rows->src[0];
    const ggml_tensor * ids = set_rows->src[1];
    if (win == nullptr || ids == nullptr || win->view_src != concat || win->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
            ids->data == nullptr || set_rows->data == nullptr) {
        return false;
    }
    const int64_t Kw = win->ne[1];
    if (Kw < 1 || Kw > nst || win->ne[0] != n_conv - 1 || win->ne[2] != C || win->ne[3] != n_seqs ||
            win->nb[0] != sizeof(float) || win->nb[1] != sizeof(float) || win->nb[2] != concat->nb[1] || win->nb[3] != concat->nb[2] ||
            win->view_offs != (size_t) (nst - (Kw - 1))*sizeof(float)) {
        return false;
    }
    if (ids->ne[0] != Kw || ids->ne[1] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1 || !ggml_is_contiguous(ids)) {
        return false;
    }
    // the slots view of the cache: [n_conv - 1, K, C, n_seqs], any slot / channel / sequence stride, apart from the past (a
    // window is stored before the next one is read)
    return set_rows->ne[0] == n_conv - 1 && set_rows->ne[1] >= Kw && set_rows->ne[2] == C && set_rows->ne[3] == n_seqs &&
        set_rows->nb[0] == sizeof(float) && set_rows->nb[1] % sizeof(float) == 0 && set_rows->nb[2] % sizeof(float) == 0 &&
        set_rows->nb[3] % sizeof(float) == 0 && !short_conv_overlap(past, set_rows);
}

bool ggml_cuda_short_conv_supported(const ggml_tensor * op) {
    const ggml_tensor * past = op->src[0];
    const ggml_tensor * x    = op->src[1];
    const ggml_tensor * w    = op->src[2];
    const ggml_tensor * taps = op->src[3];
    const ggml_tensor * res  = op->src[4];

    if (past == nullptr || x == nullptr || w == nullptr) {
        return false;
    }
    if (op->type != GGML_TYPE_F32 || past->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t n_conv = w->ne[0];
    const int64_t C      = w->ne[1];
    const int64_t n_seqs = past->ne[2];
    if (n_conv != 4 || past->ne[0] != n_conv - 1 || past->ne[1] != C || past->ne[3] != 1 || n_seqs < 1) {
        return false;
    }
    if (x->ne[0] != C || x->ne[2] != 1 || x->ne[3] != 1 || x->ne[1] % n_seqs != 0 || C > INT_MAX) {
        return false;
    }
    if (past->nb[0] != sizeof(float) || x->nb[0] != sizeof(float) || !ggml_is_contiguous(w)) {
        return false;
    }
    if (taps && (taps->type != GGML_TYPE_F32 || taps->nb[0] != sizeof(float) || taps->ne[0] < n_conv ||
                 taps->ne[0] % n_conv != 0 || C % (taps->ne[0]/n_conv) != 0 || taps->ne[1] != x->ne[1] ||
                 taps->ne[2] != 1 || taps->ne[3] != 1)) {
        return false;
    }
    if (res && (res->type != GGML_TYPE_F32 || !ggml_are_same_shape(res, x) || res->nb[0] != sizeof(float))) {
        return false;
    }
    return ggml_is_contiguous(op) && op->ne[0] == C && op->ne[1] == x->ne[1] + (n_conv - 1)*n_seqs;
}
