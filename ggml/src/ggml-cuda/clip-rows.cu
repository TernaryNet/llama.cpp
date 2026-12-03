// GGML_OP_CLIP_ROWS: Inkling's clip() of Q, K and R, with the tau multiply of the full-attention layers folded in.
//
// It replaces this CUDA node chain (src/models/inkling2.cpp clip(), and the tau ggml_mul after it), one row of
// a = [m, rows, T, n3] at a time, with an optional broadcast scale c and an optional broadcast post factor p:
//
//   MUL        y_i = x_i * c_i                     binbcast op_mul          (only with a scale)
//   SQR        q_i = y_i * y_i                     unary op_sqr
//   SUM_ROWS   s   = sum_i q_i                     reduce_row_f32 + block_reduce, blockDim from sum_rows_f32_cuda
//   SQRT       n   = sqrtf(s)                      unary op_sqrt (fast-math sqrt)
//   SCALE      d   = 1.0f*n + eps                  scale_f32 (scale*x + bias)
//   FILL       th                                  fill_kernel
//   DIV        g   = th / d                        binbcast op_div (fast-math division)
//   CLAMP      f   = fminf(fmaxf(g, 0), 1)         op_clamp
//   MUL        o_i = y_i * f                       binbcast op_mul
//   MUL        o_i = o_i * p                       binbcast op_mul          (only with a post factor: tau)
//
// Bit for bit with that chain under the tree's -use_fast_math, because the kernel keeps:
//   - every former node boundary as a rounding point: the products are __fmul_rn, so the square cannot contract into
//     the sum (the only multiply feeding an add in the chain) and the scale multiply cannot merge with anything;
//   - the reduction tree of the SUM_ROWS node: the same strided 8-way per-thread accumulation as reduce_row_f32
//     (textually the same loop) and the same block_reduce, with the block size chosen exactly as sum_rows_f32_cuda
//     chooses it (512 threads when nrows / nsm < 2, else 32 below 1024 columns, else 128) -- the tree depends on it;
//   - the same expressions for the scalar tail: sqrtf, sb_scale*n + sb_bias (contracted to one FFMA as in scale_f32),
//     th / d, fminf(fmaxf(.)), all on runtime values as in the old kernels.
//
// Thread mapping: one block per row (as the SUM_ROWS node). Every thread recomputes y for its columns in the output
// pass; the block-wide sum is identical in every thread (block_reduce ends with a xor butterfly).

#include "clip-rows.cuh"

#include <climits>
#include <cstdio>
#include <cstdlib>

// a broadcast operand (scale or post factor), indexed like binbcast's src1: element [i0 % ne0, i1 % ne1, ...]
struct clip_rows_bcast {
    const char * data;
    int          ne0;
    int64_t      ne1, ne2, ne3;
    int64_t      nb1, nb2, nb3; // bytes; nb0 == sizeof(float)
};

template <bool has_scale, bool has_post>
static __global__ void clip_rows_f32(
        const char * x, float * dst, const int ncols,
        const int64_t ne1, const int64_t ne2,
        const int64_t nb1, const int64_t nb2, const int64_t nb3,
        const clip_rows_bcast scale, const clip_rows_bcast post,
        const float threshold, const float sb_scale, const float sb_bias, const float clamp_min, const float clamp_max) {
    ggml_cuda_pdl_lc();
    const int64_t row = blockIdx.x;
    const int     col = threadIdx.x;

    const int64_t i1 = row % ne1;
    const int64_t i2 = (row / ne1) % ne2;
    const int64_t i3 = row / (ne1*ne2);

    const float * xr = (const float *) (x + i1*nb1 + i2*nb2 + i3*nb3);
    const float * sr = has_scale ?
        (const float *) (scale.data + (i1 % scale.ne1)*scale.nb1 + (i2 % scale.ne2)*scale.nb2 + (i3 % scale.ne3)*scale.nb3) : nullptr;
    const float * pr = has_post ?
        (const float *) (post.data  + (i1 % post.ne1)*post.nb1   + (i2 % post.ne2)*post.nb2   + (i3 % post.ne3)*post.nb3)   : nullptr;

    // the former MUL node (x * scale): one rounding
    auto load_y = [&](const int i) -> float {
        return has_scale ? __fmul_rn(xr[i], sr[i % scale.ne0]) : xr[i];
    };

    // ---- the former SQR + SUM_ROWS nodes: reduce_row_f32 (reduce_rows.cuh) with the squares computed in place ----
    float     sum        = 0.0f;
    const int num_unroll = 8;
    float     temp[num_unroll];
    float     sum_temp[num_unroll] = { 0.0f };

    ggml_cuda_pdl_sync();
    for (int i = col; i < ncols;) {
        for (int j = 0; j < num_unroll; ++j) {
            if (i < ncols) {
                const float y = load_y(i);
                // the former SQR node: rounded on its own, never contracted into the sum below
                temp[j] = __fmul_rn(y, y);
            } else {
                temp[j] = 0;
            }
            i += blockDim.x;
        }
        for (int j = 0; j < num_unroll; ++j) {
            sum_temp[j] += temp[j];
        }
    }
    for (int j = 0; j < num_unroll; ++j) {
        sum += sum_temp[j];
    }

    // sum up partial sums
    __shared__ float shared_vals[32];
    sum = block_reduce<block_reduce_method::SUM>(sum, shared_vals);

    // ---- the scalar tail, one node at a time ----
    const float n = sqrtf(sum);                                    // SQRT    (op_sqrt)
    const float d = sb_scale * n + sb_bias;                        // SCALE   (scale_f32: scale*x + bias, 1 and eps)
    const float g = threshold / d;                                 // FILL, DIV (op_div)
    const float f = fminf(fmaxf(g, clamp_min), clamp_max);         // CLAMP   (op_clamp)

    // ---- the former MUL (y * factor) and MUL (* tau) nodes: two roundings ----
    float * dr = dst + row*ncols;
    for (int i = col; i < ncols; i += blockDim.x) {
        float o = __fmul_rn(load_y(i), f);
        if (has_post) {
            o = __fmul_rn(o, pr[i % post.ne0]);
        }
        dr[i] = o;
    }
}

// the block size of the SUM_ROWS node it replaces: sum_rows_f32_cuda (sumrows.cu) and the strided path of
// ggml_cuda_op_sum_rows pick it the same way, from the row count, the SM count and the row length (the tree depends on
// it). The 512-thread case is trimmed to the row length rounded up to a warp (at least
// 32): every thread that held an element still holds the same one, the warps cut held only zeros, and block_reduce
// adds the same partial sums in the same lanes (the dropped lanes were zeros, as its sentinel is), so the sum is the
// same bit for bit; a short row (Q: 128, R: 16 at decode) no longer runs 512 threads. GGML_CUDA_CLIP_ROWS_FULL_BLOCK=1:
// always 512
static int clip_rows_block_size(const int64_t nrows, const int ncols) {
    const int id  = ggml_cuda_get_device();
    const int nsm = ggml_cuda_info().devices[id].nsm;
    if (((int) nrows / nsm) < 2) {
        static const bool full_block = [] {
            const char * env = getenv("GGML_CUDA_CLIP_ROWS_FULL_BLOCK");
            return env && atoi(env) != 0;
        }();
        return full_block ? 512 : std::min(512, std::max(32, (ncols + 31)/32*32));
    }
    return ncols < 1024 ? 32 : 128;
}

static void clip_rows_f32_cuda(
        const char * x, float * dst, const int ncols, const int64_t ne1, const int64_t ne2, const int64_t ne3,
        const int64_t nb1, const int64_t nb2, const int64_t nb3,
        const clip_rows_bcast & scale, const clip_rows_bcast & post, const float threshold, const float eps,
        cudaStream_t stream) {
    const int64_t nrows = ne1*ne2*ne3;
    const int     block = clip_rows_block_size(nrows, ncols);

    static const bool debug = getenv("GGML_CUDA_FUSE_DEBUG") != nullptr;
    if (debug) {
        fprintf(stderr, "%s: ncols = %d, nrows = %lld, nsm = %d, block = %d, scale = %d, post = %d\n", __func__, ncols,
                (long long) nrows, ggml_cuda_info().devices[ggml_cuda_get_device()].nsm, block,
                scale.data != nullptr, post.data != nullptr);
    }

    const dim3 block_nums(nrows, 1, 1);
    const dim3 block_dims(block, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

    // the scale_bias(1, eps) and clamp(0, 1) constants of clip(), passed as runtime values like the old kernels' params
    const float sb_scale = 1.0f, clamp_min = 0.0f, clamp_max = 1.0f;

#define CLIP_ROWS_LAUNCH(S, P) \
    ggml_cuda_kernel_launch(clip_rows_f32<S, P>, launch_params, x, dst, ncols, ne1, ne2, nb1, nb2, nb3, scale, post, \
            threshold, sb_scale, eps, clamp_min, clamp_max)

    if (scale.data && post.data) {
        CLIP_ROWS_LAUNCH(true, true);
    } else if (scale.data) {
        CLIP_ROWS_LAUNCH(true, false);
    } else if (post.data) {
        CLIP_ROWS_LAUNCH(false, true);
    } else {
        CLIP_ROWS_LAUNCH(false, false);
    }
#undef CLIP_ROWS_LAUNCH
}

// ---------------------------------------------------------------------------------------------------------------------
// DEFINITION BINDING: the only part that depends on the op definition (src slots, op_params layout).
//   src[0] = a [m, rows, T, n3] f32, src[1] = scale (nullable, broadcast to a), src[2] = post (nullable, broadcast to a)
//   op_params (f32): [0] threshold, [1] eps
//   dst = f32, a's shape, contiguous
// This is the official definition of inkling-fuse-p1 (de6ee9d0f, ggml.h ggml_clip_rows; FUSE_SPEC.md section 4.1).

static clip_rows_bcast clip_rows_bcast_from(const ggml_tensor * t) {
    clip_rows_bcast b = { nullptr, 1, 1, 1, 1, 0, 0, 0 };
    if (t) {
        b.data = (const char *) t->data;
        b.ne0  = (int) t->ne[0];
        b.ne1  = t->ne[1];
        b.ne2  = t->ne[2];
        b.ne3  = t->ne[3];
        b.nb1  = t->nb[1];
        b.nb2  = t->nb[2];
        b.nb3  = t->nb[3];
    }
    return b;
}

void ggml_cuda_op_clip_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * a     = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * post  = dst->src[2];

    GGML_ASSERT(ggml_cuda_clip_rows_supported(dst));

    const float threshold = ggml_get_op_params_f32(dst, 0);
    const float eps       = ggml_get_op_params_f32(dst, 1);

    clip_rows_f32_cuda((const char *) a->data, (float *) dst->data, (int) a->ne[0], a->ne[1], a->ne[2], a->ne[3],
            a->nb[1], a->nb[2], a->nb[3], clip_rows_bcast_from(scale), clip_rows_bcast_from(post), threshold, eps,
            ctx.stream());
}

bool ggml_cuda_clip_rows_supported(const ggml_tensor * op) {
    const ggml_tensor * a     = op->src[0];
    const ggml_tensor * scale = op->src[1];
    const ggml_tensor * post  = op->src[2];

    auto ok_bcast = [&](const ggml_tensor * t) {
        return t == nullptr || (t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && ggml_can_repeat(t, a));
    };

    return a->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && a->nb[0] == sizeof(float) &&
        ggml_is_contiguous(op) && ggml_are_same_shape(op, a) && a->ne[0] <= INT_MAX &&
        ggml_nrows(a) <= INT_MAX && ok_bcast(scale) && ok_bcast(post);
}
