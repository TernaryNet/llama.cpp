#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "ssm-conv.cuh"
#include "unary.cuh"

// T: the type of the input and the result, the weights and the bias are F32
template <typename T, bool apply_silu, size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv(const T * src0_ptr, const float * src1_ptr,
                                const float * bias_ptr,
                                const int src0_nb0, const int src0_nb1, const int src0_nb2, const int src1_nb1,
                                T * dst_ptr, const int dst_nb0, const int dst_nb1, const int dst_nb2,
                                const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const T     * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const float * GGML_CUDA_RESTRICT src1 = src1_ptr;
    const float * GGML_CUDA_RESTRICT bias = bias_ptr;
    T           * GGML_CUDA_RESTRICT dst  = dst_ptr;
    GGML_UNUSED(src0_nb0);
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const T *     x_block = (const T *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    T *           y_block = (T *) ((char *) dst + bidx * dst_nb2 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(T);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(T);

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = ggml_cuda_cast<float>(x_block[tid * stride_x + j]);
            }
        } else {
            x[(i - 1) % d_conv] = ggml_cuda_cast<float>(x_block[tid * stride_x + i + d_conv - 1]);
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = ggml_cuda_cast<T>(apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf);
    }
}

template <typename T, bool apply_silu, size_t split_d_inner, size_t d_conv, int64_t split_n_t>
static __global__ void ssm_conv_long_token(const T * __restrict__ src0, const float * __restrict__ src1,
                                           const float * __restrict__ bias,
                                           const int src0_nb0, const int src0_nb1, const int src0_nb2,
                                           const int src1_nb1, T * __restrict__ dst, const int dst_nb0,
                                           const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int bidz = blockIdx.z;

    const T *     x_block = (const T *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1 +
                                         bidz * split_n_t * src0_nb0);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    T *           y_block =
        (T *) ((char *) dst + bidx * dst_nb2 + bidz * split_n_t * dst_nb1 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(T);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(T);

    const int64_t local_n_t = min(split_n_t, n_t - bidz * split_n_t);
    const int     n_cols    = d_conv - 1 + split_n_t;

    extern __shared__ float smem[];

    constexpr int load_cols   = d_conv - 1 + split_n_t;
    constexpr int total_elems = split_d_inner * load_cols;
    int row = tid / load_cols;
    int col = tid % load_cols;
#pragma unroll
    for (int idx = 0; idx < total_elems; idx += split_d_inner) {
        if (row < (int)split_d_inner) {
            smem[row * n_cols + col] = ggml_cuda_cast<float>(x_block[row * stride_x + col]);
        }

        col += split_d_inner;
        row += col / load_cols;
        col  = col % load_cols;
        if ((size_t) idx >= total_elems - tid - split_d_inner) {
            break;
        }
    }
    __syncthreads();

    // Load weights into registers (done once, small)
    float w[d_conv] = { 0.0f };
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    // Compute from shared memory
    for (int64_t i = 0; i < local_n_t; i++) {
        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += smem[tid * n_cols + i + j] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = ggml_cuda_cast<T>(apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf);
    }
}

// the arithmetic of ssm_conv<T, true, ...>, column k of [window | x] is read from where it is stored
// the window is rounded to T as the copy of the state to T does
static constexpr int64_t conv_state_seg = 64;

template <typename T, size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_state(const ggml_cuda_ssm_conv_state<T> args, const float * w_ptr, const int src1_nb1,
                                      T * dst, const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const int64_t t_begin = (int64_t) blockIdx.z * conv_state_seg;
    const int64_t t_end   = min(n_t, t_begin + conv_state_seg);
    if (t_begin >= n_t) {
        return;
    }

    const int64_t c = (int64_t) bidy * split_d_inner + tid;

    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(T);

    const float * w_block = w_ptr + bidy * split_d_inner * stride_w;
    T *           y_block = (T *) ((char *) dst + bidx * dst_nb2) + bidy * split_d_inner;
    const float * s_seq   = args.state + bidx * args.state_ss + c * args.state_sc;
    const T *     x_seq   = args.x + bidx * args.x_ss + c;

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    // only tile 0 reads window columns, and reads them before writing the state store
    float win[d_conv - 1];
    if (t_begin == 0) {
#pragma unroll
        for (size_t j = 0; j < d_conv - 1; j++) {
            const int64_t jc = args.cols ? args.cols[bidx * args.cols_ss + j] : j;
            win[j] = ggml_cuda_cast<float>(ggml_cuda_cast<T>(s_seq[jc * args.state_sj]));
        }
    }

    const auto col = [&](const int64_t k) -> float {
        return k < (int64_t) d_conv - 1 ? win[k] : ggml_cuda_cast<float>(x_seq[(k - ((int64_t) d_conv - 1)) * args.x_st]);
    };

    const float b = 0.0f;

    for (int64_t i = t_begin; i < t_end; i++) {
        float sumf = 0.0f;

        if (i == t_begin) {
            for (size_t j = 0; j < d_conv; j++) {
                x[(i + j) % d_conv] = col(i + j);
            }
        } else {
            x[(i - 1) % d_conv] = col(i + d_conv - 1);
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = ggml_cuda_cast<T>(ggml_cuda_op_silu_single(sumf));
    }

    if (t_begin > 0) {
        return;
    }
    float *       store = args.store + bidx * args.store_ss + c * args.store_sc;
    const int64_t first = (int64_t) d_conv - 1 + n_t - args.n_dst;
    for (int64_t k = 0; k < args.n_dst; k++) {
        store[k * args.store_sj] = col(first + k);
    }
}

template <typename T>
void ggml_cuda_op_ssm_conv_state(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_state<T> & args, const ggml_tensor * conv_w, ggml_tensor * silu_dst) {
    const int64_t nc  = conv_w->ne[0];
    const int64_t nr  = silu_dst->ne[0];
    const int64_t n_t = silu_dst->ne[1];
    const int64_t n_s = silu_dst->ne[2];

    const int threads = 128;

    GGML_ASSERT(nc == 4 && nr % threads == 0);
    GGML_ASSERT(args.n_dst >= 1 && args.n_dst <= nc - 1 + n_t);
    GGML_ASSERT(n_t <= conv_state_seg || args.n_dst <= n_t);
    GGML_ASSERT(conv_w->type == GGML_TYPE_F32 && conv_w->nb[0] == sizeof(float));
    GGML_ASSERT(silu_dst->nb[0] == sizeof(T));

    const dim3 blocks(n_s, nr / threads, (n_t + conv_state_seg - 1) / conv_state_seg);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, ctx.stream());
    ggml_cuda_kernel_launch(ssm_conv_state<T, threads, 4>, launch_params, args, (const float *) conv_w->data, (int) conv_w->nb[1],
                            (T *) silu_dst->data, (int) silu_dst->nb[1], (int) silu_dst->nb[2], n_t);
}

template void ggml_cuda_op_ssm_conv_state<float>(ggml_backend_cuda_context &, const ggml_cuda_ssm_conv_state<float> &, const ggml_tensor *, ggml_tensor *);
template void ggml_cuda_op_ssm_conv_state<nv_bfloat16>(ggml_backend_cuda_context &, const ggml_cuda_ssm_conv_state<nv_bfloat16> &, const ggml_tensor *, ggml_tensor *);

template <typename T, bool apply_silu>
static void ssm_conv_cuda(const T * src0, const float * src1, const float * bias, const int src0_nb0, const int src0_nb1,
                          const int src0_nb2, const int src1_nb1, T * dst, const int dst_nb0, const int dst_nb1,
                          const int dst_nb2, const int64_t nc, const int64_t nr, const int64_t n_t,
                          const int64_t n_s, cudaStream_t stream) {
    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);

    auto launch_kernel = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
        if (n_t <= 32) {
            const dim3 blocks(n_s, (nr + threads - 1) / threads, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, stream);
            ggml_cuda_kernel_launch(ssm_conv<T, apply_silu, threads, kNC>, launch_params, src0, src1, bias, src0_nb0, src0_nb1,
                                                                        src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        } else {
            const int64_t split_n_t = 32;
            dim3          blocks(n_s, (nr + threads - 1) / threads, (n_t + split_n_t - 1) / split_n_t);
            const size_t  smem_size = threads * (kNC - 1 + split_n_t) * sizeof(float);
            ssm_conv_long_token<T, apply_silu, threads, kNC, split_n_t><<<blocks, threads, smem_size, stream>>>(
                src0, src1, bias, src0_nb0, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        }
    };

    switch (nc) {
        case 2:  launch_kernel(std::integral_constant<int, 2 >{}); break;
        case 3:  launch_kernel(std::integral_constant<int, 3 >{}); break;
        case 4:  launch_kernel(std::integral_constant<int, 4 >{}); break;
        case 5:  launch_kernel(std::integral_constant<int, 5 >{}); break;
        case 7:  launch_kernel(std::integral_constant<int, 7 >{}); break;
        case 9:  launch_kernel(std::integral_constant<int, 9 >{}); break;
        case 15: launch_kernel(std::integral_constant<int, 15>{}); break;
        default: GGML_ABORT("Only support kernel sizes 2, 3, 4, 5, 7, 9, 15 right now.");
    }
}

// fork: a few tokens of a conv whose window is the state of a channel (its last d_conv - 1 inputs) and the new inputs:
// the results as ssm_conv_f32 computes them on the concatenated window, and the last d_conv - 1 inputs of the window
// stored as the new state. state_in and state_out are the same memory or apart: a thread reads its channel before it
// writes it.
// do_norm: RMS_NORM -> SCALE of up to two ranges of rows of dst as well, a row the SSM_CONV_STEP_BLOCK channels of a
// thread block: the values of rms_norm_f32 at that row length (one warp, 4 values a lane).
#define SSM_CONV_STEP_BLOCK 128
#define SSM_CONV_STEP_MAX_TOKENS 8

struct ssm_conv_step_norm {
    float * dst[2];    // null: no rows
    int     block0[2]; // the thread block of the first row
    int     nrows[2];  // rows a token
    float   eps[2];
    float   scale[2];
};

// replay: the history of a recurrent rollback instead of the state (build_conv_state_replay): the window is the columns
// win_cols of state_in ([d_inner, columns], a channel the first dimension), the last n_store columns of the window and
// the new inputs are stored as the first columns of state_out (same layout, the same memory or apart).
struct ssm_conv_step_replay {
    const int32_t * win_cols;
    int64_t         stride_in;  // values from a column of state_in to the next
    int64_t         stride_out;
    int             n_store;
};

template <bool apply_silu, size_t d_conv, bool do_norm, bool replay>
static __global__ void ssm_conv_step_f32(const float * state_in, const float * x_new, const float * w_ptr, float * state_out,
                                         float * dst, const int d_inner, const int stride_x, const int stride_w,
                                         const ssm_conv_step_norm norm, const int n_tok, const int stride_tok,
                                         const ssm_conv_step_replay rep) {
    ggml_cuda_pdl_lc();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d_inner) {
        return;
    }

    float x[d_conv - 1 + SSM_CONV_STEP_MAX_TOKENS] = { 0.0f };
    float w[d_conv] = { 0.0f };
    float outs[SSM_CONV_STEP_MAX_TOKENS];

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_ptr[c * stride_w + j];
    }
#pragma unroll
    for (size_t j = 0; j + 1 < d_conv; j++) {
        if constexpr (replay) {
            x[j] = state_in[c + (int64_t) rep.win_cols[j] * rep.stride_in];
        } else {
            x[j] = state_in[c * (d_conv - 1) + j];
        }
    }
    for (int t = 0; t < n_tok; t++) {
        x[d_conv - 1 + t] = x_new[c * stride_x + (int64_t) t * stride_tok];
    }

    const float b = 0.0f;

    for (int t = 0; t < n_tok; t++) {
        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[t + j] * w[j];
        }
        sumf += b;
        const float out = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
        dst[(int64_t) t * d_inner + c] = out;
        outs[t] = out;
    }

    if constexpr (replay) {
        for (int j = 0; j < rep.n_store; j++) {
            state_out[c + (int64_t) j * rep.stride_out] = x[(int) (d_conv - 1) + n_tok - rep.n_store + j];
        }
    } else {
#pragma unroll
        for (size_t j = 0; j + 1 < d_conv; j++) {
            state_out[c * (d_conv - 1) + j] = x[n_tok + j];
        }
    }

    if constexpr (do_norm) {
        // d_inner is whole blocks here: every thread of the block arrives
        __shared__ float4 s_out[SSM_CONV_STEP_BLOCK / 4];

        const int ib = blockIdx.x;
        int       n  = -1;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            if (norm.dst[k] != nullptr && ib >= norm.block0[k] && ib < norm.block0[k] + norm.nrows[k]) {
                n = k;
            }
        }
        if (n < 0) {
            return;
        }

        for (int t = 0; t < n_tok; t++) {
            ((float *) s_out)[threadIdx.x] = outs[t];
            __syncthreads();

            if (threadIdx.x < WARP_SIZE) {
                const int    ncols = SSM_CONV_STEP_BLOCK;
                const float4 xs    = s_out[threadIdx.x];

                float tmp = 0.0f;
                tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
                tmp = block_reduce<block_reduce_method::SUM, WARP_SIZE>(tmp, (float *) nullptr);
                const float scale = rsqrtf(tmp / ncols + norm.eps[n]);

                float4 r = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
                r.x *= norm.scale[n];
                r.y *= norm.scale[n];
                r.z *= norm.scale[n];
                r.w *= norm.scale[n];
                // the rows of a token one after the other
                ((float4 *) (norm.dst[n] + ((int64_t) t * norm.nrows[n] + ib - norm.block0[n]) * ncols))[threadIdx.x] = r;
            }
            // the first warp has read the row before the next one is written
            __syncthreads();
        }
    }
}

bool ggml_cuda_ssm_conv_step_supported(const int64_t d_conv) {
    return d_conv == 2 || d_conv == 3 || d_conv == 4 || d_conv == 5;
}

int ggml_cuda_ssm_conv_step_norm_cols() {
    return SSM_CONV_STEP_BLOCK;
}

int ggml_cuda_ssm_conv_step_max_tokens() {
    static const int max_tokens = getenv("GGML_CUDA_CONV_STEP_MAX_TOKENS") ?
        std::max(1, std::min(SSM_CONV_STEP_MAX_TOKENS, atoi(getenv("GGML_CUDA_CONV_STEP_MAX_TOKENS")))) : SSM_CONV_STEP_MAX_TOKENS;
    return max_tokens;
}

void ggml_cuda_op_ssm_conv_step(ggml_backend_cuda_context & ctx, const ggml_tensor * state, const ggml_tensor * x_new,
        const ggml_tensor * w, ggml_tensor * cell, ggml_tensor * out, const bool apply_silu,
        const int n_norm, const ggml_tensor * const * norm_rms, ggml_tensor * const * norm_scale,
        const ggml_tensor * win_cols) {
    const bool    replay = win_cols != nullptr;
    const int64_t nc = w->ne[0];
    const int64_t nr = w->ne[1];
    // x_new: a row of d_inner values a token ([n_tok, d_inner] transposed), replay: [d_inner, n_tok]
    const int64_t nt         = replay ? x_new->ne[1] : x_new->ne[0];
    const int64_t stride_x   = (replay ? x_new->nb[0] : x_new->nb[1]) / sizeof(float);
    const int64_t stride_tok = (replay ? x_new->nb[1] : x_new->nb[0]) / sizeof(float);

    ssm_conv_step_norm norm = {};
    GGML_ASSERT(n_norm >= 0 && n_norm <= 2 && (n_norm == 0 || nr % SSM_CONV_STEP_BLOCK == 0));
    for (int k = 0; k < n_norm; ++k) {
        const ggml_tensor * rows = norm_rms[k]->src[0];
        ggml_tensor *       sc   = norm_scale[k];
        const ptrdiff_t     offs = (const char *) rows->data - (const char *) out->data;
        GGML_ASSERT(rows->type == GGML_TYPE_F32 && sc->type == GGML_TYPE_F32 && ggml_is_contiguous(sc));
        GGML_ASSERT(rows->ne[0] == SSM_CONV_STEP_BLOCK && ggml_nelements(rows) == rows->ne[0]*rows->ne[1]*nt && ggml_are_same_shape(rows, sc));
        GGML_ASSERT(offs >= 0 && offs % (SSM_CONV_STEP_BLOCK*sizeof(float)) == 0 &&
                offs / sizeof(float) + rows->ne[0]*rows->ne[1] <= (size_t) nr);
        GGML_ASSERT(ggml_cuda_is_aligned(sc, 16));
        norm.dst[k]    = (float *) sc->data;
        norm.block0[k] = (int) (offs / (SSM_CONV_STEP_BLOCK*sizeof(float)));
        norm.nrows[k]  = (int) rows->ne[1];
        memcpy(&norm.eps[k], norm_rms[k]->op_params, sizeof(float));
        memcpy(&norm.scale[k], sc->op_params, sizeof(float));
    }

    GGML_ASSERT(ggml_cuda_ssm_conv_step_supported(nc));
    GGML_ASSERT(state->type == GGML_TYPE_F32 && x_new->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 &&
                cell->type == GGML_TYPE_F32 && out->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(out) && ggml_is_contiguous(w) && ggml_nelements(out) == nr * nt);
    GGML_ASSERT(nt >= 1 && nt <= SSM_CONV_STEP_MAX_TOKENS && x_new->nb[0] % sizeof(float) == 0 &&
                x_new->nb[1] % sizeof(float) == 0 && ggml_nelements(x_new) == nr * nt);
    ssm_conv_step_replay rep = {};
    if (replay) {
        // state: the history [d_inner, columns], cell: the columns of it that are stored (the last ones of the window)
        GGML_ASSERT(win_cols->type == GGML_TYPE_I32 && ggml_is_contiguous(win_cols) && ggml_nelements(win_cols) == nc - 1);
        GGML_ASSERT(x_new->ne[0] == nr && state->ne[0] == nr && cell->ne[0] == nr && state->nb[0] == sizeof(float) &&
                    cell->nb[0] == sizeof(float) && state->nb[1] % sizeof(float) == 0 && cell->nb[1] % sizeof(float) == 0);
        GGML_ASSERT(ggml_nelements(cell) == nr * cell->ne[1] && cell->ne[1] >= 1 && cell->ne[1] <= nc - 1 + nt);
        rep.win_cols   = (const int32_t *) win_cols->data;
        rep.stride_in  = state->nb[1] / sizeof(float);
        rep.stride_out = cell->nb[1] / sizeof(float);
        rep.n_store    = (int) cell->ne[1];
    } else {
        GGML_ASSERT(ggml_is_contiguous(state) && ggml_is_contiguous(cell) && x_new->ne[1] == nr);
        GGML_ASSERT(ggml_nelements(state) == (nc - 1) * nr && ggml_nelements(cell) == (nc - 1) * nr);
    }

    const int threads = SSM_CONV_STEP_BLOCK;
    const dim3 blocks((nr + threads - 1) / threads, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, ctx.stream());

    const auto launch = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
#define SSM_CONV_STEP_LAUNCH(SILU, NORM, REPLAY) \
            ggml_cuda_kernel_launch(ssm_conv_step_f32<SILU, kNC, NORM, REPLAY>, launch_params, (const float *) state->data, (const float *) x_new->data, \
                (const float *) w->data, (float *) cell->data, (float *) out->data, (int) nr, (int) stride_x, (int) nc, norm, \
                (int) nt, (int) stride_tok, rep)
        if (replay) {
            // the conv of a linear attention layer: with SILU
            GGML_ASSERT(apply_silu);
            if (n_norm > 0) { SSM_CONV_STEP_LAUNCH(true, true, true); } else { SSM_CONV_STEP_LAUNCH(true, false, true); }
        } else if (apply_silu) {
            if (n_norm > 0) { SSM_CONV_STEP_LAUNCH(true, true, false); } else { SSM_CONV_STEP_LAUNCH(true, false, false); }
        } else {
            if (n_norm > 0) { SSM_CONV_STEP_LAUNCH(false, true, false); } else { SSM_CONV_STEP_LAUNCH(false, false, false); }
        }
#undef SSM_CONV_STEP_LAUNCH
    };
    switch (nc) {
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 5: launch(std::integral_constant<int, 5>{}); break;
        default: GGML_ABORT("ssm_conv_step: kernel size");
    }
}

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node, ggml_tensor * silu_dst) {
    const struct ggml_tensor * src0 = dst->src[0];  // conv_x
    const struct ggml_tensor * src1 = dst->src[1];  // conv1d.weight
    const bool fuse_bias = bias_add_node != nullptr;
    const bool fuse_silu = silu_dst != nullptr;

    // bias always comes with silu.
    GGML_ASSERT(!fuse_bias || fuse_silu);

    // The bias (when fused) is the non-conv operand of the ADD node.
    const struct ggml_tensor * bias = fuse_bias ? (bias_add_node->src[0] == dst ? bias_add_node->src[1] : bias_add_node->src[0]) : nullptr;

    // When fusing, write to silu_dst (the node downstream references).
    const struct ggml_tensor * out = fuse_silu ? silu_dst : dst;

    const int64_t nc  = src1->ne[0];                // d_conv
    const int64_t nr  = src0->ne[1];                // d_inner
    const int64_t n_t = out->ne[1];                 // tokens per sequence
    const int64_t n_s = out->ne[2];                 // number of sequences in the batch

    GGML_ASSERT(out->ne[0] == nr);
    GGML_ASSERT(src0->nb[0] == ggml_element_size(src0));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0] * ggml_element_size(src0));

    const float * src1_d = (const float *) src1->data;
    const float * bias_d = fuse_bias ? (const float *) bias->data : nullptr;
    cudaStream_t  stream = ctx.stream();

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(out->type == src0->type);
    if (fuse_bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(bias));
        GGML_ASSERT(ggml_nelements(bias) == nr);
    }

    auto launch = [&](auto type_tag) {
        using T = decltype(type_tag);
        const T * src0_d = (const T *) src0->data;
        T *       dst_d  = (T *) out->data;
        if (fuse_silu) {
            ssm_conv_cuda<T, true>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                                   out->nb[2], nc, nr, n_t, n_s, stream);
        } else {
            ssm_conv_cuda<T, false>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                                    out->nb[2], nc, nr, n_t, n_s, stream);
        }
    };

    switch (src0->type) {
        case GGML_TYPE_F32:  launch(float{});       break;
        case GGML_TYPE_BF16: launch(nv_bfloat16{}); break;
        default: GGML_ABORT("unsupported type %s", ggml_type_name(src0->type));
    }
}
