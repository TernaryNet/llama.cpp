#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "dsv4-hc.cuh"
#include "quantize.cuh"


static constexpr int DSV4_HC = 4;


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

// affine: weights = w_scale_out*sigmoid(weights*w_scale_in + w_base) + w_bias_out, the fused MUL -> ADD -> SIGMOID -> SCALE chain
// emit_q8 (F32): also writes the q8_1 form of dst to y like quantize_q8_1. dst is contiguous and n_embd a multiple of
// MATRIX_ROW_PADDING, so a warp holds the 32 values of one q8_1 block.
template <bool gated, bool affine, typename T, bool emit_q8 = false>
static __global__ void dsv4_hc_pre(
        const T * x,
        const T * weights,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale,
        const float * w_scale_in,
        const float * w_base,
        float w_scale_out,
        float w_bias_out,
        block_q8_1 * y) {
    static_assert(!emit_q8 || std::is_same_v<T, float>, "the q8_1 form is that of an F32 result");
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = ggml_cuda_cast<float>(x[i0*sx0 + ih*sx1 + it*sx2]);
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-ggml_cuda_cast<float>(weights[i0*sw0 + ih*sw1 + it*sw2])));
        } else if constexpr (affine) {
            const float v = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]) * w_scale_in[0] + w_base[ih];
            wv = w_scale_out / (1.0f + expf(-v)) + w_bias_out;
        } else {
            wv = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]);
        }
        sum += xv * wv;
    }

    const float r = scale * sum;
    dst[i0*sd0 + it*sd1] = ggml_cuda_cast<T>(r);

    if constexpr (emit_q8) {
        ggml_cuda_q8_1_emit_lane(y, ir / QK8_1, ir % QK8_1, r);
    }
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
template <bool has_comb, bool gated, typename T>
static __global__ void dsv4_hc_post(
        const T * x,
        const T * residual,
        const T * post,
        const T * comb,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float p = ggml_cuda_cast<float>(post[idst*sp0 + it*sp1]);
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float sum = ggml_cuda_cast<float>(x[i0*sx0 + it*sx1]) * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += ggml_cuda_cast<float>(residual[i0*sr0 + isrc*sr1 + it*sr2]) * ggml_cuda_cast<float>(comb[idst*sc0 + isrc*sc1 + it*sc2]);
        }
    } else {
        sum += ggml_cuda_cast<float>(residual[i0*sr0 + idst*sr1 + it*sr2]);
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = ggml_cuda_cast<T>(sum);
}

// fork: hc_post with a fused SIGMOID -> MUL -> ADD in front of its first input (the qwen4exp shared expert joining the
// routed experts): x = x + x_mul*sigmoid(x_gate), x_gate one value per token, then the gated hc_post. One thread makes
// column i of all hc output streams and reads everything it needs of that column before it writes, so the inputs may
// sit in the rows of dst (see the fusion). one_block: the whole launch is one thread block that reads everything,
// then writes (up to DSV4_HC_TAIL_COLS columns a thread), so the inputs may sit anywhere in dst.
// The values are those of the separate kernels.
#define DSV4_HC_TAIL_COLS 4
#define DSV4_HC_TAIL_BLOCK 1024

template <bool has_comb, bool one_block>
__launch_bounds__(one_block ? DSV4_HC_TAIL_BLOCK : 256, 1)
static __global__ void dsv4_hc_post_tail_f32(
        const float * x,
        const float * x_mul,
        const float * x_gate,
        const float * residual,
        const float * post,
        const float * comb,
        float * dst,
        int64_t n_embd,
        int64_t n_tokens,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    constexpr int ncols = one_block ? DSV4_HC_TAIL_COLS : 1;
    const int64_t nc    = n_embd * n_tokens;
    const int64_t ir0   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();

    float out[ncols][DSV4_HC];
#pragma unroll
    for (int c = 0; c < ncols; ++c) {
        const int64_t ir = ir0 + (int64_t) c * blockDim.x;
        if (ir >= nc) {
            continue;
        }
        const int64_t i0 = ir % n_embd;
        const int64_t it = ir / n_embd;

        // the values the three kernels write: the product and the sum each rounded, nothing contracted
        const float g  = 1.0f / (1.0f + expf(-x_gate[it]));
        const float xv = __fadd_rn(x[i0 + it*n_embd], __fmul_rn(x_mul[i0 + it*n_embd], g));

        float res[DSV4_HC];
#pragma unroll
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            res[isrc] = residual[i0*sr0 + isrc*sr1 + it*sr2];
        }

#pragma unroll
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            float p = post[idst*sp0 + it*sp1];
            p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));

            float sum = xv * p;
            if constexpr (has_comb) {
#pragma unroll
                for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
                    sum += res[isrc] * comb[idst*sc0 + isrc*sc1 + it*sc2];
                }
            } else {
                sum += res[idst];
            }
            out[c][idst] = sum;
        }
    }

    if constexpr (one_block) {
        // every thread of the launch has read its inputs
        __syncthreads();
    }

#pragma unroll
    for (int c = 0; c < ncols; ++c) {
        const int64_t ir = ir0 + (int64_t) c * blockDim.x;
        if (ir >= nc) {
            continue;
        }
        const int64_t i0 = ir % n_embd;
        const int64_t it = ir / n_embd;
#pragma unroll
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            dst[i0*sd0 + idst*sd1 + it*sd2] = out[c][idst];
        }
    }
}

// fork: gated hc_post -> RMS_NORM -> MUL at a few tokens in one kernel (qwen4exp: the streams a block leaves and the
// normed streams the next mixer reads). Block (s, token) makes stream s of the token: every thread 4 columns of hc_post, the sum of their
// squares over the stream in the order of rms_norm_f32 at this block size (n_embd == 4*block_size), the normed stream
// times gamma and, if q8 is not null, its q8_1 form as rms_norm_f32 writes it.
// has_tail: the first input is x + x_mul*sigmoid(x_gate) as in dsv4_hc_post_tail_f32.
// has_red: x is not read, it is the weighted sum of n_red rows of red_experts as moe_weighted_reduction_f32 makes it.
// Every block reads the inputs while the others write: no input may overlap dst or dst_norm.
// The values are those of the separate kernels.
template <bool has_comb, bool has_tail, bool has_red, int block_size>
__launch_bounds__(block_size, 1)
static __global__ void dsv4_hc_post_norm_f32(
        const float * x,
        const float * x_mul,
        const float * x_gate,
        const float * red_experts,
        const float * red_scale,
        const float * red_weights,
        const int n_red,
        const float * residual,
        const float * post,
        const float * comb,
        float * dst,
        const float * gamma,
        float * dst_norm,
        block_q8_1 * q8,
        const int n_embd,
        const int gamma_rows,
        const int64_t sp0,
        const int64_t sp1,
        const int64_t sc0,
        const int64_t sc1,
        const int64_t sc2,
        const float gate_scale_in,
        const float gate_scale_out,
        const float eps) {
    ggml_cuda_pdl_lc();
    const int s   = blockIdx.x;
    const int tid = threadIdx.x;
    // a token a grid row: its columns of every input and output
    const int64_t tok = blockIdx.y;
    if constexpr (has_red) {
        red_experts += tok*n_red*n_embd;
        red_weights += tok*n_red;
        if (red_scale != nullptr) {
            red_scale += tok*n_red;
        }
    } else {
        x += tok*n_embd;
    }
    if constexpr (has_tail) {
        x_mul += tok*n_embd;
    }
    residual += tok*DSV4_HC*n_embd;
    dst      += tok*DSV4_HC*n_embd;
    dst_norm += tok*DSV4_HC*n_embd;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    float p = post[s*sp0 + tok*sp1];
    p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));

    [[maybe_unused]] float g = 0.0f;
    if constexpr (has_tail) {
        g = 1.0f / (1.0f + expf(-x_gate[tok]));
    }

    // the 4 columns of this thread, read 4 values at a time
    float xv[4];
    if constexpr (has_red) {
        const float  first_scale = red_scale != nullptr ? red_scale[0] : 1.0f;
        const float  first_w     = red_weights[0];
        const float4 e0          = ((const float4 *) red_experts)[tid];
        xv[0] = (e0.x * first_scale) * first_w;
        xv[1] = (e0.y * first_scale) * first_w;
        xv[2] = (e0.z * first_scale) * first_w;
        xv[3] = (e0.w * first_scale) * first_w;
        for (int expert = 1; expert < n_red; ++expert) {
            const float  rscale = red_scale != nullptr ? red_scale[expert] : 1.0f;
            const float  w      = red_weights[expert];
            const float4 e      = ((const float4 *) (red_experts + (int64_t) expert*n_embd))[tid];
            xv[0] += (e.x * rscale) * w;
            xv[1] += (e.y * rscale) * w;
            xv[2] += (e.z * rscale) * w;
            xv[3] += (e.w * rscale) * w;
        }
    } else {
        const float4 x4 = ((const float4 *) x)[tid];
        xv[0] = x4.x;
        xv[1] = x4.y;
        xv[2] = x4.z;
        xv[3] = x4.w;
    }
    if constexpr (has_tail) {
        // the product and the sum each rounded, nothing contracted
        const float4 m4 = ((const float4 *) x_mul)[tid];
        xv[0] = __fadd_rn(xv[0], __fmul_rn(m4.x, g));
        xv[1] = __fadd_rn(xv[1], __fmul_rn(m4.y, g));
        xv[2] = __fadd_rn(xv[2], __fmul_rn(m4.z, g));
        xv[3] = __fadd_rn(xv[3], __fmul_rn(m4.w, g));
    }

    float v[4];
    if constexpr (has_comb) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float sum = xv[k] * p;
#pragma unroll
            for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
                sum += residual[4*tid + k + (int64_t) isrc*n_embd] * comb[s*sc0 + isrc*sc1 + tok*sc2];
            }
            v[k] = sum;
        }
    } else {
        const float4 r4     = ((const float4 *) (residual + (int64_t) s*n_embd))[tid];
        const float  res[4] = { r4.x, r4.y, r4.z, r4.w };
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float sum = xv[k] * p;
            sum += res[k];
            v[k] = sum;
        }
    }

    const float4 xs = make_float4(v[0], v[1], v[2], v[3]);
    ((float4 *) (dst + (int64_t) s*n_embd))[tid] = xs;

    // rms_norm_f32, vectorised, one value of 4 a thread
    float tmp = 0.0f;
    tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / n_embd + eps);

    float4 r = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
    const float4 m = ((const float4 *) (gamma + (int64_t) (s % gamma_rows)*n_embd))[tid];
    r.x *= m.x;
    r.y *= m.y;
    r.z *= m.z;
    r.w *= m.w;
    ((float4 *) (dst_norm + (int64_t) s*n_embd))[tid] = r;

    if (q8 != nullptr) {
        // the arithmetic of quantize_q8_1 with 4 values a lane
        float amax = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
        amax = warp_reduce_max<8>(amax);

        const float d = amax / 127.0f;
        int8_t q[4];
        q[0] = amax == 0.0f ? 0 : roundf(r.x / d);
        q[1] = amax == 0.0f ? 0 : roundf(r.y / d);
        q[2] = amax == 0.0f ? 0 : roundf(r.z / d);
        q[3] = amax == 0.0f ? 0 : roundf(r.w / d);

        const int sum = warp_reduce_sum_impl<int, 8>((int) q[0] + (int) q[1] + (int) q[2] + (int) q[3]);

        const int64_t i_cont = (tok*DSV4_HC + s)*n_embd + 4*tid;
        block_q8_1 *  yb     = q8 + i_cont / QK8_1;
        ggml_cuda_memcpy_1<sizeof(q)>(&yb->qs[i_cont % QK8_1], q);

        if (tid % 8 == 0) {
            yb->ds = make_half2(d, d * sum);
        }
    }
}

// fused dst = scale_out*sigmoid(x*scale_in + base) + bias_out
static __global__ void dsv4_hc_weights_f32(
        const float * x,
        const float * scale_in,
        const float * base,
        float * dst,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx1,
        int64_t sd1,
        float scale_out,
        float bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= hc * n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t ih = i % hc;
    const int64_t it = i / hc;

    const float v = x[ih + it*sx1] * scale_in[0] + base[ih];
    dst[ih + it*sd1] = scale_out / (1.0f + expf(-v)) + bias_out;
}

void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst) {
    const int64_t hc       = x->ne[0];
    const int64_t n_tokens = x->ne[1];

    const int block_size = 256;
    const int64_t nr = hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_weights_f32, launch_params,
            (const float *) x->data, (const float *) scale_in->data, (const float *) base->data, (float *) dst->data,
            hc, n_tokens,
            (int64_t) (x->nb[1] / sizeof(float)), (int64_t) (dst->nb[1] / sizeof(float)),
            ggml_get_op_params_f32(dst, 0), ggml_get_op_params_f32(dst, 1));
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

template <typename T>
static void dsv4_hc_pre_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale, void * dst_q8_1) {
    const ggml_tensor * x = dst->src[0];

    // when fused, read the raw weights from before the MUL -> ADD -> SIGMOID -> SCALE chain
    const bool          affine  = weights_scale != nullptr;
    const ggml_tensor * add     = affine ? weights_scale->src[0]->src[0] : nullptr;
    const ggml_tensor * mul     = affine ? add->src[0] : nullptr;
    const ggml_tensor * weights = affine ? mul->src[0] : dst->src[1];

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(weights->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    GGML_ASSERT(!(gated && affine));

    GGML_ASSERT(dst_q8_1 == nullptr || (dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) && n_embd % MATRIX_ROW_PADDING == 0));

    auto kernel = gated ? dsv4_hc_pre<true, false, T> : (affine ? dsv4_hc_pre<false, true, T> : dsv4_hc_pre<false, false, T>);
    if constexpr (std::is_same_v<T, float>) {
        if (dst_q8_1 != nullptr) {
            kernel = gated ? dsv4_hc_pre<true, false, T, true> : (affine ? dsv4_hc_pre<false, true, T, true> : dsv4_hc_pre<false, false, T, true>);
        }
    }
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) weights->data, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T), nbx2 / sizeof(T),
            nbw0 / sizeof(T), nbw1 / sizeof(T), nbw2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T),
            scale,
            affine ? (const float *) mul->src[1]->data : nullptr, affine ? (const float *) add->src[1]->data : nullptr,
            affine ? ggml_get_op_params_f32(weights_scale, 0) : 1.0f, affine ? ggml_get_op_params_f32(weights_scale, 1) : 0.0f,
            (block_q8_1 *) dst_q8_1);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale, void * dst_q8_1) {
    // the fused weights chain is F32 only
    GGML_ASSERT(weights_scale == nullptr || dst->type == GGML_TYPE_F32);
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_pre_cuda<float>(ctx, dst, weights_scale, dst_q8_1);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_pre_cuda<nv_bfloat16>(ctx, dst, nullptr, dst_q8_1);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

template <typename T>
static void dsv4_hc_post_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the [SCALE ->] SIGMOID -> SCALE chain
    const bool          gated = gate_scale_out != nullptr;
    const ggml_tensor * post  = gated
        ? (gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0])
        : dst->src[2];

    const float gate_in  = (gated && gate_scale_in != nullptr) ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(residual->type == dst->type);
    GGML_ASSERT(post->type == dst->type);
    GGML_ASSERT(comb == nullptr || comb->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int block_size = 256;
    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = comb ? (gated ? dsv4_hc_post<true,  true, T> : dsv4_hc_post<true,  false, T>)
                       : (gated ? dsv4_hc_post<false, true, T> : dsv4_hc_post<false, false, T>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) residual->data,
            (const T *) post->data, comb ? (const T *) comb->data : nullptr, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T),
            nbr0 / sizeof(T), nbr1 / sizeof(T), nbr2 / sizeof(T),
            nbp0 / sizeof(T), nbp1 / sizeof(T),
            nbc0 / sizeof(T), nbc1 / sizeof(T), nbc2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T), nbd2 / sizeof(T),
            gate_in, gate_out);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_post_cuda<float>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_post_cuda<nv_bfloat16>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

int64_t ggml_cuda_dsv4_hc_post_tail_one_block_max() {
    return (int64_t) DSV4_HC_TAIL_COLS * DSV4_HC_TAIL_BLOCK;
}

void ggml_cuda_op_dsv4_hc_post_tail(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * gate_scale_out,
        const ggml_tensor * x_add, const ggml_tensor * x_mul, const ggml_tensor * x_gate, const bool x_one_block) {
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];
    const ggml_tensor * post     = gate_scale_out->src[0]->src[0]; // before the SIGMOID

    for (const ggml_tensor * t : { x_add, x_mul, x_gate, residual, post, (const ggml_tensor *) dst }) {
        GGML_ASSERT(t->type == GGML_TYPE_F32);
    }
    GGML_ASSERT(comb == nullptr || comb->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x_add->ne[0];
    const int64_t n_tokens = x_add->ne[1];

    GGML_ASSERT(residual->ne[1] == DSV4_HC);
    GGML_ASSERT(ggml_is_contiguous(x_add) && ggml_is_contiguous(x_mul) && ggml_is_contiguous(x_gate));
    GGML_ASSERT(ggml_are_same_shape(x_add, x_mul) && ggml_nelements(x_gate) == n_tokens);

    const int     block_size = 256;
    const int64_t nc         = n_embd * n_tokens;
    GGML_ASSERT(!x_one_block || nc <= ggml_cuda_dsv4_hc_post_tail_one_block_max());
    const dim3 grid_dims(x_one_block ? 1 : (nc + block_size - 1) / block_size, 1, 1);
    const dim3 block_dims(x_one_block ? DSV4_HC_TAIL_BLOCK : block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = x_one_block ? (comb ? dsv4_hc_post_tail_f32<true, true>  : dsv4_hc_post_tail_f32<false, true>)
                              : (comb ? dsv4_hc_post_tail_f32<true, false> : dsv4_hc_post_tail_f32<false, false>);
    // no input SCALE in this chain: the kernel multiplies by 1.0f, which changes no value
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x_add->data, (const float *) x_mul->data, (const float *) x_gate->data,
            (const float *) residual->data,
            (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float *) dst->data,
            n_embd, n_tokens,
            nbr0 / sizeof(float), nbr1 / sizeof(float), nbr2 / sizeof(float),
            nbp0 / sizeof(float), nbp1 / sizeof(float),
            nbc0 / sizeof(float), nbc1 / sizeof(float), nbc2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            1.0f, ggml_get_op_params_f32(gate_scale_out, 0));
}

bool ggml_cuda_dsv4_hc_post_norm_supported(const int64_t n_embd, const int64_t hc) {
    return hc == DSV4_HC && (n_embd == 4*256 || n_embd == 4*512 || n_embd == 4*1024);
}

void ggml_cuda_op_dsv4_hc_post_norm(ggml_backend_cuda_context & ctx, ggml_tensor * hc_post,
        const ggml_tensor * gate_scale_out,
        const ggml_tensor * x_add, const ggml_tensor * x_mul, const ggml_tensor * x_gate,
        const ggml_tensor * rms_norm, ggml_tensor * mul, void * mul_q8_1,
        const ggml_tensor * red_experts, const ggml_tensor * red_scale, const ggml_tensor * red_weights) {
    const ggml_tensor * x        = x_add ? x_add : hc_post->src[0];
    const ggml_tensor * residual = hc_post->src[1];
    const ggml_tensor * comb     = hc_post->src[3];
    const ggml_tensor * post     = gate_scale_out->src[0]->src[0]; // before the SIGMOID
    const ggml_tensor * gamma    = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];

    const int64_t n_embd = hc_post->ne[0];
    const int64_t hc     = hc_post->ne[1];

    const int64_t nt     = hc_post->ne[2];

    GGML_ASSERT(ggml_cuda_dsv4_hc_post_norm_supported(n_embd, hc) && ggml_nelements(hc_post) == n_embd*hc*nt);
    GGML_ASSERT(x->type == GGML_TYPE_F32 && residual->type == GGML_TYPE_F32 && post->type == GGML_TYPE_F32);
    GGML_ASSERT(hc_post->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 && gamma->type == GGML_TYPE_F32);
    GGML_ASSERT(comb == nullptr || comb->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(x) && ggml_is_contiguous(residual) && ggml_is_contiguous(hc_post));
    GGML_ASSERT(ggml_is_contiguous(gamma) && ggml_is_contiguous(mul));
    GGML_ASSERT(x->ne[0] == n_embd && ggml_nelements(x) == n_embd*nt && ggml_nelements(residual) == n_embd*hc*nt &&
            ggml_nelements(mul) == n_embd*hc*nt);
    GGML_ASSERT(gamma->ne[0] == n_embd && (ggml_nelements(gamma) == n_embd || ggml_nelements(gamma) == n_embd*hc));
    GGML_ASSERT(ggml_cuda_is_aligned(hc_post, 16) && ggml_cuda_is_aligned(mul, 16) && ggml_cuda_is_aligned(gamma, 16));
    GGML_ASSERT(ggml_cuda_is_aligned(residual, 16) && (red_experts != nullptr || ggml_cuda_is_aligned(x, 16)));
    GGML_ASSERT(x_add == nullptr || ggml_cuda_is_aligned(x_mul, 16));
    GGML_ASSERT(red_experts == nullptr || ggml_cuda_is_aligned(red_experts, 16));
    if (x_add) {
        GGML_ASSERT(x_mul->type == GGML_TYPE_F32 && x_gate->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(x_mul) && ggml_nelements(x_mul) == n_embd*nt && ggml_is_contiguous(x_gate) &&
                ggml_nelements(x_gate) == nt);
    }

    if (red_experts) {
        GGML_ASSERT(x_add != nullptr && red_experts->type == GGML_TYPE_F32 && red_weights->type == GGML_TYPE_F32);
        GGML_ASSERT(red_scale == nullptr || (red_scale->type == GGML_TYPE_F32 && ggml_is_contiguous(red_scale)));
        GGML_ASSERT(ggml_is_contiguous(red_experts) && ggml_is_contiguous(red_weights) && red_experts->ne[0] == n_embd);
        GGML_ASSERT(ggml_nelements(red_experts) == n_embd*red_experts->ne[1]*nt && ggml_nelements(red_weights) == red_experts->ne[1]*nt);
        GGML_ASSERT(red_scale == nullptr || ggml_nelements(red_scale) == red_experts->ne[1]*nt);
    }

    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));

    const float gate_out = ggml_get_op_params_f32(gate_scale_out, 0);

    const int   block_size = (int) (n_embd / 4);
    const dim3  grid_dims(hc, nt, 1);
    const dim3  block_dims(block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 32 * sizeof(float), ctx.stream());

#define DSV4_HC_POST_NORM_LAUNCH(HAS_COMB, HAS_TAIL, HAS_RED, BLOCK_SIZE) \
    ggml_cuda_kernel_launch(dsv4_hc_post_norm_f32<HAS_COMB, HAS_TAIL, HAS_RED, BLOCK_SIZE>, launch_params, \
            (const float *) x->data, x_add ? (const float *) x_mul->data : nullptr, x_add ? (const float *) x_gate->data : nullptr, \
            red_experts ? (const float *) red_experts->data : nullptr, red_scale ? (const float *) red_scale->data : nullptr, \
            red_experts ? (const float *) red_weights->data : nullptr, red_experts ? (int) red_experts->ne[1] : 0, \
            (const float *) residual->data, (const float *) post->data, comb ? (const float *) comb->data : nullptr, \
            (float *) hc_post->data, (const float *) gamma->data, (float *) mul->data, (block_q8_1 *) mul_q8_1, \
            (int) n_embd, (int) (ggml_nelements(gamma) / n_embd), \
            (int64_t) (post->nb[0] / sizeof(float)), (int64_t) (post->nb[1] / sizeof(float)), \
            (int64_t) (comb ? comb->nb[0] / sizeof(float) : 0), (int64_t) (comb ? comb->nb[1] / sizeof(float) : 0), \
            (int64_t) (comb ? comb->nb[2] / sizeof(float) : 0), \
            1.0f, gate_out, eps)
#define DSV4_HC_POST_NORM_LAUNCH_SIZE(BLOCK_SIZE) \
    do { \
        if (comb) { \
            if (red_experts) { DSV4_HC_POST_NORM_LAUNCH(true, true, true, BLOCK_SIZE); } \
            else if (x_add)  { DSV4_HC_POST_NORM_LAUNCH(true, true, false, BLOCK_SIZE); } \
            else             { DSV4_HC_POST_NORM_LAUNCH(true, false, false, BLOCK_SIZE); } \
        } else { \
            if (red_experts) { DSV4_HC_POST_NORM_LAUNCH(false, true, true, BLOCK_SIZE); } \
            else if (x_add)  { DSV4_HC_POST_NORM_LAUNCH(false, true, false, BLOCK_SIZE); } \
            else             { DSV4_HC_POST_NORM_LAUNCH(false, false, false, BLOCK_SIZE); } \
        } \
    } while (0)

    switch (block_size) {
        case 256:  DSV4_HC_POST_NORM_LAUNCH_SIZE(256);  break;
        case 512:  DSV4_HC_POST_NORM_LAUNCH_SIZE(512);  break;
        case 1024: DSV4_HC_POST_NORM_LAUNCH_SIZE(1024); break;
        default:   GGML_ABORT("unsupported block size");
    }
#undef DSV4_HC_POST_NORM_LAUNCH_SIZE
#undef DSV4_HC_POST_NORM_LAUNCH
}
