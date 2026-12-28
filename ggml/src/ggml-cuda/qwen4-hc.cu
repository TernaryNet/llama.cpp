#include "common-launch.cuh"
#include "qwen4-hc.cuh"
#include "quantize.cuh"
#include "unary.cuh"

#define CUDA_QWEN4_HC_BLOCK_SIZE 256

// Column it of [ne0, T]: dst_scale[i0] = scale*x[i0] + bias for all rows, dst_silu[i0 - lo] = silu(dst_scale[i0]) for the
// n_silu rows from lo. These are the expressions of scale_f32 and op_silu, on the value that scale_f32 would have stored.
// emit_q8: a warp holds 32 consecutive SiLU values (lo is a multiple of 32) and quantises them like quantize_q8_1,
// values from n_silu to n_silu_padded are 0.
template <bool emit_q8>
static __global__ void scale_silu_f32(
        const float * x, float * dst_scale, float * dst_silu, block_q8_1 * y, const float scale, const float bias,
        const int ne0, const int lo, const int n_silu, const int n_silu_padded) {
    ggml_cuda_pdl_lc();
    const int     i0  = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t it  = blockIdx.y;
    const int     j   = i0 - lo;

    ggml_cuda_pdl_sync();

    float v = 0.0f;
    if (i0 < ne0) {
        const float s = scale * x[it*ne0 + i0] + bias;
        dst_scale[it*ne0 + i0] = s;

        if (j >= 0 && j < n_silu) {
            v = ggml_cuda_op_silu_single(s);
            dst_silu[it*n_silu + j] = v;
        }
    }

    if constexpr (emit_q8) {
        if (j >= 0 && j < n_silu_padded) {
            const int64_t i_cont = it*n_silu_padded + j;
            ggml_cuda_q8_1_emit_lane(y, i_cont / QK8_1, i_cont % QK8_1, v);
        }
    }
}

void ggml_cuda_op_scale_silu(ggml_backend_cuda_context & ctx, const ggml_tensor * scale, const ggml_tensor * view, ggml_tensor * silu,
        void * silu_q8_1) {
    const ggml_tensor * src0 = scale->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32 && scale->type == GGML_TYPE_F32 && silu->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src0) && ggml_is_contiguous(scale) && ggml_is_contiguous(silu));
    GGML_ASSERT(ggml_is_matrix(scale) && ggml_is_matrix(silu));

    const int64_t ne0    = scale->ne[0];
    const int64_t nt     = scale->ne[1];
    const int64_t lo     = ((const char *) view->data - (const char *) scale->data) / (int64_t) sizeof(float);
    const int64_t n_silu = silu->ne[0];
    GGML_ASSERT(lo >= 0 && lo + n_silu <= ne0 && silu->ne[1] == nt && view->nb[1] == scale->nb[1]);
    GGML_ASSERT(silu_q8_1 == nullptr || lo % QK8_1 == 0);

    const int64_t n_silu_padded = GGML_PAD(n_silu, MATRIX_ROW_PADDING);
    const int64_t n_threads     = silu_q8_1 ? std::max(ne0, lo + n_silu_padded) : ne0;

    const float sc   = ggml_get_op_params_f32(scale, 0);
    const float bias = ggml_get_op_params_f32(scale, 1);

    const dim3 grid((n_threads + CUDA_QWEN4_HC_BLOCK_SIZE - 1) / CUDA_QWEN4_HC_BLOCK_SIZE, nt, 1);
    const dim3 block(CUDA_QWEN4_HC_BLOCK_SIZE, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid, block, 0, ctx.stream());
    auto kernel = silu_q8_1 ? scale_silu_f32<true> : scale_silu_f32<false>;
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) src0->data, (float *) scale->data, (float *) silu->data, (block_q8_1 *) silu_q8_1, sc, bias,
            (int) ne0, (int) lo, (int) n_silu, (int) n_silu_padded);
}

static __global__ void get_rows_f32_cast_i32(const float * src0, const int32_t * ids, int32_t * dst,
        const int ne00, const int64_t stride_row, const int n) {
    ggml_cuda_pdl_lc();
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    ggml_cuda_pdl_sync();
    if (e >= n) {
        return;
    }
    const int64_t row = ids[e / ne00];
    dst[e] = (int32_t) src0[row*stride_row + e % ne00];
}

void ggml_cuda_op_get_rows_cast_i32(ggml_backend_cuda_context & ctx, const ggml_tensor * get_rows, ggml_tensor * cast) {
    const ggml_tensor * src0 = get_rows->src[0];
    const ggml_tensor * ids  = get_rows->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 && cast->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_matrix(src0) && src0->nb[0] == sizeof(float) && src0->nb[1] % sizeof(float) == 0);
    GGML_ASSERT(ggml_is_contiguous(ids) && ggml_is_contiguous(cast));

    const int64_t ne00 = src0->ne[0];
    const int64_t n    = ne00 * ggml_nelements(ids);
    GGML_ASSERT(ggml_nelements(cast) == n && n <= (1 << 30));

    const dim3 grid((n + CUDA_QWEN4_HC_BLOCK_SIZE - 1) / CUDA_QWEN4_HC_BLOCK_SIZE, 1, 1);
    const dim3 block(CUDA_QWEN4_HC_BLOCK_SIZE, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid, block, 0, ctx.stream());
    ggml_cuda_kernel_launch(get_rows_f32_cast_i32, launch_params,
            (const float *) src0->data, (const int32_t *) ids->data, (int32_t *) cast->data,
            (int) ne00, (int64_t) (src0->nb[1] / sizeof(float)), (int) n);
}
