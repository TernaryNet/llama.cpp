#include "common-launch.cuh"
#include "situ.cuh"

#define CUDA_SITU_BLOCK_SIZE 256

// GGML_OP_SITU, bit for bit with the chain it replaces as CUDA runs it. The gate and the up are row-strided views of
// gate_up, so the softcap fusion (SCALE, TANH, SCALE; contiguous inputs only, ggml_cuda_can_fuse) does not apply to
// them; the chain is, one kernel per line:
//   SCALE (1/beta)      scale_f32:             scale*x + bias, bias 0 (one FMA under -use_fast_math)
//   TANH                unary_op_kernel:       tanhf(x)
//   SCALE (beta)        scale_f32
//   SIGMOID, MUL        unary_gated_op_kernel: op_sigmoid(g)*act, op_sigmoid(x) = 1.0f/(1.0f + expf(-x))
//   SCALE, TANH, SCALE  the same three on the up (lb > 0 only)
//   MUL                 op_mul: act*up
//   MUL (signs)         op_mul: y*signs[i0] (build_rot)
// each line below is the expression of its kernel on the same float values; the bias of the scales is a runtime 0 (a
// kernel argument, as scale_f32 reads it from op_params) so that nvcc emits the same FMA; no product feeds an add of
// another line, so no contraction crosses a former kernel boundary. The reciprocals are the host-rounded op_params.
static __global__ void situ_f32(
        const char * gate_up, const float * signs, float * dst,
        const int64_t n_ff, const int64_t ne1, const int64_t nrows, const size_t nb1, const size_t nb2,
        const float beta, const float inv_beta, const float lb, const float inv_lb, const float bias) {
    ggml_cuda_pdl_lc();

    const int64_t i0 = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;

    if (i0 >= n_ff) {
        return;
    }

    ggml_cuda_pdl_sync();

    for (int64_t r = blockIdx.y; r < nrows; r += gridDim.y) {
        const int64_t i1 = r % ne1;
        const int64_t i2 = r / ne1;

        const float * row = (const float *) (gate_up + i1*nb1 + i2*nb2);

        const float g = row[i0];
        const float u = row[n_ff + i0];

        // the gate: ggml_scale(1/beta), ggml_tanh, ggml_scale(beta), then ggml_sigmoid fused with ggml_mul
        float a = inv_beta * g + bias;
        a = tanhf(a);
        a = beta * a + bias;
        a = (1.0f / (1.0f + expf(-g))) * a;

        // the up: ggml_scale(1/lb), ggml_tanh, ggml_scale(lb), or as it is
        float b = u;
        if (lb > 0.0f) {
            b = inv_lb * b + bias;
            b = tanhf(b);
            b = lb * b + bias;
        }

        float y = a * b;
        if (signs) {
            y = y * signs[i0];
        }

        dst[r*n_ff + i0] = y;
    }
}

void ggml_cuda_op_situ(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * gate_up = dst->src[0];
    const ggml_tensor * signs   = dst->src[1]; // optional

    GGML_ASSERT(gate_up->type == GGML_TYPE_F32 && gate_up->nb[0] == sizeof(float));
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst));
    GGML_ASSERT(!signs || (signs->type == GGML_TYPE_F32 && ggml_is_contiguous(signs)));

    const float beta     = ggml_get_op_params_f32(dst, 0);
    const float inv_beta = ggml_get_op_params_f32(dst, 1);
    const float lb       = ggml_get_op_params_f32(dst, 2);
    const float inv_lb   = ggml_get_op_params_f32(dst, 3);

    const int64_t n_ff  = dst->ne[0];
    const int64_t ne1   = dst->ne[1];
    const int64_t nrows = dst->ne[1]*dst->ne[2];

    if (n_ff == 0 || nrows == 0) {
        return;
    }

    const dim3 block_dims(CUDA_SITU_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims((n_ff + CUDA_SITU_BLOCK_SIZE - 1)/CUDA_SITU_BLOCK_SIZE, (unsigned int) std::min<int64_t>(nrows, 65535), 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(situ_f32, launch_params,
            (const char *) gate_up->data, signs ? (const float *) signs->data : (const float *) nullptr, (float *) dst->data,
            n_ff, ne1, nrows, (size_t) gate_up->nb[1], (size_t) gate_up->nb[2],
            beta, inv_beta, lb, inv_lb, 0.0f);
}
