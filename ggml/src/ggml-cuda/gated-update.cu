#include "common-launch.cuh"
#include "gated-update.cuh"

#define CUDA_GATED_UPDATE_BLOCK_SIZE 256

// GGML_OP_GATED_UPDATE: c - tanh(f)*c + tanh(g)*m, bit for bit with the chain it replaces as CUDA runs it: TANH, TANH
// (op_tanh: tanhf), MUL (op_mul), SUB (op_sub), MUL, ADD (op_add), each its own kernel (no CUDA fusion matches: the
// ADD's src[0] is the SUB). Every product, difference and sum is rounded on its own with the _rn intrinsics, which
// nvcc never contracts into an FMA (under -use_fast_math it would contract c - tf*c or s + tg*m otherwise); they
// honour -ftz as the plain operators do. tanhf is the same expression as op_tanh in a file of the same target.
static __global__ void gated_update_f32(
        const char * c, const char * m, const char * f, const char * g, float * dst,
        const int64_t n, const int64_t n_rows,
        const size_t nbc1, const size_t nbm1, const size_t nbf1, const size_t nbg1) {
    ggml_cuda_pdl_lc();

    const int64_t i0 = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;

    if (i0 >= n) {
        return;
    }

    ggml_cuda_pdl_sync();

    for (int64_t r = blockIdx.y; r < n_rows; r += gridDim.y) {
        const float cv = ((const float *) (c + r*nbc1))[i0];
        const float mv = ((const float *) (m + r*nbm1))[i0];
        const float fv = ((const float *) (f + r*nbf1))[i0];
        const float gv = ((const float *) (g + r*nbg1))[i0];

        const float tf = tanhf(fv);
        const float tg = tanhf(gv);

        dst[r*n + i0] = __fadd_rn(__fsub_rn(cv, __fmul_rn(tf, cv)), __fmul_rn(tg, mv));
    }
}

void ggml_cuda_op_gated_update(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * c = dst->src[0];
    const ggml_tensor * m = dst->src[1];
    const ggml_tensor * f = dst->src[2];
    const ggml_tensor * g = dst->src[3];

    for (int i = 0; i < 4; ++i) {
        GGML_ASSERT(dst->src[i]->type == GGML_TYPE_F32 && dst->src[i]->nb[0] == sizeof(float));
    }
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst));

    const int64_t n      = dst->ne[0];
    const int64_t n_rows = dst->ne[1];

    if (n == 0 || n_rows == 0) {
        return;
    }

    const dim3 block_dims(CUDA_GATED_UPDATE_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims((n + CUDA_GATED_UPDATE_BLOCK_SIZE - 1)/CUDA_GATED_UPDATE_BLOCK_SIZE, (unsigned int) std::min<int64_t>(n_rows, 65535), 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(gated_update_f32, launch_params,
            (const char *) c->data, (const char *) m->data, (const char *) f->data, (const char *) g->data,
            (float *) dst->data, n, n_rows,
            (size_t) c->nb[1], (size_t) m->nb[1], (size_t) f->nb[1], (size_t) g->nb[1]);
}
