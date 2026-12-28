#include "fp8-round.cuh"
#include "common-reduce.cuh"

// see ggml_fp8_round: each group of a row shares a power-of-two scale, each value is rounded to e4m3 (ties to even)

static __device__ __forceinline__ float fp8_e4m3_rne(const float x) {
    const float a = fabsf(x);
    if (a == 0.0f) {
        return 0.0f;
    }
    int e;
    frexpf(a, &e);
    const int   ex   = e - 1 < -6 ? -6 : e - 1;
    const float step = ldexpf(1.0f, ex - 3);
    return copysignf(rintf(a / step) * step, x);
}

// one block of 128 threads a group
static __global__ void k_fp8_round(
        const char * __restrict__ src, float * __restrict__ dst,
        const int64_t ne00, const int64_t ne01, const int64_t ne02,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const int group, const float amax_floor) {
    const int64_t n_group = ne00 / group;
    const int64_t ig = blockIdx.x;
    const int64_t g  = ig % n_group;
    const int64_t ir = ig / n_group;
    const int64_t i1 = ir % ne01;
    const int64_t i2 = (ir / ne01) % ne02;
    const int64_t i3 = ir / (ne01*ne02);

    const float * x = (const float *) (src + i1*nb01 + i2*nb02 + i3*nb03) + g*group;
    float       * y = dst + ir*ne00 + g*group;

    float amax = 0.0f;
    for (int i = threadIdx.x; i < group; i += blockDim.x) {
        amax = fmaxf(amax, fabsf(x[i]));
    }
    amax = warp_reduce_max(amax);

    __shared__ float s_amax[32];
    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    if (lane == 0) {
        s_amax[warp] = amax;
    }
    __syncthreads();
    if (warp == 0) {
        amax = lane < (int) (blockDim.x / WARP_SIZE) ? s_amax[lane] : 0.0f;
        amax = warp_reduce_max(amax);
        if (lane == 0) {
            s_amax[0] = amax;
        }
    }
    __syncthreads();
    amax = fmaxf(s_amax[0], amax_floor);

    const unsigned int bits  = (__float_as_uint(amax / 448.0f) + 0x007FFFFFu) & 0x7F800000u;
    const float        scale = __uint_as_float(bits);
    const float        inv   = scale == 0.0f ? 0.0f : 1.0f / scale;

    for (int i = threadIdx.x; i < group; i += blockDim.x) {
        const float q = fminf(fmaxf(x[i] * inv, -448.0f), 448.0f);
        y[i] = fp8_e4m3_rne(q) * scale;
    }
}

void ggml_cuda_op_fp8_round(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    GGML_ASSERT(src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous_rows(src0) && ggml_is_contiguous(dst));

    const int   group      = ggml_get_op_params_i32(dst, 0);
    const float amax_floor = ggml_get_op_params_f32(dst, 1);

    const int64_t n_blocks = ggml_nrows(src0) * (src0->ne[0] / group);
    if (n_blocks == 0) {
        return;
    }
    k_fp8_round<<<n_blocks, 128, 0, ctx.stream()>>>(
        (const char *) src0->data, (float *) dst->data,
        src0->ne[0], src0->ne[1], src0->ne[2],
        src0->nb[1], src0->nb[2], src0->nb[3],
        group, amax_floor);
}
