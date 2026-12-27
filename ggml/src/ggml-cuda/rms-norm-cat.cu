#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "rms-norm-cat.cuh"

// tmp/ncols + eps of the float4 path, rounded as rms_norm_f32 rounds it. Under -use_fast_math tmp/ncols is
// tmp * rcp.approx(ncols), and ptxas decides per kernel whether to contract that product with + eps into one FFMA. In
// the SASS of rms_norm_f32's float4 variants (CUDA 12.9) it is FFMA on sm_80/86/89/90 and on sm_120 for 1024 threads x 4
// values, but FMUL then FADD for the other sm_120 variants, while this kernel got FFMA everywhere: on sm_120 (RTX PRO
// 6000) about 1/3 of the values were 1 ulp off the chain. Spelled out here per arch and variant (test-inkling-fuse
// RMS_NORM_CAT runs every variant); the scalar path is FFMA in both kernels on every arch and keeps its expression.
// GGML_CUDA_RMS_NORM_CAT_FREE_FMA=1 launches the kernel as it was (pinned = 0: ptxas decides).
// sm_110 (Jetson Thor, CUDA 13.2) rounds as sm_120: FMUL then FADD for the variants other than 1024 x 4 (with FFMA there
// the 7 RMS_NORM_CAT cases of test-inkling-fuse that cover them were 1 ulp off the chain); pinned = 2 is that rule,
// pinned = 1 the earlier one (sm_120 only), launched with GGML_CUDA_RMS_NORM_CAT_SM110_FFMA=1
template <int vpt, int pinned>
static __device__ __forceinline__ float rms_norm_cat_mean_eps(const float tmp, const int ncols, const float eps) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || !defined(__CUDA_ARCH__)
    return tmp / ncols + eps;
#else
    if constexpr (pinned == 0) {
        return tmp / ncols + eps;
    }
    float rcp;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rcp) : "f"((float) ncols));
#if __CUDA_ARCH__ >= 1100
    if constexpr (vpt != 4 && (pinned == 2 || __CUDA_ARCH__ >= 1200)) {
        return __fadd_rn(__fmul_rn(tmp, rcp), eps);
    }
#endif // __CUDA_ARCH__ >= 1100
    return __fmaf_rn(tmp, rcp, eps);
#endif
}

// GGML_OP_RMS_NORM_CAT: ggml_concat(ggml_rms_norm(a, eps), ggml_rms_norm(b, eps), 0) in one kernel, bit for bit with
// that chain on CUDA. Each row of each source is reduced and scaled exactly as rms_norm_f32 (norm.cu) does it without
// a fused multiply, add or scale: the same variant (float4 or scalar path, block size, values per thread) chosen by the
// same rule as rms_norm_f32_dispatch, the same per-thread partial sums (the float4 path's
// x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w, the scalar path's tmp += xi*xi: FMA chains under -use_fast_math, as there),
// the same block_reduce, scale = rsqrtf(tmp/ncols + eps), y = scale*x; the CONCAT is a copy, so the values are written
// straight into their half of the output row. One block per (row, source): blockIdx.x the row, src_first +
// blockIdx.y the source (0: a, 1: b).
template <int block_size, int vpt, bool do_vec, int pinned>
static __global__ void rms_norm_cat_f32(
        const float * a, const float * b, float * dst,
        const int ncols_a, const int ncols_b, const int64_t stride_a, const int64_t stride_b, const int64_t stride_dst,
        const float eps, const int src_first) {
    ggml_cuda_pdl_lc();
    const int row   = blockIdx.x;
    const int which = src_first + blockIdx.y;
    const int tid   = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    const int     ncols = which ? ncols_b : ncols_a;
    const float * xc    = which ? b + row*stride_b : a + row*stride_a;
    float       * dstc  = dst + row*stride_dst + (which ? ncols_a : 0);

    if constexpr (do_vec) {
        const int ncols4 = ncols / 4;

        float4 xs[vpt];
        float  tmp = 0.0f;

#pragma unroll
        for (int k = 0; k < vpt; k++) {
            const int i = tid + k*block_size;
            if (i < ncols4) {
                xs[k] = ((const float4 *) xc)[i];
                tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
            }
        }
        tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
        const float scale = rsqrtf(rms_norm_cat_mean_eps<vpt, pinned>(tmp, ncols, eps));

        // the second half of a row is 16-byte aligned when ncols_a and the row length are multiples of 4
        const bool dst_vec = ((uintptr_t) dstc % (4*sizeof(float))) == 0;

#pragma unroll
        for (int k = 0; k < vpt; k++) {
            const int i = tid + k*block_size;
            if (i < ncols4) {
                const float4 r = make_float4(scale*xs[k].x, scale*xs[k].y, scale*xs[k].z, scale*xs[k].w);
                if (dst_vec) {
                    ((float4 *) dstc)[i] = r;
                } else {
                    dstc[4*i + 0] = r.x;
                    dstc[4*i + 1] = r.y;
                    dstc[4*i + 2] = r.z;
                    dstc[4*i + 3] = r.w;
                }
            }
        }
    } else {
        float tmp = 0.0f; // partial sum for thread in warp

        for (int col = tid; col < ncols; col += block_size) {
            const float xi = xc[col];
            tmp += xi * xi;
        }

        // sum up partial sums
        tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

        const float mean = tmp / ncols;
        const float scale = rsqrtf(mean + eps);

        for (int col = tid; col < ncols; col += block_size) {
            const float xi = xc[col];
            dstc[col] = scale * xi;
        }
    }
}

// the variants of rms_norm_f32_dispatch (norm.cu) for an f32 row without fusion, in its order
enum rms_norm_cat_variant {
    RNC_VEC_32, RNC_VEC_128, RNC_VEC_256, RNC_VEC_512, RNC_VEC_1024, RNC_VEC_1024_4, RNC_1024_LONG,
    RNC_SCALAR_256, RNC_SCALAR_1024,
};

// the choice of rms_norm_f32_dispatch for ggml_rms_norm(x) on its own: the chain's output is a fresh tensor of the
// graph (CUDA buffers are aligned beyond 16 bytes; an in-place output has the alignment of x), so the float4 path is
// taken when ncols is a multiple of 4 and x, its strides are 16-byte aligned
static rms_norm_cat_variant rms_norm_cat_choose(const ggml_tensor * x) {
    const int  ncols = (int) x->ne[0];
    const bool vec   = ncols % 4 == 0 && ncols > 0 && ggml_cuda_is_aligned(x, 4*sizeof(float));
    const int  n4    = ncols / 4;
    if (vec) {
        if (n4 <= 32) {
            return RNC_VEC_32;
        } else if (n4 <= 128) {
            return RNC_VEC_128;
        } else if (n4 <= 256) {
            return RNC_VEC_256;
        } else if (n4 <= 512) {
            return RNC_VEC_512;
        } else if (n4 <= 1024) {
            return RNC_VEC_1024;
        } else if (n4 <= 4096) {
            return RNC_VEC_1024_4;
        }
        return RNC_1024_LONG;
    }
    return ncols < 1024 ? RNC_SCALAR_256 : RNC_SCALAR_1024;
}

#define RMS_NORM_CAT_LAUNCH(BLOCK_SIZE, VPT, VEC) \
    do { \
        const dim3 block_dims(BLOCK_SIZE, 1, 1); \
        const ggml_cuda_kernel_launch_params launch_params{ blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float) : 0, stream }; \
        if (free_fma) { \
            ggml_cuda_kernel_launch(rms_norm_cat_f32<BLOCK_SIZE, VPT, VEC, 0>, launch_params, \
                a, b, dst, ncols_a, ncols_b, stride_a, stride_b, stride_dst, eps, src_first); \
        } else if (sm110_ffma) { \
            ggml_cuda_kernel_launch(rms_norm_cat_f32<BLOCK_SIZE, VPT, VEC, 1>, launch_params, \
                a, b, dst, ncols_a, ncols_b, stride_a, stride_b, stride_dst, eps, src_first); \
        } else { \
            ggml_cuda_kernel_launch(rms_norm_cat_f32<BLOCK_SIZE, VPT, VEC, 2>, launch_params, \
                a, b, dst, ncols_a, ncols_b, stride_a, stride_b, stride_dst, eps, src_first); \
        } \
    } while (0)

static void rms_norm_cat_f32_cuda(
        const rms_norm_cat_variant variant, const dim3 blocks_num,
        const float * a, const float * b, float * dst, const int ncols_a, const int ncols_b,
        const int64_t stride_a, const int64_t stride_b, const int64_t stride_dst, const float eps, const int src_first,
        cudaStream_t stream) {
    static const bool free_fma = [] {
        const char * env = getenv("GGML_CUDA_RMS_NORM_CAT_FREE_FMA");
        return env && atoi(env) != 0;
    }();
    static const bool sm110_ffma = [] {
        const char * env = getenv("GGML_CUDA_RMS_NORM_CAT_SM110_FFMA");
        return env && atoi(env) != 0;
    }();
    switch (variant) {
        case RNC_VEC_32:      RMS_NORM_CAT_LAUNCH(32,   1, true);  break;
        case RNC_VEC_128:     RMS_NORM_CAT_LAUNCH(128,  1, true);  break;
        case RNC_VEC_256:     RMS_NORM_CAT_LAUNCH(256,  1, true);  break;
        case RNC_VEC_512:     RMS_NORM_CAT_LAUNCH(512,  1, true);  break;
        case RNC_VEC_1024:    RMS_NORM_CAT_LAUNCH(1024, 1, true);  break;
        case RNC_VEC_1024_4:  RMS_NORM_CAT_LAUNCH(1024, 4, true);  break;
        case RNC_1024_LONG:   RMS_NORM_CAT_LAUNCH(1024, 1, false); break;
        case RNC_SCALAR_256:  RMS_NORM_CAT_LAUNCH(256,  1, false); break;
        case RNC_SCALAR_1024: RMS_NORM_CAT_LAUNCH(1024, 1, false); break;
    }
}
#undef RMS_NORM_CAT_LAUNCH

void ggml_cuda_op_rms_norm_cat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src_a = dst->src[0];
    const ggml_tensor * src_b = dst->src[1];

    GGML_ASSERT(src_a->type == GGML_TYPE_F32 && src_b->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src_a->nb[0] == sizeof(float) && src_b->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));
    GGML_ASSERT(src_a->nb[1] % sizeof(float) == 0 && src_b->nb[1] % sizeof(float) == 0 && dst->nb[1] % sizeof(float) == 0);
    GGML_ASSERT(src_a->ne[1] == dst->ne[1] && src_b->ne[1] == dst->ne[1]);
    GGML_ASSERT(src_a->ne[0] + src_b->ne[0] == dst->ne[0]);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const int64_t n_rows = dst->ne[1];
    if (n_rows == 0) {
        return;
    }
    GGML_ASSERT(n_rows <= INT_MAX && dst->ne[0] <= INT_MAX);

    const float * a = (const float *) src_a->data;
    const float * b = (const float *) src_b->data;
    float       * d = (float *) dst->data;

    const int     ncols_a    = (int) src_a->ne[0];
    const int     ncols_b    = (int) src_b->ne[0];
    const int64_t stride_a   = src_a->nb[1] / sizeof(float);
    const int64_t stride_b   = src_b->nb[1] / sizeof(float);
    const int64_t stride_dst = dst->nb[1]   / sizeof(float);

    const rms_norm_cat_variant va = rms_norm_cat_choose(src_a);
    const rms_norm_cat_variant vb = rms_norm_cat_choose(src_b);

    cudaStream_t stream = ctx.stream();

    if (va == vb) {
        // both sources take the same variant (Inkling: da = db = 2304, float4 path, block 1024): one launch
        rms_norm_cat_f32_cuda(va, dim3((unsigned int) n_rows, 2, 1), a, b, d, ncols_a, ncols_b,
                stride_a, stride_b, stride_dst, eps, 0, stream);
    } else {
        rms_norm_cat_f32_cuda(va, dim3((unsigned int) n_rows, 1, 1), a, b, d, ncols_a, ncols_b,
                stride_a, stride_b, stride_dst, eps, 0, stream);
        rms_norm_cat_f32_cuda(vb, dim3((unsigned int) n_rows, 1, 1), a, b, d, ncols_a, ncols_b,
                stride_a, stride_b, stride_dst, eps, 1, stream);
    }
}
