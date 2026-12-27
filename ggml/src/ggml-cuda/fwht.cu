#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "fwht.cuh"
#include "quantize.cuh"
#include "unary.cuh"

// wide FWHT blocks use one row per thread block with this many threads
#define GGML_CUDA_FWHT_BLOCK_NT 256

// ext (fork): the rotation of a weight's input in one kernel. signs: if not null, the input is first multiplied by
// signs[e % n_signs] (e the element's index in src, n_signs a multiple of N: the MUL of build_hadamard_input). y: if
// not null, the q8_1 form of the output goes there as well (ggml_cuda_q8_1_cache layout, 32 consecutive elements a
// block: each 32 lanes of a warp hold one such block per register, so a warp of 64 lanes holds two).
template <int N, typename T, bool ext = false>
__launch_bounds__(4*ggml_cuda_get_physical_warp_size(), 1)
__global__ void fwht_cuda(const T * src, float * dst, const int64_t n_rows, const float scale,
        const float * signs, const int64_t n_signs, block_q8_1 * y) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;

    if (r >= n_rows) {
        return;
    }

    src += r * N;
    dst += r * N;

    static constexpr int el_w = N / warp_size;
    float     reg[el_w];
    const int lane = threadIdx.x;

    ggml_cuda_pdl_sync();
    if constexpr (ext) {
        if (signs != nullptr) {
            signs += (r % (n_signs / N)) * N;
#pragma unroll
            for (int i = 0; i < el_w; ++i) {
                reg[i] = (ggml_cuda_cast<float>(src[i * warp_size + lane]) * signs[i * warp_size + lane]) * scale;
            }
        } else {
#pragma unroll
            for (int i = 0; i < el_w; ++i) {
                reg[i] = ggml_cuda_cast<float>(src[i * warp_size + lane]) * scale;
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < el_w; ++i) {
            reg[i] = ggml_cuda_cast<float>(src[i * warp_size + lane]) * scale;
        }
    }

#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; j++) {
            const float val  = reg[j];
            const float val2 = ggml_cuda_shfl_xor(val, h, warp_size);

            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

#pragma unroll
    for (int h = warp_size; h < N; h *= 2) {
        const int step = h / warp_size;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];

                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        dst[i * warp_size + lane] = reg[i];
    }

    if constexpr (ext) {
        static_assert(warp_size % QK8_1 == 0, "fwht_cuda: whole q8_1 blocks per warp register");
        if (y != nullptr) {
#pragma unroll
            for (int i = 0; i < el_w; ++i) {
                ggml_cuda_q8_1_emit_lane(y, r * (N / QK8_1) + i * (warp_size / QK8_1) + lane / QK8_1, lane % QK8_1, reg[i]);
            }
        }
    }
}

// the stages of fwht_cuda_block on the N / NT values a thread holds (s: N floats of shared memory, free to write)
template <int N, int NT>
static __device__ __forceinline__ void fwht_block_stages(float * reg, float * s, const int tid, const int lane) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int NE        = N / NT;

    // stages within a warp: partner differs in the lane bits
#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = ggml_cuda_shfl_xor(val, h, warp_size);
            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

    // stages across warps: partner differs in the thread-index bits above the lane
#pragma unroll
    for (int h = warp_size; h < NT; h *= 2) {
#pragma unroll
        for (int j = 0; j < NE; j++) {
            s[j * NT + tid] = reg[j];
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = s[j * NT + (tid ^ h)];
            reg[j] = (tid & h) == 0 ? val + val2 : val2 - val;
        }
        __syncthreads();
    }

    // stages above the block width: partner is another register of the same thread
#pragma unroll
    for (int h = NT; h < N; h *= 2) {
        const int step = h / NT;
#pragma unroll
        for (int j = 0; j < NE; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }
}

// Wide blocks: one row per thread block instead of per warp, so each thread keeps N/NT
// values rather than N/32. Stages below the warp width still shuffle, those up to the
// block width go through shared memory, and the rest stay in registers.
template <int N, int NT, typename T, bool ext = false>
__launch_bounds__(NT, 1)
__global__ void fwht_cuda_block(const T * src, float * dst, const int64_t n_rows, const float scale,
        const float * signs, const int64_t n_signs, block_q8_1 * y) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int NE        = N / NT;
    static_assert(NE >= 1 && N % NT == 0 && NT % warp_size == 0, "bad FWHT block shape");

    __shared__ float s[N];

    const int64_t r = blockIdx.x;
    if (r >= n_rows) {
        return;
    }

    src += r * N;
    dst += r * N;

    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;

    ggml_cuda_pdl_sync();

    float reg[NE];
    if constexpr (ext) {
        if (signs != nullptr) {
            signs += (r % (n_signs / N)) * N;
#pragma unroll
            for (int i = 0; i < NE; ++i) {
                reg[i] = (ggml_cuda_cast<float>(src[i * NT + tid]) * signs[i * NT + tid]) * scale;
            }
        } else {
#pragma unroll
            for (int i = 0; i < NE; ++i) {
                reg[i] = ggml_cuda_cast<float>(src[i * NT + tid]) * scale;
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < NE; ++i) {
            reg[i] = ggml_cuda_cast<float>(src[i * NT + tid]) * scale;
        }
    }

    fwht_block_stages<N, NT>(reg, s, tid, lane);

#pragma unroll
    for (int i = 0; i < NE; ++i) {
        dst[i * NT + tid] = reg[i];
    }

    if constexpr (ext) {
        static_assert(warp_size % QK8_1 == 0, "fwht_cuda_block: whole q8_1 blocks per warp register");
        if (y != nullptr) {
#pragma unroll
            for (int i = 0; i < NE; ++i) {
                ggml_cuda_q8_1_emit_lane(y, r * (N / QK8_1) + i * (NT / QK8_1) + tid / QK8_1, tid % QK8_1, reg[i]);
            }
        }
    }
}

// fork: the normed and gated output heads of the gated delta net (rms_norm_mul_silu_f32 of norm.cu) and the rotation of
// the input of the weight that reads them (fwht_cuda_block with the signs and the q8_1 output) in one kernel. A block
// makes one row of N values of the transform; each of its warps norms and gates one row of FWHT_GDN_OUT_COLS values as
// the warp of rms_norm_mul_silu_f32 does (4 values a lane), the rows meet in shared memory in the element order of the
// transform, and the transform runs on them with the arithmetic of fwht_cuda_block. These are the values the two
// kernels write; the normed rows themselves are not written.
#define FWHT_GDN_OUT_COLS 128

template <int N, bool silu>
__launch_bounds__(GGML_CUDA_FWHT_BLOCK_NT, 1)
static __global__ void rms_norm_mul_silu_fwht_f32(const float * x, const float * mul, const float * z, float * dst, block_q8_1 * y,
        const int64_t stride_row, const int mul_nrows, const int64_t mul_stride_row, const float eps,
        const int nrows_tok, const int64_t z_stride_tok, const float scale, const float * signs, const int64_t n_signs) {
    // written for warps of 32 lanes. A build with wider warps makes the kernel as well, but the callers check the device
    // and do not launch it there.
    constexpr int warp_size = WARP_SIZE;
    if constexpr (ggml_cuda_get_physical_warp_size() != warp_size) {
        NO_DEVICE_CODE;
        return;
    }
    constexpr int NT        = GGML_CUDA_FWHT_BLOCK_NT;
    constexpr int NE        = N / NT;
    constexpr int ncols     = FWHT_GDN_OUT_COLS;
    static_assert(warp_size == QK8_1 && ncols == 4 * warp_size && N == (NT / warp_size) * ncols, "bad shape of the fused norm and FWHT");

    __shared__ float s[N];

    const int64_t r    = blockIdx.x;
    const int     tid  = threadIdx.x;
    const int     lane = tid % warp_size;
    const int     wid  = tid / warp_size;
    // the row of the norm this warp makes
    const int     row  = r * (N / ncols) + wid;

    ggml_cuda_pdl_sync();

    {
        const float4 xs = ((const float4 *) (x + row*stride_row))[lane];

        float tmp = 0.0f;
        tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
        tmp = warp_reduce_sum(tmp);
        const float rscale = rsqrtf(tmp / ncols + eps);

        float4 v = make_float4(rscale*xs.x, rscale*xs.y, rscale*xs.z, rscale*xs.w);
        const float4 m = ((const float4 *) (mul + (row % mul_nrows)*mul_stride_row))[lane];
        v.x *= m.x;
        v.y *= m.y;
        v.z *= m.z;
        v.w *= m.w;

        const float4 zs = ((const float4 *) (z + (int64_t) (row / nrows_tok)*z_stride_tok + (int64_t) (row % nrows_tok)*ncols))[lane];
        if constexpr (silu) {
            v.x = ggml_cuda_op_silu_single(zs.x) * v.x;
            v.y = ggml_cuda_op_silu_single(zs.y) * v.y;
            v.z = ggml_cuda_op_silu_single(zs.z) * v.z;
            v.w = ggml_cuda_op_silu_single(zs.w) * v.w;
        } else {
            // op_sigmoid of unary.cu
            v.x = (1.0f / (1.0f + expf(-zs.x))) * v.x;
            v.y = (1.0f / (1.0f + expf(-zs.y))) * v.y;
            v.z = (1.0f / (1.0f + expf(-zs.z))) * v.z;
            v.w = (1.0f / (1.0f + expf(-zs.w))) * v.w;
        }
        float * sv = s + wid*ncols + 4*lane;
        sv[0] = v.x;
        sv[1] = v.y;
        sv[2] = v.z;
        sv[3] = v.w;
    }
    __syncthreads();

    dst   += r * N;
    signs += (r % (n_signs / N)) * N;

    float reg[NE];
#pragma unroll
    for (int i = 0; i < NE; ++i) {
        reg[i] = (s[i * NT + tid] * signs[i * NT + tid]) * scale;
    }
    // the stages write the shared memory again
    __syncthreads();

    fwht_block_stages<N, NT>(reg, s, tid, lane);

#pragma unroll
    for (int i = 0; i < NE; ++i) {
        dst[i * NT + tid] = reg[i];
    }

    if (y != nullptr) {
#pragma unroll
        for (int i = 0; i < NE; ++i) {
            ggml_cuda_q8_1_emit_lane(y, r * (N / QK8_1) + i * (NT / QK8_1) + wid, lane, reg[i]);
        }
    }
}

bool ggml_cuda_rms_norm_mul_silu_fwht_supported(const ggml_tensor * rms_norm, const ggml_tensor * rot, const ggml_tensor * signs) {
    // a warp of the kernel norms one row of FWHT_GDN_OUT_COLS values, 4 a lane: 32 lanes. On a device with wider warps
    // the two kernels run one after the other.
    if (ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size != WARP_SIZE) {
        return false;
    }
    const ggml_tensor * x = rms_norm->src[0];
    constexpr int64_t   n = (GGML_CUDA_FWHT_BLOCK_NT / WARP_SIZE) * FWHT_GDN_OUT_COLS;
    // whole rows of the transform a token, the signs one run of such rows
    return x->ne[0] == FWHT_GDN_OUT_COLS && rot->ne[0] == n && rot->type == GGML_TYPE_F32 && ggml_is_contiguous(rot) &&
           ggml_nelements(rot) == ggml_nelements(x) && (x->ne[0] * x->ne[1]) % n == 0 &&
           signs->type == GGML_TYPE_F32 && ggml_is_contiguous(signs) && ggml_nelements(signs) % n == 0 &&
           ggml_nelements(x) % ggml_nelements(signs) == 0 && (x->ne[0] * x->ne[1]) % ggml_nelements(signs) == 0;
}

void ggml_cuda_op_rms_norm_mul_silu_fwht(ggml_backend_cuda_context & ctx, const ggml_tensor * rms_norm, const ggml_tensor * mul,
        const ggml_tensor * z, ggml_tensor * rot, const ggml_tensor * signs, void * dst_q8_1, const bool silu) {
    GGML_ASSERT(ggml_cuda_rms_norm_mul_silu_fwht_supported(rms_norm, rot, signs));
    const ggml_tensor * x     = rms_norm->src[0];
    const ggml_tensor * gamma = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
    constexpr int       n     = (GGML_CUDA_FWHT_BLOCK_NT / WARP_SIZE) * FWHT_GDN_OUT_COLS;

    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const dim3 blocks_num(ggml_nelements(rot) / n, 1, 1);
    const dim3 block_dims(GGML_CUDA_FWHT_BLOCK_NT, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params{ blocks_num, block_dims, 0, ctx.stream() };
    const float scale = 1 / sqrtf(n);
    if (silu) {
        ggml_cuda_kernel_launch(rms_norm_mul_silu_fwht_f32<n, true>, launch_params,
                (const float *) x->data, (const float *) gamma->data, (const float *) z->data, (float *) rot->data, (block_q8_1 *) dst_q8_1,
                (int64_t) (x->nb[1] / sizeof(float)), (int) gamma->ne[1], (int64_t) (gamma->nb[1] / sizeof(float)), eps,
                (int) x->ne[1], (int64_t) (z->nb[2] / sizeof(float)), scale, (const float *) signs->data, (int64_t) ggml_nelements(signs));
    } else {
        ggml_cuda_kernel_launch(rms_norm_mul_silu_fwht_f32<n, false>, launch_params,
                (const float *) x->data, (const float *) gamma->data, (const float *) z->data, (float *) rot->data, (block_q8_1 *) dst_q8_1,
                (int64_t) (x->nb[1] / sizeof(float)), (int) gamma->ne[1], (int64_t) (gamma->nb[1] / sizeof(float)), eps,
                (int) x->ne[1], (int64_t) (z->nb[2] / sizeof(float)), scale, (const float *) signs->data, (int64_t) ggml_nelements(signs));
    }
}

template <int N, typename T>
static void fwht_launch(const ggml_cuda_kernel_launch_params & launch_params, const T * src_d, float * dst_d,
        const int64_t rows, const float scale, const float * signs, const int64_t n_signs, block_q8_1 * y) {
    if (signs != nullptr || y != nullptr) {
        ggml_cuda_kernel_launch(fwht_cuda<N, T, true>, launch_params, src_d, dst_d, rows, scale, signs, n_signs, y);
    } else {
        ggml_cuda_kernel_launch(fwht_cuda<N, T, false>, launch_params, src_d, dst_d, rows, scale, signs, n_signs, y);
    }
}

template <int N, int NT, typename T>
static void fwht_block_launch(const ggml_cuda_kernel_launch_params & launch_params, const T * src_d, float * dst_d,
        const int64_t rows, const float scale, const float * signs, const int64_t n_signs, block_q8_1 * y) {
    if (signs != nullptr || y != nullptr) {
        ggml_cuda_kernel_launch(fwht_cuda_block<N, NT, T, true>, launch_params, src_d, dst_d, rows, scale, signs, n_signs, y);
    } else {
        ggml_cuda_kernel_launch(fwht_cuda_block<N, NT, T, false>, launch_params, src_d, dst_d, rows, scale, signs, n_signs, y);
    }
}

template <typename T>
static bool ggml_cuda_op_fwht_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst,
        const float * signs, const int64_t n_signs, block_q8_1 * y) {
    const int     n    = dst->ne[0];
    const int64_t rows = ggml_nrows(dst);

    const T *     src_d = (const T *) src->data;
    float *       dst_d = (float *) dst->data;

    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int rows_per_block = 4;

    const int64_t num_blocks = (rows + rows_per_block - 1) / rows_per_block;

    cudaStream_t                         stream = ctx.stream();
    dim3                                 grid_dims(num_blocks, 1, 1);
    dim3                                 block_dims(warp_size, rows_per_block, 1);
    const ggml_cuda_kernel_launch_params launch_params =
        ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);

    const float scale = 1 / sqrtf(n);

    switch (n) {
        case 64:
            fwht_launch<64, T>(launch_params, src_d, dst_d, rows, scale, signs, n_signs, y);
            return true;
        case 128:
            fwht_launch<128, T>(launch_params, src_d, dst_d, rows, scale, signs, n_signs, y);
            return true;
        case 256:
            fwht_launch<256, T>(launch_params, src_d, dst_d, rows, scale, signs, n_signs, y);
            return true;
        case 512:
            fwht_launch<512, T>(launch_params, src_d, dst_d, rows, scale, signs, n_signs, y);
            return true;
        default:
            break;
    }

    // wide blocks: one row per thread block
    {
        constexpr int nt = GGML_CUDA_FWHT_BLOCK_NT;

        dim3 grid_dims_w(rows, 1, 1);
        dim3 block_dims_w(nt, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params_w =
            ggml_cuda_kernel_launch_params(grid_dims_w, block_dims_w, 0, stream);

        switch (n) {
            case 1024:
                fwht_block_launch<1024, nt, T>(launch_params_w, src_d, dst_d, rows, scale, signs, n_signs, y);
                return true;
            case 2048:
                fwht_block_launch<2048, nt, T>(launch_params_w, src_d, dst_d, rows, scale, signs, n_signs, y);
                return true;
            case 4096:
                fwht_block_launch<4096, nt, T>(launch_params_w, src_d, dst_d, rows, scale, signs, n_signs, y);
                return true;
#if !defined(GGML_USE_MUSA)
            // 32 KB of shared memory, above the MUSA limit; falls back there
            case 8192:
                fwht_block_launch<8192, nt, T>(launch_params_w, src_d, dst_d, rows, scale, signs, n_signs, y);
                return true;
#endif // !defined(GGML_USE_MUSA)
            default:
                return false;
        }
    }
}

bool ggml_cuda_op_fwht_supported(const int64_t n) {
    switch (n) {
        case 64: case 128: case 256: case 512: case 1024: case 2048: case 4096:
#if !defined(GGML_USE_MUSA)
        case 8192:
#endif // !defined(GGML_USE_MUSA)
            return true;
        default:
            return false;
    }
}

bool ggml_cuda_op_mul_mat_use_fwht(const struct ggml_tensor * op) {
    const struct ggml_tensor * a = op->src[0];
    const struct ggml_tensor * b = op->src[1];

    return op->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
           a->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
           (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_F16) && ggml_is_contiguous(b) && ggml_is_contiguous(op) &&
           ggml_are_same_shape(b, op);
}

bool ggml_cuda_op_fwht(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst,
        const ggml_tensor * signs, void * dst_q8_1) {
    // src may be the input before its reshape to rows of the transform's size (the fused sign multiply): same elements
    GGML_ASSERT(ggml_nelements(src) == ggml_nelements(dst));
    if (!ggml_is_contiguous(src) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32) {
        return false;
    }

    const float * signs_d = signs ? (const float *) signs->data : nullptr;
    const int64_t n_signs = signs ? ggml_nelements(signs) : 0;
    GGML_ASSERT(signs == nullptr || (signs->type == GGML_TYPE_F32 && ggml_is_contiguous(signs) && n_signs % dst->ne[0] == 0));

    switch (src->type) {
        case GGML_TYPE_F32:
            return ggml_cuda_op_fwht_impl<float>(ctx, src, dst, signs_d, n_signs, (block_q8_1 *) dst_q8_1);
        case GGML_TYPE_F16:
            return ggml_cuda_op_fwht_impl<half>(ctx, src, dst, signs_d, n_signs, (block_q8_1 *) dst_q8_1);
        default:
            return false;
    }
}
