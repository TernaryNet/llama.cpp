#include "common-launch.cuh"
#include "mm-small-k.cuh"
#include "convert.cuh"

#include <cstdlib>

// one thread per column n of dst: dst[n, m] = sum_k x[m, k] * y[n, k]
template <typename T>
static __global__ void mul_mat_small_k(
        const T * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int K, const int M, const int64_t N, const int64_t s01, const int64_t s11, const int64_t sd1) {
    const int64_t n = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (n >= N) {
        return;
    }

    float yv[MM_SMALL_K_MAX_K];
#pragma unroll
    for (int k = 0; k < MM_SMALL_K_MAX_K; ++k) {
        yv[k] = k < K ? y[n*s11 + k] : 0.0f;
    }

    for (int m = 0; m < M; ++m) {
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < MM_SMALL_K_MAX_K; ++k) {
            if (k < K) {
                acc += ggml_cuda_cast<float>(x[m*s01 + k]) * yv[k];
            }
        }
        dst[n*sd1 + m] = acc;
    }
}

template <typename T>
static void mul_mat_small_k_cuda(
        const T * x, const float * y, float * dst, const int K, const int M, const int64_t N,
        const int64_t s01, const int64_t s11, const int64_t sd1, cudaStream_t stream) {
    constexpr int block_size = 256;
    const dim3 grid((N + block_size - 1) / block_size);
    mul_mat_small_k<<<grid, block_size, 0, stream>>>(x, y, dst, K, M, N, s01, s11, sd1);
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_should_use_mm_small_k(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_BF16) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[0] < 1 || src0->ne[0] > MM_SMALL_K_MAX_K || src0->ne[1] > MM_SMALL_K_MAX_M) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    // elements along K must be contiguous, rows and columns may be strided
    if (src0->nb[0] != ggml_type_size(src0->type) || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (src0->nb[1] % ggml_type_size(src0->type) != 0 || src1->nb[1] % sizeof(float) != 0 || dst->nb[1] % sizeof(float) != 0) {
        return false;
    }
    return true;
}

void ggml_cuda_mul_mat_small_k(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(dst->ne[0] == src0->ne[1] && dst->ne[1] == src1->ne[1] && src0->ne[0] == src1->ne[0]);

    const int     K = (int) src0->ne[0];
    const int     M = (int) src0->ne[1];
    const int64_t N = src1->ne[1];
    if (N == 0 || M == 0) {
        return;
    }

    const int64_t s01 = src0->nb[1] / ggml_type_size(src0->type);
    const int64_t s11 = src1->nb[1] / sizeof(float);
    const int64_t sd1 = dst->nb[1]  / sizeof(float);

    const float * y = (const float *) src1->data;
    float       * d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    switch (src0->type) {
        case GGML_TYPE_F32:
            mul_mat_small_k_cuda((const float *) src0->data, y, d, K, M, N, s01, s11, sd1, stream);
            break;
        case GGML_TYPE_F16:
            mul_mat_small_k_cuda((const half *) src0->data, y, d, K, M, N, s01, s11, sd1, stream);
            break;
        case GGML_TYPE_BF16:
            mul_mat_small_k_cuda((const nv_bfloat16 *) src0->data, y, d, K, M, N, s01, s11, sd1, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

#define MM_SHORT_ROWS_MAX_K      32
#define MM_SHORT_ROWS_BLOCK_SIZE 256
#define MM_SHORT_ROWS_MAX_VALUES ((int64_t) 1 << 18)

static __global__ void mul_mat_short_rows_f32(
        const float * GGML_CUDA_RESTRICT x, const float * GGML_CUDA_RESTRICT y, float * GGML_CUDA_RESTRICT dst,
        const int K, const uint32_t nrows, const uint32_t n) {
    ggml_cuda_pdl_lc();
    const uint32_t i = blockIdx.x*blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    if (i >= n) {
        return;
    }

    const uint32_t col = i / nrows;
    const uint32_t row = i - col*nrows;

    const float * xr = x + (size_t) row*K;
    const float * yc = y + (size_t) col*K;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += xr[k]*yc[k];
    }
    dst[i] = sum;
}

bool ggml_cuda_mul_mat_short_rows(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_MUL_MAT_SHORT_K");
        return env == nullptr || atoi(env) != 0;
    }();
    if (!enabled || src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    // one matrix, any number of columns over dims 1..3, all contiguous
    if (src0->ne[0] > MM_SHORT_ROWS_MAX_K || src0->ne[2] != 1 || src0->ne[3] != 1 ||
            !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int64_t K     = src0->ne[0];
    const int64_t nrows = src0->ne[1];
    const int64_t ncols = src1->ne[1]*src1->ne[2]*src1->ne[3];
    const int64_t n     = nrows*ncols;
    if (src1->ne[0] != K || dst->ne[0] != nrows || ggml_nelements(dst) != n || n <= 0 || n > MM_SHORT_ROWS_MAX_VALUES) {
        return false;
    }

    const dim3 grid((uint32_t) ((n + MM_SHORT_ROWS_BLOCK_SIZE - 1) / MM_SHORT_ROWS_BLOCK_SIZE), 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(grid, dim3(MM_SHORT_ROWS_BLOCK_SIZE, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(mul_mat_short_rows_f32, launch_params, (const float *) src0->data, (const float *) src1->data,
            (float *) dst->data, (int) K, (uint32_t) nrows, (uint32_t) n);
    return true;
}
