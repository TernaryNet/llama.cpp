#include <algorithm>
#include <cstdint>
#include <cstdlib>

#include "argmax.cuh"
#include "common.cuh"
#include "sum.cuh"

static __global__ void argmax_f32(const float * __restrict__ x, int32_t * __restrict__ dst, const int64_t ncols) {
    const int64_t row = blockIdx.x;

    float maxval = -FLT_MAX;
    int   argmax = -1;
    const float * rowx = x + row * ncols;

    for (int32_t col = threadIdx.x; col < ncols; col += blockDim.x) {
        const float val = rowx[col];
        if (val > maxval) {
            maxval = val;
            argmax = col;
        }
    }

#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
        const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
        if (val > maxval) {
            maxval = val;
            argmax = col;
        }
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    if (n_warps > 1) {
        constexpr int    max_warps = 1024 / WARP_SIZE;
        __shared__ float shared_maxval[max_warps];
        __shared__ int   shared_argmax[max_warps];
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
        }

        __syncthreads();

        if (warp_id == 0) {
            if (lane_id < n_warps) {
                maxval = shared_maxval[lane_id];
                argmax = shared_argmax[lane_id];
            }
#pragma unroll
            for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
                const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
                const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
                if (val > maxval) {
                    maxval = val;
                    argmax = col;
                }
            }
        }
    }

    if (warp_id == 0 && lane_id == 0) {
        dst[row] = argmax;
    }
}

// fork: a long row in two stages. argmax_f32 gives a row one block, whose threads walk the row in strides: a vocabulary
// of 200,058 logits is 196 trips of 1,024 threads on one SM (38 us on an H100, and Inkling's DSpark draft chain waits
// for one per drafted token). Here each block takes ARGMAX_CHUNK columns of the row (4 trips of 512 threads), the
// blocks spread over the SMs, and a second kernel reduces the chunk maxima. Of equal maxima the lowest index wins
// (argmax_f32 leaves a tie to the order of its reductions). GGML_CUDA_ARGMAX_CHUNKS=0: one block a row, as before.
#define ARGMAX_CHUNK         2048
#define ARGMAX_CHUNK_THREADS 512
#define ARGMAX_CHUNK_MIN     16384

static __device__ __forceinline__ void argmax_take(float & maxval, int & argmax, const float val, const int col) {
    if (val > maxval || (val == maxval && col >= 0 && argmax >= 0 && col < argmax)) {
        maxval = val;
        argmax = col;
    }
}

// the maximum of a block's threads (maxval, argmax per thread) in thread 0
static __device__ __forceinline__ void argmax_block_reduce(float & maxval, int & argmax, float * shared_maxval, int * shared_argmax) {
#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
        const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
        argmax_take(maxval, argmax, val, col);
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    if (n_warps > 1) {
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
        }

        __syncthreads();

        if (warp_id == 0) {
            maxval = lane_id < n_warps ? shared_maxval[lane_id] : -FLT_MAX;
            argmax = lane_id < n_warps ? shared_argmax[lane_id] : -1;
#pragma unroll
            for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
                const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
                const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
                argmax_take(maxval, argmax, val, col);
            }
        }
    }
}

// block (c, row): the maximum of columns [c*ARGMAX_CHUNK, (c + 1)*ARGMAX_CHUNK) of the row
static __global__ void argmax_f32_chunks(const float * __restrict__ x, float * __restrict__ vals, int32_t * __restrict__ idxs,
        const int64_t ncols, const int nchunks) {
    const int64_t row  = blockIdx.y;
    const int64_t col0 = (int64_t) blockIdx.x*ARGMAX_CHUNK;
    const int64_t col1 = col0 + ARGMAX_CHUNK < ncols ? col0 + ARGMAX_CHUNK : ncols;
    const float * rowx = x + row*ncols;

    float maxval = -FLT_MAX;
    int   argmax = -1;
    for (int64_t col = col0 + threadIdx.x; col < col1; col += blockDim.x) {
        const float val = rowx[col];
        if (val > maxval) {
            maxval = val;
            argmax = (int) col;
        }
    }

    __shared__ float shared_maxval[1024 / WARP_SIZE];
    __shared__ int   shared_argmax[1024 / WARP_SIZE];
    argmax_block_reduce(maxval, argmax, shared_maxval, shared_argmax);

    if (threadIdx.x == 0) {
        vals[row*nchunks + blockIdx.x] = maxval;
        idxs[row*nchunks + blockIdx.x] = argmax;
    }
}

// block row: the maximum of the row's chunk maxima
static __global__ void argmax_f32_merge(const float * __restrict__ vals, const int32_t * __restrict__ idxs, int32_t * __restrict__ dst,
        const int nchunks) {
    const int64_t row = blockIdx.x;

    float maxval = -FLT_MAX;
    int   argmax = -1;
    for (int c = threadIdx.x; c < nchunks; c += blockDim.x) {
        argmax_take(maxval, argmax, vals[row*nchunks + c], idxs[row*nchunks + c]);
    }

    __shared__ float shared_maxval[1024 / WARP_SIZE];
    __shared__ int   shared_argmax[1024 / WARP_SIZE];
    argmax_block_reduce(maxval, argmax, shared_maxval, shared_argmax);

    if (threadIdx.x == 0) {
        dst[row] = argmax;
    }
}

static bool ggml_cuda_argmax_chunks_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_ARGMAX_CHUNKS");
        return !(env && atoi(env) == 0);
    }();
    return enabled;
}

void ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);

    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t ne00  = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    const float * src0_d = (const float *) src0->data;
    int32_t     * dst_d  = (int32_t     *) dst->data;

    cudaStream_t stream = ctx.stream();

    if (ne00 >= ARGMAX_CHUNK_MIN && ne00 <= INT32_MAX && nrows <= 65535 && ggml_cuda_argmax_chunks_enabled()) {
        const int nchunks = (int) ((ne00 + ARGMAX_CHUNK - 1) / ARGMAX_CHUNK);
        ggml_cuda_pool_alloc<float>   vals(ctx.pool(), (size_t) nrows*nchunks);
        ggml_cuda_pool_alloc<int32_t> idxs(ctx.pool(), (size_t) nrows*nchunks);

        argmax_f32_chunks<<<dim3(nchunks, nrows, 1), dim3(ARGMAX_CHUNK_THREADS, 1, 1), 0, stream>>>(src0_d, vals.get(), idxs.get(), ne00, nchunks);

        const int merge_threads = std::min(1024, (nchunks + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE);
        argmax_f32_merge<<<dim3(nrows, 1, 1), dim3(merge_threads, 1, 1), 0, stream>>>(vals.get(), idxs.get(), dst_d, nchunks);
        return;
    }

    const int64_t num_blocks = nrows;
    const int64_t num_threads = std::min<int64_t>(1024, (ne00 + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE);
    const dim3 blocks_dim(num_threads, 1, 1);
    const dim3 blocks_num(num_blocks, 1, 1);

    argmax_f32<<<blocks_num, blocks_dim, 0, stream>>>(src0_d, dst_d, ne00);
}
