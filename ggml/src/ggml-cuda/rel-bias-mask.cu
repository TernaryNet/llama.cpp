#include "common-launch.cuh"
#include "rel-bias-mask.cuh"
#include "convert.cuh"

#define CUDA_REL_BIAS_MASK_BLOCK_SIZE 256

// one thread per key and token: the key's bin and mask value are read once, then for every head the bias (the bin
// n_bins past the table is an implicit zero), minus the optional sink logit (one f32 subtraction, as ggml_sub on the
// table did it), plus the mask in f32, rounded once to the type of dst (the cast of an f32 add, as
// ggml_cast(ggml_add(...)) does it)
// consecutive threads take consecutive keys: the bin, mask and dst accesses are coalesced, and the table reads of one
// head fall on a short run of bins (consecutive distances, or the one extent bin)
template <typename mask_t, typename dst_t>
static __global__ void rel_bias_mask_kernel(
        const char * table, const char * idx, const char * mask, const char * sinks, dst_t * dst,
        const int64_t n_kv, const int64_t n_tq, const int64_t n_tokens, const int n_head, const int64_t n_bins,
        const size_t nbt0, const size_t nbt1, const size_t nbt2,
        const size_t nbi0, const size_t nbi1,
        const size_t nbm0, const size_t nbm1, const size_t nbm3,
        const size_t nbs0, const size_t nbs1,
        const int64_t sd1, const int64_t sd2, const int64_t sd3) {
    ggml_cuda_pdl_lc();

    const int64_t k = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();

    if (k >= n_kv) {
        return;
    }

    for (int64_t t = blockIdx.y; t < n_tokens; t += gridDim.y) {
        const int64_t s = t / n_tq;
        const int64_t j = t - s*n_tq;

        const int32_t b = *(const int32_t *) (idx + k*nbi0 + t*nbi1);
        const float   m = ggml_cuda_cast<float>(*(const mask_t *) (mask + k*nbm0 + j*nbm1 + s*nbm3));

        const bool   in_table = b < n_bins;
        const char * tab      = table + t*nbt2 + (in_table ? b : 0)*nbt0;
        dst_t      * d        = dst + k + j*sd1 + s*sd3;

        for (int h = blockIdx.z; h < n_head; h += gridDim.z) {
            float bias = in_table ? *(const float *) (tab + h*nbt1) : 0.0f;
            if (sinks) {
                bias = bias - *(const float *) (sinks + h*nbs0 + t*nbs1);
            }
            const float v = bias + m;
            d[h*sd2] = ggml_cuda_cast<dst_t>(v);
        }
    }
}

template <typename mask_t, typename dst_t>
static void rel_bias_mask_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * table = dst->src[0];
    const ggml_tensor * idx   = dst->src[1];
    const ggml_tensor * mask  = dst->src[2];
    const ggml_tensor * sinks = dst->src[3]; // optional

    const int64_t n_kv     = dst->ne[0];
    const int64_t n_tq     = dst->ne[1];
    const int64_t n_head   = dst->ne[2];
    const int64_t n_tokens = n_tq*dst->ne[3];

    GGML_ASSERT(dst->nb[0] == sizeof(dst_t));
    GGML_ASSERT(dst->nb[1] % sizeof(dst_t) == 0 && dst->nb[2] % sizeof(dst_t) == 0 && dst->nb[3] % sizeof(dst_t) == 0);
    GGML_ASSERT(n_head <= INT_MAX);

    if (n_kv == 0 || n_tokens == 0 || n_head == 0) {
        return;
    }

    // few blocks (decode: one token, a few key ranges): the heads in parallel too (grid z), every value still computed
    // by one thread, the same way; a block per (key range, token) walking all heads in turn left one token's mask on a
    // handful of blocks. Enough blocks (prefill): the heads in turn, each block reading its bins and mask once.
    // GGML_CUDA_REL_BIAS_MASK_HEAD_SERIAL=1: the heads in turn always
    static const bool heads_serial = [] {
        const char * env = getenv("GGML_CUDA_REL_BIAS_MASK_HEAD_SERIAL");
        return env && atoi(env) != 0;
    }();
    const int64_t nblocks_kv = (n_kv + CUDA_REL_BIAS_MASK_BLOCK_SIZE - 1)/CUDA_REL_BIAS_MASK_BLOCK_SIZE;
    const int64_t nblocks    = nblocks_kv*std::min<int64_t>(n_tokens, 65535);
    const bool    heads_par  = !heads_serial && nblocks < 4*ggml_cuda_info().devices[ctx.device].nsm;
    const dim3 block_dims(CUDA_REL_BIAS_MASK_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims((unsigned int) nblocks_kv, (unsigned int) std::min<int64_t>(n_tokens, 65535),
                         heads_par ? (unsigned int) std::min<int64_t>(n_head, 64) : 1u);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(rel_bias_mask_kernel<mask_t, dst_t>, launch_params,
            (const char *) table->data, (const char *) idx->data, (const char *) mask->data,
            sinks ? (const char *) sinks->data : nullptr, (dst_t *) dst->data,
            n_kv, n_tq, n_tokens, (int) n_head, (int64_t) table->ne[0],
            (size_t) table->nb[0], (size_t) table->nb[1], (size_t) table->nb[2],
            (size_t) idx->nb[0], (size_t) idx->nb[1],
            (size_t) mask->nb[0], (size_t) mask->nb[1], (size_t) mask->nb[3],
            sinks ? (size_t) sinks->nb[0] : (size_t) 0, sinks ? (size_t) sinks->nb[1] : (size_t) 0,
            (int64_t) (dst->nb[1]/sizeof(dst_t)), (int64_t) (dst->nb[2]/sizeof(dst_t)), (int64_t) (dst->nb[3]/sizeof(dst_t)));
}

void ggml_cuda_op_rel_bias_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_type mask_type = dst->src[2]->type;

    if (mask_type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F16) {
        rel_bias_mask_cuda<half, half>(ctx, dst);
    } else if (mask_type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F32) {
        rel_bias_mask_cuda<half, float>(ctx, dst);
    } else if (mask_type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F16) {
        rel_bias_mask_cuda<float, half>(ctx, dst);
    } else if (mask_type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        rel_bias_mask_cuda<float, float>(ctx, dst);
    } else {
        GGML_ABORT("unsupported types");
    }
}
