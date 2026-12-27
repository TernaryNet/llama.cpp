#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "depth-mix.cuh"

#include <cstdlib>
#include <cstring>

// GGML_OP_DEPTH_MIX, the op of ggml_depth_mix (the doc comment in ggml.h is the spec). Per token t, the k states
// x_j = states[j][:, t] (length d, in the chain's concat order) and the Q queries w_q:
//
//   s_j          = x_j*rsqrtf(sum_i x_j[i]^2/d + eps)    as rms_norm_f32
//   z[j, q]      = dot(s_j, w_q)                          an fp32 block reduction
//   p[:, q]      = softmax_j(z[:, q]*scale)               as soft_max_f32: max, expf(v - max), its warp sum, times 1/sum
//   out[:, q, t] = sum_j s_j*p[j, q]                      an fmaf chain over j in order, from 0
//
// Not bit for bit with today's CUDA chain (concat, rms_norm, repeat, mul_mat, soft_max, cont(transpose), mul_mat): the
// chain's two matmuls run in mul_mat_vec_f or cuBLAS, whose summation orders a kernel cannot copy in general. It is
// tested against a tolerance.
//
// Two kernels:
//   depth_mix_f32_vec      d % 4 == 0, d <= 4096, every row 16-byte aligned (the model's case): one block per token
//                          (or per token and query at small T). Each thread holds NV float4 of every state row in
//                          registers, so each state row is read from memory once and each output row written once:
//                          the op moves (k + Q)*d*4 bytes per token, which is what makes T = 512 bandwidth bound.
//   depth_mix_f32_generic  any d, any alignment: scalar, one block per (token, query), the state rows read three times
//                          (the second and third from L1/L2).
//
// GGML_CUDA_DEPTH_MIX (tuning and testing only, read once): a comma list of "generic" (always the scalar kernel, e.g.
// to run test-backend-ops through it), "nv2" (2 float4 per thread even where 1 fits, d <= 2048), "qb1" (a block per
// token and query) / "qb4" (a block per token, the queries 4 at a time).

#define DEPTH_MIX_MAX_K   (GGML_MAX_SRC - 1)
#define DEPTH_MIX_VEC_THR 512   // the vector kernel's most threads per block: up to 128 registers per thread
#define DEPTH_MIX_GEN_THR 256

struct depth_mix_states {
    const char * data[DEPTH_MIX_MAX_K];
    int64_t      nb1 [DEPTH_MIX_MAX_K]; // row stride in bytes
};

// N block sums at once; each one is block_reduce<SUM>'s arithmetic (warp_reduce_sum, the warp totals through shared
// memory, warp_reduce_sum of those with 0 past the last warp). Every thread gets the N totals.
template <int N>
static __device__ __forceinline__ void depth_mix_block_sum(float (&v)[N], float (*buf)[WARP_SIZE]) {
#pragma unroll
    for (int n = 0; n < N; ++n) {
        v[n] = warp_reduce_sum(v[n]);
    }
    const int n_warps = blockDim.x / WARP_SIZE;
    if (n_warps > 1) {
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
#pragma unroll
            for (int n = 0; n < N; ++n) {
                buf[n][warp_id] = v[n];
            }
        }
        __syncthreads();
#pragma unroll
        for (int n = 0; n < N; ++n) {
            v[n] = warp_reduce_sum(lane_id < n_warps ? buf[n][lane_id] : 0.0f);
        }
    }
}

// soft_max_f32 on a row of K <= 32 values runs one warp, value j in lane j, and sums with warp_reduce_sum (an xor
// butterfly); every lane ends with this tree's value (the levels above the K values add +0.0f, exact here)
template <int K>
static __device__ __forceinline__ float depth_mix_softmax_sum(const float (&e)[K]) {
    constexpr int W = K <= 1 ? 1 : K <= 2 ? 2 : K <= 4 ? 4 : K <= 8 ? 8 : 16;
    float a[W];
#pragma unroll
    for (int i = 0; i < W; ++i) {
        a[i] = 0.0f;
    }
#pragma unroll
    for (int i = 0; i < K; ++i) {
        a[i] = e[i];
    }
#pragma unroll
    for (int m = W/2; m > 0; m >>= 1) {
#pragma unroll
        for (int i = 0; i < m; ++i) {
            a[i] += a[i + m];
        }
    }
    return a[0];
}

// in place: the scores p[j] become softmax_j(p[j]*scale), as soft_max_f32 without mask and sinks
template <int K>
static __device__ __forceinline__ void depth_mix_softmax(float (&p)[K], const float scale) {
    float max_val = -INFINITY;
#pragma unroll
    for (int j = 0; j < K; ++j) {
        p[j]    = p[j]*scale;
        max_val = fmaxf(max_val, p[j]);
    }
#pragma unroll
    for (int j = 0; j < K; ++j) {
        p[j] = expf(p[j] - max_val);
    }
    const float inv_sum = 1.0f / depth_mix_softmax_sum<K>(p);
#pragma unroll
    for (int j = 0; j < K; ++j) {
        p[j] = p[j] * inv_sum;
    }
}

// one block per token t = blockIdx.x and query group: queries q0 = blockIdx.y*QB + n*gridDim.y*QB, QB at a time.
// float4 i = tid + v*blockDim.x (v < NV) of every state row lives in registers from the load to the weighted sum.
template <int K, int NV, int QB>
static __global__ void __launch_bounds__(DEPTH_MIX_VEC_THR) depth_mix_f32_vec(
        const depth_mix_states st, const float * query, float * dst,
        const int d, const int Q, const float eps, const float scale) {
    ggml_cuda_pdl_lc();

    const int64_t t   = blockIdx.x;
    const int     tid = threadIdx.x;
    const int     nth = blockDim.x;
    const int     d4  = d/4;

    __shared__ float buf_ss[K][WARP_SIZE];
    __shared__ float buf_z[K*QB][WARP_SIZE];

    ggml_cuda_pdl_sync();

    float4 x[K][NV];
#pragma unroll
    for (int j = 0; j < K; ++j) {
        const float4 * row = (const float4 *) (st.data[j] + t*st.nb1[j]);
#pragma unroll
        for (int v = 0; v < NV; ++v) {
            const int i = tid + v*nth;
            x[j][v] = i < d4 ? row[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    // rms_norm: the sum of squares (rms_norm_f32's per-thread expression), the block sum, rsqrtf(sum/d + eps); the
    // normalized state s = r*x replaces x (rounded, as the chain stores it)
    {
        float ss[K];
#pragma unroll
        for (int j = 0; j < K; ++j) {
            float tmp = 0.0f;
#pragma unroll
            for (int v = 0; v < NV; ++v) {
                tmp += x[j][v].x*x[j][v].x + x[j][v].y*x[j][v].y + x[j][v].z*x[j][v].z + x[j][v].w*x[j][v].w;
            }
            ss[j] = tmp;
        }
        depth_mix_block_sum<K>(ss, buf_ss);
#pragma unroll
        for (int j = 0; j < K; ++j) {
            const float r = rsqrtf(ss[j] / d + eps);
#pragma unroll
            for (int v = 0; v < NV; ++v) {
                x[j][v] = make_float4(r*x[j][v].x, r*x[j][v].y, r*x[j][v].z, r*x[j][v].w);
            }
        }
    }

    for (int q0 = blockIdx.y*QB; q0 < Q; q0 += gridDim.y*QB) {
        // the scores z[j*QB + qq] = dot(s_j, w_{q0 + qq})
        float z[K*QB];
#pragma unroll
        for (int qq = 0; qq < QB; ++qq) {
            const bool     q_ok = q0 + qq < Q;
            const float4 * w4   = (const float4 *) (query + (int64_t) (q_ok ? q0 + qq : 0)*d);
            float4 w[NV];
#pragma unroll
            for (int v = 0; v < NV; ++v) {
                const int i = tid + v*nth;
                w[v] = q_ok && i < d4 ? w4[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
#pragma unroll
            for (int j = 0; j < K; ++j) {
                float acc = 0.0f;
#pragma unroll
                for (int v = 0; v < NV; ++v) {
                    acc += x[j][v].x*w[v].x + x[j][v].y*w[v].y + x[j][v].z*w[v].z + x[j][v].w*w[v].w;
                }
                z[j*QB + qq] = acc;
            }
        }
        depth_mix_block_sum<K*QB>(z, buf_z);

        // softmax over the k states and the weighted sum, one output row per query
#pragma unroll
        for (int qq = 0; qq < QB; ++qq) {
            const int q = q0 + qq;
            if (q >= Q) {
                break;
            }
            float p[K];
#pragma unroll
            for (int j = 0; j < K; ++j) {
                p[j] = z[j*QB + qq];
            }
            depth_mix_softmax<K>(p, scale);

            float4 * out = (float4 *) (dst + (t*Q + q)*d);
#pragma unroll
            for (int v = 0; v < NV; ++v) {
                const int i = tid + v*nth;
                if (i < d4) {
                    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
                    for (int j = 0; j < K; ++j) {
                        o.x = fmaf(x[j][v].x, p[j], o.x);
                        o.y = fmaf(x[j][v].y, p[j], o.y);
                        o.z = fmaf(x[j][v].z, p[j], o.z);
                        o.w = fmaf(x[j][v].w, p[j], o.w);
                    }
                    out[i] = o;
                }
            }
        }

        if (nth > WARP_SIZE && q0 + (int) gridDim.y*QB < Q) {
            __syncthreads(); // the next group writes buf_z again
        }
    }
}

// any d and alignment: one block per (token, query), scalar, the state rows read once per pass (three passes)
template <int K>
static __global__ void __launch_bounds__(DEPTH_MIX_GEN_THR) depth_mix_f32_generic(
        const depth_mix_states st, const float * query, float * dst,
        const int d, const int Q, const float eps, const float scale) {
    ggml_cuda_pdl_lc();

    const int64_t t   = blockIdx.x;
    const int     tid = threadIdx.x;
    const int     nth = blockDim.x;

    __shared__ float buf_ss[K][WARP_SIZE];
    __shared__ float buf_z[K][WARP_SIZE];

    ggml_cuda_pdl_sync();

    const float * x[K];
#pragma unroll
    for (int j = 0; j < K; ++j) {
        x[j] = (const float *) (st.data[j] + t*st.nb1[j]);
    }

    float r[K];
    {
        float ss[K];
#pragma unroll
        for (int j = 0; j < K; ++j) {
            ss[j] = 0.0f;
        }
        for (int i = tid; i < d; i += nth) {
#pragma unroll
            for (int j = 0; j < K; ++j) {
                const float xi = x[j][i];
                ss[j] += xi * xi;
            }
        }
        depth_mix_block_sum<K>(ss, buf_ss);
#pragma unroll
        for (int j = 0; j < K; ++j) {
            r[j] = rsqrtf(ss[j] / d + eps);
        }
    }

    for (int q = blockIdx.y; q < Q; q += gridDim.y) {
        const float * w = query + (int64_t) q*d;

        float z[K];
#pragma unroll
        for (int j = 0; j < K; ++j) {
            z[j] = 0.0f;
        }
        for (int i = tid; i < d; i += nth) {
            const float wi = w[i];
#pragma unroll
            for (int j = 0; j < K; ++j) {
                z[j] += __fmul_rn(r[j], x[j][i]) * wi;
            }
        }
        depth_mix_block_sum<K>(z, buf_z);

        depth_mix_softmax<K>(z, scale);
        const float (&p)[K] = z;

        float * out = dst + (t*Q + q)*d;
        for (int i = tid; i < d; i += nth) {
            float o = 0.0f;
#pragma unroll
            for (int j = 0; j < K; ++j) {
                o = fmaf(__fmul_rn(r[j], x[j][i]), p[j], o);
            }
            out[i] = o;
        }

        if (nth > WARP_SIZE && q + (int) gridDim.y < Q) {
            __syncthreads(); // the next query writes buf_z again
        }
    }
}

struct depth_mix_cfg {
    bool generic; // always the scalar kernel
    int  nv;      // 0: by d; 2: two float4 per thread
    int  qb;      // 0: by T
};

static depth_mix_cfg depth_mix_get_cfg() {
    static const depth_mix_cfg cfg = [] {
        depth_mix_cfg c = { false, 0, 0 };
        const char * env = getenv("GGML_CUDA_DEPTH_MIX");
        if (env != nullptr) {
            c.generic = strstr(env, "generic") != nullptr;
            c.nv      = strstr(env, "nv2") ? 2 : 0;
            c.qb      = strstr(env, "qb1") ? 1 : strstr(env, "qb4") ? 4 : 0;
        }
        return c;
    }();
    return cfg;
}

#define DEPTH_MIX_SWITCH_K(KERNEL, ...)                                                                    \
    switch (k) {                                                                                           \
        case 1: ggml_cuda_kernel_launch(KERNEL<1 __VA_ARGS__>, lp, st, query, dst, d, Q, eps, scale); break; \
        case 2: ggml_cuda_kernel_launch(KERNEL<2 __VA_ARGS__>, lp, st, query, dst, d, Q, eps, scale); break; \
        case 3: ggml_cuda_kernel_launch(KERNEL<3 __VA_ARGS__>, lp, st, query, dst, d, Q, eps, scale); break; \
        case 4: ggml_cuda_kernel_launch(KERNEL<4 __VA_ARGS__>, lp, st, query, dst, d, Q, eps, scale); break; \
        case 5: ggml_cuda_kernel_launch(KERNEL<5 __VA_ARGS__>, lp, st, query, dst, d, Q, eps, scale); break; \
        case 6: ggml_cuda_kernel_launch(KERNEL<6 __VA_ARGS__>, lp, st, query, dst, d, Q, eps, scale); break; \
        case 7: ggml_cuda_kernel_launch(KERNEL<7 __VA_ARGS__>, lp, st, query, dst, d, Q, eps, scale); break; \
        case 8: ggml_cuda_kernel_launch(KERNEL<8 __VA_ARGS__>, lp, st, query, dst, d, Q, eps, scale); break; \
        case 9: ggml_cuda_kernel_launch(KERNEL<9 __VA_ARGS__>, lp, st, query, dst, d, Q, eps, scale); break; \
        default: GGML_ABORT("depth_mix: %d states", k);                                                    \
    }

static_assert(DEPTH_MIX_MAX_K == 9, "DEPTH_MIX_SWITCH_K covers 1 .. 9 states");

template <int NV, int QB>
static void depth_mix_launch_vec(const int k, const ggml_cuda_kernel_launch_params & lp, const depth_mix_states & st,
        const float * query, float * dst, const int d, const int Q, const float eps, const float scale) {
    DEPTH_MIX_SWITCH_K(depth_mix_f32_vec, , NV, QB)
}

static void depth_mix_launch_generic(const int k, const ggml_cuda_kernel_launch_params & lp, const depth_mix_states & st,
        const float * query, float * dst, const int d, const int Q, const float eps, const float scale) {
    DEPTH_MIX_SWITCH_K(depth_mix_f32_generic, )
}

static bool depth_mix_aligned16(const void * p) {
    return ((uintptr_t) p) % 16 == 0;
}

void ggml_cuda_op_depth_mix(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * query = dst->src[0];

    const float eps   = ggml_get_op_params_f32(dst, 0);
    const float scale = ggml_get_op_params_f32(dst, 1);
    const int   k     = ggml_get_op_params_i32(dst, 2);

    const int64_t d = dst->ne[0];
    const int64_t Q = dst->ne[1];
    const int64_t T = dst->ne[2];

    GGML_ASSERT(k >= 1 && k <= DEPTH_MIX_MAX_K);
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst));
    GGML_ASSERT(query->type == GGML_TYPE_F32 && ggml_is_contiguous(query) && query->ne[0] == d && query->ne[1] == Q);
    GGML_ASSERT(d <= INT_MAX && Q <= INT_MAX && T <= INT_MAX);

    if (d == 0 || Q == 0 || T == 0) {
        return;
    }

    const depth_mix_cfg cfg = depth_mix_get_cfg();

    depth_mix_states st = {};
    bool vec = d % 4 == 0 && depth_mix_aligned16(query->data) && depth_mix_aligned16(dst->data);
    for (int j = 0; j < k; ++j) {
        const ggml_tensor * s = dst->src[1 + j];
        GGML_ASSERT(s != nullptr && s->type == GGML_TYPE_F32 && s->nb[0] == sizeof(float));
        GGML_ASSERT(s->ne[0] == d && s->ne[1] == T);
        st.data[j] = (const char *) s->data;
        st.nb1[j]  = (int64_t) s->nb[1];
        vec = vec && depth_mix_aligned16(s->data) && s->nb[1] % 16 == 0;
    }

    const int d4 = (int) (d/4);
    int nv = d4 <= DEPTH_MIX_VEC_THR ? 1 : 2;
    if (cfg.nv > nv) {
        nv = cfg.nv;
    }
    vec = vec && !cfg.generic && d4 <= 2*DEPTH_MIX_VEC_THR;

    float       * dst_d   = (float *) dst->data;
    const float * query_d = (const float *) query->data;
    cudaStream_t  stream  = ctx.stream();

    if (vec) {
        const int nth = GGML_PAD((d4 + nv - 1)/nv, WARP_SIZE);
        // a block per token reads each state row once; with few tokens (decode) a block per token and query puts Q
        // times more SMs on the latency-bound work, for Q times the (cached) state reads. Q = 1 always takes QB = 1:
        // QB = 4 would reduce 4k scores of which 3k are padding.
        const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
        const int qb  = cfg.qb ? cfg.qb : (Q == 1 || T*Q <= nsm ? 1 : 4);

        const dim3 grid((unsigned int) T, qb == 1 ? (unsigned int) std::min<int64_t>(Q, 65535) : 1, 1);
        const ggml_cuda_kernel_launch_params lp(grid, dim3(nth, 1, 1), 0, stream);
        if (nv == 1) {
            if (qb == 1) {
                depth_mix_launch_vec<1, 1>(k, lp, st, query_d, dst_d, (int) d, (int) Q, eps, scale);
            } else {
                depth_mix_launch_vec<1, 4>(k, lp, st, query_d, dst_d, (int) d, (int) Q, eps, scale);
            }
        } else {
            if (qb == 1) {
                depth_mix_launch_vec<2, 1>(k, lp, st, query_d, dst_d, (int) d, (int) Q, eps, scale);
            } else {
                depth_mix_launch_vec<2, 4>(k, lp, st, query_d, dst_d, (int) d, (int) Q, eps, scale);
            }
        }
    } else {
        const dim3 grid((unsigned int) T, (unsigned int) std::min<int64_t>(Q, 65535), 1);
        const ggml_cuda_kernel_launch_params lp(grid, dim3(DEPTH_MIX_GEN_THR, 1, 1), 0, stream);
        depth_mix_launch_generic(k, lp, st, query_d, dst_d, (int) d, (int) Q, eps, scale);
    }
}

bool ggml_cuda_depth_mix_supported(const ggml_tensor * op) {
    const int k = ggml_get_op_params_i32(op, 2);
    if (op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op) || k < 1 || k > DEPTH_MIX_MAX_K) {
        return false;
    }
    const ggml_tensor * query = op->src[0];
    if (query == nullptr || query->type != GGML_TYPE_F32 || !ggml_is_contiguous(query)) {
        return false;
    }
    for (int j = 0; j < k; ++j) {
        const ggml_tensor * s = op->src[1 + j];
        if (s == nullptr || s->type != GGML_TYPE_F32 || s->nb[0] != sizeof(float)) {
            return false;
        }
    }
    return true;
}
