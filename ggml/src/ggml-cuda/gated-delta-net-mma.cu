#include <cstdlib>
#include "gated-delta-net-mma.cuh"
#include "mma.cuh"

#include <climits>
#include <mutex>

namespace ggml_cuda_gated_delta_net_mma {
constexpr int D = 128;
using bf16      = nv_bfloat16;

template <int R, int C> struct matrix {
#ifdef GGML_USE_HIP
    static constexpr int alloc = C + 4;
#else
    static constexpr int alloc = C;
#endif // GGML_USE_HIP
    bf16 hi[R * alloc], lo[R * alloc];

    static __device__ __forceinline__ int index(int r, int c) {
#ifdef GGML_USE_HIP
        return r * alloc + c;
#else
        return 2 * ggml_cuda_mma::swizzle<C / 2, nv_bfloat162>(r * (C / 2) + c / 2, r) + c % 2;
#endif // GGML_USE_HIP
    }

    __device__ __forceinline__ void store2(int r, int c, float2 x) {
#ifdef GGML_USE_MUSA
        store(r, c, x.x);
        store(r, c + 1, x.y);
#else
        const int    i                            = index(r, c);
        const auto   h                            = __float22bfloat162_rn(x);
        const float2 rounded                      = __bfloat1622float2(h);
        *reinterpret_cast<nv_bfloat162 *>(hi + i) = h;
        *reinterpret_cast<nv_bfloat162 *>(lo + i) =
            __float22bfloat162_rn(make_float2(x.x - rounded.x, x.y - rounded.y));
#endif // GGML_USE_MUSA
    }

    __device__ __forceinline__ void store(int r, int c, float x) {
        const int  i = index(r, c);
        const bf16 h = __float2bfloat16(x);
        hi[i]        = h;
        lo[i]        = __float2bfloat16(x - __bfloat162float(h));
    }
};

template <int C, int V> struct alignas(128) shared {
    matrix<C, D> q, k;
    matrix<C, C> p, inverse;
    matrix<C, V> delta;

    union {
        matrix<D, V> state;
        matrix<C, V> solved;
    } scratch;

    float lower[C * C], prefix[C], beta[C];

    static __device__ __forceinline__ int lower_index(int r, int c) { return r * C + c; }
};

#if defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
using namespace ggml_cuda_mma;
#ifdef GGML_USE_HIP
using acc    = tile<16, 16, float, DATA_LAYOUT_J_MAJOR>;
using a_tile = tile<16, 8, nv_bfloat162, get_input_data_layout()>;
using b_tile = a_tile;
#else
using acc    = tile<16, 8, float>;
using a_tile = tile<16, 8, nv_bfloat162>;
using b_tile = tile<8, 8, nv_bfloat162>;
#endif // GGML_USE_HIP

template <class tile_t, bool TRANS, int R, int C>
__device__ __forceinline__ tile_t load(const matrix<R, C> & m, int row, int col, bool low) {
    tile_t       t;
    const bf16 * data = low ? m.lo : m.hi;
#ifdef GGML_USE_HIP
#ifdef AMD_MFMA_AVAILABLE
    if constexpr (!TRANS) {
#pragma unroll
        for (int i = 0; i < tile_t::ne; ++i) {
            const int r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
            ggml_cuda_memcpy_1<4>(t.x + i, data + m.index(r, c));
        }
    } else {
#pragma unroll
        for (int i = 0; i < tile_t::ne; ++i) {
            const int  r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
            const bf16 x = data[m.index(c, r)];
            const bf16 y = data[m.index(c + 1, r)];
            t.x[i]       = __float22bfloat162_rn(make_float2(__bfloat162float(x), __bfloat162float(y)));
        }
    }
#else
#pragma unroll
    for (int i = 0; i < tile_t::ne; ++i) {
        const int  r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
        const bf16 x = data[TRANS ? m.index(c, r) : m.index(r, c)];
        const bf16 y = data[TRANS ? m.index(c + 1, r) : m.index(r, c + 1)];
        t.x[i]       = __float22bfloat162_rn(make_float2(__bfloat162float(x), __bfloat162float(y)));
    }
#endif // AMD_MFMA_AVAILABLE
#else
    const auto * packed = reinterpret_cast<const nv_bfloat162 *>(data);
    if constexpr (TRANS) {
        load_ldmatrix_trans_swizzled<C / 2>(t, packed, col * (C / 2) + row / 2);
    } else {
        load_ldmatrix_swizzled<C / 2>(t, packed, row * (C / 2) + col / 2);
    }
#endif // GGML_USE_HIP
    return t;
}

// B is addressed as B-transpose. Preserve both BF16 first-order residual terms.
template <int K, bool TA = false, bool TB = false, int AR, int AC, int BR, int BC>
__device__ __forceinline__ void product(acc & c, const matrix<AR, AC> & a, const matrix<BR, BC> & b, int row, int col) {
#pragma unroll
    for (int k = 0; k < K; k += 16) {
        const auto ah = load<a_tile, TA>(a, row, k, false);
        const auto al = load<a_tile, TA>(a, row, k, true);
        const auto bh = load<b_tile, TB>(b, col, k, false);
        const auto bl = load<b_tile, TB>(b, col, k, true);
        mma(c, al, bh);
        mma(c, ah, bl);
        mma(c, ah, bh);
    }
}

template <int R, int C> __device__ __forceinline__ void store(matrix<R, C> & m, const acc & x, int r, int c) {
#pragma unroll
#ifdef GGML_USE_HIP
    for (int i = 0; i < acc::ne; ++i) {
        m.store(r + acc::get_i(i), c + acc::get_j(i), x.x[i]);
    }
#else
    for (int i = 0; i < acc::ne; i += 2) {
        m.store2(r + acc::get_i(i), c + acc::get_j(i), make_float2(x.x[i], x.x[i + 1]));
    }
#endif // GGML_USE_HIP
}
#endif // defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)

// Each block owns V independent value columns and advances by C tokens.
// Keep recurrent state in FP32; pack high/residual BF16 operands inside the block.
template <int C, int V, int BLOCKS = 1>
static __global__ __launch_bounds__(256, BLOCKS) void gdn_single(ggml_cuda_gdn_mma_args a) {
#if defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(256 % warp_size == 0, "block must span a whole number of waves");
    constexpr int warps = 256 / warp_size;
    constexpr int input_rows = warp_size / 32;  // input rows a wave stages per step
#ifdef GGML_USE_HIP
    constexpr int N = 16;
#else
    constexpr int N = 8;
#endif // GGML_USE_HIP
    static_assert(C >= 16 && (C & (C - 1)) == 0 && V % N == 0 && D % V == 0, "invalid GDN tile");
    extern __shared__ __align__(128) unsigned char bytes[];
    auto & s    = *reinterpret_cast<shared<C, V> *>(bytes);
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * warp_size + lane;
    const int sub = warp_size > 32 ? lane / 32 : 0;
    const int slane = warp_size > 32 ? lane % 32 : lane;
    const int slice = blockIdx.x % (D / V);
    const int h = (blockIdx.x / (D / V)) % a.H;
    const int seq = blockIdx.x / ((D / V) * a.H);
    const int v0 = slice * V;
    const int64_t soff = ((int64_t) seq * a.H + h) * D * D;
    const int64_t qoff = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t voff = seq * a.sv3 + h * a.sv1 + v0;
    const int64_t goff = seq * a.sb3 + h * a.sb1;
    float * out = a.dst + ((int64_t) seq * a.n_tokens * a.H + h) * D + v0;
    constexpr int state_tiles = (D / 16) * (V / N);
    constexpr int PER_WARP = state_tiles / warps;
    static_assert(state_tiles % warps == 0, "state must divide across warps");
    acc state[PER_WARP];
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int tile_index = warp + j * warps, r = (tile_index / (V / N)) * 16, c = (tile_index % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state[j].x[i] = a.state[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)];
        }
    }
    auto read_qk = [&](int64_t t, float4 & q, float4 & k) {
        q = k = make_float4(0, 0, 0, 0);
        if (t < a.n_tokens) {
            const int64_t off = qoff + t * a.sq2 + 4 * slane;
            if ((((uintptr_t) (a.q + off) | (uintptr_t) (a.k + off)) & 15) == 0) {
                q = *reinterpret_cast<const float4 *>(a.q + off);
                k = *reinterpret_cast<const float4 *>(a.k + off);
            } else {
                q = make_float4(a.q[off], a.q[off + 1], a.q[off + 2], a.q[off + 3]);
                k = make_float4(a.k[off], a.k[off + 1], a.k[off + 2], a.k[off + 3]);
            }
        }
    };
    // Carry the first eight input rows across chunks to hide global-load latency.
    constexpr int  QK_ROWS  = warps * input_rows;
    constexpr bool PREFETCH = C == 16 && V == 32;
    float4 next_q;
    float4 next_k;
    if constexpr (PREFETCH) {
        read_qk(warp * input_rows + sub, next_q, next_k);
    }
    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += C) {
        const int valid = min((int64_t) C, a.n_tokens - t0);
#pragma unroll
        for (int j = 0; j < C / QK_ROWS; ++j) {
            const int t = warp * input_rows + sub + QK_ROWS * j;
            const int d = 4 * slane;
            float4 q;
            float4 k;
            if (PREFETCH && j == 0) {
                q = next_q;
                k = next_k;
            } else {
                read_qk(t0 + t, q, k);
            }
            s.q.store2(t, d, make_float2(q.x * a.scale, q.y * a.scale));
            s.q.store2(t, d + 2, make_float2(q.z * a.scale, q.w * a.scale));
            s.k.store2(t, d, make_float2(k.x, k.y));
            s.k.store2(t, d + 2, make_float2(k.z, k.w));
        }
        // Load gates in parallel before the FP32 prefix scan.
        if (warp == 0) {
            float carry = 0.f;
            for (int base = 0; base < C; base += warp_size) {
                const int   t    = base + lane;
                float       g    = t < valid ? a.g[goff + (t0 + t) * a.sb2] : 0.f;
                const float beta = t < valid ? a.beta[goff + (t0 + t) * a.sb2] : 0.f;
#pragma unroll
                for (int offset = 1; offset < warp_size; offset *= 2) {
                    const float previous = ggml_cuda_shfl_up(g, offset, warp_size);
                    if (lane >= offset) {
                        g += previous;
                    }
                }
                g += carry;
                if (t < C) {
                    s.prefix[t] = g;
                    s.beta[t]   = beta;
                }
                carry = ggml_cuda_shfl(g, warp_size - 1, warp_size);
            }
        }
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            store(s.scratch.state, state[j], (ti / (V / N)) * 16, (ti % (V / N)) * N);
        }
        __syncthreads();
        if constexpr (PREFETCH) {
            if (t0 + C < a.n_tokens) {
                read_qk(t0 + C + warp * input_rows + sub, next_q, next_k);
            }
        }
        // V32 overlaps Gram work with one output tile per projection warp.
        constexpr bool SPLIT_PROJECTION = C == 16 && V == 32;
        acc            base_output[((C / 16) * (V / N) + warps - 1) / warps];
        // delta = beta * (v - decay * K S), base output = decay * Q S
        auto           project = [&]() {
            if constexpr (V == 32) {
                if (warp < 4) {
                    return;
                }
            }
            for (int ti = (V == 32 ? warp - 4 : warp); ti < (C / 16) * (V / N); ti += (V == 32 ? 4 : warps)) {
                const int r = (ti / (V / N)) * 16;
                const int c = (ti % (V / N)) * N;
                acc qs;
                acc ks;
                product<D, false, true>(qs, s.q, s.scratch.state, r, c);
                product<D, false, true>(ks, s.k, s.scratch.state, r, c);
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    const int t = r + acc::get_i(i);
                    const int v = c + acc::get_j(i);
                    const float decay = expf(s.prefix[t]);
                    const float vv    = t < valid ? a.v[voff + (t0 + t) * a.sv2 + v] : 0.f;
                    s.delta.store(t, v, s.beta[t] * (vv - decay * ks.x[i]));
                    base_output[ti / warps].x[i] = decay * qs.x[i];
                }
            }
        };
        // A = beta * strict_tril(K K^T * decay), P = tril(Q K^T * decay)
        for (int ti = warp; ti < 2 * (C / 16) * (C / N) && (V != 32 || warp < 4); ti += (V == 32 ? 4 : warps)) {
            const bool gram = ti < (C / 16) * (C / N);
            const int  t = ti % ((C / 16) * (C / N)), r = (t / (C / N)) * 16, c = (t % (C / N)) * N;
            acc        x;
            if (gram) {
                product<D>(x, s.k, s.k, r, c);
            } else {
                product<D>(x, s.q, s.k, r, c);
            }
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   rr = r + acc::get_i(i), cc = c + acc::get_j(i);
                const float v = rr < valid && cc <= rr ? x.x[i] * expf(s.prefix[rr] - s.prefix[cc]) : 0.f;
                if (gram) {
                    if (cc < rr) {
                        s.lower[s.lower_index(rr, cc)] = v * s.beta[rr];
                    }
                } else {
                    s.p.store(rr, cc, v);
                }
            }
        }
        if constexpr (V == 32) {
            project();
        }
        __syncthreads();
        // inverse = (I + A)^-1 by forward substitution
        for (int row = warp; row < C; row += warps) {
            float x[(C + warp_size - 1) / warp_size];
#pragma unroll
            for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                const int col = lane + warp_size * j;
                x[j] = col == row ? 1.f : (col < row ? -s.lower[s.lower_index(row, col)] : 0.f);
            }
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float xp = ggml_cuda_shfl(x[pivot / warp_size], pivot % warp_size, warp_size);
#pragma unroll
                for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                    const int col = lane + warp_size * j;
                    if (col < pivot) {
                        x[j] -= xp * s.lower[s.lower_index(pivot, col)];
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                if (lane + warp_size * j < C) {
                    s.inverse.store(row, lane + warp_size * j, x[j]);
                }
            }
        }
        if constexpr (V != 32) {
            project();
        }
        __syncthreads();
        // solved = inverse * delta
        for (int ti = warp; ti < (C / 16) * (V / N); ti += warps) {
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
            acc       x;
            product<C, false, true>(x, s.inverse, s.delta, r, c);
            store(s.scratch.solved, x, r, c);
        }
        __syncthreads();
        // out = base output + P * solved
        for (int ti = (SPLIT_PROJECTION ? warp - 4 : warp); ti < (C / 16) * (V / N) && (!SPLIT_PROJECTION || warp >= 4);
             ti += warps) {
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
            acc       x;
            product<C, false, true>(x, s.p, s.scratch.solved, r, c);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int t = r + acc::get_i(i);
                const int v = c + acc::get_j(i);
                if (t < valid) {
                    out[(t0 + t) * a.H * D + v] = base_output[ti / warps].x[i] + x.x[i];
                }
            }
        }
        // S = decay(chunk) * S + K^T * (solved * decay to chunk end)
        for (int i = tid; i < C * V; i += warps * warp_size) {
            const int t = i / V;
            const int v = i % V;
            const int j = s.scratch.solved.index(t, v);
            const float x = __bfloat162float(s.scratch.solved.hi[j]) + __bfloat162float(s.scratch.solved.lo[j]);
            s.delta.store(t, v, x * expf(s.prefix[valid - 1] - s.prefix[t]));
        }
        __syncthreads();
        const float decay = expf(s.prefix[valid - 1]);
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state[j].x[i] *= decay;
            }
            product<C, true, true>(state[j], s.k, s.delta, r, c);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int ti = warp + j * warps;
        const int r = (ti / (V / N)) * 16;
        const int c = (ti % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            a.state_out[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)] = state[j].x[i];
        }
    }
#else
    GGML_UNUSED_VARS(a);
    NO_DEVICE_CODE;
#endif // defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
}

// KDA (channel-wise gate, g of D log-decays a token): S <- diag(exp(g_t)) S, delta_t = beta_t (v_t - S^T k_t),
// S <- S + k_t delta_t^T, o_t = scale S^T q_t. A chunk of C tokens from S0, with G_t the running sum of g over the
// chunk, channel by channel:
//   A[t][s] = beta_t sum_d k_td k_sd exp(G_td - G_sd) (s < t),  P[t][s] = scale sum_d q_td k_sd exp(G_td - G_sd) (s <= t)
//   U = (I + A)^-1 beta (V - (k exp(G)) S0),  O = (scale q exp(G)) S0 + P U,  S = diag(exp(G_last)) S0 + (k exp(G_last - G))^T U
// A and P are summed one element at a time in FP32 from exponent differences that are never positive, and every
// operand that meets the state carries a decay <= 1, so no bound on the gate is needed. The state products use the
// BF16 high / residual pairs of gdn_single.
template <int C, int V> struct alignas(128) shared_kda {
    // scale q exp(G) and k exp(G) for the S0 products; k then becomes k exp(G_last - G) for the update
    matrix<C, D> q, k;
    matrix<C, C> p, inverse;
    matrix<C, V> delta;

    union {
        matrix<D, V> state;
        matrix<C, V> solved;
        float        k32[C * D];  // the chunk's keys in FP32, for A and P
    } scratch;

    float gate[C * D];  // G [token][channel]
    float lower[C * C], beta[C];
};

template <int C, int V, int BLOCKS = 1>
static __global__ __launch_bounds__(256, BLOCKS) void gdn_kda(ggml_cuda_gdn_mma_args a) {
#if defined(AMPERE_MMA_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    constexpr int warp_size = 32;
    constexpr int warps     = 256 / warp_size;
    constexpr int N         = 8;
    constexpr int DL        = D / warp_size;  // channels a lane holds in the A / P sums
    static_assert(C == 16 && V % N == 0 && D % V == 0, "invalid KDA tile");
    static_assert(2 * warps == C, "each warp sums two rows of A and P");
    extern __shared__ __align__(128) unsigned char bytes[];
    auto &    s     = *reinterpret_cast<shared_kda<C, V> *>(bytes);
    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y;
    const int tid   = warp * warp_size + lane;
    const int slice = blockIdx.x % (D / V);
    const int h     = (blockIdx.x / (D / V)) % a.H;
    const int seq   = blockIdx.x / ((D / V) * a.H);
    const int v0    = slice * V;
    const int64_t soff = ((int64_t) seq * a.H + h) * D * D;
    const int64_t qoff = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t voff = seq * a.sv3 + h * a.sv1 + v0;
    const int64_t goff = seq * a.sb3 + h * a.sb1;
    float *       out  = a.dst + ((int64_t) seq * a.n_tokens * a.H + h) * D + v0;
    constexpr int state_tiles = (D / 16) * (V / N);
    constexpr int PER_WARP    = state_tiles / warps;
    static_assert(state_tiles % warps == 0, "state must divide across warps");
    constexpr int out_tiles    = (C / 16) * (V / N);
    constexpr int OUT_PER_WARP = (out_tiles + warps - 1) / warps;
    acc           state[PER_WARP];
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int tile_index = warp + j * warps, r = (tile_index / (V / N)) * 16, c = (tile_index % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state[j].x[i] = a.state[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)];
        }
    }
    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += C) {
        const int valid = min((int64_t) C, a.n_tokens - t0);
        // G, one channel a thread; a short last chunk runs on with zero gates (and zero q, k, v, beta)
        if (tid < D) {
            const float * g   = a.g + (goff + t0 * a.sb2) * D + tid;
            float         run = 0.f;
#pragma unroll
            for (int t = 0; t < C; ++t) {
                run += t < valid ? g[(int64_t) t * a.sb2 * D] : 0.f;
                s.gate[t * D + tid] = run;
            }
        }
        for (int i = tid; i < C * D; i += warps * warp_size) {
            const int t        = i / D;
            s.scratch.k32[i] = t < valid ? a.k[qoff + (t0 + t) * a.sq2 + i % D] : 0.f;
        }
        if (tid < C) {
            s.beta[tid] = tid < valid ? a.beta[goff + (t0 + tid) * a.sb2] : 0.f;
        }
        __syncthreads();
        // A (times the row's beta) and P, element by element; warp w sums rows w and C - 1 - w
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int r = half == 0 ? warp : C - 1 - warp;
            float     qr[DL], kr[DL], gr[DL];
#pragma unroll
            for (int j = 0; j < DL; ++j) {
                const int d = lane + warp_size * j;
                qr[j]       = r < valid ? a.q[qoff + (t0 + r) * a.sq2 + d] * a.scale : 0.f;
                kr[j]       = s.scratch.k32[r * D + d];
                gr[j]       = s.gate[r * D + d];
            }
            for (int c = 0; c <= r; ++c) {
                float kk = 0.f;
                float qk = 0.f;
#pragma unroll
                for (int j = 0; j < DL; ++j) {
                    const int   d  = lane + warp_size * j;
                    const float kc = s.scratch.k32[c * D + d] * expf(gr[j] - s.gate[c * D + d]);
                    kk += kr[j] * kc;
                    qk += qr[j] * kc;
                }
                kk = warp_reduce_sum<warp_size>(kk);
                qk = warp_reduce_sum<warp_size>(qk);
                if (lane == 0) {
                    if (c < r) {
                        s.lower[r * C + c] = kk * s.beta[r];
                    }
                    s.p.store(r, c, qk);
                }
            }
            for (int c = r + 1 + lane; c < C; c += warp_size) {
                s.p.store(r, c, 0.f);
            }
        }
        // the operands of the S0 products: scale q exp(G) and k exp(G)
        for (int i = 2 * tid; i < C * D; i += 2 * warps * warp_size) {
            const int   t  = i / D;
            const int   d  = i % D;
            const float e0 = expf(s.gate[i]);
            const float e1 = expf(s.gate[i + 1]);
            float2      q  = make_float2(0.f, 0.f);
            if (t < valid) {
                q = make_float2(a.q[qoff + (t0 + t) * a.sq2 + d], a.q[qoff + (t0 + t) * a.sq2 + d + 1]);
            }
            s.q.store2(t, d, make_float2(q.x * a.scale * e0, q.y * a.scale * e1));
            s.k.store2(t, d, make_float2(s.scratch.k32[i] * e0, s.scratch.k32[i + 1] * e1));
        }
        __syncthreads();
        // the state replaces the FP32 keys in the scratch space
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            store(s.scratch.state, state[j], (ti / (V / N)) * 16, (ti % (V / N)) * N);
        }
        __syncthreads();
        // delta = beta (v - (k exp(G)) S0), base output = (scale q exp(G)) S0
        acc base_output[OUT_PER_WARP];
#pragma unroll
        for (int j = 0; j < OUT_PER_WARP; ++j) {
            const int ti = warp + j * warps;
            if (ti < out_tiles) {
                const int r = (ti / (V / N)) * 16;
                const int c = (ti % (V / N)) * N;
                acc       qs;
                acc       ks;
                product<D, false, true>(qs, s.q, s.scratch.state, r, c);
                product<D, false, true>(ks, s.k, s.scratch.state, r, c);
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    const int   t  = r + acc::get_i(i);
                    const int   v  = c + acc::get_j(i);
                    const float vv = t < valid ? a.v[voff + (t0 + t) * a.sv2 + v] : 0.f;
                    s.delta.store(t, v, s.beta[t] * (vv - ks.x[i]));
                    base_output[j].x[i] = qs.x[i];
                }
            }
        }
        // inverse = (I + A)^-1 by forward substitution
        for (int row = warp; row < C; row += warps) {
            float x[(C + warp_size - 1) / warp_size];
#pragma unroll
            for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                const int col = lane + warp_size * j;
                x[j]          = col == row ? 1.f : (col < row ? -s.lower[row * C + col] : 0.f);
            }
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float xp = __shfl_sync(0xffffffff, x[pivot / warp_size], pivot % warp_size, warp_size);
#pragma unroll
                for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                    const int col = lane + warp_size * j;
                    if (col < pivot) {
                        x[j] -= xp * s.lower[pivot * C + col];
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                if (lane + warp_size * j < C) {
                    s.inverse.store(row, lane + warp_size * j, x[j]);
                }
            }
        }
        __syncthreads();
        // U = inverse delta, in place of the state in the scratch space
        for (int ti = warp; ti < out_tiles; ti += warps) {
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
            acc       x;
            product<C, false, true>(x, s.inverse, s.delta, r, c);
            store(s.scratch.solved, x, r, c);
        }
        __syncthreads();
        // out = base output + P U
#pragma unroll
        for (int j = 0; j < OUT_PER_WARP; ++j) {
            const int ti = warp + j * warps;
            if (ti < out_tiles) {
                const int r = (ti / (V / N)) * 16;
                const int c = (ti % (V / N)) * N;
                acc       x;
                product<C, false, true>(x, s.p, s.scratch.solved, r, c);
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    const int t = r + acc::get_i(i);
                    const int v = c + acc::get_j(i);
                    if (t < valid) {
                        out[(t0 + t) * a.H * D + v] = base_output[j].x[i] + x.x[i];
                    }
                }
            }
        }
        // the update's key operand, k exp(G_last - G), over k exp(G) (its products are done)
        const float * glast = s.gate + (valid - 1) * D;
        for (int i = 2 * tid; i < C * D; i += 2 * warps * warp_size) {
            const int t = i / D;
            const int d = i % D;
            float2    k = make_float2(0.f, 0.f);
            if (t < valid) {
                k = make_float2(a.k[qoff + (t0 + t) * a.sq2 + d], a.k[qoff + (t0 + t) * a.sq2 + d + 1]);
            }
            s.k.store2(t, d, make_float2(k.x * expf(glast[d] - s.gate[i]), k.y * expf(glast[d + 1] - s.gate[i + 1])));
        }
        __syncthreads();
        // S = diag(exp(G_last)) S + (k exp(G_last - G))^T U
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            const int r  = (ti / (V / N)) * 16;
            const int c  = (ti % (V / N)) * N;
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state[j].x[i] *= expf(glast[r + acc::get_i(i)]);
            }
            product<C, true, true>(state[j], s.k, s.scratch.solved, r, c);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int ti = warp + j * warps;
        const int r  = (ti / (V / N)) * 16;
        const int c  = (ti % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            a.state_out[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)] = state[j].x[i];
        }
    }
#else
    GGML_UNUSED_VARS(a);
    NO_DEVICE_CODE;
#endif  // defined(AMPERE_MMA_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}

template <int V, int BLOCKS>
static bool init_kda(int device) {
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    static bool           available[GGML_CUDA_MAX_DEVICES] = {};
    std::call_once(once[device], [device] {
        ggml_cuda_set_device(device);
        const auto & info = ggml_cuda_info().devices[device];
        // BLOCKS > 1 only where that many blocks fit an SM's shared memory (an SM holds smpbo + 1 KiB, each block
        // reserving 1 KiB, on the NVIDIA parts this path runs on)
        if (sizeof(shared_kda<16, V>) > info.smpbo || BLOCKS * (sizeof(shared_kda<16, V>) + 1024) > info.smpbo + 1024) {
            return;
        }
        const auto status = cudaFuncSetAttribute((const void *) gdn_kda<16, V, BLOCKS>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(shared_kda<16, V>));
        available[device] = status == cudaSuccess;
        if (status != cudaSuccess) {
            (void) cudaGetLastError();
        }
    });
    return available[device];
}

template <int C, int V, int BLOCKS = 1>
static bool init(int device) {
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    static bool           available[GGML_CUDA_MAX_DEVICES] = {};
    std::call_once(once[device], [device] {
        ggml_cuda_set_device(device);
        if (sizeof(shared<C, V>) > ggml_cuda_info().devices[device].smpbo) {
            return;
        }
        const auto status = cudaFuncSetAttribute((const void *) gdn_single<C, V, BLOCKS>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(shared<C, V>));
        available[device] = status == cudaSuccess;
        if (status != cudaSuccess) {
            (void) cudaGetLastError();
        }
    });
    return available[device];
}

enum class gdn_path {
    ar,
    slice32_one_block,
    slice32_two_blocks,
    slice64,
    whole_head,
    kda32_one_block,
    kda32_two_blocks,
    kda64
};

// KDA: chunks of 16 from this many tokens by default; fewer run token by token
constexpr int64_t kda_min_tokens = 512;

static gdn_path select_gdn_kda_path(int device, const ggml_cuda_gdn_mma_args & a) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(device, a);
    return gdn_path::ar;
#else
    // GGML_CUDA_GDN_KDA: 0 keeps the token-by-token kernel; 32 or 64 forces that many value columns a block, from one
    // token, on any GPU with BF16 tensor cores. Unset, the chunked kernel runs where it was timed faster: Blackwell,
    // from kda_min_tokens, with a grid that uses the SMs well (below).
    static const int forced = [] {
        const char * e = getenv("GGML_CUDA_GDN_KDA");
        return e ? atoi(e) : -1;
    }();
    const int64_t min_tokens = forced > 0 ? 1 : kda_min_tokens;
    if (!a.eligible || a.n_tokens < min_tokens || a.n_tokens > INT64_MAX - 32 || a.rq3 <= 0 || a.n_seqs <= 0 ||
        a.H <= 0 || a.H_k <= 0 || a.H % a.H_k != 0 || a.H * a.n_seqs > INT_MAX / 8) {
        return gdn_path::ar;
    }
    const auto & info = ggml_cuda_info().devices[device];
    if (forced == 0 || !ampere_mma_available(info.cc) || (forced < 0 && info.cc != GGML_CUDA_CC_BLACKWELL)) {
        return gdn_path::ar;
    }
    if (forced < 0) {
        // Timed on the RTX PRO 6000 (188 SMs) at 128 a head, 64 columns a block (one block an SM): the chunked kernel
        // beat the token kernel with at least 32 head-sequences in one wave (32-64 heads: 1.12-1.16x at 2048 tokens),
        // or over several waves with a short last one (96 heads x 3-8 sequences: 1.13-1.47x). It lost with a last
        // wave of a few blocks (96 heads x 1 sequence, 192 blocks: 0.92-0.94x; x 2: 0.96-1.01x), with under 32
        // head-sequences (16 heads: 0.87x) and under 512 tokens at 32 heads (64 tokens: 0.93x).
        const int64_t blocks = a.H * a.n_seqs * 2;
        const int64_t waves  = (blocks + info.nsm - 1) / info.nsm;
        const bool one_wave   = blocks <= info.nsm && a.H * a.n_seqs >= 32;
        const bool short_tail = blocks > info.nsm && waves * info.nsm * 100 <= blocks * 135;
        if (a.n_tokens < kda_min_tokens || !(one_wave || short_tail)) {
            return gdn_path::ar;
        }
    }
    if (forced != 32) {
        // 64 columns a block: half the A / P work of 32; as fast or faster at every grid timed but 32 heads x 1
        // sequence (1.12x against 32 columns' 1.21x at 2048 tokens)
        if (init_kda<64, 1>(device)) {
            return gdn_path::kda64;
        }
    }
    if (init_kda<32, 2>(device)) {
        return gdn_path::kda32_two_blocks;
    }
    return init_kda<32, 1>(device) ? gdn_path::kda32_one_block : gdn_path::ar;
#endif  // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
}

static gdn_path select_gdn_mma_path(int device, const ggml_cuda_gdn_mma_args & a) {
    GGML_ASSERT(device >= 0 && device < GGML_CUDA_MAX_DEVICES);
    if (a.kda) {
        return select_gdn_kda_path(device, a);
    }
    if (!a.eligible || a.H_k != 16 || (a.H != 16 && a.H != 32 && a.H != 48 && a.H != 64) || a.n_tokens < 64 ||
        a.n_tokens > INT64_MAX - 32 || a.rq3 <= 0 || a.n_seqs <= 0 || a.n_seqs > INT_MAX / (a.H * 4)) {
        return gdn_path::ar;
    }
    const auto & info = ggml_cuda_info().devices[device];
#ifdef GGML_USE_HIP
    if (GGML_CUDA_CC_IS_RDNA3_5(info.cc)) {
        if (a.n_tokens < 2048) {
            return gdn_path::ar;
        }
        return init<16, 64>(device) ? gdn_path::slice64 : gdn_path::ar;
    }
    if (GGML_CUDA_CC_IS_CDNA(info.cc)) {
        if (!amd_mfma_available(info.cc)) {
            return gdn_path::ar;
        }
        const int64_t blocks            = a.H * a.n_seqs * 2;
        const int64_t blocks_nwaves     = (blocks + info.nsm - 1) / info.nsm;
        const int64_t blocks_efficiency = 100 * blocks / (info.nsm * blocks_nwaves);
        if (blocks_nwaves > 1 && blocks_efficiency < 60) {
            return gdn_path::ar;
        }
        return init<16, 64>(device) ? gdn_path::slice64 : gdn_path::ar;
    }
    return gdn_path::ar;
#elif defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(info);
    return gdn_path::ar;
#else
    // Enable only architectures benchmarked for this schedule. MMA support alone does not imply a speedup.
    // Hopper: measured on an H100 with qwen4exp (H 32, 512 tokens); GGML_CUDA_NO_GDN_MMA_HOPPER=1 keeps the old path.
    static const bool hopper = getenv("GGML_CUDA_NO_GDN_MMA_HOPPER") == nullptr;
    if (!ampere_mma_available(info.cc) ||
        (info.cc != GGML_CUDA_CC_AMPERE_GA10X && info.cc != GGML_CUDA_CC_ADA_LOVELACE &&
         info.cc != GGML_CUDA_CC_BLACKWELL && info.cc != GGML_CUDA_CC_GB10 &&
         !(hopper && info.cc == GGML_CUDA_CC_HOPPER))) {
        return gdn_path::ar;
    }
    // Value splitting pays off when whole heads leave at least half the SMs idle.
    if (a.H * a.n_seqs * 2 <= info.nsm) {
        // A grid that already fits in one wave benefits from a larger register budget.
        if (a.H * a.n_seqs * 4 <= info.nsm) {
            return init<16, 32, 1>(device) ? gdn_path::slice32_one_block : gdn_path::ar;
        }
        return init<16, 32, 2>(device) ? gdn_path::slice32_two_blocks : gdn_path::ar;
    }
    return init<16, 128>(device) ? gdn_path::whole_head : gdn_path::ar;
#endif // GGML_USE_HIP
}
}  // namespace
using namespace ggml_cuda_gated_delta_net_mma;

bool ggml_cuda_gdn_mma_supported(int device, const ggml_cuda_gdn_mma_args & a) {
    return a.state_out && select_gdn_mma_path(device, a) != gdn_path::ar;
}

bool ggml_cuda_gdn_mma_launch(int device, const ggml_cuda_gdn_mma_args & a, cudaStream_t stream) {
    if (!a.state_out) {
        return false;
    }
    const auto path = select_gdn_mma_path(device, a);
    if (path == gdn_path::ar) {
        return false;
    }
#ifdef GGML_USE_HIP
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    gdn_single<16, 64><<<a.H * a.n_seqs * 2, dim3(warp_size, 256 / warp_size), sizeof(shared<16, 64>), stream>>>(a);
#else
    if (path == gdn_path::kda64) {
        gdn_kda<16, 64, 1><<<a.H * a.n_seqs * 2, dim3(32, 8), sizeof(shared_kda<16, 64>), stream>>>(a);
    } else if (path == gdn_path::kda32_two_blocks) {
        gdn_kda<16, 32, 2><<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared_kda<16, 32>), stream>>>(a);
    } else if (path == gdn_path::kda32_one_block) {
        gdn_kda<16, 32, 1><<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared_kda<16, 32>), stream>>>(a);
    } else if (path == gdn_path::slice32_two_blocks) {
        gdn_single<16, 32, 2><<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared<16, 32>), stream>>>(a);
    } else if (path == gdn_path::slice32_one_block) {
        gdn_single<16, 32, 1><<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared<16, 32>), stream>>>(a);
    } else {
        gdn_single<16, 128><<<a.H * a.n_seqs, dim3(32, 8), sizeof(shared<16, 128>), stream>>>(a);
    }
#endif // GGML_USE_HIP
    CUDA_CHECK(cudaGetLastError());
    return true;
}
