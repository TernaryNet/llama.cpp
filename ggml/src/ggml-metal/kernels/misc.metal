#include "common.h"

kernel void kernel_argmax_f32(
        constant ggml_metal_kargs_argmax & args,
        device   const char * src0,
        device         char * dst,
        threadgroup    char * shmem [[threadgroup(0)]],
        uint  tgpig[[threadgroup_position_in_grid]],
        uint  tpitg[[thread_position_in_threadgroup]],
        uint  sgitg[[simdgroup_index_in_threadgroup]],
        uint  tiisg[[thread_index_in_simdgroup]],
        uint    ntg[[threads_per_threadgroup]]) {
    device const float * x_row = (device const float *) ((device const char *) src0 + tgpig * args.nb01);

    float   lmax = -INFINITY;
    int32_t larg = -1;

    for (int i00 = tpitg; i00 < args.ne00; i00 += ntg) {
        if (x_row[i00] > lmax || (larg < 0 && x_row[i00] == lmax)) {
            lmax = x_row[i00];
            larg = i00;
        }
    }

    // find the argmax value in the block
    float max_val = simd_max(lmax);
    int32_t arg_val = simd_max(select(-1, larg, lmax == max_val));

    device int32_t * dst_i32 = (device int32_t *) dst;

    threadgroup   float * shared_maxval = (threadgroup   float *) shmem;
    threadgroup int32_t * shared_argmax = (threadgroup int32_t *) shmem + N_SIMDWIDTH;

    if (ntg > N_SIMDWIDTH) {
        if (sgitg == 0) {
            shared_maxval[tiisg] = -INFINITY;
            shared_argmax[tiisg] = -1;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            shared_maxval[sgitg] = max_val;
            shared_argmax[sgitg] = arg_val;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        max_val = shared_maxval[tiisg];
        arg_val = shared_argmax[tiisg];

        float max_val_reduced   = simd_max(max_val);
        int32_t arg_val_reduced = simd_max(select(-1, arg_val, max_val == max_val_reduced));

        dst_i32[tgpig] = arg_val_reduced;

        return;
    }

    dst_i32[tgpig] = arg_val;
}

kernel void kernel_argmax_part_f32(
        constant ggml_metal_kargs_argmax & args,
        device   const char * src0,
        device         char * tmp,
        threadgroup    char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint  sgitg[[simdgroup_index_in_threadgroup]],
        uint  tiisg[[thread_index_in_simdgroup]],
        uint3  ntg[[threads_per_threadgroup]]) {
    const int row  = tgpig.y;
    const int part = tgpig.x;
    const int ne00 = (int) args.ne00;
    const int npart = (int) args.npart;
    const int chunk = (ne00 + npart - 1) / npart;
    const int start = part * chunk;
    const int end   = min(start + chunk, ne00);

    device const float * x_row = (device const float *) ((device const char *) src0 + row * args.nb01);

    float   lmax = -INFINITY;
    int32_t larg = -1;

    for (int i00 = start + tpitg.x; i00 < end; i00 += ntg.x) {
        if (x_row[i00] > lmax || (larg < 0 && x_row[i00] == lmax)) {
            lmax = x_row[i00];
            larg = i00;
        }
    }

    // find the argmax value in the block
    float max_val = simd_max(lmax);
    int32_t arg_val = simd_max(select(-1, larg, lmax == max_val));

    threadgroup   float * shared_maxval = (threadgroup   float *) shmem;
    threadgroup int32_t * shared_argmax = (threadgroup int32_t *) shmem + N_SIMDWIDTH;

    if (ntg.x > N_SIMDWIDTH) {
        if (sgitg == 0) {
            shared_maxval[tiisg] = -INFINITY;
            shared_argmax[tiisg] = -1;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            shared_maxval[sgitg] = max_val;
            shared_argmax[sgitg] = arg_val;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        max_val = shared_maxval[tiisg];
        arg_val = shared_argmax[tiisg];

        float max_val_reduced   = simd_max(max_val);
        int32_t arg_val_reduced = simd_max(select(-1, arg_val, max_val == max_val_reduced));

        max_val = max_val_reduced;
        arg_val = arg_val_reduced;
    }

    if (tpitg.x == 0) {
        device float * tmp_max = (device float *) tmp;
        device int32_t * tmp_arg = (device int32_t *) tmp + npart * (int) args.ne01;

        tmp_max[row*npart + part] = max_val;
        tmp_arg[row*npart + part] = arg_val;
    }
}

kernel void kernel_argmax_final_f32(
        constant ggml_metal_kargs_argmax & args,
        device   const char * tmp,
        device         char * dst,
        threadgroup    char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint  sgitg[[simdgroup_index_in_threadgroup]],
        uint  tiisg[[thread_index_in_simdgroup]],
        uint3  ntg[[threads_per_threadgroup]]) {
    const int row = tgpig.x;
    const int npart = (int) args.npart;

    device const float * tmp_max = (device const float *) tmp;
    device const int32_t * tmp_arg = (device const int32_t *) tmp + npart * (int) args.ne01;

    float   lmax = -INFINITY;
    int32_t larg = -1;

    for (int i = tpitg.x; i < npart; i += ntg.x) {
        if (tmp_arg[row*npart + i] >= 0 && (tmp_max[row*npart + i] > lmax || (larg < 0 && tmp_max[row*npart + i] == lmax))) {
            lmax = tmp_max[row*npart + i];
            larg = tmp_arg[row*npart + i];
        }
    }

    // find the argmax value in the block
    float max_val = simd_max(lmax);
    int32_t arg_val = simd_max(select(-1, larg, lmax == max_val));

    threadgroup   float * shared_maxval = (threadgroup   float *) shmem;
    threadgroup int32_t * shared_argmax = (threadgroup int32_t *) shmem + N_SIMDWIDTH;

    if (ntg.x > N_SIMDWIDTH) {
        if (sgitg == 0) {
            shared_maxval[tiisg] = -INFINITY;
            shared_argmax[tiisg] = -1;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            shared_maxval[sgitg] = max_val;
            shared_argmax[sgitg] = arg_val;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        max_val = shared_maxval[tiisg];
        arg_val = shared_argmax[tiisg];

        float max_val_reduced   = simd_max(max_val);
        int32_t arg_val_reduced = simd_max(select(-1, arg_val, max_val == max_val_reduced));

        max_val = max_val_reduced;
        arg_val = arg_val_reduced;
    }

    if (tpitg.x == 0) {
        ((device int32_t *) dst)[row] = arg_val;
    }
}

kernel void kernel_diag_f32(
        constant ggml_metal_kargs_diag & args,
        device   const char * src0,
        device         char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;

    const int32_t i3 = tgpig.z;
    const int32_t i2 = tgpig.y;
    const int32_t i1 = tgpig.x;

    device const float * src0_ptr = (device const float *)(src0 +                i2*args.nb02 + i3*args.nb03);
    device       float * dst_ptr  = (device       float *)(dst  + i1*args.nb01 + i2*args.nb2  + i3*args.nb3);

    for (int i0 = tiitg; i0 < args.ne0; i0 += NW) {
        dst_ptr[i0] = i0 == i1 ? src0_ptr[i0] : 0.0f;
    }
}

kernel void kernel_roll_f32(
    constant ggml_metal_kargs_roll & args,
    device  const char * src0,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    const int64_t i3 = tgpig.z;
    const int64_t i2 = tgpig.y;
    const int64_t i1 = tgpig.x;

    device const float * src0_ptr = (device const float *) src0;
    device       float * dst_ptr  = (device       float *) dst;

    for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
        // apply shifts and wrap around
        int64_t i00 = i0 - args.s0;
        int64_t i01 = i1 - args.s1;
        int64_t i02 = i2 - args.s2;
        int64_t i03 = i3 - args.s3;

        if (i00 < 0) { i00 += args.ne00; } else if (i00 >= args.ne00) { i00 -= args.ne00; }
        if (i01 < 0) { i01 += args.ne01; } else if (i01 >= args.ne01) { i01 -= args.ne01; }
        if (i02 < 0) { i02 += args.ne02; } else if (i02 >= args.ne02) { i02 -= args.ne02; }
        if (i03 < 0) { i03 += args.ne03; } else if (i03 >= args.ne03) { i03 -= args.ne03; }

        int64_t src_idx = i03*args.ne02*args.ne01*args.ne00 + i02*args.ne01*args.ne00 + i01*args.ne00 + i00;
        int64_t dst_idx = i3 *args.ne2 *args.ne1 *args.ne0  + i2 *args.ne1 *args.ne0  + i1 *args.ne0  + i0;

        dst_ptr[dst_idx] = src0_ptr[src_idx];
    }
}

constant bool FC_pad_circular [[function_constant(FC_PAD + 0)]];

// circular means on a torus, so the coordinates wrap around
static inline int32_t wrap_around(int32_t coord, int32_t size) {
    return ((coord % size) + size) % size;
}

kernel void kernel_pad_f32(
    constant ggml_metal_kargs_pad & args,
    device  const char * src0,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {
    const int32_t i3 = tgpig.z;
    const int32_t i2 = tgpig.y;
    const int32_t k0 = tgpig.x/args.ne1;
    const int32_t i1 = tgpig.x - k0*args.ne1;

    const int32_t ne00 = args.ne00;
    const int32_t ne01 = args.ne01;
    const int32_t ne02 = args.ne02;
    const int32_t ne03 = args.ne03;

    int32_t i01 = i1 - args.lp1;
    int32_t i02 = i2 - args.lp2;
    int32_t i03 = i3 - args.lp3;

    if (FC_pad_circular) {
        i01 = wrap_around(i01, ne01);
        i02 = wrap_around(i02, ne02);
        i03 = wrap_around(i03, ne03);
    }

    device float * dst_ptr = (device float *) (dst + i3*args.nb3 + i2*args.nb2 + i1*args.nb1);

    // the row lies in the padded region, so no source row backs it
    if (i01 < 0 || i01 >= ne01 ||
        i02 < 0 || i02 >= ne02 ||
        i03 < 0 || i03 >= ne03) {
        for (int32_t l0 = 0; l0 < 1024; l0 += ntg.x) {
            const int32_t i0 = k0*1024 + tpitg.x + l0;
            if (i0 >= args.ne0) {
                break;
            }

            dst_ptr[i0] = 0.0f;
        }

        return;
    }

    device const char * src0_row = src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01;

    for (int32_t l0 = 0; l0 < 1024; l0 += ntg.x) {
        const int32_t i0 = k0*1024 + tpitg.x + l0;
        if (i0 >= args.ne0) {
            break;
        }

        int32_t i00 = i0 - args.lp0;

        if (FC_pad_circular) {
            i00 = wrap_around(i00, ne00);
        }

        dst_ptr[i0] = i00 >= 0 && i00 < ne00 ? *((device const float *) (src0_row + i00*args.nb00)) : 0.0f;
    }
}

// TODO: this is slow - optimize
kernel void kernel_pad_reflect_1d_f32(
    constant   ggml_metal_kargs_pad_reflect_1d & args,
    device  const char * src0,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3  tgpg[[threadgroups_per_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    const int64_t i3 = tgpig.z;
    const int64_t i2 = tgpig.y;
    const int64_t i1 = tgpig.x;

    const int64_t i03 = i3;
    const int64_t i02 = i2;
    const int64_t i01 = i1;

    device const float * src0_ptr = (device const float *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
    device       float * dst_ptr  = (device       float *) (dst  +  i3*args.nb3  +  i2*args.nb2  +  i1*args.nb1);

    if (i1 < args.ne01 && i2 < args.ne02 && i3 < args.ne03) {
        for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
            if (i0 < args.p0) {
                dst_ptr[i0] = src0_ptr[args.p0 - i0];
            } else if (i0 < args.ne0 - args.p1) {
                dst_ptr[i0] = src0_ptr[i0 - args.p0];
            } else {
                dst_ptr[i0] = src0_ptr[(args.ne0 - args.p1 - args.p0) - (args.p1 + 1 - (args.ne0 - i0)) - 1];
            }
        }
    }
}

kernel void kernel_arange_f32(
    constant   ggml_metal_kargs_arange & args,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    device float * dst_ptr = (device float *) dst;

    for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
        dst_ptr[i0] = args.start + args.step * i0;
    }
}

kernel void kernel_timestep_embedding_f32(
    constant  ggml_metal_kargs_timestep_embedding & args,
    device  const char * src0,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    int i = tgpig.x;
    device float * embed_data = (device float *)(dst + i*args.nb1);

    int half_ = args.dim / 2;
    for (int j = tpitg.x; j < half_; j += ntg.x) {
        float timestep = ((device float *)src0)[i];
        float freq = (float)exp(-log((float)args.max_period) * j / half_);
        float arg = timestep * freq;
        embed_data[j        ] = cos(arg);
        embed_data[j + half_] = sin(arg);
    }

    if (args.dim % 2 != 0 && tpitg.x == 0) {
        embed_data[2 * half_] = 0.f;
    }
}

kernel void kernel_opt_step_adamw_f32(
        constant    ggml_metal_kargs_opt_step_adamw & args,
        device       float * x,
        device const float * g,
        device       float * g_m,
        device       float * g_v,
        device const float * pars,
        uint        gid[[thread_position_in_grid]]) {

    if (gid >= args.np) {
        return;
    }

    const float alpha  = pars[0];
    const float beta1  = pars[1];
    const float beta2  = pars[2];
    const float eps    = pars[3];
    const float wd     = pars[4];
    const float beta1h = pars[5];
    const float beta2h = pars[6];

    const float gi = g[gid];
    const float gmi = g_m[gid] * beta1 +      gi * (1.0f - beta1);
    const float gvi = g_v[gid] * beta2 + gi * gi * (1.0f - beta2);

    g_m[gid] = gmi;
    g_v[gid] = gvi;

    const float mh =      gmi * beta1h;
    const float vh = sqrt(gvi * beta2h) + eps;

    x[gid] = x[gid] * (1.0f - alpha * wd) - alpha * mh / vh;
}

kernel void kernel_opt_step_sgd_f32(
        constant    ggml_metal_kargs_opt_step_sgd & args,
        device       float * x,
        device const float * g,
        device const float * pars,
        uint        gid[[thread_position_in_grid]]) {

    if (gid >= args.np) {
        return;
    }

    x[gid] = x[gid] * (1.0f - pars[0] * pars[1]) - pars[0] * g[gid];
}

template<typename T>
kernel void kernel_memset(
        constant ggml_metal_kargs_memset & args,
        device T * dst,
        uint tpig[[thread_position_in_grid]]) {
    dst[tpig] = args.val;
}

typedef decltype(kernel_memset<int64_t>) kernel_memset_t;

template [[host_name("kernel_memset_i64")]] kernel kernel_memset_t kernel_memset<int64_t>;

constant short FC_count_equal_nsg [[function_constant(FC_COUNT_EQUAL + 0)]];

template<typename T>
kernel void kernel_count_equal(
        constant ggml_metal_kargs_count_equal & args,
        device   const char * src0,
        device   const char * src1,
        device   atomic_int * dst,
        threadgroup int32_t * shmem_i32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    using T4 = typename value_type_4<T>::type;

    const short NSG = FC_count_equal_nsg;

    const int i3 = tgpig.z;
    const int i2 = tgpig.y;
    const int i1 = tgpig.x;

    if (i3 >= args.ne03 || i2 >= args.ne02 || i1 >= args.ne01) {
        return;
    }

    int sum = 0;

    device const char * base0 = src0 + i1*args.nb01 + i2*args.nb02 + i3*args.nb03;
    device const char * base1 = src1 + i1*args.nb11 + i2*args.nb12 + i3*args.nb13;

    for (int64_t i0 = tpitg.x; i0 < args.ne00; i0 += ntg.x) {
        const T v0 = *(device const T *)(base0 + i0*args.nb00);
        const T v1 = *(device const T *)(base1 + i0*args.nb10);
        sum += (v0 == v1);
    }

    sum = simd_sum(sum);

    if (tiisg == 0) {
        shmem_i32[sgitg] = sum;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float v = 0.0f;
        if (tpitg.x < NSG) {
            v = shmem_i32[tpitg.x];
        }

        float total = simd_sum(v);
        if (tpitg.x == 0) {
            atomic_fetch_add_explicit(dst, (int32_t) total, memory_order_relaxed);
        }
    }
}

typedef decltype(kernel_count_equal<int32_t>) kernel_count_equal_t;

template [[host_name("kernel_count_equal_i32")]] kernel kernel_count_equal_t kernel_count_equal<int32_t>;

template <typename T>
kernel void kernel_snake(
        constant ggml_metal_kargs_snake & args,
        device const T     * x,
        device const float * a,
        device const float * inv_b,
        device       T     * dst,
        uint         tgpig [[threadgroup_position_in_grid]],
        uint         tpitg [[thread_position_in_threadgroup]],
        uint         ntg   [[threads_per_threadgroup]]) {

    const int idx = tgpig * ntg + tpitg;
    if (idx >= args.T * args.C) {
        return;
    }

    const int   c  = idx / args.T;  // x is [T, C], a / inv_b collapse to [1, C]
    const float xi = float(x[idx]);
    const float si = sin(a[c] * xi);
    dst[idx] = T(xi + si * si * inv_b[c]);
}

template [[host_name("kernel_snake_f32")]]  kernel void kernel_snake<float>(constant ggml_metal_kargs_snake &, device const float *, device const float *, device const float *, device float *, uint, uint, uint);
template [[host_name("kernel_snake_f16")]]  kernel void kernel_snake<half>(constant ggml_metal_kargs_snake &, device const half *, device const float *, device const float *, device half *, uint, uint, uint);
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_snake_bf16")]] kernel void kernel_snake<bfloat>(constant ggml_metal_kargs_snake &, device const bfloat *, device const float *, device const float *, device bfloat *, uint, uint, uint);
#endif

template<int N, typename src_t>
kernel void kernel_fwht(
        constant ggml_metal_kargs_fwht & args,
        device const src_t * src,
        device float * dst,
        device const float * signs,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort3  ntg[[threads_per_threadgroup]]) {

    constexpr int NW = N_SIMDWIDTH;
    constexpr int NE = N / NW;

    const float scale = 1.0f / sqrt((float) N);

    const int sg_per_tg = ntg.x / NW;
    const int64_t r = tgpig.x * sg_per_tg + sgitg;
    if (r >= args.nrows) {
        return;
    }

    src += r * N;
    dst += r * N;

    const int lane = tiisg;

    float reg[NE];
    for (int i = 0; i < NE; i++) {
        reg[i] = float(src[i*NW + lane])*scale;
    }
    if (args.ns > 0) {
        // ns is a multiple of N: row r takes signs (r % (ns / N)) N .. + N
        device const float * sg = signs + (int) (r % (args.ns / N)) * N;
        for (int i = 0; i < NE; i++) {
            reg[i] *= sg[i*NW + lane];
        }
    }
    for (int i = 1; i < NW; i *= 2) {
        for (int j = 0; j < NE; j++) {
            const float val = reg[j];
            const float val2 = simd_shuffle_xor(val, i);
            reg[j] = val2 - val + 2*((lane & i) == 0)*val;
        }
    }

    for (int i = NW; i < N; i *= 2) {
        const int step = i / NW;
        for (int j = 0; j < NE; j += (2 * step)) {
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k ];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

    for (int i = 0; i < NE; i++) {
        dst[i*NW + lane] = reg[i];
    }
}

// Wide blocks: one row per threadgroup instead of per simdgroup, so each thread keeps
// N/NT values rather than N/32. Butterflies below the simdgroup width still shuffle;
// those up to NT go through threadgroup memory; the rest stay in registers.
// TODO: try avoiding branch https://github.com/ggml-org/llama.cpp/pull/29094#discussion_r4049563223
// TODO: try to unroll loops
template<int N, int NT, typename src_t>
kernel void kernel_fwht_tg(
        constant ggml_metal_kargs_fwht & args,
        device const src_t * src,
        device float * dst,
        device const float * signs,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort3  ntg[[threads_per_threadgroup]]) {

    constexpr int NW = N_SIMDWIDTH;
    constexpr int NE = N / NT;

    threadgroup float shmem[N];

    const float scale = 1.0f / sqrt((float) N);

    const int64_t r = tgpig.x;
    if (r >= args.nrows) {
        return;
    }

    src += r * N;
    dst += r * N;

    const int tid = sgitg * NW + tiisg;

    float reg[NE];
    for (int i = 0; i < NE; i++) {
        reg[i] = float(src[i*NT + tid])*scale;
    }
    if (args.ns > 0) {
        // ns is a multiple of N: row r takes signs (r % (ns / N)) N .. + N
        device const float * sg = signs + (int) (r % (args.ns / N)) * N;
        for (int i = 0; i < NE; i++) {
            reg[i] *= sg[i*NT + tid];
        }
    }

    for (int i = 1; i < NW; i *= 2) {
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = simd_shuffle_xor(val, i);
            reg[j] = (tid & i) == 0 ? val2 + val : val2 - val;
        }
    }

    for (int i = NW; i < NT; i *= 2) {
        for (int j = 0; j < NE; j++) {
            shmem[j*NT + tid] = reg[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = shmem[j*NT + (tid ^ i)];
            reg[j] = (tid & i) == 0 ? val2 + val : val2 - val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = NT; i < N; i *= 2) {
        const int step = i / NT;
        for (int j = 0; j < NE; j += (2 * step)) {
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k ];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

    for (int i = 0; i < NE; i++) {
        dst[i*NT + tid] = reg[i];
    }
}

typedef decltype(kernel_fwht<64, float>) kernel_fwht_f32_t;
typedef decltype(kernel_fwht<64, half>)  kernel_fwht_f16_t;

template [[host_name("kernel_fwht_f32_64")]]  kernel kernel_fwht_f32_t kernel_fwht<64,  float>;
template [[host_name("kernel_fwht_f32_128")]] kernel kernel_fwht_f32_t kernel_fwht<128, float>;
template [[host_name("kernel_fwht_f32_256")]] kernel kernel_fwht_f32_t kernel_fwht<256, float>;

template [[host_name("kernel_fwht_f16_64")]]  kernel kernel_fwht_f16_t kernel_fwht<64,  half>;
template [[host_name("kernel_fwht_f16_128")]] kernel kernel_fwht_f16_t kernel_fwht<128, half>;
template [[host_name("kernel_fwht_f16_256")]] kernel kernel_fwht_f16_t kernel_fwht<256, half>;

template [[host_name("kernel_fwht_f32_512")]]  kernel kernel_fwht_f32_t kernel_fwht_tg<512,  GGML_METAL_FWHT_TG_NT, float>;
template [[host_name("kernel_fwht_f32_1024")]] kernel kernel_fwht_f32_t kernel_fwht_tg<1024, GGML_METAL_FWHT_TG_NT, float>;
template [[host_name("kernel_fwht_f32_2048")]] kernel kernel_fwht_f32_t kernel_fwht_tg<2048, GGML_METAL_FWHT_TG_NT, float>;
template [[host_name("kernel_fwht_f32_4096")]] kernel kernel_fwht_f32_t kernel_fwht_tg<4096, GGML_METAL_FWHT_TG_NT, float>;
template [[host_name("kernel_fwht_f32_8192")]] kernel kernel_fwht_f32_t kernel_fwht_tg<8192, GGML_METAL_FWHT_TG_NT, float>;

template [[host_name("kernel_fwht_f16_512")]]  kernel kernel_fwht_f16_t kernel_fwht_tg<512,  GGML_METAL_FWHT_TG_NT, half>;
template [[host_name("kernel_fwht_f16_1024")]] kernel kernel_fwht_f16_t kernel_fwht_tg<1024, GGML_METAL_FWHT_TG_NT, half>;
template [[host_name("kernel_fwht_f16_2048")]] kernel kernel_fwht_f16_t kernel_fwht_tg<2048, GGML_METAL_FWHT_TG_NT, half>;
template [[host_name("kernel_fwht_f16_4096")]] kernel kernel_fwht_f16_t kernel_fwht_tg<4096, GGML_METAL_FWHT_TG_NT, half>;
template [[host_name("kernel_fwht_f16_8192")]] kernel kernel_fwht_f16_t kernel_fwht_tg<8192, GGML_METAL_FWHT_TG_NT, half>;

constant int FC_dsv4_hc_n_hc [[function_constant(FC_DSV4_HC + 0)]];

kernel void kernel_dsv4_hc_comb_f32(
        constant ggml_metal_kargs_dsv4_hc_comb & args,
        device const char * mixes,
        device const char * scale,
        device const char * base,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    constexpr ushort hc = 4;
    constexpr ushort comb_offset = 2*hc;

    const int it = tgpig.x*ntg.y + sgitg;
    if (it >= args.n_tokens) {
        return;
    }

    float scale_lane = 0.0f;
    if (tiisg == 0) {
        scale_lane = *(device const float *) (scale + 2*args.nb_s0);
    }
    const float scale_comb = simd_shuffle(scale_lane, 0);

    float v = 0.0f;
    if (tiisg < hc*hc) {
        v = *(device const float *) (mixes + (comb_offset + tiisg)*args.nb_m0 + it*args.nb_m1)*scale_comb
          + *(device const float *) (base   + (comb_offset + tiisg)*args.nb_b0);
    }

    // Softmax across destinations (the four contiguous lanes for each source).
    float vmax = max(v, simd_shuffle_xor(v, 1));
    vmax = max(vmax, simd_shuffle_xor(vmax, 2));
    v = exp(v - vmax);

    float sum = v + simd_shuffle_xor(v, 1);
    sum += simd_shuffle_xor(sum, 2);
    v = v/sum + args.eps;

    // Normalize columns: equal destination indices are four lanes apart.
    sum = v + simd_shuffle_xor(v, 4);
    sum += simd_shuffle_xor(sum, 8);
    v /= sum + args.eps;

    for (int i = 1; i < args.n_iter; ++i) {
        sum = v + simd_shuffle_xor(v, 1);
        sum += simd_shuffle_xor(sum, 2);
        v /= sum + args.eps;

        sum = v + simd_shuffle_xor(v, 4);
        sum += simd_shuffle_xor(sum, 8);
        v /= sum + args.eps;
    }

    if (tiisg < hc*hc) {
        const ushort idst = tiisg & 3;
        const ushort isrc = tiisg >> 2;
        *(device float *) (dst + idst*args.nb_d0 + isrc*args.nb_d1 + it*args.nb_d2) = v;
    }
}

kernel void kernel_dsv4_hc_pre_f32(
        constant ggml_metal_kargs_dsv4_hc_pre & args,
        device const char * x,
        device const char * weights,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int it = tgpig.y;
    const int i0 = ((int) tgpig.x*ntg.y + sgitg)*32 + tiisg;

    if (i0 >= args.n_embd) {
        return;
    }

    device const char * xb = x + i0*args.nb_x0 + it*args.nb_x2;
    float result = 0.0f;
    FOR_UNROLL (int ih = 0; ih < FC_dsv4_hc_n_hc; ++ih) {
        const float xv = *(device const float *) (xb + ih*args.nb_x1);
        const float wv = *(device const float *) (weights + ih*args.nb_w0 + it*args.nb_w1);
        result = fma(xv, wv, result);
    }

    *(device float *) (dst + i0*args.nb_d0 + it*args.nb_d1) = args.scale*result;
}

kernel void kernel_dsv4_hc_pre_gated_f32(
        constant ggml_metal_kargs_dsv4_hc_pre & args,
        device const char * x,
        device const char * gate,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int it = tgpig.y;
    const int i0 = ((int) tgpig.x*ntg.y + sgitg)*32 + tiisg;

    if (i0 >= args.n_embd) {
        return;
    }

    device const char * xb = x    + i0*args.nb_x0 + it*args.nb_x2;
    device const char * gb = gate + i0*args.nb_w0 + it*args.nb_w2;
    float result = 0.0f;
    FOR_UNROLL (int ih = 0; ih < FC_dsv4_hc_n_hc; ++ih) {
        const float g  = 1.0f/(1.0f + exp(-*(device const float *) (gb + ih*args.nb_w1)));
        const float xv = *(device const float *) (xb + ih*args.nb_x1);
        result = fma(xv, g, result);
    }

    *(device float *) (dst + i0*args.nb_d0 + it*args.nb_d1) = args.scale*result;
}

kernel void kernel_dsv4_hc_post_nocomb_f32(
        constant ggml_metal_kargs_dsv4_hc_post & args,
        device const char * x,
        device const char * residual,
        device const char * post,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    constexpr ushort hc = 4;

    const int it = tgpig.y;
    const int i0 = ((int) tgpig.x*ntg.y + sgitg)*32 + tiisg;

    float post_lane = 0.0f;
    if (tiisg < hc) {
        post_lane = *(device const float *) (post + tiisg*args.nb_p0 + it*args.nb_p1);
        if (args.post_sigmoid) {
            post_lane = args.post_scale*(1.0f/(1.0f + exp(-post_lane)));
        }
    }

    float post_reg[hc];
    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        post_reg[idst] = simd_shuffle(post_lane, idst);
    }

    if (i0 >= args.n_embd) {
        return;
    }

    const float xv = *(device const float *) (x + i0*args.nb_x0 + it*args.nb_x1);
    device const char * rb = residual + i0*args.nb_r0 + it*args.nb_r2;
    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        const float rv = *(device const float *) (rb + idst*args.nb_r1);
        *(device float *) (dst + i0*args.nb_d0 + idst*args.nb_d1 + it*args.nb_d2) = xv*post_reg[idst] + rv;
    }
}

kernel void kernel_dsv4_hc_post_f32(
        constant ggml_metal_kargs_dsv4_hc_post & args,
        device const char * x,
        device const char * residual,
        device const char * post,
        device const char * comb,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    constexpr ushort hc = 4;

    const int it = tgpig.y;
    const int i0 = ((int) tgpig.x*ntg.y + sgitg)*32 + tiisg;

    float coeff_lane = 0.0f;
    if (tiisg < hc) {
        coeff_lane = *(device const float *) (post + tiisg*args.nb_p0 + it*args.nb_p1);
        if (args.post_sigmoid) {
            coeff_lane = args.post_scale*(1.0f/(1.0f + exp(-coeff_lane)));
        }
    } else if (tiisg < hc + hc*hc) {
        const ushort idx  = tiisg - hc;
        const ushort idst = idx & 3;
        const ushort isrc = idx >> 2;
        coeff_lane = *(device const float *) (comb + idst*args.nb_c0 + isrc*args.nb_c1 + it*args.nb_c2);
    }

    float post_reg[hc];
    float comb_reg[hc][hc];
    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        post_reg[idst] = simd_shuffle(coeff_lane, idst);
    }
    FOR_UNROLL (ushort isrc = 0; isrc < hc; ++isrc) {
        FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
            comb_reg[isrc][idst] = simd_shuffle(coeff_lane, hc + idst + hc*isrc);
        }
    }

    if (i0 >= args.n_embd) {
        return;
    }

    const float xv = *(device const float *) (x + i0*args.nb_x0 + it*args.nb_x1);
    float result[hc];
    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        result[idst] = xv*post_reg[idst];
    }

    device const char * rb = residual + i0*args.nb_r0 + it*args.nb_r2;
    FOR_UNROLL (ushort isrc = 0; isrc < hc; ++isrc) {
        const float rv = *(device const float *) (rb + isrc*args.nb_r1);
        FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
            result[idst] = fma(rv, comb_reg[isrc][idst], result[idst]);
        }
    }

    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        *(device float *) (dst + i0*args.nb_d0 + idst*args.nb_d1 + it*args.nb_d2) = result[idst];
    }
}

constant bool FC_top_k_mask_has_score  [[function_constant(FC_TOP_K_MASK + 0)]];
constant bool FC_top_k_mask_has_blocks [[function_constant(FC_TOP_K_MASK + 1)]];
constant bool FC_top_k_mask_has_extra  [[function_constant(FC_TOP_K_MASK + 2)]];
constant bool FC_top_k_mask_vec        [[function_constant(FC_TOP_K_MASK + 3)]];

// the fill runs before the scatter, both are fully parallel over the whole dst and over the picks of one row
template <typename T>
kernel void kernel_top_k_mask_fill(
        constant ggml_metal_kargs_top_k_mask & args,
        device char * dst,
        uint  tid[[thread_position_in_grid]],
        uint ntot[[threads_per_grid]]) {
    using T4 = typename value_type_4<T>::type;

    const T ninf = T(-INFINITY);

    if (FC_top_k_mask_vec) {
        device T4 * dst_4 = (device T4 *) dst;
        for (int64_t i = tid; i < args.n_elems/4; i += ntot) {
            dst_4[i] = T4(ninf);
        }
    } else {
        device T * dst_t = (device T *) dst;
        for (int64_t i = tid; i < args.n_elems; i += ntot) {
            dst_t[i] = ninf;
        }
    }
}

typedef decltype(kernel_top_k_mask_fill<half>)  kernel_top_k_mask_fill_h_t;
typedef decltype(kernel_top_k_mask_fill<float>) kernel_top_k_mask_fill_f_t;

template [[host_name("kernel_top_k_mask_fill_f16")]] kernel kernel_top_k_mask_fill_h_t kernel_top_k_mask_fill<half>;
template [[host_name("kernel_top_k_mask_fill_f32")]] kernel kernel_top_k_mask_fill_f_t kernel_top_k_mask_fill<float>;

// one threadgroup per row: copy the mask cells of the live picks and of the extra cells over the fill
template <typename T>
kernel void kernel_top_k_mask(
        constant ggml_metal_kargs_top_k_mask & args,
        device const  char * mask,
        device const  char * top_k,
        device const  char * score,
        device const  char * blocks,
        device const  char * extra,
        device        char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        uint3   tpitg[[thread_position_in_threadgroup]],
        uint3 ntg_max[[threads_per_threadgroup]]) {
    using T4 = typename value_type_4<T>::type;

    const int i1 = tgpig.x;
    const int i2 = tgpig.y;
    const int i3 = tgpig.z;

    const int   tiitg = tpitg.x;
    const int     ntg = ntg_max.x;

    device const char * mask_row  = mask  + (i1 % args.m1)*args.nbm1 + (i2 % args.m2)*args.nbm2 + (i3 % args.m3)*args.nbm3;
    device       char * dst_row   = dst   + i1*args.nb1 + i2*args.nb2 + i3*args.nb3;
    device const char * top_k_row = top_k + i1*args.nbk1 + i2*args.nbk2 + i3*args.nbk3;

    device const T * mask_row_t = (device const T *) mask_row;
    device       T * dst_row_t  = (device       T *) dst_row;

    for (int i = tiitg; i < args.n_top; i += ntg) {
        const int32_t p = *(device const int32_t *) (top_k_row + i*args.nbk0);
        if (p < 0 || p >= args.n_pick) {
            continue;
        }
        if (FC_top_k_mask_has_score && !(*(device const float *) (score + p*args.nbs0 + i1*args.nbs1 + i2*args.nbs2 + i3*args.nbs3) > -INFINITY)) {
            continue;
        }
        if (FC_top_k_mask_has_blocks) {
            FOR_UNROLL (int k = 0; k < args.n_blk; ++k) {
                const int32_t c = *(device const int32_t *) (blocks + k*args.nbb0 + p*args.nbb1);
                if (c >= 0 && c < args.n_kv) {
                    dst_row_t[c] = mask_row_t[c];
                }
            }
        } else if (p < args.n_kv) {
            dst_row_t[p] = mask_row_t[p];
        }
    }

    if (FC_top_k_mask_has_extra) {
        for (int i = tiitg; i < args.n_extra; i += ntg) {
            const int32_t c = *(device const int32_t *) (extra + i*args.nbe0 + i1*args.nbe1 + i2*args.nbe2 + i3*args.nbe3);
            if (c >= 0 && c < args.n_kv) {
                dst_row_t[c] = mask_row_t[c];
            }
        }
    }
}

typedef decltype(kernel_top_k_mask<half>)  kernel_top_k_mask_h_t;
typedef decltype(kernel_top_k_mask<float>) kernel_top_k_mask_f_t;

template [[host_name("kernel_top_k_mask_f16")]] kernel kernel_top_k_mask_h_t kernel_top_k_mask<half>;
template [[host_name("kernel_top_k_mask_f32")]] kernel kernel_top_k_mask_f_t kernel_top_k_mask<float>;

// see ggml_fp8_round. A simdgroup takes one group of values. The scale and the steps are powers of two, so they are found in the exponents:
// a division by 448 need not be exact here
kernel void kernel_fp8_round_f32(
        constant ggml_metal_kargs_fp8_round & args,
        device const char * src0,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgsz [[threads_per_simdgroup]]) {
    const int i1 = tgpig.y;
    const int i2 = tgpig.z%args.ne02;
    const int i3 = tgpig.z/args.ne02;

    device const float * x = (device const float *) (src0 + i1*args.nb01 + i2*args.nb02 + i3*args.nb03) + tgpig.x*args.group;
    device       float * y = (device       float *) (dst  + i1*args.nb1  + i2*args.nb2  + i3*args.nb3)  + tgpig.x*args.group;

    // magnitudes compare as their bits
    uint amax = as_type<uint>(args.amax_floor);
    for (int i = tiisg; i < args.group; i += sgsz) {
        amax = max(amax, as_type<uint>(x[i]) & 0x7FFFFFFFu);
    }
    amax = simd_max(amax);

    // the exponent field of the least power of two s with amax <= 448 s, 448 = 1.75 2^8
    const int es = max((int) ((amax + 0x1FFFFFu) >> 23) - 8, 1);

    for (int i = tiisg; i < args.group; i += sgsz) {
        // e4m3 keeps three bits behind the leading one, and its normal values begin at 2^-6 s
        const int e = max(max((int) ((as_type<uint>(x[i]) >> 23) & 255u), es - 6) - 3, 1);

        y[i] = rint(x[i]*as_type<float>((uint) (254 - e) << 23))*as_type<float>((uint) e << 23);
    }
}

// GGML_OP_REL_BIAS_MASK
//
//   bias = b < n_bins ? table[b, h, t] : 0.0f       b = idx[k, t]; b == n_bins: the implicit zero bin of an unpadded table
//   v    = sinks ? bias - sinks[h, t] : bias         one f32 subtraction
//   dst[k, j, h, s] = cast(v + mask[k, j, 0, s]),  t = j + s*n_tq
//
// one thread per key of one token: the key's bin and mask value are read once, then the bias of every head is added
// in f32 and rounded once to the type of dst (the cast of an f32 add, as ggml_cast(ggml_add(...)) does it). The sink
// subtraction and the add are two statements on separate values: no product, nothing to contract, the same two
// roundings as the chain (ggml_sub of the sinks from the padded table, then this kernel without sinks)
// ref: ggml_compute_forward_rel_bias_mask (ggml-cpu/ops.cpp), rel_bias_mask_kernel (ggml-cuda/rel-bias-mask.cu)
// HZ (the _hz kernels, for a small grid as at decode; GGML_METAL_REL_BIAS_HEADS_Z=0: without): one head per thread, the
// heads on grid z, instead of every head in a loop of one thread: the same expression per element, bit for bit
template<typename TM, typename TD, bool HZ>
kernel void kernel_rel_bias_mask(
        constant ggml_metal_kargs_rel_bias_mask & args,
        device const char * table,
        device const char * idx,
        device const char * mask,
        device       char * dst,
        device const char * sinks,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int64_t k = (int64_t) tgpig.x*ntg.x + tpitg.x;

    if (k >= args.n_kv) {
        return;
    }

    const int64_t t = tgpig.y;
    const int64_t s = t/args.n_tq;
    const int64_t j = t - s*args.n_tq;

    const int32_t b = ((device const int32_t *) (idx + k*args.nbi0 + t*args.nbi1))[0];
    const float   m = (float) ((device const TM *) (mask + k*args.nbm0 + j*args.nbm1 + s*args.nbm3))[0];

    const bool in_table = b < args.n_bins;

    device const char * tab = table + t*args.nbt2 + (in_table ? b : 0)*args.nbt0;
    device const char * snk = sinks + t*args.nbs1;
    device       char * d   = dst + k*args.nb0 + j*args.nb1 + s*args.nb3;

    const int h0 = HZ ? (int) tgpig.z : 0;
    const int h1 = HZ ? (int) tgpig.z + 1 : args.n_head;

    for (int h = h0; h < h1; ++h) {
        float bias = in_table ? ((device const float *) (tab + h*args.nbt1))[0] : 0.0f;
        if (args.has_sinks) {
            bias = bias - ((device const float *) (snk + h*args.nbs0))[0];
        }
        const float v = bias + m;

        ((device TD *) (d + h*args.nb2))[0] = (TD) v;
    }
}

typedef decltype(kernel_rel_bias_mask<half, half, false>) kernel_rel_bias_mask_t;

template [[host_name("kernel_rel_bias_mask_f16_f16")]]    kernel kernel_rel_bias_mask_t kernel_rel_bias_mask<half,  half,  false>;
template [[host_name("kernel_rel_bias_mask_f16_f32")]]    kernel kernel_rel_bias_mask_t kernel_rel_bias_mask<half,  float, false>;
template [[host_name("kernel_rel_bias_mask_f32_f16")]]    kernel kernel_rel_bias_mask_t kernel_rel_bias_mask<float, half,  false>;
template [[host_name("kernel_rel_bias_mask_f32_f32")]]    kernel kernel_rel_bias_mask_t kernel_rel_bias_mask<float, float, false>;
template [[host_name("kernel_rel_bias_mask_f16_f16_hz")]] kernel kernel_rel_bias_mask_t kernel_rel_bias_mask<half,  half,  true>;
template [[host_name("kernel_rel_bias_mask_f16_f32_hz")]] kernel kernel_rel_bias_mask_t kernel_rel_bias_mask<half,  float, true>;
template [[host_name("kernel_rel_bias_mask_f32_f16_hz")]] kernel kernel_rel_bias_mask_t kernel_rel_bias_mask<float, half,  true>;
template [[host_name("kernel_rel_bias_mask_f32_f32_hz")]] kernel kernel_rel_bias_mask_t kernel_rel_bias_mask<float, float, true>;

// GGML_OP_DEPTH_MIX: Inkling's attention over the depth, one threadgroup per token:
//   s_j       = rms_norm(states[j][:, t], eps)          the sum of squares as kernel_rms_norm (simd_sum, threadgroup sum)
//   z[j, q]   = dot(s_j, query[:, q])
//   p[:, q]   = softmax_j(z[:, q]*scale)                 max subtracted, exp, times 1/sum
//   out[:, q, t] = sum_j s_j*p[j, q]                     j in order from 0
// Not bit for bit with the Metal chain (its two matmuls sum in their own order): tested against a float64 mix and the
// chain within a tolerance
// ref: ggml_compute_forward_depth_mix (ggml-cpu/ops.cpp), depth_mix_f32_generic (ggml-cuda/depth-mix.cu)
// QB: the queries taken per pass. 1 (the _q1 kernels, the default; GGML_METAL_DEPTH_MIX_QB=4 selects the others) holds
// 9 scores per thread instead of 36: fewer registers, 27 -> 19 us per one-query node on an M2 Pro. Each query's sums
// run over the same values in the same order either way, so the output is bit for bit the same
template <typename T, short QB>
kernel void kernel_depth_mix_impl(
        constant ggml_metal_kargs_depth_mix & args,
        device const char * query,
        device const char * st0,
        device const char * st1,
        device const char * st2,
        device const char * st3,
        device const char * st4,
        device const char * st5,
        device const char * st6,
        device const char * st7,
        device const char * st8,
        device       char * dst,
        threadgroup float * shmem [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    constexpr short KM = GGML_METAL_DEPTH_MIX_MAX_K;

    const int t = tgpig.x;
    const int k = args.k;

    threadgroup float * sh_ss = shmem;          // [KM][32]
    threadgroup float * sh_z  = shmem + KM*32;  // [KM*QB][32]

    device const T * x[KM] = {
        (device const T *) (st0 + t*args.nbs1[0]), (device const T *) (st1 + t*args.nbs1[1]),
        (device const T *) (st2 + t*args.nbs1[2]), (device const T *) (st3 + t*args.nbs1[3]),
        (device const T *) (st4 + t*args.nbs1[4]), (device const T *) (st5 + t*args.nbs1[5]),
        (device const T *) (st6 + t*args.nbs1[6]), (device const T *) (st7 + t*args.nbs1[7]),
        (device const T *) (st8 + t*args.nbs1[8]),
    };

    // the sums of squares of the k rows
    float r[KM];
    FOR_UNROLL (short j = 0; j < KM; ++j) {
        r[j] = 0.0f;
    }

    for (int i = tpitg.x; i < args.d_t; i += ntg.x) {
        FOR_UNROLL (short j = 0; j < KM; ++j) {
            if (j < k) {
                const T v = x[j][i];
                r[j] += dot(v, v);
            }
        }
    }

    if (sgitg == 0) {
        FOR_UNROLL (short j = 0; j < KM; ++j) {
            sh_ss[j*32 + tiisg] = 0.0f;
        }
    }

    FOR_UNROLL (short j = 0; j < KM; ++j) {
        r[j] = simd_sum(r[j]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        FOR_UNROLL (short j = 0; j < KM; ++j) {
            sh_ss[j*32 + sgitg] = r[j];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL (short j = 0; j < KM; ++j) {
        const float sum  = simd_sum(sh_ss[j*32 + tiisg]);
        const float mean = sum/args.d;
        r[j] = 1.0f/sqrt(mean + args.eps);
    }

    for (int q0 = 0; q0 < args.Q; q0 += QB) {
        const int nq = min((int) QB, args.Q - q0);

        // the scores
        float z[KM][QB];
        FOR_UNROLL (short j = 0; j < KM; ++j) {
            FOR_UNROLL (short q = 0; q < QB; ++q) {
                z[j][q] = 0.0f;
            }
        }

        for (int i = tpitg.x; i < args.d_t; i += ntg.x) {
            T qv[QB];
            FOR_UNROLL (short q = 0; q < QB; ++q) {
                qv[q] = q < nq ? ((device const T *) (query + (q0 + q)*args.nbq1))[i] : T(0.0f);
            }
            FOR_UNROLL (short j = 0; j < KM; ++j) {
                if (j < k) {
                    const T s = x[j][i]*r[j];
                    FOR_UNROLL (short q = 0; q < QB; ++q) {
                        z[j][q] += dot(s, qv[q]);
                    }
                }
            }
        }

        if (sgitg == 0) {
            FOR_UNROLL (short j = 0; j < KM*QB; ++j) {
                sh_z[j*32 + tiisg] = 0.0f;
            }
        }

        FOR_UNROLL (short j = 0; j < KM; ++j) {
            FOR_UNROLL (short q = 0; q < QB; ++q) {
                z[j][q] = simd_sum(z[j][q]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            FOR_UNROLL (short j = 0; j < KM; ++j) {
                FOR_UNROLL (short q = 0; q < QB; ++q) {
                    sh_z[(j*QB + q)*32 + sgitg] = z[j][q];
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // the softmax over the k states, per query
        FOR_UNROLL (short q = 0; q < QB; ++q) {
            float zmax = -INFINITY;
            FOR_UNROLL (short j = 0; j < KM; ++j) {
                z[j][q] = simd_sum(sh_z[(j*QB + q)*32 + tiisg])*args.scale;
                if (j < k) {
                    zmax = max(zmax, z[j][q]);
                }
            }
            float zsum = 0.0f;
            FOR_UNROLL (short j = 0; j < KM; ++j) {
                z[j][q] = j < k ? exp(z[j][q] - zmax) : 0.0f;
                zsum += z[j][q];
            }
            const float inv = 1.0f/zsum;
            FOR_UNROLL (short j = 0; j < KM; ++j) {
                z[j][q] *= inv;
            }
        }

        // the weighted sums
        for (int i = tpitg.x; i < args.d_t; i += ntg.x) {
            T o[QB];
            FOR_UNROLL (short q = 0; q < QB; ++q) {
                o[q] = T(0.0f);
            }
            FOR_UNROLL (short j = 0; j < KM; ++j) {
                if (j < k) {
                    const T s = x[j][i]*r[j];
                    FOR_UNROLL (short q = 0; q < QB; ++q) {
                        o[q] += s*z[j][q];
                    }
                }
            }
            FOR_UNROLL (short q = 0; q < QB; ++q) {
                if (q < nq) {
                    ((device T *) (dst + (q0 + q)*args.nb1 + t*args.nb2))[i] = o[q];
                }
            }
        }

        // sh_z is reused by the next block of queries
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

typedef decltype(kernel_depth_mix_impl<float4, 4>) kernel_depth_mix_t;

template [[host_name("kernel_depth_mix_f32")]]      kernel kernel_depth_mix_t kernel_depth_mix_impl<float,  4>;
template [[host_name("kernel_depth_mix_f32_4")]]    kernel kernel_depth_mix_t kernel_depth_mix_impl<float4, 4>;
template [[host_name("kernel_depth_mix_f32_q1")]]   kernel kernel_depth_mix_t kernel_depth_mix_impl<float,  1>;
template [[host_name("kernel_depth_mix_f32_4_q1")]] kernel kernel_depth_mix_t kernel_depth_mix_impl<float4, 1>;

// DEPTH_MIX in one pass over the states (K states, Q queries known at compile time, float4 rows): the sums of squares
// and the raw dots dot(x_j, query_q) come from the same loads, are reduced together (one threadgroup barrier), and the
// norm is applied to the dots afterwards: z[j, q] = r_j dot(x_j, query_q), out = sum_j x_j (r_j p[j, q]). The kernels
// above take 2 + 3 Q barriers and Q + 2 passes (decode: 17 us for Q = 1, 27 us for Q = 4 per node on an M2 Pro).
// Same math, different rounding (the norm multiplies the dot, not each element).
template <short K, short Q>
kernel void kernel_depth_mix_1p_impl(
        constant ggml_metal_kargs_depth_mix & args,
        device const char * query,
        device const char * st0,
        device const char * st1,
        device const char * st2,
        device const char * st3,
        device const char * st4,
        device const char * st5,
        device const char * st6,
        device const char * st7,
        device const char * st8,
        device       char * dst,
        threadgroup float * shmem [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    constexpr short NV = K + K*Q;

    const int   t   = tgpig.x;
    const short nsg = (ntg.x + 31)/32;

    device const char * sp[9] = { st0, st1, st2, st3, st4, st5, st6, st7, st8 };
    device const float4 * x[K];
    FOR_UNROLL (short j = 0; j < K; ++j) {
        x[j] = (device const float4 *) (sp[j] + t*args.nbs1[j]);
    }

    // v[j]: sum of squares of state j; v[K + j*Q + q]: dot(x_j, query_q)
    float v[NV];
    FOR_UNROLL (short n = 0; n < NV; ++n) {
        v[n] = 0.0f;
    }

    for (int i = tpitg.x; i < args.d_t; i += ntg.x) {
        float4 qv[Q];
        FOR_UNROLL (short q = 0; q < Q; ++q) {
            qv[q] = ((device const float4 *) (query + q*args.nbq1))[i];
        }
        FOR_UNROLL (short j = 0; j < K; ++j) {
            const float4 xv = x[j][i];
            v[j] += dot(xv, xv);
            FOR_UNROLL (short q = 0; q < Q; ++q) {
                v[K + j*Q + q] += dot(xv, qv[q]);
            }
        }
    }

    FOR_UNROLL (short n = 0; n < NV; ++n) {
        v[n] = simd_sum(v[n]);
    }
    if (tiisg == 0) {
        FOR_UNROLL (short n = 0; n < NV; ++n) {
            shmem[n*32 + sgitg] = v[n];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL (short n = 0; n < NV; ++n) {
        v[n] = simd_sum(tiisg < nsg ? shmem[n*32 + tiisg] : 0.0f);
    }

    // c[j][q] = r_j p[j, q]
    float r[K];
    FOR_UNROLL (short j = 0; j < K; ++j) {
        r[j] = 1.0f/sqrt(v[j]/args.d + args.eps);
    }
    float c[K][Q];
    FOR_UNROLL (short q = 0; q < Q; ++q) {
        float zmax = -INFINITY;
        FOR_UNROLL (short j = 0; j < K; ++j) {
            c[j][q] = v[K + j*Q + q]*r[j]*args.scale;
            zmax = max(zmax, c[j][q]);
        }
        float zsum = 0.0f;
        FOR_UNROLL (short j = 0; j < K; ++j) {
            c[j][q] = exp(c[j][q] - zmax);
            zsum += c[j][q];
        }
        const float inv = 1.0f/zsum;
        FOR_UNROLL (short j = 0; j < K; ++j) {
            c[j][q] *= inv*r[j];
        }
    }

    for (int i = tpitg.x; i < args.d_t; i += ntg.x) {
        float4 o[Q];
        FOR_UNROLL (short q = 0; q < Q; ++q) {
            o[q] = 0.0f;
        }
        FOR_UNROLL (short j = 0; j < K; ++j) {
            const float4 xv = x[j][i];
            FOR_UNROLL (short q = 0; q < Q; ++q) {
                o[q] += xv*c[j][q];
            }
        }
        FOR_UNROLL (short q = 0; q < Q; ++q) {
            ((device float4 *) (dst + q*args.nb1 + t*args.nb2))[i] = o[q];
        }
    }
}

typedef decltype(kernel_depth_mix_1p_impl<1, 1>) kernel_depth_mix_1p_t;

#define DEPTH_MIX_1P(K, Q) template [[host_name("kernel_depth_mix_1p_" #K "_" #Q)]] kernel kernel_depth_mix_1p_t kernel_depth_mix_1p_impl<K, Q>;
DEPTH_MIX_1P(1, 1) DEPTH_MIX_1P(2, 1) DEPTH_MIX_1P(3, 1) DEPTH_MIX_1P(4, 1) DEPTH_MIX_1P(5, 1)
DEPTH_MIX_1P(1, 2) DEPTH_MIX_1P(2, 2) DEPTH_MIX_1P(3, 2) DEPTH_MIX_1P(4, 2) DEPTH_MIX_1P(5, 2)
DEPTH_MIX_1P(1, 3) DEPTH_MIX_1P(2, 3) DEPTH_MIX_1P(3, 3) DEPTH_MIX_1P(4, 3) DEPTH_MIX_1P(5, 3)
DEPTH_MIX_1P(1, 4) DEPTH_MIX_1P(2, 4) DEPTH_MIX_1P(3, 4) DEPTH_MIX_1P(4, 4) DEPTH_MIX_1P(5, 4)
#undef DEPTH_MIX_1P
