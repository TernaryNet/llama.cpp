#include "common.h"
#include "dequantize.h"
// Q1_0 dot product: dot = d * (2 * Σ(yl[i] where bit=1) - sumy)
inline float block_q_n_dot_y(device const block_q1_0 * qb_curr, float sumy, thread float * yl, int il) {
    device const uint8_t * qs = qb_curr->qs + il / 8;
    const uint8_t b0 = qs[0];
    const uint8_t b1 = qs[1];

    float acc = 0.0f;

    acc += select(0.0f, yl[ 0], bool(b0 & 0x01));
    acc += select(0.0f, yl[ 1], bool(b0 & 0x02));
    acc += select(0.0f, yl[ 2], bool(b0 & 0x04));
    acc += select(0.0f, yl[ 3], bool(b0 & 0x08));
    acc += select(0.0f, yl[ 4], bool(b0 & 0x10));
    acc += select(0.0f, yl[ 5], bool(b0 & 0x20));
    acc += select(0.0f, yl[ 6], bool(b0 & 0x40));
    acc += select(0.0f, yl[ 7], bool(b0 & 0x80));

    acc += select(0.0f, yl[ 8], bool(b1 & 0x01));
    acc += select(0.0f, yl[ 9], bool(b1 & 0x02));
    acc += select(0.0f, yl[10], bool(b1 & 0x04));
    acc += select(0.0f, yl[11], bool(b1 & 0x08));
    acc += select(0.0f, yl[12], bool(b1 & 0x10));
    acc += select(0.0f, yl[13], bool(b1 & 0x20));
    acc += select(0.0f, yl[14], bool(b1 & 0x40));
    acc += select(0.0f, yl[15], bool(b1 & 0x80));

    return qb_curr->d * (2.0f * acc - sumy);
}

// Q2_0 dot: d * (sum_lo(y) + 2*sum_hi(y) - sumy) via per-bit conditional adds
inline float block_q_n_dot_y(device const block_q2_0 * qb_curr, float sumy, thread float * yl, int il) {
    device const uint8_t * qs = qb_curr->qs + (il / 4);
    const uint8_t b0 = qs[0];
    const uint8_t b1 = qs[1];
    const uint8_t b2 = qs[2];
    const uint8_t b3 = qs[3];

    // Accumulate where low bit is set (bits 0,2,4,6 of each byte)
    float acc_lo = 0.0f;
    acc_lo += select(0.0f, yl[ 0], bool(b0 & 0x01));
    acc_lo += select(0.0f, yl[ 1], bool(b0 & 0x04));
    acc_lo += select(0.0f, yl[ 2], bool(b0 & 0x10));
    acc_lo += select(0.0f, yl[ 3], bool(b0 & 0x40));
    acc_lo += select(0.0f, yl[ 4], bool(b1 & 0x01));
    acc_lo += select(0.0f, yl[ 5], bool(b1 & 0x04));
    acc_lo += select(0.0f, yl[ 6], bool(b1 & 0x10));
    acc_lo += select(0.0f, yl[ 7], bool(b1 & 0x40));
    acc_lo += select(0.0f, yl[ 8], bool(b2 & 0x01));
    acc_lo += select(0.0f, yl[ 9], bool(b2 & 0x04));
    acc_lo += select(0.0f, yl[10], bool(b2 & 0x10));
    acc_lo += select(0.0f, yl[11], bool(b2 & 0x40));
    acc_lo += select(0.0f, yl[12], bool(b3 & 0x01));
    acc_lo += select(0.0f, yl[13], bool(b3 & 0x04));
    acc_lo += select(0.0f, yl[14], bool(b3 & 0x10));
    acc_lo += select(0.0f, yl[15], bool(b3 & 0x40));

    // Accumulate where high bit is set (bits 1,3,5,7 of each byte)
    float acc_hi = 0.0f;
    acc_hi += select(0.0f, yl[ 0], bool(b0 & 0x02));
    acc_hi += select(0.0f, yl[ 1], bool(b0 & 0x08));
    acc_hi += select(0.0f, yl[ 2], bool(b0 & 0x20));
    acc_hi += select(0.0f, yl[ 3], bool(b0 & 0x80));
    acc_hi += select(0.0f, yl[ 4], bool(b1 & 0x02));
    acc_hi += select(0.0f, yl[ 5], bool(b1 & 0x08));
    acc_hi += select(0.0f, yl[ 6], bool(b1 & 0x20));
    acc_hi += select(0.0f, yl[ 7], bool(b1 & 0x80));
    acc_hi += select(0.0f, yl[ 8], bool(b2 & 0x02));
    acc_hi += select(0.0f, yl[ 9], bool(b2 & 0x08));
    acc_hi += select(0.0f, yl[10], bool(b2 & 0x20));
    acc_hi += select(0.0f, yl[11], bool(b2 & 0x80));
    acc_hi += select(0.0f, yl[12], bool(b3 & 0x02));
    acc_hi += select(0.0f, yl[13], bool(b3 & 0x08));
    acc_hi += select(0.0f, yl[14], bool(b3 & 0x20));
    acc_hi += select(0.0f, yl[15], bool(b3 & 0x80));

    return qb_curr->d * (acc_lo + 2.0f * acc_hi - sumy);
}

// function for calculate inner product between half a q4_0 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q4 quants begin (0 or QK4_0/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q4_0 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs = ((device const uint16_t *) qb_curr + 1 + il/2);

    for (int i = 0; i < 8; i += 2) {
        acc[0] += yl[i + 0] * (qs[i / 2] & 0x000F);
        acc[1] += yl[i + 1] * (qs[i / 2] & 0x0F00);
        acc[2] += yl[i + 8] * (qs[i / 2] & 0x00F0);
        acc[3] += yl[i + 9] * (qs[i / 2] & 0xF000);
    }

    return d * (sumy * -8.f + acc[0] + acc[1] + acc[2] + acc[3]);
}

// function for calculate inner product between half a q4_1 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q4 quants begin (0 or QK4_0/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q4_1 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;
    float m = qb_curr->m;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs = ((device const uint16_t *) qb_curr + 2 + il/2);

    for (int i = 0; i < 8; i+=2) {
        acc[0] += yl[i + 0] * (qs[i / 2] & 0x000F);
        acc[1] += yl[i + 1] * (qs[i / 2] & 0x0F00);
        acc[2] += yl[i + 8] * (qs[i / 2] & 0x00F0);
        acc[3] += yl[i + 9] * (qs[i / 2] & 0xF000);
    }

    return d * (acc[0] + acc[1] + acc[2] + acc[3]) + sumy * m;
}

// function for calculate inner product between half a q5_0 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q5 quants begin (0 or QK5_0/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q5_0 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs =  ((device const uint16_t *)qb_curr + 3 + il/2);
           const uint32_t   qh = *((device const uint32_t *)qb_curr->qh);

    for (int i = 0; i < 8; i+=2) {
        acc[0] += yl[i + 0] * ((qs[i / 2] & 0x000F) | ((qh >> (i+0+il        ) << 4 ) & 0x00010));
        acc[1] += yl[i + 1] * ((qs[i / 2] & 0x0F00) | ((qh >> (i+1+il        ) << 12) & 0x01000));
        acc[2] += yl[i + 8] * ((qs[i / 2] & 0x00F0) | ((qh >> (i+0+il+QK5_0/2) << 8 ) & 0x00100));
        acc[3] += yl[i + 9] * ((qs[i / 2] & 0xF000) | ((qh >> (i+1+il+QK5_0/2) << 16) & 0x10000));
    }

    return d * (sumy * -16.f + acc[0] + acc[1] + acc[2] + acc[3]);
}

// function for calculate inner product between half a q5_1 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q5 quants begin (0 or QK5_1/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q5_1 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;
    float m = qb_curr->m;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs =  ((device const uint16_t *)qb_curr + 4 + il/2);
           const uint32_t   qh = *((device const uint32_t *)qb_curr->qh);

    for (int i = 0; i < 8; i+=2) {
        acc[0] += yl[i + 0] * ((qs[i / 2] & 0x000F) | ((qh >> (i+0+il        ) << 4 ) & 0x00010));
        acc[1] += yl[i + 1] * ((qs[i / 2] & 0x0F00) | ((qh >> (i+1+il        ) << 12) & 0x01000));
        acc[2] += yl[i + 8] * ((qs[i / 2] & 0x00F0) | ((qh >> (i+0+il+QK5_0/2) << 8 ) & 0x00100));
        acc[3] += yl[i + 9] * ((qs[i / 2] & 0xF000) | ((qh >> (i+1+il+QK5_0/2) << 16) & 0x10000));
    }

    return d * (acc[0] + acc[1] + acc[2] + acc[3]) + sumy * m;
}

template<short NR0>
static inline void helper_mv_reduce_and_write(
        device float * dst_f32,
        float sumf[NR0],
        const int r0,
        const int ne01,
        ushort tiisg,
        ushort sgitg,
        threadgroup char * shmem) {
    constexpr short NW = N_SIMDWIDTH;

    threadgroup float * shmem_f32[NR0];

    for (short row = 0; row < NR0; ++row) {
        shmem_f32[row] = (threadgroup float *) shmem + NW*row;

        if (sgitg == 0) {
            shmem_f32[row][tiisg] = 0.0f;
        }

        sumf[row] = simd_sum(sumf[row]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            shmem_f32[row][sgitg] = sumf[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0 && r0 + row < ne01; ++row) {
        float tot = simd_sum(shmem_f32[row][tiisg]);

        if (tiisg == 0 && sgitg == 0) {
            dst_f32[r0 + row] = tot;
        }
    }
}

constant short FC_mul_mv_nsg   [[function_constant(FC_MUL_MV + 0)]];
constant short FC_mul_mv_nxpsg [[function_constant(FC_MUL_MV + 1)]];
constant short FC_mul_mv_ne12  [[function_constant(FC_MUL_MV + 2)]];
constant short FC_mul_mv_r2    [[function_constant(FC_MUL_MV + 3)]];
constant short FC_mul_mv_r3    [[function_constant(FC_MUL_MV + 4)]];
constant bool  FC_mul_mv_split [[function_constant(FC_MUL_MV + 5)]];

template<typename block_q_type, short NR0, typename args_t>
void mul_vec_q_n_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 16;

    const int nb = args.ne00/QK4_0;

    const int r0 = (tgpig.x*NSG + sgitg)*NR0;
  //const int r0 =  tgpig.x*NR0;
    const int r1 =  tgpig.y;
    const int im =  tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const block_q_type * x = (device const block_q_type *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    // pointers to src0 rows
    device const block_q_type * ax[NR0];
    FOR_UNROLL (int row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const block_q_type *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = {0.f};

    const short ix = (tiisg/(NW/NQ));
    const short il = (tiisg%(NW/NQ))*8;

    //const int ib0 = sgitg*NQ + ix;
    const int ib0 = ix;

    float yl[16]; // src1 vector cache

    //device const float * yb = y + ix*QK4_0 + il;
    device const float * yb = y + ib0*QK4_0 + il;

    // each thread in a SIMD group deals with half a block.
    //for (int ib = ib0; ib < nb; ib += NSG*NQ) {
    for (int ib = ib0; ib < nb; ib += NQ) {
        float sumy[2] = { 0.f, 0.f };

        FOR_UNROLL (short i = 0; i < 8; i += 2) {
            sumy[0]  += yb[i +  0] + yb[i +  1];
            yl[i + 0] = yb[i +  0];
            yl[i + 1] = yb[i +  1]/256.f;

            sumy[1]  += yb[i + 16] + yb[i + 17];
            yl[i + 8] = yb[i + 16]/16.f;
            yl[i + 9] = yb[i + 17]/4096.f;
        }

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            sumf[row] += block_q_n_dot_y(ax[row] + ib, sumy[0] + sumy[1], yl, il);
        }

        yb += QK4_0 * 16;
        //yb += NSG*NQ*QK4_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    //helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);

    for (int row = 0; row < NR0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && r0 + row < args.ne01) {
            dst_f32[r0 + row] = tot;
        }
    }
}

template<int nr0, typename args_t>
void kernel_mul_mv_q1_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK1_0;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q1_0 * ax[nr0];
    for (int row = 0; row < nr0; ++row) {
        const uint64_t offset0 = (first_row + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        ax[row] = (device const block_q1_0 *) ((device char *) src0 + offset0);
    }

    float yl[16];
    float sumf[nr0] = {0.f};

    const short ix = (tiisg/8);
    const short il = (tiisg%8)*16;

    device const float * yb = y + ix*QK1_0 + il;

    for (int ib = ix; ib < nb; ib += N_SIMDWIDTH/8) {
        float sumy = 0.f;

        FOR_UNROLL (short i = 0; i < 16; i++) {
            yl[i] = yb[i];
            sumy += yb[i];
        }

        FOR_UNROLL (short row = 0; row < nr0; row++) {
            sumf[row] += block_q_n_dot_y(ax[row] + ib, sumy, yl, il);
        }

        yb += QK1_0 * (N_SIMDWIDTH/8);
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_q1_0_f32")]]
kernel void kernel_mul_mv_q1_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q1_0_f32_impl<N_R0_Q1_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q2_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK2_0;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q2_0 * ax[nr0];
    for (int row = 0; row < nr0; ++row) {
        const uint64_t offset0 = (first_row + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        ax[row] = (device const block_q2_0 *) ((device char *) src0 + offset0);
    }

    float yl[16];
    float sumf[nr0] = {0.f};

    // group 64: 4 sub-blocks of 16 weights per Q2_0 block
    const short ix = (tiisg/4);
    const short il = (tiisg%4)*16;

    device const float * yb = y + ix*QK2_0 + il;

    for (int ib = ix; ib < nb; ib += N_SIMDWIDTH/4) {
        float sumy = 0.f;

        FOR_UNROLL (short i = 0; i < 16; i++) {
            yl[i] = yb[i];
            sumy += yb[i];
        }

        FOR_UNROLL (short row = 0; row < nr0; row++) {
            sumf[row] += block_q_n_dot_y(ax[row] + ib, sumy, yl, il);
        }

        yb += QK2_0 * (N_SIMDWIDTH/4);
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_q2_0_f32")]]
kernel void kernel_mul_mv_q2_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q2_0_f32_impl<N_R0_Q2_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q4_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_impl<block_q4_0, N_R0_Q4_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q4_1_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
     mul_vec_q_n_f32_impl<block_q4_1, N_R0_Q4_1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q5_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_impl<block_q5_0, N_R0_Q5_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q5_1_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_impl<block_q5_1, N_R0_Q5_1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<short NR0, typename args_t>
void kernel_mul_mv_q8_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00/QK8_0;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const block_q8_0 * x = (device const block_q8_0 *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    // pointers to src0 rows
    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);

    const int ib0 = sgitg*NQ + ix;

    float yl[NQ];

    device const float * yb = y + ib0*QK8_0 + il*NQ;

    // each thread in a SIMD group deals with NQ quants at a time
    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        for (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sumq += qs[i] * yl[i];
            }

            sumf[row] += sumq*ax[row][ib].d;
        }

        yb += NSG*NQ*QK8_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

[[host_name("kernel_mul_mv_q8_0_f32")]]
kernel void kernel_mul_mv_q8_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// GGML_METAL_Q8_0_NR0 = 1 or 4: the same kernel with that many rows per simdgroup (each row's sum as with N_R0_Q8_0)
template<short NR0>
kernel void kernel_mul_mv_q8_0_f32_r(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_impl<NR0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_q8_0_f32_r<2>) kernel_mul_mv_q8_0_f32_r_t;

// q8_0 mat-vec for rows of NB blocks (K = 32 NB = 128 / 256): kernel_mul_mv_q8_0_f32 splits a row's blocks over its 4
// simdgroups 8 blocks a pass, so for K = 256 three of them idle (the DSpark drafter's 256 x 201024 Markov head). Here
// NB lanes take one row (a block each) and a simdgroup takes 32/NB rows at a time; NSTEP steps of NSG simdgroups make
// a threadgroup's args.nr0 rows. One src1 row per threadgroup (grid y), batches on grid z.
template<short NB>
kernel void kernel_mul_mv_q8_0_f32_shortk(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg  [[threads_per_threadgroup]]) {
    constexpr short RPS = 32/NB;

    const short nsg = ntg.y;
    const short lr  = tiisg/NB;
    const short ib  = tiisg%NB;
    const int   r1  = tgpig.y;
    const int   im  = tgpig.z;
    const int   i12 = im%args.ne12;
    const int   i13 = im/args.ne12;

    device const float4 * yb = (device const float4 *) (src1 + (uint64_t) r1*args.nb11 + (uint64_t) i12*args.nb12 + (uint64_t) i13*args.nb13) + 8*ib;
    float4 yv[8];
    FOR_UNROLL (short j = 0; j < 8; ++j) {
        yv[j] = yb[j];
    }

    device const char * s0 = src0 + (uint64_t) (i12/args.r2)*args.nb02 + (uint64_t) (i13/args.r3)*args.nb03;
    device float * d = (device float *) dst + (uint64_t) im*args.ne0*args.ne1 + (uint64_t) r1*args.ne0;

    const int nstep = args.nr0/(RPS*nsg);

    for (int k = 0; k < nstep; ++k) {
        const int  r  = tgpig.x*args.nr0 + (k*nsg + sgitg)*RPS + lr;
        const bool ok = r < args.ne01;

        float s = 0.0f;
        if (ok) {
            device const block_q8_0 & xb = ((device const block_q8_0 *) (s0 + (uint64_t) r*args.nb01))[ib];
            device const packed_char4 * q4 = (device const packed_char4 *) xb.qs;
            float4 acc = float4(q4[0])*yv[0];
            FOR_UNROLL (short j = 1; j < 8; ++j) {
                acc += float4(q4[j])*yv[j];
            }
            s = ((acc[0] + acc[1]) + (acc[2] + acc[3]))*float(xb.d);
        }
        FOR_UNROLL (short m = NB/2; m > 0; m /= 2) {
            s += simd_shuffle_xor(s, (ushort) m);
        }
        if (ok && ib == 0) {
            d[r] = s;
        }
    }
}

typedef decltype(kernel_mul_mv_q8_0_f32_shortk<8>) kernel_mul_mv_q8_0_f32_shortk_t;

template [[host_name("kernel_mul_mv_q8_0_f32_shortk_4")]] kernel kernel_mul_mv_q8_0_f32_shortk_t kernel_mul_mv_q8_0_f32_shortk<4>;
template [[host_name("kernel_mul_mv_q8_0_f32_shortk_8")]] kernel kernel_mul_mv_q8_0_f32_shortk_t kernel_mul_mv_q8_0_f32_shortk<8>;

template [[host_name("kernel_mul_mv_q8_0_f32_r1")]] kernel kernel_mul_mv_q8_0_f32_r_t kernel_mul_mv_q8_0_f32_r<1>;

// q5_0 mat-vec, a whole block a lane: the block's 11 halfwords read as d, qh and four 32-bit words of nibbles; the high
// bits of four weights go into bit 4 of four bytes with one multiply (b * 0x02040810: bit j to bit 8 j + 4), so four
// weights cost an and, an or, a uchar4 -> float4 and a dot. The lanes form 32/G row groups of G lanes; a group takes NR
// rows, lane il blocks il, il + G, ... of each (G = 8: K = 2304 / 3072 are 9 / 12 blocks a lane, no partial pass).
// kernel_mul_mv_q5_0_f32 (mul_vec_q_n_f32_impl) gives a lane half a block of 4 rows, 16 blocks a pass (K = 2304: 4.5
// passes), and spends about twice the ALU per weight on the bit assembly. One src1 row per threadgroup (grid y),
// batches on grid z; rows per threadgroup args.nr0 = nsg 32/G NR.
template<short G, short NR>
kernel void kernel_mul_mv_q5_0_f32_wb(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg  [[threads_per_threadgroup]]) {
    constexpr short NG = 32/G;

    const short nsg = ntg.y;
    const short ig  = tiisg/G;
    const short il  = tiisg%G;
    const int   r1  = tgpig.y;
    const int   im  = tgpig.z;
    const int   i12 = im%args.ne12;
    const int   i13 = im/args.ne12;

    const int nb = args.ne00/QK5_0;
    const int r0 = ((tgpig.x*nsg + sgitg)*NG + ig)*NR;

    device const float4 * y4 = (device const float4 *) (src1 + (uint64_t) r1*args.nb11 + (uint64_t) i12*args.nb12 + (uint64_t) i13*args.nb13);
    device const char   * s0 = src0 + (uint64_t) (i12/args.r2)*args.nb02 + (uint64_t) (i13/args.r3)*args.nb03;

    device const ushort * ax[NR];
    FOR_UNROLL (short r = 0; r < NR; ++r) {
        ax[r] = (device const ushort *) (s0 + (uint64_t) min(r0 + r, args.ne01 - 1)*args.nb01);
    }

    float sumf[NR];
    FOR_UNROLL (short r = 0; r < NR; ++r) {
        sumf[r] = 0.0f;
    }

    for (int ib = il; ib < nb; ib += G) {
        float4 yv[8];
        FOR_UNROLL (short j = 0; j < 8; ++j) {
            yv[j] = y4[8*ib + j];
        }
        const float4 ys   = ((yv[0] + yv[1]) + (yv[2] + yv[3])) + ((yv[4] + yv[5]) + (yv[6] + yv[7]));
        const float  sumy = (ys[0] + ys[1]) + (ys[2] + ys[3]);

        FOR_UNROLL (short r = 0; r < NR; ++r) {
            // block_q5_0 = 11 halfwords: d, qh (2), qs (8)
            device const ushort * q = ax[r] + 11*ib;

            const float d  = (float) as_type<half>(q[0]);
            const uint  qh = as_type<uint>(ushort2(q[1], q[2]));

            float acc = 0.0f;
            FOR_UNROLL (short k = 0; k < 4; ++k) {
                const uint w  = as_type<uint>(ushort2(q[3 + 2*k], q[4 + 2*k]));
                const uint bl = (((qh >> (4*k     )) & 0xFu)*0x02040810u) & 0x10101010u;
                const uint bh = (((qh >> (4*k + 16)) & 0xFu)*0x02040810u) & 0x10101010u;
                acc += dot(float4(as_type<uchar4>(( w       & 0x0F0F0F0Fu) | bl)), yv[k    ]);
                acc += dot(float4(as_type<uchar4>(((w >> 4) & 0x0F0F0F0Fu) | bh)), yv[k + 4]);
            }
            sumf[r] += d*(acc - 16.0f*sumy);
        }
    }

    device float * dd = (device float *) dst + (uint64_t) im*args.ne0*args.ne1 + (uint64_t) r1*args.ne0;
    FOR_UNROLL (short r = 0; r < NR; ++r) {
        float s = sumf[r];
        FOR_UNROLL (short m = G/2; m > 0; m /= 2) {
            s += simd_shuffle_xor(s, (ushort) m);
        }
        if (il == 0 && r0 + r < args.ne01) {
            dd[r0 + r] = s;
        }
    }
}

typedef decltype(kernel_mul_mv_q5_0_f32_wb<8, 1>) kernel_mul_mv_q5_0_f32_wb_t;

template [[host_name("kernel_mul_mv_q5_0_f32_wb_8_1")]]  kernel kernel_mul_mv_q5_0_f32_wb_t kernel_mul_mv_q5_0_f32_wb<8, 1>;
template [[host_name("kernel_mul_mv_q5_0_f32_wb_8_2")]]  kernel kernel_mul_mv_q5_0_f32_wb_t kernel_mul_mv_q5_0_f32_wb<8, 2>;
template [[host_name("kernel_mul_mv_q5_0_f32_wb_8_4")]]  kernel kernel_mul_mv_q5_0_f32_wb_t kernel_mul_mv_q5_0_f32_wb<8, 4>;
template [[host_name("kernel_mul_mv_q5_0_f32_wb_4_1")]]  kernel kernel_mul_mv_q5_0_f32_wb_t kernel_mul_mv_q5_0_f32_wb<4, 1>;
template [[host_name("kernel_mul_mv_q5_0_f32_wb_4_2")]]  kernel kernel_mul_mv_q5_0_f32_wb_t kernel_mul_mv_q5_0_f32_wb<4, 2>;
template [[host_name("kernel_mul_mv_q5_0_f32_wb_16_1")]] kernel kernel_mul_mv_q5_0_f32_wb_t kernel_mul_mv_q5_0_f32_wb<16, 1>;
template [[host_name("kernel_mul_mv_q5_0_f32_wb_16_2")]] kernel kernel_mul_mv_q5_0_f32_wb_t kernel_mul_mv_q5_0_f32_wb<16, 2>;
template [[host_name("kernel_mul_mv_q8_0_f32_r4")]] kernel kernel_mul_mv_q8_0_f32_r_t kernel_mul_mv_q8_0_f32_r<4>;

// mat-vec kernel processing in chunks of float4
// chpb - chunks per quantization block
template<short r1ptg, typename q_t, short chpb, void (*deq_t4)(device const q_t *, short, thread float4 &) >
void kernel_mul_mv_ext_q4_f32_impl(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG   = FC_mul_mv_nsg;
    const short nxpsg = FC_mul_mv_nxpsg;

    const short chpt = 4; // chunks per thread

  //const short nxpsg = (32);
    const short nypsg = (32/nxpsg);

    const short tx = tiisg%nxpsg;
    const short ty = tiisg/nxpsg;

    const int i01 = tgpig.x*(nypsg*NSG) + nypsg*sgitg + ty;
    const int i11 = tgpig.y*r1ptg;
    const int i1m = tgpig.z;

    const int i12 = i1m%FC_mul_mv_ne12;
    const int i13 = i1m/FC_mul_mv_ne12;

    const uint64_t offset0 = i01*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = i11*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const q_t * xq = (i01 < args.ne01) ? (device const q_t *) (src0 + offset0) + tx/chpb : (device const q_t *) src0;

    device const float4 * y4[r1ptg];

    for (int ir1 = 0; ir1 < r1ptg; ++ir1) {
        y4[ir1] = (i11 + ir1 < args.ne11) ? (device const float4 *) (src1 + offset1 + ir1*args.nb11) + tx : (device const float4 *) src1;
    }

    float sumf[r1ptg] = { [ 0 ... r1ptg - 1 ] = 0.0f };

    short cch = tx%chpb; // current chunk index

    for (int ich = tx; 4*ich < args.ne00; ich += chpt*nxpsg) {
        float4 lx[chpt];

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
            deq_t4(xq, cch, lx[ch]);

            cch += nxpsg;
            if (cch >= chpb) {
                xq  += cch/chpb;
                cch %= chpb;
            }
        }

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
#pragma unroll(r1ptg)
            for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
                sumf[ir1] += dot(lx[ch], y4[ir1][ch*nxpsg]);
            }
        }

#pragma unroll(r1ptg)
        for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
            y4[ir1] += chpt*nxpsg;
        }
    }

    // reduce only the threads in each row
    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
        if (nxpsg >= 32) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1], 16);
        }
        if (nxpsg >= 16) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  8);
        }
        if (nxpsg >= 8) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  4);
        }
        if (nxpsg >= 4) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  2);
        }
        if (nxpsg >= 2) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  1);
        }

        //sumf[ir1] = simd_sum(sumf[ir1]);
    }

    if (tx == 0) {
        for (short ir1 = 0; ir1 < r1ptg && i11 + ir1 < args.ne11; ++ir1) {
            device float * dst_f32 = (device float *) dst + (uint64_t)i1m*args.ne0*args.ne1 + (uint64_t)(i11 + ir1)*args.ne0;

            if (i01 < args.ne01) {
                dst_f32[i01] = sumf[ir1];
            }
        }
    }
}

// mat-vec kernel processing in chunks of float4x4
template<short r1ptg, typename q_t, short chpb, void (*deq_t4x4)(device const q_t *, short, thread float4x4 &) >
void kernel_mul_mv_ext_q4x4_f32_impl(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG   = FC_mul_mv_nsg;
    const short nxpsg = FC_mul_mv_nxpsg;

    const short chpt = 1;

  //const short nxpsg = (32);
    const short nypsg = (32/nxpsg);

    const short tx = tiisg%nxpsg;
    const short ty = tiisg/nxpsg;

    const int i01 = tgpig.x*(nypsg*NSG) + nypsg*sgitg + ty;
    const int i11 = tgpig.y*r1ptg;
    const int i1m = tgpig.z;

    const int i12 = i1m%FC_mul_mv_ne12;
    const int i13 = i1m/FC_mul_mv_ne12;

    const uint64_t offset0 = i01*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = i11*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const q_t * xq = (i01 < args.ne01) ? (device const q_t *) (src0 + offset0) + tx/chpb : (device const q_t *) src0;

    device const float4x4 * y4x4[r1ptg];

    for (int ir1 = 0; ir1 < r1ptg; ++ir1) {
        y4x4[ir1] = (i11 + ir1 < args.ne11) ? (device const float4x4 *) (src1 + offset1 + ir1*args.nb11) + tx : (device const float4x4 *) src1;
    }

    float sumf[r1ptg] = { [ 0 ... r1ptg - 1 ] = 0.0f };

    short cch = tx%chpb;

    for (int ich = tx; 16*ich < args.ne00; ich += chpt*nxpsg) {
        float4x4 lx[chpt];

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
            deq_t4x4(xq, cch, lx[ch]);

            cch += nxpsg;
            if (cch >= chpb) {
                xq  += cch/chpb;
                cch %= chpb;
            }
        }

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
#pragma unroll(r1ptg)
            for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
                sumf[ir1] +=
                    dot(lx[ch][0], y4x4[ir1][ch*nxpsg][0]) +
                    dot(lx[ch][1], y4x4[ir1][ch*nxpsg][1]) +
                    dot(lx[ch][2], y4x4[ir1][ch*nxpsg][2]) +
                    dot(lx[ch][3], y4x4[ir1][ch*nxpsg][3]);

            }
        }

#pragma unroll(r1ptg)
        for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
            y4x4[ir1] += chpt*nxpsg;
        }
    }

    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
        if (nxpsg >= 32) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1], 16);
        }
        if (nxpsg >= 16) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  8);
        }
        if (nxpsg >= 8) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  4);
        }
        if (nxpsg >= 4) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  2);
        }
        if (nxpsg >= 2) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  1);
        }

        //sumf[ir1] = simd_sum(sumf[ir1]);
    }

    if (tx == 0) {
        for (short ir1 = 0; ir1 < r1ptg && i11 + ir1 < args.ne11; ++ir1) {
            device float * dst_f32 = (device float *) dst + (uint64_t)i1m*args.ne0*args.ne1 + (uint64_t)(i11 + ir1)*args.ne0;

            if (i01 < args.ne01) {
                dst_f32[i01] = sumf[ir1];
            }
        }
    }
}

// dispatchers needed for compile-time nxpsg
// epb - elements per quantization block
template<short r1ptg, typename q_t, short epb, void (*deq_t4)(device const q_t *, short, thread float4 &)>
kernel void kernel_mul_mv_ext_q4_f32_disp(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_ext_q4_f32_impl<r1ptg, q_t, epb/4, deq_t4>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}

template<short r1ptg, typename q_t, short epb, void (*deq_t4x4)(device const q_t *, short, thread float4x4 &)>
kernel void kernel_mul_mv_ext_q4x4_f32_disp(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_ext_q4x4_f32_impl<r1ptg, q_t, epb/16, deq_t4x4>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_ext_q4_f32_disp  <2, block_q8_0, 32,  dequantize_q8_0_t4>) mul_mv_ext_q4_f32_t;
typedef decltype(kernel_mul_mv_ext_q4x4_f32_disp<2, block_q4_K, 256, dequantize_q4_K>)    mul_mv_ext_q4x4_f32_t;

template [[host_name("kernel_mul_mv_ext_f32_f32_r1_2")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, float4,       4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_3")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, float4,       4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_4")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, float4,       4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_5")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, float4,       4,  dequantize_f32_t4>;

template [[host_name("kernel_mul_mv_ext_f16_f32_r1_2")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, half4,        4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_3")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, half4,        4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_4")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, half4,        4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_5")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, half4,        4,  dequantize_f16_t4>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_ext_bf16_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, bfloat4,      4,  dequantize_bf16_t4>;
template [[host_name("kernel_mul_mv_ext_bf16_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, bfloat4,      4,  dequantize_bf16_t4>;
template [[host_name("kernel_mul_mv_ext_bf16_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, bfloat4,      4,  dequantize_bf16_t4>;
template [[host_name("kernel_mul_mv_ext_bf16_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, bfloat4,      4,  dequantize_bf16_t4>;
#endif

template [[host_name("kernel_mul_mv_ext_q1_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q1_0,   128, dequantize_q1_0_t4>;
template [[host_name("kernel_mul_mv_ext_q1_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q1_0,   128, dequantize_q1_0_t4>;
template [[host_name("kernel_mul_mv_ext_q1_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q1_0,   128, dequantize_q1_0_t4>;
template [[host_name("kernel_mul_mv_ext_q1_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q1_0,   128, dequantize_q1_0_t4>;

template [[host_name("kernel_mul_mv_ext_q2_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q2_0,    64, dequantize_q2_0_t4>;
template [[host_name("kernel_mul_mv_ext_q2_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q2_0,    64, dequantize_q2_0_t4>;
template [[host_name("kernel_mul_mv_ext_q2_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q2_0,    64, dequantize_q2_0_t4>;
template [[host_name("kernel_mul_mv_ext_q2_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q2_0,    64, dequantize_q2_0_t4>;

template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q4_0,   32, dequantize_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q4_0,   32, dequantize_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q4_0,   32, dequantize_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q4_0,   32, dequantize_q4_0_t4>;

template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q4_1,   32, dequantize_q4_1_t4>;
template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q4_1,   32, dequantize_q4_1_t4>;
template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q4_1,   32, dequantize_q4_1_t4>;
template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q4_1,   32, dequantize_q4_1_t4>;

template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q5_0,   32, dequantize_q5_0_t4>;
template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q5_0,   32, dequantize_q5_0_t4>;
template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q5_0,   32, dequantize_q5_0_t4>;
template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q5_0,   32, dequantize_q5_0_t4>;

template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q5_1,   32, dequantize_q5_1_t4>;
template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q5_1,   32, dequantize_q5_1_t4>;
template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q5_1,   32, dequantize_q5_1_t4>;
template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q5_1,   32, dequantize_q5_1_t4>;

template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q8_0,   32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q8_0,   32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q8_0,   32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q8_0,   32, dequantize_q8_0_t4>;

template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_2")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_mxfp4,  32, dequantize_mxfp4_t4>;
template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_3")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_mxfp4,  32, dequantize_mxfp4_t4>;
template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_4")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_mxfp4,  32, dequantize_mxfp4_t4>;
template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_5")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_mxfp4,  32, dequantize_mxfp4_t4>;

template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_2")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_iq4_nl, 32, dequantize_iq4_nl_t4>;
template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_3")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_iq4_nl, 32, dequantize_iq4_nl_t4>;
template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_4")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_iq4_nl, 32, dequantize_iq4_nl_t4>;
template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_5")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_iq4_nl, 32, dequantize_iq4_nl_t4>;

template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q4_K, 256, dequantize_q4_K>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q4_K, 256, dequantize_q4_K>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q4_K, 256, dequantize_q4_K>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q4_K, 256, dequantize_q4_K>;

template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q5_K, 256, dequantize_q5_K>;
template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q5_K, 256, dequantize_q5_K>;
template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q5_K, 256, dequantize_q5_K>;
template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q5_K, 256, dequantize_q5_K>;

template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q6_K, 256, dequantize_q6_K>;
template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q6_K, 256, dequantize_q6_K>;
template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q6_K, 256, dequantize_q6_K>;
template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q6_K, 256, dequantize_q6_K>;

template [[host_name("kernel_mul_mv_ext_q2_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q2_K, 256, dequantize_q2_K>;
template [[host_name("kernel_mul_mv_ext_q2_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q2_K, 256, dequantize_q2_K>;
template [[host_name("kernel_mul_mv_ext_q2_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q2_K, 256, dequantize_q2_K>;
template [[host_name("kernel_mul_mv_ext_q2_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q2_K, 256, dequantize_q2_K>;

template [[host_name("kernel_mul_mv_ext_q3_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q3_K, 256, dequantize_q3_K>;
template [[host_name("kernel_mul_mv_ext_q3_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q3_K, 256, dequantize_q3_K>;
template [[host_name("kernel_mul_mv_ext_q3_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q3_K, 256, dequantize_q3_K>;
template [[host_name("kernel_mul_mv_ext_q3_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q3_K, 256, dequantize_q3_K>;

template<typename T0, typename T1, short NR0, typename args_t>
void kernel_mul_mv_t_t_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB = 32;
    constexpr short NF = 8;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const T0 * x = (device const T0 *) (src0 + offset0);
    device const T1 * y = (device const T1 *) (src1 + offset1);

    // pointers to src0 rows
    device const T0 * ax [NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const T0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    T1 yl[NF];

    device const T1 * yb = y + (ib0*NB + il*NF);

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const T0 * xb = ax[row] + (ib*NB + il*NF);

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF; ++i) {
                sumq += xb[i] * yl[i];
            }

            sumf[row] += sumq;
        }

        yb += NSG*NF*NW;
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            sumf[row] += ax[row][i] * y[i];
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
      //case 1: kernel_mul_mv_t_t_impl<T0, T1, 1, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 2: kernel_mul_mv_t_t_impl<T0, T1, 2, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 3: kernel_mul_mv_t_t_impl<T0, T1, 3, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 4: kernel_mul_mv_t_t_impl<T0, T1, 4, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    }
}

template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_t_t_disp<T0, T1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_t_t<half, half>) mul_mv_t_t;

template [[host_name("kernel_mul_mv_f32_f32")]]   kernel mul_mv_t_t kernel_mul_mv_t_t<float, float>;
template [[host_name("kernel_mul_mv_f16_f32")]]   kernel mul_mv_t_t kernel_mul_mv_t_t<half,  float>;
template [[host_name("kernel_mul_mv_f16_f16")]]   kernel mul_mv_t_t kernel_mul_mv_t_t<half,  half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_bf16_f32")]]  kernel mul_mv_t_t kernel_mul_mv_t_t<bfloat, float>;
template [[host_name("kernel_mul_mv_bf16_bf16")]] kernel mul_mv_t_t kernel_mul_mv_t_t<bfloat, bfloat>;
template [[host_name("kernel_mul_mv_f32_bf16")]]  kernel mul_mv_t_t kernel_mul_mv_t_t<float,  bfloat>;
#endif

template<typename T0, typename T04, typename T1, typename T14, short NR0, typename args_t>
void kernel_mul_mv_t_t_4_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const T1  * y  = (device const T1  *) (src1 + offset1);
    device const T14 * y4 = (device const T14 *) (src1 + offset1);

    // pointers to src0 rows
    device const T0  * ax [NR0];
    device const T04 * ax4[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax [row] = (device const T0  *) ((device char *) src0 + offset0);
        ax4[row] = (device const T04 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    T14 yl4[NF4];

    device const T14 * yb4 = y4 + (ib0*NB + il*NF)/4;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF4; ++i) {
            yl4[i] = yb4[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const T04 * xb4 = ax4[row] + (ib*NB + il*NF)/4;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
                sumq += dot(float4(xb4[i]), float4(yl4[i]));
            }

            sumf[row] += sumq;
        }

        yb4 += NSG*NF*NW/4;
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            sumf[row] += ax[row][i] * y[i];
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

template<typename T0, typename T04, typename T1, typename T14, typename args_t>
void kernel_mul_mv_t_t_4_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
      //case 1: kernel_mul_mv_t_t_4_impl<T0, T04, T1, T14, 1, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 2: kernel_mul_mv_t_t_4_impl<T0, T04, T1, T14, 2, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 3: kernel_mul_mv_t_t_4_impl<T0, T04, T1, T14, 3, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 4: kernel_mul_mv_t_t_4_impl<T0, T04, T1, T14, 4, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    };
}

template<typename T0, typename T04, typename T1, typename T14>
kernel void kernel_mul_mv_t_t_4(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_t_t_4_disp<T0, T04, T1, T14, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_t_t_4<half, half4, half, half4>) mul_mv_t_t_4;

template [[host_name("kernel_mul_mv_f32_f32_4")]]   kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<float, float4, float, float4>;
template [[host_name("kernel_mul_mv_f16_f32_4")]]   kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<half,  half4,  float, float4>;
template [[host_name("kernel_mul_mv_f16_f16_4")]]   kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<half,  half4,  half,  half4>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_bf16_f32_4")]]  kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<bfloat, bfloat4, float,  float4>;
template [[host_name("kernel_mul_mv_bf16_bf16_4")]] kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<bfloat, bfloat4, bfloat, bfloat4>;
template [[host_name("kernel_mul_mv_f32_bf16_4")]]  kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<float,  float4,  bfloat, bfloat4>;
#endif

template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_short_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg) {
    const int r0 = tgpig.x*32 + tiisg;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    if (r0 >= args.ne01) {
        return;
    }

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

    device const T0 * x = (device const T0 *) (src0 + offset0);

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1;

    const uint64_t offset1 = r1*args.nb11 + (i12   )*args.nb12 + (i13   )*args.nb13;

    device const T1 * y = (device const T1 *) (src1 + offset1);

    float res = 0.0f;

    for (int i = 0; i < args.ne00; ++i) {
        res += (float) x[i] * (float) y[i];
    }

    dst_f32[(uint64_t)r1*args.ne0 + r0] = res;
}

template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t_short(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    kernel_mul_mv_t_t_short_impl<T0, T1, constant ggml_metal_kargs_mul_mv &>(
        args,
        src0,
        src1,
        dst,
        tgpig,
        tiisg);
}

typedef decltype(kernel_mul_mv_t_t_short<half, half>) mul_mv_t_t_short_t;

template [[host_name("kernel_mul_mv_f32_f32_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<float, float>;

// f32 x f32 mat-vec for short rows, K = 4*NL floats (NL = 16: K = 64, NL = 32: K = 128), one src1 row: NL lanes take
// one src0 row (a float4 each) and add their parts with an xor butterfly, so a simdgroup takes 32/NL rows at a time
// (the generic kernel above gives K = 64 to 8 of its 32 lanes). A threadgroup takes args.nr0 rows: NSTEP steps of NSG
// simdgroups. Trip counts are uniform; rows past ne01 are masked.
template<short NL>
kernel void kernel_mul_mv_f32_f32_smallk(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg  [[threads_per_threadgroup]]) {
    constexpr short RPS = 32/NL;

    const short nsg = ntg.y;
    const short lr  = tiisg/NL;
    const short il  = tiisg%NL;
    const int   r1  = tgpig.y;

    const float4 yv = ((device const float4 *) (src1 + (uint64_t) r1*args.nb11))[il];

    device float * d = (device float *) dst + (uint64_t) r1*args.ne0;

    const int nstep = args.nr0/(RPS*nsg);

    for (int k = 0; k < nstep; ++k) {
        const int  r  = tgpig.x*args.nr0 + (k*nsg + sgitg)*RPS + lr;
        const bool ok = r < args.ne01;

        float s = ok ? dot(((device const float4 *) (src0 + (uint64_t) r*args.nb01))[il], yv) : 0.0f;

        FOR_UNROLL (short m = NL/2; m > 0; m /= 2) {
            s += simd_shuffle_xor(s, (ushort) m);
        }

        if (ok && il == 0) {
            d[r] = s;
        }
    }
}

typedef decltype(kernel_mul_mv_f32_f32_smallk<16>) mul_mv_f32_f32_smallk_t;

template [[host_name("kernel_mul_mv_f32_f32_smallk_16")]] kernel mul_mv_f32_f32_smallk_t kernel_mul_mv_f32_f32_smallk<16>;
template [[host_name("kernel_mul_mv_f32_f32_smallk_32")]] kernel mul_mv_f32_f32_smallk_t kernel_mul_mv_f32_f32_smallk<32>;

// The smallk kernel for several src1 rows (a verify batch of 2-8 tokens, or the 24 heads of a rel-bias product):
// K = 4*NL (NL = 4, 16, 32: K = 16, 64, 128); a threadgroup takes NC src1 rows (grid y) of one batch (grid z, src0
// broadcast by r2), each lane's src0 float4 is read once and dotted with the NC src1 rows. Trip counts are uniform;
// rows past ne01 and src1 rows past ne11 are masked.
template<short NL, short NC>
kernel void kernel_mul_mv_f32_f32_smallk_nc(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg  [[threads_per_threadgroup]]) {
    constexpr short RPS = 32/NL;

    const short nsg = ntg.y;
    const short lr  = tiisg/NL;
    const short il  = tiisg%NL;
    const int   c0  = tgpig.y*NC;
    const int   i12 = tgpig.z;
    const int   nc  = min((int) NC, args.ne11 - c0);

    device const char * s0 = src0 + (uint64_t) (i12/args.r2)*args.nb02;

    float4 yv[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) {
        yv[c] = c < nc ? ((device const float4 *) (src1 + (uint64_t) (c0 + c)*args.nb11 + (uint64_t) i12*args.nb12))[il] : float4(0.0f);
    }

    device float * d = (device float *) dst + ((uint64_t) i12*args.ne1 + c0)*args.ne0;

    const int nstep = args.nr0/(RPS*nsg);

    for (int k = 0; k < nstep; ++k) {
        const int  r  = tgpig.x*args.nr0 + (k*nsg + sgitg)*RPS + lr;
        const bool ok = r < args.ne01;

        const float4 x = ok ? ((device const float4 *) (s0 + (uint64_t) r*args.nb01))[il] : float4(0.0f);

        FOR_UNROLL (short c = 0; c < NC; ++c) {
            float s = dot(x, yv[c]);
            FOR_UNROLL (short m = NL/2; m > 0; m /= 2) {
                s += simd_shuffle_xor(s, (ushort) m);
            }
            if (ok && il == 0 && c < nc) {
                d[(uint64_t) c*args.ne0 + r] = s;
            }
        }
    }
}

typedef decltype(kernel_mul_mv_f32_f32_smallk_nc<16, 8>) mul_mv_f32_f32_smallk_nc_t;

template [[host_name("kernel_mul_mv_f32_f32_smallk_nc_4")]]  kernel mul_mv_f32_f32_smallk_nc_t kernel_mul_mv_f32_f32_smallk_nc<4,  8>;
template [[host_name("kernel_mul_mv_f32_f32_smallk_nc_16")]] kernel mul_mv_f32_f32_smallk_nc_t kernel_mul_mv_f32_f32_smallk_nc<16, 8>;
template [[host_name("kernel_mul_mv_f32_f32_smallk_nc_32")]] kernel mul_mv_f32_f32_smallk_nc_t kernel_mul_mv_f32_f32_smallk_nc<32, 8>;

// f32 x f32 for few src0 rows and a long K (K % 128 == 0), 1-8 src1 rows: a threadgroup takes one src0 row and its
// NSG simdgroups split K (split-K, so a 64-row matrix still fills the GPU); each lane strides its slice in float4 and
// dots each piece with the NC src1 rows, so the row is read once for all of them. The simdgroups' sums meet in
// threadgroup memory (NSG*NC floats). ne01 rows -> ne01 threadgroups.
template<short NC>
kernel void kernel_mul_mv_f32_f32_rows_nc(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  float * shmem [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg  [[threads_per_threadgroup]]) {
    const short nsg = ntg.y;
    const int   r   = tgpig.x;
    const int   nc  = min((int) NC, args.ne11);

    device const float4 * x = (device const float4 *) (src0 + (uint64_t) r*args.nb01);
    device const float4 * y[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) {
        y[c] = (device const float4 *) (src1 + (uint64_t) (c < nc ? c : 0)*args.nb11);
    }

    float s[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) {
        s[c] = 0.0f;
    }

    const int n4 = args.ne00/4;
    for (int i = sgitg*32 + tiisg; i < n4; i += nsg*32) {
        const float4 xv = x[i];
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            if (c < nc) {
                s[c] += dot(xv, y[c][i]);
            }
        }
    }

    FOR_UNROLL (short c = 0; c < NC; ++c) {
        const float t = simd_sum(s[c]);
        if (tiisg == 0) {
            shmem[sgitg*NC + c] = t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0 && tiisg < nc) {
        float t = 0.0f;
        for (short g = 0; g < nsg; ++g) {
            t += shmem[g*NC + tiisg];
        }
        ((device float *) dst)[(uint64_t) tiisg*args.ne0 + r] = t;
    }
}

typedef decltype(kernel_mul_mv_f32_f32_rows_nc<8>) mul_mv_f32_f32_rows_nc_t;

template [[host_name("kernel_mul_mv_f32_f32_rows_nc_8")]] kernel mul_mv_f32_f32_rows_nc_t kernel_mul_mv_f32_f32_rows_nc<8>;
template [[host_name("kernel_mul_mv_f16_f32_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<half,  float>;
template [[host_name("kernel_mul_mv_f16_f16_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<half,  half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_bf16_f32_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<bfloat, float>;
template [[host_name("kernel_mul_mv_bf16_bf16_short")]] kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<bfloat, bfloat>;
template [[host_name("kernel_mul_mv_f32_bf16_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<float,  bfloat>;
#endif

template<int nr0, typename args_t>
void kernel_mul_mv_q2_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q2_K * x = (device const block_q2_K *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    const short ix = tiisg/8;  // 0...3
    const short it = tiisg%8;  // 0...7
    const short iq = it/4;     // 0 or 1
    const short ir = it%4;     // 0...3
    const short is = (8*ir)/16;// 0 or 1

    device const float * y4 = y + ix * QK_K + 128 * iq + 8 * ir;

    for (int ib = ix; ib < nb; ib += 4) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i+ 0] = y4[i+ 0]; sumy[0] += yl[i+ 0];
            yl[i+ 8] = y4[i+32]; sumy[1] += yl[i+ 8];
            yl[i+16] = y4[i+64]; sumy[2] += yl[i+16];
            yl[i+24] = y4[i+96]; sumy[3] += yl[i+24];
        }

        device const uint8_t  * sc = (device const uint8_t  *)x[ib].scales + 8*iq + is;
        device const uint16_t * qs = (device const uint16_t *)x[ib].qs + 16 * iq + 4 * ir;
        device const half     * dh = &x[ib].d;

        for (short row = 0; row < nr0; row++) {
            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};
            for (int i = 0; i < 8; i += 2) {
                acc1[0] += yl[i+ 0] * (qs[i/2] & 0x0003);
                acc2[0] += yl[i+ 1] * (qs[i/2] & 0x0300);
                acc1[1] += yl[i+ 8] * (qs[i/2] & 0x000c);
                acc2[1] += yl[i+ 9] * (qs[i/2] & 0x0c00);
                acc1[2] += yl[i+16] * (qs[i/2] & 0x0030);
                acc2[2] += yl[i+17] * (qs[i/2] & 0x3000);
                acc1[3] += yl[i+24] * (qs[i/2] & 0x00c0);
                acc2[3] += yl[i+25] * (qs[i/2] & 0xc000);
            }
            float dall = dh[0];
            float dmin = dh[1] * 1.f/16.f;
            sumf[row] += dall * ((acc1[0] + 1.f/256.f * acc2[0]) * (sc[0] & 0xF) * 1.f/ 1.f +
                                 (acc1[1] + 1.f/256.f * acc2[1]) * (sc[2] & 0xF) * 1.f/ 4.f +
                                 (acc1[2] + 1.f/256.f * acc2[2]) * (sc[4] & 0xF) * 1.f/16.f +
                                 (acc1[3] + 1.f/256.f * acc2[3]) * (sc[6] & 0xF) * 1.f/64.f) -
                         dmin * (sumy[0] * (sc[0] & 0xF0) + sumy[1] * (sc[2] & 0xF0) + sumy[2] * (sc[4] & 0xF0) + sumy[3] * (sc[6] & 0xF0));

            qs += args.nb01/2;
            sc += args.nb01;
            dh += args.nb01/2;
        }

        y4 += 4 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_q2_K_f32")]]
kernel void kernel_mul_mv_q2_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q2_K_f32_impl<N_R0_Q2_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q3_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q3_K * x = (device const block_q3_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);

    float yl[32];

    //const uint16_t kmask1 = 0x3030;
    //const uint16_t kmask2 = 0x0f0f;

    const short tid = tiisg/4;
    const short ix  = tiisg%4;
    const short ip  = tid/4;          // 0 or 1
    const short il  = 2*((tid%4)/2);  // 0 or 2
    const short ir  = tid%2;
    const short l0  = 8*ir;

    // One would think that the Metal compiler would figure out that ip and il can only have
    // 4 possible states, and optimize accordingly. Well, no. It needs help, and we do it
    // with these two tales.
    //
    // Possible masks for the high bit
    const ushort4 mm[4] = {{0x0001, 0x0100, 0x0002, 0x0200},  // ip = 0, il = 0
                           {0x0004, 0x0400, 0x0008, 0x0800},  // ip = 0, il = 2
                           {0x0010, 0x1000, 0x0020, 0x2000},  // ip = 1, il = 0
                           {0x0040, 0x4000, 0x0080, 0x8000}}; // ip = 1, il = 2

    // Possible masks for the low 2 bits
    const int4 qm[2] = {{0x0003, 0x0300, 0x000c, 0x0c00}, {0x0030, 0x3000, 0x00c0, 0xc000}};

    const ushort4 hm = mm[2*ip + il/2];

    const short shift = 2*il;

    const float v1 = il == 0 ? 4.f : 64.f;
    const float v2 = 4.f * v1;

    const uint16_t s_shift1 = 4*ip;
    const uint16_t s_shift2 = s_shift1 + il;

    const short q_offset = 32*ip + l0;
    const short y_offset = 128*ip + 32*il + l0;

    device const float * y1 = yy + ix*QK_K + y_offset;

    uint32_t scales32, aux32;
    thread uint16_t * scales16 = (thread uint16_t *)&scales32;
    thread const int8_t * scales = (thread const int8_t *)&scales32;

    float sumf1[nr0] = {0.f};
    float sumf2[nr0] = {0.f};

    for (int i = ix; i < nb; i += 4) {
        for (short l = 0; l < 8; ++l) {
            yl[l+ 0] = y1[l+ 0];
            yl[l+ 8] = y1[l+16];
            yl[l+16] = y1[l+32];
            yl[l+24] = y1[l+48];
        }

        device const uint16_t * q = (device const uint16_t *)(x[i].qs + q_offset);
        device const uint16_t * h = (device const uint16_t *)(x[i].hmask + l0);
        device const uint16_t * a = (device const uint16_t *)(x[i].scales);
        device const half * dh = &x[i].d;

        for (short row = 0; row < nr0; ++row) {
            const float d_all = (float)dh[0];

            scales16[0] = a[4];
            scales16[1] = a[5];
            aux32 = ((scales32 >> s_shift2) << 4) & 0x30303030;
            scales16[0] = a[il+0];
            scales16[1] = a[il+1];
            scales32 = ((scales32 >> s_shift1) & 0x0f0f0f0f) | aux32;

            float s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0;
            for (short l = 0; l < 8; l += 2) {
                const int32_t qs = q[l/2];
                s1 += yl[l+0] * (qs & qm[il/2][0]);
                s2 += yl[l+1] * (qs & qm[il/2][1]);
                s3 += ((h[l/2] & hm[0]) ? 0.f : yl[l+0]) + ((h[l/2] & hm[1]) ? 0.f : yl[l+1]);
                s4 += yl[l+16] * (qs & qm[il/2][2]);
                s5 += yl[l+17] * (qs & qm[il/2][3]);
                s6 += ((h[l/2] & hm[2]) ? 0.f : yl[l+16]) + ((h[l/2] & hm[3]) ? 0.f : yl[l+17]);
            }
            float d1 = d_all * (s1 + 1.f/256.f * s2 - s3*v1);
            float d2 = d_all * (s4 + 1.f/256.f * s5 - s6*v2);
            sumf1[row] += d1 * (scales[0] - 32);
            sumf2[row] += d2 * (scales[2] - 32);

            s1 = s2 = s3 = s4 = s5 = s6 = 0;
            for (short l = 0; l < 8; l += 2) {
                const int32_t qs = q[l/2+8];
                s1 += yl[l+8] * (qs & qm[il/2][0]);
                s2 += yl[l+9] * (qs & qm[il/2][1]);
                s3 += ((h[l/2+8] & hm[0]) ? 0.f : yl[l+8]) + ((h[l/2+8] & hm[1]) ? 0.f : yl[l+9]);
                s4 += yl[l+24] * (qs & qm[il/2][2]);
                s5 += yl[l+25] * (qs & qm[il/2][3]);
                s6 += ((h[l/2+8] & hm[2]) ? 0.f : yl[l+24]) + ((h[l/2+8] & hm[3]) ? 0.f : yl[l+25]);
            }
            d1 = d_all * (s1 + 1.f/256.f * s2 - s3*v1);
            d2 = d_all * (s4 + 1.f/256.f * s5 - s6*v2);
            sumf1[row] += d1 * (scales[1] - 32);
            sumf2[row] += d2 * (scales[3] - 32);

            q  += args.nb01/2;
            h  += args.nb01/2;
            a  += args.nb01/2;
            dh += args.nb01/2;
        }

        y1 += 4 * QK_K;
    }

    for (int row = 0; row < nr0; ++row) {
        const float sumf = (sumf1[row] + 0.25f * sumf2[row]) / (1 << shift);
        sumf1[row] = simd_sum(sumf);
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    if (tiisg == 0) {
        for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
            dst_f32[first_row + row] = sumf1[row];
        }
    }
}

[[host_name("kernel_mul_mv_q3_K_f32")]]
kernel void kernel_mul_mv_q3_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q3_K_f32_impl<N_R0_Q3_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q4_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short ix = tiisg/8;  // 0...3
    const short it = tiisg%8;  // 0...7
    const short iq = it/4;     // 0 or 1
    const short ir = it%4;     // 0...3

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q4_K * x = (device const block_q4_K *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    float yl[16];
    float yh[16];

    float sumf[nr0]={0.f};

    device const float * y4 = y + ix * QK_K + 64 * iq + 8 * ir;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    for (int ib = ix; ib < nb; ib += 4) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};

        for (short i = 0; i < 8; ++i) {
            yl[i+0] = y4[i+  0]; sumy[0] += yl[i+0];
            yl[i+8] = y4[i+ 32]; sumy[1] += yl[i+8];
            yh[i+0] = y4[i+128]; sumy[2] += yh[i+0];
            yh[i+8] = y4[i+160]; sumy[3] += yh[i+8];
        }

        device const uint16_t * sc = (device const uint16_t *)x[ib].scales + iq;
        device const uint16_t * q1 = (device const uint16_t *)x[ib].qs + 16 * iq + 4 * ir;
        device const half     * dh = &x[ib].d;

        for (short row = 0; row < nr0; row++) {
            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);

            device const uint16_t * q2 = q1 + 32;

            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};

            FOR_UNROLL (short i = 0; i < 4; ++i) {
                acc1[0] += yl[2*i + 0] * (q1[i] & 0x000F);
                acc1[1] += yl[2*i + 1] * (q1[i] & 0x0F00);
                acc1[2] += yl[2*i + 8] * (q1[i] & 0x00F0);
                acc1[3] += yl[2*i + 9] * (q1[i] & 0xF000);
                acc2[0] += yh[2*i + 0] * (q2[i] & 0x000F);
                acc2[1] += yh[2*i + 1] * (q2[i] & 0x0F00);
                acc2[2] += yh[2*i + 8] * (q2[i] & 0x00F0);
                acc2[3] += yh[2*i + 9] * (q2[i] & 0xF000);
            }

            sumf[row] += dh[0] * ((acc1[0] + 1.f/256.f * acc1[1]) * sc8[0] +
                                  (acc1[2] + 1.f/256.f * acc1[3]) * sc8[1] * 1.f/16.f +
                                  (acc2[0] + 1.f/256.f * acc2[1]) * sc8[4] +
                                  (acc2[2] + 1.f/256.f * acc2[3]) * sc8[5] * 1.f/16.f) -
                         dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            q1 += args.nb01/2;
            sc += args.nb01/2;
            dh += args.nb01/2;
        }

        y4 += 4 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (int64_t)im*args.ne0*args.ne1 + (int64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_q4_K_f32")]]
kernel void kernel_mul_mv_q4_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q4_K_f32_impl<N_R0_Q4_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q5_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q5_K * x = (device const block_q5_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);

    float sumf[nr0]={0.f};

    float yl[16], yh[16];

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short tid = tiisg/4;
    const short ix  = tiisg%4;
    const short iq  = tid/4;
    const short ir  = tid%4;

    const short l0 = 8*ir;
    const short q_offset = 32*iq + l0;
    const short y_offset = 64*iq + l0;

    const uint8_t hm1 = 1u << (2*iq);
    const uint8_t hm2 = hm1 << 1;
    const uint8_t hm3 = hm1 << 4;
    const uint8_t hm4 = hm2 << 4;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    device const float * y1 = yy + ix*QK_K + y_offset;

    for (int i = ix; i < nb; i += 4) {
        device const uint8_t * q1 = x[i].qs + q_offset;
        device const uint8_t * qh = x[i].qh + l0;
        device const half * dh = &x[i].d;
        device const uint16_t * a = (device const uint16_t *)x[i].scales + iq;

        device const float * y2 = y1 + 128;
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short l = 0; l < 8; ++l) {
            yl[l+0] = y1[l+ 0]; sumy[0] += yl[l+0];
            yl[l+8] = y1[l+32]; sumy[1] += yl[l+8];
            yh[l+0] = y2[l+ 0]; sumy[2] += yh[l+0];
            yh[l+8] = y2[l+32]; sumy[3] += yh[l+8];
        }

        for (short row = 0; row < nr0; ++row) {
            device const uint8_t * q2 = q1 + 64;

            sc16[0] = a[0] & kmask1;
            sc16[1] = a[2] & kmask1;
            sc16[2] = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2);
            sc16[3] = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2);

            float4 acc1 = {0.f};
            float4 acc2 = {0.f};
            FOR_UNROLL (short l = 0; l < 8; ++l) {
                uint8_t h = qh[l];
                acc1[0] += yl[l+0] * (q1[l] & 0x0F);
                acc1[1] += yl[l+8] * (q1[l] & 0xF0);
                acc1[2] += yh[l+0] * (q2[l] & 0x0F);
                acc1[3] += yh[l+8] * (q2[l] & 0xF0);
                acc2[0] += h & hm1 ? yl[l+0] : 0.f;
                acc2[1] += h & hm2 ? yl[l+8] : 0.f;
                acc2[2] += h & hm3 ? yh[l+0] : 0.f;
                acc2[3] += h & hm4 ? yh[l+8] : 0.f;
            }

            sumf[row] += dh[0] * (sc8[0] * (acc1[0]      + 16.f*acc2[0]) +
                                  sc8[1] * (acc1[1]/16.f + 16.f*acc2[1]) +
                                  sc8[4] * (acc1[2]      + 16.f*acc2[2]) +
                                  sc8[5] * (acc1[3]/16.f + 16.f*acc2[3])) -
                         dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            q1 += args.nb01;
            qh += args.nb01;
            dh += args.nb01/2;
            a  += args.nb01/2;
        }

        y1 += 4 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_q5_K_f32")]]
kernel void kernel_mul_mv_q5_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q5_K_f32_impl<N_R0_Q5_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q6_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr uint8_t kmask1 = 0x03;
    constexpr uint8_t kmask2 = 0x0C;
    constexpr uint8_t kmask3 = 0x30;
    constexpr uint8_t kmask4 = 0xC0;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q6_K * x = (device const block_q6_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);

    float sumf[nr0] = { 0.f };

    float yl[16];

    const short tid = tiisg/2;
    const short ix  = tiisg%2;
    const short ip  = tid/8;         // 0 or 1
    const short il  = tid%8;
    const short l0  = 4*il;
    const short is  = 8*ip + l0/16;

    const short y_offset   = 128*ip + l0;
    const short q_offset_l =  64*ip + l0;
    const short q_offset_h =  32*ip + l0;

    for (int i = ix; i < nb; i += 2) {
        device const uint8_t * q1 = x[i].ql + q_offset_l;
        device const uint8_t * q2 = q1 + 32;
        device const uint8_t * qh = x[i].qh + q_offset_h;
        device const int8_t  * sc = x[i].scales + is;
        device const half    * dh = &x[i].d;

        device const float * y = yy + i * QK_K + y_offset;

        for (short l = 0; l < 4; ++l) {
            yl[4*l + 0] = y[l +  0];
            yl[4*l + 1] = y[l + 32];
            yl[4*l + 2] = y[l + 64];
            yl[4*l + 3] = y[l + 96];
        }

        for (short row = 0; row < nr0; ++row) {
            float4 sums = {0.f, 0.f, 0.f, 0.f};

            FOR_UNROLL (short l = 0; l < 4; ++l) {
                sums[0] += yl[4*l + 0] * ((int8_t)((q1[l] & 0xF) | ((qh[l] & kmask1) << 4)) - 32);
                sums[1] += yl[4*l + 1] * ((int8_t)((q2[l] & 0xF) | ((qh[l] & kmask2) << 2)) - 32);
                sums[2] += yl[4*l + 2] * ((int8_t)((q1[l]  >> 4) | ((qh[l] & kmask3) << 0)) - 32);
                sums[3] += yl[4*l + 3] * ((int8_t)((q2[l]  >> 4) | ((qh[l] & kmask4) >> 2)) - 32);
            }

            sumf[row] += dh[0] * (sums[0] * sc[0] + sums[1] * sc[2] + sums[2] * sc[4] + sums[3] * sc[6]);

            q1 += args.nb01;
            q2 += args.nb01;
            qh += args.nb01;
            sc += args.nb01;
            dh += args.nb01/2;
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_q6_K_f32")]]
kernel void kernel_mul_mv_q6_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q6_K_f32_impl<N_R0_Q6_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

// ======================= "True" 2-bit

template<int nr0, typename args_t>
void kernel_mul_mv_iq2_xxs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq2_xxs * x = (device const block_iq2_xxs *) (src0 + offset0);
    device const float         * y = (device const float         *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint64_t * svalues = (threadgroup uint64_t *)(shmem);
    threadgroup uint8_t  * ssigns  = (threadgroup uint8_t  *)(svalues + 256);
    {
        int nval = 4;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq2xxs_grid[pos + i];
        nval = 2;
        pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) ssigns[pos+i] = ksigns_iq2xs[pos+i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_xxs * xr = x + ibl;
        device const uint16_t * q2 = xr->qs + 4 * ib;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            device const uint8_t * aux8 = (device const uint8_t *)q2;
            const uint32_t aux32 = q2[2] | (q2[3] << 16);
            const float d = db * (0.5f + (aux32 >> 28));

            float sum = 0;
            for (short l = 0; l < 4; ++l) {
                const threadgroup uint8_t * grid = (const threadgroup uint8_t *)(svalues + aux8[l]);
                const uint8_t signs = ssigns[(aux32 >> 7*l) & 127];
                for (short j = 0; j < 8; ++j) {
                    sum += yl[8*l + j] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
            sumf[row] += d * sum;

            dh += args.nb01/2;
            q2 += args.nb01/2;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.25f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq2_xxs_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq2_xxs_f32_impl<N_R0_IQ2_XXS_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq2_xxs_f32_impl<N_R0_IQ2_XXS, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq2_xxs_f32")]]
kernel void kernel_mul_mv_iq2_xxs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_iq2_xxs_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq2_xs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq2_xs * x = (device const block_iq2_xs *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint64_t * svalues = (threadgroup uint64_t *)(shmem);
    threadgroup uint8_t  * ssigns  = (threadgroup uint8_t  *)(svalues + 512);
    {
        int nval = 8;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq2xs_grid[pos + i];
        nval = 2;
        pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) ssigns[pos+i] = ksigns_iq2xs[pos+i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_xs * xr = x + ibl;
        device const uint16_t * q2 = xr->qs + 4 * ib;
        device const uint8_t  * sc = xr->scales + ib;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            const uint8_t ls1 = sc[0] & 0xf;
            const uint8_t ls2 = sc[0] >>  4;
            const float d1 = db * (0.5f + ls1);
            const float d2 = db * (0.5f + ls2);

            float sum1 = 0, sum2 = 0;
            for (short l = 0; l < 2; ++l) {
                const threadgroup uint8_t * grid = (const threadgroup uint8_t *)(svalues + (q2[l] & 511));
                const uint8_t signs = ssigns[(q2[l] >> 9)];
                for (short j = 0; j < 8; ++j) {
                    sum1 += yl[8*l + j] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
            for (short l = 2; l < 4; ++l) {
                const threadgroup uint8_t * grid = (const threadgroup uint8_t *)(svalues + (q2[l] & 511));
                const uint8_t signs = ssigns[(q2[l] >> 9)];
                for (short j = 0; j < 8; ++j) {
                    sum2 += yl[8*l + j] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
            sumf[row] += d1 * sum1 + d2 * sum2;

            dh += args.nb01/2;
            q2 += args.nb01/2;
            sc += args.nb01;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.25f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq2_xs_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq2_xs_f32_impl<N_R0_IQ2_XS_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq2_xs_f32_impl<N_R0_IQ2_XS, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq2_xs_f32")]]
kernel void kernel_mul_mv_iq2_xs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_xs_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// FC_mul_mv_split: for nb32 < 32 (nb32 divides 32), 32/nb32 threads share each chunk and each takes a slice of the rows
template<int nr0, typename args_t>
void kernel_mul_mv_iq3_xxs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq3_xxs * x = (device const block_iq3_xxs *) (src0 + offset0);
    device const float         * y = (device const float         *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint32_t * svalues = (threadgroup uint32_t *)(shmem);
    threadgroup uint8_t  * ssigns  = (threadgroup uint8_t  *)(svalues + 256);
    {
        int nval = 4;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq3xxs_grid[pos + i];
        nval = 2;
        pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) ssigns[pos+i] = ksigns_iq2xs[pos+i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq3_xxs * xr = x + ibl;
        device const uint8_t  * q3 = xr->qs + 8 * ib;
        device const uint16_t * gas = (device const uint16_t *)(xr->qs + QK_K/4) + 2 * ib;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            const uint32_t aux32 = gas[0] | (gas[1] << 16);
            const float d = db * (0.5f + (aux32 >> 28));

            float2 sum = {0};
            for (short l = 0; l < 4; ++l) {
                const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *)(svalues + q3[2*l+0]);
                const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *)(svalues + q3[2*l+1]);
                const uint8_t signs = ssigns[(aux32 >> 7*l) & 127];
                for (short j = 0; j < 4; ++j) {
                    sum[0] += yl[8*l + j + 0] * grid1[j] * (signs & kmask_iq2xs[j+0] ? -1.f : 1.f);
                    sum[1] += yl[8*l + j + 4] * grid2[j] * (signs & kmask_iq2xs[j+4] ? -1.f : 1.f);
                }
            }
            sumf[row] += d * (sum[0] + sum[1]);

            dh  += args.nb01/2;
            q3  += args.nb01;
            gas += args.nb01/2;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.5f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq3_xxs_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq3_xxs_f32_impl<N_R0_IQ3_XXS_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq3_xxs_f32_impl<N_R0_IQ3_XXS, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq3_xxs_f32")]]
kernel void kernel_mul_mv_iq3_xxs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq3_xxs_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq3_s_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq3_s * x = (device const block_iq3_s *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint32_t * svalues = (threadgroup uint32_t *) shmem;
    {
        int nval = 8;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq3s_grid[pos + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq3_s * xr = x + ibl;
        device const uint8_t * qs = xr->qs + 8 * ib;
        device const uint8_t * qh = xr->qh + ib;
        device const uint8_t * sc = xr->scales + (ib/2);
        device const uint8_t * signs = xr->signs + 4 * ib;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            const float d = db * (1 + 2*((sc[0] >> 4*(ib%2)) & 0xf));

            float2 sum = {0};
            for (short l = 0; l < 4; ++l) {
                const threadgroup uint32_t * table1 = qh[0] & kmask_iq2xs[2*l+0] ? svalues + 256 : svalues;
                const threadgroup uint32_t * table2 = qh[0] & kmask_iq2xs[2*l+1] ? svalues + 256 : svalues;
                const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *)(table1 + qs[2*l+0]);
                const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *)(table2 + qs[2*l+1]);
                for (short j = 0; j < 4; ++j) {
                    sum[0] += yl[8*l + j + 0] * grid1[j] * select(1, -1, signs[l] & kmask_iq2xs[j+0]);
                    sum[1] += yl[8*l + j + 4] * grid2[j] * select(1, -1, signs[l] & kmask_iq2xs[j+4]);
                }
            }
            sumf[row] += d * (sum[0] + sum[1]);

            dh    += args.nb01/2;
            qs    += args.nb01;
            qh    += args.nb01;
            sc    += args.nb01;
            signs += args.nb01;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq3_s_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq3_s_f32_impl<N_R0_IQ3_S_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq3_s_f32_impl<N_R0_IQ3_S, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq3_s_f32")]]
kernel void kernel_mul_mv_iq3_s_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq3_s_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq2_s_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq2_s * x = (device const block_iq2_s *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    //threadgroup uint64_t * svalues = (threadgroup uint64_t *) shmem;
    //{
    //    int nval = 32;
    //    int pos  = (32*sgitg + tiisg)*nval;
    //    for (int i = 0; i < nval; ++i) svalues[pos + i] = iq2s_grid[pos + i];
    //    threadgroup_barrier(mem_flags::mem_threadgroup);
    //}

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_s * xr = x + ibl;
        device const uint8_t * qs = xr->qs + 4 * ib;
        device const uint8_t * qh = xr->qh + ib;
        device const uint8_t * sc = xr->scales + ib;
        device const uint8_t * signs = qs + QK_K/8;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            const float d1 = db * (0.5f + (sc[0] & 0xf));
            const float d2 = db * (0.5f + (sc[0] >>  4));

            float2 sum = {0};
            for (short l = 0; l < 2; ++l) {
                //const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *)(svalues + (qs[l+0] | ((qh[0] << (8-2*l)) & 0x300)));
                //const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *)(svalues + (qs[l+2] | ((qh[0] << (4-2*l)) & 0x300)));
                constant uint8_t * grid1 = (constant uint8_t *)(iq2s_grid + (qs[l+0] | ((qh[0] << (8-2*l)) & 0x300)));
                constant uint8_t * grid2 = (constant uint8_t *)(iq2s_grid + (qs[l+2] | ((qh[0] << (4-2*l)) & 0x300)));
                for (short j = 0; j < 8; ++j) {
                    sum[0] += yl[8*l + j +  0] * grid1[j] * select(1, -1, signs[l+0] & kmask_iq2xs[j]);
                    sum[1] += yl[8*l + j + 16] * grid2[j] * select(1, -1, signs[l+2] & kmask_iq2xs[j]);
                }
            }
            sumf[row] += d1 * sum[0] + d2 * sum[1];

            dh    += args.nb01/2;
            qs    += args.nb01;
            qh    += args.nb01;
            sc    += args.nb01;
            signs += args.nb01;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.25f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq2_s_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq2_s_f32_impl<N_R0_IQ2_S_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq2_s_f32_impl<N_R0_IQ2_S, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq2_s_f32")]]
kernel void kernel_mul_mv_iq2_s_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_s_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq1_s_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq1_s * x = (device const block_iq1_s *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        float sumy = 0;
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
            sumy += yl[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq1_s * xr = x + ibl;
        device const uint8_t  * qs = xr->qs + 4 * ib;
        device const uint16_t * qh = xr->qh + ib;
        device const half     * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            constant uint8_t * grid1 = (constant uint8_t *)(iq1s_grid_gpu + (qs[0] | ((qh[0] << 8) & 0x700)));
            constant uint8_t * grid2 = (constant uint8_t *)(iq1s_grid_gpu + (qs[1] | ((qh[0] << 5) & 0x700)));
            constant uint8_t * grid3 = (constant uint8_t *)(iq1s_grid_gpu + (qs[2] | ((qh[0] << 2) & 0x700)));
            constant uint8_t * grid4 = (constant uint8_t *)(iq1s_grid_gpu + (qs[3] | ((qh[0] >> 1) & 0x700)));

            float sum = 0;
            for (short j = 0; j < 4; ++j) {
                sum += yl[j+ 0] * (grid1[j] & 0xf) + yl[j+ 4] * (grid1[j] >> 4)
                     + yl[j+ 8] * (grid2[j] & 0xf) + yl[j+12] * (grid2[j] >> 4)
                     + yl[j+16] * (grid3[j] & 0xf) + yl[j+20] * (grid3[j] >> 4)
                     + yl[j+24] * (grid4[j] & 0xf) + yl[j+28] * (grid4[j] >> 4);
            }
            sumf[row] += (float)dh[0] * (sum + sumy * (qh[0] & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA)) * (2*((qh[0] >> 12) & 7) + 1);

            dh += args.nb01/2;
            qs += args.nb01;
            qh += args.nb01/2;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq1_s_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq1_s_f32_impl<N_R0_IQ1_S_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq1_s_f32_impl<N_R0_IQ1_S, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq1_s_f32")]]
kernel void kernel_mul_mv_iq1_s_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq1_s_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq1_m_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq1_m * x = (device const block_iq1_m *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    device const float * y4 = y + 32 * ix;

    iq1m_scale_t scale;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        float4 sumy = {0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i+ 0] = y4[i+ 0]; sumy[0] += yl[i+ 0];
            yl[i+ 8] = y4[i+ 8]; sumy[1] += yl[i+ 8];
            yl[i+16] = y4[i+16]; sumy[2] += yl[i+16];
            yl[i+24] = y4[i+24]; sumy[3] += yl[i+24];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq1_m * xr = x + ibl;
        device const uint8_t  * qs = xr->qs + 4 * ib;
        device const uint8_t  * qh = xr->qh + 2 * ib;
        device const uint16_t * sc = (device const uint16_t *)xr->scales;

        for (short row = row0; row < row1; row++) {
            scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);

            constant uint8_t * grid1 = (constant uint8_t *)(iq1s_grid_gpu + (qs[0] | ((qh[0] << 8) & 0x700)));
            constant uint8_t * grid2 = (constant uint8_t *)(iq1s_grid_gpu + (qs[1] | ((qh[0] << 4) & 0x700)));
            constant uint8_t * grid3 = (constant uint8_t *)(iq1s_grid_gpu + (qs[2] | ((qh[1] << 8) & 0x700)));
            constant uint8_t * grid4 = (constant uint8_t *)(iq1s_grid_gpu + (qs[3] | ((qh[1] << 4) & 0x700)));

            float2 sum = {0.f};
            for (short j = 0; j < 4; ++j) {
                sum[0] += yl[j+ 0] * (grid1[j] & 0xf) + yl[j+ 4] * (grid1[j] >> 4)
                        + yl[j+ 8] * (grid2[j] & 0xf) + yl[j+12] * (grid2[j] >> 4);
                sum[1] += yl[j+16] * (grid3[j] & 0xf) + yl[j+20] * (grid3[j] >> 4)
                        + yl[j+24] * (grid4[j] & 0xf) + yl[j+28] * (grid4[j] >> 4);
            }
            const float delta1 = sumy[0] * (qh[0] & 0x08 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA) + sumy[1] * (qh[0] & 0x80 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);
            const float delta2 = sumy[2] * (qh[1] & 0x08 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA) + sumy[3] * (qh[1] & 0x80 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);

            sumf[row] += (float)scale.f16 * ((sum[0] + delta1) * (2*((sc[ib/2] >> (6*(ib%2)+0)) & 7) + 1) +
                                             (sum[1] + delta2) * (2*((sc[ib/2] >> (6*(ib%2)+3)) & 7) + 1));

            sc += args.nb01/2;
            qs += args.nb01;
            qh += args.nb01;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq1_m_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq1_m_f32_impl<N_R0_IQ1_M_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq1_m_f32_impl<N_R0_IQ1_M, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq1_m_f32")]]
kernel void kernel_mul_mv_iq1_m_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq1_m_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int NR0, typename args_t>
void kernel_mul_mv_iq4_nl_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    threadgroup float * shmem_f32 = (threadgroup float *) shmem;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq4_nl * x = (device const block_iq4_nl *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    const int nb   = args.ne00/QK4_NL;
    const int ns01 = args.nb01/args.nb00;

    const short ix = tiisg/2;  // 0...15
    const short it = tiisg%2;  // 0 or 1

    shmem_f32[tiisg] = kvalues_iq4nl_f[tiisg%16];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 yl[4];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix*QK4_NL + it*8;

    uint32_t aux32[2];
    thread const uint8_t * q8 = (thread const uint8_t *)aux32;

    float4 qf1, qf2;

    // [TAG_MUL_MV_WEIRD]
    for (int ib = ix; ib < nb && ib < ns01; ib += 16) {
        device const float4 * y4 = (device const float4 *)yb;
        yl[0] = y4[0];
        yl[1] = y4[4];
        yl[2] = y4[1];
        yl[3] = y4[5];

        for (short row = 0; row < NR0; row++) {
            device const block_iq4_nl & xb = x[row*ns01 + ib];
            device const uint16_t * q4 = (device const uint16_t *)(xb.qs + 8*it);

            float4 acc1 = {0.f}, acc2 = {0.f};

            aux32[0] = q4[0] | (q4[1] << 16);
            aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
            aux32[0] &= 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[0] * qf1;
            acc2 += yl[1] * qf2;

            aux32[0] = q4[2] | (q4[3] << 16);
            aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
            aux32[0] &= 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[2] * qf1;
            acc2 += yl[3] * qf2;

            acc1 += acc2;

            sumf[row] += (float)xb.d * (acc1[0] + acc1[1] + acc1[2] + acc1[3]);
        }

        yb += 16 * QK4_NL;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_iq4_nl_f32")]]
kernel void kernel_mul_mv_iq4_nl_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_nl_f32_impl<N_R0_IQ4_NL, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int NR0, typename args_t>
void kernel_mul_mv_iq4_xs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    threadgroup float * shmem_f32 = (threadgroup float *) shmem;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;
    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq4_xs * x = (device const block_iq4_xs *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    const int nb   = args.ne00/QK_K;
    const int ns01 = args.nb01/args.nb00;

    const short ix = tiisg/16;  // 0 or 1
    const short it = tiisg%16;  // 0...15
    const short ib = it/2;
    const short il = it%2;

    shmem_f32[tiisg] = kvalues_iq4nl_f[tiisg%16];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 yl[4];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix * QK_K + ib * 32 + il * 8;

    uint32_t aux32[2];
    thread const uint8_t * q8 = (thread const uint8_t *)aux32;

    float4 qf1, qf2;

    // [TAG_MUL_MV_WEIRD]
    for (int ibl = ix; ibl < nb && ibl < ns01; ibl += 2) {
        device const float4 * y4 = (device const float4 *)yb;
        yl[0] = y4[0];
        yl[1] = y4[4];
        yl[2] = y4[1];
        yl[3] = y4[5];

        for (short row = 0; row < NR0; ++row) {
            device const block_iq4_xs & xb = x[row*ns01 + ibl];
            device const uint32_t * q4 = (device const uint32_t *)(xb.qs + 16*ib + 8*il);

            float4 acc1 = {0.f}, acc2 = {0.f};

            aux32[0] = (q4[0]     ) & 0x0f0f0f0f;
            aux32[1] = (q4[0] >> 4) & 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[0] * qf1;
            acc2 += yl[1] * qf2;

            aux32[0] = (q4[1]     ) & 0x0f0f0f0f;
            aux32[1] = (q4[1] >> 4) & 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[2] * qf1;
            acc2 += yl[3] * qf2;

            acc1 += acc2;

            const int ls = (((xb.scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((xb.scales_h >> 2*ib) & 3) << 4)) - 32;
            sumf[row] += (float)xb.d * ls * (acc1[0] + acc1[1] + acc1[2] + acc1[3]);
        }

        yb += 2 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_iq4_xs_f32")]]
kernel void kernel_mul_mv_iq4_xs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_xs_f32_impl<N_R0_IQ4_XS, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// decode the E2M1 value in the low nibble of n, scaled by 2^-14, without a lookup table: the 3 magnitude bits
// land in the fp16 exponent/mantissa (e=0 gives the 0.5 subnormal). same decode as MLX's fp4_e2m1
static inline half mxfp4_dq1(uint32_t n) {
    const half c = as_type<half>(ushort((n & 7) << 9));
    return (n & 8) ? -c : c;
}

// low / high nibbles of the 4 bytes of w, in byte order, scaled by 2^-14
static inline float4 mxfp4_lo4(uint32_t w) {
    return float4(mxfp4_dq1(w), mxfp4_dq1(w >> 8), mxfp4_dq1(w >> 16), mxfp4_dq1(w >> 24));
}

static inline float4 mxfp4_hi4(uint32_t w) {
    return float4(mxfp4_dq1(w >> 4), mxfp4_dq1(w >> 12), mxfp4_dq1(w >> 20), mxfp4_dq1(w >> 28));
}

template<int NR0, typename args_t>
void kernel_mul_mv_mxfp4_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_mxfp4 * x = (device const block_mxfp4 *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    const int nb   = args.ne00/QK_MXFP4;
    const int ns01 = args.nb01/args.nb00; // this can be larger than nb for permuted src0 tensors

    const short ix = tiisg/2;  // 0...15
    const short it = tiisg%2;  // 0 or 1

    float4 yl[4];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix*QK_MXFP4 + it*8;

    // note: just the check `ib < nb` is enough, but adding the redundant `&& ib < ns01` check makes the kernel a bit faster
    //       no idea why that is - needs some deeper investigation [TAG_MUL_MV_WEIRD]
    for (int ib = ix; ib < nb && ib < ns01; ib += 16) {
        device const float4 * y4 = (device const float4 *) yb;

        yl[0] = y4[0];
        yl[1] = y4[4];
        yl[2] = y4[1];
        yl[3] = y4[5];

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            device const block_mxfp4 & xb = x[row*ns01 + ib];
            device const uint8_t     * q2 = (device const uint8_t *)(xb.qs + 8*it);

            // blocks are 17 bytes, so the 8 quant bytes are only byte aligned: read the aligned words that cover them
            // and funnel-shift. the third word is read only when needed so no word past the block end is touched
            device const uint32_t * pw = (device const uint32_t *)((ulong) q2 & ~3ul);
            const uint sh = ((uint)(ulong) q2 & 3u)*8;
            const uint32_t a = pw[0];
            const uint32_t b = pw[1];
            const uint32_t c = pw[sh ? 2 : 1];
            const uint32_t w0 = (a >> sh) | ((b << 1) << (31 - sh));
            const uint32_t w1 = (b >> sh) | ((c << 1) << (31 - sh));

            float4 acc1 = yl[0]*mxfp4_lo4(w0);
            float4 acc2 = yl[1]*mxfp4_hi4(w0);
            float4 acc3 = yl[2]*mxfp4_lo4(w1);
            float4 acc4 = yl[3]*mxfp4_hi4(w1);

            acc1 = (acc1 + acc3) + (acc2 + acc4);

            // 16384 undoes the 2^-14 of the decode
            sumf[row] += (e8m0_to_fp32(xb.e)*16384.0f) * ((acc1[0] + acc1[1]) + (acc1[2] + acc1[3]));
        }

        yb += 16 * QK_MXFP4;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_mxfp4_f32")]]
kernel void kernel_mul_mv_mxfp4_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_mxfp4_f32_impl<N_R0_MXFP4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_tq2_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_tq2_0 * ax[nr0];
    for (int row = 0; row < nr0; ++row) {
        const uint64_t offset0 = (first_row + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        ax[row] = (device const block_tq2_0 *) ((device char *) src0 + offset0);
    }

    float sumf[nr0] = {0.f};

    // 8 threads per block, NBLOCK blocks per pass, 2 halves per block per pass
    constexpr short NBLOCK = 4;

    constexpr short NB = N_SIMDWIDTH/NBLOCK; // threads per block

    const short blk = tiisg / NB;    // 0..NBLOCK-1, block handled by this thread
    const short htg = tiisg % NB;    // 0..NB-1, thread within block (0..7)

    // byte and y base offsets within the block (32 elements per thread, 4 per byte)
    device const float4 * yb4 = (device const float4 *)(y + 4*htg + blk*QK_K);

    // hoisted per-byte coefficients (from y) and total y-sum, shared across rows
    // ref: https://github.com/ggml-org/llama.cpp/pull/26980
    float4 coef[4];

    for (int ib = blk; ib < nb; ib += NBLOCK) {
        FOR_UNROLL (short h0 = 0; h0 < 2; ++h0) {
            const float4 y0 = yb4[ 0 + 32*h0];
            const float4 y1 = yb4[ 8 + 32*h0];
            const float4 y2 = yb4[16 + 32*h0];
            const float4 y3 = yb4[24 + 32*h0];

            float sumy = 0.f;
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                coef[j] = float4(
                        y0[j],
                        y1[j] - 4.0f*y0[j],
                        y2[j] - 4.0f*y1[j],
                        y3[j] - 4.0f*y2[j]);

                sumy += (y0[j] + y1[j]) + (y2[j] + y3[j]);
            }

            FOR_UNROLL (short row = 0; row < nr0; ++row) {
                device const block_tq2_0 & xb = ax[row][ib];
                device const uchar * qs = xb.qs + 4*htg + 32*h0;

                float sum = -sumy;
                FOR_UNROLL (short j = 0; j < 4; ++j) {
                    // express the 2-bit field shifts (v>>2, v>>4, v>>6) as float floor ops
                    const float v = (float)qs[j];

                    const float f0 = v;
                    const float f1 = floor(v*0.25f);    // v>>2
                    const float f2 = floor(v*0.0625);   // v>>4
                    const float f3 = floor(v*0.015625); // v>>6

                    sum += coef[j][0]*f0 + coef[j][1]*f1 + coef[j][2]*f2 + coef[j][3]*f3;
                }

                sumf[row] += xb.d * sum;
            }
        }

        yb4 += QK_K * NBLOCK / 4;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_tq2_0_f32")]]
kernel void kernel_mul_mv_tq2_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_tq2_0_f32_impl<N_R0_TQ2_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

// ---------------------------------------------------------------------------------------------------------------------
// T3_1 (63), P5_1 (64), U9_1 (65): the per-lane part of the batch-1 mat-vec kernels kernel_mul_mv_{t3_1,p5_1,u9_1}_f32.
//
// This text is compiled twice: as Metal (patches/0001-*.patch puts it verbatim into kernels/mul_mv.metal) and as C++
// by metal_review/test_ink_mv.cpp against shim/ink_shim.h, which checks it bit for bit against the reference decode.
// So it keeps to the slice of MSL the shim models: no swizzles, no Metal built-ins beyond floor / dot / min / as_type.
//
// Two independent changes against e928b11b9, each switchable for measurement:
//
// (1) Lane mapping. e928b11b9 gives the 32 lanes of a simdgroup 8 blocks of one row group per pass (lane = chunk c of
//     block ix), so at the Inkling K a pass is often part-empty: K = 1152 has 9 blocks a row (2 passes, 9 of 16 block
//     slots busy, 56 %), K = 2304 has 18 (3 passes, 75 %). Here the lanes form 32/NQ row groups of NQ lanes; lane il
//     of a group takes chunk il % 4 of blocks il/4, il/4 + NQ/4, ... of its group's NRG rows. NQ = 4 keeps every lane
//     busy for any block count; NQ = 32, NRG = nr0 is exactly the e928b11b9 mapping.
// (2) Decode (INK_MV_LUT). 1: a byte -> signed digits table in threadgroup memory (256 entries, built by the
//     threadgroup at kernel start), so a weight costs one fma plus a share of a table read. 0: the float-floor decode of
//     e928b11b9 (mv_t3_1_plane_dot verbatim, P5_1's inline sequence moved into mv_p5_1_chunk_dot unchanged).
// ---------------------------------------------------------------------------------------------------------------------

#ifndef INK_MV_LUT
#define INK_MV_LUT 1
#endif
#ifndef INK_MV_LUT_HALF
#define INK_MV_LUT_HALF 1
#endif

// table entries: half (16-bit table reads, 2.5 KB a threadgroup) or float (no widening, 5 KB)
#if INK_MV_LUT_HALF
typedef half  ink_l1_t;
typedef half2 ink_l2_t;
typedef half4 ink_l4_t;
#else
typedef float  ink_l1_t;
typedef float2 ink_l2_t;
typedef float4 ink_l4_t;
#endif

// ---------------------------------------------------------------- float-floor decode of e928b11b9 (INK_MV_LUT == 0)
// begin verbatim e928b11b9
struct mv_t3_1_coef {
    float4 w[5];
    float2 x[5];
    float3 s;
};

inline mv_t3_1_coef mv_t3_1_coef_init(thread const float4 * Y) {
    mv_t3_1_coef cf;

    FOR_UNROLL (short k = 0; k < 4; ++k) {
        cf.w[k] = Y[k] - 3.0f*Y[k + 1];
    }
    cf.w[4] = Y[4];

    float2 X[5];
    FOR_UNROLL (short j = 0; j < 4; ++j) {
        X[j] = float2(Y[5][j], Y[6][j]);
    }
    X[4] = float2(Y[7][0], Y[7][1]);

    FOR_UNROLL (short k = 0; k < 4; ++k) {
        cf.x[k] = X[k] - 3.0f*X[k + 1];
    }
    cf.x[4] = X[4];

    // t_p y30 + t_(p+1) y31 with t_j = F_(j+1) - 3 F_j
    cf.s = float3(-3.0f*Y[7][2], Y[7][2] - 3.0f*Y[7][3], Y[7][3]);

    return cf;
}

// sum of trit (0..2) times y over one plane chunk; es = 3^p / 256
inline float mv_t3_1_plane_dot(uchar4 w, uchar2 x, uchar s, float es, thread const mv_t3_1_coef & cf) {
    const float4 fw = float4(w);
    const float2 fx = float2(x);

    float sum = 0.0f;

    sum += dot(floor(fw*(  3.0f/256.0f)), cf.w[0]);
    sum += dot(floor(fw*(  9.0f/256.0f)), cf.w[1]);
    sum += dot(floor(fw*( 27.0f/256.0f)), cf.w[2]);
    sum += dot(floor(fw*( 81.0f/256.0f)), cf.w[3]);
    sum += dot(floor(fw*(243.0f/256.0f)), cf.w[4]);

    sum += dot(floor(fx*(  3.0f/256.0f)), cf.x[0]);
    sum += dot(floor(fx*(  9.0f/256.0f)), cf.x[1]);
    sum += dot(floor(fx*( 27.0f/256.0f)), cf.x[2]);
    sum += dot(floor(fx*( 81.0f/256.0f)), cf.x[3]);
    sum += dot(floor(fx*(243.0f/256.0f)), cf.x[4]);

    sum += dot(floor((float(s)*es)*float3(1.0f, 3.0f, 9.0f)), cf.s);

    return sum;
}
// end verbatim e928b11b9

// P5_1: e928b11b9's per-row sequence of kernel_mul_mv_p5_1_f32_impl, moved into functions without change. F_k (y_(k-1)
// - 5 y_k) for the three digit rows of A, of B, and the two of the pairs; mv_p5_1_chunk_dot returns sum u y, u = code + 2.
struct mv_p5_1_coef {
    float4 ca0, ca1, ca2, cb0, cb1, cb2, cp0, cp1;
};

inline mv_p5_1_coef mv_p5_1_coef_init(thread const float4 * Y) {
    mv_p5_1_coef cf;
    cf.ca0 = Y[0] - 5.0f*Y[1];
    cf.ca1 = Y[1] - 5.0f*Y[2];
    cf.ca2 = Y[2];
    cf.cb0 = Y[3] - 5.0f*Y[4];
    cf.cb1 = Y[4] - 5.0f*Y[5];
    cf.cb2 = Y[5];
    cf.cp0 = Y[6] - 5.0f*Y[7];
    cf.cp1 = Y[7];
    return cf;
}

inline float mv_p5_1_chunk_dot(uint a, uint b, uint h, thread const mv_p5_1_coef & cf) {
    // the 3-bit groups of h into bytes 0..3, then P_j in byte j
    const uint hw = (h & 0x7u) | ((h & 0x38u) << 5) | ((h & 0x1C0u) << 10) | ((h & 0xE00u) << 15);
    const uint pw = (a & 0x01010101u) | ((b & 0x01010101u) << 1) | (hw << 2);

    const float4 fa = float4(as_type<uchar4>((a >> 1) & 0x7F7F7F7Fu));
    const float4 fb = float4(as_type<uchar4>((b >> 1) & 0x7F7F7F7Fu));
    const float4 fp = float4(as_type<uchar4>(pw));

    float sum = 0.0f;

    sum += dot(floor(fa*(  5.0f/128.0f)), cf.ca0);
    sum += dot(floor(fa*( 25.0f/128.0f)), cf.ca1);
    sum += dot(floor(fa*(125.0f/128.0f)), cf.ca2);

    sum += dot(floor(fb*(  5.0f/128.0f)), cf.cb0);
    sum += dot(floor(fb*( 25.0f/128.0f)), cf.cb1);
    sum += dot(floor(fb*(125.0f/128.0f)), cf.cb2);

    sum += dot(floor(fp*(  5.0f/ 32.0f)), cf.cp0);
    sum += dot(floor(fp*( 25.0f/ 32.0f)), cf.cp1);

    return sum;
}

// ---------------------------------------------------------------- table decode (INK_MV_LUT == 1)
// Compiled only with INK_MV_LUT, so the float-floor build (INK_MV_LUT 0) does not depend on any of it.
#if INK_MV_LUT
// Threadgroup memory: T3_1 / U9_1 l4[256] (digits 0..3) then l1[256] (digit 4); P5_1 l7[256] then l5[32]. Bytes:
#define INK_T3_LUT_BYTES (256*sizeof(ink_l4_t) + 256*sizeof(ink_l1_t))
#define INK_P5_LUT_BYTES (256*sizeof(ink_l4_t) +  32*sizeof(ink_l2_t))

// Trit bytes (T3_1 and each U9_1 plane): entry b holds digit n - 1 (-1..1) of b, digit n = ((b 3^n) & 255) 3 >> 8, the
// CPU's t3_1_digit. That formula does not depend on the byte's trit count, so the four-trit qh bytes read digits 0..3
// of the same table. All 256 entries are filled, so every byte pattern decodes as on the CPU.
// P5_1: l7[b] holds the three digits - 2 (-2..2) of the triple byte b (fraction b & 0xFE, so bit 0 never matters; per
// digit t = 5 f, digit = t >> 8, f = t & 0xFF, the CPU's p5_1_decode) and 0; l5[P] the two digits - 2 of the pair field
// P (fraction P << 3). All 256 / 32 entries are filled.
// The tables are fp16 bit patterns in scalar constant arrays (as ggml-common.h's iq3xxs_grid), copied into threadgroup
// memory by every threadgroup: 2 reads + 2 writes per entry, 4-5 entries per thread at 64 threads.
// begin generated tables (gen/make_tables.py)
static const constant uint64_t ink_t3_l4_c[256] = {
    0xBC00BC00BC00BC00, 0xBC00BC00BC00BC00, 0xBC00BC00BC00BC00, 0xBC00BC00BC00BC00, 0x0000BC00BC00BC00, 0x0000BC00BC00BC00,
    0x0000BC00BC00BC00, 0x3C00BC00BC00BC00, 0x3C00BC00BC00BC00, 0x3C00BC00BC00BC00, 0xBC000000BC00BC00, 0xBC000000BC00BC00,
    0xBC000000BC00BC00, 0x00000000BC00BC00, 0x00000000BC00BC00, 0x00000000BC00BC00, 0x3C000000BC00BC00, 0x3C000000BC00BC00,
    0x3C000000BC00BC00, 0xBC003C00BC00BC00, 0xBC003C00BC00BC00, 0xBC003C00BC00BC00, 0xBC003C00BC00BC00, 0x00003C00BC00BC00,
    0x00003C00BC00BC00, 0x00003C00BC00BC00, 0x3C003C00BC00BC00, 0x3C003C00BC00BC00, 0x3C003C00BC00BC00, 0xBC00BC000000BC00,
    0xBC00BC000000BC00, 0xBC00BC000000BC00, 0x0000BC000000BC00, 0x0000BC000000BC00, 0x0000BC000000BC00, 0x3C00BC000000BC00,
    0x3C00BC000000BC00, 0x3C00BC000000BC00, 0xBC0000000000BC00, 0xBC0000000000BC00, 0xBC0000000000BC00, 0xBC0000000000BC00,
    0x000000000000BC00, 0x000000000000BC00, 0x000000000000BC00, 0x3C0000000000BC00, 0x3C0000000000BC00, 0x3C0000000000BC00,
    0xBC003C000000BC00, 0xBC003C000000BC00, 0xBC003C000000BC00, 0x00003C000000BC00, 0x00003C000000BC00, 0x00003C000000BC00,
    0x3C003C000000BC00, 0x3C003C000000BC00, 0x3C003C000000BC00, 0xBC00BC003C00BC00, 0xBC00BC003C00BC00, 0xBC00BC003C00BC00,
    0xBC00BC003C00BC00, 0x0000BC003C00BC00, 0x0000BC003C00BC00, 0x0000BC003C00BC00, 0x3C00BC003C00BC00, 0x3C00BC003C00BC00,
    0x3C00BC003C00BC00, 0xBC0000003C00BC00, 0xBC0000003C00BC00, 0xBC0000003C00BC00, 0x000000003C00BC00, 0x000000003C00BC00,
    0x000000003C00BC00, 0x3C0000003C00BC00, 0x3C0000003C00BC00, 0x3C0000003C00BC00, 0xBC003C003C00BC00, 0xBC003C003C00BC00,
    0xBC003C003C00BC00, 0xBC003C003C00BC00, 0x00003C003C00BC00, 0x00003C003C00BC00, 0x00003C003C00BC00, 0x3C003C003C00BC00,
    0x3C003C003C00BC00, 0x3C003C003C00BC00, 0xBC00BC00BC000000, 0xBC00BC00BC000000, 0xBC00BC00BC000000, 0x0000BC00BC000000,
    0x0000BC00BC000000, 0x0000BC00BC000000, 0x3C00BC00BC000000, 0x3C00BC00BC000000, 0x3C00BC00BC000000, 0xBC000000BC000000,
    0xBC000000BC000000, 0xBC000000BC000000, 0x00000000BC000000, 0x00000000BC000000, 0x00000000BC000000, 0x00000000BC000000,
    0x3C000000BC000000, 0x3C000000BC000000, 0x3C000000BC000000, 0xBC003C00BC000000, 0xBC003C00BC000000, 0xBC003C00BC000000,
    0x00003C00BC000000, 0x00003C00BC000000, 0x00003C00BC000000, 0x3C003C00BC000000, 0x3C003C00BC000000, 0x3C003C00BC000000,
    0xBC00BC0000000000, 0xBC00BC0000000000, 0xBC00BC0000000000, 0x0000BC0000000000, 0x0000BC0000000000, 0x0000BC0000000000,
    0x0000BC0000000000, 0x3C00BC0000000000, 0x3C00BC0000000000, 0x3C00BC0000000000, 0xBC00000000000000, 0xBC00000000000000,
    0xBC00000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x3C00000000000000, 0x3C00000000000000,
    0x3C00000000000000, 0xBC003C0000000000, 0xBC003C0000000000, 0xBC003C0000000000, 0x00003C0000000000, 0x00003C0000000000,
    0x00003C0000000000, 0x00003C0000000000, 0x3C003C0000000000, 0x3C003C0000000000, 0x3C003C0000000000, 0xBC00BC003C000000,
    0xBC00BC003C000000, 0xBC00BC003C000000, 0x0000BC003C000000, 0x0000BC003C000000, 0x0000BC003C000000, 0x3C00BC003C000000,
    0x3C00BC003C000000, 0x3C00BC003C000000, 0xBC0000003C000000, 0xBC0000003C000000, 0xBC0000003C000000, 0x000000003C000000,
    0x000000003C000000, 0x000000003C000000, 0x000000003C000000, 0x3C0000003C000000, 0x3C0000003C000000, 0x3C0000003C000000,
    0xBC003C003C000000, 0xBC003C003C000000, 0xBC003C003C000000, 0x00003C003C000000, 0x00003C003C000000, 0x00003C003C000000,
    0x3C003C003C000000, 0x3C003C003C000000, 0x3C003C003C000000, 0xBC00BC00BC003C00, 0xBC00BC00BC003C00, 0xBC00BC00BC003C00,
    0x0000BC00BC003C00, 0x0000BC00BC003C00, 0x0000BC00BC003C00, 0x3C00BC00BC003C00, 0x3C00BC00BC003C00, 0x3C00BC00BC003C00,
    0x3C00BC00BC003C00, 0xBC000000BC003C00, 0xBC000000BC003C00, 0xBC000000BC003C00, 0x00000000BC003C00, 0x00000000BC003C00,
    0x00000000BC003C00, 0x3C000000BC003C00, 0x3C000000BC003C00, 0x3C000000BC003C00, 0xBC003C00BC003C00, 0xBC003C00BC003C00,
    0xBC003C00BC003C00, 0x00003C00BC003C00, 0x00003C00BC003C00, 0x00003C00BC003C00, 0x3C003C00BC003C00, 0x3C003C00BC003C00,
    0x3C003C00BC003C00, 0x3C003C00BC003C00, 0xBC00BC0000003C00, 0xBC00BC0000003C00, 0xBC00BC0000003C00, 0x0000BC0000003C00,
    0x0000BC0000003C00, 0x0000BC0000003C00, 0x3C00BC0000003C00, 0x3C00BC0000003C00, 0x3C00BC0000003C00, 0xBC00000000003C00,
    0xBC00000000003C00, 0xBC00000000003C00, 0x0000000000003C00, 0x0000000000003C00, 0x0000000000003C00, 0x3C00000000003C00,
    0x3C00000000003C00, 0x3C00000000003C00, 0x3C00000000003C00, 0xBC003C0000003C00, 0xBC003C0000003C00, 0xBC003C0000003C00,
    0x00003C0000003C00, 0x00003C0000003C00, 0x00003C0000003C00, 0x3C003C0000003C00, 0x3C003C0000003C00, 0x3C003C0000003C00,
    0xBC00BC003C003C00, 0xBC00BC003C003C00, 0xBC00BC003C003C00, 0x0000BC003C003C00, 0x0000BC003C003C00, 0x0000BC003C003C00,
    0x3C00BC003C003C00, 0x3C00BC003C003C00, 0x3C00BC003C003C00, 0x3C00BC003C003C00, 0xBC0000003C003C00, 0xBC0000003C003C00,
    0xBC0000003C003C00, 0x000000003C003C00, 0x000000003C003C00, 0x000000003C003C00, 0x3C0000003C003C00, 0x3C0000003C003C00,
    0x3C0000003C003C00, 0xBC003C003C003C00, 0xBC003C003C003C00, 0xBC003C003C003C00, 0x00003C003C003C00, 0x00003C003C003C00,
    0x00003C003C003C00, 0x3C003C003C003C00, 0x3C003C003C003C00, 0x3C003C003C003C00,
};
static const constant ushort ink_t3_l1_c[256] = {
    0xBC00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00,
    0xBC00, 0x0000, 0x3C00, 0xBC00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00,
    0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00,
    0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0x3C00, 0xBC00, 0x0000, 0x3C00,
    0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0x3C00,
    0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00,
    0x0000, 0x3C00, 0xBC00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00,
    0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00,
    0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00,
    0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0x3C00, 0xBC00,
    0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000,
    0x3C00, 0xBC00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000,
    0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000,
    0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000,
    0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0x3C00, 0xBC00, 0x0000,
    0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00, 0xBC00, 0x0000, 0x3C00,
};
static const constant uint64_t ink_p5_l7_c[256] = {
    0x0000C000C000C000, 0x0000C000C000C000, 0x0000C000C000C000, 0x0000C000C000C000, 0x0000BC00C000C000, 0x0000BC00C000C000,
    0x00000000C000C000, 0x00000000C000C000, 0x00003C00C000C000, 0x00003C00C000C000, 0x00004000C000C000, 0x00004000C000C000,
    0x0000C000BC00C000, 0x0000C000BC00C000, 0x0000BC00BC00C000, 0x0000BC00BC00C000, 0x00000000BC00C000, 0x00000000BC00C000,
    0x00003C00BC00C000, 0x00003C00BC00C000, 0x00004000BC00C000, 0x00004000BC00C000, 0x0000C0000000C000, 0x0000C0000000C000,
    0x0000BC000000C000, 0x0000BC000000C000, 0x000000000000C000, 0x000000000000C000, 0x00003C000000C000, 0x00003C000000C000,
    0x000040000000C000, 0x000040000000C000, 0x0000C0003C00C000, 0x0000C0003C00C000, 0x0000BC003C00C000, 0x0000BC003C00C000,
    0x000000003C00C000, 0x000000003C00C000, 0x00003C003C00C000, 0x00003C003C00C000, 0x000040003C00C000, 0x000040003C00C000,
    0x0000C0004000C000, 0x0000C0004000C000, 0x0000BC004000C000, 0x0000BC004000C000, 0x000000004000C000, 0x000000004000C000,
    0x00003C004000C000, 0x00003C004000C000, 0x000040004000C000, 0x000040004000C000, 0x0000C000C000BC00, 0x0000C000C000BC00,
    0x0000BC00C000BC00, 0x0000BC00C000BC00, 0x00000000C000BC00, 0x00000000C000BC00, 0x00003C00C000BC00, 0x00003C00C000BC00,
    0x00004000C000BC00, 0x00004000C000BC00, 0x0000C000BC00BC00, 0x0000C000BC00BC00, 0x0000BC00BC00BC00, 0x0000BC00BC00BC00,
    0x00000000BC00BC00, 0x00000000BC00BC00, 0x00003C00BC00BC00, 0x00003C00BC00BC00, 0x00004000BC00BC00, 0x00004000BC00BC00,
    0x0000C0000000BC00, 0x0000C0000000BC00, 0x0000BC000000BC00, 0x0000BC000000BC00, 0x000000000000BC00, 0x000000000000BC00,
    0x00003C000000BC00, 0x00003C000000BC00, 0x000040000000BC00, 0x000040000000BC00, 0x0000C0003C00BC00, 0x0000C0003C00BC00,
    0x0000BC003C00BC00, 0x0000BC003C00BC00, 0x0000BC003C00BC00, 0x0000BC003C00BC00, 0x000000003C00BC00, 0x000000003C00BC00,
    0x00003C003C00BC00, 0x00003C003C00BC00, 0x000040003C00BC00, 0x000040003C00BC00, 0x0000C0004000BC00, 0x0000C0004000BC00,
    0x0000BC004000BC00, 0x0000BC004000BC00, 0x000000004000BC00, 0x000000004000BC00, 0x00003C004000BC00, 0x00003C004000BC00,
    0x000040004000BC00, 0x000040004000BC00, 0x0000C000C0000000, 0x0000C000C0000000, 0x0000BC00C0000000, 0x0000BC00C0000000,
    0x00000000C0000000, 0x00000000C0000000, 0x00003C00C0000000, 0x00003C00C0000000, 0x00004000C0000000, 0x00004000C0000000,
    0x0000C000BC000000, 0x0000C000BC000000, 0x0000BC00BC000000, 0x0000BC00BC000000, 0x00000000BC000000, 0x00000000BC000000,
    0x00003C00BC000000, 0x00003C00BC000000, 0x00004000BC000000, 0x00004000BC000000, 0x0000C00000000000, 0x0000C00000000000,
    0x0000BC0000000000, 0x0000BC0000000000, 0x0000000000000000, 0x0000000000000000, 0x00003C0000000000, 0x00003C0000000000,
    0x0000400000000000, 0x0000400000000000, 0x0000C0003C000000, 0x0000C0003C000000, 0x0000BC003C000000, 0x0000BC003C000000,
    0x000000003C000000, 0x000000003C000000, 0x00003C003C000000, 0x00003C003C000000, 0x000040003C000000, 0x000040003C000000,
    0x0000C00040000000, 0x0000C00040000000, 0x0000BC0040000000, 0x0000BC0040000000, 0x0000000040000000, 0x0000000040000000,
    0x00003C0040000000, 0x00003C0040000000, 0x0000400040000000, 0x0000400040000000, 0x0000C000C0003C00, 0x0000C000C0003C00,
    0x0000BC00C0003C00, 0x0000BC00C0003C00, 0x00000000C0003C00, 0x00000000C0003C00, 0x00003C00C0003C00, 0x00003C00C0003C00,
    0x00004000C0003C00, 0x00004000C0003C00, 0x0000C000BC003C00, 0x0000C000BC003C00, 0x0000BC00BC003C00, 0x0000BC00BC003C00,
    0x00000000BC003C00, 0x00000000BC003C00, 0x00003C00BC003C00, 0x00003C00BC003C00, 0x00003C00BC003C00, 0x00003C00BC003C00,
    0x00004000BC003C00, 0x00004000BC003C00, 0x0000C00000003C00, 0x0000C00000003C00, 0x0000BC0000003C00, 0x0000BC0000003C00,
    0x0000000000003C00, 0x0000000000003C00, 0x00003C0000003C00, 0x00003C0000003C00, 0x0000400000003C00, 0x0000400000003C00,
    0x0000C0003C003C00, 0x0000C0003C003C00, 0x0000BC003C003C00, 0x0000BC003C003C00, 0x000000003C003C00, 0x000000003C003C00,
    0x00003C003C003C00, 0x00003C003C003C00, 0x000040003C003C00, 0x000040003C003C00, 0x0000C00040003C00, 0x0000C00040003C00,
    0x0000BC0040003C00, 0x0000BC0040003C00, 0x0000000040003C00, 0x0000000040003C00, 0x00003C0040003C00, 0x00003C0040003C00,
    0x0000400040003C00, 0x0000400040003C00, 0x0000C000C0004000, 0x0000C000C0004000, 0x0000BC00C0004000, 0x0000BC00C0004000,
    0x00000000C0004000, 0x00000000C0004000, 0x00003C00C0004000, 0x00003C00C0004000, 0x00004000C0004000, 0x00004000C0004000,
    0x0000C000BC004000, 0x0000C000BC004000, 0x0000BC00BC004000, 0x0000BC00BC004000, 0x00000000BC004000, 0x00000000BC004000,
    0x00003C00BC004000, 0x00003C00BC004000, 0x00004000BC004000, 0x00004000BC004000, 0x0000C00000004000, 0x0000C00000004000,
    0x0000BC0000004000, 0x0000BC0000004000, 0x0000000000004000, 0x0000000000004000, 0x00003C0000004000, 0x00003C0000004000,
    0x0000400000004000, 0x0000400000004000, 0x0000C0003C004000, 0x0000C0003C004000, 0x0000BC003C004000, 0x0000BC003C004000,
    0x000000003C004000, 0x000000003C004000, 0x00003C003C004000, 0x00003C003C004000, 0x000040003C004000, 0x000040003C004000,
    0x0000C00040004000, 0x0000C00040004000, 0x0000BC0040004000, 0x0000BC0040004000, 0x0000000040004000, 0x0000000040004000,
    0x00003C0040004000, 0x00003C0040004000, 0x0000400040004000, 0x0000400040004000,
};
static const constant uint ink_p5_l5_c[32] = {
    0xC000C000, 0xC000C000, 0xBC00C000, 0x0000C000, 0x3C00C000, 0x3C00C000, 0x4000C000, 0xC000BC00,
    0xBC00BC00, 0x0000BC00, 0x0000BC00, 0x3C00BC00, 0x4000BC00, 0xC0000000, 0xC0000000, 0xBC000000,
    0x00000000, 0x3C000000, 0x40000000, 0x40000000, 0xC0003C00, 0xBC003C00, 0x00003C00, 0x00003C00,
    0x3C003C00, 0x40003C00, 0xC0004000, 0xBC004000, 0xBC004000, 0x00004000, 0x3C004000, 0x40004000,
};
// end generated tables

static inline void ink_t3_lut_init(threadgroup ink_l4_t * l4, threadgroup ink_l1_t * l1, ushort tid, ushort nth) {
    for (uint b = tid; b < 256; b += nth) {
        l4[b] = ink_l4_t(as_type<half4>(ink_t3_l4_c[b]));
        l1[b] = ink_l1_t(as_type<half>(ink_t3_l1_c[b]));
    }
}

static inline void ink_p5_lut_init(threadgroup ink_l4_t * l7, threadgroup ink_l2_t * l5, ushort tid, ushort nth) {
    for (uint b = tid; b < 256; b += nth) {
        l7[b] = ink_l4_t(as_type<half4>(ink_p5_l7_c[b]));
    }
    for (uint p = tid; p < 32; p += nth) {
        l5[p] = ink_l2_t(as_type<half2>(ink_p5_l5_c[p]));
    }
}

// Sum of code * y over one trit-plane chunk c (code = trit - 1). w = qs[4c..4c+3] as a little-endian word, x = qs[16+2c]
// | qs[17+2c] << 8, s = qh[c >> 1], p = 2 (c & 1); Y[i][k] is the src1 value of weight 32c + 4i + k. Weight 4i + k is
// digit i of w byte k (i <= 4), digit k of x0 (i = 5) / x1 (i = 6), and for i = 7: digit 4 of x0, of x1, digits p, p+1
// of s. 13 table reads and 8 float4 fma, no src1 preprocessing.
static inline float ink_t3_plane_dot_lut(uint w, uint x, uint s, uint p,
        threadgroup const ink_l4_t * l4, threadgroup const ink_l1_t * l1, thread const float4 * Y) {
    const ink_l4_t a0 = l4[ w        & 0xFFu];
    const ink_l4_t a1 = l4[(w >>  8) & 0xFFu];
    const ink_l4_t a2 = l4[(w >> 16) & 0xFFu];
    const ink_l4_t a3 = l4[ w >> 24         ];
    const ink_l4_t b0 = l4[ x        & 0xFFu];
    const ink_l4_t b1 = l4[ x >>  8         ];

    // digits p, p + 1 of s: elements 4 s + p, 4 s + p + 1 of l4 (p even, so one aligned pair)
    const ink_l2_t sp = ((threadgroup const ink_l2_t *) l4)[2*s + (p >> 1)];

    float4 acc = Y[0]*float4(float(a0[0]), float(a1[0]), float(a2[0]), float(a3[0]));
    acc += Y[1]*float4(float(a0[1]), float(a1[1]), float(a2[1]), float(a3[1]));
    acc += Y[2]*float4(float(a0[2]), float(a1[2]), float(a2[2]), float(a3[2]));
    acc += Y[3]*float4(float(a0[3]), float(a1[3]), float(a2[3]), float(a3[3]));
    acc += Y[4]*float4(float(l1[w & 0xFFu]), float(l1[(w >> 8) & 0xFFu]), float(l1[(w >> 16) & 0xFFu]), float(l1[w >> 24]));
    acc += Y[5]*float4(b0);
    acc += Y[6]*float4(b1);
    acc += Y[7]*float4(float(l1[x & 0xFFu]), float(l1[x >> 8]), float(sp[0]), float(sp[1]));

    return (acc[0] + acc[1]) + (acc[2] + acc[3]);
}

// Sum of code * y over one P5_1 chunk (code = u - 2). a = word A (qs[8c..8c+3]), b = word B (qs[8c+4..8c+7]), h = the
// chunk's 12 H bits; byte j of A holds u at weights j, 4+j, 8+j, of B at 12+j, 16+j, 20+j; P_j = (A_j & 1) |
// (B_j & 1) << 1 | (H bits 3j..3j+2) << 2 holds weights 24+j, 28+j. 12 table reads and 8 float4 fma.
static inline float ink_p5_chunk_dot_lut(uint a, uint b, uint h,
        threadgroup const ink_l4_t * l7, threadgroup const ink_l2_t * l5, thread const float4 * Y) {
    const ink_l4_t A0 = l7[ a        & 0xFFu];
    const ink_l4_t A1 = l7[(a >>  8) & 0xFFu];
    const ink_l4_t A2 = l7[(a >> 16) & 0xFFu];
    const ink_l4_t A3 = l7[ a >> 24         ];
    const ink_l4_t B0 = l7[ b        & 0xFFu];
    const ink_l4_t B1 = l7[(b >>  8) & 0xFFu];
    const ink_l4_t B2 = l7[(b >> 16) & 0xFFu];
    const ink_l4_t B3 = l7[ b >> 24         ];

    // the 3-bit groups of h into bytes 0..3, then P_j (0..31) in byte j, as e928b11b9
    const uint hw = (h & 0x7u) | ((h & 0x38u) << 5) | ((h & 0x1C0u) << 10) | ((h & 0xE00u) << 15);
    const uint pw = (a & 0x01010101u) | ((b & 0x01010101u) << 1) | (hw << 2);

    const ink_l2_t P0 = l5[ pw        & 0xFFu];
    const ink_l2_t P1 = l5[(pw >>  8) & 0xFFu];
    const ink_l2_t P2 = l5[(pw >> 16) & 0xFFu];
    const ink_l2_t P3 = l5[ pw >> 24         ];

    float4 acc = Y[0]*float4(float(A0[0]), float(A1[0]), float(A2[0]), float(A3[0]));
    acc += Y[1]*float4(float(A0[1]), float(A1[1]), float(A2[1]), float(A3[1]));
    acc += Y[2]*float4(float(A0[2]), float(A1[2]), float(A2[2]), float(A3[2]));
    acc += Y[3]*float4(float(B0[0]), float(B1[0]), float(B2[0]), float(B3[0]));
    acc += Y[4]*float4(float(B0[1]), float(B1[1]), float(B2[1]), float(B3[1]));
    acc += Y[5]*float4(float(B0[2]), float(B1[2]), float(B2[2]), float(B3[2]));
    acc += Y[6]*float4(float(P0[0]), float(P1[0]), float(P2[0]), float(P3[0]));
    acc += Y[7]*float4(float(P0[1]), float(P1[1]), float(P2[1]), float(P3[1]));

    return (acc[0] + acc[1]) + (acc[2] + acc[3]);
}
#endif // INK_MV_LUT

// ---------------------------------------------------------------- row / store indexing
// Shared by the kernel wrappers and test_ink_mv.cpp's launch emulation. A simdgroup's lanes form 32/NQ row groups of
// NQ lanes; group g of simdgroup sgitg of threadgroup tgx takes NRG rows from the returned first row; lane il = tiisg % NQ
// of the group is its lane within the group, and the group's lane 0 stores (rows below ne01 only).
template<int NQ, int NRG>
static inline int ink_mv_first_row(int tgx, int nsg, int sgitg, int tiisg) {
    return (tgx*nsg + sgitg)*((N_SIMDWIDTH/NQ)*NRG) + (tiisg/NQ)*NRG;
}

template<int NQ>
static inline bool ink_mv_lane_stores(int tiisg, int row, int ne01) {
    return tiisg % NQ == 0 && row < ne01;
}

// ---------------------------------------------------------------- per-lane loops
// One lane's share of rows first_row .. first_row + NRG - 1 of one src0 matrix (x0: its row 0; y: the src1 row).
// il = lane within its row group (0..NQ-1): chunk il % 4 of blocks il/4, il/4 + NQ/4, ... Rows past ne01 read row
// ne01 - 1 (their sums are not written). sumf[r] receives the lane's part of row first_row + r.

template<int NQ, int NRG>
static inline void ink_mv_lane_t3_1(device const char * x0, device const float * y, uint64_t nb01, int ne00, int ne01,
        int first_row, ushort il, threadgroup const ink_l4_t * l4, threadgroup const ink_l1_t * l1, thread float * sumf) {
    const int   nb  = ne00/QK_T3_1;
    const short c   = il % 4;
    const short ib0 = il / 4;

    device const block_t3_1 * ax[NRG];
    FOR_UNROLL (short r = 0; r < NRG; ++r) {
        ax[r]   = (device const block_t3_1 *) (x0 + (uint64_t) min(first_row + r, ne01 - 1)*nb01);
        sumf[r] = 0.0f;
    }

#if INK_MV_LUT
    const uint  p  = 2*(c & 1);
#else
    const float es = (c & 1) ? 9.0f/256.0f : 1.0f/256.0f;
#endif

    device const float4 * yb = (device const float4 *) (y + ib0*QK_T3_1 + 32*c);

    for (int ib = ib0; ib < nb; ib += NQ/4) {
        float4 Y[8];
        FOR_UNROLL (short i = 0; i < 8; ++i) {
            Y[i] = yb[i];
        }
#if !INK_MV_LUT
        float4 sy = float4(0.0f);
        FOR_UNROLL (short i = 0; i < 8; ++i) {
            sy += Y[i];
        }
        const float sumy = (sy[0] + sy[1]) + (sy[2] + sy[3]);
        const mv_t3_1_coef cf = mv_t3_1_coef_init(Y);
#endif
        FOR_UNROLL (short r = 0; r < NRG; ++r) {
            device const block_t3_1 & xb = ax[r][ib];

            // 28-byte blocks: 4-byte aligned when the tensor data and nb01 are
            const uint w = *((device const uint   *) (xb.qs + 4*c));
            const uint x = *((device const ushort *) (xb.qs + 16 + 2*c));
            const uint s = xb.qh[c >> 1];
#if INK_MV_LUT
            sumf[r] += float(xb.d)*ink_t3_plane_dot_lut(w, x, s, p, l4, l1, Y);
#else
            sumf[r] += float(xb.d)*(mv_t3_1_plane_dot(as_type<uchar4>(w), as_type<uchar2>(ushort(x)), uchar(s), es, cf) - sumy);
#endif
        }

        yb += QK_T3_1*(NQ/4)/4;
    }
}

template<int NQ, int NRG>
static inline void ink_mv_lane_u9_1(device const char * x0, device const float * y, uint64_t nb01, int ne00, int ne01,
        int first_row, ushort il, threadgroup const ink_l4_t * l4, threadgroup const ink_l1_t * l1, thread float * sumf) {
    const int   nb  = ne00/QK_U9_1;
    const short c   = il % 4;
    const short ib0 = il / 4;

    device const block_u9_1 * ax[NRG];
    FOR_UNROLL (short r = 0; r < NRG; ++r) {
        ax[r]   = (device const block_u9_1 *) (x0 + (uint64_t) min(first_row + r, ne01 - 1)*nb01);
        sumf[r] = 0.0f;
    }

#if INK_MV_LUT
    const uint  p  = 2*(c & 1);
#else
    const float es = (c & 1) ? 9.0f/256.0f : 1.0f/256.0f;
#endif

    device const float4 * yb = (device const float4 *) (y + ib0*QK_U9_1 + 32*c);

    for (int ib = ib0; ib < nb; ib += NQ/4) {
        float4 Y[8];
        FOR_UNROLL (short i = 0; i < 8; ++i) {
            Y[i] = yb[i];
        }
#if !INK_MV_LUT
        float4 sy = float4(0.0f);
        FOR_UNROLL (short i = 0; i < 8; ++i) {
            sy += Y[i];
        }
        const float sumy = (sy[0] + sy[1]) + (sy[2] + sy[3]);
        const mv_t3_1_coef cf = mv_t3_1_coef_init(Y);
#endif
        FOR_UNROLL (short r = 0; r < NRG; ++r) {
            device const block_u9_1 & xb = ax[r][ib];

            // 54-byte blocks are only 2-byte aligned: 16-bit reads
            device const ushort * pwa = (device const ushort *) (xb.qsa + 4*c);
            device const ushort * pwb = (device const ushort *) (xb.qsb + 4*c);

            const uint wa = uint(pwa[0]) | (uint(pwa[1]) << 16);
            const uint wb = uint(pwb[0]) | (uint(pwb[1]) << 16);
            const uint xa = *((device const ushort *) (xb.qsa + 16 + 2*c));
            const uint xc = *((device const ushort *) (xb.qsb + 16 + 2*c));
#if INK_MV_LUT
            const float sa = ink_t3_plane_dot_lut(wa, xa, xb.qha[c >> 1], p, l4, l1, Y);
            const float sb = ink_t3_plane_dot_lut(wb, xc, xb.qhb[c >> 1], p, l4, l1, Y);

            // code = 3 a + b with a, b the signed trits of the planes
            sumf[r] += float(xb.d)*(3.0f*sa + sb);
#else
            const float sa = mv_t3_1_plane_dot(as_type<uchar4>(wa), as_type<uchar2>(ushort(xa)), xb.qha[c >> 1], es, cf);
            const float sb = mv_t3_1_plane_dot(as_type<uchar4>(wb), as_type<uchar2>(ushort(xc)), xb.qhb[c >> 1], es, cf);

            sumf[r] += float(xb.d)*((3.0f*sa + sb) - 4.0f*sumy);
#endif
        }

        yb += QK_U9_1*(NQ/4)/4;
    }
}

template<int NQ, int NRG>
static inline void ink_mv_lane_p5_1(device const char * x0, device const float * y, uint64_t nb01, int ne00, int ne01,
        int first_row, ushort il, threadgroup const ink_l4_t * l7, threadgroup const ink_l2_t * l5, thread float * sumf) {
    const int   nb  = ne00/QK_P5_1;
    const short c   = il % 4;
    const short ib0 = il / 4;

    device const block_p5_1 * ax[NRG];
    FOR_UNROLL (short r = 0; r < NRG; ++r) {
        ax[r]   = (device const block_p5_1 *) (x0 + (uint64_t) min(first_row + r, ne01 - 1)*nb01);
        sumf[r] = 0.0f;
    }

    // H bit 12c is bit 4 (c & 1) of byte 32 + 3c/2
    const short hb = 32 + ((3*c) >> 1);
    const short hs = 4*(c & 1);

    device const float4 * yb = (device const float4 *) (y + ib0*QK_P5_1 + 32*c);

    for (int ib = ib0; ib < nb; ib += NQ/4) {
        float4 Y[8];
        FOR_UNROLL (short i = 0; i < 8; ++i) {
            Y[i] = yb[i];
        }
#if !INK_MV_LUT
        float4 sy = float4(0.0f);
        FOR_UNROLL (short i = 0; i < 8; ++i) {
            sy += Y[i];
        }
        const float sumy = (sy[0] + sy[1]) + (sy[2] + sy[3]);
        const mv_p5_1_coef cf = mv_p5_1_coef_init(Y);
#endif
        FOR_UNROLL (short r = 0; r < NRG; ++r) {
            device const block_p5_1 & xb = ax[r][ib];

            // 40-byte blocks with the words first: 4-byte aligned when the tensor data and nb01 are
            device const uint * q = (device const uint *) (xb.qs + 8*c);

            const uint a = q[0];
            const uint b = q[1];
            const uint h = ((uint(xb.qs[hb]) | (uint(xb.qs[hb + 1]) << 8)) >> hs) & 0xFFFu;
#if INK_MV_LUT
            sumf[r] += float(xb.d)*ink_p5_chunk_dot_lut(a, b, h, l7, l5, Y);
#else
            sumf[r] += float(xb.d)*(mv_p5_1_chunk_dot(a, b, h, cf) - 2.0f*sumy);
#endif
        }

        yb += QK_P5_1*(NQ/4)/4;
    }
}
// --------------------------------------------------------------------------------------------- end ink_mv_shared.h

// ---------------------------------------------------------------- kernels (Metal only; the per-lane part is above)
#if INK_MV_LUT
// The tables' threadgroup sizes the host allocates (ggml-metal-impl.h) must cover what the kernels index
static_assert(INK_T3_LUT_BYTES <= INK_MV_SMEM_T3, "INK_MV_SMEM_T3 too small");
static_assert(INK_P5_LUT_BYTES <= INK_MV_SMEM_P5, "INK_MV_SMEM_P5 too small");

// every thread of the threadgroup copies its share of the tables, then all wait
#define INK_MV_TABLES(INITFN, lt1, lt2, tid, nth) \
    INITFN(lt1, lt2, tid, nth); threadgroup_barrier(mem_flags::mem_threadgroup)
#else
#define INK_MV_TABLES(INITFN, lt1, lt2, tid, nth) (void) 0
#endif

// The NQ lanes of each row group add their parts (xor butterfly; every lane takes part) and the group's lane 0 writes
// the rows below ne01.
template<int NQ, int NRG>
static inline void ink_mv_store(thread const float * sumf, device float * dst_f32, int first_row, int ne01, ushort tiisg) {
    FOR_UNROLL (short r = 0; r < NRG; ++r) {
        float tot = sumf[r];
        FOR_UNROLL (short m = 1; m < NQ; m *= 2) {
            tot += simd_shuffle_xor(tot, (ushort) m);
        }
        if (ink_mv_lane_stores<NQ>(tiisg, first_row + r, ne01)) {
            dst_f32[first_row + r] = tot;
        }
    }
}

// Rows per simdgroup = (N_SIMDWIDTH/NQ)*NRG (the host's nr0), per threadgroup that times NSG.
#define INK_MV_KERNEL(TN, LANEFN, LT2, INITFN)                                                                          \
template<int NQ, int NRG, typename args_t>                                                                              \
void kernel_mul_mv_##TN##_f32_impl(                                                                                     \
        args_t args,                                                                                                    \
        device const char * src0,                                                                                       \
        device const char * src1,                                                                                       \
        device       char * dst,                                                                                        \
        threadgroup  char * shmem,                                                                                      \
        uint3  tgpig,                                                                                                   \
        ushort tiisg,                                                                                                   \
        ushort sgitg) {                                                                                                 \
    const short NSG = FC_mul_mv_nsg;                                                                                    \
                                                                                                                        \
    const int r1 = tgpig.y;                                                                                             \
    const int im = tgpig.z;                                                                                             \
                                                                                                                        \
    const uint i12 = im%FC_mul_mv_ne12;                                                                                 \
    const uint i13 = im/FC_mul_mv_ne12;                                                                                 \
                                                                                                                        \
    const uint64_t offset0 = (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;                               \
    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;                                          \
                                                                                                                        \
    threadgroup ink_l4_t * lt1 = (threadgroup ink_l4_t *) shmem;                                                        \
    threadgroup LT2      * lt2 = (threadgroup LT2      *) (lt1 + 256);                                                  \
    INK_MV_TABLES(INITFN, lt1, lt2, (ushort) (N_SIMDWIDTH*sgitg + tiisg), (ushort) (N_SIMDWIDTH*NSG));                \
                                                                                                                        \
    const int first_row = ink_mv_first_row<NQ, NRG>((int) tgpig.x, NSG, sgitg, tiisg);                                  \
                                                                                                                        \
    float sumf[NRG];                                                                                                    \
    LANEFN<NQ, NRG>(src0 + offset0, (device const float *) (src1 + offset1), args.nb01, args.ne00, args.ne01,           \
            first_row, (ushort) (tiisg%NQ), lt1, lt2, sumf);                                                            \
                                                                                                                        \
    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;             \
    ink_mv_store<NQ, NRG>(sumf, dst_f32, first_row, args.ne01, tiisg);                                                  \
}                                                                                                                       \
                                                                                                                        \
[[host_name("kernel_mul_mv_" #TN "_f32")]]                                                                              \
kernel void kernel_mul_mv_##TN##_f32(                                                                                   \
        constant ggml_metal_kargs_mul_mv & args,                                                                        \
        device const char * src0,                                                                                       \
        device const char * src1,                                                                                       \
        device       char * dst,                                                                                        \
        threadgroup  char * shmem [[threadgroup(0)]],                                                                   \
        uint3  tgpig[[threadgroup_position_in_grid]],                                                                   \
        ushort tiisg[[thread_index_in_simdgroup]],                                                                      \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {                                                               \
    kernel_mul_mv_##TN##_f32_impl<N_NQ_##TN, N_RG_##TN, constant ggml_metal_kargs_mul_mv &>(                            \
            args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);                                                         \
}

INK_MV_KERNEL(t3_1, ink_mv_lane_t3_1, ink_l1_t, ink_t3_lut_init)
INK_MV_KERNEL(u9_1, ink_mv_lane_u9_1, ink_l1_t, ink_t3_lut_init)
INK_MV_KERNEL(p5_1, ink_mv_lane_p5_1, ink_l2_t, ink_p5_lut_init)


#undef INK_MV_KERNEL
#undef INK_MV_TABLES

// GGML_METAL_INK_MV=0: the T3_1 / P5_1 / U9_1 mat-vec kernels of e3dfe0774 (e928b11b9 + 92561fc05), kept verbatim
// under the names kernel_mul_mv0_* / kernel_mul_mv_id0_* (identifiers renamed mv0_*, N_R0_*_V0), selected by the host
// when the environment variable is 0
// (v0) T3_1 (63), P5_1 (64), U9_1 (65): fork types of 128 weights a block, layouts in ggml-common.h and dequantize.h.
//
// As in the TQ2_0 kernel above, the digits are taken apart with float floors whose coefficients come from src1 alone
// and are hoisted out of the row loop. A byte b that packs n base-m digits (digit 0 most significant, the CPU's
// ((b m^j) & 255) m >> 8) has digit_j = floor(b m^(j+1) / 256) - m floor(b m^j / 256), so with F_k = floor(b m^k / 256)
// (F_0 = 0 for b < 256)
//   sum_j digit_j y_j = sum_{k = 1..n} F_k (y_{k-1} - m y_k),   y_n = 0.
// Every b m^k is an integer below 2^24 over a power of two, so each F_k is exact in float; per row and weight the dot
// costs one multiply, one floor and one fma. A lane takes one 32-weight chunk c (lane % 4) of a block, the unit each
// layout decodes on its own, so a simdgroup covers 8 blocks a pass. Y[i][k] below is the src1 value of weight
// 32 c + 4 i + k of the chunk.

// src1 coefficients of one T3_1 trit plane chunk (T3_1 itself and each U9_1 plane share them). With w_k = qs[4c + k],
// x0 = qs[16 + 2c], x1 = qs[17 + 2c], s = qh[c >> 1]:
//   w[k - 1]: F_k of w_0..w_3 (lanes), digit i of w_k at weight 4i + k (i = 0..4)
//   x[k - 1]: F_k of x0, x1 (lanes), digit j < 4 at weight 20 + j (x0) / 24 + j (x1), digit 4 at weight 28 / 29
//   s:        F_p, F_p+1, F_p+2 of s for its digits p = 2 (c & 1), p + 1 at weights 30, 31
struct mv0_t3_1_coef {
    float4 w[5];
    float2 x[5];
    float3 s;
};

inline mv0_t3_1_coef mv0_t3_1_coef_init(thread const float4 * Y) {
    mv0_t3_1_coef cf;

    FOR_UNROLL (short k = 0; k < 4; ++k) {
        cf.w[k] = Y[k] - 3.0f*Y[k + 1];
    }
    cf.w[4] = Y[4];

    float2 X[5];
    FOR_UNROLL (short j = 0; j < 4; ++j) {
        X[j] = float2(Y[5][j], Y[6][j]);
    }
    X[4] = float2(Y[7][0], Y[7][1]);

    FOR_UNROLL (short k = 0; k < 4; ++k) {
        cf.x[k] = X[k] - 3.0f*X[k + 1];
    }
    cf.x[4] = X[4];

    // t_p y30 + t_(p+1) y31 with t_j = F_(j+1) - 3 F_j
    cf.s = float3(-3.0f*Y[7][2], Y[7][2] - 3.0f*Y[7][3], Y[7][3]);

    return cf;
}

// sum of trit (0..2) times y over one plane chunk; es = 3^p / 256
inline float mv0_t3_1_plane_dot(uchar4 w, uchar2 x, uchar s, float es, thread const mv0_t3_1_coef & cf) {
    const float4 fw = float4(w);
    const float2 fx = float2(x);

    float sum = 0.0f;

    sum += dot(floor(fw*(  3.0f/256.0f)), cf.w[0]);
    sum += dot(floor(fw*(  9.0f/256.0f)), cf.w[1]);
    sum += dot(floor(fw*( 27.0f/256.0f)), cf.w[2]);
    sum += dot(floor(fw*( 81.0f/256.0f)), cf.w[3]);
    sum += dot(floor(fw*(243.0f/256.0f)), cf.w[4]);

    sum += dot(floor(fx*(  3.0f/256.0f)), cf.x[0]);
    sum += dot(floor(fx*(  9.0f/256.0f)), cf.x[1]);
    sum += dot(floor(fx*( 27.0f/256.0f)), cf.x[2]);
    sum += dot(floor(fx*( 81.0f/256.0f)), cf.x[3]);
    sum += dot(floor(fx*(243.0f/256.0f)), cf.x[4]);

    sum += dot(floor((float(s)*es)*float3(1.0f, 3.0f, 9.0f)), cf.s);

    return sum;
}

template<int nr0, typename args_t>
void kernel_mul_mv0_t3_1_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_T3_1;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    // rows past the end read the last row; their sums are not written
    device const block_t3_1 * ax[nr0];
    for (int row = 0; row < nr0; ++row) {
        const uint64_t offset0 = (uint64_t) min(first_row + row, args.ne01 - 1)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        ax[row] = (device const block_t3_1 *) ((device char *) src0 + offset0);
    }

    float sumf[nr0] = {0.f};

    const short ix = tiisg/4; // block of the pass
    const short c  = tiisg%4; // chunk of the block

    const float es = (c & 1) ? 9.0f/256.0f : 1.0f/256.0f;

    device const float4 * yb = (device const float4 *) (y + ix*QK_T3_1 + 32*c);

    for (int ib = ix; ib < nb; ib += N_SIMDWIDTH/4) {
        float4 Y[8];
        float4 sy = float4(0.0f);
        FOR_UNROLL (short i = 0; i < 8; ++i) {
            Y[i] = yb[i];
            sy  += Y[i];
        }
        const float sumy = (sy[0] + sy[1]) + (sy[2] + sy[3]);

        const mv0_t3_1_coef cf = mv0_t3_1_coef_init(Y);

        FOR_UNROLL (short row = 0; row < nr0; ++row) {
            device const block_t3_1 & xb = ax[row][ib];

            // blocks are 28 bytes, so 4-byte aligned
            const uchar4 w = *((device const uchar4 *) (xb.qs + 4*c));
            const uchar2 x = *((device const uchar2 *) (xb.qs + 16 + 2*c));

            sumf[row] += float(xb.d)*(mv0_t3_1_plane_dot(w, x, xb.qh[c >> 1], es, cf) - sumy);
        }

        yb += QK_T3_1*(N_SIMDWIDTH/4)/4;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv0_t3_1_f32")]]
kernel void kernel_mul_mv0_t3_1_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv0_t3_1_f32_impl<N_R0_T3_1_V0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

// U9_1: two T3_1 planes sharing d and the src1 coefficients, code = 3 ta + tb - 4 for trits ta, tb in 0..2
template<int nr0, typename args_t>
void kernel_mul_mv0_u9_1_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_U9_1;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    // rows past the end read the last row; their sums are not written
    device const block_u9_1 * ax[nr0];
    for (int row = 0; row < nr0; ++row) {
        const uint64_t offset0 = (uint64_t) min(first_row + row, args.ne01 - 1)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        ax[row] = (device const block_u9_1 *) ((device char *) src0 + offset0);
    }

    float sumf[nr0] = {0.f};

    const short ix = tiisg/4; // block of the pass
    const short c  = tiisg%4; // chunk of the block

    const float es = (c & 1) ? 9.0f/256.0f : 1.0f/256.0f;

    device const float4 * yb = (device const float4 *) (y + ix*QK_U9_1 + 32*c);

    for (int ib = ix; ib < nb; ib += N_SIMDWIDTH/4) {
        float4 Y[8];
        float4 sy = float4(0.0f);
        FOR_UNROLL (short i = 0; i < 8; ++i) {
            Y[i] = yb[i];
            sy  += Y[i];
        }
        const float sumy = (sy[0] + sy[1]) + (sy[2] + sy[3]);

        const mv0_t3_1_coef cf = mv0_t3_1_coef_init(Y);

        FOR_UNROLL (short row = 0; row < nr0; ++row) {
            device const block_u9_1 & xb = ax[row][ib];

            // blocks are 54 bytes, so only 2-byte aligned: the 4-byte groups are read as two halves
            device const ushort * pwa = (device const ushort *) (xb.qsa + 4*c);
            device const ushort * pwb = (device const ushort *) (xb.qsb + 4*c);

            const uchar4 wa = as_type<uchar4>(ushort2(pwa[0], pwa[1]));
            const uchar4 wb = as_type<uchar4>(ushort2(pwb[0], pwb[1]));
            const uchar2 xa = as_type<uchar2>(*((device const ushort *) (xb.qsa + 16 + 2*c)));
            const uchar2 xc = as_type<uchar2>(*((device const ushort *) (xb.qsb + 16 + 2*c)));

            const float sa = mv0_t3_1_plane_dot(wa, xa, xb.qha[c >> 1], es, cf);
            const float sb = mv0_t3_1_plane_dot(wb, xc, xb.qhb[c >> 1], es, cf);

            sumf[row] += float(xb.d)*((3.0f*sa + sb) - 4.0f*sumy);
        }

        yb += QK_U9_1*(N_SIMDWIDTH/4)/4;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv0_u9_1_f32")]]
kernel void kernel_mul_mv0_u9_1_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv0_u9_1_f32_impl<N_R0_U9_1_V0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

// P5_1: chunk c has words A = qs[8c .. 8c + 3] and B = qs[8c + 4 .. 8c + 7] and the 12 bits H = bits 12c .. 12c + 11 of
// qs[32 .. 37]. With u = code + 2 (0..4) and lanes j = 0..3: the 7-bit fraction A_j >> 1 holds u at weights j, 4 + j,
// 8 + j (base 5, F_k = floor((A_j >> 1) 5^k / 128)), B_j >> 1 those at 12 + j, 16 + j, 20 + j, and the 5-bit
// P_j = (A_j & 1) | (B_j & 1) << 1 | (H bits 3j .. 3j + 2) << 2 those at 24 + j, 28 + j (F_k = floor(P_j 5^k / 32)).
template<int nr0, typename args_t>
void kernel_mul_mv0_p5_1_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_P5_1;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    // rows past the end read the last row; their sums are not written
    device const block_p5_1 * ax[nr0];
    for (int row = 0; row < nr0; ++row) {
        const uint64_t offset0 = (uint64_t) min(first_row + row, args.ne01 - 1)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        ax[row] = (device const block_p5_1 *) ((device char *) src0 + offset0);
    }

    float sumf[nr0] = {0.f};

    const short ix = tiisg/4; // block of the pass
    const short c  = tiisg%4; // chunk of the block

    // H bit 12c is bit 4 (c & 1) of byte 32 + 3c/2
    const short hb = 32 + ((3*c) >> 1);
    const short hs = 4*(c & 1);

    device const float4 * yb = (device const float4 *) (y + ix*QK_P5_1 + 32*c);

    for (int ib = ix; ib < nb; ib += N_SIMDWIDTH/4) {
        float4 Y[8];
        float4 sy = float4(0.0f);
        FOR_UNROLL (short i = 0; i < 8; ++i) {
            Y[i] = yb[i];
            sy  += Y[i];
        }
        const float sumy = (sy[0] + sy[1]) + (sy[2] + sy[3]);

        // F_k (y_(k-1) - 5 y_k) for the three digit rows of A, of B, and the two of the pairs
        const float4 ca0 = Y[0] - 5.0f*Y[1];
        const float4 ca1 = Y[1] - 5.0f*Y[2];
        const float4 ca2 = Y[2];
        const float4 cb0 = Y[3] - 5.0f*Y[4];
        const float4 cb1 = Y[4] - 5.0f*Y[5];
        const float4 cb2 = Y[5];
        const float4 cp0 = Y[6] - 5.0f*Y[7];
        const float4 cp1 = Y[7];

        FOR_UNROLL (short row = 0; row < nr0; ++row) {
            device const block_p5_1 & xb = ax[row][ib];

            // blocks are 40 bytes with the words first, so 4-byte aligned
            device const uint * q = (device const uint *) (xb.qs + 8*c);

            const uint a = q[0];
            const uint b = q[1];
            const uint h = ((uint(xb.qs[hb]) | (uint(xb.qs[hb + 1]) << 8)) >> hs) & 0xFFFu;

            // the 3-bit groups of h into bytes 0..3, then P_j in byte j
            const uint hw = (h & 0x7u) | ((h & 0x38u) << 5) | ((h & 0x1C0u) << 10) | ((h & 0xE00u) << 15);
            const uint pw = (a & 0x01010101u) | ((b & 0x01010101u) << 1) | (hw << 2);

            const float4 fa = float4(as_type<uchar4>((a >> 1) & 0x7F7F7F7Fu));
            const float4 fb = float4(as_type<uchar4>((b >> 1) & 0x7F7F7F7Fu));
            const float4 fp = float4(as_type<uchar4>(pw));

            float sum = 0.0f;

            sum += dot(floor(fa*(  5.0f/128.0f)), ca0);
            sum += dot(floor(fa*( 25.0f/128.0f)), ca1);
            sum += dot(floor(fa*(125.0f/128.0f)), ca2);

            sum += dot(floor(fb*(  5.0f/128.0f)), cb0);
            sum += dot(floor(fb*( 25.0f/128.0f)), cb1);
            sum += dot(floor(fb*(125.0f/128.0f)), cb2);

            sum += dot(floor(fp*(  5.0f/ 32.0f)), cp0);
            sum += dot(floor(fp*( 25.0f/ 32.0f)), cp1);

            sumf[row] += float(xb.d)*(sum - 2.0f*sumy);
        }

        yb += QK_P5_1*(N_SIMDWIDTH/4)/4;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv0_p5_1_f32")]]
kernel void kernel_mul_mv0_p5_1_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv0_p5_1_f32_impl<N_R0_P5_1_V0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

//
// matrix-vector multiplication
//

typedef void (kernel_mul_mv_disp_t)(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg);

typedef void (kernel_mul_mv2_disp_t)(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg);

template<kernel_mul_mv_disp_t disp_fn>
void mmv_fn(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiitg,
        ushort tiisg,
        ushort sgitg) {
    disp_fn(args, src0, src1, dst, tgpig, tiisg);
}

template<kernel_mul_mv2_disp_t disp_fn>
void mmv_fn(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiitg,
        ushort tiisg,
        ushort sgitg) {
    disp_fn(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(mmv_fn<kernel_mul_mv_t_t_disp<half, half, ggml_metal_kargs_mul_mv>>) mul_mv_disp_fn_t;

template<mul_mv_disp_fn_t disp_fn>
kernel void kernel_mul_mv_id(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const int iid1 = tgpig.z/args.nei0;
    const int idx  = tgpig.z%args.nei0;

    tgpig.z = 0;

    const int32_t i02 = ((device const int32_t *) (ids + iid1*args.nbi1))[idx];

    const int64_t i11 = idx % args.ne11;
    const int64_t i12 = iid1;

    const int64_t i1 = idx;
    const int64_t i2 = i12;

    device char * dst_cur = dst + (i1*args.ne0 + i2*args.ne1*args.ne0)*sizeof(float);

    // every id < 0 skips the slot, as -1 does (the CPU's rule)
    if (i02 < 0) {
        device float * dst_f32 = (device float *) dst_cur;
        const ushort nth = ntg.x*ntg.y*ntg.z;
        for (int i0 = tiitg; i0 < args.ne0; i0 += nth) {
            dst_f32[i0] = 0.0f;
        }
        return;
    }

    device const char * src0_cur = src0s + i02*args.nb02;
    device const char * src1_cur = src1  + i11*args.nb11 + i12*args.nb12;

    ggml_metal_kargs_mul_mv args0 = {
        /*.ne00 =*/ args.ne00,
        /*.ne01 =*/ args.ne01,
        /*.ne02 =*/ 1, // args.ne02,
        /*.nb00 =*/ args.nb00,
        /*.nb01 =*/ args.nb01,
        /*.nb02 =*/ args.nb02,
        /*.nb03 =*/ args.nb02, // args.ne02 == 1
        /*.ne10 =*/ args.ne10,
        /*.ne11 =*/ 1, // args.ne11,
        /*.ne12 =*/ 1, // args.ne12,
        /*.nb10 =*/ args.nb10,
        /*.nb11 =*/ args.nb11,
        /*.nb12 =*/ args.nb12,
        /*.nb13 =*/ args.nb12, // ne12 == 1
        /*.ne0  =*/ args.ne0,
        /*.ne1  =*/ 1, // args.ne1,
        /*.nr0  =*/ args.nr0,
        /*.r2   =*/ 1,
        /*.r3   =*/ 1,
    };

    disp_fn(
        args0,
        /* src0 */ src0_cur,
        /* src1 */ src1_cur,
        /* dst  */ dst_cur,
        shmem,
        tgpig,
        tiitg,
        tiisg,
        sgitg);
}

typedef decltype(kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<float, float>>>) kernel_mul_mv_id_t;

// kernel_mul_mv_id for a few tokens with experts read once: the tokens of a small batch (a verify step) often pick the
// same expert, and kernel_mul_mv_id reads the expert's rows again for every (slot, token) pair. Here the threadgroup of
// the first pair (grid z order) naming an expert computes every pair naming it, one after the other, with the same
// single-pair code, so the expert's rows come from memory once and from the cache after; the other pairs' threadgroups
// return. Each (row, slot, token) is the arithmetic of kernel_mul_mv_id.
template<mul_mv_disp_fn_t disp_fn>
void kernel_mul_mv_id_pair(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        int q,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiitg,
        ushort tiisg,
        ushort sgitg,
        int32_t i02) {
    const int iid1 = q/args.nei0;
    const int idx  = q%args.nei0;

    const int64_t i11 = idx % args.ne11;
    const int64_t i12 = iid1;

    device char * dst_cur = dst + (idx*args.ne0 + i12*args.ne1*args.ne0)*sizeof(float);

    device const char * src0_cur = src0s + i02*args.nb02;
    device const char * src1_cur = src1  + i11*args.nb11 + i12*args.nb12;

    ggml_metal_kargs_mul_mv args0 = {
        /*.ne00 =*/ args.ne00,
        /*.ne01 =*/ args.ne01,
        /*.ne02 =*/ 1,
        /*.nb00 =*/ args.nb00,
        /*.nb01 =*/ args.nb01,
        /*.nb02 =*/ args.nb02,
        /*.nb03 =*/ args.nb02,
        /*.ne10 =*/ args.ne10,
        /*.ne11 =*/ 1,
        /*.ne12 =*/ 1,
        /*.nb10 =*/ args.nb10,
        /*.nb11 =*/ args.nb11,
        /*.nb12 =*/ args.nb12,
        /*.nb13 =*/ args.nb12,
        /*.ne0  =*/ args.ne0,
        /*.ne1  =*/ 1,
        /*.nr0  =*/ args.nr0,
        /*.r2   =*/ 1,
        /*.r3   =*/ 1,
    };

    disp_fn(args0, src0_cur, src1_cur, dst_cur, shmem, tgpig, tiitg, tiisg, sgitg);
}

template<mul_mv_disp_fn_t disp_fn>
kernel void kernel_mul_mv_id_dd(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const int p  = tgpig.z;
    const int np = args.nei0*args.nei1;

    tgpig.z = 0;

    const int32_t e = ((device const int32_t *) (ids + (p/args.nei0)*args.nbi1))[p%args.nei0];

    // every id < 0 skips the slot, as -1 does (the CPU's rule)
    if (e < 0) {
        device float * dst_f32 = (device float *) (dst + ((p%args.nei0)*args.ne0 + (p/args.nei0)*args.ne1*args.ne0)*sizeof(float));
        const ushort nth = ntg.x*ntg.y*ntg.z;
        for (int i0 = tiitg; i0 < args.ne0; i0 += nth) {
            dst_f32[i0] = 0.0f;
        }
        return;
    }

    for (int q = 0; q < p; ++q) {
        if (((device const int32_t *) (ids + (q/args.nei0)*args.nbi1))[q%args.nei0] == e) {
            return;
        }
    }

    for (int q = p; q < np; ++q) {
        if (((device const int32_t *) (ids + (q/args.nei0)*args.nbi1))[q%args.nei0] == e) {
            kernel_mul_mv_id_pair<disp_fn>(args, src0s, src1, dst, q, shmem, tgpig, tiitg, tiisg, sgitg, e);
        }
    }
}

typedef decltype(kernel_mul_mv_id_dd<mmv_fn<kernel_mul_mv_t_t_disp<float, float>>>) kernel_mul_mv_id_dd_t;

typedef decltype(kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<float, float4, float, float4>>>) kernel_mul_mv_id_4_t;

template [[host_name("kernel_mul_mv_id_f32_f32")]]     kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<float, float>>>;
template [[host_name("kernel_mul_mv_id_f16_f32")]]     kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<half,  float>>>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_id_bf16_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<bfloat, float>>>;
#endif
template [[host_name("kernel_mul_mv_id_f32_f32_4")]]   kernel kernel_mul_mv_id_4_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<float, float4, float, float4>>>;
template [[host_name("kernel_mul_mv_id_f16_f32_4")]]   kernel kernel_mul_mv_id_4_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<half,  half4,  float, float4>>>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_id_bf16_f32_4")]]  kernel kernel_mul_mv_id_4_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<bfloat, bfloat4, float, float4>>>;
#endif

template [[host_name("kernel_mul_mv_id_q8_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0>>>;

template [[host_name("kernel_mul_mv_id_q1_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q1_0_f32_impl<N_R0_Q1_0>>>;
template [[host_name("kernel_mul_mv_id_q2_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q2_0_f32_impl<N_R0_Q2_0>>>;
template [[host_name("kernel_mul_mv_id_q4_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q4_0, N_R0_Q4_0>>>;
template [[host_name("kernel_mul_mv_id_q4_1_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q4_1, N_R0_Q4_1>>>;
template [[host_name("kernel_mul_mv_id_q5_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q5_0, N_R0_Q5_0>>>;
template [[host_name("kernel_mul_mv_id_q5_1_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q5_1, N_R0_Q5_1>>>;

template [[host_name("kernel_mul_mv_id_mxfp4_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_mxfp4_f32_impl<N_R0_MXFP4>>>;

template [[host_name("kernel_mul_mv_id_q2_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q2_K_f32_impl   <N_R0_Q2_K>>>;
template [[host_name("kernel_mul_mv_id_q3_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q3_K_f32_impl   <N_R0_Q3_K>>>;
template [[host_name("kernel_mul_mv_id_q4_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q4_K_f32_impl   <N_R0_Q4_K>>>;
template [[host_name("kernel_mul_mv_id_q5_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q5_K_f32_impl   <N_R0_Q5_K>>>;
template [[host_name("kernel_mul_mv_id_q6_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q6_K_f32_impl   <N_R0_Q6_K>>>;
template [[host_name("kernel_mul_mv_id_iq1_s_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq1_s_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq1_m_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq1_m_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq2_xxs_f32")]] kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq2_xxs_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq2_xs_f32")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq2_xs_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq3_xxs_f32")]] kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq3_xxs_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq3_s_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq3_s_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq2_s_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq2_s_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq4_nl_f32")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq4_nl_f32_impl <N_R0_IQ4_NL>>>;
template [[host_name("kernel_mul_mv_id_iq4_xs_f32")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq4_xs_f32_impl <N_R0_IQ4_XS>>>;
template [[host_name("kernel_mul_mv_id_tq2_0_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_tq2_0_f32_impl  <N_R0_TQ2_0>>>;
template [[host_name("kernel_mul_mv_id_t3_1_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t3_1_f32_impl   <N_NQ_t3_1, N_RG_t3_1>>>;
template [[host_name("kernel_mul_mv_id_p5_1_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_p5_1_f32_impl   <N_NQ_p5_1, N_RG_p5_1>>>;
template [[host_name("kernel_mul_mv_id_u9_1_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_u9_1_f32_impl   <N_NQ_u9_1, N_RG_u9_1>>>;
template [[host_name("kernel_mul_mv_id_dd_t3_1_f32")]] kernel kernel_mul_mv_id_dd_t kernel_mul_mv_id_dd<mmv_fn<kernel_mul_mv_t3_1_f32_impl<N_NQ_t3_1, N_RG_t3_1>>>;
template [[host_name("kernel_mul_mv_id_dd_p5_1_f32")]] kernel kernel_mul_mv_id_dd_t kernel_mul_mv_id_dd<mmv_fn<kernel_mul_mv_p5_1_f32_impl<N_NQ_p5_1, N_RG_p5_1>>>;
template [[host_name("kernel_mul_mv_id_dd_u9_1_f32")]] kernel kernel_mul_mv_id_dd_t kernel_mul_mv_id_dd<mmv_fn<kernel_mul_mv_u9_1_f32_impl<N_NQ_u9_1, N_RG_u9_1>>>;
template [[host_name("kernel_mul_mv_id0_t3_1_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv0_t3_1_f32_impl  <N_R0_T3_1_V0>>>;
template [[host_name("kernel_mul_mv_id0_p5_1_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv0_p5_1_f32_impl  <N_R0_P5_1_V0>>>;
template [[host_name("kernel_mul_mv_id0_u9_1_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv0_u9_1_f32_impl  <N_R0_U9_1_V0>>>;
