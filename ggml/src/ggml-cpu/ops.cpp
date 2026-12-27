#include "ops.h"

#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "binary-ops.h"
#include "simd-gemm.h"
#include "ggml.h"
#include "unary-ops.h"
#include "vec.h"

#include <algorithm>
#include <bitset>
#include <cfloat>
#include <cmath>

// ggml_compute_forward_dup

static void ggml_compute_forward_dup_same_cont(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(src0));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(src0));
    GGML_ASSERT(src0->type == dst->type);

    const size_t nb0 = ggml_type_size(src0->type);

    const int ith = params->ith; // thread index
    const int nth = params->nth; // number of threads

    // parallelize by blocks
    const int nk = ggml_nelements(src0)/ggml_blck_size(src0->type);
    const int dr = (nk + nth - 1) / nth;
    const int k0 = dr * ith;
    const int k1 = MIN(k0 + dr, nk);

    if (k0 < k1) {
        memcpy(
            ((char *)  dst->data + k0*nb0),
            ((char *) src0->data + k0*nb0),
            (k1 - k0) * nb0);
    }
}

template<typename src_t, typename dst_t>
static void ggml_compute_forward_dup_flt(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(src0));
    GGML_ASSERT(!ggml_is_quantized(src0->type) && !ggml_is_quantized(dst->type));

    GGML_TENSOR_UNARY_OP_LOCALS

    const int ith = params->ith; // thread index
    const int nth = params->nth; // number of threads

    // parallelize by rows
    const int nr = ne01;
    // number of rows per thread
    const int dr = (nr + nth - 1) / nth;
    // row range for this thread
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    // case: type & row size equal
    if (src0->type == dst->type &&
        ne00 == ne0 &&
        nb00 == ggml_type_size(src0->type) && nb0 == ggml_type_size(dst->type)) {
        // copy by rows
        const size_t rs = ne00*nb00;
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                for (int64_t i01 = ir0; i01 < ir1; i01++) {
                    memcpy(
                        ((char *)  dst->data + i01*nb1  + i02*nb2  + i03*nb3),
                        ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03),
                        rs);
                }
            }
        }
        return;
    }

    // case: dst tensor is contiguous
    if (ggml_is_contiguous(dst)) {
        if (nb00 == sizeof(src_t)) {
            if constexpr (std::is_same_v<dst_t, src_t>) {
                // same type
                size_t id = 0;
                const size_t rs = ne00 * nb00;
                char * dst_ptr = (char *) dst->data;

                for (int i03 = 0; i03 < ne03; i03++) {
                    for (int i02 = 0; i02 < ne02; i02++) {
                        id += rs * ir0;
                        for (int i01 = ir0; i01 < ir1; i01++) {
                            const char * src0_ptr = (char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03;
                            memcpy(dst_ptr + id, src0_ptr, rs);
                            id += rs;
                        }
                        id += rs * (ne01 - ir1);
                    }
                }
            } else {
                // casting between non-quantized types
                size_t id = 0;
                dst_t * dst_ptr = (dst_t *) dst->data;

                for (int i03 = 0; i03 < ne03; i03++) {
                    for (int i02 = 0; i02 < ne02; i02++) {
                        id += ne00 * ir0;
                        for (int i01 = ir0; i01 < ir1; i01++) {
                            const src_t * src0_ptr = (src_t *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
                            for (int i00 = 0; i00 < ne00; i00++) {
                                float tmp = type_conversion_table<src_t>::to_f32(src0_ptr[i00]);
                                dst_ptr[id] = type_conversion_table<dst_t>::from_f32(tmp);
                                id++;
                            }
                        }
                        id += ne00 * (ne01 - ir1);
                    }
                }
            }
        } else {
            //printf("%s: this is not optimal - fix me\n", __func__);

            size_t id = 0;
            dst_t * dst_ptr = (dst_t *) dst->data;

            for (int i03 = 0; i03 < ne03; i03++) {
                for (int i02 = 0; i02 < ne02; i02++) {
                    id += ne00 * ir0;
                    for (int i01 = ir0; i01 < ir1; i01++) {
                        for (int i00 = 0; i00 < ne00; i00++) {
                            const src_t * src0_ptr = (src_t *) ((char *) src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);

                            float tmp = type_conversion_table<src_t>::to_f32(*src0_ptr);
                            dst_ptr[id] = type_conversion_table<dst_t>::from_f32(tmp);
                            id++;
                        }
                    }
                    id += ne00 * (ne01 - ir1);
                }
            }
        }
        return;
    }

    // dst counters
    int64_t i10 = 0;
    int64_t i11 = 0;
    int64_t i12 = 0;
    int64_t i13 = 0;

    if constexpr (std::is_same_v<dst_t, src_t>) {
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                i10 += ne00 * ir0;
                while (i10 >= ne0) {
                    i10 -= ne0;
                    if (++i11 == ne1) {
                        i11 = 0;
                        if (++i12 == ne2) {
                            i12 = 0;
                            if (++i13 == ne3) {
                                i13 = 0;
                            }
                        }
                    }
                }
                for (int64_t i01 = ir0; i01 < ir1; i01++) {
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        const char * src0_ptr = ((char *) src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
                              char * dst_ptr  = ((char *)  dst->data + i10*nb0  + i11*nb1  + i12*nb2  + i13*nb3);

                        memcpy(dst_ptr, src0_ptr, sizeof(dst_t));

                        if (++i10 == ne00) {
                            i10 = 0;
                            if (++i11 == ne01) {
                                i11 = 0;
                                if (++i12 == ne02) {
                                    i12 = 0;
                                    if (++i13 == ne03) {
                                        i13 = 0;
                                    }
                                }
                            }
                        }
                    }
                }
                i10 += ne00 * (ne01 - ir1);
                while (i10 >= ne0) {
                    i10 -= ne0;
                    if (++i11 == ne1) {
                        i11 = 0;
                        if (++i12 == ne2) {
                            i12 = 0;
                            if (++i13 == ne3) {
                                i13 = 0;
                            }
                        }
                    }
                }
            }
        }

    } else {
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                i10 += ne00 * ir0;
                while (i10 >= ne0) {
                    i10 -= ne0;
                    if (++i11 == ne1) {
                        i11 = 0;
                        if (++i12 == ne2) {
                            i12 = 0;
                            if (++i13 == ne3) {
                                i13 = 0;
                            }
                        }
                    }
                }
                for (int64_t i01 = ir0; i01 < ir1; i01++) {
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        const char * src0_ptr = ((char *) src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
                              char * dst_ptr  = ((char *)  dst->data + i10*nb0  + i11*nb1  + i12*nb2  + i13*nb3);

                        float tmp = type_conversion_table<src_t>::to_f32(*(const src_t *) src0_ptr);
                        *(dst_t *) dst_ptr = type_conversion_table<dst_t>::from_f32(tmp);

                        if (++i10 == ne0) {
                            i10 = 0;
                            if (++i11 == ne1) {
                                i11 = 0;
                                if (++i12 == ne2) {
                                    i12 = 0;
                                    if (++i13 == ne3) {
                                        i13 = 0;
                                    }
                                }
                            }
                        }
                    }
                }
                i10 += ne00 * (ne01 - ir1);
                while (i10 >= ne0) {
                    i10 -= ne0;
                    if (++i11 == ne1) {
                        i11 = 0;
                        if (++i12 == ne2) {
                            i12 = 0;
                            if (++i13 == ne3) {
                                i13 = 0;
                            }
                        }
                    }
                }
            }
        }
    }
}


template<typename src_t>
static void ggml_compute_forward_dup_to_q(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(src0));
    GGML_ASSERT(!ggml_is_quantized(src0->type));

    GGML_TENSOR_UNARY_OP_LOCALS

    const int ith = params->ith; // thread index
    const int nth = params->nth; // number of threads

    // parallelize by rows
    const int nr = ne01;
    // number of rows per thread
    const int dr = (nr + nth - 1) / nth;
    // row range for this thread
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    if (ggml_is_contiguous(dst) &&
            nb00 == sizeof(src_t) &&
            ggml_get_type_traits_cpu(dst->type)->from_float) {
        // casting non-quantized types --> intermediate f32 --> quantized
        ggml_from_float_t const quantize_row_q = ggml_get_type_traits_cpu(dst->type)->from_float;
        float * src0_f32 = (float *) params->wdata + (ne00 + CACHE_LINE_SIZE_F32) * ith;

        size_t id = 0;
        size_t rs = nb0 * (ne00 / ggml_blck_size(dst->type));
        char * dst_ptr = (char *) dst->data;

        for (int i03 = 0; i03 < ne03; i03++) {
            for (int i02 = 0; i02 < ne02; i02++) {
                id += rs * ir0;
                for (int i01 = ir0; i01 < ir1; i01++) {
                    const src_t * src0_ptr = (src_t *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);

                    for (int i00 = 0; i00 < ne00; i00++) {
                        src0_f32[i00] = type_conversion_table<src_t>::to_f32(src0_ptr[i00]);
                    }

                    quantize_row_q(src0_f32, dst_ptr + id, ne00);
                    id += rs;
                }
                id += rs * (ne01 - ir1);
            }
        }
    } else {
        // printf("%s %s\n", ggml_type_name(src0->type), ggml_type_name(dst->type));
        GGML_ABORT("not implemented");
    }
}

// fork: rows of sizeof(T) to 2*sizeof(T) bytes: the first and the last sizeof(T) bytes of each
template <typename T>
static void ggml_copy_rows_short(char * y, size_t nby, const char * x, size_t nbx, size_t row_size, int64_t n_rows) {
    const size_t last = row_size - sizeof(T);
    for (int64_t r = 0; r < n_rows; r++) {
        T a;
        T b;
        memcpy(&a, x + r*nbx,        sizeof(T));
        memcpy(&b, x + r*nbx + last, sizeof(T));
        memcpy(y + r*nby,        &a, sizeof(T));
        memcpy(y + r*nby + last, &b, sizeof(T));
    }
}

// fork: copy n_rows rows of row_size bytes, nbx bytes apart in x and nby bytes apart in y. A row of a few values, as in the state of
// a short convolution, takes less time than a call of memcpy
static void ggml_copy_rows(char * y, size_t nby, const char * x, size_t nbx, size_t row_size, int64_t n_rows) {
    if (row_size >= 4 && row_size <= 8) {
        ggml_copy_rows_short<uint32_t>(y, nby, x, nbx, row_size, n_rows);
    } else if (row_size > 8 && row_size <= 16) {
        ggml_copy_rows_short<uint64_t>(y, nby, x, nbx, row_size, n_rows);
    } else {
        for (int64_t r = 0; r < n_rows; r++) {
            memcpy(y + r*nby, x + r*nbx, row_size);
        }
    }
}

static void ggml_concat_copy_rows(char * y, size_t nby, const ggml_tensor * src, const char * x, size_t nbx, int64_t n, int64_t n_rows);

// A simplified version of ggml_compute_forward_dup that doesn't do float upcasting, and just plain old memcpy.
static void ggml_compute_forward_dup_bytes(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(src0));
    GGML_ASSERT(src0->type == dst->type);

    GGML_TENSOR_UNARY_OP_LOCALS;

    if (ggml_is_contiguous(src0) && ggml_is_contiguous(dst)) {
        ggml_compute_forward_dup_same_cont(params, dst);
        return;
    }

    const size_t type_size = ggml_type_size(src0->type);

    const int ith = params->ith; // thread index
    const int nth = params->nth; // number of threads

    // parallelize by rows
    const int nr = ne01;
    // number of rows per thread
    const int dr = (nr + nth - 1) / nth;
    // row range for this thread
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    if (src0->type == dst->type &&
        ggml_are_same_shape(src0, dst) &&
        nb00 == type_size && nb0 == type_size) {
        // copy by rows
        const size_t rs = ggml_row_size(src0->type, ne00);
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                ggml_copy_rows(
                    ((char *)  dst->data + ir0*nb1  + i02*nb2  + i03*nb3), nb1,
                    ((char *) src0->data + ir0*nb01 + i02*nb02 + i03*nb03), nb01,
                    rs, ir1 - ir0);
            }
        }
        return;
    }

    if (ggml_is_contiguous(dst)) {
        char * dst_ptr = (char *) dst->data;
        const size_t rs = ne00 * type_size;

        if (nb00 == type_size) {
            // src0 is contiguous on first dimension, copy by rows
            for (int64_t i03 = 0; i03 < ne03; i03++) {
                for (int64_t i02 = 0; i02 < ne02; i02++) {
                    const char * src0_ptr = (char *) src0->data + ir0*nb01 + i02*nb02 + i03*nb03;
                    ggml_copy_rows(dst_ptr + ((i03*ne02 + i02)*ne01 + ir0)*rs, rs, src0_ptr, nb01, rs, ir1 - ir0);
                }
            }
        } else {
            // fork: tiles of neighboring rows, a strided source is read along them
            static constexpr int64_t TILE = 32;
            for (int64_t i03 = 0; i03 < ne03; i03++) {
                for (int64_t i02 = 0; i02 < ne02; i02++) {
                    for (int64_t i01 = ir0; i01 < ir1; i01 += TILE) {
                        const char * src0_ptr = (const char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03;
                        ggml_concat_copy_rows(dst_ptr + ((i03*ne02 + i02)*ne01 + i01)*rs, rs, src0, src0_ptr, nb01, ne00, MIN(TILE, ir1 - i01));
                    }
                }
            }
        }

        return;
    }

    // dst counters
    int64_t k10 = 0;
    int64_t i11 = 0;
    int64_t i12 = 0;
    int64_t i13 = 0;

    // number of blocks in a row
    const int64_t nk00 = ne00 / ggml_blck_size(src0->type);
    const int64_t nk0  = ne0  / ggml_blck_size(dst->type);

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            k10 += nk00 * ir0;
            while (k10 >= nk0) {
                k10 -= nk0;
                if (++i11 == ne1) {
                    i11 = 0;
                    if (++i12 == ne2) {
                        i12 = 0;
                        if (++i13 == ne3) {
                            i13 = 0;
                        }
                    }
                }
            }
            for (int64_t i01 = ir0; i01 < ir1; i01++) {
                for (int64_t k00 = 0; k00 < nk00; k00++) {
                    const char * src0_ptr = ((char *) src0->data + k00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
                          char * dst_ptr  = ((char *)  dst->data + k10*nb0  + i11*nb1  + i12*nb2  + i13*nb3);

                    memcpy(dst_ptr, src0_ptr, type_size);

                    if (++k10 == nk0) {
                        k10 = 0;
                        if (++i11 == ne1) {
                            i11 = 0;
                            if (++i12 == ne2) {
                                i12 = 0;
                                if (++i13 == ne3) {
                                    i13 = 0;
                                }
                            }
                        }
                    }
                }
            }
            k10 += nk00 * (ne01 - ir1);
            while (k10 >= nk0) {
                k10 -= nk0;
                if (++i11 == ne1) {
                    i11 = 0;
                    if (++i12 == ne2) {
                        i12 = 0;
                        if (++i13 == ne3) {
                            i13 = 0;
                        }
                    }
                }
            }
        }
    }
}

static void ggml_compute_forward_dup_from_q(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const ggml_type type = src0->type;
    ggml_to_float_t const dequantize_row_q = ggml_get_type_traits(type)->to_float;

    size_t qk = ggml_blck_size(type);
    const int64_t nr = ggml_nelements(src1) / qk;

    // destination must be contiguous in the first dimension
    GGML_ASSERT(nb10 == ggml_type_size(dst->type));
    // must either have first dimension large enough to hold a row, or fully contiguous
    GGML_ASSERT((ne10 % qk) == 0 || ggml_is_contiguous(dst));

    const int ith = params->ith;
    const int nth = params->nth;

    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ++ir) {

        uint32_t i = ir * qk;

        const int64_t i03 = i/(ne00 * ne01 * ne02);
        const int64_t i02 = (i - i03*ne00*ne01*ne02 )/ (ne00*ne01);
        const int64_t i01 = (i - i03*ne00*ne01*ne02  -  i02*ne01*ne00) / ne00;
        const int64_t i00 = i - i03*ne00*ne01*ne02 - i02*ne01*ne00 - i01*ne00;
        const int64_t x_offset = (i00/qk)*nb00 + i01*nb01 + i02*nb02 + i03 * nb03;

        const int64_t i13 = i/(ne10 * ne11 * ne12);
        const int64_t i12 = (i - i13*ne10*ne11*ne12) / (ne10*ne11);
        const int64_t i11 = (i - i13*ne10*ne11*ne12 - i12*ne10*ne11) / ne10;
        const int64_t i10 = i - i13*ne10*ne11*ne12 - i12*ne10*ne11 - i11*ne10;
        const int64_t dst_offset = i10*nb10 + i11*nb11 + i12*nb12 + i13*nb13;

        dequantize_row_q(
                (const void *) ((char *) src0->data + x_offset),
                     (float *) ((char *)  dst->data + dst_offset), qk);
    }
}

void ggml_compute_forward_dup(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (src0->type == dst->type) {
        ggml_compute_forward_dup_bytes(params, dst);
        return;
    }

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                /**/ if (dst->type == GGML_TYPE_F16)     ggml_compute_forward_dup_flt<ggml_fp16_t, ggml_fp16_t>(params, dst);
                else if (dst->type == GGML_TYPE_BF16)    ggml_compute_forward_dup_flt<ggml_fp16_t, ggml_bf16_t>(params, dst);
                else if (dst->type == GGML_TYPE_F32)     ggml_compute_forward_dup_flt<ggml_fp16_t, float      >(params, dst);
                else if (dst->type == GGML_TYPE_F8_E4M3) ggml_compute_forward_dup_flt<ggml_fp16_t, ggml_fp8_e4m3_t>(params, dst);
                else ggml_compute_forward_dup_to_q<ggml_fp16_t>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                /**/ if (dst->type == GGML_TYPE_F16)     ggml_compute_forward_dup_flt<ggml_bf16_t, ggml_fp16_t>(params, dst);
                else if (dst->type == GGML_TYPE_BF16)    ggml_compute_forward_dup_flt<ggml_bf16_t, ggml_bf16_t>(params, dst);
                else if (dst->type == GGML_TYPE_F32)     ggml_compute_forward_dup_flt<ggml_bf16_t, float      >(params, dst);
                else if (dst->type == GGML_TYPE_F8_E4M3) ggml_compute_forward_dup_flt<ggml_bf16_t, ggml_fp8_e4m3_t>(params, dst);
                else ggml_compute_forward_dup_to_q<ggml_bf16_t>(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                /**/ if (dst->type == GGML_TYPE_F16)     ggml_compute_forward_dup_flt<float, ggml_fp16_t>(params, dst);
                else if (dst->type == GGML_TYPE_BF16)    ggml_compute_forward_dup_flt<float, ggml_bf16_t>(params, dst);
                else if (dst->type == GGML_TYPE_F32)     ggml_compute_forward_dup_flt<float, float      >(params, dst);
                else if (dst->type == GGML_TYPE_F8_E4M3) ggml_compute_forward_dup_flt<float, ggml_fp8_e4m3_t>(params, dst);
                else if (dst->type == GGML_TYPE_I32)     ggml_compute_forward_dup_flt<float, int32_t    >(params, dst);
                else ggml_compute_forward_dup_to_q<float>(params, dst);
            } break;
        case GGML_TYPE_F8_E4M3:
            {
                /**/ if (dst->type == GGML_TYPE_F16)  ggml_compute_forward_dup_flt<ggml_fp8_e4m3_t, ggml_fp16_t>(params, dst);
                else if (dst->type == GGML_TYPE_BF16) ggml_compute_forward_dup_flt<ggml_fp8_e4m3_t, ggml_bf16_t>(params, dst);
                else if (dst->type == GGML_TYPE_F32)  ggml_compute_forward_dup_flt<ggml_fp8_e4m3_t, float      >(params, dst);
                else GGML_ABORT("not implemented");
            } break;
        case GGML_TYPE_I32:
            {
                if (dst->type == GGML_TYPE_F32) ggml_compute_forward_dup_flt<int32_t, float>(params, dst);
                else GGML_ABORT("not implemented");
            } break;
        default:
            {
                if (ggml_is_quantized(src0->type) && dst->type == GGML_TYPE_F32) {
                    ggml_compute_forward_dup_from_q(params, dst);
                    break;
                }
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_add

static void ggml_compute_forward_add_q_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, src1) && ggml_are_same_shape(src0, dst));

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const ggml_type type = src0->type;
    const ggml_type dtype = dst->type;
    ggml_to_float_t const dequantize_row_q = ggml_get_type_traits(type)->to_float;
    ggml_from_float_t const quantize_row_q = ggml_get_type_traits_cpu(dtype)->from_float;

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == ggml_type_size(type));
    GGML_ASSERT(nb10 == sizeof(float));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    GGML_ASSERT(ggml_is_quantized(src0->type) || ggml_needs_scale(src0->type));
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(ne00 % ggml_blck_size(type) == 0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    float * wdata = (float *) params->wdata + (ne00 + CACHE_LINE_SIZE_F32) * ith;

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 indices
        const int i03 = ir/(ne02*ne01);
        const int i02 = (ir - i03*ne02*ne01)/ne01;
        const int i01 = (ir - i03*ne02*ne01 - i02*ne01);

        // src1 and dst are same shape as src0 => same indices
        const int i13 = i03;
        const int i12 = i02;
        const int i11 = i01;

        const int i3 = i03;
        const int i2 = i02;
        const int i1 = i01;

        void  * src0_row = (void *) ((char *) src0->data + (i01*nb01 + i02*nb02 + i03*nb03));
        float * src1_row = (float *)((char *) src1->data + (i11*nb11 + i12*nb12 + i13*nb13));
        void  * dst_row  = (void *) ((char *)  dst->data + ( i1*nb1  +  i2*nb2  +  i3*nb3));

        // unquantize row from src0 to temp buffer
        dequantize_row_q(src0_row, wdata, ne00);
        // add src1
        ggml_vec_acc_f32(ne00, wdata, src1_row);
        // quantize row to dst
        if (quantize_row_q != NULL) {
            quantize_row_q(wdata, dst_row, ne00);
        } else {
            memcpy(dst_row, wdata, ne0*nb0);
        }
    }
}

void ggml_compute_forward_add(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_add_non_quantized(params, dst);
            } break;
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_T3_2:
        case GGML_TYPE_U27_1:
        case GGML_TYPE_U27_2:
        case GGML_TYPE_U81_1:
        case GGML_TYPE_U9_1:
        case GGML_TYPE_T3_1:
        case GGML_TYPE_T3_3:
        case GGML_TYPE_T3_4:
        case GGML_TYPE_U9_2:
        case GGML_TYPE_T3_6:
        case GGML_TYPE_U9_3:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_P5_0:
        case GGML_TYPE_P5_2:
        case GGML_TYPE_P5_4:
        case GGML_TYPE_T3_7:
        case GGML_TYPE_P5_1:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
            {
                ggml_compute_forward_add_q_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_add_id

static void ggml_compute_forward_add_id_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(src2->type == GGML_TYPE_I32);

    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_TERNARY_OP_LOCALS

    GGML_ASSERT( nb0 == sizeof(float));
    GGML_ASSERT(nb10 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        // src1 indices
        const int i11 = *(int32_t *) ((char *) src2->data + i1*nb20 + i2*nb21);

        GGML_ASSERT(i11 < ne11); // skipped slots: every id < 0 skips the slot, as -1 does

        float       * dst_row  = (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 );
        const float * src0_row = (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);

        if (i11 < 0) {
            memcpy(dst_row, src0_row, ne0*sizeof(float));
            continue;
        }

        ggml_vec_add_f32(ne0, dst_row, src0_row, (float *) ((char *) src1->data + i11*nb11));
    }
}

void ggml_compute_forward_add_id(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_add_id_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("unsupported type for ggml_compute_forward_add_id: %s", ggml_type_name(src0->type));
            }
    }
}

// ggml_compute_forward_add1

static void ggml_compute_forward_add1_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT( nb0 == sizeof(float));
    GGML_ASSERT(nb00 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

#ifdef GGML_USE_ACCELERATE
        GGML_UNUSED(ggml_vec_add1_f32);

        vDSP_vadd(
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01), 1,
                (float *) ((char *) src1->data), 0,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 ), 1,
                ne0);
#else
        ggml_vec_add1_f32(ne0,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 ),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01),
               *(float *) src1->data);
#endif
    }
}

static void ggml_compute_forward_add1_f16_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    // scalar to add
    const float v = *(float *) src1->data;

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F16);

    GGML_ASSERT( nb0 == sizeof(ggml_fp16_t));
    GGML_ASSERT(nb00 == sizeof(ggml_fp16_t));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        ggml_fp16_t * dst_ptr  = (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 );
        ggml_fp16_t * src0_ptr = (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);
        for (int i = 0; i < ne0; i++) {
            dst_ptr[i] = GGML_CPU_FP32_TO_FP16(GGML_CPU_FP16_TO_FP32(src0_ptr[i]) + v);
        }
    }
}

static void ggml_compute_forward_add1_f16_f16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    // scalar to add
    const float v = GGML_CPU_FP16_TO_FP32(*(ggml_fp16_t *) src1->data);

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_F16);
    GGML_ASSERT(dst->type  == GGML_TYPE_F16);

    GGML_ASSERT( nb0 == sizeof(ggml_fp16_t));
    GGML_ASSERT(nb00 == sizeof(ggml_fp16_t));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        ggml_fp16_t * dst_ptr  = (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 );
        ggml_fp16_t * src0_ptr = (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);
        for (int i = 0; i < ne0; i++) {
            dst_ptr[i] = GGML_CPU_FP32_TO_FP16(GGML_CPU_FP16_TO_FP32(src0_ptr[i]) + v);
        }
    }
}

static void ggml_compute_forward_add1_q_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    // scalar to add
    const float v = *(float *) src1->data;

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    const ggml_type type = src0->type;
    ggml_to_float_t const dequantize_row_q = ggml_get_type_traits(type)->to_float;
    ggml_from_float_t const quantize_row_q = ggml_get_type_traits_cpu(type)->from_float;

    // we don't support permuted src0
    GGML_ASSERT(nb00 == ggml_type_size(type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    GGML_ASSERT(ggml_is_quantized(src0->type) || ggml_needs_scale(src0->type));
    GGML_ASSERT(dst->type == src0->type);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    float * wdata = (float *) params->wdata + (ne0 + CACHE_LINE_SIZE_F32) * ith;

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        void  * src0_row = (void *) ((char *) src0->data + (i1*nb01 + i2*nb02 + i3*nb03));
        void  * dst_row  = (void *) ((char *)  dst->data + (i1*nb1  + i2*nb2  + i3*nb0 ));

        assert(ne0 % 32 == 0);

        // unquantize row from src0 to temp buffer
        dequantize_row_q(src0_row, wdata, ne0);
        // add src1
        ggml_vec_acc1_f32(ne0, wdata, v);
        // quantize row to dst
        quantize_row_q(wdata, dst_row, ne0);
    }
}

static void ggml_compute_forward_add1_bf16_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    // scalar to add
    const float v = *(float *) src1->data;

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_BF16);

    GGML_ASSERT( nb0 == sizeof(ggml_bf16_t));
    GGML_ASSERT(nb00 == sizeof(ggml_bf16_t));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        ggml_bf16_t * dst_ptr  = (ggml_bf16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 );
        ggml_bf16_t * src0_ptr = (ggml_bf16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);
        for (int i = 0; i < ne0; i++) {
            dst_ptr[i] = GGML_FP32_TO_BF16(GGML_BF16_TO_FP32(src0_ptr[i]) + v);
        }
    }
}

static void ggml_compute_forward_add1_bf16_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    // scalar to add
    const float v = GGML_BF16_TO_FP32(*(ggml_bf16_t *) src1->data);

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type  == GGML_TYPE_BF16);

    GGML_ASSERT( nb0 == sizeof(ggml_bf16_t));
    GGML_ASSERT(nb00 == sizeof(ggml_bf16_t));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        ggml_bf16_t * dst_ptr  = (ggml_bf16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 );
        ggml_bf16_t * src0_ptr = (ggml_bf16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);
        for (int i = 0; i < ne0; i++) {
            dst_ptr[i] = GGML_FP32_TO_BF16(GGML_BF16_TO_FP32(src0_ptr[i]) + v);
        }
    }
}

void ggml_compute_forward_add1(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_add1_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                if (src1->type == GGML_TYPE_F16) {
                    ggml_compute_forward_add1_f16_f16(params, dst);
                }
                else if (src1->type == GGML_TYPE_F32) {
                    ggml_compute_forward_add1_f16_f32(params, dst);
                }
                else {
                    GGML_ABORT("fatal error");
                }
            } break;
        case GGML_TYPE_BF16:
            {
                if (src1->type == GGML_TYPE_BF16) {
                    ggml_compute_forward_add1_bf16_bf16(params, dst);
                }
                else if (src1->type == GGML_TYPE_F32) {
                    ggml_compute_forward_add1_bf16_f32(params, dst);
                }
                else {
                    GGML_ABORT("fatal error");
                }
            } break;
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_T3_2:
        case GGML_TYPE_U27_1:
        case GGML_TYPE_U27_2:
        case GGML_TYPE_U81_1:
        case GGML_TYPE_U9_1:
        case GGML_TYPE_T3_1:
        case GGML_TYPE_T3_3:
        case GGML_TYPE_T3_4:
        case GGML_TYPE_U9_2:
        case GGML_TYPE_T3_6:
        case GGML_TYPE_U9_3:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_P5_0:
        case GGML_TYPE_P5_2:
        case GGML_TYPE_P5_4:
        case GGML_TYPE_T3_7:
        case GGML_TYPE_P5_1:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
            {
                ggml_compute_forward_add1_q_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_acc

static void ggml_compute_forward_acc_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(src0));

    // view src0 and dst with these strides and data offset inbytes during acc
    // nb0 is implicitly element_size because src0 and dst are contiguous
    size_t nb1     = ((int32_t *) dst->op_params)[0];
    size_t nb2     = ((int32_t *) dst->op_params)[1];
    size_t nb3     = ((int32_t *) dst->op_params)[2];
    size_t offset  = ((int32_t *) dst->op_params)[3];
    bool   inplace = (bool) ((int32_t *) dst->op_params)[4];

    if (!inplace) {
        if (params->ith == 0) {
            // memcpy needs to be synchronized across threads to avoid race conditions.
            // => do it in INIT phase
            memcpy(
                ((char *)  dst->data),
                ((char *) src0->data),
                ggml_nbytes(dst));
        }
        ggml_barrier(params->threadpool);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr = ggml_nrows(src1);
    const int nc = src1->ne[0];

    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne)
    GGML_TENSOR_LOCALS(size_t,  nb1, src1, nb)

    // src0 and dst as viewed during acc
    const size_t nb0 = ggml_element_size(src0);

    const size_t nb00 = nb0;
    const size_t nb01 = nb1;
    const size_t nb02 = nb2;
    const size_t nb03 = nb3;

    GGML_ASSERT(offset + (ne10 == 0 ? 0 : ne10-1)*nb0  + (ne11 == 0 ? 0 : ne11-1)*nb1  + (ne12 == 0 ? 0 : ne12-1)*nb2  + (ne13 == 0 ? 0 : ne13-1)*nb3  < ggml_nbytes(dst));
    GGML_ASSERT(offset + (ne10 == 0 ? 0 : ne10-1)*nb00 + (ne11 == 0 ? 0 : ne11-1)*nb01 + (ne12 == 0 ? 0 : ne12-1)*nb02 + (ne13 == 0 ? 0 : ne13-1)*nb03 < ggml_nbytes(src0));

    GGML_ASSERT(nb10 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are viewed with shape of src1 and offset
        // => same indices
        const int i3 = ir/(ne12*ne11);
        const int i2 = (ir - i3*ne12*ne11)/ne11;
        const int i1 = (ir - i3*ne12*ne11 - i2*ne11);

#ifdef GGML_USE_ACCELERATE
        vDSP_vadd(
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01 + offset), 1,
                (float *) ((char *) src1->data + i3*nb13 + i2*nb12 + i1*nb11), 1,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1  + offset), 1, nc);
#else
        ggml_vec_add_f32(nc,
                (float *) ((char *)  dst->data + i3*nb3  + i2*nb2  + i1*nb1  + offset),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01 + offset),
                (float *) ((char *) src1->data + i3*nb13 + i2*nb12 + i1*nb11));
#endif
    }
}

void ggml_compute_forward_acc(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_acc_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_T3_2:
        case GGML_TYPE_U27_1:
        case GGML_TYPE_U27_2:
        case GGML_TYPE_U81_1:
        case GGML_TYPE_U9_1:
        case GGML_TYPE_T3_1:
        case GGML_TYPE_T3_3:
        case GGML_TYPE_T3_4:
        case GGML_TYPE_U9_2:
        case GGML_TYPE_T3_6:
        case GGML_TYPE_U9_3:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_P5_0:
        case GGML_TYPE_P5_2:
        case GGML_TYPE_P5_4:
        case GGML_TYPE_T3_7:
        case GGML_TYPE_P5_1:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_sum

static void ggml_compute_forward_sum_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(ggml_is_scalar(dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)

    ggml_float sum = 0;

    if (nb00 == sizeof(float)) {
        ggml_float row_sum = 0;
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    ggml_vec_sum_f32_ggf(ne00,
                            &row_sum,
                            (float *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03));
                    sum += row_sum;
                }
            }
        }
    } else {
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    const char * row = (const char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        sum += (ggml_float) *(const float *) (row + i00*nb00);
                    }
                }
            }
        }
    }

    ((float *) dst->data)[0] = sum;
}

static void ggml_compute_forward_sum_f16(
    const ggml_compute_params * params,
          ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(ggml_is_scalar(dst));

    assert(src0->nb[0] == sizeof(ggml_fp16_t));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)

    float sum = 0;
    float row_sum = 0;

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = 0; i01 < ne01; i01++) {
                ggml_vec_sum_f16_ggf(ne00,
                    &row_sum,
                    (ggml_fp16_t *) ((char *) src0->data + i01 * nb01 + i02 * nb02 + i03 * nb03));
                sum += row_sum;
            }
        }
    }
    ((ggml_fp16_t *) dst->data)[0] = GGML_CPU_FP32_TO_FP16(sum);
}

static void ggml_compute_forward_sum_bf16(
    const ggml_compute_params * params,
          ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(ggml_is_scalar(dst));

    assert(src0->nb[0] == sizeof(ggml_bf16_t));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)

    float sum = 0;
    float row_sum = 0;

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = 0; i01 < ne01; i01++) {
                ggml_vec_sum_bf16_ggf(ne00,
                    &row_sum,
                    (ggml_bf16_t *) ((char *) src0->data + i01 * nb01 + i02 * nb02 + i03 * nb03));
                sum += row_sum;
            }
        }
    }
    ((ggml_bf16_t *) dst->data)[0] = GGML_FP32_TO_BF16(sum);
}

void ggml_compute_forward_sum(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_sum_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_sum_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_sum_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_cumsum

static void ggml_compute_forward_cumsum_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(dst->nb[0] == sizeof(float));

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(ne0 == ne00);
    GGML_ASSERT(ne1 == ne01);
    GGML_ASSERT(ne2 == ne02);
    GGML_ASSERT(ne3 == ne03);

    const auto [ir0, ir1] = get_thread_range(params, src0);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne02*ne01);
        const int64_t i02 = (ir - i03*ne02*ne01)/ne01;
        const int64_t i01 = (ir - i03*ne02*ne01 - i02*ne01);

        float * src_row = (float *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
        float * dst_row = (float *) ((char *) dst->data  + i01*nb1  + i02*nb2  + i03*nb3);

        ggml_vec_cumsum_f32(ne00, dst_row, src_row);
    }
}

void ggml_compute_forward_cumsum(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_cumsum_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_sum_rows

static void ggml_compute_forward_sum_rows_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(dst->nb[0] == sizeof(float));

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(ne0 == 1);
    GGML_ASSERT(ne1 == ne01);
    GGML_ASSERT(ne2 == ne02);
    GGML_ASSERT(ne3 == ne03);

    // fork: split over the threads by rows
    const auto [ir0, ir1] = get_thread_range(params, src0);

    for (int64_t ir = ir0; ir < ir1; ) {
        // the rows of this thread that follow each other in dim 1
        const int64_t i1 = ir%ne01;
        const int64_t i2 = ir/ne01%ne02;
        const int64_t i3 = ir/(ne01*ne02);
        const int64_t n  = MIN(ne01 - i1, ir1 - ir);

        for (int64_t i = i1; i < i1 + n; i++) {
            float * src_row = (float *) ((char *) src0->data + i*nb01 + i2*nb02 + i3*nb03);
            float * dst_row = (float *) ((char *) dst->data  + i*nb1  + i2*nb2  + i3*nb3);
            float row_sum = 0;
            ggml_vec_sum_f32(ne00, &row_sum, src_row);
            dst_row[0] = row_sum;
        }
        ir += n;
    }
}

void ggml_compute_forward_sum_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_sum_rows_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_mean

static void ggml_compute_forward_mean_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(src0->nb[0] == sizeof(float));

    GGML_TENSOR_UNARY_OP_LOCALS

    assert(ne0 == 1);
    assert(ne1 == ne01);
    assert(ne2 == ne02);
    assert(ne3 == ne03);

    GGML_UNUSED(ne0);
    GGML_UNUSED(ne1);
    GGML_UNUSED(ne2);
    GGML_UNUSED(ne3);

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = 0; i01 < ne01; i01++) {
                ggml_vec_sum_f32(ne00,
                        (float *) ((char *)  dst->data + i01*nb1  + i02*nb2  + i03*nb3),
                        (float *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03));

                *(float *) ((char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3) /= (float) ne00;
            }
        }
    }
}

void ggml_compute_forward_mean(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_mean_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_argmax

static void ggml_compute_forward_argmax_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(src0->nb[0] == sizeof(float));
    assert(dst->nb[0] == sizeof(float));

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];

    const size_t nb01 = src0->nb[1];
    const size_t nb0 = dst->nb[0];

    for (int64_t i1 = 0; i1 < ne01; i1++) {
        float * src = (float *) ((char *) src0->data + i1*nb01);
        int32_t * dst_ = (int32_t *) ((char *)  dst->data + i1*nb0);
        int v = 0;
        ggml_vec_argmax_f32(ne00, &v, src);
        dst_[0] = v;
    }
}

void ggml_compute_forward_argmax(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_argmax_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_count_equal

static void ggml_compute_forward_count_equal_i32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS;

    GGML_ASSERT(src0->type == GGML_TYPE_I32);
    GGML_ASSERT(src1->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_are_same_shape(src0, src1));
    GGML_ASSERT(ggml_is_scalar(dst));
    GGML_ASSERT(dst->type == GGML_TYPE_I64);

    const int64_t nr = ggml_nrows(src0);

    const int ith = params->ith;
    const int nth = params->nth;

    int64_t * sums = (int64_t *) params->wdata;
    int64_t sum_thread = 0;

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 =  ir                        / (ne02*ne01);
        const int64_t i02 = (ir - i03*ne03)            /       ne01;
        const int64_t i01 =  ir - i03*ne03 - i02*ne02;

        const char * data0 = (const char *) src0->data + i03*nb03 + i02*nb02 + i01*nb01;
        const char * data1 = (const char *) src1->data + i03*nb13 + i02*nb12 + i01*nb11;

        for (int64_t i00 = 0; i00 < ne00; ++i00) {
            const int32_t val0 = *((const int32_t *) (data0 + i00*nb00));
            const int32_t val1 = *((const int32_t *) (data1 + i00*nb10));

            sum_thread += val0 == val1;
        }
    }
    if (ith != 0) {
        sums[ith] = sum_thread;
    }
    ggml_barrier(params->threadpool);

    if (ith != 0) {
        return;
    }

    for (int ith_other = 1; ith_other < nth; ++ith_other) {
        sum_thread += sums[ith_other];
    }
    *((int64_t *) dst->data) = sum_thread;
}

void ggml_compute_forward_count_equal(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_I32:
            {
                ggml_compute_forward_count_equal_i32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_repeat

static void ggml_compute_forward_repeat_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_can_repeat(src0, dst));

    GGML_TENSOR_UNARY_OP_LOCALS

    // guaranteed to be an integer due to the check in ggml_can_repeat
    const int nr0 = (int)(ne0/ne00);

    // TODO: support for transposed / permuted tensors
    GGML_ASSERT(nb0  == sizeof(float));
    GGML_ASSERT(nb00 == sizeof(float));

    // fork: split over the threads by rows of dst
    const auto [ir0, ir1] = get_thread_range(params, dst);

    for (int64_t ir = ir0; ir < ir1; ir++) {
        const int64_t i3 = ir/(ne2*ne1);
        const int64_t i2 = (ir - i3*ne2*ne1)/ne1;
        const int64_t i1 = (ir - i3*ne2*ne1 - i2*ne1);

        float * y = (float *) ((char *)  dst->data + i3*nb3 + i2*nb2 + i1*nb1);
        float * x = (float *) ((char *) src0->data + i3%ne03*nb03 + i2%ne02*nb02 + i1%ne01*nb01);

        if (ne00 == 1) {
            ggml_vec_set_f32(ne0, y, x[0]);
            continue;
        }
        for (int i0 = 0; i0 < nr0; i0++) {
            ggml_vec_cpy_f32(ne00, y + i0*ne00, x);
        }
    }
}

static void ggml_compute_forward_repeat_f16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_can_repeat(src0, dst));

    GGML_TENSOR_UNARY_OP_LOCALS

    // guaranteed to be an integer due to the check in ggml_can_repeat
    const int nr0 = (int)(ne0/ne00);

    // TODO: support for transposed / permuted tensors
    GGML_ASSERT(nb0  == sizeof(ggml_fp16_t));
    GGML_ASSERT(nb00 == sizeof(ggml_fp16_t));

    // fork: split over the threads by rows of dst
    const auto [ir0, ir1] = get_thread_range(params, dst);

    for (int64_t ir = ir0; ir < ir1; ir++) {
        const int64_t i3 = ir/(ne2*ne1);
        const int64_t i2 = (ir - i3*ne2*ne1)/ne1;
        const int64_t i1 = (ir - i3*ne2*ne1 - i2*ne1);

        ggml_fp16_t * y = (ggml_fp16_t *) ((char *)  dst->data + i3*nb3 + i2*nb2 + i1*nb1);
        ggml_fp16_t * x = (ggml_fp16_t *) ((char *) src0->data + i3%ne03*nb03 + i2%ne02*nb02 + i1%ne01*nb01);

        for (int i0 = 0; i0 < nr0; i0++) {
            // ggml_vec_cpy_f16(ne00, y, x)
            for (int i = 0; i < ne00; ++i) {
                y[i0*ne00 + i] = x[i];
            }
        }
    }
}

void ggml_compute_forward_repeat(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_I16:
            {
                ggml_compute_forward_repeat_f16(params, dst);
            } break;
        case GGML_TYPE_F32:
        case GGML_TYPE_I32:
            {
                ggml_compute_forward_repeat_f32(params, dst);
            } break;
        // TODO: templateify the implementation and support for I64
        //       ref https://github.com/ggml-org/llama.cpp/pull/14274#discussion_r2169492225
        //case GGML_TYPE_I64:
        //    {
        //        ggml_compute_forward_repeat_i64(params, dst);
        //    } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_repeat_back

static void ggml_compute_forward_repeat_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    GGML_ASSERT(ggml_can_repeat(dst, src0));

    GGML_TENSOR_UNARY_OP_LOCALS

    // guaranteed to be an integer due to the check in ggml_can_repeat
    const int nr0 = (int)(ne00/ne0);
    const int nr1 = (int)(ne01/ne1);
    const int nr2 = (int)(ne02/ne2);
    const int nr3 = (int)(ne03/ne3);

    // TODO: support for transposed / permuted tensors
    GGML_ASSERT(nb0  == sizeof(float));
    GGML_ASSERT(nb00 == sizeof(float));

    if (ggml_is_contiguous(dst)) {
        ggml_vec_set_f32(ne0*ne1*ne2*ne3, (float *)dst->data, 0);
    } else {
        for         (int k3 = 0; k3 < ne3; k3++) {
            for     (int k2 = 0; k2 < ne2; k2++) {
                for (int k1 = 0; k1 < ne1; k1++) {
                    ggml_vec_set_f32(ne0,
                        (float *) ((char *) dst->data + k1*nb1 + k2*nb2 + k3*nb3),
                        0);
                }
            }
        }
    }

    // TODO: maybe this is not optimal?
    for                         (int i3 = 0; i3 < nr3; i3++) {
        for                     (int k3 = 0; k3 < ne3; k3++) {
            for                 (int i2 = 0; i2 < nr2; i2++) {
                for             (int k2 = 0; k2 < ne2; k2++) {
                    for         (int i1 = 0; i1 < nr1; i1++) {
                        for     (int k1 = 0; k1 < ne1; k1++) {
                            for (int i0 = 0; i0 < nr0; i0++) {
                                ggml_vec_acc_f32(ne0,
                                        (float *) ((char *)  dst->data + (         k3)*nb3  + (         k2)*nb2  + (         k1)*nb1),
                                        (float *) ((char *) src0->data + (i3*ne3 + k3)*nb03 + (i2*ne2 + k2)*nb02 + (i1*ne1 + k1)*nb01 + (i0*ne0)*nb00));
                            }
                        }
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_repeat_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_repeat_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_concat

// rows of dst copied together, so that a strided source is read along neighboring rows
static constexpr int64_t GGML_CONCAT_TILE = 32;

// fork: rows of a transposed source are neighbors in memory (nbx == es): N x N values of 4 bytes at a time,
// y[r*nby + i*4] = x[r*4 + i*nb0]
#if defined(__AVX__)
#define GGML_TRANSPOSE_32_N 8

static inline void ggml_transpose_32(char * y, size_t nby, const char * x, size_t nb0) {
#define LOAD2(i, k) _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps((const float *) (x + (i)*nb0) + (k))), _mm_loadu_ps((const float *) (x + ((i) + 4)*nb0) + (k)), 1)
    for (int k = 0; k < 8; k += 4) {
        const __m256 x0 = LOAD2(0, k);
        const __m256 x1 = LOAD2(1, k);
        const __m256 x2 = LOAD2(2, k);
        const __m256 x3 = LOAD2(3, k);
        const __m256 a0 = _mm256_unpacklo_ps(x0, x1);
        const __m256 a1 = _mm256_unpackhi_ps(x0, x1);
        const __m256 a2 = _mm256_unpacklo_ps(x2, x3);
        const __m256 a3 = _mm256_unpackhi_ps(x2, x3);
        _mm256_storeu_ps((float *) (y + (k + 0)*nby), _mm256_shuffle_ps(a0, a2, 0x44));
        _mm256_storeu_ps((float *) (y + (k + 1)*nby), _mm256_shuffle_ps(a0, a2, 0xee));
        _mm256_storeu_ps((float *) (y + (k + 2)*nby), _mm256_shuffle_ps(a1, a3, 0x44));
        _mm256_storeu_ps((float *) (y + (k + 3)*nby), _mm256_shuffle_ps(a1, a3, 0xee));
    }
#undef LOAD2
}
#elif defined(__aarch64__) && defined(__ARM_NEON)
#define GGML_TRANSPOSE_32_N 4

static inline void ggml_transpose_32(char * y, size_t nby, const char * x, size_t nb0) {
    const uint32x4_t x0 = vld1q_u32((const uint32_t *) (x + 0*nb0));
    const uint32x4_t x1 = vld1q_u32((const uint32_t *) (x + 1*nb0));
    const uint32x4_t x2 = vld1q_u32((const uint32_t *) (x + 2*nb0));
    const uint32x4_t x3 = vld1q_u32((const uint32_t *) (x + 3*nb0));
    const uint32x4_t a0 = vzip1q_u32(x0, x2);
    const uint32x4_t a1 = vzip2q_u32(x0, x2);
    const uint32x4_t a2 = vzip1q_u32(x1, x3);
    const uint32x4_t a3 = vzip2q_u32(x1, x3);
    vst1q_u32((uint32_t *) (y + 0*nby), vzip1q_u32(a0, a2));
    vst1q_u32((uint32_t *) (y + 1*nby), vzip2q_u32(a0, a2));
    vst1q_u32((uint32_t *) (y + 2*nby), vzip1q_u32(a1, a3));
    vst1q_u32((uint32_t *) (y + 3*nby), vzip2q_u32(a1, a3));
}
#endif

// copy n_rows rows of n elements of es bytes from a source with element stride nb0
template <size_t es>
static void ggml_concat_copy_strided(char * y, size_t nby, const char * x, size_t nbx, size_t nb0, int64_t n, int64_t n_rows) {
    int64_t r0 = 0;
#if defined(GGML_TRANSPOSE_32_N)
    if (es == 4 && nbx == es) {
        static constexpr int64_t N = GGML_TRANSPOSE_32_N;
        const int64_t n0 = n - n%N;
        r0 = n_rows - n_rows%N;
        for (int64_t i0 = 0; i0 < n0; i0 += N) {
            for (int64_t r = 0; r < r0; r += N) {
                ggml_transpose_32(y + r*nby + i0*es, nby, x + r*es + i0*nb0, nb0);
            }
        }
        for (int64_t i0 = n0; i0 < n; i0++) {
            for (int64_t r = 0; r < r0; r++) {
                memcpy(y + r*nby + i0*es, x + r*es + i0*nb0, es);
            }
        }
    }
#endif
    // element by element
    for (int64_t i0 = 0; i0 < n; i0++) {
        for (int64_t r = r0; r < n_rows; r++) {
            memcpy(y + r*nby + i0*es, x + r*nbx + i0*nb0, es);
        }
    }
}

// copy n_rows rows of n elements of src into dst, rows are nbx bytes apart in src and nby bytes apart in dst
static void ggml_concat_copy_rows(char * y, size_t nby, const ggml_tensor * src, const char * x, size_t nbx, int64_t n, int64_t n_rows) {
    const size_t es = ggml_type_size(src->type);

    if (src->nb[0] == es) {
        ggml_copy_rows(y, nby, x, nbx, ggml_row_size(src->type, n), n_rows);
        return;
    }

    switch (es) {
        case 1: ggml_concat_copy_strided<1>(y, nby, x, nbx, src->nb[0], n, n_rows); break;
        case 2: ggml_concat_copy_strided<2>(y, nby, x, nbx, src->nb[0], n, n_rows); break;
        case 4: ggml_concat_copy_strided<4>(y, nby, x, nbx, src->nb[0], n, n_rows); break;
        case 8: ggml_concat_copy_strided<8>(y, nby, x, nbx, src->nb[0], n, n_rows); break;
        default: GGML_ABORT("unsupported element size");
    }
}

// each dst row comes from src0 or src1, or for dim 0 from the row of src0 followed by the row of src1
void ggml_compute_forward_concat(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int32_t dim = ggml_get_op_params_i32(dst, 0);

    GGML_ASSERT(dim >= 0 && dim < 4);
    GGML_ASSERT(nb0 == ggml_type_size(dst->type));
    GGML_ASSERT(!ggml_is_quantized(dst->type) || (nb00 == nb0 && nb10 == nb0));
    GGML_ASSERT(dim != 0 || (ne00 % ggml_blck_size(dst->type) == 0 && ne10 % ggml_blck_size(dst->type) == 0));

    const size_t y1 = dim == 0 ? ggml_row_size(dst->type, ne00) : 0;

    const int64_t nr = ne1*ne2*ne3;
    const int64_t dr = (nr + params->nth - 1)/params->nth;

    const int64_t ir0 = dr*params->ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    // short rows: 8 KB of them
    const int64_t tile = MAX(GGML_CONCAT_TILE, (int64_t) (8192/MAX(nb1, 1)));

    for (int64_t ir = ir0; ir < ir1; ) {
        int64_t i[4] = { 0, ir % ne1, (ir/ne1) % ne2, ir/(ne1*ne2) };

        // a tile of consecutive rows sharing i2, i3 and their source
        int64_t nt = MIN(MIN(ir1 - ir, ne1 - i[1]), tile);
        if (dim == 1 && i[1] < ne01) {
            nt = MIN(nt, ne01 - i[1]);
        }

        char * y = (char *) dst->data + i[1]*nb1 + i[2]*nb2 + i[3]*nb3;

        if (dim == 0 || i[dim] < src0->ne[dim]) {
            ggml_concat_copy_rows(y, nb1, src0, (const char *) src0->data + i[1]*nb01 + i[2]*nb02 + i[3]*nb03, nb01, ne00, nt);
        }

        if (dim == 0 || i[dim] >= src0->ne[dim]) {
            i[dim] -= src0->ne[dim]; // i[0] does not address rows
            ggml_concat_copy_rows(y + y1, nb1, src1, (const char *) src1->data + i[1]*nb11 + i[2]*nb12 + i[3]*nb13, nb11, ne10, nt);
        }

        ir += nt;
    }
}

// row loop shared by the BF16 unary ops
template <void (*vec_op)(const int, ggml_bf16_t *, const ggml_bf16_t *)>
static void ggml_compute_forward_unary_bf16_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        vec_op(nc,
                (ggml_bf16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (ggml_bf16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));
    }
}

// ggml_compute_forward_gelu

static void ggml_compute_forward_gelu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_gelu_f32(nc,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*(dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_gelu_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_unary_bf16_rows<ggml_vec_gelu_bf16>(params, dst);
}

static void ggml_compute_forward_gelu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_gelu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_gelu_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_gelu_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_fill

static void ggml_compute_forward_fill_f32(const ggml_compute_params * params, ggml_tensor * dst) {
    const float c = ggml_get_op_params_f32(dst, 0);

    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne);
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb);

    const auto [ir0, ir1] = get_thread_range(params, dst);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne2*ne1);
        const int64_t i02 = (ir - i03*ne2*ne1)/ne1;
        const int64_t i01 = (ir - i03*ne2*ne1 - i02*ne1);

        float * dst_ptr  = (float *) ((char *) dst->data + i03*nb3 + i02*nb2 + i01*nb1);

        ggml_vec_set_f32(ne0, dst_ptr, c);
    }
}

static void ggml_compute_forward_fill_f16(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_fp16_t c = GGML_CPU_FP32_TO_FP16(ggml_get_op_params_f32(dst, 0));

    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne);
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb);

    const auto [ir0, ir1] = get_thread_range(params, dst);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne2*ne1);
        const int64_t i02 = (ir - i03*ne2*ne1)/ne1;
        const int64_t i01 = (ir - i03*ne2*ne1 - i02*ne1);

        ggml_fp16_t * dst_ptr  = (ggml_fp16_t *) ((char *) dst->data + i03*nb3 + i02*nb2 + i01*nb1);

        ggml_vec_set_f16(ne0, dst_ptr, c);
    }
}

static void ggml_compute_forward_fill_bf16(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_bf16_t c = GGML_FP32_TO_BF16(ggml_get_op_params_f32(dst, 0));

    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne);
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb);

    const auto [ir0, ir1] = get_thread_range(params, dst);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne2*ne1);
        const int64_t i02 = (ir - i03*ne2*ne1)/ne1;
        const int64_t i01 = (ir - i03*ne2*ne1 - i02*ne1);

        ggml_bf16_t * dst_ptr  = (ggml_bf16_t *) ((char *) dst->data + i03*nb3 + i02*nb2 + i01*nb1);

        ggml_vec_set_bf16(ne0, dst_ptr, c);
    }
}

void ggml_compute_forward_fill(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_fill_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_fill_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_fill_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("unsupported type for ggml_compute_forward_fill: %s", ggml_type_name(src0->type));
            }
    }
}

// ggml_compute_forward_sleep

void ggml_compute_forward_sleep(const ggml_compute_params * params, ggml_tensor * dst) {
    if (params->ith != 0) {
        return;
    }

    // same clock as ggml_time_us() callers; on macOS steady_clock is CLOCK_MONOTONIC_RAW, which can run faster
    const int64_t t_end = ggml_time_us() + ggml_get_op_params_i32(dst, 0);

    while (ggml_time_us() < t_end) {}
}

// ggml_compute_tri

template <typename T>
static void ggml_compute_forward_tri_t(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    const ggml_tri_type ttype = (ggml_tri_type) ggml_get_op_params_i32(dst, 0);

    GGML_ASSERT(ggml_is_contiguous(src0));

    GGML_TENSOR_UNARY_OP_LOCALS

    const auto [ir0, ir1] = get_thread_range(params, src0);

    bool (*bipred)(int, int);

    switch (ttype) {
        case GGML_TRI_TYPE_LOWER:      bipred = [](int i, int r) { return i <  r; }; break;
        case GGML_TRI_TYPE_LOWER_DIAG: bipred = [](int i, int r) { return i <= r; }; break;
        case GGML_TRI_TYPE_UPPER:      bipred = [](int i, int r) { return i >  r; }; break;
        case GGML_TRI_TYPE_UPPER_DIAG: bipred = [](int i, int r) { return i >= r; }; break;
        default: GGML_ABORT("invalid tri type");
    }

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne02*ne01);
        const int64_t i02 = (ir - i03*ne02*ne01)/ne01;
        const int64_t i01 = (ir - i03*ne02*ne01 - i02*ne01);

        const T * src_ptr = (const T *) ((const char *) src0->data + i03*nb03 + i02*nb02 + i01*nb01);
              T * dst_ptr = (      T *) ((      char *) dst->data  + i03*nb3  + i02*nb2  + i01*nb1);

        for (int i0 = 0; i0 < ne0; ++i0) {
            dst_ptr[i0] = bipred(i0, i01) ? src_ptr[i0] : T(0);
        }
    }
}

void ggml_compute_forward_tri(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_tri_t<uint32_t>(params, dst);
            } break;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_tri_t<uint16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_gelu_erf

static void ggml_compute_forward_gelu_erf_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_gelu_erf_f32(nc,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*(dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_erf_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_gelu_erf_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_erf_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_unary_bf16_rows<ggml_vec_gelu_erf_bf16>(params, dst);
}

static void ggml_compute_forward_gelu_erf(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_gelu_erf_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_gelu_erf_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_gelu_erf_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_gelu_quick

static void ggml_compute_forward_gelu_quick_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_gelu_quick_f32(nc,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*(dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_quick_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_gelu_quick_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_quick_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_unary_bf16_rows<ggml_vec_gelu_quick_bf16>(params, dst);
}

static void ggml_compute_forward_gelu_quick(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_gelu_quick_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_gelu_quick_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_gelu_quick_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_silu

static void ggml_compute_forward_silu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_silu_f32(nc,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*(dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_silu_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_silu_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_silu_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_unary_bf16_rows<ggml_vec_silu_bf16>(params, dst);
}

static void ggml_compute_forward_silu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_silu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_silu_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_silu_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}
// ggml_compute_forward_leaky_relu

static void ggml_compute_forward_leaky_relu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(ggml_is_contiguous_1(src0));
    assert(ggml_is_contiguous_1(dst));
    assert(ggml_are_same_shape(src0, dst));

    const int n  = ggml_nrows(src0);
    const int nc = src0->ne[0];

    float negative_slope;
    memcpy(&negative_slope, dst->op_params, sizeof(float));

    assert(dst->nb[0]  == sizeof(float));
    assert(src0->nb[0] == sizeof(float));

    for (int i = 0; i < n; i++) {
        ggml_vec_leaky_relu_f32(nc,
                (float *) ((char *) dst->data  + i*( dst->nb[1])),
                (float *) ((char *) src0->data + i*(src0->nb[1])), negative_slope);
    }
}

template <typename T>
static void ggml_compute_forward_leaky_relu_half(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(ggml_is_contiguous_1(src0));
    assert(ggml_is_contiguous_1(dst));
    assert(ggml_are_same_shape(src0, dst));

    const int n  = ggml_nrows(src0);
    const int nc = src0->ne[0];

    float negative_slope;
    memcpy(&negative_slope, dst->op_params, sizeof(float));

    assert(dst->nb[0]  == sizeof(T));
    assert(src0->nb[0] == sizeof(T));

    for (int i = 0; i < n; i++) {
        T       * y = (T *)       ((char *)       dst->data  + i*( dst->nb[1]));
        const T * x = (const T *) ((const char *) src0->data + i*(src0->nb[1]));
        for (int k = 0; k < nc; k++) {
            const float v = type_conversion_table<T>::to_f32(x[k]);
            y[k] = type_conversion_table<T>::from_f32(((v > 0.f) ? v : 0.f) + negative_slope * ((v < 0.0f) ? v : 0.f));
        }
    }
}

void ggml_compute_forward_leaky_relu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_leaky_relu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_leaky_relu_half<ggml_fp16_t>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_leaky_relu_half<ggml_bf16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_silu_back

static void ggml_compute_forward_silu_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * grad = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    assert(ggml_is_contiguous_1(grad));
    assert(ggml_is_contiguous_1(src1));
    assert(ggml_is_contiguous_1(dst));
    assert(ggml_are_same_shape(src1, dst));
    assert(ggml_are_same_shape(src1, grad));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1->ne[0];
    const int nr = ggml_nrows(src1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_vec_silu_backward_f32(nc,
                (float *) ((char *) dst->data  + i1*( dst->nb[1])),
                (float *) ((char *) src1->data + i1*(src1->nb[1])),
                (float *) ((char *) grad->data + i1*(grad->nb[1])));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_silu_back_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * grad = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    assert(ggml_is_contiguous_1(grad));
    assert(ggml_is_contiguous_1(src1));
    assert(ggml_is_contiguous_1(dst));
    assert(ggml_are_same_shape(src1, dst));
    assert(ggml_are_same_shape(src1, grad));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1->ne[0];
    const int nr = ggml_nrows(src1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_vec_silu_backward_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i1*( dst->nb[1])),
                (ggml_fp16_t *) ((char *) src1->data + i1*(src1->nb[1])),
                (ggml_fp16_t *) ((char *) grad->data + i1*(grad->nb[1])));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

void ggml_compute_forward_silu_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_silu_back_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_silu_back_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}


// ggml_compute_forward_sigmoid_back

static void ggml_compute_forward_sigmoid_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * grad = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_is_contiguous_1(grad));
    GGML_ASSERT(ggml_is_contiguous_1(src1));
    GGML_ASSERT(ggml_is_contiguous_1(dst));
    GGML_ASSERT(ggml_are_same_shape(src1, dst));
    GGML_ASSERT(ggml_are_same_shape(src1, grad));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1->ne[0];
    const int nr = ggml_nrows(src1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_vec_sigmoid_backward_f32(nc,
                (float *) ((char *) dst->data  + i1*( dst->nb[1])),
                (float *) ((char *) src1->data + i1*(src1->nb[1])),
                (float *) ((char *) grad->data + i1*(grad->nb[1])));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_sigmoid_back_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * grad = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_is_contiguous_1(grad));
    GGML_ASSERT(ggml_is_contiguous_1(src1));
    GGML_ASSERT(ggml_is_contiguous_1(dst));
    GGML_ASSERT(ggml_are_same_shape(src1, dst));
    GGML_ASSERT(ggml_are_same_shape(src1, grad));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1->ne[0];
    const int nr = ggml_nrows(src1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_vec_sigmoid_backward_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i1*( dst->nb[1])),
                (ggml_fp16_t *) ((char *) src1->data + i1*(src1->nb[1])),
                (ggml_fp16_t *) ((char *) grad->data + i1*(grad->nb[1])));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

void ggml_compute_forward_sigmoid_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_sigmoid_back_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_sigmoid_back_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_reglu

// row loop shared by the BF16 GLU ops
template <void (*vec_op)(const int, ggml_bf16_t *, const ggml_bf16_t *, const ggml_bf16_t *)>
static void ggml_compute_forward_glu_bf16_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        const ggml_bf16_t * src0_p = (const ggml_bf16_t *) (src0_d + i1*src0_o);
        const ggml_bf16_t * src1_p = (const ggml_bf16_t *) (src1_d + i1*src1_o);
        ggml_bf16_t       * dst_p  = (ggml_bf16_t *) ((char *) dst->data + i1*(dst->nb[1]));

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        vec_op(nc, dst_p, src0_p, src1_p);
    }
}

static void ggml_compute_forward_reglu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_reglu_f32(nc, (float *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_reglu_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_fp16_t * src0_p = (ggml_fp16_t *) (src0_d + i1*src0_o);
        ggml_fp16_t * src1_p = (ggml_fp16_t *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_reglu_f16(nc, (ggml_fp16_t *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_reglu_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_glu_bf16_rows<ggml_vec_reglu_bf16>(params, dst);
}

static void ggml_compute_forward_reglu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_reglu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_reglu_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_reglu_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_geglu

static void ggml_compute_forward_geglu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_f32(nc, (float *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_fp16_t * src0_p = (ggml_fp16_t *) (src0_d + i1*src0_o);
        ggml_fp16_t * src1_p = (ggml_fp16_t *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_f16(nc, (ggml_fp16_t *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_glu_bf16_rows<ggml_vec_geglu_bf16>(params, dst);
}

static void ggml_compute_forward_geglu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_geglu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_geglu_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_geglu_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_swiglu

static void ggml_compute_forward_swiglu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_swiglu_f32(nc, (float *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_swiglu_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_fp16_t * src0_p = (ggml_fp16_t *) (src0_d + i1*src0_o);
        ggml_fp16_t * src1_p = (ggml_fp16_t *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_swiglu_f16(nc, (ggml_fp16_t *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_swiglu_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_glu_bf16_rows<ggml_vec_swiglu_bf16>(params, dst);
}

static void ggml_compute_forward_swiglu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_swiglu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_swiglu_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_swiglu_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_swiglu_oai

static void ggml_compute_forward_swiglu_oai_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float alpha = ggml_get_op_params_f32(dst, 2);
    const float limit = ggml_get_op_params_f32(dst, 3);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);
        float * dst_p  = (float *) ((char *) dst->data + i1*(dst->nb[1]));

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        for (int k = 0; k < nc; k++) {
            const float x = std::min(src0_p[k], limit);
            const float y = std::clamp(src1_p[k], -limit, limit);
            const float out_glu = x / (1.f + expf(alpha * (-x)));
            dst_p[k] = out_glu * (y + 1.f);
        }

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = dst_p[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

template <typename T>
static void ggml_compute_forward_swiglu_oai_half(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float alpha = ggml_get_op_params_f32(dst, 2);
    const float limit = ggml_get_op_params_f32(dst, 3);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        T * src0_p = (T *) (src0_d + i1*src0_o);
        T * src1_p = (T *) (src1_d + i1*src1_o);
        T * dst_p  = (T *) ((char *) dst->data + i1*(dst->nb[1]));

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        for (int k = 0; k < nc; k++) {
            const float x = std::min(type_conversion_table<T>::to_f32(src0_p[k]), limit);
            const float y = std::clamp(type_conversion_table<T>::to_f32(src1_p[k]), -limit, limit);
            const float out_glu = x / (1.f + expf(alpha * (-x)));
            dst_p[k] = type_conversion_table<T>::from_f32(out_glu * (y + 1.f));
        }

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = type_conversion_table<T>::to_f32(dst_p[k]);
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_swiglu_oai(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_swiglu_oai_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_swiglu_oai_half<ggml_fp16_t>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_swiglu_oai_half<ggml_bf16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_swiglu_clamp

static void ggml_compute_forward_swiglu_clamp_f32(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const ggml_tensor * src1   = dst->src[1];
    char *              src0_d = (char *) src0->data;
    char *              src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t        src0_o = src0->nb[1];
    const size_t        src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float   limit   = ggml_get_op_params_f32(dst, 3);

    const int dr  = (nr + nth - 1) / nth;
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    constexpr int PART = 128;
    float gate[PART], up[PART], out[PART];

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1 * src0_o);
        float * src1_p = (float *) (src1_d + i1 * src1_o);
        float * dst_p  = (float *) ((char *) dst->data + i1 * (dst->nb[1]));

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        // a few elements at a time: the limits, then SWIGLU's kernel. A last part is filled up to whole vectors, so that no
        // element's bits depend on its place in the row
        for (int k = 0; k < nc; k += PART) {
            const int n = std::min(PART, nc - k);
            for (int i = 0; i < n; i++) {
                gate[i] = std::min(src0_p[k + i], limit);
                up[i]   = std::clamp(src1_p[k + i], -limit, limit);
            }
            std::fill(gate + n, gate + PART, 0.0f);
            std::fill(up + n, up + PART, 0.0f);
            ggml_vec_swiglu_f32(PART, out, gate, up);
            memcpy(dst_p + k, out, n*sizeof(float));
        }

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = dst_p[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif  // NDEBUG
    }
}

template <typename T>
static void ggml_compute_forward_swiglu_clamp_half(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const ggml_tensor * src1   = dst->src[1];
    char *              src0_d = (char *) src0->data;
    char *              src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t        src0_o = src0->nb[1];
    const size_t        src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float   limit   = ggml_get_op_params_f32(dst, 3);

    const int dr  = (nr + nth - 1) / nth;
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        T * src0_p = (T *) (src0_d + i1 * src0_o);
        T * src1_p = (T *) (src1_d + i1 * src1_o);
        T * dst_p  = (T *) ((char *) dst->data + i1 * (dst->nb[1]));

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        for (int k = 0; k < nc; k++) {
            const float gate = std::min(type_conversion_table<T>::to_f32(src0_p[k]), limit);
            const float up   = std::clamp(type_conversion_table<T>::to_f32(src1_p[k]), -limit, limit);
            dst_p[k]         = type_conversion_table<T>::from_f32(gate / (1.f + expf(-gate)) * up);
        }

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = type_conversion_table<T>::to_f32(dst_p[k]);
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif  // NDEBUG
    }
}

static void ggml_compute_forward_swiglu_clamp(const ggml_compute_params * params, ggml_tensor * dst) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            ggml_compute_forward_swiglu_clamp_f32(params, dst);
            break;
        case GGML_TYPE_F16:
            ggml_compute_forward_swiglu_clamp_half<ggml_fp16_t>(params, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_compute_forward_swiglu_clamp_half<ggml_bf16_t>(params, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// ggml_compute_forward_geglu_erf

static void ggml_compute_forward_geglu_erf_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_erf_f32(nc, (float *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_erf_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_fp16_t * src0_p = (ggml_fp16_t *) (src0_d + i1*src0_o);
        ggml_fp16_t * src1_p = (ggml_fp16_t *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_erf_f16(nc, (ggml_fp16_t *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_erf_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_glu_bf16_rows<ggml_vec_geglu_erf_bf16>(params, dst);
}

static void ggml_compute_forward_geglu_erf(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_geglu_erf_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_geglu_erf_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_geglu_erf_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_geglu_quick

static void ggml_compute_forward_geglu_quick_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_quick_f32(nc, (float *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_quick_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_fp16_t * src0_p = (ggml_fp16_t *) (src0_d + i1*src0_o);
        ggml_fp16_t * src1_p = (ggml_fp16_t *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_quick_f16(nc, (ggml_fp16_t *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_quick_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_glu_bf16_rows<ggml_vec_geglu_quick_bf16>(params, dst);
}

static void ggml_compute_forward_geglu_quick(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_geglu_quick_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_geglu_quick_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_geglu_quick_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_norm

static void ggml_compute_forward_norm_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));

    GGML_ASSERT(eps >= 0.0f);

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                const char * x = (const char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03;
                char * y = (char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3;

                if (nb00 == sizeof(float) && nb0 == sizeof(float)) {
                    const float * xf = (const float *) x;

                    float sum = 0.0;
                    ggml_vec_sum_f32(ne00, &sum, xf);
                    float mean = sum/ne00;

                    float * yf = (float *) y;
                    float variance = 0;

#ifdef GGML_USE_ACCELERATE
                    mean = -mean;
                    vDSP_vsadd(xf, 1, &mean, yf, 1, ne00);
                    vDSP_measqv(yf, 1, &variance, ne00);
#else
                    variance = ggml_vec_cvar_f32(ne00, yf, xf, mean);
#endif //GGML_USE_ACCELERATE

                    const float scale = 1.0f/sqrtf(variance + eps);
                    ggml_vec_scale_f32(ne00, yf, scale);
                } else {
                    float sum = 0.0;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        sum += *(const float *) (x + i00*nb00);
                    }
                    const float mean = sum/ne00;

                    float variance = 0.0f;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        const float v = *(const float *) (x + i00*nb00) - mean;
                        *(float *) (y + i00*nb0) = v;
                        variance += v * v;
                    }
                    variance /= ne00;

                    const float scale = 1.0f/sqrtf(variance + eps);
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        *(float *) (y + i00*nb0) *= scale;
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_norm(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_norm_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_group_rms_norm

// The mean of the squares of a row, as one chain of double adds in element order gives it. Such a chain is as slow as
// the latency of an add, so the squares are summed in lanes. No square is negative, so both sums are within ne*2^-53 of
// the exact one (as a part of it). If the ends of a range that is twice as wide as the two can lie apart have the same
// mean in single precision, it is the chain's mean too. The few other rows (and sums that are not finite) take the chain.
static float ggml_rms_norm_mean(const int64_t ne, const float * x) {
    constexpr int64_t n_lanes = 16;

    ggml_float sums[n_lanes] = {};

    int64_t i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    // the same lanes written out, two a register: GCC 15 keeps the array in memory here, at more than twice the time
    float64x2_t s0 = vdupq_n_f64(0.0), s1 = s0, s2 = s0, s3 = s0, s4 = s0, s5 = s0, s6 = s0, s7 = s0;
    for (; i + n_lanes <= ne; i += n_lanes) {
        float32x4_t a = vld1q_f32(x + i);
        float32x4_t b = vld1q_f32(x + i + 4);
        float32x4_t c = vld1q_f32(x + i + 8);
        float32x4_t d = vld1q_f32(x + i + 12);
        a = vmulq_f32(a, a);
        b = vmulq_f32(b, b);
        c = vmulq_f32(c, c);
        d = vmulq_f32(d, d);
        s0 = vaddq_f64(s0, vcvt_f64_f32(vget_low_f32(a)));
        s1 = vaddq_f64(s1, vcvt_high_f64_f32(a));
        s2 = vaddq_f64(s2, vcvt_f64_f32(vget_low_f32(b)));
        s3 = vaddq_f64(s3, vcvt_high_f64_f32(b));
        s4 = vaddq_f64(s4, vcvt_f64_f32(vget_low_f32(c)));
        s5 = vaddq_f64(s5, vcvt_high_f64_f32(c));
        s6 = vaddq_f64(s6, vcvt_f64_f32(vget_low_f32(d)));
        s7 = vaddq_f64(s7, vcvt_high_f64_f32(d));
    }
    vst1q_f64(sums +  0, s0);
    vst1q_f64(sums +  2, s1);
    vst1q_f64(sums +  4, s2);
    vst1q_f64(sums +  6, s3);
    vst1q_f64(sums +  8, s4);
    vst1q_f64(sums + 10, s5);
    vst1q_f64(sums + 12, s6);
    vst1q_f64(sums + 14, s7);
#else
    for (; i + n_lanes <= ne; i += n_lanes) {
        for (int64_t l = 0; l < n_lanes; l++) {
            sums[l] += (ggml_float)(x[i + l] * x[i + l]);
        }
    }
#endif

    ggml_float sum = 0.0;
    for (int64_t l = 0; l < n_lanes; l++) {
        sum += sums[l];
    }
    for (; i < ne; i++) {
        sum += (ggml_float)(x[i] * x[i]);
    }

    const ggml_float d  = sum*ne*0x1p-51;
    const float      m0 = (sum - d)/ne;
    const float      m1 = (sum + d)/ne;
    if (m0 == m1) {
        return m0;
    }

    sum = 0.0;
    for (i = 0; i < ne; i++) {
        sum += (ggml_float)(x[i] * x[i]);
    }
    return sum/ne;
}

// fusion kinds that can be combined with the rms_norm computation in a single pass.
// extend this enum when adding new fused variants (e.g. FUSE_ADD, FUSE_MUL_ADD, ...).
enum ggml_rms_norm_fuse_op {
    GGML_RMS_NORM_FUSE_OP_NONE,
    GGML_RMS_NORM_FUSE_OP_MUL,
};

template <ggml_rms_norm_fuse_op FUSE_OP>
static void ggml_compute_forward_rms_norm_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst_rms_norm,
        ggml_tensor * dst_fused = nullptr) {

    const ggml_tensor * src0 = dst_rms_norm->src[0];
    const ggml_tensor * src1 = nullptr;
    ggml_tensor       * dst  = dst_rms_norm;

    if constexpr (FUSE_OP == GGML_RMS_NORM_FUSE_OP_MUL) {
        src1 = (dst_fused->src[0] == dst_rms_norm) ? dst_fused->src[1] : dst_fused->src[0];
        dst  = dst_fused;
    }

    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    GGML_ASSERT(src0->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_BINARY_OP_LOCALS

    float eps;
    memcpy(&eps, dst_rms_norm->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    // the rows of all the outer dimensions, split evenly over the threads (a split of dimension 1 alone leaves
    // threads idle when it is short, as with a few streams of many tokens)
    const int64_t nr  = ne01*ne02*ne03;
    const int64_t dr  = (nr + nth - 1)/nth;
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ir++) {
        const int64_t i01 = ir % ne01;
        const int64_t i02 = (ir / ne01) % ne02;
        const int64_t i03 = ir / (ne01*ne02);

        const float * x = (float *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
        float       * y = (float *) ((char *) dst->data  + i01*nb1  + i02*nb2  + i03*nb3);

        const float mean  = ggml_rms_norm_mean(ne00, x);
        const float scale = 1.0f/sqrtf(mean + eps);

        // if you hit this, likely you got an inf somewhere earlier
        assert(scale > 0.0f);

        if constexpr (FUSE_OP == GGML_RMS_NORM_FUSE_OP_MUL) {
            const int64_t i11 = i01 % ne11;
            const int64_t i12 = i02 % ne12;
            const int64_t i13 = i03 % ne13;
            const float * w = (float *) ((char *) src1->data + i11*nb11 + i12*nb12 + i13*nb13);

            if (y == x) {
                // in place: with one pointer, or clang's check for overlaps sends the row to its scalar loop
                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    y[i00] = y[i00] * scale * w[i00];
                }
            } else {
                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    y[i00] = x[i00] * scale * w[i00];
                }
            }
        } else if (y == x) {
            ggml_vec_scale_f32(ne00, y, scale);
        } else {
            for (int64_t i00 = 0; i00 < ne00; i00++) {
                y[i00] = x[i00] * scale;
            }
        }
    }
}

static void ggml_compute_forward_rms_norm_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(src0->nb[0] == sizeof(ggml_bf16_t));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                const ggml_bf16_t * x = (ggml_bf16_t *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
                ggml_bf16_t       * y = (ggml_bf16_t *) ((char *)  dst->data + i01*nb1  + i02*nb2  + i03*nb3);

                ggml_float sum = 0.0;
                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    const float v = GGML_BF16_TO_FP32(x[i00]);
                    sum += (ggml_float)(v*v);
                }

                const float mean  = sum/ne00;
                const float scale = 1.0f/sqrtf(mean + eps);

                // if you hit this, likely you got an inf somewhere earlier
                assert(scale > 0.0f);

                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    y[i00] = GGML_FP32_TO_BF16(GGML_BF16_TO_FP32(x[i00])*scale);
                }
            }
        }
    }
}

void ggml_compute_forward_rms_norm(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rms_norm_f32<GGML_RMS_NORM_FUSE_OP_NONE>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_rms_norm_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// Fused RMS_NORM + MUL: computes dst = rms_norm(src0) * src1 in a single pass.
// This avoids materializing the intermediate rms_norm result in memory.
void ggml_compute_forward_rms_norm_mul_fused(
        const ggml_compute_params * params,
        ggml_tensor * dst_rms_norm,
        ggml_tensor * dst_mul) {

    GGML_ASSERT(dst_mul != nullptr);
    GGML_ASSERT(dst_mul->src[0] == dst_rms_norm || dst_mul->src[1] == dst_rms_norm);

    const ggml_tensor * src0 = dst_rms_norm->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rms_norm_f32<GGML_RMS_NORM_FUSE_OP_MUL>(params, dst_rms_norm, dst_mul);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_compute_forward_rms_norm_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0]; // gradients from forward pass output
    const ggml_tensor * src1 = dst->src[1]; // src1 from forward pass

    GGML_ASSERT(ggml_are_same_shape(src0, dst) && ggml_are_same_shape(src0, src1));

    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_BINARY_OP_LOCALS

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));

    // TODO: optimize
    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                // src1 is same shape as src0 => same indices
                const int64_t i11 = i01;
                const int64_t i12 = i02;
                const int64_t i13 = i03;

                const float * dz = (float *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
                const float * x  = (float *) ((char *) src1->data + i11*nb11 + i12*nb12 + i13*nb13);

                ggml_float sum_xx  = 0.0;
                ggml_float sum_xdz = 0.0;

                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    sum_xx  += (ggml_float)(x[i00] * x[i00]);
                    sum_xdz += (ggml_float)(x[i00] * dz[i00]);
                }

                //const float mean     = (float)(sum_xx)/ne00;
                const float mean_eps = (float)(sum_xx)/ne00 + eps;
                const float sum_eps  = (float)(sum_xx) + eps*ne00;
                //const float mean_xdz = (float)(sum_xdz)/ne00;
                // we could cache rms from forward pass to improve performance.
                // to do this implement ggml_rms and compose ggml_rms_norm using ggml_rms.
                //const float rms      = sqrtf(mean_eps);
                const float rrms     = 1.0f / sqrtf(mean_eps);
                //const float scale    = -rrms/(ne00 * mean_eps); // -1/(n*rms**3)

                {
                    // z = rms_norm(x)
                    //
                    // rms_norm(src1) =
                    //     scale(
                    //         src1,
                    //         div(
                    //             1,
                    //             sqrt(
                    //                 add(
                    //                     scale(
                    //                         sum(
                    //                             sqr(
                    //                                 src1)),
                    //                         (1.0/N)),
                    //                     eps))));

                    // postorder:
                    // ## op    args         grad
                    // 00 param src1         grad[#00]
                    // 01 const 1
                    // 02 sqr   (#00)        grad[#02]
                    // 03 sum   (#02)        grad[#03]
                    // 04 const 1/N
                    // 05 scale (#03, #04)   grad[#05]
                    // 06 const eps
                    // 07 add   (#05, #06)   grad[#07]
                    // 08 sqrt  (#07)        grad[#08]
                    // 09 div   (#01,#08)    grad[#09]
                    // 10 scale (#00,#09)    grad[#10]
                    //
                    // backward pass, given grad[#10]
                    // #10: scale
                    // grad[#00] += scale(grad[#10],#09)
                    // grad[#09] += sum(mul(grad[#10],#00))
                    // #09: div
                    // grad[#08] += neg(mul(grad[#09], div(#09,#08)))
                    // #08: sqrt
                    // grad[#07] += mul(grad[#08], div(0.5, #08))
                    // #07: add
                    // grad[#05] += grad[#07]
                    // #05: scale
                    // grad[#03] += scale(grad[#05],#04)
                    // #03: sum
                    // grad[#02] += repeat(grad[#03], #02)
                    // #02:
                    // grad[#00] += scale(mul(#00, grad[#02]), 2.0)
                    //
                    // substitute and simplify:
                    // grad[#00] = scale(grad(#10), #09) + scale(mul(#00, grad[#02]), 2.0)
                    // grad[#02] = repeat(grad[#03], #02)
                    // grad[#02] = repeat(scale(grad[#05],#04), #02)
                    // grad[#02] = repeat(scale(grad[#07],#04), #02)
                    // grad[#02] = repeat(scale(mul(grad[#08], div(0.5, #08)),#04), #02)
                    // grad[#02] = repeat(scale(mul(neg(mul(grad[#09], div(#09,#08))), div(0.5, #08)),#04), #02)
                    // grad[#02] = repeat(scale(mul(neg(mul(sum(mul(grad[#10],#00)), div(#09,#08))), div(0.5, #08)),#04), #02)
                    // grad[#02] = repeat(-(sum(mul(grad[#10],#00)) * div(#09,#08) * div(0.5, #08) * (1/N)), #02)
                    // grad[#02] = repeat(-(sum(mul(grad[#10],#00)) * div(div(#01,#08),#08) * div(0.5, #08) * (1/N)), #02)
                    // grad[#02] = repeat(-(sum(mul(grad[#10],#00)) * div(1,#08*#08) * div(0.5, #08) * (1/N)), #02)
                    // grad[#02] = repeat(-(sum(mul(grad[#10],#00)) * div(1,#07) * div(0.5, #08) * (1/N)), #02)
                    // grad[#00] = scale(grad(#10), #09) + scale(mul(#00, grad[#02]), 2.0)
                    // grad[#00] = scale(grad(#10), #09) + scale(mul(#00, repeat(-(sum(mul(grad[#10],#00)) * div(1,#07) * div(0.5, #08) * (1/N)), #02)), 2.0)
                    // grad[#00] = scale(grad(#10), #09) + scale(scale(#00, -(sum(mul(grad[#10],#00)) * div(1,#07) * div(0.5, #08) * (1/N))), 2.0)
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, -(sum(mul(grad[#10],#00)) * div(1,#07) * div(1,#08) * (1/N)))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(1,#07*#08) * (-1/N))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(1,#07*#08) * (-1/N))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(1,mean_eps*rms) * (-1/N))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(-1,rms*N*mean_eps))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(-1,rms*N*(sum_xx/N+eps)))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(-1,rms*N*sum_xx+rms*N*eps))
                    // grad[#00] = scale(dz, rrms) + scale(x, sum(mul(dz,x)) * div(-1,rms*N*mean_eps))
                    // grad[#00] = scale(dz, rrms) + scale(x, sum_xdz * div(-1,rms*N*mean_eps))
                    // a = b*c + d*e
                    // a = b*c*f/f + d*e*f/f
                    // a = (b*c*f + d*e*f)*(1/f)
                    // a = (b*c*(1/c) + d*e*(1/c))*(1/(1/c))
                    // a = (b + d*e/c)*c
                    // b = dz, c = rrms, d = x, e = sum_xdz * div(-1,rms*N*mean_eps)
                    // a = (dz + x*sum_xdz * div(-1,rms*N*mean_eps)/rrms)*rrms
                    // a = (dz + x*sum_xdz * div(-1,rms*N*mean_eps)*rms)*rrms
                    // a = (dz + x*sum_xdz * div(-rms,rms*N*mean_eps))*rrms
                    // a = (dz + x*sum_xdz * div(-1,N*mean_eps))*rrms
                    // a = (dz + x*div(-sum_xdz,N*mean_eps))*rrms
                    // a = (dz + x*div(-mean_xdz,mean_eps))*rrms
                    // grad[#00] = scale(dz + scale(x, div(-mean_xdz,mean_eps)),rrms)
                    // grad[#00] = scale(dz + scale(x, -mean_xdz/mean_eps),rrms)
                    // dx = scale(dz + scale(x, -mean_xdz/mean_eps),rrms)
                }
                // dx = scale(dz + scale(x, -mean_xdz/mean_eps),rrms)
                // post-order:
                // dx := x
                // dx := scale(dx,-mean_xdz/mean_eps)
                // dx := add(dx, dz)
                // dx := scale(dx, rrms)
                float * dx = (float *) ((char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3);

                // dx[i00] = (dz + x*(-sum_xdz/sum_eps)) * rrms
                // note: https://github.com/ggml-org/ggml/issues/1491
                const float scale_x = (float) (-sum_xdz) / sum_eps;
                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    dx[i00] = (dz[i00] + x[i00] * scale_x) * rrms;
                }
            }
        }
    }
}

void ggml_compute_forward_rms_norm_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rms_norm_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_group_norm

static void ggml_compute_forward_group_norm_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    GGML_ASSERT(src0->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    // TODO: optimize

    float eps;
    memcpy(&eps, dst->op_params + 1, sizeof(float));

    int n_channels = src0->ne[2];
    int n_groups = dst->op_params[0];
    int n_channels_per_group = (n_channels + n_groups - 1) / n_groups;
    for (int i = ith; i < n_groups; i += nth) {
        int start = i * n_channels_per_group;
        int end = start + n_channels_per_group;
        if (end > n_channels) {
            end = n_channels;
        }
        int step = end - start;

        for (int64_t i03 = 0; i03 < ne03; i03++) {
            ggml_float sum = 0.0;
            for (int64_t i02 = start; i02 < end; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    const float * x = (float *)((char *) src0->data + i01 * nb01 + i02 * nb02 + i03 * nb03);

                    ggml_float sumr = 0.0;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        sumr += (ggml_float)x[i00];
                    }
                    sum += sumr;
                }
            }
            const float mean = sum / (ne00 * ne01 * step);

            ggml_float sum2 = 0.0;
            for (int64_t i02 = start; i02 < end; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    const float * x = (float *)((char *) src0->data + i01 * nb01 + i02 * nb02 + i03 * nb03);

                    float * y = (float *)((char *) dst->data + i01 * nb1 + i02 * nb2 + i03 * nb3);

                    ggml_float sumr = 0.0;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        float v = x[i00] - mean;
                        y[i00] = v;
                        sumr += (ggml_float)(v * v);
                    }
                    sum2 += sumr;
                }
            }
            const float variance = sum2 / (ne00 * ne01 * step);
            const float scale = 1.0f / sqrtf(variance + eps);

            for (int64_t i02 = start; i02 < end; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    float * y = (float *)((char *) dst->data + i01 * nb1 + i02 * nb2 + i03 * nb3);
                    ggml_vec_scale_f32(ne00, y, scale);
                }
            }
        }
    }
}

void ggml_compute_forward_group_norm(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_group_norm_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_l2_norm

static void ggml_compute_forward_l2_norm_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));

    GGML_ASSERT(eps >= 0.0f);

    // TODO: optimize
    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                const char * x = (const char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03;

                ggml_float sum = 0.0;
                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    const float xi = *(const float *) (x + i00*nb00);
                    sum += (ggml_float)(xi * xi);
                }

                const float scale = 1.0f/fmaxf(sqrtf(sum), eps);

                char * y = (char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3;

                if (nb00 == sizeof(float) && nb0 == sizeof(float)) {
                    memcpy(y, x, ne00 * sizeof(float));
                    ggml_vec_scale_f32(ne00, (float *) y, scale);
                } else {
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        const float xi = *(const float *) (x + i00*nb00);
                        *(float *) (y + i00*nb0) = xi * scale;
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_l2_norm(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_l2_norm_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_out_prod

static void ggml_compute_forward_out_prod_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_ASSERT(ne0 == ne00);
    GGML_ASSERT(ne1 == ne10);
    GGML_ASSERT(ne2 == ne12);
    GGML_ASSERT(ne3 == ne13);

    GGML_ASSERT(ne2 % ne02 == 0);
    GGML_ASSERT(ne3 % ne03 == 0);

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == sizeof(float));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    // GGML_ASSERT(nb0 <= nb1);
    // GGML_ASSERT(nb1 <= nb2);
    // GGML_ASSERT(nb2 <= nb3);

    // nb01 >= nb00 - src0 is not transposed
    //   compute by src0 rows

    if (ith == 0) {
        ggml_vec_set_f32(ne0*ne1*ne2*ne3, (float *)dst->data, 0);
    }
    ggml_barrier(params->threadpool);

    // dst[:,:,:,:] = 0
    // for i2,i3:
    //   for i1:
    //     for i01:
    //       for i0:
    //         dst[i0,i1,i2,i3] += src0[i0,i01,i2,i3] * src1[i1,i01,i2,i3]

    // parallelize by last three dimensions

    // total rows in dst
    const int64_t nr = ne1*ne2*ne3;

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    // block-tiling attempt
    const int64_t blck_0 = MAX(GGML_VEC_MAD_UNROLL, 32);
    const int64_t blck_1 = 16;

    // dps == dst per src0, used for group query attention
    const int64_t dps2 = ne2 / ne02;
    const int64_t dps3 = ne3 / ne03;

    for (int64_t bir = ir0; bir < ir1; bir += blck_1) {
        const int64_t bir1 = MIN(bir + blck_1, ir1);
        for (int64_t bi01 = 0; bi01 < ne01; bi01 += blck_0) {
            const int64_t bne01 = MIN(bi01 + blck_0, ne01);
            for (int64_t ir = bir; ir < bir1; ++ir) {
                // dst indices
                const int64_t i3 = ir/(ne2*ne1);
                const int64_t i2 = (ir - i3*ne2*ne1)/ne1;
                const int64_t i1 = (ir - i3*ne2*ne1 - i2*ne1);

                const int64_t i02 = i2 / dps2;
                const int64_t i03 = i3 / dps3;

                //const int64_t i10 = i1;
                const int64_t i12 = i2;
                const int64_t i13 = i3;

#if GGML_VEC_MAD_UNROLL > 2
                const int64_t bne01_unroll = bne01 - (bne01 % GGML_VEC_MAD_UNROLL);
                for (int64_t i01 = bi01; i01 < bne01_unroll; i01 += GGML_VEC_MAD_UNROLL) {
                    const int64_t i11 = i01;

                    float * s0 = (float *) ((char *) src0->data + (          i01*nb01 + i02*nb02 + i03*nb03));
                    float * s1 = (float *) ((char *) src1->data + (i1*nb10 + i11*nb11 + i12*nb12 + i13*nb13));
                    float * d  = (float *) ((char *)  dst->data + (          i1*nb1   + i2*nb2   + i3*nb3));

                    ggml_vec_mad_f32_unroll(ne0, nb01, nb11, d, s0, s1);
                }
                for (int64_t i01 = bne01_unroll; i01 < bne01; ++i01) {
                    const int64_t i11 = i01;

                    float * s0 = (float *) ((char *) src0->data + (          i01*nb01 + i02*nb02 + i03*nb03));
                    float * s1 = (float *) ((char *) src1->data + (i1*nb10 + i11*nb11 + i12*nb12 + i13*nb13));
                    float * d  = (float *) ((char *)  dst->data + (          i1*nb1   + i2*nb2   + i3*nb3));

                    ggml_vec_mad_f32(ne0, d, s0, *s1);
                }
#else
                for (int64_t i01 = bi01; i01 < bne01; ++i01) {
                    const int64_t i11 = i01;

                    float * s0 = (float *) ((char *) src0->data + (          i01*nb01 + i02*nb02 + i03*nb03));
                    float * s1 = (float *) ((char *) src1->data + (i1*nb10 + i11*nb11 + i12*nb12 + i13*nb13));
                    float * d  = (float *) ((char *)  dst->data + (          i1*nb1 + i2*nb2 + i3*nb3));

                    ggml_vec_mad_f32(ne0, d, s0, *s1);
                }
#endif
            }
        }
    }
}

static void ggml_compute_forward_out_prod_q_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int ith = params->ith;
    const int nth = params->nth;

    const ggml_type type = src0->type;
    ggml_to_float_t const dequantize_row_q = ggml_get_type_traits(type)->to_float;

    GGML_ASSERT(ne02 == ne12);
    GGML_ASSERT(ne03 == ne13);
    GGML_ASSERT(ne2  == ne12);
    GGML_ASSERT(ne3  == ne13);

    // we don't support permuted src0 dim0
    GGML_ASSERT(nb00 == ggml_type_size(type));

    // dst dim0 cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    // GGML_ASSERT(nb0 <= nb1);
    // GGML_ASSERT(nb1 <= nb2);
    // GGML_ASSERT(nb2 <= nb3);

    GGML_ASSERT(ne0 == ne00);
    GGML_ASSERT(ne1 == ne10);
    GGML_ASSERT(ne2 == ne02);
    GGML_ASSERT(ne3 == ne03);

    // nb01 >= nb00 - src0 is not transposed
    //   compute by src0 rows

    if (ith == 0) {
        ggml_vec_set_f32(ne0*ne1*ne2*ne3, (float *)dst->data, 0);
    }
    ggml_barrier(params->threadpool);

    // parallelize by last three dimensions

    // total rows in dst
    const int64_t nr = ne1*ne2*ne3;

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    // dst[:,:,:,:] = 0
    // for i2,i3:
    //   for i1:
    //     for i01:
    //       for i0:
    //         dst[i0,i1,i2,i3] += src0[i0,i01,i2,i3] * src1[i1,i01,i2,i3]

    float * wdata = (float *) params->wdata + (ne0 + CACHE_LINE_SIZE_F32) * ith;

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        // dst indices
        const int64_t i3 = ir/(ne2*ne1);
        const int64_t i2 = (ir - i3*ne2*ne1)/ne1;
        const int64_t i1 = (ir - i3*ne2*ne1 - i2*ne1);

        const int64_t i02 = i2;
        const int64_t i03 = i3;

        //const int64_t i10 = i1;
        const int64_t i12 = i2;
        const int64_t i13 = i3;

        for (int64_t i01 = 0; i01 < ne01; ++i01) {
            const int64_t i11 = i01;

            float * s0 = (float *) ((char *) src0->data + (          i01*nb01 + i02*nb02 + i03*nb03));
            float * s1 = (float *) ((char *) src1->data + (i1*nb10 + i11*nb11 + i12*nb12 + i13*nb13));
            float * d  = (float *) ((char *)  dst->data + (          i1*nb1 + i2*nb2 + i3*nb3));

            dequantize_row_q(s0, wdata, ne0);
            ggml_vec_mad_f32(ne0, d, wdata, *s1);
        }
    }
}

static void ggml_compute_forward_out_prod_f16_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_ASSERT(ne02 == ne12);
    GGML_ASSERT(ne03 == ne13);
    GGML_ASSERT(ne2  == ne12);
    GGML_ASSERT(ne3  == ne13);

    GGML_ASSERT(nb00 == sizeof(ggml_fp16_t));
    GGML_ASSERT(nb0  == sizeof(float));

    GGML_ASSERT(ne0 == ne00);
    GGML_ASSERT(ne1 == ne10);
    GGML_ASSERT(ne2 == ne02);
    GGML_ASSERT(ne3 == ne03);

    if (ith == 0) {
        ggml_vec_set_f32(ne0*ne1*ne2*ne3, (float *)dst->data, 0);
    }
    ggml_barrier(params->threadpool);

    const int64_t nr = ne1*ne2*ne3;
    const int64_t dr = (nr + nth - 1)/nth;
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    float * wdata = (float *) params->wdata + (ne0 + CACHE_LINE_SIZE_F32) * ith;

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i3 = ir/(ne2*ne1);
        const int64_t i2 = (ir - i3*ne2*ne1)/ne1;
        const int64_t i1 = (ir - i3*ne2*ne1 - i2*ne1);

        const int64_t i02 = i2;
        const int64_t i03 = i3;

        const int64_t i12 = i2;
        const int64_t i13 = i3;

        float * d = (float *) ((char *) dst->data + (i1*nb1 + i2*nb2 + i3*nb3));

        for (int64_t i01 = 0; i01 < ne01; ++i01) {
            const int64_t i11 = i01;
            ggml_fp16_t * s0 = (ggml_fp16_t *) ((char *) src0->data + (i01*nb01 + i02*nb02 + i03*nb03));
            float * s1 = (float *) ((char *) src1->data + (i1*nb10 + i11*nb11 + i12*nb12 + i13*nb13));
            ggml_fp16_to_fp32_row(s0, wdata, ne0);
            ggml_vec_mad_f32(ne0, d, wdata, *s1);
        }
    }
}

void ggml_compute_forward_out_prod(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_T3_2:
        case GGML_TYPE_U27_1:
        case GGML_TYPE_U27_2:
        case GGML_TYPE_U81_1:
        case GGML_TYPE_U9_1:
        case GGML_TYPE_T3_1:
        case GGML_TYPE_T3_3:
        case GGML_TYPE_T3_4:
        case GGML_TYPE_U9_2:
        case GGML_TYPE_T3_6:
        case GGML_TYPE_U9_3:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_P5_0:
        case GGML_TYPE_P5_2:
        case GGML_TYPE_P5_4:
        case GGML_TYPE_T3_7:
        case GGML_TYPE_P5_1:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
            {
                ggml_compute_forward_out_prod_q_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_out_prod_f16_f32(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_out_prod_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_scale

static void ggml_compute_forward_scale_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_is_contiguous_rows(src0));
    GGML_ASSERT(ggml_is_contiguous_rows(dst));
    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    float s; // scale factor
    float b; // bias

    memcpy(&s, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&b, (float *) dst->op_params + 1, sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i = ir0; i < ir1; i++) {
        const int64_t i1 = i % ne01;
        const int64_t i2 = (i / ne01) % ne02;
        const int64_t i3 = i / (ne01*ne02);

        float *       y = (float *)       ((char *) dst->data  + i1*nb1  + i2*nb2  + i3*nb3);
        const float * x = (const float *) ((char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03);

        if (b == 0.0f) {
            if (dst->data != src0->data) {
                // src0 is same shape as dst => same indices
                // TODO: add x parameter to ggml_vec_scale_f32 and remove this memcpy
                memcpy(y, x, nc * sizeof(float));
            }
            ggml_vec_scale_f32(nc, y, s);
        } else {
            ggml_vec_mad1_f32(nc, y, x, s, b);
        }
    }
}

template <typename T>
static void ggml_compute_forward_scale_half(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_is_contiguous_rows(src0));
    GGML_ASSERT(ggml_is_contiguous_rows(dst));
    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    float s; // scale factor
    float b; // bias

    memcpy(&s, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&b, (float *) dst->op_params + 1, sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i = ir0; i < ir1; i++) {
        const int64_t i1 = i % ne01;
        const int64_t i2 = (i / ne01) % ne02;
        const int64_t i3 = i / (ne01*ne02);

        const T * x = (const T *) ((const char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03);
        T       * y = (T *)       ((char *)       dst->data  + i1*nb1  + i2*nb2  + i3*nb3);
        for (int k = 0; k < nc; k++) {
            y[k] = type_conversion_table<T>::from_f32(s*type_conversion_table<T>::to_f32(x[k]) + b);
        }
    }
}

void ggml_compute_forward_scale(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_scale_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_scale_half<ggml_fp16_t>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_scale_half<ggml_bf16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_set

static void ggml_compute_forward_set_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(src0));

    // view src0 and dst with these strides and data offset inbytes during set
    // nb0 is implicitly element_size because src0 and dst are contiguous
    size_t nb1     = ((int32_t *) dst->op_params)[0];
    size_t nb2     = ((int32_t *) dst->op_params)[1];
    size_t nb3     = ((int32_t *) dst->op_params)[2];
    size_t offset  = ((int32_t *) dst->op_params)[3];
    bool   inplace = (bool) ((int32_t *) dst->op_params)[4];

    if (!inplace) {
        if (params->ith == 0) {
            // memcpy needs to be synchronized across threads to avoid race conditions.
            // => do it in INIT phase
            memcpy(
                ((char *)  dst->data),
                ((char *) src0->data),
                ggml_nbytes(dst));
        }
        ggml_barrier(params->threadpool);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr = ggml_nrows(src1);
    const int nc = src1->ne[0];

    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne)
    GGML_TENSOR_LOCALS(size_t,  nb1, src1, nb)

    // src0 and dst as viewed during set
    const size_t nb0 = ggml_element_size(src0);

    const int im0 = (ne10 == 0 ? 0 : ne10-1);
    const int im1 = (ne11 == 0 ? 0 : ne11-1);
    const int im2 = (ne12 == 0 ? 0 : ne12-1);
    const int im3 = (ne13 == 0 ? 0 : ne13-1);

    GGML_ASSERT(offset + im0*nb0  + im1*nb1  + im2*nb2  + im3*nb3  <= ggml_nbytes(dst));

    GGML_ASSERT(nb10 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are viewed with shape of src1 and offset
        // => same indices
        const int i3 = ir/(ne12*ne11);
        const int i2 = (ir - i3*ne12*ne11)/ne11;
        const int i1 = (ir - i3*ne12*ne11 - i2*ne11);

        ggml_vec_cpy_f32(nc,
                (float *) ((char *)  dst->data + i3*nb3  + i2*nb2  + i1*nb1  + offset),
                (float *) ((char *) src1->data + i3*nb13 + i2*nb12 + i1*nb11));
    }
}

static void ggml_compute_forward_set_i32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(src0));

    // view src0 and dst with these strides and data offset inbytes during set
    // nb0 is implicitly element_size because src0 and dst are contiguous
    size_t nb1     = ((int32_t *) dst->op_params)[0];
    size_t nb2     = ((int32_t *) dst->op_params)[1];
    size_t nb3     = ((int32_t *) dst->op_params)[2];
    size_t offset  = ((int32_t *) dst->op_params)[3];
    bool   inplace = (bool) ((int32_t *) dst->op_params)[4];

    if (!inplace) {
        if (params->ith == 0) {
            // memcpy needs to be synchronized across threads to avoid race conditions.
            // => do it in INIT phase
            memcpy(
                ((char *)  dst->data),
                ((char *) src0->data),
                ggml_nbytes(dst));
        }
        ggml_barrier(params->threadpool);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr = ggml_nrows(src1);
    const int nc = src1->ne[0];

    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne)
    GGML_TENSOR_LOCALS(size_t,  nb1, src1, nb)

    // src0 and dst as viewed during set
    const size_t nb0 = ggml_element_size(src0);

    const int im0 = (ne10 == 0 ? 0 : ne10-1);
    const int im1 = (ne11 == 0 ? 0 : ne11-1);
    const int im2 = (ne12 == 0 ? 0 : ne12-1);
    const int im3 = (ne13 == 0 ? 0 : ne13-1);

    GGML_ASSERT(offset + im0*nb0  + im1*nb1  + im2*nb2  + im3*nb3  <= ggml_nbytes(dst));

    GGML_ASSERT(nb10 == sizeof(int32_t));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are viewed with shape of src1 and offset
        // => same indices
        const int i3 = ir/(ne12*ne11);
        const int i2 = (ir - i3*ne12*ne11)/ne11;
        const int i1 = (ir - i3*ne12*ne11 - i2*ne11);

        ggml_vec_cpy_i32(nc,
                (int32_t *) ((char *)  dst->data + i3*nb3  + i2*nb2  + i1*nb1  + offset),
                (int32_t *) ((char *) src1->data + i3*nb13 + i2*nb12 + i1*nb11));
    }
}

void ggml_compute_forward_set(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_set_f32(params, dst);
            } break;
        case GGML_TYPE_I32:
            {
                ggml_compute_forward_set_i32(params, dst);
            } break;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_T3_2:
        case GGML_TYPE_U27_1:
        case GGML_TYPE_U27_2:
        case GGML_TYPE_U81_1:
        case GGML_TYPE_U9_1:
        case GGML_TYPE_T3_1:
        case GGML_TYPE_T3_3:
        case GGML_TYPE_T3_4:
        case GGML_TYPE_U9_2:
        case GGML_TYPE_T3_6:
        case GGML_TYPE_U9_3:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_P5_0:
        case GGML_TYPE_P5_2:
        case GGML_TYPE_P5_4:
        case GGML_TYPE_T3_7:
        case GGML_TYPE_P5_1:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_cpy

void ggml_compute_forward_cpy(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_dup(params, dst);
}

// ggml_compute_forward_cont

void ggml_compute_forward_cont(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_dup(params, dst);
}

// ggml_compute_forward_get_rows

static void ggml_compute_forward_get_rows_q(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nc = ne00;
    const int64_t nr = ggml_nelements(src1);

    const ggml_type type = src0->type;
    ggml_to_float_t const dequantize_row_q = ggml_get_type_traits(type)->to_float;

    assert(ne0  == nc);
    assert(ne02 == ne11);
    assert(nb00 == ggml_type_size(type));
    assert(ggml_nrows(dst) == nr);

    const int ith = params->ith;
    const int nth = params->nth;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int64_t i = ir0; i < ir1; ++i) {
        const int64_t i12 = i/(ne11*ne10);
        const int64_t i11 = (i - i12*ne11*ne10)/ne10;
        const int64_t i10 = (i - i12*ne11*ne10 - i11*ne10);
        const int64_t i01 = *(int32_t *) ((char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

        GGML_ASSERT(i01 >= 0 && i01 < ne01);

        dequantize_row_q(
                (const void *) ((char *) src0->data + i01*nb01 + i11*nb02 + i12*nb03),
                     (float *) ((char *)  dst->data + i10*nb1  + i11*nb2  + i12*nb3), nc);
    }
}

static void ggml_compute_forward_get_rows_f16(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nc = ne00;
    const int64_t nr = ggml_nelements(src1);

    assert(ne0  == nc);
    assert(ne02 == ne11);
    assert(nb00 == sizeof(ggml_fp16_t));
    assert(ggml_nrows(dst) == nr);

    const int ith = params->ith;
    const int nth = params->nth;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int64_t i = ir0; i < ir1; ++i) {
        const int64_t i12 = i/(ne11*ne10);
        const int64_t i11 = (i - i12*ne11*ne10)/ne10;
        const int64_t i10 = (i - i12*ne11*ne10 - i11*ne10);
        const int64_t i01 = *(int32_t *) ((char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

        GGML_ASSERT(i01 >= 0 && i01 < ne01);

        ggml_cpu_fp16_to_fp32(
            (const ggml_fp16_t*) ((char *) src0->data + i01*nb01 + i11*nb02 + i12*nb03),
                       (float *) ((char *)  dst->data + i10*nb1  + i11*nb2  + i12*nb3), nc);
    }
}

static void ggml_compute_forward_get_rows_bf16(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nc = ne00;
    const int64_t nr = ggml_nelements(src1);

    assert(ne0  == nc);
    assert(ne02 == ne11);
    assert(nb00 == sizeof(ggml_bf16_t));
    assert(ggml_nrows(dst) == nr);

    const int ith = params->ith;
    const int nth = params->nth;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int64_t i = ir0; i < ir1; ++i) {
        const int64_t i12 = i/(ne11*ne10);
        const int64_t i11 = (i - i12*ne11*ne10)/ne10;
        const int64_t i10 = (i - i12*ne11*ne10 - i11*ne10);
        const int64_t i01 = *(int32_t *) ((char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

        GGML_ASSERT(i01 >= 0 && i01 < ne01);

        ggml_cpu_bf16_to_fp32(
            (const ggml_bf16_t *) ((char *) src0->data + i01*nb01 + i11*nb02 + i12*nb03),
                        (float *) ((char *)  dst->data + i10*nb1  + i11*nb2  + i12*nb3), nc);
    }
}

static void ggml_compute_forward_get_rows_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nc = ne00;
    const int64_t nr = ggml_nelements(src1);

    assert(ne0  == nc);
    assert(ne02 == ne11);
    assert(nb00 == sizeof(float));
    assert(ggml_nrows(dst) == nr);

    const int ith = params->ith;
    const int nth = params->nth;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int64_t i = ir0; i < ir1; ++i) {
        const int64_t i12 = i/(ne11*ne10);
        const int64_t i11 = (i - i12*ne11*ne10)/ne10;
        const int64_t i10 = (i - i12*ne11*ne10 - i11*ne10);
        const int64_t i01 = *(int32_t *) ((char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

        GGML_ASSERT(i01 >= 0 && i01 < ne01);

        ggml_vec_cpy_f32(nc,
                (float *) ((char *)  dst->data + i10*nb1  + i11*nb2  + i12*nb3),
                (float *) ((char *) src0->data + i01*nb01 + i11*nb02 + i12*nb03));
    }
}

void ggml_compute_forward_get_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_T3_2:
        case GGML_TYPE_U27_1:
        case GGML_TYPE_U27_2:
        case GGML_TYPE_U81_1:
        case GGML_TYPE_U9_1:
        case GGML_TYPE_T3_1:
        case GGML_TYPE_T3_3:
        case GGML_TYPE_T3_4:
        case GGML_TYPE_U9_2:
        case GGML_TYPE_T3_6:
        case GGML_TYPE_U9_3:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_P5_0:
        case GGML_TYPE_P5_2:
        case GGML_TYPE_P5_4:
        case GGML_TYPE_T3_7:
        case GGML_TYPE_P5_1:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
            {
                ggml_compute_forward_get_rows_q(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_get_rows_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_get_rows_bf16(params, dst);
            } break;
        case GGML_TYPE_F32:
        case GGML_TYPE_I32:
            {
                ggml_compute_forward_get_rows_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }

    //static bool first = true;
    //printf("ne0 = %d, ne1 = %d, ne2 = %d\n", dst->ne[0], dst->ne[1], dst->ne[2]);
    //if (first) {
    //    first = false;
    //} else {
    //    for (int k = 0; k < dst->ne[1]; ++k) {
    //        for (int j = 0; j < dst->ne[0]/16; ++j) {
    //            for (int i = 0; i < 16; ++i) {
    //                printf("%8.4f ", ((float *) dst->data)[k*dst->ne[0] + j*16 + i]);
    //            }
    //            printf("\n");
    //        }
    //        printf("\n");
    //    }
    //    printf("\n");
    //    exit(0);
    //}
}

template<typename src_t, typename idx_t>
static void ggml_compute_forward_set_rows_impl(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nc = ne00;
    const int64_t nr = ne01;

    assert(ne0  == nc);
    assert(ne2  == ne02);
    assert(ne3  == ne03);
    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    assert(ne02 % ne11 == 0);
    assert(ne03 % ne12 == 0);

    const int ith = params->ith;
    const int nth = params->nth;

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = std::min(ir0 + dr, nr);

    const size_t rs = ggml_row_size(src0->type, nc);

    ggml_from_float_t const from_float = ggml_get_type_traits_cpu(dst->type)->from_float;

    for (int64_t i03 = 0; i03 < ne03; ++i03) {
        for (int64_t i02 = 0; i02 < ne02; ++i02) {
            for (int64_t i = ir0; i < ir1; ++i) {
                const int64_t i12 = i03%ne12;
                const int64_t i11 = i02%ne11;
                const int64_t i10 = i;

                const int64_t i1 = *(idx_t *) ((char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

                GGML_ASSERT(i1 >= 0 && i1 < ne1);

                if constexpr (std::is_same_v<src_t, float>) {
                    from_float(
                            (const float *) ((char *) src0->data +  i*nb01 + i02*nb02 + i03*nb03),
                                            ((char *)  dst->data + i1*nb1  + i02*nb2  + i03*nb3), nc);
                } else if constexpr (std::is_same_v<src_t, ggml_fp16_t>) {
                    if (dst->type == GGML_TYPE_F16) {
                        memcpy(
                                            ((char *)  dst->data + i1*nb1  + i02*nb2  + i03*nb3),
                                            ((char *) src0->data +  i*nb01 + i02*nb02 + i03*nb03),
                                            rs);
                    } else {
                        float * wdata = (float *) params->wdata + (nc + CACHE_LINE_SIZE_F32) * ith;
                        ggml_fp16_to_fp32_row(
                                (const ggml_fp16_t *) ((char *) src0->data + i*nb01 + i02*nb02 + i03*nb03),
                                wdata, nc);
                        from_float(wdata,
                                ((char *) dst->data + i1*nb1 + i02*nb2 + i03*nb3), nc);
                    }
                } else if constexpr (std::is_same_v<src_t, ggml_bf16_t>) {
                    if (dst->type == GGML_TYPE_BF16) {
                        memcpy(
                                            ((char *)  dst->data + i1*nb1  + i02*nb2  + i03*nb3),
                                            ((char *) src0->data +  i*nb01 + i02*nb02 + i03*nb03),
                                            rs);
                    } else {
                        float * wdata = (float *) params->wdata + (nc + CACHE_LINE_SIZE_F32) * ith;
                        ggml_bf16_to_fp32_row(
                                (const ggml_bf16_t *) ((char *) src0->data + i*nb01 + i02*nb02 + i03*nb03),
                                wdata, nc);
                        from_float(wdata,
                                ((char *) dst->data + i1*nb1 + i02*nb2 + i03*nb3), nc);
                    }
                } else {
                    GGML_ABORT("src0->type = %d (%s) not supported", src0->type, ggml_type_name(src0->type));
                }
            }
        }
    }
}

void ggml_compute_forward_set_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                if (src1->type == GGML_TYPE_I64) {
                    ggml_compute_forward_set_rows_impl<float, int64_t>(params, dst);
                } else if (src1->type == GGML_TYPE_I32) {
                    ggml_compute_forward_set_rows_impl<float, int32_t>(params, dst);
                } else {
                    GGML_ABORT("src1->type = %d (%s) not supported", src1->type, ggml_type_name(src1->type));
                }
            } break;
        case GGML_TYPE_F16:
            {
                if (src1->type == GGML_TYPE_I64) {
                    ggml_compute_forward_set_rows_impl<ggml_fp16_t, int64_t>(params, dst);
                } else if (src1->type == GGML_TYPE_I32) {
                    ggml_compute_forward_set_rows_impl<ggml_fp16_t, int32_t>(params, dst);
                } else {
                    GGML_ABORT("src1->type = %d (%s) not supported", src1->type, ggml_type_name(src1->type));
                }
            } break;
        case GGML_TYPE_BF16:
            {
                if (src1->type == GGML_TYPE_I64) {
                    ggml_compute_forward_set_rows_impl<ggml_bf16_t, int64_t>(params, dst);
                } else if (src1->type == GGML_TYPE_I32) {
                    ggml_compute_forward_set_rows_impl<ggml_bf16_t, int32_t>(params, dst);
                } else {
                    GGML_ABORT("src1->type = %d (%s) not supported", src1->type, ggml_type_name(src1->type));
                }
            } break;
        default:
            {
                GGML_ABORT("src0->type = %d (%s) not supported", src0->type, ggml_type_name(src0->type));
            }
    }
}

// ggml_compute_forward_get_rows_back

static void ggml_compute_forward_get_rows_back_f32_f16(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (params->ith != 0) {
        return;
    }

    GGML_ASSERT(ggml_is_contiguous(dst));

    // ggml_compute_forward_dup_same_cont(params, opt0, dst);

    memset(dst->data, 0, ggml_nbytes(dst));

    const int nc = src0->ne[0];
    const int nr = ggml_nelements(src1);

    GGML_ASSERT( dst->ne[0] == nc);
    GGML_ASSERT(src0->nb[0] == sizeof(ggml_fp16_t));

    for (int i = 0; i < nr; ++i) {
        const int r = ((int32_t *) src1->data)[i];

        GGML_ASSERT(r >= 0 && r < dst->ne[1]);

        for (int j = 0; j < nc; ++j) {
            ggml_fp16_t v = ((ggml_fp16_t *) ((char *) src0->data + i*src0->nb[1]))[j];
            ((float *) ((char *) dst->data + r*dst->nb[1]))[j] += GGML_CPU_FP16_TO_FP32(v);
        }
    }
}

static void ggml_compute_forward_get_rows_back_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (params->ith != 0) {
        return;
    }

    GGML_ASSERT(ggml_is_contiguous(dst));

    // ggml_compute_forward_dup_same_cont(params, opt0, dst);

    memset(dst->data, 0, ggml_nbytes(dst));

    const int nc = src0->ne[0];
    const int nr = ggml_nelements(src1);

    GGML_ASSERT( dst->ne[0] == nc);
    GGML_ASSERT(src0->nb[0] == sizeof(float));

    for (int i = 0; i < nr; ++i) {
        const int r = ((int32_t *) src1->data)[i];

        GGML_ASSERT(r >= 0 && r < dst->ne[1]);

        ggml_vec_add_f32(nc,
                (float *) ((char *)  dst->data + r*dst->nb[1]),
                (float *) ((char *)  dst->data + r*dst->nb[1]),
                (float *) ((char *) src0->data + i*src0->nb[1]));
    }
}

void ggml_compute_forward_get_rows_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_get_rows_back_f32_f16(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_get_rows_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }

    //static bool first = true;
    //printf("ne0 = %d, ne1 = %d, ne2 = %d\n", dst->ne[0], dst->ne[1], dst->ne[2]);
    //if (first) {
    //    first = false;
    //} else {
    //    for (int k = 0; k < dst->ne[1]; ++k) {
    //        for (int j = 0; j < dst->ne[0]/16; ++j) {
    //            for (int i = 0; i < 16; ++i) {
    //                printf("%8.4f ", ((float *) dst->data)[k*dst->ne[0] + j*16 + i]);
    //            }
    //            printf("\n");
    //        }
    //        printf("\n");
    //    }
    //    printf("\n");
    //    exit(0);
    //}
}

// ggml_compute_forward_diag

template <typename T>
static void ggml_compute_forward_diag_t(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    // TODO: handle transposed/permuted matrices

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(ne00 == ne0);
    GGML_ASSERT(ne00 == ne1);
    GGML_ASSERT(ne01 == 1);
    GGML_ASSERT(ne02 == ne2);
    GGML_ASSERT(ne03 == ne3);

    GGML_ASSERT(nb00 == sizeof(T));
    GGML_ASSERT(nb0  == sizeof(T));

    for (int i3 = 0; i3 < ne3; i3++) {
        for (int i2 = 0; i2 < ne2; i2++) {
            for (int i1 = 0; i1 < ne1; i1++) {
                T * d = (T *)((char *)  dst->data + i3*nb3  + i2*nb2 + i1*nb1);
                T * s = (T *)((char *) src0->data + i3*nb03 + i2*nb02);
                for (int i0 = 0; i0 < i1; i0++) {
                    d[i0] = 0;
                }
                d[i1] = s[i1];
                for (int i0 = i1+1; i0 < ne0; i0++) {
                    d[i0] = 0;
                }
            }
        }
    }
}

void ggml_compute_forward_diag(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_diag_t<uint32_t>(params, dst);
            } break;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_diag_t<uint16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_soft_max

static void ggml_compute_forward_soft_max_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    assert(ggml_is_contiguous(dst));
    assert(ggml_are_same_shape(src0, dst));

    float scale    = 1.0f;
    float max_bias = 0.0f;

    memcpy(&scale,    (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (float *) dst->op_params + 1, sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    const int64_t nb11 = src1 ? src1->nb[1] : 1;
    const int64_t nb12 = src1 ? src1->nb[2] : 1;
    const int64_t nb13 = src1 ? src1->nb[3] : 1;

    const int64_t ne12 = src1 ? src1->ne[2] : 1;
    const int64_t ne13 = src1 ? src1->ne[3] : 1;

    // TODO: is this supposed to be ceil instead of floor?
    //       https://huggingface.co/mosaicml/mpt-7b/blob/main/attention.py#L370
    const uint32_t n_head      = ne02;
    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    const bool use_f16 = (src1 && src1->type == GGML_TYPE_F16);

    // sinks
    const float * sk = src2 ? (float *)((char *) src2->data) : nullptr;

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                const int64_t i11 = i01;
                const int64_t i12 = i02%ne12;
                const int64_t i13 = i03%ne13;

                // ALiBi
                const uint32_t h = i02; // head
                const float slope = (max_bias > 0.0f) ? h < n_head_log2 ? powf(m0, h + 1) : powf(m1, 2*(h - n_head_log2) + 1) : 1.0f;

                float * sp = (float *)((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
                float * dp = (float *)((char *)  dst->data + i01*nb1  + i02*nb2  + i03*nb3);

                // broadcast the mask across rows
                ggml_fp16_t * mp_f16 = src1 ? (ggml_fp16_t *)((char *) src1->data + i11*nb11 + i12*nb12 + i13*nb13) : NULL;
                float       * mp_f32 = src1 ? (float       *)((char *) src1->data + i11*nb11 + i12*nb12 + i13*nb13) : NULL;

                // scale src0 and add the mask/ALiBi bias straight into dst, saving the per-thread workspace and one to two sweeps per row.
                if (mp_f32) {
                    if (use_f16) {
                        // f16 mask: f16->f32 blocks SIMD, keep scalar
                        // one expression: two statements store dp[i] twice
                        for (int i = 0; i < ne00; ++i) {
                            dp[i] = sp[i]*scale + slope*GGML_CPU_FP16_TO_FP32(mp_f16[i]);
                        }
                    } else {
#if defined(GGML_SIMD)
                        // f32 mask: one vectorized scale + mask pass
#if defined(__ARM_FEATURE_SVE)
                        const int f32_epr  = svcntw();
                        const int f32_arr  = 2;
                        const int f32_step = f32_epr * f32_arr;
#else
                        const int f32_epr  = GGML_F32_EPR;
                        const int f32_arr  = GGML_F32_ARR;
                        const int f32_step = GGML_F32_STEP;
#endif
                        const int np = (ne00 / f32_step) * f32_step;
                        const GGML_F32_VEC vscale = GGML_F32_VEC_SET1(scale);
                        const GGML_F32_VEC vslope = GGML_F32_VEC_SET1(slope);
                        for (int i = 0; i < np; i += f32_step) {
                            for (int j = 0; j < f32_arr; j++) {
                                GGML_F32_VEC va = GGML_F32_VEC_LOAD(sp + i + j*f32_epr);
                                va = GGML_F32_VEC_MUL(va, vscale);
                                GGML_F32_VEC vm = GGML_F32_VEC_LOAD(mp_f32 + i + j*f32_epr);
                                va = GGML_F32_VEC_FMA(va, vm, vslope);
                                GGML_F32_VEC_STORE(dp + i + j*f32_epr, va);
                            }
                        }
                        for (int i = np; i < ne00; ++i) {
                            dp[i] = sp[i]*scale + slope*mp_f32[i];
                        }
#else
                        for (int i = 0; i < ne00; ++i) {
                            dp[i] = sp[i]*scale + slope*mp_f32[i];
                        }
#endif
                    }
                } else {
                    ggml_vec_mad1_f32(ne00, dp, sp, scale, 0.0f);
                }

#ifndef NDEBUG
                for (int i = 0; i < ne00; ++i) {
                    assert(!isnan(dp[i]));
                }
#endif // NDEBUG

                float max = -INFINITY;
                ggml_vec_max_f32(ne00, &max, dp);

                // if we have sinks, make a correction as if they were included in the softmax
                if (sk) {
                    max = MAX(max, sk[i02]);
                }

                // y == x is safe: each output only depends on the scalar max
                ggml_float sum = ggml_vec_soft_max_f32(ne00, dp, dp, max);
                assert(sum > 0.0);

                if (sk) {
                    sum += (ggml_float) expf(sk[i02] - max);
                }

                sum = 1.0/sum;
                ggml_vec_scale_f32(ne00, dp, sum);

#ifndef NDEBUG
                for (int i = 0; i < ne00; ++i) {
                    assert(!isnan(dp[i]));
                    assert(!isinf(dp[i]));
                }
#endif // NDEBUG
            }
        }
    }
}

void ggml_compute_forward_soft_max(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_soft_max_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}


// ggml_compute_forward_soft_max_ext_back

static void ggml_compute_forward_soft_max_ext_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(ggml_is_contiguous(src1));
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_are_same_shape(src1, dst));

    float scale    = 1.0f;
    float max_bias = 0.0f;

    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));

    GGML_ASSERT(max_bias == 0.0f);

    // TODO: handle transposed/permuted matrices

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float *dy = (float *)((char *) src0->data + i1*src0->nb[1]);
        float *y  = (float *)((char *) src1->data + i1*src1->nb[1]);
        float *dx = (float *)((char *) dst->data  + i1*dst->nb[1]);

#ifndef NDEBUG
        for (int i = 0; i < nc; ++i) {
            //printf("p[%d] = %f\n", i, p[i]);
            assert(!isnan(dy[i]));
            assert(!isnan(y[i]));
        }
#endif // NDEBUG
        // Jii = yi - yi*yi
        // Jij = -yi*yj
        // J = diag(y)-y.T*y
        // dx = J * dy
        // dxk = sum_i(Jki * dyi)
        // dxk = sum_i(-yk*yi * dyi) - (-yk*yk)*dyk + (yk - yk*yk)*dyk
        // dxk = sum_i(-yk*yi * dyi) + yk*yk*dyk + yk*dyk - yk*yk*dyk
        // dxk = sum_i(-yk*yi * dyi) + yk*dyk
        // dxk = -yk * sum_i(yi * dyi) + yk*dyk
        // dxk = -yk * dot(y, dy) + yk*dyk
        // dxk = yk * (- dot(y, dy) + dyk)
        // dxk = yk * (dyk - dot(y, dy))
        //
        // post-order:
        // dot_y_dy := dot(y, dy)
        // dx := dy
        // dx := dx - dot_y_dy
        // dx := dx * y

        // linear runtime, no additional memory
        float dot_y_dy = 0;
        ggml_vec_dot_f32(nc, &dot_y_dy, 0, y, 0, dy, 0, 1);
        for (int i = 0; i < nc; i++) {
            dx[i] = scale * (dy[i] - dot_y_dy) * y[i];
        }

#ifndef NDEBUG
        for (int i = 0; i < nc; ++i) {
            assert(!isnan(dx[i]));
            assert(!isinf(dx[i]));
        }
#endif // NDEBUG
    }
}

void ggml_compute_forward_soft_max_ext_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_soft_max_ext_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_clamp

static void ggml_compute_forward_clamp_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    float min;
    float max;
    memcpy(&min, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max, (float *) dst->op_params + 1, sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int n  = ggml_nrows(src0);
    const int nc = src0->ne[0];

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT( nb0 == sizeof(float));
    GGML_ASSERT(nb00 == sizeof(float));

    for (int j = ith; j < n; j += nth) {
        const int64_t i1 = j % ne01;
        const int64_t i2 = (j / ne01) % ne02;
        const int64_t i3 = j / (ne01*ne02);

        float * dst_ptr  = (float *) ((char *)  dst->data + i1*nb1  + i2*nb2  + i3*nb3);
        float * src0_ptr = (float *) ((char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03);

        for (int i = 0; i < nc; i++) {
            dst_ptr[i] = MAX(MIN(src0_ptr[i], max), min);
        }
    }
}

template <typename T>
static void ggml_compute_forward_clamp_half(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    float min;
    float max;
    memcpy(&min, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max, (float *) dst->op_params + 1, sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int n  = ggml_nrows(src0);
    const int nc = src0->ne[0];

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT( nb0 == sizeof(T));
    GGML_ASSERT(nb00 == sizeof(T));

    for (int j = ith; j < n; j += nth) {
        const int64_t i1 = j % ne01;
        const int64_t i2 = (j / ne01) % ne02;
        const int64_t i3 = j / (ne01*ne02);

        T * dst_ptr  = (T *) ((char *)  dst->data + i1*nb1  + i2*nb2  + i3*nb3);
        T * src0_ptr = (T *) ((char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03);

        for (int i = 0; i < nc; i++) {
            float v = type_conversion_table<T>::to_f32(src0_ptr[i]);
            dst_ptr[i] = type_conversion_table<T>::from_f32(MAX(MIN(v, max), min));
        }
    }
}

void ggml_compute_forward_clamp(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_clamp_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_clamp_half<ggml_fp16_t>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_clamp_half<ggml_bf16_t>(params, dst);
            } break;
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_T3_2:
        case GGML_TYPE_U27_1:
        case GGML_TYPE_U27_2:
        case GGML_TYPE_U81_1:
        case GGML_TYPE_U9_1:
        case GGML_TYPE_T3_1:
        case GGML_TYPE_T3_3:
        case GGML_TYPE_T3_4:
        case GGML_TYPE_U9_2:
        case GGML_TYPE_T3_6:
        case GGML_TYPE_U9_3:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_P5_0:
        case GGML_TYPE_P5_2:
        case GGML_TYPE_P5_4:
        case GGML_TYPE_T3_7:
        case GGML_TYPE_P5_1:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_Q8_K:
        case GGML_TYPE_I8:
        case GGML_TYPE_I16:
        case GGML_TYPE_I32:
        case GGML_TYPE_I64:
        case GGML_TYPE_F64:
        case GGML_TYPE_COUNT:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_rope

static float rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / MAX(0.001f, high - low);
    return 1 - MIN(1, MAX(0, y));
}

// YaRN algorithm based on LlamaYaRNScaledRotaryEmbedding.py from https://github.com/jquesnelle/yarn
// MIT licensed. Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng.
static void rope_yarn(
    float theta_extrap, float freq_scale, float corr_dims[2], int64_t i0, float ext_factor, float mscale,
    float * cos_theta, float * sin_theta) {
    // Get n-d rotational scaling corrected for extrapolation
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = rope_yarn_ramp(corr_dims[0], corr_dims[1], i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;

        // Get n-d magnitude scaling corrected for interpolation
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    *cos_theta = cosf(theta) * mscale;
    *sin_theta = sinf(theta) * mscale;
}

static void ggml_rope_cache_init(
     float theta_base, float freq_scale, const float * freq_factors, float corr_dims[2], int64_t ne0, float ext_factor, float mscale,
     float * cache, float sin_sign, float theta_scale) {
    // ref: https://github.com/jquesnelle/yarn/blob/master/scaled_rope/LlamaYaRNScaledRotaryEmbedding.py
    float theta = theta_base;
    for (int64_t i0 = 0; i0 < ne0; i0 += 2) {
        const float ff = freq_factors ? freq_factors[i0/2] : 1.0f;
        rope_yarn(
            theta/ff, freq_scale, corr_dims, i0, ext_factor, mscale, &cache[i0 + 0], &cache[i0 + 1]
        );
        cache[i0 + 1] *= sin_sign;

        theta *= theta_scale;
    }
}

static void ggml_mrope_cache_init(
     float theta_base_t, float theta_base_h, float theta_base_w, float theta_base_e, int sections[4], bool is_imrope, bool indep_sects,
     float freq_scale, const float * freq_factors, float corr_dims[2], int64_t ne0, float ext_factor, float mscale,
     float * cache, float sin_sign, float theta_scale) {
    // ref: https://github.com/jquesnelle/yarn/blob/master/scaled_rope/LlamaYaRNScaledRotaryEmbedding.py
    float theta_t = theta_base_t;
    float theta_h = theta_base_h;
    float theta_w = theta_base_w;
    float theta_e = theta_base_e;  // extra position id for vision encoder
    int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
    int sec_w = sections[1] + sections[0];
    int sec_e = sections[2] + sec_w;
    GGML_ASSERT(sect_dims <= ne0);

    for (int64_t i0 = 0; i0 < ne0; i0 += 2) {
        const float ff = freq_factors ? freq_factors[i0/2] : 1.0f;

        int sector = (i0 / 2) % sect_dims;
        if (indep_sects) {
            // compute theta independently for each dim sections
            // (i.e. reset corresponding theta when `i0` go from one section to another)
            if (sector == 0) {
                theta_t = theta_base_t;
            }
            else if (sector == sections[0]) {
                theta_h = theta_base_h;;
            }
            else if (sector == sec_w) {
                theta_w = theta_base_w;
            }
            else if (sector == sec_e) {
                theta_e = theta_base_e;
            }
        }

        float theta = theta_t;
        if (is_imrope) { // qwen3vl apply interleaved mrope
            if (sector % 3 == 1 && sector < 3 * sections[1]) {
                theta = theta_h;
            } else if (sector % 3 == 2 && sector < 3 * sections[2]) {
                theta = theta_w;
            } else if (sector % 3 == 0 && sector < 3 * sections[0]) {
                theta = theta_t;
            } else {
                theta = theta_e;
            }
        } else {
            if (sector >= sections[0] && sector < sec_w) {
                theta = theta_h;
            }
            else if (sector >= sec_w && sector < sec_w + sections[2]) {
                theta = theta_w;
            }
            else if (sector >= sec_w + sections[2]) {
                theta = theta_e;
            }
        }

        rope_yarn(
            theta/ff, freq_scale, corr_dims, i0, ext_factor, mscale, &cache[i0 + 0], &cache[i0 + 1]
        );
        cache[i0 + 1] *= sin_sign;

        theta_t *= theta_scale;
        theta_w *= theta_scale;
        theta_h *= theta_scale;
        theta_e *= theta_scale;
    }
}


template<typename T>
static void rotate_pairs(const int64_t n, const int64_t n_offset, const float * cache, const T * src_data, T * dst_data, const int scale = 2) {
  for (int64_t i0 = 0; i0 < n; i0 += 2) {
    const int64_t ic = i0/scale; // hack for GGML_ROPE_TYPE_NORMAL, where we need ic = i0; for all other cases, ic = i0/2

    const float cos_theta = cache[i0 + 0];
    const float sin_theta = cache[i0 + 1];

    const T * const src = src_data + ic;
    T * dst             = dst_data + ic;

    const float x0 = type_conversion_table<T>::to_f32(src[0]);
    const float x1 = type_conversion_table<T>::to_f32(src[n_offset]);

    dst[0]        = type_conversion_table<T>::from_f32(x0*cos_theta - x1*sin_theta);
    dst[n_offset] = type_conversion_table<T>::from_f32(x0*sin_theta + x1*cos_theta);
  }
}

template<typename T> //float, ggml_fp16_t or ggml_bf16_t
static void ggml_compute_forward_rope_flt(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        const bool forward) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(src1->type == GGML_TYPE_I32);

    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    int sections[4];

    //const int n_past     = ((int32_t *) dst->op_params)[0];
    const int n_dims     = ((int32_t *) dst->op_params)[1];
    const int mode       = ((int32_t *) dst->op_params)[2];
    const int n_ctx_orig = ((int32_t *) dst->op_params)[4];
    const bool truncate = ggml_rope_get_truncate(dst);

    memcpy(&freq_base,   (int32_t *) dst->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (int32_t *) dst->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (int32_t *) dst->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (int32_t *) dst->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (int32_t *) dst->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (int32_t *) dst->op_params + 10, sizeof(float));
    memcpy(&sections,    (int32_t *) dst->op_params + 11, sizeof(int)*4);

    const int n_offs = ((int32_t *) dst->op_params)[15];

    GGML_TENSOR_UNARY_OP_LOCALS

    //printf("ne0: %d, ne1: %d, ne2: %d, ne3: %d\n", ne0, ne1, ne2, ne3);
    //printf("n_past = %d, ne2 = %d\n", n_past, ne2);

    GGML_ASSERT(nb0 == nb00);
    GGML_ASSERT(nb0 == sizeof(T));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr = ggml_nrows(dst);

    GGML_ASSERT(n_dims <= ne0);
    GGML_ASSERT(n_dims % 2 == 0);

    GGML_ASSERT(n_offs >= 0);
    GGML_ASSERT(n_offs % 2 == 0);
    GGML_ASSERT(n_offs + n_dims <= ne0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    // row index used to determine which thread to use
    int ir = 0;

    const float theta_scale = powf(freq_base, -2.0f/n_dims);

    float corr_dims[2];
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, truncate, corr_dims);

    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE; // qwen3vl apply interleaved mrope
    const bool mrope_used = mode & GGML_ROPE_TYPE_MROPE;  // ggml_rope_multi, note: also true for vision (24 & 8 == true) and for imrope
    const bool is_vision = mode == GGML_ROPE_TYPE_VISION;

    if (mrope_used) {
        GGML_ASSERT(sections[0] > 0 || sections[1] > 0 || sections[2] > 0);
    }

    if (is_vision) {
        GGML_ASSERT(n_dims == ne0/2);
        GGML_ASSERT(n_offs == 0);
    }

    const float * freq_factors = NULL;
    if (src2 != NULL) {
        GGML_ASSERT(src2->type == GGML_TYPE_F32);
        GGML_ASSERT(src2->ne[0] >= n_dims / 2);
        freq_factors = (const float *) src2->data;
    }

    // backward process uses inverse rotation by cos and sin.
    // cos and sin build a rotation matrix, where the inverse is the transpose.
    // this essentially just switches the sign of sin.
    const float sin_sign = forward ? 1.0f : -1.0f;

    const int32_t * pos = (const int32_t *) src1->data;

    int64_t last_i2 = -1;

    for (int64_t i3 = 0; i3 < ne3; i3++) { // batch
        for (int64_t i2 = 0; i2 < ne2; i2++) { // seq-len
            for (int64_t i1 = 0; i1 < ne1; i1++) { // attn-heads
                if (ir++ < ir0) continue; // skip rows mapped to other threads
                if (ir   > ir1) break;

                float * cache = (float *) params->wdata + (ne0 + CACHE_LINE_SIZE_F32)*ith;
                if (last_i2 != i2) {
                    if (!mrope_used) {
                        const int64_t p = pos[i2];
                        ggml_rope_cache_init(p, freq_scale, freq_factors, corr_dims, ne0, ext_factor, attn_factor, cache, sin_sign, theta_scale);
                    }
                    else {
                        const int64_t p_t = pos[i2];
                        const int64_t p_h = pos[i2 + ne2];
                        const int64_t p_w = pos[i2 + ne2 * 2];
                        const int64_t p_e = pos[i2 + ne2 * 3];
                        ggml_mrope_cache_init(
                            p_t, p_h, p_w, p_e, sections, is_imrope, is_vision,
                            freq_scale, freq_factors, corr_dims, ne0, ext_factor, attn_factor, cache, sin_sign, theta_scale);
                    }

                    last_i2 = i2;
                }

                T * src = (T *)((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);
                T * dst_data  = (T *)((char *)  dst->data + i3*nb3  + i2*nb2  + i1*nb1);

                switch (mode) {
                    case GGML_ROPE_TYPE_NORMAL:
                        rotate_pairs<T>(n_dims, 1, cache, src + n_offs, dst_data + n_offs, 1);
                        break;
                    case GGML_ROPE_TYPE_NEOX:
                    case GGML_ROPE_TYPE_MROPE:
                    case GGML_ROPE_TYPE_IMROPE:
                        rotate_pairs<T>(n_dims, n_dims/2, cache, src + n_offs, dst_data + n_offs);
                        break;
                    case GGML_ROPE_TYPE_VISION:
                        rotate_pairs<T>(ne0, n_dims, cache, src, dst_data);
                        break;
                    default:
                        GGML_ABORT("rope type not supported");
                }

                if (!is_vision) {
                    // fill the remain channels with data from src tensor
                    for (int64_t i0 = 0; i0 < ne0; i0 += 2) {
                        if (i0 == n_offs) {
                            i0 += n_dims - 2; // skip the rotated channels
                            continue;
                        }
                        const T * const src = (T *)((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01 + i0*nb00);
                        T * dst_data  = (T *)((char *)  dst->data + i3*nb3  + i2*nb2  + i1*nb1  + i0*nb0);

                        dst_data[0] = src[0];
                        dst_data[1] = src[1];
                    }
                }
            } //attn-heads
        }
    }
}

void ggml_compute_forward_rope(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_rope_flt<ggml_fp16_t>(params, dst, true);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_rope_flt<ggml_bf16_t>(params, dst, true);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rope_flt<float>(params, dst, true);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_rope_back

void ggml_compute_forward_rope_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_rope_flt<ggml_fp16_t>(params, dst, false);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_rope_flt<ggml_bf16_t>(params, dst, false);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rope_flt<float>(params, dst, false);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_conv_transpose_1d

static void ggml_compute_forward_conv_transpose_1d_f16_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_ASSERT(nb00 == sizeof(ggml_fp16_t));
    GGML_ASSERT(nb10 == sizeof(float));

    if (ith == 0) {
        memset(params->wdata, 0, params->wsize);

        // permute source data (src1) from (L x Cin) to (Cin x L)
        {
            float * const wdata = (float *) params->wdata + 0;
            float * dst_data = wdata;

            for (int64_t i11 = 0; i11 < ne11; i11++) {
                const float * const src = (float *)((char *) src1->data + i11*nb11);
                for (int64_t i10 = 0; i10 < ne10; i10++) {
                    dst_data[i10*ne11 + i11] = src[i10];
                }
            }
        }

        // permute kernel data (src0) from (K x Cout x Cin) to (Cin x K x Cout)
        {
            ggml_fp16_t * const wdata = (ggml_fp16_t *)((char *) params->wdata + ne10*ne11*sizeof(float));

            for (int64_t i02 = 0; i02 < ne02; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    const ggml_fp16_t * const src = (ggml_fp16_t *)((char *) src0->data + i02*nb02 + i01*nb01);
                    ggml_fp16_t * dst_data = wdata + i01*ne00*ne02;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        dst_data[i00*ne02 + i02] = src[i00];
                    }
                }
            }
        }

        // need to zero dst since we are accumulating into it
        memset(dst->data, 0, ggml_nbytes(dst));
    }
    ggml_barrier(params->threadpool);

    const int32_t s0 = ((const int32_t*)(dst->op_params))[0];

    // total rows in dst
    const int nr = ne1;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    float * const wdata_src = (float *) params->wdata + 0;
    ggml_fp16_t * const wdata_kernel = (ggml_fp16_t *)((char *) params->wdata + ne10*ne11*sizeof(float));

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * dst_data = (float *)((char *) dst->data + i1*nb1);
        ggml_fp16_t * wdata_kernel_row = wdata_kernel + i1*ne02*ne00;
        for (int i10 = 0; i10 < ne10; i10++) {
            const int i1n = i10*ne11;
            for (int i00 = 0; i00 < ne00; i00++) {
                float v = 0;
                ggml_vec_dot_f16_f32(ne02, &v, 0,
                        wdata_kernel_row + i00*ne02, 0,
                        wdata_src + i1n, 0, 1);
                dst_data[i10*s0 + i00] += v;
            }
        }
    }
}

static void ggml_compute_forward_conv_transpose_1d_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const int nk = ne00*ne01*ne02;

    GGML_ASSERT(nb00 == sizeof(float));
    GGML_ASSERT(nb10 == sizeof(float));

    if (ith == 0) {
        memset(params->wdata, 0, params->wsize);

        // prepare kernel data (src0) from (K x Cout x Cin) to (Cin x K x Cout)
        {
            float * const wdata = (float *) params->wdata + 0;

            for (int64_t i02 = 0; i02 < ne02; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    const float * const src = (float *)((char *) src0->data + i02*nb02 + i01*nb01);
                    float * dst_data = wdata + i01*ne00*ne02;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        dst_data[i00*ne02 + i02] = src[i00];
                    }
                }
            }
        }

        // prepare source data (src1)
        {
            float * const wdata = (float *) params->wdata + nk;
            float * dst_data = wdata;

            for (int64_t i11 = 0; i11 < ne11; i11++) {
                const float * const src = (float *)((char *) src1->data + i11*nb11);
                for (int64_t i10 = 0; i10 < ne10; i10++) {
                    dst_data[i10*ne11 + i11] = src[i10];
                }
            }
        }

        // need to zero dst since we are accumulating into it
        memset(dst->data, 0, ggml_nbytes(dst));
    }
    ggml_barrier(params->threadpool);

    const int32_t s0 = ((const int32_t*)(dst->op_params))[0];

    // total rows in dst
    const int nr = ne1;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    float * const wdata     = (float *) params->wdata + 0;
    float * const wdata_src = wdata + nk;

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * dst_data = (float *)((char *) dst->data + i1*nb1);
        float * wdata_kernel = wdata + i1*ne02*ne00;
        for (int i10 = 0; i10 < ne10; i10++) {
            const int i1n = i10*ne11;
            for (int i00 = 0; i00 < ne00; i00++) {
                float v = 0;
                ggml_vec_dot_f32(ne02, &v, 0,
                        wdata_src + i1n, 0,
                        wdata_kernel + i00*ne02, 0, 1);
                dst_data[i10*s0 + i00] += v;
            }
        }
    }
}

void ggml_compute_forward_conv_transpose_1d(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_conv_transpose_1d_f16_f32(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_conv_transpose_1d_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_mul_mat_few

#if !defined(__riscv_v)

template <int K>
static void ggml_mul_mat_few_rows(const ggml_bf16_t * w, const float * x, float * y, const int64_t n) {
    float wf[K];
    for (int k = 0; k < K; ++k) {
        wf[k] = GGML_BF16_TO_FP32(w[k]);
    }
    for (int64_t j = 0; j < n; ++j) {
        ggml_float sum = 0.0;
        for (int k = 0; k < K; ++k) {
            sum += (ggml_float) (wf[k]*x[j*K + k]);
        }
        y[j] = (float) sum;
    }
}

#endif

// fork: MUL_MAT of one BF16 row of a few elements a matrix by many F32 rows: a depthwise convolution, after IM2COL. The rows are
// too short for the vectors of ggml_vec_dot_bf16, so its rule holds: src1 rounded to BF16, the products added up in order in double
// precision. Returns false if it does not apply.
bool ggml_compute_forward_mul_mat_few(const ggml_compute_params * params, ggml_tensor * dst) {
#if !defined(__riscv_v)
    static constexpr int64_t K_MAX = 7;
    static constexpr int64_t N_MAX = 256;

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (src0->type != GGML_TYPE_BF16 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || src0->ne[0] < 1 || src0->ne[0] > K_MAX || src0->ne[1] != 1 || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nr = ne11*ne12*ne13;
    const int64_t r1 = nr*(params->ith + 1)/params->nth;

    for (int64_t r = nr*params->ith/params->nth; r < r1; r += N_MAX) {
        const int64_t n = MIN(N_MAX, r1 - r);

        ggml_bf16_t xb[N_MAX*K_MAX];
        float       x [N_MAX*K_MAX];
        ggml_cpu_fp32_to_bf16((const float *) src1->data + r*ne00, xb, n*ne00);
        ggml_cpu_bf16_to_fp32(xb, x, n*ne00);

        // the rows of one matrix at a time
        for (int64_t j = 0, m = 0; j < n; j += m) {
            m = MIN(ne11 - (r + j)%ne11, n - j);

            const int64_t i2 = (r + j)/ne11%ne12;
            const int64_t i3 = (r + j)/ne11/ne12;

            const ggml_bf16_t * w = (const ggml_bf16_t *) ((const char *) src0->data + i2/(ne12/ne02)*nb02 + i3/(ne13/ne03)*nb03);
            float             * y = (float *) dst->data + r + j;
            switch (ne00) {
                case 1: ggml_mul_mat_few_rows<1>(w, x + j*ne00, y, m); break;
                case 2: ggml_mul_mat_few_rows<2>(w, x + j*ne00, y, m); break;
                case 3: ggml_mul_mat_few_rows<3>(w, x + j*ne00, y, m); break;
                case 4: ggml_mul_mat_few_rows<4>(w, x + j*ne00, y, m); break;
                case 5: ggml_mul_mat_few_rows<5>(w, x + j*ne00, y, m); break;
                case 6: ggml_mul_mat_few_rows<6>(w, x + j*ne00, y, m); break;
                case 7: ggml_mul_mat_few_rows<7>(w, x + j*ne00, y, m); break;
                default: GGML_ABORT("fatal error");
            }
        }
    }
    return true;
#else
    GGML_UNUSED(params);
    GGML_UNUSED(dst);
    return false;
#endif
}

// y[i][k] = x[i*s0 + k*d0] for n places and KW elements of the kernel
static void ggml_im2col_places_f32(const int64_t n, float * GGML_RESTRICT y, const float * GGML_RESTRICT x, const int64_t KW, const int64_t s0, const int64_t d0) {
    if (KW == 4 && s0 == 1) {
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t k = 0; k < 4; ++k) {
                y[i*4 + k] = x[i + k*d0];
            }
        }
        return;
    }
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t k = 0; k < KW; ++k) {
            y[i*KW + k] = x[i*s0 + k*d0];
        }
    }
}

// ggml_compute_forward_im2col_impl
// src0: kernel [OC, IC, KH, KW]
// src1: image [N, IC, IH, IW], elements read as TSRC
// dst:  result [N, OH, OW, IC*KH*KW], elements written as TDST
template <typename TSRC, typename TDST>
static void ggml_compute_forward_im2col_impl(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t s1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[2];
    const int32_t p1 = ((const int32_t *)(dst->op_params))[3];
    const int32_t d0 = ((const int32_t *)(dst->op_params))[4];
    const int32_t d1 = ((const int32_t *)(dst->op_params))[5];
    const bool is_2D = ((const int32_t *)(dst->op_params))[6] == 1;

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t N  = is_2D ? ne13 : ne12;
    const int64_t IC = is_2D ? ne12 : ne11;
    const int64_t IH = is_2D ? ne11 : 1;
    const int64_t IW = ne10;

    const int64_t KH = is_2D ? ne01 : 1;
    const int64_t KW = ne00;

    const int64_t OH = is_2D ? ne2 : 1;
    const int64_t OW = ne1;

    int ofs0 = is_2D ? nb13 : nb12;
    int ofs1 = is_2D ? nb12 : nb11;

    GGML_ASSERT(nb10 == sizeof(TSRC));

    // im2col: [N, IC, IH, IW] => [N, OH, OW, IC*KH*KW]
    {
        TDST * const wdata = (TDST *) dst->data;

        // fork: the threads share the longer of the two: the channels or the places of the kernel (a depthwise convolution has
        // one channel)
        const int64_t n_place  = N*OH*OW;
        const bool    by_place = n_place > IC;
        const int64_t place0   = by_place ? n_place*ith/nth       : 0;
        const int64_t place1   = by_place ? n_place*(ith + 1)/nth : n_place;
        const int64_t iic0     = by_place ? 0 : ith;
        const int64_t diic     = by_place ? 1 : nth;

        for (int64_t in = 0; in < N; in++) {
            for (int64_t ioh = 0; ioh < OH; ioh++) { // 1
                const int64_t row = (in*OH + ioh)*OW;
                for (int64_t iow = MAX(0, place0 - row); iow < MIN(OW, place1 - row); iow++) {
                    // fork: a kernel of one row over one channel: the places at which all of it lies inside the image, side by side
                    if constexpr (std::is_same_v<TSRC, float> && std::is_same_v<TDST, float>) {
                        const int64_t ix   = iow*s0 - p0;
                        const int64_t rest = IW - 1 - (ix + (KW - 1)*d0);
                        if (IC*KH == 1 && ix >= 0 && rest >= 0 && ioh*s1 >= p1 && ioh*s1 - p1 < IH) {
                            const int64_t n = MIN(MIN(OW, place1 - row) - iow, rest/s0 + 1);
                            const float * x = (const float *) ((const char *) src1->data + in*ofs0) + (ioh*s1 - p1)*IW + ix;
                            ggml_im2col_places_f32(n, wdata + (row + iow)*KW, x, KW, s0, d0);
                            iow += n - 1;
                            continue;
                        }
                    }

                    for (int64_t iic = iic0; iic < IC; iic += diic) {

                        // micro kernel
                        TDST * dst_data = wdata + (in*OH*OW + ioh*OW + iow)*(IC*KH*KW); // [IC, KH, KW]
                        const TSRC * const src_data = (const TSRC *)((char *) src1->data + in*ofs0 + iic*ofs1); // [IH, IW]

                        for (int64_t ikh = 0; ikh < KH; ikh++) {  // 1
                            for (int64_t ikw = 0; ikw < KW; ikw++) {
                                const int64_t iiw = iow*s0 + ikw*d0 - p0;
                                const int64_t iih = ioh*s1 + ikh*d1 - p1;

                                if (iih < 0 || iih >= IH || iiw < 0 || iiw >= IW) {
                                    dst_data[iic*(KH*KW) + ikh*KW + ikw] = TDST();
                                } else {
                                    if constexpr (std::is_same_v<TSRC, TDST>) {
                                        dst_data[iic*(KH*KW) + ikh*KW + ikw] = src_data[iih*IW + iiw];
                                    } else if constexpr (std::is_same_v<TSRC, float> && std::is_same_v<TDST, ggml_fp16_t>) {
                                        dst_data[iic*(KH*KW) + ikh*KW + ikw] = GGML_CPU_FP32_TO_FP16(src_data[iih*IW + iiw]);
                                    } else if constexpr (std::is_same_v<TSRC, float> && std::is_same_v<TDST, ggml_bf16_t>) {
                                        dst_data[iic*(KH*KW) + ikh*KW + ikw] = GGML_FP32_TO_BF16(src_data[iih*IW + iiw]);
                                    } else {
                                        dst_data[iic*(KH*KW) + ikh*KW + ikw] = type_conversion_table<TDST>::from_f32(
                                            type_conversion_table<TSRC>::to_f32(src_data[iih*IW + iiw]));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_im2col(
        const ggml_compute_params * params,
              ggml_tensor * dst) {
    const enum ggml_type src1_type = dst->src[1]->type;

    switch (dst->type) {
        case GGML_TYPE_F32:
            {
                GGML_ASSERT(src1_type == GGML_TYPE_F32);
                ggml_compute_forward_im2col_impl<float, float>(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                if (src1_type == GGML_TYPE_F16) {
                    ggml_compute_forward_im2col_impl<ggml_fp16_t, ggml_fp16_t>(params, dst);
                } else {
                    GGML_ASSERT(src1_type == GGML_TYPE_F32);
                    ggml_compute_forward_im2col_impl<float, ggml_fp16_t>(params, dst);
                }
            } break;
        case GGML_TYPE_BF16:
            {
                GGML_ASSERT(src1_type == GGML_TYPE_F32);
                ggml_compute_forward_im2col_impl<float, ggml_bf16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_im2col_back_f32

void ggml_compute_forward_im2col_back_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0]; // gradients of forward pass output
    const ggml_tensor * src1 = dst->src[1]; // convolution kernel

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t s1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[2];
    const int32_t p1 = ((const int32_t *)(dst->op_params))[3];
    const int32_t d0 = ((const int32_t *)(dst->op_params))[4];
    const int32_t d1 = ((const int32_t *)(dst->op_params))[5];
    const bool is_2D = ((const int32_t *)(dst->op_params))[6] == 1;

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t N  = is_2D ? ne3 : ne2;
    const int64_t IC = is_2D ? ne2 : ne1;
    const int64_t IH = is_2D ? ne1 : 1;
    const int64_t IW = ne0;

    const int64_t KH = is_2D ? ne11 : 1;
    const int64_t KW = ne10;

    const int64_t OH = is_2D ? ne02 : 1;
    const int64_t OW = ne01;

    int ofs0 = is_2D ? nb3 : nb2;
    int ofs1 = is_2D ? nb2 : nb1;

    GGML_ASSERT(nb0  == sizeof(float));

    // im2col: [N, IC, IH, IW] => [N, OH, OW, IC*KH*KW]
    {
        float * const wdata = (float *) dst->data;

        for (int64_t in = 0; in < N; in++) {
            for (int64_t iic = ith; iic < IC; iic += nth) {
                for (int64_t iih = 0; iih < IH; iih++) {
                    for (int64_t iiw = 0; iiw < IW; iiw++) {

                        // micro kernel
                        float grad = 0.0f;
                        for (int64_t ikh = 0; ikh < KH; ikh++) {
                            for (int64_t ikw = 0; ikw < KW; ikw++) {
                                // For s0 > 1 some values were skipped over in the forward pass.
                                // These values have tmpw % s0 != 0 and need to be skipped in the backwards pass as well.
                                const int64_t tmpw = (iiw + p0 - ikw*d0);
                                if (tmpw % s0 != 0) {
                                    continue;
                                }
                                const int64_t iow = tmpw / s0;

                                // Equivalent logic as above except for s1.
                                int64_t ioh;
                                if (is_2D) {
                                    const int64_t tmph = iih + p1 - ikh*d1;

                                    if (tmph % s1 != 0) {
                                        continue;
                                    }

                                    ioh = tmph / s1;
                                } else {
                                    ioh = 0;
                                }

                                if (iow < 0 || iow >= OW || ioh < 0 || ioh >= OH) {
                                    continue;
                                }

                                const float * const grad_in = (const float *) src0->data
                                    + (in*OH*OW + ioh*OW + iow)*(IC*KH*KW); // [IC, KH, KW]
                                grad += grad_in[iic*(KH*KW) + ikh*KW + ikw];
                            }
                        }
                        float * dst_data = (float *)((char *) wdata + (in*ofs0 + iic*ofs1)); // [IH, IW]
                        dst_data[iih*IW + iiw] = grad;
                    }
                }
            }
        }
    }
}


// ggml_compute_forward_im2col_3d_f16
// src0: kernel [OC*IC, KD, KH, KW]
// src1: image [N*IC, ID, IH, IW]
// dst:  result [N*OD, OH, OW, IC * KD * KH * KW]
static void ggml_compute_forward_im2col_3d_f16(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F16);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t s1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t s2 = ((const int32_t *)(dst->op_params))[2];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[3];
    const int32_t p1 = ((const int32_t *)(dst->op_params))[4];
    const int32_t p2 = ((const int32_t *)(dst->op_params))[5];
    const int32_t d0 = ((const int32_t *)(dst->op_params))[6];
    const int32_t d1 = ((const int32_t *)(dst->op_params))[7];
    const int32_t d2 = ((const int32_t *)(dst->op_params))[8];
    const int32_t IC = ((const int32_t *)(dst->op_params))[9];


    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t N  = ne13 / IC;
    const int64_t ID = ne12;
    const int64_t IH = ne11;
    const int64_t IW = ne10;

    const int64_t OC = ne03 / IC;
    GGML_UNUSED(OC);
    const int64_t KD = ne02;
    const int64_t KH = ne01;
    const int64_t KW = ne00;

    const int64_t OD = ne3 / N;
    const int64_t OH = ne2;
    const int64_t OW = ne1;
    const int64_t OH_OW = OH*OW;
    const int64_t KD_KH_KW = KD*KH*KW;
    const int64_t KH_KW = KH*KW;
    const int64_t IC_KD_KH_KW = IC*KD*KH*KW;

    GGML_ASSERT(nb10 == sizeof(float));

    // im2col: [N*IC, ID, IH, IW] => [N*OD, OH, OW, IC * KD * KH * KW]
    {
        ggml_fp16_t * const wdata = (ggml_fp16_t *) dst->data;

        for (int64_t in = 0; in < N; in++) {
            for (int64_t iod = 0; iod < OD; iod++) {
                for (int64_t ioh = 0; ioh < OH; ioh++) {
                    for (int64_t iow = 0; iow < OW; iow++) {
                        for (int64_t iic = ith; iic < IC; iic += nth) {

                            // micro kernel
                            ggml_fp16_t * dst_data = wdata + (in*OD*OH_OW + iod*OH_OW + ioh*OW + iow)*IC_KD_KH_KW; // [IC, KD, KH, KW]
                            const float * const src_data = (const float *) ((const char *)src1->data + (in*IC + iic)*nb13); // [ID, IH, IW]

                            for (int64_t ikd = 0; ikd < KD; ikd++) {
                                for (int64_t ikh = 0; ikh < KH; ikh++) {
                                    for (int64_t ikw = 0; ikw < KW; ikw++) {
                                        const int64_t iiw = iow*s0 + ikw*d0 - p0;
                                        const int64_t iih = ioh*s1 + ikh*d1 - p1;
                                        const int64_t iid = iod*s2 + ikd*d2 - p2;

                                        if (iid < 0 || iid >= ID || iih < 0 || iih >= IH || iiw < 0 || iiw >= IW) {
                                            dst_data[iic*KD_KH_KW + ikd * KH_KW + ikh*KW + ikw] = 0;
                                        } else {
                                            const float * const s = (const float *) ((const char *)src_data + iid*nb12 + iih*nb11 + iiw*nb10); // [ID, IH, IW]
                                            dst_data[iic*KD_KH_KW + ikd * KH_KW + ikh*KW + ikw] = GGML_CPU_FP32_TO_FP16(*s);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// ggml_compute_forward_im2col_3d_f32
// src0: kernel [OC*IC, KD, KH, KW]
// src1: image [N*IC, ID, IH, IW]
// dst:  result [N*OD, OH, OW, IC * KD * KH * KW]
static void ggml_compute_forward_im2col_3d_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t s1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t s2 = ((const int32_t *)(dst->op_params))[2];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[3];
    const int32_t p1 = ((const int32_t *)(dst->op_params))[4];
    const int32_t p2 = ((const int32_t *)(dst->op_params))[5];
    const int32_t d0 = ((const int32_t *)(dst->op_params))[6];
    const int32_t d1 = ((const int32_t *)(dst->op_params))[7];
    const int32_t d2 = ((const int32_t *)(dst->op_params))[8];
    const int32_t IC = ((const int32_t *)(dst->op_params))[9];


    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t N  = ne13 / IC;
    const int64_t ID = ne12;
    const int64_t IH = ne11;
    const int64_t IW = ne10;

    const int64_t OC = ne03 / IC;
    GGML_UNUSED(OC);
    const int64_t KD = ne02;
    const int64_t KH = ne01;
    const int64_t KW = ne00;

    const int64_t OD = ne3 / N;
    const int64_t OH = ne2;
    const int64_t OW = ne1;

    const int64_t OH_OW = OH*OW;
    const int64_t KD_KH_KW = KD*KH*KW;
    const int64_t KH_KW = KH*KW;
    const int64_t IC_KD_KH_KW = IC*KD*KH*KW;

    GGML_ASSERT(nb10 == sizeof(float));

    // im2col: [N*IC, ID, IH, IW] => [N*OD, OH, OW, IC * KD * KH * KW]
    {
        float * const wdata = (float *) dst->data;

        for (int64_t in = 0; in < N; in++) {
            for (int64_t iod = 0; iod < OD; iod++) {
                for (int64_t ioh = 0; ioh < OH; ioh++) {
                    for (int64_t iow = 0; iow < OW; iow++) {
                        for (int64_t iic = ith; iic < IC; iic += nth) {

                            // micro kernel
                            float * dst_data = wdata + (in*OD*OH_OW + iod*OH_OW + ioh*OW + iow)*IC_KD_KH_KW; // [IC, KD, KH, KW]
                            const float * const src_data = (const float *) ((const char *)src1->data + (in*IC + iic)*nb13); // [ID, IH, IW]

                            for (int64_t ikd = 0; ikd < KD; ikd++) {
                                for (int64_t ikh = 0; ikh < KH; ikh++) {
                                    for (int64_t ikw = 0; ikw < KW; ikw++) {
                                        const int64_t iiw = iow*s0 + ikw*d0 - p0;
                                        const int64_t iih = ioh*s1 + ikh*d1 - p1;
                                        const int64_t iid = iod*s2 + ikd*d2 - p2;

                                        if (iid < 0 || iid >= ID || iih < 0 || iih >= IH || iiw < 0 || iiw >= IW || iid < 0 || iid >= ID) {
                                            dst_data[iic*KD_KH_KW + ikd * KH_KW + ikh*KW + ikw] = 0;
                                        } else {
                                            const float * const s = (const float *) ((const char *)src_data + iid*nb12 + iih*nb11 + iiw*nb10); // [ID, IH, IW]
                                            dst_data[iic*KD_KH_KW + ikd * KH_KW + ikh*KW + ikw] = *s;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}


void ggml_compute_forward_im2col_3d(
        const ggml_compute_params * params,
              ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_im2col_3d_f16(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_im2col_3d_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_call_mul_mat(ggml_type src0_type, ggml_type src1_type, const ggml_compute_params * params, int64_t m, int64_t n, int64_t k,
                              void * a, void * b, float * c) {
    const ggml_type_traits * traits0 = ggml_get_type_traits(src0_type);
    const ggml_type_traits * traits1 = ggml_get_type_traits(src1_type);
    struct ggml_tensor src1 = {};
    src1.type  = src1_type;
    src1.ne[0] = k;
    src1.ne[1] = m;
    src1.ne[2] = 1;
    src1.ne[3] = 1;
    src1.nb[0] = traits1->type_size;
    src1.nb[1] = k * traits1->type_size;
    src1.nb[2] = src1.nb[1];
    src1.nb[3] = src1.nb[2];
    src1.data  = a;

    struct ggml_tensor src0 = {};
    src0.type  = src0_type;
    src0.ne[0] = k;
    src0.ne[1] = n;
    src0.ne[2] = 1;
    src0.ne[3] = 1;
    src0.nb[0] = traits0->type_size;
    src0.nb[1] = k * traits0->type_size;
    src0.nb[2] = src0.nb[1];
    src0.nb[3] = src0.nb[2];
    src0.data  = b;

    struct ggml_tensor dst = {};
    dst.ne[0] = n;
    dst.ne[1] = m;
    dst.ne[2] = 1;
    dst.ne[3] = 1;
    dst.nb[0] = sizeof(float);
    dst.nb[1] = n * sizeof(float);
    dst.nb[2] = dst.nb[1];
    dst.nb[3] = dst.nb[2];
    dst.data  = c;
    dst.src[0] = &src0;
    dst.src[1] = &src1;

    ggml_compute_forward_mul_mat(params, &dst);
}

static inline int64_t ggml_wrap_around(int64_t coord, int64_t size) {
    return ((coord % size) + size) % size;
}

// ggml_compute_forward_col2im_1d
//
// Scatter-add columns [K*OC, T_in] -> signal [T_out, OC]
// where T_out = (T_in - 1)*s + K - 2*p.  Gather approach: each output reads ceil(K/s) inputs.
// Parallelized over the time axis so the split stays balanced whatever OC is.
// Supports F32, F16, BF16 input/output (same type), F32 accumulator.

template <typename elem_t>
static void ggml_compute_forward_col2im_1d_impl(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src = dst->src[0];  // [K*OC, T_in]

    GGML_ASSERT(ggml_is_contiguous(src));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t OC = ((const int32_t *)(dst->op_params))[1];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[2];

    const int64_t K_OC = src->ne[0];
    const int64_t T_in = src->ne[1];
    const int64_t K    = K_OC / OC;
    const int64_t T_out = dst->ne[0];

    const elem_t * col_data = (const elem_t *) src->data;
    elem_t       * dst_data = (elem_t *) dst->data;

    const int ith = params->ith;
    const int nth = params->nth;

    // Parallelize over the time axis: the split stays balanced whatever OC is,
    // down to OC = 1 for mono audio, and threads read disjoint column bands
    const int64_t dr = (T_out + nth - 1) / nth;
    const int64_t it0 = dr * ith;
    const int64_t it1 = it0 + dr < T_out ? it0 + dr : T_out;

    for (int64_t oc = 0; oc < OC; oc++) {
        for (int64_t t_out = it0; t_out < it1; t_out++) {
            const int64_t t_abs = t_out + p0;  // absolute position in uncropped signal
            // Gather: find all (t_in, k) where t_in * s + k == t_abs, 0 <= k < K
            int64_t t_in_min = (t_abs - K + 1 + s0 - 1) / s0;  // ceil((t_abs-K+1)/s)
            if (t_in_min < 0) t_in_min = 0;
            int64_t t_in_max = t_abs / s0;
            if (t_in_max >= T_in) t_in_max = T_in - 1;

            float sum = 0.0f;
            for (int64_t t_in = t_in_min; t_in <= t_in_max; t_in++) {
                int64_t k = t_abs - t_in * s0;
                if (k >= 0 && k < K) {
                    // col layout: [K*OC, T_in], element (oc*K+k, t_in)
                    sum += type_conversion_table<elem_t>::to_f32(col_data[(oc * K + k) + t_in * K_OC]);
                }
            }
            // dst layout: [T_out, OC], element (t_out, oc)
            dst_data[t_out + oc * T_out] = type_conversion_table<elem_t>::from_f32(sum);
        }
    }
}

void ggml_compute_forward_col2im_1d(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:  ggml_compute_forward_col2im_1d_impl<float>      (params, dst); break;
        case GGML_TYPE_F16:  ggml_compute_forward_col2im_1d_impl<ggml_fp16_t>(params, dst); break;
        case GGML_TYPE_BF16: ggml_compute_forward_col2im_1d_impl<ggml_bf16_t>(params, dst); break;
        default: GGML_ABORT("col2im_1d: unsupported type %d", dst->src[0]->type);
    }
}

// ggml_compute_forward_conv_2d


static void ggml_compute_forward_conv_2d_impl(const ggml_compute_params * params,
                                              const ggml_tensor *         kernel,  // [KW, KH, IC, OC]
                                              const ggml_tensor *         src,     // [W, H, C, N]
                                              ggml_tensor *               dst,     // [OW, OH, OC, N]
                                              ggml_type                   kernel_type) {

    GGML_ASSERT(ggml_is_contiguous(kernel));
    GGML_ASSERT(kernel_type == GGML_TYPE_F16 || kernel_type == GGML_TYPE_F32);
    GGML_ASSERT(kernel->type == kernel_type);

    const int32_t stride_x   = dst->op_params[0];
    const int32_t stride_y   = dst->op_params[1];
    const int32_t pad_x      = dst->op_params[2];
    const int32_t pad_y      = dst->op_params[3];
    const int32_t dilation_x = dst->op_params[4];
    const int32_t dilation_y = dst->op_params[5];

    const int64_t c_in  = src->ne[2];
    const int64_t c_out = kernel->ne[3];
    GGML_ASSERT(c_in == kernel->ne[2]);

    const int64_t src_w = src->ne[0];
    const int64_t src_h = src->ne[1];
    const int64_t knl_w = kernel->ne[0];
    const int64_t knl_h = kernel->ne[1];
    const int64_t dst_w = dst->ne[0];
    const int64_t dst_h = dst->ne[1];

    const float * src_data = (float *) src->data;
    void  * knl_data       = kernel->data;
    float * dst_data       = (float *) dst->data;

    const int64_t knl_n           = knl_w * knl_h * c_in;
    const int64_t patch_total     = dst->ne[3] * dst_w * dst_h;

    const int64_t space_per_patch   = knl_n * sizeof(float) + c_out * sizeof(float);
    const int64_t batch_size        = params->wsize / space_per_patch;
    const int64_t patches_per_batch = batch_size > 8 ? (batch_size / 8) * 8 : batch_size;
    const int64_t batch_n           = (patch_total + patches_per_batch - 1) / patches_per_batch;

    GGML_ASSERT(patches_per_batch > 0 && batch_size >= 1);

    void * tmp = params->wdata;

    for (int64_t batch_i = 0; batch_i < batch_n; ++batch_i) {

        const int64_t patch_start_batch = batch_i * patches_per_batch;
        const int64_t patch_end_batch   = std::min(patch_start_batch + patches_per_batch,
                                              patch_total);
        const int64_t patch_n           = patch_end_batch - patch_start_batch;

        const int64_t patch_per_thread  = (patch_n + params->nth - 1) / params->nth;
        const int64_t patch_start       = patch_start_batch + params->ith * patch_per_thread;
        const int64_t patch_end         = std::min(patch_start + patch_per_thread, patch_end_batch);

        //im2col for a patch
        for (int64_t p = patch_start; p < patch_end; ++p) {
            const int64_t  batch_n     =  p / (dst_w * dst_h);
            const int64_t  src_x       = (p / dst_w) % dst_h;
            const int64_t  src_y       =  p % dst_w;

            const float * src_base = (const float *)((const char *)src_data + batch_n * src->nb[3]);
            float *       dst_row  = (float *) tmp + (p % patches_per_batch) * knl_n;

            for (int64_t ic = 0; ic < c_in; ++ic) {
                for (int64_t ky = 0; ky < knl_h; ++ky) {
                    for (int64_t kx = 0; kx < knl_w; ++kx) {
                        const int64_t sy = src_x * stride_y + ky * dilation_y - pad_y;
                        const int64_t sx = src_y * stride_x + kx * dilation_x - pad_x;

                        int64_t dst_idx = ic * (knl_h * knl_w) + ky * knl_w + kx;

                        float src_val;
                        if (sy < 0 || sy >= src_h || sx < 0 || sx >= src_w) {
                            src_val = 0.0f;
                        } else {
                            const float * src_ptr = (const float *)((const char *)src_base + sx * src->nb[0] + sy * src->nb[1] + ic * src->nb[2]);
                            src_val               = *src_ptr;
                        }

                        dst_row[dst_idx] = src_val;
                    }
                }
            }
        }   // patches handled by this thread

        ggml_barrier(params->threadpool);

        float * gemm_output = (float *) ((char *) tmp + patches_per_batch * knl_n * sizeof(float));

        GGML_ASSERT(gemm_output + patch_n * c_out <= (float*)tmp + params->wsize);

        // GEMM: patches[patch_n, knl_n] × kernel[knl_n, c_out] = output[patch_n, c_out]
        ggml_call_mul_mat(kernel_type, GGML_TYPE_F32, params, patch_n, c_out, knl_n, tmp, knl_data, gemm_output);

        ggml_barrier(params->threadpool);


        //permute back [OC, N, OH, OW] to [N, OC, OH, OW]
        const int64_t permute_per_thread = (patch_n + params->nth - 1) / params->nth;
        const int64_t permute_start = params->ith * permute_per_thread;
        const int64_t permute_end = std::min(permute_start + permute_per_thread, patch_n);

        for (int64_t i = permute_start; i < permute_end; ++i) {
            const int64_t p       = patch_start_batch + i;
            const int64_t batch_n = p / (dst_w * dst_h);
            const int64_t dst_y   = (p / dst_w) % dst_h;
            const int64_t dst_x   = p % dst_w;

            for (int64_t oc = 0; oc < c_out; ++oc) {
                const float value = gemm_output[i * c_out + oc];
                float * dst_ptr = (float *)((char *)dst_data + dst_x * dst->nb[0] + dst_y * dst->nb[1] + oc * dst->nb[2] + batch_n * dst->nb[3]);
                *dst_ptr = value;
            }
        }
    }
}

void ggml_compute_forward_conv_2d(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    ggml_compute_forward_conv_2d_impl(params, src0, src1, dst, src0->type);
}

// ggml_compute_forward_conv_3d

static void ggml_compute_forward_conv_3d_impl(const ggml_compute_params * params,
                                              const ggml_tensor *         kernel,
                                              const ggml_tensor *         src,
                                              ggml_tensor *               dst,
                                              ggml_type                   kernel_type) {

    GGML_ASSERT(ggml_is_contiguous(kernel));
    GGML_ASSERT(kernel_type == GGML_TYPE_F16 || kernel_type == GGML_TYPE_F32);
    GGML_ASSERT(kernel->type == kernel_type);

    const int32_t s0 = dst->op_params[0];
    const int32_t s1 = dst->op_params[1];
    const int32_t s2 = dst->op_params[2];
    const int32_t p0 = dst->op_params[3];
    const int32_t p1 = dst->op_params[4];
    const int32_t p2 = dst->op_params[5];
    const int32_t d0 = dst->op_params[6];
    const int32_t d1 = dst->op_params[7];
    const int32_t d2 = dst->op_params[8];
    const int32_t c  = dst->op_params[9];
    const int32_t n  = dst->op_params[10];
    const int32_t oc = dst->op_params[11];

    const int64_t src_w = src->ne[0];
    const int64_t src_h = src->ne[1];
    const int64_t src_d = src->ne[2];
    const int64_t knl_w = kernel->ne[0];
    const int64_t knl_h = kernel->ne[1];
    const int64_t knl_d = kernel->ne[2];
    const int64_t dst_w = dst->ne[0];
    const int64_t dst_h = dst->ne[1];
    const int64_t dst_d = dst->ne[2];

    const float * src_data = (float *) src->data;
    void  * knl_data       = kernel->data;
    float * dst_data       = (float *) dst->data;

    const int64_t knl_n_per_channel = knl_w * knl_h * knl_d;
    const int64_t knl_n_total       = knl_n_per_channel * c;
    const int64_t patch_total       = n * dst_w * dst_h * dst_d;

    const int64_t space_per_patch   = knl_n_total * sizeof(float) + oc * sizeof(float);
    const int64_t batch_size        = params->wsize / space_per_patch;
    const int64_t patches_per_batch = batch_size > 8 ? (batch_size / 8) * 8 : batch_size;
    const int64_t batch_n           = (patch_total + patches_per_batch - 1) / patches_per_batch;

    GGML_ASSERT(patches_per_batch > 0 && batch_size >= 1);

    void * tmp = params->wdata;

    for (int64_t batch_i = 0; batch_i < batch_n; ++batch_i) {
        const int64_t patch_start_batch = batch_i * patches_per_batch;
        const int64_t patch_end_batch   = std::min(patch_start_batch + patches_per_batch, patch_total);
        const int64_t patch_n_in_batch  = patch_end_batch - patch_start_batch;

        const int64_t patch_per_thread  = (patch_n_in_batch + params->nth - 1) / params->nth;
        const int64_t patch_start       = patch_start_batch + params->ith * patch_per_thread;
        const int64_t patch_end         = std::min(patch_start + patch_per_thread, patch_end_batch);

        for (int64_t p = patch_start; p < patch_end; ++p) {
            const int64_t p_in_batch = p % (dst_w * dst_h * dst_d);
            const int64_t p_in_depth = p_in_batch % (dst_w * dst_h);
            const int64_t batch_idx  = p / (dst_w * dst_h * dst_d);
            const int64_t dst_z      = p_in_batch / (dst_w * dst_h);
            const int64_t dst_y      = p_in_depth / dst_w;
            const int64_t dst_x      = p_in_depth % dst_w;

            float * dst_row = (float *) tmp + (p % patches_per_batch) * knl_n_total;

            for (int64_t ic = 0; ic < c; ++ic) {
                for (int64_t kz = 0; kz < knl_d; ++kz) {
                    for (int64_t ky = 0; ky < knl_h; ++ky) {
                        for (int64_t kx = 0; kx < knl_w; ++kx) {
                            const int64_t sz = dst_z * s2 + kz * d2 - p2;
                            const int64_t sy = dst_y * s1 + ky * d1 - p1;
                            const int64_t sx = dst_x * s0 + kx * d0 - p0;

                            int64_t dst_idx = ic * knl_n_per_channel + kz * (knl_h * knl_w) + ky * knl_w + kx;

                            float src_val;
                            if (sz < 0 || sz >= src_d || sy < 0 || sy >= src_h || sx < 0 || sx >= src_w) {
                                src_val = 0.0f;
                            } else {
                                const int64_t cn_idx = batch_idx * c + ic;
                                const float * src_ptr = (const float *)((const char *)src_data + sx*src->nb[0] + sy*src->nb[1] + sz*src->nb[2] + cn_idx*src->nb[3]);
                                src_val = *src_ptr;
                            }

                            dst_row[dst_idx] = src_val;
                        }
                    }
                }
            }
        }

        ggml_barrier(params->threadpool);

        float * gemm_output = (float *) ((char *) tmp + patches_per_batch * knl_n_total * sizeof(float));
        ggml_call_mul_mat(kernel_type, GGML_TYPE_F32, params, patch_n_in_batch, oc, knl_n_total, tmp, knl_data, gemm_output);

        ggml_barrier(params->threadpool);

        const int64_t permute_per_thread = (patch_n_in_batch + params->nth - 1) / params->nth;
        const int64_t permute_start = params->ith * permute_per_thread;
        const int64_t permute_end = std::min(permute_start + permute_per_thread, patch_n_in_batch);

        for (int64_t i = permute_start; i < permute_end; ++i) {
            const int64_t p = patch_start_batch + i;
            const int64_t p_in_batch = p % (dst_w * dst_h * dst_d);
            const int64_t p_in_depth = p_in_batch % (dst_w * dst_h);
            const int64_t batch_idx  = p / (dst_w * dst_h * dst_d);
            const int64_t dst_z      = p_in_batch / (dst_w * dst_h);
            const int64_t dst_y      = p_in_depth / dst_w;
            const int64_t dst_x      = p_in_depth % dst_w;

            for (int64_t ioc = 0; ioc < oc; ++ioc) {
                const float value = gemm_output[i * oc + ioc];
                const int64_t ocn_idx = batch_idx * oc + ioc;
                float * dst_ptr = (float *)((char *)dst_data + dst_x*dst->nb[0] + dst_y*dst->nb[1] + dst_z*dst->nb[2] + ocn_idx*dst->nb[3]);
                *dst_ptr = value;
            }
        }
    }
}

void ggml_compute_forward_conv_3d(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    ggml_compute_forward_conv_3d_impl(params, src0, src1, dst, src0->type);
}

template <typename kernel_t>
static void ggml_compute_forward_conv_transpose_2d_impl(
    const ggml_compute_params * params,
          ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const int nsrc = ne10*ne11*ne12*ne13;

    GGML_ASSERT(nb00 == ggml_type_size(src0->type));
    GGML_ASSERT(nb10 == sizeof(float));

    if (ith == 0) {
        memset(params->wdata, 0, params->wsize);

        // permute source data (src1) from (Sw x Sh x Cin) to (Cin x Sw x Sh), for all batches
        {
            float * const wdata = (float *) params->wdata + 0;
            for (int i13 = 0; i13 < ne13; i13++) {
                float * const wdata_b = wdata + i13*ne10*ne11*ne12;
                for (int i12 = 0; i12 < ne12; i12++) {
                    for (int i11 = 0; i11 < ne11; i11++) {
                        const float * const src = (float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11);
                        float * dst_data = wdata_b + i11*ne10*ne12;
                        for (int i10 = 0; i10 < ne10; i10++) {
                            dst_data[i10*ne12 + i12] = src[i10];
                        }
                    }
                }
            }
        }

        // permute kernel data (src0) from (Kw x Kh x Cout x Cin) to (Cin x Kw x Kh x Cout)
        {
            kernel_t * const wdata = (kernel_t *)((char *) params->wdata + nsrc*sizeof(float));

            for (int64_t i03 = 0; i03 < ne03; i03++) {
                for (int64_t i02 = 0; i02 < ne02; i02++) {
                    const kernel_t * const src = (kernel_t *)((char *) src0->data + i03*nb03 + i02*nb02);
                    kernel_t * dst_data = wdata + i02*ne01*ne00*ne03;
                    for (int64_t i01 = 0; i01 < ne01; i01++) {
                        for (int64_t i00 = 0; i00 < ne00; i00++) {
                            dst_data[i01*ne00*ne03 + i00*ne03 + i03] = src[i01 * ne00 + i00];
                        }
                    }
                }
            }
        }

        memset(dst->data, 0, ggml_nbytes(dst));
    }
    ggml_barrier(params->threadpool);

    const int32_t stride = ggml_get_op_params_i32(dst, 0);

    // total patches in dst
    const int np = ne2;

    // patches per thread
    const int dp = (np + nth - 1)/nth;

    // patch range for this thread
    const int ip0 = dp*ith;
    const int ip1 = MIN(ip0 + dp, np);

    float * const wdata_src = (float *) params->wdata + 0;
    kernel_t * const wdata_kernel = (kernel_t *)((char *) params->wdata + nsrc*sizeof(float));

    for (int i2 = ip0; i2 < ip1; i2++) { // Cout
        kernel_t * wdata_kernel_c = wdata_kernel + i2*ne01*ne00*ne03;
        for (int i3 = 0; i3 < ne3; i3++) { // batch
            float * dst_data = (float *)((char *) dst->data + i3*nb3 + i2*nb2);
            float * wdata_src_b = wdata_src + i3*ne10*ne11*ne12;
            for (int i11 = 0; i11 < ne11; i11++) {
                for (int i10 = 0; i10 < ne10; i10++) {
                    const int i1n = i11*ne10*ne12 + i10*ne12;
                    for (int i01 = 0; i01 < ne01; i01++) {
                        for (int i00 = 0; i00 < ne00; i00++) {
                            float v = 0;
                            if constexpr (std::is_same_v<kernel_t, ggml_fp16_t>) {
                                ggml_vec_dot_f16_f32(ne03, &v, 0,
                                        wdata_kernel_c + i01*ne00*ne03 + i00*ne03, 0,
                                        wdata_src_b + i1n, 0, 1);
                            } else {
                                ggml_vec_dot_f32(ne03, &v, 0,
                                        wdata_kernel_c + i01*ne00*ne03 + i00*ne03, 0,
                                        wdata_src_b + i1n, 0, 1);
                            }
                            dst_data[(i11*stride + i01)*ne0 + i10*stride + i00] += v;
                        }
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_conv_transpose_2d(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_conv_transpose_2d_impl<ggml_fp16_t>(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_conv_transpose_2d_impl<float>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_conv_2d_dw

struct ggml_conv_2d_dw_params {
    int64_t channels;
    int64_t batch;
    int64_t src_w;
    int64_t src_h;
    int64_t dst_w;
    int64_t dst_h;
    int64_t knl_w;
    int64_t knl_h;
    int stride_x;
    int stride_y;
    int pad_x;
    int pad_y;
    int dilation_x;
    int dilation_y;
};

static inline float ggml_conv_2d_dw_knl_f32(const char * data, int64_t i, ggml_type type) {
    if (type == GGML_TYPE_F16) {
        return GGML_FP16_TO_FP32(((const ggml_fp16_t *)data)[i]);
    }
    if (type == GGML_TYPE_BF16) {
        return GGML_BF16_TO_FP32(((const ggml_bf16_t *)data)[i]);
    }
    return ((const float *)data)[i];
}

static void ggml_compute_forward_conv_2d_dw_cwhn(
        const ggml_compute_params * params,
        const ggml_tensor * src,
        const ggml_tensor * kernel,
        ggml_tensor * dst,
        const ggml_conv_2d_dw_params & p) {

    const int64_t c = p.channels;
    const char * knl_data = (const char *)kernel->data;
    const ggml_type knl_type = kernel->type;

    const int64_t rows_total = p.dst_h * p.batch;
    const int64_t rows_per_thread = (rows_total + params->nth - 1) / params->nth;
    const int64_t row_start = params->ith * rows_per_thread;
    const int64_t row_end = MIN(row_start + rows_per_thread, rows_total);

#ifdef GGML_SIMD
    int64_t c_pkg_end = 0;
    int64_t pkg_size = GGML_F32_EPR;
    if (knl_type == GGML_TYPE_F32) {
    #if defined(__ARM_FEATURE_SVE)
        pkg_size = svcntw();
    #else
        pkg_size = GGML_F32_EPR;
    #endif
        c_pkg_end = (c / pkg_size) * pkg_size;
    }
#else
    const int64_t c_pkg_end = 0;
#endif

    for (int64_t row = row_start; row < row_end; ++row) {
        const int64_t dst_y = row % p.dst_h;
        const float * src_data = (const float *)src->data + (row / p.dst_h) * p.src_w * p.src_h * c;
        for (int64_t dst_x = 0; dst_x < p.dst_w; ++dst_x) {
            float * dst_data = (float *)dst->data + (row * p.dst_w + dst_x) * c;
            const int64_t src_y_base = dst_y * p.stride_y - p.pad_y;
            const int64_t src_x_base = dst_x * p.stride_x - p.pad_x;

#ifdef GGML_SIMD
            for (int64_t c_i = 0; c_i < c_pkg_end; c_i += pkg_size) {
                GGML_F32_VEC sum = GGML_F32_VEC_ZERO;
                for (int64_t knl_y = 0; knl_y < p.knl_h; ++knl_y) {
                    const int64_t src_y = src_y_base + knl_y * p.dilation_y;
                    if (src_y < 0 || src_y >= p.src_h) {
                        continue;
                    }
                    for (int64_t knl_x = 0; knl_x < p.knl_w; ++knl_x) {
                        const int64_t src_x = src_x_base + knl_x * p.dilation_x;
                        if (src_x < 0 || src_x >= p.src_w) {
                            continue;
                        }
                        const float * kp = (const float *)knl_data + (knl_y * p.knl_w + knl_x) * c + c_i;
                        GGML_F32_VEC k = GGML_F32_VEC_LOAD(kp);
                        GGML_F32_VEC s = GGML_F32_VEC_LOAD(src_data + (src_y * p.src_w + src_x) * c + c_i);
                        sum = GGML_F32_VEC_FMA(sum, k, s);
                    }
                }
                GGML_F32_VEC_STORE(dst_data + c_i, sum);
            }
#endif
            for (int64_t c_i = c_pkg_end; c_i < c; ++c_i) {
                float sum = 0.0f;
                for (int64_t knl_y = 0; knl_y < p.knl_h; ++knl_y) {
                    const int64_t src_y = src_y_base + knl_y * p.dilation_y;
                    if (src_y < 0 || src_y >= p.src_h) {
                        continue;
                    }
                    for (int64_t knl_x = 0; knl_x < p.knl_w; ++knl_x) {
                        const int64_t src_x = src_x_base + knl_x * p.dilation_x;
                        if (src_x < 0 || src_x >= p.src_w) {
                            continue;
                        }
                        sum += ggml_conv_2d_dw_knl_f32(knl_data, (knl_y * p.knl_w + knl_x) * c + c_i, knl_type)
                             * src_data[(src_y * p.src_w + src_x) * c + c_i];
                    }
                }
                dst_data[c_i] = sum;
            }
        }
    }
}

static void ggml_compute_forward_conv_2d_dw_whcn(
        const ggml_compute_params * params,
        const ggml_tensor * src,
        const ggml_tensor * kernel,
        ggml_tensor * dst,
        const ggml_conv_2d_dw_params & p) {

    const int64_t n = p.channels * p.batch;
    const int64_t per_thread = (n + params->nth - 1) / params->nth;
    const int64_t start = params->ith * per_thread;
    const int64_t end = MIN(start + per_thread, n);
    const char * knl_base = (const char *)kernel->data;
    const ggml_type knl_type = kernel->type;

    for (int64_t i = start; i < end; ++i) {
        const int64_t knl_offset = (i % p.channels) * p.knl_w * p.knl_h;
        const float * src_data = (const float *)src->data + i * p.src_w * p.src_h;
        float * dst_data = (float *)dst->data + i * p.dst_w * p.dst_h;

        for (int64_t dst_y = 0; dst_y < p.dst_h; ++dst_y) {
            for (int64_t dst_x = 0; dst_x < p.dst_w; ++dst_x) {

                float sum = 0.0f;
                for (int64_t knl_y = 0; knl_y < p.knl_h; ++knl_y) {
                    const int64_t src_y = dst_y * p.stride_y + knl_y * p.dilation_y - p.pad_y;
                    if (src_y < 0 || src_y >= p.src_h) {
                        continue;
                    }
                    for (int64_t knl_x = 0; knl_x < p.knl_w; ++knl_x) {
                        const int64_t src_x = dst_x * p.stride_x + knl_x * p.dilation_x - p.pad_x;
                        if (src_x < 0 || src_x >= p.src_w) {
                            continue;
                        }
                        sum += ggml_conv_2d_dw_knl_f32(knl_base, knl_offset + knl_y * p.knl_w + knl_x, knl_type)
                             * src_data[src_y * p.src_w + src_x];
                    }
                }
                dst_data[dst_y * p.dst_w + dst_x] = sum;
            }
        }
    }
}

void ggml_compute_forward_conv_2d_dw(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * kernel = dst->src[0];
    const ggml_tensor * src = dst->src[1];
    ggml_conv_2d_dw_params p;
    p.channels = src->ne[2];
    p.batch = src->ne[3];
    p.src_w = src->ne[0];
    p.src_h = src->ne[1];
    p.dst_w = dst->ne[0];
    p.dst_h = dst->ne[1];
    p.knl_w = kernel->ne[0];
    p.knl_h = kernel->ne[1];
    p.stride_x = dst->op_params[0];
    p.stride_y = dst->op_params[1];
    p.pad_x = dst->op_params[2];
    p.pad_y = dst->op_params[3];
    p.dilation_x = dst->op_params[4];
    p.dilation_y = dst->op_params[5];

    GGML_ASSERT(kernel->type == GGML_TYPE_F32 || kernel->type == GGML_TYPE_F16 || kernel->type == GGML_TYPE_BF16);
    GGML_ASSERT(kernel->ne[3] == p.channels);
    GGML_ASSERT(dst->ne[3] == p.batch);

    if (ggml_is_contiguous(src)) {
        ggml_compute_forward_conv_2d_dw_whcn(params, src, kernel, dst, p);
    } else if (ggml_is_contiguous_channels(src)) {
        GGML_ASSERT(kernel->nb[0] >= kernel->nb[2] && kernel->nb[1] >= kernel->nb[0]);
        ggml_compute_forward_conv_2d_dw_cwhn(params, src, kernel, dst, p);
    } else {
        GGML_ABORT("non-contiguous memory layout not supported");
    }
}

// ggml_compute_forward_pool_1d_ksp
static void ggml_compute_forward_pool_1d_ksp(
        const ggml_compute_params * params,
        const ggml_op_pool op,
        const int k,
        const int s,
        const int p,
        ggml_tensor * dst) {

    const ggml_tensor * src = dst->src[0];

    assert(src->type == GGML_TYPE_F32 || src->type == GGML_TYPE_F16);

    if (params->ith != 0) {
        return;
    }

    const int64_t IW = src->ne[0];
    const int64_t OW = dst->ne[0];

    const int64_t nr = ggml_nrows(src);

    for (int64_t ir = 0; ir < nr; ++ir) {
        const char * srow_bytes =            (const char *) src->data + ir * src->nb[1];
        float      * drow       = (float *) ((      char *) dst->data + ir * dst->nb[1]);

        for (int64_t ow = 0; ow < OW; ++ow) {
            float res = 0;
            switch (op) {
                case GGML_OP_POOL_AVG: res = 0.0f;     break;
                case GGML_OP_POOL_MAX: res = -FLT_MAX; break;
                case GGML_OP_POOL_COUNT: GGML_ABORT("fatal error");
            }

            int count = 0;
            const int base = (int) ow * s - p;

            for (int ki = 0; ki < k; ++ki) {
                const int j = base + ki;
                if (j < 0 || j >= (int) IW) {
                    continue;
                }

                float v;
                if (src->type == GGML_TYPE_F32) {
                    v = ((const float *) srow_bytes)[j];
                } else {
                    v = GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t *) srow_bytes)[j]);
                }

                switch (op) {
                    case GGML_OP_POOL_AVG: res += v;                break;
                    case GGML_OP_POOL_MAX: res =  std::max(v, res); break;
                    case GGML_OP_POOL_COUNT: GGML_ABORT("fatal error");
                }

                ++count;
            }

            switch (op) {
                case GGML_OP_POOL_AVG: res = (count > 0) ? (res / count) : 0.0f; break;
                case GGML_OP_POOL_MAX:                                           break;
                case GGML_OP_POOL_COUNT: GGML_ABORT("fatal error");
            }

            drow[ow] = res;
        }
    }
}

// ggml_compute_forward_pool_1d

void ggml_compute_forward_pool_1d(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const int32_t * opts = (const int32_t *)dst->op_params;
    ggml_op_pool op = static_cast<ggml_op_pool>(opts[0]);
    const int k0 = opts[1];
    const int s0 = opts[2];
    const int p0 = opts[3];

    ggml_compute_forward_pool_1d_ksp(params, op, k0, s0, p0, dst);
}

// ggml_compute_forward_pool_2d

void ggml_compute_forward_pool_2d(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src = dst->src[0];

    assert(src->type == GGML_TYPE_F32 || src->type == GGML_TYPE_F16);

    if (params->ith != 0) {
        return;
    }

    const int32_t * opts = (const int32_t *)dst->op_params;

    ggml_op_pool op = static_cast<ggml_op_pool>(opts[0]);
    const int k0 = opts[1];
    const int k1 = opts[2];
    const int s0 = opts[3];
    const int s1 = opts[4];
    const int p0 = opts[5];
    const int p1 = opts[6];
    const char * cdata = (const char*)src->data;
    const char * const data_end = cdata + ggml_nbytes(src);

    const int64_t px = dst->ne[0];
    const int64_t py = dst->ne[1];
    const int64_t pa = px * py;

    float * dplane = (float *)dst->data;

    const int ka = k0 * k1;
    const int offset0 = -p0;
    const int offset1 = -p1;

    while (cdata < data_end) {
        for (int oy = 0; oy < py; ++oy) {
            float * const drow = dplane + oy * px;
            float * const out  = drow;

            for (int ox = 0; ox < px; ++ox) {
                float res = 0;
                switch (op) {
                    case GGML_OP_POOL_AVG: res = 0;        break;
                    case GGML_OP_POOL_MAX: res = -FLT_MAX; break;
                    case GGML_OP_POOL_COUNT: GGML_ABORT("fatal error");
                }

                const int ix = offset0 + ox * s0;
                const int iy = offset1 + oy * s1;

                for (int ky = 0; ky < k1; ++ky) {
                    if (iy + ky < 0 || iy + ky >= src->ne[1]) {
                        continue;
                    }

                    const void * srow = (const void *)(cdata + src->nb[1] * (iy + ky));
                    for (int kx = 0; kx < k0; ++kx) {
                        int j = ix + kx;
                        if (j < 0 || j >= src->ne[0]) {
                            continue;
                        }

                        const float srow_j = (src->type == GGML_TYPE_F32) ? ((const float*)srow)[j] : GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t*)srow)[j]);
                        switch (op) {
                            case GGML_OP_POOL_AVG: res += srow_j;                break;
                            case GGML_OP_POOL_MAX: res =  std::max(srow_j, res); break;
                            case GGML_OP_POOL_COUNT:               GGML_ABORT("fatal error");
                        }
                    }
                }
                switch (op) {
                    case GGML_OP_POOL_AVG:           res /= ka; break;
                    case GGML_OP_POOL_MAX:                      break;
                    case GGML_OP_POOL_COUNT: GGML_ABORT("fatal error");
                }

                out[ox] = res;
            }
        }

        cdata  += src->nb[2];
        dplane += pa;
    }
}

// ggml_compute_forward_pool_2d_back

void ggml_compute_forward_pool_2d_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src  = dst->src[0];
    const ggml_tensor * dstf = dst->src[1]; // forward tensor of dst

    assert(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16);

    if (params->ith != 0) {
        return;
    }

    const int32_t * opts = (const int32_t *)dst->op_params;
    ggml_op_pool op = static_cast<ggml_op_pool>(opts[0]);
    const int k0 = opts[1];
    const int k1 = opts[2];
    const int s0 = opts[3];
    const int s1 = opts[4];
    const int p0 = opts[5];
    const int p1 = opts[6];

    char       * cdata  = (char       *) dst->data;
    const char * cdataf = (const char *) dstf->data;
    const char * const data_end = cdata + ggml_nbytes(dst);

    GGML_ASSERT(params->ith == 0);
    memset(cdata, 0, ggml_nbytes(dst));

    const int64_t px = src->ne[0];
    const int64_t py = src->ne[1];
    const int64_t pa = px * py;

    const float * splane = (const float *) src->data;

    const int ka = k0 * k1;
    const int offset0 = -p0;
    const int offset1 = -p1;

    while (cdata < data_end) {
        for (int oy = 0; oy < py; ++oy) {
            const float * const srow = splane + oy * px;
            for (int ox = 0; ox < px; ++ox) {
                const float grad0 = srow[ox];

                const int ix = offset0 + ox * s0;
                const int iy = offset1 + oy * s1;

                if (op == GGML_OP_POOL_MAX) {
                    float maxval = -FLT_MAX;
                    int kxmax = -1;
                    int kymax = -1;

                    for (int ky = 0; ky < k1; ++ky) {
                        if (iy + ky < 0 || iy + ky >= dst->ne[1]) {
                            continue;
                        }
                        const void * drowf = (const void *)(cdataf + dst->nb[1] * (iy + ky));
                        for (int kx = 0; kx < k0; ++kx) {
                            int j = ix + kx;
                            if (j < 0 || j >= dst->ne[0]) {
                                continue;
                            }

                            const float val = dst->type == GGML_TYPE_F32 ?
                                ((const float *) drowf)[j] : GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t *) drowf)[j]);
                            if (val <= maxval) {
                                continue;
                            }

                            maxval = val;
                            kxmax = kx;
                            kymax = ky;
                        }
                    }

                    if (kxmax == -1 || kymax == -1) {
                        continue;
                    }

                    void * drow = (void *)(cdata + dst->nb[1] * (iy + kymax));
                    const int j = ix + kxmax;
                    if (dst->type == GGML_TYPE_F32) {
                        ((float *) drow)[j] += grad0;
                    } else {
                        ((ggml_fp16_t *) drow)[j] = GGML_CPU_FP32_TO_FP16(grad0 + GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t *) drow)[j]));
                    }
                } else if (op == GGML_OP_POOL_AVG) {
                    const float grad = grad0 / ka;

                    for (int ky = 0; ky < k1; ++ky) {
                        if (iy + ky < 0 || iy + ky >= dst->ne[1]) {
                            continue;
                        }
                        void * drow = (void *)(cdata + dst->nb[1] * (iy + ky));
                        for (int kx = 0; kx < k0; ++kx) {
                            int j = ix + kx;
                            if (j < 0 || j >= dst->ne[0]) {
                                continue;
                            }

                            if (dst->type == GGML_TYPE_F32) {
                                ((float *) drow)[j] += grad;
                            } else {
                                ((ggml_fp16_t *) drow)[j] += GGML_CPU_FP32_TO_FP16(grad);
                            }
                        }
                    }
                } else {
                    GGML_ASSERT(false);
                }
            }
        }

        cdata  += dst->nb[2];
        cdataf += dst->nb[2];
        splane += pa;
    }
}

// ggml_compute_forward_upscale

static void ggml_compute_forward_upscale_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    float sf0 = (float)ne0/src0->ne[0];
    float sf1 = (float)ne1/src0->ne[1];
    float sf2 = (float)ne2/src0->ne[2];
    float sf3 = (float)ne3/src0->ne[3];
    float pixel_offset = 0.5f;

    const int32_t mode_flags = ggml_get_op_params_i32(dst, 0);
    const ggml_scale_mode mode = (ggml_scale_mode) (mode_flags & 0xFF);

    if (mode_flags & GGML_SCALE_FLAG_ALIGN_CORNERS) {
        pixel_offset = 0.0f;
        sf0 = ne0 > 1 && ne00 > 1 ? (float)(ne0 - 1) / (ne00 - 1) : sf0;
        sf1 = ne1 > 1 && ne01 > 1 ? (float)(ne1 - 1) / (ne01 - 1) : sf1;
    }

    if (mode == GGML_SCALE_MODE_NEAREST) {
        for (int64_t i3 = 0; i3 < ne3; i3++) {
            const int64_t i03 = i3 / sf3;
            for (int64_t i2 = ith; i2 < ne2; i2 += nth) {
                const int64_t i02 = i2 / sf2;
                for (int64_t i1 = 0; i1 < ne1; i1++) {
                    const int64_t i01 = i1 / sf1;
                    for (int64_t i0 = 0; i0 < ne0; i0++) {
                        const int64_t i00 = i0 / sf0;

                        const float * x = (float *)((char *) src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
                              float * y = (float *)((char *)  dst->data +  i0*nb0  +  i1*nb1  +  i2*nb2  +  i3*nb3);

                        *y = *x;
                    }
                }
            }
        }
    } else if (mode == GGML_SCALE_MODE_BILINEAR && (mode_flags & GGML_SCALE_FLAG_ANTIALIAS)) {
        // Similar to F.interpolate(..., mode="bilinear", align_corners=False, antialias=True)
        // https://github.com/pytorch/pytorch/blob/8871ff29b743948d1225389d5b7068f37b22750b/aten/src/ATen/native/cpu/UpSampleKernel.cpp
        auto triangle_filter = [](float x) -> float {
            return std::max(1.0f - fabsf(x), 0.0f);
        };

        // support and invscale, minimum 1 pixel for bilinear
        const float support1  = std::max(1.0f, 1.0f / sf1);
        const float invscale1 = 1.0f / support1;
        const float support0  = std::max(1.0f, 1.0f / sf0);
        const float invscale0 = 1.0f / support0;

        for (int64_t i3 = 0; i3 < ne3; i3++) {
            const int64_t i03 = i3 / sf3;
            for (int64_t i2 = ith; i2 < ne2; i2 += nth) {
                const int64_t i02 = i2 / sf2;
                for (int64_t i1 = 0; i1 < ne1; i1++) {
                    const float y = ((float) i1 + pixel_offset) / sf1;
                    for (int64_t i0 = 0; i0 < ne0; i0++) {
                        const float x = ((float) i0 + pixel_offset) / sf0;

                        // the range of source pixels that contribute
                        const int64_t x_min = std::max<int64_t>(x - support0 + pixel_offset, 0);
                        const int64_t x_max = std::min<int64_t>(x + support0 + pixel_offset, ne00);
                        const int64_t y_min = std::max<int64_t>(y - support1 + pixel_offset, 0);
                        const int64_t y_max = std::min<int64_t>(y + support1 + pixel_offset, ne01);

                        // bilinear filter with antialiasing
                        float val = 0.0f;
                        float total_weight = 0.0f;

                        for (int64_t sy = y_min; sy < y_max; sy++) {
                            const float weight_y = triangle_filter((sy - y + pixel_offset) * invscale1);

                            for (int64_t sx = x_min; sx < x_max; sx++) {
                                const float weight_x = triangle_filter((sx - x + pixel_offset) * invscale0);
                                const float weight = weight_x * weight_y;

                                if (weight <= 0.0f) {
                                    continue;
                                }

                                const float pixel = *(const float *)((const char *)src0->data + sx*nb00 + sy*nb01 + i02*nb02 + i03*nb03);
                                val += pixel * weight;
                                total_weight += weight;
                            }
                        }

                        if (total_weight > 0.0f) {
                            val /= total_weight;
                        }

                        float * dst_ptr = (float *)((char *)dst->data + i0*nb0 + i1*nb1 + i2*nb2 + i3*nb3);
                        *dst_ptr = val;
                    }
                }
            }
        }
    } else if (mode == GGML_SCALE_MODE_BILINEAR) {
        for (int64_t i3 = 0; i3 < ne3; i3++) {
            const int64_t i03 = i3 / sf3;
            for (int64_t i2 = ith; i2 < ne2; i2 += nth) {
                const int64_t i02 = i2 / sf2;
                for (int64_t i1 = 0; i1 < ne1; i1++) {
                    const float y = ((float)i1 + pixel_offset) / sf1 - pixel_offset;
                    int64_t y0 = (int64_t)floorf(y);
                    int64_t y1 = y0 + 1;

                    y0 = std::max(int64_t(0), std::min(y0, ne01 - 1));
                    y1 = std::max(int64_t(0), std::min(y1, ne01 - 1));

                    float dy = y - (float)y0;
                    dy = std::max(0.0f, std::min(dy, 1.0f));

                    for (int64_t i0 = 0; i0 < ne0; i0++) {
                        const float x = ((float)i0 + pixel_offset) / sf0 - pixel_offset;
                        int64_t x0 = (int64_t)floorf(x);
                        int64_t x1 = x0 + 1;

                        x0 = std::max(int64_t(0), std::min(x0, ne00 - 1));
                        x1 = std::max(int64_t(0), std::min(x1, ne00 - 1));

                        float dx = x - (float)x0;
                        dx = std::max(0.0f, std::min(dx, 1.0f));

                        // fetch the four surrounding pixel values and interpolate
                        const float a = *(const float *)((const char *)src0->data + x0*nb00 + y0*nb01 + i02*nb02 + i03*nb03);
                        const float b = *(const float *)((const char *)src0->data + x1*nb00 + y0*nb01 + i02*nb02 + i03*nb03);
                        const float c = *(const float *)((const char *)src0->data + x0*nb00 + y1*nb01 + i02*nb02 + i03*nb03);
                        const float d = *(const float *)((const char *)src0->data + x1*nb00 + y1*nb01 + i02*nb02 + i03*nb03);

                        const float val = a*(1 - dx)*(1 - dy) + b*dx*(1 - dy) + c*(1 - dx)*dy + d*dx*dy;

                        float * y_dst = (float *)((char *)dst->data + i0*nb0 + i1*nb1 + i2*nb2 + i3*nb3);
                        *y_dst = val;
                    }
                }
            }
        }
    } else if (mode == GGML_SCALE_MODE_BICUBIC) {
        // https://en.wikipedia.org/wiki/Bicubic_interpolation#Bicubic_convolution_algorithm
        const float a = -0.75f; // use alpha = -0.75 (same as PyTorch)
        auto weight1 = [a](float x) { return ((a + 2) * x - (a + 3)) * x * x + 1; };
        auto weight2 = [a](float x) { return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a; };
        auto bicubic = [=](float p0, float p1, float p2, float p3, float x) {
            const float w0 = weight2(x + 1);
            const float w1 = weight1(x + 0);
            const float w2 = weight1(1 - x);
            const float w3 = weight2(2 - x);
            return p0*w0 + p1*w1 + p2*w2 + p3*w3;
        };

        for (int64_t i3 = 0; i3 < ne3; i3++) {
            const int64_t i03 = i3 / sf3;
            for (int64_t i2 = ith; i2 < ne2; i2 += nth) {
                const int64_t i02 = i2 / sf2;
                for (int64_t i1 = 0; i1 < ne1; i1++) {
                    const float y = ((float)i1 + pixel_offset) / sf1 - pixel_offset;
                    const int64_t y0 = (int64_t)floorf(y);
                    const float dy = y - (float)y0;

                    for (int64_t i0 = 0; i0 < ne0; i0++) {
                        const float x = ((float)i0 + pixel_offset) / sf0 - pixel_offset;
                        const int64_t x0 = (int64_t)floorf(x);
                        const float dx = x - (float)x0;

                        auto p = [=](int64_t x_off, int64_t y_off) -> float {
                            int64_t i00 = std::max(int64_t(0), std::min(x0 + x_off, ne00 - 1));
                            int64_t i01 = std::max(int64_t(0), std::min(y0 + y_off, ne01 - 1));
                            return *(const float *)((const char *)src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
                        };

                        const float val = bicubic(
                            bicubic(p(-1,-1), p(0,-1), p(1,-1), p(2,-1), dx),
                            bicubic(p(-1, 0), p(0, 0), p(1, 0), p(2, 0), dx),
                            bicubic(p(-1, 1), p(0, 1), p(1, 1), p(2, 1), dx),
                            bicubic(p(-1, 2), p(0, 2), p(1, 2), p(2, 2), dx), dy);

                        float * y_dst = (float *)((char *)dst->data + i0*nb0 + i1*nb1 + i2*nb2 + i3*nb3);
                        *y_dst = val;
                    }
                }
            }
        }
    } else {
        GGML_ABORT("unsupported upscale mode");
    }
}

void ggml_compute_forward_upscale(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_upscale_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}


// ggml_compute_forward_pad

template<bool circular_t>
static void ggml_compute_forward_pad_f32(
    const ggml_compute_params * params,
          ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(dst->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    float * dst_ptr = (float *) dst->data;
    const int32_t lp0 = ggml_get_op_params_i32(dst, 0);
    const int32_t rp0 = ggml_get_op_params_i32(dst, 1);
    const int32_t lp1 = ggml_get_op_params_i32(dst, 2);
    const int32_t rp1 = ggml_get_op_params_i32(dst, 3);
    const int32_t lp2 = ggml_get_op_params_i32(dst, 4);
    const int32_t rp2 = ggml_get_op_params_i32(dst, 5);
    const int32_t lp3 = ggml_get_op_params_i32(dst, 6);
    const int32_t rp3 = ggml_get_op_params_i32(dst, 7);

    const int64_t nrows = ne1 * ne2 * ne3;
    const bool src_row_contig = src0->nb[0] == sizeof(float);

    for (int64_t row = ith; row < nrows; row += nth) {
        const int64_t i1 = row % ne1;
        const int64_t i2 = (row / ne1) % ne2;
        const int64_t i3 = row / (ne1 * ne2);

        float * dst_row = dst_ptr + row * ne0;

        if constexpr (circular_t) {
            // circular padding wraps around on a torus
            const int64_t src_i1 = ggml_wrap_around(i1 - lp1, ne01);
            const int64_t src_i2 = ggml_wrap_around(i2 - lp2, ne02);
            const int64_t src_i3 = ggml_wrap_around(i3 - lp3, ne03);

            for (int64_t i0 = 0; i0 < ne0; ++i0) {
                const int64_t src_i0 = ggml_wrap_around(i0 - lp0, ne00);
                dst_row[i0] = *(const float *)((const char *) src0->data + src_i3*nb03 + src_i2*nb02 + src_i1*nb01 + src_i0*nb00);
            }
        } else {
            const bool interior = (i1 >= lp1 && i1 < ne1 - rp1)
                               && (i2 >= lp2 && i2 < ne2 - rp2)
                               && (i3 >= lp3 && i3 < ne3 - rp3);
            if (!interior) {
                memset(dst_row, 0, ne0 * sizeof(float));
                continue;
            }

            const char * src_row = (const char *) src0->data + (i3 - lp3)*nb03 + (i2 - lp2)*nb02 + (i1 - lp1)*nb01;

            if (src_row_contig && lp0 >= 0 && rp0 >= 0) {
                memset(dst_row, 0, lp0 * sizeof(float));
                memcpy(dst_row + lp0, src_row, ne00 * sizeof(float));
                memset(dst_row + lp0 + ne00, 0, rp0 * sizeof(float));
            } else {
                for (int64_t i0 = 0; i0 < ne0; ++i0) {
                    if (i0 >= lp0 && i0 < ne0 - rp0) {
                        dst_row[i0] = *(const float *)(src_row + (i0 - lp0)*nb00);
                    } else {
                        dst_row[i0] = 0.0f;
                    }
                }
            }
        }
    }
}


void ggml_compute_forward_pad(
    const ggml_compute_params * params,
    ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const bool circular = (bool) ggml_get_op_params_i32(dst, 8);
    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                if (circular) {
                    ggml_compute_forward_pad_f32<true>(params, dst);
                } else {
                    ggml_compute_forward_pad_f32<false>(params, dst);
                }
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_pad_reflect_1d

void ggml_compute_forward_pad_reflect_1d(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    const int ith = params->ith;
    const int nth = params->nth;

    const int32_t * opts = (const int32_t *) dst->op_params;
    const int p0 = opts[0];
    const int p1 = opts[1];

    GGML_TENSOR_UNARY_OP_LOCALS

    for (int64_t i3 = 0; i3 < ne3; i3++) {
        for (int64_t i2 = 0; i2 < ne2; i2++) {
            for (int64_t i1 = ith; i1 < ne1; i1 += nth) {
                float * left  = (float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*nb1 +         p0*nb0);
                float * right = (float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*nb1 + (ne0-p1-1)*nb0);

                ggml_vec_cpy_f32(ne00, left, (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

                for (int i0 = 1; i0 <= p0; i0++) { left[-i0] = left[i0];   }
                for (int i0 = 1; i0 <= p1; i0++) { right[i0] = right[-i0]; }
            }
        }
    }
}

// ggml_compute_forward_roll

static int64_t ggml_wrap_index(int64_t i, int64_t ne) {
    if (i < 0) {
        return i + ne;
    } else if (i >= ne) {
        return i - ne;
    }
    return i;
}

static void ggml_compute_forward_roll_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const float * src_data = (const float *) src0->data;
    float * dst_data = (float *) dst->data;

    GGML_TENSOR_UNARY_OP_LOCALS

    const int s0 = ggml_get_op_params_i32(dst, 0);
    const int s1 = ggml_get_op_params_i32(dst, 1);
    const int s2 = ggml_get_op_params_i32(dst, 2);
    const int s3 = ggml_get_op_params_i32(dst, 3);

    const int64_t total = ne1 * ne2 * ne3;
    const int64_t per_thread = (total + params->nth) / params->nth;
    const int64_t start = params->ith * per_thread;
    const int64_t end   = std::min(start + per_thread, total);

    for (int64_t i = start; i < end; ++i) {
        const int64_t i1 = i % ne1;
        const int64_t i2 = (i / ne1) % ne2;
        const int64_t i3 = i / (ne2 * ne1);
        float * dst_row = dst_data + (i3*nb3 + i2*nb2 + i1*nb1) / sizeof(float);

        const int64_t i01 = ggml_wrap_index(i1 - s1, ne01);
        const int64_t i02 = ggml_wrap_index(i2 - s2, ne02);
        const int64_t i03 = ggml_wrap_index(i3 - s3, ne03);
        const float * src_row = src_data + (i03*nb03 + i02*nb02 + i01*nb01) / sizeof(float);

        const int64_t s = ggml_wrap_index(-s0, ne00);
        const int64_t n = ne00 - s;
        ggml_vec_cpy_f32(n, dst_row,     src_row + s);
        ggml_vec_cpy_f32(s, dst_row + n, src_row);
    }
}

void ggml_compute_forward_roll(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_roll_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_arange

static void ggml_compute_forward_arange_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    GGML_ASSERT(dst->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const float start = ggml_get_op_params_f32(dst, 0);
    const float stop  = ggml_get_op_params_f32(dst, 1);
    const float step  = ggml_get_op_params_f32(dst, 2);

    const int64_t steps = (int64_t) ceilf((stop - start) / step);

    GGML_ASSERT(ggml_nelements(dst) == steps);

    for (int64_t i = ith; i < steps; i+= nth) {
        float value = start + step * i;
        ((float *)dst->data)[i] = value;
    }
}

void ggml_compute_forward_arange(
    const ggml_compute_params * params,
    ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_arange_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_compute_forward_timestep_embedding_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    const int dim = ggml_get_op_params_i32(dst, 0);
    const int max_period = ggml_get_op_params_i32(dst, 1);

    int half = dim / 2;

    for (int64_t i = 0; i < ne00; i++) {
        float * embed_data = (float *)((char *)  dst->data +  i*nb1);
        for (int64_t j = ith; j < half; j += nth) {
            float timestep = ((float *)src0->data)[i];
            float freq = (float)expf(-logf(max_period) * j / half);
            float arg = timestep * freq;
            embed_data[j] = cosf(arg);
            embed_data[j + half] = sinf(arg);
        }
        if (dim % 2 != 0 && ith == 0) {
            embed_data[2 * half] = 0.f;
        }
    }
}

void ggml_compute_forward_timestep_embedding(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_timestep_embedding_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_argsort

// fork: ARGSORT and TOP_K sort by the digits of a key instead of comparing: no branches that depend on the values. A row in which
// equal values leave the result open (any two for ARGSORT, the k-th and the next one for TOP_K) goes through std::sort or
// std::partial_sort, as in upstream

struct ggml_sort_item {
    uint32_t key;
    int32_t  idx;
};

// the smaller the key, the larger the value; -0 is 0
static inline uint32_t ggml_sort_key(float x) {
    uint32_t u;
    x += 0.0f;
    memcpy(&u, &x, sizeof(u));
    return u ^ (~(uint32_t) ((int32_t) u >> 31) & 0x7fffffffu);
}

// sorts n items by key, equal keys keep their order. b: space for n more. Returns where they are now, a or b
template <int BITS>
static ggml_sort_item * ggml_radix_sort(const int64_t n, ggml_sort_item * a, ggml_sort_item * b) {
    constexpr int DIGITS = 1 << BITS;
    constexpr int PASSES = (32 + BITS - 1)/BITS;

    uint32_t count[PASSES][DIGITS] = {};
    for (int64_t i = 0; i < n; i++) {
        for (int p = 0; p < PASSES; p++) {
            count[p][(a[i].key >> p*BITS) & (DIGITS - 1)]++;
        }
    }
    for (int p = 0; p < PASSES; p++) {
        uint32_t * c = count[p];
        if (c[(a[0].key >> p*BITS) & (DIGITS - 1)] == (uint32_t) n) {
            // all have the same digit
            continue;
        }
        uint32_t pos = 0;
        for (int d = 0; d < DIGITS; d++) {
            const uint32_t m = c[d];
            c[d] = pos;
            pos += m;
        }
        for (int64_t i = 0; i < n; i++) {
            b[c[(a[i].key >> p*BITS) & (DIGITS - 1)]++] = a[i];
        }
        std::swap(a, b);
    }
    return a;
}

static ggml_sort_item * ggml_sort_items(const int64_t n, ggml_sort_item * a, ggml_sort_item * b) {
    return n < 1536 ? ggml_radix_sort<8>(n, a, b) : ggml_radix_sort<11>(n, a, b);
}

// row lengths of ARGSORT that are sorted in this way: std::sort is as fast below, and in longer rows two values are likely equal
static constexpr int64_t GGML_ARGSORT_MIN = 32;
static constexpr int64_t GGML_ARGSORT_MAX = 4096;

// idx = the order of the n values of x. False if two are equal
static bool ggml_vec_argsort_f32(const int64_t n, const float * x, int32_t * idx, const bool desc, ggml_sort_item * a) {
    const uint32_t flip = desc ? 0 : ~0u;
    for (int64_t i = 0; i < n; i++) {
        a[i] = { ggml_sort_key(x[i]) ^ flip, (int32_t) i };
    }
    const ggml_sort_item * r = ggml_sort_items(n, a, a + n);

    bool equal = false;
    for (int64_t i = 0; i < n; i++) {
        idx[i] = r[i].idx;
        equal |= i > 0 && r[i].key == r[i - 1].key;
    }
    return !equal;
}

// for a smaller k the heap of std::partial_sort is as fast
static constexpr int64_t GGML_TOP_K_MIN = 16;

// TOP_K sorts a sample of the row, takes a value from it that most likely has k others or more above it, and sorts only those
static constexpr int64_t GGML_TOP_K_SAMPLE = 256;

// 4*sqrt(x/y), rounded up. (Integers: the size of the work buffer and its use have to agree)
static int64_t ggml_top_k_margin(const int64_t x, const int64_t y) {
    int64_t s = 0;
    while (s*s*y < 16*x) {
        s++;
    }
    return s;
}

// the place of that value in the sorted sample: k in n are r in the sample, more or less sqrt(r). GGML_TOP_K_SAMPLE if sorting
// the whole row is less work
static int64_t ggml_top_k_rank(const int64_t n, const int64_t k) {
    const int64_t rank = k*GGML_TOP_K_SAMPLE/n + ggml_top_k_margin(k*GGML_TOP_K_SAMPLE, n) + 1;
    return GGML_TOP_K_SAMPLE + (rank + 1)*n/GGML_TOP_K_SAMPLE < n ? rank : GGML_TOP_K_SAMPLE;
}

// how many items there is room for: more values than this are above it only if the sample is not like the row
static int64_t ggml_top_k_items(const int64_t n, const int64_t k) {
    const int64_t m = ggml_top_k_rank(n, k) + 1;
    return m > GGML_TOP_K_SAMPLE ? n : MIN(n, MAX(GGML_TOP_K_SAMPLE, (m + ggml_top_k_margin(m, 1))*n/GGML_TOP_K_SAMPLE));
}

// the place of the lowest bit that is set
static inline int ggml_ctz(const uint32_t x) {
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long i;
    _BitScanForward(&i, x);
    return (int) i;
#else
    return __builtin_ctz(x);
#endif
}

// idx = the places of the k largest of the n values of x, the largest first, equal ones in the order of their places. False if
// the k-th value is also the next one's, or if the sample was not like the row
static bool ggml_vec_top_k_f32(const int64_t n, const int64_t k, const float * x, int32_t * idx, ggml_sort_item * a) {
    const int64_t cap  = ggml_top_k_items(n, k);
    const int64_t rank = ggml_top_k_rank(n, k);

    int64_t m = 0;
    if (rank == GGML_TOP_K_SAMPLE) {
        for (; m < n; m++) {
            a[m] = { ggml_sort_key(x[m]), (int32_t) m };
        }
    } else {
        for (int64_t i = 0; i < GGML_TOP_K_SAMPLE; i++) {
            const int64_t p = i*n/GGML_TOP_K_SAMPLE;
            a[i] = { ggml_sort_key(x[p]), (int32_t) p };
        }
        const float v = x[ggml_sort_items(GGML_TOP_K_SAMPLE, a, a + cap)[rank].idx];

        // 32 comparisons at a time: a loop that the compiler makes vectors of
        int64_t i = 0;
        for (; i + 32 <= n && m + 32 <= cap; i += 32) {
            uint32_t above = 0;
            for (int b = 0; b < 32; b++) {
                above |= (uint32_t) (x[i + b] > v) << b;
            }
            for (; above != 0; above &= above - 1) {
                a[m++].idx = (int32_t) i + ggml_ctz(above);
            }
        }
        for (; i < n && m < cap; i++) {
            a[m].idx = (int32_t) i;
            m += x[i] > v;
        }
        if (m < k || i < n) {
            return false;
        }
        for (int64_t i = 0; i < m; i++) {
            a[i].key = ggml_sort_key(x[a[i].idx]);
        }
    }
    const ggml_sort_item * r = ggml_sort_items(m, a, a + cap);
    if (k < m && r[k].key == r[k - 1].key) {
        return false;
    }
    for (int64_t i = 0; i < k; i++) {
        idx[i] = r[i].idx;
    }
    return true;
}

size_t ggml_compute_forward_sort_work(const ggml_tensor * dst) {
    const int64_t n = dst->src[0]->ne[0];
    size_t size = 0;
    if (dst->op == GGML_OP_ARGSORT) {
        size = n >= GGML_ARGSORT_MIN && n <= GGML_ARGSORT_MAX ? 2*n*sizeof(ggml_sort_item) : 0;
    } else {
        // the items, or the indices for std::partial_sort
        const int64_t k = dst->ne[0];
        size = MAX(k >= GGML_TOP_K_MIN ? 2*ggml_top_k_items(n, k)*sizeof(ggml_sort_item) : 0, n*sizeof(int32_t));
    }
    return GGML_PAD(size, CACHE_LINE_SIZE);
}

template<enum ggml_sort_order order>
struct cmp_argsort {
    const float * data;
    bool operator()(int32_t a, int32_t b) const {
        if constexpr (order == GGML_SORT_ORDER_ASC) {
            return data[a] < data[b];
        } else {
            return data[a] > data[b];
        }
    }
};

static void ggml_compute_forward_argsort_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(nb0 == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nr = ggml_nrows(src0);

    ggml_sort_order order = (ggml_sort_order) ggml_get_op_params_i32(dst, 0);

    // fork
    ggml_sort_item * work = (ggml_sort_item *) ((char *) params->wdata + ith*ggml_compute_forward_sort_work(dst));

    for (int64_t i = ith; i < nr; i += nth) {
        const float * src_data = (float *)((char *) src0->data + i*nb01);

        int32_t * dst_data = (int32_t *)((char *) dst->data + i*nb1);

        // fork
        if (ne0 >= GGML_ARGSORT_MIN && ne0 <= GGML_ARGSORT_MAX &&
            ggml_vec_argsort_f32(ne0, src_data, dst_data, order == GGML_SORT_ORDER_DESC, work)) {
            continue;
        }

        for (int64_t j = 0; j < ne0; j++) {
            dst_data[j] = j;
        }

        switch (order) {
            case GGML_SORT_ORDER_ASC:
                std::sort(dst_data, dst_data + ne0, cmp_argsort<GGML_SORT_ORDER_ASC>{src_data});
                break;

            case GGML_SORT_ORDER_DESC:
                std::sort(dst_data, dst_data + ne0, cmp_argsort<GGML_SORT_ORDER_DESC>{src_data});
                break;

            default:
                GGML_ABORT("invalid sort order");
        }
    }
}

void ggml_compute_forward_argsort(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_argsort_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_top_k

struct cmp_top_k {
    const float * data;
    bool operator()(int32_t a, int32_t b) const {
        return data[a] > data[b];
    }
};

static void ggml_compute_forward_top_k_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(nb0 == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nr = ggml_nrows(src0);

    const int top_k = ne0;

    int32_t * tmp = (int32_t *) ((char *) params->wdata + ith*ggml_compute_forward_sort_work(dst)); // fork

    for (int64_t i = ith; i < nr; i += nth) {
        const float * src_data = (float *)((char *) src0->data + i*nb01);

        int32_t * dst_data = (int32_t *)((char *) dst->data + i*nb1);

        // fork: else as upstream does it
        if (top_k < GGML_TOP_K_MIN || !ggml_vec_top_k_f32(ne00, top_k, src_data, dst_data, (ggml_sort_item *) tmp)) {
            for (int64_t j = 0; j < ne00; j++) {
                tmp[j] = j;
            }

            std::partial_sort(tmp, tmp + top_k, tmp + ne00, cmp_top_k{src_data});

            std::copy(tmp, tmp + top_k, dst_data);
        }

        // emphasize that the order is not important
        if (top_k > 1) {
            std::swap(dst_data[0], dst_data[1]);
        }
    }
}

void ggml_compute_forward_top_k(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_top_k_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_compute_forward_flash_attn_ext_f16_one_chunk(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        int ir0, int ir1,
        int64_t ic_start, int64_t ic_end,
        float * partials, int64_t partial_stride) {

    const bool write_partials = (partials != nullptr);
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    const ggml_tensor * kv_rows = dst->src[5];
    const ggml_tensor * bias      = dst->src[6];
    const ggml_tensor * bias_idxs = dst->src[7];

    GGML_TENSOR_LOCALS(int64_t, neq, q,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbq, q,   nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbk, k,   nb)
    GGML_TENSOR_LOCALS(int64_t, nev, v,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbv, v,   nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst, nb)

    const int64_t DK = nek0;
    const int64_t DV = nev0;
    const int64_t N  = neq1;

    GGML_ASSERT(ne0 == DV);
    GGML_ASSERT(ne2 == N);

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbv0 == ggml_type_size(v->type));

    GGML_ASSERT(neq0 == DK);
    GGML_ASSERT(nek0 == DK);
    GGML_ASSERT(nev0 == DV);

    GGML_ASSERT(neq1 == N);

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    // broadcast factors
    const int64_t rk2 = neq2/nek2;
    const int64_t rk3 = neq3/nek3;

    const int64_t rv2 = neq2/nev2;
    const int64_t rv3 = neq3/nev3;

    const int64_t n_bins = bias ? bias->ne[0] : 0;

    // parallelize by q rows using ggml_vec_dot_f32

    float scale         = 1.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;

    memcpy(&scale,         (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (float *) dst->op_params + 2, sizeof(float));

    if (logit_softcap != 0) {
        scale /= logit_softcap;
    }

    const uint32_t n_head      = neq2;
    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    ggml_type         const k_vec_dot_type = ggml_get_type_traits_cpu(k->type)->vec_dot_type;
    ggml_from_float_t const q_to_vec_dot   = ggml_get_type_traits_cpu(k_vec_dot_type)->from_float;
    ggml_vec_dot_t    const kq_vec_dot     = ggml_get_type_traits_cpu(k->type)->vec_dot;
    ggml_to_float_t   const v_to_float     = ggml_get_type_traits(v->type)->to_float;

    GGML_ASSERT((                            q_to_vec_dot) && "fattn: unsupported K-type");
    GGML_ASSERT((v->type == GGML_TYPE_F32 || v_to_float  ) && "fattn: unsupported V-type");

    int ith = params->ith;

    for (int ir = ir0; ir < ir1; ++ir) {
        // q indices
        const int iq3 = ir/(neq2*neq1);
        const int iq2 = (ir - iq3*neq2*neq1)/neq1;
        const int iq1 = (ir - iq3*neq2*neq1 - iq2*neq1);

        const uint32_t h = iq2; // head index
        const float slope = (max_bias > 0.0f) ? h < n_head_log2 ? powf(m0, h + 1) : powf(m1, 2*(h - n_head_log2) + 1) : 1.0f;

        float S = 0.0f;      // sum
        float M = -INFINITY; // maximum KQ value

        float       * VKQ32 = (float       *) params->wdata + ith*(1*DK + 2*DV + CACHE_LINE_SIZE_F32); // FP32 VKQ accumulator
        float       * V32   =                 (VKQ32 + 1*DV); // (temporary) FP32 V buffer
        ggml_fp16_t * Q_q   = (ggml_fp16_t *) (VKQ32 + 2*DV); // (temporary) buffer for Q converted to quantized/FP16

        memset(VKQ32, 0, DV*sizeof(float));

        const ggml_fp16_t * mp = mask ? (ggml_fp16_t *)((char *) mask->data + iq1*mask->nb[1] + (iq2%mask->ne[2])*mask->nb[2] + (iq3%mask->ne[3])*mask->nb[3]) : NULL;

        // k indices
        const int ik3 = iq3 / rk3;
        const int ik2 = iq2 / rk2;

        // v indices
        const int iv3 = iq3 / rv3;
        const int iv2 = iq2 / rv2;

        const float * pq = (const float *) ((char *) q->data + (iq1*nbq1 + iq2*nbq2 + iq3*nbq3));
        q_to_vec_dot(pq, Q_q, DK);

        const int32_t * rows = kv_rows ? (const int32_t *) ((const char *) kv_rows->data + iq3*kv_rows->nb[1]) : nullptr;

        // bias rows of this query and head, queries of all streams are flattened
        const float   * bias_row = bias      ? (const float   *) ((const char *) bias->data      + (iq3*neq1 + iq1)*bias->nb[2] + iq2*bias->nb[1]) : nullptr;
        const int32_t * bins     = bias_idxs ? (const int32_t *) ((const char *) bias_idxs->data + (iq3*neq1 + iq1)*bias_idxs->nb[1]) : nullptr;

        // online softmax / attention
        // loop over n_kv and n_head_kv
        // ref: https://arxiv.org/pdf/2112.05682.pdf

        for (int64_t ic = ic_start; ic < ic_end; ++ic) {
            float mv = mp ? GGML_CPU_FP16_TO_FP32(mp[ic]) : 0.0f;
            if (bias_row) {
                GGML_ASSERT(bins[ic] >= 0 && bins[ic] < n_bins);
                mv += bias_row[bins[ic]];
            }
            mv *= slope;
            if (mv == -INFINITY) {
                continue;
            }

            const int64_t ik1 = rows ? rows[ic] : ic;
            if (ik1 < 0) {
                continue;
            }

            float s; // KQ value

            const char * k_data = (const char *) k->data + (ik1*nbk1 + ik2*nbk2 + ik3*nbk3);
            kq_vec_dot(DK, &s, 0, k_data, 0, Q_q, 0, 1);

            s = s*scale; // scale KQ value

            if (logit_softcap != 0.0f) {
                s = logit_softcap*tanhf(s);
            }

            s += mv; // apply mask

            const float Mold = M;

            float ms = 1.0f; // upon new higher max val, scale VKQ and KQ sum with this value
            float vs = 1.0f; // post-softmax KQ value, expf(s - M)

            const char * v_data = ((const char *) v->data + (ik1*nbv1 + iv2*nbv2 + iv3*nbv3));

            if (s > M) {
                // s is new maximum, ms < 1.0f, vs == expf(s - s) == 1.0f
                M = s;
                ms = expf(Mold - M);

                // V = V*expf(Mold - M)
                ggml_vec_scale_f32(DV, VKQ32, ms);
            } else {
                // no new maximum, ms == 1.0f, vs != 1.0f
                vs = expf(s - M);
            }

            // V += v*expf(s - M)
            if (v->type == GGML_TYPE_F16) {
                ggml_vec_mad_f16_f32(DV, VKQ32, (const ggml_fp16_t *) v_data, vs);
            } else if (v_to_float) {
                v_to_float(v_data, V32, DV);
                ggml_vec_mad_f32(DV, VKQ32, V32, vs);
            } else {
                // V is F32
                ggml_vec_mad_f32(DV, VKQ32, (const float *) v_data, vs);
            }

            S = S*ms + vs; // scale and increment sum with partial sum
        }

        // sinks - apply only on the first kv-chunk
        if (sinks && ic_start == 0) {
            const float s = ((float *)((char *) sinks->data))[h];

            float ms = 1.0f;
            float vs = 1.0f;

            if (s > M) {
                ms = expf(M - s);
                M = s;
                ggml_vec_scale_f32(DV, VKQ32, ms);
            } else {
                vs = expf(s - M);
            }

            S = S*ms + vs;
        }

        if (write_partials) {
            // Write M, S, VKQ to partials for later reduction
            // partials layout: [M, S, VKQ[DV]] per query head
            float * partial = partials + ir * partial_stride;
            partial[0] = M;
            partial[1] = S;
            memcpy(partial + 2, VKQ32, DV * sizeof(float));
        } else {
            // V /= S
            const float S_inv = S == 0.0f ? 0.0f : 1.0f/S;
            ggml_vec_scale_f32(DV, VKQ32, S_inv);

            // dst indices
            const int i1 = iq1;
            const int i2 = iq2;
            const int i3 = iq3;

            // permute(0, 2, 1, 3)
            memcpy((char *) dst->data + (i3*ne2*ne1 + i2 + i1*ne1)*nb1, VKQ32, nb1);
        }
    }
}

static void ggml_compute_forward_flash_attn_ext_tiled(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        int ir0, int ir1) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    GGML_TENSOR_LOCALS(int64_t, neq, q,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbq, q,   nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbk, k,   nb)
    GGML_TENSOR_LOCALS(int64_t, nev, v,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbv, v,   nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst, nb)

    const int64_t DK = nek0;
    const int64_t DV = nev0;
    const int64_t N  = neq1;

    GGML_ASSERT(ne0 == DV);
    GGML_ASSERT(ne2 == N);

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbv0 == ggml_type_size(v->type));

    GGML_ASSERT(neq0 == DK);
    GGML_ASSERT(nek0 == DK);
    GGML_ASSERT(nev0 == DV);

    GGML_ASSERT(neq1 == N);

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    const ggml_type k_type = k->type;
    const ggml_type v_type = v->type;
    ggml_to_float_t const k_to_float = ggml_get_type_traits(k_type)->to_float;
    ggml_to_float_t const v_to_float = ggml_get_type_traits(v_type)->to_float;


    // broadcast factors
    const int64_t rk2 = neq2/nek2;
    const int64_t rk3 = neq3/nek3;

    const int64_t rv2 = neq2/nev2;
    const int64_t rv3 = neq3/nev3;

    float scale         = 1.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;

    memcpy(&scale,         (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (float *) dst->op_params + 2, sizeof(float));

    if (logit_softcap != 0) {
        scale /= logit_softcap;
    }

    const uint32_t n_head      = neq2;
    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    int ith = params->ith;

    static constexpr int Q_TILE_SZ  = ggml_fa_tile_config::Q;
    static constexpr int KV_TILE_SZ = ggml_fa_tile_config::KV;

    // with kv_rows the loop runs over the mask columns and reads K/V rows through kv_rows
    const ggml_tensor * kv_rows = dst->src[5];
    const int64_t n_kv_cols = kv_rows ? kv_rows->ne[0] : nek1;

    const ggml_tensor * bias      = dst->src[6];
    const ggml_tensor * bias_idxs = dst->src[7];
    const int64_t n_bins = bias ? bias->ne[0] : 0;

    int ir = ir0;
    while (ir < ir1) {
        // q indices for the start of this tile
        const int iq3 = ir/(neq2*neq1);
        const int iq2 = (ir - iq3*neq2*neq1)/neq1;
        const int iq1 = (ir - iq3*neq2*neq1 - iq2*neq1);

        // padding rows are masked, read row 0 for them
        const int32_t * rows = kv_rows ? (const int32_t *) ((const char *) kv_rows->data + iq3*kv_rows->nb[1]) : nullptr;
        auto kv_row = [rows](int64_t i) -> int64_t { return rows ? std::max<int32_t>(rows[i], 0) : i; };

        // Number of valid rows in this tile:
        // - limited by tile size (Q_TILE_SZ)
        // - limited by chunk boundary (ir1 - ir)
        // - limited by head boundary (neq1 - iq1) to avoid crossing into next head
        const int tile_rows = MIN(Q_TILE_SZ, MIN((int)(ir1 - ir), (int)(neq1 - iq1)));
        GGML_ASSERT(tile_rows > 0);

        const uint32_t h = iq2; // head index
        const float slope = (max_bias > 0.0f) ? h < n_head_log2 ? powf(m0, h + 1) : powf(m1, 2*(h - n_head_log2) + 1) : 1.0f;

        float S[Q_TILE_SZ];
        float M[Q_TILE_SZ];

        for (int i = 0 ; i < Q_TILE_SZ; ++i) {
            S[i] = 0.;
            M[i] = -INFINITY;
        }

        // Per-thread scratch layout:
        // Q_q:    Q_TILE_SZ * DK (converted Q tile — F32 for GEMM, KV type for scalar)
        // KQ:     Q_TILE_SZ * KV_TILE_SZ (attention scores in float)
        // mask:   Q_TILE_SZ * KV_TILE_SZ (mask in float)
        // VKQ32:  Q_TILE_SZ * DV (FP32 output accumulator)
        // V32:    KV_TILE_SZ * DV (F32 buffer for V tile)
        // K_f32:  KV_TILE_SZ * DK (F32 buffer for K tile — GEMM path)
        // k_tmp:  DK (temporary F32 row for dequantizing K)
        float * base  = (float *) params->wdata + ith*(Q_TILE_SZ*DK + 2*Q_TILE_SZ*KV_TILE_SZ + Q_TILE_SZ*DV + KV_TILE_SZ*DV + KV_TILE_SZ*DK + DK + CACHE_LINE_SIZE_F32);

        void  * Q_q    = base;
        float * KQ     = (float *)((char *)base + Q_TILE_SZ * DK * sizeof(float));
        float * mask32 = KQ + Q_TILE_SZ * KV_TILE_SZ;
        float * VKQ32  = mask32 + Q_TILE_SZ * KV_TILE_SZ;
        float * V32    = VKQ32 + Q_TILE_SZ * DV;
        float * K_f32  = V32 + KV_TILE_SZ * DV;
        float * k_tmp  = K_f32 + KV_TILE_SZ * DK;

        memset(VKQ32, 0, tile_rows * DV * sizeof(float));
        memset(mask32, 0, tile_rows * KV_TILE_SZ * sizeof(float));

        // k indices
        const int ik3 = iq3 / rk3;
        const int ik2 = iq2 / rk2;

        // v indices
        const int iv3 = iq3 / rv3;
        const int iv2 = iq2 / rv2;

        {
            float * Q_f32 = (float *)Q_q;
            for (int tq = 0; tq < tile_rows; tq++) {
                const float * pq = (const float *) ((char *) q->data + ((iq1 + tq)*nbq1 + iq2*nbq2 + iq3*nbq3));
                memcpy(Q_f32 + tq * DK, pq, DK * sizeof(float));
            }
        }

        memset(K_f32, 0, DK * KV_TILE_SZ * sizeof(float));
        memset(V32,   0, KV_TILE_SZ * DV * sizeof(float));

        for (int64_t ic = 0; ic < n_kv_cols; ic += KV_TILE_SZ) {
            const int kv_tile = (int)std::min((int64_t)KV_TILE_SZ, n_kv_cols - ic);

            bool has_neg_inf = false;

            // skip the tile entirely if all the masks are -inf
            if (mask) {
                bool can_skip = true;
                has_neg_inf = (kv_tile < KV_TILE_SZ);
                for (int tq = 0; tq < tile_rows; tq++) {
                    const ggml_fp16_t * mp_row = (const ggml_fp16_t *)((const char *) mask->data + (iq1 + tq)*mask->nb[1] + (iq2%mask->ne[2])*mask->nb[2] + (iq3%mask->ne[3])*mask->nb[3]);
                    const float   * bias_row = bias      ? (const float   *) ((const char *) bias->data      + (iq3*neq1 + iq1 + tq)*bias->nb[2] + iq2*bias->nb[1]) : nullptr;
                    const int32_t * bins     = bias_idxs ? (const int32_t *) ((const char *) bias_idxs->data + (iq3*neq1 + iq1 + tq)*bias_idxs->nb[1]) : nullptr;
                    for (int tk = 0; tk < kv_tile; tk++) {
                        float m = GGML_CPU_FP16_TO_FP32(mp_row[ic + tk]);
                        if (bias_row) {
                            GGML_ASSERT(bins[ic + tk] >= 0 && bins[ic + tk] < n_bins);
                            m += bias_row[bins[ic + tk]];
                        }
                        mask32[tq * KV_TILE_SZ + tk] = slope * m;
                        if (mask32[tq * KV_TILE_SZ + tk] != -INFINITY) {
                            can_skip = false;
                        } else {
                            has_neg_inf = true;
                        }
                    }
                    // Pad remaining mask entries with -inf
                    for (int tk = kv_tile; tk < KV_TILE_SZ; tk++) {
                        mask32[tq * KV_TILE_SZ + tk] = -INFINITY;
                    }
                }

                if (can_skip) {
                    continue;
                }
            }

            // Pack K tile transposed: K_f32[dk][kv] so KV_TILE is contiguous (SIMD dim)
            // Zero-pad the last tile so the GEMM always operates on KV_TILE_SZ columns
            for (int tk = 0; tk < kv_tile; tk++) {
                const char * k_data = (const char *)k->data + kv_row(ic + tk)*nbk1 + ik2*nbk2 + ik3*nbk3;
                if (k_type == GGML_TYPE_F16) {
                    const ggml_fp16_t * k_f16 = (const ggml_fp16_t *)k_data;
                    for (int64_t dk = 0; dk < DK; dk++) {
                        K_f32[dk * KV_TILE_SZ + tk] = GGML_CPU_FP16_TO_FP32(k_f16[dk]);
                    }
                } else if (k_type == GGML_TYPE_F32) {
                    const float * k_f32_src = (const float *)k_data;
                    for (int64_t dk = 0; dk < DK; dk++) {
                        K_f32[dk * KV_TILE_SZ + tk] = k_f32_src[dk];
                    }
                } else {
                    k_to_float(k_data, k_tmp, DK);
                    for (int64_t dk = 0; dk < DK; dk++) {
                        K_f32[dk * KV_TILE_SZ + tk] = k_tmp[dk];
                    }
                }
            }
            memset(KQ, 0, tile_rows * KV_TILE_SZ * sizeof(float));
            simd_gemm(KQ, (const float *)Q_q, K_f32, tile_rows, DK, KV_TILE_SZ);
            ggml_vec_scale_f32(tile_rows * KV_TILE_SZ, KQ, scale);

            if (logit_softcap != 0.0f) {
                ggml_vec_tanh_f32(tile_rows * KV_TILE_SZ, KQ, KQ);
                ggml_vec_scale_f32(tile_rows * KV_TILE_SZ, KQ, logit_softcap);
            }

            // Set padded KQ entries to -inf so softmax gives them zero weight
            if (kv_tile < KV_TILE_SZ) {
                for (int tq = 0; tq < tile_rows; tq++) {
                    for (int tk = kv_tile; tk < KV_TILE_SZ; tk++) {
                        KQ[tq * KV_TILE_SZ + tk] = -INFINITY;
                    }
                }
            }

            if (mask) {
                const int n_kq = tile_rows * KV_TILE_SZ;
                if (has_neg_inf) {
                    for (int i = 0; i < n_kq; i++) {
                        KQ[i] = (mask32[i] == -INFINITY) ? -INFINITY : KQ[i] + mask32[i];
                    }
                } else {
                    ggml_vec_add_f32(n_kq, KQ, KQ, mask32);
                }
            }

            bool skip[Q_TILE_SZ] = {};

            for (int tq = 0; tq < tile_rows; tq++) {
                float * kq_row = KQ + tq * KV_TILE_SZ;

                float tile_max;
                ggml_vec_max_f32(KV_TILE_SZ, &tile_max, kq_row);

                if (tile_max == -INFINITY) {
                    skip[tq] = true;
                    continue;
                }

                const float Mold = M[tq];
                const float Mnew = fmaxf(Mold, tile_max);

                if (Mnew > Mold) {
                    const float ms = expf(Mold - Mnew);
                    ggml_vec_scale_f32(DV, VKQ32 + tq * DV, ms);
                    S[tq] *= ms;
                }
                M[tq] = Mnew;


                S[tq] += ggml_vec_soft_max_f32(KV_TILE_SZ, kq_row, kq_row, Mnew);
            }

            // V accumulation: VKQ32 += softmax(KQ) * V
            // Pack V tile to contiguous F32, zero-padded
            for (int tk = 0; tk < kv_tile; tk++) {
                const char * v_data = (const char *)v->data + kv_row(ic + tk)*nbv1 + iv2*nbv2 + iv3*nbv3;
                if (v_type == GGML_TYPE_F16) {
                    ggml_cpu_fp16_to_fp32((const ggml_fp16_t *)v_data, V32 + tk * DV, DV);
                } else if (v_type == GGML_TYPE_F32) {
                    memcpy(V32 + tk * DV, v_data, DV * sizeof(float));
                } else {
                    v_to_float(v_data, V32 + tk * DV, DV);
                }
            }
            if (kv_tile < KV_TILE_SZ) {
                memset(V32 + kv_tile * DV, 0, (KV_TILE_SZ - kv_tile) * DV * sizeof(float));
            }
            for (int tq = 0; tq < tile_rows; tq++) {
                if (skip[tq]) {
                    memset(KQ + tq * KV_TILE_SZ, 0, KV_TILE_SZ * sizeof(float));
                }
            }
            simd_gemm(VKQ32, KQ, V32, tile_rows, KV_TILE_SZ, DV);
        }

        // sinks (apply only to valid rows in the tile)
        if (sinks) {
            const float s = ((float *)((char *) sinks->data))[h];

            for (int tq = 0; tq < tile_rows; tq++) {
                float ms = 1.0f;
                float vs = 1.0f;

                if (s > M[tq]) {
                    ms = expf(M[tq] - s);
                    ggml_vec_scale_f32(DV, VKQ32 + tq * DV, ms);
                } else {
                    vs = expf(s - M[tq]);
                }

                S[tq] = S[tq] * ms + vs;
            }
        }

        for (int tq = 0; tq < tile_rows; tq++) {
            // V /= S
            const float S_inv = S[tq] == 0.0f ? 0.0f : 1.0f / S[tq];
            ggml_vec_scale_f32(DV, VKQ32 + tq * DV, S_inv);

            // dst indices
            const int i1 = iq1 + tq;
            const int i2 = iq2;
            const int i3 = iq3;

            // permute(0, 2, 1, 3)
            memcpy((char *) dst->data + (i3*ne2*ne1 + i2 + i1*ne1)*nb1, VKQ32 + tq * DV, nb1);
        }

        ir += tile_rows;
    }
}

// Reduction function: combines partial results across KV chunks
// Partials layout in wdata: [n_q_heads][n_chunks][2 + DV]
static void ggml_flash_attn_ext_reduce_partials(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        const int64_t n_chunks,
        const int64_t chunk_size) {

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];

    const int64_t DK        = k->ne[0];
    const int64_t DV        = v->ne[0];
    const int64_t nek1      = k->ne[1];
    const int64_t n_q_heads = q->ne[2];

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t wdata_per_thread = DK + 2*DV + CACHE_LINE_SIZE_F32;
    float *       thread_wdata     = (float *) params->wdata + ith * wdata_per_thread;

    const int64_t partials_offset  = nth * (DK + 2*DV + CACHE_LINE_SIZE_F32);
    const int64_t partial_size     = 2 + DV;
    const float * partials_base    = (const float *) params->wdata + partials_offset;

    // Output layout
    const int64_t ne1 = dst->ne[1];
    const int64_t ne2 = dst->ne[2];
    const size_t  nb1 = dst->nb[1];

    // Each thread reduces a subset of query heads
    for (int64_t q_head = ith; q_head < n_q_heads; q_head += nth) {
        float   M_final   = -INFINITY;
        float   S_final   = 0.0f;
        float * VKQ_final = thread_wdata;
        memset(VKQ_final, 0, DV * sizeof(float));

        // Combine partials from all chunks
        for (int64_t chunk_idx = 0; chunk_idx < n_chunks; ++chunk_idx) {
            const int64_t ic_start = chunk_idx * chunk_size;
            if (ic_start >= nek1) continue;

            const float * partial   = partials_base + (q_head * n_chunks + chunk_idx) * partial_size;
            const float   M_chunk   = partial[0];
            const float   S_chunk   = partial[1];
            const float * VKQ_chunk = partial + 2;

            if (S_chunk == 0.0f) continue;

            const float M_new     = fmaxf(M_final, M_chunk);
            const float scale_old = expf(M_final - M_new);
            const float scale_new = expf(M_chunk - M_new);

            for (int64_t d = 0; d < DV; ++d) {
                VKQ_final[d] = VKQ_final[d] * scale_old + VKQ_chunk[d] * scale_new;
            }
            S_final = S_final * scale_old + S_chunk * scale_new;
            M_final = M_new;
        }

        // Normalize and write to output
        if (S_final != 0.0f) {
            const float S_inv = 1.0f / S_final;
            ggml_vec_scale_f32(DV, VKQ_final, S_inv);
        }
        // iq1=0, iq3=0 for decode
        memcpy((char *) dst->data + (0*ne2*ne1 + q_head + 0*ne1)*nb1, VKQ_final, nb1);
    }
}

#if defined(SIMD_GEMM_ROWS)

// fork: the scores of a tile (see below) in the vectors of the matrix kernels. GGML_FA_VEC_EXP: where vec.h has the
// exponential function for these vectors
#if !defined(GEMM_F32_VEC)
    // (no vector kernels)
#elif defined(__AVX512F__)
    #define GGML_FA_VEC_MIN(a, b) _mm512_min_ps(a, b)
    #define GGML_FA_VEC_MAX(a, b) _mm512_max_ps(a, b)
    #define GGML_FA_VEC_ADD(a, b) _mm512_add_ps(a, b)
    #define GGML_FA_VEC_SUB(a, b) _mm512_sub_ps(a, b)
    #define GGML_FA_VEC_MUL(a, b) _mm512_mul_ps(a, b)
    #define GGML_FA_VEC_REDUCE_MAX(x) _mm512_reduce_max_ps(x)
    #if defined(__AVX512DQ__)
        #define GGML_FA_VEC_EXP(x)    ggml_v_expf(x)
    #endif
#elif defined(__AVX__)
    #define GGML_FA_VEC_MIN(a, b) _mm256_min_ps(a, b)
    #define GGML_FA_VEC_MAX(a, b) _mm256_max_ps(a, b)
    #define GGML_FA_VEC_ADD(a, b) _mm256_add_ps(a, b)
    #define GGML_FA_VEC_SUB(a, b) _mm256_sub_ps(a, b)
    #define GGML_FA_VEC_MUL(a, b) _mm256_mul_ps(a, b)
    #define GGML_FA_VEC_REDUCE_MAX(x) ggml_fa_reduce_max(_mm_max_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1)))
    #if defined(__AVX2__) && defined(__FMA__)
        #define GGML_FA_VEC_EXP(x)    ggml_v_expf(x)
    #endif
#elif defined(__SSE2__)
    #define GGML_FA_VEC_MIN(a, b) _mm_min_ps(a, b)
    #define GGML_FA_VEC_MAX(a, b) _mm_max_ps(a, b)
    #define GGML_FA_VEC_ADD(a, b) _mm_add_ps(a, b)
    #define GGML_FA_VEC_SUB(a, b) _mm_sub_ps(a, b)
    #define GGML_FA_VEC_MUL(a, b) _mm_mul_ps(a, b)
    #define GGML_FA_VEC_REDUCE_MAX(x) ggml_fa_reduce_max(x)
    #define GGML_FA_VEC_EXP(x)    ggml_v_expf(x)
#elif defined(__ARM_NEON) && defined(__aarch64__)
    #define GGML_FA_VEC_MIN(a, b) vminnmq_f32(a, b)
    #define GGML_FA_VEC_MAX(a, b) vmaxq_f32(a, b)
    #define GGML_FA_VEC_ADD(a, b) vaddq_f32(a, b)
    #define GGML_FA_VEC_SUB(a, b) vsubq_f32(a, b)
    #define GGML_FA_VEC_MUL(a, b) vmulq_f32(a, b)
    #define GGML_FA_VEC_REDUCE_MAX(x) vmaxvq_f32(x)
    #if !defined(__ARM_FEATURE_SVE)
        #define GGML_FA_VEC_EXP(x)    ggml_v_expf(x)
    #endif
#endif

#if defined(GGML_FA_VEC_MAX) && (defined(__SSE2__) || defined(__AVX__)) // (MSVC has no name for SSE2)
static inline float ggml_fa_reduce_max(__m128 x) {
    x = _mm_max_ps(x, _mm_movehl_ps(x, x));
    x = _mm_max_ss(x, _mm_shuffle_ps(x, x, 1));
    return _mm_cvtss_f32(x);
}
#endif

static constexpr int GGML_FA_KV = 64; // the most cells of a tile

// x[j] = x[j]*scale for j < n, -INFINITY for the others of GGML_FA_KV. Returns the maximum
static inline float ggml_fa_scale_max(float * x, const int n, const float scale) {
    static constexpr int N = GGML_FA_KV;
#if defined(GGML_FA_VEC_MAX)
    static constexpr int EPR = GEMM_F32_EPR;

    // INFINITY for the n elements, -INFINITY after them
    #define GGML_FA_X8(x)  x, x, x, x, x, x, x, x
    #define GGML_FA_X64(x) GGML_FA_X8(GGML_FA_X8(x))
    static const float limits[2*N] = { GGML_FA_X64(INFINITY), GGML_FA_X64(-INFINITY) };
    #undef GGML_FA_X8
    #undef GGML_FA_X64

    const float      * lim = limits + N - n;
    const GEMM_F32_VEC vs  = GEMM_F32_VEC_SET1(scale);

    // the elements after the n are not set and may be NaN: the minimum has to be the limit then (on x86 it is the second
    // value, FMINNM gives the number)
    GEMM_F32_VEC max[4];
    for (int j = 0; j < N; j += 4*EPR) {
        for (int r = 0; r < 4; ++r) {
            const int i = j + r*EPR;
            const GEMM_F32_VEC y = GGML_FA_VEC_MIN(GGML_FA_VEC_MUL(GEMM_F32_VEC_LOAD(x + i), vs), GEMM_F32_VEC_LOAD(lim + i));
            GEMM_F32_VEC_STORE(x + i, y);
            max[r] = j == 0 ? y : GGML_FA_VEC_MAX(max[r], y);
        }
    }
    return GGML_FA_VEC_REDUCE_MAX(GGML_FA_VEC_MAX(GGML_FA_VEC_MAX(max[0], max[1]), GGML_FA_VEC_MAX(max[2], max[3])));
#else
    float res = -INFINITY;
    for (int j = 0; j < N; ++j) {
        x[j] = j < n ? x[j]*scale : -INFINITY;
        res  = MAX(res, x[j]);
    }
    return res;
#endif
}

// x[j] = exp(x[j] - max) for GGML_FA_KV elements. Returns their sum
static inline float ggml_fa_exp(float * x, const float max) {
    static constexpr int N = GGML_FA_KV;
#if defined(GGML_FA_VEC_EXP)
    static constexpr int EPR = GEMM_F32_EPR;

    const GEMM_F32_VEC vm = GEMM_F32_VEC_SET1(max);

    GEMM_F32_VEC sum[4];
    for (int j = 0; j < N; j += 4*EPR) {
        for (int r = 0; r < 4; ++r) {
            const int i = j + r*EPR;
            const GEMM_F32_VEC y = GGML_FA_VEC_EXP(GGML_FA_VEC_SUB(GEMM_F32_VEC_LOAD(x + i), vm));
            GEMM_F32_VEC_STORE(x + i, y);
            sum[r] = j == 0 ? y : GGML_FA_VEC_ADD(sum[r], y);
        }
    }
    float s[4];
    simd_gemm_hsum4(sum[0], sum[1], sum[2], sum[3], s);
    return (s[0] + s[1]) + (s[2] + s[3]);
#else
    return (float) ggml_vec_soft_max_f32(N, x, x, max);
#endif
}

// exp(x) for x <= 0, relative error about 1e-7. Below -87 it is exp(-87), 1.6e-38: nothing beside the 1 of a row's largest score,
// and no case of its own is needed for small or infinite arguments
#if defined(GEMM_F32_VEC) && (defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__)) || (defined(__ARM_NEON) && defined(__aarch64__)))
#define GGML_FA_VEC_EXP0
static inline GEMM_F32_VEC ggml_fa_exp0(GEMM_F32_VEC x) {
    #define C(c) GEMM_F32_VEC_SET1(c)
    // (a NaN stays one: on x86 the maximum is its second argument then)
    x = GGML_FA_VEC_MAX(C(-87.0f), x);
#if defined(__AVX512F__)
    const GEMM_F32_VEC r = C(0x1.8p23f);
#else
    const GEMM_F32_VEC r = C(0x1.8p23f + 127.0f); // the lowest bits of z: the exponent of 2^n
#endif
    const GEMM_F32_VEC z = GEMM_F32_VEC_FMA(r, x, C(0x1.715476p+0f));
    const GEMM_F32_VEC n = GGML_FA_VEC_SUB(z, r);
    const GEMM_F32_VEC b = GEMM_F32_VEC_FMA(x, n, C(-0x1.62e430p-1f));
    const GEMM_F32_VEC u = GGML_FA_VEC_MUL(b, b);
    const GEMM_F32_VEC p = GEMM_F32_VEC_FMA(GEMM_F32_VEC_FMA(C(0x1.fffdb6p-2f), b, C(0x1.555e66p-3f)), u,
                                            GEMM_F32_VEC_FMA(C(0x1.573e2ep-5f), b, C(0x1.0e4020p-7f)));
#if defined(__AVX512F__)
    return _mm512_scalef_ps(GEMM_F32_VEC_FMA(GEMM_F32_VEC_FMA(C(1.0f), b, C(0x1.ffffecp-1f)), u, p), n);
#elif defined(__AVX2__)
    const __m256 k = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(z), 23));
    return GEMM_F32_VEC_FMA(k, k, GEMM_F32_VEC_FMA(GGML_FA_VEC_MUL(b, C(0x1.ffffecp-1f)), u, p));
#else
    const float32x4_t k = vreinterpretq_f32_u32(vshlq_n_u32(vreinterpretq_u32_f32(z), 23));
    return GEMM_F32_VEC_FMA(k, k, GEMM_F32_VEC_FMA(GGML_FA_VEC_MUL(b, C(0x1.ffffecp-1f)), u, p));
#endif
    #undef C
}

// GCC for aarch64 moves loads up until it is out of registers and has values on the stack. It moves nothing across this empty statement
#if defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#define GGML_FA_IN_ORDER() __asm__ volatile("")
#else
#define GGML_FA_IN_ORDER()
#endif

// y[i] = the largest element of vector i
static inline void ggml_fa_hmax4(GEMM_F32_VEC a, GEMM_F32_VEC b, GEMM_F32_VEC c, GEMM_F32_VEC d, float * y) {
#if defined(__AVX512F__)
    const __m512 ab = _mm512_max_ps(_mm512_unpacklo_ps(a, b), _mm512_unpackhi_ps(a, b));
    const __m512 cd = _mm512_max_ps(_mm512_unpacklo_ps(c, d), _mm512_unpackhi_ps(c, d));
    const __m512 x  = _mm512_max_ps(_mm512_shuffle_ps(ab, cd, 0x44), _mm512_shuffle_ps(ab, cd, 0xee));
    const __m256 h  = _mm256_max_ps(_mm512_castps512_ps256(x), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(x), 1)));
    _mm_storeu_ps(y, _mm_max_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1)));
#elif defined(__AVX2__)
    const __m256 ab = _mm256_max_ps(_mm256_unpacklo_ps(a, b), _mm256_unpackhi_ps(a, b));
    const __m256 cd = _mm256_max_ps(_mm256_unpacklo_ps(c, d), _mm256_unpackhi_ps(c, d));
    const __m256 x  = _mm256_max_ps(_mm256_shuffle_ps(ab, cd, 0x44), _mm256_shuffle_ps(ab, cd, 0xee));
    _mm_storeu_ps(y, _mm_max_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1)));
#else
    vst1q_f32(y, vpmaxq_f32(vpmaxq_f32(a, b), vpmaxq_f32(c, d)));
#endif
}
#endif

// The next GGML_FA_KV scores x[i] of n rows without a mask join the softmax of the rows: x = exp(x - M), M the largest score of
// the row so far. sum[i] are the sums of row i relative to M, D of them, then M and the sum of the softmax
static void ggml_fa_softmax(const int n, float * const * x, float * const * sum, const int D) {
    const auto add_max = [&](const int i, const float m) {
        float & M = sum[i][D];
        if (m > M) {
            const float a = expf(M - m);
            ggml_vec_scale_f32(D, sum[i], a);
            sum[i][D + 1] *= a;
            M = m;
        }
    };
#if defined(GGML_FA_VEC_EXP0)
    static constexpr int N   = GGML_FA_KV;
    static constexpr int EPR = GEMM_F32_EPR;

    // four rows at a time: the maximum and the sum across their vectors are one step for all of them
    for (int i = 0; i < n; i += 4) {
        const int m = MIN(4, n - i);

        GEMM_F32_VEC v[4];
        float        y[4];
        for (int l = 0; l < m; ++l) {
            const float * p = x[i + l];
            GEMM_F32_VEC r[4];
            for (int k = 0; k < 4; ++k) {
                r[k] = GEMM_F32_VEC_LOAD(p + k*EPR);
            }
            for (int j = 4*EPR; j < N; j += 4*EPR) {
                for (int k = 0; k < 4; ++k) {
                    r[k] = GGML_FA_VEC_MAX(r[k], GEMM_F32_VEC_LOAD(p + j + k*EPR));
                }
            }
            v[l] = GGML_FA_VEC_MAX(GGML_FA_VEC_MAX(r[0], r[1]), GGML_FA_VEC_MAX(r[2], r[3]));
        }
        for (int l = m; l < 4; ++l) {
            v[l] = v[0];
        }
        ggml_fa_hmax4(v[0], v[1], v[2], v[3], y);
        for (int l = 0; l < m; ++l) {
            add_max(i + l, y[l]);
        }
        for (int l = 0; l < m; ++l) {
            float * p = x[i + l];
            const GEMM_F32_VEC vm = GEMM_F32_VEC_SET1(sum[i + l][D]);
            GEMM_F32_VEC s[4];
            for (int j = 0; j < N; j += 4*EPR) {
                for (int k = 0; k < 4; ++k) {
                    const GEMM_F32_VEC e = ggml_fa_exp0(GGML_FA_VEC_SUB(GEMM_F32_VEC_LOAD(p + j + k*EPR), vm));
                    GEMM_F32_VEC_STORE(p + j + k*EPR, e);
                    s[k] = j == 0 ? e : GGML_FA_VEC_ADD(s[k], e);
                    GGML_FA_IN_ORDER();
                }
            }
            v[l] = GGML_FA_VEC_ADD(GGML_FA_VEC_ADD(s[0], s[1]), GGML_FA_VEC_ADD(s[2], s[3]));
        }
        simd_gemm_hsum4(v[0], v[1], v[2], v[3], y);
        for (int l = 0; l < m; ++l) {
            sum[i + l][D + 1] += y[l];
        }
    }
#else
    for (int i = 0; i < n; ++i) {
        add_max(i, ggml_fa_scale_max(x[i], GGML_FA_KV, 1.0f));
        sum[i][D + 1] += ggml_fa_exp(x[i], sum[i][D]);
    }
#endif
}

// fork: attention with the query rows of a K/V head side by side
//
// The rows of q (heads and tokens) that read the same K/V head run together over tiles of its cells: a row of K or V is
// read once for some or all of them, and the scores are dot products of whole rows of K. A tile has the next cells that
// the mask leaves open to a row of q, up to 64 of them, however far they are apart.
//
// The rounding: a row of q has sums of its own for every tile, relative to the maximum of its scores there. They are added
// up in the order of the tiles, scaled to the maximum so far (a running softmax). Where a row's tiles end depends on its
// mask alone, and hidden cells behind its last open one don't matter. So its output has the same bits at any thread count,
// with any other tokens in the batch and in a cache of any size.
struct ggml_fa_grouped {
    static constexpr int64_t KV       = GGML_FA_KV; // also the cells of a word of the mask, the bits of a uint64_t
    static constexpr int64_t EPR      = 16;         // rows are padded to a multiple of this
    static constexpr int64_t KX       = KV + EPR;   // from the scores of a row to those of the next (the kernels write past 64)
    static constexpr int64_t MAX_ROWS = 264;        // rows of q in a chunk of work, long ones: 256 KB of them
    static constexpr int64_t MAX_SUMS = 65536;      // sums of single tiles in memory
    static constexpr int64_t MAX_COPY = 128;        // rows of K or V in memory, padded and in F32
    static constexpr int64_t MAX_PART = 16*1024;    // bytes of K or V that many rows of q read before the next ones: of K some
                                                    // whole rows, of V a slice of all rows of a tile
    // floats between two copied rows: with 64 bytes more than their length, rows of 2 KB don't share a few sets of the first cache
    static constexpr int64_t GAP      = 16;
    // without a mask: the most rows of q in a chunk, and those that have their scores, the softmax and the sums of V one after the
    // other: a multiple of the kernels' 5 and 6
    static constexpr int64_t MAX_WIDE = 480;
    static constexpr int     MAX_STEP = 60;
    // rows of q a cell from which those with different cells run together
#if defined(__ARM_NEON)
    static constexpr int64_t MIN_USE  = 12;
#else
    static constexpr int64_t MIN_USE  = 40;
#endif

    ggml_tensor * dst;

    const ggml_tensor * q;
    const ggml_tensor * k;
    const ggml_tensor * v;
    const ggml_tensor * mask;
    const ggml_tensor * kv_rows;
    const ggml_tensor * bias;
    const ggml_tensor * bias_idxs;

    int64_t DKP; // the padded sizes of a row
    int64_t DVP;
    int64_t max_rows; // of a chunk

    bool v_is_k;   // one tensor for both
    bool in_place; // the kernels read the rows of K and V where they are

    int64_t n_token;
    int64_t n_cell;
    int64_t n_group;  // rows of q that read a K/V head: [head, token]
    int64_t n_row;    // rows of q:                      [n_group, K/V head, stream]
    int64_t n_mask;   // rows of the mask:               [token, head, stream]
    int64_t n_word;   // words of a row of the mask

    // the work: blocks of rows, times ranges of words if there are few rows for the threads
    bool    split;
    int64_t n_block;
    int64_t block;    // rows of a block
    int64_t n_range;
    int64_t range;    // words of a range
    int64_t n_part;   // (no mask) parts of the rows of a K/V head, a block each; 0: blocks as above

    // floats of the sums of a row: those of V, the maximum of the scores, the sum of the softmax
    int64_t n_sum;

    float scale;
    float max_bias;
    float logit_softcap;

    // a row of q and what belongs to it
    struct row {
        const float       * q;
        const uint64_t    * open; // the cells that the mask leaves open, a bit each
        const ggml_fp16_t * mask;
        const float       * bias;
        const int32_t     * bins;
        float               slope;
        float             * sum;
    };

    // a tile of a row of the mask
    struct tile {
        int64_t i0;        // the word where it starts, n_word: there is none
        int64_t i1;        // the word after its last cell
        int64_t next;      // where the next tile starts
        int     n;         // its cells
        bool    listed;    // cells is set
        int32_t cells[KV];
    };

    // rows of q that have the same cells in their tile
    struct group {
        const row * rows;
        int         n_rows;
        tile     ** t;
        float     * x; // their scores     [KX, n_rows]
        float     * y; // their sums of V  [n_sum, n_rows]
        int         j; // cells that are done
    };

    // K or V of a K/V head
    struct head {
        const char    * data;
        size_t          nb;
        const int32_t * rows; // the rows of the cells if they are not in order
        int64_t         D;
        int64_t         DP;

        const void * row(const int64_t c) const {
            if (!rows) {
                return data + c*nb;
            }
            // (the mask hides the padding of kv_rows)
            GGML_ASSERT(rows[c] >= 0);
            return data + rows[c]*nb;
        }
    };

    head get_head(const ggml_tensor * kv, const int64_t ig, const int64_t DP) const {
        const int64_t s = ig/kv->ne[2];
        head h;
        h.data = (const char *) kv->data + ig%kv->ne[2]*kv->nb[2] + (s*kv->ne[3]/q->ne[3])*kv->nb[3];
        h.nb   = kv->nb[1];
        h.rows = kv_rows ? (const int32_t *) ((const char *) kv_rows->data + s*kv_rows->nb[1]) : nullptr;
        h.D    = kv->ne[0];
        h.DP   = DP;
        return h;
    }

    ggml_fa_grouped(ggml_tensor * dst, const int nth) : dst(dst) {
        q         = dst->src[0];
        k         = dst->src[1];
        v         = dst->src[2];
        mask      = dst->src[3];
        kv_rows   = dst->src[5];
        bias      = dst->src[6];
        bias_idxs = dst->src[7];

        DKP = GGML_PAD(k->ne[0], EPR);
        DVP = GGML_PAD(v->ne[0], mask ? EPR : GEMM_ROWS_EPR);

        v_is_k   = k->data == v->data && ggml_are_same_shape(k, v) && ggml_are_same_stride(k, v);
        in_place = DKP == k->ne[0] && DVP == v->ne[0] && (k->type == GGML_TYPE_F32 || GEMM_ROWS_F16);

        n_token = q->ne[1];
        n_cell  = kv_rows ? kv_rows->ne[0] : k->ne[1];
        n_group = q->ne[2]/k->ne[2]*n_token;
        n_row   = q->ne[2]*n_token*q->ne[3];
        n_mask  = mask ? n_token*mask->ne[2]*q->ne[3] : 0;
        n_word  = (n_cell + KV - 1)/KV;
        n_sum   = DVP + EPR;

        // Few rows for the threads: the cells are shared out too, and the sums of their tiles added up afterwards. That
        // gives the same bits.
        // (not without a mask, see compute_columns)
        split = mask && nth > 1 && n_word > 1 && n_row < 32*nth && n_row*n_word <= MAX_SUMS;

        // two chunks a thread, or four of them if they are large: whole K/V heads or whole blocks of the kernels
        const int64_t n_all   = split ? n_row*n_word : n_row;
        const int64_t n_chunk = nth == 1 ? 1 : n_all < 256*nth ? 2*nth : 4*nth;
        const int64_t n       = (n_all + n_chunk - 1)/n_chunk;
        if (mask) {
            max_rows = MIN(MAX_ROWS, MAX(256*1024/(DKP*(int64_t) sizeof(float)), 24)/12*12);
        } else {
            // 512 KB of rows of q and their sums
            max_rows = MIN(MAX_WIDE, MAX(512*1024/((DKP + GAP + n_sum)*(int64_t) sizeof(float)), 2*GEMM_ROWS_STEP));
        }
        const int64_t n_max   = MIN(n, split ? MIN(n_group, max_rows) : max_rows);
        block   = n_max >= n_group ? n_max/n_group*n_group : MIN(MAX(n_max/GEMM_ROWS_RM, 1)*GEMM_ROWS_RM, n_group);
        n_part  = 0;
        if (!mask && n_max < n_group) {
            // parts of about one size, so that no chunk has the rows of two heads
            block   = MAX(n_max, 2*GEMM_ROWS_STEP); // (no more than max_rows)
            n_part  = (n_group + block - GEMM_ROWS_STEP - 1)/(block - GEMM_ROWS_STEP);
        }
        n_block = n_part ? n_row/n_group*n_part : (n_row + block - 1)/block;
        range   = split ? MAX(n/block, 1) : n_word;
        n_range = (n_word + range - 1)/range;

        scale         = ggml_get_op_params_f32(dst, 0);
        max_bias      = ggml_get_op_params_f32(dst, 1);
        logit_softcap = ggml_get_op_params_f32(dst, 2);

        if (logit_softcap != 0.0f) {
            scale /= logit_softcap;
        }
    }

    static bool supported(const ggml_tensor * dst) {
        const ggml_tensor * q = dst->src[0];
        const ggml_tensor * k = dst->src[1];
        const ggml_tensor * v = dst->src[2];
        // (a device that takes a part of the heads may get none of them, and the plan asks for the work memory of empty nodes, too)
        if (ggml_is_empty(dst) || ggml_is_empty(k) || (dst->src[5] && ggml_is_empty(dst->src[5]))) {
            return false;
        }
        return q->type == GGML_TYPE_F32 && (k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16) && k->type == v->type &&
            k->ne[2] == v->ne[2] && k->ne[3] == v->ne[3];
    }

    // The memory of a thread: copies of rows of K and V, the scores and the sums of V of a tile, copies of rows of q, the tiles
    // of the rows of the mask
    struct memory {
        float * copy;
        float * x;
        float * y;
        float * q;
        tile  * tiles;
    };

    static constexpr int64_t TILES_SIZE = GGML_PAD((MAX_ROWS + 1)*sizeof(tile), CACHE_LINE_SIZE)/sizeof(float);

    // the rows of a block
    void get_block(const int64_t ib, int64_t & r0, int64_t & r1) const {
        if (n_part) {
            const int64_t p = ib%n_part;
            r0 = ib/n_part*n_group;
            r1 = r0 + (p + 1 == n_part ? n_group : n_group*(p + 1)/n_part/GEMM_ROWS_STEP*GEMM_ROWS_STEP);
            r0 = r0 + n_group*p/n_part/GEMM_ROWS_STEP*GEMM_ROWS_STEP;
        } else {
            r0 = ib*block;
            r1 = MIN(r0 + block, n_row);
        }
    }

    // in floats
    int64_t buf_size() const {
        return MAX_COPY*(MAX(DKP, DVP) + GAP) + max_rows*(KX + n_sum + DKP + GAP) + TILES_SIZE;
    }

    memory get_memory(float * buf) const {
        memory mem;
        mem.copy  = buf;
        mem.x     = mem.copy + MAX_COPY*(MAX(DKP, DVP) + GAP);
        mem.y     = mem.x    + max_rows*KX;
        mem.q     = mem.y    + max_rows*n_sum;
        mem.tiles = (tile *) (buf + buf_size() - TILES_SIZE);
        return mem;
    }

    // enough for nth threads or fewer
    size_t work_size(const int nth) const {
        const int64_t n_sums = MAX(split ? n_row*n_word : 0, nth*max_rows);
        return CACHE_LINE_SIZE*(nth + 2) + sizeof(uint64_t)*n_mask*n_word + sizeof(float)*(nth*buf_size() + n_sums*n_sum);
    }

    const ggml_fp16_t * mask_row(const int64_t t, const int64_t h, const int64_t s) const {
        return (const ggml_fp16_t *) ((const char *) mask->data + t*mask->nb[1] + (h%mask->ne[2])*mask->nb[2] + (s%mask->ne[3])*mask->nb[3]);
    }

    // the open cells in the words i0 .. i1 of all rows of the mask [n_word, n_mask]. Returns whether the mask is 0 there.
    bool find_open(const int64_t i0, const int64_t i1, uint64_t * open) const {
        ggml_fp16_t nonzero = 0;
        for (int64_t i = i0; i < i1; ++i) {
            const int64_t im = i/n_word;
            const int64_t ic = i%n_word*KV;
            const int64_t s  = im/(n_mask/q->ne[3]);
            const int64_t n  = MIN(KV, n_cell - ic);

            const ggml_fp16_t * mp = mask_row(im%n_token, im/n_token, s) + ic;

            // 0: hidden
            uint16_t x[KV] = {};
            for (int64_t j = 0; j < n; ++j) {
                x[j] = mp[j] ^ 0xfc00; // -INFINITY
            }

            int n_open = 0;
            for (int64_t j = 0; j < KV; ++j) {
                n_open += x[j] != 0;
            }

            uint64_t bits = 0;
            if (n_open == KV) {
                bits = ~bits;
            } else if (n_open > 0) {
                for (int64_t j = 0; j < KV; ++j) {
                    bits |= (uint64_t) (x[j] != 0) << j;
                }
            }
            open[i] = bits;

            for (int64_t j = 0; j < n; ++j) {
                nonzero |= x[j] != 0 ? mp[j] : 0;
            }
        }
        return nonzero == 0;
    }

    static int count(const uint64_t bits) {
        return (int) std::bitset<KV>(bits).count();
    }

    // the zeros below the lowest one
    static int lowest(const uint64_t bits) {
#if defined(__GNUC__)
        return __builtin_ctzll(bits);
#else
        return count(~bits & (bits - 1));
#endif
    }

    // word i of a row of the mask
    uint64_t word(const uint64_t * open, const int64_t i) const {
        return open ? open[i] : ~(uint64_t) 0 >> (KV - MIN(KV, n_cell - i*KV));
    }

    // the tile of a row that starts in word i: the next words join it while the open cells of all of them fit in
    void find_tile(const uint64_t * open, const int64_t i, tile & t) const {
        t.i0   = i;
        t.i1   = i + 1;
        t.next = i + 1;
        t.n    = count(word(open, i));
        t.listed = false;
        for (; t.next < n_word; ++t.next) {
            const int m = count(word(open, t.next));
            if (m > 0) {
                if (t.n + m > KV) {
                    break;
                }
                t.n += m;
                t.i1 = t.next + 1;
            }
        }
    }

    void next_tile(const uint64_t * open, tile & t) const {
        if (t.next < n_word) {
            find_tile(open, t.next, t);
        } else {
            t.i0 = n_word;
        }
    }

    // the first tile of a row that starts in word i or after it
    void first_tile(const uint64_t * open, const int64_t i, tile & t) const {
        t.next = 0;
        while (t.next < n_word && word(open, t.next) == 0) {
            ++t.next;
        }
        do {
            next_tile(open, t);
        } while (t.i0 < i);
    }

    void list_cells(const uint64_t * open, tile & t) const {
        if (t.listed) {
            return;
        }
        t.listed = true;
        if (t.n == KV && t.i1 == t.i0 + 1) {
            for (int j = 0; j < KV; ++j) {
                t.cells[j] = (int32_t) (t.i0*KV + j);
            }
            return;
        }
        int n = 0;
        for (int64_t i = t.i0; i < t.i1; ++i) {
            for (uint64_t bits = word(open, i); bits != 0; bits &= bits - 1) {
                t.cells[n++] = (int32_t) (i*KV + lowest(bits));
            }
        }
    }

    // a row of K or V, padded and in F32: where it is or in y
    const void * load_row(const head & h, const int64_t c, float * y) const {
        const void * x = h.row(c);
        if (k->type == GGML_TYPE_F16) {
            ggml_cpu_fp16_to_fp32((const ggml_fp16_t *) x, y, h.D);
        } else if (h.D == h.DP) {
            return x;
        } else {
            memcpy(y, x, h.D*sizeof(float));
        }
        for (int64_t j = h.D; j < h.DP; ++j) {
            y[j] = 0.0f;
        }
        return y;
    }

    // from the products x of a row in the cells of a tile to its scores. Returns their maximum
    float finish_scores(const row & r, const tile & t, const bool mask_zero, float * x) const {
        const int n = t.n;

        float last = scale; // the factor of the last step
        if (logit_softcap != 0.0f) {
            ggml_vec_scale_f32(n, x, scale);
            ggml_vec_tanh_f32(n, x, x);
            last = logit_softcap;
        }
        if (r.mask && (!mask_zero || bias)) {
            ggml_vec_scale_f32(n, x, last);
            last = 1.0f;
            for (int j = 0; j < n; ++j) {
                float y = GGML_CPU_FP16_TO_FP32(r.mask[t.cells[j]]);
                if (bias) {
                    const int32_t bin = r.bins[t.cells[j]];
                    GGML_ASSERT(bin >= 0 && bin < bias->ne[0]);
                    y += r.bias[bin];
                }
                x[j] += y*r.slope;
            }
        }
        return ggml_fa_scale_max(x, n, last);
    }

    void clear(float * sum) const {
        memset(sum, 0, n_sum*sizeof(float));
        sum[DVP] = -INFINITY;
    }

    // The next tile joins the sums of a row: x are its sums of V, m the maximum of its scores and s the sum of its softmax
    void join(float * sum, const float * x, const float m, const float s) const {
        // (every score is -INFINITY)
        if (m == -INFINITY) {
            return;
        }
        float & M = sum[DVP];
        float & S = sum[DVP + 1];

        float a = 1.0f;
        float b = 1.0f;
        if (m > M) {
            a = expf(M - m);
            S = S*a + s;
            M = m;
        } else {
            b = expf(m - M);
            S = S + s*b;
        }
        simd_gemm_rows_join(sum, x, a, b, (int) DVP);
    }

    // (split) the sums of the tile of a row that starts in word i, sums: those of its first word
    float * tile_sum(float * sums, const int64_t i) const {
        return sums + i*n_row*n_sum;
    }

    // (split) adds the sums of the single tiles of a row in their order
    void add_tiles(float * sum, const uint64_t * open, float * sums) const {
        tile t;
        for (first_tile(open, 0, t); t.i0 < n_word; next_tile(open, t)) {
            const float * x = tile_sum(sums, t.i0);
            join(sum, x, x[DVP], x[DVP + 1]);
        }
    }

    // row r of q, sum: for its sums, buf: for a padded copy (null: the row as it is, or it is not read)
    row get_row(const int64_t r, const uint64_t * open, float * sum, float * buf) const {
        const int64_t n_rep = n_group/n_token;
        const int64_t s     = r/n_group/k->ne[2];
        const int64_t t     = r%n_group/n_rep;
        const int64_t h     = r%n_group%n_rep + r/n_group%k->ne[2]*n_rep;

        row x = {};
        x.q     = (const float *) ((const char *) q->data + t*q->nb[1] + h*q->nb[2] + s*q->nb[3]);
        x.slope = 1.0f;
        x.sum   = sum;

        if (buf) {
            memcpy(buf, x.q, k->ne[0]*sizeof(float));
            memset(buf + k->ne[0], 0, (DKP - k->ne[0])*sizeof(float));
            x.q = buf;
        }
        if (mask) {
            x.open = open + (h%mask->ne[2]*n_token + t + s*(n_mask/q->ne[3]))*n_word;
            x.mask = mask_row(t, h, s);
        }
        if (bias) {
            // the queries of all streams are flattened
            x.bias = (const float   *) ((const char *) bias->data      + (s*n_token + t)*bias->nb[2] + h*bias->nb[1]);
            x.bins = (const int32_t *) ((const char *) bias_idxs->data + (s*n_token + t)*bias_idxs->nb[1]);
        }
        if (max_bias > 0.0f) {
            const uint32_t n_head      = q->ne[2];
            const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(n_head));

            const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
            const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

            x.slope = h < n_head_log2 ? powf(m0, h + 1) : powf(m1, 2*(h - n_head_log2) + 1);
        }
        return x;
    }

    // the products of the rows of a group and n rows of K, those of its cells from j on
    // ahead: n_ahead other rows of K or V that are needed after these
    void dot(const group & g, const int j, const int n, const void * const * pk, const void * const * ahead, const int n_ahead, const bool f16) const {
        for (int i = 0, nr; i < g.n_rows; i += nr) {
            nr = simd_gemm_rows_next(g.n_rows - i);
            float       * px[GEMM_ROWS_RM];
            const float * pq[GEMM_ROWS_RM];
            for (int l = 0; l < nr; ++l) {
                px[l] = g.x + (i + l)*KX + j;
                pq[l] = g.rows[i + l].q;
            }
            simd_gemm_rows_dot(px, pq, pk, ahead, i == 0 ? n_ahead : 0, f16, nr, (int) DKP, n);
        }
    }

    // from the products to the softmax of each row, relative to the maximum of its scores in the tile
    void softmax(const group & g, const bool mask_zero) const {
        for (int i = 0; i < g.n_rows; ++i) {
            g.y[i*n_sum + DVP] = finish_scores(g.rows[i], **g.t, mask_zero, g.x + i*KX);
        }
        for (int i = 0; i < g.n_rows; ++i) {
            g.y[i*n_sum + DVP + 1] = ggml_fa_exp(g.x + i*KX, g.y[i*n_sum + DVP]);
        }
    }

    // adds the products of the softmax and n rows of V, those of the cells from j on, to the sums of the tile. By slices of the rows
    // of V (F32) that stay in the first cache: all rows of q read one before the next, and their sums are loaded once for n cells
    void add(const group & g, const int j, const int n, const void * const * pv, const void * const * ahead, const int n_ahead, const bool f16) const {
        const int64_t slice = f16 ? DVP : MAX(MAX_PART/(n*(int64_t) sizeof(float))/(4*EPR), 1)*(4*EPR);
        for (int64_t d = 0; d < DVP; d += slice) {
            const void * ps[KV];
            for (int l = 0; l < n && d > 0; ++l) {
                ps[l] = (const float *) pv[l] + d;
            }
            for (int i = 0, nr; i < g.n_rows; i += nr) {
                nr = simd_gemm_rows_next(g.n_rows - i);
                float       * py[GEMM_ROWS_RM];
                const float * px[GEMM_ROWS_RM];
                for (int l = 0; l < nr; ++l) {
                    py[l] = g.y + (i + l)*n_sum + d;
                    px[l] = g.x + (i + l)*KX + j;
                }
                simd_gemm_rows_add(py, px, d > 0 ? ps : pv, ahead, i == 0 ? n_ahead : 0, j == 0, f16, nr, n, (int) MIN(slice, DVP - d));
            }
        }
    }

    // the tile joins the sums of the rows (split: afterwards, see add_tiles)
    void join(const group & g) const {
        for (int i = 0; i < g.n_rows && !split; ++i) {
            const float * y = g.y + i*n_sum;
            join(g.rows[i].sum, y, y[DVP], y[DVP + 1]);
        }
    }

    // Loads K or V part by part, so that the rows of q find them in a near cache: fn(group, j, n, p), p are the rows of the
    // group's n cells from j on that are in the part. whole: a single group's tile is one part
    template <typename F>
    void for_parts(group * g, const int n_g, const head & h, float * copy, const bool whole, const F & fn) const {
        // (the kernels want more pointers than there are rows)
        const auto pad = [](const void ** p, const int n) {
            for (int l = 0; l < GEMM_ROWS_PAD; ++l) {
                p[n + l] = p[0];
            }
        };

        if (n_g == 1) {
            const int n_part = whole ? KV : (int) MAX(MIN(MAX_PART/(h.DP*(int64_t) sizeof(float)), KV)/4*4, 4);

            const tile & t = **g[0].t;
            for (int j = 0; j < t.n; j += n_part) {
                const void * p[KV + GEMM_ROWS_PAD];
                const int n = MIN(n_part, t.n - j);
                for (int l = 0; l < n; ++l) {
                    p[l] = load_row(h, t.cells[j + l], copy + l*(h.DP + GAP));
                }
                pad(p, n);
                fn(g[0], j, n, p);
            }
            return;
        }

        // a part has the next MAX_COPY cells that are open in any of the groups, from RANGE words at most
        static constexpr int64_t RANGE = 8;
        const void * p[RANGE*KV] = {};

        int64_t i_end = 0;
        for (int a = 0; a < n_g; ++a) {
            g[a].j = 0;
            i_end  = MAX(i_end, (*g[a].t)->i1);
        }
        int64_t  i    = (*g[0].t)->i0;
        uint64_t bits = any_cells(g, n_g, i);
        while (i < i_end) {
            const int64_t ic = i*KV;
            for (int n = 0; i < i_end && i*KV < ic + RANGE*KV; ) {
                for (; bits != 0 && n < MAX_COPY; bits &= bits - 1) {
                    const int64_t c = i*KV + lowest(bits);
                    p[c - ic] = load_row(h, c, copy + n*(h.DP + GAP));
                    n++;
                }
                if (bits != 0) {
                    break;
                }
                bits = ++i < i_end ? any_cells(g, n_g, i) : 0;
            }
            // the cell after the part
            const int64_t end = i*KV + (bits != 0 ? lowest(bits) : 0);

            for (int a = 0; a < n_g; ++a) {
                const tile & t = **g[a].t;
                const int    j = g[a].j;

                const void * pg[KV + GEMM_ROWS_PAD];
                int n = 0;
                for (; j + n < t.n && t.cells[j + n] < end; ++n) {
                    pg[n] = p[t.cells[j + n] - ic];
                }
                if (n > 0) {
                    pad(pg, n);
                    fn(g[a], j, n, pg);
                    g[a].j = j + n;
                }
            }
        }
    }

    // the cells of word i that are in a tile of one of the groups or more
    uint64_t any_cells(const group * g, const int n_g, const int64_t i) const {
        uint64_t bits = 0;
        for (int a = 0; a < n_g; ++a) {
            bits |= i < (*g[a].t)->i1 ? word(g[a].rows[0].open, i) : 0;
        }
        return bits;
    }

    // adds the tiles of the groups to the sums of their rows
    void add_groups(group * g, const int n_g, const head & hk, const head & hv, const bool mask_zero, const memory & mem) const {
        for (int a = 0; a < n_g; ++a) {
            list_cells(g[a].rows[0].open, **g[a].t);
        }
        for_parts(g, n_g, hk, mem.copy, false, [&](const group & x, const int j, const int n, const void * const * p) {
            dot(x, j, n, p, nullptr, 0, false);
        });
        for (int a = 0; a < n_g; ++a) {
            softmax(g[a], mask_zero);
        }
        for_parts(g, n_g, hv, mem.copy, true, [&](const group & x, const int j, const int n, const void * const * p) {
            add(x, j, n, p, nullptr, 0, false);
        });
        for (int a = 0; a < n_g; ++a) {
            join(g[a]);
        }
    }

    // the same for one group of a few rows, which read K and V where they are. next: their next tile
    void add_few(const group & g, tile & next, const head & hk, const head & hv, const bool mask_zero) const {
        const uint64_t * open = g.rows[0].open;
        const bool       f16  = k->type == GGML_TYPE_F16;
        const bool       same = DKP == DVP;

        tile & t = **g.t;
        list_cells(open, t);

        const void * pk[KV + GEMM_ROWS_PAD];
        const void * pv[KV];
        for (int j = 0; j < t.n; ++j) {
            pk[j] = hk.row(t.cells[j]);
        }
        for (int j = 0; j < t.n; ++j) {
            pv[j] = hv.row(t.cells[j]);
        }
        for (int l = 0; l < GEMM_ROWS_PAD; ++l) {
            pk[t.n + l] = pk[0];
        }
        const void * pn[KV];
        int n_next = 0;
        if (same && next.i0 < n_word) {
            list_cells(open, next);
            n_next = next.n;
            for (int j = 0; j < n_next; ++j) {
                pn[j] = hk.row(next.cells[j]);
            }
        }
        dot(g, 0, t.n, pk, pv, same && !v_is_k ? t.n : 0, f16);
        softmax(g, mask_zero);
        add(g, 0, t.n, pv, pn, n_next, f16);
        join(g);
    }

    // Adds the tiles that start in the words i0 .. i1 to the sums of n_rows rows, all of K/V head ig (of all streams)
    void add_words(const int64_t ig, const row * rows, const int n_rows, const int64_t i0, const int64_t i1, const bool mask_zero,
            const memory & mem) const {
        const head hk = get_head(k, ig, DKP);
        const head hv = get_head(v, ig, DVP);

        // the rows with the same row of the mask have the same tiles
        int    first[MAX_ROWS + 1];
        tile * tiles[MAX_ROWS];
        int    n_run = 0;
        for (int i = 0; i < n_rows; ++i) {
            if (i == 0 || rows[i].open != rows[i - 1].open) {
                first[n_run] = i;
                tiles[n_run] = mem.tiles + n_run;
                first_tile(rows[i].open, i0, *tiles[n_run]);
                n_run++;
            }
        }
        first[n_run] = n_rows;
        tile * spare = mem.tiles + n_run;

        for (int64_t iw = i0; iw < i1; ++iw) {
            // the tiles that start here
            group   g[MAX_ROWS];
            int     n_g   = 0;
            int64_t n_r   = 0; // rows
            int64_t n_use = 0; // their cells
            int64_t i_end = iw;
            for (int a = 0, b; a < n_run; a = b) {
                b = a + 1;
                if (tiles[a]->i0 != iw) {
                    continue;
                }
                const uint64_t * open = rows[first[a]].open;
                const tile     & t    = *tiles[a];

                // the next rows with the same cells
                for (; b < n_run && tiles[b]->i0 == iw && tiles[b]->i1 == t.i1; ++b) {
                    if (memcmp(rows[first[b]].open + iw, open + iw, (t.i1 - iw)*sizeof(uint64_t)) != 0) {
                        break;
                    }
                    next_tile(rows[first[b]].open, *tiles[b]);
                }
                group & x = g[n_g++];
                x.rows   = rows + first[a];
                x.n_rows = first[b] - first[a];
                x.t      = tiles + a;
                x.x      = mem.x + n_r*KX;
                x.y      = split ? tile_sum(x.rows[0].sum, iw) : mem.y + n_r*n_sum;
                n_r   += x.n_rows;
                n_use += x.n_rows*t.n;
                i_end  = MAX(i_end, t.i1);
            }
            bool together = false;
            if (n_g > 1) {
                int64_t n_any = 0;
                for (int64_t i = iw; i < i_end; ++i) {
                    n_any += count(any_cells(g, n_g, i));
                }
                together = n_use >= MIN_USE*n_any;
            }
            if (together) {
                add_groups(g, n_g, hk, hv, mask_zero, mem);
            }
            for (int a = 0; a < n_g; ++a) {
                group & x = g[a];

                spare->next = (*x.t)->next;
                next_tile(x.rows[0].open, *spare);
                if (!together) {
                    // (all of them in the same memory, which stays in the first cache)
                    x.x = mem.x;
                    x.y = split ? x.y : mem.y;
                    if (in_place && x.n_rows <= 2*GEMM_ROWS_RM) {
                        add_few(x, *spare, hk, hv, mask_zero);
                    } else {
                        add_groups(&x, 1, hk, hv, mask_zero, mem);
                    }
                }
                std::swap(*x.t, spare);
            }
        }
    }

    // the sums of the rows r0 .. r1 (a chunk of them) over the tiles that start in the words i0 .. i1
    void compute(const int64_t r0, const int64_t r1, const int64_t i0, const int64_t i1, const uint64_t * open, const bool mask_zero,
            float * sums, float * buf) const {
        const memory mem = get_memory(buf);

        // more than a few rows are copied: those of different heads lie where they share a few sets of the first cache
        const bool copy = DKP != k->ne[0] || r1 - r0 > 2*GEMM_ROWS_RM;

        row rows[MAX_ROWS];
        for (int64_t r = r0; r < r1; ++r) {
            rows[r - r0] = get_row(r, open, sums + (r - r0)*n_sum, copy ? mem.q + (r - r0)*(DKP + GAP) : nullptr);
            if (!split) {
                clear(rows[r - r0].sum);
            }
        }
        for (int64_t ra = r0, rb; ra < r1; ra = rb) {
            rb = MIN((ra/n_group + 1)*n_group, r1);
            add_words(ra/n_group, rows + ra - r0, (int) (rb - ra), i0, i1, mask_zero, mem);
        }
    }

    // The rows r0 .. r1 of a node without a mask, from the first cell to the last. All rows of q have the same tiles then, the next 64
    // cells each, and these are turned into columns of K once for all of them: a score is one sum in the order of a row's elements,
    // no sum across a vector follows, and rows need no padding. The sums of a row are relative to its largest score so far, and the
    // next tile adds to them in place. So the output of a row has the same bits whatever other rows run with it.
    void compute_columns(const int64_t r0, const int64_t r1, float * sums, float * buf) const {
        const memory  mem  = get_memory(buf);
        const bool    f16  = k->type == GGML_TYPE_F16;
        const int     DK   = (int) k->ne[0];
        const int     DV   = (int) v->ne[0];
        const int64_t KROW = DKP + GAP;
        const int64_t VROW = DVP + GAP;

        // (K is read before V)
        float * rows    = mem.copy;
        float * columns = mem.copy + KV*(MAX(DKP, DVP) + GAP);

        for (int64_t r = r0; r < r1; ++r) {
            get_row(r, nullptr, nullptr, mem.q + (r - r0)*KROW);
            clear(sums + (r - r0)*n_sum);
        }
        for (int64_t ra = r0, rb; ra < r1; ra = rb) {
            rb = MIN((ra/n_group + 1)*n_group, r1);
            const head hk = get_head(k, ra/n_group, DKP);
            const head hv = get_head(v, ra/n_group, DVP);

            for (int64_t c = 0; c < n_cell; c += KV) {
                const int n = (int) MIN(KV, n_cell - c);
                for (int j = 0; j < n; ++j) {
                    simd_gemm_copy(rows + j*KROW, hk.row(c + j), f16, DK);
                }
                simd_gemm_columns(columns, KV, rows, KROW, n, DK, scale);
                for (int j = 0; j < n; ++j) {
                    simd_gemm_copy(rows + j*VROW, hv.row(c + j), f16, DV);
                }
                for (int64_t r = ra; r < rb; r += MAX_STEP) {
                    const int m = (int) MIN(MAX_STEP, rb - r);

                    const float * pq[MAX_STEP];
                    float       * px[MAX_STEP];
                    float       * ps[MAX_STEP];
                    for (int i = 0; i < m; ++i) {
                        pq[i] = mem.q + (r + i - r0)*KROW;
                        px[i] = mem.x + i*KV;
                        ps[i] = sums  + (r + i - r0)*n_sum;
                    }
                    simd_gemm_block(px, pq, columns, KV, true, m, DK, KV);
                    for (int i = 0; i < m && (n < KV || logit_softcap != 0.0f); ++i) {
                        if (logit_softcap != 0.0f) {
                            ggml_vec_tanh_f32 (n, px[i], px[i]);
                            ggml_vec_scale_f32(n, px[i], logit_softcap);
                        }
                        for (int j = n; j < KV; ++j) {
                            px[i][j] = -INFINITY;
                        }
                    }
                    ggml_fa_softmax(m, px, ps, (int) DVP);
                    simd_gemm_block(ps, px, rows, VROW, false, m, n, (int) DVP);
                }
            }
        }
    }

    // the output of row r from its sums
    void finish(const int64_t r, float * y) const {
        const ggml_tensor * sinks = dst->src[4];

        const int64_t DV = v->ne[0];

        const int64_t n_rep = n_group/n_token;
        const int64_t s     = r/n_group/k->ne[2];
        const int64_t t     = r%n_group/n_rep;
        const int64_t h     = r%n_group%n_rep + r/n_group%k->ne[2]*n_rep;

        // (all of them 0 and M = -INFINITY if the mask hides every cell)
        const float M = y[DVP];
        float       S = y[DVP + 1];
        if (sinks) {
            const float sink = ((const float *) sinks->data)[h];
            if (sink > M) {
                const float ms = expf(M - sink);
                ggml_vec_scale_f32((int) DV, y, ms);
                S = S*ms + 1.0f;
            } else {
                S += expf(sink - M);
            }
        }
        // V /= S
        ggml_vec_scale_f32((int) DV, y, S == 0.0f ? 0.0f : 1.0f/S);
        // permute(0, 2, 1, 3)
        memcpy((char *) dst->data + h*dst->nb[1] + t*dst->nb[2] + s*dst->nb[3], y, DV*sizeof(float));
    }
};

static void ggml_compute_forward_flash_attn_ext_grouped(const ggml_compute_params * params, ggml_tensor * dst) {
    const int ith = params->ith;
    const int nth = params->nth;

    const ggml_fa_grouped fa(dst, nth);

    GGML_ASSERT(params->wsize >= fa.work_size(nth));

    // a flag of each thread, the open cells, the memory of each thread, the sums
    char     * flags = (char *) GGML_PAD((uintptr_t) params->wdata, CACHE_LINE_SIZE);
    uint64_t * open  = (uint64_t *) (flags + nth*CACHE_LINE_SIZE);
    float    * bufs  = (float *) GGML_PAD((uintptr_t) (open + fa.n_mask*fa.n_word), CACHE_LINE_SIZE);
    float    * sums  = bufs + nth*fa.buf_size();
    float    * buf   = bufs + ith*fa.buf_size();

    const int64_t n_open = fa.n_mask*fa.n_word;
    flags[ith*CACHE_LINE_SIZE] = fa.find_open(n_open*ith/nth, n_open*(ith + 1)/nth, open);

    // one chunk a thread, then the next one for the thread that is done with its own
    const int64_t n_chunk = fa.n_range*fa.n_block;
    const bool    dynamic = !ggml_is_numa();
    if (ith == 0) {
        ggml_threadpool_chunk_set(params->threadpool, nth);
    }
    ggml_barrier(params->threadpool);

    bool mask_zero = true;
    for (int i = 0; i < nth; ++i) {
        mask_zero = mask_zero && flags[i*CACHE_LINE_SIZE];
    }

    for (int64_t ch = ith; ch < n_chunk; ch = dynamic ? ggml_threadpool_chunk_add(params->threadpool, 1) : ch + nth) {
        int64_t r0;
        int64_t r1;
        fa.get_block(ch%fa.n_block, r0, r1);
        const int64_t i0 = ch/fa.n_block*fa.range;
        const int64_t i1 = MIN(i0 + fa.range, fa.n_word);

        if (fa.split) {
            fa.compute(r0, r1, i0, i1, open, mask_zero, sums + r0*fa.n_sum, buf);
        } else {
            float * sum = sums + ith*fa.block*fa.n_sum;
            if (fa.mask) {
                fa.compute(r0, r1, i0, i1, open, mask_zero, sum, buf);
            } else {
                fa.compute_columns(r0, r1, sum, buf);
            }
            for (int64_t r = r0; r < r1; ++r) {
                fa.finish(r, sum + (r - r0)*fa.n_sum);
            }
        }
    }

    if (fa.split) {
        ggml_barrier(params->threadpool);

        for (int64_t r = fa.n_row*ith/nth; r < fa.n_row*(ith + 1)/nth; ++r) {
            fa.clear(buf);
            fa.add_tiles(buf, fa.get_row(r, open, nullptr, nullptr).open, sums + r*fa.n_sum);
            fa.finish(r, buf);
        }
    }
}

#endif // SIMD_GEMM_ROWS

size_t ggml_compute_forward_flash_attn_ext_grouped_work_size(ggml_tensor * dst, const int nth) {
#if defined(SIMD_GEMM_ROWS)
    if (ggml_fa_grouped::supported(dst)) {
        // (the graph may run on fewer threads than it was planned for)
        return ggml_fa_grouped(dst, nth).work_size(nth);
    }
#endif
    GGML_UNUSED(dst);
    GGML_UNUSED(nth);
    return 0;
}

static void ggml_compute_forward_flash_attn_ext_f16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];

    GGML_TENSOR_LOCALS(int64_t, neq, q,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbq, q,   nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbk, k,   nb)
    GGML_TENSOR_LOCALS(int64_t, nev, v,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbv, v,   nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst, nb)

    const int64_t DK = nek0;
    const int64_t DV = nev0;
    const int64_t N  = neq1;


    GGML_ASSERT(ne0 == DV);
    GGML_ASSERT(ne2 == N);

    GGML_ASSERT(q->type == GGML_TYPE_F32);

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbv0 == ggml_type_size(v->type));

    GGML_ASSERT(neq0 == DK);
    GGML_ASSERT(nek0 == DK);
    GGML_ASSERT(nev0 == DV);

    GGML_ASSERT(neq1 == N);

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    const int ith = params->ith;
    const int nth = params->nth;

    // When use_ref is set, force the vec-only reference implementation (no tiling, no KV-chunking)
    const bool use_ref = params->use_ref;

#if defined(SIMD_GEMM_ROWS)
    // fork: the query rows of a K/V head side by side
    if (!use_ref && ggml_fa_grouped::supported(dst)) {
        ggml_compute_forward_flash_attn_ext_grouped(params, dst);
        return;
    }
#endif

    // with kv_rows the loops run over the mask columns, the split KV path does not support it
    const ggml_tensor * kv_rows = dst->src[5];
    const int64_t n_kv_cols = kv_rows ? kv_rows->ne[0] : nek1;

    const bool kv_is_f32_or_f16 = (k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16);
    const bool use_split_kv_path = !use_ref && !kv_rows && (neq1 == 1 && neq3 == 1) && kv_is_f32_or_f16 && (k->type == v->type) && q->type == GGML_TYPE_F32 && nek1 >= 512;

    if (use_split_kv_path) {
        const int64_t chunk_size = (nek1 + nth - 1) / nth;

        // Partials buffer layout: [q_head][kv_chunk][M, S, VKQ]
        const int64_t partial_size  = 2 + DV;
        float *       partials_base = (float *) params->wdata + nth * (DK + 2*DV + CACHE_LINE_SIZE_F32);

        const int64_t ic_start = ith * chunk_size;
        const int64_t ic_end   = std::min(ic_start + chunk_size, nek1);

        const int64_t partial_stride = nth * partial_size;
        float *       chunk_partials = partials_base + ith * partial_size;

        if (ic_start < nek1) {
            for (int64_t q_head = 0; q_head < neq2; q_head++) {
                ggml_compute_forward_flash_attn_ext_f16_one_chunk(
                    params, dst, q_head, q_head + 1, ic_start, ic_end,
                    chunk_partials, partial_stride);
            }
        } else {
            for (int64_t q_head = 0; q_head < neq2; q_head++) {
                float * q_partials = chunk_partials + q_head * partial_stride;
                q_partials[0] = -INFINITY;  // M
                q_partials[1] = 0.0f;       // S
            }
        }

        ggml_barrier(params->threadpool);
        ggml_flash_attn_ext_reduce_partials(params, dst, nth, chunk_size);
    } else {

        // total rows in q
        const int64_t nr = neq1*neq2*neq3;

        // disable for NUMA
        const bool disable_chunking = ggml_is_numa();

        // 4x chunks per thread
        int nth_scaled = nth * 4;
        int64_t chunk_size = (nr + nth_scaled - 1) / nth_scaled;
        int64_t nchunk     = (nr + chunk_size - 1) / chunk_size;

        if (nth == 1 || nchunk < nth || disable_chunking) {
            nchunk = nth;
        }

        if (ith == 0) {
            ggml_threadpool_chunk_set(params->threadpool, nth);
        }

        ggml_barrier(params->threadpool);

        const int64_t dr = (nr + nchunk - 1) / nchunk;

        static constexpr int64_t Q_TILE_SZ  = ggml_fa_tile_config::Q;
        const bool k_can_to_float = (k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16 ||
                                     ggml_get_type_traits(k->type)->to_float != nullptr);
        const bool v_can_to_float = (v->type == GGML_TYPE_F32 || v->type == GGML_TYPE_F16 ||
                                     ggml_get_type_traits(v->type)->to_float != nullptr);
        bool use_tiled = !use_ref &&
                               (q->type == GGML_TYPE_F32 &&
                                k_can_to_float &&
                                v_can_to_float &&
                                neq1 >= Q_TILE_SZ);
#if defined(GGML_SIMD) && !defined(__x86_64__) && !defined(_M_X64)
#if defined(__ARM_FEATURE_SVE)
        const int64_t f32_epr = svcntw();
#else
        const int64_t f32_epr = GGML_F32_EPR;
#endif
        use_tiled &= (DV % f32_epr == 0);
#endif
        int current_chunk = ith;

        while (current_chunk < nchunk) {
            const int64_t ir0 = dr * current_chunk;
            const int64_t ir1 = MIN(ir0 + dr, nr);

            if (use_tiled) {
                ggml_compute_forward_flash_attn_ext_tiled(params, dst, ir0, ir1);
            } else {
                ggml_compute_forward_flash_attn_ext_f16_one_chunk(params, dst, ir0, ir1, 0, n_kv_cols, nullptr, 0);
            }

            current_chunk = ggml_threadpool_chunk_add(params->threadpool, 1);
        }
    }
}

void ggml_compute_forward_flash_attn_ext(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    GGML_ASSERT(!ggml_flash_attn_ext_has_bias(dst) || ggml_flash_attn_ext_bias_is_indexed(dst));
    switch (ggml_prec_get_acc(dst)) {
        case GGML_PREC_UNDEFINED:
        case GGML_PREC_F32:
        case GGML_PREC_BF16:
            {
                // uses F32 accumulators
                ggml_compute_forward_flash_attn_ext_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_flash_attn_back

static void ggml_compute_forward_flash_attn_back_f32(
        const ggml_compute_params * params,
        const bool masked,
              ggml_tensor * dst) {

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * d = dst->src[3];

    GGML_TENSOR_LOCALS(int64_t, neq, q,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbq, q,   nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbk, k,   nb)
    GGML_TENSOR_LOCALS(int64_t, nev, v,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbv, v,   nb)
    GGML_TENSOR_LOCALS(int64_t, ned, d,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbd, d,   nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst, nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t D = neq0;
    const int64_t N = neq1;
    const int64_t P = nek1 - N;
    const int64_t M = P + N;

    const int Mup  = ggml_up(M, GGML_SOFT_MAX_UNROLL);
    const int mxDM = MAX(D, Mup);

    // GGML_ASSERT(ne0 == D);
    // GGML_ASSERT(ne1 == N);
    GGML_ASSERT(P >= 0);

    GGML_ASSERT(nbq0 == sizeof(float));
    GGML_ASSERT(nbk0 == sizeof(float));
    GGML_ASSERT(nbv0 == sizeof(float));

    GGML_ASSERT(neq0 == D);
    GGML_ASSERT(nek0 == D);
    GGML_ASSERT(nev1 == D);
    GGML_ASSERT(ned0 == D);

    GGML_ASSERT(neq1 == N);
    GGML_ASSERT(nek1 == N + P);
    GGML_ASSERT(nev1 == D);
    GGML_ASSERT(ned1 == N);

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    if (ith == 0) {
        memset(dst->data, 0, nb0*ne0*ne1*ne2*ne3);
    }
    ggml_barrier(params->threadpool);

    const int64_t elem_q = ggml_nelements(q);
    const int64_t elem_k = ggml_nelements(k);

    ggml_type result_type = dst->type;
    GGML_ASSERT(ggml_blck_size(result_type) == 1);
    const size_t tsize = ggml_type_size(result_type);

    const size_t offs_q = 0;
    const size_t offs_k = offs_q + GGML_PAD(elem_q * tsize, GGML_MEM_ALIGN);
    const size_t offs_v = offs_k + GGML_PAD(elem_k * tsize, GGML_MEM_ALIGN);

    void * grad_q = (char *) dst->data;
    void * grad_k = (char *) dst->data + offs_k;
    void * grad_v = (char *) dst->data + offs_v;

    const size_t nbgq1 = nb0*neq0;
    const size_t nbgq2 = nb0*neq0*neq1;
    const size_t nbgq3 = nb0*neq0*neq1*neq2;

    const size_t nbgk1 = nb0*nek0;
    const size_t nbgk2 = nb0*nek0*nek1;
    const size_t nbgk3 = nb0*nek0*nek1*neq2;

    const size_t nbgv1 = nb0*nev0;
    const size_t nbgv2 = nb0*nev0*nev1;
    const size_t nbgv3 = nb0*nev0*nev1*neq2;

    // parallelize by k rows using ggml_vec_dot_f32

    // total rows in k
    const int nr = nek2*nek3;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    const float scale = 1.0f/sqrtf(D);

    //printf("P=%d N=%d D=%d ir0=%d ir1=%d scale = %f\n", P, N, D, ir0, ir1, scale);

    // how often k2 (and v2) is repeated in q2
    int nrep = neq2/nek2;

    for (int ir = ir0; ir < ir1; ++ir) {
        // q indices
        const int ik3 = ir/(nek2);
        const int ik2 = ir - ik3*nek2;

        const int iq3 = ik3;
        const int id3 = ik3;
        const int iv3 = ik3;
        const int iv2 = ik2;

        for (int irep = 0; irep < nrep; ++irep) {
            const int iq2 = ik2 + irep*nek2;
            const int id2 = iq2;

            // (ik2 + irep*nek2) % nek2 == ik2
            for (int iq1 = 0; iq1 < neq1; ++iq1) {
                const int id1 = iq1;

                // not sure about CACHE_LINE_SIZE_F32..
                // - maybe it must not be multiplied by 2 and excluded from .. in SM 1*(..) offset?
                float * S  = (float *) params->wdata + ith*2*(mxDM + CACHE_LINE_SIZE_F32) + 0*(mxDM+CACHE_LINE_SIZE_F32);
                float * SM = (float *) params->wdata + ith*2*(mxDM + CACHE_LINE_SIZE_F32) + 1*(mxDM+CACHE_LINE_SIZE_F32);

                for (int i = M; i < Mup; ++i) {
                    S[i] = -INFINITY;
                }

                const int64_t masked_begin = masked ? (P + iq1 + 1) : M;
                for (int64_t ic = 0; ic < masked_begin; ++ic) {
                    // k indices
                    const int ik1 = ic;

                    // S indices
                    const int i1 = ik1;

                    ggml_vec_dot_f32(neq0,
                            S + i1, 0,
                            (float *) ((char *) k->data + (ik1*nbk1 + ik2*nbk2 + ik3*nbk3)), 0,
                            (float *) ((char *) q->data + (iq1*nbq1 + iq2*nbq2 + iq3*nbq3)), 0, 1);
                }

                // scale
                ggml_vec_scale_f32(masked_begin, S, scale);

                for (int64_t i = masked_begin; i < M; i++) {
                    S[i] = -INFINITY;
                }

                // softmax
                // exclude known -INF S[..] values from max and loop
                // dont forget to set their SM values to zero
                {
                    float max = -INFINITY;
                    ggml_vec_max_f32(masked_begin, &max, S);

                    ggml_float sum = 0.0;
                    {
#ifdef GGML_SOFT_MAX_ACCELERATE
                        max = -max;
                        vDSP_vsadd(SM, 1, &max, SM, 1, Mup);
                        vvexpf(SM, SM, &Mup);
                        ggml_vec_sum_f32(Mup, &sum, SM);
#else
                        sum = ggml_vec_soft_max_f32(Mup, SM, S, max);
#endif
                    }

                    assert(sum > 0.0);

                    sum = 1.0/sum;
                    ggml_vec_scale_f32(masked_begin, SM, sum);

                }

                // step-by-step explanation
                {
                    // forward-process                    shape      grads from backward process
                    // parallel_for ik2,ik3:
                    //  for irep:
                    //   iq2 = ik2 + irep*nek2
                    //   k[:D,:M,:,:]                     [D,M,:,:]  grad[k][:D,:M,ik2,ik3]  += grad[kcur]
                    //   q[:D,:N,:,:]                     [D,N,:,:]  grad[q][:D,iq1,iq2,iq3] += grad[qcur]
                    //   v[:M,:D,:,:]                     [M,D,:,:]  grad[v][:M,:D,iv2,iv3]  += grad[vcur]
                    //   for iq1:
                    //    kcur   = k[:D,:M,ik2,ik3]       [D,M,1,1]  grad[kcur] = grad[S1].T @ qcur
                    //    qcur   = q[:D,iq1,iq2,iq3]      [D,1,1,1]  grad[qcur] = grad[S1]   @ kcur
                    //    vcur   = v[:M,:D,iv2,iv3]       [M,D,1,1]  grad[vcur] = grad[S5].T @ S4
                    //    S0     = -Inf                   [D,1,1,1]
                    //   ~S1[i]  = dot(kcur[:D,i], qcur)
                    //    S1     = qcur @ kcur.T          [M,1,1,1]  grad[S1]   = grad[S2] * scale
                    //    S2     = S1 * scale             [M,1,1,1]  grad[S2]   = diag_mask_zero(grad[S3], P)
                    //    S3     = diag_mask_inf(S2, P)   [M,1,1,1]  grad[S3]   = S4 * (grad[S4] - dot(S4, grad[S4]))
                    //    S4     = softmax(S3)            [M,1,1,1]  grad[S4]   = grad[S5] @ vcur
                    //   ~S5[i]  = dot(vcur[:,i], S4)
                    //    S5     = S4 @ vcur.T            [D,1,1,1]  grad[S5]   = d[:D,id1,id2,id3]
                    //   ~dst[i,iq1,iq2,iq3]  = S5[i]              ^
                    //    dst[:D,iq1,iq2,iq3] = S5                 | grad[dst[:D,iq1,iq2,iq3]] = d[:D,id1,id2,id3]
                    // dst                               backward-/ grad[dst]                 = d
                    //
                    // output gradients with their dependencies:
                    //
                    // grad[kcur] = grad[S1].T @ qcur
                    // grad[S1]   = diag_mask_zero(grad[S3], P) * scale
                    // grad[S3]   = S4 * (grad[S4] - dot(S4, grad[S4]))
                    // grad[S4]   = grad[S5] @ vcur
                    // grad[S4]   = d[:D,id1,id2,id3] @ vcur
                    // grad[qcur] = grad[S1]   @ kcur
                    // grad[vcur] = grad[S5].T @ S4
                    // grad[vcur] = d[:D,id1,id2,id3].T @ S4
                    //
                    // in post-order:
                    //
                    // S1         = qcur @ kcur.T
                    // S2         = S1 * scale
                    // S3         = diag_mask_inf(S2, P)
                    // S4         = softmax(S3)
                    // grad[S4]   = d[:D,id1,id2,id3] @ vcur
                    // grad[S3]   = S4 * (grad[S4] - dot(S4, grad[S4]))
                    // grad[S1]   = diag_mask_zero(grad[S3], P) * scale
                    // grad[qcur] = grad[S1]   @ kcur
                    // grad[kcur] = grad[S1].T @ qcur
                    // grad[vcur] = d[:D,id1,id2,id3].T @ S4
                    //
                    // using less variables (SM=S4):
                    //
                    // S             = diag_mask_inf(qcur @ kcur.T * scale, P)
                    // SM            = softmax(S)
                    // S             = d[:D,iq1,iq2,iq3] @ vcur
                    // dot_SM_gradSM = dot(SM, S)
                    // S             = SM * (S - dot(SM, S))
                    // S             = diag_mask_zero(S, P) * scale
                    //
                    // grad[q][:D,iq1,iq2,iq3] += S   @ kcur
                    // grad[k][:D,:M,ik2,ik3]  += S.T @ qcur
                    // grad[v][:M,:D,iv2,iv3]  += d[:D,id1,id2,id3].T @ SM
                }

                // S = gradSM = d[:D,id1,id2,id3] @ vcur[:,:,iv2,iv3]
                // S = d[:D,id1,id2,id3] @ vcur[:,:,iv2,iv3]
                // for ic:
                //   S[:M] += vcur[:M,ic,iv2,iv3] * d[ic,id1,id2,id3]
                // exclude known future zero S[..] values from operation
                ggml_vec_set_f32(masked_begin, S, 0);
                for (int64_t ic = 0; ic < D; ++ic) {
                    ggml_vec_mad_f32(masked_begin,
                            S,
                             (float *) ((char *) v->data + (          ic*nbv1  + iv2*nbv2 + iv3*nbv3)),
                            *(float *) ((char *) d->data + (ic*nbd0 + id1*nbd1 + id2*nbd2 + id3*nbd3)));
                }

                // S = SM * (S - dot(SM, S))
                float dot_SM_gradSM = 0;
                ggml_vec_dot_f32 (masked_begin, &dot_SM_gradSM, 0, SM, 0, S, 0, 1);
                ggml_vec_acc1_f32(M, S, -dot_SM_gradSM);
                ggml_vec_mul_f32 (masked_begin, S, S, SM);

                // S = diag_mask_zero(S, P) * scale
                // already done by above ggml_vec_set_f32

                // exclude known zero S[..] values from operation
                ggml_vec_scale_f32(masked_begin, S, scale);

                // S    shape [M,1]
                // SM   shape [M,1]
                // kcur shape [D,M]
                // qcur shape [D,1]
                // vcur shape [M,D]

                // grad[q][:D,iq1,iq2,iq3] += S @ kcur
                // grad[q][:D,iq1,iq2,iq3] += shape[M,1] @ shape[D,M]
                // for ic:
                //  grad[q][:D,iq1,iq2,iq3] += S[ic] * kcur[:D,ic,ik2,ik3]
                // exclude known zero S[..] values from loop
                for (int64_t ic = 0; ic < masked_begin; ++ic) {
                    ggml_vec_mad_f32(D,
                            (float *) ((char *) grad_q  + (iq1*nbgq1 + iq2*nbgq2  + iq3*nbgq3)),
                            (float *) ((char *) k->data + (ic*nbk1   + ik2*nbk2   + ik3*nbk3)),
                            S[ic]);
                }

                // grad[k][:D,:M,iq2,iq3] += S.T @ qcur
                // for ic:
                //  grad[k][:D,ic,iq2,iq3] += S.T[0,ic] * qcur[:D,0]
                //  grad[k][:D,ic,iq2,iq3] += S[ic]     * qcur[:D,0]
                // exclude known zero S[..] values from loop
                for (int64_t ic = 0; ic < masked_begin; ++ic) {
                    ggml_vec_mad_f32(D,
                            (float *) ((char *) grad_k  + (ic*nbgk1  + ik2*nbgk2  + ik3*nbgk3)),
                            (float *) ((char *) q->data + (iq1*nbq1  + iq2*nbq2   + iq3*nbq3)),
                            S[ic]);
                }

                // grad[v][:M,:D,iv2,iv3] += d[:D,id1,id2,id3].T       @ SM
                // for ic:
                //  grad[v][:M,ic,iv2,iv3] += d[:D,id1,id2,id3].T[0,ic] * SM[:M]
                //  grad[v][:M,ic,iv2,iv3] += d[ic,id1,id2,id3]         * SM[:M]
                // exclude known zero SM[..] values from mad
                for (int64_t ic = 0; ic < D; ++ic) {
                    ggml_vec_mad_f32(masked_begin,
                            (float *) ((char *) grad_v   + (          ic*nbgv1 + iv2*nbgv2 + iv3*nbgv3)),
                            SM,
                            *(float *) ((char *) d->data + (ic*nbd0 + id1*nbd1 + id2*nbd2  + id3*nbd3)));
                }
            }
        }
    }
}

void ggml_compute_forward_flash_attn_back(
        const ggml_compute_params * params,
        const bool masked,
        ggml_tensor * dst) {

    const ggml_tensor * q = dst->src[0];

    switch (q->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_flash_attn_back_f32(params, masked, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// Sums of products whose rounding is written out: SSM_CONV and, further down, the hyper-connection ops
// (DSV4_HC_PRE, DSV4_HC_POST), SHORT_CONV and DEPTH_MIX. They are taken in a fixed order, one multiply-add a term:
//     sum = a*b + sum
// A multiply-add is one fused operation (a single rounding) where the build has an instruction for it, and a product
// rounded to float followed by an add where it has none:
//   - vector code takes it from GGML_F32_VEC_FMA: fused with AVX-512, with AVX or SSE3 when the build has FMA, with
//     NEON and the other extensions that have the instruction; a multiply and an add with AVX or SSE3 without FMA
//     and with WASM SIMD;
//   - where the loops here are scalar it is fmaf on the targets that have it as an instruction (SVE and RVV builds;
//     of the builds with no vector extension those for Arm with FMA, RISC-V with F, PowerPC, s390x and LoongArch),
//     and a rounded product on the others (x86 with no vector extension, ...), where fmaf is a library call.
// Left to the compiler, the same scalar loop is fused by some compilers, versions and tunings and not by others;
// written out, the outputs do not depend on the compiler, on the position of an element in its row or on the split
// over the threads.

#if defined(_MSC_VER)
#define GGML_MADD_NOINLINE __declspec(noinline)
#else
#define GGML_MADD_NOINLINE __attribute__((noinline))
#endif

// GGML_MADD_VEC:  the multiply-add goes through the GGML_F32_VEC macros, a whole vector at a time
// GGML_MADD_FMAF: it is fmaf (scalar loops on a target with the instruction; the scalable vector extensions are
//                 among them, their loops here are scalar but for NEON's in SSM_CONV)
// neither:        a rounded product and an add
#if defined(__ARM_FEATURE_SVE) || defined(__riscv_v)
#define GGML_MADD_FMAF
#elif defined(GGML_SIMD)
#define GGML_MADD_VEC
#elif defined(__ARM_FEATURE_FMA) || defined(__riscv_flen) || defined(__powerpc64__) || defined(__s390x__) || \
      (defined(__loongarch_frlen) && __loongarch_frlen >= 32)
#define GGML_MADD_FMAF
#endif

#if !defined(GGML_MADD_VEC) && !defined(GGML_MADD_FMAF)
// a product rounded to float. A function of its own: a compiler that saw the product next to the add that follows
// it could make a fused multiply-add of the two.
static GGML_MADD_NOINLINE float ggml_mul_rounded_f32(const float a, const float b) {
    return a*b;
}
#endif

// one multiply-add of floats by the rule above: a*b + sum
static inline float ggml_madd_f32(const float a, const float b, const float sum) {
#if defined(GGML_MADD_VEC) && defined(__FMA__)
    return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(sum)));
#elif defined(GGML_MADD_VEC) && !defined(__AVX512F__) && (defined(__AVX__) || defined(__SSE3__))
    return _mm_cvtss_f32(_mm_add_ss(_mm_mul_ss(_mm_set_ss(a), _mm_set_ss(b)), _mm_set_ss(sum)));
#elif defined(GGML_MADD_VEC) && defined(__ARM_NEON) && defined(__ARM_FEATURE_FMA)
    return vgetq_lane_f32(vfmaq_f32(vdupq_n_f32(sum), vdupq_n_f32(a), vdupq_n_f32(b)), 0);
#elif defined(GGML_MADD_VEC)
    // the vector multiply-add with the values in every lane
    float lanes[GGML_F32_EPR];
    GGML_F32_VEC_STORE(lanes, GGML_F32_VEC_FMA(GGML_F32_VEC_SET1(sum), GGML_F32_VEC_SET1(a), GGML_F32_VEC_SET1(b)));
    return lanes[0];
#elif defined(GGML_MADD_FMAF)
    return fmaf(a, b, sum);
#else
    return sum + ggml_mul_rounded_f32(a, b);
#endif
}

// ggml_compute_forward_ssm_conv

// tokens from which the rows are worked on in blocks, and the rows and tokens of a block
#define GGML_SSM_CONV_BLOCK_MIN 16
#define GGML_SSM_CONV_ROWS      16
#define GGML_SSM_CONV_TOKENS    256

// one output: sum = 0; sum = x[k]*c[k] + sum for every tap in order
static inline float ggml_ssm_conv_one(const int nc, const float * x, const float * c) {
#if defined(GGML_MADD_VEC) && defined(__FMA__)
    // x86 with FMA: the scalar form of the instruction of the whole-vector loop of a row
    __m128 acc = _mm_setzero_ps();
    for (int k = 0; k < nc; ++k) {
        acc = _mm_fmadd_ss(_mm_load_ss(x + k), _mm_load_ss(c + k), acc);
    }
    return _mm_cvtss_f32(acc);
#elif defined(GGML_MADD_VEC) && !defined(__AVX512F__) && (defined(__AVX__) || defined(__SSE3__))
    // x86 without FMA: the scalar forms of the multiply and the add of the whole-vector loop of a row
    __m128 acc = _mm_setzero_ps();
    for (int k = 0; k < nc; ++k) {
        acc = _mm_add_ss(_mm_mul_ss(_mm_load_ss(x + k), _mm_load_ss(c + k)), acc);
    }
    return _mm_cvtss_f32(acc);
#elif defined(GGML_MADD_VEC)
    // the vector multiply-add with the element in every lane: the bits of the whole-vector loop of a row
    GGML_F32_VEC acc = GGML_F32_VEC_ZERO;
    for (int k = 0; k < nc; ++k) {
        acc = GGML_F32_VEC_FMA(acc, GGML_F32_VEC_SET1(x[k]), GGML_F32_VEC_SET1(c[k]));
    }
    float lanes[GGML_F32_EPR];
    GGML_F32_VEC_STORE(lanes, acc);
    return lanes[0];
#elif defined(GGML_MADD_FMAF)
    float sum = 0.0f;
    for (int k = 0; k < nc; ++k) {
        sum = fmaf(x[k], c[k], sum);
    }
    return sum;
#else
    float sum = 0.0f;
    for (int k = 0; k < nc; ++k) {
        sum += ggml_mul_rounded_f32(x[k], c[k]);
    }
    return sum;
#endif
}

// n_t outputs of one row: sum[t] = the taps' multiply-adds over x[t], x[t + 1], ... (x holds n_t + nc - 1 elements)
static inline void ggml_ssm_conv_row_n(
        const int nc, const int n_t, const float * GGML_RESTRICT x, const float * GGML_RESTRICT c, float * GGML_RESTRICT sum) {
    int t = 0;
#if defined(GGML_MADD_VEC)
    for (; t + GGML_F32_EPR <= n_t; t += GGML_F32_EPR) {
        GGML_F32_VEC acc = GGML_F32_VEC_ZERO;
        for (int k = 0; k < nc; ++k) {
            acc = GGML_F32_VEC_FMA(acc, GGML_F32_VEC_LOAD(x + t + k), GGML_F32_VEC_SET1(c[k]));
        }
        GGML_F32_VEC_STORE(sum + t, acc);
    }
#elif defined(__ARM_NEON) && defined(__aarch64__)
    // a build with SVE: NEON's multiply-add gives an element the bits of fmaf, whatever the length of the SVE registers
    for (; t + 4 <= n_t; t += 4) {
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (int k = 0; k < nc; ++k) {
            acc = vfmaq_f32(acc, vld1q_f32(x + t + k), vdupq_n_f32(c[k]));
        }
        vst1q_f32(sum + t, acc);
    }
#endif
    for (; t < n_t; ++t) {
        sum[t] = ggml_ssm_conv_one(nc, x + t, c);
    }
}

static void ggml_ssm_conv_row(const int nc, const int n_t, const float * x, const float * c, float * sum) {
    if (nc == 4) {
        // the usual kernel: its four taps without a loop
        ggml_ssm_conv_row_n(4, n_t, x, c, sum);
    } else {
        ggml_ssm_conv_row_n(nc, n_t, x, c, sum);
    }
}

static void ggml_compute_forward_ssm_conv_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0]; // conv_x
    const ggml_tensor * src1 = dst->src[1]; // conv1d.weight

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc  = src1->ne[0]; // d_conv
    const int nr  = src0->ne[1]; // d_inner
    const int n_t =  dst->ne[1]; // tokens per sequence
    const int n_s =  dst->ne[2]; // number of sequences in the batch

    GGML_ASSERT( dst->ne[0] == nr);
    GGML_ASSERT(src0->ne[0] == nc - 1 + n_t);
    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0]*sizeof(float));
    GGML_ASSERT( dst->nb[0] == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    // a row (channel) of the input holds the d_conv - 1 + n_t elements of its sliding windows, {d_conv - 1 + n_t,
    // d_inner, n_s}; the output is {d_inner, n_t, n_s}. An output is the sum over the taps, in tap order, of
    //     sum = x[t + k]*c[k] + sum
    // (not ggml_vec_dot_f32: its sum is in double precision)

    if (n_t < GGML_SSM_CONV_BLOCK_MIN) {
        // few tokens (a generated token): a token at a time, its outputs side by side
        const size_t nbs = src0->nb[1];
        const size_t nbc = src1->nb[1];
        for (int i3 = 0; i3 < n_s; ++i3) {
            for (int i2 = 0; i2 < n_t; ++i2) {
                const char * s = (const char *) src0->data + i2*(src0->nb[0]) + ir0*nbs + i3*(src0->nb[2]);
                const char * c = (const char *) src1->data + ir0*nbc;
                float * x = (float *) ((char *) dst->data + ir0*(dst->nb[0]) + i2*(dst->nb[1]) + i3*(dst->nb[2]));
                if (nc == 4) {
                    // the usual kernel: its four taps without a loop
                    for (int i1 = 0; i1 < ir1 - ir0; ++i1) {
                        x[i1] = ggml_ssm_conv_one(4, (const float *) (s + i1*nbs), (const float *) (c + i1*nbc));
                    }
                } else {
                    for (int i1 = 0; i1 < ir1 - ir0; ++i1) {
                        x[i1] = ggml_ssm_conv_one(nc, (const float *) (s + i1*nbs), (const float *) (c + i1*nbc));
                    }
                }
            }
        }
        return;
    }

    // A prompt: blocks of GGML_SSM_CONV_ROWS rows by GGML_SSM_CONV_TOKENS tokens. The sums of a row are taken along
    // the row, where its inputs are contiguous, into a scratch; the block is then stored a token at a time, its rows
    // side by side. A token at a time (the loop above) would visit every row again for each token, d_conv - 1 + n_t
    // floats apart, and could not use a whole vector for a row's sums.
    float sums[GGML_SSM_CONV_ROWS*GGML_SSM_CONV_TOKENS];

    for (int i3 = 0; i3 < n_s; ++i3) {
        for (int ib = ir0; ib < ir1; ib += GGML_SSM_CONV_ROWS) {
            const int nb = MIN(GGML_SSM_CONV_ROWS, ir1 - ib);
            for (int t0 = 0; t0 < n_t; t0 += GGML_SSM_CONV_TOKENS) {
                const int nt = MIN(GGML_SSM_CONV_TOKENS, n_t - t0);
                for (int r = 0; r < nb; ++r) {
                    const float * s = (const float *) ((const char *) src0->data + t0*(src0->nb[0]) + (ib + r)*(src0->nb[1]) + i3*(src0->nb[2]));
                    const float * c = (const float *) ((const char *) src1->data + (ib + r)*(src1->nb[1]));
                    ggml_ssm_conv_row(nc, nt, s, c, sums + r*GGML_SSM_CONV_TOKENS);
                }
                for (int t = 0; t < nt; ++t) {
                    float * x = (float *) ((char *) dst->data + ib*(dst->nb[0]) + (t0 + t)*(dst->nb[1]) + i3*(dst->nb[2]));
                    for (int r = 0; r < nb; ++r) {
                        x[r] = sums[r*GGML_SSM_CONV_TOKENS + t];
                    }
                }
            }
        }
    }
}

// the types other than F32, by the plain rule
template <typename T>
static void ggml_compute_forward_ssm_conv_t(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0]; // conv_x
    const ggml_tensor * src1 = dst->src[1]; // conv1d.weight

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc  = src1->ne[0]; // d_conv
    const int ncs = src0->ne[0]; // d_conv - 1 + n_t
    const int nr  = src0->ne[1]; // d_inner
    const int n_t =  dst->ne[1]; // tokens per sequence
    const int n_s =  dst->ne[2]; // number of sequences in the batch

    GGML_ASSERT( dst->ne[0] == nr);
    GGML_ASSERT( dst->type == src0->type);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->nb[0] == sizeof(T));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0]*sizeof(T));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);
    const int ir  = ir1 - ir0;

    for (int i3 = 0; i3 < n_s; ++i3) {
        for (int i2 = 0; i2 < n_t; ++i2) {
            // {d_conv - 1 + n_t, d_inner, n_seqs}
            // sliding window
            const T * s = (const T *) ((const char *) src0->data + ir0*(src0->nb[1]) + i2*(src0->nb[0]) + i3*(src0->nb[2])); // {d_conv, d_inner, n_s}
            const float * c = (const float *) ((const char *) src1->data + ir0*(src1->nb[1])); // {d_conv, d_inner}
            T * x = (T *) ((char *) dst->data + ir0*(dst->nb[0]) + i2*(dst->nb[1]) + i3*(dst->nb[2])); // {d_inner, n_t, n_s}

            // TODO: transpose the output for smaller strides for big batches?
            // d_inner
            for (int i1 = 0; i1 < ir; ++i1) {
                // rowwise dot product
                // NOTE: not using ggml_vec_dot_f32, because its sum is in double precision
                float sumf = 0.0f;

                // d_conv
                for (int i0 = 0; i0 < nc; ++i0) {
                    sumf += type_conversion_table<T>::to_f32(s[i0 + i1*ncs]) * c[i0 + i1*nc];
                }
                x[i1] = type_conversion_table<T>::from_f32(sumf);
            }
        }
    }
}

void ggml_compute_forward_ssm_conv(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_ssm_conv_f32(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_ssm_conv_t<ggml_bf16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_ssm_scan

static void ggml_compute_forward_ssm_scan_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0]; // s  {d_state, dim, n_head, n_seqs+}
    const ggml_tensor * src1 = dst->src[1]; // x  {dim, n_head, n_seq_tokens, n_seqs}
    const ggml_tensor * src2 = dst->src[2]; // dt {n_head, n_seq_tokens, n_seqs}
    const ggml_tensor * src3 = dst->src[3]; // A  {d_state, n_head} or {1, n_head}
    const ggml_tensor * src4 = dst->src[4]; // B  {d_state, n_group, n_seq_tokens, n_seqs}
    const ggml_tensor * src5 = dst->src[5]; // C  {d_state, n_group, n_seq_tokens, n_seqs}
    const ggml_tensor * src6 = dst->src[6]; // ids {n_seqs}

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nc = src0->ne[0]; // d_state
    const int64_t nr = src0->ne[1]; // dim
    const int64_t nh = src1->ne[1]; // n_head
    const int64_t ng = src4->ne[1];
    const int64_t nt = src1->ne[2]; // number of tokens per sequence
    const int64_t ns = src1->ne[3]; // number of sequences in the batch
    const int64_t K  = ggml_get_op_params_i32(dst, 0);

    // can't use ggml_nbytes because src1 is not necessarily contiguous
    const int64_t s_off = ggml_nelements(src1) * ggml_element_size(src1);

    GGML_ASSERT(K >= 1);
    GGML_ASSERT(ggml_nelements(src1) + K*nc*nr*nh*ns == ggml_nelements(dst));
    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src2->nb[0] == sizeof(float));
    GGML_ASSERT(src3->nb[0] == sizeof(float));
    GGML_ASSERT(src4->nb[0] == sizeof(float));
    GGML_ASSERT(src5->nb[0] == sizeof(float));
    GGML_ASSERT(src6->nb[0] == sizeof(int32_t));
    GGML_ASSERT(nh % ng == 0);
    GGML_ASSERT(src3->ne[0] == 1 || K == 1);

    // heads per thread
    const int dh = (nh + nth - 1)/nth;

    // head range for this thread
    const int ih0 = dh*ith;
    const int ih1 = MIN(ih0 + dh, nh);

    const int32_t * ids = (const int32_t *) src6->data;

    for (int i3 = 0; i3 < ns; ++i3) {
        const float * s0 = (const float *) ((const char *) src0->data + ids[i3]*(src0->nb[3])); // {d_state, dim, nh, ns}
              float * s  = (      float *) ((      char *) dst->data  + i3*(src0->nb[3]) + s_off); // {d_state, dim, nh, ns}

        for (int i2 = 0; i2 < nt; ++i2) {
            const float * x  = (const float *) ((const char *) src1->data + i2*(src1->nb[2]) + i3*(src1->nb[3])); // {dim, nh, nt, ns}
            const float * dt = (const float *) ((const char *) src2->data + i2*(src2->nb[1]) + i3*(src2->nb[2])); // {nh, nt, ns}
            const float * A  = (const float *) ((const char *) src3->data); // {d_state, nh} or {1, nh}
            const float * B  = (const float *) ((const char *) src4->data + i2*(src4->nb[2]) + i3*(src4->nb[3])); // {d_state, ng, nt, ns}
            const float * C  = (const float *) ((const char *) src5->data + i2*(src5->nb[2]) + i3*(src5->nb[3])); // {d_state, ng, nt, ns}
                  float * y  = (      float *) ((      char *) dst->data + i2*(nh*nr*sizeof(float)) + i3*(nt*nh*nr*sizeof(float))); // {dim, nh, nt, ns}

            if (src3->ne[0] == 1) {
                // Mamba-2 has a scalar decay factor per head; dA can be outside the state-wise loop

                // n_head
                for (int h = ih0; h < ih1; ++h) {
                    // ref: https://github.com/state-spaces/mamba/blob/62db608da60f6fc790b8ed9f4b3225e95ca15fde/mamba_ssm/ops/triton/softplus.py#L16
                    const float dt_soft_plus = ggml_compute_softplus_f32(dt[h]);
                    const float dA = expf(dt_soft_plus * A[h]);
                    const int g = h / (nh / ng); // repeat_interleave

                    // dim
                    for (int i1 = 0; i1 < nr; ++i1) {
                        const int ii = i1 + h*nr;
                        const float x_dt = x[ii] * dt_soft_plus;
                        float sumf = 0.0f;
#if defined(GGML_SIMD)
    #if defined(__ARM_FEATURE_SVE)
                        const int ggml_f32_epr = svcntw();
                        const int ggml_f32_step = 1 * ggml_f32_epr;

                        const int np = (nc & ~(ggml_f32_step - 1));

                        GGML_F32_VEC sum = GGML_F32_VEC_ZERO;

                        GGML_F32_VEC adA = GGML_F32_VEC_SET1(dA);
                        GGML_F32_VEC axdt = GGML_F32_VEC_SET1(x_dt);

                        for (int i = 0; i < np; i += ggml_f32_step) {
                            // TODO: maybe unroll more?
                            for (int j = 0; j < 1; j++) {
                                GGML_F32_VEC t0 = GGML_F32_VEC_LOAD(s0 + i + j*ggml_f32_epr + ii*nc);
                                GGML_F32_VEC t1 = GGML_F32_VEC_LOAD(B + i + j*ggml_f32_epr + g*nc);
                                GGML_F32_VEC t2 = GGML_F32_VEC_LOAD(C + i + j*ggml_f32_epr + g*nc);

                                t0 = GGML_F32_VEC_MUL(t0, adA);
                                t1 = GGML_F32_VEC_MUL(t1, axdt);

                                t0 = GGML_F32_VEC_ADD(t0, t1);

                                sum = GGML_F32_VEC_FMA(sum, t0, t2);

                                GGML_F32_VEC_STORE(s + i + j*ggml_f32_epr + ii*nc, t0);
                            }
                        }

                        sumf = GGML_F32xt_REDUCE_ONE(sum);
    #elif defined(__riscv_v)
                        int64_t np = 0;
                        if (!params->use_ref) {
                            const size_t vlmax = __riscv_vsetvlmax_e32m4();
                            vfloat32m4_t sum = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);

                            for (int64_t i0 = 0; i0 < nc; ) {
                                const size_t vl = __riscv_vsetvl_e32m4(nc - i0);
                                vfloat32m4_t t0 = __riscv_vle32_v_f32m4(s0 + i0 + ii*nc, vl);
                                vfloat32m4_t t1 = __riscv_vle32_v_f32m4(B + i0 + g*nc, vl);
                                vfloat32m4_t t2 = __riscv_vle32_v_f32m4(C + i0 + g*nc, vl);

                                t0 = __riscv_vfmul_vf_f32m4(t0, dA, vl);
                                t1 = __riscv_vfmul_vf_f32m4(t1, x_dt, vl);
                                t0 = __riscv_vfadd_vv_f32m4(t0, t1, vl);

                                sum = __riscv_vfmacc_vv_f32m4_tu(sum, t0, t2, vl);
                                __riscv_vse32_v_f32m4(s + i0 + ii*nc, t0, vl);
                                i0 += vl;
                            }

                            vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
                            sumf = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(sum, zero, vlmax));
                            np = nc;
                        }
    #else
                        const int np = (nc & ~(GGML_F32_STEP - 1));

                        GGML_F32_VEC sum[GGML_F32_ARR] = { GGML_F32_VEC_ZERO };

                        GGML_F32_VEC adA = GGML_F32_VEC_SET1(dA);
                        GGML_F32_VEC axdt = GGML_F32_VEC_SET1(x_dt);

                        GGML_F32_VEC ax[GGML_F32_ARR];
                        GGML_F32_VEC ay[GGML_F32_ARR];
                        GGML_F32_VEC az[GGML_F32_ARR];

                        for (int i = 0; i < np; i += GGML_F32_STEP) {
                            for (int j = 0; j < GGML_F32_ARR; j++) {
                                ax[j] = GGML_F32_VEC_LOAD(s0 + i + j*GGML_F32_EPR + ii*nc);
                                ay[j] = GGML_F32_VEC_LOAD(B + i + j*GGML_F32_EPR + g*nc);
                                az[j] = GGML_F32_VEC_LOAD(C + i + j*GGML_F32_EPR + g*nc);

                                ax[j] = GGML_F32_VEC_MUL(ax[j], adA);
                                ay[j] = GGML_F32_VEC_MUL(ay[j], axdt);

                                ax[j] = GGML_F32_VEC_ADD(ax[j], ay[j]);

                                sum[j] = GGML_F32_VEC_FMA(sum[j], ax[j], az[j]);

                                GGML_F32_VEC_STORE(s + i + j*GGML_F32_EPR + ii*nc, ax[j]);
                            }
                        }

                        // reduce sum0..sum3 to sum0
                        GGML_F32_VEC_REDUCE(sumf, sum);
    #endif
#else
                        const int np = 0;
#endif
                        // d_state
                        for (int i0 = np; i0 < nc; ++i0) {
                            const int i = i0 + ii*nc;
                            const int ig = i0 + g*nc;
                            // state = prev_state * dA + dB * x
                            const float state = (s0[i] * dA) + (B[ig] * x_dt);
                            // y = rowwise_dotprod(state, C)
                            sumf += state * C[ig];
                            s[i] = state;
                        }
                        y[ii] = sumf;
                    }
                }
            } else {
                // Mamba-1 has an element-wise decay factor for the states

                // n_head
                for (int h = ih0; h < ih1; ++h) {
                    // ref: https://github.com/state-spaces/mamba/blob/62db608da60f6fc790b8ed9f4b3225e95ca15fde/mamba_ssm/ops/triton/softplus.py#L16
                    const float dt_soft_plus = ggml_compute_softplus_f32(dt[h]);
                    const int g = h / (nh / ng); // repeat_interleave

                    // dim
                    for (int i1 = 0; i1 < nr; ++i1) {
                        const int ii = i1 + h*nr;
                        const float x_dt = x[ii] * dt_soft_plus;
#if defined(__ARM_FEATURE_SVE)
                        svfloat32_t vx_dt = GGML_F32_VEC_SET1(x_dt);
                        svfloat32_t vdt_soft_plus = GGML_F32_VEC_SET1(dt_soft_plus);
                        svfloat32_t r1_vector = GGML_F32_VEC_ZERO;

                        // d_state
                        // TODO: what happens when (d_state % svcntw()) != 0?
                        for (int64_t k = 0; k < nc; k += svcntw()) {
                            svfloat32_t vA = GGML_F32_VEC_LOAD(&A[h*nc + k]);
                            svfloat32_t vB = GGML_F32_VEC_LOAD(&B[k + g*nc]);
                            svfloat32_t vC = GGML_F32_VEC_LOAD(&C[k + g*nc]);
                            svfloat32_t vs0 = GGML_F32_VEC_LOAD(&s0[ii*nc + k]);

                            svfloat32_t t1 = GGML_F32_VEC_MUL(vdt_soft_plus, vA);
                            t1 = exp_ps_sve(svptrue_b32(), t1);
                            svfloat32_t t2 = GGML_F32_VEC_MUL(vx_dt, vB);

                            vs0 = GGML_F32_VEC_FMA(t2, vs0, t1);
                            r1_vector = GGML_F32_VEC_ADD(GGML_F32_VEC_MUL(vs0, vC), r1_vector);

                            GGML_F32_VEC_STORE(&s[ii*nc + k], vs0);
                        }
                        y[ii] = GGML_F32xt_REDUCE_ONE(r1_vector);
#else
                        float sumf = 0.0f;
                        // NOTE: can't really use GGML_SIMD here because d_state is usually 16
                        //       and also because expf is used within the loop.
                        // d_state
                        for (int i0 = 0; i0 < nc; ++i0) {
                            const int i = i0 + ii*nc;
                            const int ig = i0 + g*nc;
                            // state = prev_state * dA + dB * x
                            const float state = (s0[i] * expf(dt_soft_plus * A[i0 + h*nc])) + (B[ig] * x_dt);
                            // y = rowwise_dotprod(state, C)
                            sumf += state * C[ig];
                            s[i] = state;
                        }
                        y[ii] = sumf;
#endif
                    }
                }
            }
            const int64_t slot = nt - 1 - i2;
            if (K > 1 && slot > 0 && slot < K) {
                float * s_snapshot = (float *) ((char *) dst->data + s_off + (slot*ns + i3)*(src0->nb[3]));
                for (int h = ih0; h < ih1; ++h) {
                    memcpy((char *) s_snapshot + h*src0->nb[2], (char *) s + h*src0->nb[2], src0->nb[2]);
                }
            }
            // use the output as the source when it's not the first token-wise iteration
            s0 = s;
        }
    }
}

void ggml_compute_forward_ssm_scan(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_ssm_scan_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_win_part

static void ggml_compute_forward_win_part_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    GGML_UNUSED(params);

    const ggml_tensor * src0 = dst->src[0];

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)

    const int32_t nep0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t nep1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t w    = ((const int32_t *)(dst->op_params))[2];

    assert(ne00 == ne0);
    assert(ne3  == nep0*nep1);

    // TODO: optimize / multi-thread
    for (int py = 0; py < nep1; ++py) {
        for (int px = 0; px < nep0; ++px) {
            const int64_t i3 = py*nep0 + px;
            for (int64_t i2 = 0; i2 < ne2; ++i2) {
                for (int64_t i1 = 0; i1 < ne1; ++i1) {
                    for (int64_t i0 = 0; i0 < ne0; ++i0) {
                        const int64_t i02 = py*w + i2;
                        const int64_t i01 = px*w + i1;
                        const int64_t i00 = i0;

                        const int64_t i = i3*ne2*ne1*ne0 + i2*ne1*ne0    + i1*ne0   + i0;
                        const int64_t j =                  i02*ne01*ne00 + i01*ne00 + i00;

                        if (py*w + i2 >= ne02 || px*w + i1 >= ne01) {
                            ((float *) dst->data)[i] = 0.0f;
                        } else {
                            ((float *) dst->data)[i] = ((float *) src0->data)[j];
                        }
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_win_part(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_win_part_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_win_unpart

static void ggml_compute_forward_win_unpart_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    GGML_UNUSED(params);

    const ggml_tensor * src0 = dst->src[0];

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)

    const int32_t w = ((const int32_t *)(dst->op_params))[0];

    // padding
    const int px = (w - ne1%w)%w;
    //const int py = (w - ne2%w)%w;

    const int npx = (px + ne1)/w;
    //const int npy = (py + ne2)/w;

    assert(ne0 == ne00);

    // TODO: optimize / multi-thread
    for (int64_t i2 = 0; i2 < ne2; ++i2) {
        for (int64_t i1 = 0; i1 < ne1; ++i1) {
            for (int64_t i0 = 0; i0 < ne0; ++i0) {
                const int ip2 = i2/w;
                const int ip1 = i1/w;

                const int64_t i02 = i2%w;
                const int64_t i01 = i1%w;
                const int64_t i00 = i0;

                const int64_t i = (ip2*npx + ip1)*ne02*ne01*ne00 + i02*ne01*ne00 + i01*ne00 + i00;
                const int64_t j =                                  i2*ne1*ne0    + i1*ne0   + i0;

                ((float *) dst->data)[j] = ((float *) src0->data)[i];
            }
        }
    }
}

void ggml_compute_forward_win_unpart(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_win_unpart_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

//ggml_compute_forward_unary

void ggml_compute_forward_unary(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_unary_op op = ggml_get_unary_op(dst);

    switch (op) {
        case GGML_UNARY_OP_ABS:
            {
                ggml_compute_forward_abs(params, dst);
            } break;
        case GGML_UNARY_OP_SGN:
            {
                ggml_compute_forward_sgn(params, dst);
            } break;
        case GGML_UNARY_OP_NEG:
            {
                ggml_compute_forward_neg(params, dst);
            } break;
        case GGML_UNARY_OP_STEP:
            {
                ggml_compute_forward_step(params, dst);
            } break;
        case GGML_UNARY_OP_TANH:
            {
                ggml_compute_forward_tanh(params, dst);
            } break;
        case GGML_UNARY_OP_ELU:
            {
                ggml_compute_forward_elu(params, dst);
            } break;
        case GGML_UNARY_OP_RELU:
            {
                ggml_compute_forward_relu(params, dst);
            } break;
        case GGML_UNARY_OP_SIGMOID:
            {
                ggml_compute_forward_sigmoid(params, dst);
            } break;
        case GGML_UNARY_OP_GELU:
            {
                ggml_compute_forward_gelu(params, dst);
            } break;
        case GGML_UNARY_OP_GELU_ERF:
            {
                ggml_compute_forward_gelu_erf(params, dst);
            } break;
        case GGML_UNARY_OP_GELU_QUICK:
            {
                ggml_compute_forward_gelu_quick(params, dst);
            } break;
        case GGML_UNARY_OP_SILU:
            {
                ggml_compute_forward_silu(params, dst);
            } break;
        case GGML_UNARY_OP_HARDSWISH:
            {
                ggml_compute_forward_hardswish(params, dst);
            } break;
        case GGML_UNARY_OP_HARDSIGMOID:
            {
                ggml_compute_forward_hardsigmoid(params, dst);
            } break;
        case GGML_UNARY_OP_EXP:
            {
                ggml_compute_forward_exp(params, dst);
            } break;
        case GGML_UNARY_OP_FLOOR:
            {
                ggml_compute_forward_floor(params, dst);
            } break;
        case GGML_UNARY_OP_CEIL:
            {
                ggml_compute_forward_ceil(params, dst);
            } break;
        case GGML_UNARY_OP_ROUND:
            {
                ggml_compute_forward_round(params, dst);
            } break;
        case GGML_UNARY_OP_TRUNC:
            {
                ggml_compute_forward_trunc(params, dst);
            } break;
        case GGML_UNARY_OP_XIELU:
            {
                ggml_compute_forward_xielu(params, dst);
            } break;
        case GGML_UNARY_OP_EXPM1:
            {
                ggml_compute_forward_expm1(params, dst);
            } break;
        case GGML_UNARY_OP_SOFTPLUS:
            {
                ggml_compute_forward_softplus(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

//ggml_compute_forward_glu

void ggml_compute_forward_glu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_glu_op op = ggml_get_glu_op(dst);

    switch (op) {
        case GGML_GLU_OP_REGLU:
            {
                ggml_compute_forward_reglu(params, dst);
            } break;
        case GGML_GLU_OP_GEGLU:
            {
                ggml_compute_forward_geglu(params, dst);
            } break;
        case GGML_GLU_OP_SWIGLU:
            {
                ggml_compute_forward_swiglu(params, dst);
            } break;
        case GGML_GLU_OP_SWIGLU_OAI:
            {
                ggml_compute_forward_swiglu_oai(params, dst);
            } break;
        case GGML_GLU_OP_GEGLU_ERF:
            {
                ggml_compute_forward_geglu_erf(params, dst);
            } break;
        case GGML_GLU_OP_GEGLU_QUICK:
            {
                ggml_compute_forward_geglu_quick(params, dst);
            } break;
        case GGML_GLU_OP_SWIGLU_CLAMP:
            {
                ggml_compute_forward_swiglu_clamp(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_get_rel_pos

static void ggml_compute_forward_get_rel_pos_f16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    GGML_UNUSED(params);

    const ggml_tensor * src0 = dst->src[0];

    // ref: https://github.com/facebookresearch/segment-anything/blob/main/segment_anything/modeling/image_encoder.py#L292-L322

    GGML_TENSOR_UNARY_OP_LOCALS

    const int64_t w = ne1;

    ggml_fp16_t * src0_data = (ggml_fp16_t *) src0->data;
    ggml_fp16_t * dst_data  = (ggml_fp16_t *) dst->data;

    for (int64_t i2 = 0; i2 < ne2; ++i2) {
        for (int64_t i1 = 0; i1 < ne1; ++i1) {
            const int64_t pos = (w - i1 - 1) + i2;
            for (int64_t i0 = 0; i0 < ne0; ++i0) {
                dst_data[i2*ne1*ne0 + i1*ne0 + i0] = src0_data[pos*ne00 + i0];
            }
        }
    }
}

void ggml_compute_forward_get_rel_pos(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_get_rel_pos_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_add_rel_pos

static void ggml_compute_forward_add_rel_pos_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    const bool inplace = (bool) ((int32_t *) dst->op_params)[0];
    if (!inplace) {
        if (params->ith == 0) {
            memcpy((char *) dst->data, (char *) src0->data, ggml_nbytes(dst));
        }
        ggml_barrier(params->threadpool);
    }
    // ref: https://github.com/facebookresearch/segment-anything/blob/main/segment_anything/modeling/image_encoder.py#L357-L359

    float * src1_data = (float *) src1->data;
    float * src2_data = (float *) src2->data;
    float * dst_data  = (float *) dst->data;

    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];

    const int ith = params->ith;
    const int nth = params->nth;

    // total patches in dst
    const int np = ne13;

    // patches per thread
    const int dp = (np + nth - 1)/nth;

    // patch range for this thread
    const int ip0 = dp*ith;
    const int ip1 = MIN(ip0 + dp, np);

    for (int64_t i13 = ip0; i13 < ip1; ++i13) {
        for (int64_t i12 = 0; i12 < ne12; ++i12) {
            for (int64_t i11 = 0; i11 < ne11; ++i11) {
                const int64_t jp1 = i13*ne12*ne11*ne10 + i12*ne11*ne10 + i11*ne10;
                for (int64_t i10 = 0; i10 < ne10; ++i10) {
                    const int64_t jp0  = jp1 + i10;
                    const float src1_e = src1_data[jp0];
                    const float src2_e = src2_data[jp0];

                    const int64_t jdh = jp0 * ne10;
                    const int64_t jdw = jdh - (ne10 - 1) * i10;

                    for (int64_t j = 0; j < ne10; ++j) {
                        dst_data[jdh + j     ] += src2_e;
                        dst_data[jdw + j*ne10] += src1_e;
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_add_rel_pos(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_add_rel_pos_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_rwkv_wkv6

static void ggml_compute_forward_rwkv_wkv6_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const int64_t T = dst->src[1]->ne[2];
    const int64_t C = dst->ne[0];
    const int64_t HEADS = dst->src[1]->ne[1];
    const int64_t n_seqs = dst->src[5]->ne[1];
    const int64_t head_size = C / HEADS;

    float * dst_data = (float *) dst->data;
    float * state = ((float *) dst->data) + C * T;

    const int ith = params->ith;
    const int nth = params->nth;

    const int h_start =  (HEADS * (ith    )) / nth;
    const int h_end   = ((HEADS * (ith + 1)) / nth < HEADS) ?
                         (HEADS * (ith + 1)) / nth : HEADS;

    float * k =          (float *) dst->src[0]->data;
    float * v =          (float *) dst->src[1]->data;
    float * r =          (float *) dst->src[2]->data;
    float * time_faaaa = (float *) dst->src[3]->data;
    float * time_decay = (float *) dst->src[4]->data;

    size_t t_stride = HEADS * head_size; // Same to C

    size_t h_stride = C / HEADS;
    GGML_ASSERT(C % HEADS == 0); // C must be divisible by HEADS
    size_t h_stride_2d = head_size * head_size;

    if (ith == 0) {
        memset(dst_data, 0, T * C * sizeof(float));
    }
    ggml_barrier(params->threadpool);


    #if defined(__AVX__) && !defined(__AVX512F__)
        #define GGML_F32X GGML_F32x8
        #define GGML_F32X_SET1 GGML_F32x8_SET1
        #define GGML_F32X_LOAD GGML_F32x8_LOAD
        #define GGML_F32X_STORE GGML_F32x8_STORE
        #define GGML_F32X_MUL GGML_F32x8_MUL
        #define GGML_F32X_FMA GGML_F32x8_FMA
        #define WKV_VECTOR_SIZE 8
    #elif defined(__AVX512F__)
        #define GGML_F32X GGML_F32x16
        #define GGML_F32X_SET1 GGML_F32x16_SET1
        #define GGML_F32X_LOAD GGML_F32x16_LOAD
        #define GGML_F32X_STORE GGML_F32x16_STORE
        #define GGML_F32X_MUL GGML_F32x16_MUL
        #define GGML_F32X_FMA GGML_F32x16_FMA
        #define WKV_VECTOR_SIZE 16
    #elif defined(__ARM_FEATURE_SVE) && defined(__aarch64__)
        #define GGML_F32X GGML_F32xt
        #define GGML_F32X_SET1 GGML_F32xt_SET1
        #define GGML_F32X_LOAD GGML_F32xt_LOAD
        #define GGML_F32X_STORE GGML_F32xt_STORE
        #define GGML_F32X_MUL GGML_F32xt_MUL
        #define GGML_F32X_FMA GGML_F32xt_FMA
        #define WKV_VECTOR_SIZE 8
    #elif defined(__ARM_NEON) && defined(__aarch64__)
        #define GGML_F32X GGML_F32x4
        #define GGML_F32X_SET1 GGML_F32x4_SET1
        #define GGML_F32X_LOAD GGML_F32x4_LOAD
        #define GGML_F32X_STORE GGML_F32x4_STORE
        #define GGML_F32X_MUL GGML_F32x4_MUL
        #define GGML_F32X_FMA GGML_F32x4_FMA
        #define WKV_VECTOR_SIZE 4
    #endif

    #ifdef WKV_VECTOR_SIZE
        int wkv_vector_size;
        #if defined(__ARM_FEATURE_SVE)
            wkv_vector_size = svcntw();
        #else
            wkv_vector_size = WKV_VECTOR_SIZE;
        #endif
        const int64_t vec_count = head_size / wkv_vector_size;

        for (int64_t t = 0; t < T; t++) {
            size_t t_offset = t * t_stride;
            size_t state_offset = head_size * C * (t / (T / n_seqs));
            float * state_cur = state + state_offset;
            float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[5]->data + state_offset;

            for (int64_t h = h_start; h < h_end; h++) {
                size_t h_offset = h * h_stride;
                size_t t_h_offset = t_offset + h_offset;
                size_t h_2d_offset = h * h_stride_2d;

                for (int64_t i = 0; i < head_size; i++) {
                    size_t t_h_i_offset = t_h_offset + i;
                    size_t h_i_offset = h_offset + i;
                    size_t h_2d_i_offset = h_2d_offset + i * h_stride;

                    float k_val = k[t_h_i_offset];
                    float r_val = r[t_h_i_offset];
                    float time_faaaa_val = time_faaaa[h_i_offset];
                    float time_decay_val = time_decay[t_h_i_offset];

                    // Broadcast scalar values to vectors
                    GGML_F32X k_vec = GGML_F32X_SET1(k_val);
                    GGML_F32X r_vec = GGML_F32X_SET1(r_val);
                    GGML_F32X time_faaaa_vec = GGML_F32X_SET1(time_faaaa_val);
                    GGML_F32X time_decay_vec = GGML_F32X_SET1(time_decay_val);

                    for (int64_t j = 0; j < vec_count; j++) {
                        size_t base_j = j * wkv_vector_size;
                        size_t t_h_j_offset = t_h_offset + base_j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + base_j;

                        // Load x elements at once
                        GGML_F32X v_vec = GGML_F32X_LOAD(&v[t_h_j_offset]);
                        GGML_F32X prev_state_vec = GGML_F32X_LOAD(&state_prev[h_2d_i_j_offset]);
                        GGML_F32X dst_vec = GGML_F32X_LOAD(&dst_data[t_h_j_offset]);

                        // Compute kv = v * k
                        GGML_F32X kv_vec = GGML_F32X_MUL(v_vec, k_vec);

                        // Compute temp = kv * time_faaaa + prev_state
                        GGML_F32X temp_vec = GGML_F32X_FMA(prev_state_vec, kv_vec, time_faaaa_vec);

                        // Update dst: dst += temp * r
                        dst_vec = GGML_F32X_FMA(dst_vec, temp_vec, r_vec);
                        GGML_F32X_STORE(&dst_data[t_h_j_offset], dst_vec);

                        // Update state: state = prev_state * time_decay + kv
                        GGML_F32X new_state_vec = GGML_F32X_FMA(kv_vec, prev_state_vec, time_decay_vec);
                        GGML_F32X_STORE(&state_cur[h_2d_i_j_offset], new_state_vec);
                    }

                    // Handle remaining elements, this will not be used.
                    for (int64_t j = vec_count * wkv_vector_size; j < head_size; j++) {
                        size_t t_h_j_offset = t_h_offset + j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + j;
                        float v_val = v[t_h_j_offset];
                        float kv_val = v_val * k_val;
                        float prev_state_val = state_prev[h_2d_i_j_offset];
                        float temp_val = kv_val * time_faaaa_val + prev_state_val;
                        dst_data[t_h_j_offset] += temp_val * r_val;
                        state_cur[h_2d_i_j_offset] = prev_state_val * time_decay_val + kv_val;
                    }
                }
            }
        }

    #else
        // basically fused operations:
        // dst = r @ (time_faaaa * (k @ v) + state),
        // state = time_decay * state + (k @ v),
        // recursive through each token
        for (int64_t t = 0; t < T; t++) {
            size_t t_offset = t * t_stride;
            size_t state_offset = head_size * C * (t / (T / n_seqs));
            float * state_cur = state + state_offset;
            float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[5]->data + state_offset;

            for (int64_t h = h_start; h < h_end; h++) {
                size_t h_offset = h * h_stride;
                size_t t_h_offset = t_offset + h_offset;
                size_t h_2d_offset = h * h_stride_2d;

                for (int64_t i = 0; i < head_size; i++) {
                    size_t t_h_i_offset = t_h_offset + i;
                    size_t h_i_offset = h_offset + i;
                    size_t h_2d_i_offset = h_2d_offset + i * h_stride;

                    float k_val = k[t_h_i_offset];
                    float r_val = r[t_h_i_offset];
                    float time_faaaa_val = time_faaaa[h_i_offset];
                    // RWKV v6: different time_decay for each token.
                    float time_decay_val = time_decay[t_h_i_offset];

                    for (int64_t j = 0; j < head_size; j++) {
                        size_t t_h_j_offset = t_h_offset + j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + j;

                        float v_val = v[t_h_j_offset];
                        float kv_val = v_val * k_val;
                        float prev_state_val = state_prev[h_2d_i_j_offset];
                        float temp_val = kv_val * time_faaaa_val + prev_state_val;
                        dst_data[t_h_j_offset] += temp_val * r_val;
                        state_cur[h_2d_i_j_offset] = prev_state_val * time_decay_val + kv_val;
                    }
                }
            }
        }
    #endif
}


void ggml_compute_forward_rwkv_wkv6(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rwkv_wkv6_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_gla

static void ggml_compute_forward_gla_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const int64_t T = dst->src[1]->ne[2];
    const int64_t C = dst->ne[0];
    const int64_t HEADS = dst->src[1]->ne[1];
    const int64_t n_seqs = dst->src[4]->ne[1];
    const int64_t head_size = C / HEADS;
    const float scale = ggml_get_op_params_f32(dst, 0);

    float * dst_data = (float *) dst->data;
    float * state = ((float *) dst->data) + C * T;

    const int ith = params->ith;
    const int nth = params->nth;

    const int h_start =  (HEADS * (ith    )) / nth;
    const int h_end   = ((HEADS * (ith + 1)) / nth < HEADS) ?
                         (HEADS * (ith + 1)) / nth : HEADS;

    float * k = (float *) dst->src[0]->data;
    float * v = (float *) dst->src[1]->data;
    float * q = (float *) dst->src[2]->data;
    float * g = (float *) dst->src[3]->data;

    size_t t_stride = HEADS * head_size; // Same to C

    size_t h_stride = C / HEADS;
    GGML_ASSERT(C % HEADS == 0); // C must be divisible by HEADS
    size_t h_stride_2d = head_size * head_size;

    if (ith == 0) {
        memset(dst_data, 0, T * C * sizeof(float));
    }
    ggml_barrier(params->threadpool);


    #if defined(__AVX__) && !defined(__AVX512F__)
        #define GGML_F32X GGML_F32x8
        #define GGML_F32X_SET1 GGML_F32x8_SET1
        #define GGML_F32X_LOAD GGML_F32x8_LOAD
        #define GGML_F32X_STORE GGML_F32x8_STORE
        #define GGML_F32X_MUL GGML_F32x8_MUL
        #define GGML_F32X_FMA GGML_F32x8_FMA
        #define GLA_VECTOR_SIZE 8
    #elif defined(__AVX512F__)
        #define GGML_F32X GGML_F32x16
        #define GGML_F32X_SET1 GGML_F32x16_SET1
        #define GGML_F32X_LOAD GGML_F32x16_LOAD
        #define GGML_F32X_STORE GGML_F32x16_STORE
        #define GGML_F32X_MUL GGML_F32x16_MUL
        #define GGML_F32X_FMA GGML_F32x16_FMA
        #define GLA_VECTOR_SIZE 16
    #elif defined(__ARM_FEATURE_SVE) && defined(__aarch64__)
        #define GGML_F32X GGML_F32xt
        #define GGML_F32X_SET1 GGML_F32xt_SET1
        #define GGML_F32X_LOAD GGML_F32xt_LOAD
        #define GGML_F32X_STORE GGML_F32xt_STORE
        #define GGML_F32X_MUL GGML_F32xt_MUL
        #define GGML_F32X_FMA GGML_F32xt_FMA
        #define GLA_VECTOR_SIZE 8
    #elif defined(__ARM_NEON) && defined(__aarch64__)
        #define GGML_F32X GGML_F32x4
        #define GGML_F32X_SET1 GGML_F32x4_SET1
        #define GGML_F32X_LOAD GGML_F32x4_LOAD
        #define GGML_F32X_STORE GGML_F32x4_STORE
        #define GGML_F32X_MUL GGML_F32x4_MUL
        #define GGML_F32X_FMA GGML_F32x4_FMA
        #define GLA_VECTOR_SIZE 4
    #endif

    #ifdef GLA_VECTOR_SIZE
        int gla_vector_size;
        #if defined(__ARM_FEATURE_SVE)
            gla_vector_size = svcntw();
        #else
            gla_vector_size = GLA_VECTOR_SIZE;
        #endif
        const int64_t vec_count = head_size / gla_vector_size;

        for (int64_t t = 0; t < T; t++) {
            size_t t_offset = t * t_stride;
            size_t state_offset = head_size * C * (t / (T / n_seqs));
            float * state_cur = state + state_offset;
            float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[4]->data + state_offset;

            for (int64_t h = h_start; h < h_end; h++) {
                size_t h_offset = h * h_stride;
                size_t t_h_offset = t_offset + h_offset;
                size_t h_2d_offset = h * h_stride_2d;

                for (int64_t i = 0; i < head_size; i++) {
                    size_t t_h_i_offset = t_h_offset + i;
                    size_t h_2d_i_offset = h_2d_offset + i * h_stride;

                    float k_val = k[t_h_i_offset];
                    float q_val = q[t_h_i_offset] * scale;
                    float g_val = g[t_h_i_offset];

                    // Broadcast scalar values to vectors
                    GGML_F32X k_vec = GGML_F32X_SET1(k_val);
                    GGML_F32X q_vec = GGML_F32X_SET1(q_val);
                    GGML_F32X g_vec = GGML_F32X_SET1(g_val);

                    for (int64_t j = 0; j < vec_count; j++) {
                        size_t base_j = j * gla_vector_size;
                        size_t t_h_j_offset = t_h_offset + base_j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + base_j;

                        // Load x elements at once
                        GGML_F32X v_vec = GGML_F32X_LOAD(&v[t_h_j_offset]);
                        GGML_F32X prev_state_vec = GGML_F32X_LOAD(&state_prev[h_2d_i_j_offset]);
                        GGML_F32X dst_vec = GGML_F32X_LOAD(&dst_data[t_h_j_offset]);

                        // Compute kv = v * k
                        GGML_F32X kv_vec = GGML_F32X_MUL(v_vec, k_vec);

                        // Compute temp = prev_state * g + kv
                        GGML_F32X temp_vec = GGML_F32X_FMA(kv_vec, prev_state_vec, g_vec);

                        // Update dst: dst += temp * q
                        dst_vec = GGML_F32X_FMA(dst_vec, temp_vec, q_vec);
                        GGML_F32X_STORE(&dst_data[t_h_j_offset], dst_vec);

                        // Update state
                        GGML_F32X_STORE(&state_cur[h_2d_i_j_offset], temp_vec);
                    }

                    // Handle remaining elements, this will not be used.
                    for (int64_t j = vec_count * gla_vector_size; j < head_size; j++) {
                        size_t t_h_j_offset = t_h_offset + j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + j;
                        float v_val = v[t_h_j_offset];
                        float kv_val = v_val * k_val;
                        float prev_state_val = state_prev[h_2d_i_j_offset];
                        float temp_val = kv_val + prev_state_val * g_val;
                        dst_data[t_h_j_offset] += temp_val * q_val;
                        state_cur[h_2d_i_j_offset] = temp_val;
                    }
                }
            }
        }

    #else
        for (int64_t t = 0; t < T; t++) {
            size_t t_offset = t * t_stride;
            size_t state_offset = head_size * C * (t / (T / n_seqs));
            float * state_cur = state + state_offset;
            float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[4]->data + state_offset;

            for (int64_t h = h_start; h < h_end; h++) {
                size_t h_offset = h * h_stride;
                size_t t_h_offset = t_offset + h_offset;
                size_t h_2d_offset = h * h_stride_2d;

                for (int64_t i = 0; i < head_size; i++) {
                    size_t t_h_i_offset = t_h_offset + i;
                    size_t h_2d_i_offset = h_2d_offset + i * h_stride;

                    float k_val = k[t_h_i_offset];
                    float q_val = q[t_h_i_offset] * scale;
                    float g_val = g[t_h_i_offset];

                    for (int64_t j = 0; j < head_size; j++) {
                        size_t t_h_j_offset = t_h_offset + j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + j;

                        float v_val = v[t_h_j_offset];
                        float kv_val = v_val * k_val;
                        float prev_state_val = state_prev[h_2d_i_j_offset];
                        float temp_val = prev_state_val * g_val + kv_val;
                        dst_data[t_h_j_offset] += temp_val * q_val;
                        state_cur[h_2d_i_j_offset] = temp_val;
                    }
                }
            }
        }
    #endif
}


void ggml_compute_forward_gla(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_gla_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_compute_forward_solve_tri_f32(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];  // A (lower triangular)
    const struct ggml_tensor * src1 = dst->src[1];  // B (RHS)

    GGML_TENSOR_BINARY_OP_LOCALS;

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_ASSERT(ne00 == ne01); // A must be square
    GGML_ASSERT(ne0  == ne10); // solution cols == B cols
    GGML_ASSERT(ne1  == ne11); // solution rows == B rows

    GGML_ASSERT(ne02 == ne12 && ne12 == ne2);
    GGML_ASSERT(ne03 == ne13 && ne13 == ne3);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t k = ne10;   // number of RHS columns
    const int64_t n = ne11;   // A is n×n
    const int64_t nr = ne02 * ne03 * k; // we're parallelizing on columns here, so seq x token x column will be the unit

    // chunks per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // chunk range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    const float * A = (const float *) src0->data;  // [n, n, B1, B2]
    const float * B = (const float *) src1->data;  // [n, k, B1, B2]
          float * X = (      float *) dst->data;   // [n, k, B1, B2]

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne02*k);
        const int64_t i02 = (ir - i03*ne02*k)/k;
        const int64_t i01 = (ir - i03*ne02*k - i02*k);

        const float * A_batch = A + i02 * nb02 / sizeof(float) + i03 * nb03 / sizeof(float);
        const float * B_batch = B + i02 * nb12 / sizeof(float) + i03 * nb13 / sizeof(float);

        float * X_batch = X + i02 * nb2 / sizeof(float) + i03 * nb3 / sizeof(float);

        for (int64_t i00 = 0; i00 < n; ++i00) {
            float sum = 0.0f;
            for (int64_t t = 0; t < i00; ++t) {
                sum += A_batch[i00 * n + t] * X_batch[t * k + i01];
            }

            const float diag = A_batch[i00 * n + i00];
            assert(diag != 0.0f && "Zero diagonal in triangular matrix");

            X_batch[i00 * k + i01] = (B_batch[i00 * k + i01] - sum) / diag;
        }
    }
}

void ggml_compute_forward_solve_tri(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32) {
        ggml_compute_forward_solve_tri_f32(params, dst);
    } else {
        GGML_ABORT("fatal error");
    }
}

// ggml_compute_forward_gated_delta_net

// The exp of the gates of a token, one for each channel of a head (the gate per channel). Through the vector
// function of vec.h where the build has one, every element the same way: whole vectors, then the end of the row
// through a padded copy (under a predicate with SVE). A gate's value then does not depend on its place in the row
// or on the row's length, and the two forms of the op, which both call this, agree bit for bit. exp(0) is 1 and
// exp(-inf) is 0 in every form. A build without a vector function takes the C library's.
static inline void ggml_gated_delta_net_gate(const int64_t n, float * y, const float * x) {
    int64_t i = 0;
#if defined(__ARM_FEATURE_SVE) && defined(__aarch64__)
    const int64_t step = (int64_t) svcntw();
    for (; i < n; i += step) {
        const svbool_t pg = svwhilelt_b32_s64(i, n);
        svst1_f32(pg, y + i, ggml_v_expf(pg, svld1_f32(pg, x + i)));
    }
#elif (defined(__ARM_NEON) && defined(__aarch64__)) || (defined(__AVX512F__) && defined(__AVX512DQ__)) || \
      (defined(__AVX2__) && defined(__FMA__)) || defined(__SSE2__)
#if defined(__ARM_NEON) && defined(__aarch64__)
#define GGML_GATED_DELTA_NET_GATE_STEP 4
#define GGML_GATED_DELTA_NET_GATE_EXP(dst, src) vst1q_f32(dst, ggml_v_expf(vld1q_f32(src)))
#elif defined(__AVX512F__) && defined(__AVX512DQ__)
#define GGML_GATED_DELTA_NET_GATE_STEP 16
#define GGML_GATED_DELTA_NET_GATE_EXP(dst, src) _mm512_storeu_ps(dst, ggml_v_expf(_mm512_loadu_ps(src)))
#elif defined(__AVX2__) && defined(__FMA__)
#define GGML_GATED_DELTA_NET_GATE_STEP 8
#define GGML_GATED_DELTA_NET_GATE_EXP(dst, src) _mm256_storeu_ps(dst, ggml_v_expf(_mm256_loadu_ps(src)))
#else
#define GGML_GATED_DELTA_NET_GATE_STEP 4
#define GGML_GATED_DELTA_NET_GATE_EXP(dst, src) _mm_storeu_ps(dst, ggml_v_expf(_mm_loadu_ps(src)))
#endif
    for (; i + GGML_GATED_DELTA_NET_GATE_STEP <= n; i += GGML_GATED_DELTA_NET_GATE_STEP) {
        GGML_GATED_DELTA_NET_GATE_EXP(y + i, x + i);
    }
    if (i < n) {
        float pad[GGML_GATED_DELTA_NET_GATE_STEP] = { 0.0f };
        memcpy(pad, x + i, (n - i) * sizeof(float));
        GGML_GATED_DELTA_NET_GATE_EXP(pad, pad);
        memcpy(y + i, pad, (n - i) * sizeof(float));
    }
#undef GGML_GATED_DELTA_NET_GATE_STEP
#undef GGML_GATED_DELTA_NET_GATE_EXP
#else
    for (; i < n; ++i) {
        y[i] = expf(x[i]);
    }
#endif
}

// One token's update of the state of a head, and the token's output when q_d is given, with the vector functions:
// for head sizes that are no whole number of vector steps and for builds without the vector macros (the others go
// through ggml_gated_delta_net_tokens below).
// The state before the token is read at s_in and the state after it is written at s: the same place, or for the
// first token of a node the op's input state.
//
// The state is stored transposed (s[j*S_v + i] = S[i][j]), so the decay, the delta, the update and the output are
// all operations on row j alone, and a row is done while it is in L1.
// The rows from n_rows on are left out (see ggml_gated_delta_net_rows).
static inline void ggml_gated_delta_net_token(
        const int64_t S_v,
        const int64_t n_rows,
        const float * s_in,
        float       * s,
        float       * gate,
        const bool    kda,
        const float * g_d,
        const float * k_d,
        const float * v_d,
        const float   beta_val,
        const float * q_d,
        const float   scale,
        float       * attn) {
    float g0 = 0.0f;
    if (kda) {
        // S[i][:] *= exp(g[i]): the same vector in every row
        ggml_gated_delta_net_gate(S_v, gate, g_d);
    } else {
        g0 = expf(g_d[0]);
    }

    if (s_in != s) {
        memcpy(s, s_in, n_rows * S_v * sizeof(float));
    }

    if (kda) {
        // a pass of its own: the vectors this loop stores are not the ones ggml_vec_dot_f32 loads
        for (int64_t j = 0; j < n_rows; ++j) {
            ggml_vec_mul_f32(S_v, &s[j * S_v], &s[j * S_v], gate);
        }
    }

    for (int64_t j = 0; j < n_rows; ++j) {
        float * row = s + j * S_v;

        if (!kda) {
            ggml_vec_scale_f32(S_v, row, g0);
        }

        // delta[j] = (v[j] - sum_i S[i][j] * k[i]) * beta
        float sum = 0.0f;
        ggml_vec_dot_f32(S_v, &sum, 0, row, 0, k_d, 0, 1);
        const float delta = (v_d[j] - sum) * beta_val;

        // outer product: S[i][j] += k[i] * delta[j]
        ggml_vec_mad_f32(S_v, row, k_d, delta);

        if (q_d) {
            // attn_out[j] = sum_i S[i][j] * q[i]
            float out = 0.0f;
            ggml_vec_dot_f32(S_v, &out, 0, row, 0, q_d, 0, 1);
            attn[j] = out * scale;
        }
    }
}

#if defined(GGML_SIMD) && !defined(__riscv_v)
#define GGML_GATED_DELTA_NET_BLOCKS

// The vectors of the block form are those of the vector functions, since every element must see their
// operations in their order.
#if defined(__ARM_FEATURE_SVE)
// An SVE build: the vector functions take eight registers of ggml_cpu_get_sve_cnt() bytes a step and add the eight
// sums of a dot product in adjacent pairs, then the elements of the last sum in pairs. With registers of 16 bytes
// (the Neoverse N2, V2 and V3) these are eight NEON registers and vaddvq_f32, so the block form is written with
// NEON for that length and is taken at that length only; at any other length a token at a time, as before.
#define GGML_GDN_VEC              float32x4_t
#define GGML_GDN_EPR              4
#define GGML_GDN_ARR              8
#define GGML_GDN_STEP             32
#define GGML_GDN_VEC_ZERO         vdupq_n_f32(0.0f)
#define GGML_GDN_VEC_SET1(x)      vdupq_n_f32(x)
#define GGML_GDN_VEC_LOAD(p)      vld1q_f32(p)
#define GGML_GDN_VEC_STORE(p, r)  vst1q_f32(p, r)
#define GGML_GDN_VEC_FMA(a, b, c) vfmaq_f32(a, b, c)
#define GGML_GDN_VEC_MUL(a, b)    vmulq_f32(a, b)
#define GGML_GDN_VEC_REDUCE(res, x)         \
{                                           \
    (x)[0] = vaddq_f32((x)[0], (x)[1]);     \
    (x)[2] = vaddq_f32((x)[2], (x)[3]);     \
    (x)[4] = vaddq_f32((x)[4], (x)[5]);     \
    (x)[6] = vaddq_f32((x)[6], (x)[7]);     \
    (x)[0] = vaddq_f32((x)[0], (x)[2]);     \
    (x)[4] = vaddq_f32((x)[4], (x)[6]);     \
    (x)[0] = vaddq_f32((x)[0], (x)[4]);     \
    (res) = vaddvq_f32((x)[0]);             \
}
#define GGML_GDN_BLOCKS_HERE()    (ggml_cpu_get_sve_cnt() == 16)
#else
#define GGML_GDN_VEC              GGML_F32_VEC
#define GGML_GDN_EPR              GGML_F32_EPR
#define GGML_GDN_ARR              GGML_F32_ARR
#define GGML_GDN_STEP             GGML_F32_STEP
#define GGML_GDN_VEC_ZERO         GGML_F32_VEC_ZERO
#define GGML_GDN_VEC_SET1         GGML_F32_VEC_SET1
#define GGML_GDN_VEC_LOAD         GGML_F32_VEC_LOAD
#define GGML_GDN_VEC_STORE        GGML_F32_VEC_STORE
#define GGML_GDN_VEC_FMA          GGML_F32_VEC_FMA
#define GGML_GDN_VEC_MUL          GGML_F32_VEC_MUL
#define GGML_GDN_VEC_REDUCE       GGML_F32_VEC_REDUCE
#define GGML_GDN_BLOCKS_HERE()    true
#endif

// A block of tokens of one head: the inputs of its tokens one token after the other, and their outputs.
struct ggml_gated_delta_net_block {
    int64_t       n;    // tokens
    const float * k;    // [n][S_v]
    const float * q;    // [n][S_v]; nullptr: no outputs
    const float * gate; // [n][S_v]: exp(g), with a gate per channel
    const float * g0;   // [n]:      exp(g), with a gate per head
    const float * v;    // [n][S_v]
    const float * beta; // [n]
    float       * attn; // [n][S_v], with q
};

// The decay of a row (read at src, written at row) and its delta for the token: (v - sum_i row[i]*k[i]) * beta.
// The vector operations of ggml_vec_scale_f32 (or ggml_vec_mul_f32) and ggml_vec_dot_f32, in their order.
template <bool KDA>
static inline float ggml_gated_delta_net_row_decay(
        const int64_t S_v,
        const float * src,
        float       * row,
        const float * gate,
        const float   g0,
        const float * k,
        const float   v,
        const float   beta) {
    const GGML_GDN_VEC vg = GGML_GDN_VEC_SET1(g0);

    GGML_GDN_VEC ar[GGML_GDN_ARR];
    GGML_GDN_VEC sum[GGML_GDN_ARR];
    for (int l = 0; l < GGML_GDN_ARR; l++) {
        sum[l] = GGML_GDN_VEC_ZERO;
    }
    for (int64_t i = 0; i < S_v; i += GGML_GDN_STEP) {
        for (int l = 0; l < GGML_GDN_ARR; l++) {
            ar[l] = GGML_GDN_VEC_LOAD(src + i + l*GGML_GDN_EPR);
            if (KDA) {
                ar[l] = GGML_GDN_VEC_MUL(ar[l], GGML_GDN_VEC_LOAD(gate + i + l*GGML_GDN_EPR));
            } else {
                ar[l] = GGML_GDN_VEC_MUL(ar[l], vg);
            }
            GGML_GDN_VEC_STORE(row + i + l*GGML_GDN_EPR, ar[l]);

            sum[l] = GGML_GDN_VEC_FMA(sum[l], ar[l], GGML_GDN_VEC_LOAD(k + i + l*GGML_GDN_EPR));
        }
    }
    float sumf = 0.0f;
    GGML_GDN_VEC_REDUCE(sumf, sum);

    return (v - sumf) * beta;
}

// The update of a row by a token (read at src, row[i] = src[i] + k[i]*delta) and, with OUT, the token's output:
// sum_i row[i]*q[i] * scale. The vector operations of ggml_vec_mad_f32 and ggml_vec_dot_f32, in their order.
template <bool OUT>
static inline void ggml_gated_delta_net_row_update(
        const int64_t S_v,
        const float * src,
        float       * row,
        const float * k,
        const float   delta,
        const float * q,
        const float   scale,
        float       * attn) {
    const GGML_GDN_VEC vd = GGML_GDN_VEC_SET1(delta);

    GGML_GDN_VEC ar[GGML_GDN_ARR];
    GGML_GDN_VEC out[GGML_GDN_ARR];
    for (int l = 0; l < GGML_GDN_ARR; l++) {
        out[l] = GGML_GDN_VEC_ZERO;
    }
    for (int64_t i = 0; i < S_v; i += GGML_GDN_STEP) {
        for (int l = 0; l < GGML_GDN_ARR; l++) {
            ar[l] = GGML_GDN_VEC_LOAD(src + i + l*GGML_GDN_EPR);
            ar[l] = GGML_GDN_VEC_FMA(ar[l], GGML_GDN_VEC_LOAD(k + i + l*GGML_GDN_EPR), vd);
            GGML_GDN_VEC_STORE(row + i + l*GGML_GDN_EPR, ar[l]);

            if (OUT) {
                out[l] = GGML_GDN_VEC_FMA(out[l], ar[l], GGML_GDN_VEC_LOAD(q + i + l*GGML_GDN_EPR));
            }
        }
    }
    if (OUT) {
        float outf = 0.0f;
        GGML_GDN_VEC_REDUCE(outf, out);

        *attn = outf * scale;
    }
}

// The update of a row by a token (and the token's output), then the decay of the row and its delta for the next
// token, in one pass over the row: an element is loaded and stored once for the two. The value that the two passes
// above would store after the update and load again for the decay stays in a register.
template <bool KDA, bool OUT>
static inline float ggml_gated_delta_net_row_step(
        const int64_t S_v,
        float       * row,
        const float * k0,
        const float   delta0,
        const float * q0,
        const float   scale,
        float       * attn0,
        const float * gate1,
        const float   g1,
        const float * k1,
        const float   v1,
        const float   beta1) {
    const GGML_GDN_VEC vd = GGML_GDN_VEC_SET1(delta0);
    const GGML_GDN_VEC vg = GGML_GDN_VEC_SET1(g1);

    GGML_GDN_VEC ar[GGML_GDN_ARR];
    GGML_GDN_VEC out[GGML_GDN_ARR];
    for (int l = 0; l < GGML_GDN_ARR; l++) {
        out[l] = GGML_GDN_VEC_ZERO;
    }
    GGML_GDN_VEC sum[GGML_GDN_ARR];
    for (int l = 0; l < GGML_GDN_ARR; l++) {
        sum[l] = GGML_GDN_VEC_ZERO;
    }
    for (int64_t i = 0; i < S_v; i += GGML_GDN_STEP) {
        for (int l = 0; l < GGML_GDN_ARR; l++) {
            ar[l] = GGML_GDN_VEC_LOAD(row + i + l*GGML_GDN_EPR);
            ar[l] = GGML_GDN_VEC_FMA(ar[l], GGML_GDN_VEC_LOAD(k0 + i + l*GGML_GDN_EPR), vd);

            if (OUT) {
                out[l] = GGML_GDN_VEC_FMA(out[l], ar[l], GGML_GDN_VEC_LOAD(q0 + i + l*GGML_GDN_EPR));
            }

            if (KDA) {
                ar[l] = GGML_GDN_VEC_MUL(ar[l], GGML_GDN_VEC_LOAD(gate1 + i + l*GGML_GDN_EPR));
            } else {
                ar[l] = GGML_GDN_VEC_MUL(ar[l], vg);
            }
            GGML_GDN_VEC_STORE(row + i + l*GGML_GDN_EPR, ar[l]);

            sum[l] = GGML_GDN_VEC_FMA(sum[l], ar[l], GGML_GDN_VEC_LOAD(k1 + i + l*GGML_GDN_EPR));
        }
    }
    if (OUT) {
        float outf = 0.0f;
        GGML_GDN_VEC_REDUCE(outf, out);

        *attn0 = outf * scale;
    }
    float sumf = 0.0f;
    GGML_GDN_VEC_REDUCE(sumf, sum);

    return (v1 - sumf) * beta1;
}

// A block of tokens through the first n_rows rows of the state of a head, S_v a whole number of vector steps. The state
// before the block is read at s_in and the state after it is written at s (the same place, or the op's input state for the
// first block of a node). rows holds GGML_GATED_DELTA_NET_ROWS * S_v floats on a cache line.
//
// The state is stored transposed (s[j*S_v + i] = S[i][j]): row j after a token is a function of row j before the
// token and of the token, and of no other row. A token at a time through the whole state would bring S_v*S_v floats
// (more than L1 holds) through the cache for every token. Here a few rows at a time go through all the tokens of
// the block: they are read from the state once, worked on in `rows` (in L1, and on a cache line wherever the state
// tensors are, so that no vector straddles two lines) and written back once. Between two tokens the update by the
// first and the decay by the second are one pass over a row. The rows of a group go side by side, a token at a
// time, so that the delta of a row for its next token (the end of a chain of vector operations and a reduction) is
// not waited for.
// Every element sees the operations of the vector functions (see ggml_gated_delta_net_token) in their order: the
// results have the same bits whatever the split of the tokens into blocks.
template <bool KDA, bool OUT>
static void ggml_gated_delta_net_tokens(
        const int64_t S_v,
        const int64_t n_rows,
        const float * s_in,
        float       * s,
        const ggml_gated_delta_net_block & b,
        const float   scale,
        float       * rows) {
    const int64_t n = b.n;

    if (n == 1) {
        // A single token (a generated token, or the last token of a prompt): there is no next token to keep its rows
        // in L1 for. A row is decayed from s_in into the state and updated there, without the copy through `rows`.
        for (int64_t j = 0; j < n_rows; ++j) {
            const float delta = ggml_gated_delta_net_row_decay<KDA>(S_v, s_in + j*S_v, s + j*S_v,
                    b.gate, KDA ? 0.0f : b.g0[0], b.k, b.v[j], b.beta[0]);
            ggml_gated_delta_net_row_update<OUT>(S_v, s + j*S_v, s + j*S_v,
                    b.k, delta, OUT ? b.q : nullptr, scale, OUT ? b.attn + j : nullptr);
        }
        return;
    }

    for (int64_t j0 = 0; j0 < n_rows; j0 += GGML_GATED_DELTA_NET_ROWS) {
        const int64_t nr = MIN((int64_t) GGML_GATED_DELTA_NET_ROWS, n_rows - j0);

        float delta[GGML_GATED_DELTA_NET_ROWS];

        for (int64_t r = 0; r < nr; ++r) {
            const int64_t j = j0 + r;
            delta[r] = ggml_gated_delta_net_row_decay<KDA>(S_v, s_in + j*S_v, rows + r*S_v,
                    b.gate, KDA ? 0.0f : b.g0[0], b.k, b.v[j], b.beta[0]);
        }
        for (int64_t t = 1; t < n; ++t) {
            for (int64_t r = 0; r < nr; ++r) {
                const int64_t j = j0 + r;
                delta[r] = ggml_gated_delta_net_row_step<KDA, OUT>(S_v, rows + r*S_v,
                        b.k + (t - 1)*S_v, delta[r], OUT ? b.q + (t - 1)*S_v : nullptr, scale, OUT ? b.attn + (t - 1)*S_v + j : nullptr,
                        b.gate + t*S_v, KDA ? 0.0f : b.g0[t], b.k + t*S_v, b.v[t*S_v + j], b.beta[t]);
            }
        }
        for (int64_t r = 0; r < nr; ++r) {
            const int64_t j = j0 + r;
            ggml_gated_delta_net_row_update<OUT>(S_v, rows + r*S_v, s + j*S_v,
                    b.k + (n - 1)*S_v, delta[r], OUT ? b.q + (n - 1)*S_v : nullptr, scale, OUT ? b.attn + (n - 1)*S_v + j : nullptr);
        }
    }
}
#endif // GGML_GATED_DELTA_NET_BLOCKS

// fork: While one of these is alive, numbers below 1.2e-38 (denormal numbers) count as zero in this thread, on x86-64.
// The gate of a head that forgets quickly, exp(-A*softplus(x)) with an A of up to 16, can be 1e-30 and less, and its products
// with the state are denormal then. A vector with such a number costs an Intel core 120 clock cycles in place of half a one, so
// that head takes several times as long as the others, and all threads wait for it. The products are added to numbers of
// ordinary size, where zero gives the same sum; a state that nothing is added to ends at zero a little earlier.
struct ggml_denormals_as_zero {
#if defined(__x86_64__) || defined(_M_X64)
    const unsigned int csr = _mm_getcsr();
    ggml_denormals_as_zero()  { _mm_setcsr(csr | 0x8040); }  // flush to zero (results) and denormals are zero (operands): every 64-bit processor has both
    ~ggml_denormals_as_zero() { _mm_setcsr(csr); }
#else
    ggml_denormals_as_zero() {}
#endif
    ggml_denormals_as_zero(const ggml_denormals_as_zero &) = delete;
    ggml_denormals_as_zero & operator=(const ggml_denormals_as_zero &) = delete;
};

// Where the tokens of a head are: token t at the pointer plus t times the stride.
struct ggml_gated_delta_net_src {
    const char * k;    size_t nbk;
    const char * q;    size_t nbq;  // nullptr: no outputs (a replay)
    const char * v;    size_t nbv;
    const char * g;    size_t nbg;
    const char * beta; size_t nbb;
    float      * attn; int64_t na;  // the outputs of token t at attn + t*na, with q
};

static bool ggml_gated_delta_net_finite(const int64_t n, const float * x) {
    uint32_t m = 0;
    for (int64_t i = 0; i < n; ++i) {
        uint32_t u;
        memcpy(&u, x + i, sizeof(u));
        u &= 0x7fffffff;
        m = MAX(m, u);
    }
    return m < 0x7f800000;
}

// The state of a head is taken in parts of n_part rows: s_in, s, v and attn begin at the part's first row, k, q, g and beta belong
// to all parts.

// How many rows of a part tokens [t0, t0 + n) have to go through; the rows behind them are zeros and stay zeros.
// (A model whose value heads are smaller than its key heads fills the values up with zeros, so a part of its state is always 0.)
// A row of zeros whose value is 0 in every token has the sum 0 and the delta +0 or -0, so x + k*delta is +0 for x = +0, and its
// outputs are +0: the bits of the computation, for +0 in the state (not -0) and finite inputs (0*inf is NaN).
// n_state: the rows of s_in from there on are known to be +0.
static int64_t ggml_gated_delta_net_rows(
        const int64_t S_v,
        const int64_t n_part,
        const int64_t n_state,
        const ggml_gated_delta_net_src & src,
        const int64_t t0,
        const int64_t n,
        const float * s_in,
        const bool    kda) {
    if (n == 1 && n_state == n_part) {
        // a single token: the look through the state takes the time that the rows would save
        return n_part;
    }

    int64_t n_rows = 0;
    for (int64_t t = t0; t < t0 + n; ++t) {
        const float * v = (const float *) (src.v + t*src.nbv);

        int64_t j = n_part;
        while (j > n_rows && v[j - 1] == 0.0f) {
            --j;
        }
        n_rows = j;
    }
    for (int64_t j = n_state; j > n_rows; --j) {
        uint32_t bits = 0;
        for (int64_t i = 0; i < S_v; ++i) {
            uint32_t u;
            memcpy(&u, s_in + (j - 1)*S_v + i, sizeof(u));
            bits |= u;
        }
        if (bits != 0) {
            n_rows = j;
        }
    }
    if (n_rows == n_part) {
        return n_part;
    }
    for (int64_t t = t0; t < t0 + n; ++t) {
        const float * g = (const float *) (src.g + t*src.nbg);

        bool finite = ggml_gated_delta_net_finite(1, (const float *) (src.beta + t*src.nbb)) &&
                      ggml_gated_delta_net_finite(S_v, (const float *) (src.k + t*src.nbk)) &&
                      (!src.q || ggml_gated_delta_net_finite(S_v, (const float *) (src.q + t*src.nbq)));
        for (int64_t i = 0; i < (kda ? S_v : 1); ++i) {
            // exp(g) is finite. (false for a NaN)
            finite = finite && g[i] <= 88.0f;
        }
        if (!finite) {
            return n_part;
        }
    }
    return n_rows;
}

// Tokens [t0, t0 + n) of a part of a head, n <= GGML_GATED_DELTA_NET_TOKENS: from the state at s_in to the state at s.
// gate holds S_v floats and work GGML_GATED_DELTA_NET_WORK(S_v). The rows of the part from n_state on are known to be zeros.
static void ggml_gated_delta_net_run(
        const int64_t S_v,
        const int64_t n_part,
        int64_t     & n_state,
        const ggml_gated_delta_net_src & src,
        const int64_t t0,
        const int64_t n,
        const float * s_in,
        float       * s,
        const bool    kda,
        const float   scale,
        float       * gate,
        float       * work) {
    const int64_t n_rows = ggml_gated_delta_net_rows(S_v, n_part, n_state, src, t0, n, s_in, kda);
    n_state = n_rows;
    if (n_rows < n_part) {
        if (s != s_in) {
            memset(s + n_rows*S_v, 0, (n_part - n_rows)*S_v*sizeof(float));
        }
        for (int64_t t = t0; t < t0 + n && src.q; ++t) {
            memset(src.attn + t*src.na + n_rows, 0, (n_part - n_rows)*sizeof(float));
        }
    }

#if defined(GGML_GATED_DELTA_NET_BLOCKS)
    if (S_v % GGML_GDN_STEP == 0 && GGML_GDN_BLOCKS_HERE()) {
        // The inputs of the block side by side, on a cache line. In the tensors the tokens of a head are a multiple
        // of a page apart (the same cache sets for every token, where they would not stay in L1 together) and may be
        // half a cache line off.
        const int64_t nb = GGML_GATED_DELTA_NET_TOKENS * S_v;
        float * bk   = (float *) (((uintptr_t) work + 63) & ~(uintptr_t) 63);
        float * bq   = bk + nb;
        float * bg   = bq + nb;
        float * bv   = bg + nb;
        float * ba   = bv + nb;
        float * rows = ba + nb;
        float   g0[GGML_GATED_DELTA_NET_TOKENS];
        float   beta[GGML_GATED_DELTA_NET_TOKENS];

        for (int64_t t = 0; t < n; ++t) {
            memcpy(bk + t*S_v, src.k + (t0 + t)*src.nbk, S_v*sizeof(float));
            if (src.q) {
                memcpy(bq + t*S_v, src.q + (t0 + t)*src.nbq, S_v*sizeof(float));
            }
            if (n > 1) {
                memcpy(bv + t*S_v, src.v + (t0 + t)*src.nbv, n_part*sizeof(float));
            }

            const float * g_d = (const float *) (src.g + (t0 + t)*src.nbg);
            if (kda) {
                ggml_gated_delta_net_gate(S_v, bg + t*S_v, g_d);
            } else {
                g0[t] = expf(g_d[0]);
            }
            beta[t] = *(const float *) (src.beta + (t0 + t)*src.nbb);
        }

        // the values and the outputs of a token are single floats to the rows: a single token's stay where they are
        const float * v    = n > 1 ? bv : (const float *) (src.v + t0*src.nbv);
        float       * attn = n > 1 || !src.q ? ba : src.attn + t0*src.na;

        const ggml_gated_delta_net_block b = { n, bk, src.q ? bq : nullptr, bg, g0, v, beta, attn };
        if (src.q) {
            if (kda) {
                ggml_gated_delta_net_tokens<true,  true>(S_v, n_rows, s_in, s, b, scale, rows);
            } else {
                ggml_gated_delta_net_tokens<false, true>(S_v, n_rows, s_in, s, b, scale, rows);
            }
            for (int64_t t = 0; n > 1 && t < n; ++t) {
                memcpy(src.attn + (t0 + t)*src.na, ba + t*S_v, n_rows*sizeof(float));
            }
        } else {
            if (kda) {
                ggml_gated_delta_net_tokens<true,  false>(S_v, n_rows, s_in, s, b, scale, rows);
            } else {
                ggml_gated_delta_net_tokens<false, false>(S_v, n_rows, s_in, s, b, scale, rows);
            }
        }
        return;
    }
#else
    GGML_UNUSED(work);
#endif

    // a token at a time
    for (int64_t t = t0; t < t0 + n; ++t) {
        const float * k_d    = (const float *) (src.k + t*src.nbk);
        const float * v_d    = (const float *) (src.v + t*src.nbv);
        const float * g_d    = (const float *) (src.g + t*src.nbg);
        const float beta_val = *(const float *) (src.beta + t*src.nbb);

        ggml_gated_delta_net_token(S_v, n_rows, s_in, s, gate, kda, g_d, k_d, v_d, beta_val,
                src.q ? (const float *) (src.q + t*src.nbq) : nullptr, scale, src.q ? src.attn + t*src.na : nullptr);
        s_in = s;
    }
}

// Rows [r0, r1) of the states of all heads and sequences, one behind the other: S_v rows a head.
static void ggml_compute_forward_gated_delta_net_one_chunk(
    const ggml_compute_params * params,
    ggml_tensor * dst,
    int64_t r0,
    int64_t r1) {

    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    const int64_t S_v      = src_v->ne[0];
    const int64_t H        = src_v->ne[1];
    const int64_t n_tokens = src_v->ne[2];
    const int64_t n_seqs   = src_v->ne[3];

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    GGML_ASSERT(src_g->ne[0] == 1 || src_g->ne[0] == S_v);
    GGML_ASSERT(src_beta->ne[0] == 1);

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t,  nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t,  nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(int64_t, neg, src_g, ne);
    GGML_TENSOR_LOCALS(size_t,  nbg, src_g, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const bool kda = (neg0 == S_v);

    const ggml_denormals_as_zero quick;

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int64_t K = ggml_get_op_params_i32(dst, 0);
    GGML_ASSERT(K >= 1);
    // per-seq stride in floats (seq s starts at state + s * seq_stride)
    const int64_t state_seq_stride = src_state->nb[3] / sizeof(float);

    // replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
    const ggml_tensor * src_pk    = dst->src[6];
    const ggml_tensor * src_pv    = dst->src[7];
    const ggml_tensor * src_pgb   = dst->src[8];
    const ggml_tensor * src_n_rep = dst->src[9];
    const int64_t n_pend = src_pk ? ggml_get_op_params_i32(dst, 1) : 0;
    const bool    keep   = src_pk && ggml_get_op_params_i32(dst, 2) != 0;

    // per thread: the gate of a token, the working copy of a state (when one is needed), a block of tokens
    const int64_t n_state_work = K > 1 || keep ? S_v * S_v : 0;
    const int64_t per_thread   = S_v + n_state_work + GGML_GATED_DELTA_NET_WORK(S_v);
    const int ith = params->ith;

    float * delta       = (float *)params->wdata + ith * per_thread + CACHE_LINE_SIZE_F32;
    float * state_work  = K > 1 || keep ? (delta + S_v) : nullptr;
    float * block_work  = delta + S_v + n_state_work;

    // output layout: [attn_scores | new_states]
    // attn_scores: S_v * H * n_tokens * n_seqs    floats
    // new_states:  S_v * S_v * H * n_seqs * K     floats  (K snapshot slots; last min(n_tokens, K))
    const int64_t attn_score_elems    = S_v * H * n_tokens * n_seqs;
    const int64_t state_size_per_snap = S_v * S_v * H * n_seqs;
    float * attn_out_base  = (float *)dst->data;
    float * state_out_base = (float *)dst->data + attn_score_elems;

    // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
    // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.

    const float * state_in_base = (const float *)src_state->data;

  //const int64_t rq1 = nev1 / neq1;
  //const int64_t rk1 = nev1 / nek1;
    const int64_t rq3 = nev3 / neq3;
    const int64_t rk3 = nev3 / nek3;

    const float scale = 1.0f / sqrtf((float) S_v);

    for (int64_t r = r0, n_part; r < r1; r += n_part) {
        const int64_t ir = r / S_v;
        const int64_t j0 = r % S_v; // the first row of this part of the head
        n_part = MIN(S_v - j0, r1 - r);

        const int64_t iv1 = ir % H; // head_index
        const int64_t iv3 = ir / H; // sequence

        const int64_t iq1 = iv1 % neq1;
        const int64_t ik1 = iv1 % nek1;

        const int64_t iq3 = iv3 / rq3;
        const int64_t ik3 = iv3 / rk3;

        // For K=1, write directly to the single output slot to avoid an extra memcpy at the end.
        // For K>1, work in scratch and copy out per-token when the slot is in range.
        float * s_out = (K > 1 || keep)
            ? state_work
            : state_out_base + (iv3 * H + iv1) * S_v * S_v + j0 * S_v;

        // the first token reads the input state and writes the working buffer, the others work in place
        // state layout [S_v, S_v, H, n_seqs]: seq iv3 starts at iv3 * state_seq_stride.
        const float * s_in = state_in_base + iv3 * state_seq_stride + iv1 * S_v * S_v + j0 * S_v;
        // the state the next token starts from
        const float * s_cur = s_in;
        // and how many of its rows may be other than zeros
        int64_t n_state = n_part;

        if (src_pk) {
            const int64_t n_r = ((const int32_t *) src_n_rep->data)[iv3];
            GGML_ASSERT(n_r >= 0 && n_r <= n_pend);

            const char * pk  = (const char *) src_pk->data  + iv3*src_pk->nb[3]  + ik1*src_pk->nb[1];
            const char * pv  = (const char *) src_pv->data  + iv3*src_pv->nb[3]  + iv1*src_pv->nb[1] + j0*sizeof(float);
            const char * pgb = (const char *) src_pgb->data + iv3*src_pgb->nb[3] + iv1*src_pgb->nb[1];

            // the gates of the pending tokens, then their betas
            const ggml_gated_delta_net_src pending = {
                pk,  src_pk->nb[2],
                nullptr, 0,
                pv,  src_pv->nb[2],
                pgb, src_pgb->nb[2],
                pgb + n_pend*src_pgb->nb[2], src_pgb->nb[2],
                nullptr, 0,
            };

            for (int64_t t = 0; t < n_r; ) {
                const int64_t n = MIN((int64_t) GGML_GATED_DELTA_NET_TOKENS, n_r - t);

                ggml_gated_delta_net_run(S_v, n_part, n_state, pending, t, n, s_cur, s_out, kda, scale, delta, block_work);
                s_cur = s_out;
                t += n;
            }

            // the committed state, the new tokens go on in the scratch
            if (keep) {
                memcpy(state_out_base + (iv3 * H + iv1) * S_v * S_v + j0 * S_v, s_cur, n_part * S_v * sizeof(float));
            }
        }

        // the tokens of this (head, seq); their outputs are S_v * H floats apart
        // state is stored transposed: s_out[j*S_v + i] = S[i][j]
        // so row j of s_out = column j of S (contiguous access)
        const ggml_gated_delta_net_src tokens = {
            (const char *)src_k->data    + ik3 * nbk3 + ik1 * nbk1, nbk2,
            (const char *)src_q->data    + iq3 * nbq3 + iq1 * nbq1, nbq2,
            (const char *)src_v->data    + iv3 * nbv3 + iv1 * nbv1 + j0 * sizeof(float), nbv2,
            (const char *)src_g->data    + iv3 * nbg3 + iv1 * nbg1, nbg2,
            (const char *)src_beta->data + iv3 * nbb3 + iv1 * nbb1, nbb2,
            attn_out_base + (iv3 * n_tokens * H + iv1) * S_v + j0, S_v * H,
        };

        // the first token after which a snapshot of the state is taken (slot n_tokens - 1 - t is below K)
        const int64_t t_snap = K > 1 ? MAX(n_tokens - K, (int64_t) 0) : n_tokens;

        for (int64_t t = 0; t < n_tokens; ) {
            // a block of tokens; it ends with a token after which a snapshot is taken
            const int64_t n = MIN(MIN((int64_t) GGML_GATED_DELTA_NET_TOKENS, n_tokens - t), MAX(t_snap, t) + 1 - t);

            ggml_gated_delta_net_run(S_v, n_part, n_state, tokens, t, n, s_cur, s_out, kda, scale, delta, block_work);
            s_cur = s_out;
            t += n;

            if (K > 1) {
                const int64_t target_slot = n_tokens - t;
                if (target_slot >= 0 && target_slot < K) {
                    float * curr_state_o = state_out_base + target_slot * state_size_per_snap +
                                     (iv3 * H + iv1) * S_v * S_v + j0 * S_v;
                    memcpy(curr_state_o, s_out, n_part * S_v * sizeof(float));
                }
            }
        }

        // no token ran: the output state is the input state
        if (s_cur != s_out && K == 1 && !keep) {
            memcpy(s_out, s_in, n_part * S_v * sizeof(float));
        }
    }
}

// The rows of a chunk: of a few heads, one head, a half and a quarter of one, what gives four chunks a thread and the shortest time
// of the thread that has most to do (the smallest if none gives four). A part of a head costs the copies of its tokens' keys as
// well, about the time of four rows. 16 rows are a cache line of the outputs, so no two threads write the same one.
static int64_t ggml_gated_delta_net_chunk_rows(const int64_t S_v, const int64_t n_heads, const int64_t nth) {
    int64_t best = 0;
    int64_t time = 0;
    for (int64_t dr = S_v*((n_heads + 4*nth - 1)/(4*nth)); ; dr = dr > S_v ? dr - S_v : dr/2) {
        const int64_t n_chunk = (n_heads*S_v + dr - 1)/dr;
        const int64_t t       = (n_chunk + nth - 1)/nth * (dr + 4*MAX(dr/S_v, (int64_t) 1));
        if (n_chunk >= 4*nth && (best == 0 || t < time)) {
            best = dr;
            time = t;
        }
        if (dr <= S_v && (dr % 32 != 0 || 4*dr <= S_v)) {
            return best > 0 ? best : dr;
        }
    }
}

static void ggml_compute_forward_gated_delta_net_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * V = dst->src[2];

    const int64_t n_heads = V->ne[1] * V->ne[3];
    const int64_t n_rows  = V->ne[0] * n_heads;

    const int nth = params->nth;
    const int ith = params->ith;

    // one chunk a thread with NUMA
    const int64_t dr = nth == 1 || ggml_is_numa() ? V->ne[0] * ((n_heads + nth - 1) / nth) :
        ggml_gated_delta_net_chunk_rows(V->ne[0], n_heads, nth);

    if (ith == 0) {
      ggml_threadpool_chunk_set(params->threadpool, nth);
    }

    ggml_barrier(params->threadpool);

    for (int64_t r0 = dr * ith; r0 < n_rows; r0 = dr * ggml_threadpool_chunk_add(params->threadpool, 1)) {
        ggml_compute_forward_gated_delta_net_one_chunk(params, dst, r0, MIN(r0 + dr, n_rows));
    }
}

// the types other than F32, by the plain rule
template <typename T>
static void ggml_compute_forward_gated_delta_net_one_chunk_t(
    const ggml_compute_params * params,
    ggml_tensor * dst,
    int64_t ir0,
    int64_t ir1) {

    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    const int64_t S_v      = src_v->ne[0];
    const int64_t H        = src_v->ne[1];
    const int64_t n_tokens = src_v->ne[2];
    const int64_t n_seqs   = src_v->ne[3];

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    GGML_ASSERT(src_g->ne[0] == 1 || src_g->ne[0] == S_v);
    GGML_ASSERT(src_beta->ne[0] == 1);

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t,  nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t,  nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(int64_t, neg, src_g, ne);
    GGML_TENSOR_LOCALS(size_t,  nbg, src_g, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const bool kda = (neg0 == S_v);

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int64_t K = ggml_get_op_params_i32(dst, 0);
    GGML_ASSERT(K >= 1);
    // per-seq stride in floats (seq s starts at state + s * seq_stride)
    const int64_t state_seq_stride = src_state->nb[3] / sizeof(float);

    // replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
    const ggml_tensor * src_pk    = dst->src[6];
    const ggml_tensor * src_pv    = dst->src[7];
    const ggml_tensor * src_pgb   = dst->src[8];
    const ggml_tensor * src_n_rep = dst->src[9];
    const int64_t n_pend = src_pk ? ggml_get_op_params_i32(dst, 1) : 0;
    const bool    keep   = src_pk && ggml_get_op_params_i32(dst, 2) != 0;

    // q, k and v rows that are not F32 are converted to F32 rows in the work buffer
    constexpr bool convert_qkv = !std::is_same_v<T, float>;

    const int64_t per_thread = S_v + (K > 1 || keep ? S_v * S_v : 0) + (convert_qkv ? 3 * S_v : 0);
    const int ith = params->ith;
    GGML_ASSERT(params->wsize >= (params->nth * per_thread + CACHE_LINE_SIZE_F32) * sizeof(float));

    float * delta       = (float *)params->wdata + ith * per_thread + CACHE_LINE_SIZE_F32;
    float * state_work  = K > 1 || keep ? (delta + S_v) : nullptr;
    float * qkv_rows    = convert_qkv ? (delta + S_v + (state_work ? S_v * S_v : 0)) : nullptr;

    // output layout: [attn_scores | new_states]
    // attn_scores: S_v * H * n_tokens * n_seqs    floats
    // new_states:  S_v * S_v * H * n_seqs * K     floats  (K snapshot slots; last min(n_tokens, K))
    const int64_t attn_score_elems    = S_v * H * n_tokens * n_seqs;
    const int64_t state_size_per_snap = S_v * S_v * H * n_seqs;
    float * attn_out_base  = (float *)dst->data;
    float * state_out_base = (float *)dst->data + attn_score_elems;

    // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
    // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.

    const float * state_in_base = (const float *)src_state->data;

  //const int64_t rq1 = nev1 / neq1;
  //const int64_t rk1 = nev1 / nek1;
    const int64_t rq3 = nev3 / neq3;
    const int64_t rk3 = nev3 / nek3;

    const float scale = 1.0f / sqrtf((float) S_v);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t iv1 = ir % H; // head_index
        const int64_t iv3 = ir / H; // sequence

        const int64_t iq1 = iv1 % neq1;
        const int64_t ik1 = iv1 % nek1;

        const int64_t iq3 = iv3 / rq3;
        const int64_t ik3 = iv3 / rk3;

        // For K=1, write directly to the single output slot to avoid an extra memcpy at the end.
        // For K>1, work in scratch and copy out per-token when the slot is in range.
        float * s_out = (K > 1 || keep)
            ? state_work
            : state_out_base + (iv3 * H + iv1) * S_v * S_v;

        // copy input state into the working buffer and operate in-place
        // state layout [S_v, S_v, H, n_seqs]: seq iv3 starts at iv3 * state_seq_stride.
        const float * s_in = state_in_base + iv3 * state_seq_stride + iv1 * S_v * S_v;
        memcpy(s_out, s_in, S_v * S_v * sizeof(float));

        if (src_pk) {
            const int64_t n_r = ((const int32_t *) src_n_rep->data)[iv3];
            GGML_ASSERT(n_r >= 0 && n_r <= n_pend);

            const char * pk  = (const char *) src_pk->data  + iv3*src_pk->nb[3]  + ik1*src_pk->nb[1];
            const char * pv  = (const char *) src_pv->data  + iv3*src_pv->nb[3]  + iv1*src_pv->nb[1];
            const char * pgb = (const char *) src_pgb->data + iv3*src_pgb->nb[3] + iv1*src_pgb->nb[1];

            for (int64_t t = 0; t < n_r; t++) {
                const float * k_d    = (const float *) (pk  + t*src_pk->nb[2]);
                const float * v_d    = (const float *) (pv  + t*src_pv->nb[2]);
                const float * g_d    = (const float *) (pgb + t*src_pgb->nb[2]);
                const float beta_val = *(const float *) (pgb + (n_pend + t)*src_pgb->nb[2]);

                if (kda) {
                    for (int64_t i = 0; i < S_v; ++i) {
                        delta[i] = expf(g_d[i]);
                    }
                    for (int64_t j = 0; j < S_v; ++j) {
                        ggml_vec_mul_f32(S_v, &s_out[j * S_v], &s_out[j * S_v], delta);
                    }
                } else {
                    ggml_vec_scale_f32(S_v * S_v, s_out, expf(g_d[0]));
                }

                for (int64_t j = 0; j < S_v; ++j) {
                    float sum = 0.0f;
                    ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, k_d, 0, 1);
                    delta[j] = (v_d[j] - sum) * beta_val;
                }

                for (int64_t j = 0; j < S_v; ++j) {
                    ggml_vec_mad_f32(S_v, &s_out[j * S_v], k_d, delta[j]);
                }
            }

            // the committed state, the new tokens go on in the scratch
            if (keep) {
                memcpy(state_out_base + (iv3 * H + iv1) * S_v * S_v, s_out, S_v * S_v * sizeof(float));
            }
        }

        // attn output pointer for first token of this (head, seq)
        float * attn_data = attn_out_base + (iv3 * n_tokens * H + iv1) * S_v;

        for (int64_t t = 0; t < n_tokens; t++) {
            const T * q_t = (const T *)((const char *)src_q->data + iq3 * nbq3 + t * nbq2 + iq1 * nbq1);
            const T * k_t = (const T *)((const char *)src_k->data + ik3 * nbk3 + t * nbk2 + ik1 * nbk1);
            const T * v_t = (const T *)((const char *)src_v->data + iv3 * nbv3 + t * nbv2 + iv1 * nbv1);

            const float * q_d;
            const float * k_d;
            const float * v_d;
            if constexpr (convert_qkv) {
                for (int64_t i = 0; i < S_v; ++i) {
                    qkv_rows[i]           = type_conversion_table<T>::to_f32(q_t[i]);
                    qkv_rows[S_v + i]     = type_conversion_table<T>::to_f32(k_t[i]);
                    qkv_rows[2 * S_v + i] = type_conversion_table<T>::to_f32(v_t[i]);
                }
                q_d = qkv_rows;
                k_d = qkv_rows + S_v;
                v_d = qkv_rows + 2 * S_v;
            } else {
                q_d = q_t;
                k_d = k_t;
                v_d = v_t;
            }

            const float beta_val = *(const float *)((const char *)src_beta->data + iv3 * nbb3 + t * nbb2 + iv1 * nbb1);
            const float * g_d    =  (const float *)((const char *)src_g->data    + iv3 * nbg3 + t * nbg2 + iv1 * nbg1);

            // state is stored transposed: s_out[j*S_v + i] = S[i][j]
            // so row j of s_out = column j of S (contiguous access)

            if (kda) {
                // precompute exp(g) into delta scratch (reused below)
                for (int64_t i = 0; i < S_v; ++i) {
                    delta[i] = expf(g_d[i]);
                }
                // S[i][:] *= exp(g[i]) => for each row j of M: M[j][i] *= exp(g[i])
                for (int64_t j = 0; j < S_v; ++j) {
                    ggml_vec_mul_f32(S_v, &s_out[j * S_v], &s_out[j * S_v], delta);
                }
            } else {
                ggml_vec_scale_f32(S_v * S_v, s_out, expf(g_d[0]));
            }

            // delta[j] = sum_i S[i][j] * k[i] = dot(row j of M, k)
            for (int64_t j = 0; j < S_v; ++j) {
                float sum = 0.0f;
                ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, k_d, 0, 1);
                delta[j] = (v_d[j] - sum) * beta_val;
            }

            // outer product: S[i][j] += k[i] * delta[j] => M[j][i] += delta[j] * k[i]
            for (int64_t j = 0; j < S_v; ++j) {
                ggml_vec_mad_f32(S_v, &s_out[j * S_v], k_d, delta[j]);
            }

            // attn_out[j] = sum_i S[i][j] * q[i] = dot(row j of M, q)
            for (int64_t j = 0; j < S_v; ++j) {
                float sum = 0.0f;
                ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, q_d, 0, 1);
                attn_data[j] = sum * scale;
            }

            attn_data += S_v * H; // advance to next token

            if (K > 1) {
                const int64_t target_slot = n_tokens - 1 - t;
                if (target_slot >= 0 && target_slot < K) {
                    float * curr_state_o = state_out_base + target_slot * state_size_per_snap +
                                     (iv3 * H + iv1) * S_v * S_v;
                    memcpy(curr_state_o, s_out, S_v * S_v * sizeof(float));
                }
            }
        }
    }
}

template <typename T>
static void ggml_compute_forward_gated_delta_net_t(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    ggml_tensor * V = dst->src[2];
    int64_t nr = V->ne[1] * V->ne[3];

    // disable for NUMA
    const bool disable_chunking = ggml_is_numa();

    int nth = params->nth;
    int ith = params->ith;

    // 4x chunks per thread
    int nth_scaled = nth * 4;
    int64_t chunk_size = (nr + nth_scaled - 1) / nth_scaled;
    int64_t nchunk     = (nr + chunk_size - 1) / chunk_size;

    if (nth == 1 || nchunk < nth || disable_chunking) {
      nchunk = nth;
    }

    if (ith == 0) {
      ggml_threadpool_chunk_set(params->threadpool, nth);
    }

    ggml_barrier(params->threadpool);

    const int64_t dr = (nr + nchunk - 1) / nchunk;

    int current_chunk = ith;

    while (current_chunk < nchunk) {
        const int64_t ir0 = dr * current_chunk;
        const int64_t ir1 = MIN(ir0 + dr, nr);

        ggml_compute_forward_gated_delta_net_one_chunk_t<T>(params, dst, ir0, ir1);
        current_chunk = ggml_threadpool_chunk_add(params->threadpool, 1);
    }
}

void ggml_compute_forward_gated_delta_net(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_gated_delta_net_f32(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_gated_delta_net_t<ggml_bf16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}


// ggml_compute_forward_dsv4_hc_comb

static void ggml_dsv4_hc_comb_norm_cols(float * comb, float eps) {
    constexpr int64_t hc = 4;

    for (int64_t idst = 0; idst < hc; ++idst) {
        float sum = eps;
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += comb[idst + hc*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            comb[idst + hc*isrc] *= inv_sum;
        }
    }
}

static void ggml_dsv4_hc_comb_norm_rows(float * comb, float eps) {
    constexpr int64_t hc = 4;

    for (int64_t isrc = 0; isrc < hc; ++isrc) {
        float sum = eps;
        for (int64_t idst = 0; idst < hc; ++idst) {
            sum += comb[idst + hc*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int64_t idst = 0; idst < hc; ++idst) {
            comb[idst + hc*isrc] *= inv_sum;
        }
    }
}

static void ggml_compute_forward_dsv4_hc_comb_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc = 4;
    constexpr int64_t comb_offset = 2*hc;
    constexpr int64_t hc_mix_dim = (2 + hc)*hc;

    const int64_t n_tokens = mixes->ne[1];

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == hc);
    GGML_ASSERT(dst->ne[1] == hc);
    GGML_ASSERT(dst->ne[2] == n_tokens);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);
    GGML_ASSERT(n_iter > 0);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t dr  = (n_tokens + nth - 1) / nth;
    const int64_t it0 = dr * ith;
    const int64_t it1 = MIN(it0 + dr, n_tokens);

    const float scale_comb = *(const float *) ((const char *) scale->data + 2*nbs0);

    for (int64_t it = it0; it < it1; ++it) {
        float comb[hc*hc];

        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            float max = -INFINITY;
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t idx = idst + hc*isrc;
                const float xv = *(const float *) ((const char *) mixes->data + (comb_offset + idx)*nbm0 + it*nbm1);
                const float bv = *(const float *) ((const char *) base->data  + (comb_offset + idx)*nbb0);
                const float v = xv * scale_comb + bv;
                comb[idx] = v;
                max = MAX(max, v);
            }

            float sum = 0.0f;
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t idx = idst + hc*isrc;
                const float v = expf(comb[idx] - max);
                comb[idx] = v;
                sum += v;
            }

            const float inv_sum = 1.0f / sum;
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t idx = idst + hc*isrc;
                comb[idx] = comb[idx] * inv_sum + eps;
            }
        }

        ggml_dsv4_hc_comb_norm_cols(comb, eps);
        for (int32_t i = 1; i < n_iter; ++i) {
            ggml_dsv4_hc_comb_norm_rows(comb, eps);
            ggml_dsv4_hc_comb_norm_cols(comb, eps);
        }

        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t idx = idst + hc*isrc;
                *(float *) ((char *) dst->data + idst*nbd0 + isrc*nbd1 + it*nbd2) = comb[idx];
            }
        }
    }
}

void ggml_compute_forward_dsv4_hc_comb(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_dsv4_hc_comb_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_concat_gather0

void ggml_compute_forward_concat_gather0(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * a    = dst->src[0];
    const ggml_tensor * b    = dst->src[1];
    const ggml_tensor * rows = dst->src[2];

    GGML_ASSERT(a->type == GGML_TYPE_F32);
    GGML_ASSERT(b->type == GGML_TYPE_F32);
    GGML_ASSERT(rows->type == GGML_TYPE_I32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const int64_t n_a = a->ne[0];
    const int64_t n_b = b->ne[0];
    const int64_t n_r = dst->ne[0];
    const int64_t n_t = dst->ne[1];

    GGML_ASSERT(rows->ne[0] == n_r);
    GGML_ASSERT(a->ne[1] == n_t && b->ne[1] == n_t);

    GGML_TENSOR_LOCALS(size_t, nba, a,   nb);
    GGML_TENSOR_LOCALS(size_t, nbb, b,   nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst, nb);

    const int ith = params->ith;
    const int nth = params->nth;

    // rows of the result per thread
    const int64_t dr  = (n_r + nth - 1) / nth;
    const int64_t ir0 = dr * ith;
    const int64_t ir1 = MIN(ir0 + dr, n_r);

    for (int64_t it = 0; it < n_t; ++it) {
        for (int64_t ir = ir0; ir < ir1; ++ir) {
            const int64_t p = *(const int32_t *) ((const char *) rows->data + ir*rows->nb[0]);
            GGML_ASSERT(p >= 0 && p < n_a + n_b);

            const float v = p < n_a ?
                *(const float *) ((const char *) a->data + p*nba0 + it*nba1) :
                *(const float *) ((const char *) b->data + (p - n_a)*nbb0 + it*nbb1);

            *(float *) ((char *) dst->data + ir*nbd0 + it*nbd1) = v;
        }
    }
}

// ggml_compute_forward_dsv4_hc_pre

// The sums of the hyper-connection ops are taken in stream order, one multiply-add a stream (sum = a*b + sum), by
// the rule stated in front of SSM_CONV: fused where the build has an instruction for it, the product rounded first
// where it has none.
// (DSV4_HC_POST without comb adds the residual to the rounded product x*post on every build.)

// elements of a row that are worked on at a time: their sums and products stay in L1
#define GGML_DSV4_HC_PIECE 256

// y[i] = x[i]*v, each product rounded to float. A function of its own: a compiler that saw these products next to
// the adds that follow them could make fused multiply-adds of the two.
static GGML_MADD_NOINLINE void ggml_dsv4_hc_mul(const int64_t n, float * GGML_RESTRICT y, const float * GGML_RESTRICT x, const float v) {
    for (int64_t i = 0; i < n; ++i) {
        y[i] = x[i]*v;
    }
}

#if !defined(GGML_MADD_VEC) && !defined(GGML_MADD_FMAF)
// y[i] = x[i]*w[i], each product rounded to float, in a function of its own as above
static GGML_MADD_NOINLINE void ggml_dsv4_hc_mul_vec(const int64_t n, float * GGML_RESTRICT y, const float * GGML_RESTRICT x, const float * GGML_RESTRICT w) {
    for (int64_t i = 0; i < n; ++i) {
        y[i] = x[i]*w[i];
    }
}
#endif

// n elements at a stride of nb bytes: in place when they are contiguous, else a copy in buf
static inline const float * ggml_dsv4_hc_row(const void * data, const size_t nb, const int64_t n, float * buf) {
    if (nb == sizeof(float)) {
        return (const float *) data;
    }
    for (int64_t i = 0; i < n; ++i) {
        buf[i] = *(const float *) ((const char *) data + i*nb);
    }
    return buf;
}

// sum[i] = x[i]*w[i] + sum[i] for n elements (at most GGML_DSV4_HC_PIECE); with w == NULL, sum[i] = x[i]*v + sum[i].
// One multiply-add an element, by the rule above.
static inline void ggml_dsv4_hc_madd(const int64_t n, float * sum, const float * x, const float * w, const float v) {
#if defined(GGML_MADD_VEC)
    const GGML_F32_VEC vv = GGML_F32_VEC_SET1(v);

    int64_t i = 0;
    for (; i + GGML_F32_EPR <= n; i += GGML_F32_EPR) {
        const GGML_F32_VEC vs = GGML_F32_VEC_LOAD(sum + i);
        const GGML_F32_VEC vx = GGML_F32_VEC_LOAD(x + i);
        const GGML_F32_VEC vw = w ? GGML_F32_VEC_LOAD(w + i) : vv;
        GGML_F32_VEC_STORE(sum + i, GGML_F32_VEC_FMA(vs, vx, vw));
    }
    // the last elements go through padded copies: every element sees the same vector operation
    if (i < n) {
        float ts[GGML_F32_EPR] = { 0.0f };
        float tx[GGML_F32_EPR] = { 0.0f };
        float tw[GGML_F32_EPR] = { 0.0f };
        for (int64_t l = 0; i + l < n; ++l) {
            ts[l] = sum[i + l];
            tx[l] = x[i + l];
            tw[l] = w ? w[i + l] : v;
        }
        GGML_F32_VEC_STORE(ts, GGML_F32_VEC_FMA(GGML_F32_VEC_LOAD(ts), GGML_F32_VEC_LOAD(tx), GGML_F32_VEC_LOAD(tw)));
        for (int64_t l = 0; i + l < n; ++l) {
            sum[i + l] = ts[l];
        }
    }
#elif defined(GGML_MADD_FMAF)
    if (w) {
        for (int64_t i = 0; i < n; ++i) {
            sum[i] = fmaf(x[i], w[i], sum[i]);
        }
    } else {
        for (int64_t i = 0; i < n; ++i) {
            sum[i] = fmaf(x[i], v, sum[i]);
        }
    }
#else
    float prod[GGML_DSV4_HC_PIECE];
    if (w) {
        ggml_dsv4_hc_mul_vec(n, prod, x, w);
    } else {
        ggml_dsv4_hc_mul(n, prod, x, v);
    }
    for (int64_t i = 0; i < n; ++i) {
        sum[i] += prod[i];
    }
#endif
}

static void ggml_compute_forward_dsv4_hc_pre_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    GGML_ASSERT(dst->ne[0] == n_embd);
    GGML_ASSERT(dst->ne[1] == n_tokens);
    if (gated) {
        GGML_ASSERT(weights->ne[0] == n_embd);
        GGML_ASSERT(weights->ne[1] == hc);
        GGML_ASSERT(weights->ne[2] == n_tokens);
    } else {
        GGML_ASSERT(weights->ne[0] == hc);
        GGML_ASSERT(weights->ne[1] == n_tokens);
    }

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_ASSERT(nbd0 == sizeof(float));

    const int64_t nr  = n_embd * n_tokens;
    const int64_t dr  = (nr + nth - 1) / nth;
    const int64_t ir0 = dr * ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    float sum [GGML_DSV4_HC_PIECE];
    float wbuf[GGML_DSV4_HC_PIECE];
    float xbuf[GGML_DSV4_HC_PIECE];
    float gbuf[GGML_DSV4_HC_PIECE];

    // The elements of this thread, in pieces of one token's row. An element is
    //     sum = 0; for every stream in order: sum = x*w + sum; dst = scale*sum
    // with w the stream's weight, or in the gated form the gate of the element.
    for (int64_t ir = ir0; ir < ir1; ) {
        const int64_t it = ir / n_embd;
        const int64_t i0 = ir - it*n_embd;
        const int64_t n  = MIN(MIN(n_embd - i0, ir1 - ir), (int64_t) GGML_DSV4_HC_PIECE);

        for (int64_t i = 0; i < n; ++i) {
            sum[i] = 0.0f;
        }
        for (int64_t ih = 0; ih < hc; ++ih) {
            const float * xr = ggml_dsv4_hc_row((const char *) x->data + i0*nbx0 + ih*nbx1 + it*nbx2, nbx0, n, xbuf);
            if (gated) {
                const float * gr = ggml_dsv4_hc_row((const char *) weights->data + i0*nbw0 + ih*nbw1 + it*nbw2, nbw0, n, gbuf);
                ggml_vec_sigmoid_f32((int) n, wbuf, gr);
                ggml_dsv4_hc_madd(n, sum, xr, wbuf, 0.0f);
            } else {
                const float wv = *(const float *) ((const char *) weights->data + ih*nbw0 + it*nbw1);
                ggml_dsv4_hc_madd(n, sum, xr, NULL, wv);
            }
        }

        float * d = (float *) ((char *) dst->data + i0*nbd0 + it*nbd1);
        for (int64_t i = 0; i < n; ++i) {
            d[i] = scale * sum[i];
        }

        ir += n;
    }
}

// the types other than F32, by the plain rule
template <typename T>
static void ggml_compute_forward_dsv4_hc_pre_t(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(weights->type == dst->type);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    GGML_ASSERT(dst->ne[0] == n_embd);
    GGML_ASSERT(dst->ne[1] == n_tokens);
    if (gated) {
        GGML_ASSERT(weights->ne[0] == n_embd);
        GGML_ASSERT(weights->ne[1] == hc);
        GGML_ASSERT(weights->ne[2] == n_tokens);
    } else {
        GGML_ASSERT(weights->ne[0] == hc);
        GGML_ASSERT(weights->ne[1] == n_tokens);
    }

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nr  = n_embd * n_tokens;
    const int64_t dr  = (nr + nth - 1) / nth;
    const int64_t ir0 = dr * ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i0 = ir % n_embd;
        const int64_t it = ir / n_embd;

        float sum = 0.0f;
        for (int64_t ih = 0; ih < hc; ++ih) {
            const float xv = type_conversion_table<T>::to_f32(*(const T *) ((const char *) x->data + i0*nbx0 + ih*nbx1 + it*nbx2));
            float wv;
            if (gated) {
                const float gv = type_conversion_table<T>::to_f32(*(const T *) ((const char *) weights->data + i0*nbw0 + ih*nbw1 + it*nbw2));
                wv = 1.0f / (1.0f + expf(-gv));
            } else {
                wv = type_conversion_table<T>::to_f32(*(const T *) ((const char *) weights->data + ih*nbw0 + it*nbw1));
            }
            sum += xv * wv;
        }

        *(T *) ((char *) dst->data + i0*nbd0 + it*nbd1) = type_conversion_table<T>::from_f32(scale * sum);
    }
}

void ggml_compute_forward_dsv4_hc_pre(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_dsv4_hc_pre_f32(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_dsv4_hc_pre_t<ggml_bf16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_dsv4_hc_post

static void ggml_compute_forward_dsv4_hc_post_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * post     = dst->src[2];
    const ggml_tensor * comb     = dst->src[3];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(residual->type == GGML_TYPE_F32);
    GGML_ASSERT(post->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    GGML_ASSERT(dst->ne[0] == n_embd);
    GGML_ASSERT(dst->ne[1] == hc);
    GGML_ASSERT(dst->ne[2] == n_tokens);
    GGML_ASSERT(residual->ne[0] == n_embd);
    GGML_ASSERT(residual->ne[2] == n_tokens);
    GGML_ASSERT(post->ne[0] == hc);
    GGML_ASSERT(post->ne[1] == n_tokens);

    // comb == NULL: identity mixing, each stream keeps its own residual
    size_t nbc0 = 0;
    size_t nbc1 = 0;
    size_t nbc2 = 0;
    if (comb) {
        GGML_ASSERT(comb->type == GGML_TYPE_F32);
        GGML_ASSERT(comb->ne[0] == hc);
        GGML_ASSERT(comb->ne[1] == hc);
        GGML_ASSERT(comb->ne[2] == n_tokens);
        nbc0 = comb->nb[0];
        nbc1 = comb->nb[1];
        nbc2 = comb->nb[2];
    }

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nr  = n_embd * hc * n_tokens;
    const int64_t dr  = (nr + nth - 1) / nth;
    const int64_t ir0 = dr * ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    GGML_ASSERT(nbd0 == sizeof(float));

    float prod[GGML_DSV4_HC_PIECE];
    float xbuf[GGML_DSV4_HC_PIECE];
    float rbuf[GGML_DSV4_HC_PIECE];

    // The elements of this thread, in pieces of one (stream, token) row. An element of stream d is
    //     sum = x*post[d]; for every source stream s in order: sum = residual[s]*comb[d][s] + sum
    // The first product is rounded to float, the others are multiply-adds by the rule of these ops.
    // Identity mixing (no comb) is dst = x*post[d] + residual[d], the product rounded before the add on every
    // build: the element loop this replaces gave that with every compiler it was checked with (GCC 8.3, 9.3, 11.4
    // and 13.3 and clang 16 for x86-64, with and without FMA, and GCC 13.3 for aarch64).
    for (int64_t ir = ir0; ir < ir1; ) {
        const int64_t irow = ir / n_embd;
        const int64_t i0   = ir - irow*n_embd;
        const int64_t n    = MIN(MIN(n_embd - i0, ir1 - ir), (int64_t) GGML_DSV4_HC_PIECE);
        const int64_t idst = irow % hc;
        const int64_t it   = irow / hc;

        const float * xr = ggml_dsv4_hc_row((const char *) x->data + i0*nbx0 + it*nbx1, nbx0, n, xbuf);
        const float   pv = *(const float *) ((const char *) post->data + idst*nbp0 + it*nbp1);
        float       * d  = (float *) ((char *) dst->data + i0*nbd0 + idst*nbd1 + it*nbd2);

        if (comb) {
            // the sums are formed in the output (which is never a source: the op is not run in place)
            ggml_dsv4_hc_mul(n, d, xr, pv);
            for (int64_t isrc = 0; isrc < hc; ++isrc) {
                const float * rr = ggml_dsv4_hc_row((const char *) residual->data + i0*nbr0 + isrc*nbr1 + it*nbr2, nbr0, n, rbuf);
                const float   cv = *(const float *) ((const char *) comb->data + idst*nbc0 + isrc*nbc1 + it*nbc2);
                ggml_dsv4_hc_madd(n, d, rr, NULL, cv);
            }
        } else {
            const float * rr = ggml_dsv4_hc_row((const char *) residual->data + i0*nbr0 + idst*nbr1 + it*nbr2, nbr0, n, rbuf);
            ggml_dsv4_hc_mul(n, prod, xr, pv);
            for (int64_t i = 0; i < n; ++i) {
                d[i] = prod[i] + rr[i];
            }
        }

        ir += n;
    }
}

// the types other than F32, by the plain rule
template <typename T>
static void ggml_compute_forward_dsv4_hc_post_t(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * post     = dst->src[2];
    const ggml_tensor * comb     = dst->src[3];

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(residual->type == dst->type);
    GGML_ASSERT(post->type == dst->type);

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    GGML_ASSERT(dst->ne[0] == n_embd);
    GGML_ASSERT(dst->ne[1] == hc);
    GGML_ASSERT(dst->ne[2] == n_tokens);
    GGML_ASSERT(residual->ne[0] == n_embd);
    GGML_ASSERT(residual->ne[2] == n_tokens);
    GGML_ASSERT(post->ne[0] == hc);
    GGML_ASSERT(post->ne[1] == n_tokens);

    // comb == NULL: identity mixing, each stream keeps its own residual
    size_t nbc0 = 0;
    size_t nbc1 = 0;
    size_t nbc2 = 0;
    if (comb) {
        GGML_ASSERT(comb->type == dst->type);
        GGML_ASSERT(comb->ne[0] == hc);
        GGML_ASSERT(comb->ne[1] == hc);
        GGML_ASSERT(comb->ne[2] == n_tokens);
        nbc0 = comb->nb[0];
        nbc1 = comb->nb[1];
        nbc2 = comb->nb[2];
    }

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nr  = n_embd * hc * n_tokens;
    const int64_t dr  = (nr + nth - 1) / nth;
    const int64_t ir0 = dr * ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i0     = ir % n_embd;
        const int64_t idst   = (ir / n_embd) % hc;
        const int64_t it     = ir / (n_embd * hc);

        const float xv = type_conversion_table<T>::to_f32(*(const T *) ((const char *) x->data    + i0*nbx0 + it*nbx1));
        const float pv = type_conversion_table<T>::to_f32(*(const T *) ((const char *) post->data + idst*nbp0 + it*nbp1));

        float sum = xv * pv;
        if (comb) {
            for (int64_t isrc = 0; isrc < hc; ++isrc) {
                const float rv = type_conversion_table<T>::to_f32(*(const T *) ((const char *) residual->data + i0*nbr0 + isrc*nbr1 + it*nbr2));
                const float cv = type_conversion_table<T>::to_f32(*(const T *) ((const char *) comb->data     + idst*nbc0 + isrc*nbc1 + it*nbc2));
                sum += rv * cv;
            }
        } else {
            sum += type_conversion_table<T>::to_f32(*(const T *) ((const char *) residual->data + i0*nbr0 + idst*nbr1 + it*nbr2));
        }

        *(T *) ((char *) dst->data + i0*nbd0 + idst*nbd1 + it*nbd2) = type_conversion_table<T>::from_f32(sum);
    }
}

void ggml_compute_forward_dsv4_hc_post(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_dsv4_hc_post_f32(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_dsv4_hc_post_t<ggml_bf16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_vec_expert_sum_f32

// a product as it is, rounded: the compiler may join it with the add that follows it in a fused multiply-add
// (clang does not define __GNUC__ in a build for Windows with Microsoft's headers)
#if defined(GGML_MADD_VEC) && (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
#define GGML_F32_VEC_ROUNDED(v) __asm__("" : "+v"(v))
#elif defined(GGML_MADD_VEC) && (defined(__GNUC__) || defined(__clang__)) && defined(__aarch64__)
#define GGML_F32_VEC_ROUNDED(v) __asm__("" : "+w"(v))
#endif

// y = x[0]*w[0] + x[1]*w[1] + ...: n_exp rows of n floats, xb bytes apart, with a weight each, wb bytes apart. Each product is
// rounded, then added in the rows' order.
void ggml_vec_expert_sum_f32(
        const int64_t n, const int64_t n_exp, float * GGML_RESTRICT y, const char * x, const size_t xb, const char * w, const size_t wb) {
    int64_t i = 0;
#if defined(GGML_F32_VEC_ROUNDED)
    for (; i + 4*GGML_F32_EPR <= n; i += 4*GGML_F32_EPR) {
        GGML_F32_VEC sum[4] = { GGML_F32_VEC_ZERO, GGML_F32_VEC_ZERO, GGML_F32_VEC_ZERO, GGML_F32_VEC_ZERO };
        for (int64_t e = 0; e < n_exp; ++e) {
            const float *      xe = (const float *) (x + e*xb) + i;
            const GGML_F32_VEC we = GGML_F32_VEC_SET1(*(const float *) (w + e*wb));
            for (int k = 0; k < 4; ++k) {
                GGML_F32_VEC prod = GGML_F32_VEC_MUL(GGML_F32_VEC_LOAD(xe + k*GGML_F32_EPR), we);
                GGML_F32_VEC_ROUNDED(prod);
                sum[k] = e == 0 ? prod : GGML_F32_VEC_ADD(sum[k], prod);
            }
        }
        for (int k = 0; k < 4; ++k) {
            GGML_F32_VEC_STORE(y + i + k*GGML_F32_EPR, sum[k]);
        }
    }
#endif
    // the rest of the row, or all of it: the products by a function of its own
    float prod[GGML_DSV4_HC_PIECE];
    for (; i < n; i += GGML_DSV4_HC_PIECE) {
        const int64_t m = std::min<int64_t>(GGML_DSV4_HC_PIECE, n - i);
        ggml_dsv4_hc_mul(m, y + i, (const float *) x + i, *(const float *) w);
        for (int64_t e = 1; e < n_exp; ++e) {
            ggml_dsv4_hc_mul(m, prod, (const float *) (x + e*xb) + i, *(const float *) (w + e*wb));
            ggml_vec_acc_f32(m, y + i, prod);
        }
    }
}

// ggml_compute_forward_top_k_mask

void ggml_compute_forward_top_k_mask(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * top_k  = dst->src[1];
    const ggml_tensor * score  = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];

    GGML_ASSERT(dst->type == mask->type);
    GGML_ASSERT(dst->nb[0] == ggml_type_size(dst->type));

    const int64_t n_kv    = mask->ne[0];
    const int64_t ne1     = dst->ne[1];
    const int64_t ne2     = dst->ne[2];
    const int64_t n_rows  = ggml_nrows(dst);
    const int64_t n_top   = top_k->ne[0];
    const int64_t n_blk   = blocks ? blocks->ne[0] : 1;
    const int64_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_extra = extra ? extra->ne[0] : 0;

    const size_t ts = ggml_type_size(dst->type);

    const int ith = params->ith;
    const int nth = params->nth;

    for (int64_t ir = ith; ir < n_rows; ir += nth) {
        const int64_t i1 = ir % ne1;
        const int64_t i2 = (ir / ne1) % ne2;
        const int64_t i3 = ir / (ne1*ne2);

        const char * mask_row = (const char *) mask->data
            + (i1 % mask->ne[1])*mask->nb[1] + (i2 % mask->ne[2])*mask->nb[2] + (i3 % mask->ne[3])*mask->nb[3];
        char * dst_row = (char *) dst->data + i1*dst->nb[1] + i2*dst->nb[2] + i3*dst->nb[3];

        if (dst->type == GGML_TYPE_F16) {
            const ggml_fp16_t ninf = GGML_CPU_FP32_TO_FP16(-INFINITY);
            for (int64_t c = 0; c < n_kv; ++c) {
                ((ggml_fp16_t *) dst_row)[c] = ninf;
            }
        } else {
            for (int64_t c = 0; c < n_kv; ++c) {
                ((float *) dst_row)[c] = -INFINITY;
            }
        }

        auto keep = [&](int32_t c) {
            if (c >= 0 && c < n_kv) {
                memcpy(dst_row + c*ts, mask_row + c*ts, ts);
            }
        };

        const char * top_k_row = (const char *) top_k->data + i1*top_k->nb[1] + i2*top_k->nb[2] + i3*top_k->nb[3];

        for (int64_t j = 0; j < n_top; ++j) {
            const int32_t p = *(const int32_t *) (top_k_row + j*top_k->nb[0]);
            if (p < 0 || p >= n_pick) {
                continue;
            }
            if (score) {
                const float s = *(const float *) ((const char *) score->data
                    + p*score->nb[0] + i1*score->nb[1] + i2*score->nb[2] + i3*score->nb[3]);
                if (!(s > -INFINITY)) {
                    continue;
                }
            }
            if (!blocks) {
                keep(p);
                continue;
            }
            for (int64_t k = 0; k < n_blk; ++k) {
                keep(*(const int32_t *) ((const char *) blocks->data + k*blocks->nb[0] + p*blocks->nb[1]));
            }
        }

        if (extra) {
            const char * extra_row = (const char *) extra->data + i1*extra->nb[1] + i2*extra->nb[2] + i3*extra->nb[3];
            for (int64_t j = 0; j < n_extra; ++j) {
                keep(*(const int32_t *) (extra_row + j*extra->nb[0]));
            }
        }
    }
}

// ggml_compute_forward_top_k_rows

// one list per group of n_group rows: the picks live in any row of the group, then the extra cells of each row
// the rows past ne1 that complete the last group have no picks and no extra cells
static void ggml_compute_forward_top_k_rows_grouped(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    const int64_t n_kv    = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int64_t n_group = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1);
    const int64_t n_res   = dst->ne[0];
    const int64_t n_top   = top_k->ne[0];
    const int64_t ne1     = top_k->ne[1];
    const int64_t ne2     = top_k->ne[2];
    const int64_t ne3     = top_k->ne[3];
    const int64_t n_grp1  = (ne1 + n_group - 1)/n_group;
    const int64_t n_blk   = blocks ? blocks->ne[0] : 1;
    const int64_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_extra = extra ? extra->ne[0] : 0;
    const bool    is_list = dst->type == GGML_TYPE_I32;

    // bit j: the pick is live in row j of the group
    std::vector<uint32_t> rows_of(n_pick);

    auto store = [&](int64_t i1, int64_t i2, int64_t i3, int64_t e, int32_t c, bool keep) {
        char * dst_row = (char *) dst->data + i1*dst->nb[1] + i2*dst->nb[2] + i3*dst->nb[3];
        switch (dst->type) {
            case GGML_TYPE_I32: ((int32_t     *) dst_row)[e] = c; break;
            case GGML_TYPE_F16: ((ggml_fp16_t *) dst_row)[e] = GGML_CPU_FP32_TO_FP16(keep ? 0.0f : -INFINITY); break;
            case GGML_TYPE_F32: ((float       *) dst_row)[e] = keep ? 0.0f : -INFINITY; break;
            default: GGML_ABORT("unsupported type");
        }
    };

    const int64_t n_groups = n_grp1*ne2*ne3;
    for (int64_t ig = params->ith; ig < n_groups; ig += params->nth) {
        const int64_t g  = ig % n_grp1;
        const int64_t i2 = (ig / n_grp1) % ne2;
        const int64_t i3 = ig / (n_grp1*ne2);

        std::fill(rows_of.begin(), rows_of.end(), 0);
        for (int64_t j = 0; j < n_group && g*n_group + j < ne1; ++j) {
            const int64_t i1 = g*n_group + j;
            const char * top_k_row = (const char *) top_k->data + i1*top_k->nb[1] + i2*top_k->nb[2] + i3*top_k->nb[3];
            for (int64_t k = 0; k < n_top; ++k) {
                const int32_t p = *(const int32_t *) (top_k_row + k*top_k->nb[0]);
                if (p < 0 || p >= n_pick) {
                    continue;
                }
                if (score) {
                    const float s = *(const float *) ((const char *) score->data
                        + p*score->nb[0] + i1*score->nb[1] + i2*score->nb[2] + i3*score->nb[3]);
                    if (!(s > -INFINITY)) {
                        continue;
                    }
                }
                rows_of[p] |= 1u << j;
            }
        }

        // the list stores the cell once, the mask stores each row's visibility of it
        auto emit = [&](int64_t e, int32_t c, uint32_t rows) {
            c = c >= 0 && c < n_kv ? c : -1;
            if (is_list) {
                store(g, i2, i3, e, c, false);
                return;
            }
            for (int64_t j = 0; j < n_group; ++j) {
                store(g*n_group + j, i2, i3, e, c, c >= 0 && ((rows >> j) & 1));
            }
        };

        int64_t e = 0;
        for (int64_t p = 0; p < n_pick; ++p) {
            if (rows_of[p] == 0) {
                continue;
            }
            for (int64_t i = 0; i < n_blk; ++i) {
                const int32_t c = blocks ? *(const int32_t *) ((const char *) blocks->data + i*blocks->nb[0] + p*blocks->nb[1]) : (int32_t) p;
                emit(e++, c, rows_of[p]);
            }
        }
        for (int64_t j = 0; j < n_group; ++j) {
            const int64_t i1 = g*n_group + j;
            for (int64_t i = 0; i < n_extra; ++i) {
                const int32_t c = i1 < ne1 ? *(const int32_t *) ((const char *) extra->data
                    + i*extra->nb[0] + i1*extra->nb[1] + i2*extra->nb[2] + i3*extra->nb[3]) : -1;
                emit(e++, c, 1u << j);
            }
        }
        GGML_ASSERT(e <= n_res);
        for (; e < n_res; ++e) {
            emit(e, -1, 0);
        }
    }
}

static void ggml_compute_forward_top_k_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    GGML_ASSERT(dst->nb[0] == ggml_type_size(dst->type));

    if (ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1) > 1) {
        ggml_compute_forward_top_k_rows_grouped(params, dst);
        return;
    }

    const int64_t n_kv    = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int64_t n_res   = dst->ne[0];
    const int64_t ne1     = dst->ne[1];
    const int64_t ne2     = dst->ne[2];
    const int64_t n_rows  = ggml_nrows(dst);
    const int64_t n_top   = top_k->ne[0];
    const int64_t n_blk   = blocks ? blocks->ne[0] : 1;
    const int64_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_extra = extra ? extra->ne[0] : 0;

    const int ith = params->ith;
    const int nth = params->nth;

    // the picks are listed in pick order, as in the grouped path: the order of top_k is unspecified
    std::vector<int32_t> picks(n_top);

    for (int64_t ir = ith; ir < n_rows; ir += nth) {
        const int64_t i1 = ir % ne1;
        const int64_t i2 = (ir / ne1) % ne2;
        const int64_t i3 = ir / (ne1*ne2);

        char * dst_row = (char *) dst->data + i1*dst->nb[1] + i2*dst->nb[2] + i3*dst->nb[3];

        const char * top_k_row = (const char *) top_k->data + i1*top_k->nb[1] + i2*top_k->nb[2] + i3*top_k->nb[3];
        for (int64_t k = 0; k < n_top; ++k) {
            picks[k] = *(const int32_t *) (top_k_row + k*top_k->nb[0]);
        }
        std::sort(picks.begin(), picks.end());
        const char * extra_row = extra ? (const char *) extra->data + i1*extra->nb[1] + i2*extra->nb[2] + i3*extra->nb[3] : nullptr;

        for (int64_t e = 0; e < n_res; ++e) {
            int32_t c = -1;
            if (e < n_top*n_blk) {
                const int32_t p = picks[e / n_blk];
                bool live = p >= 0 && p < n_pick;
                if (live && score) {
                    const float s = *(const float *) ((const char *) score->data
                        + p*score->nb[0] + i1*score->nb[1] + i2*score->nb[2] + i3*score->nb[3]);
                    live = s > -INFINITY;
                }
                if (live) {
                    c = blocks ? *(const int32_t *) ((const char *) blocks->data + (e % n_blk)*blocks->nb[0] + p*blocks->nb[1]) : p;
                }
            } else if (e < n_top*n_blk + n_extra) {
                c = *(const int32_t *) (extra_row + (e - n_top*n_blk)*extra->nb[0]);
            }
            if (c < 0 || c >= n_kv) {
                c = -1;
            }

            switch (dst->type) {
                case GGML_TYPE_I32: ((int32_t     *) dst_row)[e] = c; break;
                case GGML_TYPE_F16: ((ggml_fp16_t *) dst_row)[e] = GGML_CPU_FP32_TO_FP16(c >= 0 ? 0.0f : -INFINITY); break;
                case GGML_TYPE_F32: ((float       *) dst_row)[e] = c >= 0 ? 0.0f : -INFINITY; break;
                default: GGML_ABORT("unsupported type");
            }
        }
    }
}

// ggml_compute_forward_rwkv_wkv7

static void ggml_compute_forward_rwkv_wkv7_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const int64_t T = dst->src[1]->ne[2];
    const int64_t C = dst->ne[0];
    const int64_t HEADS = dst->src[1]->ne[1];
    const int64_t n_seqs = dst->src[6]->ne[1];
    const int64_t head_size = C / HEADS;

    float * dst_data = (float *) dst->data;
    float * state = ((float *) dst->data) + C * T;

    const int ith = params->ith;
    const int nth = params->nth;

    const int h_start =  (HEADS * (ith    )) / nth;
    const int h_end   = ((HEADS * (ith + 1)) / nth < HEADS) ?
                         (HEADS * (ith + 1)) / nth : HEADS;

    float * r = (float *) dst->src[0]->data;
    float * w = (float *) dst->src[1]->data;
    float * k = (float *) dst->src[2]->data;
    float * v = (float *) dst->src[3]->data;
    float * a = (float *) dst->src[4]->data;
    float * b = (float *) dst->src[5]->data;

    int64_t t_stride = HEADS * head_size; // Same to C

    int64_t h_stride = C / HEADS;
    GGML_ASSERT(C % HEADS == 0); // C must be divisible by HEADS
    int64_t h_stride_2d = head_size * head_size;

    #if defined(GGML_SIMD)
        #if defined(__ARM_FEATURE_SVE) || defined(__riscv_v)
            // scalar Route to scalar implementation       //TODO: Write SVE code and RVV code
            for (int64_t t = 0; t < T; t++) {
                int64_t t_offset = t * t_stride;
                int64_t state_offset = head_size * C * (t / (T / n_seqs));
                float * state_cur = state + state_offset;
                float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[6]->data + state_offset;

                for (int64_t h = h_start; h < h_end; h++) {
                    int64_t h_offset = h * h_stride;
                    int64_t t_h_offset = t_offset + h_offset;
                    int64_t h_2d_offset = h * h_stride_2d;

                    for (int64_t i = 0; i < head_size; i++) {
                        int64_t t_h_i_offset = t_h_offset + i;
                        int64_t h_2d_i_offset = h_2d_offset + i * h_stride;

                        float v_val = v[t_h_i_offset];

                        float sa = 0, result = 0;
                        for (int64_t j = 0; j < head_size; j++) {
                            sa += a[t_h_offset + j] * state_prev[h_2d_i_offset + j];
                        }

                        for (int64_t j = 0; j < head_size; j++) {
                            int64_t t_h_j_offset = t_h_offset + j;
                            int64_t h_2d_i_j_offset = h_2d_i_offset + j;

                            float r_val = r[t_h_j_offset];
                            float w_val = w[t_h_j_offset];
                            float k_val = k[t_h_j_offset];
                            float b_val = b[t_h_j_offset];
                            float kv_val = v_val * k_val;
                            float prev_state_val = state_prev[h_2d_i_j_offset];
                            state_cur[h_2d_i_j_offset] = prev_state_val * w_val + kv_val + sa * b_val;
                            result += state_cur[h_2d_i_j_offset] * r_val;
                        }
                        dst_data[t_h_i_offset] = result;
                    }
                }
            }
        #else
            for (int64_t t = 0; t < T; t++) {
                int64_t t_offset = t * t_stride;
                int64_t state_offset = head_size * C * (t / (T / n_seqs));
                float * state_cur = state + state_offset;
                float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[6]->data + state_offset;

                for (int64_t h = h_start; h < h_end; h++) {
                    int64_t h_offset = h * h_stride;
                    int64_t t_h_offset = t_offset + h_offset;
                    int64_t h_2d_offset = h * h_stride_2d;

                    for (int64_t ii = 0; ii < head_size; ii++) {
                        int64_t t_h_i_offset = t_h_offset + ii;
                        int64_t h_2d_i_offset = h_2d_offset + ii * h_stride;

                        GGML_F32_VEC v_vec = GGML_F32_VEC_SET1(v[t_h_i_offset]);

                        float sa = 0;
                        {
                            GGML_F32_VEC sum[GGML_F32_ARR] = { GGML_F32_VEC_ZERO };
                            GGML_F32_VEC ax[GGML_F32_ARR];
                            GGML_F32_VEC ay[GGML_F32_ARR];
                            for (int64_t j = 0; j < head_size; j += GGML_F32_STEP) {
                                for (int64_t kk = 0; kk < GGML_F32_ARR; kk++) {
                                    ax[kk] = GGML_F32_VEC_LOAD(&a[t_h_offset + j + kk * GGML_F32_EPR]);
                                    ay[kk] = GGML_F32_VEC_LOAD(&state_prev[h_2d_i_offset + j + kk * GGML_F32_EPR]);
                                    sum[kk] = GGML_F32_VEC_FMA(sum[kk], ax[kk], ay[kk]);
                                }
                            }
                            GGML_F32_VEC_REDUCE(sa, sum);
                        }

                        GGML_F32_VEC sa_vec = GGML_F32_VEC_SET1(sa);

                        int64_t j = 0;
                        GGML_F32_VEC result_vec[GGML_F32_ARR] = { GGML_F32_VEC_ZERO };
                        for (; j < head_size; j += GGML_F32_STEP) {
                            for (int64_t kk = 0; kk < GGML_F32_ARR; kk++) {
                                int64_t t_h_j_offset = t_h_offset + j + kk * GGML_F32_EPR;
                                int64_t h_2d_i_j_offset = h_2d_i_offset + j + kk * GGML_F32_EPR;

                                GGML_F32_VEC r_vec = GGML_F32_VEC_LOAD(&r[t_h_j_offset]);
                                GGML_F32_VEC w_vec = GGML_F32_VEC_LOAD(&w[t_h_j_offset]);
                                GGML_F32_VEC k_vec = GGML_F32_VEC_LOAD(&k[t_h_j_offset]);
                                GGML_F32_VEC b_vec = GGML_F32_VEC_LOAD(&b[t_h_j_offset]);

                                k_vec = GGML_F32_VEC_MUL(v_vec, k_vec);

                                GGML_F32_VEC state_vec = GGML_F32_VEC_LOAD(&state_prev[h_2d_i_j_offset]);
                                // kv + s * decay + sa * b
                                state_vec = GGML_F32_VEC_FMA(k_vec, state_vec, w_vec);
                                state_vec = GGML_F32_VEC_FMA(state_vec, sa_vec, b_vec);
                                GGML_F32_VEC_STORE(&state_cur[h_2d_i_j_offset], state_vec);

                                result_vec[kk] = GGML_F32_VEC_FMA(result_vec[kk], state_vec, r_vec);
                            }
                        }
                        GGML_F32_VEC_REDUCE(dst_data[t_h_i_offset], result_vec);

                        // There shouldn't be left-overs though.
                        for (; j < head_size; j++) {
                            int64_t t_h_j_offset = t_h_offset + j;
                            int64_t h_2d_i_j_offset = h_2d_i_offset + j;

                            float r_val = r[t_h_j_offset];
                            float w_val = w[t_h_j_offset];
                            float k_val = k[t_h_j_offset];
                            float b_val = b[t_h_j_offset];
                            float kv_val = v[t_h_i_offset] * k_val;

                            float prev_state_val = state_prev[h_2d_i_j_offset];
                            state_cur[h_2d_i_j_offset] = prev_state_val * w_val + kv_val + sa * b_val;
                            dst_data[t_h_i_offset] += state_cur[h_2d_i_j_offset] * r_val;
                        }
                    }
                }
            }
        #endif
    #else
        for (int64_t t = 0; t < T; t++) {
            int64_t t_offset = t * t_stride;
            int64_t state_offset = head_size * C * (t / (T / n_seqs));
            float * state_cur = state + state_offset;
            float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[6]->data + state_offset;

            for (int64_t h = h_start; h < h_end; h++) {
                int64_t h_offset = h * h_stride;
                int64_t t_h_offset = t_offset + h_offset;
                int64_t h_2d_offset = h * h_stride_2d;

                for (int64_t i = 0; i < head_size; i++) {
                    int64_t t_h_i_offset = t_h_offset + i;
                    int64_t h_2d_i_offset = h_2d_offset + i * h_stride;

                    float v_val = v[t_h_i_offset];

                    float sa = 0, result = 0;
                    for (int64_t j = 0; j < head_size; j++) {
                        sa += a[t_h_offset + j] * state_prev[h_2d_i_offset + j];
                    }

                    for (int64_t j = 0; j < head_size; j++) {
                        int64_t t_h_j_offset = t_h_offset + j;
                        int64_t h_2d_i_j_offset = h_2d_i_offset + j;

                        float r_val = r[t_h_j_offset];
                        float w_val = w[t_h_j_offset];
                        float k_val = k[t_h_j_offset];
                        float b_val = b[t_h_j_offset];
                        float kv_val = v_val * k_val;
                        float prev_state_val = state_prev[h_2d_i_j_offset];
                        state_cur[h_2d_i_j_offset] = prev_state_val * w_val + kv_val + sa * b_val;
                        result += state_cur[h_2d_i_j_offset] * r_val;
                    }
                    dst_data[t_h_i_offset] = result;
                }
            }
        }
    #endif
}


void ggml_compute_forward_rwkv_wkv7(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rwkv_wkv7_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_map_custom1

void ggml_compute_forward_map_custom1(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * a = dst->src[0];

    struct ggml_map_custom1_op_params p;
    memcpy(&p, dst->op_params, sizeof(p));

    p.fun(dst, a, params->ith, params->nth, p.userdata);
}

// ggml_compute_forward_map_custom2

void ggml_compute_forward_map_custom2(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * a = dst->src[0];
    const ggml_tensor * b = dst->src[1];

    struct ggml_map_custom2_op_params p;
    memcpy(&p, dst->op_params, sizeof(p));

    p.fun(dst, a, b, params->ith, params->nth, p.userdata);
}

// ggml_compute_forward_map_custom3

void ggml_compute_forward_map_custom3(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * a = dst->src[0];
    const ggml_tensor * b = dst->src[1];
    const ggml_tensor * c = dst->src[2];

    struct ggml_map_custom3_op_params p;
    memcpy(&p, dst->op_params, sizeof(p));

    p.fun(dst, a, b, c, params->ith, params->nth, p.userdata);
}

// internal ops (custom ops without a function, see ggml_custom_4d)

// dst = a*x + y
static void ggml_compute_forward_internal_saxpy(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * y = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_are_same_shape(x, dst) && ggml_are_same_shape(y, dst));
    GGML_ASSERT(ggml_is_contiguous(x) && ggml_is_contiguous(y) && ggml_is_contiguous(dst));

    const float a = ggml_get_op_params_f32(dst, GGML_INTERNAL_OP_PARAMS);

    const float * x_d   = (const float *) x->data;
    const float * y_d   = (const float *) y->data;
    float       * dst_d = (float *) dst->data;

    const int64_t n  = ggml_nelements(dst);
    const int64_t i0 = n*params->ith/params->nth;
    const int64_t i1 = n*(params->ith + 1)/params->nth;

    for (int64_t i = i0; i < i1; i++) {
        dst_d[i] = a*x_d[i] + y_d[i];
    }
}

typedef void (*ggml_internal_op_fun)(const ggml_compute_params * params, ggml_tensor * dst);

static const struct {
    const char         * id;
    ggml_internal_op_fun fun;
} ggml_internal_ops[] = {
    { "ggml_internal_saxpy",      ggml_compute_forward_internal_saxpy },
    { "ggml_internal_top_k_rows", ggml_compute_forward_top_k_rows     },
};

static ggml_internal_op_fun ggml_internal_op_find(const char * id) {
    for (const auto & op : ggml_internal_ops) {
        if (strcmp(op.id, id) == 0) {
            return op.fun;
        }
    }
    return nullptr;
}

bool ggml_cpu_internal_op_supported(const char * id) {
    return ggml_internal_op_find(id) != nullptr;
}

// ggml_compute_forward_custom

void ggml_compute_forward_custom(
    const struct ggml_compute_params * params,
          struct ggml_tensor * dst) {

    struct ggml_custom_op_params p;
    memcpy(&p, dst->op_params, sizeof(p));

    if (p.fun == NULL) {
        const char * id = (const char *) p.userdata;
        const ggml_internal_op_fun fun = ggml_internal_op_find(id);
        if (fun == nullptr) {
            GGML_ABORT("%s: unknown internal op '%s'", __func__, id);
        }
        fun(params, dst);
        return;
    }

    p.fun(dst, params->ith, params->nth, p.userdata);
}

// ggml_compute_forward_cross_entropy_loss

static void ggml_compute_forward_cross_entropy_loss_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->nb[0] == ggml_type_size(src0->type));
    GGML_ASSERT(src1->nb[0] == ggml_type_size(src1->type));
    GGML_ASSERT(ggml_are_same_shape(src0, src1));
    GGML_ASSERT(ggml_is_scalar(dst));
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const int64_t nc = src0->ne[0];
    const int64_t nr = ggml_nrows(src0);
    const int64_t ne1 = src0->ne[1];
    const int64_t ne2 = src0->ne[2];

    const int ith = params->ith;
    const int nth = params->nth;

    float * sums =  (float *) params->wdata;
    float * st   = ((float *) params->wdata) + nth + ith*nc;
    float sum_thread = 0.0f;

    GGML_ASSERT(params->wsize >= sizeof(float) * (nth + nth * nc));

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    for (int64_t row = ir0; row < ir1; ++row) {
        const int64_t i1 =  row % ne1;
        const int64_t i2 = (row / ne1) % ne2;
        const int64_t i3 =  row / (ne1 * ne2);

        const float * s0 = (const float *)((const char *) src0->data + i1*src0->nb[1] + i2*src0->nb[2] + i3*src0->nb[3]);
        const float * s1 = (const float *)((const char *) src1->data + i1*src1->nb[1] + i2*src1->nb[2] + i3*src1->nb[3]);

#ifndef NDEBUG
        for (int64_t i = 0; i < nc; ++i) {
            //printf("p[%d] = %f\n", i, p[i]);
            assert(!isnan(s0[i]));
            assert(!isnan(s1[i]));
        }
#endif // NDEBUG

        float max = -INFINITY;
        ggml_vec_max_f32(nc, &max, s0);
        const ggml_float sum_softmax = ggml_vec_log_soft_max_f32(nc, st, s0, max);
        assert(sum_softmax >= 0.0);

        ggml_vec_add1_f32(nc, st, st, -sum_softmax);
        ggml_vec_mul_f32(nc, st, st, s1);

        float sum_st = 0.0f;
        ggml_vec_sum_f32(nc, &sum_st, st);
        sum_thread += sum_st;

#ifndef NDEBUG
        for (int64_t i = 0; i < nc; ++i) {
            assert(!isnan(st[i]));
            assert(!isinf(st[i]));
        }
#endif // NDEBUG
    }
    sums[ith] = sum_thread;
    ggml_barrier(params->threadpool);

    if (ith == 0) {
        float * dp = (float *) dst->data;
        ggml_vec_sum_f32(nth, dp, sums);
        dp[0] *= -1.0f / (float) nr;
    }
}

void ggml_compute_forward_cross_entropy_loss(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_cross_entropy_loss_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_cross_entropy_loss_back

static void ggml_compute_forward_cross_entropy_loss_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * grad  = dst->src[0]; // gradient of forward pass output
    const ggml_tensor * src0f = dst->src[1]; // src0 of forward pass
    const ggml_tensor * src1f = dst->src[2]; // src1 of forward pass

    GGML_ASSERT(dst->nb[0]   == ggml_type_size(dst->type));
    GGML_ASSERT(src0f->nb[0] == ggml_type_size(src0f->type));
    GGML_ASSERT(src1f->nb[0] == ggml_type_size(src1f->type));
    GGML_ASSERT(ggml_is_scalar(grad));
    GGML_ASSERT(ggml_are_same_shape(src0f, src1f) && ggml_are_same_shape(src0f, dst));

    const int64_t ith = params->ith;
    const int64_t nth = params->nth;

    const int64_t nc = src0f->ne[0];
    const int64_t nr = ggml_nrows(src0f);
    const int64_t ne1 = src0f->ne[1];
    const int64_t ne2 = src0f->ne[2];

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    const float d_by_nr = ((const float *) grad->data)[0] / (float) nr;

    for (int64_t row = ir0; row < ir1; ++row) {
        const int64_t i1 =  row % ne1;
        const int64_t i2 = (row / ne1) % ne2;
        const int64_t i3 =  row / (ne1 * ne2);

        float       * ds0 = (float       *)((char       *) dst->data   + i1*dst->nb[1]   + i2*dst->nb[2]   + i3*dst->nb[3]);
        const float * s0  = (const float *)((const char *) src0f->data + i1*src0f->nb[1] + i2*src0f->nb[2] + i3*src0f->nb[3]);
        const float * s1  = (const float *)((const char *) src1f->data + i1*src1f->nb[1] + i2*src1f->nb[2] + i3*src1f->nb[3]);

#ifndef NDEBUG
        for (int64_t i = 0; i < nc; ++i) {
            //printf("p[%d] = %f\n", i, p[i]);
            assert(!isnan(s0[i]));
            assert(!isnan(s1[i]));
        }
#endif // NDEBUG

        // soft_max
        float max = -INFINITY;
        ggml_vec_max_f32(nc, &max, s0);
        const ggml_float sum = ggml_vec_soft_max_f32(nc, ds0, s0, max);
        assert(sum > 0.0);
        ggml_vec_scale_f32(nc, ds0, 1.0/sum);

        // grad(src0f) = (softmax(src0f) - src1f) * grad(cross_entropy_loss(src0f, src1f)) / nr
        ggml_vec_sub_f32(nc, ds0, ds0, s1);
        ggml_vec_scale_f32(nc, ds0, d_by_nr);

#ifndef NDEBUG
        for (int64_t i = 0; i < nc; ++i) {
            assert(!isnan(ds0[i]));
            assert(!isinf(ds0[i]));
        }
#endif // NDEBUG
    }
}

void ggml_compute_forward_cross_entropy_loss_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_cross_entropy_loss_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_compute_forward_opt_step_adamw_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0         = dst->src[0];
    const ggml_tensor * src0_grad    = dst->src[1];
    const ggml_tensor * src0_grad_m  = dst->src[2];
    const ggml_tensor * src0_grad_v  = dst->src[3];
    const ggml_tensor * adamw_params = dst->src[4];

    GGML_ASSERT(ggml_are_same_shape(src0, src0_grad));
    GGML_ASSERT(ggml_are_same_shape(src0, src0_grad_m));
    GGML_ASSERT(ggml_are_same_shape(src0, src0_grad_v));
    GGML_ASSERT(ggml_nelements(adamw_params) == 7);

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS
    GGML_ASSERT(nb00 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    const float * adamw_params_ptr = ggml_get_data_f32(adamw_params);

    const float alpha  = adamw_params_ptr[0];
    const float beta1  = adamw_params_ptr[1];
    const float beta2  = adamw_params_ptr[2];
    const float eps    = adamw_params_ptr[3];
    const float wd     = adamw_params_ptr[4];
    const float beta1h = adamw_params_ptr[5];
    const float beta2h = adamw_params_ptr[6];
    const float keep   = 1.f - alpha * wd;
    for (int ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne02*ne01);
        const int64_t i02 = (ir - i03*ne02*ne01)/ne01;
        const int64_t i01 = (ir - i03*ne02*ne01 - i02*ne01);

        const size_t offset = i03*nb03 + i02*nb02 + i01*nb01;

        float       * w = (float       *) ((char       *) src0->data        + offset); // weight
        const float * g = (const float *) ((const char *) src0_grad->data   + offset); // grad
        float       * m = (float       *) ((char       *) src0_grad_m->data + offset);
        float       * v = (float       *) ((char       *) src0_grad_v->data + offset);

        for (int i00 = 0; i00 < ne00; ++i00) {
            m[i00] = m[i00]*beta1 +        g[i00]*(1.0f - beta1);
            v[i00] = v[i00]*beta2 + g[i00]*g[i00]*(1.0f - beta2);

            const float mh =       m[i00]*beta1h;
            const float vh = sqrtf(v[i00]*beta2h) + eps;

            // The weight decay is applied independently of the Adam momenta m and v.
            // This is NOT equivalent to l2 regularization that adds w[i00]*w[i00] to the loss.
            // See: https://arxiv.org/pdf/1711.05101v3.pdf
            w[i00] = w[i00] * keep - alpha * mh / vh;
        }
    }
}

void ggml_compute_forward_opt_step_adamw(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_opt_step_adamw_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_compute_forward_opt_step_sgd_f32(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0       = dst->src[0];
    const ggml_tensor * src0_grad  = dst->src[1];
    const ggml_tensor * sgd_params = dst->src[2];

    GGML_ASSERT(ggml_are_same_shape(src0, src0_grad));
    GGML_ASSERT(ggml_nelements(sgd_params) == 2);

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS
    GGML_ASSERT(nb00 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1) / nth;

    // row range for this thread
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    // using adamw param subset we care about - alpha, wd - could have a separate struct
    const float * sgd_params_ptr   = ggml_get_data_f32(sgd_params);
    const float   alpha            = sgd_params_ptr[0];
    const float   keep             = 1.f - alpha * sgd_params_ptr[1];

    for (int ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir / (ne02 * ne01);
        const int64_t i02 = (ir - i03 * ne02 * ne01) / ne01;
        const int64_t i01 = (ir - i03 * ne02 * ne01 - i02 * ne01);

        const size_t offset = i03 * nb03 + i02 * nb02 + i01 * nb01;

        float *       w = (float *) ((char *) src0->data + offset);                   // weight
        const float * g = (const float *) ((const char *) src0_grad->data + offset);  // grad

        for (int i00 = 0; i00 < ne00; ++i00) {
            w[i00] = w[i00] * keep - alpha * g[i00];
        }
    }
}

void ggml_compute_forward_opt_step_sgd(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_opt_step_sgd_f32(params, dst);
            }
            break;
        default:
            {
                GGML_ABORT("fatal error - sgd is F32 only");
            }
    }
}

static inline float ggml_fwht_load(const float value) {
    return value;
}

static inline float ggml_fwht_load(const ggml_fp16_t value) {
    return ggml_fp16_to_fp32(value);
}

// fork: a row's passes with several of them at a time: first those inside a vector, then up to three over whole vectors. Every element goes
// through the additions of the loops in ggml_compute_forward_fwht_impl() in their order, so the bits are the same
#if defined(__AVX512F__)
#define GGML_FWHT_EPR 16
typedef __m512 ggml_fwht_vec;

static inline ggml_fwht_vec ggml_fwht_vec_load (const float * x)              { return _mm512_loadu_ps(x); }
static inline ggml_fwht_vec ggml_fwht_vec_load (const ggml_fp16_t * x)        { return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) x)); }
static inline void          ggml_fwht_vec_store(float * x, ggml_fwht_vec a)   { _mm512_storeu_ps(x, a); }
static inline ggml_fwht_vec ggml_fwht_vec_set1 (float a)                      { return _mm512_set1_ps(a); }
static inline ggml_fwht_vec ggml_fwht_vec_mul  (ggml_fwht_vec a, ggml_fwht_vec b) { return _mm512_mul_ps(a, b); }
static inline ggml_fwht_vec ggml_fwht_vec_add  (ggml_fwht_vec a, ggml_fwht_vec b) { return _mm512_add_ps(a, b); }
static inline ggml_fwht_vec ggml_fwht_vec_sub  (ggml_fwht_vec a, ggml_fwht_vec b) { return _mm512_sub_ps(a, b); }

// the passes of 1, 2, 4 and 8: [u + v, u - v] is [v, u] plus [u, v] times [1, -1], and a product with 1 or -1 is exact
static inline ggml_fwht_vec ggml_fwht_vec_inner(ggml_fwht_vec a) {
    a = _mm512_fmadd_ps(a, _mm512_setr_ps(1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1), _mm512_permute_ps(a, 0xb1));
    a = _mm512_fmadd_ps(a, _mm512_setr_ps(1, 1, -1, -1, 1, 1, -1, -1, 1, 1, -1, -1, 1, 1, -1, -1), _mm512_permute_ps(a, 0x4e));
    a = _mm512_fmadd_ps(a, _mm512_setr_ps(1, 1, 1, 1, -1, -1, -1, -1, 1, 1, 1, 1, -1, -1, -1, -1), _mm512_shuffle_f32x4(a, a, 0xb1));
    a = _mm512_fmadd_ps(a, _mm512_setr_ps(1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1), _mm512_shuffle_f32x4(a, a, 0x4e));
    return a;
}
#elif defined(__AVX__) && defined(__F16C__)
#define GGML_FWHT_EPR 8
typedef __m256 ggml_fwht_vec;

static inline ggml_fwht_vec ggml_fwht_vec_load (const float * x)              { return _mm256_loadu_ps(x); }
static inline ggml_fwht_vec ggml_fwht_vec_load (const ggml_fp16_t * x)        { return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) x)); }
static inline void          ggml_fwht_vec_store(float * x, ggml_fwht_vec a)   { _mm256_storeu_ps(x, a); }
static inline ggml_fwht_vec ggml_fwht_vec_set1 (float a)                      { return _mm256_set1_ps(a); }
static inline ggml_fwht_vec ggml_fwht_vec_mul  (ggml_fwht_vec a, ggml_fwht_vec b) { return _mm256_mul_ps(a, b); }
static inline ggml_fwht_vec ggml_fwht_vec_add  (ggml_fwht_vec a, ggml_fwht_vec b) { return _mm256_add_ps(a, b); }
static inline ggml_fwht_vec ggml_fwht_vec_sub  (ggml_fwht_vec a, ggml_fwht_vec b) { return _mm256_sub_ps(a, b); }

// the passes of 1, 2 and 4
static inline ggml_fwht_vec ggml_fwht_vec_inner(ggml_fwht_vec a) {
    a = GGML_F32x8_FMA(_mm256_permute_ps(a, 0xb1), a, _mm256_setr_ps(1, -1, 1, -1, 1, -1, 1, -1));
    a = GGML_F32x8_FMA(_mm256_permute_ps(a, 0x4e), a, _mm256_setr_ps(1, 1, -1, -1, 1, 1, -1, -1));
    a = GGML_F32x8_FMA(_mm256_permute2f128_ps(a, a, 1), a, _mm256_setr_ps(1, 1, 1, 1, -1, -1, -1, -1));
    return a;
}
#elif defined(__ARM_NEON) && defined(__aarch64__)
#define GGML_FWHT_EPR 4
typedef float32x4_t ggml_fwht_vec;

static inline ggml_fwht_vec ggml_fwht_vec_load (const float * x)              { return vld1q_f32(x); }
static inline ggml_fwht_vec ggml_fwht_vec_load (const ggml_fp16_t * x)        { return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x))); }
static inline void          ggml_fwht_vec_store(float * x, ggml_fwht_vec a)   { vst1q_f32(x, a); }
static inline ggml_fwht_vec ggml_fwht_vec_set1 (float a)                      { return vdupq_n_f32(a); }
static inline ggml_fwht_vec ggml_fwht_vec_mul  (ggml_fwht_vec a, ggml_fwht_vec b) { return vmulq_f32(a, b); }
static inline ggml_fwht_vec ggml_fwht_vec_add  (ggml_fwht_vec a, ggml_fwht_vec b) { return vaddq_f32(a, b); }
static inline ggml_fwht_vec ggml_fwht_vec_sub  (ggml_fwht_vec a, ggml_fwht_vec b) { return vsubq_f32(a, b); }

// the passes of 1 and 2
static inline ggml_fwht_vec ggml_fwht_vec_inner(ggml_fwht_vec a) {
    static const float s1[4] = { 1, -1, 1, -1 };
    static const float s2[4] = { 1, 1, -1, -1 };
    a = vfmaq_f32(vrev64q_f32(a), a, vld1q_f32(s1));
    a = vfmaq_f32(vextq_f32(a, a, 2), a, vld1q_f32(s2));
    return a;
}
#endif

#if defined(GGML_FWHT_EPR)
static inline void ggml_fwht_pair(ggml_fwht_vec & a, ggml_fwht_vec & b) {
    const ggml_fwht_vec u = a;
    a = ggml_fwht_vec_add(u, b);
    b = ggml_fwht_vec_sub(u, b);
}

// the passes of len, 2 len and 4 len for G vectors that lie len elements apart (one, two or three passes for G = 2, 4 and 8); the first sweep
// over a row also loads, scales and does the passes inside the vectors
template<int G, bool first, typename src_t>
static inline void ggml_fwht_group(const src_t * x, float * y, int64_t len, ggml_fwht_vec scale) {
    ggml_fwht_vec v[G];
    for (int k = 0; k < G; k++) {
        v[k] = ggml_fwht_vec_load(x + k*len);
        if (first) {
            v[k] = ggml_fwht_vec_inner(ggml_fwht_vec_mul(v[k], scale));
        }
    }
    // (constant indices: the compiler keeps the vectors in registers)
    if constexpr (G >= 2) {
        for (int k = 0; k < G; k += 2) {
            ggml_fwht_pair(v[k], v[k + 1]);
        }
    }
    if constexpr (G >= 4) {
        for (int k = 0; k < G; k += 4) {
            ggml_fwht_pair(v[k],     v[k + 2]);
            ggml_fwht_pair(v[k + 1], v[k + 3]);
        }
    }
    if constexpr (G >= 8) {
        for (int k = 0; k < 4; k++) {
            ggml_fwht_pair(v[k], v[k + 4]);
        }
    }
    for (int k = 0; k < G; k++) {
        ggml_fwht_vec_store(y + k*len, v[k]);
    }
}

template<int G, bool first, typename src_t>
static void ggml_fwht_sweep(int64_t n, const src_t * x, float * y, int64_t len, ggml_fwht_vec scale) {
    for (int64_t i = 0; i < n; i += G*len) {
        for (int64_t j = i; j < i + len; j += GGML_FWHT_EPR) {
            ggml_fwht_group<G, first>(x + j, y + j, len, scale);
        }
    }
}

// n: a power of two, GGML_FWHT_EPR or more
template<typename src_t>
static void ggml_fwht_row(int64_t n, const src_t * x, float * y, float scale) {
    const ggml_fwht_vec v_scale = ggml_fwht_vec_set1(scale);

    // the first sweep takes as many passes as leave three at a time to the others
    int64_t len = GGML_FWHT_EPR;
    while (len < n) {
        len *= 8;
    }
    int64_t G = 8*n/len;
    if (n == GGML_FWHT_EPR) {
        G = 1;
        ggml_fwht_sweep<1, true>(n, x, y, GGML_FWHT_EPR, v_scale);
    } else if (G == 2) {
        ggml_fwht_sweep<2, true>(n, x, y, GGML_FWHT_EPR, v_scale);
    } else if (G == 4) {
        ggml_fwht_sweep<4, true>(n, x, y, GGML_FWHT_EPR, v_scale);
    } else {
        ggml_fwht_sweep<8, true>(n, x, y, GGML_FWHT_EPR, v_scale);
    }
    for (len = G*GGML_FWHT_EPR; len < n; len *= 8) {
        ggml_fwht_sweep<8, false>(n, y, y, len, v_scale);
    }
}
#endif

template<typename src_t>
static void ggml_compute_forward_fwht_impl(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src1->type == (std::is_same_v<src_t, float> ? GGML_TYPE_F32 : GGML_TYPE_F16));
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t n = ne10;
    GGML_ASSERT((n & (n - 1)) == 0); // must be power of 2

    const int64_t nr = ne11 * ne12 * ne13;
    const int64_t rows_per_thread = (nr + nth - 1) / nth;
    const int64_t start_row = ith * rows_per_thread;
    const int64_t end_row = MIN(start_row + rows_per_thread, nr);

    const float scale = 1.0f / sqrtf((float)n);

#if defined(GGML_SIMD)
    const GGML_F32_VEC v_minus_one = GGML_F32_VEC_SET1(-1.0f);
#endif

    for (int64_t r = start_row; r < end_row; r++) {
        const int64_t i13 = r / (ne11 * ne12);
        const int64_t i12 = (r - i13 * ne11 * ne12) / ne11;
        const int64_t i11 = r - i13 * ne11 * ne12 - i12 * ne11;

        const src_t * src_row = (const src_t *) ((const char *) src1->data + i11 * nb11 + i12 * nb12 + i13 * nb13);
        float * dst_row = (float *) ((char *) dst->data + i11 * nb1 + i12 * nb2 + i13 * nb3);

#if defined(GGML_FWHT_EPR)
        // fork: several passes at a time
        if (n >= GGML_FWHT_EPR) {
            ggml_fwht_row(n, src_row, dst_row, scale);
            continue;
        }
#endif

        for (int64_t j = 0; j < n; j++) {
            dst_row[j] = ggml_fwht_load(src_row[j]) * scale;
        }

        // Scalar passes
#if defined(GGML_SIMD)
#if defined(__ARM_FEATURE_SVE)
        const int step = svcntw();
#else
        const int step = GGML_F32_EPR;
#endif
#else
        const int step = n;
#endif
        for (int64_t len = 1; len < step && len < n; len <<= 1) {
            for (int64_t i = 0; i < n; i += 2 * len) {
                for (int64_t j = 0; j < len; j++) {
                    float u = dst_row[i + j];
                    float v = dst_row[i + len + j];
                    dst_row[i + j] = u + v;
                    dst_row[i + len + j] = u - v;
                }
            }
        }

        // SIMD passes using GGML_F32_VEC_* macros for multi-architecture support
#if defined(GGML_SIMD)
        for (int64_t len = step; len < n; len <<= 1) {
            for (int64_t i = 0; i < n; i += 2 * len) {
                for (int64_t j = 0; j < len; j += step) {
                    GGML_F32_VEC u = GGML_F32_VEC_LOAD(dst_row + i + j);
                    GGML_F32_VEC v = GGML_F32_VEC_LOAD(dst_row + i + len + j);

                    GGML_F32_VEC_STORE(dst_row + i + j,       GGML_F32_VEC_ADD(u, v));
                    GGML_F32_VEC_STORE(dst_row + i + len + j, GGML_F32_VEC_FMA(u, v, v_minus_one));
                }
            }
        }
#endif
    }
}

void ggml_compute_forward_fwht(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src1 = dst->src[1];

    switch (src1->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_fwht_impl<float>(params, dst);
            }
            break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_fwht_impl<ggml_fp16_t>(params, dst);
            }
            break;
        default:
            {
                GGML_ABORT("fatal error - fwht supports F32 and F16 input");
            }
    }
}

// ggml_compute_forward_lightning_indexer

// Key lanes. The keys of a chunk are converted and transposed once into groups of GGML_LIGHTNING_INDEXER_LANES keys:
// row i of a group holds the i-th value of each of its keys. One multiply-add of a head's i-th value with row i is
// then a step of the dot products of that head with every key of the group, and after the n steps each lane holds a
// dot product: the sum of its products in the order of the values, one multiply-add a value by the rule stated in
// front of SSM_CONV. The ReLU, the weight and the sum over the heads go on in the lanes too.
// A dot product so does not depend on the width of the vectors, on the group it is in or on what is computed beside
// it: every build with a fused multiply-add gives the same bits. (ggml_vec_dot_f32 adds the products in an order of
// its own for each vector width.)
// For the builds with AVX-512, with AVX and for 64-bit Arm with NEON (SVE builds take the NEON form, at every size
// of the SVE registers); the other builds, and heads of more than GGML_LIGHTNING_INDEXER_LANES_N values, keep one
// ggml_vec_dot_f32 a head and key.
#if defined(__AVX512F__)
#define GGML_LIGHTNING_INDEXER_LANES 16
typedef __m512 ggml_lix_vec;

static inline ggml_lix_vec ggml_lix_zero(void)                         { return _mm512_setzero_ps(); }
static inline ggml_lix_vec ggml_lix_load(const float * x)              { return _mm512_loadu_ps(x); }
static inline void         ggml_lix_store(float * x, ggml_lix_vec a)   { _mm512_storeu_ps(x, a); }
static inline ggml_lix_vec ggml_lix_set1(const float a)                { return _mm512_set1_ps(a); }
static inline ggml_lix_vec ggml_lix_add(ggml_lix_vec a, ggml_lix_vec b) { return _mm512_add_ps(a, b); }
// a*b + sum
static inline ggml_lix_vec ggml_lix_madd(ggml_lix_vec sum, ggml_lix_vec a, ggml_lix_vec b) { return _mm512_fmadd_ps(a, b, sum); }
// a > 0 ? a : 0, so +0 for -0 and for NaN (the instruction gives its second operand then)
static inline ggml_lix_vec ggml_lix_relu(ggml_lix_vec a)               { return _mm512_max_ps(a, _mm512_setzero_ps()); }
// mask where it is -inf, sum elsewhere
static inline ggml_lix_vec ggml_lix_hide(ggml_lix_vec mask, ggml_lix_vec sum) {
    return _mm512_mask_blend_ps(_mm512_cmp_ps_mask(mask, _mm512_set1_ps(-INFINITY), _CMP_EQ_OQ), sum, mask);
}
// whether a lane is not -inf
static inline bool ggml_lix_seen(ggml_lix_vec mask) {
    return _mm512_cmp_ps_mask(mask, _mm512_set1_ps(-INFINITY), _CMP_NEQ_UQ) != 0;
}
#elif defined(__AVX__)
#define GGML_LIGHTNING_INDEXER_LANES 8
typedef __m256 ggml_lix_vec;

static inline ggml_lix_vec ggml_lix_zero(void)                         { return _mm256_setzero_ps(); }
static inline ggml_lix_vec ggml_lix_load(const float * x)              { return _mm256_loadu_ps(x); }
static inline void         ggml_lix_store(float * x, ggml_lix_vec a)   { _mm256_storeu_ps(x, a); }
static inline ggml_lix_vec ggml_lix_set1(const float a)                { return _mm256_set1_ps(a); }
static inline ggml_lix_vec ggml_lix_add(ggml_lix_vec a, ggml_lix_vec b) { return _mm256_add_ps(a, b); }
// a*b + sum: fused in a build with FMA, the product rounded first in one without
static inline ggml_lix_vec ggml_lix_madd(ggml_lix_vec sum, ggml_lix_vec a, ggml_lix_vec b) { return GGML_F32x8_FMA(sum, a, b); }
static inline ggml_lix_vec ggml_lix_relu(ggml_lix_vec a)               { return _mm256_max_ps(a, _mm256_setzero_ps()); }
static inline ggml_lix_vec ggml_lix_hide(ggml_lix_vec mask, ggml_lix_vec sum) {
    return _mm256_blendv_ps(sum, mask, _mm256_cmp_ps(mask, _mm256_set1_ps(-INFINITY), _CMP_EQ_OQ));
}
static inline bool ggml_lix_seen(ggml_lix_vec mask) {
    return _mm256_movemask_ps(_mm256_cmp_ps(mask, _mm256_set1_ps(-INFINITY), _CMP_NEQ_UQ)) != 0;
}
#elif defined(__ARM_NEON) && defined(__ARM_FEATURE_FMA) && (defined(__aarch64__) || defined(_M_ARM64))
#define GGML_LIGHTNING_INDEXER_LANES 4
typedef float32x4_t ggml_lix_vec;

static inline ggml_lix_vec ggml_lix_zero(void)                         { return vdupq_n_f32(0.0f); }
static inline ggml_lix_vec ggml_lix_load(const float * x)              { return vld1q_f32(x); }
static inline void         ggml_lix_store(float * x, ggml_lix_vec a)   { vst1q_f32(x, a); }
static inline ggml_lix_vec ggml_lix_set1(const float a)                { return vdupq_n_f32(a); }
static inline ggml_lix_vec ggml_lix_add(ggml_lix_vec a, ggml_lix_vec b) { return vaddq_f32(a, b); }
static inline ggml_lix_vec ggml_lix_madd(ggml_lix_vec sum, ggml_lix_vec a, ggml_lix_vec b) { return vfmaq_f32(sum, a, b); }
static inline ggml_lix_vec ggml_lix_relu(ggml_lix_vec a) {
    return vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(a), vcgtzq_f32(a)));
}
static inline ggml_lix_vec ggml_lix_hide(ggml_lix_vec mask, ggml_lix_vec sum) {
    return vbslq_f32(vceqq_f32(mask, vdupq_n_f32(-INFINITY)), mask, sum);
}
static inline bool ggml_lix_seen(ggml_lix_vec mask) {
    return vminvq_u32(vceqq_f32(mask, vdupq_n_f32(-INFINITY))) == 0;
}
#else
#define GGML_LIGHTNING_INDEXER_LANES 1
#endif

#if GGML_LIGHTNING_INDEXER_LANES > 1
// The heads that go against two groups of keys at a time: what the registers hold next to the rows of the keys, and
// enough sums in work that the multiply-adds do not wait for each other. On 64-bit Arm GCC (13 and 15) adds moves
// between registers to the loop from six heads on, up to a tenth of its instructions, and the ten sums of five heads
// are enough for the Neoverse cores. clang adds none, and an Apple core needs the sixteen sums of eight heads.
// GGML_LIGHTNING_INDEXER_HEADS on the compiler's command line gives a build another number, 2 to 8 (to compare them).
#if !defined(GGML_LIGHTNING_INDEXER_HEADS)
#if GGML_LIGHTNING_INDEXER_LANES == 8
#define GGML_LIGHTNING_INDEXER_HEADS 6
#elif GGML_LIGHTNING_INDEXER_LANES == 4 && defined(__GNUC__) && !defined(__clang__)
#define GGML_LIGHTNING_INDEXER_HEADS 5
#else
#define GGML_LIGHTNING_INDEXER_HEADS 8
#endif
#endif

// GCC stores the sums in every step of the main loop unless the loops after it are unrolled early.
#if defined(__GNUC__) && !defined(__clang__)
#define GGML_LIGHTNING_INDEXER_UNROLL _Pragma("GCC unroll 8")
#else
#define GGML_LIGHTNING_INDEXER_UNROLL
#endif

// how many of the n heads that are left go next: the last two times share them evenly (a few heads alone would wait
// for their sums)
static inline int ggml_lightning_indexer_next(const int n) {
    const int n_max = GGML_LIGHTNING_INDEXER_HEADS;
    return n <= n_max ? n : n < 2*n_max ? (n + 1)/2 : n_max;
}

// kt[i*GGML_LIGHTNING_INDEXER_LANES + j] = rows[j][i]: the keys rows[j] of n values each as n rows of lanes
static inline void ggml_lightning_indexer_transpose(const int n, const float * const * rows, float * kt) {
    int i = 0;
#if GGML_LIGHTNING_INDEXER_LANES == 16
    for (; i + 16 <= n; i += 16) {
        __m512 r[16];
        __m512 t[16];
        for (int j = 0; j < 16; ++j) {
            r[j] = _mm512_loadu_ps(rows[j] + i);
        }
        for (int j = 0; j < 16; j += 2) {
            t[j]     = _mm512_unpacklo_ps(r[j], r[j + 1]);
            t[j + 1] = _mm512_unpackhi_ps(r[j], r[j + 1]);
        }
        for (int j = 0; j < 16; j += 4) {
            r[j]     = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(t[j]),     _mm512_castps_pd(t[j + 2])));
            r[j + 1] = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(t[j]),     _mm512_castps_pd(t[j + 2])));
            r[j + 2] = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(t[j + 1]), _mm512_castps_pd(t[j + 3])));
            r[j + 3] = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(t[j + 1]), _mm512_castps_pd(t[j + 3])));
        }
        for (int j = 0; j < 4; ++j) {
            t[j]      = _mm512_shuffle_f32x4(r[j],     r[j + 4],  0x88);
            t[j + 4]  = _mm512_shuffle_f32x4(r[j],     r[j + 4],  0xdd);
            t[j + 8]  = _mm512_shuffle_f32x4(r[j + 8], r[j + 12], 0x88);
            t[j + 12] = _mm512_shuffle_f32x4(r[j + 8], r[j + 12], 0xdd);
        }
        for (int j = 0; j < 4; ++j) {
            r[j]      = _mm512_shuffle_f32x4(t[j],     t[j + 8],  0x88);
            r[j + 8]  = _mm512_shuffle_f32x4(t[j],     t[j + 8],  0xdd);
            r[j + 4]  = _mm512_shuffle_f32x4(t[j + 4], t[j + 12], 0x88);
            r[j + 12] = _mm512_shuffle_f32x4(t[j + 4], t[j + 12], 0xdd);
        }
        for (int j = 0; j < 16; ++j) {
            _mm512_storeu_ps(kt + (size_t) (i + j)*16, r[j]);
        }
    }
#elif GGML_LIGHTNING_INDEXER_LANES == 8
    for (; i + 8 <= n; i += 8) {
        __m256 r[8];
        __m256 t[8];
        for (int j = 0; j < 8; ++j) {
            r[j] = _mm256_loadu_ps(rows[j] + i);
        }
        for (int j = 0; j < 8; j += 2) {
            t[j]     = _mm256_unpacklo_ps(r[j], r[j + 1]);
            t[j + 1] = _mm256_unpackhi_ps(r[j], r[j + 1]);
        }
        for (int j = 0; j < 8; j += 4) {
            r[j]     = _mm256_shuffle_ps(t[j],     t[j + 2], 0x44);
            r[j + 1] = _mm256_shuffle_ps(t[j],     t[j + 2], 0xee);
            r[j + 2] = _mm256_shuffle_ps(t[j + 1], t[j + 3], 0x44);
            r[j + 3] = _mm256_shuffle_ps(t[j + 1], t[j + 3], 0xee);
        }
        for (int j = 0; j < 4; ++j) {
            _mm256_storeu_ps(kt + (size_t) (i + j)*8,     _mm256_permute2f128_ps(r[j], r[j + 4], 0x20));
            _mm256_storeu_ps(kt + (size_t) (i + j + 4)*8, _mm256_permute2f128_ps(r[j], r[j + 4], 0x31));
        }
    }
#else
    for (; i + 4 <= n; i += 4) {
        const float32x4_t r0 = vld1q_f32(rows[0] + i);
        const float32x4_t r1 = vld1q_f32(rows[1] + i);
        const float32x4_t r2 = vld1q_f32(rows[2] + i);
        const float32x4_t r3 = vld1q_f32(rows[3] + i);
        const float64x2_t t0 = vreinterpretq_f64_f32(vtrn1q_f32(r0, r1));
        const float64x2_t t1 = vreinterpretq_f64_f32(vtrn2q_f32(r0, r1));
        const float64x2_t t2 = vreinterpretq_f64_f32(vtrn1q_f32(r2, r3));
        const float64x2_t t3 = vreinterpretq_f64_f32(vtrn2q_f32(r2, r3));
        vst1q_f32(kt + (size_t) i*4,       vreinterpretq_f32_f64(vtrn1q_f64(t0, t2)));
        vst1q_f32(kt + (size_t) (i + 1)*4, vreinterpretq_f32_f64(vtrn1q_f64(t1, t3)));
        vst1q_f32(kt + (size_t) (i + 2)*4, vreinterpretq_f32_f64(vtrn2q_f64(t0, t2)));
        vst1q_f32(kt + (size_t) (i + 3)*4, vreinterpretq_f32_f64(vtrn2q_f64(t1, t3)));
    }
#endif
    for (; i < n; ++i) {
        for (int j = 0; j < GGML_LIGHTNING_INDEXER_LANES; ++j) {
            kt[(size_t) i*GGML_LIGHTNING_INDEXER_LANES + j] = rows[j][i];
        }
    }
}

// score[g] = max(q[h] . key, 0)*w[h] + score[g] for the heads h = 0 .. H - 1 in order and every key of the G groups
// at kt (each n rows of lanes, one group after the other)
template <int H, int G>
static inline void ggml_lightning_indexer_lanes(const int n, const float * const * q, const float * w, const float * kt,
        ggml_lix_vec * score) {
    const size_t group = (size_t) n*GGML_LIGHTNING_INDEXER_LANES;
    ggml_lix_vec dot[H][G];
    for (int h = 0; h < H; ++h) {
        for (int g = 0; g < G; ++g) {
            dot[h][g] = ggml_lix_zero();
        }
    }
    int i = 0;
#if GGML_LIGHTNING_INDEXER_LANES == 4
    // four rows of every group held, and four values of a head in one register, each taken by its place
    for (; i + 4 <= n; i += 4) {
        float32x4_t kv[G][4];
        GGML_LIGHTNING_INDEXER_UNROLL
        for (int g = 0; g < G; ++g) {
            for (int j = 0; j < 4; ++j) {
                kv[g][j] = vld1q_f32(kt + g*group + (size_t) (i + j)*4);
            }
        }
        GGML_LIGHTNING_INDEXER_UNROLL
        for (int h = 0; h < H; ++h) {
            const float32x4_t qv = vld1q_f32(q[h] + i);
            GGML_LIGHTNING_INDEXER_UNROLL
            for (int g = 0; g < G; ++g) {
                dot[h][g] = vfmaq_laneq_f32(dot[h][g], kv[g][0], qv, 0);
                dot[h][g] = vfmaq_laneq_f32(dot[h][g], kv[g][1], qv, 1);
                dot[h][g] = vfmaq_laneq_f32(dot[h][g], kv[g][2], qv, 2);
                dot[h][g] = vfmaq_laneq_f32(dot[h][g], kv[g][3], qv, 3);
            }
        }
    }
#endif
    for (; i < n; ++i) {
        ggml_lix_vec kv[G];
        for (int g = 0; g < G; ++g) {
            kv[g] = ggml_lix_load(kt + g*group + (size_t) i*GGML_LIGHTNING_INDEXER_LANES);
        }
        GGML_LIGHTNING_INDEXER_UNROLL
        for (int h = 0; h < H; ++h) {
            const ggml_lix_vec qv = ggml_lix_set1(q[h][i]);
            GGML_LIGHTNING_INDEXER_UNROLL
            for (int g = 0; g < G; ++g) {
                dot[h][g] = ggml_lix_madd(dot[h][g], qv, kv[g]);
            }
        }
    }
    // ReLU and weights (prescaled)
    GGML_LIGHTNING_INDEXER_UNROLL
    for (int h = 0; h < H; ++h) {
        const ggml_lix_vec wv = ggml_lix_set1(w[h]);
        GGML_LIGHTNING_INDEXER_UNROLL
        for (int g = 0; g < G; ++g) {
            score[g] = ggml_lix_madd(score[g], ggml_lix_relu(dot[h][g]), wv);
        }
    }
}

// the same for n_h heads, 1 to GGML_LIGHTNING_INDEXER_HEADS
template <int G>
static inline void ggml_lightning_indexer_lanes_heads(const int n_h, const int n, const float * const * q, const float * w,
        const float * kt, ggml_lix_vec * score) {
    switch (n_h) {
        case 1: ggml_lightning_indexer_lanes<1, G>(n, q, w, kt, score); break;
        case 2: ggml_lightning_indexer_lanes<2, G>(n, q, w, kt, score); break;
#if GGML_LIGHTNING_INDEXER_HEADS >= 3
        case 3: ggml_lightning_indexer_lanes<3, G>(n, q, w, kt, score); break;
#endif
#if GGML_LIGHTNING_INDEXER_HEADS >= 4
        case 4: ggml_lightning_indexer_lanes<4, G>(n, q, w, kt, score); break;
#endif
#if GGML_LIGHTNING_INDEXER_HEADS >= 5
        case 5: ggml_lightning_indexer_lanes<5, G>(n, q, w, kt, score); break;
#endif
#if GGML_LIGHTNING_INDEXER_HEADS >= 6
        case 6: ggml_lightning_indexer_lanes<6, G>(n, q, w, kt, score); break;
#endif
#if GGML_LIGHTNING_INDEXER_HEADS >= 7
        case 7: ggml_lightning_indexer_lanes<7, G>(n, q, w, kt, score); break;
#endif
#if GGML_LIGHTNING_INDEXER_HEADS >= 8
        case 8: ggml_lightning_indexer_lanes<8, G>(n, q, w, kt, score); break;
#endif
        default: GGML_ABORT("lightning indexer: heads at a time");
    }
}

// the scores of the tokens [t0, t1) against the keys [ik0, ik1) of stream s, in lanes
static void ggml_compute_forward_lightning_indexer_tile_lanes(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        const int s,
        const int t0,
        const int t1,
        const int ik0,
        const int ik1) {

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    const size_t nbq1 = q->nb[1], nbq2 = q->nb[2], nbq3 = q->nb[3];
    const size_t nbk2 = k->nb[2], nbk3 = k->nb[3];
    const size_t nbw1 = w->nb[1], nbw3 = w->nb[3];
    const size_t nbm1 = m->nb[1], nbm3 = m->nb[3];
    const size_t nb1  = dst->nb[1], nb3 = dst->nb[3];
    const int64_t nem3 = m->ne[3];

    const int n_embd = q->ne[0];
    const int n_head = q->ne[1];
    const int ith    = params->ith;

    const int    L     = GGML_LIGHTNING_INDEXER_LANES;
    const int    n_key = GGML_LIGHTNING_INDEXER_KEYS_LANES(n_embd);
    const size_t group = (size_t) n_embd*L;

    ggml_to_float_t const k_to_float = ggml_get_type_traits(k->type)->to_float;
    const bool k_is_f32 = k->type == GGML_TYPE_F32;

    // this thread's work memory: the chunk of keys in groups, a group's keys as floats (for the keys of another
    // type), a key of zeros (for the lanes after the last key), and of the token in work the heads that have a weight
    float        * k_chunk = (float *) GGML_LIGHTNING_INDEXER_WORK_AT(params->wdata, ith, n_embd, n_head);
    float        * k_float = k_chunk + (size_t) GGML_LIGHTNING_INDEXER_KEYS(n_embd)*n_embd;
    float        * k_zero  = k_float + (size_t) GGML_LIGHTNING_INDEXER_LANES_MAX*n_embd;
    const float ** q_live  = (const float **) (((uintptr_t) (k_zero + n_embd) + 7) & ~(uintptr_t) 7);
    float        * w_live  = (float *) (q_live + n_head);

    memset(k_zero, 0, (size_t) n_embd*sizeof(float));

    for (int ic = ik0; ic < ik1; ic += n_key) {
        const int nk = MIN(n_key, ik1 - ic);
        const int ng = (nk + L - 1)/L;
        // the groups of this chunk that are converted
        bool g_done[GGML_LIGHTNING_INDEXER_KEYS_MAX/4];
        for (int g = 0; g < ng; ++g) {
            g_done[g] = false;
        }
        for (int t = t0; t < t1; ++t) {
            const float       *   w_row =       (float *) ((char *)   w->data + t*nbw1 +        s*nbw3);
            const ggml_fp16_t *   m_row = (ggml_fp16_t *) ((char *)   m->data + t*nbm1 + (s%nem3)*nbm3);
            float             * dst_row =       (float *) ((char *) dst->data + t*nb1  +        s*nb3 );
            const char        *   q_tok =                      (char *)   q->data + t*nbq2 +        s*nbq3;
            // the heads of this token that have a weight
            int n_live = 0;
            for (int h = 0; h < n_head; ++h) {
                if (w_row[h] != 0.0f) {
                    q_live[n_live] = (const float *) (q_tok + h*nbq1);
                    w_live[n_live] = w_row[h];
                    n_live++;
                }
            }
            // the masks of the chunk's cells; the lanes after the last key count as hidden
            float mask[GGML_LIGHTNING_INDEXER_KEYS_MAX + GGML_LIGHTNING_INDEXER_LANES_MAX];
            ggml_cpu_fp16_to_fp32(m_row + ic, mask, nk);
            for (int j = nk; j < ng*L; ++j) {
                mask[j] = -INFINITY;
            }
            for (int g0 = 0; g0 < ng; g0 += 2) {
                // the groups of this pair with a cell that is not hidden: their keys in lanes, if they are not yet
                const int g1 = MIN(g0 + 2, ng);
                bool seen[2] = { false, false };
                for (int g = g0; g < g1; ++g) {
                    seen[g - g0] = ggml_lix_seen(ggml_lix_load(mask + g*L));
                    if (!seen[g - g0] || n_live == 0 || g_done[g]) {
                        continue;
                    }
                    const float * rows[GGML_LIGHTNING_INDEXER_LANES_MAX];
                    for (int j = 0; j < L; ++j) {
                        const int ik = ic + g*L + j;
                        if (ik >= ik1) {
                            rows[j] = k_zero;
                            continue;
                        }
                        const char * k_row = (const char *) k->data + ik*nbk2 + s*nbk3;
                        if (k_is_f32) {
                            rows[j] = (const float *) k_row;
                            continue;
                        }
                        float * k_cnv = k_float + (size_t) j*n_embd;
                        switch (k->type) {
                            case GGML_TYPE_F16:  ggml_cpu_fp16_to_fp32((const ggml_fp16_t *) k_row, k_cnv, n_embd); break;
                            case GGML_TYPE_BF16: ggml_cpu_bf16_to_fp32((const ggml_bf16_t *) k_row, k_cnv, n_embd); break;
                            default:             k_to_float(k_row, k_cnv, n_embd);                                   break;
                        }
                        rows[j] = k_cnv;
                    }
                    ggml_lightning_indexer_transpose(n_embd, rows, k_chunk + g*group);
                    g_done[g] = true;
                }
                // the heads against both groups, or against the one that is seen
                ggml_lix_vec score[2] = { ggml_lix_zero(), ggml_lix_zero() };
                if (seen[0] || seen[1]) {
                    const int     g  = seen[0] ? 0 : 1;
                    const float * kt = k_chunk + (g0 + g)*group;
                    for (int i = 0, n_h = 0; i < n_live; i += n_h) {
                        n_h = ggml_lightning_indexer_next(n_live - i);
                        if (seen[0] && seen[1]) {
                            ggml_lightning_indexer_lanes_heads<2>(n_h, n_embd, q_live + i, w_live + i, kt, score);
                        } else {
                            ggml_lightning_indexer_lanes_heads<1>(n_h, n_embd, q_live + i, w_live + i, kt, score + g);
                        }
                    }
                }
                // apply mask
                for (int g = g0; g < g1; ++g) {
                    const int j0   = g*L;
                    const int have = MIN(L, nk - j0);
                    if (!seen[g - g0]) {
                        for (int j = 0; j < have; ++j) {
                            dst_row[ic + j0 + j] = mask[j0 + j];
                        }
                        continue;
                    }
                    const ggml_lix_vec mv  = ggml_lix_load(mask + j0);
                    const ggml_lix_vec out = ggml_lix_hide(mv, ggml_lix_add(score[g - g0], mv));
                    if (have == L) {
                        ggml_lix_store(dst_row + ic + j0, out);
                    } else {
                        float tail[GGML_LIGHTNING_INDEXER_LANES_MAX];
                        ggml_lix_store(tail, out);
                        for (int j = 0; j < have; ++j) {
                            dst_row[ic + j0 + j] = tail[j];
                        }
                    }
                }
            }
        }
    }
}
#endif

// the scores of the tokens [t0, t1) against the keys [ik0, ik1) of stream s
static void ggml_compute_forward_lightning_indexer_tile(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        const int s,
        const int t0,
        const int t1,
        const int ik0,
        const int ik1) {

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    GGML_UNUSED(nbq0);
    GGML_UNUSED(nbk0);
    GGML_UNUSED(nbk1);
    GGML_UNUSED(nbw0);
    GGML_UNUSED(nbw2);
    GGML_UNUSED(nem0);
    GGML_UNUSED(nem1);
    GGML_UNUSED(nem2);
    GGML_UNUSED(nbm0);
    GGML_UNUSED(nbm2);
    GGML_UNUSED(nb0);
    GGML_UNUSED(nb2);

    const int n_embd = q->ne[0];
    const int n_head = q->ne[1];
    const int ith    = params->ith;

    // A cell that the mask hides (-inf) gets -inf without its dot products, and a head of weight 0 is left out (a
    // model pads its heads with such heads up to a count that the backends have kernels for). With finite dot
    // products and weights both give the bits of the full sum: the score starts at +0, adding a zero of either sign
    // leaves it as it is, and a finite score plus -inf is -inf. (An infinite dot product, or a weight that is not
    // finite at a hidden cell, gives NaN in the full sum and does not here.)
    // The sum over the heads is one multiply-add a head in the order of the heads, by the rule stated in front of
    // SSM_CONV.
#if GGML_LIGHTNING_INDEXER_LANES > 1
    if (n_embd <= GGML_LIGHTNING_INDEXER_LANES_N) {
        ggml_compute_forward_lightning_indexer_tile_lanes(params, dst, s, t0, t1, ik0, ik1);
        return;
    }
#endif

    ggml_to_float_t const k_to_float = ggml_get_type_traits(k->type)->to_float;

    // One dot product a head and key. The keys are taken in chunks, every token of the tile through a chunk: a key
    // is converted to float once a chunk and not once a token (F16 and BF16 keys with the backend's own conversion),
    // and only if a token sees it. F32 keys are read in place, one chunk for all of them. The chunk is this thread's
    // work memory.
    const bool k_is_f32 = k->type == GGML_TYPE_F32;
    const int  n_chunk  = k_is_f32 ? MAX(1, ik1 - ik0) : GGML_LIGHTNING_INDEXER_KEYS(n_embd);
    float    * k_chunk  = (float *) GGML_LIGHTNING_INDEXER_WORK_AT(params->wdata, ith, n_embd, n_head);

    for (int ic = ik0; ic < ik1; ic += n_chunk) {
        const int nk = MIN(n_chunk, ik1 - ic);
        bool k_done[GGML_LIGHTNING_INDEXER_KEYS_MAX];
        for (int j = 0; j < GGML_LIGHTNING_INDEXER_KEYS_MAX; ++j) {
            k_done[j] = false;
        }
        for (int t = t0; t < t1; ++t) {
            const float       *   w_row =       (float *) ((char *)   w->data + t*nbw1 +        s*nbw3);
            const ggml_fp16_t *   m_row = (ggml_fp16_t *) ((char *)   m->data + t*nbm1 + (s%nem3)*nbm3);
            float             * dst_row =       (float *) ((char *) dst->data + t*nb1  +        s*nb3 );
            const char        *   q_tok =                      (char *)   q->data + t*nbq2 +        s*nbq3;
            for (int j = 0; j < nk; ++j) {
                const int ik = ic + j;
                const float mask = GGML_CPU_FP16_TO_FP32(m_row[ik]);
                if (mask == -INFINITY) {
                    dst_row[ik] = mask;
                    continue;
                }
                const char  * k_row = (const char *) k->data + ik*nbk2 + s*nbk3;
                const float * k_f32 = (const float *) k_row;
                if (!k_is_f32) {
                    float * k_cnv = k_chunk + (size_t) j*n_embd;
                    if (!k_done[j]) {
                        switch (k->type) {
                            case GGML_TYPE_F16:  ggml_cpu_fp16_to_fp32((const ggml_fp16_t *) k_row, k_cnv, n_embd); break;
                            case GGML_TYPE_BF16: ggml_cpu_bf16_to_fp32((const ggml_bf16_t *) k_row, k_cnv, n_embd); break;
                            default:             k_to_float(k_row, k_cnv, n_embd);                                   break;
                        }
                        k_done[j] = true;
                    }
                    k_f32 = k_cnv;
                }
                float score = 0.0f;
                for (int h = 0; h < n_head; ++h) {
                    if (w_row[h] == 0.0f) {
                        continue;
                    }
                    // dot product of q and k for head h
                    float qk = 0.0f;
                    const float * q_row = (const float *) (q_tok + h*nbq1);
                    ggml_vec_dot_f32(n_embd, &qk, 0, q_row, 0, k_f32, 0, 1);
                    // ReLU and weights (prescaled)
                    score = ggml_madd_f32(MAX(qk, 0.0f), w_row[h], score);
                }
                // apply mask
                dst_row[ik] = score + mask;
            }
        }
    }
}

void ggml_compute_forward_lightning_indexer(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(   q->type == GGML_TYPE_F32);
    GGML_ASSERT(   w->type == GGML_TYPE_F32);
    GGML_ASSERT(   m->type == GGML_TYPE_F16);

    GGML_ASSERT(dst->nb[0] == ggml_type_size(dst->type));
    GGML_ASSERT(  q->nb[0] == ggml_type_size(  q->type));
    GGML_ASSERT(  k->nb[0] == ggml_type_size(  k->type));
    GGML_ASSERT(  w->nb[0] == ggml_type_size(  w->type));
    GGML_ASSERT(  m->nb[0] == ggml_type_size(  m->type));

    const int n_embd    = q->ne[0];
    const int n_head    = q->ne[1];
    const int n_tokens  = q->ne[2];
    const int n_stream  = q->ne[3];
    const int n_kv      = k->ne[2];

    GGML_ASSERT((k->type == GGML_TYPE_F32 || ggml_get_type_traits(k->type)->to_float) && "lightning indexer: unsupported K-type");

    const int ith = params->ith;
    const int nth = params->nth;

    // One token (or a machine with NUMA nodes, as for the other ops that share out chunks): each thread takes its
    // share of the keys.
    if (n_tokens == 1 || ggml_is_numa()) {
        // rows per thread
        const int dr = (n_kv + nth - 1)/nth;

        // row range for this thread
        const int ir0 = dr*ith;
        const int ir1 = MIN(ir0 + dr, n_kv);

        for (int s = 0; s < n_stream; ++s) {
            ggml_compute_forward_lightning_indexer_tile(params, dst, s, 0, n_tokens, ir0, ir1);
        }
        return;
    }

    // Several tokens: tiles of tokens and keys, and a thread takes the next tile when it has finished one. The mask
    // of a prompt hides a different number of cells from every key (all tokens see the first keys, few see the
    // last), so equal shares of the keys are unequal shares of the work.
    // A tile has the tokens whose queries fill 512 KB, and a chunk of keys or fewer, in whole pairs of groups: about
    // 16 tiles a thread.
    const int n_tt = MAX(1, MIN(n_tokens, 131072/MAX(1, n_embd*n_head)));
    const int n_tb = (n_tokens + n_tt - 1)/n_tt;
    const int n_kc_want = MAX(1, (16*nth + n_tb*n_stream - 1)/MAX(1, n_tb*n_stream));
    const int n_kt = GGML_PAD(MAX(1, MIN(GGML_LIGHTNING_INDEXER_KEYS(n_embd), (n_kv + n_kc_want - 1)/n_kc_want)),
            2*GGML_LIGHTNING_INDEXER_LANES);
    const int n_kc = (n_kv + n_kt - 1)/n_kt;
    const int n_tiles = n_stream*n_tb*n_kc;

    if (ith == 0) {
        // the first tiles are the threads' own, by their numbers
        ggml_threadpool_chunk_set(params->threadpool, nth);
    }

    ggml_barrier(params->threadpool);

    int tile = ith;

    while (tile < n_tiles) {
        const int kc = tile%n_kc;
        const int tb = (tile/n_kc)%n_tb;
        const int s  = tile/(n_kc*n_tb);

        ggml_compute_forward_lightning_indexer_tile(params, dst, s,
                tb*n_tt, MIN((tb + 1)*n_tt, n_tokens),
                kc*n_kt, MIN((kc + 1)*n_kt, n_kv));

        tile = ggml_threadpool_chunk_add(params->threadpool, 1);
    }
}

// ggml_compute_forward_fp8_round

// x is in [-448, 448]: round to the nearest e4m3 value, ties to even (3 mantissa bits, normals from 2^-6, subnormals
// in steps of 2^-9)
static inline float ggml_fp8_e4m3_rne(float x) {
    const float a = fabsf(x);
    if (a == 0.0f) {
        return 0.0f;
    }
    int e;
    frexpf(a, &e);
    const int   ex   = e - 1 < -6 ? -6 : e - 1;
    const float step = ldexpf(1.0f, ex - 3);
    return copysignf(nearbyintf(a / step) * step, x);
}

void ggml_compute_forward_fp8_round(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous_rows(src0) && ggml_is_contiguous(dst));

    const int   group      = ggml_get_op_params_i32(dst, 0);
    const float amax_floor = ggml_get_op_params_f32(dst, 1);

    GGML_TENSOR_UNARY_OP_LOCALS

    const int64_t nr  = ne01*ne02*ne03;
    const int64_t dr  = (nr + params->nth - 1)/params->nth;
    const int64_t ir0 = dr*params->ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i3 = ir/(ne02*ne01);
        const int64_t i2 = (ir - i3*ne02*ne01)/ne01;
        const int64_t i1 = ir - i3*ne02*ne01 - i2*ne01;

        const float * x = (const float *) ((const char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03);
        float       * y = (float       *) ((char       *) dst->data  + i1*nb1  + i2*nb2  + i3*nb3);

        for (int64_t g0 = 0; g0 < ne00; g0 += group) {
            float amax = 0.0f;
            for (int64_t i = g0; i < g0 + group; ++i) {
                amax = fmaxf(amax, fabsf(x[i]));
            }
            amax = fmaxf(amax, amax_floor);

            // the scale rounded up to a power of two on its bits, as the lab's kernels do
            float scale = amax / 448.0f;
            uint32_t bits;
            memcpy(&bits, &scale, sizeof(bits));
            bits = (bits + 0x007FFFFFu) & 0x7F800000u;
            memcpy(&scale, &bits, sizeof(bits));
            const float inv = scale == 0.0f ? 0.0f : 1.0f/scale;

            for (int64_t i = g0; i < g0 + group; ++i) {
                float q = x[i]*inv;
                q = q < -448.0f ? -448.0f : (q > 448.0f ? 448.0f : q);
                y[i] = ggml_fp8_e4m3_rne(q)*scale;
            }
        }
    }
}

// ggml_compute_forward_rel_bias_mask
//
// A row of the result is taken in pieces. The mask of a piece is converted once for the heads of its token, and its
// bins are split into runs, because few CPUs have a gather that is faster than a scalar loop: the cells of a sequence,
// in the order of their positions, have bins that fall by one from cell to cell, and the cells without a distance (empty,
// of a later position, too far away) all have the bin past the table.

#define GGML_REL_BIAS_PIECE 256

struct ggml_rel_bias_run {
    int32_t i0;   // the first cell, in the piece
    int32_t n;    // the cells
    int32_t bin;  // the bin of the first cell
    int32_t step; // 1: the bins fall by one from cell to cell, all of them in the table; 0: all the same bin
};

// splits n cells into runs, checks that every bin is in [0, n_bins], returns the number of runs
static int ggml_rel_bias_runs(const int32_t * bins, const int32_t n, const int64_t n_bins, ggml_rel_bias_run * runs) {
    int n_runs = 0;
    for (int32_t i0 = 0; i0 < n; ) {
        const int32_t bin  = bins[i0];
        const int32_t step = bin > 0 && bin < n_bins && i0 + 1 < n && bins[i0 + 1] == bin - 1 ? 1 : 0;

        // sixteen cells at a time, then one at a time
        int32_t i = i0 + 1;
        for (; i + 16 <= n; i += 16) {
            int32_t diff = 0;
            for (int32_t l = 0; l < 16; ++l) {
                diff |= bins[i + l] ^ (bin - step*(i + l - i0));
            }
            if (diff != 0) {
                break;
            }
        }
        while (i < n && bins[i] == bin - step*(i - i0)) {
            i++;
        }

        GGML_ASSERT(bin <= n_bins && bin - step*(i - 1 - i0) >= 0);

        runs[n_runs++] = { i0, i - i0, bin, step };
        i0 = i;
    }
    return n_runs;
}

static inline void ggml_rel_bias_row_to_f32(const ggml_fp16_t * x, float * y, const int64_t n) {
    ggml_cpu_fp16_to_fp32(x, y, n);
}

static inline void ggml_rel_bias_row_to_f32(const float * x, float * y, const int64_t n) {
    memcpy(y, x, n*sizeof(float));
}

static inline void ggml_rel_bias_row_from_f32(const float * x, ggml_fp16_t * y, const int64_t n) {
    ggml_cpu_fp32_to_fp16(x, y, n);
}

static inline void ggml_rel_bias_row_from_f32(const float * x, float * y, const int64_t n) {
    memcpy(y, x, n*sizeof(float));
}

template <typename mask_t, typename dst_t>
static void ggml_compute_forward_rel_bias_mask_impl(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * table = dst->src[0];
    const ggml_tensor * idx   = dst->src[1];
    const ggml_tensor * mask  = dst->src[2];
    const ggml_tensor * sinks = dst->src[3]; // optional

    const int64_t n_kv   = dst->ne[0];
    const int64_t n_tq   = dst->ne[1]; // tokens per stream
    const int64_t n_head = dst->ne[2];
    const int64_t n_bins = table->ne[0];
    const int64_t n_rows = n_tq*dst->ne[3]; // tokens of all streams

    const size_t nbt = table->nb[0];
    const size_t nbi = idx->nb[0];
    const size_t nbm = mask->nb[0];

    // the rows of the result, the heads of a token next to each other, split evenly over the threads: a single token is
    // split over its heads
    const int64_t nr  = n_rows*n_head;
    const int64_t dr  = (nr + params->nth - 1)/params->nth;
    const int64_t ir0 = MIN(dr*params->ith, nr);
    const int64_t ir1 = MIN(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ) {
        const int64_t t  = ir / n_head;
        const int64_t s  = t / n_tq;
        const int64_t j  = t - s*n_tq;
        const int64_t h0 = ir - t*n_head;
        const int64_t h1 = MIN(h0 + (ir1 - ir), n_head);
        ir += h1 - h0;

        const char * idx_row  = (const char *) idx->data  + t*idx->nb[1];
        const char * mask_row = (const char *) mask->data + j*mask->nb[1] + s*mask->nb[3];
        const char * tab_tok  = (const char *) table->data + t*table->nb[2];

        for (int64_t k0 = 0; k0 < n_kv; k0 += GGML_REL_BIAS_PIECE) {
            const int32_t n = (int32_t) MIN((int64_t) GGML_REL_BIAS_PIECE, n_kv - k0);

            int32_t           bins[GGML_REL_BIAS_PIECE];
            float             fm  [GGML_REL_BIAS_PIECE];
            ggml_rel_bias_run runs[GGML_REL_BIAS_PIECE];

            if (nbi == sizeof(int32_t)) {
                memcpy(bins, idx_row + k0*nbi, n*sizeof(int32_t));
            } else {
                for (int32_t i = 0; i < n; ++i) {
                    bins[i] = *(const int32_t *) (idx_row + (k0 + i)*nbi);
                }
            }
            if (nbm == sizeof(mask_t)) {
                ggml_rel_bias_row_to_f32((const mask_t *) mask_row + k0, fm, n);
            } else {
                for (int32_t i = 0; i < n; ++i) {
                    ggml_rel_bias_row_to_f32((const mask_t *) (mask_row + (k0 + i)*nbm), fm + i, 1);
                }
            }

            const int n_runs = ggml_rel_bias_runs(bins, n, n_bins, runs);

            for (int64_t h = h0; h < h1; ++h) {
                const char * tab = tab_tok + h*table->nb[1];

                // the gathered bias (the bin past the table is an implicit zero)
                float v[GGML_REL_BIAS_PIECE];
                if (n_runs > n/4 && nbt == sizeof(float)) {
                    // too many short runs
                    const float * ft = (const float *) tab;
                    for (int32_t i = 0; i < n; ++i) {
                        v[i] = bins[i] < n_bins ? ft[bins[i]] : 0.0f;
                    }
                } else {
                    for (int r = 0; r < n_runs; ++r) {
                        const ggml_rel_bias_run & run = runs[r];

                        float * vr = v + run.i0;
                        if (run.step == 0) {
                            const float bias = run.bin < n_bins ? *(const float *) (tab + run.bin*nbt) : 0.0f;
                            for (int32_t i = 0; i < run.n; ++i) {
                                vr[i] = bias;
                            }
                        } else if (nbt == sizeof(float)) {
                            const float * ft = (const float *) tab + run.bin;
                            for (int32_t i = 0; i < run.n; ++i) {
                                vr[i] = ft[-i];
                            }
                        } else {
                            for (int32_t i = 0; i < run.n; ++i) {
                                vr[i] = *(const float *) (tab + (run.bin - i)*nbt);
                            }
                        }
                    }
                }

                // minus the sink logit of this head and token (as ggml_sub on the table did it): one f32 subtraction
                if (sinks) {
                    const float sink = *(const float *) ((const char *) sinks->data + h*sinks->nb[0] + t*sinks->nb[1]);
                    for (int32_t i = 0; i < n; ++i) {
                        v[i] = v[i] - sink;
                    }
                }

                // the f32 add of the bias and the mask, then one rounding to the type of dst
                for (int32_t i = 0; i < n; ++i) {
                    v[i] = v[i] + fm[i];
                }

                dst_t * dst_row = (dst_t *) ((char *) dst->data + j*dst->nb[1] + h*dst->nb[2] + s*dst->nb[3]);
                ggml_rel_bias_row_from_f32(v, dst_row + k0, n);
            }
        }
    }
}

void ggml_compute_forward_rel_bias_mask(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * mask = dst->src[2];

    GGML_ASSERT(dst->nb[0] == ggml_type_size(dst->type));

    if (mask->type == GGML_TYPE_F16) {
        if (dst->type == GGML_TYPE_F16) {
            ggml_compute_forward_rel_bias_mask_impl<ggml_fp16_t, ggml_fp16_t>(params, dst);
        } else {
            ggml_compute_forward_rel_bias_mask_impl<ggml_fp16_t, float>(params, dst);
        }
    } else {
        if (dst->type == GGML_TYPE_F16) {
            ggml_compute_forward_rel_bias_mask_impl<float, ggml_fp16_t>(params, dst);
        } else {
            ggml_compute_forward_rel_bias_mask_impl<float, float>(params, dst);
        }
    }
}

// ggml_compute_forward_clip_rows
//
// bit for bit with the CPU chain it replaces (ggml_mul, ggml_sqr, ggml_sum_rows, ggml_sqrt, ggml_scale_bias, ggml_fill,
// ggml_div, ggml_clamp, ggml_mul [, ggml_mul]): every value is rounded where that chain stores it, the sum of the
// squares is ggml_vec_sum_f32's (in double, sequential, one rounding) and the scale_bias is ggml_vec_mad1_f32's. The
// row is computed in dst itself (dst never aliases a source).

// the sum of the squares of a row as ggml_vec_sum_f32 takes it, one chain of double adds in the order of the row, rounded once.
// The squares are summed in lanes, as in ggml_rms_norm_mean: when both ends of a range twice as wide as the two sums can lie
// apart round to the same float, it is the chain's. Rows so short that the lanes save nothing take the chain
static float ggml_clip_rows_sum_sq(const int64_t n, const float * x) {
    constexpr int64_t n_lanes = 16;

    if (n >= 2*n_lanes) {
        ggml_float sums[n_lanes] = {};

        int64_t i = 0;
        for (; i + n_lanes <= n; i += n_lanes) {
            for (int64_t l = 0; l < n_lanes; ++l) {
                sums[l] += (ggml_float) (x[i + l]*x[i + l]);
            }
        }

        ggml_float sum = 0.0;
        for (int64_t l = 0; l < n_lanes; ++l) {
            sum += sums[l];
        }
        for (; i < n; ++i) {
            sum += (ggml_float) (x[i]*x[i]);
        }

        const ggml_float d  = sum*n*0x1p-51;
        const float      lo = (float) (sum - d);
        const float      hi = (float) (sum + d);
        if (lo == hi) {
            return lo;
        }
        // a rounding boundary of the float is in the range (or the sum is not finite)
    }

    ggml_float sum = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        sum += (ggml_float) (x[i]*x[i]);
    }
    return (float) sum;
}

// y = y*c for a row of n values, c a row of nc values that is repeated along it
static void ggml_clip_rows_mul(const int64_t n, float * y, const int64_t nc, const float * c) {
    if (nc == 1) {
        ggml_vec_scale_f32((int) n, y, c[0]);
        return;
    }
    for (int64_t i0 = 0; i0 < n; i0 += nc) {
        for (int64_t i = 0; i < nc; ++i) {
            y[i0 + i] = y[i0 + i] * c[i];
        }
    }
}

void ggml_compute_forward_clip_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0  = dst->src[0];
    const ggml_tensor * scale = dst->src[1]; // optional
    const ggml_tensor * post  = dst->src[2]; // optional

    GGML_ASSERT(src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->nb[0] == sizeof(float) && src0->nb[0] == sizeof(float));

    const float threshold = ggml_get_op_params_f32(dst, 0);
    const float eps       = ggml_get_op_params_f32(dst, 1);

    GGML_TENSOR_UNARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nr = ne01*ne02*ne03;

    const int64_t dr  = (nr + nth - 1)/nth;
    const int64_t ir0 = MIN(dr*ith, nr);
    const int64_t ir1 = MIN(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne02*ne01);
        const int64_t i02 = (ir - i03*ne02*ne01)/ne01;
        const int64_t i01 = ir - i03*ne02*ne01 - i02*ne01;

        const float * x = (const float *) ((const char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
        float       * y = (float *)       ((char *)       dst->data  + i01*nb1  + i02*nb2  + i03*nb3);

        // y = x, or x * scale (ggml_mul)
        memcpy(y, x, ne00*sizeof(float));
        if (scale) {
            const float * c = (const float *) ((const char *) scale->data + (i01 % scale->ne[1])*scale->nb[1] +
                    (i02 % scale->ne[2])*scale->nb[2] + (i03 % scale->ne[3])*scale->nb[3]);
            ggml_clip_rows_mul(ne00, y, scale->ne[0], c);
        }

        // the squares (ggml_sqr, stored as f32), summed as ggml_vec_sum_f32 does (ggml_sum_rows)
        const float s = ggml_clip_rows_sum_sq(ne00, y);

        // ggml_sqrt, then ggml_scale_bias(n, 1, eps) with the scale op's own helper
        const float n = sqrtf(s);
        float d;
        ggml_vec_mad1_f32(1, &d, &n, 1.0f, eps);

        // ggml_div(ggml_fill(n, threshold), d), then ggml_clamp(f, 0, 1)
        float f = threshold / d;
        f = MAX(MIN(f, 1.0f), 0.0f);

        // ggml_mul(y, f)
        ggml_vec_scale_f32((int) ne00, y, f);

        // ggml_mul(o, post)
        if (post) {
            const float * p = (const float *) ((const char *) post->data + (i01 % post->ne[1])*post->nb[1] +
                    (i02 % post->ne[2])*post->nb[2] + (i03 % post->ne[3])*post->nb[3]);
            ggml_clip_rows_mul(ne00, y, post->ne[0], p);
        }
    }
}

// Inkling's fused ops: the element-wise steps that are separate graph nodes in the chains they replace must round on
// their own, never fused into a multiply-add (GCC contracts across statements by default in GNU mode with FMA): these
// helpers are compiled without contraction and not inlined. Clang contracts within one expression only, MSVC not at all.
#if defined(__GNUC__) && !defined(__clang__)
#define GGML_FUSE_NO_CONTRACT __attribute__((optimize("-ffp-contract=off"), noinline))
#elif defined(_MSC_VER)
#define GGML_FUSE_NO_CONTRACT __declspec(noinline)
#else
#define GGML_FUSE_NO_CONTRACT __attribute__((noinline))
#endif

// these ops take a row in pieces of this many elements, their intermediate values on the stack
#define GGML_FUSE_PIECE 256

#if !defined(GGML_MADD_VEC) && !defined(GGML_MADD_FMAF)
// y[i] = x[i]*w[i], or x[i]*v with w == NULL, each product rounded to float. A function of its own: a compiler that saw
// these products next to the adds that follow them could make fused multiply-adds of the two.
static GGML_MADD_NOINLINE void ggml_fuse_mul(const int64_t n, float * GGML_RESTRICT y, const float * GGML_RESTRICT x, const float * GGML_RESTRICT w, const float v) {
    for (int64_t i = 0; i < n; ++i) {
        y[i] = x[i]*(w ? w[i] : v);
    }
}
#endif

// sum[i] = x[i]*w[i] + sum[i] for n elements (at most GGML_FUSE_PIECE); with w == NULL, sum[i] = x[i]*v + sum[i].
// One multiply-add an element, by the rule in front of SSM_CONV.
static inline void ggml_fuse_madd(const int64_t n, float * sum, const float * x, const float * w, const float v) {
#if defined(GGML_MADD_VEC)
    const GGML_F32_VEC vv = GGML_F32_VEC_SET1(v);

    int64_t i = 0;
    for (; i + GGML_F32_EPR <= n; i += GGML_F32_EPR) {
        const GGML_F32_VEC vs = GGML_F32_VEC_LOAD(sum + i);
        const GGML_F32_VEC vx = GGML_F32_VEC_LOAD(x + i);
        const GGML_F32_VEC vw = w ? GGML_F32_VEC_LOAD(w + i) : vv;
        GGML_F32_VEC_STORE(sum + i, GGML_F32_VEC_FMA(vs, vx, vw));
    }
    // the last elements go through padded copies: every element sees the same vector operation
    if (i < n) {
        float ts[GGML_F32_EPR] = { 0.0f };
        float tx[GGML_F32_EPR] = { 0.0f };
        float tw[GGML_F32_EPR] = { 0.0f };
        for (int64_t l = 0; i + l < n; ++l) {
            ts[l] = sum[i + l];
            tx[l] = x[i + l];
            tw[l] = w ? w[i + l] : v;
        }
        GGML_F32_VEC_STORE(ts, GGML_F32_VEC_FMA(GGML_F32_VEC_LOAD(ts), GGML_F32_VEC_LOAD(tx), GGML_F32_VEC_LOAD(tw)));
        for (int64_t l = 0; i + l < n; ++l) {
            sum[i + l] = ts[l];
        }
    }
#elif defined(GGML_MADD_FMAF)
    if (w) {
        for (int64_t i = 0; i < n; ++i) {
            sum[i] = fmaf(x[i], w[i], sum[i]);
        }
    } else {
        for (int64_t i = 0; i < n; ++i) {
            sum[i] = fmaf(x[i], v, sum[i]);
        }
    }
#else
    float prod[GGML_FUSE_PIECE];
    ggml_fuse_mul(n, prod, x, w, v);
    for (int64_t i = 0; i < n; ++i) {
        sum[i] += prod[i];
    }
#endif
}

// The share of a thread in an op over tokens x channels: some of the tokens when there are enough of them, else some of
// the channels of every token (in cache lines).
struct ggml_fuse_share {
    int64_t t0, t1; // the tokens
    int64_t c0, c1; // the channels
};

static bool ggml_fuse_split_tokens(const int64_t n_tokens, const int nth) {
    return n_tokens >= 4*nth;
}

static ggml_fuse_share ggml_fuse_get_share(const ggml_compute_params * params, const int64_t n_tokens, const int64_t n_channels) {
    const int64_t ith = params->ith;
    const int64_t nth = params->nth;
    if (ggml_fuse_split_tokens(n_tokens, params->nth)) {
        return { n_tokens*ith/nth, n_tokens*(ith + 1)/nth, 0, n_channels };
    }
    const int64_t dc = GGML_PAD((n_channels + nth - 1)/nth, CACHE_LINE_SIZE_F32);
    return { 0, n_tokens, MIN(dc*ith, n_channels), MIN(dc*(ith + 1), n_channels) };
}

// ggml_compute_forward_short_conv
//
// bit for bit with the CPU chain ggml_concat(past, x^T), ggml_ssm_conv, [ggml_cont(transpose(window)), ggml_mul(window,
// tap), ggml_add] x n_conv, ggml_add(x, y), ggml_scale [, ggml_add(residual, v)]: the conv sum follows the rule of
// ssm_conv (one multiply-add a tap, in tap order), every later step rounds on its own (GGML_FUSE_NO_CONTRACT)

// the taps, one lag: y = y + fl(window*tap), the ggml_mul then the ggml_add
GGML_FUSE_NO_CONTRACT
static void ggml_short_conv_add_tap(const int64_t n, float * GGML_RESTRICT y, const float * GGML_RESTRICT window, const float tap) {
    for (int64_t i = 0; i < n; ++i) {
        const float term = window[i] * tap;
        y[i] = y[i] + term;
    }
}

// ggml_add(x, y), ggml_scale, ggml_add(residual, v)
GGML_FUSE_NO_CONTRACT
static void ggml_short_conv_tail(const int64_t n, float * GGML_RESTRICT y, const float * GGML_RESTRICT x, const float * GGML_RESTRICT residual, const float scale) {
    if (residual) {
        for (int64_t i = 0; i < n; ++i) {
            float v = x[i] + y[i];
            v = v * scale;
            y[i] = residual[i] + v;
        }
    } else {
        for (int64_t i = 0; i < n; ++i) {
            const float v = x[i] + y[i];
            y[i] = v * scale;
        }
    }
}

// n channels of nk values each, nb bytes from channel to channel -> nk rows of the n channels, GGML_FUSE_PIECE apart
static void ggml_short_conv_turn(const int64_t n, const int64_t nk, float * GGML_RESTRICT rows, const void * GGML_RESTRICT channels, const size_t nb) {
    const float * GGML_RESTRICT c = (const float *) channels;
    if (nk == 4 && nb == 4*sizeof(float)) {
        for (int64_t i = 0; i < n; ++i) {
            rows[0*GGML_FUSE_PIECE + i] = c[4*i + 0];
            rows[1*GGML_FUSE_PIECE + i] = c[4*i + 1];
            rows[2*GGML_FUSE_PIECE + i] = c[4*i + 2];
            rows[3*GGML_FUSE_PIECE + i] = c[4*i + 3];
        }
    } else if (nk == 3 && nb == 3*sizeof(float)) {
        for (int64_t i = 0; i < n; ++i) {
            rows[0*GGML_FUSE_PIECE + i] = c[3*i + 0];
            rows[1*GGML_FUSE_PIECE + i] = c[3*i + 1];
            rows[2*GGML_FUSE_PIECE + i] = c[3*i + 2];
        }
    } else {
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t k = 0; k < nk; ++k) {
                rows[k*GGML_FUSE_PIECE + i] = *(const float *) ((const char *) channels + i*nb + k*sizeof(float));
            }
        }
    }
}

// and back: rows[k][i] -> channels[i*nk + k]
static void ggml_short_conv_turn_back(const int64_t n, const int64_t nk, float * GGML_RESTRICT channels, const float * const * rows) {
    if (nk == 3) {
        const float * GGML_RESTRICT r0 = rows[0];
        const float * GGML_RESTRICT r1 = rows[1];
        const float * GGML_RESTRICT r2 = rows[2];
        for (int64_t i = 0; i < n; ++i) {
            channels[3*i + 0] = r0[i];
            channels[3*i + 1] = r1[i];
            channels[3*i + 2] = r2[i];
        }
    } else {
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t k = 0; k < nk; ++k) {
                channels[i*nk + k] = rows[k][i];
            }
        }
    }
}

void ggml_compute_forward_short_conv(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * past     = dst->src[0];
    const ggml_tensor * x        = dst->src[1];
    const ggml_tensor * w        = dst->src[2];
    const ggml_tensor * taps     = dst->src[3]; // optional
    const ggml_tensor * residual = dst->src[4]; // optional

    const float scale = ggml_get_op_params_f32(dst, 0);

    const int64_t n_conv   = w->ne[0];
    const int64_t n_past   = n_conv - 1;
    const int64_t C        = w->ne[1];
    const int64_t n_seqs   = past->ne[2];
    const int64_t n_tokens = x->ne[1];

    // a graph that was cut to nothing after it was made: ggml_short_conv() has at least one sequence
    if (n_seqs == 0) {
        return;
    }

    const int64_t n_t      = n_tokens/n_seqs;
    const int64_t H        = taps ? taps->ne[0]/n_conv : 1;
    const int64_t cph      = C/H;

    GGML_ASSERT(dst->nb[0] == sizeof(float) && dst->nb[1] == C*sizeof(float));

    const ggml_fuse_share share = ggml_fuse_get_share(params, n_tokens, C);

    // The channels of the share are taken in pieces. The weights and the past of a piece are turned, so that the values of
    // its channels lie next to each other as they do in the rows of x: every step is then a loop over the channels.
    std::vector<float>         turned((n_conv + n_past)*GGML_FUSE_PIECE);
    std::vector<const float *> rows(n_conv);
    float * wt = turned.data();
    float * pt = wt + n_conv*GGML_FUSE_PIECE;

    for (int64_t c0 = share.c0; c0 < share.c1; c0 += GGML_FUSE_PIECE) {
        const int64_t n = MIN((int64_t) GGML_FUSE_PIECE, share.c1 - c0);

        ggml_short_conv_turn(n, n_conv, wt, (const char *) w->data + c0*w->nb[1], w->nb[1]);

        int64_t s_past = -1; // the sequence whose past is in pt

        for (int64_t t = share.t0; t < share.t1; ++t) {
            const int64_t s = t / n_t;
            const int64_t j = t - s*n_t;

            if (j < n_past && s_past != s) {
                ggml_short_conv_turn(n, n_past, pt, (const char *) past->data + c0*past->nb[1] + s*past->nb[2], past->nb[1]);
                s_past = s;
            }

            // the inputs of this token, the oldest first: the past, then x
            for (int64_t k = 0; k < n_conv; ++k) {
                const int64_t i = k + j;
                rows[k] = i < n_past ? pt + i*GGML_FUSE_PIECE :
                    (const float *) ((const char *) x->data + (s*n_t + i - n_past)*x->nb[1]) + c0;
            }

            float * y = (float *) ((char *) dst->data + t*dst->nb[1]) + c0;

            // ggml_ssm_conv
            memset(y, 0, n*sizeof(float));
            for (int64_t k = 0; k < n_conv; ++k) {
                ggml_fuse_madd(n, y, rows[k], wt + k*GGML_FUSE_PIECE, 0.0f);
            }

            // the taps of each head, lag by lag
            if (taps) {
                const float * tr = (const float *) ((const char *) taps->data + t*taps->nb[1]);
                for (int64_t i = 0; i < n; ) {
                    const int64_t h = (c0 + i)/cph;
                    const int64_t m = MIN((h + 1)*cph - (c0 + i), n - i);
                    for (int64_t l = 0; l < n_conv; ++l) {
                        ggml_short_conv_add_tap(m, y + i, rows[n_conv - 1 - l] + i, tr[h*n_conv + l]);
                    }
                    i += m;
                }
            }

            // ggml_add(x, y), ggml_scale, [ggml_add(residual, v)]
            ggml_short_conv_tail(n, y, rows[n_conv - 1],
                    residual ? (const float *) ((const char *) residual->data + t*residual->nb[1]) + c0 : nullptr, scale);

            // the new state of a sequence, with its last token: the last n_past inputs
            if (j == n_t - 1) {
                float * state = (float *) ((char *) dst->data + n_tokens*dst->nb[1]) + (s*C + c0)*n_past;
                ggml_short_conv_turn_back(n, n_past, state, rows.data() + 1);
            }
        }
    }
}

// ggml_compute_forward_depth_mix
//
// Per token: the rms_norm of the k states (the row of ggml_compute_forward_rms_norm_f32), their scores (ggml_vec_dot_f32
// of a normalized state and a query), the softmax over the states (the row of ggml_compute_forward_soft_max_f32 without
// mask and sinks) and the weighted sum of the normalized states, one multiply-add a state in the order of the states
// (the rule of ssm_conv).

// work: for every token on its way the k normalized states, each followed by its Q scores, in cache lines of their own
static int64_t ggml_depth_mix_state_size(const int64_t d, const int64_t Q) {
    return GGML_PAD(d, CACHE_LINE_SIZE_F32) + GGML_PAD(Q, CACHE_LINE_SIZE_F32);
}

size_t ggml_compute_forward_depth_mix_work_size(const ggml_tensor * dst, const int nth) {
    const int64_t T = dst->ne[2];
    const int     k = ggml_get_op_params_i32(dst, 2);
    return CACHE_LINE_SIZE + sizeof(float)*(ggml_fuse_split_tokens(T, nth) ? nth : T)*k*ggml_depth_mix_state_size(dst->ne[0], dst->ne[1]);
}

void ggml_compute_forward_depth_mix(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * query = dst->src[0];

    const float eps   = ggml_get_op_params_f32(dst, 0);
    const float scale = ggml_get_op_params_f32(dst, 1);
    const int   k     = ggml_get_op_params_i32(dst, 2);

    const int64_t d = dst->ne[0];
    const int64_t Q = dst->ne[1];
    const int64_t T = dst->ne[2];

    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(query));
    GGML_ASSERT(k >= 1 && k < GGML_MAX_SRC);
    GGML_ASSERT(params->wsize >= ggml_compute_forward_depth_mix_work_size(dst, params->nth));

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t size = ggml_depth_mix_state_size(d, Q);
    float * work = (float *) GGML_PAD((uintptr_t) params->wdata, CACHE_LINE_SIZE);

    // state j of token t: y = the normalized state, the scores behind it
    auto norm_state = [&](const int64_t t, const int64_t j, float * y) {
        const ggml_tensor * src = dst->src[1 + j];
        const float * x = (const float *) ((const char *) src->data + t*src->nb[1]);

        const float mean = ggml_rms_norm_mean(d, x);
        const float rs   = 1.0f/sqrtf(mean + eps);

        memcpy(y, x, d*sizeof(float));
        ggml_vec_scale_f32((int) d, y, rs);

        float * scores = y + GGML_PAD(d, CACHE_LINE_SIZE_F32);
        for (int64_t q = 0; q < Q; ++q) {
            ggml_vec_dot_f32((int) d, scores + q, 0, y, 0, (const float *) query->data + q*d, 0, 1);
        }
    };

    // channels c0 .. c1 of the outputs of token t from its k normalized states
    auto mix_states = [&](const int64_t t, const int64_t c0, const int64_t c1, const float * y) {
        const float * scores = y + GGML_PAD(d, CACHE_LINE_SIZE_F32);
        for (int64_t q = 0; q < Q; ++q) {
            float wp[GGML_MAX_SRC];
            float p [GGML_MAX_SRC];

            for (int j = 0; j < k; ++j) {
                wp[j] = scores[j*size + q];
            }
            ggml_vec_scale_f32(k, wp, scale);

            float max = -INFINITY;
            ggml_vec_max_f32(k, &max, wp);

            ggml_float sum = ggml_vec_soft_max_f32(k, p, wp, max);
            assert(sum > 0.0);

            sum = 1.0/sum;
            ggml_vec_scale_f32(k, p, sum);

            float * out = (float *) dst->data + (t*Q + q)*d;
            for (int64_t c = c0; c < c1; c += GGML_FUSE_PIECE) {
                const int64_t n = MIN((int64_t) GGML_FUSE_PIECE, c1 - c);
                memset(out + c, 0, n*sizeof(float));
                for (int j = 0; j < k; ++j) {
                    ggml_fuse_madd(n, out + c, y + j*size + c, NULL, p[j]);
                }
            }
        }
    };

    const ggml_fuse_share share = ggml_fuse_get_share(params, T, d);

    if (ggml_fuse_split_tokens(T, nth)) {
        float * y = work + ith*k*size;
        for (int64_t t = share.t0; t < share.t1; ++t) {
            for (int j = 0; j < k; ++j) {
                norm_state(t, j, y + j*size);
            }
            mix_states(t, 0, d, y);
        }
        return;
    }

    // few tokens: the threads share the states, then the channels
    for (int64_t r = k*T*ith/nth; r < k*T*(ith + 1)/nth; ++r) {
        norm_state(r/k, r % k, work + r*size);
    }
    ggml_barrier(params->threadpool);

    for (int64_t t = 0; t < T; ++t) {
        mix_states(t, share.c0, share.c1, work + t*k*size);
    }
}

// ggml_compute_forward_situ
//
// bit for bit with the CPU chain: its element-wise expressions on the same float values (the scales multiply by their op
// parameter), tanh and the sigmoid from the functions of its unary ops, whose results do not depend on where an element is
// in its row; no multiply feeds an add, so contraction cannot change a result

void ggml_compute_forward_situ(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * gate_up = dst->src[0];
    const ggml_tensor * signs   = dst->src[1]; // optional

    const float beta     = ggml_get_op_params_f32(dst, 0);
    const float inv_beta = ggml_get_op_params_f32(dst, 1);
    const float lb       = ggml_get_op_params_f32(dst, 2);
    const float inv_lb   = ggml_get_op_params_f32(dst, 3);

    const int64_t n_ff = dst->ne[0];
    const int64_t nr   = dst->ne[1]*dst->ne[2];

    GGML_ASSERT(ggml_is_contiguous(dst));

    const float * sg = signs ? (const float *) signs->data : nullptr;

    const int ith = params->ith;
    const int nth = params->nth;

    for (int64_t r = ith; r < nr; r += nth) {
        const int64_t i1 = r % dst->ne[1];
        const int64_t i2 = r / dst->ne[1];

        const float * g = (const float *) ((const char *) gate_up->data + i1*gate_up->nb[1] + i2*gate_up->nb[2]);
        const float * u = g + n_ff;
        float       * y = (float *) dst->data + r*n_ff;

        // a piece of the row at a time
        float t[GGML_FUSE_PIECE];
        float w[GGML_FUSE_PIECE];
        for (int64_t i0 = 0; i0 < n_ff; i0 += GGML_FUSE_PIECE) {
            const int n = (int) MIN((int64_t) GGML_FUSE_PIECE, n_ff - i0);

            // the gate: ggml_scale(1/beta), ggml_tanh, ggml_scale(beta), times ggml_sigmoid
            for (int i = 0; i < n; ++i) {
                t[i] = g[i0 + i]*inv_beta;
            }
            ggml_vec_tanh_f32(n, t, t);
            ggml_vec_sigmoid_f32(n, w, g + i0);
            for (int i = 0; i < n; ++i) {
                const float a = t[i]*beta;
                w[i] = a*w[i];
            }

            // the up: ggml_scale(1/lb), ggml_tanh, ggml_scale(lb), or as it is
            if (lb > 0.0f) {
                for (int i = 0; i < n; ++i) {
                    t[i] = u[i0 + i]*inv_lb;
                }
                ggml_vec_tanh_f32(n, t, t);
                for (int i = 0; i < n; ++i) {
                    const float b = t[i]*lb;
                    w[i] = w[i]*b;
                }
            } else {
                for (int i = 0; i < n; ++i) {
                    w[i] = w[i]*u[i0 + i];
                }
            }

            if (sg) {
                for (int i = 0; i < n; ++i) {
                    y[i0 + i] = w[i]*sg[i0 + i];
                }
            } else {
                memcpy(y + i0, w, n*sizeof(float));
            }
        }
    }
}

// ggml_compute_forward_rms_norm_cat
//
// bit for bit with ggml_concat(ggml_rms_norm(a), ggml_rms_norm(b), 0) on the CPU: each row is
// ggml_compute_forward_rms_norm_f32's row (the double sum, the float mean and scale, ggml_vec_scale_f32)

void ggml_compute_forward_rms_norm_cat(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const float eps = ggml_get_op_params_f32(dst, 0);

    GGML_ASSERT(dst->nb[0] == sizeof(float));

    const int64_t n_rows = dst->ne[1];

    const int ith = params->ith;
    const int nth = params->nth;

    // the rows of a, then the rows of b
    for (int64_t r = ith; r < 2*n_rows; r += nth) {
        const int64_t       which = r / n_rows;
        const int64_t       i01   = r - which*n_rows;
        const ggml_tensor * src   = dst->src[which];
        const int64_t       ne00  = src->ne[0];

        const float * x = (const float *) ((const char *) src->data + i01*src->nb[1]);

        const float mean  = ggml_rms_norm_mean(ne00, x);
        const float scale = 1.0f/sqrtf(mean + eps);

        float * y = (float *) ((char *) dst->data + i01*dst->nb[1]) + (which ? dst->src[0]->ne[0] : 0);
        memcpy(y, x, ne00 * sizeof(float));
        ggml_vec_scale_f32((int) ne00, y, scale);
    }
}

// ggml_compute_forward_gated_update
//
// bit for bit with ggml_add(ggml_sub(c, ggml_mul(ggml_tanh(f), c)), ggml_mul(ggml_tanh(g), m)): every product, difference and
// sum is rounded on its own (GGML_FUSE_NO_CONTRACT: no fused multiply-add)

GGML_FUSE_NO_CONTRACT
static void ggml_gated_update_row(float * y, const float * c, const float * m, const float * f, const float * g,
        const int64_t n) {
    // a piece of the row at a time
    float tf[GGML_FUSE_PIECE];
    float tg[GGML_FUSE_PIECE];
    for (int64_t i0 = 0; i0 < n; i0 += GGML_FUSE_PIECE) {
        const int k = (int) MIN((int64_t) GGML_FUSE_PIECE, n - i0);
        ggml_vec_tanh_f32(k, tf, f + i0);
        ggml_vec_tanh_f32(k, tg, g + i0);
        for (int i = 0; i < k; ++i) {
            const float p = tf[i] * c[i0 + i];
            const float s = c[i0 + i] - p;
            const float q = tg[i] * m[i0 + i];
            y[i0 + i] = s + q;
        }
    }
}

void ggml_compute_forward_gated_update(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * c = dst->src[0];
    const ggml_tensor * m = dst->src[1];
    const ggml_tensor * f = dst->src[2];
    const ggml_tensor * g = dst->src[3];

    GGML_ASSERT(dst->nb[0] == sizeof(float));

    const int64_t n = dst->ne[0];

    const int ith = params->ith;
    const int nth = params->nth;

    for (int64_t r = ith; r < dst->ne[1]; r += nth) {
        ggml_gated_update_row((float *) ((char *) dst->data + r*dst->nb[1]),
                (const float *) ((const char *) c->data + r*c->nb[1]),
                (const float *) ((const char *) m->data + r*m->nb[1]),
                (const float *) ((const char *) f->data + r*f->nb[1]),
                (const float *) ((const char *) g->data + r*g->nb[1]), n);
    }
}
