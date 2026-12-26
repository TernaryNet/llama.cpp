// fork: the weights that every backend reads out of this fork's block types, against the scalar decoder (to_float).
//
// Each byte of a block takes all 256 values at every position. GET_ROWS must return the decoder's floats exactly (where the
// scale is a code, a backend may compute it, a power of two, and the decoder has a table). The products with the identity (one
// column, eight columns, all columns at once) may round: a backend may hold a weight in half precision or quantize the columns
// to 8 bits. Their bound is far below the step between two codes of any type, so that a wrong digit, lane, byte or scale cannot
// pass. Half of the rows have scales that are not a number, or other digits, and are not compared: a product that reads beyond
// the end of its row shows. The weights are in the device's default buffer type and in each of its extra ones (repack), which may
// refuse GET_ROWS.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

struct fork_type {
    ggml_type           type;
    std::vector<size_t> half_scales; // byte offsets of the half-precision scales in a block (empty: the scale is a code)
    float               rows_bound = 0.0f; // relative error of GET_ROWS
    int64_t             blocks     = 2;    // in a row
};

// one line a type
static const fork_type fork_types[] = {
    // an odd number of its blocks of 64 weights: a backend may take 128 at a time
    { GGML_TYPE_P5_0,  { 0 }, 0.0f, 3 },
    { GGML_TYPE_T3_1,  { 0 }    },
    { GGML_TYPE_P5_1,  { 38 }   },
    { GGML_TYPE_U9_1,  { 0 }    },
    { GGML_TYPE_U27_1, { 0 }    },
    { GGML_TYPE_T3_2,  {}, 4e-6f },
    { GGML_TYPE_U81_1, { 0 }    },
    { GGML_TYPE_T3_3,  { 0, 2 } },
    { GGML_TYPE_U27_2, { 80 }   },
    { GGML_TYPE_T3_4,  {}, 4e-6f },
    { GGML_TYPE_U9_2,  {}, 4e-6f },
    { GGML_TYPE_T3_6,  {}, 4e-6f, 3 },
    { GGML_TYPE_U9_3,  {}, 4e-6f, 3 },
    { GGML_TYPE_P5_2,  { 38, 40 } },
    { GGML_TYPE_P5_4,  { 0, 2, 4, 6, 8, 10, 12, 14, 16, 18 } },
    { GGML_TYPE_T3_7,  { 0, 2, 4, 6, 8, 10, 12, 14, 16, 18 } },
};

static const int64_t N_ROWS        = 512;
static const float   PRODUCT_BOUND = 1.0f/1024; // relative: half precision rounds by 1/2048

// half of the rows, never two next to each other, among them the first and the last one
static bool is_compared(int64_t row) {
    return (row + row/(N_ROWS/2)) % 2 == 0;
}

// Byte p of block b of the compared rows is b + 37 p, so that every position holds every value; then the scales. The other rows
// hold other digits, and scales that are not a number.
static std::vector<uint8_t> make_blocks(const fork_type & ft) {
    // all normal in half precision, also times the largest code: 1, -1, 0.5, 0.1, 2^-14, 12, 0, -0.33
    static const uint16_t scales[] = { 0x3C00, 0xBC00, 0x3800, 0x2E66, 0x0400, 0x4A00, 0x0000, 0xB548 };

    const size_t size = ggml_type_size(ft.type);
    std::vector<uint8_t> data(N_ROWS*ft.blocks*size);
    for (int64_t i = 0; i < N_ROWS*ft.blocks; i++) {
        const int64_t row   = i/ft.blocks;
        const int64_t b     = row/2*ft.blocks + i%ft.blocks;
        uint8_t     * block = data.data() + i*size;
        for (size_t p = 0; p < size; p++) {
            block[p] = (uint8_t) (b + 37*p + (is_compared(row) ? 0 : 128));
        }
        for (size_t s = 0; s < ft.half_scales.size(); s++) {
            // another scale in each of a block's halves, and the ninth is not the first again; the step over b is odd, so that each
            // value meets several scales; not 0 in the last block, so that a copy of the weights that ends too early shows
            const uint16_t h = is_compared(row) ? scales[(1 + b/256 + 3*b + 5*s + s/8) % 8] : 0x7E00;
            memcpy(block + ft.half_scales[s], &h, sizeof(h));
        }
    }
    return data;
}

struct result {
    bool   supported = false;
    size_t wrong     = 0;    // values outside the bound
    float  max_error = 0.0f; // largest relative error
};

static void compare(result & res, float got, float want, float bound) {
    if (got == want) {
        return;
    }
    const float error = std::fabs(got - want)/std::fabs(want);
    if (!(error <= bound)) { // also a NaN, and any value where a zero is due
        res.wrong++;
    }
    if (!(error <= res.max_error)) {
        res.max_error = error;
    }
}

// the buffer types that may hold a weight: the default one, then the extra ones
static std::vector<ggml_backend_buffer_type_t> weight_bufts(ggml_backend_dev_t dev) {
    std::vector<ggml_backend_buffer_type_t> bufts = { ggml_backend_dev_buffer_type(dev) };
    auto get_extra_bufts = (ggml_backend_dev_get_extra_bufts_t)
        ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
    for (ggml_backend_buffer_type_t * b = get_extra_bufts ? get_extra_bufts(dev) : nullptr; b && *b; b++) {
        bufts.push_back(*b);
    }
    return bufts;
}

// n_cols == 0: GET_ROWS of all rows; else the products with the identity, n_cols columns a product
static result run(ggml_backend_t backend, ggml_backend_buffer_type_t weight_buft, const fork_type & ft, const std::vector<uint8_t> & data,
                  const std::vector<float> & want, int64_t n_cols) {
    const int64_t n_embd  = ft.blocks*ggml_blck_size(ft.type);
    const int64_t n_nodes = n_cols == 0 ? 1 : n_embd/n_cols;

    ggml_init_params params_w = { ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr ctx_w(ggml_init(params_w));
    ggml_tensor * w = ggml_new_tensor_2d(ctx_w.get(), ft.type, n_embd, N_ROWS);
    ggml_backend_buffer_ptr buf_w(ggml_backend_alloc_ctx_tensors_from_buft(ctx_w.get(), weight_buft));
    GGML_ASSERT(buf_w);

    ggml_init_params params = { (size_t) (4*n_nodes + 8)*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(params));

    std::vector<ggml_tensor *> in;
    std::vector<ggml_tensor *> out;
    for (int64_t i = 0; i < n_nodes; i++) {
        if (n_cols == 0) {
            in.push_back(ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, N_ROWS));
            out.push_back(ggml_get_rows(ctx.get(), w, in.back()));
        } else {
            in.push_back(ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_embd, n_cols));
            out.push_back(ggml_mul_mat(ctx.get(), w, in.back()));
        }
    }

    result res;
    res.supported = ggml_backend_supports_op(backend, out[0]);
    if (!res.supported) {
        return res;
    }

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    GGML_ASSERT(buf);
    ggml_backend_tensor_set(w, data.data(), 0, data.size());
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    for (int64_t i = 0; i < n_nodes; i++) {
        if (n_cols == 0) {
            std::vector<int32_t> ids(N_ROWS);
            for (int64_t r = 0; r < N_ROWS; r++) {
                ids[r] = (int32_t) (N_ROWS - 1 - r);
            }
            ggml_backend_tensor_set(in[i], ids.data(), 0, ggml_nbytes(in[i]));
        } else {
            std::vector<float> x(n_embd*n_cols, 0.0f);
            for (int64_t c = 0; c < n_cols; c++) {
                x[c*n_embd + i*n_cols + c] = 1.0f;
            }
            ggml_backend_tensor_set(in[i], x.data(), 0, ggml_nbytes(in[i]));
        }
        ggml_build_forward_expand(gf, out[i]);
    }
    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

    for (int64_t i = 0; i < n_nodes; i++) {
        std::vector<float> got(ggml_nelements(out[i]));
        ggml_backend_tensor_get(out[i], got.data(), 0, ggml_nbytes(out[i]));
        if (n_cols == 0) {
            for (int64_t r = 0; r < N_ROWS; r++) {
                for (int64_t k = 0; k < n_embd && is_compared(N_ROWS - 1 - r); k++) {
                    compare(res, got[r*n_embd + k], want[(N_ROWS - 1 - r)*n_embd + k], ft.rows_bound);
                }
            }
        } else {
            for (int64_t c = 0; c < n_cols; c++) {
                for (int64_t r = 0; r < N_ROWS; r++) {
                    if (is_compared(r)) {
                        compare(res, got[c*N_ROWS + r], want[r*n_embd + i*n_cols + c], PRODUCT_BOUND);
                    }
                }
            }
        }
    }
    return res;
}

int main(int argc, char ** argv) {
    // test-fork-decode [backend name [type name]]
    const std::string only_backend = argc > 1 ? argv[1] : "";
    const std::string only_type    = argc > 2 ? argv[2] : "";

    ggml_backend_load_all();

    int n_checks = 0;
    int n_failed = 0;
    int n_absent = 0;
    for (size_t d = 0; d < ggml_backend_dev_count(); d++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(d);
        if (!only_backend.empty() && only_backend != ggml_backend_dev_name(dev)) {
            continue;
        }
        ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
        GGML_ASSERT(backend);
        const std::vector<ggml_backend_buffer_type_t> bufts = weight_bufts(dev);
        for (const fork_type & ft : fork_types) {
            if (!only_type.empty() && only_type != ggml_type_name(ft.type)) {
                continue;
            }
            const std::vector<uint8_t> data = make_blocks(ft);
            const int64_t n_embd = ft.blocks*ggml_blck_size(ft.type);
            std::vector<float> want(N_ROWS*n_embd);
            ggml_get_type_traits(ft.type)->to_float(data.data(), want.data(), N_ROWS*n_embd);

            for (ggml_backend_buffer_type_t buft : bufts) {
                for (int64_t n_cols : { (int64_t) 0, (int64_t) 1, (int64_t) 8, n_embd }) {
                    const std::string what = n_cols == 0 ? "GET_ROWS" : "MUL_MAT, " + std::to_string(n_cols) + " columns";
                    printf("%-14s: %-5s %-21s ", ggml_backend_buft_name(buft), ggml_type_name(ft.type), what.c_str());
                    fflush(stdout);
                    const result res = run(backend.get(), buft, ft, data, want, n_cols);
                    if (res.supported) {
                        printf("%s (%zu of %zu values wrong, largest relative error %.2e)\n", res.wrong ? "FAIL" : "OK",
                               res.wrong, want.size()/2, res.max_error);
                    } else {
                        printf("not supported\n");
                    }
                    n_checks += res.supported;
                    n_failed += res.wrong > 0;
                    n_absent += !res.supported;
                }
            }
        }
    }
    printf("%d checks, %d failed, %d not supported\n", n_checks, n_failed, n_absent);
    return n_failed > 0 || n_checks == 0 ? 1 : 0;
}
