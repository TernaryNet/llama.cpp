// fork: weights in the extra buffer types of a GPU (repack): the buffers, the tensors in them and single operations.
// The same with a model around them: test-fork-repack-model.cpp. Every byte of a block through the shaders:
// test-fork-decode.cpp.
//
//   layout    the bytes on the device against a second implementation of the layout, written here from the codes; a
//             U27_1 and a U27_2 weight with the same codes hold the same bytes
//   access    set, get, memset and copies to and from other buffers, whole and in uneven pieces, keep the file's bytes
//   support   products of a weight and of its views are accepted; what would read the layout wrongly is refused
//   products  of a weight, its views and a stack with the identity give the decoder's weights (to_float)
//   moved     an operation the device refuses runs on the CPU: the scheduler copies the weight
//
// Devices without an extra buffer type for these weights are skipped.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static const int64_t K = 512; // weights a row
static const int64_t M = 64;  // rows; 32 of them are a multiple of every offset alignment of a device (256 bytes)
static const int64_t E = 3;   // matrices of a stack

static const ggml_type weight_types[] = { GGML_TYPE_U27_1, GGML_TYPE_U27_2, GGML_TYPE_U81_1 };

typedef std::vector<uint8_t> bytes;

static int n_checks = 0;
static int n_failed = 0;

static void check(const char * where, ggml_type type, const std::string & what, bool ok) {
    printf("%-15s %-5s %-58s %s\n", where, ggml_type_name(type), what.c_str(), ok ? "OK" : "FAIL");
    n_checks++;
    n_failed += !ok;
}

static ggml_context_ptr new_ctx(size_t n_tensors = 64) {
    ggml_init_params params = { n_tensors*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    return ggml_context_ptr(ggml_init(params));
}

// weights of all codes, the blocks with scales of both signs, in the layout of the file
static bytes make_weights(ggml_type type, int64_t n_rows, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> value(-1.0f, 1.0f);
    std::uniform_real_distribution<float> log_scale(-8.0f, 2.0f);
    std::vector<float> x(n_rows*K);
    float scale = 1.0f;
    for (size_t i = 0; i < x.size(); i++) {
        if (i % 128 == 0) {
            scale = std::exp2(log_scale(rng));
        }
        x[i] = scale*value(rng);
    }
    bytes w(n_rows*ggml_row_size(type, K));
    ggml_quantize_chunk(type, x.data(), w.data(), 0, n_rows, K, nullptr);
    return w;
}

static std::vector<float> decode(ggml_type type, const bytes & w) {
    std::vector<float> x(w.size()/ggml_type_size(type)*ggml_blck_size(type));
    ggml_get_type_traits(type)->to_float(w.data(), x.data(), x.size());
    return x;
}

static bytes get(const ggml_tensor * t) {
    bytes data(ggml_nbytes(t));
    ggml_backend_tensor_get(t, data.data(), 0, data.size());
    return data;
}

static void set(ggml_tensor * t, const bytes & data) {
    ggml_backend_tensor_set(t, data.data(), 0, data.size());
}

// the bytes that the buffer holds for w: those of a plain type are not converted
static bytes on_device(ggml_tensor * w) {
    const size_t size = ggml_backend_buffer_get_alloc_size(w->buffer, w);
    ggml_context_ptr ctx = new_ctx();
    ggml_tensor * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, size);
    GGML_ASSERT(ggml_backend_tensor_alloc(w->buffer, t, w->data) == GGML_STATUS_SUCCESS);
    return get(t);
}

// where the scale of the 128 weights is in the block
static size_t scale_offset(ggml_type type) {
    return type == GGML_TYPE_U27_2 ? 80 : 0;
}

// the layout of the Vulkan backend's repack buffer
static bytes vulkan_layout(ggml_type type, const bytes & file) {
    const size_t size  = ggml_type_size(type);
    const size_t scale = scale_offset(type);
    const size_t n     = file.size()/size*128;

    // the codes: the same blocks with the scale 1
    bytes unit = file;
    const ggml_fp16_t one = ggml_fp32_to_fp16(1.0f);
    for (size_t b = 0; b < file.size(); b += size) {
        memcpy(&unit[b + scale], &one, sizeof(one));
    }
    const std::vector<float> codes = decode(type, unit);

    if (type == GGML_TYPE_U81_1) {
        // Q8_0: a block of 32 weights, each with the scale of the 128
        bytes device(n/32*34);
        for (size_t w = 0; w < n; w++) {
            uint8_t * block = &device[w/32*34];
            memcpy(block, &file[w/128*size + scale], 2);
            block[2 + w % 32] = (uint8_t) (int8_t) codes[w];
        }
        return device;
    }
    // 256 weights in 164 bytes: the 5-bit codes of 32 weights in 20 bytes, eight times, then the scales of the two
    // halves. Weight 4 i + k of the 32: the low four bits in byte 4 (i/2) + k, the lower half of it for an even i, the
    // fifth in bit i of byte 16 + k
    bytes device(n/256*164);
    for (size_t w = 0; w < n; w++) {
        uint8_t * block = &device[w/256*164];
        uint8_t * chunk = block + w % 256/32*20;
        const int i    = w % 32/4;
        const int k    = w % 4;
        const int code = (int) codes[w] + 13;
        chunk[4*(i/2) + k] |= (code & 15) << 4*(i % 2);
        chunk[16 + k]      |= (code >> 4) << i;
        memcpy(block + 160 + w % 256/128*2, &file[w/128*size + scale], 2);
    }
    return device;
}

static void test_layout(const char * where, ggml_backend_buffer_type_t buft) {
    const bytes file = make_weights(GGML_TYPE_U27_1, M, 1);
    bytes seen;
    for (ggml_type type : weight_types) {
        ggml_context_ptr ctx = new_ctx();
        ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), type, K, M);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));

        const bytes data = make_weights(type, M, 1);
        set(w, data);
        const bytes device = on_device(w);
        check(where, type, "layout on the device", device == vulkan_layout(type, data));
        if (type == GGML_TYPE_U27_1) {
            seen = device;
        } else if (type == GGML_TYPE_U27_2) {
            const bool same_weights = decode(type, data) == decode(GGML_TYPE_U27_1, file);
            check(where, type, "same bytes as U27_1 with the same codes", same_weights && device == seen);
        }
    }

    // rows of 384 weights do not divide into groups of 256: such a weight stays as in the file
    for (ggml_type type : weight_types) {
        ggml_context_ptr ctx = new_ctx();
        ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), type, 384, 5);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));

        bytes data = make_weights(type, M, 8);
        data.resize(ggml_nbytes(w));
        set(w, data);
        check(where, type, "layout of five rows of 384 weights",
                on_device(w) == (type == GGML_TYPE_U81_1 ? vulkan_layout(type, data) : data) && get(w) == data);
    }

    // so many that they are converted in slices and on several threads: the same blocks again and again, numbered by the
    // scale (every half-precision number that is finite and not negative)
    const int64_t n_rows = 52003;
    for (ggml_type type : weight_types) {
        ggml_context_ptr ctx = new_ctx();
        ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), type, K, n_rows);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));

        const size_t size = ggml_type_size(type);
        const bytes some = make_weights(type, M - 3, 7);
        bytes data(ggml_nbytes(w));
        for (size_t b = 0; b < data.size()/size; b++) {
            const uint16_t number = b % 0x7C00;
            memcpy(&data[b*size], &some[b*size % some.size()], size);
            memcpy(&data[b*size + scale_offset(type)], &number, sizeof(number));
        }
        set(w, data);
        check(where, type, "layout of 27 million weights", on_device(w) == vulkan_layout(type, data));
        check(where, type, "get returns what set wrote, 27 million weights", get(w) == data);
    }
}

static void test_access(const char * where, ggml_backend_t backend, ggml_backend_buffer_type_t buft, ggml_type type) {
    std::mt19937 rng(2);

    ggml_context_ptr ctx = new_ctx();
    ggml_context_ptr ctx_default = new_ctx();
    ggml_context_ptr ctx_host = new_ctx();
    ggml_tensor * w         = ggml_new_tensor_2d(ctx.get(), type, K, M);
    ggml_tensor * w2        = ggml_new_tensor_2d(ctx.get(), type, K, M);
    ggml_tensor * rows      = ggml_view_2d(ctx.get(), w, K, 8, w->nb[1], 3*w->nb[1]);
    ggml_tensor * w_default = ggml_new_tensor_2d(ctx_default.get(), type, K, M);
    ggml_tensor * w_host    = ggml_new_tensor_2d(ctx_host.get(), type, K, M);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
    ggml_backend_buffer_ptr buf_default(ggml_backend_alloc_ctx_tensors(ctx_default.get(), backend));
    ggml_backend_buffer_ptr buf_host(ggml_backend_alloc_ctx_tensors_from_buft(ctx_host.get(), ggml_backend_cpu_buffer_type()));

    const bytes a = make_weights(type, M, 3);
    const bytes b = make_weights(type, M, 4);
    const size_t row = w->nb[1];

    set(w2, b);
    set(w, a);
    const bytes device_a = on_device(w);
    check(where, type, "get returns what set wrote, the neighbour kept", get(w) == a && get(w2) == b);

    // pieces that cut blocks and scales, over other weights, in any order
    set(w, b);
    std::vector<size_t> cuts = { 0, 1, a.size() - 1, a.size() };
    for (int i = 0; i < 40; i++) {
        cuts.push_back(rng() % a.size());
    }
    std::sort(cuts.begin(), cuts.end());
    std::vector<size_t> order(cuts.size() - 1);
    for (size_t i = 0; i < order.size(); i++) {
        order[i] = i;
    }
    std::shuffle(order.begin(), order.end(), rng);
    for (size_t i : order) {
        ggml_backend_tensor_set(w, a.data() + cuts[i], cuts[i], cuts[i + 1] - cuts[i]);
    }
    check(where, type, "set in uneven pieces", on_device(w) == device_a && get(w2) == b);

    bool ok = true;
    for (int i = 0; i < 100; i++) {
        const size_t from = rng() % a.size();
        bytes part(1 + rng() % std::min<size_t>(a.size() - from, 3*row));
        ggml_backend_tensor_get(w, part.data(), from, part.size());
        ok = ok && memcmp(part.data(), a.data() + from, part.size()) == 0;
    }
    check(where, type, "get of any range", ok);

    bytes want = a;
    std::copy(b.begin(), b.begin() + 8*row, want.begin() + 3*row);
    ggml_backend_tensor_set(rows, b.data(), 0, 8*row);
    check(where, type, "set and get of a view", get(w) == want && get(rows) == bytes(b.begin(), b.begin() + 8*row));

    std::fill(want.begin() + 2*row + 7, want.begin() + 9*row, 0);
    ggml_backend_tensor_memset(w, 0, 2*row + 7, 7*row - 7);
    check(where, type, "memset", get(w) == want);

    // rows that lie apart
    const size_t half = row/2;
    bytes columns(M*half);
    ggml_backend_tensor_get_2d(w, columns.data(), half, half, M, row, half);
    ok = true;
    for (int64_t m = 0; m < M; m++) {
        ok = ok && memcmp(columns.data() + m*half, want.data() + m*row + half, half) == 0;
        memcpy(want.data() + m*row + half, b.data() + m*row + half, half);
    }
    check(where, type, "get of half of every row", ok);
    ggml_backend_tensor_set_2d(w, b.data() + half, half, half, M, row, row);
    check(where, type, "set of half of every row", get(w) == want);

    // from the CPU's buffer to the default one of the device and to the repack, then all the way back
    for (bool async : { false, true }) {
        auto copy = [&](ggml_tensor * src, ggml_tensor * dst) {
            if (async) {
                ggml_backend_tensor_copy_async(backend, backend, src, dst);
                ggml_backend_synchronize(backend);
            } else {
                ggml_backend_tensor_copy(src, dst);
            }
        };
        const std::string how = async ? " (asynchronous)" : "";
        const bytes & x = async ? b : a;
        const bytes & y = async ? a : b;
        set(w_host, x);
        copy(w_host, w);
        check(where, type, "copy from the CPU" + how, get(w) == x);
        set(w_default, y);
        copy(w_default, w);
        check(where, type, "copy from the default buffer" + how, get(w) == y);
        copy(w, w_host);
        check(where, type, "copy to the CPU" + how, get(w_host) == y);
        set(w, x);
        copy(w, w_default);
        check(where, type, "copy to the default buffer" + how, get(w_default) == x);
        copy(w, w2);
        check(where, type, "copy to a repacked weight" + how, get(w2) == x);
    }

    ggml_backend_buffer_clear(buf.get(), 0);
    ok = true;
    for (float x : decode(type, get(w))) {
        ok = ok && x == 0.0f;
    }
    check(where, type, "zero weights in a cleared buffer", ok);
}

static void test_support(const char * where, ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft, ggml_type type) {
    const int64_t group = type == GGML_TYPE_U81_1 ? 128 : 256; // weights repacked together

    ggml_context_ptr ctx = new_ctx();
    ggml_context_ptr ctx_in = new_ctx();
    ggml_context * c = ctx_in.get();

    ggml_tensor * w     = ggml_new_tensor_2d(ctx.get(), type, K, M);
    ggml_tensor * odd   = ggml_new_tensor_2d(ctx.get(), type, 384, M);
    ggml_tensor * stack = ggml_new_tensor_3d(ctx.get(), type, K, M, E);
    ggml_tensor * q8    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, K, M);
    ggml_tensor * f32   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, K, M);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));

    ggml_tensor * x    = ggml_new_tensor_2d(c, GGML_TYPE_F32, K, 5);
    ggml_tensor * x384 = ggml_new_tensor_2d(c, GGML_TYPE_F32, 384, 5);
    ggml_tensor * x256 = ggml_new_tensor_2d(c, GGML_TYPE_F32, 256, 5);
    ggml_tensor * x128 = ggml_new_tensor_2d(c, GGML_TYPE_F32, 128, 5);
    ggml_tensor * xs   = ggml_new_tensor_3d(c, GGML_TYPE_F32, K, 1, 5);
    ggml_tensor * full = ggml_new_tensor_2d(c, GGML_TYPE_F32, K, M);
    ggml_tensor * ids  = ggml_new_tensor_2d(c, GGML_TYPE_I32, 2, 5);
    ggml_tensor * i32  = ggml_new_tensor_1d(c, GGML_TYPE_I32, 5);

    const size_t block = ggml_type_size(type); // 128 weights
    const size_t row   = w->nb[1];
    const struct {
        const char  * what;
        ggml_tensor * op;
        bool          want;
    } ops[] = {
        { "MUL_MAT",                                ggml_mul_mat(c, w, x),                                                true  },
        { "MUL_MAT_ID",                             ggml_mul_mat_id(c, stack, xs, ids),                                   true  },
        { "MUL_MAT, rows from 32 on",               ggml_mul_mat(c, ggml_view_2d(c, w, K, 6, row, 32*row), x),            true  },
        { "MUL_MAT, one matrix of a stack",         ggml_mul_mat(c, ggml_view_2d(c, stack, K, M, row, stack->nb[2]), x),  true  },
        { "MUL_MAT, as rows of 256 weights",        ggml_mul_mat(c, ggml_view_2d(c, w, 256, 2*M, 2*block, 0), x256),      true  },
        { "MUL_MAT, as rows of 128 weights",        ggml_mul_mat(c, ggml_view_2d(c, w, 128, 4*M, block, 0), x128),        group == 128 },
        { "MUL_MAT, rows of 384 weights",           ggml_mul_mat(c, odd, x384),                                           group == 128 },
        { "MUL_MAT, the weight second",             ggml_mul_mat(c, full, w),                                             false },
        { "GET_ROWS",                               ggml_get_rows(c, w, i32),                                             false },
        { "copy from the weight",                   ggml_cpy(c, w, full),                                                 false },
        { "copy to the weight",                     ggml_cpy(c, full, w),                                                 false },
        { "MUL_MAT, a Q8_0 weight in that buffer",  ggml_mul_mat(c, q8, x),                                               false },
        { "GET_ROWS, the same",                     ggml_get_rows(c, q8, i32),                                            false },
        { "ADD, a F32 tensor in that buffer",       ggml_add(c, full, f32),                                               false },
    };
    for (const auto & op : ops) {
        check(where, type, std::string(op.want ? "accepted: " : "refused: ") + op.what, ggml_backend_dev_supports_op(dev, op.op) == op.want);
    }
    if (group == 256) {
        // whole rows in length, but every group begins in the middle of a repacked one
        ggml_tensor * shifted = ggml_view_2d(c, w, K, 6, row, block);
        check(where, type, "refused: MUL_MAT, from weight 128 on", !ggml_backend_dev_supports_op(dev, ggml_mul_mat(c, shifted, x)));
    }
}

enum outcome { REFUSED, WRONG, RIGHT };

// the weights that a product reads: a (or matrix e of a stack) times the identity, n_cols columns a product; with a factor other than 1
// a SCALE of the product follows, which a backend may merge into it
static outcome reads(ggml_backend_t backend, ggml_tensor * a, int64_t e, int64_t n_cols, const std::vector<float> & want, float factor = 1.0f) {
    const int64_t n_k     = a->ne[0];
    const int64_t n_m     = a->ne[1];
    const int64_t n_nodes = n_k/n_cols;
    ggml_context_ptr ctx = new_ctx(4*n_nodes + 8);
    std::vector<ggml_tensor *> in, ids, out;
    for (int64_t i = 0; i < n_nodes; i++) {
        if (e < 0) {
            in.push_back(ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_k, n_cols));
            out.push_back(ggml_mul_mat(ctx.get(), a, in.back()));
        } else {
            in.push_back(ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_k, 1, n_cols));
            ids.push_back(ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1, n_cols));
            out.push_back(ggml_mul_mat_id(ctx.get(), a, in.back(), ids.back()));
        }
        if (factor != 1.0f) {
            out.back() = ggml_scale(ctx.get(), out.back(), factor);
        }
    }
    if (!ggml_backend_supports_op(backend, out[0])) {
        return REFUSED;
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    for (int64_t i = 0; i < n_nodes; i++) {
        std::vector<float> x(n_k*n_cols, 0.0f);
        for (int64_t c = 0; c < n_cols; c++) {
            x[c*n_k + i*n_cols + c] = 1.0f;
        }
        ggml_backend_tensor_set(in[i], x.data(), 0, ggml_nbytes(in[i]));
        if (e >= 0) {
            const std::vector<int32_t> id(n_cols, (int32_t) e);
            ggml_backend_tensor_set(ids[i], id.data(), 0, ggml_nbytes(ids[i]));
        }
        ggml_build_forward_expand(gf, out[i]);
    }
    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

    bool ok = true;
    for (int64_t i = 0; i < n_nodes; i++) {
        std::vector<float> got(n_m*n_cols);
        ggml_backend_tensor_get(out[i], got.data(), 0, ggml_nbytes(out[i]));
        for (int64_t c = 0; c < n_cols; c++) {
            for (int64_t m = 0; m < n_m; m++) {
                const float ref = factor*want[m*n_k + i*n_cols + c];
                // the input is exact, the weight may be rounded to half precision
                ok = ok && std::fabs(got[c*n_m + m] - ref) <= std::fabs(ref)/1024;
            }
        }
    }
    return ok ? RIGHT : WRONG;
}

static void test_products(const char * where, ggml_backend_t backend, ggml_backend_buffer_type_t buft, ggml_type type) {
    ggml_context_ptr ctx = new_ctx();
    ggml_tensor * w = ggml_new_tensor_3d(ctx.get(), type, K, M, E);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
    const bytes data = make_weights(type, M*E, 5);
    set(w, data);
    const std::vector<float> x = decode(type, data);

    // n rows of n_k weights each, step weights apart, the first one from weight k on
    auto part = [&](int64_t k, int64_t n, int64_t n_k, int64_t step) {
        std::vector<float> p;
        for (int64_t i = 0; i < n; i++) {
            p.insert(p.end(), x.begin() + k + i*step, x.begin() + k + i*step + n_k);
        }
        return p;
    };
    const size_t block = ggml_type_size(type); // 128 weights
    const size_t row   = w->nb[1];
    ggml_tensor * matrix = ggml_view_2d(ctx.get(), w, K, M, row, w->nb[2]);
    const struct {
        const char       * what;
        ggml_tensor      * a;
        int64_t            e;
        std::vector<float> want;
        bool               may_refuse; // by the rules of a device for the views of any type: the offset, gaps between rows
    } cases[] = {
        { "a matrix of a stack",              matrix,                                                     -1,    part(M*K, M, K, K),            false },
        { "rows from 32 on of that matrix",   ggml_view_2d(ctx.get(), matrix, K, 6, row, 32*row),         -1,    part((M + 32)*K, 6, K, K),     false },
        { "rows from 5 on",                   ggml_view_2d(ctx.get(), w, K, 6, row, 5*row),               -1,    part(5*K, 6, K, K),            true  },
        { "a matrix as rows of 256 weights",  ggml_view_2d(ctx.get(), w, 256, 2*M, 2*block, w->nb[2]),    -1,    part(M*K, 2*M, 256, 256),      false },
        { "the second half of every row",     ggml_view_2d(ctx.get(), w, 256, M, row, 2*block),           -1,    part(256, M, 256, K),          true  },
        { "rows that start at weight 128",    ggml_view_2d(ctx.get(), w, K, 6, row, block),               -1,    part(128, 6, K, K),            true  },
        { "the last matrix, by MUL_MAT_ID",   w,                                                          E - 1, part((E - 1)*M*K, M, K, K),    false },
    };
    for (const auto & c : cases) {
        GGML_ASSERT(c.a->view_src == nullptr || ggml_backend_view_init(c.a) == GGML_STATUS_SUCCESS);
        for (int64_t n_cols : { (int64_t) 1, (int64_t) 256 }) {
            const outcome res = reads(backend, c.a, c.e, n_cols, c.want);
            const std::string how = n_cols == 1 ? ", 1 column" : ", 256 columns";
            check(where, type, "product with " + (c.what + how) + (res == REFUSED ? " (refused)" : ""), res == RIGHT || (res == REFUSED && c.may_refuse));
        }
    }
    for (int64_t n_cols : { (int64_t) 1, (int64_t) 256 }) {
        const std::string how = n_cols == 1 ? ", 1 column" : ", 256 columns";
        check(where, type, "product with a matrix of a stack times -0.3" + how, reads(backend, matrix, -1, n_cols, part(M*K, M, K, K), -0.3f) == RIGHT);
    }
}

// GET_ROWS of a repacked weight in a graph: the scheduler gives it to the CPU
static void test_moved(const char * where, ggml_backend_t backend, ggml_backend_buffer_type_t buft, ggml_type type) {
    ggml_context_ptr ctx_w = new_ctx();
    ggml_tensor * w = ggml_new_tensor_2d(ctx_w.get(), type, K, M);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx_w.get(), buft));
    ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const bytes data = make_weights(type, M, 6);
    set(w, data);

    ggml_context_ptr ctx = new_ctx();
    ggml_tensor * ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, M);
    ggml_tensor * out = ggml_get_rows(ctx.get(), w, ids);
    ggml_set_input(ids);
    ggml_set_output(out);
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);

    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    ggml_backend_t backends[] = { backend, cpu.get() };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true));
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), gf));
    std::vector<int32_t> id(M);
    for (int64_t m = 0; m < M; m++) {
        id[m] = (int32_t) m;
    }
    ggml_backend_tensor_set(ids, id.data(), 0, ggml_nbytes(ids));
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), gf) == GGML_STATUS_SUCCESS);
    std::vector<float> got(K*M);
    ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
    check(where, type, "GET_ROWS moved to the CPU", got == decode(type, data));
}

int main(void) {
    ggml_backend_load_all();

    for (size_t d = 0; d < ggml_backend_dev_count(); d++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(d);
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        auto get_extra_bufts = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU || !get_extra_bufts) {
            continue; // the CPU's: test-fork-repack.cpp
        }
        ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
        GGML_ASSERT(backend);
        for (ggml_backend_buffer_type_t * buft = get_extra_bufts(dev); buft && *buft; buft++) {
            const char * where = ggml_backend_buft_name(*buft);
            if (strcmp(ggml_backend_reg_name(reg), "Vulkan") == 0) {
                test_layout(where, *buft);
            }
            for (ggml_type type : weight_types) {
                test_access  (where, backend.get(), *buft, type);
                test_support (where, dev, *buft, type);
                test_products(where, backend.get(), *buft, type);
                test_moved   (where, backend.get(), *buft, type);
            }
        }
    }
    if (n_checks == 0) {
        printf("no device with an extra buffer type: skipped\n");
    }
    printf("%d checks, %d failed\n", n_checks, n_failed);
    return n_failed > 0;
}
