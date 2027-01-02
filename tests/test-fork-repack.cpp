// Fork block types (T3_1, T3_2, T3_3, T3_4, T3_7, U9_1, U9_2, U27_1, U81_1, U27_2, P5_1, P5_2, P5_4) in the CPU_REPACK buffer against
// the same weights in a plain CPU buffer
// (the vec_dot path): MUL_MAT at 1..70 columns (the kernel's 4-column tiles and their remainders) and MUL_MAT_ID with
// skipped slots (any id < 0), a broadcast or per-slot input, several tokens per expert and a per-channel per-expert
// weight scale. Both copies are checked against a double reference: the base library's dequantized weights times the
// CPU's own Q8_0 activations, so only the float order may differ.
// The weights are random bytes (every byte value at every digit position, any grid code) with random fp16 scales, and
// the extremes: every code at its maximum or minimum (or a mix) against activations that quantize to +-127.
// An activation scale (MUL_MAT src[3], MUL_MAT_ID src[4]) leaves the CPU product as it is, plain or repacked, and the
// repacked op must be accepted with it as without it (the loader places the weight with a probe op that has none).
// MUL_MAT also takes a weight in groups: a stack of matrices (3-D) against b's matrices, one matrix of the weight for
// each of b's or for several in a row, b's columns in memory order or not (a permuted view, as a model builds it).
// An expert stack (3-D) whose row count is not a multiple of 16 must be refused by the repack buffer. A 2-D weight with
// such a row count (40, 24, 7), a stack of one expert too, is repacked with its last group padded by zero rows: its
// products must be right on every path (one column, several, the SME path's 33 and more: at one thread the padded group
// too), repacked in place and next to a neighbour, and so must those on a view of all of it or of its first 32 rows. A
// view of a repacked weight that does not start on a group of 16 rows, has another row stride (twice the weight's, or
// 0) or is wider than the weight's rows must be refused; views that keep the weight's rows (a row range from a group, a
// column prefix) must give the plain product. A view the
// repack refuses must not run on the plain kernel, which would read repacked bytes: `test-fork-repack --refused-view`
// runs this program again to compute one on the CPU backend directly, and passes when that run aborts.
// A U27_1 grows in its repack (U27_2's groups, 82 bytes a block instead of 80), in two dimensions or as a stack of
// matrices: a view of it must start at its first row (of a stack: in two dimensions, or with the stack's own matrices),
// the repack must fit in the buffer's room for it (a neighbour weight allocated just before is repacked last, so
// writing past its room overwrites the weight under test), and a repack of the tensor's own bytes (in place) must work
// last group first. Its repacked bytes must equal those of a U27_2 weight holding the same codes.
// Exact cases: power-of-two weight scales and Q8_0 chunk scales (activations y 2^-e with a |y| = 127 in each chunk)
// make every float operation exact, so the outputs must equal the reference bit for bit; they also run at 3 and 7
// threads, where the slices of a column's chunks (decode) are uneven.
// Every tile of the digit forms (groups of 16 rows by columns) runs once in an exact case, and every scale code of T3_2
// in an output of its own.
// Q5_0 and Q8_0 are upstream's types that the fork's repack takes too. Their blocks are 32 weights, so a row may end inside
// its last sub-block, which is then filled up with zeros (K = 320); rows that would grow by more than a quarter are refused. Plain
// weights of these types take the repack's kernels only from a few columns on: in every build from 8 on, experts from PLAIN_TOKENS
// tokens on. A build with AMX leaves the Q8_0 weights that the repack takes to it.
// Builds without the fork repack (neither AVX-512 VNNI, AVX2 + FMA + F16C nor aarch64 with dotprod) report SKIP.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "cpu-threads.h"

#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <sys/resource.h>
#include <sys/wait.h>
#endif

static void set_threads(ggml_backend_t backend, int n) {
    ggml_backend_cpu_set_n_threads(backend, limit_threads(n));
}

static const double NMSE_TOL = 1e-10;

// the repack's sub-block: 128 weights of a row
static const int64_t SUB_K = 128;

// upstream's types that the fork's repack takes
static bool upstream_type(ggml_type type) {
    return type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q8_0;
}

// from how many tokens on plain experts of these types take the repack's kernels in every build: from 8 on on x86; on aarch64 from 8 and
// 16 on (Q5_0 and Q8_0) with the matrix multiply instruction, from 16 and 64 on without it
#if defined(__aarch64__)
static const int64_t PLAIN_TOKENS = 64;
#else
static const int64_t PLAIN_TOKENS = 8;
#endif

static ggml_backend_buffer_type_t find_repack_buft(ggml_backend_dev_t dev) {
    auto * reg = ggml_backend_dev_backend_reg(dev);
    auto fn = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    if (!fn) {
        return nullptr;
    }
    for (ggml_backend_buffer_type_t * b = fn(dev); b && *b; ++b) {
        if (strcmp(ggml_backend_buft_name(*b), "CPU_REPACK") == 0) {
            return *b;
        }
    }
    return nullptr;
}

// C3_1, C9_1, C27_1: the step k of a block's sub-block s, in the last trits of its H bytes (ggml-coded.h)
static void set_coded_step(ggml_type type, uint8_t * b, int s, int k) {
    const int parts = type == GGML_TYPE_C27_1 ? 3 : type == GGML_TYPE_C9_1 ? 2 : 1;
    const int n     = parts == 1 ? 4 : 2*parts;
    for (int i = n - 1; i >= 0; i--, k /= 3) {
        uint8_t * h = b + (type == GGML_TYPE_C3_1 ? i : type == GGML_TYPE_C9_1 ? 52*s + i : 6*s + i);
        int x = *h, q = 0;
        for (int j = 0; j < 4; j++) {
            x *= 3;
            q  = 3*q + (x >> 8);
            x &= 255;
        }
        *h = (uint8_t) ((256*(3*q + k % 3) + 242)/243);
    }
}

// wmode: 0 random bytes and fp16 scales; 1 every byte 0xFF (every digit at its maximum: the largest code), 2 every
// byte 0x00 (the smallest code), 3 0xFF or 0x00 per byte (Q8_0, whose bytes are signed: 0x7F and 0x80); 1..3 with every fp16 scale 1/16
// exact: every scale a power of two (T3_2: a grid code of a power of two, 2^-4 or 2^-3)
static void fill_weights(std::vector<uint8_t> & w, ggml_type type, int wmode, std::mt19937 & rng, bool exact = false) {
    for (auto & b : w) {
        const uint32_t r = rng();
        b = wmode == 0 ? (uint8_t) r : wmode == 1 ? 0xFF : wmode == 2 ? 0x00 : ((r & 1) ? 0xFF : 0x00);
        if (wmode != 0 && type == GGML_TYPE_Q8_0) {
            b ^= 0x80;
        }
        if (exact && type == GGML_TYPE_Q8_0) {
            // small weights: a sum over long rows stays exact in a float
            b = (uint8_t) ((int8_t) b >> 3);
        }
    }
    // byte offsets of the fp16 scales in a block
    std::vector<size_t> so;
    if (type == GGML_TYPE_T3_1 || type == GGML_TYPE_U9_1 || type == GGML_TYPE_U27_1 || type == GGML_TYPE_U81_1 || upstream_type(type)) {
        so = {0};
    } else if (type == GGML_TYPE_U27_2) {
        so = {80};
    } else if (type == GGML_TYPE_T3_3) {
        so = {0, 2};
    } else if (type == GGML_TYPE_P5_1) {
        so = {38};
    } else if (type == GGML_TYPE_P5_2) {
        so = {38, 40};
    } else if (type == GGML_TYPE_P5_4 || type == GGML_TYPE_T3_7) {
        so = {0, 2, 4, 6, 8, 10, 12, 14, 16, 18};
    }
    std::uniform_real_distribution<float> ud(-8.0f, -2.0f);
    for (size_t off = 0; off < w.size(); off += ggml_type_size(type)) {
        for (size_t o : so) {
            const float dv = exact ? std::ldexp((rng() & 1) ? 1.0f : -1.0f, -(2 + (int) (rng() % 4))) :
                             wmode ? 0.0625f : std::exp2(ud(rng)) * ((rng() & 1) ? 1.0f : -1.0f);
            const ggml_fp16_t d = ggml_fp32_to_fp16(dv);
            memcpy(&w[off + o], &d, sizeof(d));
        }
        if (exact && (type == GGML_TYPE_T3_2 || type == GGML_TYPE_T3_4 || type == GGML_TYPE_U9_2)) {
            // the grid's D[k] = 2^((k - 328) / 32): k = 200, 232 give 2^-4, 2^-3; the codes are a block's first bytes
            for (int s = 0; s < (type == GGML_TYPE_T3_2 ? 4 : 2); s++) {
                w[off + s] = (rng() & 1) ? 200 : 232;
            }
        }
        if (exact && type == GGML_TYPE_C5_1) {
            for (int s = 0; s < 4; s++) {
                w[off + s] = (uint8_t) (96*(rng() % 3));  // 1, 1/2, 1/4
            }
        } else if (exact && (type == GGML_TYPE_C3_1 || type == GGML_TYPE_C9_1 || type == GGML_TYPE_C27_1)) {
            const int octave = type == GGML_TYPE_C3_1 ? 48 : type == GGML_TYPE_C9_1 ? 32 : 256;
            for (int s = 0; s < (type == GGML_TYPE_C3_1 ? 1 : 2); s++) {
                set_coded_step(type, &w[off], s, octave*(int) (rng() % (type == GGML_TYPE_C3_1 ? 2 : 3)));
            }
        }
    }
}

struct result {
    bool skipped = false;
    bool ok = false;
    double nmse = 0.0;
};

struct case_opts {
    int  wmode = 0;     // see fill_weights
    int  amode = 0;     // 0 normal activations, 1 +-1 with one sign per 32 (all |q| = 127), 2 all +1
    bool xs    = false; // an activation scale: a scalar (MUL_MAT) or one per expert (MUL_MAT_ID)
    bool exact = false; // power-of-two scales: the outputs must equal the reference exactly (see the file comment)
    int  rerun = 0;     // compute the repacked product this many more times: its output must repeat bit for bit
    bool inplace = false;   // repack from the weight's own bytes (copied raw into the repack buffer first)
    bool neighbour = false; // a second weight allocated just before, repacked after the weight under test
    bool view = false;      // grouped_case: the weight through a view of the stack without each matrix's last 16 rows
    int64_t batch = 1;      // MUL_MAT: this many matrices of ntok columns
    int64_t streams = 1;    // grouped_case: b in four dimensions, so many times the matrices of the weight
    bool one_large = false; // MUL_MAT_ID: every token uses expert 0, so that the others have few columns
};

// the squared error over the squared sums of |w y| of each output (not the outputs themselves, which can cancel to
// far below their terms: the float order then shows); one wrong weight is about 1 / K^2 of it
static double nmse_of(const std::vector<float> & v, const std::vector<double> & ref, const std::vector<double> & mag) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < v.size(); i++) {
        if (!std::isfinite(v[i])) {
            return INFINITY;
        }
        num += (v[i] - ref[i])*(v[i] - ref[i]);
        den += mag[i]*mag[i];
    }
    return den > 0 ? num/den : num;
}

// the double reference: weights from the base library's dequantizer, activations through the CPU's Q8_0 quantizer
// (the vec_dot type of every fork type here), the weight scale after the product; skipped slots give zero rows.
// mag gets each output's sum of |w y|
static std::vector<double> reference(ggml_type type, const std::vector<uint8_t> & w, int64_t K, int64_t M, int64_t E,
                                     const std::vector<float> & bv, int64_t ne11, int64_t ntok, int64_t n_used,
                                     const std::vector<int32_t> & iv, const std::vector<float> & sv,
                                     std::vector<double> & mag) {
    const size_t row_size = ggml_row_size(type, K);
    std::vector<float> wf((size_t) std::max<int64_t>(E, 1)*M*K);
    for (int64_t r = 0; r < std::max<int64_t>(E, 1)*M; r++) {
        ggml_get_type_traits(type)->to_float(w.data() + r*row_size, wf.data() + r*K, K);
    }
    const int64_t nb = E ? ne11*ntok : ntok;
    std::vector<float> yf((size_t) nb*K);
    std::vector<uint8_t> q8(ggml_row_size(GGML_TYPE_Q8_0, K));
    for (int64_t r = 0; r < nb; r++) {
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(bv.data() + r*K, q8.data(), K);
        ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(q8.data(), yf.data() + r*K, K);
    }
    // the output at i: the dot product of a weight row and an activation row, times s
    std::vector<double> out;
    auto dot = [&](size_t i, int64_t wrow, int64_t brow, double s) {
        double acc = 0.0, am = 0.0;
        for (int64_t k = 0; k < K; k++) {
            const double p = (double) wf[wrow*K + k]*yf[brow*K + k];
            acc += p;
            am  += std::fabs(p);
        }
        out[i] = acc*s;
        mag[i] = am*std::fabs(s);
    };
    if (!E) {
        out.resize((size_t) ntok*M);
        mag.assign(out.size(), 0.0);
        for (int64_t t = 0; t < ntok; t++) {
            for (int64_t m = 0; m < M; m++) {
                dot(t*M + m, m, t, 1.0);
            }
        }
        return out;
    }
    out.assign((size_t) ntok*n_used*M, 0.0);
    mag.assign(out.size(), 0.0);
    for (int64_t t = 0; t < ntok; t++) {
        for (int64_t u = 0; u < n_used; u++) {
            const int32_t e = iv[t*n_used + u];
            if (e < 0) {
                continue;
            }
            for (int64_t m = 0; m < M; m++) {
                dot((t*n_used + u)*M + m, e*M + m, t*ne11 + u % ne11, sv.empty() ? 1.0 : sv[e*M + m]);
            }
        }
    }
    return out;
}

// products with plain weights in forms that a repacked one does not have, against the reference kernels (use_ref): each output within
// 1e-10 of its length squared
enum plain_form {
    PLAIN_BF16, PLAIN_X_4D, PLAIN_W_4D, PLAIN_EVERY_2ND, PLAIN_MIDDLE, PLAIN_PREFIX, PLAIN_ROWS_7, PLAIN_ROWS_17, PLAIN_NONE,
    PLAIN_ID_BF16, PLAIN_ID_ROWS_40, PLAIN_ID_ONE, PLAIN_ID_VIEW, PLAIN_ID_NONE, PLAIN_FORMS,
};
static const char * plain_form_names[PLAIN_FORMS] = {
    "BF16 activations", "4-D activations", "4-D weights", "every second row", "33 rows from the fifth on", "a prefix of the rows' weights", "7 rows", "17 rows", "rows of no weights",
    "experts, BF16 activations", "experts of 40 rows", "a stack of one expert, 17 rows", "a view of a stack, experts of 40 rows", "experts of no weights",
};

// cols: of the MUL_MATs; a MUL_MAT_ID has one a slot
static result plain_form_case(ggml_backend_t backend, ggml_type type, int64_t K, plain_form form, int64_t cols, std::mt19937 & rng) {
    result res;
    ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_context * ctx_g = ggml_init(ip);
    const bool    id = form >= PLAIN_ID_BF16;
    const int64_t M  = form == PLAIN_ROWS_7 ? 7 : form == PLAIN_ROWS_17 || form == PLAIN_ID_ONE ? 17 : form == PLAIN_MIDDLE ? 33 :
                       form == PLAIN_ID_ROWS_40 || form == PLAIN_ID_VIEW ? 40 : 48;
    const int64_t E  = form == PLAIN_ID_ONE ? 1 : 5;
    // the view leaves out the first expert, and the first 8 rows of the others
    ggml_tensor * w = id ? ggml_new_tensor_3d(ctx, type, K, form == PLAIN_ID_VIEW ? M + 8 : M, form == PLAIN_ID_VIEW ? E + 1 : E) :
                           ggml_new_tensor_4d(ctx, type, K, form == PLAIN_EVERY_2ND ? 2*M : form == PLAIN_MIDDLE ? M + 8 : M, form == PLAIN_W_4D ? 2 : 1, form == PLAIN_W_4D ? 2 : 1);
    ggml_tensor * x = ggml_new_tensor_4d(ctx, form == PLAIN_BF16 || form == PLAIN_ID_BF16 ? GGML_TYPE_BF16 : GGML_TYPE_F32, K, id ? 1 : cols,
                                         id ? 4 : form == PLAIN_X_4D || form == PLAIN_W_4D ? 2 : 1, form == PLAIN_X_4D || form == PLAIN_W_4D ? 2 : 1);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 4);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    std::vector<uint8_t> wd(ggml_nbytes(w));
    fill_weights(wd, type, 0, rng);
    memcpy(w->data, wd.data(), wd.size());
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int64_t i = 0; i < ggml_nelements(x); i++) {
        const float v = nd(rng);
        if (x->type == GGML_TYPE_BF16) {
            ((ggml_bf16_t *) x->data)[i] = ggml_fp32_to_bf16(v);
        } else {
            ((float *) x->data)[i] = v;
        }
    }
    for (int i = 0; i < 8; i++) {
        ((int32_t *) ids->data)[i] = i == 3 ? -1 : (int32_t) (rng() % E);
    }
    ggml_tensor * a = form == PLAIN_EVERY_2ND ? ggml_view_2d(ctx_g, w, K, M, 2*w->nb[1], 0) :
                      form == PLAIN_MIDDLE    ? ggml_view_2d(ctx_g, w, K, M, w->nb[1], 4*w->nb[1]) :
                      form == PLAIN_PREFIX    ? ggml_view_2d(ctx_g, w, ggml_blck_size(type), M, w->nb[1], 0) :
                      form == PLAIN_NONE      ? ggml_view_2d(ctx_g, w, 0, M, w->nb[1], 0) :
                      form == PLAIN_ID_NONE   ? ggml_view_3d(ctx_g, w, 0, M, E, w->nb[1], w->nb[2], 0) :
                      form == PLAIN_ID_VIEW   ? ggml_view_3d(ctx_g, w, K, M, E, w->nb[1], w->nb[2], w->nb[2] + 8*w->nb[1]) : w;
    ggml_tensor * b = form == PLAIN_PREFIX    ? ggml_view_2d(ctx_g, x, ggml_blck_size(type), cols, x->nb[1], 0) :
                      form == PLAIN_NONE      ? ggml_view_2d(ctx_g, x, 0, cols, x->nb[1], 0) :
                      form == PLAIN_ID_NONE   ? ggml_view_3d(ctx_g, x, 0, 1, 4, x->nb[1], x->nb[2], 0) : x;
    ggml_tensor * out = id ? ggml_mul_mat_id(ctx_g, a, b, ids) : ggml_mul_mat(ctx_g, a, b);
    ggml_cgraph * gf = ggml_new_graph(ctx_g);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf_g = ggml_backend_alloc_ctx_tensors(ctx_g, backend);
    std::vector<float> v[2];
    for (int ref = 0; ref < 2; ref++) {
        memset(out->data, 0xFF, ggml_nbytes(out));
        ggml_backend_cpu_set_use_ref(backend, ref == 1);
        ggml_backend_graph_compute(backend, gf);
        v[ref].assign((const float *) out->data, (const float *) out->data + ggml_nelements(out));
    }
    ggml_backend_cpu_set_use_ref(backend, false);
    res.ok = true;
    for (size_t r = 0; r < v[0].size(); r += (size_t) M) {
        double num = 0.0, den = 0.0;
        for (size_t i = r; i < r + (size_t) M; i++) {
            num += ((double) v[0][i] - v[1][i])*((double) v[0][i] - v[1][i]);
            den += (double) v[1][i]*v[1][i];
        }
        res.nmse = std::max(res.nmse, den > 0 ? num/den : num);
        res.ok = res.ok && std::isfinite(num) && num <= NMSE_TOL*(den > 0 ? den : 1.0);
    }
    ggml_backend_buffer_free(buf_g);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx_g);
    ggml_free(ctx);
    return res;
}

// whether plain weights of the type take the repack's kernels too, 16 rows at a time, and so give the same bits as repacked ones.
// P5_2 has the repacked form alone
static bool plain_rows(ggml_type type) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__aarch64__)
    return type != GGML_TYPE_U27_2 && type != GGML_TYPE_P5_2 && !upstream_type(type);
#else
    (void) type;
    return false;
#endif
}

// whether a product with this many columns (a matrix's, or those of all experts together) gives the same bits with plain as with
// repacked weights. In an SME build repacked weights take the SME unit from 32 columns, with another order of the float sums
static bool same_bits(ggml_type type, int64_t rows, int64_t columns) {
    return plain_rows(type) && rows >= 16 && (columns < 32 || !ggml_cpu_has_sme());
}

// whether n columns of a product with plain weights get the same bits as among more of them. Not a few columns of upstream's types,
// which the kernels for a single row and column take: these add in another order. Upstream's Q8_0 kernel of the matrix instruction for
// two rows and two columns adds as the repack's do
static bool same_as_among_more(ggml_type type, int64_t n) {
    if (!upstream_type(type)) {
        return plain_rows(type);
    }
#if defined(__APPLE__)
    return n > 3 || (type == GGML_TYPE_Q8_0 ? n == 2 && ggml_cpu_has_matmul_int8() : n > 1);
#elif defined(__aarch64__)
    return n > 3 || (n > 1 && (type == GGML_TYPE_Q5_0 || ggml_cpu_has_matmul_int8()));
#else
    return n >= (type == GGML_TYPE_Q8_0 ? 4 : 3);
#endif
}

// the first n columns of nine alone, for every such n, against all nine
static result columns_case(ggml_backend_t backend, ggml_type type, int64_t K, std::mt19937 & rng) {
    result res;
    const int64_t M = 48, N = 9;
    ggml_init_params ip = { 32*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_context * ctx_g = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, type, K, M);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    std::vector<uint8_t> wd(ggml_nbytes(w));
    fill_weights(wd, type, 0, rng);
    memcpy(w->data, wd.data(), wd.size());
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int64_t i = 0; i < ggml_nelements(x); i++) {
        ((float *) x->data)[i] = nd(rng);
    }
    ggml_cgraph * gf = ggml_new_graph(ctx_g);
    std::vector<ggml_tensor *> outs;
    for (int64_t n = 1; n <= N; n++) {
        if (n == N || same_as_among_more(type, n)) {
            outs.push_back(ggml_mul_mat(ctx_g, w, ggml_view_2d(ctx_g, x, K, n, x->nb[1], 0)));
            ggml_build_forward_expand(gf, outs.back());
        }
    }
    ggml_backend_buffer_t buf_g = ggml_backend_alloc_ctx_tensors(ctx_g, backend);
    ggml_backend_graph_compute(backend, gf);
    res.ok = true;
    for (ggml_tensor * out : outs) {
        if (memcmp(out->data, outs.back()->data, ggml_nbytes(out)) != 0) {
            printf("  %d columns have other bits than among %d\n", (int) out->ne[1], (int) N);
            res.ok = false;
        }
    }
    ggml_backend_buffer_free(buf_g);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx_g);
    ggml_free(ctx);
    return res;
}

// whether this build repacks the fork types (a weight of the type in the repack buffer gets traits). Of 10 rows: upstream's own
// repack takes a Q8_0 whose rows are a multiple of 4
static bool has_fork_repack(ggml_backend_buffer_type_t repack_buft, ggml_type type = GGML_TYPE_U27_1) {
    ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, type, 128, 10);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, repack_buft);
    const bool has = w->extra != nullptr;
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return has;
}

// where the repacked weight of a case goes. The fork's repack takes Q8_0 only in builds with vpdpbusd: elsewhere both weights are
// plain, for the kernels that copy their rows
static ggml_backend_buffer_type_t buft_of(ggml_backend_buffer_type_t repack_buft, ggml_type type) {
    const bool left_out = type == GGML_TYPE_Q8_0 && !has_fork_repack(repack_buft, type) && has_fork_repack(repack_buft);
    return left_out ? ggml_backend_cpu_buffer_type() : repack_buft;
}

// one case: a weight tensor [K, M, E] (E = 0: MUL_MAT on [K, M]), the same op on a repacked and a plain copy
static result run_case(ggml_backend_t backend, ggml_backend_buffer_type_t repack_buft, ggml_type type, int64_t K,
                       int64_t M, int64_t E, int64_t n_used, int64_t ne11, int64_t ntok, bool scale, std::mt19937 & rng,
                       const case_opts & opts = {}) {
    result res;
    ggml_init_params ip = { 16*ggml_tensor_overhead() + 2*ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_r = ggml_init(ip);
    ggml_context * ctx_p = ggml_init(ip);
    ggml_context * ctx_i = ggml_init(ip);
    ggml_context * ctx_g = ggml_init(ip);

    // a neighbour first: the buffer allocates in creation order
    ggml_tensor * wn = nullptr;
    if (opts.neighbour) {
        wn = E ? ggml_new_tensor_3d(ctx_r, type, K, M, E) : ggml_new_tensor_2d(ctx_r, type, K, M);
    }
    ggml_tensor * wr = E ? ggml_new_tensor_3d(ctx_r, type, K, M, E) : ggml_new_tensor_2d(ctx_r, type, K, M);
    ggml_tensor * wp = E ? ggml_new_tensor_3d(ctx_p, type, K, M, E) : ggml_new_tensor_2d(ctx_p, type, K, M);
    ggml_tensor * b  = E ? ggml_new_tensor_3d(ctx_i, GGML_TYPE_F32, K, ne11, ntok) : ggml_new_tensor_3d(ctx_i, GGML_TYPE_F32, K, ntok, opts.batch);
    ggml_tensor * ids = E ? ggml_new_tensor_2d(ctx_i, GGML_TYPE_I32, n_used, ntok) : nullptr;
    ggml_tensor * ws  = E && scale ? ggml_new_tensor_2d(ctx_i, GGML_TYPE_F32, M, E) : nullptr;
    ggml_tensor * xs  = opts.xs ? ggml_new_tensor_1d(ctx_i, GGML_TYPE_F32, E ? E : 1) : nullptr;

    repack_buft = buft_of(repack_buft, type);
    ggml_backend_buffer_t buf_r = ggml_backend_alloc_ctx_tensors_from_buft(ctx_r, repack_buft);
    ggml_backend_buffer_t buf_p = ggml_backend_alloc_ctx_tensors_from_buft(ctx_p, ggml_backend_cpu_buffer_type());
    ggml_backend_buffer_t buf_i = ggml_backend_alloc_ctx_tensors_from_buft(ctx_i, ggml_backend_cpu_buffer_type());
    if (wr->extra == nullptr && repack_buft != ggml_backend_cpu_buffer_type()) {
        // the repack buffer has no traits for this tensor: this build has no fork repack
        res.skipped = true;
    } else {
        std::vector<uint8_t> w(ggml_nbytes(wr));
        fill_weights(w, type, opts.wmode, rng, opts.exact);
        if (opts.inplace) {
            memcpy(wr->data, w.data(), w.size());
            ggml_backend_tensor_set(wr, wr->data, 0, w.size());
        } else {
            ggml_backend_tensor_set(wr, w.data(), 0, w.size());
        }
        ggml_backend_tensor_set(wp, w.data(), 0, w.size());
        if (wn != nullptr) {
            std::vector<uint8_t> wnb(ggml_nbytes(wn));
            fill_weights(wnb, type, opts.wmode, rng, opts.exact);
            ggml_backend_tensor_set(wn, wnb.data(), 0, wnb.size());
        }
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> bv(ggml_nelements(b));
        float sign = 1.0f;
        for (size_t i = 0; i < bv.size(); i++) {
            if (i % 32 == 0) {
                sign = (rng() & 1) ? 1.0f : -1.0f;
            }
            bv[i] = opts.amode == 0 ? nd(rng) : opts.amode == 1 ? sign : 1.0f;
        }
        if (opts.exact) {
            // y 2^-e, y in -127 .. 127 with one |y| = 127 a chunk: the Q8_0 scale is 2^-e and every q is y
            for (size_t c = 0; c < bv.size()/32; c++) {
                const float sc = std::ldexp(1.0f, -(7 + (int) (rng() % 2)));
                for (int i = 0; i < 32; i++) {
                    bv[32*c + i] = (float) ((int) (rng() % 255) - 127) * sc;
                }
                bv[32*c + rng() % 32] = ((rng() & 1) ? 127.0f : -127.0f) * sc;
            }
        }
        ggml_backend_tensor_set(b, bv.data(), 0, ggml_nbytes(b));
        std::vector<int32_t> iv;
        std::vector<float> sv;
        if (ids) {
            // every id < 0 skips its slot, not only -1
            static const int32_t neg[] = { -1, -2, -1000, INT32_MIN };
            iv.resize(n_used*ntok);
            for (int64_t t = 0; t < ntok; t++) {
                for (int64_t u = 0; u < n_used; u++) {
                    int32_t e;
                    bool dup;
                    if (opts.one_large && u == 0) {
                        iv[t*n_used] = 0;
                        continue;
                    }
                    do {
                        // about one slot in four skipped, as a tiered stack sees
                        e = (rng() % 4 == 0) ? neg[rng() % 4] : (int32_t) (rng() % E);
                        dup = false;
                        for (int64_t v = 0; v < u; v++) {
                            dup |= e >= 0 && iv[t*n_used + v] == e;
                        }
                    } while (dup);
                    iv[t*n_used + u] = e;
                }
            }
            ggml_backend_tensor_set(ids, iv.data(), 0, ggml_nbytes(ids));
        }
        if (ws) {
            std::uniform_real_distribution<float> us(0.5f, 2.0f);
            sv.resize(ggml_nelements(ws));
            for (auto & v : sv) {
                v = us(rng);
            }
            ggml_backend_tensor_set(ws, sv.data(), 0, ggml_nbytes(ws));
        }
        if (xs) {
            std::vector<float> xv(ggml_nelements(xs));
            for (size_t i = 0; i < xv.size(); i++) {
                xv[i] = 0.25f*(float) (1 + i % 16);
            }
            ggml_backend_tensor_set(xs, xv.data(), 0, ggml_nbytes(xs));
        }

        ggml_tensor * or_ = E ? ggml_mul_mat_id_ext(ctx_g, wr, b, ids, ws, xs) : ggml_mul_mat_ext(ctx_g, wr, b, nullptr, xs);
        // a canary right after the repacked product's output (the graph's tensors are allocated in creation order): a
        // write past the output's last row lands in it
        ggml_tensor * canary = ggml_new_tensor_1d(ctx_g, GGML_TYPE_F32, 64);
        ggml_tensor * op_ = E ? ggml_mul_mat_id_ext(ctx_g, wp, b, ids, ws, xs) : ggml_mul_mat_ext(ctx_g, wp, b, nullptr, xs);
        // the scheduler places the op by the weight's buffer: the CPU device must accept the op on repacked weights
        const bool accepted = ggml_backend_dev_supports_op(ggml_backend_get_device(backend), or_);
        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf, or_);
        ggml_build_forward_expand(gf, op_);
        // the repacked product alone, for the reruns
        ggml_cgraph * gr = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gr, or_);
        ggml_backend_buffer_t buf_g = ggml_backend_alloc_ctx_tensors_from_buft(ctx_g, ggml_backend_cpu_buffer_type());
        // the bytes from the output's end to the canary's (the alignment gap included) hold a pattern
        uint8_t * const out_end = (uint8_t *) or_->data + ggml_nbytes(or_);
        const size_t guard = (size_t) ((uint8_t *) canary->data + ggml_nbytes(canary) - out_end);
        memset(out_end, 0xA5, guard);
        // NaN: a row that no thread writes shows
        memset(or_->data, 0xFF, ggml_nbytes(or_));
        memset(op_->data, 0xFF, ggml_nbytes(op_));
        ggml_backend_graph_compute(backend, gf);
        bool canary_ok = true;
        for (size_t i = 0; i < guard; i++) {
            canary_ok = canary_ok && out_end[i] == 0xA5;
        }
        if (!canary_ok) {
            printf("  the repacked product wrote past its output\n");
        }

        std::vector<float> vr(ggml_nelements(or_)), vp(ggml_nelements(op_));
        ggml_backend_tensor_get(or_, vr.data(), 0, ggml_nbytes(or_));
        ggml_backend_tensor_get(op_, vp.data(), 0, ggml_nbytes(op_));
        std::vector<double> mag;
        const std::vector<double> ref = reference(type, w, K, M, E, bv, ne11, ntok*opts.batch, n_used, iv, sv, mag);
        res.nmse = std::max(nmse_of(vr, ref, mag), nmse_of(vp, ref, mag));
        res.ok = accepted && canary_ok && res.nmse <= NMSE_TOL;
        if ((same_bits(type, M, E ? ntok*n_used : ntok) || (upstream_type(type) && ntok >= (E ? PLAIN_TOKENS : 8) && M >= 16)) && memcmp(vr.data(), vp.data(), vr.size()*sizeof(float)) != 0) {
            printf("  the plain weights' output has other bits than the repacked ones'\n");
            res.ok = false;
        }
        if (opts.one_large && plain_rows(type) && M >= 16) {
            // the experts with few columns stay with the kernels that plain weights take, whatever the others have
            std::vector<int64_t> count(E);
            for (int32_t e : iv) {
                if (e >= 0) {
                    count[e]++;
                }
            }
            int64_t other = 0, few = 0;
            for (size_t i = 0; i < iv.size(); i++) {
                if (iv[i] >= 0 && count[iv[i]] < 32) {
                    few++;
                    other += memcmp(vr.data() + i*M, vp.data() + i*M, M*sizeof(float)) != 0;
                }
            }
            if (few == 0 || other > 0) {
                printf("  %d of %d outputs of experts with few columns have other bits than with plain weights\n", (int) other, (int) few);
                res.ok = false;
            }
        }
        if (opts.exact) {
            // one wrong weight in one output passes the nmse limit at large K; here every output is exact
            for (size_t i = 0; i < vr.size() && res.ok; i++) {
                if ((double) vr[i] != ref[i] || (double) vp[i] != ref[i]) {
                    printf("  output %zu: %.9g (repacked), %.9g (plain), exact %.9g\n", i, vr[i], vp[i], ref[i]);
                    res.ok = false;
                    res.nmse = INFINITY;
                }
            }
        }
        if (!accepted) {
            printf("  the CPU device refuses the op on the repacked weight\n");
        }
        // the same inputs give the same bits (the SME builds split the groups between the SME and NEON paths)
        for (int i = 0; i < opts.rerun && res.ok; i++) {
            ggml_backend_graph_compute(backend, gr);
            std::vector<float> v2(vr.size());
            ggml_backend_tensor_get(or_, v2.data(), 0, ggml_nbytes(or_));
            if (memcmp(v2.data(), vr.data(), vr.size()*sizeof(float)) != 0) {
                printf("  the repacked output changed on a rerun\n");
                res.ok = false;
            }
        }
        ggml_backend_buffer_free(buf_g);
    }
    ggml_backend_buffer_free(buf_r);
    ggml_backend_buffer_free(buf_p);
    ggml_backend_buffer_free(buf_i);
    ggml_free(ctx_r);
    ggml_free(ctx_p);
    ggml_free(ctx_i);
    ggml_free(ctx_g);
    return res;
}

// a MUL_MAT on a view of a repacked weight (rows row0 .. row0 + rows of 64, the first ncols columns) and on the same
// view of a plain copy, both against the double reference of those weights. With `four`: the weight as two matrices of
// M/2 rows along its fourth dimension
static result view_result_case(ggml_backend_t backend, ggml_backend_buffer_type_t repack_buft, ggml_type type,
                               int64_t K, int64_t row0, int64_t rows, int64_t ncols, std::mt19937 & rng,
                               int64_t M = 64, int64_t ntok = 4, bool four = false) {
    result res;
    ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_r = ggml_init(ip);
    ggml_context * ctx_p = ggml_init(ip);
    ggml_context * ctx_g = ggml_init(ip);
    ggml_tensor * wr = four ? ggml_new_tensor_4d(ctx_r, type, K, M/2, 1, 2) : ggml_new_tensor_2d(ctx_r, type, K, M);
    ggml_tensor * wp = four ? ggml_new_tensor_4d(ctx_p, type, K, M/2, 1, 2) : ggml_new_tensor_2d(ctx_p, type, K, M);
    ggml_backend_buffer_t buf_r = ggml_backend_alloc_ctx_tensors_from_buft(ctx_r, repack_buft);
    ggml_backend_buffer_t buf_p = ggml_backend_alloc_ctx_tensors_from_buft(ctx_p, ggml_backend_cpu_buffer_type());
    if (wr->extra == nullptr) {
        res.skipped = true;
    } else {
        std::vector<uint8_t> w(ggml_nbytes(wr));
        fill_weights(w, type, 0, rng);
        ggml_backend_tensor_set(wr, w.data(), 0, w.size());
        ggml_backend_tensor_set(wp, w.data(), 0, w.size());
        // the view's weights: rows row0 .., the first ncols columns (whole blocks) of each
        const size_t rsz = ggml_row_size(type, K), vsz = ggml_row_size(type, ncols);
        std::vector<uint8_t> wv((size_t) rows*vsz);
        for (int64_t r = 0; r < rows; r++) {
            memcpy(wv.data() + r*vsz, w.data() + (row0 + r)*rsz, vsz);
        }
        ggml_tensor * vr = ggml_view_2d(ctx_g, wr, ncols, rows, wr->nb[1], row0*wr->nb[1]);
        ggml_tensor * vp = ggml_view_2d(ctx_g, wp, ncols, rows, wp->nb[1], row0*wp->nb[1]);
        ggml_tensor * b  = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, ncols, ntok);
        ggml_tensor * or_ = ggml_mul_mat(ctx_g, vr, b);
        ggml_tensor * op_ = ggml_mul_mat(ctx_g, vp, b);
        const bool accepted = ggml_backend_dev_supports_op(ggml_backend_get_device(backend), or_);
        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf, or_);
        ggml_build_forward_expand(gf, op_);
        ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
        ggml_gallocr_alloc_graph(galloc, gf);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> bv(ggml_nelements(b));
        for (auto & x : bv) {
            x = nd(rng);
        }
        ggml_backend_tensor_set(b, bv.data(), 0, ggml_nbytes(b));
        if (accepted) {
            ggml_backend_graph_compute(backend, gf);
            std::vector<float> vrv(ggml_nelements(or_)), vpv(ggml_nelements(op_));
            ggml_backend_tensor_get(or_, vrv.data(), 0, ggml_nbytes(or_));
            ggml_backend_tensor_get(op_, vpv.data(), 0, ggml_nbytes(op_));
            std::vector<double> mag;
            const std::vector<double> ref = reference(type, wv, ncols, rows, 0, bv, 1, ntok, 0, {}, {}, mag);
            res.nmse = std::max(nmse_of(vrv, ref, mag), nmse_of(vpv, ref, mag));
        } else {
            printf("  the CPU device refuses the op on the view\n");
            res.nmse = INFINITY;
        }
        res.ok = accepted && res.nmse <= NMSE_TOL;
        ggml_gallocr_free(galloc);
    }
    ggml_backend_buffer_free(buf_r);
    ggml_backend_buffer_free(buf_p);
    ggml_free(ctx_r);
    ggml_free(ctx_p);
    ggml_free(ctx_g);
    return res;
}

// a weight whose row count is not a multiple of 16 stays out of the repack: no traits, and the op on it is refused
// (MUL_MAT_ID on a stack of E matrices, or with `grouped` MUL_MAT on it)
static result refused_case(ggml_backend_t backend, ggml_backend_buffer_type_t repack_buft, ggml_type type, int64_t K,
                           int64_t M, int64_t E, bool grouped = false) {
    result res;
    ggml_init_params ip = { 8*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_context * ctx_i = ggml_init(ip);
    ggml_tensor * w   = E ? ggml_new_tensor_3d(ctx_w, type, K, M, E) : ggml_new_tensor_2d(ctx_w, type, K, M);
    ggml_tensor * b   = grouped ? ggml_new_tensor_3d(ctx_i, GGML_TYPE_F32, K, 2, E) :
                        E ? ggml_new_tensor_3d(ctx_i, GGML_TYPE_F32, K, 1, 2) : ggml_new_tensor_2d(ctx_i, GGML_TYPE_F32, K, 2);
    ggml_tensor * ids = E && !grouped ? ggml_new_tensor_2d(ctx_i, GGML_TYPE_I32, 2, 2) : nullptr;
    ggml_tensor * op  = ids ? ggml_mul_mat_id(ctx_i, w, b, ids) : ggml_mul_mat(ctx_i, w, b);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, repack_buft);
    const bool supported = ggml_backend_dev_supports_op(ggml_backend_get_device(backend), op);
    res.ok = w->extra == nullptr && !supported;
    res.nmse = res.ok ? 0.0 : INFINITY;
    ggml_backend_buffer_free(buf);
    ggml_free(ctx_w);
    ggml_free(ctx_i);
    return res;
}

// whether the AMX buffer, where the build and the machine have one, takes a Q8_0 weight of K x 64 only if the repack does not
static result amx_case(ggml_backend_t backend, int64_t K, bool repacked) {
    result res;
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    auto fn = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
    ggml_backend_buffer_type_t amx = nullptr;
    for (ggml_backend_buffer_type_t * b = fn ? fn(dev) : nullptr; b && *b; ++b) {
        if (strcmp(ggml_backend_buft_name(*b), "AMX") == 0) {
            amx = *b;
        }
    }
    res.ok = true;
    if (amx == nullptr) {
        return res;
    }
    ggml_init_params ip = { 4*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_context * ctx_i = ggml_init(ip);
    ggml_tensor * w  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q8_0, K, 64);
    ggml_tensor * op = ggml_mul_mat(ctx_i, w, ggml_new_tensor_2d(ctx_i, GGML_TYPE_F32, K, 2));
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, amx);
    res.ok = ggml_backend_dev_supports_op(dev, op) == !repacked;
    res.nmse = res.ok ? 0.0 : INFINITY;
    ggml_backend_buffer_free(buf);
    ggml_free(ctx_w);
    ggml_free(ctx_i);
    return res;
}

// a weight in four dimensions gets no more room than its bytes, so its rows cannot be filled up: no traits
static result filled_4d_case(ggml_backend_buffer_type_t repack_buft, ggml_type type, int64_t K) {
    result res;
    ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_4d(ctx, type, K, 32, 1, 2);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, repack_buft);
    res.ok = w->extra == nullptr;
    res.nmse = res.ok ? 0.0 : INFINITY;
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

// MUL_MAT on a stack of matrices of a type that is not the fork's (Q4_0, whose 2-D weights the repack buffer serves
// with kernels for two dimensions only): refused as before
static result foreign_stack_case(ggml_backend_t backend, ggml_backend_buffer_type_t repack_buft) {
    result res;
    ggml_init_params ip = { 8*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_context * ctx_i = ggml_init(ip);
    ggml_tensor * w  = ggml_new_tensor_3d(ctx_w, GGML_TYPE_Q4_0, 128, 16, 3);
    ggml_tensor * b  = ggml_new_tensor_3d(ctx_i, GGML_TYPE_F32, 128, 2, 3);
    ggml_tensor * op = ggml_mul_mat(ctx_i, w, b);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, repack_buft);
    res.ok = !ggml_backend_dev_supports_op(ggml_backend_get_device(backend), op);
    res.nmse = res.ok ? 0.0 : INFINITY;
    ggml_backend_buffer_free(buf);
    ggml_free(ctx_w);
    ggml_free(ctx_i);
    return res;
}

// MUL_MAT on a weight in groups: a stack of G matrices [K, M, G] against b [K, n, G*rep] (matrix i of b takes matrix
// i / rep of the weight), on a repacked and a plain copy, both against the double reference. With `permuted`, b is a
// permuted view of a tensor [K, G*rep, n]: its columns are not in memory order. With several streams b is
// [K, n, G*rep, streams], as the streams of a cache give it (attn_v_b)
static result grouped_case(ggml_backend_t backend, ggml_backend_buffer_type_t repack_buft, ggml_type type, int64_t K,
                           int64_t M, int64_t G, int64_t rep, int64_t n, bool permuted, std::mt19937 & rng,
                           const case_opts & opts = {}) {
    result res;
    ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_r = ggml_init(ip);
    ggml_context * ctx_p = ggml_init(ip);
    ggml_context * ctx_i = ggml_init(ip);
    ggml_context * ctx_g = ggml_init(ip);
    const int64_t nmat = G*rep*opts.streams;

    ggml_tensor * wn = opts.neighbour ? ggml_new_tensor_3d(ctx_r, type, K, M, G) : nullptr;
    ggml_tensor * wr = ggml_new_tensor_3d(ctx_r, type, K, M, G);
    ggml_tensor * wp = ggml_new_tensor_3d(ctx_p, type, K, M, G);
    ggml_tensor * b0 = permuted ? ggml_new_tensor_3d(ctx_i, GGML_TYPE_F32, K, nmat, n) : ggml_new_tensor_3d(ctx_i, GGML_TYPE_F32, K, n, nmat);
    ggml_tensor * xs = opts.xs ? ggml_new_tensor_1d(ctx_i, GGML_TYPE_F32, 1) : nullptr;

    repack_buft = buft_of(repack_buft, type);
    ggml_backend_buffer_t buf_r = ggml_backend_alloc_ctx_tensors_from_buft(ctx_r, repack_buft);
    ggml_backend_buffer_t buf_p = ggml_backend_alloc_ctx_tensors_from_buft(ctx_p, ggml_backend_cpu_buffer_type());
    ggml_backend_buffer_t buf_i = ggml_backend_alloc_ctx_tensors_from_buft(ctx_i, ggml_backend_cpu_buffer_type());
    if (wr->extra == nullptr && repack_buft != ggml_backend_cpu_buffer_type()) {
        res.skipped = true;
    } else {
        std::vector<uint8_t> w(ggml_nbytes(wr));
        fill_weights(w, type, opts.wmode, rng, opts.exact);
        if (opts.inplace) {
            memcpy(wr->data, w.data(), w.size());
            ggml_backend_tensor_set(wr, wr->data, 0, w.size());
        } else {
            ggml_backend_tensor_set(wr, w.data(), 0, w.size());
        }
        ggml_backend_tensor_set(wp, w.data(), 0, w.size());
        if (wn != nullptr) {
            std::vector<uint8_t> wnb(ggml_nbytes(wn));
            fill_weights(wnb, type, opts.wmode, rng, opts.exact);
            ggml_backend_tensor_set(wn, wnb.data(), 0, wnb.size());
        }
        // b0's columns (K floats each) in its memory order
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> bv(ggml_nelements(b0));
        for (auto & v : bv) {
            v = nd(rng);
        }
        if (opts.exact) {
            for (size_t c = 0; c < bv.size()/32; c++) {
                const float sc = std::ldexp(1.0f, -(7 + (int) (rng() % 2)));
                for (int i = 0; i < 32; i++) {
                    bv[32*c + i] = (float) ((int) (rng() % 255) - 127) * sc;
                }
                bv[32*c + rng() % 32] = ((rng() & 1) ? 127.0f : -127.0f) * sc;
            }
        }
        ggml_backend_tensor_set(b0, bv.data(), 0, ggml_nbytes(b0));
        if (xs) {
            const float xv = 0.75f;
            ggml_backend_tensor_set(xs, &xv, 0, sizeof(xv));
        }

        ggml_tensor * b   = ggml_view_4d(ctx_g, b0, K, n, G*rep, opts.streams, b0->nb[permuted ? 2 : 1], b0->nb[permuted ? 1 : 2],
                                         G*rep*b0->nb[permuted ? 1 : 2], 0);
        // with `view`: the weights through a view of the stack that leaves out the last 16 rows of every matrix (the
        // stack's own nb[2], so each matrix of the view starts where the stack's does)
        const int64_t Mv = opts.view ? M - 16 : M;
        ggml_tensor * ur  = opts.view ? ggml_view_3d(ctx_g, wr, K, Mv, G, wr->nb[1], wr->nb[2], 0) : wr;
        ggml_tensor * up  = opts.view ? ggml_view_3d(ctx_g, wp, K, Mv, G, wp->nb[1], wp->nb[2], 0) : wp;
        ggml_tensor * or_ = ggml_mul_mat_ext(ctx_g, ur, b, nullptr, xs);
        ggml_tensor * canary = ggml_new_tensor_1d(ctx_g, GGML_TYPE_F32, 64);
        ggml_tensor * op_ = ggml_mul_mat_ext(ctx_g, up, b, nullptr, xs);
        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf, or_);
        ggml_build_forward_expand(gf, op_);
        ggml_backend_buffer_t buf_g = ggml_backend_alloc_ctx_tensors_from_buft(ctx_g, ggml_backend_cpu_buffer_type());
        // after the allocation: a view of the repacked weight has its buffer (and its traits) only now
        const bool accepted = ggml_backend_dev_supports_op(ggml_backend_get_device(backend), or_);
        uint8_t * const out_end = (uint8_t *) or_->data + ggml_nbytes(or_);
        const size_t guard = (size_t) ((uint8_t *) canary->data + ggml_nbytes(canary) - out_end);
        memset(out_end, 0xA5, guard);
        ggml_backend_graph_compute(backend, gf);
        bool canary_ok = true;
        for (size_t i = 0; i < guard; i++) {
            canary_ok = canary_ok && out_end[i] == 0xA5;
        }
        if (!canary_ok) {
            printf("  the repacked product wrote past its output\n");
        }

        std::vector<float> vr(ggml_nelements(or_)), vp(ggml_nelements(op_));
        ggml_backend_tensor_get(or_, vr.data(), 0, ggml_nbytes(or_));
        ggml_backend_tensor_get(op_, vp.data(), 0, ggml_nbytes(op_));

        // the double reference: output [Mv, n, nmat], column (i11, i12) of b against matrix i12 / rep of the weight
        const size_t row_size = ggml_row_size(type, K);
        std::vector<float> wf((size_t) G*M*K), yf((size_t) K);
        for (int64_t r = 0; r < G*M; r++) {
            ggml_get_type_traits(type)->to_float(w.data() + r*row_size, wf.data() + r*K, K);
        }
        std::vector<uint8_t> q8(ggml_row_size(GGML_TYPE_Q8_0, K));
        std::vector<double> ref(vr.size()), mag(vr.size());
        for (int64_t i12 = 0; i12 < nmat; i12++) {
            for (int64_t i11 = 0; i11 < n; i11++) {
                const float * col = bv.data() + (permuted ? i12 + nmat*i11 : i11 + n*i12)*K;
                ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(col, q8.data(), K);
                ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(q8.data(), yf.data(), K);
                for (int64_t m = 0; m < Mv; m++) {
                    const float * wrow = wf.data() + ((i12 % (G*rep)/rep)*M + m)*K;
                    double acc = 0.0, am = 0.0;
                    for (int64_t k = 0; k < K; k++) {
                        const double p = (double) wrow[k]*yf[k];
                        acc += p;
                        am  += std::fabs(p);
                    }
                    ref[(i12*n + i11)*Mv + m] = acc;
                    mag[(i12*n + i11)*Mv + m] = am;
                }
            }
        }
        res.nmse = std::max(nmse_of(vr, ref, mag), nmse_of(vp, ref, mag));
        res.ok = accepted && canary_ok && res.nmse <= NMSE_TOL;
        if ((same_bits(type, M, n) || (upstream_type(type) && n >= 8 && M >= 16)) && memcmp(vr.data(), vp.data(), vr.size()*sizeof(float)) != 0) {
            printf("  the plain weights' output has other bits than the repacked ones'\n");
            res.ok = false;
        }
        if (opts.exact) {
            for (size_t i = 0; i < vr.size() && res.ok; i++) {
                if ((double) vr[i] != ref[i] || (double) vp[i] != ref[i]) {
                    printf("  output %zu: %.9g (repacked), %.9g (plain), exact %.9g\n", i, vr[i], vp[i], ref[i]);
                    res.ok = false;
                    res.nmse = INFINITY;
                }
            }
        }
        if (!accepted) {
            printf("  the CPU device refuses the op on the repacked weight\n");
        }
        for (int i = 0; i < opts.rerun && res.ok; i++) {
            ggml_backend_graph_compute(backend, gf);
            std::vector<float> v2(vr.size());
            ggml_backend_tensor_get(or_, v2.data(), 0, ggml_nbytes(or_));
            if (memcmp(v2.data(), vr.data(), vr.size()*sizeof(float)) != 0) {
                printf("  the repacked output changed on a rerun\n");
                res.ok = false;
            }
        }
        ggml_backend_buffer_free(buf_g);
    }
    ggml_backend_buffer_free(buf_r);
    ggml_backend_buffer_free(buf_p);
    ggml_backend_buffer_free(buf_i);
    ggml_free(ctx_r);
    ggml_free(ctx_p);
    ggml_free(ctx_i);
    ggml_free(ctx_g);
    return res;
}

// a view of a repacked weight from row row0, its row stride stride_mult times the weight's: the op on it must be
// refused (refuse) or accepted. Stride 0 (no product can take it: ggml_mul_mat refuses a transposed weight): the view
// gets no traits, and its initialization in the repack buffer survives (a modulo by its row stride would trap)
static result view_case(ggml_backend_t backend, ggml_backend_buffer_type_t repack_buft, ggml_type type, int64_t K,
                        int64_t row0, int stride_mult, bool refuse, int64_t vcols = 0) {
    result res;
    ggml_init_params ip = { 8*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_context * ctx_i = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_2d(ctx_w, type, K, 48);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, repack_buft);
    // as the graph allocator makes it: in the weight's (repack) buffer
    // vcols: the view's row length (default K; wider than the weight's rows must be refused)
    const int64_t vk = vcols ? vcols : K;
    ggml_tensor * v  = ggml_view_2d(ctx_i, w, vk, 16, stride_mult*w->nb[1], row0*w->nb[1]);
    ggml_backend_view_init(v);
    if (stride_mult == 0) {
        res.ok = w->extra != nullptr && v->extra == nullptr && refuse;
    } else {
        ggml_tensor * b  = ggml_new_tensor_2d(ctx_i, GGML_TYPE_F32, vk, 2);
        ggml_tensor * op = ggml_mul_mat(ctx_i, v, b);
        res.ok = w->extra != nullptr && (v->extra == nullptr) == refuse &&
                 ggml_backend_dev_supports_op(ggml_backend_get_device(backend), op) != refuse;
    }
    res.nmse = res.ok ? 0.0 : INFINITY;
    ggml_backend_buffer_free(buf);
    ggml_free(ctx_w);
    ggml_free(ctx_i);
    return res;
}

// P5_4 / T3_7 and their twins P5_2 / T3_3 holding the same codes and scales: both quantized by the base library's
// reference quantizer from the same lattice weights (code * d, one code of every 64 at +-lim, so both pick d and the
// codes back), they must repack to byte-identical buffers, and their products (MUL_MAT, or MUL_MAT_ID with E experts) must
// be equal bit for bit
static result twin_case(ggml_backend_t backend, ggml_backend_buffer_type_t repack_buft, ggml_type type, ggml_type twin,
                        int lim, int64_t K, int64_t M, int64_t E, std::mt19937 & rng) {
    result res;
    const int64_t nmat = E ? E : 1, n = K*M*nmat, ntok = 9, n_used = 2;
    ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_context * ctx_g = ggml_init(ip);
    ggml_tensor * wa = E ? ggml_new_tensor_3d(ctx_w, type, K, M, E) : ggml_new_tensor_2d(ctx_w, type, K, M);
    ggml_tensor * wb = E ? ggml_new_tensor_3d(ctx_w, twin, K, M, E) : ggml_new_tensor_2d(ctx_w, twin, K, M);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, repack_buft);
    if (wa->extra == nullptr || wb->extra == nullptr) {
        res.skipped = true;
    } else {
        std::uniform_int_distribution<int> code_d(-lim, lim);
        std::uniform_real_distribution<float> ud(-8.0f, -2.0f);
        std::vector<float> x(n), xa(n), xb(n);
        for (int64_t g = 0; g < n/64; g++) {
            const float d = ggml_fp16_to_fp32(ggml_fp32_to_fp16(std::exp2(ud(rng))));
            for (int i = 0; i < 64; i++) {
                x[64*g + i] = (float) code_d(rng) * d;
            }
            x[64*g + (int) (rng() % 64)] = (float) ((rng() & 1) ? lim : -lim) * d;
        }
        std::vector<uint8_t> qa(ggml_nbytes(wa)), qb(ggml_nbytes(wb));
        ggml_get_type_traits(type)->from_float_ref(x.data(), qa.data(), n);
        ggml_get_type_traits(twin)->from_float_ref(x.data(), qb.data(), n);
        ggml_get_type_traits(type)->to_float(qa.data(), xa.data(), n);
        ggml_get_type_traits(twin)->to_float(qb.data(), xb.data(), n);
        const bool lattice = memcmp(xa.data(), x.data(), n*sizeof(float)) == 0 && memcmp(xb.data(), x.data(), n*sizeof(float)) == 0;
        if (!lattice) {
            printf("  the two quantizations do not hold the same weights\n");
        }
        ggml_backend_tensor_set(wa, qa.data(), 0, qa.size());
        ggml_backend_tensor_set(wb, qb.data(), 0, qb.size());
        const size_t room = ggml_backend_buffer_get_alloc_size(buf, wa);
        const bool same_bytes = room == ggml_backend_buffer_get_alloc_size(buf, wb) && memcmp(wa->data, wb->data, room) == 0;
        if (!same_bytes) {
            printf("  the repacked buffers differ\n");
        }
        ggml_tensor * b   = E ? ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, K, 1, ntok) : ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, K, ntok);
        ggml_tensor * ids = E ? ggml_new_tensor_2d(ctx_g, GGML_TYPE_I32, n_used, ntok) : nullptr;
        ggml_tensor * oa  = E ? ggml_mul_mat_id(ctx_g, wa, b, ids) : ggml_mul_mat(ctx_g, wa, b);
        ggml_tensor * ob  = E ? ggml_mul_mat_id(ctx_g, wb, b, ids) : ggml_mul_mat(ctx_g, wb, b);
        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf, oa);
        ggml_build_forward_expand(gf, ob);
        ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
        ggml_gallocr_alloc_graph(galloc, gf);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> bv(ggml_nelements(b));
        for (auto & v : bv) {
            v = nd(rng);
        }
        ggml_backend_tensor_set(b, bv.data(), 0, ggml_nbytes(b));
        if (E) {
            std::vector<int32_t> iv(n_used*ntok);
            for (auto & v : iv) {
                v = (int32_t) (rng() % E);
            }
            ggml_backend_tensor_set(ids, iv.data(), 0, ggml_nbytes(ids));
        }
        ggml_backend_graph_compute(backend, gf);
        std::vector<float> va(ggml_nelements(oa)), vb(ggml_nelements(ob));
        ggml_backend_tensor_get(oa, va.data(), 0, ggml_nbytes(oa));
        ggml_backend_tensor_get(ob, vb.data(), 0, ggml_nbytes(ob));
        const bool same_out = memcmp(va.data(), vb.data(), va.size()*sizeof(float)) == 0;
        if (!same_out) {
            printf("  the products differ\n");
        }
        res.ok = lattice && same_bytes && same_out;
        res.nmse = res.ok ? 0.0 : INFINITY;
        ggml_gallocr_free(galloc);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx_w);
    ggml_free(ctx_g);
    return res;
}

// a child run without ggml's debugger backtrace (slow, and noise in a run meant to abort)
static void setenv_no_backtrace() {
#if defined(_WIN32)
    _putenv_s("GGML_NO_BACKTRACE", "1");
#else
    setenv("GGML_NO_BACKTRACE", "1", 1);
#endif
}

// a grown U27_1 weight and a U27_2 weight holding the same codes (built from the base dequantizer's levels: d times
// code - 13) must repack to the same bytes, so every product on them is the same
static result same_bytes_case(ggml_backend_buffer_type_t repack_buft, int64_t K, int64_t M, bool inplace,
                              std::mt19937 & rng, int64_t E = 0) {
    result res;
    ggml_init_params ip = { 8*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    // E: a stack of E matrices
    ggml_tensor * wa = E ? ggml_new_tensor_3d(ctx_w, GGML_TYPE_U27_1, K, M, E) : ggml_new_tensor_2d(ctx_w, GGML_TYPE_U27_1, K, M);
    ggml_tensor * wb = E ? ggml_new_tensor_3d(ctx_w, GGML_TYPE_U27_2, K, M, E) : ggml_new_tensor_2d(ctx_w, GGML_TYPE_U27_2, K, M);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, repack_buft);
    if (wa->extra == nullptr || wb->extra == nullptr) {
        res.skipped = true;
    } else {
        std::vector<uint8_t> a(ggml_nbytes(wa)), b(ggml_nbytes(wb), 0);
        fill_weights(a, GGML_TYPE_U27_1, 0, rng);
        const int64_t nblk = (int64_t) a.size()/ggml_type_size(GGML_TYPE_U27_1);
        const size_t sa = ggml_type_size(GGML_TYPE_U27_1), sb = ggml_type_size(GGML_TYPE_U27_2);
        std::vector<float> wf(128), wg(128);
        bool exact = true;
        for (int64_t i = 0; i < nblk; i++) {
            ggml_get_type_traits(GGML_TYPE_U27_1)->to_float(a.data() + i*sa, wf.data(), 128);
            ggml_fp16_t dh;
            memcpy(&dh, a.data() + i*sa, sizeof(dh));
            const float d = ggml_fp16_to_fp32(dh);
            uint8_t * blk = b.data() + i*sb;
            for (int j = 0; j < 128; j++) {
                const int level = (int) std::lround(wf[j]/d);
                exact = exact && level >= -13 && level <= 13 && wf[j] == d*(float) level;
                const int code = level + 13;
                // code j at bits 5 j .. 5 j + 4 of the little-endian stream
                for (int k = 0; k < 5; k++) {
                    if (code >> k & 1) {
                        blk[(5*j + k)/8] |= (uint8_t) (1u << ((5*j + k) % 8));
                    }
                }
            }
            memcpy(blk + 80, &dh, sizeof(dh));
            // the U27_2 block reads back as the same weights
            ggml_get_type_traits(GGML_TYPE_U27_2)->to_float(blk, wg.data(), 128);
            exact = exact && memcmp(wf.data(), wg.data(), sizeof(float)*128) == 0;
        }
        if (inplace) {
            // the rooms past the source bytes hold two different patterns: a repack that reads the padding from them
            // instead of zeros gives two different buffers
            memset(wa->data, 0x5A, ggml_backend_buffer_get_alloc_size(buf, wa));
            memset(wb->data, 0xC3, ggml_backend_buffer_get_alloc_size(buf, wb));
            memcpy(wa->data, a.data(), a.size());
            memcpy(wb->data, b.data(), b.size());
            ggml_backend_tensor_set(wa, wa->data, 0, a.size());
            ggml_backend_tensor_set(wb, wb->data, 0, b.size());
        } else {
            ggml_backend_tensor_set(wa, a.data(), 0, a.size());
            ggml_backend_tensor_set(wb, b.data(), 0, b.size());
        }
        // the whole room of each (a padded weight's zero rows included)
        const size_t room = ggml_backend_buffer_get_alloc_size(buf, wb);
        const bool same = room == ggml_backend_buffer_get_alloc_size(buf, wa) && memcmp(wa->data, wb->data, room) == 0;
        if (!exact) {
            printf("  the U27_1 levels do not convert exactly to U27_2\n");
        }
        res.ok = exact && same;
        res.nmse = res.ok ? 0.0 : INFINITY;
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx_w);
    return res;
}

// views of a repacked stack of 3 matrices of 32 rows: `from` 0 the first two matrices (the stack's own nb[2]), 1 the
// last two (from matrix 1), 2 two matrices of 16 rows 16 rows apart (another nb[2]), 3 the first matrix's rows in two
// dimensions. The view's traits must be none (refuse) or the weight's
static result stack_view_case(ggml_backend_buffer_type_t repack_buft, ggml_type type, int64_t K, int from, bool refuse) {
    result res;
    ggml_init_params ip = { 8*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_context * ctx_i = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_3d(ctx_w, type, K, 32, 3);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, repack_buft);
    ggml_tensor * v = from == 0 ? ggml_view_3d(ctx_i, w, K, 32, 2, w->nb[1], w->nb[2], 0) :
                      from == 1 ? ggml_view_3d(ctx_i, w, K, 32, 2, w->nb[1], w->nb[2], w->nb[2]) :
                      from == 2 ? ggml_view_3d(ctx_i, w, K, 16, 2, w->nb[1], 16*w->nb[1], 0) :
                                  ggml_view_2d(ctx_i, w, K, 32, w->nb[1], 0);
    ggml_backend_view_init(v);
    res.ok = w->extra != nullptr && (v->extra == nullptr) == refuse;
    res.nmse = res.ok ? 0.0 : INFINITY;
    ggml_backend_buffer_free(buf);
    ggml_free(ctx_w);
    ggml_free(ctx_i);
    return res;
}

// a view of a repacked weight in 3 dimensions (two of its 16-row groups as two matrices): its traits must be none
// (refuse) or the weight's
static result view3d_case(ggml_backend_buffer_type_t repack_buft, ggml_type type, int64_t K, bool refuse) {
    result res;
    ggml_init_params ip = { 8*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_context * ctx_i = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_2d(ctx_w, type, K, 48);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, repack_buft);
    ggml_tensor * v = ggml_view_3d(ctx_i, w, K, 16, 2, w->nb[1], 16*w->nb[1], 0);
    ggml_backend_view_init(v);
    res.ok = w->extra != nullptr && (v->extra == nullptr) == refuse;
    res.nmse = res.ok ? 0.0 : INFINITY;
    ggml_backend_buffer_free(buf);
    ggml_free(ctx_w);
    ggml_free(ctx_i);
    return res;
}

// T3_2's scale codes one at a time: each of the 256 grid codes at each of the four places of a block. Column t's
// activations are zero outside sub-block t + first, and row r's sub-block s has the code r + 64 s (mod 256), so an output
// is the exact sum of one sub-block times one grid value: rounded once, as the reference is here. The nmse of the other
// cases weighs a small scale's outputs by their size and would not see a wrong one. One column, then four.
static result grid_codes_case(ggml_backend_t backend, ggml_backend_buffer_type_t repack_buft, std::mt19937 & rng) {
    result res;
    const int64_t K = 4*SUB_K, M = 256;
    ggml_init_params ip = { 8*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_tensor * wt = ggml_new_tensor_2d(ctx_w, GGML_TYPE_T3_2, K, M);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, repack_buft);
    if (wt->extra == nullptr) {
        res.skipped = true;
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx_w);
        return res;
    }
    std::vector<uint8_t> w(ggml_nbytes(wt));
    fill_weights(w, GGML_TYPE_T3_2, 0, rng);
    for (int64_t r = 0; r < M; r++) {
        for (int s = 0; s < 4; s++) {
            w[r*ggml_row_size(GGML_TYPE_T3_2, K) + s] = (uint8_t) (r + 64*s);
        }
    }
    ggml_backend_tensor_set(wt, w.data(), 0, w.size());
    res.ok = true;
    const int64_t shapes[][2] = { {1, 0}, {1, 1}, {1, 2}, {1, 3}, {4, 0} };
    for (const auto & sh : shapes) {
        const int64_t ntok = sh[0], first = sh[1];
        ggml_context * ctx_g = ggml_init(ip);
        ggml_tensor * b  = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, K, ntok);
        ggml_tensor * op = ggml_mul_mat(ctx_g, wt, b);
        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf, op);
        ggml_backend_buffer_t buf_g = ggml_backend_alloc_ctx_tensors_from_buft(ctx_g, ggml_backend_cpu_buffer_type());
        // y / 128, y in -127 .. 127 with one |y| = 127 a chunk: every q is y
        std::vector<float> bv(ggml_nelements(b), 0.0f);
        for (int64_t t = 0; t < ntok; t++) {
            float * y = bv.data() + t*K + (t + first)*SUB_K;
            for (int64_t i = 0; i < SUB_K; i++) {
                y[i] = (float) ((int) (rng() % 255) - 127)/128.0f;
            }
            for (int64_t i = 0; i < SUB_K; i += 32) {
                y[i + rng() % 32] = 127.0f/128.0f;
            }
        }
        ggml_backend_tensor_set(b, bv.data(), 0, ggml_nbytes(b));
        ggml_backend_graph_compute(backend, gf);
        std::vector<float> v(ggml_nelements(op));
        ggml_backend_tensor_get(op, v.data(), 0, ggml_nbytes(op));
        std::vector<double> mag;
        const std::vector<double> ref = reference(GGML_TYPE_T3_2, w, K, M, 0, bv, 1, ntok, 0, {}, {}, mag);
        for (size_t i = 0; i < v.size(); i++) {
            if (v[i] != (float) ref[i]) {
                const int64_t t = (int64_t) i/M, r = (int64_t) i % M;
                printf("  code %d, place %d, %d columns: %.9g, exact %.9g\n", (int) ((r + 64*(t + first)) % 256), (int) (t + first),
                       (int) ntok, v[i], (float) ref[i]);
                res.ok = false;
                res.nmse = INFINITY;
            }
        }
        ggml_backend_buffer_free(buf_g);
        ggml_free(ctx_g);
    }
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx_w);
    return res;
}

// every tile of the digit forms, on one thread with exact outputs: 1 .. 4 groups of 16 rows (then 19, in blocks that take
// turns on the activations) against 1 .. 17 columns, and 65 and 130 (two and three blocks of columns)
static result tiles_case(ggml_backend_t backend, ggml_backend_buffer_type_t repack_buft, ggml_type type, int64_t K, std::mt19937 & rng) {
    result res;
    res.ok = true;
    case_opts o;
    o.exact = true;
    set_threads(backend, 1);
    for (int64_t groups : {1, 2, 3, 4, 19}) {
        for (int64_t n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 65, 130}) {
            const result r = run_case(backend, repack_buft, type, K, 16*groups, 0, 0, 0, n, false, rng, o);
            res.skipped = res.skipped || r.skipped;
            res.nmse    = std::max(res.nmse, r.nmse);
            if (!r.skipped && !r.ok) {
                printf("  %d groups, %d columns\n", (int) groups, (int) n);
                res.ok = false;
            }
        }
    }
    set_threads(backend, 4);
    return res;
}

// --refused-view-child: the product on a view the repack refuses (from row 8), computed on the CPU backend directly
// (as a CPU-only scheduler would place it): must abort; returns 1 if it does not
static int compute_refused_view(ggml_backend_t backend, ggml_backend_buffer_type_t repack_buft) {
#if !defined(_WIN32)
    // no core file from the abort
    const struct rlimit no_core = { 0, 0 };
    setrlimit(RLIMIT_CORE, &no_core);
#endif
    const int64_t K = 1024;
    ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_context * ctx_g = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_2d(ctx_w, GGML_TYPE_U27_1, K, 48);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, repack_buft);
    if (w->extra == nullptr) {
        printf("SKIP: this build has no fork repack\n");
        return 0;
    }
    std::mt19937 rng(1);
    std::vector<uint8_t> wb(ggml_nbytes(w));
    fill_weights(wb, GGML_TYPE_U27_1, 0, rng);
    ggml_backend_tensor_set(w, wb.data(), 0, wb.size());
    ggml_tensor * v  = ggml_view_2d(ctx_g, w, K, 32, w->nb[1], 8*w->nb[1]);
    ggml_tensor * b  = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, K, 2);
    ggml_tensor * op = ggml_mul_mat(ctx_g, v, b);
    ggml_cgraph * gf = ggml_new_graph(ctx_g);
    ggml_build_forward_expand(gf, op);
    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    ggml_gallocr_alloc_graph(galloc, gf);
    std::vector<float> bv(ggml_nelements(b), 1.0f);
    ggml_backend_tensor_set(b, bv.data(), 0, ggml_nbytes(b));
    ggml_backend_graph_compute(backend, gf);
    printf("FAIL: the product on a refused view ran\n");
    ggml_gallocr_free(galloc);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx_w);
    ggml_free(ctx_g);
    return 1;
}

// A batch that asks for no output leaves a model's last layer without a column (MUL_MAT) or a slot (MUL_MAT_ID). The product has
// nothing to compute; the node behind it has
static result no_columns_case(ggml_backend_t backend, ggml_backend_buffer_type_t repack_buft, ggml_type type, int64_t K, bool experts) {
    result r;
    ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_context * ctx_g = ggml_init(ip);
    ggml_tensor * w = experts ? ggml_new_tensor_3d(ctx_w, type, K, 32, 3) : ggml_new_tensor_2d(ctx_w, type, K, 32);
    repack_buft = buft_of(repack_buft, type);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, repack_buft);
    if (w->extra == nullptr && repack_buft != ggml_backend_cpu_buffer_type()) {
        r.skipped = true;
    } else {
        ggml_tensor * some = ggml_new_tensor_1d(ctx_g, GGML_TYPE_F32, 100);
        ggml_tensor * op   = experts ? ggml_mul_mat_id(ctx_g, w, ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, K, 1, 0), ggml_new_tensor_2d(ctx_g, GGML_TYPE_I32, 4, 0))
                                     : ggml_mul_mat(ctx_g, w, ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, K, 0));
        ggml_tensor * behind = ggml_sqr(ctx_g, some);
        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf, op);
        ggml_build_forward_expand(gf, behind);
        ggml_backend_buffer_t buf_g = ggml_backend_alloc_ctx_tensors_from_buft(ctx_g, ggml_backend_cpu_buffer_type());
        for (int i = 0; i < 100; i++) {
            ((float *) some->data)[i] = (float) i;
        }
        r.ok = ggml_nelements(op) == 0 && ggml_backend_supports_op(backend, op) && ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
        for (int i = 0; i < 100; i++) {
            r.ok = r.ok && ((const float *) behind->data)[i] == (float) (i*i);
        }
        ggml_backend_buffer_free(buf_g);
    }
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx_w);
    ggml_free(ctx_g);
    return r;
}

int main(int argc, char ** argv) {
    ggml_backend_t backend = ggml_backend_cpu_init();
    set_threads(backend, 4);
    ggml_backend_buffer_type_t repack_buft = find_repack_buft(ggml_backend_get_device(backend));
    if (!repack_buft) {
        printf("SKIP: no CPU_REPACK buffer type\n");
        ggml_backend_free(backend);
        return 0;
    }
    if (argc > 1 && strcmp(argv[1], "--refused-view-child") == 0) {
        return compute_refused_view(backend, repack_buft);
    }
    if (argc > 1 && strcmp(argv[1], "--refused-view") == 0) {
        // the child must die on SIGABRT (POSIX: directly, or as the shell's 128 + SIGABRT) or with abort()'s exit code
        // 3 (Windows); a run that returns (1) or crashes another way fails
        ggml_backend_free(backend);
        if (!has_fork_repack(repack_buft)) {
            printf("SKIP: this build has no fork repack\n");
            return 0;
        }
        if (std::system(nullptr) == 0) {
            printf("SKIP: no command processor to run the child\n");
            return 0;
        }
        setenv_no_backtrace();
        const std::string cmd = "\"" + std::string(argv[0]) + "\" --refused-view-child";
        int st = std::system(cmd.c_str());
#if defined(_WIN32)
        const bool aborted = st == 3;
#else
        const bool aborted = st != -1 && ((WIFSIGNALED(st) && WTERMSIG(st) == SIGABRT) ||
                                          (WIFEXITED(st) && WEXITSTATUS(st) == 128 + SIGABRT));
#endif
        printf("%s: the product on a refused view %s (status %d)\n", aborted ? "OK" : "FAIL",
               aborted ? "aborted" : "did not abort", st);
        return aborted ? 0 : 1;
    }
    std::mt19937 rng(4321);
    struct tcase { ggml_type type; int64_t K; };
    const tcase types[] = {
        { GGML_TYPE_T3_1, 2304 }, { GGML_TYPE_T3_1, 1024 }, { GGML_TYPE_T3_1, 128 },
        { GGML_TYPE_T3_2, 1024 }, { GGML_TYPE_T3_2, 5120 }, { GGML_TYPE_T3_2, 3584 }, { GGML_TYPE_T3_2, 3072 },
        { GGML_TYPE_T3_2, 1536 }, { GGML_TYPE_T3_2, 7168 }, { GGML_TYPE_T3_2, 4096 },
        { GGML_TYPE_T3_3, 2560 }, { GGML_TYPE_T3_3, 640 }, { GGML_TYPE_T3_3, 128 },
        { GGML_TYPE_T3_4, 2304 }, { GGML_TYPE_T3_4, 256 }, { GGML_TYPE_T3_4, 768 },
        { GGML_TYPE_T3_7, 2560 }, { GGML_TYPE_T3_7, 640 },
        { GGML_TYPE_U9_1, 2304 }, { GGML_TYPE_U9_1, 640 }, { GGML_TYPE_U9_1, 128 },
        { GGML_TYPE_U9_2, 2304 }, { GGML_TYPE_U9_2, 5120 }, { GGML_TYPE_U9_2, 256 },
        { GGML_TYPE_U9_2, 1536 }, { GGML_TYPE_U9_2, 7168 }, { GGML_TYPE_U9_2, 768 },
        { GGML_TYPE_U27_1, 1024 }, { GGML_TYPE_U27_1, 128 }, { GGML_TYPE_U27_1, 7168 }, { GGML_TYPE_U27_1, 5632 },
        { GGML_TYPE_U81_1, 2048 }, { GGML_TYPE_U81_1, 128 },
        { GGML_TYPE_U27_2, 1024 }, { GGML_TYPE_U27_2, 128 },
        { GGML_TYPE_P5_1, 2560 }, { GGML_TYPE_P5_1, 640 }, { GGML_TYPE_P5_1, 128 },
        { GGML_TYPE_P5_2, 2560 }, { GGML_TYPE_P5_2, 640 }, { GGML_TYPE_P5_2, 128 },
        { GGML_TYPE_P5_4, 2560 }, { GGML_TYPE_P5_4, 640 },
        { GGML_TYPE_C3_1, 2304 }, { GGML_TYPE_C3_1, 256 }, { GGML_TYPE_C3_1, 768 }, { GGML_TYPE_C3_1, 4096 }, { GGML_TYPE_C3_1, 6656 }, { GGML_TYPE_C3_1, 19968 },
        { GGML_TYPE_C5_1, 1536 }, { GGML_TYPE_C5_1, 512 }, { GGML_TYPE_C5_1, 4096 }, { GGML_TYPE_C5_1, 6656 }, { GGML_TYPE_C5_1, 19968 },
        { GGML_TYPE_C9_1, 2304 }, { GGML_TYPE_C9_1, 256 }, { GGML_TYPE_C9_1, 4096 }, { GGML_TYPE_C9_1, 6656 }, { GGML_TYPE_C9_1, 19968 },
        { GGML_TYPE_C27_1, 1024 }, { GGML_TYPE_C27_1, 256 }, { GGML_TYPE_C27_1, 4096 }, { GGML_TYPE_C27_1, 6656 }, { GGML_TYPE_C27_1, 19968 },
        { GGML_TYPE_Q5_0, 1536 }, { GGML_TYPE_Q5_0, 320 }, { GGML_TYPE_Q5_0, 128 },
        { GGML_TYPE_Q8_0, 10240 }, { GGML_TYPE_Q8_0, 1536 }, { GGML_TYPE_Q8_0, 320 }, { GGML_TYPE_Q8_0, 128 },
        // the input widths of Muse Glimmer 1.5 30B's packed matrices
        { GGML_TYPE_T3_2, 6656 }, { GGML_TYPE_T3_2, 19968 },
        { GGML_TYPE_U9_2, 6656 }, { GGML_TYPE_U9_2, 19968 }, { GGML_TYPE_U9_2, 4096 },
        { GGML_TYPE_P5_1, 6656 }, { GGML_TYPE_P5_1, 19968 }, { GGML_TYPE_P5_1, 4096 },
        { GGML_TYPE_U27_1, 4096 }, { GGML_TYPE_U27_1, 6656 }, { GGML_TYPE_U27_1, 19968 },
    };
    int fails = 0, cases = 0, skips = 0;
    const bool fork_repack = has_fork_repack(repack_buft);
    for (const auto & tc : types) {
        // in a build without the fork's repack upstream's own has them, or nothing has
        if (upstream_type(tc.type) && !fork_repack) {
            continue;
        }
        int tf = 0, tn = 0;
        double worst = 0.0;
        auto record = [&](const char * what, const result & r) {
            if (r.skipped) {
                skips++;
                return;
            }
            tn++;
            worst = std::max(worst, r.nmse);
            if (!r.ok) {
                tf++;
                printf("  %s K=%lld %s: nmse %.3g FAIL\n", ggml_type_name(tc.type), (long long) tc.K, what, r.nmse);
            }
        };
        // 33 .. 84 columns: the SME path's four-block, two-block and one-block passes on SME builds
        for (int64_t n : {1, 2, 3, 4, 5, 7, 8, 9, 16, 33, 40, 70, 84}) {
            record(("MUL_MAT n=" + std::to_string(n)).c_str(), run_case(backend, repack_buft, tc.type, tc.K, 48, 0, 0, 0, n, false, rng));
        }
        record("MUL_MAT no column", no_columns_case(backend, repack_buft, tc.type, tc.K, false));
        record("MUL_MAT_ID no slot", no_columns_case(backend, repack_buft, tc.type, tc.K, true));
        // more 16-row groups than threads (SME builds: some on the SME path, the rest in the digit form), and the same
        // bits on reruns
        {
            case_opts o;
            o.rerun = 3;
            record("MUL_MAT n=40 M=160 rerun", run_case(backend, repack_buft, tc.type, tc.K, 160, 0, 0, 0, 40, false, rng, o));
            record("MUL_MAT_ID tok=80 M=160 rerun", run_case(backend, repack_buft, tc.type, tc.K, 160, 6, 4, 4, 80, false, rng, o));
        }
        // one thread has every group: whole blocks of the groups that take turns on a column block's activations, then
        // a part block (10 groups), for one column block and for two (70 columns; 128: whole ones)
        {
            case_opts o;
            o.exact = true;
            set_threads(backend, 1);
            for (int64_t n : {9, 70, 128}) {
                record(("MUL_MAT n=" + std::to_string(n) + " M=160 exact 1 thread").c_str(),
                       run_case(backend, repack_buft, tc.type, tc.K, 160, 0, 0, 0, n, false, rng, o));
            }
            record("MUL_MAT_ID tok=80 M=160 exact 1 thread", run_case(backend, repack_buft, tc.type, tc.K, 160, 6, 4, 4, 80, false, rng, o));
            set_threads(backend, 4);
            // a share is computed in pieces, by its thread and by others: in 2 of 31 products every share is. How it is
            // divided does not depend on K, so a type's shortest row will do (33 products take long under emulation)
            if (tc.K == 128 || (tc.type == GGML_TYPE_T3_2 && tc.K == 1024)) {
                o.rerun = 32;
                record("MUL_MAT_ID tok=9 M=160 exact 33 times", run_case(backend, repack_buft, tc.type, tc.K, 160, 6, 4, 4, 9, false, rng, o));
                // 20 groups on 2 threads: runs of one and of two groups. Columns in several matrices
                set_threads(backend, 2);
                o.batch = 3;
                for (int64_t n : {1, 9, 70, 128}) {
                    record(("MUL_MAT n=" + std::to_string(n) + " x 3 M=312 exact 33 times").c_str(),
                           run_case(backend, repack_buft, tc.type, tc.K, 312, 0, 0, 0, n, false, rng, o));
                }
                // 5 groups on 8 threads: pieces of a part of the columns
                set_threads(backend, 8);
                o.batch = 1;
                for (int64_t n : {1, 70, 300}) {
                    record(("MUL_MAT n=" + std::to_string(n) + " M=72 exact 33 times").c_str(),
                           run_case(backend, repack_buft, tc.type, tc.K, 72, 0, 0, 0, n, false, rng, o));
                }
                record("MUL_MAT_ID tok=9 M=48 exact 33 times", run_case(backend, repack_buft, tc.type, tc.K, 48, 6, 4, 1, 9, false, rng, o));
                set_threads(backend, 4);
            }
        }
        // 80 tokens: experts with 32 columns or more (the SME path on SME builds)
        for (int64_t ntok : {1, 5, 9, 33, 80}) {
            for (int64_t ne11 : {(int64_t) 1, (int64_t) 4}) {
                for (bool scale : {false, true}) {
                    const std::string what = "MUL_MAT_ID tok=" + std::to_string(ntok) + " ne11=" + std::to_string(ne11) + (scale ? " scaled" : "");
                    record(what.c_str(), run_case(backend, repack_buft, tc.type, tc.K, 32, 6, 4, ne11, ntok, scale, rng));
                }
            }
        }
        // one expert with many columns, the others with few; one thread and several
        for (int nth : {1, 4, 7}) {
            ggml_backend_cpu_set_n_threads(backend, nth);
            for (int64_t ntok : {36, 200}) {
                case_opts o;
                o.one_large = true;
                o.rerun     = 1;
                const std::string what = "MUL_MAT_ID tok=" + std::to_string(ntok) + " one expert in every token, " + std::to_string(nth) + " threads";
                record(what.c_str(), run_case(backend, repack_buft, tc.type, tc.K, 32, ntok == 36 ? 6 : 24, 2, 1, ntok, false, rng, o));
            }
        }
        ggml_backend_cpu_set_n_threads(backend, 4);
        // extremes: the int16 sums of the AVX2 path at their largest
        for (int wmode : {1, 2, 3}) {
            for (int amode : {1, 2}) {
                case_opts o;
                o.wmode = wmode;
                o.amode = amode;
                const std::string ex = " extreme w" + std::to_string(wmode) + " a" + std::to_string(amode);
                for (int64_t n : {1, 4, 9, 40, 70}) {
                    record(("MUL_MAT n=" + std::to_string(n) + ex).c_str(), run_case(backend, repack_buft, tc.type, tc.K, 48, 0, 0, 0, n, false, rng, o));
                }
                for (int64_t ntok : {9, 80}) {
                    record(("MUL_MAT_ID tok=" + std::to_string(ntok) + ex).c_str(), run_case(backend, repack_buft, tc.type, tc.K, 32, 6, 4, 4, ntok, true, rng, o));
                }
            }
        }
        // exact (power-of-two scales), at 4 threads, then at 3 and 7 (uneven slices of the decode's chunks)
        {
            case_opts o;
            o.exact = true;
            for (int64_t n : {1, 2, 4, 9, 40}) {
                record(("MUL_MAT n=" + std::to_string(n) + " exact").c_str(), run_case(backend, repack_buft, tc.type, tc.K, 48, 0, 0, 0, n, false, rng, o));
            }
            for (int64_t ntok : {1, 9, 80}) {
                record(("MUL_MAT_ID tok=" + std::to_string(ntok) + " exact").c_str(), run_case(backend, repack_buft, tc.type, tc.K, 32, 6, 4, 4, ntok, false, rng, o));
            }
            for (int nth : {3, 7}) {
                set_threads(backend, nth);
                const std::string th = " exact " + std::to_string(nth) + " threads";
                for (int64_t n : {1, 2, 3}) {
                    record(("MUL_MAT n=" + std::to_string(n) + th).c_str(), run_case(backend, repack_buft, tc.type, tc.K, 48, 0, 0, 0, n, false, rng, o));
                }
                record(("MUL_MAT_ID tok=1" + th).c_str(), run_case(backend, repack_buft, tc.type, tc.K, 32, 6, 4, 1, 1, false, rng, o));
            }
            set_threads(backend, 4);
        }
        // the division among the threads, which does not depend on K: 5 groups, the last one padded, where several threads share
        // groups and divide the columns; the groups of three matrices in one line; 3 groups of each expert, fewer than threads too
        if (tc.K <= 1024) {
            case_opts o;
            o.exact = true;
            for (int nth : {2, 5, 6, 8, 16}) {
                set_threads(backend, nth);
                const std::string th = " exact " + std::to_string(nth) + " threads";
                for (int64_t n : {1, 9, 70, 130}) {
                    record(("MUL_MAT n=" + std::to_string(n) + " M=72" + th).c_str(),
                           run_case(backend, repack_buft, tc.type, tc.K, 72, 0, 0, 0, n, false, rng, o));
                }
                o.batch = 3;
                for (int64_t n : {1, 9, 34}) {
                    record(("MUL_MAT n=" + std::to_string(n) + " x 3 M=72" + th).c_str(),
                           run_case(backend, repack_buft, tc.type, tc.K, 72, 0, 0, 0, n, false, rng, o));
                }
                o.batch = 1;
                for (int64_t ntok : {1, 9, 80}) {
                    record(("MUL_MAT_ID tok=" + std::to_string(ntok) + " M=48" + th).c_str(),
                           run_case(backend, repack_buft, tc.type, tc.K, 48, 6, 4, 1, ntok, false, rng, o));
                }
                // two columns a token, read by the slots in turn
                record(("MUL_MAT_ID tok=9 ne11=2 M=48" + th).c_str(),
                       run_case(backend, repack_buft, tc.type, tc.K, 48, 6, 4, 2, 9, false, rng, o));
            }
            if (tc.type == GGML_TYPE_T3_2) {
                // more threads than the machine has, in every build
                ggml_backend_cpu_set_n_threads(backend, std::max(16, std::min(256, 2*(int) std::thread::hardware_concurrency())));
                record("MUL_MAT n=9 M=72 exact, more threads than processors", run_case(backend, repack_buft, tc.type, tc.K, 72, 0, 0, 0, 9, false, rng, o));
            }
            set_threads(backend, 4);
        }
        for (int nth = 1; nth <= 4 && fork_repack; nth += 3) {
            ggml_backend_cpu_set_n_threads(backend, nth);
            record(("plain weights, fewer columns, " + std::to_string(nth) + " threads").c_str(), columns_case(backend, tc.type, tc.K, rng));
        }
        // plain weights in forms of their own, where the build has the kernels
        for (int f = 0; f < PLAIN_FORMS && has_fork_repack(repack_buft); f++) {
            for (int nth : {1, 4}) {
                ggml_backend_cpu_set_n_threads(backend, nth);
                for (int64_t cols : {3, 1}) {
                    if (f >= PLAIN_ID_BF16 && cols > 1) {
                        continue;
                    }
                    record((std::string("plain weights, ") + plain_form_names[f] + ", " + std::to_string(cols) + (cols > 1 ? " columns, " : " column, ") +
                            std::to_string(nth) + " threads").c_str(),
                           plain_form_case(backend, tc.type, tc.K, (plain_form) f, cols, rng));
                }
            }
            ggml_backend_cpu_set_n_threads(backend, 4);
        }
        // in place (more groups than one, so a grown tensor's groups overlap their sources), and a neighbour weight
        {
            case_opts o;
            o.inplace = true;
            record("MUL_MAT n=4 M=160 in place", run_case(backend, repack_buft, tc.type, tc.K, 160, 0, 0, 0, 4, false, rng, o));
            record("MUL_MAT_ID tok=9 in place", run_case(backend, repack_buft, tc.type, tc.K, 32, 6, 4, 4, 9, false, rng, o));
            o.inplace = false;
            o.neighbour = true;
            record("MUL_MAT n=4 neighbour", run_case(backend, repack_buft, tc.type, tc.K, 48, 0, 0, 0, 4, false, rng, o));
            record("MUL_MAT_ID tok=9 neighbour", run_case(backend, repack_buft, tc.type, tc.K, 32, 6, 4, 4, 9, false, rng, o));
        }
        // an activation scale
        {
            case_opts o;
            o.xs = true;
            record("MUL_MAT n=4 activation scale", run_case(backend, repack_buft, tc.type, tc.K, 48, 0, 0, 0, 4, false, rng, o));
            record("MUL_MAT_ID tok=5 activation scale", run_case(backend, repack_buft, tc.type, tc.K, 32, 6, 4, 1, 5, true, rng, o));
            record("MUL_MAT n=40 activation scale", run_case(backend, repack_buft, tc.type, tc.K, 48, 0, 0, 0, 40, false, rng, o));
            record("MUL_MAT_ID tok=80 activation scale", run_case(backend, repack_buft, tc.type, tc.K, 32, 6, 4, 1, 80, true, rng, o));
        }
        // a weight in groups: three matrices against b's three, or two against b's four (each for two in a row); b as
        // allocated and as a permuted view; one column to 70 (the SME path's 33 and more on SME builds)
        for (int64_t n : {1, 2, 5, 9, 40, 70}) {
            for (bool permuted : {false, true}) {
                const std::string what = "MUL_MAT 3 groups n=" + std::to_string(n) + (permuted ? " permuted b" : "");
                record(what.c_str(), grouped_case(backend, repack_buft, tc.type, tc.K, 32, 3, 1, n, permuted, rng));
            }
            record(("MUL_MAT 2 groups for b's 4, n=" + std::to_string(n) + " permuted b").c_str(),
                   grouped_case(backend, repack_buft, tc.type, tc.K, 32, 2, 2, n, true, rng));
        }
        {
            // more 16-row groups a matrix than threads; exact at 4 threads, at one (every group, the SME path on SME
            // builds) and at 7 (uneven slices); the same bits on reruns; in place and next to a neighbour; an
            // activation scale
            case_opts o;
            o.exact = true;
            for (int nth : {4, 1, 7}) {
                set_threads(backend, nth);
                for (int64_t n : {1, 3, 40}) {
                    record(("MUL_MAT 3 groups M=160 n=" + std::to_string(n) + " permuted b exact " + std::to_string(nth) + " threads").c_str(),
                           grouped_case(backend, repack_buft, tc.type, tc.K, 160, 3, 1, n, true, rng, o));
                }
            }
            set_threads(backend, 4);
            o.exact = false;
            o.rerun = 3;
            record("MUL_MAT 3 groups M=160 n=40 rerun", grouped_case(backend, repack_buft, tc.type, tc.K, 160, 3, 1, 40, true, rng, o));
            o.rerun = 0;
            o.inplace = true;
            record("MUL_MAT 3 groups M=160 n=4 in place", grouped_case(backend, repack_buft, tc.type, tc.K, 160, 3, 1, 4, true, rng, o));
            o.inplace = false;
            o.neighbour = true;
            record("MUL_MAT 3 groups n=4 neighbour", grouped_case(backend, repack_buft, tc.type, tc.K, 48, 3, 1, 4, true, rng, o));
            o.neighbour = false;
            o.xs = true;
            record("MUL_MAT 3 groups n=9 activation scale", grouped_case(backend, repack_buft, tc.type, tc.K, 32, 3, 1, 9, true, rng, o));
            o.xs = false;
            o.view = true;
            for (int64_t n : {1, 9}) {
                record(("MUL_MAT 3 groups n=" + std::to_string(n) + " through a view of the stack's first 32 rows a matrix").c_str(),
                       grouped_case(backend, repack_buft, tc.type, tc.K, 48, 3, 1, n, true, rng, o));
            }
        }
        if (tn && buft_of(repack_buft, tc.type) != repack_buft) {
            // not repacked: other numbers of rows, and lengths that are filled up in the copies
            for (int64_t M : {40, 24, 7}) {
                for (int64_t n : {1, 3, 9, 40}) {
                    record(("MUL_MAT M=" + std::to_string(M) + " n=" + std::to_string(n)).c_str(),
                           run_case(backend, repack_buft, tc.type, tc.K, M, 0, 0, 0, n, false, rng));
                }
            }
            for (int64_t K : {224, 352, 416, 480, 512}) {
                record(("MUL_MAT n=9 rows of " + std::to_string(K)).c_str(), run_case(backend, repack_buft, tc.type, K, 40, 0, 0, 0, 9, false, rng));
                record(("MUL_MAT_ID tok=9 rows of " + std::to_string(K)).c_str(), run_case(backend, repack_buft, tc.type, K, 32, 6, 4, 1, 9, false, rng));
            }
        } else if (tn) {
            // rows not a multiple of 16 (only in builds with the fork repack: without it every tensor is refused)
            record("MUL_MAT_ID M=8 refused", refused_case(backend, repack_buft, tc.type, tc.K, 8, 6));
            if (upstream_type(tc.type) && tc.K == 320) {
                record("MUL_MAT view, a column prefix that is filled up", view_result_case(backend, repack_buft, tc.type, tc.K, 0, 64, 224, rng));
                record("rows to fill up in 4 dimensions: no traits", filled_4d_case(repack_buft, tc.type, tc.K));
            }
            if (tc.type == GGML_TYPE_Q8_0 && tc.K == 128) {
                record("Q8_0 rows of 1536 with AMX", amx_case(backend, 1536, true));
                record("Q8_0 rows of 160 with AMX", amx_case(backend, 160, false));
            }
            if (upstream_type(tc.type) && tc.K == 128) {
                for (int64_t K : {32, 64, 96, 160, 192, 288}) {
                    record(("MUL_MAT K=" + std::to_string(K) + " refused").c_str(), refused_case(backend, repack_buft, tc.type, K, 16, 0));
                }
                for (int64_t K : {224, 352, 416, 480, 512}) {
                    record(("MUL_MAT n=9 rows of " + std::to_string(K)).c_str(), run_case(backend, repack_buft, tc.type, K, 40, 0, 0, 0, 9, false, rng));
                    record(("MUL_MAT_ID tok=1 rows of " + std::to_string(K)).c_str(), run_case(backend, repack_buft, tc.type, K, 32, 6, 4, 1, 1, false, rng));
                }
            }
            record("MUL_MAT 3 groups M=8 refused", refused_case(backend, repack_buft, tc.type, tc.K, 8, 3, true));
            // b in four dimensions, as the streams of a cache give it
            for (int64_t n : {1, 3, 40}) {
                case_opts two;
                two.streams = 2;
                record(("MUL_MAT 3 groups, 2 streams n=" + std::to_string(n)).c_str(),
                       grouped_case(backend, repack_buft, tc.type, tc.K, 48, 3, n == 3 ? 2 : 1, n, n != 40, rng, two));
            }
            // a 2-D weight padded to whole groups of 16 rows
            for (int64_t M : {40, 24, 7}) {
                for (int64_t n : {1, 3, 9, 40}) {
                    record(("MUL_MAT M=" + std::to_string(M) + " n=" + std::to_string(n)).c_str(),
                           run_case(backend, repack_buft, tc.type, tc.K, M, 0, 0, 0, n, false, rng));
                }
            }
            {
                case_opts o;
                o.exact = true;
                record("MUL_MAT M=40 n=2 exact", run_case(backend, repack_buft, tc.type, tc.K, 40, 0, 0, 0, 2, false, rng, o));
                set_threads(backend, 7);
                record("MUL_MAT M=40 n=40 exact 7 threads", run_case(backend, repack_buft, tc.type, tc.K, 40, 0, 0, 0, 40, false, rng, o));
                // one thread: every group, the padded one included, on the SME path in SME builds (with more threads the
                // last NEON thread takes it)
                set_threads(backend, 1);
                for (int64_t M : {40, 7}) {
                    record(("MUL_MAT M=" + std::to_string(M) + " n=64 exact 1 thread").c_str(),
                           run_case(backend, repack_buft, tc.type, tc.K, M, 0, 0, 0, 64, false, rng, o));
                }
                // blocks of groups, then the padded group
                record("MUL_MAT M=150 n=70 exact 1 thread", run_case(backend, repack_buft, tc.type, tc.K, 150, 0, 0, 0, 70, false, rng, o));
                set_threads(backend, 4);
                o.exact = false;
                o.inplace = true;
                record("MUL_MAT M=40 n=4 in place", run_case(backend, repack_buft, tc.type, tc.K, 40, 0, 0, 0, 4, false, rng, o));
                o.inplace = false;
                o.neighbour = true;
                record("MUL_MAT M=40 n=4 neighbour", run_case(backend, repack_buft, tc.type, tc.K, 40, 0, 0, 0, 4, false, rng, o));
            }
            // MUL_MAT_ID on a stack of one expert: a weight in two dimensions, so its last group is padded and a U27_1
            // grown, which the device takes as it takes a stack of several; at 4 threads and at one (the SME path on SME
            // builds). Of 4 slots at most one has the expert, as in a layer that keeps one expert in a second type
            for (int nth : {4, 1}) {
                set_threads(backend, nth);
                for (int64_t M : {48, 40, 7}) {
                    for (int64_t ntok : {5, 40}) {
                        const std::string what = " M=" + std::to_string(M) + " tok=" + std::to_string(ntok) + " " + std::to_string(nth) + " threads";
                        record(("MUL_MAT_ID E=1" + what).c_str(),
                               run_case(backend, repack_buft, tc.type, tc.K, M, 1, 1, 1, ntok, false, rng));
                        record(("MUL_MAT_ID E=1, 4 slots, scaled" + what).c_str(),
                               run_case(backend, repack_buft, tc.type, tc.K, M, 1, 4, ntok == 5 ? 4 : 1, ntok, true, rng));
                    }
                }
            }
            set_threads(backend, 4);
            record("MUL_MAT view of all 40 rows", view_result_case(backend, repack_buft, tc.type, tc.K, 0, 40, tc.K, rng, 40));
            record("MUL_MAT view rows 0 .. 31 of 40", view_result_case(backend, repack_buft, tc.type, tc.K, 0, 32, tc.K, rng, 40));
            record("MUL_MAT view at row 8 refused", view_case(backend, repack_buft, tc.type, tc.K, 8, 1, true));
            record("MUL_MAT view, twice the row stride, refused", view_case(backend, repack_buft, tc.type, tc.K, 0, 2, true));
            record("MUL_MAT view, row stride 0, refused", view_case(backend, repack_buft, tc.type, tc.K, 0, 0, true));
            record("MUL_MAT view twice as wide as the rows, refused", view_case(backend, repack_buft, tc.type, tc.K, 0, 1, true, 2*tc.K));
            // a weight that grows in its repack has no rows nb[1] apart: a view of it only from its first row
#if defined(__aarch64__) || defined(_M_ARM64)
            // five and nine levels in pairs, of 5 and of 7 bits, three in threes
            const bool numbers = tc.type == GGML_TYPE_P5_1 || tc.type == GGML_TYPE_P5_2 || tc.type == GGML_TYPE_T3_1 || tc.type == GGML_TYPE_T3_2 ||
                                 tc.type == GGML_TYPE_T3_3 || tc.type == GGML_TYPE_T3_4 || tc.type == GGML_TYPE_U9_1 || tc.type == GGML_TYPE_U9_2;
#else
            const bool numbers = false;
#endif
            const bool grown = tc.type == GGML_TYPE_U27_1 || tc.type == GGML_TYPE_U81_1 || tc.type == GGML_TYPE_P5_4 || tc.type == GGML_TYPE_T3_7 || numbers ||
                               tc.K % SUB_K != 0;
            record(grown ? "MUL_MAT view at row 16 refused" : "MUL_MAT view at row 16 accepted",
                   view_case(backend, repack_buft, tc.type, tc.K, 16, 1, grown));
            record(grown ? "view in 3 dimensions: no traits" : "view in 3 dimensions: traits", view3d_case(repack_buft, tc.type, tc.K, grown));
            // a stack: its first matrices and its first matrix's rows for every type; from matrix 1 or with matrices
            // another distance apart only where the layout keeps its size
            record("view of a stack's first two matrices: traits", stack_view_case(repack_buft, tc.type, tc.K, 0, false));
            record(grown ? "view of a stack from matrix 1: no traits" : "view of a stack from matrix 1: traits",
                   stack_view_case(repack_buft, tc.type, tc.K, 1, grown));
            record(grown ? "view of a stack, matrices 16 rows apart: no traits" : "view of a stack, matrices 16 rows apart: traits",
                   stack_view_case(repack_buft, tc.type, tc.K, 2, grown));
            record("view of a stack's first matrix in 2 dimensions: traits", stack_view_case(repack_buft, tc.type, tc.K, 3, false));
            if (tc.type == GGML_TYPE_U27_1) {
                // the whole room, rows padded or not, in place too
                for (int64_t M : {48, 40, 7, 260}) {
                    for (bool inplace : {false, true}) {
                        record(("repacked bytes = those of U27_2 with the same codes, M=" + std::to_string(M) +
                                (inplace ? " in place" : "")).c_str(), same_bytes_case(repack_buft, tc.K, M, inplace, rng));
                    }
                }
                // a stack of 3 matrices
                for (int64_t M : {48, 160}) {
                    for (bool inplace : {false, true}) {
                        record(("repacked bytes of a stack = those of U27_2 with the same codes, M=" + std::to_string(M) +
                                (inplace ? " in place" : "")).c_str(), same_bytes_case(repack_buft, tc.K, M, inplace, rng, 3));
                    }
                }
            }
            record("MUL_MAT view rows 0 .. 31", view_result_case(backend, repack_buft, tc.type, tc.K, 0, 32, tc.K, rng));
            if (!grown) {
                record("MUL_MAT view rows 16 .. 47", view_result_case(backend, repack_buft, tc.type, tc.K, 16, 32, tc.K, rng));
            }
            // rows of both matrices of a weight in four dimensions. A U27_1 does not grow there: its three base-3 parts
            for (int64_t n : {1, 2, 3, 40}) {
                // rows that are filled up, and those with blocks of 640 weights, are not repacked there
                if (tc.K % SUB_K != 0 || tc.type == GGML_TYPE_P5_4 || tc.type == GGML_TYPE_T3_7) {
                    break;
                }
                record(("MUL_MAT view rows 16 .. 47 of a weight in 4 dimensions, n=" + std::to_string(n)).c_str(),
                       view_result_case(backend, repack_buft, tc.type, tc.K, 16, 32, tc.K, rng, 64, n, true));
            }
            // a column prefix: whole blocks (T3_2's are 512 weights) and sub-blocks of 128
            const int64_t half = tc.K/2;
            if (half % SUB_K == 0 && half % ggml_blck_size(tc.type) == 0) {
                record("MUL_MAT view, column prefix", view_result_case(backend, repack_buft, tc.type, tc.K, 0, 64, half, rng));
                if (!grown) {
                    record("MUL_MAT view rows 16 .. 47, column prefix", view_result_case(backend, repack_buft, tc.type, tc.K, 16, 32, half, rng));
                }
            }
        }
        if (tc.type == GGML_TYPE_P5_4 || tc.type == GGML_TYPE_T3_7) {
            const bool p5 = tc.type == GGML_TYPE_P5_4;
            const ggml_type twin = p5 ? GGML_TYPE_P5_2 : GGML_TYPE_T3_3;
            const int lim = p5 ? 2 : 1;
            record("bit for bit with the twin type, MUL_MAT", twin_case(backend, repack_buft, tc.type, twin, lim, tc.K, 48, 0, rng));
            record("bit for bit with the twin type, MUL_MAT M=40", twin_case(backend, repack_buft, tc.type, twin, lim, tc.K, 40, 0, rng));
            record("bit for bit with the twin type, MUL_MAT_ID", twin_case(backend, repack_buft, tc.type, twin, lim, tc.K, 32, 4, rng));
        }
        if (tc.K <= 1024) {
            record("tiles, exact", tiles_case(backend, repack_buft, tc.type, tc.K, rng));
        }
        if (tc.type == GGML_TYPE_T3_2) {
            record("grid codes", grid_codes_case(backend, repack_buft, rng));
        }
        if (tn) {
            printf("%-6s K=%-5lld: %d / %d cases pass, worst nmse %.3g\n", ggml_type_name(tc.type), (long long) tc.K, tn - tf, tn, worst);
        }
        fails += tf;
        cases += tn;
    }
    if (cases) {
        cases++;
        if (!foreign_stack_case(backend, repack_buft).ok) {
            fails++;
            printf("  MUL_MAT on a stack of Q4_0 matrices: accepted FAIL\n");
        }
    }
    ggml_backend_free(backend);
    if (cases == 0) {
        printf("SKIP: this build has no fork repack (%d cases)\n", skips);
        return 0;
    }
    if (skips) {
        // a build that repacks some of the types must repack all of them
        printf("  %d cases of types that this build does not repack FAIL\n", skips);
        fails += skips;
        cases += skips;
    }
    printf("%s: %d / %d cases pass\n", fails ? "FAIL" : "OK", cases - fails, cases);
    return fails ? 1 : 0;
}
