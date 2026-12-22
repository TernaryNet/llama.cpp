// Fork block types (T3_2, T3_3, U27_1, P5_2, P5_4, T3_7) in the CPU_REPACK buffer against the same weights in a plain CPU buffer
// (the vec_dot path): MUL_MAT at 1..70 columns (the kernel's 4-column tiles and their remainders) and MUL_MAT_ID with
// skipped slots (any id < 0), a broadcast or per-slot input, several tokens per expert and a per-channel per-expert
// weight scale. Both copies are checked against a double reference: the base library's dequantized weights times the
// CPU's own Q8_0 activations, so only the float order may differ.
// The weights are random bytes (every byte value at every digit position, any grid code) with random fp16 scales, and
// the extremes: every code at its maximum or minimum (or a mix) against activations that quantize to +-127.
// An activation scale (MUL_MAT src[3], MUL_MAT_ID src[4]) leaves the CPU product as it is, plain or repacked, and the
// repacked op must be accepted with it as without it (the loader places the weight with a probe op that has none).
// A tensor whose row count is not a multiple of 16 must be refused by the repack buffer.
// P5_4 / T3_7 are repacked as P5_2 / T3_3, rows a little longer than their source rows: the repack must fit the buffer's
// room (a neighbour weight allocated just before is repacked after the weight under test, so writing past its room
// overwrites the weight under test), a repack of the tensor's own bytes (in place) must work last group first, and a
// view of such a weight gets no traits. They must repack to the same bytes as P5_2 / T3_3 holding the same codes and
// scales, and their products must equal those bit for bit.
// Builds without the fork repack (neither AVX-512 VNNI nor AVX2 + FMA + F16C) report SKIP.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static const double NMSE_TOL = 1e-10;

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

// wmode: 0 random bytes and fp16 scales; 1 every byte 0xFF (every digit at its maximum: the largest code), 2 every
// byte 0x00 (the smallest code), 3 0xFF or 0x00 per byte; 1..3 with every fp16 scale 1/16
static void fill_weights(std::vector<uint8_t> & w, ggml_type type, int wmode, std::mt19937 & rng) {
    for (auto & b : w) {
        const uint32_t r = rng();
        b = wmode == 0 ? (uint8_t) r : wmode == 1 ? 0xFF : wmode == 2 ? 0x00 : ((r & 1) ? 0xFF : 0x00);
    }
    // byte offsets of the fp16 scales in a block
    std::vector<size_t> so;
    if (type == GGML_TYPE_U27_1) {
        so = {0};
    } else if (type == GGML_TYPE_T3_3) {
        so = {0, 2};
    } else if (type == GGML_TYPE_P5_2) {
        so = {38, 40};
    } else if (type == GGML_TYPE_P5_4 || type == GGML_TYPE_T3_7) {
        so = {0, 2, 4, 6, 8, 10, 12, 14, 16, 18};
    }
    std::uniform_real_distribution<float> ud(-8.0f, -2.0f);
    for (size_t off = 0; off < w.size(); off += ggml_type_size(type)) {
        for (size_t o : so) {
            const ggml_fp16_t d = ggml_fp32_to_fp16(wmode ? 0.0625f : std::exp2(ud(rng)) * ((rng() & 1) ? 1.0f : -1.0f));
            memcpy(&w[off + o], &d, sizeof(d));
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
    bool inplace = false;   // repack from the weight's own bytes (copied raw into the repack buffer first)
    bool neighbour = false; // a second weight allocated just before, repacked after the weight under test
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

// one case: a weight tensor [K, M, E] (E = 0: MUL_MAT on [K, M]), the same op on a repacked and a plain copy
static result run_case(ggml_backend_t backend, ggml_backend_buffer_type_t repack_buft, ggml_type type, int64_t K,
                       int64_t M, int64_t E, int64_t n_used, int64_t ne11, int64_t ntok, bool scale, std::mt19937 & rng,
                       const case_opts & opts = {}) {
    result res;
    ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_r = ggml_init(ip);
    ggml_context * ctx_p = ggml_init(ip);
    ggml_context * ctx_i = ggml_init(ip);
    ggml_context * ctx_g = ggml_init(ip);

    // a neighbour first: the buffer allocates in creation order, so a repack past its room overwrites the weight under test
    ggml_tensor * wn = nullptr;
    if (opts.neighbour) {
        wn = E ? ggml_new_tensor_3d(ctx_r, type, K, M, E) : ggml_new_tensor_2d(ctx_r, type, K, M);
    }
    ggml_tensor * wr = E ? ggml_new_tensor_3d(ctx_r, type, K, M, E) : ggml_new_tensor_2d(ctx_r, type, K, M);
    ggml_tensor * wp = E ? ggml_new_tensor_3d(ctx_p, type, K, M, E) : ggml_new_tensor_2d(ctx_p, type, K, M);
    ggml_tensor * b  = E ? ggml_new_tensor_3d(ctx_i, GGML_TYPE_F32, K, ne11, ntok) : ggml_new_tensor_2d(ctx_i, GGML_TYPE_F32, K, ntok);
    ggml_tensor * ids = E ? ggml_new_tensor_2d(ctx_i, GGML_TYPE_I32, n_used, ntok) : nullptr;
    ggml_tensor * ws  = E && scale ? ggml_new_tensor_2d(ctx_i, GGML_TYPE_F32, M, E) : nullptr;
    ggml_tensor * xs  = opts.xs ? ggml_new_tensor_1d(ctx_i, GGML_TYPE_F32, E ? E : 1) : nullptr;

    ggml_backend_buffer_t buf_r = ggml_backend_alloc_ctx_tensors_from_buft(ctx_r, repack_buft);
    ggml_backend_buffer_t buf_p = ggml_backend_alloc_ctx_tensors_from_buft(ctx_p, ggml_backend_cpu_buffer_type());
    ggml_backend_buffer_t buf_i = ggml_backend_alloc_ctx_tensors_from_buft(ctx_i, ggml_backend_cpu_buffer_type());
    if (wr->extra == nullptr) {
        // the repack buffer has no traits for this tensor: this build has no fork repack
        res.skipped = true;
    } else {
        std::vector<uint8_t> w(ggml_nbytes(wr));
        fill_weights(w, type, opts.wmode, rng);
        if (opts.inplace) {
            memcpy(wr->data, w.data(), w.size());
            ggml_backend_tensor_set(wr, wr->data, 0, w.size());
        } else {
            ggml_backend_tensor_set(wr, w.data(), 0, w.size());
        }
        if (wn != nullptr) {
            std::vector<uint8_t> wnb(ggml_nbytes(wn));
            fill_weights(wnb, type, opts.wmode, rng);
            ggml_backend_tensor_set(wn, wnb.data(), 0, wnb.size());
        }
        ggml_backend_tensor_set(wp, w.data(), 0, w.size());
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> bv(ggml_nelements(b));
        float sign = 1.0f;
        for (size_t i = 0; i < bv.size(); i++) {
            if (i % 32 == 0) {
                sign = (rng() & 1) ? 1.0f : -1.0f;
            }
            bv[i] = opts.amode == 0 ? nd(rng) : opts.amode == 1 ? sign : 1.0f;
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
        ggml_tensor * op_ = E ? ggml_mul_mat_id_ext(ctx_g, wp, b, ids, ws, xs) : ggml_mul_mat_ext(ctx_g, wp, b, nullptr, xs);
        // the scheduler places the op by the weight's buffer: the CPU device must accept the op on repacked weights
        const bool accepted = ggml_backend_dev_supports_op(ggml_backend_get_device(backend), or_);
        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf, or_);
        ggml_build_forward_expand(gf, op_);
        ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
        ggml_gallocr_alloc_graph(galloc, gf);
        ggml_backend_graph_compute(backend, gf);

        std::vector<float> vr(ggml_nelements(or_)), vp(ggml_nelements(op_));
        ggml_backend_tensor_get(or_, vr.data(), 0, ggml_nbytes(or_));
        ggml_backend_tensor_get(op_, vp.data(), 0, ggml_nbytes(op_));
        std::vector<double> mag;
        const std::vector<double> ref = reference(type, w, K, M, E, bv, ne11, ntok, n_used, iv, sv, mag);
        res.nmse = std::max(nmse_of(vr, ref, mag), nmse_of(vp, ref, mag));
        res.ok = accepted && res.nmse <= NMSE_TOL;
        if (!accepted) {
            printf("  the CPU device refuses the op on the repacked weight\n");
        }
        ggml_gallocr_free(galloc);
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

// a weight whose row count is not a multiple of 16 stays out of the repack: no traits, and the op on it is refused
static result refused_case(ggml_backend_t backend, ggml_backend_buffer_type_t repack_buft, ggml_type type, int64_t K,
                           int64_t M, int64_t E) {
    result res;
    ggml_init_params ip = { 8*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_context * ctx_i = ggml_init(ip);
    ggml_tensor * w   = E ? ggml_new_tensor_3d(ctx_w, type, K, M, E) : ggml_new_tensor_2d(ctx_w, type, K, M);
    ggml_tensor * b   = E ? ggml_new_tensor_3d(ctx_i, GGML_TYPE_F32, K, 1, 2) : ggml_new_tensor_2d(ctx_i, GGML_TYPE_F32, K, 2);
    ggml_tensor * ids = E ? ggml_new_tensor_2d(ctx_i, GGML_TYPE_I32, 2, 2) : nullptr;
    ggml_tensor * op  = E ? ggml_mul_mat_id(ctx_i, w, b, ids) : ggml_mul_mat(ctx_i, w, b);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, repack_buft);
    const bool supported = ggml_backend_dev_supports_op(ggml_backend_get_device(backend), op);
    res.ok = w->extra == nullptr && !supported;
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

// a view of a weight (all its 48 rows) in the repack buffer: no traits for it (P5_4 / T3_7)
static result view_refused_case(ggml_backend_buffer_type_t repack_buft, ggml_type type, int64_t K) {
    result res;
    ggml_init_params ip = { 8*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_context * ctx_i = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_2d(ctx_w, type, K, 48);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, repack_buft);
    ggml_tensor * v = ggml_view_2d(ctx_i, w, K, 48, w->nb[1], 0);
    ggml_backend_view_init(v);
    res.ok = w->extra != nullptr && v->extra == nullptr;
    res.nmse = res.ok ? 0.0 : INFINITY;
    ggml_backend_buffer_free(buf);
    ggml_free(ctx_w);
    ggml_free(ctx_i);
    return res;
}

int main() {
    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(backend, 4);
    ggml_backend_buffer_type_t repack_buft = find_repack_buft(ggml_backend_get_device(backend));
    if (!repack_buft) {
        printf("SKIP: no CPU_REPACK buffer type\n");
        ggml_backend_free(backend);
        return 0;
    }
    std::mt19937 rng(4321);
    struct tcase { ggml_type type; int64_t K; };
    const tcase types[] = {
        { GGML_TYPE_T3_2, 1024 }, { GGML_TYPE_T3_2, 5120 },
        { GGML_TYPE_T3_3, 2560 }, { GGML_TYPE_T3_3, 640 }, { GGML_TYPE_T3_3, 128 },
        { GGML_TYPE_U27_1, 1024 }, { GGML_TYPE_U27_1, 128 },
        { GGML_TYPE_P5_2, 2560 }, { GGML_TYPE_P5_2, 640 }, { GGML_TYPE_P5_2, 128 },
        { GGML_TYPE_P5_4, 2560 }, { GGML_TYPE_P5_4, 640 },
        { GGML_TYPE_T3_7, 2560 }, { GGML_TYPE_T3_7, 640 },
    };
    int fails = 0, cases = 0, skips = 0;
    for (const auto & tc : types) {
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
        for (int64_t n : {1, 2, 3, 4, 5, 7, 8, 9, 16, 70}) {
            record(("MUL_MAT n=" + std::to_string(n)).c_str(), run_case(backend, repack_buft, tc.type, tc.K, 48, 0, 0, 0, n, false, rng));
        }
        for (int64_t ntok : {1, 5, 9, 33}) {
            for (int64_t ne11 : {(int64_t) 1, (int64_t) 4}) {
                for (bool scale : {false, true}) {
                    const std::string what = "MUL_MAT_ID tok=" + std::to_string(ntok) + " ne11=" + std::to_string(ne11) + (scale ? " scaled" : "");
                    record(what.c_str(), run_case(backend, repack_buft, tc.type, tc.K, 32, 6, 4, ne11, ntok, scale, rng));
                }
            }
        }
        // extremes: the int16 sums of the AVX2 path at their largest
        for (int wmode : {1, 2, 3}) {
            for (int amode : {1, 2}) {
                case_opts o;
                o.wmode = wmode;
                o.amode = amode;
                const std::string ex = " extreme w" + std::to_string(wmode) + " a" + std::to_string(amode);
                for (int64_t n : {1, 4, 9}) {
                    record(("MUL_MAT n=" + std::to_string(n) + ex).c_str(), run_case(backend, repack_buft, tc.type, tc.K, 48, 0, 0, 0, n, false, rng, o));
                }
                record(("MUL_MAT_ID tok=9" + ex).c_str(), run_case(backend, repack_buft, tc.type, tc.K, 32, 6, 4, 4, 9, true, rng, o));
            }
        }
        // an activation scale
        {
            case_opts o;
            o.xs = true;
            record("MUL_MAT n=4 activation scale", run_case(backend, repack_buft, tc.type, tc.K, 48, 0, 0, 0, 4, false, rng, o));
            record("MUL_MAT_ID tok=5 activation scale", run_case(backend, repack_buft, tc.type, tc.K, 32, 6, 4, 1, 5, true, rng, o));
        }
        // in place (more groups than one, so a longer repacked row's groups overlap their sources), next to a neighbour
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
        // rows not a multiple of 16 (only in builds with the fork repack: without it every tensor is refused)
        if (tn) {
            record("MUL_MAT M=40 refused", refused_case(backend, repack_buft, tc.type, tc.K, 40, 0));
            record("MUL_MAT_ID M=8 refused", refused_case(backend, repack_buft, tc.type, tc.K, 8, 6));
            // a P5_4 / T3_7 view: the repacked rows are longer than nb[1], so no view of one gets traits
            if (tc.type == GGML_TYPE_P5_4 || tc.type == GGML_TYPE_T3_7) {
                record("view without traits", view_refused_case(repack_buft, tc.type, tc.K));
                const bool p5 = tc.type == GGML_TYPE_P5_4;
                const ggml_type twin = p5 ? GGML_TYPE_P5_2 : GGML_TYPE_T3_3;
                const int lim = p5 ? 2 : 1;
                record("bit for bit with the twin type, MUL_MAT", twin_case(backend, repack_buft, tc.type, twin, lim, tc.K, 48, 0, rng));
                record("bit for bit with the twin type, MUL_MAT_ID", twin_case(backend, repack_buft, tc.type, twin, lim, tc.K, 32, 4, rng));
            }
        }
        if (tn) {
            printf("%-6s K=%-5lld: %d / %d cases pass, worst nmse %.3g\n", ggml_type_name(tc.type), (long long) tc.K, tn - tf, tn, worst);
        }
        fails += tf;
        cases += tn;
    }
    ggml_backend_free(backend);
    if (cases == 0) {
        printf("SKIP: this build has no fork repack (%d cases)\n", skips);
        return 0;
    }
    printf("%s: %d / %d cases pass\n", fails ? "FAIL" : "OK", cases - fails, cases);
    return fails ? 1 : 0;
}
