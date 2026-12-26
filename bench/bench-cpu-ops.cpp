// Times operations of the ggml CPU backend at the shapes of a model graph and prints a hash of each output.
//
//   bench-cpu-ops [--label name] [--groups probe,products,ops] [--threads 1,4] [--budget-ms 400] [--filter text]
//
// A case runs twice to warm up and then until the budget is spent (five runs at least). One line for a case and a
// thread count:
//
//   RESULT <label> thr=<n> min_us=<t> med_us=<t> runs=<n> hash=<16 hex digits> <case>
//
// The hash is of the output's bytes, so two builds can be compared for equal output: the inputs of a case are the
// same in every run and in every build.
//
// The group "probe" (aarch64 with the dot product extension) measures the core itself: its clock, from a chain of
// adds, and the time of an integer dot product (sdot) and of a fused multiply-add (fmla) with 1, 2, 4, ... independent
// accumulators. One accumulator gives the latency of the instruction, many give its throughput. On a processor with
// the int8 matrix multiply extension the same is measured for smmla:
//
//   PROBE <label> <measure> ns=<time of one instruction> cycles=<the same in cycles of the add chain>
//
// Two measures are of a round of instructions, and their ns and cycles are a round's: mix8add_4<start> is 8 float adds
// with 4 register starts of one kind (does that start take a vector unit?), and pair4_4_<x>_<y> is 4 + 4 of two
// instructions (do they share a vector unit?).
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#define BENCH_HAVE_PROBE 1
#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sys/auxv.h>
#endif
#endif

struct options {
    std::string      label  = "build";
    std::string      groups = "probe,products,ops";
    std::string      filter;
    std::vector<int> threads;
    double           budget_ms = 400.0;
};

static options g_opt;

static double seconds_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static uint64_t fnv1a(const void * p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) {
        h ^= ((const uint8_t *) p)[i];
        h *= 1099511628211ull;
    }
    return h;
}

// the texts of the filter, and how many case names held each
static std::vector<std::pair<std::string, int>> g_filter_texts;

static void split_filter() {
    size_t from = 0;
    while (from <= g_opt.filter.size()) {
        size_t to = g_opt.filter.find('|', from);
        if (to == std::string::npos) {
            to = g_opt.filter.size();
        }
        if (to > from) {
            g_filter_texts.push_back({ g_opt.filter.substr(from, to - from), 0 });
        }
        from = to + 1;
    }
}

// the filter: one text a case's name must hold, or several separated by '|'
static bool wanted(const std::string & name) {
    if (g_filter_texts.empty()) {
        return true;
    }
    bool any = false;
    for (auto & text : g_filter_texts) {
        if (name.find(text.first) != std::string::npos) {
            text.second++;
            any = true;
        }
    }
    return any;
}

static bool has_group(const char * group) {
    const std::string all = "," + g_opt.groups + ",";
    return all.find("," + std::string(group) + ",") != std::string::npos;
}

static std::string fmt(const char * f, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, f);
    vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return buf;
}

// times the graph at every thread count and prints a line for each
static void time_graph(const std::string & name, ggml_cgraph * gf, ggml_tensor * out) {
    for (int threads : g_opt.threads) {
        ggml_backend_t backend = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(backend, threads);
        // a thread pool that lives as long as the measurement, with workers that keep polling between the runs (as in
        // a process that is busy with a model); without one every run starts and joins its threads
        ggml_threadpool_params tpp = ggml_threadpool_params_default(threads);
        tpp.poll = 100;
        ggml_threadpool * pool = ggml_threadpool_new(&tpp);
        ggml_backend_cpu_set_threadpool(backend, pool);

        for (int i = 0; i < 2; i++) {
            ggml_backend_graph_compute(backend, gf);
        }
        std::vector<double> us;
        const double t_end = seconds_now() + g_opt.budget_ms/1000.0;
        while ((us.size() < 5 || seconds_now() < t_end) && us.size() < 5000) {
            const double t0 = seconds_now();
            ggml_backend_graph_compute(backend, gf);
            us.push_back((seconds_now() - t0)*1e6);
        }
        std::sort(us.begin(), us.end());

        std::vector<uint8_t> bytes(ggml_nbytes(out));
        ggml_backend_tensor_get(out, bytes.data(), 0, bytes.size());
        printf("RESULT %s thr=%d min_us=%.1f med_us=%.1f runs=%zu hash=%016llx %s\n", g_opt.label.c_str(), threads, us[0],
               us[us.size()/2], us.size(), (unsigned long long) fnv1a(bytes.data(), bytes.size()), name.c_str());
        fflush(stdout);

        ggml_backend_free(backend);
        ggml_threadpool_free(pool);
    }
}

static ggml_context * new_context(size_t n_tensors) {
    ggml_init_params ip = { n_tensors*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    return ggml_init(ip);
}

// builds the graph of one output over allocated inputs, times it and frees the graph. first: a node to compute before
static void time_output(const std::string & name, ggml_context * cg, ggml_tensor * out, ggml_tensor * first = nullptr) {
    ggml_cgraph * gf = ggml_new_graph(cg);
    if (first) {
        ggml_build_forward_expand(gf, first);
    }
    ggml_build_forward_expand(gf, out);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    ggml_gallocr_alloc_graph(ga, gf);
    time_graph(name, gf, out);
    ggml_gallocr_free(ga);
}

//
// products: MUL_MAT and MUL_MAT_ID over weights in the CPU backend's repacked form, and MUL_MAT over float weights
// (F16, BF16, F32)
//

static ggml_backend_buffer_type_t repack_buffer_type() {
    ggml_backend_t     backend = ggml_backend_cpu_init();
    ggml_backend_dev_t dev     = ggml_backend_get_device(backend);
    auto get = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev),
                                                                                       "ggml_backend_dev_get_extra_bufts");
    ggml_backend_buffer_type_t found = nullptr;
    for (ggml_backend_buffer_type_t * b = get ? get(dev) : nullptr; b && *b; ++b) {
        if (strcmp(ggml_backend_buft_name(*b), "CPU_REPACK") == 0) {
            found = *b;
        }
    }
    ggml_backend_free(backend);
    return found;
}

static bool is_float_type(ggml_type type) {
    return type == GGML_TYPE_F16 || type == GGML_TYPE_BF16 || type == GGML_TYPE_F32;
}

// values of the size of trained weights: random up to 2^20 of them, then the same ones again (drawing every value of a
// matrix of hundreds of megabytes takes longer than timing it)
static std::vector<float> float_values(int64_t n, std::mt19937 & rng) {
    std::vector<float> values((size_t) n);
    const int64_t n_rand = std::min<int64_t>(n, (int64_t) 1 << 20);
    std::normal_distribution<float> nd(0.0f, 0.02f);
    for (int64_t i = 0; i < n_rand; i++) {
        values[(size_t) i] = nd(rng);
    }
    for (int64_t i = n_rand; i < n; i++) {
        values[(size_t) i] = values[(size_t) (i - n_rand)];
    }
    return values;
}

// random codes, and a scale in the range of a trained tensor at every place a block holds one; float types: values of
// the size of trained weights
static void fill_weights(ggml_tensor * w, std::mt19937 & rng) {
    const ggml_type type = w->type;
    if (type == GGML_TYPE_BF16 || type == GGML_TYPE_F32) {
        const std::vector<float> values = float_values(ggml_nelements(w), rng);
        if (type == GGML_TYPE_F32) {
            ggml_backend_tensor_set(w, values.data(), 0, ggml_nbytes(w));
            return;
        }
        std::vector<ggml_bf16_t> half(values.size());
        for (size_t i = 0; i < values.size(); i++) {
            half[i] = ggml_fp32_to_bf16(values[i]);
        }
        ggml_backend_tensor_set(w, half.data(), 0, ggml_nbytes(w));
        return;
    }
    if (type == GGML_TYPE_F16) {
        const std::vector<float> floats = float_values(ggml_nelements(w), rng);
        std::vector<ggml_fp16_t> values(floats.size());
        for (size_t i = 0; i < floats.size(); i++) {
            values[i] = ggml_fp32_to_fp16(floats[i]);
        }
        ggml_backend_tensor_set(w, values.data(), 0, ggml_nbytes(w));
        return;
    }
    std::vector<uint8_t> data(ggml_nbytes(w));
    for (uint8_t & b : data) {
        b = (uint8_t) rng();
    }
    std::vector<size_t> scale_at;
    if (type == GGML_TYPE_U27_1 || type == GGML_TYPE_U81_1) { scale_at = {0}; }
    if (type == GGML_TYPE_T3_1 || type == GGML_TYPE_U9_1)   { scale_at = {0}; }
    if (type == GGML_TYPE_T3_3)                             { scale_at = {0, 2}; }
    if (type == GGML_TYPE_P5_1)                             { scale_at = {38}; }
    if (type == GGML_TYPE_Q6_K)                             { scale_at = {208}; }
    if (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q5_0)   { scale_at = {0}; }
    if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_IQ4_NL) { scale_at = {0}; }
    if (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)   { scale_at = {0, 2}; }
    if (type == GGML_TYPE_Q2_K)                             { scale_at = {80, 82}; }
    if (type == GGML_TYPE_MXFP4) {
        // a block starts with the exponent e of its scale 2^(e - 128)
        for (size_t off = 0; off < data.size(); off += ggml_type_size(type)) {
            data[off] = (uint8_t) (118 + rng()%6);
        }
    }
#if defined(BENCH_HAS_U27_2)
    if (type == GGML_TYPE_U27_2)                            { scale_at = {80}; }
#endif
#if defined(BENCH_HAS_P5_4) && defined(BENCH_HAS_T3_7)
    if (type == GGML_TYPE_P5_4 || type == GGML_TYPE_T3_7)   { scale_at = {0, 2, 4, 6, 8, 10, 12, 14, 16, 18}; }
#endif
    std::uniform_real_distribution<float> scale(0.002f, 0.03f);
    for (size_t off = 0; off < data.size(); off += ggml_type_size(type)) {
        for (size_t at : scale_at) {
            const ggml_fp16_t d = ggml_fp32_to_fp16(scale(rng));
            memcpy(&data[off + at], &d, sizeof(d));
        }
    }
    ggml_backend_tensor_set(w, data.data(), 0, data.size());
}

// A build with -DBENCH_DEFS=BENCH_HUGE=1 asks for huge pages for a weight's buffer before the weights are written.
static void ask_huge_pages([[maybe_unused]] ggml_backend_buffer_t buffer) {
#if defined(BENCH_HUGE) && defined(__linux__)
    const uintptr_t step = (uintptr_t) 2 << 20;
    const uintptr_t base = (uintptr_t) ggml_backend_buffer_get_base(buffer);
    const uintptr_t from = (base + step - 1)/step*step, to = (base + ggml_backend_buffer_get_size(buffer))/step*step;
    if (from < to && madvise((void *) from, to - from, MADV_HUGEPAGE) != 0) {
        printf("NOTE %s: no huge pages for a buffer\n", g_opt.label.c_str());
    }
#endif
}

// the process's memory in huge pages, for the weights of a size that no cache holds
static void print_huge_pages([[maybe_unused]] const char * what) {
#if defined(__linux__)
    if (FILE * f = fopen("/proc/self/smaps_rollup", "r")) {
        char line[256];
        while (fgets(line, sizeof(line), f)) {
            if (strncmp(line, "AnonHugePages:", 14) == 0 || strncmp(line, "Rss:", 4) == 0) {
                line[strcspn(line, "\n")] = 0;
                printf("NOTE %s %s: %s\n", g_opt.label.c_str(), what, line);
            }
        }
        fclose(f);
    }
#endif
}

struct product {
    ggml_type            type;
    int64_t              n_in;      // K, the length of a row
    int64_t              n_out;     // M, the rows
    int64_t              n_expert;  // 0: one matrix (MUL_MAT); else a matrix an expert (MUL_MAT_ID)
    int64_t              n_used;    // experts a token
    std::vector<int64_t> tokens;
    const char *         note = ""; // the end of the name ("mem": a matrix that no cache holds; "plain": see below)
    int64_t              n_group = 0;   // not 0: a weight in groups (MUL_MAT of a stack of n_group matrices by b's
                                        // columns of each group, b a permuted view as a model has it)
    bool                 plain = false; // the weight in a plain buffer: the dot product of its type a row and a column
};

static std::string product_name(const product & p, int64_t n_tok) {
    if (p.n_group != 0) {
        return fmt("mul_mat %s %lldx%lld groups=%lld tok=%lld%s", ggml_type_name(p.type), (long long) p.n_in, (long long) p.n_out,
                   (long long) p.n_group, (long long) n_tok, p.plain ? " plain" : "");
    }
    if (p.n_expert == 0) {
        return fmt("mul_mat %s %lldx%lld tok=%lld%s%s", ggml_type_name(p.type), (long long) p.n_in, (long long) p.n_out, (long long) n_tok,
                   p.note[0] ? " " : "", p.note);
    }
    return fmt("mul_mat_id %s %lldx%lld experts=%lld used=%lld tok=%lld", ggml_type_name(p.type), (long long) p.n_in,
               (long long) p.n_out, (long long) p.n_expert, (long long) p.n_used, (long long) n_tok);
}

// Bytes by which the columns of a product with float weights are moved in memory, a case each. Both matrices start at the
// start of a page otherwise, and then all their rows and columns are read at the same place of a page: a few lines of the
// first level cache hold them all. -DBENCH_DEFS_ALL=BENCH_SHIFTS=0,2368 times both.
#ifndef BENCH_SHIFTS
#define BENCH_SHIFTS 0
#endif
static const int64_t FLOAT_SHIFTS[] = { BENCH_SHIFTS };

static void run_product(const product & p, ggml_backend_buffer_type_t repack) {
    if (p.type == GGML_TYPE_COUNT) {
        return;  // a type that this tree does not have
    }
    bool any = false;
    for (int64_t n_tok : p.tokens) {
        any |= wanted(product_name(p, n_tok));
    }
    if (!any) {
        return;
    }
    std::mt19937 rng(1234);
    ggml_context * cw = new_context(4);
    // the matrices of the weight: an expert each, a group each, or one
    const int64_t n_mat = p.n_expert ? p.n_expert : p.n_group;
    ggml_tensor * w = n_mat ? ggml_new_tensor_3d(cw, p.type, p.n_in, p.n_out, n_mat) : ggml_new_tensor_2d(cw, p.type, p.n_in, p.n_out);
    // float weights have no repacked form: they stay in a plain buffer. -DBENCH_DEFS=BENCH_PLAIN=1: all weights do
#ifdef BENCH_PLAIN
    const bool plain = true;
#else
    const bool plain = p.plain || is_float_type(p.type);
#endif
    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors_from_buft(cw, plain ? ggml_backend_cpu_buffer_type() : repack);
    if (!plain && w->extra == nullptr) {
        // The weights then stay as they are, in a plain buffer (the repack buffer takes only tensors it has a form
        // for), and the product takes the type's dot product a row and a column at a time.
        printf("NOTE %s %s: this build has no repacked form for the tensor\n", g_opt.label.c_str(), product_name(p, p.tokens[0]).c_str());
        ggml_backend_buffer_free(bw);
        ggml_free(cw);
        cw = new_context(4);
        w  = n_mat ? ggml_new_tensor_3d(cw, p.type, p.n_in, p.n_out, n_mat) : ggml_new_tensor_2d(cw, p.type, p.n_in, p.n_out);
        bw = ggml_backend_alloc_ctx_tensors_from_buft(cw, ggml_backend_cpu_buffer_type());
    }
    {
        ask_huge_pages(bw);
        fill_weights(w, rng);
        if (ggml_nbytes(w) >= ((size_t) 256 << 20)) {
            print_huge_pages(product_name(p, p.tokens[0]).c_str());
        }
        for (int64_t n_tok : p.tokens) for (const int64_t shift : FLOAT_SHIFTS) {
            std::string name = product_name(p, n_tok);
            if (!wanted(name) || (shift != FLOAT_SHIFTS[0] && !is_float_type(p.type))) {
                continue;
            }
            std::mt19937 rng_in(99 + (uint32_t) n_tok);
            ggml_context * ci = new_context(8);
            ggml_context * cg = new_context(16);
            if (shift && is_float_type(p.type)) {
                ggml_new_tensor_1d(ci, GGML_TYPE_I8, shift);
                name += " shift=" + std::to_string(shift);
            }
            ggml_tensor * x   = p.n_expert ? ggml_new_tensor_3d(ci, GGML_TYPE_F32, p.n_in, 1, n_tok) :
                                p.n_group  ? ggml_new_tensor_3d(ci, GGML_TYPE_F32, p.n_in, p.n_group, n_tok) :
                                             ggml_new_tensor_2d(ci, GGML_TYPE_F32, p.n_in, n_tok);
            ggml_tensor * ids = p.n_expert ? ggml_new_tensor_2d(ci, GGML_TYPE_I32, p.n_used, n_tok) : nullptr;
            ggml_backend_buffer_t bi = ggml_backend_alloc_ctx_tensors_from_buft(ci, ggml_backend_cpu_buffer_type());

            std::vector<float> xv(ggml_nelements(x));
            std::normal_distribution<float> nd(0.0f, 1.0f);
            for (float & v : xv) {
                v = nd(rng_in);
            }
            ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
            if (ids) {
                // every token takes n_used different experts
                std::vector<int32_t> iv(p.n_used*n_tok);
                for (int64_t t = 0; t < n_tok; t++) {
                    for (int64_t u = 0; u < p.n_used; u++) {
                        int32_t e;
                        bool    taken;
                        do {
                            e     = (int32_t) (rng_in() % p.n_expert);
                            taken = false;
                            for (int64_t v = 0; v < u; v++) {
                                taken |= iv[t*p.n_used + v] == e;
                            }
                        } while (taken);
                        iv[t*p.n_used + u] = e;
                    }
                }
                ggml_backend_tensor_set(ids, iv.data(), 0, ggml_nbytes(ids));
            }
            // a weight in groups: the groups of a token side by side in memory, the product over the columns of a group
            time_output(name, cg, ids       ? ggml_mul_mat_id(cg, w, x, ids) :
                                  p.n_group ? ggml_mul_mat(cg, w, ggml_permute(cg, x, 0, 2, 1, 3)) :
                                              ggml_mul_mat(cg, w, x));
            ggml_backend_buffer_free(bi);
            ggml_free(cg);
            ggml_free(ci);
        }
    }
    ggml_backend_buffer_free(bw);
    ggml_free(cw);
}

static void run_products() {
    ggml_backend_buffer_type_t repack = repack_buffer_type();
    if (repack == nullptr) {
        printf("SKIP %s products: the CPU backend of this build has no repack buffer type\n", g_opt.label.c_str());
        return;
    }
    // the matrices of a 2048-wide model with expert blocks, and two more types at a square size
    const std::vector<product> products = {
        { GGML_TYPE_U27_1, 2048, 12288,   0, 0, { 512, 64, 8, 1 } },
        { GGML_TYPE_U27_1, 4096,  2048,   0, 0, { 512, 1 } },
        { GGML_TYPE_U27_1, 8192,   260,   0, 0, { 512, 1 } },
        { GGML_TYPE_U27_1, 10240,  640,   0, 0, { 512, 8, 1 } },
        { GGML_TYPE_U27_1, 10240,  644,   0, 0, { 512, 8, 1 } },
        { GGML_TYPE_U27_1,  256,  8192,   0, 0, { 512, 1 } },
        { GGML_TYPE_U81_1, 2048, 40960,   0, 0, { 1 } },
        { GGML_TYPE_U81_1, 2048,  4096,   0, 0, { 512 } },
#if defined(BENCH_HAS_U27_2)
        { GGML_TYPE_U27_2, 2048,  2048,   0, 0, { 512, 1 } },
#endif
        { GGML_TYPE_T3_2,  2048,   512, 224, 8, { 512, 64, 8, 1 } },
        { GGML_TYPE_T3_2,   512,  2048, 166, 8, { 512, 1 } },
        { GGML_TYPE_P5_1,   512,  2048,  90, 8, { 512, 1 } },
        { GGML_TYPE_P5_1,  2048,   512,  32, 8, { 512, 1 } },
        { GGML_TYPE_T3_3,  2048,   512,  64, 8, { 512, 1 } },
        // a few columns: where the types that decode a sub-block at a time pass from the one-column kernels to that
        { GGML_TYPE_T3_2,  2048,  2048,   0, 0, { 4, 3, 2, 1 } },
        { GGML_TYPE_P5_1,  2048,  2048,   0, 0, { 4, 3, 2, 1 } },
        { GGML_TYPE_U9_1,  2048,  2048,   0, 0, { 4, 3, 2, 1 } },
        // rows 2304 and 1152 wide, a matrix and expert blocks with 8 experts a token at 32, 2 and 1 tokens an expert
        { GGML_TYPE_T3_1,  2304,  1152,   0, 0, { 512, 64, 8, 4, 3, 2, 1 } },
        { GGML_TYPE_U9_1,  2304,  1152,   0, 0, { 512, 64, 8, 4, 3, 2, 1 } },
        { GGML_TYPE_P5_1,  2304,  1152,   0, 0, { 512, 64, 8, 4, 3, 2, 1 } },
        { GGML_TYPE_T3_1,  2304,  2304,  32, 8, { 128, 8, 1 } },
        { GGML_TYPE_T3_1,  1152,  2304,  32, 8, { 128, 8, 1 } },
        { GGML_TYPE_P5_1,  2304,  2304,  32, 8, { 128, 8, 1 } },
        { GGML_TYPE_P5_1,  1152,  2304,  32, 8, { 128, 8, 1 } },
        // the F16 matrix that scores the experts of a token
        { GGML_TYPE_F16,   2048,   256,   0, 0, { 512, 64, 8, 1 } },
        // BF16 and F32 matrices of the sizes of a model's projections
        { GGML_TYPE_BF16,  5632,   128,   0, 0, { 512, 8, 1 } },
        { GGML_TYPE_BF16,  5120,   512,   0, 0, { 512, 13, 12, 8, 6, 4, 3, 2, 1 } },
        { GGML_TYPE_BF16,  2048,   256,   0, 0, { 12, 8, 6, 4, 3, 2, 1 } },
        // a number of rows that is no multiple of four
        { GGML_TYPE_BF16,  2048,    66,   0, 0, { 12, 4, 2, 1 } },
        { GGML_TYPE_F16,   2048,    66,   0, 0, { 12, 4, 2, 1 } },
        { GGML_TYPE_BF16,  2048, 65536,   0, 0, { 8, 4, 2, 1 }, "mem" },
        { GGML_TYPE_F32,   2048,   256,   0, 0, { 512, 8, 3, 2, 1 } },
        { GGML_TYPE_F32,    256,    64,   0, 0, { 512, 1 } },
        // rows 7168 and 3584 wide, a head of many rows at one token, and expert blocks with 16 experts a token at
        // 9, 4 and 1 tokens an expert
        { GGML_TYPE_U27_1, 7168,  3584,   0, 0, { 512, 8, 1 } },
        { GGML_TYPE_U27_1, 3584,  7168,   0, 0, { 512, 1 } },
        { GGML_TYPE_U27_1, 7168,  8192,   0, 0, { 1 } },
        { GGML_TYPE_T3_2,  3584,  3072,  64, 16, { 36, 16, 1 } },
        { GGML_TYPE_T3_2,  3072,  3584,  64, 16, { 36, 16, 1 } },
        // rows 5120 and 2304 wide: expert blocks with 8 experts a token at about 11, 1 and 1 tokens an expert, in
        // the types a tree has for them, and the matrices around them
        { GGML_TYPE_T3_2,  5120,  2304,  64, 8, { 86, 8, 1 } },
#if defined(BENCH_HAS_T3_4)
        { GGML_TYPE_T3_4,  2304,  5120,  64, 8, { 86, 8, 1 } },
#endif
#if defined(BENCH_HAS_U9_2)
        { GGML_TYPE_U9_2,  5120,  2304,  32, 8, { 43, 4, 1 } },
        { GGML_TYPE_U9_2,  2304,  5120,  32, 8, { 43, 4, 1 } },
#endif
#if defined(BENCH_HAS_P5_4) && defined(BENCH_HAS_T3_7)
        // rows 2560 and 640 wide: 256 experts, 8 a token, in blocks of 640 weights
        { GGML_TYPE_P5_4,  2560,   640, 256, 8, { 512, 8, 1 } },
        { GGML_TYPE_P5_4,   640,  2560, 256, 8, { 512, 8, 1 } },
        { GGML_TYPE_T3_7,  2560,   640, 256, 8, { 512, 8, 1 } },
        { GGML_TYPE_T3_7,   640,  2560, 256, 8, { 512, 8, 1 } },
#endif
        { GGML_TYPE_U27_1, 5120,  2304,   0, 0, { 512, 1 } },
        { GGML_TYPE_U27_1, 2304,  5120,   0, 0, { 512, 1 } },
        { GGML_TYPE_U27_1, 1280, 32768,   0, 0, { 512, 1 } },
        { GGML_TYPE_U27_1, 8192,  5120,   0, 0, { 512, 1 } },
        // rows 5632, 1536 and 7168 wide
        { GGML_TYPE_T3_2,  1536,  7168,  64, 8, { 64, 8, 1 } },
        { GGML_TYPE_T3_2,  7168,  1536,  64, 8, { 64, 8, 1 } },
#if defined(BENCH_HAS_U9_2)
        { GGML_TYPE_U9_2,  1536,  7168,  32, 8, { 32, 4, 1 } },
        { GGML_TYPE_U9_2,  7168,  1536,  32, 8, { 32, 4, 1 } },
#endif
        { GGML_TYPE_U27_1, 5632, 15360,   0, 0, { 512, 1 } },
        { GGML_TYPE_U27_1, 5632,  1536,   0, 0, { 512, 1 } },
        { GGML_TYPE_U27_1, 22528, 5632,   0, 0, { 512, 1 } },
        { GGML_TYPE_BF16,  5632,   120,   0, 0, { 512, 1 } },
        { GGML_TYPE_F32,   5120,   384,   0, 0, { 512, 1 } },
        { GGML_TYPE_F32,  20480,    24,   0, 0, { 512, 1 } },
        // a weight in 8 groups (rows 4096 wide, 1024 rows a group), repacked and in a plain buffer
        { GGML_TYPE_U27_1, 4096,  1024,   0, 0, { 512, 8, 1 }, "", 8 },
        { GGML_TYPE_U27_1, 4096,  1024,   0, 0, { 64, 1 }, "", 8, true },
        // a matrix a head, 96 heads: rows of 128 values by the columns of a permuted view
        { GGML_TYPE_F32,    128,   512,   0, 0, { 512, 64, 1 }, "", 96 },
        // an expert stack in the same type (16 experts of 2048 x 512, 4 a token)
        { GGML_TYPE_U27_1, 2048,   512,  16, 4, { 64, 8, 1 } },
        // a head of many rows at one token
        { GGML_TYPE_Q6_K,  5120, 16384,   0, 0, { 1 } },
        { GGML_TYPE_BF16,  7168, 16384,   0, 0, { 1 } },
        // rows 128 and 7168 wide
        { GGML_TYPE_BF16,   128, 12288,   0, 0, { 512, 1 } },
        { GGML_TYPE_F32,   7168,   896,   0, 0, { 512, 1 } },
        // experts of the types that the project's own repack has kernels for, 8 of 128 a token: 32, 4, 1, .5 and .06 tokens an expert
        { GGML_TYPE_Q4_K,  2048,   768, 128, 8, { 512, 64, 16, 8, 1 } },
        { GGML_TYPE_Q4_K,   768,  2048, 128, 8, { 512, 64, 16, 8, 1 } },
        { GGML_TYPE_Q4_0,  2048,   768, 128, 8, { 512, 64, 16, 8, 1 } },
        { GGML_TYPE_IQ4_NL, 2048,  768, 128, 8, { 512, 64, 16, 8, 1 } },
        { GGML_TYPE_Q2_K,  2048,   768, 128, 8, { 512, 64, 16, 8, 1 } },
        { GGML_TYPE_Q5_K,  2048,   768, 128, 8, { 512, 64, 16, 8, 1 } },
        { GGML_TYPE_Q6_K,  2048,   768, 128, 8, { 512, 64, 16, 8, 1 } },
        { GGML_TYPE_MXFP4, 2880,  2880,  32, 4, { 512, 64, 16, 8, 1 } },
        { GGML_TYPE_Q4_K,  2048,  2048,   0, 0, { 512, 8, 4, 1 } },
        // two types with a scale for every 32 weights: a matrix, experts, and rows that end inside 128 weights
        { GGML_TYPE_Q8_0,  2048,  2048,   0, 0, { 512, 64, 8, 4, 3, 2, 1 } },
        { GGML_TYPE_Q5_0,  2048,  2048,   0, 0, { 512, 64, 8, 4, 3, 2, 1 } },
        { GGML_TYPE_Q8_0,  2048,   512,  64, 8, { 512, 64, 16, 8, 4, 2, 1 } },
        { GGML_TYPE_Q5_0,  2048,   512,  64, 8, { 512, 64, 16, 8, 4, 2, 1 } },
        { GGML_TYPE_Q8_0,   864,  2048,   0, 0, { 512, 1 } },
        { GGML_TYPE_Q5_0,   864,  2048,   0, 0, { 512, 1 } },
        // Matrices that no cache holds (270 to 470 MB), a few columns: the weights come from memory, as every matrix of
        // a model does when a token is generated. The cases above with one column stay in a cache between the runs.
        { GGML_TYPE_F32,   2048, 57344,   0, 0, { 4, 3, 2, 1 }, "mem" },
        { GGML_TYPE_F32,   5120, 22528,   0, 0, { 1 }, "mem" },
        { GGML_TYPE_F32,   7168, 16384,   0, 0, { 1 }, "mem" },
        { GGML_TYPE_F32,  20480,  5632,   0, 0, { 1 }, "mem" },
        { GGML_TYPE_F16,   2048, 65536,   0, 0, { 4, 1 }, "mem" },
        { GGML_TYPE_U27_1, 2048, 393216,  0, 0, { 64, 16, 8, 4, 2, 1 }, "mem" },
        { GGML_TYPE_T3_2,  2048, 655360,  0, 0, { 4, 2, 1 }, "mem" },
        { GGML_TYPE_P5_1,  2048, 458752,  0, 0, { 4, 2, 1 }, "mem" },
        { GGML_TYPE_U81_1, 2048, 163840,  0, 0, { 4, 2, 1 }, "mem" },
        { GGML_TYPE_U9_1,  2048, 327680,  0, 0, { 2, 1 }, "mem" },
        { GGML_TYPE_Q8_0,  2048, 131072,  0, 0, { 8, 4, 2, 1 }, "mem" },
        { GGML_TYPE_Q5_0,  2048, 196608,  0, 0, { 8, 4, 2, 1 }, "mem" },
        { GGML_TYPE_Q4_K,  2048, 262144,  0, 0, { 4, 1 }, "mem" },
        { GGML_TYPE_Q4_0,  2048, 262144,  0, 0, { 4, 1 }, "mem" },
        { GGML_TYPE_Q5_K,  2048, 212992,  0, 0, { 4, 1 }, "mem" },
        { GGML_TYPE_Q6_K,  2048, 180224,  0, 0, { 4, 1 }, "mem" },
        // a prompt's tokens over so many experts that most have one column, from memory
        { GGML_TYPE_T3_2,  2048,   512, 8192, 8, { 512 } },
        // the same with experts of two groups of rows: the part of a larger expert that one thread of 16 has
        { GGML_TYPE_T3_2,  2048,    32, 65536, 32, { 512 } },
    };
    for (const product & p : products) {
        run_product(p, repack);
    }
}

//
// types: one matrix of 2048 rows in each weight type that a published file has, and in Q4_0 to compare with, by one column
// (a token) and by 512 (a prompt). A type with a repacked form is timed in it and, with "plain" in the name, without it
//

static void run_types() {
    ggml_backend_buffer_type_t repack = repack_buffer_type();
    if (repack == nullptr) {
        printf("SKIP %s types: the CPU backend of this build has no repack buffer type\n", g_opt.label.c_str());
        return;
    }
    const std::vector<std::pair<ggml_type, int64_t>> types = {
        { GGML_TYPE_Q4_0,  2048 },
        { GGML_TYPE_T3_1,  2048 },
        { GGML_TYPE_T3_2,  2048 },
#if defined(BENCH_HAS_T3_4)
        { GGML_TYPE_T3_4,  2048 },
#endif
#if defined(BENCH_HAS_T3_7)
        { GGML_TYPE_T3_7,  2560 },  // blocks of 640 weights
#endif
        { GGML_TYPE_P5_1,  2048 },
#if defined(BENCH_HAS_P5_4)
        { GGML_TYPE_P5_4,  2560 },
#endif
#if defined(BENCH_HAS_U9_2)
        { GGML_TYPE_U9_2,  2048 },
#endif
        { GGML_TYPE_U27_1, 2048 },
        { GGML_TYPE_U81_1, 2048 },
        { GGML_TYPE_Q4_K,  2048 },
        { GGML_TYPE_Q5_0,  2048 },
        { GGML_TYPE_Q6_K,  2048 },
        { GGML_TYPE_Q8_0,  2048 },
        { GGML_TYPE_MXFP4, 2048 },
        { GGML_TYPE_BF16,  2048 },
        { GGML_TYPE_F16,   2048 },
        { GGML_TYPE_F32,   2048 },
    };
    for (const auto & t : types) {
        product p = { t.first, t.second, 2048, 0, 0, { 512, 1 } };
        run_product(p, repack);
        if (!is_float_type(t.first)) {
            p.note  = "plain";
            p.plain = true;
            run_product(p, repack);
        }
    }
}

#if defined(BENCH_HAS_LAYERS)
//
// layers: the experts of one layer as the models' graphs build them, over repacked weights: a product is the sum of two
// stacks of experts (the second in a type with more levels; an expert is in one of them, a map says at which place), up
// and gate, their activation, a small orthogonal transform, down, and the sum of a token's experts with their weights.
// The outputs of all nodes but the last stay inside. A build with -DBENCH_DEFS=BENCH_NO_FUSION=1 computes the nodes one
// by one, one with BENCH_EXPERT_STEP=1 asks for all of them in one step where the library does not do so by itself
//

struct expert_layer {
    const char * name;
    int64_t      n_embd, n_ff, n_expert, n_used;
    int64_t      n_high, n_high_down;  // experts of the second stack, of up and gate and of down
    ggml_type    low, low_down;
    bool         own_maps;             // gate has a map of its own (else up's)
    float        clamp;                // of the activation; 0: none
    int64_t      n_transform;
    bool         scales;               // a factor for each output row of an expert
};

static std::string layer_name(const expert_layer & l, int64_t n_tok) {
    return fmt("experts %s %lldx%lld experts=%lld used=%lld tok=%lld", l.name, (long long) l.n_embd, (long long) l.n_ff,
               (long long) l.n_expert, (long long) l.n_used, (long long) n_tok);
}

static void run_layer(const expert_layer & l, ggml_backend_buffer_type_t repack, const std::vector<int64_t> & tokens) {
    bool any = false;
    for (int64_t n_tok : tokens) {
        any |= wanted(layer_name(l, n_tok));
    }
    if (!any) {
        return;
    }
    std::mt19937 rng(7);

    // the weights: up, gate, down, two stacks each
    ggml_context * cw = new_context(6);
    ggml_tensor * w[3][2];
    for (int i = 0; i < 3; i++) {
        const int64_t n_high = i == 2 ? l.n_high_down : l.n_high;
        const int64_t n_in   = i == 2 ? l.n_ff : l.n_embd, n_out = i == 2 ? l.n_embd : l.n_ff;
        w[i][0] = ggml_new_tensor_3d(cw, i == 2 ? l.low_down : l.low, n_in, n_out, l.n_expert - n_high);
        w[i][1] = ggml_new_tensor_3d(cw, GGML_TYPE_P5_1, n_in, n_out, n_high);
    }
    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors_from_buft(cw, repack);
    for (auto & s : w) {
        for (ggml_tensor * x : s) {
            fill_weights(x, rng);
            if (x->extra == nullptr) {
                printf("NOTE %s %s: not repacked\n", g_opt.label.c_str(), ggml_type_name(x->type));
            }
        }
    }

    for (int64_t n_tok : tokens) {
        const std::string name = layer_name(l, n_tok);
        if (!wanted(name)) {
            continue;
        }
        // the inputs, and what the model file holds beside the weights
        ggml_context * ci = new_context(20);
        ggml_tensor * x      = ggml_new_tensor_2d(ci, GGML_TYPE_F32, l.n_embd, n_tok);
        ggml_tensor * used   = ggml_new_tensor_3d(ci, GGML_TYPE_F32, 1, l.n_used, n_tok);
        ggml_tensor * rot    = ggml_new_tensor_2d(ci, GGML_TYPE_F32, l.n_transform, l.n_transform);
        ggml_tensor * routed = ggml_new_tensor_2d(ci, GGML_TYPE_I32, l.n_expert, n_tok);
        ggml_tensor * map[3][2], * scale[3][2];
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 2; j++) {
                map[i][j]   = i == 1 && !l.own_maps ? map[0][j] : ggml_new_tensor_2d(ci, GGML_TYPE_F32, 1, l.n_expert);
                scale[i][j] = l.scales ? ggml_new_tensor_2d(ci, GGML_TYPE_F32, w[i][j]->ne[1], w[i][j]->ne[2]) : nullptr;
            }
        }
        ggml_backend_buffer_t bi = ggml_backend_alloc_ctx_tensors_from_buft(ci, ggml_backend_cpu_buffer_type());
        std::normal_distribution<float> normal(0.0f, 1.0f);
        std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
        const auto fill = [&](ggml_tensor * y, auto && value) {
            for (int64_t i = 0; i < ggml_nelements(y); i++) {
                ((float *) y->data)[i] = value();
            }
        };
        fill(x,    [&] { return normal(rng); });
        fill(rot,  [&] { return normal(rng)/sqrtf((float) l.n_transform); });
        fill(used, [&] { return 0.02f + 0.2f*uniform(rng); });
        std::vector<int32_t> order((size_t) l.n_expert);
        const auto shuffle = [&] {
            for (size_t i = 0; i < order.size(); i++) {
                order[i] = (int32_t) i;
            }
            std::shuffle(order.begin(), order.end(), rng);
        };
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 2 && l.scales; j++) {
                fill(scale[i][j], [&] { return 0.5f + uniform(rng); });
            }
            if (i == 1 && !l.own_maps) {
                continue;
            }
            shuffle();
            const int64_t n_low = w[i][0]->ne[2];
            for (int64_t e = 0; e < l.n_expert; e++) {
                ((float *) map[i][0]->data)[order[(size_t) e]] = e <  n_low ? (float) e : -1.0f;
                ((float *) map[i][1]->data)[order[(size_t) e]] = e >= n_low ? (float) (e - n_low) : -1.0f;
            }
        }
        for (int64_t t = 0; t < n_tok; t++) {
            shuffle();
            memcpy((int32_t *) routed->data + t*l.n_expert, order.data(), order.size()*sizeof(int32_t));
        }

        ggml_init_params ip = { 256*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * cg = ggml_init(ip);
        ggml_cgraph  * gf = ggml_new_graph(cg);
        // the places of the used experts in a stack
        ggml_tensor * ids   = ggml_view_2d(cg, routed, l.n_used, n_tok, routed->nb[1], 0);
        ggml_tensor * flat  = ggml_reshape_1d(cg, ggml_cont(cg, ids), l.n_used*n_tok);
        ggml_tensor * place[3][2];
        const auto look = [&](int i, int j) {
            place[i][j] = i == 1 && !l.own_maps ? place[0][j] :
                ggml_cast(cg, ggml_reshape_2d(cg, ggml_get_rows(cg, map[i][j], flat), l.n_used, n_tok), GGML_TYPE_I32);
            ggml_build_forward_expand(gf, place[i][j]);
        };
        const auto times = [&](int i, ggml_tensor * y) {
            ggml_build_forward_expand(gf, y);
            look(i, 0);
            look(i, 1);
            ggml_tensor * s = ggml_add(cg, ggml_mul_mat_id_ext(cg, w[i][0], y, place[i][0], scale[i][0], nullptr),
                                           ggml_mul_mat_id_ext(cg, w[i][1], y, place[i][1], scale[i][1], nullptr));
            ggml_build_forward_expand(gf, s);
            return s;
        };
        ggml_tensor * y    = ggml_reshape_3d(cg, x, l.n_embd, 1, n_tok);
        ggml_tensor * up   = times(0, y);
        ggml_tensor * gate = times(1, y);
        ggml_tensor * act  = l.clamp != 0.0f ? ggml_swiglu_clamp(cg, gate, up, l.clamp) : ggml_swiglu_split(cg, gate, up);
        ggml_tensor * had  = ggml_mul_mat(cg, rot, ggml_reshape_2d(cg, act, l.n_transform, ggml_nelements(act)/l.n_transform));
        ggml_mul_mat_set_hint(had, GGML_HINT_SRC0_IS_HADAMARD);
        ggml_tensor * out  = ggml_mul(cg, times(2, ggml_reshape_3d(cg, had, l.n_ff, l.n_used, n_tok)), used);
        ggml_build_forward_expand(gf, out);
        std::vector<ggml_tensor *> part;
        for (int64_t u = 0; u < l.n_used; u++) {
            part.push_back(ggml_view_2d(cg, out, l.n_embd, n_tok, out->nb[2], (size_t) u*out->nb[1]));
            ggml_build_forward_expand(gf, part.back());
        }
        ggml_tensor * sum = part[0];
        for (size_t u = 1; u < part.size(); u++) {
            sum = ggml_add(cg, sum, part[u]);
            ggml_build_forward_expand(gf, sum);
        }
        sum = ggml_rms_norm(cg, sum, 1e-6f);
        ggml_build_forward_expand(gf, sum);
        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
        ggml_gallocr_alloc_graph(ga, gf);
        time_graph(name, gf, sum);
        ggml_gallocr_free(ga);
        ggml_free(cg);
        ggml_backend_buffer_free(bi);
        ggml_free(ci);
    }
    ggml_backend_buffer_free(bw);
    ggml_free(cw);
}

static void run_layers() {
    ggml_backend_buffer_type_t repack = repack_buffer_type();
    if (repack == nullptr) {
        printf("SKIP %s layers: no repacked weights in this build\n", g_opt.label.c_str());
        return;
    }
    const expert_layer layers[] = {
        { "a", 2048,  512, 256, 8, 96, 96, GGML_TYPE_T3_2, GGML_TYPE_T3_2, false,  0.0f, 512, false },
        { "b", 5120, 2304,  64, 6,  4, 10, GGML_TYPE_T3_2, GGML_TYPE_T3_3, true,  10.0f, 256, true  },
    };
    for (const expert_layer & l : layers) {
        run_layer(l, repack, { 1, 8, 64, 512 });
    }
}
#endif

//
// ops: one graph operation over float inputs
//

// a node whose result is to lie in the memory of an input, `offset` bytes from its start
struct placed_tensor {
    ggml_tensor * node;
    ggml_tensor * mem;
    size_t        offset;
};

struct op_inputs {
    ggml_context *                  ci;
    std::vector<ggml_tensor *>      tensors;
    std::vector<std::vector<float>> values;
    std::mt19937                    rng{42};

    ggml_tensor * add(ggml_type type, float mean, float sd, int64_t n0, int64_t n1 = 1, int64_t n2 = 1, int64_t n3 = 1) {
        ggml_tensor * t = ggml_new_tensor_4d(ci, type, n0, n1, n2, n3);
        std::vector<float> v(n0*n1*n2*n3);
        std::normal_distribution<float> nd(mean, sd);
        for (float & x : v) {
            x = nd(rng);
        }
        tensors.push_back(t);
        values.push_back(std::move(v));
        return t;
    }

    // a tensor whose values the backend does not read: allocated, never written
    ggml_tensor * add_unset(ggml_type type, int64_t n0, int64_t n1 = 1) {
        ggml_tensor * t = ggml_new_tensor_2d(ci, type, n0, n1);
        tensors.push_back(t);
        values.push_back({});
        return t;
    }

    // allocates the tensors and writes their values (rounded to half precision for an F16 tensor)
    ggml_backend_buffer_t commit() {
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ci, ggml_backend_cpu_buffer_type());
        for (size_t i = 0; i < tensors.size(); i++) {
            if (values[i].empty()) {
                continue;
            }
            if (tensors[i]->type == GGML_TYPE_F16) {
                std::vector<ggml_fp16_t> h(values[i].size());
                ggml_fp32_to_fp16_row(values[i].data(), h.data(), (int64_t) h.size());
                ggml_backend_tensor_set(tensors[i], h.data(), 0, ggml_nbytes(tensors[i]));
            } else {
                ggml_backend_tensor_set(tensors[i], values[i].data(), 0, ggml_nbytes(tensors[i]));
            }
        }
        return buf;
    }
};

// attention of n_q queries (the last of the n_kv positions) over keys and values in half precision, causal; n_open > 0:
// a query sees only that many cells, in blocks of 4 at random places, and the newest cells that are no whole block
static ggml_tensor * build_attention(op_inputs & in, ggml_context * cg, int64_t d_head, int64_t n_head, int64_t n_head_kv, int64_t n_q, int64_t n_kv,
                                     int64_t n_open = 0) {
    ggml_tensor * q = in.add(GGML_TYPE_F32, 0.0f, 1.0f, d_head, n_q, n_head);
    ggml_tensor * k = in.add(GGML_TYPE_F16, 0.0f, 1.0f, d_head, n_kv, n_head_kv);
    ggml_tensor * v = in.add(GGML_TYPE_F16, 0.0f, 1.0f, d_head, n_kv, n_head_kv);
    ggml_tensor * mask = in.add(GGML_TYPE_F16, 0.0f, 0.0f, n_kv, n_q);
    std::vector<float> & m = in.values.back();
    std::mt19937 rng(7);
    std::vector<int64_t> blocks;
    for (int64_t iq = 0; iq < n_q; iq++) {
        const int64_t n_seen = n_kv - n_q + iq + 1;
        for (int64_t ik = 0; ik < n_kv; ik++) {
            m[ik + n_kv*iq] = ik >= n_seen || n_open > 0 ? -INFINITY : 0.0f;
        }
        if (n_open > 0) {
            const int64_t n_blocks = n_seen/4;
            blocks.resize((size_t) n_blocks);
            for (int64_t i = 0; i < n_blocks; i++) {
                blocks[i] = i;
            }
            for (int64_t i = 0; i < std::min(n_open/4, n_blocks); i++) {
                std::swap(blocks[i], blocks[i + rng() % (n_blocks - i)]);
                std::fill_n(m.begin() + n_kv*iq + 4*blocks[i], 4, 0.0f);
            }
            std::fill(m.begin() + n_kv*iq + 4*n_blocks, m.begin() + n_kv*iq + n_seen, 0.0f);
        }
    }
    return ggml_flash_attn_ext(cg, q, k, v, mask, 1.0f/sqrtf((float) d_head), 0.0f, 0.0f);
}

// the same with one tensor for the keys and the values, every query head on one head of them
static ggml_tensor * build_attention_shared(op_inputs & in, ggml_context * cg, int64_t d_head, int64_t n_head, int64_t n_q, int64_t n_kv) {
    ggml_tensor * q    = in.add(GGML_TYPE_F32, 0.0f, 1.0f, d_head, n_q, n_head);
    ggml_tensor * kv   = in.add(GGML_TYPE_F16, 0.0f, 1.0f, d_head, n_kv, 1);
    ggml_tensor * mask = in.add(GGML_TYPE_F16, 0.0f, 0.0f, n_kv, n_q);
    std::vector<float> & m = in.values.back();
    for (int64_t iq = 0; iq < n_q; iq++) {
        for (int64_t ik = 0; ik < n_kv; ik++) {
            m[ik + n_kv*iq] = ik > n_kv - n_q + iq ? -INFINITY : 0.0f;
        }
    }
    return ggml_flash_attn_ext(cg, q, kv, kv, mask, 1.0f/sqrtf((float) d_head), 0.0f, 0.0f);
}

// the attention of an image encoder: every patch sees every patch, a head of keys and values for each query head, no
// mask; the queries lie token by token as the graph has them, the keys and values are half precision, head by head
static ggml_tensor * build_attention_patches(op_inputs & in, ggml_context * cg, int64_t d_head, int64_t n_head, int64_t n_q, int64_t n_kv) {
    ggml_tensor * q = in.add(GGML_TYPE_F32, 0.0f, 1.0f, d_head, n_head, n_q);
    ggml_tensor * k = in.add(GGML_TYPE_F16, 0.0f, 1.0f, d_head, n_kv, n_head);
    ggml_tensor * v = in.add(GGML_TYPE_F16, 0.0f, 1.0f, d_head, n_kv, n_head);
    return ggml_flash_attn_ext(cg, ggml_permute(cg, q, 0, 2, 1, 3), k, v, nullptr, 1.0f/sqrtf((float) d_head), 0.0f, 0.0f);
}

// a chain of small nodes, each a sum over one vector on the result of the node before: beside the arithmetic of one thread
// a node costs the meeting of all threads after it. The time is the whole chain's
static ggml_tensor * build_chain(op_inputs & in, ggml_context * cg, int64_t n_nodes, int64_t n_values) {
    ggml_tensor * x = in.add(GGML_TYPE_F32, 0.0f, 1.0f, n_values);
    ggml_tensor * y = in.add(GGML_TYPE_F32, 0.0f, 1.0f, n_values);
    for (int64_t i = 0; i < n_nodes; i++) {
        x = i % 2 == 0 ? ggml_add(cg, x, y) : ggml_sub(cg, x, y);
    }
    return x;
}

// the gated delta net over n_tok tokens: n_head_v value heads of size d_head and n_head_k key heads; a gate a head
// and token, or (gate_channel) a gate for every channel of a head
static ggml_tensor * build_delta_net(op_inputs & in, ggml_context * cg, int64_t d_head, int64_t n_head_k, int64_t n_head_v, int64_t n_tok,
                                     bool gate_channel) {
    const float   sk       = 1.0f/sqrtf((float) d_head);
    ggml_tensor * q     = in.add(GGML_TYPE_F32, 0.0f, sk, d_head, n_head_k, n_tok, 1);
    ggml_tensor * k     = in.add(GGML_TYPE_F32, 0.0f, sk, d_head, n_head_k, n_tok, 1);
    ggml_tensor * v     = in.add(GGML_TYPE_F32, 0.0f, 1.0f, d_head, n_head_v, n_tok, 1);
    ggml_tensor * g     = in.add(GGML_TYPE_F32, -0.05f, 0.01f, gate_channel ? d_head : 1, n_head_v, n_tok, 1);
    ggml_tensor * beta  = in.add(GGML_TYPE_F32, 0.5f, 0.1f, 1, n_head_v, n_tok, 1);
    ggml_tensor * state = in.add(GGML_TYPE_F32, 0.0f, 0.1f, d_head, d_head, n_head_v, 1);
#if defined(BENCH_HAS_DELTA_NET)
    return ggml_gated_delta_net_ext(cg, q, k, v, g, beta, state, nullptr, nullptr, nullptr, nullptr, false);
#else
    // a tree without this operation: the case is left out
    (void) cg; (void) q; (void) k; (void) v; (void) g; (void) beta; (void) state;
    return nullptr;
#endif
}

// the lightning indexer: n_tok tokens with n_head queries of d_head values each score n_kv cached keys; the first
// n_live heads of a token have a weight and the others 0 (a model pads its heads that way); causal: the tokens are
// the last n_tok of the n_kv positions and a token sees no later one
static ggml_tensor * build_indexer(op_inputs & in, ggml_context * cg, int64_t d_head, int64_t n_head, int64_t n_live, int64_t n_tok,
                                   int64_t n_kv, bool causal, ggml_type k_type) {
    ggml_tensor * q = in.add(GGML_TYPE_F32, 0.0f, 1.0f, d_head, n_head, n_tok, 1);
    ggml_tensor * k = in.add(k_type, 0.0f, 1.0f, d_head, 1, n_kv, 1);
    ggml_tensor * w = in.add(GGML_TYPE_F32, 0.0f, 0.1f, n_head, n_tok, 1, 1);
    {
        std::vector<float> & v = in.values.back();
        for (int64_t it = 0; it < n_tok; it++) {
            for (int64_t ih = n_live; ih < n_head; ih++) {
                v[ih + n_head*it] = 0.0f;
            }
        }
    }
    ggml_tensor * mask = in.add(GGML_TYPE_F16, 0.0f, 0.0f, n_kv, n_tok, 1, 1);
    {
        std::vector<float> & m = in.values.back();
        for (int64_t it = 0; it < n_tok; it++) {
            for (int64_t ik = 0; ik < n_kv; ik++) {
                m[ik + n_kv*it] = causal && ik > n_kv - n_tok + it ? -INFINITY : 0.0f;
            }
        }
    }
    return ggml_lightning_indexer(cg, q, k, w, mask);
}

// the transform in front of a folded weight: rows of `block` values. The CPU backend reads the hint and not the matrix
static ggml_tensor * build_fwht(op_inputs & in, ggml_context * cg, int64_t block, int64_t rows) {
    ggml_tensor * rot = in.add_unset(GGML_TYPE_F32, block, block);
    ggml_tensor * x   = in.add(GGML_TYPE_F32, 0.0f, 1.0f, block, rows);
    ggml_tensor * out = ggml_mul_mat(cg, rot, x);
    ggml_mul_mat_set_hint(out, GGML_HINT_SRC0_IS_HADAMARD);
    return out;
}

// the causal convolution of a recurrent layer: the state and the input put together by channels, the last columns kept as the
// next state, the sums over four taps and their SILU. The output has memory of its own: the input stays as it is.
static ggml_tensor * build_convolution(op_inputs & in, ggml_context * cg, int64_t n_ch, int64_t n_tok, ggml_tensor ** store) {
    ggml_tensor * x     = in.add(GGML_TYPE_F32, 0.0f, 1.0f, n_ch, n_tok);
    ggml_tensor * w     = in.add(GGML_TYPE_F32, 0.0f, 0.5f, 4, n_ch);
    ggml_tensor * state = in.add(GGML_TYPE_F32, 0.0f, 1.0f, 3, n_ch);
    ggml_tensor * cat   = ggml_concat(cg, state, ggml_transpose(cg, x), 0);
    *store = ggml_cpy(cg, ggml_view_2d(cg, cat, 3, n_ch, cat->nb[1], n_tok*sizeof(float)), state);
    return ggml_silu(cg, ggml_ssm_conv(cg, cat, w));
}

// the same where the memory allocator can put the output: `before` values in front of the input, on the inputs of earlier tokens
// (negative: behind it). Every run overwrites a part of the input, so a copy writes it first; with_step false: the copy alone.
static ggml_tensor * build_moved_convolution(op_inputs & in, ggml_context * cg, int64_t n_ch, int64_t n_tok, int64_t before, bool with_step,
                                             std::vector<placed_tensor> & placed, ggml_tensor ** store) {
    ggml_tensor * x0    = in.add(GGML_TYPE_F32, 0.0f, 1.0f, n_ch, n_tok);
    ggml_tensor * mem   = in.add_unset(GGML_TYPE_F32, n_ch*n_tok + std::abs(before));
    ggml_tensor * x     = ggml_cpy(cg, x0, ggml_view_2d(cg, mem, n_ch, n_tok, n_ch*sizeof(float), std::max<int64_t>(0, before)*sizeof(float)));
    if (!with_step) {
        return x;
    }
    ggml_tensor * w     = in.add(GGML_TYPE_F32, 0.0f, 0.5f, 4, n_ch);
    ggml_tensor * state = in.add(GGML_TYPE_F32, 0.0f, 1.0f, 3, n_ch);
    ggml_tensor * cat   = ggml_concat(cg, state, ggml_transpose(cg, x), 0);
    ggml_tensor * conv  = ggml_ssm_conv(cg, cat, w);
    ggml_tensor * y     = ggml_silu(cg, conv);
    *store = ggml_cpy(cg, ggml_view_2d(cg, cat, 3, n_ch, cat->nb[1], n_tok*sizeof(float)), state);
    placed.push_back({ conv, mem, (size_t) std::max<int64_t>(0, -before)*sizeof(float) });
    placed.push_back({ y,    mem, (size_t) std::max<int64_t>(0, -before)*sizeof(float) });
    return y;
}

static void run_ops() {
    struct op_case {
        std::string name;
        int         kind;
        int64_t     a, b;
        // the indexer: heads, heads with a weight, 1 for a causal mask, 1 for F32 keys. Attention over open cells
        // (kind 16, and 17 with heads of 256): heads, key and value heads, the cells a query sees (0: all up to its own)
        int64_t     heads = 0, live = 0, causal = 0, f32_keys = 0;
    };
    const int64_t n_embd = 2048;
    const int64_t n_hc   = 4;
    const std::vector<op_case> cases = {
        { "flash_attn_ext d=256 heads=16/2 q=512 kv=512", 0, 512,  512 },
        { "flash_attn_ext d=256 heads=16/2 q=64 kv=512",  0,  64,  512 },
        { "flash_attn_ext d=256 heads=16/2 q=1 kv=2048",  0,   1, 2048 },
        { "flash_attn_ext d=128 heads=32/8 q=64 kv=1024",            16, 64,  1024, 32, 8, 0 },
        { "flash_attn_ext d=128 heads=32/8 q=64 kv=16384 open=2048", 16, 64, 16384, 32, 8, 2048 },
        { "flash_attn_ext d=128 heads=32/8 q=64 kv=3072 open=2048",  16, 64,  3072, 32, 8, 2048 },
        { "flash_attn_ext d=128 heads=32/8 q=64 kv=4096 open=2048",  16, 64,  4096, 32, 8, 2048 },
        { "flash_attn_ext d=128 heads=32/8 q=64 kv=8192 open=2048",  16, 64,  8192, 32, 8, 2048 },
        { "flash_attn_ext d=128 heads=32/8 q=8 kv=1024",             16,  8,  1024, 32, 8, 0 },
        { "flash_attn_ext d=128 heads=32/8 q=8 kv=16384 open=2048",  16,  8, 16384, 32, 8, 2048 },
        { "flash_attn_ext d=128 heads=32/8 q=1 kv=256",              16,  1,   256, 32, 8, 0 },
        { "flash_attn_ext d=128 heads=32/8 q=1 kv=1024",             16,  1,  1024, 32, 8, 0 },
        { "flash_attn_ext d=128 heads=32/8 q=1 kv=16384 open=2048",  16,  1, 16384, 32, 8, 2048 },
        { "flash_attn_ext d=256 heads=16/1 q=1 kv=16384 open=2048",  17,  1, 16384, 16, 1, 2048 },
        { "flash_attn_ext d=256 heads=16/1 q=64 kv=4096 open=2048",  17, 64,  4096, 16, 1, 2048 },
        { "flash_attn_ext d=256 heads=16/1 q=64 kv=8192 open=2048",  17, 64,  8192, 16, 1, 2048 },
        { "flash_attn_ext d=256 heads=16/1 q=64 kv=16384 open=2048", 17, 64, 16384, 16, 1, 2048 },
        { "flash_attn_ext d=128 heads=32/8 q=512 kv=1024",           16, 512, 1024, 32, 8, 0 },
        { "flash_attn_ext d=512 heads=64/1 one q=512 kv=640",        19, 512,  640, 64 },
        { "flash_attn_ext d=512 heads=64/1 one q=512 kv=1024",       19, 512, 1024, 64 },
        { "flash_attn_ext d=512 heads=64/1 one q=64 kv=1024",        19,  64, 1024, 64 },
        { "flash_attn_ext d=512 heads=64/1 one q=1 kv=4096",         19,   1, 4096, 64 },
        { "flash_attn_ext d=72 heads=16 patches=4096",               23, 4096, 4096, 16 },
        { "flash_attn_ext d=72 heads=16 patches=1024",               23, 1024, 1024, 16 },
        { "flash_attn_ext d=72 heads=16 no mask q=1 kv=1024",        23,    1, 1024, 16 },
        { "flash_attn_ext d=72 heads=16 no mask q=4 kv=1024",        23,    4, 1024, 16 },
        { "flash_attn_ext d=72 heads=16 no mask q=16 kv=1024",       23,   16, 1024, 16 },
        { "flash_attn_ext d=72 heads=16 no mask q=64 kv=1024",       23,   64, 1024, 16 },
        { "gated_delta_net d=128 heads=32 tok=512",       1, 512,    0 },
        { "gated_delta_net d=128 heads=32 tok=64",        1,  64,    0 },
        { "gated_delta_net d=128 heads=32 tok=16",        1,  16,    0 },
        { "gated_delta_net d=128 heads=32 tok=8",         1,   8,    0 },
        { "gated_delta_net d=128 heads=32 tok=4",         1,   4,    0 },
        { "gated_delta_net d=128 heads=32 tok=2",         1,   2,    0 },
        { "gated_delta_net d=128 heads=32 tok=1",         1,   1,    0 },
        { "gated_delta_net d=128 heads=96 gates=channel tok=512", 6, 512, 0 },
        { "gated_delta_net d=128 heads=96 gates=channel tok=64",  6,  64, 0 },
        { "gated_delta_net d=128 heads=96 gates=channel tok=16",  6,  16, 0 },
        { "gated_delta_net d=128 heads=96 gates=channel tok=1",   6,   1, 0 },
        { "dsv4_hc_post 2048x4 tok=512",                  2, 512,    0 },
        { "dsv4_hc_pre 2048x4 tok=512",                   3, 512,    0 },
        { "mul_mat f16 2048x256 tok=512",                 4, 512,    0 },
        { "rms_norm 2048 tok=512",                        5, 512,    0 },
        // nodes by the values of each
        { "chain of 1000 sums of 64",                    20, 1000,   64 },
        { "chain of 1000 sums of 2048",                  20, 1000, 2048 },
        { "chain of 1000 sums of 5120",                  20, 1000, 5120 },
        // the causal convolution over the tokens, four taps; channels by tokens
        { "ssm_conv 9216 tok=512",                       18, 512, 9216 },
        { "ssm_conv 9216 tok=128",                       18, 128, 9216 },
        { "ssm_conv 9216 tok=1",                         18,   1, 9216 },
        { "ssm_conv 1408 tok=512",                       18, 512, 1408 },
        // the four nodes that a recurrent layer has for it
        { "convolution of a layer 9216 tok=512",         24, 512, 9216 },
        { "convolution of a layer 9216 tok=64",          24,  64, 9216 },
        { "convolution of a layer 9216 tok=32",          24,  32, 9216 },
        { "convolution of a layer 9216 tok=16",          24,  16, 9216 },
        { "convolution of a layer 9216 tok=8",           24,   8, 9216 },
        { "convolution of a layer 9216 tok=4",           24,   4, 9216 },
        { "convolution of a layer 9216 tok=2",           24,   2, 9216 },
        { "convolution of a layer 9216 tok=1",           24,   1, 9216 },
        // with the output on the input of its own token, and 136.6 (of 512) or 34.2 (of 128) tokens in front of it; 25: the
        // copy of the input alone
        { "convolution moved by 0 16896 tok=512",        26, 512, 16896, 0 },
        { "convolution moved by 136.6 16896 tok=512",    26, 512, 16896, 2308608 },
        { "convolution moved by -136.6 16896 tok=512",   26, 512, 16896, -2308608 },
        { "convolution moved by 67.5 16896 tok=512",     26, 512, 16896, 67*16896 + 8448 },
        { "convolution moved by 35.5 16896 tok=512",     26, 512, 16896, 35*16896 + 8448 },
        { "convolution moved by 19.5 16896 tok=512",     26, 512, 16896, 19*16896 + 8448 },
        { "convolution moved by 11.5 16896 tok=512",     26, 512, 16896, 11*16896 + 8448 },
        { "convolution moved: the copy 16896 tok=512",   25, 512, 16896, 2308608 },
        { "convolution moved by 0 16896 tok=128",        26, 128, 16896, 0 },
        { "convolution moved by 34.2 16896 tok=128",     26, 128, 16896, 577152 },
        { "convolution moved by 19.5 16896 tok=128",     26, 128, 16896, 19*16896 + 8448 },
        { "convolution moved by 11.5 16896 tok=128",     26, 128, 16896, 11*16896 + 8448 },
        { "convolution moved: the copy 16896 tok=128",   25, 128, 16896, 577152 },
        // rows of 2048 by one value a row (8 rows a token), and unary ops over a vector or a batch of rows
        { "mul 2048x8 by 1x8 tok=1",                      7,   1,    0 },
        { "mul 2048x8 by 1x8 tok=64",                     7,  64,    0 },
        { "add 2048x8 by 1x8 tok=64",                     8,  64,    0 },
        { "div 2048x8 by 1x8 tok=64",                     9,  64,    0 },
        { "sigmoid 896",                                 10, 896,    1 },
        { "sigmoid 6144",                                10, 6144,   1 },
        { "sigmoid 3072x512",                            10, 3072, 512 },
        { "tanh 6144",                                   11, 6144,   1 },
        { "tanh 3072x512",                               11, 3072, 512 },
        { "silu 6144",                                   12, 6144,   1 },
        { "silu 3072x512",                               12, 3072, 512 },
        { "soft_max 6144",                               13, 6144,   1 },
        { "soft_max 2048x512",                           13, 2048, 512 },
        { "soft_max causal 512x512",                     21, 512,  512 },
        { "swiglu 3072x512",                             22, 3072, 512 },
        // tokens by cached keys; heads=16/8: 8 of 16 heads have a weight
        { "lightning_indexer d=128 heads=32 tok=64 kv=4096",            14,  64, 4096, 32, 32, 0, 0 },
        { "lightning_indexer d=128 heads=32 tok=1 kv=4096",             14,   1, 4096, 32, 32, 0, 0 },
        { "lightning_indexer d=128 heads=32 tok=512 kv=512 causal",     14, 512,  512, 32, 32, 1, 0 },
        { "lightning_indexer d=128 heads=32 tok=512 kv=2048 causal",    14, 512, 2048, 32, 32, 1, 0 },
        { "lightning_indexer d=128 heads=32 tok=64 kv=4096 keys=f32",   14,  64, 4096, 32, 32, 0, 1 },
        { "lightning_indexer d=128 heads=16/8 tok=512 kv=512 causal",   14, 512,  512, 16,  8, 1, 0 },
        { "lightning_indexer d=128 heads=16/8 tok=64 kv=4096",          14,  64, 4096, 16,  8, 0, 0 },
        { "lightning_indexer d=128 heads=16/8 tok=1 kv=4096",           14,   1, 4096, 16,  8, 0, 0 },
        // the transform: 512 tokens of width 2304, 5632 and 5120, one token of 5632 and of 5120, 128 tokens of 22528, wide blocks
        { "fwht block=64 rows=16384",                                    15,   64, 16384 },
        { "fwht block=256 rows=4608",                                    15,  256,  4608 },
        { "fwht block=512 rows=5632",                                    15,  512,  5632 },
        { "fwht block=512 rows=11",                                      15,  512,    11 },
        { "fwht block=1024 rows=2560",                                   15, 1024,  2560 },
        { "fwht block=1024 rows=5",                                      15, 1024,     5 },
        { "fwht block=2048 rows=1408",                                   15, 2048,  1408 },
        { "fwht block=8192 rows=512",                                    15, 8192,   512 },
        { "fwht block=8192 rows=1",                                      15, 8192,     1 },
    };
    for (const op_case & c : cases) {
        if (!wanted(c.name)) {
            continue;
        }
        op_inputs in;
        in.ci = new_context(16);
        ggml_context * cg = new_context(c.kind == 20 ? 32 + (size_t) c.a : 32);
        ggml_tensor * out   = nullptr;
        ggml_tensor * first = nullptr;
        std::vector<placed_tensor> placed;
        const int64_t n_tok = c.a;
        switch (c.kind) {
            case 0: {
                out = build_attention(in, cg, 256, 16, 2, c.a, c.b);
            } break;
            case 16: {
                out = build_attention(in, cg, 128, c.heads, c.live, c.a, c.b, c.causal);
            } break;
            case 18: {
                ggml_tensor * x = in.add(GGML_TYPE_F32, 0.0f, 1.0f, 3 + n_tok, c.b);
                ggml_tensor * w = in.add(GGML_TYPE_F32, 0.0f, 0.5f, 4, c.b);
                out = ggml_ssm_conv(cg, x, w);
            } break;
            case 24: {
                out = build_convolution(in, cg, c.b, n_tok, &first);
            } break;
            case 25:
            case 26: {
                out = build_moved_convolution(in, cg, c.b, n_tok, c.heads, c.kind == 26, placed, &first);
            } break;
            case 17: {
                out = build_attention(in, cg, 256, c.heads, c.live, c.a, c.b, c.causal);
            } break;
            case 19: {
                out = build_attention_shared(in, cg, 512, c.heads, c.a, c.b);
            } break;
            case 20: {
                out = build_chain(in, cg, c.a, c.b);
            } break;
            case 23: {
                out = build_attention_patches(in, cg, 72, c.heads, c.a, c.b);
            } break;
            case 1: {
                out = build_delta_net(in, cg, 128, 16, 32, n_tok, false);
            } break;
            case 6: {
                out = build_delta_net(in, cg, 128, 96, 96, n_tok, true);
            } break;
            case 2: {
                ggml_tensor * x   = in.add(GGML_TYPE_F32, 0.0f, 1.0f, n_embd, n_tok);
                ggml_tensor * res = in.add(GGML_TYPE_F32, 0.0f, 1.0f, n_embd, n_hc, n_tok);
                ggml_tensor * pw  = in.add(GGML_TYPE_F32, 1.0f, 0.3f, n_hc, n_tok);
                out = ggml_dsv4_hc_post(cg, ggml_reshape_2d(cg, x, n_embd, n_tok), ggml_reshape_3d(cg, res, n_embd, n_hc, n_tok),
                                        ggml_reshape_2d(cg, pw, n_hc, n_tok), nullptr);
            } break;
            case 3: {
                ggml_tensor * x  = in.add(GGML_TYPE_F32, 0.0f, 1.0f, n_embd, n_hc, n_tok);
                ggml_tensor * pw = in.add(GGML_TYPE_F32, 0.25f, 0.1f, n_hc, n_tok);
                out = ggml_dsv4_hc_pre(cg, ggml_reshape_3d(cg, x, n_embd, n_hc, n_tok), ggml_reshape_2d(cg, pw, n_hc, n_tok));
            } break;
            case 4: {
                ggml_tensor * w = in.add(GGML_TYPE_F16, 0.0f, 0.02f, n_embd, 256);
                ggml_tensor * x = in.add(GGML_TYPE_F32, 0.0f, 1.0f, n_embd, n_tok);
                out = ggml_mul_mat(cg, ggml_reshape_2d(cg, w, n_embd, 256), ggml_reshape_2d(cg, x, n_embd, n_tok));
            } break;
            case 7:
            case 8:
            case 9: {
                ggml_tensor * x = in.add(GGML_TYPE_F32, 0.0f, 1.0f, n_embd, 8, n_tok);
                ggml_tensor * y = in.add(GGML_TYPE_F32, 1.0f, 0.1f, 1, 8, n_tok);
                out = c.kind == 7 ? ggml_mul(cg, x, y) : c.kind == 8 ? ggml_add(cg, x, y) : ggml_div(cg, x, y);
            } break;
            case 15: {
                out = build_fwht(in, cg, c.a, c.b);
            } break;
            case 14: {
                out = build_indexer(in, cg, 128, c.heads, c.live, c.a, c.b, c.causal != 0, c.f32_keys != 0 ? GGML_TYPE_F32 : GGML_TYPE_F16);
            } break;
            case 10:
            case 11:
            case 12:
            case 13: {
                ggml_tensor * x = in.add(GGML_TYPE_F32, 0.0f, 2.0f, c.a, c.b);
                out = c.kind == 10 ? ggml_sigmoid(cg, x) : c.kind == 11 ? ggml_tanh(cg, x) : c.kind == 12 ? ggml_silu(cg, x) : ggml_soft_max(cg, x);
            } break;
            case 21: {
                // the scores of an attention under a causal mask
                ggml_tensor * x    = in.add(GGML_TYPE_F32, 0.0f, 2.0f, c.a, c.b);
                ggml_tensor * mask = in.add(GGML_TYPE_F32, 0.0f, 0.0f, c.a, c.b);
                std::vector<float> & m = in.values.back();
                for (int64_t i1 = 0; i1 < c.b; i1++) {
                    for (int64_t i0 = 0; i0 < c.a; i0++) {
                        m[i1*c.a + i0] = i0 > c.a - c.b + i1 ? -INFINITY : 0.0f;
                    }
                }
                out = ggml_soft_max_ext(cg, x, mask, 1.0f, 0.0f);
            } break;
            case 22: {
                ggml_tensor * x = in.add(GGML_TYPE_F32, 0.0f, 2.0f, c.a, c.b);
                ggml_tensor * g = in.add(GGML_TYPE_F32, 0.0f, 2.0f, c.a, c.b);
                out = ggml_swiglu_split(cg, x, g);
            } break;
            default: {
                ggml_tensor * x = in.add(GGML_TYPE_F32, 0.0f, 1.0f, n_embd, n_tok);
                out = ggml_rms_norm(cg, ggml_reshape_2d(cg, x, n_embd, n_tok), 1e-6f);
            } break;
        }
        ggml_backend_buffer_t buf = in.commit();
        for (const placed_tensor & p : placed) {
            ggml_backend_tensor_alloc(p.mem->buffer, p.node, (char *) p.mem->data + p.offset);
        }
        if (out == nullptr) {
            printf("SKIP %s %s: this tree does not have the operation\n", g_opt.label.c_str(), std::string(c.name).c_str());
        } else {
            time_output(c.name, cg, out, first);
        }
        ggml_backend_buffer_free(buf);
        ggml_free(cg);
        ggml_free(in.ci);
    }
}

//
// probe: the core's clock, and the latency and throughput of sdot, fmla and the other instructions of the kernels
//

#if defined(BENCH_HAVE_PROBE)

// the best time of several runs, in nanoseconds a step
template <class F>
static double best_ns(F && run, int64_t steps) {
    double best = 1e30;
    for (int rep = 0; rep < 9; rep++) {
        const double t0 = seconds_now();
        run();
        best = std::min(best, (seconds_now() - t0)*1e9/(double) steps);
    }
    return best;
}

// n adds, each waiting for the one before it. The empty asm statements keep the compiler from folding the chain.
static uint64_t add_chain(int64_t n) {
    uint64_t x = 1;
    uint64_t y = 3;
    __asm__ volatile("" : "+r"(y));
    for (int64_t i = 0; i < n; i++) {
        x += y;
        __asm__ volatile("" : "+r"(x));
    }
    return x;
}

// The accumulators are separate locals, so that the compiler keeps each in a register; C of the 16 are used.
#define BENCH_ACCS(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15)

// n rounds of one sdot on each of C accumulators
template <int C>
static int32_t sdot_chains(int64_t n) {
    int8x16_t a = vdupq_n_s8(3);
    int8x16_t b = vdupq_n_s8(-5);
#define BENCH_DECL(k) int32x4_t acc##k = vdupq_n_s32(k);
    BENCH_ACCS(BENCH_DECL)
#undef BENCH_DECL
    for (int64_t i = 0; i < n; i++) {
        // the operand is unknown to the compiler in every round
        __asm__ volatile("" : "+w"(b));
#define BENCH_STEP(k) if (C > k) { acc##k = vdotq_s32(acc##k, a, b); }
        BENCH_ACCS(BENCH_STEP)
#undef BENCH_STEP
    }
    int32x4_t s = vdupq_n_s32(0);
#define BENCH_SUM(k) if (C > k) { s = vaddq_s32(s, acc##k); }
    BENCH_ACCS(BENCH_SUM)
#undef BENCH_SUM
    return vgetq_lane_s32(s, 0);
}

// the same with a fused multiply-add
template <int C>
static float fmla_chains(int64_t n) {
    float32x4_t a = vdupq_n_f32(1.0f);
    float32x4_t b = vdupq_n_f32(1e-9f);
#define BENCH_DECL(k) float32x4_t acc##k = vdupq_n_f32((float) k);
    BENCH_ACCS(BENCH_DECL)
#undef BENCH_DECL
    for (int64_t i = 0; i < n; i++) {
        __asm__ volatile("" : "+w"(b));
#define BENCH_STEP(k) if (C > k) { acc##k = vfmaq_f32(acc##k, a, b); }
        BENCH_ACCS(BENCH_STEP)
#undef BENCH_STEP
    }
    float32x4_t s = vdupq_n_f32(0.0f);
#define BENCH_SUM(k) if (C > k) { s = vaddq_f32(s, acc##k); }
    BENCH_ACCS(BENCH_SUM)
#undef BENCH_SUM
    return vgetq_lane_f32(s, 0);
}

// Other instructions of the kernels, one a round on each of C accumulators: with one accumulator a round takes the
// instruction's latency, with 16 the core runs as many a cycle as it has units for the instruction.
#define BENCH_SAME(v) (v)
#define BENCH_DUP_F32(x) vdupq_n_f32(1.0f)
#define BENCH_DECLS(TYPE, DUP)                                                                                        \
    TYPE acc0 = DUP(1), acc1 = DUP(2), acc2 = DUP(3), acc3 = DUP(4), acc4 = DUP(5), acc5 = DUP(6), acc6 = DUP(7),    \
         acc7 = DUP(8), acc8 = DUP(9), acc9 = DUP(10), acc10 = DUP(11), acc11 = DUP(12), acc12 = DUP(13),            \
         acc13 = DUP(14), acc14 = DUP(15), acc15 = DUP(16);
// the empty asm statement after a step keeps the compiler from merging the steps of two rounds
#define BENCH_STEP_OP(k, OP) if (C > k) { acc##k = OP(acc##k); __asm__ volatile("" : "+w"(acc##k)); }
#define BENCH_STEPS(OP)                                                                                               \
    BENCH_STEP_OP(0, OP) BENCH_STEP_OP(1, OP) BENCH_STEP_OP(2, OP) BENCH_STEP_OP(3, OP) BENCH_STEP_OP(4, OP)         \
    BENCH_STEP_OP(5, OP) BENCH_STEP_OP(6, OP) BENCH_STEP_OP(7, OP) BENCH_STEP_OP(8, OP) BENCH_STEP_OP(9, OP)         \
    BENCH_STEP_OP(10, OP) BENCH_STEP_OP(11, OP) BENCH_STEP_OP(12, OP) BENCH_STEP_OP(13, OP) BENCH_STEP_OP(14, OP)    \
    BENCH_STEP_OP(15, OP)
#define BENCH_FOLD_OP(k, REINT) if (C > k) { s = veorq_u8(s, REINT(acc##k)); }
#define BENCH_FOLDS(REINT)                                                                                            \
    BENCH_FOLD_OP(0, REINT) BENCH_FOLD_OP(1, REINT) BENCH_FOLD_OP(2, REINT) BENCH_FOLD_OP(3, REINT)                  \
    BENCH_FOLD_OP(4, REINT) BENCH_FOLD_OP(5, REINT) BENCH_FOLD_OP(6, REINT) BENCH_FOLD_OP(7, REINT)                  \
    BENCH_FOLD_OP(8, REINT) BENCH_FOLD_OP(9, REINT) BENCH_FOLD_OP(10, REINT) BENCH_FOLD_OP(11, REINT)                \
    BENCH_FOLD_OP(12, REINT) BENCH_FOLD_OP(13, REINT) BENCH_FOLD_OP(14, REINT) BENCH_FOLD_OP(15, REINT)
#define BENCH_OP_CHAINS(NAME, TYPE, DUP, REINT, OP)                                                                   \
    template <int C>                                                                                                  \
    static uint64_t NAME(int64_t n) {                                                                                 \
        TYPE a = DUP(3);                                                                                              \
        TYPE b = DUP(5);                                                                                              \
        BENCH_DECLS(TYPE, DUP)                                                                                        \
        __asm__ volatile("" : "+w"(a));                                                                               \
        for (int64_t i = 0; i < n; i++) {                                                                             \
            __asm__ volatile("" : "+w"(b));                                                                           \
            BENCH_STEPS(OP)                                                                                           \
        }                                                                                                             \
        uint8x16_t s = vdupq_n_u8(0);                                                                                 \
        BENCH_FOLDS(REINT)                                                                                            \
        return vgetq_lane_u64(vreinterpretq_u64_u8(s), 0) + vgetq_lane_u64(vreinterpretq_u64_u8(REINT(a)), 0);        \
    }

#define BENCH_OP_IADD(acc)  vaddq_s32(acc, b)
#define BENCH_OP_IMUL(acc)  vmulq_u8(acc, b)
#define BENCH_OP_IMLA(acc)  vmlaq_u8(acc, a, b)
#define BENCH_OP_SHR(acc)   vshrq_n_u8(acc, 1)
#define BENCH_OP_CMGE(acc)  vcgeq_u8(acc, b)
#define BENCH_OP_HADD(acc)  vhaddq_u8(acc, b)
#define BENCH_OP_AND(acc)   vandq_u8(acc, b)
#define BENCH_OP_ZIP(acc)   vzip1q_u8(acc, b)
#define BENCH_OP_UZP(acc)   vuzp1q_u8(acc, b)
#define BENCH_OP_TBL(acc)   vqtbl1q_u8(acc, b)
#define BENCH_OP_FADD(acc)  vaddq_f32(acc, b)
#define BENCH_OP_FMUL(acc)  vmulq_f32(acc, b)
#define BENCH_OP_SCVTF(acc) vreinterpretq_s32_f32(vcvtq_f32_s32(acc))
#define BENCH_OP_MLA32(acc) vmlaq_s32(acc, a, b)
#define BENCH_OP_MUL32(acc) vmulq_s32(acc, b)
#define BENCH_OP_BSL(acc)   vbslq_u8(b, acc, a)
#define BENCH_OP_TST(acc)   vtstq_u8(acc, b)
#define BENCH_OP_SHL(acc)   vshlq_n_u8(acc, 1)
BENCH_OP_CHAINS(iadd_chains,  int32x4_t,   vdupq_n_s32,   vreinterpretq_u8_s32, BENCH_OP_IADD)
BENCH_OP_CHAINS(imul_chains,  uint8x16_t,  vdupq_n_u8,    BENCH_SAME,           BENCH_OP_IMUL)
BENCH_OP_CHAINS(imla_chains,  uint8x16_t,  vdupq_n_u8,    BENCH_SAME,           BENCH_OP_IMLA)
BENCH_OP_CHAINS(shr_chains,   uint8x16_t,  vdupq_n_u8,    BENCH_SAME,           BENCH_OP_SHR)
BENCH_OP_CHAINS(cmge_chains,  uint8x16_t,  vdupq_n_u8,    BENCH_SAME,           BENCH_OP_CMGE)
BENCH_OP_CHAINS(hadd_chains,  uint8x16_t,  vdupq_n_u8,    BENCH_SAME,           BENCH_OP_HADD)
BENCH_OP_CHAINS(and_chains,   uint8x16_t,  vdupq_n_u8,    BENCH_SAME,           BENCH_OP_AND)
BENCH_OP_CHAINS(zip_chains,   uint8x16_t,  vdupq_n_u8,    BENCH_SAME,           BENCH_OP_ZIP)
BENCH_OP_CHAINS(uzp_chains,   uint8x16_t,  vdupq_n_u8,    BENCH_SAME,           BENCH_OP_UZP)
BENCH_OP_CHAINS(tbl_chains,   uint8x16_t,  vdupq_n_u8,    BENCH_SAME,           BENCH_OP_TBL)
BENCH_OP_CHAINS(fadd_chains,  float32x4_t, BENCH_DUP_F32, vreinterpretq_u8_f32, BENCH_OP_FADD)
BENCH_OP_CHAINS(fmul_chains,  float32x4_t, BENCH_DUP_F32, vreinterpretq_u8_f32, BENCH_OP_FMUL)
BENCH_OP_CHAINS(scvtf_chains, int32x4_t,   vdupq_n_s32,   vreinterpretq_u8_s32, BENCH_OP_SCVTF)
BENCH_OP_CHAINS(mla32_chains, int32x4_t,   vdupq_n_s32,   vreinterpretq_u8_s32, BENCH_OP_MLA32)
BENCH_OP_CHAINS(mul32_chains, int32x4_t,   vdupq_n_s32,   vreinterpretq_u8_s32, BENCH_OP_MUL32)
BENCH_OP_CHAINS(bsl_chains,   uint8x16_t,  vdupq_n_u8,    BENCH_SAME,           BENCH_OP_BSL)
BENCH_OP_CHAINS(tst_chains,   uint8x16_t,  vdupq_n_u8,    BENCH_SAME,           BENCH_OP_TST)
BENCH_OP_CHAINS(shl_chains,   uint8x16_t,  vdupq_n_u8,    BENCH_SAME,           BENCH_OP_SHL)

// Two register-to-register vector moves a round on each of C accumulators (there and back), as a compiler emits them
// to copy a start value into several registers: a core that renames them away runs many more a cycle than it has
// vector units.
#define BENCH_STEP_MOV(k)                                                                                             \
    if (C > k) {                                                                                                      \
        uint8x16_t t;                                                                                                 \
        __asm__ volatile("mov %0.16b, %1.16b" : "=w"(t) : "w"(acc##k));                                               \
        __asm__ volatile("mov %0.16b, %1.16b" : "=w"(acc##k) : "w"(t));                                               \
    }
template <int C>
static uint64_t vmov_chains(int64_t n) {
    BENCH_DECLS(uint8x16_t, vdupq_n_u8)
    for (int64_t i = 0; i < n; i++) {
        BENCH_STEP_MOV(0) BENCH_STEP_MOV(1) BENCH_STEP_MOV(2) BENCH_STEP_MOV(3) BENCH_STEP_MOV(4) BENCH_STEP_MOV(5)
        BENCH_STEP_MOV(6) BENCH_STEP_MOV(7) BENCH_STEP_MOV(8) BENCH_STEP_MOV(9) BENCH_STEP_MOV(10) BENCH_STEP_MOV(11)
        BENCH_STEP_MOV(12) BENCH_STEP_MOV(13) BENCH_STEP_MOV(14) BENCH_STEP_MOV(15)
    }
    uint8x16_t s = vdupq_n_u8(0);
    BENCH_FOLDS(BENCH_SAME)
    return vgetq_lane_u64(vreinterpretq_u64_u8(s), 0);
}

// Does a way to start a register take a vector unit? A round is 8 float adds, one on each of 8 accumulators, and 4
// register starts of one kind into a register nothing reads. Against the round of adds alone, a start that needs a
// vector unit makes the round longer by its share of the units; one that does not leaves the round as it is.
// Kinds: 0 none, 1 a copy of a register, 2 zero (movi), 3 a load, 4 a duplicate of a general register, 5 a load
// that duplicates one element (ld1r)
#define BENCH_MIX_START(KIND)                                                                                         \
    {                                                                                                                 \
        uint8x16_t t;                                                                                                 \
        if (KIND == 1) { __asm__ volatile("mov %0.16b, %1.16b" : "=w"(t) : "w"(b)); }                                 \
        if (KIND == 2) { __asm__ volatile("movi %0.16b, #0" : "=w"(t)); }                                             \
        if (KIND == 3) { __asm__ volatile("ldr %q0, [%1]" : "=w"(t) : "r"(p)); }                                      \
        if (KIND == 4) { __asm__ volatile("dup %0.4s, %w1" : "=w"(t) : "r"(g)); }                                     \
        if (KIND == 5) { __asm__ volatile("ld1r {%0.4s}, [%1]" : "=w"(t) : "r"(p)); }                                 \
    }
template <int KIND>
static uint64_t mix_round(int64_t n) {
    constexpr int C = 8;
    alignas(16) static const uint32_t mem[4] = { 1, 2, 3, 4 };
    const uint32_t * p = mem;
    uint32_t         g = 7;
    float32x4_t      b = vdupq_n_f32(1.0f);
    BENCH_DECLS(float32x4_t, BENCH_DUP_F32)
    __asm__ volatile("" : "+r"(p), "+r"(g));
    for (int64_t i = 0; i < n; i++) {
        __asm__ volatile("" : "+w"(b));
        BENCH_STEP_OP(0, BENCH_OP_FADD) BENCH_STEP_OP(1, BENCH_OP_FADD)
        BENCH_MIX_START(KIND)
        BENCH_STEP_OP(2, BENCH_OP_FADD) BENCH_STEP_OP(3, BENCH_OP_FADD)
        BENCH_MIX_START(KIND)
        BENCH_STEP_OP(4, BENCH_OP_FADD) BENCH_STEP_OP(5, BENCH_OP_FADD)
        BENCH_MIX_START(KIND)
        BENCH_STEP_OP(6, BENCH_OP_FADD) BENCH_STEP_OP(7, BENCH_OP_FADD)
        BENCH_MIX_START(KIND)
    }
    uint8x16_t s = vdupq_n_u8(0);
    BENCH_FOLDS(vreinterpretq_u8_f32)
    return vgetq_lane_u64(vreinterpretq_u64_u8(s), 0);
}

// Do two instructions share a vector unit? A round is 4 of one and 4 of the other, each on its own accumulator. Two
// instructions that each run one a cycle take 4 cycles a round on different units and 8 on the same one.
// Kinds: 0 a byte multiply, 1 a right shift, 2 a left shift, 3 a byte add
template <int KIND>
static inline uint8x16_t pair_op(uint8x16_t acc, uint8x16_t b) {
    if (KIND == 0) {
        return vmulq_u8(acc, b);
    }
    if (KIND == 1) {
        return vshrq_n_u8(acc, 1);
    }
    if (KIND == 2) {
        return vshlq_n_u8(acc, 1);
    }
    return vaddq_u8(acc, b);
}
template <int X, int Y>
static uint64_t pair_round(int64_t n) {
    constexpr int C = 8;
    uint8x16_t b = vdupq_n_u8(5);
    BENCH_DECLS(uint8x16_t, vdupq_n_u8)
#define BENCH_OP_PAIR_X(acc) pair_op<X>(acc, b)
#define BENCH_OP_PAIR_Y(acc) pair_op<Y>(acc, b)
    for (int64_t i = 0; i < n; i++) {
        __asm__ volatile("" : "+w"(b));
        BENCH_STEP_OP(0, BENCH_OP_PAIR_X) BENCH_STEP_OP(1, BENCH_OP_PAIR_Y)
        BENCH_STEP_OP(2, BENCH_OP_PAIR_X) BENCH_STEP_OP(3, BENCH_OP_PAIR_Y)
        BENCH_STEP_OP(4, BENCH_OP_PAIR_X) BENCH_STEP_OP(5, BENCH_OP_PAIR_Y)
        BENCH_STEP_OP(6, BENCH_OP_PAIR_X) BENCH_STEP_OP(7, BENCH_OP_PAIR_Y)
    }
#undef BENCH_OP_PAIR_X
#undef BENCH_OP_PAIR_Y
    uint8x16_t s = vdupq_n_u8(0);
    BENCH_FOLDS(BENCH_SAME)
    return vgetq_lane_u64(vreinterpretq_u64_u8(s), 0);
}

static volatile uint64_t g_sink;

// probe-i8mm.cpp
int32_t bench_smmla_chains(int chains, int64_t n);

// whether the processor has the int8 matrix multiply extension
static bool cpu_has_i8mm() {
#if defined(__APPLE__)
    int    value = 0;
    size_t size  = sizeof(value);
    return sysctlbyname("hw.optional.arm.FEAT_I8MM", &value, &size, nullptr, 0) == 0 && value != 0;
#elif defined(__linux__)
    // HWCAP2_I8MM
    return (getauxval(AT_HWCAP2) & (1ul << 13)) != 0;
#else
    return false;
#endif
}

// one line for C chains of an instruction
template <class F>
static void probe_op(const char * name, int chains, double ns_cycle, F && fn, int per_round = 1) {
    const int64_t n = 12000000/chains;
    const double ns = best_ns([&] { g_sink = g_sink + fn(n); }, n*chains*per_round);
    printf("PROBE %s %s=%d ns=%.4f cycles=%.3f\n", g_opt.label.c_str(), name, chains, ns, ns/ns_cycle);
}

template <int C>
static void probe_chains(double ns_cycle, bool i8mm) {
    const int64_t n = 12000000/C;
    const double ns_sdot = best_ns([&] { g_sink = g_sink + (uint64_t) sdot_chains<C>(n); }, n*C);
    const double ns_fmla = best_ns([&] { g_sink = g_sink + (uint64_t) fmla_chains<C>(n); }, n*C);
    printf("PROBE %s sdot_chains=%d ns=%.4f cycles=%.3f\n", g_opt.label.c_str(), C, ns_sdot, ns_sdot/ns_cycle);
    printf("PROBE %s fmla_chains=%d ns=%.4f cycles=%.3f\n", g_opt.label.c_str(), C, ns_fmla, ns_fmla/ns_cycle);
    if (i8mm) {
        const double ns_mmla = best_ns([&] { g_sink = g_sink + (uint64_t) bench_smmla_chains(C, n); }, n*C);
        printf("PROBE %s smmla_chains=%d ns=%.4f cycles=%.3f\n", g_opt.label.c_str(), C, ns_mmla, ns_mmla/ns_cycle);
    }
}

static void run_probe() {
    const int64_t n_add = 40000000;
    const double ns_cycle = best_ns([&] { g_sink = g_sink + add_chain(n_add); }, n_add);
    printf("PROBE %s add_chain ns=%.4f cycles=1.000\n", g_opt.label.c_str(), ns_cycle);
    const bool i8mm = cpu_has_i8mm();
    if (!i8mm) {
        printf("SKIP %s smmla probe: the processor has no int8 matrix multiply extension\n", g_opt.label.c_str());
    }
    probe_chains<1>(ns_cycle, i8mm);
    probe_chains<2>(ns_cycle, i8mm);
    probe_chains<4>(ns_cycle, i8mm);
    probe_chains<6>(ns_cycle, i8mm);
    probe_chains<8>(ns_cycle, i8mm);
    probe_chains<12>(ns_cycle, i8mm);
    probe_chains<16>(ns_cycle, i8mm);
#define BENCH_PROBE_C(NAME, C) probe_op(#NAME, C, ns_cycle, [](int64_t n) { return NAME<C>(n); });
#define BENCH_PROBE(NAME) BENCH_PROBE_C(NAME, 1) BENCH_PROBE_C(NAME, 2) BENCH_PROBE_C(NAME, 4) BENCH_PROBE_C(NAME, 8) BENCH_PROBE_C(NAME, 16)
    BENCH_PROBE(iadd_chains)
    BENCH_PROBE(imul_chains)
    BENCH_PROBE(imla_chains)
    BENCH_PROBE(shr_chains)
    BENCH_PROBE(cmge_chains)
    BENCH_PROBE(hadd_chains)
    BENCH_PROBE(and_chains)
    BENCH_PROBE(zip_chains)
    BENCH_PROBE(uzp_chains)
    BENCH_PROBE(tbl_chains)
    BENCH_PROBE(fadd_chains)
    BENCH_PROBE(fmul_chains)
    BENCH_PROBE(scvtf_chains)
    BENCH_PROBE(mla32_chains)
    BENCH_PROBE(mul32_chains)
    BENCH_PROBE(bsl_chains)
    BENCH_PROBE(tst_chains)
    BENCH_PROBE(shl_chains)
#undef BENCH_PROBE
#undef BENCH_PROBE_C
#define BENCH_PROBE_MOV(C) probe_op("vmov_chains", C, ns_cycle, [](int64_t n) { return vmov_chains<C>(n); }, 2);
    BENCH_PROBE_MOV(1) BENCH_PROBE_MOV(2) BENCH_PROBE_MOV(4) BENCH_PROBE_MOV(8) BENCH_PROBE_MOV(16)
#undef BENCH_PROBE_MOV
    // a round of 8 float adds with 4 register starts of each kind (ns and cycles are a round's)
#define BENCH_PROBE_MIX(NAME, KIND) probe_op("mix8add_4" NAME, 1, ns_cycle, [](int64_t n) { return mix_round<KIND>(n); });
    BENCH_PROBE_MIX("none", 0) BENCH_PROBE_MIX("mov", 1) BENCH_PROBE_MIX("movi", 2) BENCH_PROBE_MIX("ldr", 3)
    BENCH_PROBE_MIX("dup", 4) BENCH_PROBE_MIX("ld1r", 5)
#undef BENCH_PROBE_MIX
    // a round of 4 + 4 of two instructions (ns and cycles are a round's)
#define BENCH_PROBE_PAIR(NAME, X, Y) probe_op("pair4_4_" NAME, 1, ns_cycle, [](int64_t n) { return pair_round<X, Y>(n); });
    BENCH_PROBE_PAIR("mul_mul", 0, 0) BENCH_PROBE_PAIR("shr_shr", 1, 1) BENCH_PROBE_PAIR("mul_shr", 0, 1)
    BENCH_PROBE_PAIR("mul_shl", 0, 2) BENCH_PROBE_PAIR("shr_shl", 1, 2) BENCH_PROBE_PAIR("mul_add", 0, 3)
    BENCH_PROBE_PAIR("shr_add", 1, 3) BENCH_PROBE_PAIR("add_add", 3, 3)
#undef BENCH_PROBE_PAIR
    fflush(stdout);
}

#else

static void run_probe() {
    printf("SKIP %s probe: not an aarch64 build with the dot product extension\n", g_opt.label.c_str());
}

#endif

#if defined(BENCH_HAS_PARTS)
// the pieces of one kernel file, compiled into the CPU backend: parts-repack.cpp or parts-attn.cpp
void bench_parts(const char * label);
#endif

int main(int argc, char ** argv) {
#if defined(BENCH_NO_FUSION) && !defined(_WIN32)
    setenv("GGML_CPU_DISABLE_FUSION", "1", 1);
#endif
#if defined(BENCH_EXPERT_STEP) && !defined(_WIN32)
    setenv("GGML_CPU_EXPERT_STEP", "1", 1);
#endif
    for (int i = 1; i < argc; i++) {
        const std::string arg = argv[i];
        if (i + 1 >= argc) {
            fprintf(stderr, "%s needs a value\n", arg.c_str());
            return 2;
        }
        const std::string val = argv[++i];
        if (arg == "--label") {
            g_opt.label = val;
        } else if (arg == "--groups") {
            g_opt.groups = val;
        } else if (arg == "--filter") {
            g_opt.filter = val;
        } else if (arg == "--budget-ms") {
            g_opt.budget_ms = atof(val.c_str());
        } else if (arg == "--threads") {
            size_t at = 0;
            while (at < val.size()) {
                const size_t comma = val.find(',', at);
                const int    n     = atoi(val.substr(at, comma - at).c_str());
                if (n > 0) {
                    g_opt.threads.push_back(n);
                }
                at = comma == std::string::npos ? val.size() : comma + 1;
            }
        } else {
            fprintf(stderr, "unknown option %s\n", arg.c_str());
            return 2;
        }
    }
    if (g_opt.threads.empty()) {
        const int all = (int) std::thread::hardware_concurrency();
        g_opt.threads = { 1 };
        if (all > 1) {
            g_opt.threads.push_back(all);
        }
    }
    ggml_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    split_filter();

    if (has_group("probe")) {
        run_probe();
    }
    if (has_group("products")) {
        run_products();
    }
    if (has_group("types")) {
        run_types();
    }
    if (has_group("layers")) {
#if defined(BENCH_HAS_LAYERS)
        run_layers();
#else
        printf("SKIP %s layers: a tree without the functions of these graphs\n", g_opt.label.c_str());
#endif
    }
    if (has_group("ops")) {
        run_ops();
    }
    if (has_group("parts")) {
#if defined(BENCH_HAS_PARTS)
        bench_parts(g_opt.label.c_str());
#else
        printf("SKIP %s parts: a build without -DBENCH_PARTS\n", g_opt.label.c_str());
#endif
    }
    // a text of the filter that no case of this build held (a type the tree does not have, or a misspelling)
    for (const auto & text : g_filter_texts) {
        if (text.second == 0) {
            printf("SKIP %s filter: no case of this build holds \"%s\"\n", g_opt.label.c_str(), text.first.c_str());
        }
    }
    return 0;
}
