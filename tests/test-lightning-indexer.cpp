// LIGHTNING_INDEXER on the CPU backend against its sum written out, bit for bit (memcmp), at thread counts from 1 to 8.
//
// For every stream, token and key:
//     score = 0; for every head in order: score = max(q . k, 0)*w + score;   out = score + mask
// with a key of another type converted by its type's to_float. The multiply-add follows the backend's rule for its
// written-out sums: fused where the build has an instruction for it, the product rounded first where it has none.
// q . k is one sum in the order of the values, one such multiply-add a value, in the builds whose kernel takes the
// keys in lanes (AVX, AVX-512, 64-bit Arm) and for heads of up to 1024 values; else it is the F32 dot product of the
// backend (ggml_get_type_traits_cpu). Which of the two rules this build of the library has, for the multiply-add and
// for the dot product, is read from one case each at the start and compared with what the library says about its
// build; from then on every output must have exactly the bits of those rules.
//
// The reference takes every head and every cell. The kernel may leave out what cannot change the bits while the dot
// products and weights are finite (a head of weight 0, a cell that the mask hides with -inf): the cases have heads
// of weight +0 and -0 (a padded tail as a model has it, and scattered ones), tokens whose weights are all 0, tokens
// whose weights are tiny and not 0, masks that hide nothing, the cells after a token, cells at random, runs of cells
// (as with several sequences in one cache) and whole tokens, and masks with finite values, which are added like any
// other. The keys of the cells that no token sees hold NaN or an infinite value when the kernel runs: nothing of them
// may show.
// Keys in F32, F16, BF16 and two quantized types; head sizes that are and are not a whole number of vector steps;
// 1 to 3 streams with one mask for all or one each; more threads than keys. The kernel converts keys in chunks (64
// keys of 128 values, 128 of 64, fewer of a larger head size) and a group of lanes (4, 8 or 16 keys) only when a token
// sees a key of it: the cases have keys within one chunk, across two and more, a head size whose chunk is 80 keys, cell
// counts around the ends of the groups and chunks, and keys that only a later token sees. It takes up to 8 heads at a
// time: the cases have every number of live heads from 1 to 17. Head sizes of 1 to 20 values, and of 1023, 1024 (the
// largest in lanes) and 1025, are the ends of the transposition's steps.
// With one token a thread takes its share of the keys; with more the threads take tiles of tokens and keys one after
// another: the cases have one tile and fewer tiles than threads, two and three blocks of tokens with a short last
// one, tiles of more keys than a chunk (heads of 2048 values) and of fewer, and two streams of tiles. Outputs start
// as NaN, so that a cell no thread writes shows.
//
// `--all` prints every failed check, not the first 40.

#include "ggml.h"
#include "ggml-cpu.h"
#include "cpu-threads.h"

#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int  n_fail    = 0;
static int  n_pass    = 0;
static bool print_all = false;

static const int THREADS[] = { 1, 2, 3, 5, 8 };

static std::string format(const char * fmt, ...) {
    char buf[512];
    va_list args;
    va_start(args, fmt);
    vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    return buf;
}

static void check(bool ok, const std::string & what) {
    if (ok) {
        n_pass++;
    } else {
        n_fail++;
        if (print_all || n_fail <= 40) {
            printf("FAIL: %s\n", what.c_str());
        }
    }
}

// a product that is rounded to float before anything is added to it
static float mul_rounded(float a, float b) {
    volatile float p = a*b;
    return p;
}

// the multiply-add of the kernel in this build of the library: fused, or the product rounded first
static bool madd_fused = false;

static float madd(float a, float b, float sum) {
    return madd_fused ? fmaf(a, b, sum) : sum + mul_rounded(a, b);
}

// whether the kernel of this build adds up a dot product in the order of the values, and for heads of how many values
static bool dot_in_order = false;

static const int64_t DOT_IN_ORDER_MAX = 1024;

static float dot_product(int64_t d, const float * q, const float * k) {
    float sum = 0.0f;
    if (dot_in_order && d <= DOT_IN_ORDER_MAX) {
        for (int64_t i = 0; i < d; i++) {
            sum = madd(q[i], k[i], sum);
        }
    } else {
        ggml_get_type_traits_cpu(GGML_TYPE_F32)->vec_dot((int) d, &sum, 0, q, 0, k, 0, 1);
    }
    return sum;
}

enum mask_kind {
    MASK_NONE,      // nothing hidden
    MASK_CAUSAL,    // the cells after a token are hidden (the last tokens of the cells are the batch)
    MASK_RANDOM,    // two cells in five hidden
    MASK_RUNS,      // runs of 1 to 40 cells, hidden and not in turn, other ones for every token
    MASK_TOKENS,    // every cell of every second token hidden, a cell in five of the others
    MASK_VALUES,    // finite values and -inf
};

enum zero_kind {
    ZERO_NONE,      // no weight is 0
    ZERO_TAIL,      // the heads from `live` on have weight 0 and a q of zeros (padding)
    ZERO_SCATTER,   // a weight in four is +0 or -0
    ZERO_TOKENS,    // every weight of every third token is 0, and a weight in four of the others; the other weights
                    // of every third token are tiny (1e-30 and less) and count like any other
};

struct kase {
    int64_t   d, heads, live, tokens, cells, streams, mask_streams;
    ggml_type ktype;
    mask_kind mask;
    zero_kind zero;
};

static const char * mask_name(mask_kind m) {
    switch (m) {
        case MASK_NONE:   return "none hidden";
        case MASK_CAUSAL: return "causal";
        case MASK_RANDOM: return "random";
        case MASK_RUNS:   return "runs";
        case MASK_TOKENS: return "tokens hidden";
        case MASK_VALUES: return "values";
    }
    return "?";
}

static const char * zero_name(zero_kind z) {
    switch (z) {
        case ZERO_NONE:    return "no zero weight";
        case ZERO_TAIL:    return "padded heads";
        case ZERO_SCATTER: return "scattered zero weights";
        case ZERO_TOKENS:  return "tokens of zero weights";
    }
    return "?";
}

static std::string kase_name(const kase & c) {
    return format("indexer %s keys d=%lld heads=%lld (%lld live) tokens=%lld cells=%lld streams=%lld/%lld, %s, %s", ggml_type_name(c.ktype),
                  (long long) c.d, (long long) c.heads, (long long) c.live, (long long) c.tokens, (long long) c.cells, (long long) c.streams,
                  (long long) c.mask_streams, mask_name(c.mask), zero_name(c.zero));
}

struct tensors {
    ggml_context * ctx;
    ggml_tensor  * q, * k, * w, * m, * out;
    ggml_cgraph  * gf;
};

static tensors build(const kase & c, std::mt19937 & rng) {
    const size_t mem = (size_t) (c.d*c.heads*c.tokens*c.streams*4 + c.d*c.cells*c.streams*4 + c.heads*c.tokens*c.streams*4 +
                                 c.cells*c.tokens*c.mask_streams*2 + c.cells*c.tokens*c.streams*4) + ggml_graph_overhead() +
                       16*ggml_tensor_overhead() + (1u << 20);
    ggml_init_params ip = { mem, nullptr, false };
    tensors t;
    t.ctx = ggml_init(ip);
    t.q = ggml_new_tensor_4d(t.ctx, GGML_TYPE_F32, c.d, c.heads, c.tokens, c.streams);
    t.k = ggml_new_tensor_4d(t.ctx, c.ktype,       c.d, 1, c.cells, c.streams);
    t.w = ggml_new_tensor_4d(t.ctx, GGML_TYPE_F32, c.heads, c.tokens, 1, c.streams);
    t.m = ggml_new_tensor_4d(t.ctx, GGML_TYPE_F16, c.cells, c.tokens, 1, c.mask_streams);

    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    float * q = (float *) t.q->data;
    float * w = (float *) t.w->data;
    for (int64_t s = 0; s < c.streams; s++) {
        for (int64_t tk = 0; tk < c.tokens; tk++) {
            for (int64_t h = 0; h < c.heads; h++) {
                const bool pad = c.zero == ZERO_TAIL && h >= c.live;
                for (int64_t i = 0; i < c.d; i++) {
                    q[((s*c.tokens + tk)*c.heads + h)*c.d + i] = pad ? 0.0f : u(rng);
                }
                float v = u(rng);
                if (v == 0.0f) {
                    v = 0.5f;
                }
                const bool quarter = rng() % 4 == 0;
                const bool neg     = rng() % 2 == 0;
                if (pad) {
                    v = 0.0f;
                } else if (c.zero == ZERO_SCATTER && quarter) {
                    v = neg ? -0.0f : 0.0f;
                } else if (c.zero == ZERO_TOKENS && (tk % 3 == 1 || quarter)) {
                    v = neg ? -0.0f : 0.0f;
                } else if (c.zero == ZERO_TOKENS && tk % 3 == 2) {
                    v *= 1e-30f;
                }
                w[(s*c.tokens + tk)*c.heads + h] = v;
            }
        }
    }

    std::vector<float> row((size_t) c.d);
    for (int64_t r = 0; r < c.cells*c.streams; r++) {
        for (float & v : row) {
            v = u(rng);
        }
        char * dst = (char *) t.k->data + r*t.k->nb[2];
        switch (c.ktype) {
            case GGML_TYPE_F32:  memcpy(dst, row.data(), (size_t) c.d*sizeof(float));                    break;
            case GGML_TYPE_F16:  ggml_fp32_to_fp16_row(row.data(), (ggml_fp16_t *) dst, c.d);            break;
            case GGML_TYPE_BF16: ggml_fp32_to_bf16_row(row.data(), (ggml_bf16_t *) dst, c.d);            break;
            default:             ggml_quantize_chunk(c.ktype, row.data(), dst, 0, 1, c.d, nullptr);      break;
        }
    }

    ggml_fp16_t * m = (ggml_fp16_t *) t.m->data;
    const int64_t first = c.cells > c.tokens ? c.cells - c.tokens : 0;
    for (int64_t s = 0; s < c.mask_streams; s++) {
        for (int64_t tk = 0; tk < c.tokens; tk++) {
            bool     hidden = c.mask == MASK_RUNS && rng() % 2 == 0;
            uint32_t run    = 0;
            for (int64_t i = 0; i < c.cells; i++) {
                float v = 0.0f;
                switch (c.mask) {
                    case MASK_NONE:   break;
                    case MASK_CAUSAL: v = i > first + tk ? -INFINITY : 0.0f; break;
                    case MASK_RANDOM: v = rng() % 5 < 2 ? -INFINITY : 0.0f; break;
                    case MASK_RUNS:
                        if (run == 0) {
                            run    = 1 + rng() % 40;
                            hidden = !hidden;
                        }
                        run--;
                        v = hidden ? -INFINITY : 0.0f;
                        break;
                    case MASK_TOKENS: v = (tk + s) % 2 == 1 || rng() % 5 == 0 ? -INFINITY : 0.0f; break;
                    case MASK_VALUES: {
                        const uint32_t r = rng() % 6;
                        v = r == 0 ? -INFINITY : r == 1 ? -2.5f : r == 2 ? 0.75f : r == 3 ? -0.0f : 0.0f;
                    } break;
                }
                m[(s*c.tokens + tk)*c.cells + i] = ggml_fp32_to_fp16(v);
            }
        }
    }

    t.out = ggml_lightning_indexer(t.ctx, t.q, t.k, t.w, t.m);
    t.gf  = ggml_new_graph(t.ctx);
    ggml_build_forward_expand(t.gf, t.out);
    return t;
}

static std::vector<float> compute(const tensors & t, int n_threads) {
    const size_t n = (size_t) ggml_nelements(t.out);
    // the output starts as NaN: a cell that no thread writes shows
    for (size_t i = 0; i < n; i++) {
        ((float *) t.out->data)[i] = NAN;
    }
    ggml_cplan plan = ggml_graph_plan(t.gf, limit_threads(n_threads), nullptr);
    std::vector<uint8_t> work(plan.work_size + 64);
    plan.work_data = work.data();
    ggml_graph_compute(t.gf, &plan);
    return std::vector<float>((const float *) t.out->data, (const float *) t.out->data + n);
}

// the sum written out, every head and every cell
static std::vector<float> reference(const kase & c, const tensors & t) {
    const ggml_to_float_t to_float = ggml_get_type_traits(c.ktype)->to_float;
    std::vector<float> out((size_t) (c.cells*c.tokens*c.streams));
    std::vector<float> kf((size_t) c.d);
    for (int64_t s = 0; s < c.streams; s++) {
        for (int64_t i = 0; i < c.cells; i++) {
            const char * k_row = (const char *) t.k->data + (s*c.cells + i)*t.k->nb[2];
            if (c.ktype == GGML_TYPE_F32) {
                memcpy(kf.data(), k_row, (size_t) c.d*sizeof(float));
            } else {
                to_float(k_row, kf.data(), c.d);
            }
            for (int64_t tk = 0; tk < c.tokens; tk++) {
                const float * w = (const float *) t.w->data + (s*c.tokens + tk)*c.heads;
                float score = 0.0f;
                for (int64_t h = 0; h < c.heads; h++) {
                    const float qk = dot_product(c.d, (const float *) t.q->data + ((s*c.tokens + tk)*c.heads + h)*c.d, kf.data());
                    score = madd(qk > 0.0f ? qk : 0.0f, w[h], score);
                }
                const ggml_fp16_t mask = ((const ggml_fp16_t *) t.m->data)[((s % c.mask_streams)*c.tokens + tk)*c.cells + i];
                out[(size_t) ((s*c.tokens + tk)*c.cells + i)] = score + ggml_fp16_to_fp32(mask);
            }
        }
    }
    return out;
}

// NaN in the keys of the cells that no token sees (every byte 0xff: the values of a float type, the scale of a block
// of a quantized one), or in every second cell of a float type one infinite value: a ReLU can turn NaN into 0, and an
// infinite dot product goes through it
static void poison_unseen_keys(const kase & c, const tensors & t) {
    const ggml_fp16_t hidden = ggml_fp32_to_fp16(-INFINITY);
    for (int64_t s = 0; s < c.streams; s++) {
        for (int64_t i = 0; i < c.cells; i++) {
            bool seen = false;
            for (int64_t tk = 0; tk < c.tokens; tk++) {
                seen = seen || ((const ggml_fp16_t *) t.m->data)[((s % c.mask_streams)*c.tokens + tk)*c.cells + i] != hidden;
            }
            if (seen) {
                continue;
            }
            char * key = (char *) t.k->data + (s*c.cells + i)*t.k->nb[2];
            if (i % 2 == 0 || ggml_is_quantized(c.ktype)) {
                memset(key, 0xff, ggml_row_size(c.ktype, c.d));
            } else {
                const float inf = INFINITY;
                switch (c.ktype) {
                    case GGML_TYPE_F32:  ((float *)       key)[i % c.d] = inf;                    break;
                    case GGML_TYPE_F16:  ((ggml_fp16_t *) key)[i % c.d] = ggml_fp32_to_fp16(inf); break;
                    case GGML_TYPE_BF16: ((ggml_bf16_t *) key)[i % c.d] = ggml_fp32_to_bf16(inf); break;
                    default:                                                                      break;
                }
            }
        }
    }
}

// which multiply-add the kernel has in this build: -1 + c*c with c = 1 + 2^-12 is 2^-11 + 2^-24 fused and 2^-11 with
// the product rounded first
static void probe_madd() {
    kase c = { 4, 2, 2, 1, 1, 1, 1, GGML_TYPE_F32, MASK_NONE, ZERO_NONE };
    std::mt19937 rng(1);
    tensors t = build(c, rng);
    const float one = 1.0f + 0x1p-12f;
    const float q[8] = { 1.0f, 0.0f, 0.0f, 0.0f, one, 0.0f, 0.0f, 0.0f };
    const float k[4] = { 1.0f, 0.0f, 0.0f, 0.0f };
    const float w[2] = { -1.0f, one };
    memcpy(t.q->data, q, sizeof(q));
    memcpy(t.k->data, k, sizeof(k));
    memcpy(t.w->data, w, sizeof(w));
    ((ggml_fp16_t *) t.m->data)[0] = ggml_fp32_to_fp16(0.0f);
    const float got     = compute(t, 1)[0];
    const bool  fused   = got == 0x1p-11f + 0x1p-24f;
    const bool  rounded = got == 0x1p-11f;
    check(fused || rounded, format("indexer multiply-add probe: %a is neither the fused nor the rounded sum", (double) got));
    madd_fused = fused;

    // what the library says about its build, where that settles it: the kernel's multiply-add is fused where the
    // build has an instruction for it, whatever the compiler makes of a product next to a sum
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    const bool expect_fused = ggml_cpu_has_fma() || ggml_cpu_has_avx512();
    check(fused == expect_fused, format("indexer multiply-add probe: fused=%d, but the library has fma=%d avx512=%d",
                                        fused, ggml_cpu_has_fma(), ggml_cpu_has_avx512()));
#elif defined(__aarch64__) || defined(_M_ARM64) || defined(__arm__) || defined(_M_ARM)
    const bool expect_fused = ggml_cpu_has_arm_fma();
    check(fused == expect_fused, format("indexer multiply-add probe: fused=%d, but the library has arm_fma=%d",
                                        fused, ggml_cpu_has_arm_fma()));
#endif
    printf("the kernel's multiply-add in this build: %s\n", fused ? "fused" : "the product rounded first");
    ggml_free(t.ctx);
}

// how the kernel adds up a dot product in this build: 2^24 and 63 ones are 2^24 in one float sum that starts with the
// large value (each one is lost), and more than that in sums side by side or in a double
static void probe_dot() {
    kase c = { 64, 1, 1, 1, 1, 1, 1, GGML_TYPE_F32, MASK_NONE, ZERO_NONE };
    std::mt19937 rng(2);
    tensors t = build(c, rng);
    for (int i = 0; i < 64; i++) {
        ((float *) t.q->data)[i] = 1.0f;
        ((float *) t.k->data)[i] = i == 0 ? 0x1p24f : 1.0f;
    }
    ((float *) t.w->data)[0] = 1.0f;
    ((ggml_fp16_t *) t.m->data)[0] = ggml_fp32_to_fp16(0.0f);
    const float got = compute(t, 1)[0];
    check(got >= 0x1p24f && got <= 0x1p24f + 64.0f, format("indexer dot product probe: %a", (double) got));
    dot_in_order = got == 0x1p24f;

    // the kernel in lanes is there in every build with AVX or AVX-512 and in every build for 64-bit Arm
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    const bool expect = ggml_cpu_has_avx() || ggml_cpu_has_avx512();
#elif defined(__aarch64__) || defined(_M_ARM64)
    const bool expect = ggml_cpu_has_neon() && ggml_cpu_has_arm_fma();
#else
    const bool expect = false;
#endif
    check(dot_in_order == expect, format("indexer dot product probe: in order=%d, expected %d for this build", dot_in_order, expect));
    printf("the kernel's dot products in this build: %s\n", dot_in_order ? "one sum in the order of the values" : "the backend's F32 dot product");
    ggml_free(t.ctx);
}

static void run(const kase & c, uint32_t seed) {
    std::mt19937 rng(seed);
    tensors t = build(c, rng);
    const std::vector<float> ref = reference(c, t);
    const std::string name = kase_name(c);
    poison_unseen_keys(c, t);
    for (int nth : THREADS) {
        const std::vector<float> got = compute(t, nth);
        size_t n_diff = 0, at = 0;
        for (size_t i = 0; i < ref.size(); i++) {
            if (memcmp(&got[i], &ref[i], sizeof(float)) != 0) {
                if (n_diff == 0) {
                    at = i;
                }
                n_diff++;
            }
        }
        check(n_diff == 0, n_diff == 0 ? name : format("%s, %d threads: %zu of %zu cells differ, the first at %zu (%a, reference %a)", name.c_str(),
                                                       nth, n_diff, ref.size(), at, (double) got[at], (double) ref[at]));
    }
    ggml_free(t.ctx);
}

int main(int argc, char ** argv) {
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--all") == 0) {
            print_all = true;
        } else {
            fprintf(stderr, "usage: %s [--all]\n", argv[0]);
            return 2;
        }
    }
    ggml_cpu_init();
    probe_madd();
    probe_dot();

    const mask_kind masks[] = { MASK_NONE, MASK_CAUSAL, MASK_RANDOM, MASK_RUNS, MASK_TOKENS, MASK_VALUES };
    const zero_kind zeros[] = { ZERO_NONE, ZERO_TAIL, ZERO_SCATTER, ZERO_TOKENS };
    // head size, heads, live heads
    const int64_t heads[][3] = { { 128, 16, 8 }, { 128, 4, 4 }, { 64, 32, 32 }, { 100, 5, 3 }, { 7, 16, 8 }, { 33, 2, 1 }, { 200, 3, 2 } };
    // tokens, cells
    const int64_t sizes[][2] = { { 1, 1 }, { 1, 257 }, { 2, 1 }, { 2, 3 }, { 7, 64 }, { 33, 40 }, { 20, 9 }, { 5, 300 }, { 3, 131 } };
    uint32_t seed = 100;
    for (const auto & h : heads) {
        for (const auto & z : sizes) {
            for (mask_kind m : masks) {
                for (zero_kind zk : zeros) {
                    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
                        // one stream everywhere; two and three streams where the sizes are small
                        run({ h[0], h[1], h[2], z[0], z[1], 1, 1, type, m, zk }, seed++);
                        if (z[1] <= 64 && h[0] != 128) {
                            run({ h[0], h[1], h[2], z[0], z[1], 2, 1, type, m, zk }, seed++);
                            run({ h[0], h[1], h[2], z[0], z[1], 3, 3, type, m, zk }, seed++);
                        }
                    }
                }
            }
        }
    }
    // quantized keys (a row is a whole number of blocks of 32)
    for (ggml_type type : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }) {
        for (mask_kind m : masks) {
            for (zero_kind zk : zeros) {
                run({ 128, 16, 8, 7, 64, 1, 1, type, m, zk }, seed++);
                run({ 64, 4, 4, 2, 33, 2, 2, type, m, zk }, seed++);
                run({ 128, 4, 3, 3, 200, 1, 1, type, m, zk }, seed++);
            }
        }
    }
    // streams whose keys cross the chunks of a thread
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0 }) {
        for (mask_kind m : masks) {
            run({ 64, 4, 3, 3, 300, 3, 3, type, m, ZERO_SCATTER }, seed++);
            run({ 64, 4, 4, 4, 150, 2, 1, type, m, ZERO_NONE }, seed++);
        }
    }
    // tiles of tokens and keys: three blocks of tokens (32 + 32 + 6), two blocks in each of two streams, heads of 2048
    // values (chunks of 8 keys) with three blocks of tokens (8 + 8 + 1), and many tokens for few cells (512 + 88)
    // head size, heads, live heads, tokens, cells, streams
    const int64_t tiles[][6] = { { 128, 32, 32, 70, 40, 1 }, { 128, 32, 30, 33, 40, 2 }, { 2048, 8, 8, 17, 60, 1 }, { 64, 4, 4, 600, 9, 1 } };
    for (const auto & x : tiles) {
        for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
            for (mask_kind m : { MASK_CAUSAL, MASK_RANDOM, MASK_RUNS }) {
                run({ x[0], x[1], x[2], x[3], x[4], x[5], x[5], type, m, ZERO_SCATTER }, seed++);
            }
        }
        run({ x[0], x[1], x[2], x[3], x[4], x[5], 1, GGML_TYPE_BF16, MASK_NONE, ZERO_NONE }, seed++);
        run({ x[0], x[1], x[2], x[3], x[4], x[5], x[5], GGML_TYPE_F16, MASK_TOKENS, ZERO_TOKENS }, seed++);
    }

    // cell counts around the ends of the groups of 4, 8 and 16 keys and of the chunks (128 keys of 64 values, 64 of 128,
    // 32 of 200, 16 of 512)
    const int64_t ends[][3] = { { 64, 4, 3 }, { 128, 16, 8 }, { 200, 3, 3 }, { 512, 2, 2 } };
    for (const auto & x : ends) {
        for (int64_t cells : { 2, 4, 5, 7, 8, 12, 15, 16, 17, 24, 31, 32, 33, 47, 48, 49, 63, 65, 79, 81, 96, 127, 128, 129, 144, 161 }) {
            for (int64_t tokens : { 1, 3 }) {
                run({ x[0], x[1], x[2], tokens, cells, 1, 1, GGML_TYPE_F16, MASK_RANDOM, ZERO_SCATTER }, seed++);
                run({ x[0], x[1], x[2], tokens, cells, 1, 1, GGML_TYPE_F16, MASK_RUNS,   ZERO_NONE    }, seed++);
                run({ x[0], x[1], x[2], tokens, cells, 1, 1, GGML_TYPE_F32, MASK_CAUSAL, ZERO_TAIL    }, seed++);
            }
        }
    }
    // every number of live heads up to 17
    for (int64_t live = 1; live <= 17; live++) {
        for (int64_t d : { 32, 128 }) {
            run({ d, 17, live, 2, 37, 1, 1, GGML_TYPE_F16,  MASK_RANDOM, ZERO_TAIL }, seed++);
            run({ d, 17, live, 1, 20, 1, 1, GGML_TYPE_F32,  MASK_NONE,   ZERO_TAIL }, seed++);
            run({ d, live, live, 3, 19, 1, 1, GGML_TYPE_BF16, MASK_VALUES, ZERO_NONE }, seed++);
        }
    }
    // the ends of the transposition's steps
    for (int64_t d : { 1, 2, 3, 4, 5, 6, 8, 9, 11, 12, 13, 15, 16, 17, 18, 19, 20, 31, 48, 65, 66, 511, 513, 1023, 1024, 1025 }) {
        run({ d, 3, 3, 2, 21, 1, 1, GGML_TYPE_F16, MASK_RANDOM, ZERO_NONE    }, seed++);
        run({ d, 9, 9, 1, 35, 1, 1, GGML_TYPE_F32, MASK_NONE,   ZERO_SCATTER }, seed++);
    }

    if (n_fail == 0) {
        printf("OK: %d checks pass\n", n_pass);
        return 0;
    }
    printf("FAILED: %d of %d checks\n", n_fail, n_fail + n_pass);
    return 1;
}
