// How fast one core takes the weights of a generated token from memory: the one-column kernels of the tree's kernel file
// over 512 MB of weights, with and without asking for the weights ahead of time (prfm) and with several groups of rows
// side by side; and plain reads of the same memory, the most a kernel can get. A build with -DBENCH_PARTS=ahead compiles
// this file into the CPU backend: the tree's kernel file a second time under other names. The settings are given at run
// time, so one build times them all. aarch64 only.
//
// With -DBENCH_AHEAD_MIX=1 (BENCH_DEFS_ALL) it times something else: what weights that pass through a core do to the data
// the core uses again and again, as the small operators between two products do. A thread takes a slice of the weights,
// then follows a chain through all the lines of its own data in a random order, and so on. The time of a line says where
// the line was: still in the second level cache or further away.

#define repack_fork                    repack_fork_parts
#define ggml_repack_fork_alloc_size    ggml_repack_fork_alloc_size_parts
#define ggml_repack_fork_mul_mat_stack ggml_repack_fork_mul_mat_stack_parts
#define ggml_repack_fork_get_traits    ggml_repack_fork_get_traits_parts
#include "repack-fork.cpp"
#undef repack_fork

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>

void bench_parts(const char * label);

#if defined(GGML_FORK_REPACK_NEON)

namespace rf = ggml::cpu::repack_fork_parts;

static double ahead_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// f(thread) on nth threads that start together; the time from the start to the last one's end
static double on_threads(int nth, const std::function<void(int)> & f) {
    std::atomic<int>  ready{0};
    std::atomic<bool> go{false};
    std::vector<std::thread> th;
    for (int i = 1; i < nth; i++) {
        th.emplace_back([&, i] {
            ready++;
            while (!go.load(std::memory_order_acquire)) {
            }
            f(i);
        });
    }
    while (ready.load() != nth - 1) {
    }
    const double t0 = ahead_seconds();
    go.store(true, std::memory_order_release);
    f(0);
    for (auto & t : th) {
        t.join();
    }
    return ahead_seconds() - t0;
}

template <int LEVEL>
static inline void ask(const uint8_t * p, size_t n) {
    for (size_t i = 0; i < n; i += 64) {
        __builtin_prefetch(p + i, 0, LEVEL == 1 ? 3 : LEVEL == 2 ? 2 : 1);
    }
}

// n bytes at p as so many streams, 128 bytes of each in turn
static uint64_t read_streams(const uint8_t * p, size_t n, int streams, size_t ahead, int level) {
    const size_t part = n/streams & ~(size_t) 127;
    uint8x16_t s[4] = { vdupq_n_u8(0), vdupq_n_u8(0), vdupq_n_u8(0), vdupq_n_u8(0) };
    for (size_t i = 0; i < part; i += 128) {
        for (int k = 0; k < streams; k++) {
            const uint8_t * q = p + k*part + i;
            if (ahead && level == 1) {
                ask<1>(q + ahead, 128);
            } else if (ahead) {
                ask<2>(q + ahead, 128);
            }
            for (int j = 0; j < 4; j++) {
                s[j] = veorq_u8(s[j], veorq_u8(vld1q_u8(q + 32*j), vld1q_u8(q + 32*j + 16)));
            }
        }
    }
    const uint64x2_t r = vreinterpretq_u64_u8(veorq_u8(veorq_u8(s[0], s[1]), veorq_u8(s[2], s[3])));
    return vgetq_lane_u64(r, 0) ^ vgetq_lane_u64(r, 1);
}

// every sum at out counts as used: without this the compiler leaves out the rows that nobody reads
static inline void used(const float * out) {
    __asm__ volatile("" : : "r"(out) : "memory");
}

// a request for a line: the level it is for, and whether it is to stay (KEEP) or passes through once (STRM)
enum hint { NONE, L1KEEP, L2KEEP, L3KEEP, L1STRM, L2STRM, L3STRM };
template <hint H>
static inline void ask_lines_of(const uint8_t * p, size_t n) {
    for (size_t i = 0; i < n; i += 64) {
        if constexpr (H == L1KEEP) {
            __asm__ volatile("prfm pldl1keep, [%0]" : : "r"(p + i));
        } else if constexpr (H == L2KEEP) {
            __asm__ volatile("prfm pldl2keep, [%0]" : : "r"(p + i));
        } else if constexpr (H == L3KEEP) {
            __asm__ volatile("prfm pldl3keep, [%0]" : : "r"(p + i));
        } else if constexpr (H == L1STRM) {
            __asm__ volatile("prfm pldl1strm, [%0]" : : "r"(p + i));
        } else if constexpr (H == L2STRM) {
            __asm__ volatile("prfm pldl2strm, [%0]" : : "r"(p + i));
        } else if constexpr (H == L3STRM) {
            __asm__ volatile("prfm pldl3strm, [%0]" : : "r"(p + i));
        }
    }
}

enum form { GROUPS, SUBS, CHUNKS };
struct setting {
    const char * name;
    int64_t l1, l2;  // bytes ahead, into the first and the second level cache (0: not asked)
    int     side;    // groups side by side
    form    how;     // GROUPS: the tree's own call, a group at a time; SUBS: a call and its read-ahead a sub-block;
                     // CHUNKS: the read-ahead of a sub-block a chunk at a time (5-bit codes only)
};

// the reading order: side groups at a time, a sub-block of each in turn. at(i): where the i-th sub-block starts
struct order {
    const uint8_t * w;
    size_t  sb;
    int64_t nsub, side;
    const uint8_t * at(int64_t i) const {
        const int64_t in_block = side*nsub, b = i/in_block, r = i % in_block;
        return w + ((b*side + r % side)*nsub + r/side)*sb;
    }
};

// a sub-block of 5-bit codes against one column: the kernel of the file, with the read-ahead inside its chunks
template <int SCALE, hint H1, hint H2>
static inline void u5_sub_spread(const uint8_t * sb, const uint8_t * p1, const uint8_t * p2, const rf::act_chunk * act, float32x4_t acc[4]) {
    float32x4_t D[2][4];
    rf::sub_scales_neon<SCALE>(sb, D);
    float32x4_t fsum[4];
    for (int k = 0; k < 4; k++) {
        fsum[k] = rf::zero_f32();
    }
    for (int c = 0; c < 4; c++) {
        const size_t off = c == 0 ? 0 : rf::scale_bytes(SCALE) + rf::U5_CHUNK*c;
        const size_t len = rf::U5_CHUNK + (c == 0 ? rf::scale_bytes(SCALE) : 0);
        if (H1 != NONE) {
            ask_lines_of<H1>(p1 + off, len);
        }
        if (H2 != NONE) {
            ask_lines_of<H2>(p2 + off, len);
        }
        const rf::act_chunk & a = act[c];
        int8x16_t y0, y1;
        rf::act_vecs(a, y0, y1);
        const uint8_t * cd = sb + rf::scale_bytes(SCALE) + rf::U5_CHUNK*c;
        rf::start_s32 start;
        rf::start_set(start, rf::SUM_BIAS_BITS + rf::U5_ONE_OFFSET*a.ysum);
        const uint8x16_t ones = rf::byte_mask(rf::MASK_ONES), low = rf::byte_mask(rf::MASK_LOW);
        uint8x16_t hb[4];
        int32x4_t  t[4];
        for (int k = 0; k < 4; k++) {
            hb[k] = veorq_u8(vld1q_u8(cd + 256 + 16*k), ones);
            t[k]  = rf::start_get(start);
        }
        rf::u5_level_neon<0>(cd, hb, low, y0, t);
        rf::u5_level_neon<1>(cd, hb, low, y0, t);
        rf::u5_level_neon<2>(cd, hb, low, y0, t);
        rf::u5_level_neon<3>(cd, hb, low, y0, t);
        rf::u5_level_neon<4>(cd, hb, low, y1, t);
        rf::u5_level_neon<5>(cd, hb, low, y1, t);
        rf::u5_level_neon<6>(cd, hb, low, y1, t);
        rf::u5_level_neon<7>(cd, hb, low, y1, t);
        for (int k = 0; k < 4; k++) {
            fsum[k] = vfmaq_n_f32(fsum[k], rf::sum_f32(t[k]), a.d);
        }
    }
    for (int k = 0; k < 4; k++) {
        acc[k] = vfmaq_f32(acc[k], fsum[k], D[1][k]);
    }
}

// sub-blocks i0 .. i1-1 of the reading order, one column
template <int NPARTS, int SCALE>
static void run_kernel(const order & o, int64_t i0, int64_t i1, const setting & st, const rf::act_chunk * act, float * out) {
    const int64_t n1 = (st.l1 + (int64_t) o.sb - 1)/(int64_t) o.sb, n2 = (st.l2 + (int64_t) o.sb - 1)/(int64_t) o.sb;
    if (NPARTS == rf::U5 && st.how == CHUNKS) {
        if constexpr (NPARTS == rf::U5) {
            alignas(16) float32x4_t acc[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };
            const int64_t in_block = o.side*o.nsub;
            for (int64_t i = i0; i < i1; i++) {
                const rf::act_chunk * a = act + 4*(i % in_block/o.side);
                if (n1 && n2) {
                    u5_sub_spread<SCALE, L1KEEP, L2KEEP>(o.at(i), o.at(i + n1), o.at(i + n2), a, acc);
                } else if (n1) {
                    u5_sub_spread<SCALE, L1KEEP, NONE>(o.at(i), o.at(i + n1), nullptr, a, acc);
                } else if (n2) {
                    u5_sub_spread<SCALE, NONE, L2KEEP>(o.at(i), nullptr, o.at(i + n2), a, acc);
                } else {
                    u5_sub_spread<SCALE, NONE, NONE>(o.at(i), nullptr, nullptr, a, acc);
                }
            }
            for (int k = 0; k < 4; k++) {
                vst1q_f32(out + 4*k, acc[k]);
            }
            used(out);
        }
        return;
    }
    if (st.how == GROUPS) {
        // the tree's own call: a group at a time
        for (int64_t i = i0; i + o.nsub <= i1; i += o.nsub) {
            float * oo = out;
            const rf::act_chunk * aa = act;
            rf::group_dot_n<NPARTS, SCALE>(1, o.at(i), o.nsub, &aa, &oo);
            used(out);
        }
        return;
    }
    const int64_t in_block = o.side*o.nsub;
    for (int64_t i = i0; i < i1; i++) {
        if (n1) {
            ask<1>(o.at(i + n1), o.sb);
        }
        if (n2) {
            ask<2>(o.at(i + n2), o.sb);
        }
        float * oo = out;
        const rf::act_chunk * aa = act + 4*(i % in_block/o.side);
        rf::group_dot_n<NPARTS, SCALE>(1, o.at(i), 1, &aa, &oo);
        used(out);
    }
}

template <int NPARTS, int SCALE>
static void time_type(const char * label, const char * name, const uint8_t * w, size_t bytes, const std::vector<setting> & sets, const std::vector<int> & threads, int rounds) {
    const int64_t K = 2048, nsub = K/rf::SUB;
    const size_t sb = rf::scale_bytes(SCALE) + rf::part_bytes(NPARTS) + rf::pad_bytes(NPARTS);
    std::vector<float> x(K);
    std::mt19937 rng(5);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (auto & v : x) {
        v = normal(rng);
    }
    std::vector<rf::act_chunk> act(K/32 + 1);
    rf::act_row<NPARTS>(x.data(), act.data(), K);
    for (const int nth : threads) {
        std::vector<double> best(sets.size(), 1e30);
        // 8 groups are the most side by side; every thread has a whole number of such blocks, and the read-ahead of the
        // last ones stays inside the buffer
        const int64_t blocks = (int64_t) ((bytes - 65536)/(sb*nsub*8))/nth;
        for (int r = 0; r < rounds; r++) {
            for (size_t i = 0; i < sets.size(); i++) {
                const order o = { w, sb, nsub, sets[i].side };
                const double t = on_threads(nth, [&](int th) {
                    alignas(64) float out[16];
                    run_kernel<NPARTS, SCALE>(o, th*blocks*8*nsub, (th + 1)*blocks*8*nsub, sets[i], act.data(), out);
                    used(out);
                });
                best[i] = std::min(best[i], t);
            }
        }
        for (size_t i = 0; i < sets.size(); i++) {
            const double gbs = (double) (blocks*8*nsub*nth)*(double) sb/best[i]/1e9;
            printf("PART %s ahead %-6s %2d thr  %-34s %7.2f GB/s  %6.3f\n", label, name, nth, sets[i].name, gbs, best[0]/best[i]);
        }
        fflush(stdout);
    }
}

#if defined(BENCH_AHEAD_MIX)

// a chain through all the lines of a buffer in a random order
struct chain_line {
    chain_line * next;
    char         pad[56];
};
static chain_line * make_chain(uint8_t * p, size_t bytes, uint32_t seed) {
    chain_line * l = (chain_line *) p;
    const size_t n = bytes/sizeof(chain_line);
    std::vector<uint32_t> order(n);
    for (size_t i = 0; i < n; i++) {
        order[i] = (uint32_t) i;
    }
    std::mt19937 rng(seed);
    std::shuffle(order.begin(), order.end(), rng);
    for (size_t i = 0; i < n; i++) {
        l[order[i]].next = &l[order[(i + 1) % n]];
    }
    return &l[order[0]];
}
static inline chain_line * follow(chain_line * l, size_t n) {
    for (size_t i = 0; i < n; i++) {
        l = l->next;
    }
    __asm__ volatile("" : "+r"(l));
    return l;
}

// n bytes at p, 128 at a time, by pairs of loads (NT: pairs that say the data are not needed again)
template <hint H, bool NT>
static inline void read_pairs(const uint8_t * p, size_t n, size_t ahead) {
    uint8x16_t s = vdupq_n_u8(0);
    for (size_t i = 0; i < n; i += 128) {
        if (H != NONE) {
            ask_lines_of<H>(p + i + ahead, 128);
        }
        const uint8_t * q = p + i;
        uint8x16_t a, b, c, d, e, f, g, h;
        if (NT) {
            __asm__("ldnp %q0, %q1, [%8]\n\tldnp %q2, %q3, [%8, #32]\n\tldnp %q4, %q5, [%8, #64]\n\tldnp %q6, %q7, [%8, #96]"
                    : "=&w"(a), "=&w"(b), "=&w"(c), "=&w"(d), "=&w"(e), "=&w"(f), "=&w"(g), "=&w"(h) : "r"(q) : "memory");
        } else {
            __asm__("ldp %q0, %q1, [%8]\n\tldp %q2, %q3, [%8, #32]\n\tldp %q4, %q5, [%8, #64]\n\tldp %q6, %q7, [%8, #96]"
                    : "=&w"(a), "=&w"(b), "=&w"(c), "=&w"(d), "=&w"(e), "=&w"(f), "=&w"(g), "=&w"(h) : "r"(q) : "memory");
        }
        s = veorq_u8(s, veorq_u8(veorq_u8(veorq_u8(a, b), veorq_u8(c, d)), veorq_u8(veorq_u8(e, f), veorq_u8(g, h))));
    }
    __asm__ volatile("" : : "w"(s));
}

// sub-blocks of the 5-bit form in their order against one column, requests H so many bytes ahead
template <hint H>
static inline void kernel_slice(const uint8_t * w, size_t n, size_t ahead, const rf::act_chunk * act, float * out) {
    constexpr size_t sb = rf::scale_bytes(rf::SC_F16) + rf::part_bytes(rf::U5) + rf::pad_bytes(rf::U5);
    const size_t skip = (ahead + sb - 1)/sb*sb;
    float32x4_t acc[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };
    size_t k = 0;
    for (size_t i = 0; i + sb <= n; i += sb, k = (k + 1) % 16) {
        u5_sub_spread<rf::SC_F16, H, NONE>(w + i, w + i + skip, nullptr, act + 4*k, acc);
    }
    for (int j = 0; j < 4; j++) {
        vst1q_f32(out + 4*j, acc[j]);
    }
    used(out);
}

struct eater {
    const char * name;
    std::function<void(const uint8_t *, size_t, const rf::act_chunk *, float *)> f;
};

void bench_parts(const char * label) {
    const char * env_rounds = getenv("AHEAD_ROUNDS"), * env_threads = getenv("AHEAD_THREADS"), * env_mb = getenv("AHEAD_MB");
    const size_t bytes  = (size_t) (env_mb ? atoi(env_mb) : 512) << 20;
    const int    rounds = env_rounds ? atoi(env_rounds) : 3;
    std::vector<int> threads = { 1 };
    const int all = env_threads ? atoi(env_threads) : (int) std::thread::hardware_concurrency();
    if (all > 1) {
        threads.push_back(all);
    }
    uint8_t * w = nullptr, * own = nullptr;
    const size_t own_max = 1 << 20;
    if (posix_memalign((void **) &w, 4096, bytes) != 0 || posix_memalign((void **) &own, 4096, all*own_max) != 0) {
        printf("SKIP %s mix: no memory\n", label);
        return;
    }
    {
        std::mt19937_64 rng(3);
        for (size_t i = 0; i < bytes; i += 8) {
            const uint64_t v = rng();
            memcpy(w + i, &v, 8);
        }
    }
    std::vector<float> x(2048);
    std::mt19937 rng(5);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (auto & v : x) {
        v = normal(rng);
    }
    std::vector<rf::act_chunk> act(2048/32 + 1);
    rf::act_row<rf::U5>(x.data(), act.data(), 2048);

    using bp = const uint8_t *;
    using ap = const rf::act_chunk *;
    const std::vector<eater> eaters = {
        { "nothing",                     [](bp, size_t, ap, float *) {} },
        { "kernel, no requests",         [](bp p, size_t n, ap a, float * o) { kernel_slice<NONE  >(p, n, 0, a, o); } },
        { "kernel, L2 keep, 8 KB",       [](bp p, size_t n, ap a, float * o) { kernel_slice<L2KEEP>(p, n, 8192, a, o); } },
        { "kernel, L2 stream, 8 KB",     [](bp p, size_t n, ap a, float * o) { kernel_slice<L2STRM>(p, n, 8192, a, o); } },
        { "kernel, L1 keep, 8 KB",       [](bp p, size_t n, ap a, float * o) { kernel_slice<L1KEEP>(p, n, 8192, a, o); } },
        { "kernel, L1 stream, 8 KB",     [](bp p, size_t n, ap a, float * o) { kernel_slice<L1STRM>(p, n, 8192, a, o); } },
        { "kernel, L1 stream, 2 KB",     [](bp p, size_t n, ap a, float * o) { kernel_slice<L1STRM>(p, n, 2048, a, o); } },
        { "kernel, L3 keep, 8 KB",       [](bp p, size_t n, ap a, float * o) { kernel_slice<L3KEEP>(p, n, 8192, a, o); } },
        { "kernel, L3 stream, 8 KB",     [](bp p, size_t n, ap a, float * o) { kernel_slice<L3STRM>(p, n, 8192, a, o); } },
        { "pairs",                       [](bp p, size_t n, ap, float *) { read_pairs<NONE,   false>(p, n, 0); } },
        { "pairs, L2 keep, 8 KB",        [](bp p, size_t n, ap, float *) { read_pairs<L2KEEP, false>(p, n, 8192); } },
        { "pairs, L2 stream, 8 KB",      [](bp p, size_t n, ap, float *) { read_pairs<L2STRM, false>(p, n, 8192); } },
        { "pairs, L1 stream, 8 KB",      [](bp p, size_t n, ap, float *) { read_pairs<L1STRM, false>(p, n, 8192); } },
        { "non-temporal pairs",          [](bp p, size_t n, ap, float *) { read_pairs<NONE,   true >(p, n, 0); } },
        { "non-temporal pairs, L2 stream, 8 KB", [](bp p, size_t n, ap, float *) { read_pairs<L2STRM, true >(p, n, 8192); } },
        { "non-temporal pairs, L1 stream, 8 KB", [](bp p, size_t n, ap, float *) { read_pairs<L1STRM, true >(p, n, 8192); } },
    };
    for (const int nth : threads) {
        const size_t share = (bytes - 65536)/nth & ~(size_t) 65535;
        for (const size_t hot : { (size_t) 128 << 10, (size_t) 512 << 10 }) {
            std::vector<chain_line *> head(nth);
            for (int t = 0; t < nth; t++) {
                head[t] = make_chain(own + t*own_max, hot, 7 + t);
            }
            for (const size_t slice : { (size_t) 128 << 10, (size_t) 512 << 10, (size_t) 2 << 20, (size_t) 8 << 20 }) {
                const int64_t steps = std::max<int64_t>(4, std::min<int64_t>((int64_t) (share/slice), (int64_t) (((size_t) 48 << 20)/slice)));
                std::vector<double> best_w(eaters.size(), 1e30), best_h(eaters.size(), 1e30);
                for (int r = 0; r < rounds; r++) {
                    for (size_t e = 0; e < eaters.size(); e++) {
                        std::vector<double> tw(nth), th(nth);
                        on_threads(nth, [&](int t) {
                            alignas(64) float out[16];
                            chain_line * l = follow(head[t], hot/64);
                            double a = 0, b = 0;
                            for (int64_t s = 0; s < steps; s++) {
                                const uint8_t * p = w + t*share + (size_t) ((s + r*steps) % (int64_t) (share/slice))*slice;
                                const double t0 = ahead_seconds();
                                eaters[e].f(p, slice, act.data(), out);
                                const double t1 = ahead_seconds();
                                l = follow(l, hot/64);
                                a += t1 - t0;
                                b += ahead_seconds() - t1;
                            }
                            tw[t] = a;
                            th[t] = b;
                        });
                        double a = 0, b = 0;
                        for (int t = 0; t < nth; t++) {
                            a = std::max(a, tw[t]);
                            b += th[t]/nth;
                        }
                        best_w[e] = std::min(best_w[e], a);
                        best_h[e] = std::min(best_h[e], b);
                    }
                }
                for (size_t e = 0; e < eaters.size(); e++) {
                    printf("PART %s mix %2d thr  own %4d KB  slice %5d KB  %-38s weights %7.2f GB/s   own %7.2f ns a line\n", label, nth, (int) (hot >> 10),
                           (int) (slice >> 10), eaters[e].name, e == 0 ? 0.0 : (double) slice*steps*nth/best_w[e]/1e9, best_h[e]/steps/(hot/64)*1e9);
                }
                fflush(stdout);
            }
        }
    }
    free(w);
    free(own);
}

#else

void bench_parts(const char * label) {
    const char * env_mb = getenv("AHEAD_MB"), * env_rounds = getenv("AHEAD_ROUNDS"), * env_threads = getenv("AHEAD_THREADS");
    const size_t bytes  = (size_t) (env_mb ? atoi(env_mb) : 512) << 20;
    const int    rounds = env_rounds ? atoi(env_rounds) : 5;
    std::vector<int> threads = { 1 };
    const int all = env_threads ? atoi(env_threads) : (int) std::thread::hardware_concurrency();
    if (all > 1) {
        threads.push_back(all);
    }
    // any bytes are weights to these kernels
    uint8_t * w = nullptr;
    if (posix_memalign((void **) &w, 4096, bytes) != 0) {
        printf("SKIP %s ahead: no memory\n", label);
        return;
    }
    {
        std::mt19937_64 rng(3);
        std::vector<uint64_t> some(1 << 17);
        for (auto & v : some) {
            v = rng();
        }
        for (size_t i = 0; i < bytes; i += some.size()*8) {
            memcpy(w + i, some.data(), std::min(bytes - i, some.size()*8));
        }
    }

    // plain reads
    for (const int nth : threads) {
        struct plain { int streams; size_t ahead; int level; };
        std::vector<plain> ps;
        for (const int s : { 1, 2, 4, 8 }) {
            ps.push_back({ s, 0, 0 });
        }
        for (const size_t a : { 512, 1024, 2048, 4096, 8192, 16384 }) {
            ps.push_back({ 1, a, 1 });
        }
        for (const size_t a : { 2048, 4096, 8192, 16384 }) {
            ps.push_back({ 1, a, 2 });
        }
        ps.push_back({ 4, 1024, 1 });
        ps.push_back({ 4, 4096, 1 });
        std::vector<double> best(ps.size(), 1e30);
        const size_t slice = (bytes - 65536)/nth & ~(size_t) 4095;
        static std::atomic<uint64_t> sink;
        for (int r = 0; r < rounds; r++) {
            for (size_t i = 0; i < ps.size(); i++) {
                best[i] = std::min(best[i], on_threads(nth, [&](int th) {
                    sink += read_streams(w + th*slice, slice, ps[i].streams, ps[i].ahead, ps[i].level);
                }));
            }
        }
        for (size_t i = 0; i < ps.size(); i++) {
            const std::string ahead = ps[i].ahead ? ", " + std::to_string(ps[i].ahead) + " bytes ahead into L" + std::to_string(ps[i].level) : std::string();
            printf("PART %s ahead read   %2d thr  %-34s %7.2f GB/s  %6.3f\n", label, nth,
                   (std::to_string(ps[i].streams) + (ps[i].streams > 1 ? " streams" : " stream") + ahead).c_str(),
                   (double) slice*nth/best[i]/1e9, best[0]/best[i]);
        }
        fflush(stdout);
    }

    const std::vector<setting> sets = {
        { "as it is",                    0,     0, 1, GROUPS },
        { "a sub-block a call",          0,     0, 1, SUBS },
        { "L1 1 KB ahead",            1024,     0, 1, SUBS },
        { "L1 2 KB ahead",            2048,     0, 1, SUBS },
        { "L1 4 KB ahead",            4096,     0, 1, SUBS },
        { "L1 8 KB ahead",            8192,     0, 1, SUBS },
        { "L2 2 KB ahead",               0,  2048, 1, SUBS },
        { "L2 4 KB ahead",               0,  4096, 1, SUBS },
        { "L2 8 KB ahead",               0,  8192, 1, SUBS },
        { "L2 16 KB ahead",              0, 16384, 1, SUBS },
        { "L1 1 KB, L2 8 KB ahead",   1024,  8192, 1, SUBS },
        { "L1 2 KB, L2 16 KB ahead",  2048, 16384, 1, SUBS },
        { "2 groups side by side",       0,     0, 2, SUBS },
        { "4 groups side by side",       0,     0, 4, SUBS },
        { "8 groups side by side",       0,     0, 8, SUBS },
        { "2 side by side, L1 4 KB",  4096,     0, 2, SUBS },
        { "4 side by side, L1 4 KB",  4096,     0, 4, SUBS },
    };
    std::vector<setting> u5 = sets;
    u5.push_back({ "a chunk at a time, none",         0,     0, 1, CHUNKS });
    u5.push_back({ "a chunk at a time, L1 2 KB",   2048,     0, 1, CHUNKS });
    u5.push_back({ "a chunk at a time, L1 4 KB",   4096,     0, 1, CHUNKS });
    u5.push_back({ "a chunk at a time, L1 8 KB",   8192,     0, 1, CHUNKS });
    u5.push_back({ "a chunk at a time, L2 8 KB",      0,  8192, 1, CHUNKS });
    u5.push_back({ "a chunk at a time, L1 2, L2 8", 2048, 8192, 1, CHUNKS });
    time_type<rf::U5, rf::SC_F16  >(label, "u27_1", w, bytes, u5,   threads, rounds);
    time_type<1,      rf::SC_GRID >(label, "t3_2",  w, bytes, sets, threads, rounds);
    time_type<rf::P5, rf::SC_F16  >(label, "p5_1",  w, bytes, sets, threads, rounds);
    time_type<4,      rf::SC_F16  >(label, "u81_1", w, bytes, sets, threads, rounds);
    time_type<1,      rf::SC_F16X2>(label, "t3_3",  w, bytes, sets, threads, rounds);
    free(w);
}

#endif // BENCH_AHEAD_MIX

#else

void bench_parts(const char * label) {
    printf("SKIP %s ahead: not a NEON build\n", label);
}

#endif
