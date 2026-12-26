// The test of an experiment (ggml-cpu/experts-tier.h): the products of a layer's experts with all experts in memory against experts
// that are read from a file when they are needed, bit for bit. Linux and macOS; elsewhere there is nothing to test.
//
// The layers are those of a model whose projections have two stacks of experts each: up and gate K -> R, their product, down R -> K.
// A map gives an expert's place in each of the two stacks, -1 in the one that does not hold it, and the results are added.
//
//   test-experts-tier                              with the switches of experts-tier.h as they are by default, and with one or
//                                                  several of them off, each in a program of its own (they are read once)
//   test-experts-tier FILE MIB GRAPHS THREADS      one of them, with the variables as they are; FILE is written and deleted

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <libproc.h>
#include <sys/sysctl.h>
#else
#include <sys/sysinfo.h>
#endif

static ggml_backend_buffer_type_t repack_buft(ggml_backend_dev_t dev) {
    auto fn = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
    for (ggml_backend_buffer_type_t * b = fn ? fn(dev) : nullptr; b && *b; ++b) {
        if (strcmp(ggml_backend_buft_name(*b), "CPU_REPACK") == 0) {
            return *b;
        }
    }
    return nullptr;
}

// an expert of the second stack of `down` takes two blocks of memory with 65 and 63 groups of rows
static constexpr int64_t K = 2048, R = 256;
static constexpr int     N = 48;      // experts
static constexpr int     N_HI = 12;   // of them in the second stack
static constexpr int     USED = 6;    // of them for one token
static constexpr int     LAYERS = 6;

struct projection {
    ggml_tensor * lo = nullptr;
    ggml_tensor * hi = nullptr;
    std::vector<float> map_lo, map_hi;
};

// stops a graph after some of its nodes, as a program does whose user does not want the answer any more
static bool stop_after(void * data) {
    int & left = *(int *) data;
    return left >= 0 && left-- == 0;
}

static bool is_on(const char * name, bool def = true) {
    const char * e = getenv(name);
    return e ? atoi(e) != 0 : def;
}

typedef bool (*place_t)(const ggml_tensor * t, int * fd, uint64_t * offs, size_t * group);
typedef bool (*read_t) (const ggml_tensor * t, size_t offs, size_t size, void * dst);

// Others read experts out of the memory while the products run: they get the weights of the file, or the answer that not all of them are there
struct other_reader {
    read_t                           read;
    std::vector<const ggml_tensor *> tensors;
    std::vector<const uint8_t *>     data; // of each tensor in the file
    std::mt19937                     rng { 99 };
    int                              n_asked = 0, n_there = 0, n_bad = 0;

    void one() {
        const size_t        i     = rng() % tensors.size();
        const ggml_tensor * t     = tensors[i];
        const size_t        group = 16*t->nb[1], groups = ggml_nbytes(t)/group;
        const size_t        first = rng() % groups;
        const size_t        n     = 1 + rng() % std::min<size_t>(groups - first, rng() % 4 == 0 ? 2*t->nb[2]/group : 8);
        std::vector<uint8_t> got(n*group);
        n_asked++;
        if (!read(t, first*group, n*group, got.data())) {
            return;
        }
        n_there++;
        // the same digits may have another code: compared as numbers
        const int64_t count = (int64_t) n*16*t->ne[0];
        std::vector<float> a(count), b(count);
        ggml_get_type_traits(t->type)->to_float(data[i] + first*group, a.data(), count);
        ggml_get_type_traits(t->type)->to_float(got.data(), b.data(), count);
        n_bad += memcmp(a.data(), b.data(), count*sizeof(float)) != 0;
    }
};

// what this program has read from files so far
static unsigned long long bytes_read() {
    unsigned long long n = 0;
#if defined(__APPLE__)
    // from the drive: the file is taken out of the file cache first
    struct rusage_info_v2 use = {};
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V2, (rusage_info_t *) &use) == 0) {
        n = use.ri_diskio_bytesread;
    }
#else
    FILE * f = fopen("/proc/self/io", "r");
    if (f) {
        if (fscanf(f, "rchar: %llu", &n) != 1) {
            n = 0;
        }
        fclose(f);
    }
#endif
    return n;
}

// the memory of this machine, with its swap space where that has a size
static size_t memory_size() {
#if defined(__APPLE__)
    uint64_t n = 0;
    size_t size = sizeof(n);
    GGML_ASSERT(sysctlbyname("hw.memsize", &n, &size, nullptr, 0) == 0);
    return n;
#else
    struct sysinfo info;
    GGML_ASSERT(sysinfo(&info) == 0);
    return (size_t) (info.totalram + info.totalswap)*info.mem_unit;
#endif
}

static int run(const char * path, int mib, int graphs, int threads) {
    std::mt19937 rng(7);
    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(backend, threads);
    ggml_backend_buffer_type_t buft = repack_buft(ggml_backend_get_device(backend));
    if (!buft) {
        printf("no repacked weights in this build: nothing to test\n");
        return 0;
    }
    const bool early = is_on("GGML_EXPERTS_TIER_EARLY");

    // the file: every tensor at a multiple of 32, as in a GGUF file
    ggml_context * cw = ggml_init({ (size_t) 1 << 20, nullptr, true });
    std::vector<projection> P[2]; // [all in memory, read when needed]
    std::vector<size_t> offs;
    size_t end = 4096 + 32;
    for (int v = 0; v < 2; v++) {
        for (int l = 0; l < LAYERS; l++) {
            for (int k = 0; k < 3; k++) { // up, gate, down
                projection p;
                const int64_t ne0 = k < 2 ? K : R, ne1 = k < 2 ? R : K;
                p.lo = ggml_new_tensor_3d(cw, k < 2 ? GGML_TYPE_T3_2 : GGML_TYPE_T3_4, ne0, ne1, N - N_HI);
                p.hi = ggml_new_tensor_3d(cw, GGML_TYPE_U9_2, ne0, ne1, N_HI);
                if (v == 0) {
                    std::vector<int> order(N);
                    for (int i = 0; i < N; i++) {
                        order[i] = i;
                    }
                    std::shuffle(order.begin(), order.end(), rng);
                    p.map_lo.assign(N, -1.0f);
                    p.map_hi.assign(N, -1.0f);
                    for (int i = 0; i < N; i++) {
                        (i < N_HI ? p.map_hi : p.map_lo)[order[i]] = (float) (i < N_HI ? i : i - N_HI);
                    }
                    for (const ggml_tensor * t : { p.lo, p.hi }) {
                        offs.push_back(end);
                        end += GGML_PAD(ggml_nbytes(t), 32) + 32*(l % 3);
                    }
                } else {
                    p.map_lo = P[0][3*l + k].map_lo;
                    p.map_hi = P[0][3*l + k].map_hi;
                }
                P[v].push_back(p);
            }
        }
    }
    {
        FILE * f = fopen(path, "wb");
        if (!f) {
            printf("cannot write %s\n", path);
            return 2;
        }
        std::vector<uint32_t> buf(1 << 16);
        for (size_t w = 0; w < end;) {
            for (auto & x : buf) {
                x = rng();
            }
            const size_t n = std::min(end - w, buf.size()*4);
            if (fwrite(buf.data(), 1, n, f) != n) {
                printf("cannot write %s\n", path);
                return 2;
            }
            w += n;
        }
        fclose(f);
    }
    const int fd = open(path, O_RDONLY);
    const uint8_t * file = (const uint8_t *) mmap(nullptr, end, PROT_READ, MAP_SHARED, fd, 0);
    GGML_ASSERT(file != MAP_FAILED);

    std::vector<ggml_backend_buffer_t> weights;
    for (int v = 0; v < 2; v++) {
        if (v == 1) {
            setenv("GGML_EXPERTS_TIER_MIB", std::to_string(mib).c_str(), 1);
            // a model larger than the memory: the buffer for its packed weights must still be granted
            const size_t larger = memory_size() + ((size_t) 1 << 30);
            ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(buft, larger);
            if (!b) {
                printf("FAIL: no buffer of %.1f GB\n", larger/1e9);
                return 1;
            }
            ggml_backend_buffer_free(b);
        }
        for (size_t i = 0; i < P[v].size(); i++) {
            for (int s = 0; s < 2; s++) {
                ggml_tensor * t = s ? P[v][i].hi : P[v][i].lo;
                ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(buft, ggml_nbytes(t));
                ggml_backend_buffer_set_usage(b, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                ggml_backend_tensor_alloc(b, t, ggml_backend_buffer_get_base(b));
                ggml_backend_tensor_set(t, file + offs[2*i + s], 0, ggml_nbytes(t));
                weights.push_back(b);
            }
        }
    }
#if defined(__APPLE__)
    // out of the file cache, which would answer reads that go around it only for what it does not hold
    GGML_ASSERT(msync(const_cast<uint8_t *>(file), end, MS_SYNC | MS_INVALIDATE) == 0);
#endif

    printf("%.0f MB of experts, %d MiB of memory for them, %d threads\n", end/1e6, mib, threads);
    fflush(stdout);

    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    const place_t place = (place_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_experts_place");
    other_reader others;
    others.read = (read_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_experts_read");
    GGML_ASSERT(place && others.read);
    for (int v = 0; v < 2; v++) {
        for (size_t i = 0; i < P[v].size(); i++) {
            for (int s = 0; s < 2; s++) {
                const ggml_tensor * t = s ? P[v][i].hi : P[v][i].lo;
                int      its_fd;
                uint64_t its_offs;
                size_t   group;
                const bool in_file = place(t, &its_fd, &its_offs, &group);
                if (in_file != (v == 1) || (in_file && (its_offs != offs[2*i + s] || group != 16*t->nb[1]))) {
                    printf("FAIL: the place of tensor %zu.%d of side %d\n", i, s, v);
                    return 1;
                }
                if (in_file) {
                    others.tensors.push_back(t);
                    others.data.push_back(file + offs[2*i + s]);
                }
            }
        }
    }
    std::atomic<bool> over { false };
    std::thread       beside;
    int    bad = 0, stopped = 0, left = -1;
    ggml_backend_cpu_set_abort_callback(backend, stop_after, &left);
    double secs[2] = {};
    unsigned long long after_prompt = 0; // read for answers that go on with the experts of a prompt's last token
    std::vector<std::vector<int32_t>> last(LAYERS);
    std::normal_distribution<float> normal;
    for (int r = 0; r < graphs; r++) {
        const int T = r % 7 == 6 ? 40 : r % 7 == 5 ? 12 : r % 7 == 4 ? 3 : 1; // a prompt, drafted tokens, answers
        std::vector<float> X(K*T);
        for (auto & x : X) {
            x = normal(rng);
        }
        // a few experts are chosen often, and which ones drifts
        std::vector<std::vector<int32_t>> choice(LAYERS);
        const bool goes_on = r > 0 && r % 7 == 0;
        for (int l = 0; l < LAYERS; l++) {
            if (goes_on) {
                choice[l] = last[l];
                continue;
            }
            for (int t = 0; t < T; t++) {
                std::vector<int32_t> c;
                while (c.size() < USED) {
                    const int e = ((int) (std::abs(normal(rng))*9) + r/40 + 5*l) % N;
                    if (std::find(c.begin(), c.end(), e) == c.end()) {
                        c.push_back(e);
                    }
                }
                choice[l].insert(choice[l].end(), c.begin(), c.end());
                last[l] = c;
            }
        }
        std::vector<uint8_t> out[2];
        for (int v = 0; v < 2; v++) {
            ggml_context * c = ggml_init({ (size_t) 4 << 20, nullptr, true });
            ggml_cgraph * g = ggml_new_graph(c);
            ggml_tensor * x = ggml_new_tensor_3d(c, GGML_TYPE_F32, K, 1, T);
            std::vector<ggml_tensor *> ids(LAYERS), maps[2], res;
            for (int l = 0; l < LAYERS; l++) {
                ids[l] = ggml_new_tensor_1d(c, GGML_TYPE_I32, USED*T);
                ggml_tensor * mapped[3][2];
                auto look_up = [&](int k) {
                    for (int s = 0; s < 2; s++) {
                        ggml_tensor * map = ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, N);
                        maps[s].push_back(map);
                        mapped[k][s] = ggml_cast(c, ggml_reshape_2d(c, ggml_get_rows(c, map, ids[l]), USED, T), GGML_TYPE_I32);
                        ggml_build_forward_expand(g, mapped[k][s]);
                    }
                };
                if (early) {
                    for (int k = 0; k < 3; k++) {
                        look_up(k);
                    }
                }
                auto product = [&](int k, ggml_tensor * in) {
                    if (!early) {
                        look_up(k);
                    }
                    const projection & p = P[v][3*l + k];
                    ggml_tensor * sum = ggml_add(c, ggml_mul_mat_id(c, p.lo, in, mapped[k][0]), ggml_mul_mat_id(c, p.hi, in, mapped[k][1]));
                    ggml_build_forward_expand(g, sum);
                    return sum;
                };
                ggml_tensor * up   = product(0, x);
                ggml_tensor * gate = product(1, x);
                res.push_back(product(2, ggml_mul(c, up, gate)));
            }
            ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(c, backend);
            ggml_backend_tensor_set(x, X.data(), 0, ggml_nbytes(x));
            for (int l = 0; l < LAYERS; l++) {
                ggml_backend_tensor_set(ids[l], choice[l].data(), 0, ggml_nbytes(ids[l]));
                for (int k = 0; k < 3; k++) {
                    ggml_backend_tensor_set(maps[0][3*l + k], P[v][3*l + k].map_lo.data(), 0, N*sizeof(float));
                    ggml_backend_tensor_set(maps[1][3*l + k], P[v][3*l + k].map_hi.data(), 0, N*sizeof(float));
                }
            }
            const unsigned long long before = bytes_read();
            if (v == 1 && r % 4 == 3) {
                // behind a product: experts of later ones may be on their way then, which nothing asks for any more
                std::vector<int> products;
                for (int i = 0, computed = 0; i < ggml_graph_n_nodes(g); i++) {
                    if (ggml_graph_node(g, i)->op == GGML_OP_MUL_MAT_ID) {
                        products.push_back(computed);
                    }
                    computed += ggml_graph_node(g, i)->op != GGML_OP_RESHAPE;
                }
                left = products[rng() % products.size()];
                stopped += ggml_backend_graph_compute(backend, g) == GGML_STATUS_ABORTED;
                left = -1;
            }
            const auto t0 = std::chrono::steady_clock::now();
            GGML_ASSERT(ggml_backend_graph_compute(backend, g) == GGML_STATUS_SUCCESS);
            secs[v] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (v == 1 && goes_on) {
                after_prompt += bytes_read() - before;
            }
            for (ggml_tensor * t : res) {
                const size_t o = out[v].size();
                out[v].resize(o + ggml_nbytes(t));
                ggml_backend_tensor_get(t, out[v].data() + o, 0, ggml_nbytes(t));
            }
            ggml_backend_buffer_free(b);
            ggml_free(c);
        }
        // now that there is a memory for experts: at times beside the products, at times only between them
        if (r == 0 || r == graphs/2) {
            beside = std::thread([&] {
                while (!over) {
                    others.one();
                }
            });
        } else if (r == graphs/4) {
            over = true;
            beside.join();
            over = false;
        } else if (r > graphs/4 && r < graphs/2) {
            for (int i = 0; i < 20; i++) {
                others.one();
            }
        }
        // a wrong place in a map would give rows of zeros on both sides: not here
        double sum = 0;
        for (size_t i = 0; i + 4 <= out[0].size(); i += 4) {
            float f;
            memcpy(&f, out[0].data() + i, 4);
            sum += std::abs((double) f);
        }
        if (out[0] != out[1] || !(sum > 0) || !std::isfinite(sum)) {
            if (bad++ < 5) {
                printf("FAIL: graph %d with %d tokens: %s\n", r, T, out[0] != out[1] ? "other bits" : "no sensible output");
            }
        }
    }
    over = true;
    beside.join();
    printf("%d of %d graphs differ, %d others were stopped; %.2f s in memory, %.2f s with reads\n", bad, graphs, stopped, secs[0], secs[1]);
    printf("others read experts %d times, %d times out of the memory, %d times other weights\n", others.n_asked, others.n_there, others.n_bad);
    if (others.n_bad > 0 || others.n_there < 20) {
        printf("FAIL: %s\n", others.n_bad > 0 ? "others got wrong weights" : "others got next to nothing out of the memory");
        bad++;
    }
    printf("%.1f MB read for %d answers that go on with the experts of a prompt's last token\n", after_prompt/1e6, (graphs - 1)/7);
    if (mib == 60 && (after_prompt < 1000000) != is_on("GGML_EXPERTS_TIER_QUESTION", false)) {
        // with room for the experts of the last 16 tokens
        printf("FAIL: that is %s\n", after_prompt < 1000000 ? "nothing, and it should not be: this check sees nothing" : "too much");
        bad++;
    }
    for (ggml_backend_buffer_t b : weights) {
        ggml_backend_buffer_free(b);
    }
    ggml_backend_free(backend);
    ggml_free(cw);
    munmap(const_cast<uint8_t *>(file), end);
    close(fd);
    unlink(path);
    return bad != 0;
}

int main(int argc, char ** argv) {
    if (argc == 5) {
        return run(argv[1], atoi(argv[2]), atoi(argv[3]), atoi(argv[4]));
    }
    int bad = 0, n = 0;
    // memory for a third of the experts, for hardly more than those of one product, and for half
    const std::pair<const char *, int> ways[] = { { "", 40 }, { "ORDER", 40 }, { "EARLY", 40 }, { "PROMPT", 40 }, { "OVERLAP", 40 }, { "AHEAD", 40 },
        { "SHARE", 40 }, { "QUESTION=16", 40 }, { "PACK", 40 }, { "ORDER EARLY PROMPT", 40 }, { "ORDER EARLY PROMPT SHARE PACK", 40 },
        { "", 5 }, { "PROMPT OVERLAP", 5 }, { "SHARE", 5 }, { "ORDER", 8 }, { "", 60 }, { "QUESTION=16", 60 } };
    for (const auto & [off, mib] : ways) {
        std::string command;
        std::istringstream words(off);
        for (std::string w; words >> w;) {
            command += "GGML_EXPERTS_TIER_" + w + (w.find('=') == std::string::npos ? "=0 " : " ");
        }
        printf("off, or as said: %s\n", *off ? off : "nothing");
        fflush(stdout);
        command += std::string("'") + argv[0] + "' ./test-experts-tier.tmp " + std::to_string(mib) + " 210 4";
        bad += system(command.c_str()) != 0;
        n++;
    }
    printf("%d of %d ways failed\n", bad, n);
    return bad != 0;
}

#else

int main(void) {
    printf("Linux and macOS only: nothing to test\n");
    return 0;
}

#endif
