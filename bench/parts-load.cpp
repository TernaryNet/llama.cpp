// The packing of a weight when a model is loaded: the tree's own repack_tensor at one thread, a type a line, in MB of
// the file's bytes a second, and a hash of the packed bytes (two trees must agree on it). A build with
// -DBENCH_PARTS=load compiles this file into the CPU backend: the tree's kernel file a second time under other names.

#define repack_fork                    repack_fork_parts
#define ggml_repack_fork_alloc_size    ggml_repack_fork_alloc_size_parts
#define ggml_repack_fork_mul_mat_stack ggml_repack_fork_mul_mat_stack_parts
#define ggml_repack_fork_get_traits    ggml_repack_fork_get_traits_parts
#include "repack-fork.cpp"
#undef repack_fork

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

void bench_parts(const char * label);

static double load_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void bench_parts(const char * label) {
    namespace rf = ggml::cpu::repack_fork_parts;
    const struct {
        const char *  name;
        rf::type_desc td;
    } forms[] = {
        { "T3_2",           { GGML_TYPE_T3_2,  1,      rf::SC_GRID  } },
        { "T3_3",           { GGML_TYPE_T3_3,  1,      rf::SC_F16X2 } },
        { "P5_1",           { GGML_TYPE_P5_1,  rf::P5, rf::SC_F16   } },
        { "U27_1, experts", { GGML_TYPE_U27_1, 3,      rf::SC_F16   } },
        { "U27_1, dense",   { GGML_TYPE_U27_1, rf::U5, rf::SC_F16   } },
#if defined(BENCH_PACK_640)
        // a tree with the blocks of 640 weights and without U27_2
        { "P5_4",           { GGML_TYPE_P5_4,  rf::P5, rf::SC_F16X2 } },
        { "T3_7",           { GGML_TYPE_T3_7,  1,      rf::SC_F16X2 } },
#else
        { "U27_2",          { GGML_TYPE_U27_2, rf::U5, rf::SC_F16   } },
#endif
        { "U81_1",          { GGML_TYPE_U81_1, 4,      rf::SC_F16   } },
    };
    // 63 groups of 16 rows: fewer than the kernel file gives to several threads
    const int64_t n_out = 63*16;
    for (const auto & form : forms) {
        const int64_t n_in = ggml_blck_size(form.td.type) == 640 ? 2560 : 2048;
        ggml_tensor t = {};
        t.type  = form.td.type;
        t.ne[0] = n_in;
        t.ne[1] = n_out;
        t.ne[2] = 1;
        t.ne[3] = 1;
        t.nb[0] = ggml_type_size(t.type);
        t.nb[1] = ggml_row_size(t.type, n_in);
        t.nb[2] = t.nb[1]*n_out;
        t.nb[3] = t.nb[2];
        const size_t n = ggml_nbytes(&t);
        std::vector<uint8_t> src(n);
        std::vector<uint8_t> dst(2*n);
        std::mt19937 rng(3);
        for (auto & b : src) {
            b = (uint8_t) rng();
        }
        t.data = dst.data();
        double best = 1e30;
        for (int round = 0; round < 9; round++) {
            const double t0 = load_seconds();
            rf::repack_tensor(form.td, &t, src.data(), n);
            best = std::min(best, load_seconds() - t0);
        }
        uint64_t h = 1469598103934665603ull;
        for (const uint8_t b : dst) {
            h = (h ^ b)*1099511628211ull;
        }
        printf("PART %s pack %-59s %9.0f   MB/s, hash %016llx\n", label, form.name, (double) n/best/1e6, (unsigned long long) h);
        fflush(stdout);
    }
}
