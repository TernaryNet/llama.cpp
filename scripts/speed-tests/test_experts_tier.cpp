// products of chosen experts: all experts in RAM against experts that are read from a file when they are needed; the same bits
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <chrono>

static ggml_backend_buffer_type_t repack_buft(ggml_backend_dev_t dev) {
    auto fn = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
    for (ggml_backend_buffer_type_t * b = fn(dev); b && *b; ++b) if (!strcmp(ggml_backend_buft_name(*b), "CPU_REPACK")) return *b;
    return nullptr;
}
int main(int argc, char ** argv) {
    const char * path = argv[1]; const int mib = atoi(argv[2]), rounds = atoi(argv[3]), threads = atoi(argv[4]);
    const int64_t K = 1024, R = 512, N = 48; const int L = 8, USED = 8;
    std::mt19937 rng(7);
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, threads);
    ggml_backend_buffer_type_t rb = repack_buft(ggml_backend_get_device(be));
    if (!rb) { printf("SKIP\n"); return 0; }
    const ggml_type types[2] = { GGML_TYPE_T3_2, GGML_TYPE_U27_1 };
    // the file: every tensor at a multiple of 32, as in a GGUF file
    std::vector<size_t> offs; size_t at = 4096 + 32; std::vector<size_t> sizes;
    for (int l = 0; l < L; l++) for (ggml_type t : types) { offs.push_back(at); sizes.push_back(ggml_row_size(t, K)*R*N); at += GGML_PAD(sizes.back(), 32) + 32*(l % 3); }
    { FILE * f = fopen(path, "wb"); std::vector<uint32_t> buf(1 << 16); for (size_t w = 0; w < at;) { for (auto & x : buf) x = rng(); size_t n = std::min(at - w, buf.size()*4); fwrite(buf.data(), 1, n, f); w += n; } fclose(f); }
    int fd = open(path, O_RDONLY); uint8_t * map = (uint8_t *) mmap(0, at, PROT_READ, MAP_SHARED, fd, 0);
    ggml_context * cw = ggml_init({ 1 << 20, nullptr, true });
    std::vector<ggml_tensor *> W[2];
    for (int v = 0; v < 2; v++) {
        if (v) setenv("GGML_EXPERTS_TIER_MIB", std::to_string(mib).c_str(), 1);
        for (int l = 0; l < 2*L; l++) {
            ggml_tensor * t = ggml_new_tensor_3d(cw, types[l % 2], K, R, N);
            ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(rb, ggml_nbytes(t)); ggml_backend_buffer_set_usage(b, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            ggml_backend_tensor_alloc(b, t, ggml_backend_buffer_get_base(b)); ggml_backend_tensor_set(t, map + offs[l], 0, ggml_nbytes(t)); W[v].push_back(t);
        }
    }
    printf("%.0f MB of experts, %d MiB of slots\n", at/1e6, mib);
    long bad = 0, all = 0; double secs[2] = {};
    for (int r = 0; r < rounds; r++) {
        const int T = r % 5 == 4 ? 40 : r % 5 == 3 ? 12 : 1 + r % 2; // answers, answers with drafted tokens, a prompt
        std::vector<int32_t> I[2]; std::vector<float> X(K*T);
        std::normal_distribution<float> nd; for (auto & x : X) x = nd(rng);
        std::vector<uint8_t> out[2];
        std::vector<std::vector<int32_t>> choice;
        for (int l = 0; l < L; l++) { // each token's experts are split over the two stacks: -1 in the other one
            std::vector<int32_t> a, b; for (int i = 0; i < T*USED; i++) { int e = (int) (std::min<double>(N - 1, std::abs(nd(rng))*12)); bool hi = rng() % 3 == 0; a.push_back(hi ? -1 : e); b.push_back(hi ? e : -1); }
            choice.push_back(a); choice.push_back(b);
        }
        for (int v = 0; v < 2; v++) {
            ggml_context * c = ggml_init({ 4 << 20, nullptr, true }); ggml_cgraph * g = ggml_new_graph(c);
            ggml_tensor * x = ggml_new_tensor_3d(c, GGML_TYPE_F32, K, 1, T); std::vector<ggml_tensor *> ids, res;
            for (int l = 0; l < L; l++) {
                ggml_tensor * i0 = ggml_new_tensor_2d(c, GGML_TYPE_I32, USED, T), * i1 = ggml_new_tensor_2d(c, GGML_TYPE_I32, USED, T); ids.push_back(i0); ids.push_back(i1);
                // the choice of a layer is computed just before its products
                ggml_tensor * u0 = l ? ggml_cont(c, i0) : i0, * u1 = l ? ggml_cont(c, i1) : i1;
                ggml_build_forward_expand(g, u0); ggml_build_forward_expand(g, u1);
                ggml_tensor * s = ggml_add(c, ggml_mul_mat_id(c, W[v][2*l], x, u0), ggml_mul_mat_id(c, W[v][2*l + 1], x, u1)); ggml_build_forward_expand(g, s); res.push_back(s);
            }
            ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(c, be); ggml_backend_tensor_set(x, X.data(), 0, ggml_nbytes(x));
            for (int l = 0; l < 2*L; l++) ggml_backend_tensor_set(ids[l], choice[l].data(), 0, ggml_nbytes(ids[l]));
            auto t0 = std::chrono::steady_clock::now(); ggml_backend_graph_compute(be, g); secs[v] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            for (auto * t : res) { size_t o = out[v].size(); out[v].resize(o + ggml_nbytes(t)); ggml_backend_tensor_get(t, out[v].data() + o, 0, ggml_nbytes(t)); }
            ggml_backend_buffer_free(b); ggml_free(c);
        }
        all++; if (out[0] != out[1]) { bad++; }
    }
    printf("%ld of %ld graphs differ; %.2f s in RAM, %.2f s with slots\n", bad, all, secs[0], secs[1]);
    return bad != 0;
}
