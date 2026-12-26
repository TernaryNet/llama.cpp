// fa.cpp: FLASH_ATTN_EXT alone in the shapes of a text model (K and V in F16 with a causal mask) and of a vision encoder (no mask): microseconds, the least of the runs, and a hash of the output
//   fa <threads> [milliseconds a case (150)]
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct shape { const char * name; int64_t D, H, HK, N, KV; ggml_type t; bool mask; };
int main(int argc, char ** argv) {
    const int nth = argc > 1 ? atoi(argv[1]) : 1; const double ms = argc > 2 ? atof(argv[2]) : 150;
    const shape S[] = {
        { "text,1,2048",    128, 16, 8,   1, 2048, GGML_TYPE_F16, true  }, { "text,16,2048", 128, 16, 8,  16, 2048, GGML_TYPE_F16, true }, { "text,512,2048", 128, 16, 8, 512, 2048, GGML_TYPE_F16, true },
        { "text,512,512",   128, 16, 8, 512,  512, GGML_TYPE_F16, true  }, { "f32,1,2048",   128, 16, 8,   1, 2048, GGML_TYPE_F32, true }, { "f32,512,2048",  128, 16, 8, 512, 2048, GGML_TYPE_F32, true },
        { "vision,1024",     72, 16, 16, 1024, 1024, GGML_TYPE_F16, false }, { "wide,64,1024", 256, 8, 8, 64, 1024, GGML_TYPE_F16, true },
    };
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be, nth);
    ggml_threadpool_params tp = ggml_threadpool_params_default(nth);
    ggml_backend_cpu_set_threadpool(be, ggml_threadpool_new(&tp));
    for (const shape & s : S) {
        ggml_init_params ip = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * c = ggml_init(ip);
        ggml_tensor * q = ggml_new_tensor_3d(c, GGML_TYPE_F32, s.D, s.N, s.H), * k = ggml_new_tensor_3d(c, s.t, s.D, s.KV, s.HK), * v = ggml_new_tensor_3d(c, s.t, s.D, s.KV, s.HK);
        ggml_tensor * m = s.mask ? ggml_new_tensor_4d(c, GGML_TYPE_F16, s.KV, s.N, 1, 1) : nullptr;
        ggml_tensor * o = ggml_flash_attn_ext(c, q, k, v, m, 1.0f/sqrtf((float) s.D), 0.0f, 0.0f);
        ggml_prec_set_acc(o, GGML_PREC_F32);
        ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, o);
        ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(c, be);
        uint32_t r = 7;
        for (ggml_tensor * t : { q, k, v }) {
            std::vector<float> f(ggml_nelements(t)); for (auto & a : f) { r = r*1664525u + 1013904223u; a = ((int32_t) r)*4.6566e-10f; }
            if (t->type == GGML_TYPE_F16) { ggml_fp32_to_fp16_row(f.data(), (ggml_fp16_t *) t->data, f.size()); } else { memcpy(t->data, f.data(), f.size()*4); }
        }
        if (m) { for (int64_t i = 0; i < s.N; i++) { for (int64_t j = 0; j < s.KV; j++) { ((ggml_fp16_t *) m->data)[i*s.KV + j] = ggml_fp32_to_fp16(j <= s.KV - s.N + i ? 0.0f : -INFINITY); } } }
        double best = 1e9, end = now() + ms*1e-3; int n = 0;
        while (n < 3 || now() < end) { const double t = now(); ggml_backend_graph_compute(be, g); best = std::min(best, now() - t); n++; }
        uint64_t h = 1469598103934665603ull; const uint32_t * p = (const uint32_t *) o->data;
        for (int64_t i = 0; i < ggml_nelements(o); i++) { h = (h ^ p[i])*1099511628211ull; }
        printf("RESULT %-14s thr=%d us=%.1f hash=%016llx\n", s.name, nth, 1e6*best, (unsigned long long) h);
        ggml_backend_buffer_free(b); ggml_free(c);
    }
}
