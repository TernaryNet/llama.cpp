// nodes <threads>: a graph of 2800 nodes of 1024 floats, as many as a generated token of T-Qwen4 has: the time of a node, most of it the threads' waiting for each other,
// and whether the result is that of one thread
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static double now() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char ** argv) {
    const int N = 2800, R = 300;
    ggml_init_params ip = { (size_t) (N + 16)*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(N + 16, false), nullptr, true };
    ggml_context * c = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, 64, 16), * y = x;
    for (int i = 0; i < N; i++) {
        y = i % 2 ? ggml_add(c, y, x) : ggml_mul(c, y, x);
    }
    ggml_cgraph * gf = ggml_new_graph_custom(c, N + 16, false);
    ggml_build_forward_expand(gf, y);

    std::vector<float> one;
    for (int nth : { 1, argc > 1 ? atoi(argv[1]) : 4 }) {
        ggml_backend_t be = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(be, nth);
        ggml_threadpool_params tp = ggml_threadpool_params_default(nth);
        ggml_threadpool_t pool = ggml_threadpool_new(&tp);
        ggml_backend_cpu_set_threadpool(be, pool);
        ggml_backend_buffer_t b = nth == 1 ? ggml_backend_alloc_ctx_tensors(c, be) : nullptr;
        if (b) {
            for (int64_t i = 0; i < ggml_nelements(x); i++) {
                ((float *) x->data)[i] = (float) (i*7919 % 1024)/1024.0f - 0.5f;
            }
        }
        std::vector<double> t;
        int bad = 0;
        for (int r = 0; r < R; r++) {
            const double a = now();
            ggml_backend_graph_compute(be, gf);
            t.push_back((now() - a)/N);
            if (one.empty()) {
                one.assign((const float *) y->data, (const float *) y->data + ggml_nelements(y));
            }
            bad += memcmp(one.data(), y->data, one.size()*sizeof(float)) != 0;
        }
        std::sort(t.begin(), t.end());
        if (nth > 1) {
            printf("%d threads: %.3f us a node (quarters %.3f %.3f), %d of %d results are not those of one thread\n", nth, t[R/2], t[R/4], t[3*R/4], bad, R);
        }
        ggml_backend_free(be);
        ggml_threadpool_free(pool);
    }
    return 0;
}
