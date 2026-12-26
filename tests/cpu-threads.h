// fork: the number of threads for a test of the CPU backend
#pragma once

#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <thread>

// In a build without OpenMP a thread that waits for the others keeps its processor. With more threads than processors the one that it
// waits for then runs only when a time slice ends, and a test takes minutes or hours instead of seconds. So there a test uses no more
// threads than the machine has, but for a case or two that are there for it
static inline int limit_threads(int n) {
    static const int most = [] {
        ggml_backend_reg_t reg = ggml_backend_cpu_reg();
        auto * features = (ggml_backend_get_features_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_features");
        for (ggml_backend_feature * f = features ? features(reg) : nullptr; f && f->name; f++) {
            if (strcmp(f->name, "OPENMP") == 0) {
                return std::numeric_limits<int>::max();
            }
        }
        return std::max(1, (int) std::thread::hardware_concurrency());
    }();
    return std::min(n, most);
}
