#include "traits.h"

#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "ggml-impl.h"

namespace ggml::cpu {
tensor_traits::~tensor_traits() {}

// fork
size_t tensor_traits::fused_size(int /*n_threads*/, const struct ggml_cgraph * /*cgraph*/, int /*node_n*/) {
    return 0;
}

int tensor_traits::fused_compute(struct ggml_compute_params * /*params*/, const struct ggml_cgraph * /*cgraph*/, int /*node_n*/, ggml_cpu_forward_t /*forward*/) {
    return 0;
}

extra_buffer_type::~extra_buffer_type() {}
}  // namespace ggml::cpu

bool ggml_cpu_extra_compute_forward(struct ggml_compute_params * params, struct ggml_tensor * op) {
    for (auto extra : ggml_backend_cpu_get_extra_buffer_types()) {
        if (extra && extra->context) {
            auto buf_extra     = (ggml::cpu::extra_buffer_type *) extra->context;
            auto tensor_traits = buf_extra->get_tensor_traits(op);
            if (tensor_traits && tensor_traits->compute_forward(params, op)) {
                return true;
            }
        }
    }
    return false;
}

bool ggml_cpu_extra_work_size(int n_threads, const struct ggml_tensor * op, size_t * size) {
    for (auto extra : ggml_backend_cpu_get_extra_buffer_types()) {
        if (extra && extra->context) {
            auto buf_extra     = (ggml::cpu::extra_buffer_type *) extra->context;
            auto tensor_traits = buf_extra->get_tensor_traits(op);
            if (tensor_traits && tensor_traits->work_size(n_threads, op, *size)) {
                return true;
            }
        }
    }
    return false;
}

// fork: the traits of the node's weight
static ggml::cpu::tensor_traits * ggml_cpu_extra_traits(const struct ggml_tensor * op) {
    for (auto extra : ggml_backend_cpu_get_extra_buffer_types()) {
        if (extra && extra->context) {
            auto buf_extra     = (ggml::cpu::extra_buffer_type *) extra->context;
            auto tensor_traits = buf_extra->get_tensor_traits(op);
            if (tensor_traits) {
                return tensor_traits;
            }
        }
    }
    return nullptr;
}

bool ggml_cpu_extra_keeps_skipped(const struct ggml_tensor * op) {
    auto tensor_traits = ggml_cpu_extra_traits(op);
    return !tensor_traits || tensor_traits->keeps_skipped();
}

size_t ggml_cpu_extra_fused_size(int n_threads, const struct ggml_cgraph * cgraph, int node_n) {
    auto tensor_traits = ggml_cpu_extra_traits(cgraph->nodes[node_n]);
    return tensor_traits ? tensor_traits->fused_size(n_threads, cgraph, node_n) : 0;
}

int ggml_cpu_extra_fused_compute(struct ggml_compute_params * params, const struct ggml_cgraph * cgraph, int node_n, ggml_cpu_forward_t forward) {
    auto tensor_traits = ggml_cpu_extra_traits(cgraph->nodes[node_n]);
    return tensor_traits ? tensor_traits->fused_compute(params, cgraph, node_n, forward) : 0;
}
