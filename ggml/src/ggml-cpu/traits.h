#pragma once
#include "ggml-backend-impl.h"
#include "ggml-cpu-impl.h"
#include "ggml.h"

#ifdef __cplusplus
#    include <vector>
extern "C" {
#endif

// return true if op part of extra "accelerator"
bool ggml_cpu_extra_compute_forward(struct ggml_compute_params * params, struct ggml_tensor * op);
bool ggml_cpu_extra_work_size(int n_threads, const struct ggml_tensor * op, size_t * size);
// fork: whether the kernel of this MUL_MAT_ID, "accelerator" or plain, honours ggml_compute_params::keep_skipped
bool ggml_cpu_extra_keeps_skipped(const struct ggml_tensor * op);

struct ggml_cgraph;

// fork: a step of an "accelerator" that computes node node_n and nodes after it. The bytes of the work buffer it needs (0:
// there is no such step), and the step itself: the number of nodes after node_n that it has computed, 0 if none, and then
// not node_n either. forward computes one node
typedef void (*ggml_cpu_forward_t)(struct ggml_compute_params * params, struct ggml_tensor * op);
size_t ggml_cpu_extra_fused_size(int n_threads, const struct ggml_cgraph * cgraph, int node_n);
int    ggml_cpu_extra_fused_compute(struct ggml_compute_params * params, const struct ggml_cgraph * cgraph, int node_n, ggml_cpu_forward_t forward);

#ifdef __cplusplus
}

namespace ggml::cpu {
// register in tensor->extra
class tensor_traits {
  public:
    virtual ~tensor_traits();
    virtual bool work_size(int n_threads, const struct ggml_tensor * op, size_t & size)        = 0;
    virtual bool compute_forward(struct ggml_compute_params * params, struct ggml_tensor * op) = 0;
    // fork: whether its MUL_MAT_ID honours ggml_compute_params::keep_skipped
    virtual bool keeps_skipped() const { return false; }
    // fork: the step that begins with node node_n, a product with this weight (see ggml_cpu_extra_fused_compute)
    virtual size_t fused_size(int n_threads, const struct ggml_cgraph * cgraph, int node_n);
    virtual int    fused_compute(struct ggml_compute_params * params, const struct ggml_cgraph * cgraph, int node_n, ggml_cpu_forward_t forward);
};

class extra_buffer_type {
  public:
    virtual ~extra_buffer_type();
    virtual bool            supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) = 0;
    virtual tensor_traits * get_tensor_traits(const struct ggml_tensor * op)                   = 0;
};
}  // namespace ggml::cpu

// implemented in ggml-cpu.cpp.
std::vector<ggml_backend_buffer_type_t> & ggml_backend_cpu_get_extra_buffer_types();

#endif
