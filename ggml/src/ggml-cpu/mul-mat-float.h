#pragma once

#include "ggml-cpu-impl.h"
#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

// MUL_MAT with float weights and two or more columns (on x86 also with one), for every layout of the columns and for
// stacks of matrices.
// Returns false, on every thread, for a product that is not its own; else the whole node is computed (without the scale
// of src[2]).
bool ggml_compute_forward_mul_mat_float(const struct ggml_compute_params * params, struct ggml_tensor * dst);

#ifdef __cplusplus
}
#endif
