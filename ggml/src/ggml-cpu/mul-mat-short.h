#pragma once

// GGML CPU internal header

#include "ggml.h"

struct ggml_compute_params;

#ifdef __cplusplus
extern "C" {
#endif

// fork: MUL_MAT of an F32 matrix with short rows by many columns, for nodes with GGML_HINT_SRC0_SHORT_ROWS. In a dot product of 16
// values most of the time goes to the sum over the vector at its end. Here the rows are turned to columns first, and many of them run
// side by side. The products of a row are added up in their order, one multiply-add each (fused where the build has the instruction),
// starting from zero: an output does not depend on the other rows and columns. The kernels that a product without the hint takes
// (mul-mat-float.cpp, llamafile/sgemm.cpp, the dot product) add in other orders.
//
// Every thread calls this. It returns false, for all of them, if the product is not of this kind.
bool ggml_compute_forward_mul_mat_short(const struct ggml_compute_params * params, struct ggml_tensor * dst);

// the work memory for it; 0: not of this kind
size_t ggml_compute_forward_mul_mat_short_work_size(const struct ggml_tensor * dst, int n_tasks);

#ifdef __cplusplus
}
#endif
