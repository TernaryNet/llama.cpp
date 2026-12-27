#pragma once

#include "traits.h"
#include "ggml.h"

#include <memory>

// GGML internal header

// fork: CPU_REPACK for T3_1, T3_2, T3_3, T3_4, T3_7, U9_1, U9_2, U27_1, U81_1, U27_2, P5_1, P5_2 and P5_4, for Q5_0 and, on x86
// with vpdpbusd, for Q8_0 (16-row groups; AVX-512 BW + VNNI, AVX2 + FMA + F16C, or aarch64 with dotprod builds). The traits of a
// tensor of one of these types that the layout fits (ne[0] % 128 == 0, or a Q5_0 or Q8_0 that grows by at most a quarter when its
// rows are filled up to that; ne[1] % 16 == 0, a view only with the weight's row stride, from a group of 16 rows), or nullptr.
const ggml::cpu::tensor_traits * ggml_repack_fork_get_traits(const struct ggml_tensor * cur);

// fork: the bytes a tensor needs in CPU_REPACK: ggml_nbytes, except a U27_1 that the layout fits (in two dimensions, or
// a stack of matrices of whole groups), which is repacked into U27_2's groups (82 bytes a block instead of 80; about 3
// times faster to decode), and P5_4 and T3_7, which are repacked as P5_2 and T3_3 (42 and 30 bytes a 128 weights
// instead of 41.6 and 29.6)
size_t ggml_repack_fork_alloc_size(const struct ggml_tensor * t);

// fork: whether this MUL_MAT has a stack of matrices of one of these types as its weight (three dimensions: a weight in
// groups, matrix i of b against matrix i / (b's matrices / the weight's) of it), which the forward path here takes
// matrix by matrix. The stack's traits are still ggml_repack_fork_get_traits'.
bool ggml_repack_fork_mul_mat_stack(const struct ggml_tensor * op);

namespace ggml::cpu::experts { struct stack; }

// fork: whether the kernels take the experts of this weight one by one (CPU_EXPERTS, expert-memory.h), and an object of the traits for it,
// with what the memory has to know of it
bool ggml_repack_fork_takes_experts(const struct ggml_tensor * w);
std::unique_ptr<ggml::cpu::tensor_traits> ggml_repack_fork_new_experts(const struct ggml_tensor * w, ggml::cpu::experts::stack ** st);
