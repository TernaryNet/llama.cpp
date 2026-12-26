#pragma once

#include "traits.h"
#include "ggml.h"

// GGML internal header

// fork: CPU_REPACK for T3_2, T3_3, T3_4, U9_2, U27_1, U81_1 and P5_1 (16-row groups; AVX-512 BW + VNNI, AVX2 + FMA + F16C, or
// aarch64 with dotprod builds). The traits of a tensor of one of these types that the layout fits (ne[0] % 128 == 0,
// ne[1] % 16 == 0, a view only with the weight's row stride, from a group of 16 rows), or nullptr.
const ggml::cpu::tensor_traits * ggml_repack_fork_get_traits(const struct ggml_tensor * cur);

// fork: the bytes a tensor needs in CPU_REPACK: ggml_nbytes, except a U27_1 that the layout fits (in two dimensions, or
// a stack of matrices of whole groups), which is repacked into groups of 5-bit codes (82 bytes a block instead of 80;
// about 3 times faster to decode)
size_t ggml_repack_fork_alloc_size(const struct ggml_tensor * t);

// fork: whether this MUL_MAT has a stack of matrices of one of these types as its weight (three dimensions: a weight in
// groups, matrix i of b against matrix i / (b's matrices / the weight's) of it), which the forward path here takes
// matrix by matrix. The stack's traits are still ggml_repack_fork_get_traits'.
bool ggml_repack_fork_mul_mat_stack(const struct ggml_tensor * op);

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif
#if defined(__linux__) || (defined(__APPLE__) && TARGET_OS_OSX)
#define GGML_EXPERTS_TIER // the experiment of experts-tier.h can be switched on here
#endif

// an experiment (experts-tier.h): the open file and the place in it of a tensor whose experts are not loaded, and the bytes of the
// rows that are packed together; false for all others
bool ggml_repack_fork_experts_place(const struct ggml_tensor * t, int * fd, uint64_t * offs, size_t * group);

// a part of its data, from one such group of rows to another, out of the memory for experts and as it is in the file. false: not all
// of these experts are there. dst == NULL: only the question. Not while the processor computes with experts
bool ggml_repack_fork_experts_read(const struct ggml_tensor * t, size_t offs, size_t size, void * dst);
