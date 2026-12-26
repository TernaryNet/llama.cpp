#pragma once

#include "traits.h"
#include "ggml.h"

// GGML internal header

// fork: CPU_REPACK for T3_2, T3_4, U9_2 and U27_1 (16-row groups, AVX-512 BW + VNNI builds). The traits of a tensor of
// one of these types that the layout fits (ne[0] % 128 == 0, ne[1] % 16 == 0), or nullptr.
const ggml::cpu::tensor_traits * ggml_repack_fork_get_traits(const struct ggml_tensor * cur);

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
