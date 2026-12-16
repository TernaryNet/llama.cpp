#pragma once

#include "traits.h"
#include "ggml.h"

// GGML internal header

// fork: CPU_REPACK for T3_2, T3_3 and U27_1 (16-row groups; AVX-512 BW + VNNI, or AVX2 + FMA + F16C builds). The traits of a tensor of
// one of these types that the layout fits (ne[0] % 128 == 0, ne[1] % 16 == 0), or nullptr.
const ggml::cpu::tensor_traits * ggml_repack_fork_get_traits(const struct ggml_tensor * cur);
