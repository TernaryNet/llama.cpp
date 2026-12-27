#pragma once

#include "common-context.cuh"

// GGML_OP_SHORT_CONV: Inkling's convolve() (concat with the past, SSM_CONV, the dynamic taps, the residual add and
// scale, the optional layer residual, and the new conv state) in one kernel, bit for bit with the CUDA node chain it
// replaces. See short-conv.cu. (The ggml_cuda_op_short_conv of inkling2.cuh is the fusion of such a chain.)
// state_store: optional, the CPY that follows the op and stores its new state in the conv-state cache (its src[0] the
// state part of dst, its own data the cache rows [(n_conv - 1)*C, n_seqs], any row stride); the kernel then writes the
// state there too, and the CPY need not run (the fusion in fusion.cu)
void ggml_cuda_op_short_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * state_store = nullptr);

// whether state_store is such a CPY of dst's new state. Its rows may be the past that the op reads, if they are exactly
// that (a graph may read the state from its cell); they may not overlap it in another way
bool ggml_cuda_short_conv_state_store_matches(const ggml_tensor * dst, const ggml_tensor * state_store);

// The rollback snapshots of the conv state (graphs with n_rs_seq > 0, i.e. a draft model): the builder joins past and
// x along time (CONCAT) and stores Kw overlapping windows of the join into the rollback slots of the conv-state cache
// (SET_ROWS with the slot order as indices). When those two nodes directly follow the op, the kernel writes the windows
// itself from the columns it already reads, and neither node need run (the fusion in fusion.cu).
// whether concat and set_rows are that pair for the op dst, and the slots are apart from the past; xc is the tensor the join
// reads x from: the op's x itself, or the contiguous copy of a strided x (a CONT of x between the op and the join, which
// then need not run either)
bool ggml_cuda_short_conv_snapshots_match(const ggml_tensor * dst, const ggml_tensor * xc, const ggml_tensor * concat,
        const ggml_tensor * set_rows);
void ggml_cuda_op_short_conv_snapshots(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * set_rows);

bool ggml_cuda_short_conv_supported(const ggml_tensor * op);
