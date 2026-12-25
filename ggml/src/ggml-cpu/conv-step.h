#pragma once

// GGML CPU internal header

#include "ggml.h"

struct ggml_cgraph;
struct ggml_compute_params;

#ifdef __cplusplus
extern "C" {
#endif

// fork: the causal convolution over the tokens of a recurrent layer in one step. In a graph it is
//
//     cat = CONCAT(state, TRANSPOSE(x))   {taps - 1 + tokens, channels, sequences}
//     CPY(the last taps - 1 columns of cat to the state of the next batch)
//     sum = SSM_CONV(cat, w)              {channels, tokens, sequences}
//     y   = SILU(sum)                     (or the SILU of a RESHAPE of it)
//
// The input is turned to lie by channels, the sums run along its tokens, and the output lies by tokens again: two
// transpositions of a whole batch, and every value goes through the memory four times. In one step the CONCAT writes no more
// than the first and the last taps - 1 columns of cat. In the place of SSM_CONV, and of the SILU after it, x is read by
// tokens, as it lies there, and y is written once. The sums are those of SSM_CONV, in the order of the taps, and the bits of
// the output are the same. If the graph's allocator has put y on a part of x, the tokens are computed in chunks, in an order in
// which no input is overwritten before it is read.
//
// Every thread calls this for a CONCAT and for an SSM_CONV, with the graph's nodes before and after it in place. It returns
// how many nodes from node_n on are done: 1 for the CONCAT, for SSM_CONV 1 or those up to its SILU, and 0 if the node is no
// part of such a step (it is computed as usual then). Whether nodes form a step is seen from the graph alone, so both calls
// come to the same answer.
int ggml_compute_forward_conv_step(const struct ggml_compute_params * params, const struct ggml_cgraph * cgraph, int node_n);

#ifdef __cplusplus
}
#endif
