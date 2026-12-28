#pragma once

#include "common-context.cuh"

#include <array>
#include <utility>
#include <vector>

// Side stream: two chains of kernels of one graph that do not read each other's results (in a mixture-of-experts
// layer the shared expert and the routed experts, in an attention layer the indexer and the q / k / v preparation)
// are launched on two CUDA streams, so that in the captured CUDA graph they are two branches the GPU runs side by
// side. A decode step is a long series of small kernels and its time is the number of kernels in series.
//
// A region is three node indices: the nodes [m0, s0) stay on the main stream, the nodes [s0, s1) go to the side
// stream, which waits for everything before m0, and the main stream waits for the side stream before node s1.

struct ggml_cuda_side_region {
    int m0;
    int s0;
    int s1;
};

bool ggml_cuda_side_stream_enabled();

// The regions of a graph, without overlap and in node order.
// group_len: per node, the number of nodes that the kernel launched at this node covers (0: no kernel is launched at
// it); nullptr or of another size: every computed node is a kernel of its own.
// within: if not null, regions are only looked for inside these regions ([m0, s1) of each).
std::vector<ggml_cuda_side_region> ggml_cuda_side_plan(
    const ggml_cgraph * cgraph, const std::vector<int> * group_len, const std::vector<ggml_cuda_side_region> * within);

// False if a side node of the region writes memory that a main node of it reads or writes, or reads memory that one
// writes (the allocator handed a freed range to the other chain, or the two meet in a cache tensor).
bool ggml_cuda_side_region_is_valid(const ggml_cgraph * cgraph, const ggml_cuda_side_region & r);

// What a kernel that reads src may read later than the node of src says (nullptr: nothing): the sources of a GET_ROWS,
// which the fused conv of a replayed window reads at its own node. A region counts them as read by its main nodes.
std::array<const ggml_tensor *, 2> ggml_cuda_side_late_reads(const ggml_tensor * src);

// A value that changes when the shape of the graph does (node count and a sample of the node ops and sizes).
uint64_t ggml_cuda_side_signature(const ggml_cgraph * cgraph);

// Total size of the results of the nodes of a region, in bytes.
size_t ggml_cuda_side_region_nbytes(const ggml_cgraph * cgraph, const ggml_cuda_side_region & r);
