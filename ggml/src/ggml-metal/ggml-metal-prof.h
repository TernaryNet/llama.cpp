#pragma once

// Time accounting of the Metal backend's graph compute, off unless GGML_METAL_PROFILE is set (read once):
//
//   GGML_METAL_PROFILE=1  per graph_compute call: the CPU time encoding each command buffer, its commit, the GPU start /
//                         end of each command buffer (GPUStartTime / GPUEndTime, kernelStartTime / kernelEndTime), the
//                         time the caller waits in synchronize, the copies in and out (set/get_tensor_async), the
//                         graph-optimize pass, and the host time between graph_compute calls; a summary on stderr when
//                         the backend is freed
//   GGML_METAL_PROFILE=2  also the encode time per node by op, and the encode time split by call (supports_op, memory
//                         ranges, fusion matching, pipeline lookup, buffer ids and the MTLComputeCommandEncoder calls)
//   GGML_METAL_PROFILE_OUT=FILE  one CSV line per graph_compute call
//   GGML_METAL_PROFILE_SKIP=N    graphs left out of the summary at the start (default 2: warm-up, pipeline compiles)
//
// All times are host time (mach_absolute_time), the time base of MTLCommandBuffer's GPUStartTime / GPUEndTime.

#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

enum ggml_metal_prof_cat {
    GGML_METAL_PROF_SUPPORTS_OP = 0, // ggml_metal_device_supports_op, called for every node
    GGML_METAL_PROF_MEM_RANGES,      // concurrency: memory range check / add / reset
    GGML_METAL_PROF_FUSION,          // fusion table matching (can_fuse)
    GGML_METAL_PROF_PIPELINE,        // ggml_metal_library_get_pipeline: lock + map lookup by name
    GGML_METAL_PROF_BUFFER_ID,       // ggml_metal_buffer_get_id
    GGML_METAL_PROF_SET_PIPELINE,    // setComputePipelineState
    GGML_METAL_PROF_SET_BYTES,       // setBytes (argument structs)
    GGML_METAL_PROF_SET_BUFFER,      // setBuffer
    GGML_METAL_PROF_SET_TGMEM,       // setThreadgroupMemoryLength
    GGML_METAL_PROF_DISPATCH,        // dispatchThreadgroups
    GGML_METAL_PROF_BARRIER,         // memoryBarrierWithScope
    GGML_METAL_PROF_ENCODER,         // compute encoder creation + endEncoding
    GGML_METAL_PROF_N,
};

extern int ggml_metal_prof_level;

void     ggml_metal_prof_global_init(void);
uint64_t ggml_metal_prof_now(void);
double   ggml_metal_prof_sec(uint64_t ticks);

// thread-local accumulators (level 2)
void ggml_metal_prof_add(int cat, uint64_t t0);
void ggml_metal_prof_op(int op, uint64_t t0, int n_fuse);

#define GGML_METAL_PROF_T0(lvl) const uint64_t gmp_t0_ = ggml_metal_prof_level >= (lvl) ? ggml_metal_prof_now() : 0
#define GGML_METAL_PROF_T1(cat) do { if (gmp_t0_) { ggml_metal_prof_add((cat), gmp_t0_); } } while (0)

typedef struct ggml_metal_prof * ggml_metal_prof_t;

ggml_metal_prof_t ggml_metal_prof_init(const char * name);
void              ggml_metal_prof_free(ggml_metal_prof_t p);

void ggml_metal_prof_graph_begin(ggml_metal_prof_t p, int n_nodes, int n_cb);
void ggml_metal_prof_graph_end  (ggml_metal_prof_t p);

// cb_idx: the command buffer's slot (0..n_cb-1 the extra ones, n_cb the main thread's)
void ggml_metal_prof_cb_begin (ggml_metal_prof_t p, int cb_idx, int n_nodes);
void ggml_metal_prof_cb_end   (ggml_metal_prof_t p, int cb_idx);
void ggml_metal_prof_cb_commit(ggml_metal_prof_t p, int cb_idx);
// the GPU times (seconds, host time base) of the current graph's command buffer cb_idx; 0 = not available
void ggml_metal_prof_cb_gpu(ggml_metal_prof_t p, int cb_idx, double gpu0, double gpu1, double k0, double k1);

// GGML_METAL_PROFILE=3 (every node in a command buffer of its own): the description of the next node's command
// buffer, in commit order; then its GPU start / end, in the same order (i = index since the last harvest)
void ggml_metal_prof_node_add(ggml_metal_prof_t p, const char * desc);
void ggml_metal_prof_node_gpu(ggml_metal_prof_t p, int i, double gpu0, double gpu1);
void ggml_metal_prof_node_done(ggml_metal_prof_t p);

// a synchronize call: [t0, t1]
void ggml_metal_prof_sync(ggml_metal_prof_t p, uint64_t t0, uint64_t t1);
// set_tensor_async (kind 0) / get_tensor_async (kind 1) / graph optimize (kind 2) / event or copy (kind 3), started at t0
void ggml_metal_prof_host(ggml_metal_prof_t p, int kind, uint64_t t0);

#ifdef __cplusplus
}
#endif
