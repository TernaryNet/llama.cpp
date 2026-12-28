#pragma once

#include "common.cuh"

#include <array>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#if CUDART_VERSION >= 12000 || defined(GGML_USE_MUSA) || defined(GGML_USE_HGGC)
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        return cublasGetStatusString(err);
    }
#else
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        switch (err) {
            case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
            case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
            case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
            case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
            case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
            case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
            case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
            case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
            case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
            default: return "unknown error";
        }
    }
#endif // CUDART_VERSION >= 12000 || defined(GGML_USE_HGGC)

#define CUBLAS_CHECK(err) CUDA_CHECK_GEN(err, CUBLAS_STATUS_SUCCESS, cublas_get_error_str)

#ifdef GGML_USE_NCCL
#define NCCL_CHECK(err) CUDA_CHECK_GEN(err, ncclSuccess, ncclGetErrorString)
#endif // GGML_USE_NCCL

#if !defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_VMM)
static const char * cu_get_error_str(CUresult err) {
    const char * err_str;
    cuGetErrorString(err, &err_str);
    return err_str;
}
#define CU_CHECK(err) CUDA_CHECK_GEN(err, CUDA_SUCCESS, cu_get_error_str)
#endif

// Checks whether the tensor's base data pointer and higher-dimensional strides are byte-aligned to `alignment` bytes.
static bool ggml_cuda_is_aligned(const ggml_tensor * tensor, const size_t alignment) {
    GGML_ASSERT(tensor != nullptr);
    return (reinterpret_cast<uintptr_t>(tensor->data) % alignment) == 0 &&
           tensor->nb[1] % alignment == 0 &&
           tensor->nb[2] % alignment == 0 &&
           tensor->nb[3] % alignment == 0;
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

struct ggml_cuda_device_info {
    int device_count;           // number of (possibly virtual) devices exposed to the rest of ggml
    int physical_device_count;  // number of physical CUDA devices actually present
    int driver_version;         // can be older than CUDART_VERSION; 0 with HIP and MUSA
    int runtime_version;        // 0 with HIP and MUSA

    struct cuda_device_info {
        int     cc;                             // compute capability
        int     nsm;                            // number of streaming multiprocessors
        size_t  smpb;                           // max. shared memory per block
        size_t  smpbo;                          // max. shared memory per block (with opt-in)
        bool    integrated;                     // Device is integrated as opposed to discrete
        enum ggml_backend_dev_type type;        // GPU or IGPU, from cudaDeviceProp::integrated
        bool    vmm;                            // virtual memory support
        size_t  vmm_granularity;                // granularity of virtual memory
        size_t  total_vram;
        int     warp_size;                      // Number of threads in a dispatch
        bool    supports_cooperative_launch;    // whether cooperative launch is supported
        bool    prefer_fp32_acc;                // prefer BF16 inputs with FP32 accumulation for quantized cuBLAS
        int     physical_device;                // backing physical CUDA device for this (virtual) device
        int     physical_share_count;           // number of (virtual) devices sharing this device's physical GPU
        int     virtual_index;                  // index of this (virtual) device among those sharing its physical GPU
    };

    cuda_device_info devices[GGML_CUDA_MAX_DEVICES] = {};

    std::array<float, GGML_CUDA_MAX_DEVICES> default_tensor_split = {};
};

const ggml_cuda_device_info & ggml_cuda_info();

bool ggml_cuda_pool_debug_enabled();

struct ggml_cuda_pool {
    virtual ~ggml_cuda_pool() = default;

    virtual void * alloc(size_t size, size_t * actual_size) = 0;
    virtual void free(void * ptr, size_t size) = 0;
};

// fork: memory that a kernel reads or writes and that no node of the graph names, for the kernels of a captured CUDA graph that are
// ordered by their memory (GGML_CUDA_GRAPH_DEPS, ggml-cuda.cu)
void ggml_cuda_dep_note_scratch(const void * ptr, size_t size);

template<typename T>
struct ggml_cuda_pool_alloc {
    ggml_cuda_pool * pool = nullptr;
    T * ptr = nullptr;
    size_t actual_size = 0;

    ggml_cuda_pool_alloc() = default;

    explicit ggml_cuda_pool_alloc(ggml_cuda_pool & pool) : pool(&pool) {
    }

    ggml_cuda_pool_alloc(ggml_cuda_pool & pool, size_t size) : pool(&pool) {
        alloc(size);
    }

    ~ggml_cuda_pool_alloc() {
        if (ptr != nullptr) {
            pool->free(ptr, actual_size);
        }
    }

    // size is in number of elements
    T * alloc(size_t size) {
        GGML_ASSERT(pool != nullptr);
        GGML_ASSERT(ptr == nullptr);
        ptr = (T *) pool->alloc(size * sizeof(T), &this->actual_size);
        ggml_cuda_dep_note_scratch(ptr, this->actual_size);
        return ptr;
    }

    T * alloc(ggml_cuda_pool & pool, size_t size) {
        this->pool = &pool;
        return alloc(size);
    }

    T * get() {
        return ptr;
    }

    ggml_cuda_pool_alloc(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc(ggml_cuda_pool_alloc &&) = delete;
    ggml_cuda_pool_alloc& operator=(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc& operator=(ggml_cuda_pool_alloc &&) = delete;
};


// backend interface

struct ggml_tensor_extra_gpu {
    void * data_device[GGML_CUDA_MAX_DEVICES]; // 1 pointer for each device for split tensors
    cudaEvent_t events[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS]; // events for synchronizing multiple GPUs
};


#if (defined(GGML_CUDA_USE_GRAPHS) || defined(GGML_HIP_GRAPHS)) || defined(GGML_MUSA_GRAPHS)
#define USE_CUDA_GRAPH
#endif

// defined in graph.cuh
struct ggml_cuda_graph;
struct ggml_cuda_stream_context;

// defined in internal-ops.cuh
struct ggml_cuda_internal_async;

// [TAG_CONVERT_SCRATCH]
// A producer node can also write its output converted to another type, for the matmuls that read it (now: q8_1 rows of a fused RMS_NORM -> MUL for MMVQ).
// graph_optimize reserves the scratch with add_scratch. producer->extra points to the scratch, scratch->extra points back to the producer.
// The producer sets the op_params of the scratch when it writes converted rows. They are cleared at the end of the graph_compute call that wrote them: graph_optimize only sees the producer's split, so the scratch is freed after the last reader in that split and must not be read from a later split or evaluation.
enum ggml_cuda_convert_param {
    GGML_CUDA_CONVERT_PARAM_NROWS = 0, // rows written in the current graph_compute call, 0: none
    GGML_CUDA_CONVERT_PARAM_TYPE  = 1, // ggml_type of the rows
};

// the convert scratch of a producer, or nullptr; only the MUL of a fused RMS_NORM -> MUL has one
static inline ggml_tensor * ggml_cuda_convert_scratch(const ggml_tensor * producer) {
    if (producer->op != GGML_OP_MUL || producer->extra == nullptr) {
        return nullptr;
    }
    ggml_tensor * scratch = (ggml_tensor *) producer->extra;
    GGML_ASSERT(scratch->op == GGML_OP_NONE && scratch->type == GGML_TYPE_I8 && scratch->extra == producer && "extra of a MUL must be its convert scratch");
    return scratch;
}

// GGML_CUDA_NO_Q8_1_CACHE=1: every quantised matvec quantises its own src1, as before the cache
static inline bool ggml_cuda_q8_1_cache_enabled() {
    static const bool enabled = getenv("GGML_CUDA_NO_Q8_1_CACHE") == nullptr;
    return enabled;
}

// The q8_1 form of float activations within one graph compute. An entry is written by the kernel that produced the
// activation (see qwen4-hc.cuh) or by the first quantised matvec that read it; later matvecs of the same activation take
// it instead of quantising again. An entry dies when a node writes over the activation.
// A few slots only, the least recently used one is replaced. Slot memory is not freed before the context is, as a
// captured CUDA graph holds the pointers.
struct ggml_cuda_q8_1_cache {
    static constexpr int    n_slots  = 4;
    static constexpr size_t max_size = 4u << 20; // bytes of q8_1 per entry

    struct slot {
        const char * src  = nullptr; // the float activation, nullptr: free
        size_t       src_size = 0;
        int64_t      ne0   = 0;      // values per column
        int64_t      ncols = 0;
        bool         produced = false; // written by the kernel that produced src
        int          node = -1;      // graph node that added the entry
        uint64_t     used = 0;
        void *       q8 = nullptr;   // ncols columns of GGML_PAD(ne0, MATRIX_ROW_PADDING) values as block_q8_1
        size_t       capacity = 0;
    };

    // slots[0 .. n_slots) belong to the main stream, the rest to the side stream (side-stream.cuh): the two streams
    // launch at the same time, so one never writes a buffer that the other may read
    slot                slots[2 * n_slots];
    std::vector<void *> retired; // outgrown slot buffers
    uint64_t            clock = 0;
    int                 node  = -1; // graph node being computed
    bool                side  = false; // the node being computed runs on the side stream
    int                 side_fork = -1; // first node of the main stream that runs next to the side stream

    // a region starts at this node: what the side stream wrote earlier is dropped, its buffers are written again
    void side_begin(const int fork_node) {
        for (int i = n_slots; i < 2 * n_slots; ++i) {
            slots[i].src = nullptr;
        }
        side      = false;
        side_fork = fork_node;
    }

    static size_t q8_size(int64_t ne0, int64_t ncols) {
        return (size_t) (ncols * GGML_PAD(ne0, MATRIX_ROW_PADDING) / QK8_1) * sizeof(block_q8_1);
    }

    void reset() {
        for (slot & s : slots) {
            s.src = nullptr;
        }
        node      = -1;
        side      = false;
        side_fork = -1;
    }

    void * find(const void * src, int64_t ne0, int64_t ncols) {
        for (int i = 0; i < 2 * n_slots; ++i) {
            slot & s = slots[i];
            if (s.src == src && s.ne0 == ne0 && s.ncols == ncols) {
                if (side && i < n_slots && s.node >= side_fork) {
                    // written by the main stream while the side stream runs
                    continue;
                }
                s.used = ++clock;
                ggml_cuda_dep_note_scratch(s.q8, s.capacity);
                return s.q8;
            }
        }
        return nullptr;
    }

    // the buffer for the q8_1 form of src, which the caller fills; nullptr if it is too large to keep
    void * add(const void * src, size_t src_size, int64_t ne0, int64_t ncols, bool produced) {
        const size_t size = q8_size(ne0, ncols);
        if (size == 0 || size > max_size) {
            return nullptr;
        }
        slot * const own     = slots + (side ? n_slots : 0);
        slot * const own_end = own + n_slots;
        slot * best = nullptr;
        for (slot * s = own; s != own_end; ++s) {
            if (s->src == src) {
                best = s;
                break;
            }
        }
        if (best == nullptr) {
            // a free slot, one that is large enough if there is one, else the least recently used entry
            for (slot * s = own; s != own_end; ++s) {
                if (s->src == nullptr && (best == nullptr || (best->capacity < size && s->capacity >= size))) {
                    best = s;
                }
            }
        }
        if (best == nullptr) {
            best = own;
            for (slot * s = own; s != own_end; ++s) {
                if (s->used < best->used) {
                    best = s;
                }
            }
        }
        // the other stream's entry for the same activation, if any, would be found first
        for (slot & s : slots) {
            if (&s != best && s.src == src) {
                s.src = nullptr;
            }
        }
        if (best->capacity < size) {
            if (best->q8 != nullptr) {
                retired.push_back(best->q8);
            }
            best->capacity = GGML_PAD(size, (size_t) 65536);
            CUDA_CHECK(cudaMalloc(&best->q8, best->capacity));
        }
        best->src      = (const char *) src;
        best->src_size = src_size;
        best->ne0      = ne0;
        best->ncols    = ncols;
        best->produced = produced;
        best->node     = node;
        best->used     = ++clock;
        ggml_cuda_dep_note_scratch(best->q8, best->capacity);
        return best->q8;
    }

    void drop(const void * src) {
        for (slot & s : slots) {
            if (s.src == src) {
                s.src = nullptr;
            }
        }
    }

    // a node wrote [data, data + size). Entries that the node itself produced describe what it wrote and stay.
    void invalidate(const void * data, size_t size) {
        const char * d0 = (const char *) data;
        for (slot & s : slots) {
            if (s.src != nullptr && !(s.produced && s.node == node) && d0 < s.src + s.src_size && s.src < d0 + size) {
                s.src = nullptr;
            }
        }
    }

    ~ggml_cuda_q8_1_cache() {
        for (slot & s : slots) {
            if (s.q8 != nullptr) {
                CUDA_CHECK(cudaFree(s.q8));
            }
        }
        for (void * p : retired) {
            CUDA_CHECK(cudaFree(p));
        }
    }
};

// A weighted sum of routed experts that the kernel of a later node makes (fusion.cu): nothing was launched at its own
// nodes. tail_idx: the node where that kernel starts, -1 if there is none.
struct ggml_cuda_deferred_reduction {
    int                 tail_idx     = -1;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
};

// The conv of a linear attention layer in the replay form of a recurrent rollback (fusion.cu): one kernel at the CONT
// node i_cont for the nodes up to last; the CONCAT node i_cc and the nodes up to the CPY i_cpy launch nothing.
// i_cc: -1 if there is none.
struct ggml_cuda_conv_replay_plan {
    int                 i_cc     = -1;
    int                 i_cpy    = -1;
    int                 i_cont   = -1;
    int                 last     = -1;
    const ggml_tensor * hist     = nullptr;
    const ggml_tensor * win_cols = nullptr;
    const ggml_tensor * xin      = nullptr;
    const ggml_tensor * w        = nullptr;
    ggml_tensor *       hist_dst = nullptr;
    ggml_tensor *       out      = nullptr;
    int                 n_norm   = 0;
    const ggml_tensor * norm_rms[2]   = { nullptr, nullptr };
    ggml_tensor *       norm_scale[2] = { nullptr, nullptr };
};

// ggml_cuda_try_fuse: the node launches nothing, the nodes after it are not skipped
#define GGML_CUDA_FUSE_SKIP_NODE (-1)

struct ggml_backend_cuda_context {
    int device;
    ggml_cuda_q8_1_cache q8_1_cache;

    ggml_cuda_deferred_reduction deferred_reduction;
    ggml_cuda_conv_replay_plan   conv_replay;
    // the node count of the graph in evaluation, also while the matchers see a part of it
    int n_nodes_all = 0;
    std::string name;
    cudaEvent_t copy_event = nullptr;

    cudaStream_t streams[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    cublasHandle_t cublas_handles[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    void * cublas_workspaces[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    size_t cublas_workspace_sizes[GGML_CUDA_MAX_DEVICES] = {};
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handles[GGML_CUDA_MAX_DEVICES] = {};
#endif

    int curr_stream_no = 0;

    // side stream (side-stream.cuh): its number, and the events at the start and the end of a region
    static constexpr int side_stream_no = GGML_CUDA_MAX_STREAMS - 1;
    cudaEvent_t side_fork_event = nullptr;
    cudaEvent_t side_join_event = nullptr;
    // the walk is in a region: a side node may get memory whose last reader is a main node of the region that no alloc dep
    // covers (the convert scratch), so nothing writes or reads that there
    bool side_region_open = false;

    // whether the current stream runs its nodes in graph order (the streams of a concurrent event do not)
    bool stream_in_order() const { return curr_stream_no == 0 || curr_stream_no == side_stream_no; }

    // [TAG_CONVERT_SCRATCH] convert scratches written in the current graph_compute call
    std::vector<ggml_tensor *> convert_written;

    // at the producer: nrows rows of type were written to the scratch
    void convert_scratch_set(ggml_tensor * scratch, const int64_t nrows, const ggml_type type) {
        GGML_ASSERT(nrows > 0 && nrows <= INT32_MAX);
        ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_NROWS, (int32_t) nrows);
        ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_TYPE,  (int32_t) type);
        convert_written.push_back(scratch);
    }

    // at the end of graph_compute: the rows are not valid outside the call that wrote them
    void convert_scratch_clear() {
        for (ggml_tensor * scratch : convert_written) {
            memset(scratch->op_params, 0, sizeof(scratch->op_params));
        }
        convert_written.clear();
    }

#ifdef USE_CUDA_GRAPH
    // Map from first_node_ptr to cuda_graph - allows multiple graphs per context
    // when the computation is split across CPU/GPU (e.g., with --n-cpu-moe)
    std::unordered_map<const void *, std::unique_ptr<ggml_cuda_graph>> cuda_graphs;

    int64_t next_graph_eviction_time = 0;
    int64_t last_graph_use_time = 0;

    // defined in ggml-cuda.cu, which includes graph.cuh
    ggml_cuda_graph * cuda_graph(const void * first_node_ptr, int64_t time_now = ggml_time_us());

    // Check if any CUDA graph is enabled for this context (used by kernels that need to know
    // if graphs are in use without having access to the specific graph key)
    bool any_cuda_graph_enabled() const;

    // Check if any CUDA graph has an instance for this context
    bool any_cuda_graph_has_instance() const;
#endif // USE_CUDA_GRAPH

    explicit ggml_backend_cuda_context(int device);

    std::unique_ptr<ggml_cuda_stream_context> concurrent_stream_context;
    std::unique_ptr<ggml_cuda_internal_async> internal_async;

    ~ggml_backend_cuda_context();

    cudaStream_t stream(int device, int stream) {
        if (streams[device][stream] == nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaStreamCreateWithFlags(&streams[device][stream], cudaStreamNonBlocking));
        }
        return streams[device][stream];
    }

    cudaStream_t stream() { return stream(device, curr_stream_no); }

    ggml_cuda_stream_context & stream_context() { return *concurrent_stream_context; }

    // GGML_CUDA_NO_TF32: F32 products in F32 (cuBLAS without TF32 tensor ops, no F32 MMA kernel), for checks held to F32
    static bool no_tf32() {
        static const bool v = getenv("GGML_CUDA_NO_TF32") != nullptr;
        return v;
    }

#if !defined(GGML_USE_HIP)
    // (HIP has no math mode: its cublasSetMathMode takes the argument unread)
    static auto cublas_math_mode() {
        return no_tf32() ? CUBLAS_DEFAULT_MATH : CUBLAS_TF32_TENSOR_OP_MATH;
    }
#endif

    cublasHandle_t cublas_handle() {
        if (cublas_handles[device][curr_stream_no] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasCreate(&cublas_handles[device][curr_stream_no]));
            CUBLAS_CHECK(cublasSetMathMode(cublas_handles[device][curr_stream_no], cublas_math_mode()));
            CUBLAS_CHECK(cublasSetStream(cublas_handles[device][curr_stream_no], stream()));
#if (defined(GGML_USE_HIP) && HIP_VERSION >= 70000000) || (!defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC) && (CUBLAS_VER_MAJOR > 11 || (CUBLAS_VER_MAJOR == 11 && CUBLAS_VER_MINOR >= 2)))
            if (cublas_workspace_sizes[device] == 0) {
#if defined(GGML_USE_HIP)
                cublas_workspace_sizes[device] = 32 * 1024 * 1024;
#else
                const int cc = ggml_cuda_info().devices[device].cc;
                cublas_workspace_sizes[device] = (cc >= GGML_CUDA_CC_HOPPER) ? 32 * 1024 * 1024 : 4 * 1024 * 1024;
#endif
            }
            CUDA_CHECK(cudaMalloc(&cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
            CUBLAS_CHECK(cublasSetWorkspace(cublas_handles[device][curr_stream_no], cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
#endif
        }
        ggml_cuda_dep_note_scratch(cublas_workspaces[device][curr_stream_no] ? cublas_workspaces[device][curr_stream_no] :
                (const void *) &cublas_handles[device][curr_stream_no], cublas_workspaces[device][curr_stream_no] ? cublas_workspace_sizes[device] : 1);
        return cublas_handles[device][curr_stream_no];
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    // fork: the kernels are ordered by their memory: what reads memory later than its node says stays off
    bool deps_active = false;

    cublasLtHandle_t cublaslt_handle() {
        if (cublaslt_handles[device] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasLtCreate(&cublaslt_handles[device]));
        }
        ggml_cuda_dep_note_scratch(&cublaslt_handles[device], 1);
        return cublaslt_handles[device];
    }
#endif

    // pool
    std::unique_ptr<ggml_cuda_pool> pools[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS];

    static std::unique_ptr<ggml_cuda_pool> new_pool_for_device(ggml_backend_cuda_context & ctx, int device, int stream_no);

    ggml_cuda_pool & pool(int device) {
        if (pools[device][curr_stream_no] == nullptr) {
            pools[device][curr_stream_no] = new_pool_for_device(*this, device, curr_stream_no);
        }
        return *pools[device][curr_stream_no];
    }

    ggml_cuda_pool & pool() {
        return pool(device);
    }
};
