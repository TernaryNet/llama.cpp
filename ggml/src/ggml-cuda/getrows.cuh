#include "common-context.cuh"

#define CUDA_GET_ROWS_BLOCK_SIZE 256
#define CUDA_GET_ROWS_BACK_BLOCK_SIZE 256

void get_rows_cuda(
        const void * src0_d, ggml_type src0_type, const int32_t * src1_d, void * dst_d, ggml_type dst_type,
        int64_t ne00, size_t nb01, size_t nb02, size_t nb03,
        int64_t ne10, int64_t ne11, int64_t ne12, size_t nb10, size_t nb11, size_t nb12,
        size_t nb1, size_t nb2, size_t nb3,
        cudaStream_t stream);

void ggml_cuda_op_get_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_get_rows_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// three GET_ROWS of F32 rows by one I32 index, one launch (see ggml_cuda_try_fuse)
void ggml_cuda_op_get_rows3(ggml_backend_cuda_context & ctx, ggml_tensor * const dst[3]);

// fork: dst[v, t] = row rows[v] of a and b laid end to end along dimension 0 (F32, two dimensions)
void ggml_cuda_op_concat_gather0(ggml_backend_cuda_context & ctx, const ggml_tensor * a, const ggml_tensor * b,
        const ggml_tensor * rows, ggml_tensor * dst);
