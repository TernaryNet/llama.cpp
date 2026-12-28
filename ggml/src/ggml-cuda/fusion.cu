#include "common-arch.cuh"
#include "common-context.cuh"
#include "fwht.cuh"
#include "fusion.cuh"
#include "graph.cuh"
#include "binbcast.cuh"
#include "dsv4-hc.cuh"
#include "fp8.cuh"
#include "gated_delta_net.cuh"
#include "getrows.cuh"
#include "inkling2.cuh"
#include "mm.cuh"
#include "mmq-few.cuh"
#include "mmvf.cuh"
#include "mmvq.cuh"
#include "moe-weighted-reduction.cuh"
#include "norm.cuh"
#include "qwen4-hc.cuh"
#include "rope.cuh"
#include "short-conv.cuh"
#include "snake.cuh"
#include "softcap.cuh"
#include "ssm-conv.cuh"
#include "ssm-scan.cuh"
#include "topk-moe.cuh"
#include "unary.cuh"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <initializer_list>
#include <unordered_map>

// the weight scale forms that the fused gate/up/GLU kernels apply: per-tensor or per-expert, NVFP4 (mmvq/mmq) or F8 (mmvf)
static bool ggml_cuda_mm_weight_scale_fusable(const ggml_tensor * mm) {
    const ggml_tensor * s = ggml_get_src_scale(mm, 0);
    return s && s->type == GGML_TYPE_F32 && ggml_is_contiguous(s) &&
        ggml_nelements(s) == (mm->op == GGML_OP_MUL_MAT_ID ? mm->src[0]->ne[2] : 1) &&
        (mm->src[0]->type == GGML_TYPE_NVFP4 || mm->src[0]->type == GGML_TYPE_F8_E4M3);
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    if (ggml_get_src_scale(ffn_up, 0) || ggml_get_src_scale(ffn_gate, 0)) {
        if (!ggml_cuda_mm_weight_scale_fusable(ffn_up) || !ggml_cuda_mm_weight_scale_fusable(ffn_gate)) {
            return false;
        }
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_out   = has_bias ? ffn_up_bias   : ffn_up;
    const ggml_tensor * ffn_gate_out = has_bias ? ffn_gate_bias : ffn_gate;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up || ffn_up_bias->src[1] == ffn_up;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate || ffn_gate_bias->src[1] == ffn_gate;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up || ffn_gate_bias->src[0] != ffn_gate) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor, const ggml_tensor * gate = nullptr) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 ||
         src0->type == GGML_TYPE_F8_E4M3) &&
        (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16);

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int64_t ne11  = is_mul_mat_id ? src1->ne[2] : src1->ne[1];
    // a MUL_MAT_ID with an F32 src1 keeps the MUL_MAT rule here, with a BF16 src1 it takes MMVF where
    // ggml_cuda_mul_mat_id does, since MMF can not read a BF16 src1
    const bool mul_mat_id_rule = is_mul_mat_id && src1->type == GGML_TYPE_BF16;
    use_mul_mat_vec_f = use_mul_mat_vec_f &&
        ggml_cuda_should_use_mmvf(src0, src1->type, dst->type, cc, warp_size, ne11, mul_mat_id_rule);

    if (gate && !ggml_cuda_should_use_mmvf(gate->src[0], src1->type, dst->type, cc, warp_size, ne11, mul_mat_id_rule)) {
        return false;
    }

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    bool use_mul_mat_vec_q = ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) && !bad_padding_clear &&
                             (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) &&
                             (dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);

    // fusion is not universally faster on Pascal
    if (cc < GGML_CUDA_CC_VOLTA) {
        return false;
    }
    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > get_mmvq_mmid_max_batch(src0->type, cc)) {
        return false;
    }

    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat_id
    if (tensor->op == GGML_OP_MUL_MAT_ID && ggml_cuda_should_use_mmq_few(src0, src1, tensor->src[2], tensor, cc)) {
        return false;
    }

    return use_mul_mat_vec_q;
}

static bool ggml_cuda_match_shared_expert(const ggml_cgraph * graph, int routed_idx, int shared_idx) {
    if (routed_idx + 2 >= graph->n_nodes || shared_idx + 2 >= graph->n_nodes || shared_idx < routed_idx + 3) {
        return false;
    }
    const int nodes[] = { routed_idx, routed_idx + 1, routed_idx + 2, shared_idx, shared_idx + 1, shared_idx + 2 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU,
                           GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int outputs[] = { routed_idx + 2, shared_idx + 2 };
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 6, ops, outputs, 2)) {
        return false;
    }

    const ggml_tensor * routed = graph->nodes[routed_idx + 2];
    const ggml_tensor * shared = graph->nodes[shared_idx + 2];
    const ggml_tensor * gate = routed->src[0];
    const ggml_tensor * up = routed->src[1];
    const ggml_tensor * shared_gate = shared->src[0];
    const ggml_tensor * shared_up = shared->src[1];
    const auto is_pair = [&](const ggml_tensor * a, const ggml_tensor * b, int idx) {
        return (a == graph->nodes[idx] && b == graph->nodes[idx + 1]) ||
               (b == graph->nodes[idx] && a == graph->nodes[idx + 1]);
    };
    // only batch-size independent checks here: graph_optimize must produce the same graph topology for every ubatch
    // size, otherwise ggml-alloc has to re-reserve (and the scheduler to synchronize) at runtime.
    // the MMVQ batch size check is done in ggml_cuda_try_fuse
    if (!is_pair(gate, up, routed_idx) || !is_pair(shared_gate, shared_up, shared_idx) ||
            !ggml_cuda_should_fuse_mul_mat(up, gate, routed) ||
            !ggml_cuda_should_fuse_mul_mat(shared_up, shared_gate, shared) ||
            ggml_get_src_scale(up, 0) || ggml_get_src_scale(shared_up, 0) ||
            !up->src[0]->buffer ||
            !ggml_is_quantized(up->src[0]->type)) {
        return false;
    }
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * weight = up->src[0];
    const ggml_tensor * shared_weight = shared_up->src[0];
    if (input->op != GGML_OP_RESHAPE || input->src[0] != shared_up->src[1] ||
            input->ne[1] != 1 || input->ne[3] != 1 || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(shared_up->src[1]) || !ggml_is_matrix(shared_up->src[1]) ||
            weight->type != shared_weight->type || weight->ne[0] != shared_weight->ne[0] ||
            weight->ne[1] != shared_weight->ne[1] || weight->nb[1] != shared_weight->nb[1] || weight->ne[3] != 1 ||
            !ggml_is_matrix(shared_weight) || !ggml_is_contiguous(shared_weight) ||
            !ggml_is_contiguous(shared_gate->src[0]) || !ggml_is_contiguous(routed) || !ggml_is_contiguous(shared)) {
        return false;
    }
    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE || routed->type != shared->type ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {
        return false;
    }
    return true;
}

// Buffer- and batch-size independent, so graph_optimize produces the same graph topology for every ubatch size (see #29986).
static bool ggml_cuda_mul_mat_q_fusion_matches(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const int device) {
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];

    if ((up->op != GGML_OP_MUL_MAT && up->op != GGML_OP_MUL_MAT_ID) || !ggml_cuda_mmq_fusion_supported(x_up->type) ||
            (y->type != GGML_TYPE_F32 && y->type != GGML_TYPE_BF16)) {
        return false;
    }

    // The fused kernel is only compiled for weights whose rows fill whole tiles (no fallback).
    if (ggml_cuda_mmq_needs_fallback(x_up->ne[1])) {
        return false;
    }

    if (!ggml_cuda_should_fuse_mul_mat(up, gate, glu)) {
        return false;
    }

    // The fused kernel runs both MUL_MATs at one src1 precision, see ggml_cuda_mul_mat_q.
    if (ggml_prec_get_src(up, 1) != ggml_prec_get_src(gate, 1)) {
        return false;
    }

    // The fused write-back applies SWIGLU_OAI with the default alpha and limit of ggml_cuda_op_swiglu_oai_single.
    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI && (ggml_get_op_params_f32(glu, 2) != 1.702f || ggml_get_op_params_f32(glu, 3) != 7.0f)) {
        return false;
    }

    // NVIDIA only: the fused write-back relies on the MMA accumulator layout.
    return turing_mma_available(ggml_cuda_info().devices[device].cc);
}

static bool ggml_cuda_should_fuse_mul_mat_q(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
    // A hinted matmul can be fused, but its unfused path may be faster (e.g. FWHT for GGML_HINT_SRC0_IS_HADAMARD).
    if (ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE) {
        return false;
    }

    // The padding of a compute-buffer weight that is a view cannot be cleared, see ggml_cuda_mul_mat.
    const auto bad_padding_clear = [](const ggml_tensor * x) {
        return ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(x) != ggml_backend_buffer_get_alloc_size(x->buffer, x) && x->view_src;
    };
    const int device = ggml_cuda_get_device();
    if (!ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, device) || bad_padding_clear(up->src[0]) || bad_padding_clear(gate->src[0])) {
        return false;
    }

    // The batch size checks are done here, not in ggml_cuda_mul_mat_q_fusion_matches.
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];
    const int           cc   = ggml_cuda_info().devices[device].cc;

    // For MUL_MAT_ID: the MMVQ/MMQ choice of ggml_cuda_mul_mat_id, with the nominal tiles of all experts (the per-expert token counts are only known on the GPU).
    const bool    is_id     = up->op == GGML_OP_MUL_MAT_ID;
    const int64_t ncols     = is_id ? y->ne[2]    : y->ne[1];
    const int64_t nchannels = is_id ? x_up->ne[2] : y->ne[2]*y->ne[3];
    const bool    use_mmvq  = is_id ? ncols <= get_mmvq_mmid_max_batch(x_up->type, cc) : ggml_cuda_should_use_mmvq(x_up->type, cc, ncols);
    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat; for MUL_MAT_ID the fused MMQ keeps the expert gate and up
    if (!is_id && ggml_cuda_should_use_mmq_few(x_up, y, nullptr, up, cc)) {
        return false;
    }
    if (use_mmvq || !ggml_cuda_should_use_mmq(x_up->type, cc, ncols, /*n_experts =*/ is_id ? x_up->ne[2] : 0)) {
        return false;
    }

    // The fused kernel needs one block per tile (no stream-k split), so only fuse if the tiling is efficient.
    return ggml_cuda_mmq_fusion_is_efficient(x_up->type, ggml_prec_get_src(up, 1), x_up->ne[1], ncols, nchannels, device);
}

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16 && set_rows->type != GGML_TYPE_BF16) {
        return false;
    }

    // BF16 rope fuses into an F16 or BF16 cache, other ropes not into a BF16 cache
    if (rope->type == GGML_TYPE_BF16 ? set_rows->type == GGML_TYPE_F32 : set_rows->type == GGML_TYPE_BF16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox/multi shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    return true;
}

// a BF16 rope written as F32 (flash attention reads Q as F32)
static bool ggml_cuda_should_fuse_rope_cpy(const ggml_tensor * rope, const ggml_tensor * cpy) {
    if (rope->op != GGML_OP_ROPE || cpy->op != GGML_OP_CPY || cpy->src[0] != rope) {
        return false;
    }

    if (rope->src[0]->type != GGML_TYPE_BF16 || rope->type != GGML_TYPE_BF16 || cpy->type != GGML_TYPE_F32) {
        return false;
    }

    // the kernel writes cpy with the strides of rope
    if (!ggml_is_contiguous(rope) || !ggml_is_contiguous(cpy)) {
        return false;
    }

    const int mode = ((const int32_t *) rope->op_params)[2];
    return mode == GGML_ROPE_TYPE_NORMAL || mode == GGML_ROPE_TYPE_NEOX ||
           mode == GGML_ROPE_TYPE_MROPE  || mode == GGML_ROPE_TYPE_IMROPE;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    // x is F32 or BF16, the norm weight is F32
    const ggml_type     type    = rms_norm->src[0]->type;
    const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
    if ((type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) || rms_norm->type != type ||
        mul_src->type != GGML_TYPE_F32 || mul->type != type || rope->type != type) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    // the fused kernel does not write rms_norm or mul, so they cannot be the weight or the freq factors
    if (mul->src[0] == mul->src[1]) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_SRC; ++i) {
        if (rope->src[i] == rms_norm || rope->src[i] == mul) {
            return false;
        }
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    if (mode & GGML_ROPE_TYPE_MROPE) {
        int sections[4];
        memcpy(sections, (const int32_t *) rope->op_params + 11, sizeof(int) * 4);
        const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
        if ((sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) || sect_dims <= 0) {
            return false;
        }
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;

    // rs_replay: the next 4 real nodes may store the k, v, g, beta inputs into the pending rows
    if (gdn->src[6] != nullptr && gdn->src[3]->ne[0] == 1) {
        int    j = node_idx + skip + 1;
        int    skip_in = skip;
        float * in_dst[4];
        int64_t in_nb2[4];
        int64_t in_nb3[4];
        int i = 0;
        for (; i < 4 && j < cgraph->n_nodes; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (ggml_cuda_is_view_or_noop(n)) {
                continue;
            }
            const ggml_tensor * in = gdn->src[1 + i];
            const ggml_tensor * d  = n->src[1];
            // the cpy reads the whole input, directly or through a view of the same data
            const ggml_tensor * s0 = n->src[0];
            const bool whole_in = s0 == in || (s0 != nullptr && s0->data == in->data && ggml_are_same_shape(s0, in) &&
                                               ggml_are_same_stride(s0, in));
            if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT) || !whole_in ||
                d->type != GGML_TYPE_F32 || d->data == nullptr || !ggml_are_same_shape(d, in) ||
                d->nb[0] != sizeof(float) || d->nb[1] != d->ne[0]*sizeof(float) || d->nb[2] != d->ne[0]*d->ne[1]*sizeof(float)) {
                break;
            }
            in_dst[i] = (float *) d->data;
            in_nb2[i] = d->nb[2] / sizeof(float);
            in_nb3[i] = d->nb[3] / sizeof(float);
            skip_in   = j - node_idx;
            ++i;
        }
        if (i == 4) {
            for (int c = 0; c < 4; ++c) {
                fused_state_cpy.in_dst[c] = in_dst[c];
                fused_state_cpy.in_nb2[c] = in_nb2[c];
                fused_state_cpy.in_nb3[c] = in_nb3[c];
            }
            skip = skip_in;
        }
    }

    return skip;
}

// match ssm_scan + the strided cpy that scatters its state snapshots into the cache, so the kernel writes them and skips the cpy
static int ggml_cuda_try_ssm_scan_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_ssm_scan_fused_cache & fused_state_cpy) {
    const ggml_tensor * ssm = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the scan output must not be a graph output
    if (ssm->op != GGML_OP_SSM_SCAN || ssm->type != GGML_TYPE_F32 || (ssm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const int64_t K = ggml_get_op_params_i32(ssm, 0); // snapshot slot count

    const ggml_tensor * s = ssm->src[0];
    const ggml_tensor * x = ssm->src[1];
    const ggml_tensor * A = ssm->src[3];

    const int64_t d_state = s->ne[0];
    const int64_t D       = d_state * s->ne[1] * x->ne[1]; // d_state * head_dim * n_head
    const int64_t n_tok   = x->ne[2];
    const int64_t n_seqs  = x->ne[3];

    // only the mamba-2 kernels (group scan and SSD) write to the cache; mamba-1 still uses the cpy
    if (A->nb[1] != sizeof(float) || (d_state != 96 && d_state != 128 && d_state != 256)) {
        return 0;
    }

    // the scan reads its input rows from the cache (picked by ids), so with more than one seq a seq can read a row that another seq writes in the same launch
    if (n_seqs != 1) {
        return 0;
    }

    const int64_t n_written = std::min<int64_t>(n_tok, K);
    const size_t  tail_off  = ggml_row_size(GGML_TYPE_F32, ggml_nelements(x));

    // snapshot cpy is the first real node after the scan (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the scan snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this scan's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != ssm || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D, the per-seq stride the kernel takes from src0->nb[3]
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback slot 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

// expert group selection from build_moe_ffn (n_expert_groups > 1)
// src0/src1 index into this table, -1 is the (biased) probs, -2 is not checked
static const struct {
    ggml_op op;
    int     src0;
    int     src1;
} topk_moe_group_pattern[] = {
    { GGML_OP_RESHAPE,  -1, -2 }, //  0: [n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_RESHAPE,   0, -2 }, //  1: [1, n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_ARGSORT,   0, -2 }, //  2
    { GGML_OP_VIEW,      2, -2 }, //  3: top-2 per group
    { GGML_OP_GET_ROWS,  1,  3 }, //  4
    { GGML_OP_RESHAPE,   4, -2 }, //  5
    { GGML_OP_SUM_ROWS,  5, -2 }, //  6: group scores
    { GGML_OP_RESHAPE,   6, -2 }, //  7
    { GGML_OP_ARGSORT,   7, -2 }, //  8
    { GGML_OP_VIEW,      8, -2 }, //  9: top n_group_used groups
    { GGML_OP_GET_ROWS,  0,  9 }, // 10
    { GGML_OP_FILL,      0, -2 }, // 11
    { GGML_OP_SET_ROWS, 10,  9 }, // 12: unused groups -> -inf
    { GGML_OP_RESHAPE,  12, -2 }, // 13: [n_expert, n_tokens]
};

static bool ggml_cuda_topk_moe_group_fusion(const struct ggml_cgraph * cgraph, int node_idx, const ggml_tensor * selection, ggml_cuda_topk_moe_args & args) {
    const int n_ops = (int) std::size(topk_moe_group_pattern);
    if (node_idx + n_ops > cgraph->n_nodes) {
        return false;
    }

    ggml_tensor ** nodes = cgraph->nodes + node_idx;
    auto src_ok = [&](const ggml_tensor * src, int idx) {
        return idx == -2 || src == (idx == -1 ? selection : nodes[idx]);
    };

    for (int i = 0; i < n_ops; i++) {
        const auto & p = topk_moe_group_pattern[i];
        if (nodes[i]->op != p.op || !src_ok(nodes[i]->src[0], p.src0) || !src_ok(nodes[i]->src[1], p.src1)) {
            return false;
        }
    }

    const int n_groups     = nodes[0]->ne[1];
    const int n_group_used = nodes[9]->ne[0];

    if (nodes[3]->ne[0] != 2 || nodes[12]->src[2] != nodes[11] || ggml_get_op_params_f32(nodes[11], 0) != -INFINITY ||
            n_groups > WARP_SIZE) {
        return false;
    }

    args.n_groups     = n_groups;
    args.n_group_used = n_group_used;
    return true;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;
    args.norm_bias       = false;
    args.n_groups        = 0;
    args.n_group_used    = 0;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        const ggml_tensor * selection = nodes[node_idx - 2];
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == selection) {
            args.prob_bias = true;
            selection = nodes[node_idx];
            node_idx++;
        }

        if (ggml_cuda_topk_moe_group_fusion(cgraph, node_idx, selection, args)) {
            node_idx += (int) std::size(topk_moe_group_pattern);
            selection = nodes[node_idx - 1];
        }

        // RESHAPE/ADD/group mask -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT || nodes[node_idx]->src[0] != selection) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }

        // kept groups must hold all used experts
        if (args.n_groups > 0 && nodes[node_idx]->ne[0] > args.n_group_used * (probs_reshaped->ne[1] / args.n_groups)) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP|SCALE->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // the sum is clamped from below, or a SCALE with scale 1 adds a bias (DeepSeek-V4.1, Inkling 2)
        const ggml_tensor * denom = node_idx < n_nodes ? nodes[node_idx] : nullptr;
        const bool is_clamp = denom && denom->op == GGML_OP_CLAMP;
        const bool is_bias  = denom && denom->op == GGML_OP_SCALE && ggml_get_op_params_f32(denom, 0) == 1.0f;
        if ((!is_clamp && !is_bias) || denom->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }
        args.norm_bias = is_bias;
        node_idx++;

        // DIV <- CLAMP|SCALE, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// the fused mat-vec kernels read a bias with the element strides of the result
static bool ggml_cuda_bias_has_dst_strides(const ggml_tensor * bias, const ggml_tensor * dst) {
    const size_t ts_bias = ggml_type_size(bias->type);
    const size_t ts_dst  = ggml_type_size(dst->type);
    if (bias->nb[0] != ts_bias || dst->nb[0] != ts_dst) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (bias->nb[i] / ts_bias != dst->nb[i] / ts_dst) {
            return false;
        }
    }
    return true;
}

bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                          const int           node_idx,
                                          const int           node_count,
                                          const int *         out_nodes,
                                          const int           out_count,
                                          const ggml_tensor * may_alias,
                                          const bool          check_inputs) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                // src[1] of a CPY is the tensor it writes to, not an input
                if (!src || (src->op == GGML_OP_NONE && (!check_inputs || !src->buffer)) || src == may_alias ||
                    (may_alias && src->data == may_alias->data && src->type == may_alias->type &&
                     ggml_nbytes(src) == ggml_nbytes(may_alias) && ggml_is_contiguous(src) && ggml_is_contiguous(may_alias)) ||
                    (cgraph->nodes[j]->op == GGML_OP_CPY && src_idx == 1)) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    // the experts, the products, the views and the sums are all F32 or all BF16, the router weights F32
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || (first->type != GGML_TYPE_F32 && first->type != GGML_TYPE_BF16) || !ggml_is_contiguous(first)) {
        return false;
    }
    const ggml_type act_type = first->type;

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == mul->type && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == act_type && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != act_type || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != act_type) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}


static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            // mmvq quantizes src1 into a pool buffer before the matmul writes, so the output may overlap src1
            const bool src1_quantized = !ggml_cuda_should_fuse_mul_mat_vec_f(ffn_up, ffn_gate) && ggml_cuda_should_fuse_mul_mat_vec_q(ffn_up);
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, src1_quantized ? ffn_up->src[1] : nullptr);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_cpy_ops      = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_CPY };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_cpy_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * cpy      = cgraph->nodes[node_idx + 3];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) && ggml_cuda_should_fuse_rope_cpy(rope, cpy)) {
            // the cpy is allocated after the rope, it may reuse an input that only the fused nodes read (e.g. pos)
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, nullptr, true);
        }
        return false;
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            // a block reads its row before it writes it, so the output may be the norm input itself but must not overlap it otherwise
            const ggml_tensor * x = rms_norm->src[0];
            const bool x_in_place = x->data == rope->data && ggml_are_same_stride(x, rope);
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, x_in_place ? x : nullptr);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    std::initializer_list<enum ggml_op> rope_cpy_ops = { GGML_OP_ROPE, GGML_OP_CPY };

    if (is_equal(rope_cpy_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rope = cgraph->nodes[node_idx];
        const ggml_tensor * cpy  = cgraph->nodes[node_idx + 1];

        // normal rope stores a pair of F32 values with one 8-byte store
        const bool aligned = ((const int32_t *) rope->op_params)[2] != GGML_ROPE_TYPE_NORMAL || ggml_cuda_is_aligned(cpy, 2*sizeof(float));

        if (ggml_cuda_should_fuse_rope_cpy(rope, cpy) && aligned) {
            // the cpy is allocated after the rope, it may reuse an input that only the rope reads (e.g. pos)
            int out_nodes[] = { node_idx + 1 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, nullptr, true);
        }
        return false;
    }

    // scale_out*sigmoid(scale_in*post) as the hc_post weights (qwen4exp hc_combine)
    std::initializer_list<enum ggml_op> hc_post_gate_ops = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
        const ggml_tensor * scale_in  = cgraph->nodes[node_idx];
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 2];

        // the chain must feed hc_post->src[2]; a bias on either scale is not handled
        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_in, 1) == 0.0f && ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            scale_in->src[0]->type == scale_out->type &&
            ggml_are_same_shape(scale_in->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    // scale_out*sigmoid(post) as the hc_post weights (qwen4exp hc_combine when inject was already scaled in hc_mix)
    std::initializer_list<enum ggml_op> hc_post_gate_ops_3 = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops_3, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 1];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 2, 1}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            sigmoid->src[0]->type == scale_out->type &&
            ggml_are_same_shape(sigmoid->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor * norm   = cgraph->nodes[node_idx];
        const ggml_tensor * mul    = cgraph->nodes[node_idx + 1];
        const ggml_tensor * weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
        if (norm->src[0]->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            weight->type != GGML_TYPE_F32 || !ggml_is_vector(weight) || weight->ne[0] != norm->ne[0] ||
            !ggml_is_contiguous(weight)) {
            return false;
        }
        if (ops.size() == 3) {
            const ggml_tensor * add  = cgraph->nodes[node_idx + 2];
            const ggml_tensor * bias = add->src[0] == mul ? add->src[1] : add->src[0];
            if (ops.begin()[2] != GGML_OP_ADD || add->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 ||
                !ggml_is_vector(bias) || bias->ne[0] != norm->ne[0] || !ggml_is_contiguous(bias)) {
                return false;
            }
        }
        return true;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        // the mul operand is a norm weight, which model files store as F32;
        // the add operand is an F32 bias or a residual with the type of x
        const ggml_type type = rms_norm->type;
        if ((type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) || rms_norm->src[0]->type != type) {
            return false;
        }

        const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
        if (mul_src->type != GGML_TYPE_F32 || mul->type != type) {
            return false;
        }

        if (add) {
            const ggml_tensor * add_src = add->src[0] == mul ? add->src[1] : add->src[0];
            if ((add_src->type != GGML_TYPE_F32 && add_src->type != type) || add->type != type) {
                return false;
            }
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];

        if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32) {
            return false;
        }

        float bias;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));

        return bias == 0.0f && scale->type == GGML_TYPE_F32;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if ((ssm_conv->type != GGML_TYPE_F32 && ssm_conv->type != GGML_TYPE_BF16) || silu->type != ssm_conv->type) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if ((ssm_conv->type != GGML_TYPE_F32 && ssm_conv->type != GGML_TYPE_BF16) || add->type != ssm_conv->type ||
            silu->type != ssm_conv->type) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16 && unary->type != GGML_TYPE_BF16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        // the fused softcap kernel is F32 only
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }

        // TODO: make the fused softcap kernel stride aware, it reads src and writes dst as dense
        if (!ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(scale2)) {
            return false;
        }

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

// ggml_cast: a CPY that is its own src[1]
static bool ggml_cuda_is_cast(const ggml_tensor * t) {
    return t->op == GGML_OP_CPY && t->src[1] == t;
}

// conv history of a recurrent layer (build_conv_state_replay):
// GET_ROWS(hist, cols) -> CONCAT(win, x) -> the store (VIEW, RESHAPE, VIEW, CPY) -> TRANSPOSE -> CONT -> SSM_CONV -> SILU
static int ggml_cuda_try_fuse_ssm_conv_hist(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_CPY,
        GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * win   = nd[0];
    const ggml_tensor * cat   = nd[1];
    const ggml_tensor * tail  = nd[2];
    const ggml_tensor * store = nd[4];
    const ggml_tensor * conv  = nd[8];
    ggml_tensor *       silu  = nd[9];

    const ggml_tensor * hist = win->src[0];
    const ggml_tensor * cols = win->src[1];
    const ggml_tensor * x    = cat->src[1];
    const ggml_tensor * w    = conv->src[1];

    if (cat->src[0] != win || ggml_get_op_params_i32(cat, 0) != 1 || tail->src[0] != cat || tail->view_src != cat ||
        nd[5]->src[0] != tail || nd[5]->src[1] != store || nd[6]->src[0] != cat || nd[7]->src[0] != nd[6] ||
        conv->src[0] != nd[7] || silu->src[0] != conv || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return 0;
    }

    const int64_t C      = cat->ne[0];
    const int64_t n_conv = win->ne[1];
    const int64_t n_t    = x->ne[1];
    const int64_t S      = cat->ne[2];
    const int64_t n_dst  = tail->ne[1];

    for (const ggml_tensor * t : { hist, win, x, cat, tail, store, w, conv, (const ggml_tensor *) silu }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    // the kernel takes d_conv 4 and one thread per channel in blocks of 128
    if (n_conv != 3 || w->ne[0] != n_conv + 1 || w->ne[1] != C || C % 128 != 0 || n_t < 1 || cat->ne[3] != 1 ||
        hist->ne[0] != C || hist->ne[2] != S || cols->ne[0] != n_conv || cols->ne[1] != S || cols->nb[0] != sizeof(int32_t) ||
        x->ne[0] != C || x->ne[2] != S || !ggml_is_contiguous(cat) || !ggml_is_contiguous(silu) ||
        silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S) {
        return 0;
    }
    // the store keeps the last n_dst columns; past 64 tokens tile 0 writes the store, so n_dst must not need window columns
    if (n_dst < 1 || n_dst > n_conv + n_t || (n_t > 64 && n_dst > n_t) || tail->ne[0] != C || tail->ne[2] != S || tail->nb[1] != cat->nb[1] ||
        tail->nb[2] != cat->nb[2] || tail->view_offs != (size_t) (n_conv + n_t - n_dst)*cat->nb[1] || !ggml_are_same_shape(tail, store)) {
        return 0;
    }

    // the store views are views of the history outside the group
    const int     idxs[]    = { i, i + 1, i + 2, i + 5, i + 6, i + 7, i + 8, i + 9 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[5], ops[6], ops[7], ops[8], ops[9] };
    const int     outs[]    = { i + 5, i + 9 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 8, ops_ext, outs, 2)) {
        return 0;
    }

    // a thread reads the window of its channel before it stores, so the store may be the history itself
    if (hist->data != store->data || hist->nb[1] != store->nb[1] || hist->nb[2] != store->nb[2]) {
        return 0;
    }
    for (const ggml_tensor * src : { hist, cols, x, w }) {
        if (ggml_cuda_tensors_overlap(silu, src) || (src != hist && ggml_cuda_tensors_overlap(store, src))) {
            return 0;
        }
    }

    ggml_cuda_ssm_conv_state<float> args = {};
    args.state    = (const float *) hist->data;
    args.state_sc = 1;
    args.state_sj = hist->nb[1]/sizeof(float);
    args.state_ss = hist->nb[2]/sizeof(float);
    args.cols     = (const int32_t *) cols->data;
    args.cols_ss  = cols->nb[1]/sizeof(int32_t);
    args.x        = (const float *) x->data;
    args.x_st     = x->nb[1]/sizeof(float);
    args.x_ss     = x->nb[2]/sizeof(float);
    args.store    = (float *) store->data;
    args.store_sc = 1;
    args.store_sj = store->nb[1]/sizeof(float);
    args.store_ss = store->nb[2]/sizeof(float);
    args.n_dst    = n_dst;

    ggml_cuda_op_ssm_conv_state(*cuda_ctx, args, w, silu);
    return n - 1;
}

// conv state of a recurrent layer without rollback (build_conv_state):
// CONCAT(state, x^T) -> the store (VIEW, VIEW, CPY) -> SSM_CONV -> SILU
// if x is not F32, a cast of the state to the type of x comes first
static int ggml_cuda_try_fuse_ssm_conv_state(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    const int n_cast = ggml_cuda_is_cast(cgraph->nodes[i]) ? 1 : 0;
    const int j      = i + n_cast; // the CONCAT
    if (j + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[j + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + j;

    const ggml_tensor * cat   = nd[0];
    const ggml_tensor * tail  = nd[1];
    const ggml_tensor * store = nd[2];
    const ggml_tensor * conv  = nd[4];
    ggml_tensor *       silu  = nd[5];

    const ggml_tensor * state_x = cat->src[0]; // the state as the type of x
    const ggml_tensor * state   = n_cast ? state_x->src[0] : state_x;
    const ggml_tensor * xt      = cat->src[1];
    const ggml_tensor * w       = conv->src[1];

    if ((n_cast && state_x != cgraph->nodes[i]) || ggml_get_op_params_i32(cat, 0) != 0 || xt->op != GGML_OP_TRANSPOSE ||
        tail->src[0] != cat || tail->view_src != cat || nd[3]->src[0] != tail || nd[3]->src[1] != store || conv->src[0] != cat ||
        silu->src[0] != conv || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return 0;
    }

    const ggml_tensor * x = xt->src[0];

    const int64_t n_conv = state->ne[0];
    const int64_t C      = cat->ne[1];
    const int64_t S      = cat->ne[2];
    const int64_t n_t    = x->ne[1];

    // the state and the store are F32, x and the conv F32 or BF16
    const ggml_type type_x = x->type;
    if (type_x != GGML_TYPE_F32 && type_x != GGML_TYPE_BF16) {
        return 0;
    }
    for (const ggml_tensor * t : { state, store, w }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    for (const ggml_tensor * t : { state_x, x, cat, tail, conv, (const ggml_tensor *) silu }) {
        if (t->type != type_x || t->nb[0] != ggml_type_size(type_x)) {
            return 0;
        }
    }
    // the kernel takes d_conv 4 and one thread per channel in blocks of 128
    if (n_conv != 3 || w->ne[0] != n_conv + 1 || w->ne[1] != C || C % 128 != 0 || n_t < 1 || cat->ne[3] != 1 ||
        state->ne[1] != C || state->ne[2] != S || x->ne[0] != C || x->ne[2] != S || !ggml_is_contiguous(cat) ||
        !ggml_is_contiguous(silu) || silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S) {
        return 0;
    }
    // the store keeps the last n_conv columns of each channel, one row of the state per seq
    if (tail->ne[0] != n_conv || tail->ne[1] != C || tail->ne[2] != S || tail->nb[1] != cat->nb[1] || tail->nb[2] != cat->nb[2] ||
        tail->view_offs != (size_t) n_t*ggml_type_size(type_x) || store->ne[0] != n_conv*C || store->ne[1] != S || store->ne[2] != 1 || store->ne[3] != 1) {
        return 0;
    }

    // the group: the cast if there is one, and the nodes above except the cell, a view of the state outside the group
    int     idxs[n];
    ggml_op ops_ext[n];
    int     n_sub = 0;
    if (n_cast) {
        idxs[n_sub]      = i;
        ops_ext[n_sub++] = GGML_OP_CPY;
    }
    for (const int k : { 0, 1, 3, 4, 5 }) {
        idxs[n_sub]      = j + k;
        ops_ext[n_sub++] = ops[k];
    }
    const int outs[] = { j + 3, j + 5 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops_ext, outs, 2)) {
        return 0;
    }

    // a thread reads the window of its channel before it stores, so the store may be the state itself
    if (state->data != store->data || state->nb[1] != n_conv*sizeof(float) || state->nb[2] != store->nb[1]) {
        return 0;
    }
    for (const ggml_tensor * src : { state, x, w }) {
        if (ggml_cuda_tensors_overlap(silu, src) || (src != state && ggml_cuda_tensors_overlap(store, src))) {
            return 0;
        }
    }

    const auto launch = [&](auto type_tag) {
        using T = decltype(type_tag);
        ggml_cuda_ssm_conv_state<T> args = {};
        args.state    = (const float *) state->data;
        args.state_sc = n_conv;
        args.state_sj = 1;
        args.state_ss = state->nb[2]/sizeof(float);
        args.x        = (const T *) x->data;
        args.x_st     = x->nb[1]/sizeof(T);
        args.x_ss     = x->nb[2]/sizeof(T);
        args.store    = (float *) store->data;
        args.store_sc = n_conv;
        args.store_sj = 1;
        args.store_ss = store->nb[1]/sizeof(float);
        args.n_dst    = n_conv;
        ggml_cuda_op_ssm_conv_state(*cuda_ctx, args, w, silu);
    };
    switch (type_x) {
        case GGML_TYPE_F32:  launch(float{});       break;
        case GGML_TYPE_BF16: launch(nv_bfloat16{}); break;
        default: GGML_ABORT("unsupported type %s", ggml_type_name(type_x));
    }
    return n_cast + n - 1;
}

static const ggml_tensor * ggml_cuda_view_root(const ggml_tensor * t) {
    while (t->view_src) {
        t = t->view_src;
    }
    return t;
}

// index of t in nodes [lo, hi), -1 if none
static int ggml_cuda_node_idx(const ggml_cgraph * cgraph, const ggml_tensor * t, int lo, int hi) {
    for (int j = std::max(lo, 0); j < std::min(hi, cgraph->n_nodes); ++j) {
        if (cgraph->nodes[j] == t) {
            return j;
        }
    }
    return -1;
}

// move the nodes `moved` (sorted) to right before node `end`, the other nodes keep their order
// state is what the moved nodes write in place (or null): no node in between may read or write it
static bool ggml_cuda_gather_nodes(ggml_cgraph * cgraph, const std::vector<int> & moved, int end, const ggml_tensor * state) {
    const int start = moved.front();

    std::vector<ggml_tensor *> run, kept;
    size_t k = 0;
    for (int j = start; j < end; ++j) {
        if (k < moved.size() && moved[k] == j) {
            run.push_back(cgraph->nodes[j]);
            ++k;
        } else {
            kept.push_back(cgraph->nodes[j]);
        }
    }
    if (k != moved.size()) {
        return false;
    }

    const auto is_moved = [&](const ggml_tensor * t) {
        return t && std::find(run.begin(), run.end(), t) != run.end();
    };
    for (const ggml_tensor * t : kept) {
        if (is_moved(t->view_src) || (state && ggml_cuda_view_root(t) == state)) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = t->src[s];
            if (src && (is_moved(src) || is_moved(src->view_src) || (state && ggml_cuda_view_root(src) == state))) {
                return false;
            }
        }
    }

    std::copy(kept.begin(), kept.end(), cgraph->nodes + start);
    std::copy(run.begin(), run.end(), cgraph->nodes + start + kept.size());
    return true;
}

// gather the nodes of ggml_cuda_try_fuse_ssm_conv_hist or ggml_cuda_try_fuse_ssm_conv_state that end at the SILU at
// silu_idx, and keep x until the SILU
// no batch size checks here, graph_optimize must give the same node order for every ubatch size
static void ggml_cuda_gather_ssm_conv_state(ggml_cgraph * cgraph, int silu_idx, ggml_backend_graph_optimize_params * params) {
    if (silu_idx < 5) {
        return;
    }
    ggml_tensor *       silu = cgraph->nodes[silu_idx];
    const ggml_tensor * conv = cgraph->nodes[silu_idx - 1];
    if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv || conv->op != GGML_OP_SSM_CONV) {
        return;
    }

    // with rollback the conv reads CONT(TRANSPOSE(cat)), without it the concat
    const ggml_tensor * cat = conv->src[0];
    int                 end = silu_idx - 1;
    if (cat->op == GGML_OP_CONT && cat->src[0]->op == GGML_OP_TRANSPOSE && cgraph->nodes[silu_idx - 2] == cat &&
        cgraph->nodes[silu_idx - 3] == cat->src[0]) {
        cat = cat->src[0]->src[0];
        end = silu_idx - 3;
    }
    if (cat->op != GGML_OP_CONCAT) {
        return;
    }
    const bool          hist = end == silu_idx - 3;
    const ggml_tensor * win  = cat->src[0];
    const ggml_tensor * x    = hist ? cat->src[1] : cat->src[1]->src[0];
    // without rollback, an x that is not F32 has a cast of the state in front of the concat
    const ggml_tensor * cast = !hist && ggml_cuda_is_cast(win) ? win : nullptr;
    if (hist ? win->op != GGML_OP_GET_ROWS : cat->src[1]->op != GGML_OP_TRANSPOSE) {
        return;
    }

    const int lo      = end - 128;
    const int cat_idx = ggml_cuda_node_idx(cgraph, cat, lo, end);
    if (cat_idx < 0) {
        return;
    }

    // the store: CPY(VIEW(cat), VIEW(state))
    const ggml_tensor * cpy = nullptr;
    for (int j = cat_idx + 1; j < end && cpy == nullptr; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_CPY && t->src[0]->op == GGML_OP_VIEW && t->src[0]->src[0] == cat) {
            cpy = t;
        }
    }
    if (cpy == nullptr || cpy->src[1]->op != GGML_OP_VIEW) {
        return;
    }

    // the gather checks only the state against the nodes in between, so the cast must read the state
    const ggml_tensor * state = ggml_cuda_view_root(cpy->src[1]);
    if (cast && ggml_cuda_view_root(cast->src[0]) != state) {
        return;
    }

    // the nodes of the run in graph order, the view of the state has a RESHAPE in front with rollback
    std::vector<const ggml_tensor *> run = { cat, cpy->src[0], cpy->src[1], cpy };
    if (cast) {
        run.insert(run.begin(), cast);
    }
    if (hist) {
        run.insert(run.begin(), win);
        run.insert(run.begin() + 3, cpy->src[1]->src[0]);
    }
    std::vector<int> moved;
    for (const ggml_tensor * t : run) {
        const int idx = ggml_cuda_node_idx(cgraph, t, moved.empty() ? lo : moved.back() + 1, end);
        if (idx < 0) {
            return;
        }
        moved.push_back(idx);
    }

    if (ggml_cuda_gather_nodes(cgraph, moved, end, state)) {
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(x), silu);
    }
}

// gated delta net with its inputs (single gate):
// RMS_NORM -> SCALE (q), RMS_NORM -> SCALE (k), ADD(alpha, dt) -> SOFTPLUS -> MUL(a) -> RESHAPE (gate), SIGMOID (beta),
// GATED_DELTA_NET -> the stores of ggml_cuda_try_gdn_cache_fusion
static int ggml_cuda_try_fuse_gdn_prologue(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL,
        GGML_OP_RESHAPE, GGML_OP_UNARY, GGML_OP_GATED_DELTA_NET,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd  = cgraph->nodes + i;
    ggml_tensor *  gdn = nd[9];

    if (nd[1]->src[0] != nd[0] || nd[3]->src[0] != nd[2] || nd[5]->src[0] != nd[4] || nd[6]->src[0] != nd[5] || nd[7]->src[0] != nd[6] ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_SOFTPLUS || ggml_get_unary_op(nd[8]) != GGML_UNARY_OP_SIGMOID ||
        gdn->src[0] != nd[1] || gdn->src[1] != nd[3] || gdn->src[3] != nd[7] || gdn->src[4] != nd[8]) {
        return 0;
    }

    const ggml_tensor * q     = nd[0]->src[0];
    const ggml_tensor * k     = nd[2]->src[0];
    const ggml_tensor * v     = gdn->src[2];
    const ggml_tensor * alpha = nd[4]->src[0];
    const ggml_tensor * dt    = nd[4]->src[1];
    const ggml_tensor * a     = nd[6]->src[1];
    const ggml_tensor * beta  = nd[8]->src[0];

    const int64_t S_v      = v->ne[0];
    const int64_t H        = v->ne[1];
    const int64_t n_tokens = v->ne[2];
    const int64_t n_seqs   = v->ne[3];

    // q, k and their norms are F32 or BF16, the rest is F32
    const ggml_type type_qk = q->type;
    if (type_qk != GGML_TYPE_F32 && type_qk != GGML_TYPE_BF16) {
        return 0;
    }
    for (int j = 0; j < n; ++j) {
        if (nd[j]->type != (j < 4 ? type_qk : GGML_TYPE_F32)) {
            return 0;
        }
    }
    for (const ggml_tensor * t : { q, k }) {
        if (t->type != type_qk || t->nb[0] != ggml_type_size(type_qk)) {
            return 0;
        }
    }
    for (const ggml_tensor * t : { alpha, dt, a, beta }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }

    // the kernel norms a row of 128 values per warp, as the rms_norm kernel does for aligned rows
    if (S_v != 128 || q->ne[0] != S_v ||
        !ggml_are_same_shape(q, nd[1]) || !ggml_are_same_shape(k, nd[3]) || !ggml_are_same_stride(q, k) ||
        !ggml_cuda_is_aligned(q, 16) || !ggml_cuda_is_aligned(k, 16) ||
        (uintptr_t) nd[1]->data % 16 != 0 || (uintptr_t) nd[3]->data % 16 != 0 ||
        ggml_get_op_params_f32(nd[0], 0) != ggml_get_op_params_f32(nd[2], 0) ||
        ggml_get_op_params_f32(nd[1], 0) != ggml_get_op_params_f32(nd[3], 0) ||
        ggml_get_op_params_f32(nd[1], 1) != 0.0f || ggml_get_op_params_f32(nd[3], 1) != 0.0f) {
        return 0;
    }

    // the gate and beta are one value per head, alpha is read with the strides of beta
    if (nd[7]->ne[0] != 1 || nd[7]->ne[1] != H || nd[7]->ne[2] != n_tokens || nd[7]->ne[3] != n_seqs || !ggml_are_same_shape(nd[7], beta) ||
        alpha->ne[0] != H || alpha->ne[1] != n_tokens || alpha->ne[2] != n_seqs || alpha->ne[3] != 1 ||
        !ggml_are_same_shape(alpha, nd[4]) || !ggml_are_same_shape(alpha, nd[6]) ||
        alpha->nb[0] != beta->nb[1] || alpha->nb[1] != beta->nb[2] || alpha->nb[2] != beta->nb[3] ||
        !ggml_is_contiguous(dt) || !ggml_is_contiguous(a) || dt->ne[0] != H || ggml_nelements(dt) != H || a->ne[0] != H || ggml_nelements(a) != H) {
        return 0;
    }

    // only together with the stores, and only where the kernel with the prologue runs
    ggml_cuda_gated_delta_net_fused_cache cache;
    const int skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i + n - 1, cache);
    if (skip == 0 || !ggml_cuda_gated_delta_net_prologue_supported(cuda_ctx->device, gdn, cache)) {
        return 0;
    }

    // the group: the nodes above, the stores and their views of the gdn output, k, the gate and beta
    int     idxs[31];
    ggml_op ops_ext[31];
    int     outs[8];
    int     n_sub = 0;
    int     n_out = 0;
    for (int j = 0; j < n; ++j) {
        idxs[n_sub]      = i + j;
        ops_ext[n_sub++] = ops[j];
    }
    outs[n_out++] = i + n - 1;
    for (int j = i + n; j <= i + n - 1 + skip; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        const bool is_store = t->op == GGML_OP_CPY;
        const bool is_view  = t->op == GGML_OP_VIEW && (t->view_src == gdn || t->view_src == nd[3] || t->view_src == nd[6] || t->view_src == nd[8]);
        if (!is_store && !is_view) {
            continue;
        }
        if (n_sub == 31 || n_out == 8) {
            return 0;
        }
        idxs[n_sub]      = j;
        ops_ext[n_sub++] = t->op;
        if (is_store) {
            outs[n_out++] = j;
        }
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops_ext, outs, n_out)) {
        return 0;
    }

    for (const ggml_tensor * src : { q, k, alpha, dt, a, beta }) {
        if (ggml_cuda_tensors_overlap(gdn, src)) {
            return 0;
        }
    }

    ggml_cuda_gated_delta_net_prologue pro = {};
    pro.q        = q;
    pro.k        = k;
    pro.eps      = ggml_get_op_params_f32(nd[0], 0);
    pro.qk_scale = ggml_get_op_params_f32(nd[1], 0);
    pro.beta     = (const float *) beta->data;
    pro.sb1      = beta->nb[1]/sizeof(float);
    pro.sb2      = beta->nb[2]/sizeof(float);
    pro.sb3      = beta->nb[3]/sizeof(float);
    pro.alpha    = (const float *) alpha->data;
    pro.dt       = (const float *) dt->data;
    pro.a        = (const float *) a->data;

    ggml_cuda_op_gated_delta_net_prologue(*cuda_ctx, gdn, cache, pro);
    return n - 1 + skip;
}

// fork: whether the kernel of the convolution in front of the gdn takes the norms of q and k in (ggml_cuda_match_conv_step_norms):
// then they stay behind the convolution, one kernel less than with the prologue
static bool ggml_cuda_conv_step_takes_norms(const ggml_tensor * q, const ggml_tensor * k) {
    static const bool enabled = getenv("GGML_CUDA_NO_CONV_STEP") == nullptr && getenv("GGML_CUDA_NO_CONV_STEP_NORM") == nullptr;
    const int64_t     cols    = ggml_cuda_ssm_conv_step_norm_cols();
    const ggml_tensor * out = q->src[0]->src[0]->view_src;
    if (!enabled || out == nullptr) {
        return false;
    }
    for (const ggml_tensor * t : { q, k }) {
        const ggml_tensor * rows = t->src[0]->src[0];
        if (rows->op != GGML_OP_VIEW || rows->view_src != out || rows->type != GGML_TYPE_F32 || rows->ne[0] != cols ||
                rows->nb[0] != sizeof(float) || rows->nb[1] != cols*sizeof(float)) {
            return false;
        }
    }
    const ggml_tensor * conv = out->op == GGML_OP_UNARY && ggml_get_unary_op(out) == GGML_UNARY_OP_SILU ? out->src[0] : out;
    return conv->op == GGML_OP_SSM_CONV && conv->type == GGML_TYPE_F32 && conv->src[0]->type == GGML_TYPE_F32 && conv->src[1]->type == GGML_TYPE_F32 &&
        conv->ne[0] % cols == 0 && conv->ne[1] <= ggml_cuda_ssm_conv_step_max_tokens() && conv->ne[2] == 1 && conv->ne[3] == 1 &&
        ggml_cuda_ssm_conv_step_supported(conv->src[1]->ne[0]);
}

// gather the nodes of ggml_cuda_try_fuse_gdn_prologue in front of the gdn at gdn_idx, and keep what the kernel reads
// in their place until the gdn. no batch size checks here (see ggml_cuda_gather_ssm_conv_state)
static void ggml_cuda_gather_gdn_prologue(ggml_cgraph * cgraph, int gdn_idx, ggml_backend_graph_optimize_params * params) {
    ggml_tensor * gdn = cgraph->nodes[gdn_idx];
    if (gdn->op != GGML_OP_GATED_DELTA_NET) {
        return;
    }

    const ggml_tensor * q    = gdn->src[0];
    const ggml_tensor * k    = gdn->src[1];
    const ggml_tensor * gate = gdn->src[3];
    const ggml_tensor * beta = gdn->src[4];
    if (q->op != GGML_OP_SCALE || q->src[0]->op != GGML_OP_RMS_NORM || k->op != GGML_OP_SCALE || k->src[0]->op != GGML_OP_RMS_NORM ||
        gate->op != GGML_OP_RESHAPE || gate->src[0]->op != GGML_OP_MUL || gate->src[0]->src[0]->op != GGML_OP_UNARY ||
        gate->src[0]->src[0]->src[0]->op != GGML_OP_ADD || beta->op != GGML_OP_UNARY) {
        return;
    }
    if (ggml_cuda_conv_step_takes_norms(q, k)) {
        return;
    }
    const ggml_tensor * mul = gate->src[0];
    const ggml_tensor * add = mul->src[0]->src[0];

    std::vector<int> moved;
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ q->src[0], q, k->src[0], k, add, mul->src[0], mul, gate, beta }) {
        const int idx = ggml_cuda_node_idx(cgraph, t, moved.empty() ? gdn_idx - 128 : moved.back() + 1, gdn_idx);
        if (idx < 0) {
            return;
        }
        moved.push_back(idx);
    }

    if (ggml_cuda_gather_nodes(cgraph, moved, gdn_idx, nullptr)) {
        for (ggml_tensor * t : { q->src[0]->src[0], k->src[0]->src[0], add->src[0], beta->src[0] }) {
            params->add_alloc_dep(params->user_data, t, gdn);
        }
    }
}

static bool ggml_cuda_q8_1_wanted(const ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int out_idx);

// MUL -> ADD -> SIGMOID -> SCALE of the hyper-connection pre/post weights (deepseek4, glm5-next)
static int ggml_cuda_try_fuse_hc_weights(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_op ops[4] = { GGML_OP_MUL, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE };
    int idxs[4];

    // the view of the base weights can be between the MUL and the ADD
    int j = i;
    for (int k = 0; k < 4; ++k, ++j) {
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != ops[k]) {
            return 0;
        }
        idxs[k] = j;
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 4, ops, &idxs[3], 1)) {
        return 0;
    }

    const ggml_tensor * mul      = cgraph->nodes[idxs[0]];
    const ggml_tensor * add      = cgraph->nodes[idxs[1]];
    const ggml_tensor * sigmoid  = cgraph->nodes[idxs[2]];
    ggml_tensor *       dst      = cgraph->nodes[idxs[3]];
    const ggml_tensor * x        = mul->src[0];
    const ggml_tensor * scale_in = mul->src[1];
    const ggml_tensor * base     = add->src[1];

    // the fused kernel does not write the MUL output, so it cannot be the base
    if (add->src[0] != mul || base == mul || sigmoid->src[0] != add || dst->src[0] != sigmoid ||
        ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID) {
        return 0;
    }
    for (const ggml_tensor * t : { x, scale_in, base, (const ggml_tensor *) dst }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    if (!ggml_is_matrix(x) || !ggml_are_same_shape(x, dst) || !ggml_is_scalar(scale_in) ||
        !ggml_is_vector(base) || base->ne[0] != x->ne[0]) {
        return 0;
    }

    // if only HC_PRE uses the weights, it computes them
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        ++j;
    }
    if (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_DSV4_HC_PRE && ggml_node_has_n_uses(cgraph, idxs[3], 1)) {
        ggml_tensor * pre   = cgraph->nodes[j];
        const bool    gated = ggml_get_op_params_i32(pre, 1) != 0;
        if (pre->src[1] == dst && pre->type == GGML_TYPE_F32 && !gated && (pre->flags & GGML_TENSOR_FLAG_COMPUTE) &&
            !ggml_cuda_tensors_overlap(x, pre) && !ggml_cuda_tensors_overlap(scale_in, pre) && !ggml_cuda_tensors_overlap(base, pre)) {
            // the kernel writes the q8_1 form too if a quantised matvec reads the result
            void * q8 = nullptr;
            if (pre->ne[0] % MATRIX_ROW_PADDING == 0 && ggml_cuda_q8_1_wanted(cuda_ctx, cgraph, j)) {
                q8 = cuda_ctx->q8_1_cache.add(pre->data, ggml_nbytes(pre), pre->ne[0], ggml_nelements(pre) / pre->ne[0], /*produced=*/true);
            }
            ggml_cuda_op_dsv4_hc_pre(*cuda_ctx, pre, dst, q8);
            return j - i;
        }
    }

    const bool x_in_place = x->data == dst->data && x->nb[1] == dst->nb[1];
    if ((!x_in_place && ggml_cuda_tensors_overlap(x, dst)) || ggml_cuda_tensors_overlap(scale_in, dst) ||
        ggml_cuda_tensors_overlap(base, dst)) {
        return 0;
    }

    ggml_cuda_op_dsv4_hc_weights(*cuda_ctx, x, scale_in, base, dst);
    return idxs[3] - i;
}

// NVIDIA Volta+ only and not cc 12.1, as device or device code (no decode gain there); the group kernel is a stub for the excluded device code and HIP/MUSA don't build it
static bool ggml_cuda_mul_mat_vec_q_group_supported(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc != GGML_CUDA_CC_GB10 && ggml_cuda_highest_compiled_arch(cc) != GGML_CUDA_CC_GB10 &&
        ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA;
}

// a MUL_MAT that an MMVQ group may take, by checks that do not depend on the batch size or GGML_TENSOR_FLAG_COMPUTE
static bool ggml_cuda_mul_mat_vec_q_group_candidate(const ggml_tensor * node) {
    if (node->op != GGML_OP_MUL_MAT || node->type != GGML_TYPE_F32 || node->src[1]->type != GGML_TYPE_F32) {
        return false;
    }
    for (int s = 2; s < GGML_MAX_SRC; ++s) {
        if (node->src[s]) {
            return false;
        }
    }
    const ggml_tensor * src0 = node->src[0];
    // a view gets its buffer at allocation, so take the buffer of the tensor it views
    const ggml_backend_buffer_t buf = (src0->view_src ? src0->view_src : src0)->buffer;
    return ggml_cuda_mul_mat_vec_q_group_supports_type(src0->type) && ggml_is_matrix(src0) && buf &&
        ggml_backend_buffer_get_usage(buf) != GGML_BACKEND_BUFFER_USAGE_COMPUTE;
}

// whether an ADD or GLU in the next two nodes reads node i, a superset of the bias and gate/up fusions of ggml_cuda_try_fuse
static bool ggml_cuda_mul_mat_fused_with_next(const ggml_cgraph * cgraph, int i) {
    for (int k = i + 1; k < std::min(i + 3, cgraph->n_nodes); ++k) {
        const ggml_tensor * next = cgraph->nodes[k];
        if (next->op != GGML_OP_ADD && next->op != GGML_OP_GLU) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (next->src[s] == cgraph->nodes[i]) {
                return true;
            }
        }
    }
    return false;
}

// whether node j can run before nodes [first, j): it reads none of them and none of them may write memory that it reads
static bool ggml_cuda_can_move_before(const ggml_cgraph * cgraph, int first, int j) {
    const ggml_tensor * node = cgraph->nodes[j];
    for (int k = first; k < j; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        // these ops can write srcs that their result does not view (e.g. ggml_internal_cache_fill writes src[1], OPT_STEP_ADAMW writes m and v)
        if (t->op == GGML_OP_CUSTOM || t->op == GGML_OP_OPT_STEP_ADAMW) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = node->src[s];
            if (src && (t == src || (!ggml_op_is_empty(t->op) && t->view_src && t->view_src == (src->view_src ? src->view_src : src)))) {
                return false;
            }
        }
    }
    return true;
}

// whether node is a MUL_MAT on src1 that ggml_cuda_mul_mat runs with MMVQ, in the form the group takes (the caller checks that src1 is contiguous and 2D)
static bool ggml_cuda_mul_mat_vec_q_groupable(const ggml_tensor * node, const ggml_tensor * src1, const int cc) {
    if (node->src[1] != src1 || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_is_empty(node) ||
            !ggml_cuda_mul_mat_vec_q_group_candidate(node)) {
        return false;
    }
    const ggml_tensor * src0 = node->src[0];
    // the shape checks matter for graphs not built by ggml_mul_mat (ggml-rpc); the row bound keeps a launch's summed row blocks and the kernel's int row indices within INT32_MAX
    if (!ggml_is_contiguous(node) || src0->nb[0] != ggml_type_size(src0->type) || src0->ne[0] != src1->ne[0] ||
            node->ne[0] != src0->ne[1] || node->ne[1] != src1->ne[1] || node->ne[0] > INT32_MAX / MMVQ_MAX_GROUP_SIZE) {
        return false;
    }
    // the order of ggml_cuda_mul_mat for a quantized weight: few-row MMQ, then MMVQ
    return ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) && !ggml_cuda_should_use_mmq_few(src0, src1, nullptr, node, cc);
}

// consecutive MUL_MATs on one src1 in the MMVQ path: src1 is quantized once, the MUL_MATs of each weight type run in one launch
static int ggml_cuda_try_fuse_mul_mat_vec_q_group(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;

    ggml_tensor * const * nodes = cgraph->nodes + i;
    const ggml_tensor *   src1  = nodes[0]->src[1];
    // no group with concurrent events: their nodes run on other streams
    if (!ggml_cuda_mul_mat_vec_q_group_supported(cc) || !cuda_ctx->stream_context().concurrent_events.empty() ||
            !ggml_is_contiguous(src1) || src1->ne[1] > MMVQ_MAX_GROUP_BATCH_SIZE || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return 0;
    }

    int n = 0;
    while (n < MMVQ_MAX_GROUP_SIZE && i + n < cgraph->n_nodes && ggml_cuda_mul_mat_vec_q_groupable(nodes[n], src1, cc)) {
        ++n;
    }
    // the last members stay out when a bias or gate/up + GLU fusion after the group reads them
    while (n > 0 && ggml_cuda_mul_mat_fused_with_next(cgraph, i + n - 1)) {
        --n;
    }
    if (n < 2) {
        return 0;
    }

    int out_nodes[MMVQ_MAX_GROUP_SIZE];
    for (int k = 0; k < n; ++k) {
        out_nodes[k] = i + k;
    }
    // src0 can share memory with a member's output on an RPC server (no buffer is marked COMPUTE there); src1 is read only as q8_1 rows
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, out_nodes, n, src1, /*check_inputs =*/ true)) {
        return 0;
    }

    ggml_cuda_mul_mat_vec_q_group(*cuda_ctx, nodes, n);
    return n - 1;
}

// fused op chains of the qwen4exp hyper-connection mixer with the merged down_inject matrix (qwen4-hc.cuh)

// Whether a quantised matvec on the MMVQ path reads the output of node out_idx soon: then the kernel that computes the
// node writes the q8_1 form as well (ggml_cuda_q8_1_cache) and the matvec does not have to quantise.
// A wrong yes costs the write, a wrong no costs nothing: the matvec quantises as before.
static int64_t ggml_cuda_q8_1_wanted_ne0(const ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int out_idx) {
    static constexpr int max_distance = 64;

    const ggml_tensor * out = cgraph->nodes[out_idx];
    if (!ggml_cuda_q8_1_cache_enabled() || !cuda_ctx->stream_in_order() || out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out)) {
        return 0;
    }

    for (int j = out_idx + 1; j < cgraph->n_nodes && j <= out_idx + max_distance; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        // the matvec may read a reshape of the output: its ne[0] is the column length of the q8_1 form
        const ggml_tensor * b = node->src[1];
        if ((b == out || b->view_src == out) && b->data == out->data && ggml_is_contiguous(b) &&
                ggml_nelements(b) == ggml_nelements(out) && ggml_is_quantized(node->src[0]->type) &&
                // the columns of a MUL_MAT; a MUL_MAT_ID has a column for every slot of its few tokens
                (node->op == GGML_OP_MUL_MAT_ID ? b->ne[2] : ggml_nelements(b) / b->ne[0]) <= MMVQ_MAX_BATCH_SIZE) {
            return b->ne[0];
        }
    }
    return 0;
}

// the same for a matvec that reads the output with its own column length
static bool ggml_cuda_q8_1_wanted(const ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int out_idx) {
    return ggml_cuda_q8_1_wanted_ne0(cuda_ctx, cgraph, out_idx) == cgraph->nodes[out_idx]->ne[0];
}

static int ggml_cuda_try_fuse_hadamard_input(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

bool ggml_cuda_try_compute_q8_1(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * node = cgraph->nodes[i];

    // hc_pre: the mixed stream is the input of the block's projections
    if (node->op == GGML_OP_DSV4_HC_PRE && node->ne[0] % MATRIX_ROW_PADDING == 0 && ggml_cuda_q8_1_wanted(cuda_ctx, cgraph, i)) {
        void * q8 = cuda_ctx->q8_1_cache.add(node->data, ggml_nbytes(node), node->ne[0], ggml_nelements(node) / node->ne[0], /*produced=*/true);
        if (q8 != nullptr) {
            ggml_cuda_op_dsv4_hc_pre(*cuda_ctx, node, /*weights_scale=*/nullptr, q8);
            return true;
        }
    }

    // the rotation of a weight's input without signs
    if (node->op == GGML_OP_MUL_MAT && ggml_cuda_try_fuse_hadamard_input(cuda_ctx, cgraph, i) == 0) {
        return true;
    }

    return false;
}

// SCALE -> VIEW -> SILU -> MUL_MAT -> RESHAPE -> DSV4_HC_PRE at one token: the mixer of a hyper-connection block from
// the scale of its down projection on, in one kernel (see mul_mat_vec_q_hc_mix). The caller matched the first three.
// The input of the projection may go through the rotation of its weights first (build_hadamard_input): MUL (signs) ->
// RESHAPE -> MUL_MAT (Hadamard) -> RESHAPE between the SiLU and the projection, read by nothing else.
// Returns the offset of the projection from i (3, with the rotation 7), 0 without a match.
static int ggml_cuda_match_hc_mix(const ggml_cgraph * cgraph, int i, const ggml_tensor ** signs = nullptr, const ggml_tensor ** rot = nullptr) {
    if (i + 5 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * silu = cgraph->nodes[i + 2];
    const ggml_tensor * in   = silu;
    int                 u    = 3;

    if (cgraph->nodes[i + 3]->op == GGML_OP_MUL) {
        if (i + 9 >= cgraph->n_nodes) {
            return 0;
        }
        const ggml_tensor * mul = cgraph->nodes[i + 3];
        const ggml_tensor * rs1 = cgraph->nodes[i + 4];
        const ggml_tensor * mm  = cgraph->nodes[i + 5];
        const ggml_tensor * rs2 = cgraph->nodes[i + 6];
        if (mul->src[0] != silu || rs1->op != GGML_OP_RESHAPE || rs1->src[0] != mul || mm->op != GGML_OP_MUL_MAT ||
                mm->src[1] != rs1 || !ggml_cuda_op_mul_mat_use_fwht(mm) || rs2->op != GGML_OP_RESHAPE || rs2->src[0] != mm) {
            return 0;
        }
        for (int k = i + 3; k <= i + 6; ++k) {
            if (ggml_node_get_use_count(cgraph, k) != 1 || (cgraph->nodes[k]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                return 0;
            }
        }
        if (signs != nullptr) {
            *signs = mul->src[1];
        }
        if (rot != nullptr) {
            *rot = mm;
        }
        in = rs2;
        u  = 7;
    }

    const ggml_tensor * up      = cgraph->nodes[i + u];
    const ggml_tensor * reshape = cgraph->nodes[i + u + 1];
    const ggml_tensor * hc_pre  = cgraph->nodes[i + u + 2];

    // the SiLU feeds the projection only
    return up->op == GGML_OP_MUL_MAT && up->src[1] == in && reshape->op == GGML_OP_RESHAPE && reshape->src[0] == up &&
           hc_pre->op == GGML_OP_DSV4_HC_PRE && hc_pre->src[1] == reshape &&
           ggml_node_get_use_count(cgraph, i + 1) == 1 && ggml_node_get_use_count(cgraph, i + 2) == 1 ? u : 0;
}

static int ggml_cuda_try_fuse_hc_mix(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool enabled     = getenv("GGML_CUDA_NO_HC_MIX") == nullptr;
    static const bool rot_enabled = getenv("GGML_CUDA_NO_HC_MIX_ROT") == nullptr;
    if (!enabled || !cuda_ctx->stream_in_order()) {
        return 0;
    }
    const ggml_tensor * signs = nullptr;
    const ggml_tensor * rot   = nullptr;
    const int u = ggml_cuda_match_hc_mix(cgraph, i, &signs, &rot);
    if (u == 0 || (rot != nullptr && !rot_enabled)) {
        return 0;
    }

    const ggml_tensor * scale  = cgraph->nodes[i];
    const ggml_tensor * silu   = cgraph->nodes[i + 2];
    const ggml_tensor * up     = cgraph->nodes[i + u];
    ggml_tensor *       hc_pre = cgraph->nodes[i + u + 2];

    if (!ggml_cuda_mul_mat_vec_q_hc_mix_supported(*cuda_ctx, scale, silu, up, hc_pre, signs, rot)) {
        return 0;
    }

    // every block of the kernel reads the input of the scale and the normed streams while others write
    const ggml_tensor * x  = scale->src[0];
    const ggml_tensor * xn = hc_pre->src[0];
    const bool write_gate = ggml_node_get_use_count(cgraph, i + u) != 1 || ggml_node_get_use_count(cgraph, i + u + 1) != 1;
    if (ggml_cuda_tensors_overlap(scale, x) || ggml_cuda_tensors_overlap(scale, xn) || ggml_cuda_tensors_overlap(hc_pre, x) ||
            ggml_cuda_tensors_overlap(hc_pre, xn) || ggml_cuda_tensors_overlap(hc_pre, scale)) {
        return 0;
    }
    if (write_gate && (ggml_cuda_tensors_overlap(up, x) || ggml_cuda_tensors_overlap(up, xn) || ggml_cuda_tensors_overlap(up, scale) ||
            ggml_cuda_tensors_overlap(up, hc_pre))) {
        return 0;
    }
    if (signs != nullptr && (ggml_cuda_tensors_overlap(signs, scale) || ggml_cuda_tensors_overlap(signs, hc_pre) ||
            (write_gate && ggml_cuda_tensors_overlap(signs, up)))) {
        return 0;
    }

    void * q8 = nullptr;
    if (ggml_cuda_q8_1_wanted(cuda_ctx, cgraph, i + u + 2)) {
        q8 = cuda_ctx->q8_1_cache.add(hc_pre->data, ggml_nbytes(hc_pre), hc_pre->ne[0], ggml_nelements(hc_pre) / hc_pre->ne[0], /*produced=*/true);
    }

    ggml_cuda_mul_mat_vec_q_hc_mix(*cuda_ctx, scale, silu, up, hc_pre, q8, write_gate, signs, rot);
    return u + 2;
}

// SCALE -> VIEW -> SILU: the scale of the merged [lo, inject] rows and the SiLU of the lo rows, per column.
// The kernel writes all of both outputs, so the other readers of the scaled rows (the inject view) see what the SCALE node wrote.
static int ggml_cuda_try_fuse_hc_scale_silu(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (i + 2 >= cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * scale = cgraph->nodes[i];
    const ggml_tensor * view  = cgraph->nodes[i + 1];
    ggml_tensor *       silu  = cgraph->nodes[i + 2];

    if (scale->op != GGML_OP_SCALE || view->op != GGML_OP_VIEW || silu->op != GGML_OP_UNARY ||
            ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || view->src[0] != scale || silu->src[0] != view) {
        return 0;
    }

    const ggml_tensor * x = scale->src[0];
    if (x->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(x) || !ggml_is_contiguous(scale) || !ggml_is_contiguous(silu) ||
            !ggml_is_matrix(scale) || !ggml_are_same_shape(x, scale) || !ggml_are_same_shape(view, silu) ||
            scale->ne[1] > 65535 || scale->ne[0] > (1 << 30)) {
        return 0;
    }

    // the view is the same run of whole rows in every column of the scaled tensor
    const ptrdiff_t off = (const char *) view->data - (const char *) scale->data;
    if (off < 0 || off % (ptrdiff_t) sizeof(float) != 0 || view->nb[0] != sizeof(float) || view->nb[1] != scale->nb[1] ||
            view->ne[1] != scale->ne[1] || (size_t) off + view->ne[0]*sizeof(float) > scale->nb[1]) {
        return 0;
    }

    // a thread reads x[i] before it writes the scaled x[i], so the scale may run in place; nothing else may alias
    if ((x->data != scale->data && ggml_cuda_tensors_overlap(x, scale)) ||
            ggml_cuda_tensors_overlap(x, silu) || ggml_cuda_tensors_overlap(scale, silu)) {
        return 0;
    }

    if (const int n = ggml_cuda_try_fuse_hc_mix(cuda_ctx, cgraph, i)) {
        return n;
    }

    void * q8 = nullptr;
    if ((off / (ptrdiff_t) sizeof(float)) % QK8_1 == 0 && ggml_cuda_q8_1_wanted(cuda_ctx, cgraph, i + 2)) {
        q8 = cuda_ctx->q8_1_cache.add(silu->data, ggml_nbytes(silu), silu->ne[0], silu->ne[1], /*produced=*/true);
    }

    ggml_cuda_op_scale_silu(*cuda_ctx, scale, view, silu, q8);
    return 2;
}

// SIGMOID -> SCALE -> DSV4_HC_POST: scale_out*sigmoid(post) as the hc_post weights. The merged down_inject form applies
// the input scale before the lo/inject split, so the chain has no leading SCALE of its own.
static bool ggml_cuda_match_hc_post_gate(const ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };
    const int                outputs[] = { i + 2 };

    if (!ggml_can_fuse_subgraph(cgraph, i, 3, ops, outputs, 1)) {
        return false;
    }

    const ggml_tensor * sigmoid   = cgraph->nodes[i];
    const ggml_tensor * scale_out = cgraph->nodes[i + 1];

    // the two nodes are not written: in-place ones (views of their input) are writes that others see
    return ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID && ggml_check_edges(cgraph, i, {{1, 0, 0}, {2, 2, 1}}) &&
           sigmoid->view_src == nullptr && scale_out->view_src == nullptr &&
           ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
           sigmoid->src[0]->type == GGML_TYPE_F32 && scale_out->type == GGML_TYPE_F32 &&
           ggml_are_same_shape(sigmoid->src[0], scale_out);
}

// RMS_NORM -> MUL right behind the hc_post node j with a gate chain, at one token: in the kernel of hc_post
// (dsv4_hc_post_norm_f32), which then writes the streams, the normed streams and their q8_1 form.
static bool ggml_cuda_match_hc_post_norm(const ggml_cgraph * cgraph, int j) {
    static const bool enabled = getenv("GGML_CUDA_NO_HC_POST_NORM") == nullptr;
    if (!enabled || j < 2 || j + 2 >= cgraph->n_nodes) {
        return false;
    }

    const ggml_tensor * hc_post = cgraph->nodes[j];
    const ggml_tensor * rms     = cgraph->nodes[j + 1];
    const ggml_tensor * mul     = cgraph->nodes[j + 2];
    if (hc_post->op != GGML_OP_DSV4_HC_POST || rms->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rms->src[0] != hc_post ||
            (mul->src[0] != rms && mul->src[1] != rms) || mul->src[0] == mul->src[1] ||
            !ggml_cuda_can_fuse(cgraph, j + 1, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        return false;
    }

    const ggml_tensor * x        = hc_post->src[0];
    const ggml_tensor * residual = hc_post->src[1];
    const ggml_tensor * comb     = hc_post->src[3];
    const ggml_tensor * gamma    = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    const int64_t       n_embd   = hc_post->ne[0];
    const int64_t       hc       = hc_post->ne[1];

    // a few tokens, each a row of the kernel's grid
    static const int64_t max_tokens = getenv("GGML_CUDA_HC_POST_NORM_MAX_TOKENS") ? atoi(getenv("GGML_CUDA_HC_POST_NORM_MAX_TOKENS")) : 8;
    const ggml_tensor * post = cgraph->nodes[j - 2]->src[0];

    return ggml_cuda_dsv4_hc_post_norm_supported(n_embd, hc) && hc_post->ne[2] >= 1 && hc_post->ne[2] <= max_tokens && hc_post->ne[3] == 1 &&
           post != nullptr && post->ne[0] == hc && ggml_nelements(post) == hc*hc_post->ne[2] &&
           (comb == nullptr || (comb->ne[0] == hc && comb->ne[1] == hc && ggml_nelements(comb) == hc*hc*hc_post->ne[2])) &&
           hc_post->type == GGML_TYPE_F32 && rms->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 &&
           x->type == GGML_TYPE_F32 && residual->type == GGML_TYPE_F32 && gamma->type == GGML_TYPE_F32 &&
           (comb == nullptr || comb->type == GGML_TYPE_F32) &&
           ggml_is_contiguous(hc_post) && ggml_is_contiguous(mul) && ggml_is_contiguous(x) && ggml_is_contiguous(residual) &&
           ggml_is_contiguous(gamma) && ggml_are_same_shape(mul, hc_post) && ggml_are_same_shape(residual, hc_post) &&
           x->ne[0] == n_embd && ggml_nelements(x) == n_embd*hc_post->ne[2] &&
           gamma->ne[0] == n_embd && (gamma->ne[1] == 1 || gamma->ne[1] == hc) && gamma->ne[2] == 1 && gamma->ne[3] == 1 &&
           !(rms->flags & GGML_TENSOR_FLAG_OUTPUT);
}

// Whether the kernel for hc_post node j, its gate chain and the two nodes behind it can run with this allocation.
// red: the first addend of the tail is the weighted sum of the routed experts, which the kernel makes too (x_add is not read)
static bool ggml_cuda_can_hc_post_norm(const ggml_cgraph * cgraph, int j,
        const ggml_tensor * x_add, const ggml_tensor * x_mul, const ggml_tensor * x_gate,
        const ggml_cuda_deferred_reduction * red = nullptr) {
    if (!ggml_cuda_match_hc_post_norm(cgraph, j)) {
        return false;
    }

    const ggml_tensor * hc_post = cgraph->nodes[j];
    const ggml_tensor * rms     = cgraph->nodes[j + 1];
    const ggml_tensor * mul     = cgraph->nodes[j + 2];
    const ggml_tensor * gamma   = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    const ggml_tensor * sigmoid = cgraph->nodes[j - 2];

    // as the vectorised RMS_NORM -> MUL kernel needs it; other forms sum in another order
    if (!ggml_cuda_is_aligned(hc_post, 16) || !ggml_cuda_is_aligned(mul, 16) || !ggml_cuda_is_aligned(gamma, 16)) {
        return false;
    }
    const int64_t nt = hc_post->ne[2];
    if (x_add != nullptr && (x_add->ne[0] != hc_post->ne[0] || ggml_nelements(x_add) != hc_post->ne[0]*nt ||
            ggml_nelements(x_mul) != hc_post->ne[0]*nt || !ggml_is_contiguous(x_gate) || ggml_nelements(x_gate) != nt)) {
        return false;
    }
    // the kernel reads 4 values at a time
    if (!ggml_cuda_is_aligned(hc_post->src[1], 16) || (x_add != nullptr && !ggml_cuda_is_aligned(x_mul, 16)) ||
            !ggml_cuda_is_aligned(red ? red->experts : x_add ? x_add : hc_post->src[0], 16)) {
        return false;
    }
    if (red != nullptr && (x_add == nullptr || red->experts->ne[0] != hc_post->ne[0] ||
            ggml_nelements(red->experts) != hc_post->ne[0]*red->experts->ne[1]*nt ||
            ggml_nelements(red->weights) != red->experts->ne[1]*nt ||
            (red->expert_scale != nullptr && ggml_nelements(red->expert_scale) != red->experts->ne[1]*nt))) {
        return false;
    }

    // every block reads the inputs while the others write
    const ggml_tensor * inputs[] = { red ? nullptr : x_add ? x_add : hc_post->src[0], x_mul, x_gate, hc_post->src[1], sigmoid->src[0],
                                     hc_post->src[3], gamma, red ? red->experts : nullptr, red ? red->weights : nullptr,
                                     red ? red->expert_scale : nullptr };
    for (const ggml_tensor * t : inputs) {
        if (t != nullptr && (ggml_cuda_tensors_overlap(t, hc_post) || ggml_cuda_tensors_overlap(t, mul))) {
            return false;
        }
    }
    return !ggml_cuda_tensors_overlap(hc_post, mul);
}

// The kernel for hc_post node j, its gate chain at j - 2 and j - 1 (matched by the caller) and the two nodes behind it, if
// the allocation allows it. x_add, x_mul, x_gate: the shared-expert tail in front of the first input, or null.
static bool ggml_cuda_try_hc_post_norm(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int j,
        const ggml_tensor * x_add, const ggml_tensor * x_mul, const ggml_tensor * x_gate,
        const ggml_cuda_deferred_reduction * red = nullptr) {
    if (!ggml_cuda_can_hc_post_norm(cgraph, j, x_add, x_mul, x_gate, red)) {
        return false;
    }

    ggml_tensor *       hc_post = cgraph->nodes[j];
    const ggml_tensor * rms     = cgraph->nodes[j + 1];
    ggml_tensor *       mul     = cgraph->nodes[j + 2];

    void * q8 = nullptr;
    const int64_t ne0 = ggml_cuda_q8_1_wanted_ne0(cuda_ctx, cgraph, j + 2);
    if (ne0 > 0 && ne0 % MATRIX_ROW_PADDING == 0 && mul->ne[0] % QK8_1 == 0) {
        q8 = cuda_ctx->q8_1_cache.add(mul->data, ggml_nbytes(mul), ne0, ggml_nelements(mul) / ne0, /*produced=*/true);
    }

    ggml_cuda_op_dsv4_hc_post_norm(*cuda_ctx, hc_post, cgraph->nodes[j - 1], x_add, x_mul, x_gate, rms, mul, q8,
            red ? red->experts : nullptr, red ? red->expert_scale : nullptr, red ? red->weights : nullptr);
    return true;
}

static int ggml_cuda_try_fuse_hc_post_gate(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const int outputs[] = { i + 2 };
    if (!ggml_cuda_match_hc_post_gate(cgraph, i) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, outputs, 1)) {
        return 0;
    }

    if (ggml_cuda_try_hc_post_norm(cuda_ctx, cgraph, i + 2, nullptr, nullptr, nullptr)) {
        return 4;
    }

    // the three nodes alone: a later step of ggml_cuda_try_fuse, F32 and BF16
    return 0;
}

// SIGMOID -> MUL -> ADD -> [views] -> SIGMOID -> SCALE -> DSV4_HC_POST: the shared expert joins the routed experts
// (ffn_out = moe_out + shexp*sigmoid(gate), one gate value per token) and the sum is the first input of the FFN-side
// hc_post. The kernel of hc_post makes the sum itself: three kernels fewer per layer, the same values.
struct ggml_cuda_shexp_tail_match {
    const ggml_tensor * x_gate = nullptr;
    const ggml_tensor * x_mul  = nullptr;
    const ggml_tensor * x_add  = nullptr;
    int                 j      = -1; // the hc_post node
};

static bool ggml_cuda_shexp_tail_enabled() {
    static const bool enabled = getenv("GGML_CUDA_NO_SHEXP_TAIL") == nullptr;
    return enabled;
}

static bool ggml_cuda_match_shexp_tail(const ggml_cgraph * cgraph, int i, ggml_cuda_shexp_tail_match & m) {
    if (i + 5 >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_UNARY) {
        return false;
    }

    const ggml_tensor * sigmoid = cgraph->nodes[i];
    const ggml_tensor * mul     = cgraph->nodes[i + 1];
    const ggml_tensor * add     = cgraph->nodes[i + 2];
    if (ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID || mul->op != GGML_OP_MUL || add->op != GGML_OP_ADD ||
            (mul->src[0] != sigmoid && mul->src[1] != sigmoid) || mul->src[0] == mul->src[1] ||
            (add->src[0] != mul && add->src[1] != mul) || add->src[0] == add->src[1]) {
        return false;
    }
    const ggml_tensor * x_gate = sigmoid->src[0];
    const ggml_tensor * x_mul  = mul->src[0] == sigmoid ? mul->src[1] : mul->src[0];
    const ggml_tensor * x_add  = add->src[0] == mul ? add->src[1] : add->src[0];

    // nothing but the next node of the chain reads the three results
    if (ggml_node_get_use_count(cgraph, i) != 1 || ggml_node_get_use_count(cgraph, i + 1) != 1 ||
            ggml_node_get_use_count(cgraph, i + 2) != 1 ||
            ((sigmoid->flags | mul->flags | add->flags) & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    if (x_gate->type != GGML_TYPE_F32 || x_mul->type != GGML_TYPE_F32 || x_add->type != GGML_TYPE_F32 ||
            sigmoid->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(x_gate) || !ggml_is_contiguous(x_mul) || !ggml_is_contiguous(x_add) ||
            !ggml_are_same_shape(x_mul, x_add) || !ggml_are_same_shape(x_add, add) ||
            x_add->ne[2] != 1 || x_add->ne[3] != 1 ||
            x_gate->ne[0] != 1 || ggml_nelements(x_gate) != x_add->ne[1]) {
        return false;
    }

    // the gate chain of hc_post right before it; only views between the ADD and that chain
    int j = -1;
    for (int k = i + 5; k < cgraph->n_nodes && k <= i + 8; ++k) {
        if (cgraph->nodes[k]->op == GGML_OP_DSV4_HC_POST) {
            j = k;
            break;
        }
    }
    if (j < 0 || cgraph->nodes[j]->src[0] != add || cgraph->nodes[j]->src[1]->ne[1] != 4 ||
            !ggml_cuda_match_hc_post_gate(cgraph, j - 2)) {
        return false;
    }
    for (int k = i + 3; k < j - 2; ++k) {
        const ggml_op op = cgraph->nodes[k]->op;
        if (op != GGML_OP_VIEW && op != GGML_OP_RESHAPE) {
            return false;
        }
    }

    m.x_gate = x_gate;
    m.x_mul  = x_mul;
    m.x_add  = x_add;
    m.j      = j;
    return true;
}

static int ggml_cuda_try_fuse_shexp_tail_hc_post(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i,
        const ggml_cuda_deferred_reduction * red = nullptr) {
    ggml_cuda_shexp_tail_match m;
    if (!ggml_cuda_shexp_tail_enabled() || !cuda_ctx->stream_in_order() || !ggml_cuda_match_shexp_tail(cgraph, i, m)) {
        return 0;
    }
    const ggml_tensor * x_gate = m.x_gate;
    const ggml_tensor * x_mul  = m.x_mul;
    const ggml_tensor * x_add  = m.x_add;
    const int           j      = m.j;

    if (red != nullptr) {
        // the weighted sum of the routed experts was left to this kernel
        if (x_add == red->dst && ggml_cuda_try_hc_post_norm(cuda_ctx, cgraph, j, x_add, x_mul, x_gate, red)) {
            return j + 2 - i;
        }
        return 0;
    }

    if (ggml_cuda_try_hc_post_norm(cuda_ctx, cgraph, j, x_add, x_mul, x_gate)) {
        return j + 2 - i;
    }

    // The kernel reads the inputs of all the fused nodes when it writes the result of hc_post, and the allocator often
    // puts that result where an input was freed (the sum or the shared expert's output). One thread reads column i of
    // every stream and of both addends before it writes column i of the result, so an input may overlap the result if
    // it is whole rows of n_embd away from it; the small inputs (gates, weights) may not overlap at all in that form.
    const ggml_tensor * hc_post  = cgraph->nodes[j];
    const ggml_tensor * residual = hc_post->src[1];
    const bool          one_tok  = x_add->ne[1] == 1 && ggml_is_contiguous(residual) && ggml_is_contiguous(hc_post);
    const size_t        row_size = x_add->ne[0]*sizeof(float);
    const auto reads_ok = [&](const ggml_tensor * t, const bool by_column) {
        if (t == nullptr || !ggml_cuda_tensors_overlap(t, hc_post)) {
            return true;
        }
        const ptrdiff_t d = (const char *) t->data - (const char *) hc_post->data;
        return by_column && one_tok && d % (ptrdiff_t) row_size == 0;
    };
    // any other overlap: one thread block that reads everything before it writes, if the columns fit one
    bool one_block = false;
    if (!reads_ok(x_add, true) || !reads_ok(x_mul, true) || !reads_ok(residual, true) || !reads_ok(x_gate, false) ||
            !reads_ok(cgraph->nodes[j - 2]->src[0], false) || !reads_ok(hc_post->src[3], false)) {
        if (ggml_nelements(x_add) > ggml_cuda_dsv4_hc_post_tail_one_block_max()) {
            return 0;
        }
        one_block = true;
    }

    ggml_cuda_op_dsv4_hc_post_tail(*cuda_ctx, cgraph->nodes[j], cgraph->nodes[j - 1], x_add, x_mul, x_gate, one_block);
    return j - i;
}

// GET_ROWS (F32 rows by I32 ids) -> RESHAPE -> CPY to I32: the routed expert ids mapped to the rows of a tier stack
static bool ggml_cuda_match_get_rows_cast(const ggml_cgraph * cgraph, int i) {
    if (i + 2 >= cgraph->n_nodes) {
        return false;
    }

    const ggml_tensor * rows    = cgraph->nodes[i];
    const ggml_tensor * reshape = cgraph->nodes[i + 1];
    const ggml_tensor * cast    = cgraph->nodes[i + 2];

    if (rows->op != GGML_OP_GET_ROWS || reshape->op != GGML_OP_RESHAPE || cast->op != GGML_OP_CPY ||
            reshape->src[0] != rows || cast->src[0] != reshape) {
        return false;
    }
    // the float rows and their reshape are not written: nothing but the cast may read them
    if (ggml_node_get_use_count(cgraph, i) != 1 || ggml_node_get_use_count(cgraph, i + 1) != 1 ||
            ((rows->flags | reshape->flags) & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    const ggml_tensor * src0 = rows->src[0];
    const ggml_tensor * ids  = rows->src[1];
    if (src0->type != GGML_TYPE_F32 || rows->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || cast->type != GGML_TYPE_I32 ||
            !ggml_is_matrix(src0) || src0->nb[0] != sizeof(float) || src0->nb[1] % sizeof(float) != 0 ||
            !ggml_is_contiguous(ids) || !ggml_is_contiguous(cast) ||
            ggml_nelements(cast) != src0->ne[0]*ggml_nelements(ids) || ggml_nelements(cast) > (1 << 30) ||
            ggml_cuda_tensors_overlap(src0, cast)) {
        return false;
    }
    // the cast may take the place of the ids (the allocator gives it their buffer when this is their last use): with
    // one element a row, a thread reads its id before it writes over it
    if (ggml_cuda_tensors_overlap(ids, cast) && !(src0->ne[0] == 1 && ids->data == cast->data)) {
        return false;
    }

    return true;
}

static int ggml_cuda_try_fuse_get_rows_cast(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_match_get_rows_cast(cgraph, i)) {
        return 0;
    }
    ggml_cuda_op_get_rows_cast_i32(*cuda_ctx, cgraph->nodes[i], cgraph->nodes[i + 2]);
    return 2;
}

// The tiered expert stacks (build_lora_mm_id on a split projection): MUL_MAT_ID (plain stack) -> MUL_MAT_ID (rich
// stack) -> ADD. The ids of both stacks are in the graph before the first product.
struct ggml_cuda_tier_pair {
    int lo  = -1;
    int hi  = -1;
    int add = -1;
};

static bool ggml_cuda_match_tier_pair(const ggml_cgraph * cgraph, int i, ggml_cuda_tier_pair & m) {
    if (i + 2 >= cgraph->n_nodes) {
        return false;
    }
    m.lo  = i;
    m.hi  = i + 1;
    m.add = i + 2;

    const ggml_tensor * lo  = cgraph->nodes[m.lo];
    const ggml_tensor * hi  = cgraph->nodes[m.hi];
    const ggml_tensor * add = cgraph->nodes[m.add];
    if (lo->op != GGML_OP_MUL_MAT_ID || hi->op != GGML_OP_MUL_MAT_ID || add->op != GGML_OP_ADD ||
            add->src[0] != lo || add->src[1] != hi) {
        return false;
    }
    // the two products are not written: nothing but the ADD may read them
    if (ggml_node_get_use_count(cgraph, m.lo) != 1 || ggml_node_get_use_count(cgraph, m.hi) != 1 ||
            ((lo->flags | hi->flags) & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    return true;
}

// The tier group that starts with the pair at node i: pair, pair, GLU (SwiGLU; the gate and the up projection in
// either order) in one kernel, or one pair alone (a tiered down projection).
struct ggml_cuda_tier_group {
    const ggml_tensor * up_lo   = nullptr;
    const ggml_tensor * up_hi   = nullptr;
    const ggml_tensor * gate_lo = nullptr;
    const ggml_tensor * gate_hi = nullptr;
    ggml_tensor *       dst     = nullptr;
    int                 last    = -1; // node of dst
};

// GGML_CUDA_TIER: 0 = the separate launches, 1 = a stack pair in one launch, 2 = also gate + up + GLU,
// 3 (default) = also the lookups of the ids
static int ggml_cuda_tier_mode() {
    static const int mode = getenv("GGML_CUDA_TIER") ? atoi(getenv("GGML_CUDA_TIER")) : 3;
    return mode;
}

// ids_read: the kernel reads the ids the graph computed (src[2] of the products), not the maps
static bool ggml_cuda_match_tier_group(const ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i,
        const bool ids_read, ggml_cuda_tier_group & g) {
    const int mode = ggml_cuda_tier_mode();
    if (!cuda_ctx->stream_in_order() || mode <= 0) {
        return false;
    }

    ggml_cuda_tier_pair first;
    if (!ggml_cuda_match_tier_pair(cgraph, i, first)) {
        return false;
    }

    // the ids the kernel reads have to be intact when it writes its output, which may sit where a tensor of the group
    // was freed. The input is no such tensor: the kernel reads its q8_1 form (cached, or quantised into a pool buffer
    // by a kernel that ends before this one writes), so the output may take the input's place - and the allocator
    // often puts it there, the input being free after the last product.
    const auto reads_ok = [&](const ggml_cuda_tier_pair & m, const ggml_tensor * dst) {
        for (const int idx : { m.lo, m.hi }) {
            const ggml_tensor * node = cgraph->nodes[idx];
            if (ids_read && ggml_cuda_tensors_overlap(node->src[2], dst)) {
                return false;
            }
        }
        return true;
    };

    // pair, pair, GLU
    ggml_cuda_tier_pair second;
    if (mode >= 2 && ggml_cuda_match_tier_pair(cgraph, first.add + 1, second) && second.add + 1 < cgraph->n_nodes) {
        ggml_tensor * glu = cgraph->nodes[second.add + 1];
        if (glu->op == GGML_OP_GLU && ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&
                ((glu->src[0] == cgraph->nodes[first.add] && glu->src[1] == cgraph->nodes[second.add]) ||
                 (glu->src[0] == cgraph->nodes[second.add] && glu->src[1] == cgraph->nodes[first.add])) &&
                ggml_node_get_use_count(cgraph, first.add) == 1 && ggml_node_get_use_count(cgraph, second.add) == 1 &&
                !((cgraph->nodes[first.add]->flags | cgraph->nodes[second.add]->flags) & GGML_TENSOR_FLAG_OUTPUT)) {
            // src[0] of the GLU is the gate
            const ggml_cuda_tier_pair & gate = glu->src[0] == cgraph->nodes[first.add] ? first : second;
            const ggml_cuda_tier_pair & up   = glu->src[0] == cgraph->nodes[first.add] ? second : first;
            g.gate_lo = cgraph->nodes[gate.lo];
            g.gate_hi = cgraph->nodes[gate.hi];
            g.up_lo   = cgraph->nodes[up.lo];
            g.up_hi   = cgraph->nodes[up.hi];
            g.dst     = glu;
            g.last    = second.add + 1;
            if (ggml_cuda_mul_mat_vec_q_tier_any_supported(g.up_lo, g.up_hi, g.gate_lo, g.gate_hi, glu) &&
                    reads_ok(first, glu) && reads_ok(second, glu)) {
                return true;
            }
        }
    }

    // one pair
    g.gate_lo = nullptr;
    g.gate_hi = nullptr;
    g.up_lo   = cgraph->nodes[first.lo];
    g.up_hi   = cgraph->nodes[first.hi];
    g.dst     = cgraph->nodes[first.add];
    g.last    = first.add;
    return ggml_cuda_mul_mat_vec_q_tier_any_supported(g.up_lo, g.up_hi, nullptr, nullptr, g.dst) && reads_ok(first, g.dst);
}

static int ggml_cuda_try_fuse_tier_stacks(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_cuda_tier_group g;
    if (!ggml_cuda_match_tier_group(cuda_ctx, cgraph, i, true, g)) {
        return 0;
    }
    ggml_cuda_mul_mat_vec_q_tier_any(*cuda_ctx, g.up_lo, g.up_hi, g.gate_lo, g.gate_hi, g.dst);
    return g.last - i;
}

// lookup (plain stack) -> lookup (rich stack) -> tier group: the graph order build_lora_mm_id gives a tiered projection.
// Nothing but the products of the group reads the looked-up ids: the kernel of the group maps the routed ids itself
// and the two lookups are not run.
static int ggml_cuda_try_fuse_tier_lookup_stacks(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (ggml_cuda_tier_mode() < 3 || i + 8 >= cgraph->n_nodes ||
            !ggml_cuda_match_get_rows_cast(cgraph, i) || !ggml_cuda_match_get_rows_cast(cgraph, i + 3)) {
        return 0;
    }
    const ggml_tensor * rows_lo = cgraph->nodes[i];
    const ggml_tensor * ids_lo  = cgraph->nodes[i + 2];
    const ggml_tensor * rows_hi = cgraph->nodes[i + 3];
    const ggml_tensor * ids_hi  = cgraph->nodes[i + 5];
    // one value a row: the row of the stack for a routed id
    if (rows_lo->src[0]->ne[0] != 1 || rows_hi->src[0]->ne[0] != 1 || ((ids_lo->flags | ids_hi->flags) & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    ggml_cuda_tier_group g;
    if (!ggml_cuda_match_tier_group(cuda_ctx, cgraph, i + 6, false, g)) {
        return 0;
    }
    // the products of the group are the only readers of the two lookups (a cast node is also its own src[1])
    const int n_readers = g.gate_lo ? 2 : 1;
    if (g.up_lo->src[2] != ids_lo || g.up_hi->src[2] != ids_hi ||
            (g.gate_lo && (g.gate_lo->src[2] != ids_lo || g.gate_hi->src[2] != ids_hi)) ||
            ggml_node_get_use_count(cgraph, i + 2) != n_readers + (ids_lo->src[1] == ids_lo ? 1 : 0) ||
            ggml_node_get_use_count(cgraph, i + 5) != n_readers + (ids_hi->src[1] == ids_hi ? 1 : 0)) {
        return 0;
    }
    // the kernel reads the maps and the routed ids when it writes the result of the group (the input: see above)
    for (const ggml_tensor * rows : { rows_lo, rows_hi }) {
        if (ggml_cuda_tensors_overlap(rows->src[0], g.dst) || ggml_cuda_tensors_overlap(rows->src[1], g.dst)) {
            return 0;
        }
    }

    ggml_cuda_mul_mat_vec_q_tier_any(*cuda_ctx, g.up_lo, g.up_hi, g.gate_lo, g.gate_hi, g.dst, rows_lo, rows_hi);
    return g.last - i;
}

// The rotation of a weight's input (build_hadamard_input): [MUL by the signs -> RESHAPE ->] MUL_MAT with the Hadamard
// hint in one kernel, which also writes the q8_1 form of the rotated input when a quantised matvec reads it.
// Returns the number of nodes to skip, or -1 when the node at i is not such a rotation.
static int ggml_cuda_try_fuse_hadamard_input(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * mul = nullptr;
    int                 i_rot = i;

    if (cgraph->nodes[i]->op == GGML_OP_MUL) {
        if (i + 2 >= cgraph->n_nodes) {
            return -1;
        }
        mul = cgraph->nodes[i];
        const ggml_tensor * reshape = cgraph->nodes[i + 1];
        i_rot = i + 2;
        // the signed input is not written: nothing but the rotation may read it, and an in-place MUL (a view of its
        // input) is a write that others see
        if (reshape->op != GGML_OP_RESHAPE || reshape->src[0] != mul || cgraph->nodes[i_rot]->src[1] != reshape ||
                mul->view_src != nullptr ||
                ggml_node_get_use_count(cgraph, i) != 1 || ggml_node_get_use_count(cgraph, i + 1) != 1 ||
                ((mul->flags | reshape->flags) & GGML_TENSOR_FLAG_OUTPUT)) {
            return -1;
        }
    }

    ggml_tensor * rot = cgraph->nodes[i_rot];
    if (rot->op != GGML_OP_MUL_MAT || !ggml_cuda_op_mul_mat_use_fwht(rot) || !ggml_cuda_op_fwht_supported(rot->ne[0])) {
        return -1;
    }

    const ggml_tensor * x     = mul ? mul->src[0] : rot->src[1];
    const ggml_tensor * signs = mul ? mul->src[1] : nullptr;
    // the result may lie exactly on the input (the allocator gives it the block the input left): a thread of the
    // transform reads its elements before it writes the same ones, and no thread reads those of another
    static const bool in_place = getenv("GGML_CUDA_NO_FWHT_IN_PLACE") == nullptr;
    const bool same_place = in_place && x->data == rot->data && x->type == GGML_TYPE_F32 && ggml_nbytes(x) == ggml_nbytes(rot);
    if (!ggml_is_contiguous(x) || (ggml_cuda_tensors_overlap(x, rot) && !same_place)) {
        return -1;
    }
    if (mul != nullptr) {
        // the signs repeat over the input: one run of whole rows of the transform
        if (x->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || signs->type != GGML_TYPE_F32 ||
                !ggml_are_same_shape(mul, x) || !ggml_is_contiguous(signs) || !ggml_is_vector(signs) ||
                signs->ne[0] != x->ne[0] || signs->ne[0] % rot->ne[0] != 0 || ggml_cuda_tensors_overlap(signs, rot)) {
            return -1;
        }
    }

    void * q8 = nullptr;
    const int64_t ne0 = ggml_cuda_q8_1_wanted_ne0(cuda_ctx, cgraph, i_rot);
    if (ne0 > 0 && ne0 % MATRIX_ROW_PADDING == 0 && rot->ne[0] % QK8_1 == 0) {
        q8 = cuda_ctx->q8_1_cache.add(rot->data, ggml_nbytes(rot), ne0, ggml_nelements(rot) / ne0, /*produced=*/true);
    }
    if (mul == nullptr && q8 == nullptr) {
        return -1;
    }

    const bool ok = ggml_cuda_op_fwht(*cuda_ctx, x, rot, signs, q8);
    GGML_ASSERT(ok);
    return i_rot - i;
}

// ADD (bias) -> SOFTPLUS -> MUL -> [views] -> SIGMOID: the gate chain of the gated delta net (qwen4exp linear
// attention: gate = softplus(alpha + dt_bias) * a, and the sigmoid of the beta rows of the same matvec) in one kernel.
static int ggml_cuda_try_fuse_gdn_gates(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool enabled = getenv("GGML_CUDA_NO_GDN_GATES") == nullptr;
    if (!enabled || !cuda_ctx->stream_in_order() || i + 3 >= cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * add      = cgraph->nodes[i];
    const ggml_tensor * softplus = cgraph->nodes[i + 1];
    ggml_tensor *       mul      = cgraph->nodes[i + 2];
    if (softplus->op != GGML_OP_UNARY || ggml_get_unary_op(softplus) != GGML_UNARY_OP_SOFTPLUS || softplus->src[0] != add ||
            mul->op != GGML_OP_MUL || (mul->src[0] != softplus && mul->src[1] != softplus) || mul->src[0] == mul->src[1]) {
        return 0;
    }
    // the sigmoid, behind views only
    int j = i + 3;
    while (j < cgraph->n_nodes && j <= i + 6 && (cgraph->nodes[j]->op == GGML_OP_VIEW || cgraph->nodes[j]->op == GGML_OP_RESHAPE)) {
        j++;
    }
    if (j >= cgraph->n_nodes || j > i + 6) {
        return 0;
    }
    ggml_tensor * sigmoid = cgraph->nodes[j];
    if (sigmoid->op != GGML_OP_UNARY || ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID) {
        return 0;
    }

    const ggml_tensor * alpha = add->src[0];
    const ggml_tensor * bias  = add->src[1];
    const ggml_tensor * a     = mul->src[0] == softplus ? mul->src[1] : mul->src[0];
    const ggml_tensor * beta  = sigmoid->src[0];

    // nothing but the next node of the chain reads the sum and the softplus
    if (ggml_node_get_use_count(cgraph, i) != 1 || ggml_node_get_use_count(cgraph, i + 1) != 1 ||
            ((add->flags | softplus->flags) & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const int64_t n  = ggml_nelements(mul);
    const int64_t nb = alpha->ne[0];
    for (const ggml_tensor * t : { alpha, bias, a, beta, add, softplus, (const ggml_tensor *) mul, (const ggml_tensor *) sigmoid }) {
        // alpha and beta may be columns apart (views of the rows of one matvec at several tokens)
        if (t->type != GGML_TYPE_F32 || (!ggml_is_contiguous(t) && t != alpha && t != beta)) {
            return 0;
        }
    }
    const bool apart = !ggml_is_contiguous(alpha) || !ggml_is_contiguous(beta);
    if (ggml_cuda_gdn_gates_col_stride(alpha, nb) == 0 || ggml_cuda_gdn_gates_col_stride(beta, nb) == 0) {
        return 0;
    }
    if ((!apart && !ggml_are_same_shape(alpha, add)) || ggml_nelements(add) != n || ggml_nelements(alpha) != n || ggml_nelements(beta) != n || ggml_nelements(sigmoid) != n ||
            ggml_nelements(bias) != nb || ggml_nelements(a) != nb || bias->ne[0] != nb || a->ne[0] != nb || n > (1 << 30)) {
        return 0;
    }

    // a thread reads alpha[e] and beta[e] before it writes gate[e] and the sigmoid[e]: an output may sit exactly on
    // one of them, any other overlap of an output with an input (or of the two outputs) is not handled
    for (const ggml_tensor * out : { (const ggml_tensor *) mul, (const ggml_tensor *) sigmoid }) {
        for (const ggml_tensor * in : { alpha, beta }) {
            if (ggml_cuda_tensors_overlap(in, out) && (apart || in->data != out->data)) {
                return 0;
            }
        }
        if (ggml_cuda_tensors_overlap(bias, out) || ggml_cuda_tensors_overlap(a, out)) {
            return 0;
        }
    }
    if (ggml_cuda_tensors_overlap(mul, sigmoid)) {
        return 0;
    }

    ggml_cuda_op_gdn_gates(*cuda_ctx, alpha, bias, a, mul, sigmoid);
    return j - i;
}

// VIEW -> RMS_NORM -> SCALE on rows of the result of a conv step right behind it (the q and k heads of a linear
// attention layer): in the kernel too, a row is the channels of one of its thread blocks. reads: what the kernel
// reads or stores (n_reads tensors). Returns the number of chains (up to 2) and moves last behind them.
static int ggml_cuda_match_conv_step_norms(const ggml_cgraph * cgraph, int & last, const ggml_tensor * out, const int64_t C, const int64_t T,
        const ggml_tensor * const * reads, const int n_reads, const ggml_tensor ** norm_rms, ggml_tensor ** norm_scale) {
    static const bool norm_enabled = getenv("GGML_CUDA_NO_CONV_STEP_NORM") == nullptr;
    const int64_t     norm_cols = ggml_cuda_ssm_conv_step_norm_cols();
    int               n_norm = 0;
    while (norm_enabled && n_norm < 2 && C % norm_cols == 0 && last + 3 < cgraph->n_nodes) {
        const ggml_tensor * rows = cgraph->nodes[last + 1];
        const ggml_tensor * rms  = cgraph->nodes[last + 2];
        ggml_tensor *       sc   = cgraph->nodes[last + 3];
        if (rows->op != GGML_OP_VIEW || rows->view_src != out || rms->op != GGML_OP_RMS_NORM || rms->src[0] != rows ||
                sc->op != GGML_OP_SCALE || sc->src[0] != rms || !ggml_cuda_can_fuse(cgraph, last + 2, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
            break;
        }
        const ptrdiff_t offs = (const char *) rows->data - (const char *) out->data;
        // the rows of a token are contiguous, a token is C values from the next
        if (rows->type != GGML_TYPE_F32 || rms->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 ||
                rows->nb[0] != sizeof(float) || rows->nb[1] != norm_cols*sizeof(float) || (T > 1 && rows->nb[2] != C*sizeof(float)) ||
                !ggml_is_contiguous(sc) || rows->ne[0] != norm_cols || rows->ne[2] != T || rows->ne[3] != 1 || !ggml_are_same_shape(rows, sc) ||
                offs < 0 || offs % (norm_cols*sizeof(float)) != 0 || (int64_t) (offs / sizeof(float)) + rows->ne[0]*rows->ne[1] > C ||
                ggml_get_op_params_f32(sc, 1) != 0.0f || (rms->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                // as the vectorised RMS_NORM -> SCALE kernel needs it; other forms sum in another order
                !ggml_cuda_is_aligned(rows, 16) || !ggml_cuda_is_aligned(sc, 16)) {
            break;
        }
        // the blocks of the rows write while the others read and write
        bool shared = ggml_cuda_tensors_overlap(sc, out) || (n_norm > 0 && ggml_cuda_tensors_overlap(sc, norm_scale[0]));
        for (int r = 0; r < n_reads; ++r) {
            shared = shared || ggml_cuda_tensors_overlap(sc, reads[r]);
        }
        if (shared) {
            break;
        }
        norm_rms[n_norm]   = rms;
        norm_scale[n_norm] = sc;
        n_norm++;
        last += 3;
    }
    return n_norm;
}

// The conv of a linear attention layer in the replay form of a recurrent rollback (build_conv_state_replay), at a few
// tokens, from its first node i:
//   GET_ROWS(history, window columns) -> .. -> CONCAT(window, x) -> VIEW (tail) -> .. -> CPY (tail to the history)
//   -> .. -> CONT(TRANSPOSE(CONCAT)) -> SSM_CONV -> SILU [-> VIEW -> RMS_NORM -> SCALE, twice]
// One kernel at the CONT node reads the window columns from the history and the new inputs, stores the tail and
// writes the results; the GET_ROWS, the CONCAT and the CPY launch nothing. The nodes between them keep their place:
// none of them may write what the kernel reads later than its own nodes did, nor read the history that it stores later.
static bool ggml_cuda_match_conv_replay(const ggml_cgraph * cgraph, int i, ggml_cuda_conv_replay_plan & p) {
    static const bool enabled = getenv("GGML_CUDA_NO_CONV_STEP") == nullptr && getenv("GGML_CUDA_NO_CONV_REPLAY") == nullptr;
    const int n = cgraph->n_nodes;
    if (!enabled || i + 6 >= n) {
        return false;
    }
    const auto is_kernel = [&](const int k) {
        return !ggml_cuda_is_view_or_noop(cgraph->nodes[k]) && (cgraph->nodes[k]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    };

    const ggml_tensor * g = cgraph->nodes[i];
    if (g->op != GGML_OP_GET_ROWS || g->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * hist = g->src[0];
    const ggml_tensor * win  = g->src[1];
    const int64_t       C    = hist->ne[0];
    const int64_t       K1   = win->ne[0];
    if (win->type != GGML_TYPE_I32 || !ggml_is_contiguous(win) || ggml_nelements(win) != K1 || !ggml_cuda_ssm_conv_step_supported(K1 + 1) ||
            hist->type != GGML_TYPE_F32 || hist->nb[0] != sizeof(float) || hist->nb[1] != C*sizeof(float) || hist->ne[2] != 1 || hist->ne[3] != 1 ||
            g->ne[0] != C || g->ne[1] != K1 || ggml_nelements(g) != C*K1 || ggml_node_get_use_count(cgraph, i) != 1) {
        return false;
    }

    // the CONCAT of the window and the new inputs
    int i_cc = -1;
    for (int k = i + 1; k < n && k <= i + 8 && i_cc < 0; ++k) {
        if (cgraph->nodes[k]->op == GGML_OP_CONCAT && cgraph->nodes[k]->src[0] == g) {
            i_cc = k;
        }
    }
    if (i_cc < 0) {
        return false;
    }
    const ggml_tensor * cc  = cgraph->nodes[i_cc];
    const ggml_tensor * xin = cc->src[1];
    const int64_t       T   = xin->ne[1];
    if (ggml_get_op_params_i32(cc, 0) != 1 || cc->type != GGML_TYPE_F32 || T < 1 || T > ggml_cuda_ssm_conv_step_max_tokens() ||
            cc->ne[0] != C || cc->ne[1] != K1 + T || ggml_nelements(cc) != C*(K1 + T) || !ggml_is_contiguous(cc) ||
            xin->type != GGML_TYPE_F32 || xin->ne[0] != C || ggml_nelements(xin) != C*T || xin->nb[0] != sizeof(float) ||
            xin->nb[1] % sizeof(float) != 0) {
        return false;
    }

    // its tail, copied to the history: the next kernel
    int i_cpy = i_cc + 1;
    while (i_cpy < n && !is_kernel(i_cpy)) {
        i_cpy++;
    }
    if (i_cpy >= n || i_cpy > i_cc + 8) {
        return false;
    }
    const ggml_tensor * cpy = cgraph->nodes[i_cpy];
    if (cpy->op != GGML_OP_CPY) {
        return false;
    }
    const ggml_tensor * tail     = cpy->src[0];
    ggml_tensor *       hist_dst = cpy->src[1];
    const int64_t       n_dst    = tail->ne[1];
    int                 i_tail   = -1;
    for (int k = i_cc + 1; k < i_cpy; ++k) {
        if (cgraph->nodes[k] == tail) {
            i_tail = k;
        }
    }
    if (i_tail < 0 || tail->op != GGML_OP_VIEW || tail->view_src != cc || n_dst < 1 || n_dst > K1 + T || tail->ne[0] != C ||
            ggml_nelements(tail) != C*n_dst || tail->nb[0] != sizeof(float) || tail->nb[1] != cc->nb[1] ||
            tail->view_offs != (size_t) (K1 + T - n_dst)*cc->nb[1] || ggml_node_get_use_count(cgraph, i_tail) != 1 ||
            hist_dst->type != GGML_TYPE_F32 || hist_dst->ne[0] != C || hist_dst->ne[1] != n_dst || ggml_nelements(hist_dst) != C*n_dst ||
            hist_dst->nb[0] != sizeof(float) || hist_dst->nb[1] != C*sizeof(float)) {
        return false;
    }

    // the transposed window, made contiguous for the conv
    int i_cont = -1;
    for (int k = i_cpy + 1; k < n && k <= i_cpy + 96 && i_cont < 0; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        if (t->op == GGML_OP_CONT && t->src[0]->op == GGML_OP_TRANSPOSE && t->src[0]->src[0] == cc) {
            i_cont = k;
        }
    }
    if (i_cont < 1 || cgraph->nodes[i_cont - 1] != cgraph->nodes[i_cont]->src[0]) {
        return false;
    }
    const ggml_tensor * cont = cgraph->nodes[i_cont];
    // the window is read by its tail and the transpose, the transpose by the CONT, the CONT by the conv
    if (ggml_node_get_use_count(cgraph, i_cc) != 2 || ggml_node_get_use_count(cgraph, i_cont - 1) != 1 ||
            ggml_node_get_use_count(cgraph, i_cont) != 1 || cont->type != GGML_TYPE_F32) {
        return false;
    }
    int j = i_cont + 1;
    while (j < n && !is_kernel(j)) {
        j++;
    }
    if (j + 1 >= n) {
        return false;
    }
    const ggml_tensor * conv = cgraph->nodes[j];
    ggml_tensor *       out  = cgraph->nodes[j + 1];
    if (conv->op != GGML_OP_SSM_CONV || conv->src[0] != cont || conv->type != GGML_TYPE_F32 || conv->ne[0] != C || conv->ne[1] != T ||
            ggml_nelements(conv) != C*T || ggml_node_get_use_count(cgraph, j) != 1 ||
            out->op != GGML_OP_UNARY || ggml_get_unary_op(out) != GGML_UNARY_OP_SILU || out->src[0] != conv ||
            out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out)) {
        return false;
    }
    const ggml_tensor * w = conv->src[1];
    if (w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || w->ne[0] != K1 + 1 || w->ne[1] != C || ggml_nelements(w) != (K1 + 1)*C) {
        return false;
    }

    // a thread reads the window of its channel before it stores it: the history is stored in place (the columns of a
    // channel are C values apart in both) or apart; nothing else may share memory
    if (ggml_cuda_tensors_overlap(hist_dst, hist) && ((const char *) hist_dst->data - (const char *) hist->data) % (ptrdiff_t) (C*sizeof(float)) != 0) {
        return false;
    }
    const ggml_tensor * reads[] = { hist, hist_dst, xin, w, win };
    for (const ggml_tensor * r : reads) {
        if (ggml_cuda_tensors_overlap(out, r) || (r != hist && r != hist_dst && ggml_cuda_tensors_overlap(hist_dst, r))) {
            return false;
        }
    }
    // the kernels in between: none writes what the kernel reads at the CONT, none reads the history it stores there
    for (int k = i + 1; k < i_cont; ++k) {
        if (!is_kernel(k) || (k >= i_cc && k <= i_cpy)) {
            continue;
        }
        const ggml_tensor * t = cgraph->nodes[k];
        // (the new inputs are made between the GET_ROWS and the CONCAT)
        if (ggml_cuda_tensors_overlap(t, hist) || ggml_cuda_tensors_overlap(t, hist_dst) || (k > i_cc && ggml_cuda_tensors_overlap(t, xin)) ||
                ggml_cuda_tensors_overlap(t, win) || ggml_cuda_tensors_overlap(t, w)) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC && k > i_cpy; ++s) {
            if (t->src[s] != nullptr && t->src[s]->data != nullptr && ggml_cuda_tensors_overlap(t->src[s], hist_dst)) {
                return false;
            }
        }
    }

    p        = ggml_cuda_conv_replay_plan();
    p.last   = j + 1;
    p.n_norm = ggml_cuda_match_conv_step_norms(cgraph, p.last, out, C, T, reads, 5, p.norm_rms, p.norm_scale);
    p.i_cc   = i_cc;
    p.i_cpy  = i_cpy;
    p.i_cont = i_cont;
    p.hist = hist; p.win_cols = win; p.xin = xin; p.w = w; p.hist_dst = hist_dst; p.out = out;
    return true;
}

// Three GET_ROWS of F32 rows by the same index with only views between them (the pending k, v and gates of a delta net
// cell in the replay form of a recurrent rollback, 30 cells a step): one launch. Returns the nodes to skip.
static int ggml_cuda_try_fuse_get_rows3(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool enabled = getenv("GGML_CUDA_NO_GET_ROWS3") == nullptr;
    ggml_tensor * g[3] = { cgraph->nodes[i], nullptr, nullptr };
    if (!enabled || g[0]->op != GGML_OP_GET_ROWS) {
        return 0;
    }
    const auto is_view = [](const ggml_tensor * t) {
        return ggml_is_empty(t) || t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW ||
               t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
    };
    int n = 1;
    int last = i;
    for (int j = i + 1; j < cgraph->n_nodes && j <= i + 24 && n < 3; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_GET_ROWS) {
            g[n++] = t;
            last = j;
        } else if (!is_view(t)) {
            return 0;
        }
    }
    if (n < 3) {
        return 0;
    }
    const auto begin = [](const ggml_tensor * t) { return (const char *) t->data; };
    for (int a = 0; a < 3; ++a) {
        const ggml_tensor * x   = g[a]->src[0];
        const ggml_tensor * idx = g[a]->src[1];
        if (x->type != GGML_TYPE_F32 || g[a]->type != GGML_TYPE_F32 || idx->type != GGML_TYPE_I32 ||
                idx->data != g[0]->src[1]->data || idx->ne[0] != g[0]->src[1]->ne[0] || ggml_n_dims(idx) > 1 ||
                x->ne[2] != 1 || x->ne[3] != 1 || x->nb[0] != sizeof(float) || x->nb[1] % sizeof(float) != 0 ||
                g[a]->ne[0] != x->ne[0] || g[a]->ne[1] != idx->ne[0] || g[a]->ne[2] != 1 || g[a]->ne[3] != 1 ||
                g[a]->nb[0] != sizeof(float) || g[a]->nb[1] % sizeof(float) != 0 ||
                g[a]->ne[0] > (1 << 24) || g[a]->ne[1] > 65535 ||
                x->data == nullptr || g[a]->data == nullptr) {
            return 0;
        }
        // a result is no input of the three
        for (int b = 0; b < 3; ++b) {
            const ggml_tensor * y = g[b]->src[0];
            const bool apart = begin(g[a]) + g[a]->nb[1]*g[a]->ne[1] <= begin(y) || begin(y) + y->nb[1]*y->ne[1] <= begin(g[a]);
            const ggml_tensor * ib = g[b]->src[1];
            const bool apart_idx = begin(g[a]) + g[a]->nb[1]*g[a]->ne[1] <= begin(ib) || begin(ib) + ggml_nbytes(ib) <= begin(g[a]);
            if (!apart || !apart_idx) {
                return 0;
            }
        }
    }
    ggml_cuda_op_get_rows3(*cuda_ctx, g);
    return last - i;
}

// CONCAT(a, b, dim 0) -> TRANSPOSE -> CONT -> GET_ROWS(., rows) -> TRANSPOSE -> CONT on F32 [n, T] tensors: the rows of
// [a | b] in the order of an index (the logits of a head split in two tensors, llama_model_qwen4exp::graph::build_head)
// in one gather. Returns the nodes to skip.
static bool ggml_cuda_match_concat_gather0(const ggml_cgraph * cgraph, int i) {
    static const bool enabled = getenv("GGML_CUDA_NO_CONCAT_GATHER0") == nullptr;
    if (!enabled || i + 5 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * cc  = cgraph->nodes[i];
    const ggml_tensor * tr0 = cgraph->nodes[i + 1];
    const ggml_tensor * ct0 = cgraph->nodes[i + 2];
    const ggml_tensor * gr  = cgraph->nodes[i + 3];
    const ggml_tensor * tr1 = cgraph->nodes[i + 4];
    const ggml_tensor * dst = cgraph->nodes[i + 5];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 0 ||
            tr0->op != GGML_OP_TRANSPOSE || tr0->src[0] != cc || ct0->op != GGML_OP_CONT || ct0->src[0] != tr0 ||
            gr->op != GGML_OP_GET_ROWS || gr->src[0] != ct0 ||
            tr1->op != GGML_OP_TRANSPOSE || tr1->src[0] != gr || dst->op != GGML_OP_CONT || dst->src[0] != tr1) {
        return false;
    }
    const ggml_tensor * a    = cc->src[0];
    const ggml_tensor * b    = cc->src[1];
    const ggml_tensor * rows = gr->src[1];
    const int64_t n = a->ne[0] + b->ne[0];
    const int64_t T = a->ne[1];
    if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || rows->type != GGML_TYPE_I32 ||
            ggml_n_dims(a) > 2 || ggml_n_dims(b) > 2 || ggml_n_dims(rows) > 1 || b->ne[1] != T ||
            a->nb[0] != sizeof(float) || b->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
            a->nb[1] % sizeof(float) != 0 || b->nb[1] % sizeof(float) != 0 || dst->nb[1] % sizeof(float) != 0 ||
            rows->ne[0] != n || dst->ne[0] != n || dst->ne[1] != T || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            n >= (1ll << 31) || T > 65535) {
        return false;
    }
    // nothing else reads the nodes in between
    for (int j = i + 1; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC && t->src[s] != nullptr; ++s) {
            const ggml_tensor * x = t->src[s];
            const bool chain = (j == i + 1 && x == cc) || (j == i + 2 && x == tr0) || (j == i + 3 && x == ct0) ||
                               (j == i + 4 && x == gr) || (j == i + 5 && x == tr1);
            if (!chain && (x == cc || x == tr0 || x == ct0 || x == gr || x == tr1)) {
                return false;
            }
        }
    }
    return true;
}

static int ggml_cuda_try_fuse_concat_gather0(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_match_concat_gather0(cgraph, i)) {
        return 0;
    }
    const ggml_tensor * a    = cgraph->nodes[i]->src[0];
    const ggml_tensor * b    = cgraph->nodes[i]->src[1];
    const ggml_tensor * rows = cgraph->nodes[i + 3]->src[1];
    ggml_tensor *       dst  = cgraph->nodes[i + 5];
    if (a->data == nullptr || b->data == nullptr || rows->data == nullptr || dst->data == nullptr) {
        return 0;
    }
    // the result is not written over what the kernel reads (ggml_cuda_fusion_add_alloc_deps keeps them apart)
    const auto apart = [dst](const ggml_tensor * x) {
        const char * d0 = (const char *) dst->data;
        const char * x0 = (const char *) x->data;
        return d0 + ggml_nbytes(dst) <= x0 || x0 + ggml_nbytes(x) <= d0;
    };
    if (!apart(a) || !apart(b) || !apart(rows)) {
        return 0;
    }
    ggml_cuda_op_concat_gather0(*cuda_ctx, a, b, rows, dst);
    return 5;
}

// the nodes of a planned conv replay: its first node plans it
static int ggml_cuda_try_fuse_conv_replay(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (cuda_ctx->deps_active) {
        return 0;
    }
    ggml_cuda_conv_replay_plan & p = cuda_ctx->conv_replay;
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_GET_ROWS:
            if (p.i_cc < 0 && cuda_ctx->stream_in_order() && ggml_cuda_match_conv_replay(cgraph, i, p)) {
                // without norms to take in, the tiled kernel (ggml_cuda_try_fuse_ssm_conv_hist) does the same work
                if (p.n_norm == 0) {
                    if (const int n = ggml_cuda_try_fuse_ssm_conv_hist(cuda_ctx, cgraph, i)) {
                        p = ggml_cuda_conv_replay_plan();
                        return n;
                    }
                }
                return GGML_CUDA_FUSE_SKIP_NODE;
            }
            return 0;
        case GGML_OP_CONCAT:
            return p.i_cc == i ? p.i_cpy - i : 0;
        case GGML_OP_CONT:
            if (p.i_cc >= 0 && p.i_cont == i) {
                const int n = p.last - i;
                ggml_cuda_op_ssm_conv_step(*cuda_ctx, p.hist, p.xin, p.w, p.hist_dst, p.out, true, p.n_norm, p.norm_rms, p.norm_scale, p.win_cols);
                p = ggml_cuda_conv_replay_plan();
                return n;
            }
            return 0;
        default:
            return 0;
    }
}

// CONCAT(state, x^T) -> VIEW -> VIEW -> CPY -> [nodes without a kernel] -> SSM_CONV [-> SILU] at one token (the conv of
// a linear attention layer, build_conv_state_at): the window of each channel is its state and the new input, the CPY
// stores the window without its first column as the new state, the conv reads the window. One kernel reads the state,
// writes the result and the new state; the concatenated window has no other reader and is not written.
static int ggml_cuda_try_fuse_conv_step(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool enabled = getenv("GGML_CUDA_NO_CONV_STEP") == nullptr;
    if (!enabled || i + 4 >= cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * cc   = cgraph->nodes[i];
    const ggml_tensor * tail = cgraph->nodes[i + 1];
    ggml_tensor *       cell = cgraph->nodes[i + 2];
    const ggml_tensor * cpy  = cgraph->nodes[i + 3];

    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 0 || cc->type != GGML_TYPE_F32 || !ggml_is_contiguous(cc)) {
        return 0;
    }

    const ggml_tensor * state = cc->src[0];
    const ggml_tensor * xin   = cc->src[1];

    const int64_t K1 = state->ne[0];
    const int64_t C  = cc->ne[1];
    // the new inputs of a channel: one per token
    const int64_t T  = xin->ne[0];

    if (T < 1 || T > ggml_cuda_ssm_conv_step_max_tokens() ||
            cc->ne[0] != K1 + T || cc->ne[2] != 1 || cc->ne[3] != 1 || !ggml_cuda_ssm_conv_step_supported(K1 + 1) ||
            state->type != GGML_TYPE_F32 || !ggml_is_contiguous(state) || state->ne[1] != C || ggml_nelements(state) != K1*C ||
            xin->type != GGML_TYPE_F32 || xin->ne[1] != C || ggml_nelements(xin) != C*T ||
            xin->nb[0] % sizeof(float) != 0 || xin->nb[1] % sizeof(float) != 0) {
        return 0;
    }
    // the window without its first T columns, copied to the state
    if (tail->op != GGML_OP_VIEW || tail->view_src != cc || tail->view_offs != T*sizeof(float) || tail->ne[0] != K1 ||
            tail->ne[1] != C || ggml_nelements(tail) != K1*C || tail->nb[0] != sizeof(float) || tail->nb[1] != cc->nb[1] ||
            cell->op != GGML_OP_VIEW || cell->type != GGML_TYPE_F32 || !ggml_is_contiguous(cell) || ggml_nelements(cell) != K1*C ||
            cpy->op != GGML_OP_CPY || cpy->src[0] != tail || cpy->src[1] != cell) {
        return 0;
    }

    int j = i + 4;
    while (j < cgraph->n_nodes && (ggml_cuda_is_view_or_noop(cgraph->nodes[j]) || (cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0)) {
        j++;
    }
    if (j >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * conv = cgraph->nodes[j];
    if (conv->op != GGML_OP_SSM_CONV || conv->src[0] != cc || conv->type != GGML_TYPE_F32 || conv->ne[0] != C ||
            conv->ne[1] != T || ggml_nelements(conv) != C*T) {
        return 0;
    }
    const ggml_tensor * w = conv->src[1];
    if (w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || w->ne[0] != K1 + 1 || w->ne[1] != C || ggml_nelements(w) != (K1 + 1)*C) {
        return 0;
    }
    // the window is read by its tail and the conv, the tail by the copy
    if (ggml_node_get_use_count(cgraph, i) != 2 || ggml_node_get_use_count(cgraph, i + 1) != 1) {
        return 0;
    }

    int           last = j;
    ggml_tensor * out  = cgraph->nodes[j];
    bool          silu = false;
    if (j + 1 < cgraph->n_nodes && cgraph->nodes[j + 1]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[j + 1]) == GGML_UNARY_OP_SILU &&
            cgraph->nodes[j + 1]->src[0] == conv && ggml_node_get_use_count(cgraph, j) == 1) {
        last = j + 1;
        out  = cgraph->nodes[j + 1];
        silu = true;
    }
    if (out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out)) {
        return 0;
    }

    // a thread reads the state of its channel before it writes the new one in place; nothing else may share memory
    if ((cell->data != state->data && ggml_cuda_tensors_overlap(cell, state)) || ggml_cuda_tensors_overlap(cell, xin) ||
            ggml_cuda_tensors_overlap(cell, w) || ggml_cuda_tensors_overlap(out, state) || ggml_cuda_tensors_overlap(out, cell) ||
            ggml_cuda_tensors_overlap(out, xin) || ggml_cuda_tensors_overlap(out, w)) {
        return 0;
    }

    const ggml_tensor * norm_rms[2];
    ggml_tensor *       norm_scale[2];
    const ggml_tensor * reads[] = { state, cell, xin, w };
    const int           n_norm  = ggml_cuda_match_conv_step_norms(cgraph, last, out, C, T, reads, 4, norm_rms, norm_scale);

    // without norms to take in, the tiled kernel does the same work and has no limit on the tokens
    if (n_norm == 0) {
        if (const int n = ggml_cuda_try_fuse_ssm_conv_state(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    ggml_cuda_op_ssm_conv_step(*cuda_ctx, state, xin, w, cell, out, silu, n_norm, norm_rms, norm_scale);
    return last - i;
}

// The weighted sum of the routed experts (MUL -> VIEWs -> ADDs at node i) whose only reader is the ADD of a shared-expert
// tail that dsv4_hc_post_norm_f32 takes in, at one token: the kernel of the tail can make the sum per column, in the
// order of moe_weighted_reduction_f32. tail_idx: the first node of the tail, j: its hc_post node.
static bool ggml_cuda_match_reduction_tail(const ggml_cgraph * cgraph, int i, const ggml_cuda_moe_weighted_reduction_match & match,
        ggml_cuda_shexp_tail_match & tail, int & tail_idx) {
    static const bool enabled = getenv("GGML_CUDA_NO_REDUCTION_TAIL") == nullptr;
    const int o = i + match.node_count - 1;
    if (!enabled || !ggml_cuda_shexp_tail_enabled() || ggml_node_get_use_count(cgraph, o) != 1 ||
            (match.dst->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    // the shared expert lies between: its projections, each with the rotation of its input (4 nodes) or without
    for (int t = o + 1; t < cgraph->n_nodes && t <= o + 20; ++t) {
        if (ggml_cuda_match_shexp_tail(cgraph, t, tail)) {
            if (tail.x_add == match.dst && ggml_cuda_match_hc_post_norm(cgraph, tail.j)) {
                tail_idx = t;
                return true;
            }
            return false;
        }
    }
    return false;
}

// Leaves the sum to the kernel of the tail if that kernel can run: then nothing is launched at the nodes of the sum.
static bool ggml_cuda_try_defer_reduction(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i,
        const ggml_cuda_moe_weighted_reduction_match & match) {
    if (!cuda_ctx->stream_in_order() || cuda_ctx->deps_active || cuda_ctx->deferred_reduction.tail_idx >= 0) {
        return false;
    }

    // the tail may lie behind the part of the graph the caller shows to the matchers
    const int n_nodes = cgraph->n_nodes;
    cgraph->n_nodes = std::max(n_nodes, cuda_ctx->n_nodes_all);

    ggml_cuda_deferred_reduction red;
    red.experts      = match.experts;
    red.expert_scale = match.expert_scale;
    red.weights      = match.weights;
    red.dst          = match.dst;

    ggml_cuda_shexp_tail_match tail;
    const bool ok = ggml_cuda_match_reduction_tail(cgraph, i, match, tail, red.tail_idx) &&
                    ggml_cuda_can_hc_post_norm(cgraph, tail.j, tail.x_add, tail.x_mul, tail.x_gate, &red);
    cgraph->n_nodes = n_nodes;

    if (ok) {
        cuda_ctx->deferred_reduction = red;
    }
    return ok;
}

static int ggml_cuda_try_fuse_qwen4_hc(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_ADD:
            return ggml_cuda_try_fuse_gdn_gates(cuda_ctx, cgraph, i);
        case GGML_OP_CONCAT:
            return ggml_cuda_try_fuse_conv_step(cuda_ctx, cgraph, i);
        case GGML_OP_MUL: {
            const int n = ggml_cuda_try_fuse_hadamard_input(cuda_ctx, cgraph, i);
            return n > 0 ? n : 0;
        }
        case GGML_OP_GET_ROWS: {
            const int n = ggml_cuda_try_fuse_tier_lookup_stacks(cuda_ctx, cgraph, i);
            return n > 0 ? n : ggml_cuda_try_fuse_get_rows_cast(cuda_ctx, cgraph, i);
        }
        case GGML_OP_MUL_MAT_ID:
            return ggml_cuda_try_fuse_tier_stacks(cuda_ctx, cgraph, i);
        case GGML_OP_SCALE:
            return ggml_cuda_try_fuse_hc_scale_silu(cuda_ctx, cgraph, i);
        case GGML_OP_UNARY: {
            const int n = ggml_cuda_try_fuse_shexp_tail_hc_post(cuda_ctx, cgraph, i);
            return n > 0 ? n : ggml_cuda_try_fuse_hc_post_gate(cuda_ctx, cgraph, i);
        }
        default:
            return 0;
    }
}

// RMS_NORM -> MUL (gamma) -> [views] -> SIGMOID(z) or SILU(z) -> MUL: the normed output of the gated delta net times
// the gate of its layer, the input of a quantised matvec, in one kernel (rms_norm_mul_silu_f32).
static int ggml_cuda_try_fuse_rms_mul_silu(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool enabled = getenv("GGML_CUDA_NO_RMS_MUL_SILU") == nullptr;
    if (!enabled || i + 3 >= cgraph->n_nodes || !ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        return 0;
    }
    const ggml_tensor * rms = cgraph->nodes[i];
    const ggml_tensor * mul = cgraph->nodes[i + 1];

    int u = i + 2;
    while (u < cgraph->n_nodes && u <= i + 6 && ggml_cuda_is_view_or_noop(cgraph->nodes[u])) {
        u++;
    }
    if (u + 1 >= cgraph->n_nodes || u > i + 6) {
        return 0;
    }
    const ggml_tensor * silu = cgraph->nodes[u];
    ggml_tensor *       dst  = cgraph->nodes[u + 1];
    if (silu->op != GGML_OP_UNARY || dst->op != GGML_OP_MUL ||
            (ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU && ggml_get_unary_op(silu) != GGML_UNARY_OP_SIGMOID) ||
            !((dst->src[0] == mul && dst->src[1] == silu) || (dst->src[0] == silu && dst->src[1] == mul)) ||
            ggml_node_get_use_count(cgraph, i) != 1 || ggml_node_get_use_count(cgraph, i + 1) != 1 ||
            ggml_node_get_use_count(cgraph, u) != 1 || ((rms->flags | mul->flags | silu->flags) & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    const ggml_tensor * x     = rms->src[0];
    const ggml_tensor * gamma = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    const ggml_tensor * z     = silu->src[0];
    if (!ggml_cuda_rms_norm_mul_silu_supported(rms, mul, z, dst)) {
        return 0;
    }
    // a thread reads its values before it writes them, a row is read by its own warp only
    if (ggml_cuda_tensors_overlap(dst, x) || ggml_cuda_tensors_overlap(dst, gamma) || ggml_cuda_tensors_overlap(dst, z)) {
        return 0;
    }

    // -> RESHAPE -> MUL (signs) -> RESHAPE -> MUL_MAT (Hadamard): the rotation of the input of the weight that reads the
    // gated rows (build_hadamard_input), in the same kernel. Nothing else reads the gated rows, which are not written.
    static const bool fwht_enabled = getenv("GGML_CUDA_NO_RMS_MUL_SILU_FWHT") == nullptr;
    const int v = u + 2;
    if (fwht_enabled && v + 3 < cgraph->n_nodes) {
        const ggml_tensor * rs   = cgraph->nodes[v];
        const ggml_tensor * sg   = cgraph->nodes[v + 1];
        const ggml_tensor * rs2  = cgraph->nodes[v + 2];
        ggml_tensor *       rot  = cgraph->nodes[v + 3];
        const ggml_tensor * sgns = sg->op == GGML_OP_MUL ? sg->src[1] : nullptr;
        bool ok = rs->op == GGML_OP_RESHAPE && rs->src[0] == dst && sg->op == GGML_OP_MUL && sg->src[0] == rs &&
                  rs2->op == GGML_OP_RESHAPE && rs2->src[0] == sg && rot->op == GGML_OP_MUL_MAT && rot->src[1] == rs2 &&
                  ggml_cuda_op_mul_mat_use_fwht(rot) && sg->type == GGML_TYPE_F32 && ggml_are_same_shape(sg, rs) &&
                  ggml_is_vector(sgns) && sgns->ne[0] == rs->ne[0] &&
                  ggml_cuda_rms_norm_mul_silu_fwht_supported(rms, rot, sgns);
        for (int k = u + 1; ok && k <= v + 2; ++k) {
            ok = ggml_node_get_use_count(cgraph, k) == 1 && (cgraph->nodes[k]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
        }
        // a block reads its rows of the inputs before it writes its row of the result, others may still read theirs
        ok = ok && !ggml_cuda_tensors_overlap(rot, x) && !ggml_cuda_tensors_overlap(rot, gamma) &&
             !ggml_cuda_tensors_overlap(rot, z) && !ggml_cuda_tensors_overlap(rot, sgns);
        if (ok) {
            void *        q8r  = nullptr;
            const int64_t ne0r = ggml_cuda_q8_1_wanted_ne0(cuda_ctx, cgraph, v + 3);
            if (ne0r > 0 && ne0r % MATRIX_ROW_PADDING == 0 && rot->ne[0] % QK8_1 == 0) {
                q8r = cuda_ctx->q8_1_cache.add(rot->data, ggml_nbytes(rot), ne0r, ggml_nelements(rot) / ne0r, /*produced=*/true);
            }
            ggml_cuda_op_rms_norm_mul_silu_fwht(*cuda_ctx, rms, mul, z, rot, sgns, q8r, ggml_get_unary_op(silu) == GGML_UNARY_OP_SILU);
            return v + 3 - i;
        }
    }

    void *        q8  = nullptr;
    const int64_t ne0 = ggml_cuda_q8_1_wanted_ne0(cuda_ctx, cgraph, u + 1);
    if (ne0 > 0 && ne0 % MATRIX_ROW_PADDING == 0) {
        q8 = cuda_ctx->q8_1_cache.add(dst->data, ggml_nbytes(dst), ne0, ggml_nelements(dst) / ne0, /*produced=*/true);
    }
    ggml_cuda_op_rms_norm_mul_silu(*cuda_ctx, rms, mul, z, dst, q8, ggml_get_unary_op(silu) == GGML_UNARY_OP_SILU);
    return u + 1 - i;
}
// fork: SHORT_CONV and the nodes that store its new state in the cache, which the kernel of the op writes itself (short-conv.cuh):
//   without rollback snapshots:  the CPY of the state part of the result into the cells
//   with them:                   [CONT of a strided x ->] CONCAT(past, x^T) -> SET_ROWS of its last windows into the slots
// The cache gets the same values. GGML_CUDA_SHORT_CONV_STATE_FUSE_DISABLE=1 and GGML_CUDA_SHORT_CONV_SNAP_FUSE_DISABLE=1 keep
// the nodes
static int ggml_cuda_try_fuse_short_conv_store(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_SHORT_CONV || !ggml_cuda_short_conv_supported(node)) {
        return 0;
    }

    static const auto env_is_set = [](const char * name) {
        const char * env = getenv(name);
        return env != nullptr && atoi(env) != 0;
    };
    static const bool fuse_state     = !env_is_set("GGML_CUDA_SHORT_CONV_STATE_FUSE_DISABLE");
    static const bool fuse_snapshots = !env_is_set("GGML_CUDA_SHORT_CONV_SNAP_FUSE_DISABLE");

    // the next node with a kernel, n_nodes if there is none. A node that is not computed must not be stored either
    const auto next_kernel = [&](int j) {
        do {
            ++j;
        } while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j]));
        return j < cgraph->n_nodes && (cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ? cgraph->n_nodes : j;
    };

    int j = next_kernel(i);
    if (j >= cgraph->n_nodes) {
        return 0;
    }
    if (fuse_state && ggml_cuda_short_conv_state_store_matches(node, cgraph->nodes[j])) {
        ggml_cuda_op_short_conv(*cuda_ctx, node, cgraph->nodes[j]);
        return j - i;
    }

    if (!fuse_snapshots) {
        return 0;
    }
    const ggml_tensor * xc = node->src[1];
    if (cgraph->nodes[j]->op == GGML_OP_CONT && cgraph->nodes[j]->src[0] == node->src[1] && ggml_node_get_use_count(cgraph, j) == 1) {
        xc = cgraph->nodes[j];
        j  = next_kernel(j);
        if (j >= cgraph->n_nodes) {
            return 0;
        }
    }
    const int k = next_kernel(j);
    // the join is read by the view of its windows alone
    if (k < cgraph->n_nodes && ggml_node_get_use_count(cgraph, j) == 1 &&
            ggml_cuda_short_conv_snapshots_match(node, xc, cgraph->nodes[j], cgraph->nodes[k])) {
        ggml_cuda_op_short_conv_snapshots(*cuda_ctx, node, cgraph->nodes[k]);
        return k - i;
    }
    return 0;
}

// keeps the inputs of ggml_cuda_try_fuse_rms_mul_silu at node i allocated until the last node that its kernel may write
static void ggml_cuda_rms_mul_silu_alloc_deps(const ggml_cgraph * cgraph, int i, ggml_backend_graph_optimize_params * params) {
    int u = i + 2;
    while (u < cgraph->n_nodes && u <= i + 6 && ggml_cuda_is_view_or_noop(cgraph->nodes[u])) {
        u++;
    }
    if (u + 1 >= cgraph->n_nodes || u > i + 6) {
        return;
    }
    const ggml_tensor * rms  = cgraph->nodes[i];
    const ggml_tensor * mul  = cgraph->nodes[i + 1];
    const ggml_tensor * silu = cgraph->nodes[u];
    ggml_tensor *       last = cgraph->nodes[u + 1];
    if (mul->op != GGML_OP_MUL || (mul->src[0] != rms && mul->src[1] != rms) || silu->op != GGML_OP_UNARY || last->op != GGML_OP_MUL ||
            (ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU && ggml_get_unary_op(silu) != GGML_UNARY_OP_SIGMOID) ||
            !((last->src[0] == mul && last->src[1] == silu) || (last->src[0] == silu && last->src[1] == mul)) ||
            !ggml_cuda_rms_norm_mul_silu_supported(rms, mul, silu->src[0], last)) {
        return;
    }
    if (u + 5 < cgraph->n_nodes && cgraph->nodes[u + 5]->op == GGML_OP_MUL_MAT && cgraph->nodes[u + 5]->src[1] == cgraph->nodes[u + 4] &&
            cgraph->nodes[u + 4]->op == GGML_OP_RESHAPE && cgraph->nodes[u + 4]->src[0] == cgraph->nodes[u + 3] &&
            cgraph->nodes[u + 3]->op == GGML_OP_MUL && cgraph->nodes[u + 3]->src[0] == cgraph->nodes[u + 2] &&
            cgraph->nodes[u + 2]->op == GGML_OP_RESHAPE && cgraph->nodes[u + 2]->src[0] == last) {
        last = cgraph->nodes[u + 5];
    }
    params->add_alloc_dep(params->user_data, rms->src[0], last);
    params->add_alloc_dep(params->user_data, silu->src[0], last);
}

// try and fuse nodes and return the number of nodes to skip
int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (cuda_ctx->deferred_reduction.tail_idx >= 0 && i >= cuda_ctx->deferred_reduction.tail_idx) {
        // a weighted sum of routed experts that was left to the kernel of the tail starting here
        const ggml_cuda_deferred_reduction red = cuda_ctx->deferred_reduction;
        cuda_ctx->deferred_reduction = ggml_cuda_deferred_reduction();
        if (i == red.tail_idx) {
            if (int n = ggml_cuda_try_fuse_shexp_tail_hc_post(cuda_ctx, cgraph, i, &red)) {
                return n;
            }
        }
        // that kernel does not run after all: the sum now, before its reader
        ggml_cuda_op_moe_weighted_reduction(*cuda_ctx, red.experts, red.expert_scale, red.weights, red.dst);
    }

    // first: the nodes of a planned conv replay take no other fusion
    if (int n = ggml_cuda_try_fuse_conv_replay(cuda_ctx, cgraph, i)) {
        return n;
    }
    if (int n = ggml_cuda_try_fuse_get_rows3(cuda_ctx, cgraph, i)) {
        return n;
    }
    if (int n = ggml_cuda_try_fuse_concat_gather0(cuda_ctx, cgraph, i)) {
        return n;
    }
    if (int n = ggml_cuda_try_fuse_inkling2(cuda_ctx, cgraph, i)) {
        return n;
    }
    if (int n = ggml_cuda_try_fuse_short_conv_store(cuda_ctx, cgraph, i)) {
        return n;
    }
    if (int n = ggml_cuda_try_fuse_qwen4_hc(cuda_ctx, cgraph, i)) {
        return n;
    }

    ggml_tensor * node = cgraph->nodes[i];

    if (node->op == GGML_OP_GET_ROWS) {
        if (int n = ggml_cuda_try_fuse_ssm_conv_hist(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (node->op == GGML_OP_CONCAT || ggml_cuda_is_cast(node)) {
        if (int n = ggml_cuda_try_fuse_ssm_conv_state(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (node->op == GGML_OP_RMS_NORM) {
        if (int n = ggml_cuda_try_fuse_gdn_prologue(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    // a scaled matmul only takes part in the gate/up/GLU fusion, which passes its weight scale on
    const bool scaled_mm = (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && ggml_get_src_scale(node, 0);

    if (node->op == GGML_OP_MUL_MAT_ID && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_match_shared_expert(cgraph, i, i + 3) &&
            ggml_cuda_should_fuse_mul_mat_vec_q(cgraph->nodes[i + 2]->src[1])) {
        const int outputs[] = { i + 2, i + 5 };
        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, outputs, 2)) {
            ggml_tensor * routed = cgraph->nodes[i + 2];
            ggml_tensor * shared = cgraph->nodes[i + 5];
            const ggml_tensor * up = routed->src[1];
            ggml_cuda_mm_fusion_args_host fusion{};
            fusion.gate = routed->src[0]->src[0];
            fusion.glu_op = ggml_get_glu_op(routed);
            fusion.glu_limit = ggml_get_op_params_f32(routed, 3);
            fusion.shared_up = shared->src[1]->src[0];
            fusion.shared_gate = shared->src[0]->src[0];
            fusion.shared_dst = shared;
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, up->src[0], up->src[1], up->src[2], routed, &fusion);
            return 5;
        }
    }

    if (node->op == GGML_OP_MUL) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            const int output_idx = i + match.node_count - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1)) {
                if (!ggml_cuda_try_defer_reduction(cuda_ctx, cgraph, i, match)) {
                    ggml_cuda_op_moe_weighted_reduction(
                        *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst);
                }
                return match.node_count - 1;
            }
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    // ssm_scan -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_SSM_SCAN) {
        ggml_cuda_ssm_scan_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_ssm_scan_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused ssm_scan snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_ssm_scan_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;
        ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

        if (can_fuse) {
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * denom   = nullptr;
            const ggml_tensor * scale   = nullptr;

            // one block reads all logits before it writes, so logits may alias the out nodes
            const ggml_tensor * logits_may_alias = ggml_nrows(node) <= TOPK_MOE_ROWS_PER_BLOCK ? logits : nullptr;

            if (!args.delayed_softmax) {
                int out_nodes[2];  // nodes which can't be elided

                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                ops.push_back(GGML_OP_RESHAPE);
                if (args.prob_bias) {
                    ops.push_back(GGML_OP_ADD);
                    bias = cgraph->nodes[i + ops.size() - 1]->src[1];
                }
                if (args.n_groups > 0) {
                    for (const auto & p : topk_moe_group_pattern) {
                        ops.push_back(p.op);
                    }
                }
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                out_nodes[0] = i + ops.size() - 2;
                ids = cgraph->nodes[out_nodes[0]];

                if (args.norm) {
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP,
                                            GGML_OP_DIV, GGML_OP_RESHAPE });
                    denom = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, logits_may_alias)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, denom, scale, bias, args);
                    return ops.size() - 1;
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, logits_may_alias)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, denom, scale, bias, args);
                    return ops.size() - 1;
                }
            }
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // RoPE + cast
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_CPY }, {})) {
        ggml_cuda_op_rope_fused(*cuda_ctx, cgraph->nodes[i], cgraph->nodes[i + 1]);
        return 1;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    // the fused kernels read an F32 bias, a BF16 MUL_MAT result may be added to a tensor of another type
    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        const ggml_tensor * bias = nullptr;
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                bias = bias_node->src[1];
            } else if (bias_node->src[1] == mul_node) {
                bias = bias_node->src[0];
            }
        } else {
            GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
            GGML_ASSERT(bias_node->src[0] == mul_node);
            bias = bias_node->src[1];
        }
        return bias && bias->type == GGML_TYPE_F32 ? bias : nullptr;
    };

    // gate + glu + up, with optional bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up_n->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up, gate)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_q(up, gate, glu)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);
                fusion_data.prec_src1  = ggml_prec_get_src(up, 1);

                ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (scaled_mm) {
        return 0;
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(bias_node->src[0], bias_node->src[1]) ||
                !ggml_cuda_bias_has_dst_strides(bias_tensor, bias_node))) {
            continue;
        }

        // the fused kernels read an F32 bias; MMVQ and MMVF also read a BF16 bias (e.g. the residual) of a BF16 result
        // the kernels read the bias from memory, so the bias cannot be the matmul result
        const bool bias_bf16 = bias_tensor->type == GGML_TYPE_BF16 && bias_op == GGML_OP_ADD &&
            mm_node->type == GGML_TYPE_BF16 && bias_node->type == GGML_TYPE_BF16;
        if ((bias_tensor->type != GGML_TYPE_F32 && !bias_bf16) || bias_tensor == mm_node) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        // MMVF reads all of src1 while it writes the result
        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node) && !ggml_cuda_tensors_overlap(bias_node, src1)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (node->op == GGML_OP_MUL_MAT) {
        if (int n = ggml_cuda_try_fuse_mul_mat_vec_q_group(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_CPY }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3]);
        return 3;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (int n = ggml_cuda_try_fuse_rms_mul_silu(cuda_ctx, cgraph, i)) {
        return n;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        // the kernel writes the q8_1 form too if a quantised matvec reads the product (qwen4exp hc_norm)
        ggml_tensor * mul = cgraph->nodes[i + 1];
        void *        q8  = nullptr;
        if (mul->type == GGML_TYPE_F32 && ggml_cuda_q8_1_wanted_ne0(cuda_ctx, cgraph, i + 1) > 0) {
            const int64_t ne0 = ggml_cuda_q8_1_wanted_ne0(cuda_ctx, cgraph, i + 1);
            if (ne0 % MATRIX_ROW_PADDING == 0 && mul->ne[0] % QK8_1 == 0) {
                q8 = cuda_ctx->q8_1_cache.add(mul->data, ggml_nbytes(mul), ne0, ggml_nelements(mul) / ne0, /*produced=*/true);
            }
        }
        if (!ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, mul, q8) && q8 != nullptr) {
            cuda_ctx->q8_1_cache.drop(mul->data);
        }
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        ggml_cuda_op_rms_norm_scale_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        // fork: the product is the input of a quantised matvec (the gated norm in front of ssm_out): write its q8_1 form
        ggml_tensor * mul = cgraph->nodes[i + 1];
        void *        q8  = nullptr;
        const ggml_tensor * unary_src = node->src[0];
        const ggml_tensor * other_src = mul->src[0] == node ? mul->src[1] : mul->src[0];
        if (mul->type == GGML_TYPE_F32 && ggml_is_contiguous(mul) && ggml_is_contiguous(unary_src) && ggml_is_contiguous(other_src) &&
                ggml_are_same_shape(unary_src, other_src)) {
            const int64_t ne0 = ggml_cuda_q8_1_wanted_ne0(cuda_ctx, cgraph, i + 1);
            if (ne0 > 0 && ne0 % MATRIX_ROW_PADDING == 0) {
                q8 = cuda_ctx->q8_1_cache.add(mul->data, ggml_nbytes(mul), ne0, ggml_nelements(mul) / ne0, /*produced=*/true);
            }
        }
        ggml_cuda_op_unary_mul(*cuda_ctx, node, mul, q8);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (node->op == GGML_OP_MUL) {
        if (int n = ggml_cuda_try_fuse_hc_weights(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 3], node, cgraph->nodes[i + 2]);
        return 3;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 2], nullptr, cgraph->nodes[i + 1]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    return 0;
}

void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    auto add_alloc_deps = [&](size_t start, size_t last_node) {

        for (size_t i = start; i < last_node; ++i) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[i], cgraph->nodes[last_node]);

            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (cgraph->nodes[i]->src[j]) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[j], cgraph->nodes[last_node]);
                }
            }
        }
    };

    ggml_cuda_set_device(cuda_ctx->device);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_gather_ssm_conv_state(cgraph, i, params);
        ggml_cuda_gather_gdn_prologue(cgraph, i, params);
    }
    for (int i = 0; i + 5 < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        for (int j = i + 3; j + 2 < cgraph->n_nodes; ++j) {
            if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT_ID) {
                break;
            }
            if (cgraph->nodes[j]->op != GGML_OP_MUL_MAT || !ggml_cuda_match_shared_expert(cgraph, i, j)) {
                continue;
            }
            // Group both outputs before allocation so the shared result cannot alias intervening nodes.
            std::rotate(cgraph->nodes + i + 3, cgraph->nodes + j, cgraph->nodes + j + 3);
            ggml_tensor * up = cgraph->nodes[i + 2]->src[1];
            params->add_alloc_dep(params->user_data, up->src[1], cgraph->nodes[i + 5]);
            params->add_alloc_dep(params->user_data, up->src[2], cgraph->nodes[i + 5]);
            i += 5;
            break;
        }
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        // Keep the inputs of the fused gate/up/GLU MMQ kernel alive until the GLU so that they cannot alias its output (under op offload the weights are buffer copies).
        // The gate and up outputs are not kept: the fused kernel never writes them, so the GLU output may reuse them in place.
        if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];
            const bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) || (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
            if (ok && ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, cuda_ctx->device)) {
                for (const ggml_tensor * mm : { gate, up }) {
                    for (int j = 0; j < GGML_MAX_SRC; ++j) {
                        if (mm->src[j]) {
                            params->add_alloc_dep(params->user_data, mm->src[j], glu);
                        }
                    }
                }
                i += 2;
                continue;
            }
        }

        // the mixer in one kernel (mul_mat_vec_q_hc_mix) reads the input of its SCALE in every block: not scaled in place
        if (cgraph->nodes[i]->op == GGML_OP_SCALE && i + 2 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_VIEW &&
                cgraph->nodes[i + 1]->src[0] == cgraph->nodes[i] && cgraph->nodes[i + 2]->op == GGML_OP_UNARY &&
                cgraph->nodes[i + 2]->src[0] == cgraph->nodes[i + 1]) {
            if (const int u = ggml_cuda_match_hc_mix(cgraph, i)) {
                params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[0], cgraph->nodes[i + u + 2]);
            }
        }

        // the normed and gated output of the delta net in one kernel (ggml_cuda_try_fuse_rms_mul_silu), which may end with the
        // rotation: its result does not land on what it reads
        if (cgraph->nodes[i]->op == GGML_OP_RMS_NORM) {
            ggml_cuda_rms_mul_silu_alloc_deps(cgraph, i, params);
        }

        // the gather of a split head's logits reads the two parts while it writes the result
        if (cgraph->nodes[i]->op == GGML_OP_CONCAT && ggml_cuda_match_concat_gather0(cgraph, i)) {
            add_alloc_deps(i, i + 5);
        }

        // SIGMOID -> SCALE -> DSV4_HC_POST in one kernel: what the gate chain reads stays allocated until hc_post is
        // written, so that its result does not land on it
        if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_DSV4_HC_POST && ggml_cuda_match_hc_post_gate(cgraph, i)) {
            add_alloc_deps(i, i + 2);

            // with RMS_NORM -> MUL in that kernel too, every block reads the inputs while the others write both results:
            // the inputs, those of a shared-expert tail (ADD <- MUL <- SIGMOID) included, stay allocated until the MUL
            if (ggml_cuda_match_hc_post_norm(cgraph, i + 2)) {
                ggml_tensor * mul_norm = cgraph->nodes[i + 4];
                add_alloc_deps(i, i + 4);
                ggml_tensor * add = cgraph->nodes[i + 2]->src[0];
                if (add->op == GGML_OP_ADD) {
                    for (int a = 0; a < 2; ++a) {
                        ggml_tensor * t = add->src[a];
                        params->add_alloc_dep(params->user_data, t, mul_norm);
                        if (t->op != GGML_OP_MUL) {
                            continue;
                        }
                        for (int b = 0; b < 2; ++b) {
                            ggml_tensor * u = t->src[b];
                            params->add_alloc_dep(params->user_data, u, mul_norm);
                            if (u->op == GGML_OP_UNARY) {
                                params->add_alloc_dep(params->user_data, u->src[0], mul_norm);
                            }
                        }
                    }
                }
            }
        }

        // Keep the inputs of the fused depth mix alive until its output so that they cannot alias it.
        ggml_cuda_depth_mix_match depth_mix;
        if (const int n = ggml_cuda_match_depth_mix(cgraph, i, depth_mix)) {
            for (const ggml_tensor * t : { depth_mix.stack, depth_mix.cur, depth_mix.query }) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(t), depth_mix.dst);
            }
            i += n - 1;
            continue;
        }

        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.dst);
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
            if (match.expert_scale != nullptr) {
                params->add_alloc_dep(
                    params->user_data, const_cast<ggml_tensor *>(match.expert_scale), match.dst);
            }
            // if the kernel of the shared-expert tail makes the sum, it reads these until it writes the normed streams
            ggml_cuda_shexp_tail_match tail;
            int                        tail_idx = -1;
            if (ggml_cuda_match_reduction_tail(cgraph, i, match, tail, tail_idx)) {
                ggml_tensor * mul_norm = cgraph->nodes[tail.j + 2];
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), mul_norm);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), mul_norm);
                if (match.expert_scale != nullptr) {
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.expert_scale), mul_norm);
                }
            }
            i += match.node_count - 1;
        }

        if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
                cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
            ggml_cuda_topk_moe_args args;
            const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
            std::vector<ggml_op>    ops;
            ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

            const ggml_tensor * node = cgraph->nodes[i];

            if (can_fuse) {
                const ggml_tensor * logits  = node->src[0];
                ggml_tensor *       weights = nullptr;
                ggml_tensor *       ids     = nullptr;

                if (!args.delayed_softmax) {
                    int out_nodes[2];  // nodes which can't be elided

                    if (args.sigmoid) {
                        ops.insert(ops.end(), { GGML_OP_UNARY });
                    } else if (args.sqrt_softplus) {
                        ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                    } else {
                        ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                    }
                    const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                    if (args.prob_bias) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                                GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 4;
                    } else {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 3;
                    }
                    ids = cgraph->nodes[out_nodes[0]];

                    if (args.norm) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS,
                                                args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP, GGML_OP_DIV,
                                                GGML_OP_RESHAPE });
                    }
                    if (args.scale) {
                        ops.insert(ops.end(), { GGML_OP_SCALE });
                    }

                    weights      = cgraph->nodes[i + ops.size() - 1];
                    out_nodes[1] = i + ops.size() - 1;

                    if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                            ggml_cuda_should_use_topk_moe(node, logits, weights, ids)) {

                        add_alloc_deps(i, i + ops.size());
                        i += ops.size() - 1;
                    }
                }
            }
        }
    }
}

// [TAG_CONVERT_SCRATCH]
// the producer of src1: src1 itself or the source of a view/reshape of all of it
static const ggml_tensor * ggml_cuda_convert_producer(const ggml_tensor * src1) {
    if ((src1->op == GGML_OP_VIEW || src1->op == GGML_OP_RESHAPE) && src1->view_src != nullptr && src1->view_offs == 0) {
        return src1->view_src;
    }
    return src1;
}

const void * ggml_cuda_convert_lookup(const ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const ggml_type type) {
    if (ctx.curr_stream_no != 0 || ctx.side_region_open || !ggml_is_contiguous(src1)) {
        return nullptr;
    }

    const ggml_tensor * producer = ggml_cuda_convert_producer(src1);
    const ggml_tensor * scratch  = ggml_cuda_convert_scratch(producer);
    if (scratch == nullptr || producer->type != src1->type || producer->data != src1->data ||
            ggml_nelements(producer) != ggml_nelements(src1) || producer->ne[0] != src1->ne[0]) {
        return nullptr;
    }

    // written in the current graph_compute call, for all rows of src1
    if (ggml_get_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_NROWS) != ggml_nrows(src1) ||
            ggml_get_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_TYPE) != type) {
        return nullptr;
    }

    return scratch->data;
}

// A fused kernel at node j can write the dst of later nodes (bias, GLU, shared expert) while it reads src1.
// Keep the scratch alive over the nodes that depend on j, so those dsts do not overlap it.
static int ggml_cuda_convert_chain_end(const ggml_cgraph * cgraph, int j) {
    constexpr int horizon = 8;

    const ggml_tensor * chain[horizon + 1] = { cgraph->nodes[j] };
    int n_chain = 1;
    int end     = j;

    for (int k = j + 1; k < cgraph->n_nodes && k <= j + horizon; ++k) {
        const ggml_tensor * node = cgraph->nodes[k];
        bool depends = false;
        for (int s = 0; s < GGML_MAX_SRC && !depends; ++s) {
            for (int c = 0; c < n_chain && !depends; ++c) {
                depends = node->src[s] != nullptr && (node->src[s] == chain[c] || node->src[s]->view_src == chain[c]);
            }
        }
        if (depends) {
            chain[n_chain++] = node;
            end = k;
        }
    }

    return end;
}

void ggml_cuda_convert_add_scratch(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_CONVERT_SCRATCH");
        return env == nullptr || atoi(env) != 0;
    }();

    // producers: the MUL of a fused RMS_NORM -> MUL, it writes q8_1 rows for MMVQ
    struct producer_info {
        int norm; // the RMS_NORM, the MUL is norm + 1
        int last; // the last node that may read the converted rows, -1 if none
    };
    std::unordered_map<const ggml_tensor *, producer_info> producers;

    for (int i = 0; i + 1 < cgraph->n_nodes; ++i) {
        ggml_tensor * node = cgraph->nodes[i];
        ggml_tensor * mul  = cgraph->nodes[i + 1];
        if (node->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || (mul->src[0] != node && mul->src[1] != node)) {
            continue;
        }
        // a link left from an earlier split of the same graph
        mul->extra = nullptr;

        // only checks that do not depend on the batch size, the norm kernel checks the rest
        const int64_t ne0 = mul->ne[0];
        if (!enabled || (mul->type != GGML_TYPE_F32 && mul->type != GGML_TYPE_BF16) || ne0 % QK8_1 != 0 || ne0 > 4*4096) {
            continue;
        }
        producers[mul] = { i, -1 };
    }

    if (producers.empty()) {
        return;
    }

    for (int j = 0; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        const ggml_tensor * src0 = node->src[0];
        const ggml_tensor * src1 = node->src[1];
        if (!ggml_is_quantized(src0->type) || !ggml_is_contiguous(src1)) {
            continue;
        }
        auto it = producers.find(ggml_cuda_convert_producer(src1));
        if (it != producers.end() && j > it->second.norm + 1 && it->first->ne[0] == src1->ne[0]) {
            it->second.last = std::max(it->second.last, ggml_cuda_convert_chain_end(cgraph, j));
        }
    }

    for (auto & [producer, info] : producers) {
        if (info.last < 0) {
            continue;
        }
        // sized for the largest MMVQ batch, so the size does not depend on the batch size
        const int64_t ne0_padded = GGML_PAD(producer->ne[0], MATRIX_ROW_PADDING);
        const size_t  nbytes     = (size_t) MMVQ_MAX_BATCH_SIZE * ne0_padded/QK8_1 * sizeof(block_q8_1);
        ggml_tensor * scratch = params->add_scratch(params->user_data, nbytes, cgraph->nodes[info.norm], cgraph->nodes[info.last]);
        const_cast<ggml_tensor *>(producer)->extra = scratch;
        scratch->extra = const_cast<ggml_tensor *>(producer);
    }
}

// the reorder looks for group members in the MMVQ_GROUP_LOOKAHEAD - 1 nodes after the head (like NUM_TO_CHECK in the Vulkan reorder); the farthest member seen so far is 65 nodes away
static constexpr int MMVQ_GROUP_LOOKAHEAD = 80;

bool ggml_cuda_fusion_reorder_mul_mat_vec_q(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    if (!ggml_cuda_mul_mat_vec_q_group_supported(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        return false;
    }

    bool grouped = false;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (!ggml_cuda_mul_mat_vec_q_group_candidate(node) || ggml_cuda_mul_mat_fused_with_next(cgraph, i)) {
            continue;
        }
        int n = 1;
        for (int j = i + 1; j < std::min(i + MMVQ_GROUP_LOOKAHEAD, cgraph->n_nodes) && n < MMVQ_MAX_GROUP_SIZE; ++j) {
            const ggml_tensor * cand = cgraph->nodes[j];
            // stop at a SOFT_MAX or MUL_MAT_ID, as moved outputs would stay allocated across their large intermediates
            if (cand->op == GGML_OP_SOFT_MAX || cand->op == GGML_OP_MUL_MAT_ID) {
                break;
            }
            if (cand->src[1] != node->src[1] || !ggml_cuda_mul_mat_vec_q_group_candidate(cand) ||
                    ggml_cuda_mul_mat_fused_with_next(cgraph, j) || !ggml_cuda_can_move_before(cgraph, i + n, j)) {
                continue;
            }
            std::rotate(cgraph->nodes + i + n, cgraph->nodes + j, cgraph->nodes + j + 1);
            ++n;
        }
        grouped = grouped || n > 1;
        i += n - 1;
    }

    return grouped;
}
