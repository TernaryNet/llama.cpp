#pragma once

#include "ggml.h"

//
// cache line
//
// TODO: rework CACHE_LINE_SIZE so std::hardware_destructive_interference_size
// can be used consistently between C and C++ TUs; the previous macro form
// diverged based on include order and undersized the work buffer.
// ref: https://github.com/ggml-org/llama.cpp/pull/28882
#if defined(__POWER9_VECTOR__)
#define CACHE_LINE_SIZE 128
#elif defined(__VXE__) || defined(__VXE2__)
#define CACHE_LINE_SIZE 256
#else
#define CACHE_LINE_SIZE 64
#endif

static const size_t CACHE_LINE_SIZE_F32 = CACHE_LINE_SIZE/sizeof(float);

// Work buffer size for im2col operations in CONV2D
#define GGML_IM2COL_WORK_SIZE (16 * 1024 * 1024)

// GATED_DELTA_NET takes the tokens of a node through the state of a head in blocks of GGML_GATED_DELTA_NET_TOKENS,
// GGML_GATED_DELTA_NET_ROWS rows of the state side by side. The work buffer of a thread holds the inputs and outputs
// of a block and its rows, on a cache line: GGML_GATED_DELTA_NET_WORK floats for a head size of S_v.
#define GGML_GATED_DELTA_NET_TOKENS 8
#define GGML_GATED_DELTA_NET_ROWS   4
#define GGML_GATED_DELTA_NET_WORK(S_v) ((5*GGML_GATED_DELTA_NET_TOKENS + GGML_GATED_DELTA_NET_ROWS)*(S_v) + 16)

// LIGHTNING_INDEXER takes the keys in chunks: a thread converts a chunk of keys to float once and takes every token
// through it. Its work memory holds the chunk, GGML_LIGHTNING_INDEXER_KEYS keys of n values each (64 KB at most, one
// key at least); for heads of up to GGML_LIGHTNING_INDEXER_LANES_N values the keys of a group of lanes
// (GGML_LIGHTNING_INDEXER_LANES_MAX at most) and one key of zeros; and a pointer and a number a head: the heads of the
// token in work that have a weight. The kernel in lanes takes GGML_LIGHTNING_INDEXER_KEYS_LANES keys a chunk, 32 KB for
// heads of 64 to 512 values and a multiple of GGML_LIGHTNING_INDEXER_LANES_MAX. A thread's memory starts on a multiple
// of 128 bytes and ends 128 bytes or more before the next thread's, so that no two threads write to neighbouring cache
// lines.
#define GGML_LIGHTNING_INDEXER_KEYS_MAX  128
#define GGML_LIGHTNING_INDEXER_KEYS(n)   ((n) <= 128 ? GGML_LIGHTNING_INDEXER_KEYS_MAX : (n) >= 16384 ? 1 : 16384/(n))
#define GGML_LIGHTNING_INDEXER_LANES_MAX 16
#define GGML_LIGHTNING_INDEXER_LANES_N   1024
#define GGML_LIGHTNING_INDEXER_KEYS_LANES(n) \
    ((n) <= 64 ? GGML_LIGHTNING_INDEXER_KEYS_MAX : (n) >= 512 ? GGML_LIGHTNING_INDEXER_LANES_MAX : \
     8192/(n)/GGML_LIGHTNING_INDEXER_LANES_MAX*GGML_LIGHTNING_INDEXER_LANES_MAX)
#define GGML_LIGHTNING_INDEXER_WORK_FLOATS(n) \
    (((size_t) GGML_LIGHTNING_INDEXER_KEYS(n) + ((n) <= GGML_LIGHTNING_INDEXER_LANES_N ? GGML_LIGHTNING_INDEXER_LANES_MAX + 1 : 0))*(size_t) (n))
#define GGML_LIGHTNING_INDEXER_WORK_STRIDE(n, n_head) \
    (((GGML_LIGHTNING_INDEXER_WORK_FLOATS(n)*sizeof(float) + 8 + (size_t) (n_head)*(sizeof(void *) + sizeof(float)) + 127) & ~(size_t) 127) + 128)
#define GGML_LIGHTNING_INDEXER_WORK_SIZE(n, n_head, n_tasks) \
    (GGML_LIGHTNING_INDEXER_WORK_STRIDE(n, n_head)*(size_t) (n_tasks) + 127)
#define GGML_LIGHTNING_INDEXER_WORK_AT(wdata, ith, n, n_head) \
    ((void *) ((((uintptr_t) (wdata) + 127) & ~(uintptr_t) 127) + (size_t) (ith)*GGML_LIGHTNING_INDEXER_WORK_STRIDE(n, n_head)))

#ifdef __cplusplus
extern "C" {
#endif

void ggml_compute_forward_dup(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_add(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_add_id(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_add1(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_acc(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_sum(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_sum_rows(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_cumsum(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_mean(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_argmax(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_count_equal(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_repeat(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_repeat_back(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_concat(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_silu_back(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_sigmoid_back(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_norm(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_rms_norm(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_rms_norm_mul_fused(const struct ggml_compute_params * params, struct ggml_tensor * dst_rms_norm, struct ggml_tensor * dst_mul);
void ggml_compute_forward_rms_norm_back(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_group_norm(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_l2_norm(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_out_prod(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_scale(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_set(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_cpy(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_cont(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_get_rows(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_get_rows_back(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_set_rows(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_diag(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_soft_max(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_soft_max_ext_back(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_rope(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_rope_back(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_clamp(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_conv_transpose_1d(const struct ggml_compute_params * params, struct ggml_tensor * dst);
bool ggml_compute_forward_mul_mat_few(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_im2col(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_im2col_back_f32(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_im2col_3d(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_col2im_1d(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_conv_2d(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_conv_3d(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_conv_transpose_2d(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_conv_2d_dw(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_pool_1d(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_pool_2d(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_pool_2d_back(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_upscale(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_pad(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_pad_reflect_1d(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_roll(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_arange(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_timestep_embedding(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_argsort(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_top_k(const struct ggml_compute_params * params, struct ggml_tensor * dst);
// fork: the bytes of work buffer that a thread of ARGSORT or TOP_K needs
size_t ggml_compute_forward_sort_work(const struct ggml_tensor * dst);
void ggml_compute_forward_leaky_relu(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_tri(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_fill(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_sleep(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_flash_attn_ext(const struct ggml_compute_params * params, struct ggml_tensor * dst);
size_t ggml_compute_forward_flash_attn_ext_grouped_work_size(struct ggml_tensor * dst, int nth);
void ggml_compute_forward_flash_attn_back(
        const struct ggml_compute_params * params,
        const bool masked,
        struct ggml_tensor * dst);
void ggml_compute_forward_ssm_conv(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_ssm_scan(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_win_part(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_win_unpart(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_unary(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_glu(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_get_rel_pos(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_add_rel_pos(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_rwkv_wkv6(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_rwkv_wkv7(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_solve_tri(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_gla(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_gated_delta_net(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_lightning_indexer(const struct ggml_compute_params * params, struct ggml_tensor * dst);
// fork: MUL_MAT and MUL_MAT_ID with weights of the fork's types that are not repacked: the repack's kernels on copies of 16 rows at a
// time (repack-fork.cpp). The bytes of the work buffer it needs, 0: not a product that it takes; and the product, false: the same
size_t ggml_mul_mat_plain_rows_size(int n_threads, const struct ggml_tensor * op);
bool   ggml_compute_forward_mul_mat_plain_rows(const struct ggml_compute_params * params, struct ggml_tensor * op);
void ggml_compute_forward_dsv4_hc_comb(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_dsv4_hc_pre(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_dsv4_hc_post(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_fp8_round(const struct ggml_compute_params * params, struct ggml_tensor * dst);
// fork: y = x[0]*w[0] + x[1]*w[1] + ...: n_exp rows of n floats, xb bytes apart, with a weight each, wb bytes apart
void ggml_vec_expert_sum_f32(int64_t n, int64_t n_exp, float * y, const char * x, size_t xb, const char * w, size_t wb);
void ggml_compute_forward_top_k_mask(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_concat_gather0(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_rel_bias_mask(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_clip_rows(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_short_conv(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_depth_mix(const struct ggml_compute_params * params, struct ggml_tensor * dst);
size_t ggml_compute_forward_depth_mix_work_size(const struct ggml_tensor * dst, int nth);
void ggml_compute_forward_situ(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_rms_norm_cat(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_gated_update(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_map_custom1(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_map_custom2(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_map_custom3(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_custom(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_cross_entropy_loss(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_cross_entropy_loss_back(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_opt_step_adamw(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_mul_mat(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_fwht(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_opt_step_sgd(const struct ggml_compute_params * params, struct ggml_tensor * dst);
#ifdef __cplusplus
}
#endif
