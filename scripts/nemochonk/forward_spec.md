# NemoChonk (Mistral Large 5, "ML5") text forward, as the lab's engine runs it

Written from the lab's vLLM fork `mistral/Mistral5-NemoChonk-Preview` at commit
`16916ca8d880553d3fa46e40715654c1b6d2f2c3`, `vllm/models/mistral/`. File references are to that tree.
Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview` @ `734979ee`) numbers in brackets.

## Layout of the trunk

- `hybrid_layer_pattern` (`common/layer_pattern.py`): 72 sublayer symbols. `M` gated-delta mixer, `*` sparse
  MQA mixer, `-` dense FFN, `E` latent MoE. A block is one mixer plus the FFN symbol after it, if any
  [40 blocks: 32 `M`, 8 `*`; 32 FFNs: 4 `-`, 28 `E`].
- Checkpoint names `layers.N.*` use the SUBLAYER index N (0..71). Mixer tensors (`attention.*`,
  `attention_norm`, `attention_connection.*`) sit at the mixer's N; FFN tensors (`ffn.ffn.*`, `ffn_norm`,
  `ffn_connection.*`, `gate`, `router_biases`, `experts.*`, `shared_experts.*`, `routed_expert_*`,
  `shortcut_moe_*`) at the FFN's N (`model.py`, `map_ml5_weight_name`).
- `dsa.sharing` is also per sublayer (72 entries); only the mixer symbols are read (`mistral.py`,
  `_remap_mistral_large5_args`): `full` = sparse with its own indexer [all 8 `*`], `shared` = sparse reusing
  the previous indexer's top-k, `off` = dense.

## Wide residual streams (`wide_residual.py`, `num_residuals` R = 3, `max_forget` = 0.1)

- streams S [T, R, D], initialised to the token embedding repeated R times (`model.py`, `forward`). BF16
  in the engine (no `residual_in_fp32`).
- read(S, read_logit, norm_w) = RMSNorm(sum_r sigmoid(read_logit[r]) * S[:, r]) * norm_w, eps `norm_eps`
  [1e-5]. Kernel: factor rounded to BF16, the mix in FP32, rounded to BF16 before the norm, output BF16.
- write(S, u, write_logit, retention_logit): S[:, r] = S[:, r] * (1 - max_forget * sigmoid(-retention_logit[r]))
  + u * 2 * sigmoid(write_logit[r]). Kernel: FP32 fma, stored BF16.
- Block (`MistralLarge5DecoderLayer.forward`):
  1. x = read(S, attention_connection.reader.read_logit, attention_norm)
  2. if the FFN is `E`: sc = read(S, shortcut_moe_reader.read_logit, shortcut_moe_pre_norm) from the SAME
     block-entry S (`shortcut_moe_pos1`)
  3. m = mixer(x); S = write(S, m, attention_connection.writer.write_logit,
     attention_connection.writer.discount.retention_logit)
  4. if an FFN: y = read(S, ffn_connection.reader.read_logit, ffn_norm); u = FFN(y [, sc]);
     S = write(S, u, ffn_connection.writer.*)
- Head: h = read(S, wide_residual_readout.read_logit, norm); logits = h @ output^T in FP32
  (`unemb_logits_in_fp32`).

## Gated DeltaProduct mixer `M` (`gdp.py`), H = 24 heads, dk = 128, dv = 64, n_hh = 3 Householder steps

- q = x Wq^T [T, H*dk], k = x Wk^T [T, H*n_hh*dk] laid out (head, step, dk), v = x Wv^T [T, H*n_hh*dv]
  laid out (head, step, dv), z = x Wo_gate^T [T, H*dv]; decay = x Wdecay^T [T, H]; beta = x Wbeta^T
  [T, H*n_hh] laid out (head, step).
- [q|k|v] goes through a causal depthwise conv of width 4 (weights `q_conv1d|k_conv1d|v_conv1d`
  [C, 4], last column on the current token), no bias, then SiLU.
- g = -exp(A_log) * softplus(decay + dt_bias), FP32 (`compute_log_decay`), clamped below at
  `decay.lower_bound` when set [Nano none; Flash -20]; b = sigmoid(beta) FP32.
- q and each of the n_hh keys are L2-normalised: x / sqrt(sum x^2 + 1e-6) (FLA `l2norm_fwd`, eps 1e-6).
- Each token is n_hh consecutive steps of the gated delta rule (`_expand_householder_updates`): step 0
  applies the token's decay, steps 1..n_hh-1 a log-decay of 0; step j writes (k_j, v_j, b_j):
  S <- S * exp(g); S <- S + b_j (v_j - S k_j) k_j^T; only the last step reads o = S q / sqrt(dk). State
  [H, dv, dk] FP32, zero at a sequence's start.
- o_norm (`RMSNormGated`, `norm_before_gate=False`, group dv, eps `norm_eps`): y = RMSNorm_per_head(o *
  silu(z)) * o_norm.weight [H*dv]; out = y Wo^T.

## Sparse MQA mixer `*` (`sparse_mqa.py`, `indexer.py`), 16 heads of 256, 1 KV head of 256, NoPE

- q = x Wq^T, k = x Wk^T, v = x Wv^T; no norm, no positional encoding; scale 256^-0.5.
- K and V are cached FP8 (`fp8_ds_mla`, `sparse_mqa_fp8_cache.py`): per token, per group of 128, scale
  s = 2^ceil(log2(amax / 448)), stored e4m3(x / s) (RNE, saturating), read back as e4m3 * s.
- Indexer (`MistralLarge5Indexer`, 4 heads of 128, top-k 2048): qi = LayerNorm(x; q_input_norm w, b, eps
  1e-6) Wq_b^T [T, 4, 128]; ki = LayerNorm(x Wk_idx^T; k_norm w, b, eps 1e-6); wi = x Wweights_proj^T [T, 4].
  FP8 indexer: qi per head and ki each quantised e4m3 with a power-of-two scale from amax / 448 (floor
  1e-10). score[t, s] = sum_h wi[t, h] * 128^-0.5 * 4^-0.5 * relu(qi[t, h] . ki[s]), over s <= t; the
  query attends to the top 2048 keys by score (all of them while t < 2048).
- out = softmax(q k_sel^T * scale) v_sel, then Wo^T.

## FFNs, activation r(x) = relu(16 tanh(x / 16))^2 (`squared_relu_tanh_clamp_scale`)

- Dense `-`: u = r(y W1^T) W2^T [12288].
- Latent MoE `E` (`moe.py`): logits = sc Wgate^T in FP32; p = sigmoid(logits); selection key p + bias
  (`router_bias_space` `score`) [Flash: `logit`, key logits + bias]; top 10 of 512; weights = p_sel /
  sum p_sel * 3.16 (`routed_scale`). lat = sc Wdown^T [768]; each selected expert e: h_e = r(lat W1_e^T
  [4096]) W2_e^T [768]; routed = RMSNorm(sum_e w_e h_e; routed_expert_norm) Wup^T [3072];
  shared = r(y Wsh1^T) Wsh2^T [4096]; u = routed + shared.

## Precision of the reference (one H100, `16916ca8`), and what the port does

| Part | Engine on the H100 | Port |
|---|---|---|
| Modules with a `qscale_weight` sibling (sparse `wq wk wv wo`, indexer `wq_b`, dense `w1 w2`, shared `w1 w2`: 88 modules after fusing q/k/v) | quantised at load to e4m3 x UE8M0 block scale (blocks of 32 along the input; `quantize_weight_to_mxfp8`), weight-only kernel, BF16 activations | quantised the same way at conversion, the exact product stored BF16 |
| Routed experts | stored MXFP4 (E2M1 codes, E8M0 scale per 32, even element in the low nibble), BF16 activations | `GGML_TYPE_MXFP4`, same codes and scales, nibbles reordered |
| Everything else (GDP projections, router, latent projections, embedding, head, norms, conv) | BF16 weights, BF16 activations | BF16 weights (router F32) |
| Sparse attention K, V | FP8 cache with power-of-two scales per 128 | the same rounding, applied in the graph |
| Indexer q, k | FP8 with power-of-two scales | the same rounding, applied in the graph |
| Delta-rule state | FP32 | FP32 |
| Activations between ops, residual streams | BF16 | F32 |
