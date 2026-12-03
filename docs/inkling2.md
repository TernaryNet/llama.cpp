# Inkling 2 on llama.cpp

This branch adds what llama.cpp needs to run Inkling 2 models, including the ternary Inkling 2 Mini,
on CUDA and Metal. It is based on upstream llama.cpp commit `44d50873b`.

## What the branch adds

- **Weight formats.** Dense block formats for low-bit weights: `T3_0` / `T3_1` (ternary, 1.875 and
  1.75 bits per weight), `P5_0` / `P5_1` (five-level, 3.0 and 2.5 bits per weight) and `U9_0` / `U9_1`
  (nine-level, 3.75 and 3.375 bits per weight), with quantisers, `gguf-py` support and CPU, CUDA and
  Metal kernels.
- **The `inkling2_loop` architecture.** Blocks with 128 experts of which 8 are used per token, a
  group of blocks that runs several times per token, relative-position attention with a sliding
  window, and the fused graph ops these need.
- **LoopCD.** An optional sampling-time setting for looped models, off by default.
- **The DSpark draft head.** Speculative decoding with the model's own draft head, loaded as a
  second GGUF file, with a draft cut-off at low drafter confidence.
- **Kernels for small batches.** Verifying a draft decodes 2 to 8 tokens at a time; CUDA and Metal
  have dedicated kernels for those batch sizes.

## Build

CUDA:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
ninja -C build llama-server llama-bench
```

Metal (Apple Silicon):

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON
ninja -C build llama-server llama-bench
```

Add `-DLLAMA_BUILD_TESTS=ON` to build `test-inkling-fuse` (the fused ops against their unfused
graphs) and `inkling-logits-dump` (logits of a fixed token sequence, for comparing builds).

## Run

Plain decoding:

```bash
./build/bin/llama-server -m MODEL.gguf -ngl 99 -fa 1
```

LoopCD (off by default):

```bash
./build/bin/llama-server -m MODEL.gguf -ngl 99 -fa 1 \
    --override-kv inkling2_loop.loopcd.mode=str:adaptive,inkling2_loop.loopcd.w=float:0.5
```

With `llama-bench`, pass the two keys as two `--override-kv` options.

The draft head (through `llama-server`; `llama-bench` cannot draft):

```bash
./build/bin/llama-server -m MODEL.gguf -ngl 99 -fa 1 \
    -md DRAFT_HEAD.gguf --spec-type draft-dspark --spec-draft-n-max 4 --spec-draft-n-ubatch 64 -ngld 99
```

`--spec-draft-n-max` is the number of tokens drafted per step; 3 or 4 is fastest on the devices we
measured. When the draft head is active the server log shows both of these lines:

```
recurrent Markov head with the target context (f_rnn), block of 8, greedy drafts
DFlash target features via device buffer
```

LoopCD and the draft head can be used together: give both sets of flags.

Output with the draft head can differ from plain decoding at near ties between the top two tokens,
because verifying several tokens in one batch changes the order of floating-point operations.

## Switches

Every kernel change can be turned off with an environment variable, to compare against the
previous behaviour.

| Variable | Effect |
|---|---|
| `LLAMA_DSPARK_CONF_MIN` | Draft cut-off: stop a draft when the drafter's cumulative confidence falls below this value. Default 0.3 with a CUDA device and off otherwise; `0` turns it off. `0.6` is a good setting on Metal |
| `LLAMA_SCHED_SLOTS=1` | One graph scheduler for all decode batch sizes, as before |
| `LLAMA_LOOP_CTRL_BATCH_TOKENS=1` | Loop controls computed per token for 2 to 8 token batches, as before |
| `LLAMA_STACKED_ATTN_KV_PAIR=0` | K and V as two mat-vecs, as before |
| `LLAMA_SAMPLER_GREEDY_FAST` | Vectorised host argmax for greedy sampling |
| `GGML_CUDA_GRAPH_KEY_SHAPE=0` | CUDA graph not cached per graph shape |
| `GGML_CUDA_MUL_MAT_SHORT_K=0` | No short-K F32 mat-mul kernel |
| `GGML_CUDA_MMVF_F16_THIN_NCOLS` | Column limit for the thin F16 / BF16 mat-vec |
| `GGML_CUDA_FWHT_QUANT_FUSE=0` | Hadamard transform not fused into the expert quantisation |
| `GGML_CUDA_SHORT_CONV_SNAP_FUSE_DISABLE=1` | Short convolution does not write its own rollback snapshots |
| `GGML_CUDA_ARCH_LAYOUT=0` | No per-architecture kernel layouts |
| `GGML_CUDA_ARGMAX_CHUNKS=0` | Single-stage argmax |
| `GGML_CUDA_MOE_RPB` | Expert mat-vec rows per block for 2 to 8 token batches |
| `GGML_METAL_MV_THIN=0` | No thin F32 kernels for 2 to 8 token batches |
| `GGML_METAL_Q8_0_SHORTK=0` | No short-K Q8_0 kernel |
| `GGML_METAL_Q5_0_WB=0` | No whole-block Q5_0 mat-vec |
| `GGML_METAL_DEPTH_MIX_1P=0` | Two-pass depth mix |
| `GGML_METAL_BIN_SPLIT` | Row split for binary ops |
| `GGML_METAL_MV_ID_DEDUPE=1` | Share the decode of an expert used by several tokens (off by default) |
| `GGML_METAL_CB_SEQ` | Commit command buffers in chunks of this many nodes (off by default) |

## License

MIT, as upstream llama.cpp.
