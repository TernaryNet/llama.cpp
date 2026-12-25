# T-Qwen4-35B-A3B on llama.cpp

This branch adds what llama.cpp needs to run T-Qwen4-35B-A3B, a low-bit build of
Qwen4-35B-A3B, on CUDA and Metal, and the kernels that make it fast. It is based on upstream
llama.cpp commit `59b716523`.

## Quick start

Build the server, download the two model files, and start it. On a Mac, use `-DGGML_METAL=ON` in
place of `-DGGML_CUDA=ON`.

```bash
git clone -b qwen4 https://github.com/TernaryNet/llama.cpp && cd llama.cpp
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
ninja -C build llama-server

hf download TernaryNet/T-Qwen4-35B-A3B-GGUF --local-dir .

./build/bin/llama-server -m T-Qwen4-35B-A3B-00001-of-00002.gguf \
    --ple T-Qwen4-35B-A3B-00002-of-00002.gguf -ot per_layer_token_embd=CPU \
    -ngl 99 -fa on -c 16384 -np 1
```

The server then answers OpenAI-style requests on `http://127.0.0.1:8080/v1/chat/completions`.

## What the branch adds

- **Weight formats.** Dense block formats for low-bit weights, with one scale per block of 128
  weights: `T3_1` (ternary, 1.75 bits per weight), `P5_1` (five-level, 2.5),
  `U9_1` (nine-level, 3.375), `U27_1` (27-level, 5.0), `U27_2` (the weights of `U27_1` as 5-bit
  codes, 5.125), `U81_1` (81-level, 6.75) and `T3_2` (ternary on a fixed scale grid, 1.6875),
  with reference quantisers, `gguf-py` support and CPU,
  CUDA and Metal kernels.
- **Model graph.** For the `qwen4exp` architecture: expert projections stored as two stacks in
  different formats with a routed-id map for each, expert ids below zero that skip their slot, an
  output head stored in two parts and gathered by an index (`GGML_OP_CONCAT_GATHER0`), and
  Hadamard rotations of a weight's input with a block size per weight
  (`prism.hadamard.version` 3).
- **CUDA kernels.** Mat-vec kernels for the new formats, and fused kernels for the chains a decode
  step is made of: the mixer and the output of a hyper-connection block, the routed experts with
  their gate, up and down projections, the shared expert, the gates and the output of a gated
  delta net, the convolution step of a linear-attention layer, and the rotation of a weight's
  input. Two chains that do not read each other run on two CUDA streams. The same kernels cover
  the 2 to 8 token batches that verifying a draft decodes.
- **Metal kernels.** The new formats on Apple GPUs: mat-vec, mat-mat, expert products by id, row
  lookups and copies. A model larger than the address space of an iPad or iPhone app runs from
  its file (`LLAMA_FILE_BUFFERS`).
- **Draft head.** Speculative decoding with the model's own draft head (`--spec-type draft-mtp`)
  runs the catch-up of a verified batch inside the next draft.
- **Tools and tests.** `llama-bench --shard` loads the second model file with every run;
  `test-backend-ops` has cases for the new formats at the model's shapes and for each fused
  kernel.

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

Add `-DLLAMA_BUILD_TESTS=ON` to build `test-backend-ops` and `test-quantize-fns`.

## Model files

The model comes as two GGUF files that are used together:

| File | Size | Holds |
|---|---|---|
| `T-Qwen4-35B-A3B-00001-of-00002.gguf` | 10.1 GB | the model and its draft head |
| `T-Qwen4-35B-A3B-00002-of-00002.gguf` | 21.8 GB | the per-layer embedding table |

They are on Hugging Face as
[TernaryNet/T-Qwen4-35B-A3B-GGUF](https://huggingface.co/TernaryNet/T-Qwen4-35B-A3B-GGUF):

```bash
hf download TernaryNet/T-Qwen4-35B-A3B-GGUF --local-dir .
```

Upstream llama.cpp cannot load them: it does not know the weight formats.

## Run

### Server

```bash
./build/bin/llama-server -m T-Qwen4-35B-A3B-00001-of-00002.gguf \
    --ple T-Qwen4-35B-A3B-00002-of-00002.gguf -ot per_layer_token_embd=CPU \
    -ngl 99 -fa on -c 16384 -np 1
```

`--ple` names the second file. `-ot per_layer_token_embd=CPU` keeps its table in host memory,
where a token reads a few rows of it; this is the placement every number on this page was
measured with. The GPU then holds about 10.5 GiB at this context size.

### Draft head

The first file carries a draft head. With it the model drafts one token ahead and verifies two
tokens in one step:

```bash
./build/bin/llama-server -m T-Qwen4-35B-A3B-00001-of-00002.gguf \
    --ple T-Qwen4-35B-A3B-00002-of-00002.gguf -ot per_layer_token_embd=CPU \
    -ngl 99 -fa on -c 16384 -np 1 --spec-type draft-mtp --spec-draft-n-max 1
```

### KV cache in system memory

With `--no-kv-offload` the keys and values of the attention layers stay in system memory, and a
CUDA GPU reads the rows it needs from there by itself. The weights, the index and the recurrent
state stay on the GPU:

```bash
./build/bin/llama-server -m T-Qwen4-35B-A3B-00001-of-00002.gguf \
    --ple T-Qwen4-35B-A3B-00002-of-00002.gguf -ot per_layer_token_embd=CPU \
    -ngl 99 -fa on -c 262144 -np 1 --no-kv-offload
```

A token attends to the 2,048 cells that the index picks and to the few newest ones, so a decode
step reads about 47 MB at any context length. The cache takes 20 KiB of system memory for each
token of context, 5 GiB at the size above. This memory is pinned: the system cannot page it out. If
the system refuses to pin that much, the server says so and leaves the attention to the CPU, which
is slower.
`--cache-type-k` and `--cache-type-v` make it smaller. Prompts read the whole cache once for each
batch, so they lose more speed than decoding does.

### Benchmark

```bash
./build/bin/llama-bench -m T-Qwen4-35B-A3B-00001-of-00002.gguf \
    --shard T-Qwen4-35B-A3B-00002-of-00002.gguf -ot per_layer_token_embd=CPU \
    -ngl 99 -fa 1 -ub 512 -b 2048 -p 512 -n 128 -r 5
```

## Measured speed

T-Qwen4-35B-A3B, tokens per second, on this branch.

| Device | Prompt, 512 tokens | Decode | Decode with the draft head | Energy per decoded token |
|---|---|---|---|---|
| NVIDIA RTX PRO 6000 | 8,610 | 286 | 382 | 0.28 mWh |
| NVIDIA H100 | 6,700 | 282 | 334 | 0.30 mWh |
| NVIDIA L40S | 5,876 | 185 | 238 | 0.26 mWh |

The prompt and decode columns are the `llama-bench` command above. Energy is the board power
that `nvidia-smi` reports during the decode run, divided by the decode speed. The draft-head
column is `llama-speculative-simple` with greedy decoding and one drafted token per step, the
mean over five prompts of 256 generated tokens each, run three times; between 86 and 88 % of the
drafted tokens were accepted. Apple GPUs run the files; their speed with these two files is not
measured yet.

## Things to know

- **The CUDA kernels do not change the result.** The fused and the short-batch kernels give the
  same logits, bit for bit, as the plain kernels of the same formats, checked on a 512-token
  prompt followed by decode steps at 1 to 4 tokens a step on the three cards above. The
  exceptions are two choices of kernel that differ from upstream's. At 2 to 4 tokens a step a
  small F16 matrix (the expert routers) goes through the mat-vec kernel, which is faster there
  and rounds differently (`GGML_CUDA_MMVF_F16_THIN_COLS=1` restores upstream's choice). On an
  H100 a prompt batch of 64 tokens or more takes the chunked delta-net path that newer cards
  already take (`GGML_CUDA_NO_GDN_MMA_HOPPER=1` turns it off).
- **Different devices round differently.** The logits of two different cards, or of Metal and
  the CPU, are close but not equal; at a near tie between the top two tokens the text can differ.
- **Several slots and the draft head change the rounding.** A step that decodes more than one
  token uses other kernels than a step that decodes one, so a request decoded with a draft or
  beside other slots can differ at near ties from the same request alone. For a given set-up the
  result is repeatable.
- **The table in host memory needs host memory.** The second file is read through the page cache;
  the first requests after a start are slower until its rows are cached. Have about 32 GB of
  free host memory for the two files.

## Switches

Every kernel change can be turned off with an environment variable, to compare against the
previous behaviour.

| Variable | Effect |
|---|---|
| `GGML_CUDA_TIER=0..3` | Routed experts: 0 plain kernels, 1 both stacks in one launch, 2 with the gate, up and SwiGLU, 3 with the id lookups inside (default) |
| `GGML_CUDA_TIER_MAX_TOKENS`, `GGML_CUDA_HC_MIX_MAX_TOKENS`, `GGML_CUDA_HC_POST_NORM_MAX_TOKENS`, `GGML_CUDA_CONV_STEP_MAX_TOKENS` | The most tokens a step for which the fused kernel of that chain runs |
| `GGML_CUDA_NO_TIER_SINGLE=1` | A single expert stack not in the layout of the tiered kernel |
| `GGML_CUDA_NO_MMVQ_ROWS=1` | No rows-side-by-side layout for mat-vecs with short rows |
| `GGML_CUDA_NO_MMVQ_ROWS_MOE=1`, `GGML_CUDA_NO_MMVQ_ROWS_COLS=1`, `GGML_CUDA_MMVQ_ROWS_COLS_NO_FOLD=1` | That layout not for expert products, not at 2 to 4 columns, not with a chunk decoded once for the columns |
| `GGML_CUDA_MMVQ_ROWS_FOLD=000` | Three digits: two chunks a thread at 64, 32 and 16 threads a row |
| `GGML_CUDA_MMVQ_SPLIT_COLS=0`, `GGML_CUDA_NO_MMVQ_ONE_PASS=1` | No block per column for a small matrix at 2 to 4 columns; no four-rows-a-block layout for one-pass rows |
| `GGML_CUDA_NO_Q8_1_CACHE=1` | Kernels do not write the quantised copy of an activation for the mat-vec that reads it |
| `GGML_CUDA_NO_HC_MIX=1`, `GGML_CUDA_NO_HC_MIX_ROT=1` | The mixer of a hyper-connection block not in one kernel; not when its weights' input is rotated |
| `GGML_CUDA_NO_HC_POST_NORM=1`, `GGML_CUDA_NO_SHEXP_TAIL=1`, `GGML_CUDA_NO_REDUCTION_TAIL=1` | The output of a hyper-connection block without its norm, without the shared-expert tail, without the weighted sum of the routed experts |
| `GGML_CUDA_NO_GDN_GATES=1`, `GGML_CUDA_NO_RMS_MUL_SILU=1`, `GGML_CUDA_NO_RMS_MUL_SILU_FWHT=1` | Gated delta net: gates not in one kernel; output norm and gate not in one kernel; not with the rotation behind them |
| `GGML_CUDA_NO_GDN_MMA_HOPPER=1` | No chunked delta net on Hopper |
| `GGML_CUDA_MMVF_F16_THIN_COLS` | The most columns at which an F16 matrix of at most 512 columns goes through the mat-vec kernel (default 4; 1 is upstream's choice) |
| `GGML_CUDA_NO_CONV_STEP=1`, `GGML_CUDA_NO_CONV_STEP_NORM=1`, `GGML_CUDA_NO_CONV_REPLAY=1` | Linear-attention convolution: one token not in one kernel; without the q and k norms; the replay after a rollback not in one kernel |
| `GGML_CUDA_NO_GET_ROWS3=1` | The three gathers of a delta-net cell as three launches |
| `GGML_CUDA_NO_FWHT_IN_PLACE=1` | The fused rotation of a weight's input not when its result lies on its input |
| `GGML_CUDA_NO_CONCAT_GATHER0=1` | The two-part output head as a concat and a gather |
| `GGML_CUDA_NO_SIDE_STREAM=1` | One CUDA stream (`GGML_CUDA_SIDE_DEBUG=1` prints the regions that run on the second) |
| `LLAMA_SPEC_MTP_NO_DEFER=1`, `LLAMA_SPEC_MTP_NO_PAD=1` | Draft head: the catch-up of a verified batch as its own decode; draft batches not kept at one size |
| `LLAMA_KV_DIRECT_DISABLE=1` | `--no-kv-offload`: the CPU computes the attention, as for other models, in place of the GPU reading the cache in system memory |
| `LLAMA_FILE_BUFFERS=1` | Metal: weights read from the file without mapping it, as on a device with a small address space |

## License

MIT, as upstream llama.cpp.
