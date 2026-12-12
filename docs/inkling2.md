# Inkling 2 on llama.cpp

This branch adds what llama.cpp needs to run Inkling 2 models, including the ternary Inkling 2 Mini,
on CUDA and Metal. It is based on upstream llama.cpp commit `44d50873b`.

## Quick start

Build the server, download the ternary Inkling 2 Mini, and start it. On a Mac, use `-DGGML_METAL=ON`
in place of `-DGGML_CUDA=ON`.

```bash
git clone -b inkling https://github.com/TernaryNet/llama.cpp && cd llama.cpp
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
ninja -C build llama-server

hf download TernaryNet/T-Inkling2-Mini-GGUF T-Inkling2-Mini.gguf --local-dir .

./build/bin/llama-server -m T-Inkling2-Mini.gguf -ngl 99 -fa 1 -c 98304 -np 1 \
    --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0
```

The server then answers OpenAI-style requests on `http://127.0.0.1:8080/v1/chat/completions`.
Always pass `-c`: the model's own context length is 1,048,576 tokens, and the server sizes its
cache for the value it is given (see [Context, slots and memory](#context-slots-and-memory)).
`-c 98304` leaves room for a long answer, which on hard problems can pass 64,000 tokens; use a
smaller value on a device with less memory.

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

There are no prebuilt binaries yet.

## Model files

The ternary Inkling 2 Mini is at
[TernaryNet/T-Inkling2-Mini-GGUF](https://huggingface.co/TernaryNet/T-Inkling2-Mini-GGUF) on
Hugging Face. Its model card describes the weights and the accuracy measurements.

| File | Size | What it is |
|---|---|---|
| `T-Inkling2-Mini.gguf` | 7.78 GB | The model: 26 billion weights at 2.39 bits per weight on average |
| `inkling2mini_dspark_q8_0.gguf` | 0.45 GB | The draft head, optional, for faster decoding |

```bash
hf download TernaryNet/T-Inkling2-Mini-GGUF T-Inkling2-Mini.gguf --local-dir .
hf download TernaryNet/T-Inkling2-Mini-GGUF inkling2mini_dspark_q8_0.gguf --local-dir .
```

Checksums are in `MANIFEST.sha256` in that repository. These files use the `T3_1` and `P5_1` weight
formats, so stock llama.cpp cannot load them. This release is text only: there is no image
projector file.

## Run

### Server

```bash
./build/bin/llama-server -m T-Inkling2-Mini.gguf -ngl 99 -fa 1 -c 98304 -np 1
```

`-ngl 99` puts every layer on the GPU. No chat-template flag is needed: the server takes the
template stored in the file and uses its handler for this model family.

### Context, slots and memory

- `-c` is the total context in tokens, shared by all slots: with `-np N` each slot gets `-c` divided
  by N. A request longer than its slot's context is refused with HTTP 400; it is not truncated.
- `-np` is the number of requests served at once. Without it the server starts four slots that share
  one context. For a single user, pass `-np 1`.
- GPU memory grows with the context. Measured on an RTX PRO 6000 (96 GB), weights included: one slot
  of 262,144 tokens takes 23.2 GB, and each further slot of that size about 8.4 GB more. Four slots
  of 8,192 tokens take 12.6 GB.

### Sampling

The accuracy numbers on the model card were measured with temperature 1.0 and no other filter. The
server's own defaults differ (temperature 0.8, top-k 40, top-p 0.95, min-p 0.05), so set them:

```bash
--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0
```

The same values can be sent per request as `temperature`, `top_p`, `top_k` and `min_p`.

### Chat and tool calls

Chat completions and tool calls work through `/v1/chat/completions` with no extra server flag:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "How many lines does /etc/hostname have? Use the bash tool to find out."}],
  "tools": [{"type": "function", "function": {
    "name": "bash",
    "description": "Execute a bash command",
    "parameters": {"type": "object",
                   "properties": {"command": {"type": "string", "description": "The bash command to execute"}},
                   "required": ["command"]}}}],
  "max_tokens": 1024
}'
```

In the reply:

- `choices[0].finish_reason` is `"tool_calls"` when the model calls a tool.
- `choices[0].message.tool_calls` lists the calls. Each has an `id` and a `function` with `name`
  and `arguments`; `arguments` is a JSON string, here `{"command":"wc -l /etc/hostname"}`.
- `choices[0].message.reasoning_content` holds the model's thinking as plain text.
- `choices[0].message.content` holds the answer, and is empty when the turn is only a tool call.

Send a tool's result back as `{"role": "tool", "tool_call_id": ID, "content": "..."}`. With
`"parallel_tool_calls": true` in the request the model can return several calls in one reply.

Across the turns of a conversation the server reuses its cache for the part of the prompt it has
already seen, so each turn processes only the new tokens.

### Thinking effort

The model thinks before it answers. The request field `reasoning_effort` sets how much:

| Value | Effort |
|---|---|
| `"none"` | 0 |
| `"minimal"` | 0.1 |
| `"low"` | 0.2 |
| `"medium"` | 0.7 |
| `"high"` (default) | 0.9 |
| `"xhigh"`, `"max"` | 0.99 |

A number from 0 to 0.99 also works. `"none"` shortens the thinking but does not remove it. The
fields `enable_thinking` and `reasoning` are ignored.

Answers to hard problems are long, most of it thinking. Allow a large `max_tokens` for those: the
model card's measurements allowed up to 64,000 output tokens.

### LoopCD

LoopCD is off by default. It compares the model's output after all passes through its looped blocks
with its output after the first pass, and pushes the result away from the first-pass output. It
shortens the model's thinking. There are two modes:

| Mode | Weight | Used for |
|---|---|---|
| `logits` | fixed, default 0.3 | the "LoopCD on" accuracy column of the model card |
| `adaptive` | up to the given value (default 0.5), larger the closer the top two tokens are | the LoopCD speed numbers below |

```bash
./build/bin/llama-server -m T-Inkling2-Mini.gguf -ngl 99 -fa 1 -c 98304 -np 1 \
    --override-kv inkling2_loop.loopcd.mode=str:logits,inkling2_loop.loopcd.w=float:0.3
```

With `llama-bench`, pass the two keys as two `--override-kv` options.

LoopCD costs speed and memory: decoding was 9 to 14 percent slower on the devices below (measured
with `adaptive`, 0.5), and the attention cache is 12.5 percent larger (54 layer caches per slot in
place of 48).

### Draft head

The draft head proposes several tokens at a time and the model verifies them in one batch. It runs
through `llama-server`; `llama-bench` cannot draft.

```bash
./build/bin/llama-server -m T-Inkling2-Mini.gguf -ngl 99 -fa 1 -c 98304 -np 1 \
    -md inkling2mini_dspark_q8_0.gguf --spec-type draft-dspark --spec-draft-n-max 4 --spec-draft-n-ubatch 64 -ngld 99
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

## Measured speed

Ternary Inkling 2 Mini, tokens per second, on this branch.

| Device | Prompt, 512 tokens | Decode | Decode with LoopCD | Decode with the draft head |
|---|---|---|---|---|
| NVIDIA RTX PRO 6000 | 8,609 | 234 | 202 | 344 |
| NVIDIA H100 | 6,044 | 219 | 192 | 280 |
| NVIDIA L40S | 6,438 | 147 | 126 | 210 |
| Apple M2 Pro (Metal) | 296 | 32.5 | 29.7 | 36.3 |

The first three columns are `llama-bench -ngl 99 -fa 1 -ub 512 -b 2048 -p 512 -n 128 -r 5`. The
draft-head column is `llama-server` with one slot, greedy decoding, the mean over 12 prompts of 128
generated tokens each, with 4 drafted tokens per step (3 on the H100) and, on Metal,
`LLAMA_DSPARK_CONF_MIN=0.6`. Decoding slows as the prompt grows: on the RTX PRO 6000 one stream
decodes about a third slower at 113,000 tokens of context than on a short prompt.

## Things to know

- **Long sessions can loop.** On a long debugging session the model can repeat the same steps
  without progress. In agent use, set `max_tokens` and a limit on the number of turns.
- **Several slots change the rounding.** A request decoded while other slots are busy can differ
  from the same request alone at near ties between the top two tokens, for the same reason as with
  the draft head. For a given set-up the result is repeatable.
- **A warning at load is harmless.** The server prints `special_eos_id is not in special_eog_ids`;
  generation stops correctly.
- **Backend sampling on the tag `inkling-v1-036fa84`:** serving with backend sampling (`-bs`) and several
  requests at a time (more than one slot in use) could reuse a stale random draw, which made long answers
  more likely to fall into repetition. It is fixed after that tag. On the tag itself, set
  `LLAMA_SCHED_SLOTS=0` in the server's environment. Commands without `-bs`, as on this page, were not
  affected.
- **Not yet checked:** the prompt cache across turns together with the draft head, and image input.

## Switches

Every kernel change can be turned off with an environment variable, to compare against the
previous behaviour.

| Variable | Effect |
|---|---|
| `LLAMA_DSPARK_CONF_MIN` | Draft cut-off: stop a draft when the drafter's cumulative confidence falls below this value. Default 0.3 with a CUDA device and off otherwise; `0` turns it off. `0.6` is a good setting on Metal |
| `LLAMA_SCHED_SLOTS=0` | One graph scheduler for all batch sizes, as before (`1`: a second one only for a draft model's input) |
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
