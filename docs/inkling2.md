# Inkling 2 on llama.cpp

Upstream llama.cpp runs Inkling 2. This branch adds what the low-bit build of its small model,
T-Inkling2-Mini, needs, and the kernels that make it fast on CUDA, Metal and the CPU.

## Quick start

Build the server, download T-Inkling2-Mini, and start it. On a Mac, use `-DGGML_METAL=ON` in place
of `-DGGML_CUDA=ON`.

```bash
git clone -b all-models https://github.com/TernaryNet/llama.cpp && cd llama.cpp
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
ninja -C build llama-server

hf download TernaryNet/T-Inkling2-Mini-GGUF T-Inkling2-Mini.gguf --local-dir .

./build/bin/llama-server -m T-Inkling2-Mini.gguf -ngl 99 -fa on -c 98304 -np 1 \
    --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0
```

The server then answers OpenAI-style requests on `http://127.0.0.1:8080/v1/chat/completions`.
Always pass `-c`: the model's own context length is 1,048,576 tokens, and the server sizes its
cache for the value it is given (see [Context, slots and memory](#context-slots-and-memory)).
`-c 98304` leaves room for a long answer, which on hard problems can pass 64,000 tokens; use a
smaller value on a device with less memory.

## What is added for Inkling 2

- **Graph ops.** Seven ops, each for a chain of nodes of the graph: the relative bias in the
  attention mask, the clip of Q, K and R, the short convolution, the mix over the depth, the
  activation of the experts, and the joined norms and the gated update of the loop control. The CPU
  and Metal have kernels for all of them. CUDA has them for the short convolution, the mix over the
  depth and the loop control, and fuses the chains of the others, which takes as few kernels. A
  device without an op runs its chain. The mask with the relative bias is made only where flash
  attention cannot take that bias itself, which the CPU and CUDA can.
- **Rotated experts.** The input of the experts and of their down projection goes through signs
  and a Hadamard matrix, which runs as a Walsh-Hadamard transform.
- **Two formats in one expert stack.** The gate and up projections of a layer can be stored as a
  plain stack and a rich stack with more levels per weight.
- **Stacked weights.** Weights that read the same input are laid side by side at load, so that one
  matrix product does the work of up to four when 1 to 8 tokens are decoded.
- **LoopCD.** An optional sampling-time setting for the looped model, off by default.
- **The DSpark draft head.** Speculative decoding with the model's own draft head, a second GGUF
  file, with a cut-off at low confidence.

The weight formats (`T3_1`, `P5_1`, `U9_1`) are the ones that [T-Qwen4](t-qwen4.md) uses too.

## Model files

The files are at
[TernaryNet/T-Inkling2-Mini-GGUF](https://huggingface.co/TernaryNet/T-Inkling2-Mini-GGUF) on
Hugging Face. The model card describes the weights and the accuracy measurements.

| File | Size | What it is |
|---|---|---|
| `T-Inkling2-Mini.gguf` | 7.78 GB | The model: 26 billion weights at 2.39 bits per weight on average |
| `inkling2mini_dspark_q8_0.gguf` | 0.45 GB | The draft head, optional, for faster decoding |

```bash
hf download TernaryNet/T-Inkling2-Mini-GGUF T-Inkling2-Mini.gguf --local-dir .
hf download TernaryNet/T-Inkling2-Mini-GGUF inkling2mini_dspark_q8_0.gguf --local-dir .
```

Upstream llama.cpp cannot load them: it does not know the weight formats. They are for text only,
there is no image projector file.

## Run

### Server

```bash
./build/bin/llama-server -m T-Inkling2-Mini.gguf -ngl 99 -fa on -c 98304 -np 1
```

`-ngl 99` puts every layer on the GPU. No chat-template flag is needed: the server takes the
template stored in the file and uses its handler for this model family.

### Context, slots and memory

- `-c` is the total context in tokens, shared by all slots: with `-np N` each slot gets `-c` divided
  by N. A request longer than its slot's context is refused with HTTP 400; it is not truncated.
- `-np` is the number of requests served at once. For a single user, pass `-np 1`.
- GPU memory grows with the context. On an RTX PRO 6000, weights included, one slot of 262,144
  tokens took 23.2 GB, and four slots of 8,192 tokens 12.6 GB (measured on branch `inkling`).

### Sampling

The accuracy numbers on the model card were measured with temperature 1.0 and no other filter. The
server's own defaults differ, so set them, here or per request as `temperature`, `top_p`, `top_k`
and `min_p`:

```bash
--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0
```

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

The model can call a tool that the request does not offer, for example one of an earlier turn. The
call is returned under the name the model gave, so check the name before you run it.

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

`"none"` shortens the thinking but does not remove it. Answers to hard problems are long, most of
it thinking. Allow a large `max_tokens` for those: the model card's measurements allowed up to
64,000 output tokens.

### LoopCD

LoopCD is off by default. It compares the model's output after all passes through its looped blocks
with its output after the first pass, and pushes the result away from the first-pass output. It
shortens the model's thinking. There are two modes:

| Mode | Weight |
|---|---|
| `logits` | fixed, default 0.3; the "LoopCD on" accuracy column of the model card |
| `adaptive` | up to the given value (default 0.5), larger the closer the top two tokens are |

```bash
./build/bin/llama-server -m T-Inkling2-Mini.gguf -ngl 99 -fa on -c 98304 -np 1 \
    --override-kv inkling2_loop.loopcd.mode=str:logits,inkling2_loop.loopcd.w=float:0.3
```

With `llama-bench`, pass the two keys as two `--override-kv` options. LoopCD costs speed, and the
attention cache is 12.5 percent larger (54 layer caches per slot in place of 48).

### Draft head

The draft head proposes several tokens at a time and the model verifies them in one batch:

```bash
./build/bin/llama-server -m T-Inkling2-Mini.gguf -ngl 99 -fa on -c 98304 -np 1 \
    -md inkling2mini_dspark_q8_0.gguf --spec-type draft-dspark --spec-draft-n-max 4 \
    --spec-draft-n-ubatch 64 -ngld 99
```

`--spec-draft-n-max` is the number of tokens drafted per step; 3 or 4 was fastest on the devices we
measured. When the draft head is active the server log has a line with `recurrent Markov head with
the target context (f_rnn), block of 8`. At a positive temperature, `--spec-draft-sampling
probabilistic` draws the draft and verifies it by rejection.

Output with the draft head can differ from plain decoding at near ties between the top two tokens,
because verifying several tokens in one batch changes the order of floating-point operations.

`convert_inkling2_mtp_to_gguf.py` makes the draft file from the checkpoint's `mtp.safetensors`. A
draft file made with `convert_hf_to_gguf.py --dspark` (see [speculative.md](speculative.md)) runs
too, with upstream's graph for it.

### A file with stacked weights

The weights are stacked when the model is loaded into memory. A file that is mapped, the default for
layers that stay in host memory and on macOS and iOS, keeps them apart, unless the file has them
stacked already:

```bash
./build/bin/llama-gguf-stack-attn T-Inkling2-Mini.gguf T-Inkling2-Mini-stacked.gguf
./build/bin/llama-gguf-stack-attn T-Inkling2-Mini.gguf --compare T-Inkling2-Mini-stacked.gguf
```

## Measured speed

T-Inkling2-Mini, tokens per second, measured on branch `inkling` (release v1.3), an older llama.cpp
with partly other kernels on CUDA. This branch has not been timed yet.

| Device | Prompt, 512 tokens | Decode | Decode with LoopCD | Decode with the draft head |
|---|---|---|---|---|
| NVIDIA RTX PRO 6000 | 8,609 | 234 | 202 | 344 |
| NVIDIA H100 | 6,044 | 219 | 192 | 280 |
| NVIDIA L40S | 6,438 | 147 | 126 | 210 |
| Apple M2 Pro (Metal) | 296 | 32.5 | 29.7 | 36.3 |

The first three columns are `llama-bench -ngl 99 -fa 1 -ub 512 -b 2048 -p 512 -n 128 -r 5`, LoopCD
with `adaptive`, 0.5. The draft-head column is `llama-server` with one slot, greedy decoding, the
mean over 12 prompts of 128 generated tokens each, with 4 drafted tokens per step (3 on the H100)
and, on Metal, `LLAMA_DSPARK_CONF_MIN=0.6`.

## Things to know

- **Long sessions can loop.** On a long debugging session the model can repeat the same steps
  without progress. In agent use, set `max_tokens` and a limit on the number of turns.
- **Several slots change the rounding.** A request decoded while other slots are busy can differ
  from the same request alone at near ties between the top two tokens, for the same reason as with
  the draft head. For a given set-up the result is repeatable.
- **A warning at load is harmless.** The server prints `special_eos_id is not in special_eog_ids`;
  generation stops correctly.

## Switches

Each of these environment variables turns one part off, to compare against the graph without it.
They act on Inkling 2 only.

| Variable | Effect |
|---|---|
| `LLAMA_REL_BIAS_MASK_DISABLE` | `1`: the relative bias goes into the attention as an indexed bias, `0`: into a mask per head wherever the device has the op for that. Unset: into a mask only where flash attention has no indexed bias |
| `LLAMA_REL_BIAS_SINK_DISABLE=1` | The logits of the sink are subtracted outside the op of the bias |
| `LLAMA_CLIP_ROWS_DISABLE=1`, `LLAMA_SHORT_CONV_DISABLE=1`, `LLAMA_DEPTH_MIX_DISABLE=1`, `LLAMA_SITU_DISABLE=1`, `LLAMA_RMS_NORM_CAT_DISABLE=1`, `LLAMA_GATED_UPDATE_DISABLE=1` | That op as its chain of nodes, which the CUDA back end can fuse in its own way |
| `LLAMA_ROT_FWHT_DISABLE=1` | The rotations of the experts as matrix products (`lat`: only that of the input, `ff`: only that in front of the down projection) |
| `LLAMA_STACKED_ATTN_DISABLE=1`, `LLAMA_LOOP_CTRL_BATCH_DISABLE=1`, `LLAMA_MERGED_CTRL_DISABLE=1` | The weights of the attention, of the loop control, and its gains and forget gates not stacked |
| `LLAMA_SCHED_SLOTS=0` | One graph scheduler for all batch sizes |
| `LLAMA_DSPARK_CONF_MIN` | Greedy drafts end where the draft's confidence falls below this value. Default 0.3 with a CUDA device and off otherwise; `0` turns it off |
| `LLAMA_DSPARK_CONF_CUM` | `1`: that confidence is the product over the draft so far (default with a CUDA device), `0`: that of each token |
| `GGML_CUDA_SHORT_CONV_STATE_FUSE_DISABLE=1`, `GGML_CUDA_SHORT_CONV_SNAP_FUSE_DISABLE=1`, `GGML_METAL_SHORT_CONV_STATE_FUSE_DISABLE=1` | The short convolution does not store its new state, or its rollback snapshots, itself |
| `GGML_METAL_DEPTH_MIX_1P=0`, `GGML_METAL_REL_BIAS_HEADS_Z=0` | The depth mix in two passes; the heads of the bias in one loop |

## License

MIT, as upstream llama.cpp.
