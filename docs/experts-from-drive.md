# Plan: experts from the drive

A mixture-of-experts model that is larger than the RAM runs from the mapped file today: the system reads a page when a kernel
touches it, one fault after another, and keeps a second copy of what the kernels have packed. This plan replaces that for the
experts that the processor computes. They stay in the model file, a part of the RAM holds the ones that were used last, and
what is missing is read by threads of its own while the others compute.

Nothing of this is merged. The page says what is known from an experiment, what the first version has to do, in which order to
build it, and how to tell that it works.

## What it is worth

T-DeepSeek V4.1 Flash, tokens per second, the experiment against the mapped file:

| Machine | Answers | Prompt |
|---|---|---|
| Apple M4 with 24 GB, processor alone, 12 readers | 0.83 → 3.32 | 2.7 → 12.6 |

For a model just above the memory the gain is small: T-NemoChonk Nano and T-Qwen3.8 on the same machine gained 1.3 to 1.4 times in
answers from the newer kernels for weights that are not packed, without any of this. A model that fits must not change at all.

## What exists

- Branch `experts-tier-trial` (Linux, on an older DeepSeek branch) and `experts-tier-trial-arm` (macOS too): the experiment. It is
  switched by environment variables and is not meant to be merged. Read it for the mechanism and for its scripts, do not build on it.
- Branch `cpu-experts-one-step`: a layer's experts in one step, with all expert ids known before the first product. In
  `all-models` already.
- Upstream's `src/llama-moe-cache.cpp`, in `all-models` now: a cache of experts on a graphics card (`docs/moe-cache.md`), with a reader
  that goes around the page cache on Linux, Windows and macOS (`moe_cache_reader`), and a function for the free memory with the
  limits of containers (`llama_get_memory_available`).
- Upstream's `--lazy-mode`: rows of one large table, read through the mapping. It does not cover experts: no packing, no order of last
  use, and the reads are page faults.
- Branch `experts-drive-draft`: this page and a draft of steps 1 and 2 below, on `all-models` with upstream's a7309679f in it. Start
  there. What is tested and what is not stands under "State of the draft".

## State of the draft

| Part | Files | State |
|---|---|---|
| The memory of the experts | `ggml/src/ggml-cpu/expert-memory.*`, `repack-fork.cpp`, `ggml-cpu.h` | `test-cpu-experts` passes on x86 with AVX-512, AVX2 and SSE4.2 and on emulated Arm; no report from the thread and address sanitizers |
| The loader | `src/llama-experts.*`, `llama-model-loader.*`, `llama-model.cpp`, option `--experts-ram` | works with small generated models on Linux: experts in one stack or in two, of the types in T-DeepSeek and T-Qwen3.8, with and without scales, give the same bits as with all experts in RAM. The same holds with the rest of the model on a CUDA card, and for a model in several files. A released model, T-NemoChonk Nano, gives the same text at temperature 0 with half and with a quarter of its experts in RAM as with all of them, with a card and with `-ngl 0`, for short prompts and for one of 3,200 tokens; by itself (-1) it leaves Nano in RAM where it fits. T-DeepSeek V4.1 Flash, larger than the RAM, turns it on by itself and gives the same text as the mapped file with the rest of the model on a card, for short prompts, a change of topic and a prompt of 3,300 tokens. Answers and prompts are faster than from the mapped file in each of three rounds, but the goal of twice as fast is reached only for prompts |
| Measuring | `llama_model_get_experts_stats`, `llama-bench`, `llama-server`, `tests/test-experts-file.cpp` | the counters of `ggml_backend_cpu_experts_get_stats` are in all formats of `llama-bench`, in the server's lines for a request (prompt and answer apart) and in `llama_perf_context_print`. The test writes small models and compares the bits, on the processor alone and with a card; on the processor alone it has no report from the thread, address and undefined-behaviour sanitizers |

Known gaps of the loader: `--check-tensors` passes over the experts that stay in the file; the reserve for the context, the compute buffers
and other programs is a guess (2 GiB, or a sixteenth of the free memory if that is more) and leaves little for other programs. It does not
know of the prompt cache of `llama-server`, which grows up to 8 GiB: where RAM is short, give `--cache-ram 0` and a small
`--ctx-checkpoints`; with a graphics card a long prompt is computed by
the processor when the experts stay in the file; on Windows and macOS it compiles, but nobody has loaded a model with it there. Q8_0 experts
stay in the file only where the kernels pack them (on x86 with `vpdpbusd`): elsewhere they are loaded or mapped as a whole, whatever
`--experts-ram` says, and `test-cpu-experts` has 713 cases instead of 716.

`llama-server` shows the loader's lines about the experts only with `-lv 4`. Without it, the lines "experts read" after each request tell that
the experts are in the file: there are none if everything is in RAM.

Where the CPU computes the experts, all of a layer's experts are one part of the graph on the CPU, from the lookup of their rows to the
weighted sum. This is so for experts that only the CPU can read (packed in RAM, or in the file), and for those in host memory or in the
mapped file in steps of fewer tokens than a card takes over (32). Longer steps with the mapped file are computed on the card, and round
differently: to compare texts, give both sides `--no-op-offload` and the same `-ub`.

For speed: with `-b` and `-ub` of 2048 or more, as the card's memory allows, each expert is read less often for a long prompt. The card has little to do between the experts of two layers
and may fall to low clocks: look at them during an answer, and lock them if they do.

If the rest of the model does not fit on the card, leave a part of it in the card's host memory, e.g.
`-ot "ffn_(up|down)_shexp=CUDA_Host"`: the CPU computes with it for single tokens, and the card takes over for a long prompt. With
`=CPU` and `--no-host` it is packed, and the CPU computes long prompts, too. Leave a few hundred MiB of the card free: some memory is only
taken when a long prompt comes.

Tried without success, with T-DeepSeek V4.1 Flash: to guess the experts of the next layers for single tokens (of the missing ones too few are
guessed), other orders than that of last use (a few percent at most), and to compute down's products of the experts that are there during the
reads of up and gate (no gain on a real model).

What the merge with upstream changed:

- The free memory comes from `llama_get_memory_available`. Ours is gone.
- The reader stays ours. Upstream's reads into pinned memory for an upload to a card and cannot be reached from outside
  `llama-moe-cache.cpp`. The two do the same around the page cache, so a repair of one belongs into the other. 8 threads and 2 MiB a
  read there, 12 threads and 256 KiB here.
- Upstream refuses to start when experts lie in a CPU buffer that is not host memory and there is no cache on a card
  (`llama_moe_cache::required`). `CPU_EXPERTS` is such a buffer, but its experts are computed by the processor, so the cache passes over
  them now (`llama_experts_in_file`).
- With `--moe-cache-mib` or `--moe-cache-fit` the default (-1) leaves nothing in the file: the cache cannot read `CPU_EXPERTS` yet. With
  both `--experts-ram N` and a cache, the cache leaves out the layers that stay in the file.
- Products can have results in BF16 now. `CPU_EXPERTS` takes only those in F32, as `CPU_REPACK` does.
- Upstream does not read ahead in a mapped file when experts for the processor are in it and a card takes a part of the model. Experts that stay
  in the file do not count there.

## How it works

1. A buffer type of its own, `CPU_EXPERTS`, among the extra buffer types of the CPU backend. A stack of experts in it has an address
   but no memory behind it.
2. The memory is cut into blocks of one size for all tensors. An expert is away, coming, or there. One order of last use covers all
   experts of all layers.
3. An expert is read in pieces of about 256 KiB. The threads that read only read. The threads that compute pack each piece as
   `CPU_REPACK` would have and compute with it at once; what is there already is computed first.
4. All missing experts of a layer are asked for before its first product.
5. A long prompt touches nearly every expert. What it reads goes to the back of the order, so that it does not push out what answers need.
   Only the experts that most of its tokens need count as used last, for 3/4 of the room: the answer needs many of them again. A short
   prompt, whose experts would need less than 3/5 of the room, counts like any other text.
6. A long prompt needs in a layer mostly the experts that it needed there for the tokens before. While the card works between two layers,
   the threads that read bring those of the next layer that are away, and pack them (`read_ahead`). When its step begins, what is not there
   yet is asked for as always.
7. The loader decides once, at the start, and says so in the log: if the experts, the rest of the model and a reserve fit into the free
   RAM, nothing changes.

The interface between the two halves is five functions in `ggml-cpu.h`, also reachable by name for a backend that is loaded as a
library:

| Function | Purpose |
|---|---|
| `ggml_backend_cpu_experts_buffer_type()` | the buffer type |
| `ggml_backend_cpu_experts_set_source(tensor, read, file, offs, layer)` | where a stack lies; `read` brings bytes of the file to an aligned address |
| `ggml_backend_cpu_experts_start(buffer, params)` | bytes of memory, alignment of the reads, number of readers; false if the memory is too small for one layer |
| `ggml_backend_cpu_experts_get_stats(buffer, stats)` | experts used, experts read, bytes, time spent waiting |
| `ggml_backend_cpu_experts_try_get(tensor, data, offset, size)` | the file's bytes of experts that are in memory, for a graphics card |

## Order of work

Each step is a change of its own, with its test, and leaves the behaviour as it was until step 3.

1. The memory of the experts in `ggml-cpu` and `test-cpu-experts`. The test's file is an array in memory with slow, short and
   reordered reads.
2. The loader: mark the expert stacks that the processor computes, decide when all tensors are known, open the files a second
   time around the page cache, keep the mapping from reading those ranges ahead, and fall back to the mapped file with a line in the
   log if the memory is too small. Option `--experts-ram N` in MiB: -1 decides by itself, 0 never. `llama-bench` needs the same option.
3. Measure on a real model (below), then set the default to -1.
4. Prompts through a graphics card. Upstream's cache can only take experts from host memory or from the file. It gets the experts that
   are in RAM by `try_get` as a second source, so that a long prompt does not read them again. See "The cache on a card" for what is in the way. In the experiment this gave 1.36 times
   the prompt speed on a PC with 64 GB and 1.13 times with 32 GB, against reading everything from the drive.
5. Later: experts on the card and in RAM that are not the same ones; a list of the most used experts, kept from the last run, to fill the
   memory at the start; copies back to the file's bytes on Arm, which the newest packed forms cannot do yet.

## The cache on a card

Read in the code of the merge, not measured:

- It takes a layer only if all of its experts are in the processor's memory, and it looks up experts for up to 32 tokens at a time. Larger
  batches copy whole experts.
- Its reader goes around the page cache by itself when the mapped experts are more than 1.2 times the available memory.
  `LLAMA_MOE_CACHE_DIRECT_IO=0` or `1` decides instead. A read that fails falls back to the mapped file.
- It does not work with layers whose experts are split into two stacks of different types, as in most of our models: `llama-context.cpp`
  refuses to start with both. A slot map has one row for each expert of one stack, and only the first stack is collected.
- The smallest step that opens it: a slot map for each stack, filled from the maps that say in which stack an expert is, and the second
  stack collected as a bank of its own.
- The processor's share of the misses (`--moe-cache-cpu-share`) is off for rotated weights.

## Rules

- The same bits as with all experts in RAM, for every size of the memory, number of threads and batch size. This is what makes
  the rest testable.
- Off when the model fits, without a change in speed or memory.
- Linux, Windows and macOS from the first version.
- A read may give less than was asked for, or be interrupted: go on from an aligned place. A read that fails ends with a clear message.
- Slots and the read buffers count in the size that the user gives.

## Traps that the experiment found

- Waiting loops must only pause. `sched_yield` in them made one layer in a hundred stand still for 50 to 90 ms as soon as the machine had
  other work; a mean over many rounds hides it, so look at the 99th percentile and the worst layer.
- Joined products (the two stacks of a layer in one step) hand a copy of the node on. Do not look nodes up by pointer.
- Four readers are too few although a drive test may say that four fill the drive: under the real pattern readers often have no work. 8 gave
  3.08 answers a second, 12 and 16 gave 3.32.
- macOS has pages of 16 KiB: alignment and limits in tests have to ask the system.
- The size of a group of rows in the file and in memory differ for some types. Keep two numbers from the start.
- Linux refuses one large writable block beyond RAM and swap. Take the memory at the start with several threads; on slow machines this
  takes 15 to 30 seconds for 50 GB, so say so in the log.
- A test in which everything fits says nothing. Test with memory for all, for half, and for hardly any experts.
- A switch that did nothing looks like a result of 1.00. Count what was read and stop the comparison if the counter did not move.

## How to measure

- First the drive by itself: reads of 256 KiB around the page cache at random places, 1 to 16 readers. Everything else is compared with
  that number.
- A model clearly larger than the free RAM. `llama-bench` with a prompt of 512 and 128 generated tokens, three rounds, mapped file and
  drive in turns, page cache dropped before each start. Then a server with a few long answers and a change of topic between
  them: `llama-bench` uses few different experts and flatters the result.
- Write down for each run: tokens a second, bytes read for a token, the time spent waiting, the largest memory (own and mapped apart),
  readers, size of the memory for experts.
- Sizes: all that is free, half of it, and the smallest that starts.
- With a graphics card: the experts in RAM and on the drive (`-ncmoe 99`), everything else on the card. Without step 4 long
  prompts are computed by the processor and can be slower than today with the card. Compare both before the default is set.
- Expected for answers: at most the drive's speed divided by the bytes that a token misses. If the result is below 70 % of that, look at the
  waiting time before anything else.

## Done when

1. `test-cpu-experts` and the whole of `test-backend-ops` pass on x86 and Arm, also under the thread and address sanitizers.
2. A model that fits loads and runs as before, with one line more in the log.
3. T-DeepSeek V4.1 Flash on a machine with too little RAM is at least twice as fast in answers as from the mapped file, with the same text at
   temperature 0.
4. Linux, Windows and macOS have each run a real model once.
