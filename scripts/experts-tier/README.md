# Experts on the drive: an experiment

For models whose experts do not fit in RAM. Not a feature, not for use, and not to be merged: branches on top of two releases
that try out what a real version should do. Linux, and what the processor computes also on macOS.

| model | branch | release |
|---|---|---|
| T-DeepSeek-V4.1-Flash | `experts-tier-trial` | `t-ds4.1-v1.1-e527761` |
| the same on Arm, and on a Mac | `experts-tier-trial-arm` | the same, with the packed kernels for Arm of `cpu-kernels-deepseek-all` |
| T-NemoChonk-Flash-422B-A24B-Preview | `experts-tier-trial-nemochonk` | `t-nemochonk-v1.0-ce0c72e` |

A mapped model file that is larger than the RAM is read through the system's file cache, page by page, and the pages that the next
token needs are often the ones that just had to leave. Here the experts that the processor computes are not loaded at all. When a
product needs one that is not there, threads that do nothing else read it around the file cache, the computing threads pack it, and
it stays in a fixed amount of memory until others were used more recently.

    GGML_EXPERTS_TIER_MIB=21000 ./build/bin/llama-server -m MODEL ...    # for a PC with 32 GB; 52000 with 64 GB

The rest of the command is the usual one with experts in system memory. The file has to be mapped (the default), and the options
must allow packed weights: `--no-host`, no `--no-repack`. The first two answers fill the memory.

| variable | 1, the default | 0 |
|---|---|---|
| `GGML_EXPERTS_TIER_ORDER` | one order of last use for the experts of all tensors, which share blocks of memory | a fixed share of the memory for each size of expert |
| `GGML_EXPERTS_TIER_EARLY` | the experts of all three products of a layer are looked up before the first one, so that all parts of a missing expert are asked for at once | each product looks up its own just before it starts |
| `GGML_EXPERTS_TIER_PROMPT` | a long prompt computes with what is there while the rest is read and packed | it waits for the reads of a product, then for the packing, and computes then |
| `GGML_EXPERTS_TIER_OVERLAP` | the same for answers | answers wait for their reads |
| `GGML_EXPERTS_TIER_AHEAD` | the experts of later products are asked for as soon as they are known | only those of the product that starts |
| `GGML_EXPERTS_TIER_SHARE` | the threads take the work of a product piece by piece as it comes, and a thread that has packed a piece of an expert computes it at once, while it is in its cache | every thread has the same rows of every expert to compute |
| `GGML_EXPERTS_TIER_PACK` | rows are packed four at a time with vectors | one after the other |

`GGML_EXPERTS_TIER_QUESTION=N`: the experts of the last N tokens of a question or a prompt count as used, since the answer begins
with many of the same ones. A part of 2^k tokens, 128 or more, is taken for the middle of a longer prompt. It made answers 2 %
slower, with 32 and with 64 GB, so it is off (0: the order of last use knows answers only). `GGML_EXPERTS_TIER_IO=N` is the number
of threads that read (8), `GGML_EXPERTS_TIER_CHUNK_KIB=N` the size of one read (256).

## Long prompts on the graphics card

A release lets the graphics card compute the experts of every part of a prompt with 32 tokens or more, and copies them there out of
the mapped file. When they are not in RAM, one thread waits for them page by page. Each part reads nearly all experts once, so a part
should be as large as the card's memory allows: with `-b 4096 -ub 4096` half as much is read as with 2048. With the variables below
threads read the experts around the file cache into pinned memory, in pieces, and the experts of the later products of a layer while
the card computes the first ones. The form is that of the reader in upstream's MoE cache (ggml-org/llama.cpp#33698).

| variable | |
|---|---|
| `GGML_EXPERTS_TIER_DEVICE=N` | with `GGML_EXPERTS_TIER_MIB`: the card computes the experts of parts with N tokens or more, for example 1500, the processor those of smaller ones and of answers (0, the default: the processor computes all) |
| `LLAMA_EXPERTS_DIRECT_IO=1` | without it: for the experts of a mapped file that a release would copy through the file cache (`--no-repack`) |
| `LLAMA_EXPERTS_AHEAD=0` | only the experts of the product that starts are read |
| `LLAMA_EXPERTS_GUESS=1` | when all chosen experts are on their way, the first ones of the next layer are read before they are chosen, as many as the pinned memory holds: a large part uses most of them (0) |
| `LLAMA_EXPERTS_RAM=0` | with `GGML_EXPERTS_TIER_DEVICE`: experts are read even if the processor has them in its memory. By default they are copied from there, by threads of their own, so that they hold up no read |
| `LLAMA_EXPERTS_PINNED_MIB=N`, `LLAMA_EXPERTS_PIECE_KIB=N`, `LLAMA_EXPERTS_IO=N`, `LLAMA_EXPERTS_COPY=N` | pinned memory for each card (512, and a quarter of it for the copies), the size of one read (2048), threads that read (8) and that copy (4) |

For each part the server's log says how long it took, how much was read, how much came from RAM and how long nothing was on its way.

| file | |
|---|---|
| `compare.py` | the switches against each other on one PC with the model: speeds of answers and of a long prompt, GB read, and whether the texts are the same. It uses `scripts/speed-tests/drive.py` of the branch `speed-tests` |
| `drive_mac.py` | takes the place of `drive.py` for `compare.py` on a Mac |
| `arrive.cpp` | how long it takes until one, three or nine missing parts of an expert are there, by the size of the reads and by who waits for them; needs a large file on the drive and no model |
| `guess.cpp` | how many of the missing experts of the next layer its router names one layer earlier, from the input of the present layer's router; gives a table, no speeds |
| `../../tests/test-experts-tier.cpp` | the products of toy layers with experts from a file against the same with all experts in memory, bit for bit |

The commands are the ones for T-DeepSeek. For T-NemoChonk the first line takes the branch `experts-tier-trial-nemochonk`, the others
the names of its folder and file.

```bash
git clone --depth 1 -b experts-tier-trial https://github.com/TernaryNet/llama.cpp trial
git clone --depth 1 -b speed-tests https://github.com/TernaryNet/llama.cpp tests
cmake -S trial -B trial/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
ninja -C trial/build llama-server test-experts-tier experts-guess && trial/build/bin/test-experts-tier

# the server is started in WORK/page/deepseek, which holds links to trial/build and to the model's files
python3 trial/scripts/experts-tier/compare.py tests/scripts/speed-tests/drive.py WORK deepseek \
  "./build/bin/llama-server -m T-DeepSeek-V4.1-Flash-1214-00001-of-00005.gguf ..." 32:21000 64:52000

# with the options of the server for the places of the weights; with less RAM than the experts take, GGML_EXPERTS_TIER_MIB in front
head -c 7000 trial/docs/build.md > text.txt; head -c 7000 trial/src/llama-graph.cpp >> text.txt
trial/build/bin/experts-guess -m T-DeepSeek-V4.1-Flash-1214-00001-of-00005.gguf -f text.txt -c 4096 -b 512 -ub 512 ... | tee guess.txt

g++ -O2 -std=c++17 -pthread trial/scripts/experts-tier/arrive.cpp -o arrive && ./arrive MODEL_FILE

# long prompts on the graphics card: one answer and the prompt with each of the ways, all in parts of 4096 tokens
python3 trial/scripts/experts-tier/compare.py tests/scripts/speed-tests/drive.py WORK deepseek \
  "./build/bin/llama-server -m T-DeepSeek-V4.1-Flash-1214-00001-of-00005.gguf ... --no-host -b 4096 -ub 4096" \
  64:52000 --answers 1 --sets mapped,direct,pack,device,guess,ram
```

On a Mac the first line takes the branch `experts-tier-trial-arm`: the release has no packed kernels for Arm, and only packed experts
are kept. The model has to be on a drive that is faster than a network volume, and Metal stays off, since the experts that it
computes are not kept by the experiment. A Mac with 24 GB:

```bash
cmake -S trial -B trial/build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF
cmake --build trial/build -j --target llama-server test-experts-tier && trial/build/bin/test-experts-tier
SPEED_TESTS=tests/scripts/speed-tests python3 trial/scripts/experts-tier/compare.py trial/scripts/experts-tier/drive_mac.py WORK deepseek \
  "./build/bin/llama-server -m T-DeepSeek-V4.1-Flash-1214-00001-of-00005.gguf ... --no-host" 0:12000 --sets mapped,pack,four
```
