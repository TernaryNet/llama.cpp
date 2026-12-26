# Sending weights to the graphics card ahead of time: an experiment

For models that lie partly in RAM. Not a feature, not for use, and not to be merged: a branch on top of qwen4 that tries out one
change of ggml's scheduler. It is off by default.

Weights in RAM that the graphics card computes with, for example the experts of a long prompt, are copied to the card at the start
of the split that uses them. The copy waits until the card has computed everything before it, and the card waits for the copy, so
the card and its slot take turns. With this change a second stream sends the weights of the next products while the card computes,
and events keep the two streams in order. The results have the same bits.

    GGML_SCHED_AHEAD_MIB=512 ./build/bin/llama-server -m MODEL -ngl 999 -ncmoe 99 -lm none -b 2048 -ub 2048 ...

| variable | |
|---|---|
| `GGML_SCHED_AHEAD_MIB=N` | memory of the card for these weights, with the ones in use (0, the default: off). It should hold the experts of two or three layers. The log says how many weights are sent ahead and how much memory they take |
| `GGML_SCHED_AHEAD_BATCH=N` | parts of a prompt with fewer tokens copy only the experts that they use, at the start of the split as before (1024). Larger parts use most of the experts, and their stacks are sent as a whole, before it is known which experts are needed |
| `LLAMA_MOE_MAPS=early`, `twice` | for models with two stacks of experts, whose small maps say where an expert lies. With the maps in RAM too (faster answers), a long prompt waits for the card at each look-up. `early` looks up all products of a layer at once, `twice` keeps a second copy of the maps (a few KiB a layer) on the card, for parts of 32 tokens or more |

What it needs:

- One graphics card with a backend that keeps the order of two streams by events, in practice CUDA. HIP has the same code but was not
  tried. Do not switch it on with other backends.
- `-lm none`. By default the model file is mapped. Such memory is not page-locked, and the driver would copy it piece by piece on the
  thread that prepares the next split. The log says so if weights are not sent ahead for this reason. A large table whose rows are
  read on demand stays mapped.
- One copy of the graph, so no pipeline parallelism.

If the card has not enough memory for it, the log says so and the program goes on without.

| file | |
|---|---|
| `compare.py` | a long prompt with the file mapped, with page-locked weights, with these weights sent ahead, and with everything on the card, in parts of several sizes; for each size how many weights are sent ahead, in how many pieces the graph is computed, and the size of the card's compute buffer; then the logits of a text, bit for bit |
| `../../tests/test-sched-ahead.cpp` | toy models on a device made of threads that does everything as late as it may (`tests/late-device.h`): the same bits as without the change, also after aborted graphs, for a graph that is computed again, and without enough memory |

```bash
git clone --depth 1 -b upload-ahead-trial https://github.com/TernaryNet/llama.cpp trial
cmake -S trial -B trial/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
ninja -C trial/build llama-bench llama-results test-sched-ahead && trial/build/bin/test-sched-ahead 2> /dev/null | tail -n 1

# all experts in RAM; then the same with the small maps of a model with two stacks of experts in RAM as well, in one place and in two
python3 trial/scripts/upload-ahead/compare.py trial/build/bin MODEL --card
# also with a text as the prompt: its tokens use other experts than llama-bench's random ones, and another number of them
python3 trial/scripts/upload-ahead/compare.py trial/build/bin MODEL --card --mib 256 --maps early,twice --place '-ot \.ffn_.*_(exps|map)=CPU' --text
```
