# Rotated muse-glimmer files

The loader reads a muse-glimmer GGUF whose matrices are stored folded with a block Walsh-Hadamard rotation
(`prism.hadamard`, version 3), and whose token table is stored rotated. The audit of the graph's paths is the comment
at `case LLM_ARCH_MUSE_GLIMMER:` in `llama_model_base::load_hparams_hadamard` (`src/llama-model.cpp`).

| File | What it is |
|---|---|
| `rotated_gguf.py` | The writer's side: the rotation, every `prism.hadamard` key a file of this architecture carries, and how a file lays them out (`keys`, `show`); the tiny model of the checks (`tiny`) |
| `check_tiny.py` | The tiny model's files read back by `llama-readback` on the CPU and on CUDA, their logits compared, with gates |
| `gpu_run.sh` | Every check of this directory and the tests below on a box with a CUDA card, in one pass: `gpu_run.sh FORK_DIR OUT_DIR WORK_DIR` |
| `requirements.txt` | The scripts' Python packages, pinned |

## The writer's side

A packer writes the keys that `rotated_gguf.py keys --geometry glimmer-30b` prints, laid out as `write_model` writes
them, with the build's own sign vectors. The docstring of `rotated_gguf.py` states the rotation and each key; in
short:

- a folded matrix stores `W D H`, row by row `H (D w)`: the signs of its input width, then the normalized transform of
  each block (the largest power of two dividing the input width, at most 1,024; 512 for widths 6,656 and 19,968,
  1,024 for 4,096);
- the token table stores each row the same way and is listed in `prism.hadamard.inverse_weight_names`;
- one sign vector per input width, shared by every listed weight and the table of that width;
- `prism.hadamard.block_sizes` and `inverse_block_sizes` name every block, so the file is version 3.

`rotated_gguf.py show FILE.gguf` prints a file's keys and checks them against these rules.

## The checks

On a machine without a card (the CPU halves):

```sh
cmake -B build -DLLAMA_BUILD_TESTS=ON && cmake --build build -j --target llama-readback test-llama-archs test-fork-vec-dot test-fork-repack
build/bin/test-llama-archs --hadamard -s 1    # muse-glimmer's folded kinds, the head and the table; two refusals
build/bin/test-fork-vec-dot                   # the CPU kernels of P5_1, T3_2 and U27_1 at widths 4,096, 6,656, 19,968
build/bin/test-fork-repack                    # the CPU repack of T3_2 and U27_1 at those widths
python3 -m venv venv && venv/bin/pip install -r scripts/muse-glimmer/requirements.txt
PYTHONPATH=gguf-py venv/bin/python scripts/muse-glimmer/rotated_gguf.py tiny tiny --controls
venv/bin/python scripts/muse-glimmer/check_tiny.py build/bin tiny tiny-check
```

With a card, `gpu_run.sh` runs these, `test-llama-archs --hadamard -b CUDA0`, the `test-backend-ops` cases of the
three types at Glimmer's widths on CUDA0, and `check_tiny.py --cuda`; its `summary.json` has each step's exit,
seconds and limit. `GGML_CUDA=OFF gpu_run.sh ...` runs its CPU steps on a machine without a card.
