# Rotated nemotron_h_moe files

The loader reads a nemotron_h_moe GGUF whose matrices are stored folded with a block Walsh-Hadamard rotation
(`prism.hadamard`, version 3). The audit of the graph's paths is the comment at `case LLM_ARCH_NEMOTRON_H_MOE:` in
`llama_model_base::load_hparams_hadamard` (`src/llama-model.cpp`). The folded kinds are `ssm_in`, `ssm_out`,
`attn_q`, `attn_k`, `attn_v`, `attn_output`, the routed experts `ffn_up_exps` and `ffn_down_exps` with their rich tiers
(`_hi`), and the shared expert `ffn_up_shexp` and `ffn_down_shexp`.

| File | What it is |
|---|---|
| `rot_tiny.py` | The writer's side: the rotation, every `prism.hadamard` key a file of this architecture carries (`keys` for Nemotron-Cascade-3, `show` for a file), and the tiny model of the checks (`tiny`) |
| `check_tiny.py` | The tiny model's files read back by `llama-readback` on the CPU and on CUDA, their logits compared, with gates |
| `gpu_run.sh` | Every check of this directory and the tests below on a box with a CUDA card, in one pass: `gpu_run.sh FORK_DIR OUT_DIR WORK_DIR` |
| `requirements.txt` | The scripts' Python packages, pinned (those of `scripts/nemotron1856`, whose tiny checkpoint and converter these scripts use) |

## The writer's side

A packer writes the keys that `rot_tiny.py keys` prints, with the build's own sign vectors. The docstring of
`rot_tiny.py` states the rotation and each key; in short:

- a folded matrix stores `W D H`, row by row `H (D w)`: the signs of its input width, then the normalized transform of
  each block, the largest power of two dividing the input width, at most 1,024. For Nemotron-Cascade-3: 128 for the
  hidden width 2,688 (`ssm_in`, `attn_q`, `attn_k`, `attn_v`, the experts' and the shared expert's up projection) and
  for 3,712 (the shared expert's down projection), 1,024 for 4,096 (`ssm_out`, `attn_output`), 64 for 1,856 (the
  experts' down projection);
- one sign vector per input width, shared by every listed weight of that width;
- a routed stack and its rich tier (`_hi`) are listed one by one, each with its block;
- the routers, the convolution, `A`, `D`, `dt`, the norms, the embedding and the head are not folded.

`rot_tiny.py show FILE.gguf` prints a file's keys and checks them against these rules.

## The checks

On a machine without a card (the CPU halves):

```sh
cmake -B build -DLLAMA_BUILD_TESTS=ON && cmake --build build -j --target llama-readback test-llama-archs test-backend-ops
build/bin/test-llama-archs --hadamard -s 1    # nemotron_h_moe's folded kinds and tiers; two refusals
python3 -m venv venv && venv/bin/pip install -r scripts/nemotron-rotation/requirements.txt
venv/bin/python scripts/nemotron-rotation/rot_tiny.py tiny tiny --controls
venv/bin/python scripts/nemotron-rotation/check_tiny.py build/bin tiny tiny-check
```

With a card, `gpu_run.sh` runs these, `test-llama-archs --hadamard -b CUDA0`, the `test-backend-ops` cases of
`T3_6` and `U9_3` on a folded input on CUDA0 (`test_mul_mat_id_folded`), and `check_tiny.py --cuda`; its
`summary.json` has each step's exit, seconds and limit. `GGML_CUDA=OFF gpu_run.sh ...` runs its CPU steps on a machine
without a card.
