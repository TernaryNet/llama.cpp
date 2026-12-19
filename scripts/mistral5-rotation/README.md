# Rotated mistral-large5 files (NemoChonk Nano and Flash)

The loader reads a mistral-large5 GGUF whose matrices are stored folded with a block Walsh-Hadamard rotation
(`prism.hadamard`, version 3). The audit of the graph's paths is the comment at `case LLM_ARCH_MISTRAL_LARGE5:` in
`llama_model_base::load_hparams_hadamard` (`src/llama-model.cpp`). The folded kinds are the gated DeltaProduct's
`attn_q`, `attn_k`, `attn_v`, `attn_gate`, `ssm_alpha`, `ssm_beta` and `attn_output`; the sparse MQA's `attn_q`,
`attn_k`, `attn_v` and `attn_output`; a dense layer's `ffn_up` and `ffn_down`; the latent MoE's `ffn_routed_down` and
`ffn_routed_up`, the routed experts `ffn_up_exps` and `ffn_down_exps` with their rich tiers (`_hi`), and the shared
expert's `ffn_up_shexp` and `ffn_down_shexp`. Not folded: the router, the indexer, the wide-residual logits, the
convolution, the norms, the embedding and the head.

| File | What it is |
|---|---|
| `rot_tiny.py` | The writer's side: the rotation, every `prism.hadamard` key a file of this architecture carries (`keys --from` a converted file, `keys --geometry` the previews' widths, `show` a file), and the tiny model of the checks (`tiny`) |
| `check_tiny.py` | The tiny model's files read back by `llama-readback` on the CPU and on CUDA, their logits compared, with gates |
| `gpu_run.sh` | Every check of this directory and the tests below on a box with a CUDA card, in one pass: `gpu_run.sh FORK_DIR OUT_DIR WORK_DIR` |
| `requirements.txt` | The scripts' Python packages, pinned (those of `scripts/nemochonk`, whose tiny checkpoint and converter these scripts use) |

## The writer's side

A packer writes the keys that `rot_tiny.py keys --from CONVERTED.gguf` prints for the file it packs, with the build's
own sign vectors. The docstring of `rot_tiny.py` states the rotation and each key; in short:

- a folded matrix stores `W D H`, row by row `H (D w)`: the signs of its input width, then the normalized transform of
  each block, the largest power of two dividing the input width, at most 1,024 (`keys --geometry nano` and `flash`
  give each kind's width and block: Nano's hidden 3,072 and expert 4,096 take 1,024, its latent 768 takes 256, the
  delta rule's output 1,536 takes 512; Flash's hidden 5,632, latent 1,536 and delta-rule output 2,560 take 512);
- one sign vector per input width, shared by every listed weight of that width;
- a routed stack and its rich tier (`_hi`) are listed one by one, each with its block.

`rot_tiny.py show FILE.gguf` prints a file's keys and checks them against these rules.

## The checks

On a machine without a card (the CPU halves):

```sh
cmake -B build -DLLAMA_BUILD_TESTS=ON && cmake --build build -j --target llama-readback test-llama-archs test-backend-ops
build/bin/test-llama-archs --hadamard -s 1    # mistral-large5's 17 folded kinds and tiers; two refusals
python3 -m venv venv && venv/bin/pip install --extra-index-url https://download.pytorch.org/whl/cpu \
    -r scripts/mistral5-rotation/requirements.txt
venv/bin/python scripts/mistral5-rotation/rot_tiny.py tiny tiny --controls
venv/bin/python scripts/mistral5-rotation/check_tiny.py build/bin tiny tiny-check
```

With a card, `gpu_run.sh` runs these, `test-llama-archs --hadamard -b CUDA0`, the `test-backend-ops` cases of `T3_2`,
`T3_4` and `U9_2` on a folded input on CUDA0 (`test_mul_mat_id_folded`), and `check_tiny.py --cuda`; its `summary.json`
has each step's exit, seconds and limit. `GGML_CUDA=OFF gpu_run.sh ...` runs its CPU steps on a machine without a
card.
