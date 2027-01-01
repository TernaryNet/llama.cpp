# Speed tests on a Mac and on home PCs

Scripts that time our released models and test the branches of this repository on machines that are not ours. They need
no account and no key: they clone public branches and download public model files. Not meant to be merged.

A home PC with an NVIDIA card, Linux and CUDA's compiler, about 40 minutes:

```bash
git clone --depth 1 -b speed-tests https://github.com/TernaryNet/llama.cpp tests
bash tests/scripts/speed-tests/home_pc.sh work                                    # T-Qwen4-35B-A3B
bash tests/scripts/speed-tests/home_pc.sh work inkling nano                       # other models, one after the other
```

A home PC again, for any commit of this repository and with experts on the drive (`docs/experts-from-drive.md` there), 1 to 4 hours:

```bash
git clone --depth 1 -b speed-tests https://github.com/TernaryNet/llama.cpp tests
bash tests/scripts/speed-tests/survey.sh work COMMIT test qwen4 drive:nano:16000,8000
```

A Mac with an M4, one day:

```bash
git clone --depth 1 -b speed-tests https://github.com/TernaryNet/llama.cpp tests
mkdir work && cd work && bash ../tests/scripts/speed-tests/fork_tests_mac.sh      # 2 to 3 hours, no model
cd .. && bash tests/scripts/speed-tests/mac_host.sh work                          # 3 to 4 hours
```

| file | what it does |
|---|---|
| `home_pc.sh` | builds a release with CUDA, downloads its model and runs the short list of `run_corners.py`: the card, experts in system memory, the processor alone |
| `survey.sh` | one PC from nothing to a packed result, for a commit of this repository: the short list of `run_corners.py` for models that fit, `experts_drive.py` for those that do not, several users, the build's own tests of the experts |
| `experts_drive.py` | answers and long prompts with `--experts-ram` of several sizes, all experts in RAM or the mapped file: speed, experts and MiB read for each token, the time that the threads waited, the card's clocks. A run in which no expert came from the file is marked and not counted |
| `agent_tasks.py` | a few everyday jobs for an agent with simple tools, each step written down with its tokens and the time of its tools, and the whole conversation |
| `compare_upstream.sh` | our branch, upstream and an open pull request of upstream on one card with the same stock file: the K/V cache on the card and in system memory, 16, 8 and 4 bits; with a second argument also a branch that holds both |
| `page_commands.py` | starts the calculator's own commands (`page_commands.json`) word for word on a PC that ran `home_pc.sh`: whether the server starts, its memory and its speeds |
| `drive_pc.sh` | experts on the drive on one home PC, everything one after the other: the drive by itself, the switches of the branch `experts-tier-trial`, the release beside them, a change of topic, two passengers with T-Qwen4 |
| `drive.py` | answers with a part of the experts on the drive: a second process holds memory, so that a PC with much of it plays a smaller one |
| `experts_early.patch` | an experiment for that case, for the processor's code of a release: asks the drive for all chosen experts at once (`GGML_EXPERTS_EARLY=2`). With all threads asking it did not help: with 64 GB answers were 13 to 20 % slower |
| `experts_tier.patch` | the other experiment: packed experts are read around Linux's file cache when they are needed and kept in slots of large memory pages (`GGML_EXPERTS_TIER_MIB=N`); `test_experts_tier.cpp` compares its products bit for bit with all experts in RAM |
| `experts_trace.patch` | writes down which experts the model chooses, token by token (`GGML_EXPERTS_TRACE=FILE`): the hits of any cache can be counted from it without the model |
| `experts_prior.patch` | an experiment on top of the branch `experts-tier-trial` (ea210aa78): where the router's choice is close, an expert that is in memory is preferred to one that would have to be read from the drive (`GGML_EXPERTS_TIER_PRIOR="D J M"`, explained in the patch; the idea is that of arXiv 2412.00099). It changes answers: the program `experts-prior` in it measures how much, and what it saves. A first run with T-DeepSeek and 21 GB of slots: D = 0.05 left 51 of 341 MB to read a token, but the divergence was 0.16 nats, far too much |
| `cache_test.c` | how fast random pieces of the model's files arrive through the file cache and around it |
| `drive_test.c` | the same question for Linux, macOS and Windows, by the number of readers: `drive_test FILE...` with files that are larger than the RAM together. It only reads |
| `fork_tests_mac.sh` | builds the branches one after the other and runs their own tests: CPU kernels, operators, model graphs |
| `mac_host.sh` | builds each release with Metal, downloads its model and runs the list below; then a short chat with and without the draft model |
| `mac_drives.sh` | the models that are larger than the Mac's memory, with their experts on a drive, and the same from a second drive, for the release or the merged branch, with the processor alone or with Metal; `drive_models_mac.py` asks the questions |
| `corners_mac.json` | the list: prompts, answers, long contexts, cache types, several users, the CPU alone |
| `run_corners.py` | runs such a list and writes one JSON line for each speed |
| `serve_test.py` | asks a running server six short questions and keeps its own timings |

Nothing else should run on the machine while something is timed. The results name the processor, the card, the memory and
the speeds, and no person, host or directory.
