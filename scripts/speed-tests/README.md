# Speed tests for one day on a Mac

Scripts that time our released models and test the branches of this repository on an Apple M4. They need no account and
no key: they clone public branches and download public model files. Not meant to be merged.

```bash
git clone --depth 1 -b speed-tests https://github.com/TernaryNet/llama.cpp tests
mkdir work && cd work && bash ../tests/scripts/speed-tests/fork_tests_mac.sh      # 2 to 3 hours, no model
cd .. && bash tests/scripts/speed-tests/mac_host.sh work                          # 3 to 4 hours
```

| file | what it does |
|---|---|
| `fork_tests_mac.sh` | builds the branches one after the other and runs their own tests: CPU kernels, operators, model graphs |
| `mac_host.sh` | builds each release with Metal, downloads its model and runs the list below; then a short chat with and without the draft model |
| `corners_mac.json` | the list: prompts, answers, long contexts, cache types, several users, the CPU alone |
| `run_corners.py` | runs such a list and writes one JSON line for each speed |
| `serve_test.py` | asks a running server six short questions and keeps its own timings |

Nothing else should run on the machine while something is timed.
