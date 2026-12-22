# CPU operation timing

A scratch branch: it holds a workflow that is started by hand and times operations of the ggml CPU backend on hosted
arm64 and macOS runners, for two or more builds side by side. It shares no history with the other branches and is not
meant to be merged.

- `bench/bench-cpu-ops.cpp`: the timing program. It runs matrix products over the repacked weight types and over F16
  weights and a few graph operations at the shapes of a model graph, prints the best and the median time of each
  case and a hash of its output, and on aarch64 measures the core (clock, latency and throughput of `sdot` and
  `fmla`, and of `smmla` on a processor with the int8 matrix multiply extension: `bench/probe-i8mm.cpp`).
- `bench/CMakeLists.txt`: builds the program against the `ggml` directory of one source tree (`-DGGML_DIR=...`).
- `bench/table.py`: turns the printed lines of several builds into tables: best times with their ratio to the first
  build, and whether every case has the same output in every build.
- `.github/workflows/build-cpu.yml`: the workflow. Its `variants` input lists the builds as `name=ref` or
  `name=ref,cmake arguments`, separated by `;`. A ref is a branch, a tag or a commit of this repository. With the
  `code` input it also saves the instructions the compiler wrote for the object files of that name. The file
  has the name of the CPU build workflow because a workflow can be started by hand only under a file name that
  exists on the default branch; its runs are listed under that workflow, with this branch's name and a title that
  starts with "bench cpu ops".

To start it:

```sh
gh workflow run build-cpu.yml --ref bench-cpu-ops -f variants='old=<ref>;new=<ref>'
```

Locally:

```sh
cmake -S bench -B build-a -DCMAKE_BUILD_TYPE=Release -DGGML_DIR=/path/to/tree-a/ggml
cmake --build build-a --target bench-cpu-ops
./build-a/bench-cpu-ops --label a > results.txt
# the same for a tree b, appending to results.txt
python3 bench/table.py results.txt a b
```
