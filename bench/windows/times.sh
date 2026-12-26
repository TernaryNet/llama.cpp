#!/bin/bash
# times.sh: builds the timing program for each entry of VARIANTS ("name=ref" or "name=ref,cmake arguments", separated by ';';
# ref:dir takes the files of bench/try/dir; the argument "exact" leaves out -ffp-model=fast) with the toolchain file of the
# ready-made programs, and runs all of them in turn, ROUNDS times
set -euo pipefail
check() {
  # the inputs end up in command lines: letters, digits and a few signs only
  case "$1" in
    *[!-A-Za-z0-9_=+.,:\;/\|\ ]*)
      echo "unexpected character in: $1"
      exit 1
      ;;
  esac
}
for x in "$VARIANTS" "$CASE_GROUPS" "$CASE_FILTER" "$ROUNDS" "$BUDGET_MS" "$THREAD_COUNTS"; do
  check "$x"
done
names=()
openmp=""
IFS=';' read -r -a entries <<< "$VARIANTS"
for entry in "${entries[@]}"; do
  name="${entry%%=*}"
  rest="${entry#*=}"
  from="${rest%%,*}"
  args=""
  if [ "$rest" != "$from" ]; then
    args="${rest#*,}"
  fi
  ref="${from%%:*}"
  dir="src-$(printf '%s' "$ref" | tr -c 'A-Za-z0-9._-' '_')"
  if [ ! -d "$dir" ]; then
    git init -q "$dir"
    git -C "$dir" config core.autocrlf false
    git -C "$dir" config core.longpaths true
    git -C "$dir" fetch -q --depth 1 "$REPO_URL" "$ref"
    git -C "$dir" checkout -q FETCH_HEAD
  fi
  commit="$(git -C "$dir" rev-parse HEAD)"
  if [ "$from" != "$ref" ]; then
    try="${from#*:}"
    [ -d "$dir--$try" ] || { cp -R "$dir" "$dir--$try"; cp -R "bench/try/$try/." "$dir--$try/"; }
    dir="$dir--$try"
  fi
  chain="$PWD/$dir/cmake/arm64-windows-llvm.cmake"
  if [[ " $args " == *" exact "* ]]; then
    args="${args/exact/}"
    sed 's/ -ffp-model=fast -fno-finite-math-only//' "$chain" > exact.cmake
    if grep -q ffp-model exact.cmake; then
      echo "the flags are not as expected"
      exit 1
    fi
    chain="$PWD/exact.cmake"
  fi
  echo "::group::build $name: $from at $commit, cmake arguments: ${args:-none}, $(grep -o 'arch_c_flags "[^"]*"' "$chain")"
  if [ -n "$openmp" ]; then
    mkdir -p "build-$name/_deps"
    cp -R "$openmp" "build-$name/_deps/"
  fi
  # shellcheck disable=SC2086
  cmake -S bench -B "build-$name" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE="$(cygpath -m "$chain")" \
    -DBUILD_SHARED_LIBS=OFF -DCMAKE_RUNTIME_OUTPUT_DIRECTORY="$(cygpath -m "$PWD/build-$name")" \
    -DGGML_DIR="$(cygpath -m "$PWD/$dir/ggml")" -DGGML_NATIVE=OFF -DGGML_OPENMP=ON -DGGML_OPENMP_FETCH=ON $args
  cmake --build "build-$name" -j "$NUMBER_OF_PROCESSORS" --target bench-cpu-ops ggml-openmp-runtime
  openmp="$(ls -d "build-$name"/_deps/llvm-openmp-*)"
  echo "::endgroup::"
  names+=("$name")
done
extra=()
[ -n "$CASE_FILTER" ] && extra+=(--filter "$CASE_FILTER")
[ -n "$THREAD_COUNTS" ] && extra+=(--threads "$THREAD_COUNTS")
mkdir -p out
: > out/results.txt
for round in $(seq "$ROUNDS"); do
  order=("${names[@]}")
  # every second round goes backwards
  if [ $((round % 2)) = 0 ]; then
    order=()
    for name in "${names[@]}"; do
      order=("$name" ${order[@]+"${order[@]}"})
    done
  fi
  for name in "${order[@]}"; do
    echo "round $round: $name"
    "./build-$name/bench-cpu-ops.exe" --label "$name" --groups "$CASE_GROUPS" --budget-ms "$BUDGET_MS" ${extra[@]+"${extra[@]}"} < /dev/null |
      tr -d '\r' >> out/results.txt
  done
done
python bench/table.py out/results.txt "${names[@]}" > out/table.md
cat out/table.md
cat out/table.md >> "$GITHUB_STEP_SUMMARY"
