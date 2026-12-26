#!/usr/bin/env bash
# fork: with NVIDIA's driver 615 a program can crash or hang while it ends, behind its complete results. Does it help to release the device
# first, and is the reason that a thread of the driver still compiles shaders then?
#
#   git clone --depth 1 -b <this branch> https://github.com/TernaryNet/llama.cpp
#   FORK_MODEL=<first file of T-Qwen4, 00001-of-00002> llama.cpp/scripts/fork-vulkan-exit.sh
#
# The same short llama-bench runs in turn, each time as one of these kinds:
#   old.empty   the device is not released, the driver's cache of compiled shaders is empty at the start
#   new.empty   the device is released, the cache is empty
#   old.full    not released, with the cache of the runs before
#   new.full    released, with that cache
#   old.wait    not released, the cache is empty, and the program waits 20 seconds before it ends: time for the thread to finish
#
# Then, with the device released, the speed of prompts and answers without some of this branch's changes, each switched off alone: the three
# parts of the sums (scale, sums, pairs), all three, and the convolution with the lookup (conv).
#
# If scripts/fork-vulkan-card.sh has not run in this clone, it installs the packages and builds the programs first (about ten minutes, as
# root in a container with Ubuntu 24.04). What does not fit into FORK_MINUTES (default 40) is left out.
#
# Everything it writes is in vulkan-sdk/, build-vulkan/, results-vulkan/ and results-exit/ of the clone. The results are text;
# results-exit/summary.txt has a line for each kind. The last line of the output starts with "vulkan exit: done".
#
# To try the script itself: FORK_QUICK=1 runs little.
set -uo pipefail
cd "$(dirname "$0")/.."

OUT=$PWD/results-exit
BIN=$PWD/build-vulkan/bin
model=${FORK_MODEL:?the first file of T-Qwen4, 00001-of-00002}
second=${model/00001-of-00002/00002-of-00002}
ls -L "$model" "$second" > /dev/null || exit 1
mkdir -p "$OUT"
rm -f "$OUT"/end.*.txt "$OUT"/last.*.txt "$OUT"/bench.*.txt
: > "$OUT/summary.txt"
start_all=$SECONDS

if [ ! -x "$BIN/llama-bench" ]; then
    FORK_ONLY_SETUP=1 scripts/fork-vulkan-card.sh || { echo "vulkan exit: done, the setup failed" | tee -a "$OUT/summary.txt"; exit 1; }
fi
# a container can have NVIDIA's driver without the file that names it to the Vulkan loader
if [ -f vulkan-sdk/nvidia_icd.json ]; then
    export VK_DRIVER_FILES=$PWD/vulkan-sdk/nvidia_icd.json
fi
{
    grep -m1 "model name" /proc/cpuinfo
    nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv
} > "$OUT/machine.txt" 2>&1
cat "$OUT/machine.txt"
END=$((SECONDS + 60 * ${FORK_MINUTES:-40}))

n_prompt=512 n_answer=32 times=20 wait_s=20 rounds="1 2 3 4" speed=(-r 5 -p 512 -n 128) keep=420
if [ -n "${FORK_QUICK:-}" ]; then
    n_prompt=16 n_answer=2 times=2 wait_s=${FORK_WAIT:-5} rounds=1 speed=(-r 1 -p 32 -n 2) keep=0
fi

# a library for the runs: at the call before the end of llama-bench it prints the time and the names of the threads, and waits if asked to;
# when a signal stops the program it prints the thread's name and stack
work=$OUT/work
rm -rf "$work"
mkdir -p "$work"
cat > "$work/end.c" <<'C'
#define _GNU_SOURCE
#include <dirent.h>
#include <dlfcn.h>
#include <execinfo.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <time.h>
#include <unistd.h>
static void stopped(int sig) {
    void * at[64];
    char name[32] = "";
    const int n = backtrace(at, 64);
    prctl(PR_GET_NAME, name);
    const char head[] = "\nSTACK of the thread ";
    (void) !write(2, head, sizeof(head) - 1);
    (void) !write(2, name, strlen(name));
    (void) !write(2, "\n", 1);
    backtrace_symbols_fd(at, n, 2);
    signal(sig, SIG_DFL);
    raise(sig);
}
__attribute__((constructor)) static void start(void) {
    void * at[2];
    // the first call loads a library: not with a broken heap
    backtrace(at, 2);
    struct sigaction action;
    memset(&action, 0, sizeof(action));
    action.sa_handler = stopped;
    action.sa_flags = SA_NODEFER;
    sigaction(SIGABRT, &action, 0);
    sigaction(SIGSEGV, &action, 0);
    sigaction(SIGBUS, &action, 0);
}
void llama_backend_free(void) {
    DIR * dir = opendir("/proc/self/task");
    struct dirent * entry;
    fflush(stdout);
    fprintf(stderr, "THREADS");
    while (dir && (entry = readdir(dir))) {
        char path[300], name[32] = "";
        snprintf(path, sizeof(path), "/proc/self/task/%s/comm", entry->d_name);
        FILE * f = entry->d_name[0] == '.' ? NULL : fopen(path, "r");
        if (f && fgets(name, sizeof(name), f)) {
            name[strcspn(name, "\n")] = 0;
            fprintf(stderr, " <%s>", name);
        }
        if (f) {
            fclose(f);
        }
    }
    if (dir) {
        closedir(dir);
    }
    if (getenv("END_WAIT")) {
        sleep(atoi(getenv("END_WAIT")));
    }
    struct timespec t;
    clock_gettime(CLOCK_REALTIME, &t);
    fprintf(stderr, "\nEND %lld\n", t.tv_sec * 1000000LL + t.tv_nsec / 1000);
    void (*next)(void) = (void (*)(void)) dlsym(RTLD_NEXT, "llama_backend_free");
    if (next) {
        next();
    }
}
C
gcc -std=gnu11 -O1 -fPIC -shared -o "$work/end.so" "$work/end.c" -ldl || { echo "vulkan exit: done, the library does not compile" | tee -a "$OUT/summary.txt"; exit 1; }

bench=("$BIN/llama-bench" -m "$model" --ple "$second" -ot per_layer_token_embd=CPU -ngl 99 -fa on)
# no memory images of the size of a model
ulimit -c 0

# once <kind>: one run; ends.txt gets kind, round, exit code, the time from the last call to the end in ms, seconds of the whole run,
# the size of the shader cache after it in KiB
once() {
    local cache=$work/cache vars=() code t0=$SECONDS begin end took=-
    case $1 in *.empty | *.wait) cache=$work/cache.$1.$round ;; esac
    case $1 in old.*) vars+=(GGML_VK_FORK_OFF=exit) ;; esac
    case $1 in *.wait) vars+=(END_WAIT=$wait_s) ;; esac
    mkdir -p "$cache"
    timeout -s ABRT -k 10 90 env LD_PRELOAD="$work/end.so" HOME="$cache" XDG_CACHE_HOME="$cache" __GL_SHADER_DISK_CACHE_PATH="$cache" \
        ${vars[@]+"${vars[@]}"} "${bench[@]}" -r 1 -p $n_prompt -n $n_answer > "$work/last.txt" 2>&1
    code=$?
    end=${EPOCHREALTIME/[.,]/}
    begin=$(sed -nE 's/^END ([0-9]+)$/\1/p' "$work/last.txt" | tail -1)
    [ -z "$begin" ] || took=$(((end - begin) / 1000))
    echo "$1 $round $code $took $((SECONDS - t0)) $(du -sk "$cache" | cut -f1)" >> "$OUT/ends.txt"
    cp "$work/last.txt" "$OUT/last.$1.txt"
    [ $code -eq 0 ] || cp "$work/last.txt" "$OUT/end.$1.$round.txt"
    [ "$cache" = "$work/cache" ] || rm -rf "$cache"
}
: > "$OUT/ends.txt"
{
    round=0
    # fills the cache that the *.full runs share
    once new.full
    for ((round = 1; round <= times; round++)); do
        for kind in old.empty new.empty old.full new.full old.wait; do
            # half as many of the runs that take longest
            [ $kind != old.wait ] || [ $((round % 2)) -eq 1 ] || continue
            # leaves time for the speeds
            [ $((END - SECONDS)) -ge $((100 + keep)) ] || break 2
            once $kind
        done
    done
} 2> /dev/null

# good: exit 0. Complete: the lines of both results are there, whatever came after them
for kind in old.empty new.empty old.full new.full old.wait; do
    complete=$(for f in "$OUT/end.$kind".*.txt; do [ -f "$f" ] && [ "$(grep -cE '\| *(pp|tg)[0-9]+ \|' "$f")" -eq 2 ] && echo x; done | wc -l)
    awk -v k=$kind -v complete="$complete" '
        $1 == k && $2 > 0 { n++; if ($3 == 0) { good++; took[good] = $4 } else if ($3 == 124 || $3 == 137) hung++; else if ($5 >= 90) hung++; else if ($3 >= 128) crashed++; else error++; run += $5; cache = $6 }
        END {
            for (i = 1; i <= good; i++) for (j = i + 1; j <= good; j++) if (took[j] + 0 < took[i] + 0) { t = took[i]; took[i] = took[j]; took[j] = t }
            printf "ends %-10s %3d good, %3d crashed, %3d hung, %3d with an error, of %d; of the bad ones %d with complete results; the end takes %s / %s / %s ms; a run %.1f s; cache %d KiB\n",
                k, good, crashed, hung, error, n, complete, good ? took[1] : "-", good ? took[int((good + 1) / 2)] : "-", good ? took[good] : "-", n ? run / n : 0, cache
        }' "$OUT/ends.txt"
done | tee -a "$OUT/summary.txt"
# the threads that were there before the end, and those that crashed
for f in "$OUT"/last.*.txt; do echo "$(basename "$f" .txt): $(grep -a '^THREADS' "$f" | tail -1)"; done > "$OUT/threads.txt"
grep -ahE '^STACK of' "$OUT"/end.*.txt 2> /dev/null | sort | uniq -c | tee -a "$OUT/summary.txt"
for f in "$OUT"/end.*.txt; do
    [ -f "$f" ] || continue
    echo "== $(basename "$f" .txt): $(grep -aE 'free\(\)|double|corrupt|malloc' "$f" | head -1 | cut -c1-120)"
    sed -n '/^STACK/,$p' "$f" | sed -E 's|^/[^ ]*/([^/ (]+)\(([^)]*)\).*|    \1 \2|' | head -30
done > "$OUT/stacks.txt"
rm -rf "$work"

# the speeds: one round after the other, so that a change of the card's clock meets every way
declare -A ways=([all]="none" [no-scale]="scale" [no-sums]="sums" [no-pairs]="pairs" [no-three]="scale,sums,pairs" [no-conv]="conv,values")
for r in $rounds; do
    for way in all no-scale no-sums no-pairs no-three no-conv; do
        [ $((END - SECONDS)) -ge 30 ] || { echo "no time left for bench.both.$way.$r" | tee -a "$OUT/summary.txt"; continue; }
        timeout 120 env GGML_VK_FORK_DIRECT=1 GGML_VK_FORK_OFF=${ways[$way]} "${bench[@]}" "${speed[@]}" > "$OUT/bench.both.$way.$r.txt" 2>&1
        code=$?
        [ $code -eq 0 ] || echo "FAIL bench.both.$way.$r exit $code" | tee -a "$OUT/summary.txt"
    done
done
python3 scripts/fork-vulkan-read.py "$OUT" table | tee "$OUT/table.txt"
echo "vulkan exit: done, $(wc -l < "$OUT/ends.txt") runs, $(((SECONDS - start_all) / 60)) min, commit $(git rev-parse --short HEAD), results in $OUT" | tee -a "$OUT/summary.txt"
