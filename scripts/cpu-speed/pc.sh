#!/bin/bash
# pc.sh: the CPU kernels on a desktop x86 processor: branches of this repository, the public T-Qwen4, no graphics card.
#   Needs: git, cmake, g++, python3, curl.
#   Run:   MODEL=<T-Qwen4 ...-00001-of-00002.gguf> PLE=<...-00002-of-00002.gguf> WORK=<a directory for the trees> bash scripts/cpu-speed/pc.sh     about 40 minutes, alone on the machine; after
#          55 minutes it starts nothing new, and it ends within 60
#   Keeps: cpu_speed_pc.txt (the report; its last line starts with "cpu_speed_pc: done") and logs/ in the directory where it is started; the trees stay in WORK
#   env: STEPS ("B C D Q"; "K B C Q D" where the processor is not Intel's), LARGE, CORES, NP (found by themselves), TH (the numbers of threads of the steps B C Q Y, as "6,15"), ROUNDS (of every step), MODEL_8 and MODEL_5 (Qwen3-4B in Q8_0 and Q5_0; fetched from the Hub into WORK, 7 GB, if they are not given), QUICK=1 (a few minutes, to see that everything runs),
#        FAKE_BENCH=<program> (a rehearsal without a model), CMAKE_MORE, REPO
# Libraries (Release, for this processor; the tools are base's):
#   base   qwen4 05390988c
#   rows   cpu-plain-rows 85edb38b3: parts of the same size for all threads, requests ahead of time, 16 rows at a time for weights that are not repacked
#   share  cpu-repack-share-out 88c0b7bee: rows, and a slow thread hands out a part of its share
#   block  cpu-experts-one-step 51589542f: share, and the experts of a layer in one step
#   all    cpu-fuse-expert-block ded779658: every kernel branch that waits, but for the weights that are not repacked
#   q8     cpu-repack-q8-q5 4e575c48e: rows, and Q8_0 and Q5_0 weights with the repack's kernels
#   ask    rows with ask.patch: every core asks for dense weights before it needs them, not only Intel's
#   prof   base with prof.patch; far: rows with prof.patch and distance.patch: the time of each operation (GGML_FORK_PROF), the distances of the requests from the environment
#   bar    rows with prof.patch and barrier.patch: the kind of barrier from the environment; own: rows with prof.patch, built without OpenMP; allp: all with prof.patch
#   noomp  base, built without OpenMP: the threads are ggml's own
#   wait   base with barrier.patch
#   d0     qwen4 with the two branches that change GATED_DELTA_NET already (e080f41c6); dp: cpu-delta-net-parts 0643878b3, the threads share out the rows of a head; dc: cpu-delta-net-cells 91d3716c0, dp, and the new states
#          go straight into the memory cells
#   f0     cpu-mul-mat-float b0ab9687d: products with float weights as one pool of jobs a node; f1: cpu-float-column-x86 5b11d3e4e, f0, and one column (a generated token) takes a path of its own there; fx: f1 with column.patch
#          (its rows at a time and its requests ahead of time from the environment)
#   n0     cpu-kernels-nemochonk-all c7f781846, for T-NemoChonk-Nano; nc: cpu-delta-net-cells-nemochonk d5d42db67, n0 with what dc has more than d0
#   thr    qwen4-default-threads 488031763: the number of threads that the programs choose by themselves
#   fa     cpu-flash-attn-few 5007593b7: base, and an attention that reads only the cells that a token sees
#   old    cpu-repack-no-avx2 9dda4d027: qwen4 83c603f92 and the packed types' kernels in builds without AVX2 (for OLD give SHA_base=83c603f92... too)
#   gz     base, and denormal numbers count as zero in GATED_DELTA_NET (denormals.patch); allz: all with the same
# Steps:
#   K. T-Qwen4, repacked: 48 generated tokens with 1 thread up to all hardware threads: rows, ask
#   B. T-Qwen4, repacked: a prompt of 512 tokens and 64 generated ones; one thread a core and all hardware threads, and one for each large core where there are two kinds
#   C. T-Qwen4 with --no-repack: a prompt of 128 tokens and 32 generated ones: base, rows
#   D. T-Qwen4, repacked: rows and all, with 1 thread up to all hardware threads
#   Q. an ordinary model, Qwen3-4B, in Q8_0 and in Q5_0: base, q8 repacked, q8 with --no-repack
# Steps that are not among the usual ones
#   U. T-Qwen4, repacked, a prompt of 2048 tokens taken 128, 256, 512 or 1024 at a time (-ub): base, all; about 10 minutes, STEPS="U"
#   G. what the threads' waiting for each other costs, and threads on small cores: barrier.cpp, then generated tokens of T-Qwen4 with other barriers, free and bound to the large cores; about 10 minutes, STEPS="G H"
#   W. T-Qwen4, repacked, a prompt of 512 tokens and 64 generated ones, one thread a large core: base and all, each as it is, with GOMP_SPINCOUNT=300000 ("spin": the threads wait awake for each other. GCC's OpenMP library
#      lets them sleep at once on Intel's processors with two kinds of cores since version 14), bound to the large cores, and both; base without OpenMP, free and bound; about 15 minutes, STEPS="W"
#   X. the same with two other programs that keep two processors busy: base, base with "spin", noomp, and the barriers of step G, not bound; about 10 minutes, STEPS="X"
#   Y. T-Qwen4, repacked: today's program with OpenMP's barrier, with a counter ("own": the rule of GCC's library for processors with cores all alike, awake for 300000 pauses, then asleep) and built without OpenMP (its threads
#      wait awake however long it takes), one and two threads a core; then twice as many threads as processors, the same beside two programs that keep two processors busy, one thread a core where the program may use the time of
#      half the processors only, as in many containers (with systemd and the right to set that limit), and the processor time after an answer (with the server that draft.sh has built); about 25 minutes, STEPS="Y"
#   V. how the threads wait, T-Qwen4, repacked: base as it is, with GOMP_SPINCOUNT=300000 ("spin"), and built without OpenMP (noomp): one thread a large core and one a hardware thread, alone and beside two programs that keep
#      two processors busy, then twice as many threads as processors; a run that takes more than 100 seconds is stopped and has no figure; about 25 minutes, STEPS="V"
#   E. T-Qwen4, repacked, a prompt of 512 tokens and 64 generated ones: d0, dp, dc; about 10 minutes, STEPS="E"
#   I. the same bits: d0 and dc with T-Qwen4, the logits of a text in batches of 512 and of 1, talks with a server that drafts, throws drafts away, saves its state and reads it back (session.py), and tokens that are decoded
#      and removed again (rollback.cpp); about 10 minutes and 1 GB of disk, STEPS="I"
#   F. one column of float weights: the time of a matrix (column.cpp) with f0, f1 and fx; T-Qwen4, repacked, a prompt of 512 tokens and 64 generated ones with f0, f1 and fx; and whether tokens one at a time give the bits of two
#      at a time (rollback.cpp) with f0 and f1; about 15 minutes, STEPS="F"
#   J. T-NemoChonk-Nano (MODEL_N, 21 GB), repacked, a prompt of 512 tokens and 64 generated ones: n0, nc; about 10 minutes, STEPS="J"
#   O. a model without GATED_DELTA_NET, Qwen3-4B in Q8_0, 64 generated tokens: d0, dc; about 5 minutes, STEPS="O"
#   S. GATED_DELTA_NET by itself (delta.cpp) with dc: clock cycles for a row of the state and a token, near and far from the memory, with one thread and one a large core, bound to them, also with huge pages; and with a thread on
#      every core; 1 minute, no model, STEPS="S"
#   A. the table of single matrices of step F alone, with more forms: requests for the beginnings of the next rows (fx_n256), 512 bytes ahead in the row (fx_a512), both (fx_a512n), one row at a time (fx_r1); 5 minutes, no model
#   Z. T-Qwen4, repacked, a prompt of 512 tokens: where the time of GATED_DELTA_NET goes in the model (dz: dc with prof.patch and delta_ahead.patch, which has the clocks): with denormal numbers as they are and taken as zero, how
#      many of its inputs are denormal, and the time of every piece of every node, computed twice, one time straight after the other; 3 minutes, STEPS="Z"
#   R. T-Qwen4, repacked: base, gz, all, allz with a prompt of 512 tokens and 64 generated ones, and with prompts of ordinary text (prompt.cpp); and which operations meet denormal numbers at all, in a prompt and in generated
#      tokens (allp); about 15 minutes, STEPS="R"
#   R2. T-Qwen4, repacked, a prompt of 4096 tokens, and generated tokens behind one of that length: allz, and ally (denormal numbers count as zero in the attention, too: attention.patch); about 5 minutes, STEPS="R2"
#   R3. ordinary text of 4096 tokens and 64 single tokens behind it, T-Qwen4 and an ordinary model (Qwen3-4B, 2048 tokens): the attention's denormal numbers as they are (gzp) and as zero (gyp), with the time of FLASH_ATTN_EXT;
#      about 10 minutes, STEPS="R3"
#   LC. long contexts: T-Qwen4, repacked, a prompt of 512 tokens and 32 generated ones behind 4096 and behind 16384 tokens: base, fa, all; about 15 minutes, STEPS="LC"
#   OLD2. a processor without AVX2: T-Qwen4, repacked, a prompt of 512 tokens and 32 generated ones with old, and with every pull request of the queue merged; one more build and about 8 minutes, STEPS="OLD2"
#   MIX. the hyper-connections of T-Qwen4 (mix.cpp, mix.patch on next): two trials for the memory that they move in a prompt, by themselves and in the model; about 8 minutes, STEPS="MIX"
#   NEXT. T-Qwen4 with qwen4 and with every pull request of its queue merged: a prompt of 512 tokens and 64 generated ones, repacked and with --no-repack, the same behind 4096 tokens, and where the time goes;
#      about 20 minutes, STEPS="NEXT"
#   IMG. a picture through T-Qwen4's vision encoder (BF16 weights, 0.9 GB more to fetch) on the processor, with qwen4 and with every pull request of its queue merged; about 4 minutes, STEPS="IMG"
#   IMGZ. why the picture gains or loses: the encoder's layers by themselves (encoder.cpp) with one thread and with one a core, base and next, the threads free and tied to the cores; the profile of a picture with both
#      (prof, nextp); the picture with the threads tied. Behind IMG or by itself; about 6 minutes, STEPS="IMGZ"
#   KL. what the whole queue does to T-Qwen4's answers: the probabilities of the next token over 8 pieces of 512 tokens (documentation, code in two languages, single lines in many), those of the merged queue against
#      those of qwen4 (KL divergence), beside qwen4 with itself token by token, whose sums run in another order; 1 GB of disk, about 10 minutes, STEPS="KL"
#   SMP. what the choice of a token costs beside its computation: answers of llama-server with qwen4 as it is, with the candidates straight from the logits (topk.patch: upstream's open pull request 32458), and with
#      the choice in the graph (-bs); T-Qwen4 has 248320 tokens to choose from. With a card: NGL=99 CMAKE_MORE="-DGGML_CUDA=ON"; about 5 minutes and one more build, STEPS="SMP"
#   FEW. T-Qwen4, 1 to 64 tokens at a time, as an answer with drafts checks them: how long such a batch takes against one token, with qwen4 and with every pull request of its queue merged; about 4 minutes, STEPS="FEW"
#   COPY. an answer that is mostly a copy of the question (a file with one name changed, session.py) by llama-server: without drafts, with the draft head, with drafts out of the text itself (ngram-simple), with both;
#      about 8 minutes, STEPS="COPY"
#   ORD. the same four forms for ordinary answers, which copy nothing (a text, a program, a calculation): what the drafts cost where they do not help; about 8 minutes, STEPS="ORD"
#   OLD. a processor without AVX2: T-Qwen4, repacked: 16 tokens of a prompt and 4 generated ones with base (minutes: there are no kernels for it) and with old, then old with 512 and 64 and one or two threads a core, and where its time
#      goes; about 15 minutes, STEPS="OLD"
#   T. how many threads to take where there are two kinds of cores: T-Qwen4, repacked, a prompt of 512 tokens and 64 generated ones from one thread a large core to all hardware threads, alone on the machine and beside two
#      programs that keep two processors busy: base and all, the threads waiting awake for each other (GOMP_SPINCOUNT=300000); about 10 minutes, STEPS="T"
#   N. the number of threads that base and thr choose by themselves, and T-Qwen4 with it; about 5 minutes, STEPS="N"
#   H. T-Qwen4, repacked, a prompt of 512 tokens: the time of each operation with the large cores and with all of them: allp
#   and where the time of a generated token goes (STEPS="M P L", about 20 minutes):
#   M. memory.cpp: what the threads get out of memory, without a model
#   P. T-Qwen4, repacked, generated tokens: the time of each operation, one thread a large core and one thread: prof, far
#   L. T-Qwen4, repacked, generated tokens, one thread a large core: far with other distances of its requests, with huge pages, and bound to the large cores
set -u
REPO=${REPO:-https://github.com/TernaryNet/llama.cpp}
SHA_base=${SHA_base:-05390988ca02784af6a4b252f19313c97701fc9d}
SHA_rows=${SHA_rows:-85edb38b3b6ccf6335529fcdcce74cc63c1deff2}
SHA_share=${SHA_share:-88c0b7bee085f1b1cd05d5f31ce6d8e7eac30b9a}
SHA_block=${SHA_block:-51589542f5aefb954258bfeb0f76c9147f4a5e50}
SHA_all=${SHA_all:-ded7796581e40260c7506dbc4fcd5b266abdcbaf}
SHA_q8=${SHA_q8:-4e575c48ed5049df9506e1c85fa5f25cdb75c727}
SHA_thr=${SHA_thr:-488031763379e4dad7dfa3c8ab41a2c9db2b262b}
SHA_fa=${SHA_fa:-5007593b796c9c282b83099cfc964a338acb2213}
SHA_old=${SHA_old:-9dda4d0273299b0153e7f5d644fc9b1d5fefb2df}
SHA_next=${SHA_next:-7f273be62c2fe9d8be74267bfdee90cab0109880}
SHA_d0=${SHA_d0:-e080f41c663ade27c406ffb65e19f8057ef53319}
SHA_dp=${SHA_dp:-0643878b3b879b2c1d1293b270c6aca330d0c20f}
SHA_dc=${SHA_dc:-91d3716c0e039555566e395db5f7cb7fb44a133c}
SHA_f0=${SHA_f0:-b0ab9687d39350d3a028841c2ac177418ad6c363}
SHA_f1=${SHA_f1:-5b11d3e4e0b28846e216bd2501ee9aa77f9d429a}
SHA_n0=${SHA_n0:-c7f781846c97b8ccbaf4153c5e4ebba8ce757433}
SHA_nc=${SHA_nc:-d5d42db6777ba63c348893b48f17643a8e8502f2}
HERE=$(cd "$(dirname "$0")" && pwd)
if [ -z "${STEPS:-}" ]; then STEPS="K B C Q D"; ! grep -q GenuineIntel /proc/cpuinfo || STEPS="B C D Q"; fi
MODEL=${MODEL:-} PLE=${PLE:-} MODEL_8=${MODEL_8:-} MODEL_5=${MODEL_5:-} MODEL_N=${MODEL_N:-} QUICK=${QUICK:-0} FAKE_BENCH=${FAKE_BENCH:-}
OUT=$PWD T=$PWD/cpu_speed_pc.txt
mkdir -p "$OUT/logs"
: > "$T"
log() { echo "$*" | tee -a "$T"; }
N_BAD=0
bad() { N_BAD=$((N_BAD + 1)); log "!! $*"; }
LATE=0
late() { [ $SECONDS -lt 3300 ] && return 1; [ $LATE = 1 ] || bad "55 minutes are over: what is left is left out"; LATE=1; return 0; }
has() { case " $STEPS " in *" $1 "*) return 0 ;; esac; return 1; }
finish() { log "cpu_speed_pc: done $(date -u +%FT%TZ), $((SECONDS/60)) minutes, $N_BAD failed checks"; [ $N_BAD = 0 ] && exit 0; exit 1; }
W=${WORK:?a directory for the trees}; mkdir -p "$W"; W=$(cd "$W" && pwd)
for f in "$MODEL" "$PLE" "$MODEL_8" "$MODEL_5" "$MODEL_N"; do [ -z "$f" ] || [ -r "$f" ] || { bad "$f is not readable"; finish; }; done
for c in git cmake g++ python3 curl; do command -v $c > /dev/null || { bad "no $c"; finish; }; done
NP=${NP:-$(nproc)}
# the cores that this process may use, and how many of them are large ones where a processor has two kinds (0: all are alike)
read -r CORES_HERE LARGE_HERE CPUS_HERE < <(CPU_CORE=${CPU_CORE:-/sys/devices/cpu_core/cpus} python3 -c 'import os, subprocess
def cpus(t):
    r = set()
    for p in filter(None, t.split(",")):
        a, _, b = p.partition("-"); r |= set(range(int(a), int(b or a) + 1))
    return r
try: large = cpus(open(os.environ["CPU_CORE"]).read().strip())
except OSError: large = set()
core = {}
for l in subprocess.run(["lscpu", "-p=CPU,CORE,SOCKET"], capture_output=True, text=True).stdout.splitlines():
    if not l.startswith("#"): c, *k = l.split(","); core[int(c)] = tuple(k)
mine = set(os.sched_getaffinity(0)) & set(core)
n, m = len({core[c] for c in mine}), len({core[c] for c in mine & large})
# the first hardware thread of each large core, of each core if all are alike
first = {}
for c in sorted(mine & large if 0 < m < n else mine): first.setdefault(core[c], c)
print(n or 1, m if m < n else 0, ",".join(map(str, sorted(first.values()))) or 0)')
CORES=${CORES:-$CORES_HERE}; [ "$CORES" -gt "$NP" ] && CORES=$NP
LARGE=${LARGE:-$LARGE_HERE}; [ "$LARGE" -ge "$CORES" ] && LARGE=0
# the numbers of threads: the large cores if there are two kinds, all cores, all hardware threads
TWO=${TH:-$( { [ "$LARGE" -gt 0 ] && echo "$LARGE"; echo "$CORES"; echo "$NP"; } | sort -un | paste -sd,)}
ONE=${TWO%%,*}
MASK=$(python3 -c 'import sys; print(hex(sum(1 << int(c) for c in sys.argv[1].split(","))))' "$CPUS_HERE")
log "== cpu_speed_pc $(date -u +%FT%TZ): $NP hardware threads on $CORES cores$([ "$LARGE" -gt 0 ] && echo ", $LARGE of them large"); steps $STEPS; model ${MODEL##*/}"
lscpu | grep -E 'Model name|L1d|L2|L3|MHz' | tr -s ' ' | tee -a "$T"
for f in avx2 fma f16c avx_vnni avx512f avx512_vnni; do printf '%s %s  ' $f "$(grep -m1 -c -w $f /proc/cpuinfo || true)"; done | tee -a "$T"; log ""
{ g++ --version | head -n 1; cmake --version | head -n 1; free -g | head -n 2; uptime; } | tee -a "$T"

# ---- trees and builds
log ""; log "== trees and builds"
# shellcheck source=scripts/cpu-speed/trees.sh
. "$HERE/trees.sh"
tree() {  # <name>
    local v=SHA_$1 ps=""
    case $1 in
        ask)  v=SHA_rows ps="ask.patch" ;;
        far)  v=SHA_rows ps="prof.patch distance.patch" ;;
        prof) v=SHA_base ps="prof.patch" ;;
        bar)  v=SHA_rows ps="prof.patch barrier.patch" ;;
        own)  v=SHA_rows ps="prof.patch" ;;
        allp) v=SHA_all ps="prof.patch" ;;
        noomp) v=SHA_base ;;
        wait) v=SHA_base ps="barrier.patch" ;;
        fx)   v=SHA_f1 ps="column.patch" ;;
        dz)   v=SHA_dc ps="delta_ahead.patch prof.patch" ;;
        gz)   v=SHA_base ps="denormals.patch" ;;
        allz) v=SHA_all ps="denormals.patch" ;;
        ally) v=SHA_all ps="denormals.patch attention.patch" ;;
        gzp)  v=SHA_base ps="denormals.patch prof.patch" ;;
        oldp) v=SHA_old ps="prof.patch" ;;
        nextp) v=SHA_next ps="prof.patch" ;;
        topk) v=SHA_base ps="topk.patch" ;;
        mix)  v=SHA_next ps="mix.patch" ;;
        gyp)  v=SHA_base ps="denormals.patch attention.patch prof.patch" ;;
    esac
    # shellcheck disable=SC2086
    make_tree "$1" "$REPO" "${!v}" $ps
}
build() {  # <name> <targets>
    local n=$1 f=""; shift
    case $n in own|noomp) f="-DGGML_OPENMP=OFF" ;; topk) f="-DGGML_CUDA=OFF" ;; esac
    # shellcheck disable=SC2086
    { cmake -S "$W/$n" -B "$W/$n/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_EXAMPLES=OFF ${CMAKE_MORE:-} $f && timeout 1200 cmake --build "$W/$n/build" -j "$NP" --target "$@"; } > "$OUT/logs/build_$n.log" 2>&1 ||
        { bad "build of $n: $(grep -m 1 'error' "$OUT/logs/build_$n.log" | cut -c1-200)"; return 1; }
    log "built $n $(made_of "$n") $(date -u +%T); warnings: $(grep -c 'warning:' "$OUT/logs/build_$n.log")"
}
want="base"
has K && want="$want rows ask"
has B && want="$want rows share block all"
has C && want="$want rows"
has D && want="$want rows all"
has Q && want="$want rows q8"
has U && want="$want next"
has P && want="$want prof far"
has L && want="$want far"
has W && want="$want all noomp"
has T && want="$want all"
has V && want="$want noomp"
has E && want="$want d0 dp dc"
has I && want="$want d0 dc"
has F && want="$want f0 f1 fx"
has J && want="$want n0 nc"
has O && want="$want d0 dc"
has S && want="$want dc"
has A && want="$want f0 f1 fx"
has Z && want="$want dz"
has R && want="$want gz all allz allp"
has R2 && want="$want allz ally"
has R3 && want="$want gzp gyp"
has OLD && want="$want old oldp"
has LC && want="$want fa all"
has NEXT && want="$want next nextp"
has IMG && want="$want next nextp"
has IMGZ && want="$want next nextp prof"
has KL && want="$want next"
has SMP && want="$want topk"
has FEW && want="$want next"
{ has COPY || has ORD; } && want="$want next"
has MIX && want="$want mix"
has OLD2 && want="$want old next"
has G && want="$want bar own"
has X && want="$want noomp bar own"
has N && want="$want thr"
has Y && want="$want wait noomp"
has H && want="$want allp"
for n in $(echo "$want" | tr ' ' '\n' | awk '!s[$0]++'); do
    tree $n || finish
    if [ $n = base ] && [ -z "$FAKE_BENCH" ]; then build base ggml llama-bench $({ has R || has R3; } && echo llama-results; { has IMG || has IMGZ; } && echo llama-mtmd-cli; has KL && echo llama-perplexity; { has SMP || has COPY || has ORD; } && echo llama-server) || finish; elif [ $n = base ]; then build base ggml || finish; elif [ $n = thr ]; then build thr llama-bench || finish; elif [ $n = topk ]; then build topk llama-common || finish; elif [ $n = dc ] && has I; then build dc ggml test-fork-repack test-cpu-delta-net-cells llama-server llama-results || finish; elif [ $n = f1 ]; then build f1 ggml test-fork-repack test-mul-mat-float llama-results || finish; elif [ $n = n0 ] && [ -z "$FAKE_BENCH" ]; then build n0 ggml test-fork-repack llama-bench || finish; else build $n ggml test-fork-repack || finish; fi
done
BENCH=${FAKE_BENCH:-$W/base/build/bin/llama-bench} BENCH_N=${FAKE_BENCH:-$W/n0/build/bin/llama-bench}
for n in $(echo "$want" | tr ' ' '\n' | awk '!s[$0]++'); do
    case $n in base|thr|topk) continue ;; esac
    r=$(timeout 300 "$W/$n/build/bin/test-fork-repack" 2> /dev/null | tail -n 1); case "$r" in OK*) ;; *) bad "$n: test-fork-repack: $r" ;; esac
    log "$n: test-fork-repack: $r"
    b=$BENCH; case $n in n0|nc) b=$BENCH_N ;; esac
    [ -n "$FAKE_BENCH" ] || case "$(LD_LIBRARY_PATH="$W/$n/build/bin" ldd "$b" 2>&1)" in *"$W/$n/build/bin/libggml-cpu.so"*) ;; *) bad "llama-bench does not load the library of $n" ;; esac
done
if has R3 && [ -z "$MODEL_8" ] && [ -z "$FAKE_BENCH" ]; then
    MODEL_8=$W/Qwen3-4B-Q8_0.gguf
    [ -s "$MODEL_8" ] || timeout 900 curl -sfL -o "$MODEL_8" "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/bc640142c66e1fdd12af0bd68f40445458f3869b/Qwen3-4B-Q8_0.gguf" || { bad "no Qwen3-4B-Q8_0.gguf"; rm -f "$MODEL_8"; }
fi
if { has Q || has O; } && [ -z "$MODEL_8" ]; then
    for q in Q8_0 Q5_0; do [ -s "$W/Qwen3-4B-$q.gguf" ] || timeout 900 curl -sfL -o "$W/Qwen3-4B-$q.gguf" "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/bc640142c66e1fdd12af0bd68f40445458f3869b/Qwen3-4B-$q.gguf" || { bad "no Qwen3-4B-$q.gguf"; rm -f "$W/Qwen3-4B-$q.gguf"; }; done
    MODEL_8=$W/Qwen3-4B-Q8_0.gguf MODEL_5=$W/Qwen3-4B-Q5_0.gguf
fi

# the names of a round: turned by one from round to round, backwards in every second one
order() { python3 -c 'import sys
r, n = int(sys.argv[1]), sys.argv[2:]
n = n[r//2 % len(n):] + n[:r//2 % len(n)]
print(*(n if r % 2 == 0 else n[::-1]))' "$@"; }
# the environment of a form of fx
form() {
    case $1 in
        fx_r1) echo "COLUMN_ROWS=1" ;; fx_r4) echo "COLUMN_ROWS=4" ;; fx_n256) echo "COLUMN_NEXT=256" ;; fx_a512) echo "COLUMN_AHEAD=512" ;; fx_a512n) echo "COLUMN_AHEAD=512 COLUMN_NEXT=512" ;;
        *) echo "COLUMN_AHEAD=0" ;;
    esac
}
# <step> <round> <name> <threads> <model> <llama-bench arguments>. The name's library is what stands before "_"
turn() {
    local s=$1 r=$2 x=$3 th=$4 m=$5; shift 5
    late && return 0
    local e="GGML_AHEAD_NONE=0" b="" t=$BENCH
    case $x in n0|nc) t=$BENCH_N ;; fx_*) e=$(form "$x") ;; esac
    case $x in *_bound) b="taskset -c $CPUS_HERE" ;; *_mask) set -- "$@" -C "$MASK" --cpu-strict 1 ;; esac
    case $x in *_flags*) e="GGML_BARRIER=1" ;; *_rounds*) e="GGML_BARRIER=2" ;; *_spin*) e="GOMP_SPINCOUNT=300000" ;; *_own*) e="GGML_BARRIER=4" ;; esac
    case $x in
        mix_step) e="GGML_MIX_STEP=1" ;;
        mix_one) e="GGML_MIX_STEP=2" ;;
        mix_both) e="GGML_MIX_STEP=2 GGML_MIX_INPLACE=1" ;;
        far_off)  e="GGML_AHEAD_L1=0 GGML_AHEAD_L2=0" ;;
        far_both) e="GGML_AHEAD_BOTH=1" ;;
        far_4k)   e="GGML_AHEAD_BOTH=1 GGML_AHEAD_L1=4096 GGML_AHEAD_L2=16384" ;;
        far_8k)   e="GGML_AHEAD_BOTH=1 GGML_AHEAD_L1=8192 GGML_AHEAD_L2=32768" ;;
        far_huge) e="GLIBC_TUNABLES=glibc.malloc.hugetlb=1" ;;
        *_limit)  b="$LIMIT env LD_LIBRARY_PATH=$W/${x%%_*}/build/bin $e" ;;
    esac
    # shellcheck disable=SC2086
    LD_LIBRARY_PATH="$W/${x%%_*}/build/bin" timeout "$LONGEST" env $e $b "$t" -m "$m" -ngl 0 -t "$th" "$@" -o csv 2> "$OUT/logs/last_$s.err" < /dev/null | python3 -c 'import csv, sys
for r in csv.DictReader(sys.stdin): print(sys.argv[1] + ("_ub" + r["n_ubatch"] if sys.argv[3] == "U" else ""), sys.argv[2], r["n_threads"], "prompt" if int(r["n_prompt"]) else "token", r["avg_ts"])' "$x" "$r" "$s" >> "$OUT/logs/turns_$s.txt"
    local st=${PIPESTATUS[0]}
    if [ "$st" = 124 ] && [ "$LONGEST" = 100 ]; then log "$x, round $r, $th threads: stopped after $LONGEST seconds"; elif [ "$st" != 0 ]; then bad "step $s: $x, round $r: $(tail -n 1 "$OUT/logs/last_$s.err" | cut -c1-200)"; fi
}
table() {  # <step> <names>: the middle of the rounds, the ratio to the first name (of the middles, and round by round with its standard error), the rounds
    python3 - "$OUT/logs/turns_$1.txt" "${@:2}" <<'PY' | tee -a "$T"
import collections, statistics as st, sys
v = collections.defaultdict(dict); names = sys.argv[2:]
for l in open(sys.argv[1]):
    t, r, n, k, x = l.split(); v[k, int(n), t][int(r)] = float(x)
for k, n in sorted({(k, n) for k, n, t in v}):
    print('%s, %d threads' % (k, n))
    for t in names:
        a, b = v.get((k, n, t)), v.get((k, n, names[0]), {})
        if not a: print('  !! no turns of ' + t); continue
        q = [a[r]/b[r] for r in sorted(a) if r in b]
        print('  %-9s middle %8.2f   / %s: of the middles %.4f, round by round %.4f +- %.4f   [%s]' % (t, st.median(a.values()), names[0], st.median(a.values())/st.median(b.values()) if b else 0,
              st.mean(q) if q else 0, st.stdev(q)/len(q)**.5 if len(q) > 1 else 0, ' '.join('%.2f' % a[r] for r in sorted(a))))
sys.exit(0 if v else 1)
PY
    [ "${PIPESTATUS[0]}" = 0 ] || bad "step $1: no turns"
}
LONGEST=280
rounds() { if [ "$QUICK" = 1 ]; then echo 0; else seq 0 $((${ROUNDS:-$1} - 1)); fi; }
step_K() {
    log ""; log "== K. T-Qwen4, repacked, 48 generated tokens: tokens a second"
    local th; th=$( { echo 1; echo 2; echo 4; echo "$CORES"; echo "$NP"; } | awk -v n="$NP" '$1 <= n' | sort -un | paste -sd,)
    for r in $(rounds 6); do for x in $(order "$r" rows ask); do turn K "$r" "$x" "$th" "$MODEL" ${PLE:+--ple "$PLE"} --repack 1 -p 0 -n 48 -r 1; done; done
    table K rows ask
}
step_B() {
    log ""; log "== B. T-Qwen4, repacked, a prompt of 512 tokens and 64 generated ones: tokens a second"
    for r in $(rounds $([ "$LARGE" -gt 0 ] && echo 4 || echo 5)); do for x in $(order "$r" base rows share block all); do turn B "$r" "$x" $TWO "$MODEL" ${PLE:+--ple "$PLE"} --repack 1 -p 512 -n 64 -ub 512 -r 1; done; done
    table B base rows share block all
}
step_C() {
    log ""; log "== C. T-Qwen4 with --no-repack, a prompt of 128 tokens and 32 generated ones: tokens a second"
    for r in $(rounds 3); do for x in $(order "$r" base rows); do turn C "$r" "$x" $TWO "$MODEL" ${PLE:+--ple "$PLE"} --repack 0 -p 128 -n 32 -ub 512 -r 1; done; done
    table C base rows
}
step_D() {
    log ""; log "== D. T-Qwen4, repacked, 1 to $NP threads, a prompt of 256 tokens and 32 generated ones: tokens a second"
    local th; th=$( { seq 1 6; seq 8 4 "$NP"; echo "$CORES"; echo "$NP"; [ "$LARGE" -gt 0 ] && echo "$LARGE"; } | awk -v n="$NP" '$1 <= n' | sort -un | paste -sd,)
    for r in $(rounds 2); do for x in $(order "$r" rows all); do turn D "$r" "$x" "$th" "$MODEL" ${PLE:+--ple "$PLE"} --repack 1 -p 256 -n 32 -ub 512 -r 1; done; done
    table D rows all
}
step_Q() {
    local q m
    for q in Q8_0 Q5_0; do
        m=$MODEL_8; [ $q = Q5_0 ] && m=$MODEL_5
        [ -r "$m" ] || continue
        log ""; log "== Q. Qwen3-4B in $q, a prompt of 256 tokens and 32 generated ones: tokens a second"
        : > "$OUT/logs/turns_Q.txt"
        for r in $(rounds 3); do for x in $(order "$r" base q8 q8_plain); do turn Q "$r" "$x" $TWO "$m" --repack $([ "$x" = q8 ] && echo 1 || echo 0) -p 256 -n 32 -ub 512 -r 1; done; done
        table Q base q8 q8_plain; cp "$OUT/logs/turns_Q.txt" "$OUT/logs/turns_Q_$q.txt"
    done
}
step_M() {
    log ""; log "== M. memory (memory.cpp)"
    g++ -O2 -march=native -pthread "$HERE/memory.cpp" -o "$W/memory" 2> "$OUT/logs/memory.txt" || { bad "memory.cpp: $(grep -m 1 error "$OUT/logs/memory.txt")"; return; }
    log "bound to processors $CPUS_HERE"
    timeout 280 "$W/memory" "$( { echo 1; echo 2; echo 4; echo "$ONE"; } | awk -v n="$ONE" '$1 <= n' | sort -un | paste -sd,)" "$CPUS_HERE" | tee -a "$T"
    log "not bound"
    timeout 280 "$W/memory" "$TWO" | tee -a "$T"
}
step_P() {
    local x th
    log ""; log "== P. T-Qwen4, repacked, 48 generated tokens: the time of each operation (thread 0's clock: a node and the wait behind it)"
    for th in "$ONE" 1; do for x in prof far; do
        late && continue
        GGML_FORK_PROF=1 LD_LIBRARY_PATH="$W/$x/build/bin" timeout 280 "$BENCH" -m "$MODEL" -ngl 0 -t "$th" ${PLE:+--ple "$PLE"} --repack 1 -p 0 -n 48 -r 1 -o csv > /dev/null 2> "$OUT/logs/prof_$x.$th.txt" < /dev/null || bad "step P: $x, $th threads"
        log "$x, $th threads"; grep "FORK_PROF [0-9]" "$OUT/logs/prof_$x.$th.txt" | tee -a "$T"
        grep "FORK_PROF op" "$OUT/logs/prof_$x.$th.txt" | head -n 24 | cut -c1-120 | tee -a "$T"; grep "FORK_PROF w" "$OUT/logs/prof_$x.$th.txt" | head -n 14 | cut -c1-160 | tee -a "$T"
    done; done
}
# <name of the profile> <library> <llama-bench arguments>; what stands before the library is the environment
profile() {
    local o=$OUT/logs/prof_$1.txt n=$1 x=$2 e=$3; shift 3
    late && return 0
    # shellcheck disable=SC2086
    GGML_FORK_PROF=1 LD_LIBRARY_PATH="$W/$x/build/bin" timeout 280 env $e "$BENCH" -m "$MODEL" -ngl 0 ${PLE:+--ple "$PLE"} --repack 1 "$@" -r 1 -o csv > /dev/null 2> "$o" < /dev/null || bad "profile $n"
    log "$n"; grep "FORK_PROF [0-9]" "$o" | tee -a "$T"; grep "FORK_PROF op" "$o" | head -n 26 | cut -c1-120 | tee -a "$T"
}
step_G() {
    log ""; log "== G. the threads' waiting for each other (barrier.cpp), then T-Qwen4, repacked, 48 generated tokens, $ONE threads: tokens a second"
    g++ -O2 -march=native -fopenmp "$HERE/barrier.cpp" -o "$W/barrier" 2> "$OUT/logs/barrier.txt" || { bad "barrier.cpp: $(grep -m 1 error "$OUT/logs/barrier.txt")"; return; }
    log "bound to processors $CPUS_HERE"; timeout 280 "$W/barrier" "$( { echo 2; echo 4; echo "$ONE"; } | awk -v n="$ONE" '$1 <= n' | sort -un | paste -sd,)" "$CPUS_HERE" | tee -a "$T"
    log "not bound"; timeout 280 "$W/barrier" "$TWO" | sed '/^a line from/d' | tee -a "$T"
    local names="bar bar_bound bar_mask bar_flags_bound bar_rounds_bound bar_rounds own own_bound" r x
    # shellcheck disable=SC2086
    for r in $(rounds 5); do for x in $(order "$r" $names); do turn G "$r" "$x" "$ONE" "$MODEL" ${PLE:+--ple "$PLE"} --repack 1 -p 0 -n 48 -r 1; done; done
    # shellcheck disable=SC2086
    table G $names
    log ""; log "the time of each operation, 48 generated tokens, $ONE threads"
    profile token_openmp bar GGML_BARRIER=0 -t "$ONE" -p 0 -n 48
    profile token_openmp_bound bar "GGML_BARRIER=0 taskset -c $CPUS_HERE" -t "$ONE" -p 0 -n 48
    profile token_rounds_bound bar "GGML_BARRIER=2 taskset -c $CPUS_HERE" -t "$ONE" -p 0 -n 48
    profile token_own_bound own "GGML_BARRIER=0 taskset -c $CPUS_HERE" -t "$ONE" -p 0 -n 48
}
step_W() {
    log ""; log "== W. T-Qwen4, repacked, a prompt of 512 tokens and 64 generated ones, $ONE threads, how they wait and where they run: tokens a second"
    log "OpenMP here: $(OMP_DISPLAY_ENV=VERBOSE LD_LIBRARY_PATH="$W/base/build/bin" "$BENCH" --help 2>&1 | grep -E '_OPENMP|SPINCOUNT|WAIT_POLICY' | tr -s ' ' | tr '\n' ';')"
    local names="base base_spin base_bound base_spin_bound noomp noomp_bound all all_spin all_bound all_spin_bound" r x
    # shellcheck disable=SC2086
    for r in $(rounds 5); do for x in $(order "$r" $names); do turn W "$r" "$x" "$ONE" "$MODEL" ${PLE:+--ple "$PLE"} --repack 1 -p 512 -n 64 -ub 512 -r 1; done; done
    # shellcheck disable=SC2086
    table W $names
}
step_X() {
    log ""; log "== X. T-Qwen4, repacked, a prompt of 512 tokens and 64 generated ones, $ONE threads, beside two programs that keep two processors busy: tokens a second"
    local names="base base_spin noomp bar_spin bar_own bar_flags bar_rounds own" r x a b
    sh -c 'while :; do :; done' & a=$!; sh -c 'while :; do :; done' & b=$!
    # shellcheck disable=SC2086
    for r in $(rounds 4); do for x in $(order "$r" $names); do turn X "$r" "$x" "$ONE" "$MODEL" ${PLE:+--ple "$PLE"} --repack 1 -p 512 -n 64 -ub 512 -r 1; done; done
    kill $a $b; wait $a $b 2> /dev/null
    # shellcheck disable=SC2086
    table X $names
}
step_Y() {
    local r x a b names="wait wait_own noomp" s=${SERVER:-$(ls -t "$W"/draft*/build/bin/llama-server 2> /dev/null | head -n 1)} t0 t1 t2
    log ""; log "== Y. T-Qwen4, repacked, a prompt of 512 tokens and 64 generated ones, OpenMP's barrier, the counter, and a build without OpenMP: tokens a second"
    # shellcheck disable=SC2086
    for r in $(rounds 6); do for x in $(order "$r" $names); do turn Y "$r" "$x" "$TWO" "$MODEL" ${PLE:+--ple "$PLE"} --repack 1 -p 512 -n 64 -ub 512 -r 1; done; done
    # shellcheck disable=SC2086
    table Y $names
    log "$((2*NP)) threads on $NP hardware threads, a prompt of 128 tokens and 16 generated ones"
    : > "$OUT/logs/turns_Y2.txt"
    # shellcheck disable=SC2086
    for r in $(rounds 3); do for x in $(order "$r" $names); do turn Y2 "$r" "$x" $((2*NP)) "$MODEL" ${PLE:+--ple "$PLE"} --repack 1 -p 128 -n 16 -ub 512 -r 1; done; done
    # shellcheck disable=SC2086
    table Y2 $names
    log "beside two busy programs, a prompt of 512 tokens and 64 generated ones"
    : > "$OUT/logs/turns_Y3.txt"
    sh -c 'while :; do :; done' & a=$!; sh -c 'while :; do :; done' & b=$!
    # shellcheck disable=SC2086
    for r in $(rounds 5); do for x in $(order "$r" $names); do turn Y3 "$r" "$x" "$TWO" "$MODEL" ${PLE:+--ple "$PLE"} --repack 1 -p 512 -n 64 -ub 512 -r 1; done; done
    kill $a $b; wait $a $b 2> /dev/null
    # shellcheck disable=SC2086
    table Y3 $names
    LIMIT="systemd-run --scope -q -p CPUQuota=$((CORES*50))%"; [ "$(id -u)" = 0 ] || LIMIT="sudo -n $LIMIT --uid=$(id -u) --gid=$(id -g)"
    if $LIMIT true 2> "$OUT/logs/limit.txt" < /dev/null; then
        log "$CORES threads and a limit of $((CORES*50)) % of one processor's time, a prompt of 128 tokens and 16 generated ones"
        : > "$OUT/logs/turns_Y4.txt"
        for r in $(rounds 5); do for x in $(order "$r" wait_limit wait_own_limit noomp_limit); do turn Y4 "$r" "$x" "$CORES" "$MODEL" ${PLE:+--ple "$PLE"} --repack 1 -p 128 -n 16 -ub 512 -r 1; done; done
        table Y4 wait_limit wait_own_limit noomp_limit
    else
        log "no limit on processor time can be set here: $(tail -n 1 "$OUT/logs/limit.txt" | cut -c1-120)"
    fi
    if [ ! -x "${s:-none}" ]; then log "no llama-server here (draft.sh builds one): the time after an answer is left out"; return; fi
    log "a server with $CORES threads after an answer of 64 tokens: the processor time that it takes in the first second and in the five after it, in hundredths of a second"
    for x in $names; do
        late && return
        GGML_BARRIER=$([ "$x" = wait_own ] && echo 4 || echo 0) LD_LIBRARY_PATH="$W/${x%%_*}/build/bin" "$s" -m "$MODEL" ${PLE:+--ple "$PLE"} -ngl 0 -t "$CORES" -c 4096 -np 1 --host 127.0.0.1 --port 18091 > "$OUT/logs/server_$x.log" 2>&1 < /dev/null & a=$!
        for _ in $(seq 1 300); do
            kill -0 $a 2> /dev/null || break
            curl -sf -o /dev/null --max-time 5 http://127.0.0.1:18091/health && break
            sleep 1
        done
        curl -sf -o "$OUT/logs/answer_$x.json" --max-time 280 -H 'Content-Type: application/json' -d '{"messages": [{"role": "user", "content": "Tell a short story about a lighthouse keeper."}], "temperature": 0, "max_tokens": 64}' http://127.0.0.1:18091/v1/chat/completions ||
            bad "step Y: the server with $x does not answer: $(grep -i -E 'error|fail|invalid' "$OUT/logs/server_$x.log" | tail -n 1 | cut -c1-200)"
        t0=$(awk '{ print $14 + $15 }' "/proc/$a/stat" 2> /dev/null); sleep 1; t1=$(awk '{ print $14 + $15 }' "/proc/$a/stat" 2> /dev/null); sleep 5; t2=$(awk '{ print $14 + $15 }' "/proc/$a/stat" 2> /dev/null)
        log "  $x: $((${t1:-0} - ${t0:-0})) | $((${t2:-0} - ${t1:-0}))"
        kill $a 2> /dev/null; wait $a 2> /dev/null
    done
}
step_V() {
    local r x a b n names="base base_spin noomp"
    LONGEST=100
    log ""; log "== V. T-Qwen4, repacked, a prompt of 512 tokens and 64 generated ones, how the threads wait: tokens a second"
    log "OpenMP here: $(OMP_DISPLAY_ENV=VERBOSE LD_LIBRARY_PATH="$W/base/build/bin" "$BENCH" --help 2>&1 | grep -E 'SPINCOUNT|WAIT_POLICY' | tr -s ' ' | tr '\n' ';')"
    # shellcheck disable=SC2086
    for r in $(rounds 5); do for x in $(order "$r" $names); do for n in "$ONE" "$NP"; do turn V "$r" "$x" "$n" "$MODEL" ${PLE:+--ple "$PLE"} --repack 1 -p 512 -n 64 -ub 512 -r 1; done; done; done
    # shellcheck disable=SC2086
    table V $names
    log "beside two busy programs"
    : > "$OUT/logs/turns_V2.txt"
    sh -c 'while :; do :; done' & a=$!; sh -c 'while :; do :; done' & b=$!
    # shellcheck disable=SC2086
    for r in $(rounds 4); do for x in $(order "$r" $names); do for n in "$ONE" "$NP"; do turn V2 "$r" "$x" "$n" "$MODEL" ${PLE:+--ple "$PLE"} --repack 1 -p 512 -n 64 -ub 512 -r 1; done; done; done
    kill $a $b; wait $a $b 2> /dev/null
    # shellcheck disable=SC2086
    table V2 $names
    log "$((2*NP)) threads on $NP hardware threads, a prompt of 128 tokens and 16 generated ones"
    : > "$OUT/logs/turns_V3.txt"
    # shellcheck disable=SC2086
    for r in $(rounds 3); do for x in $(order "$r" $names); do turn V3 "$r" "$x" $((2*NP)) "$MODEL" ${PLE:+--ple "$PLE"} --repack 1 -p 128 -n 16 -ub 512 -r 1; done; done
    # shellcheck disable=SC2086
    table V3 $names
    LONGEST=280
}
step_E() {
    local r x
    log ""; log "== E. T-Qwen4, repacked, a prompt of 512 tokens and 64 generated ones, GATED_DELTA_NET: tokens a second"
    for r in $(rounds 8); do for x in $(order "$r" d0 dp dc); do turn E "$r" "$x" "$TWO" "$MODEL" ${PLE:+--ple "$PLE"} --repack 1 -p 512 -n 64 -ub 512 -r 1; done; done
    table E d0 dp dc
}
step_I() {
    local ub k f=$HERE/text.txt b=$W/dc/build/bin
    log ""; log "== I. the same bits, d0 and dc"
    log "test-cpu-delta-net-cells: $("$b/test-cpu-delta-net-cells" 2> /dev/null | tail -n 1)"
    for ub in 512 1; do
        for k in d0 dc; do
            LD_LIBRARY_PATH="$W/$k/build/bin" timeout 600 "$b/llama-results" -m "$MODEL" ${PLE:+--ple "$PLE"} -ngl 0 -t "$ONE" -tb "$ONE" -c 1024 -b 512 -ub $ub -f "$f" -o "$W/logits_$k" > "$OUT/logs/results_$k.$ub.log" 2>&1 < /dev/null || bad "llama-results, $k, -ub $ub: $(tail -n 1 "$OUT/logs/results_$k.$ub.log" | cut -c1-200)"
        done
        if cmp "$W/logits_d0" "$W/logits_dc"; then log "logits in batches of $ub: the same $(stat -c %s "$W/logits_dc") bytes"; else bad "the logits in batches of $ub differ"; fi
        rm -f "$W/logits_d0" "$W/logits_dc"
    done
    mkdir -p "$W/states"
    for k in d0 dc off; do
        # off: dc without its fusions
        GGML_CPU_DISABLE_FUSION=$([ $k = off ] && echo 1 || echo 0) LD_LIBRARY_PATH="$W/$([ $k = d0 ] && echo d0 || echo dc)/build/bin" python3 -B "$HERE/session.py" "$b/llama-server" 18092 "$OUT/logs/session_$k.json" "$W/states" -- \
            -m "$MODEL" ${PLE:+--ple "$PLE"} -ngl 0 -t "$ONE" -tb "$ONE" -c 4096 --spec-type draft-mtp --spec-draft-n-max 2 2>&1 | tee -a "$T"
        [ "${PIPESTATUS[0]}" = 0 ] || bad "session with $k"
    done
    for k in dc off; do
        log "d0 and $k:"; python3 -B "$HERE/session.py" --compare "$OUT/logs/session_d0.json" "$OUT/logs/session_$k.json" 2>&1 | tee -a "$T"
        [ "${PIPESTATUS[0]}" = 0 ] || bad "d0 and $k do not give the same talks"
    done
    g++ -std=c++17 -O2 -Wno-deprecated-declarations -I"$W/dc/include" -I"$W/dc/ggml/include" -I"$W/dc/common" -I"$W/dc/vendor" "$HERE/rollback.cpp" -o "$W/rollback" -L"$b" -Wl,-rpath,"$b" -lllama-common -lllama -lggml -lggml-base 2> "$OUT/logs/rollback_build.log" ||
        { bad "rollback.cpp: $(grep -m 1 error "$OUT/logs/rollback_build.log" | cut -c1-200)"; return; }
    for k in d0 dc; do
        log "removed tokens, $k"
        LD_LIBRARY_PATH="$W/$k/build/bin" timeout 900 "$W/rollback" -m "$MODEL" ${PLE:+--ple "$PLE"} -ngl 0 -t "$ONE" -tb "$ONE" -f "$f" -o none 2> "$OUT/logs/rollback_$k.log" < /dev/null | tee -a "$T"
        [ "${PIPESTATUS[0]}" = 0 ] || bad "removed tokens leave a trace with $k, or: $(tail -n 1 "$OUT/logs/rollback_$k.log" | cut -c1-200)"
    done
}
# <names>: the time of single matrices by one column
column_table() {
    local r x b=$W/f1/build/bin
    g++ -std=c++17 -O2 -I"$W/f1/ggml/include" "$HERE/column.cpp" -o "$W/column" -L"$b" -lggml -lggml-cpu -lggml-base 2> "$OUT/logs/column.log" || { bad "column.cpp: $(grep -m 1 error "$OUT/logs/column.log" | cut -c1-200)"; return 1; }
    : > "$OUT/logs/column.txt"
    for r in $(rounds 5); do for x in $(order "$r" "$@"); do
        late && continue
        # shellcheck disable=SC2046
        env $(form "$x") LD_LIBRARY_PATH="$W/${x%%_*}/build/bin" timeout 280 "$W/column" "$(echo "1,$TWO" | tr ',' '\n' | sort -un | paste -sd,)" 2>> "$OUT/logs/column.log" | sed "s/^/$x /" >> "$OUT/logs/column.txt"
    done; done
    python3 - "$OUT/logs/column.txt" "$@" <<'PY' | tee -a "$T"
import collections, sys
v = collections.defaultdict(lambda: collections.defaultdict(list)); order = sys.argv[2:]
for l in open(sys.argv[1]):
    n, ty, sh, x, th, t, s = l.split()
    v[ty, sh, x, int(th)][n].append(float(t))
print('%-30s %10s  ' % ('microseconds a matrix (least)', order[0]) + ' '.join('%9s' % n for n in order[1:]) + '   (times as fast)')
for k, d in v.items(): print('%-5s %-10s %-6s %3d thr %9.2f  ' % (*k, min(d[order[0]])) + ' '.join('%9.3f' % (min(d[order[0]])/min(d[n])) if d[n] else '        -' for n in order[1:]))
PY
}
step_A() {
    log ""; log "== A. one column of float weights, single matrices, more forms"
    column_table f0 f1 fx_n256 fx_a512 fx_a512n fx_r1
}
step_R() {
    local r x th
    log ""; log "== R. T-Qwen4, repacked, a prompt of 512 tokens and 64 generated ones, denormal numbers in GATED_DELTA_NET as they are and as zero: tokens a second"
    for r in $(rounds 6); do for x in $(order "$r" base gz all allz); do turn R "$r" "$x" "$TWO" "$MODEL" ${PLE:+--ple "$PLE"} --repack 1 -p 512 -n 64 -ub 512 -r 1; done; done
    table R base gz
    table R all allz
    if [ -z "$FAKE_BENCH" ]; then
        # llama-bench's tokens are random ones: the same with four pieces of ordinary text
        cat "$W/base/README.md" "$W/base/CONTRIBUTING.md" "$W/base/docs/build.md" | head -c 16000 > "$OUT/logs/text.txt"
        g++ -std=c++17 -O2 -Wno-deprecated-declarations -I"$W/base/include" -I"$W/base/ggml/include" -I"$W/base/common" -I"$W/base/vendor" "$HERE/prompt.cpp" -o "$W/prompt" -L"$W/base/build/bin" -Wl,-rpath,"$W/base/build/bin" -lllama-common -lllama -lggml -lggml-base 2> "$OUT/logs/prompt_build.log" ||
            { bad "prompt.cpp: $(grep -m 1 error "$OUT/logs/prompt_build.log" | cut -c1-200)"; return; }
        log "four pieces of 512 tokens of ordinary text, each from an empty memory: tokens a second"
        for r in $(rounds 3); do for x in $(order "$r" base gz all allz); do for th in $(echo "$TWO" | tr ',' ' '); do
            late && continue
            LD_LIBRARY_PATH="$W/$x/build/bin" timeout 280 "$W/prompt" -m "$MODEL" ${PLE:+--ple "$PLE"} -ngl 0 -t "$th" -tb "$th" -f "$OUT/logs/text.txt" -o none 2> "$OUT/logs/prompt_$x.$th.$r.txt" < /dev/null | sed -n "s/^prompt \([0-9.]*\) \(.*\)/$x $r $th prompt \1 \2/p" >> "$OUT/logs/text_R.txt"
            [ "${PIPESTATUS[0]}" = 0 ] || bad "step R: prompt.cpp with $x: $(tail -n 1 "$OUT/logs/prompt_$x.$th.$r.txt" | cut -c1-200)"
        done; done; done
        cut -d' ' -f1-5 "$OUT/logs/text_R.txt" > "$OUT/logs/turns_Rt.txt"
        table Rt base gz
        table Rt all allz
        log "hashes of the logits: $(awk '{print $1, $6}' "$OUT/logs/text_R.txt" | sort -u | tr '\n' ' ')"
    fi
    late && return
    for x in "-p 512 -n 0" "-p 0 -n 48"; do
        # shellcheck disable=SC2086
        GGML_FORK_PROF=1 LD_LIBRARY_PATH="$W/allp/build/bin" timeout 280 "$BENCH" -m "$MODEL" -ngl 0 -t "$ONE" ${PLE:+--ple "$PLE"} --repack 1 $x -ub 512 -r 2 -o csv 2> "$OUT/logs/tiny_${x// /_}.txt" > /dev/null < /dev/null || bad "step R, profile with $x"
        log "denormal numbers with $x:"; grep "denormal numbers" "$OUT/logs/tiny_${x// /_}.txt" | cut -d' ' -f2- | tee -a "$T"
    done
}
step_R2() {
    local r x
    log ""; log "== R2. T-Qwen4, repacked, a prompt of 4096 tokens, and 32 generated tokens behind 4096: denormal numbers in the attention as they are and as zero: tokens a second"
    for r in $(rounds 4); do for x in $(order "$r" allz ally); do
        turn R2p "$r" "$x" "$ONE" "$MODEL" ${PLE:+--ple "$PLE"} --repack 1 -p 4096 -n 0 -ub 512 -r 1
        turn R2t "$r" "$x" "$ONE" "$MODEL" ${PLE:+--ple "$PLE"} --repack 1 -p 0 -n 32 -d 4096 -ub 512 -r 1
    done; done
    table R2p allz ally
    table R2t allz ally
}
step_R3() {
    local r x m len n
    log ""; log "== R3. ordinary text: a long prompt and 64 single tokens behind it, denormal numbers in FLASH_ATTN_EXT as they are (gzp) and as zero (gyp)"
    [ -z "$FAKE_BENCH" ] || return 0
    cat "$W/base/README.md" "$W/base/CONTRIBUTING.md" "$W/base/tools/server/README.md" | head -c 40000 > "$OUT/logs/text_long.txt"
    g++ -std=c++17 -O2 -Wno-deprecated-declarations -I"$W/base/include" -I"$W/base/ggml/include" -I"$W/base/common" -I"$W/base/vendor" "$HERE/prompt.cpp" -o "$W/prompt" -L"$W/base/build/bin" -Wl,-rpath,"$W/base/build/bin" -lllama-common -lllama -lggml -lggml-base 2> "$OUT/logs/prompt_build.log" ||
        { bad "prompt.cpp: $(grep -m 1 error "$OUT/logs/prompt_build.log" | cut -c1-200)"; return; }
    for m in ${R3_MODELS:-T-Qwen4 Qwen3-4B}; do
        case $m in T-Qwen4) len=4096; set -- "$MODEL" ${PLE:+--ple "$PLE"} ;; Qwen3-4B) len=2048; set -- "$MODEL_8" ;; *) len=2048; set -- "$m" ;; esac
        [ -s "$1" ] || { log "no file for $m"; continue; }
        # the first round without single tokens, so that the time of the operation in the prompt is known by itself
        for r in 0 1 2 3; do for x in $(order "$r" gzp gyp); do
            late && continue
            n=$([ "$r" = 0 ] && echo 0 || echo 64)
            LENGTH=$len PIECES=1 ROUNDS=1 SINGLE=$n GGML_FORK_PROF=1 LD_LIBRARY_PATH="$W/$x/build/bin" timeout 280 "$W/prompt" -m "$@" -ngl 0 -t "$ONE" -tb "$ONE" -f "$OUT/logs/text_long.txt" -o none 2> "$OUT/logs/r3_${m##*/}_$x.$r.txt" < /dev/null > "$OUT/logs/r3_out.txt" || bad "step R3: $m with $x: $(tail -n 1 "$OUT/logs/r3_${m##*/}_$x.$r.txt" | cut -c1-200)"
            log "${m##*/} $x, $len tokens and $n single ones: $(tr '\n' ' ' < "$OUT/logs/r3_out.txt")| $(grep "op FLASH_ATTN_EXT" "$OUT/logs/r3_${m##*/}_$x.$r.txt" | tr -s ' ' | cut -d' ' -f3-) | $(grep "denormal numbers in thread 0: FLASH" "$OUT/logs/r3_${m##*/}_$x.$r.txt" | tr -s ' ' | cut -d' ' -f9-)"
        done; done
    done
}
step_OLD2() {
    local r x
    log ""; log "== OLD2. T-Qwen4, repacked, on a processor without AVX2: the packed types' kernels alone, and with the whole queue merged: tokens a second"
    LONGEST=600
    for r in $(rounds 3); do for x in $(order "$r" old next); do turn OLD2 "$r" "$x" "$TWO" "$MODEL" ${PLE:+--ple "$PLE"} --repack 1 -p 512 -n 32 -ub 512 -r 1; done; done
    table OLD2 old next
    LONGEST=280
}
step_MIX() {
    local r x th c=""
    log ""; log "== MIX. The hyper-connections of T-Qwen4 (four streams): the nodes from RMS_NORM to DSV4_HC_PRE in one step (step), the same a block of tokens after the other (one), that with DSV4_HC_POST in the place of the old streams (both)"
    { g++ -std=c++17 -O2 -I"$W/mix/ggml/include" "$HERE/mix.cpp" -o "$W/mix/mix_bench" -L"$W/mix/build/bin" -Wl,-rpath,"$W/mix/build/bin" -lggml -lggml-cpu -lggml-base -pthread; } 2> "$OUT/logs/mix_build.txt" || { bad "step MIX: $(grep -m 1 error "$OUT/logs/mix_build.txt")"; return; }
    log "the chain by itself"
    for th in $(echo "$TWO" | tr , ' '); do
        c=""; [ "$th" -le "$(echo "$CPUS_HERE" | tr , '\n' | wc -l)" ] && c="taskset -c $CPUS_HERE"
        for x in 512 128 1024 512; do
            late && return
            r=$(timeout 200 $c "$W/mix/mix_bench" "$th" $x 8 24 2> /dev/null) || bad "step MIX: the chain"
            case "$r" in *OTHER*) bad "step MIX: other bits" ;; esac
            log "$r"
        done
    done
    [ -n "$MODEL" ] || { log "no MODEL: the rest is left out"; return; }
    # (two half-layers in each of the 40 layers; the last one works on the output tokens only, one of them)
    # shellcheck disable=SC2086
    r=$(GGML_MIX_STEP=2 GGML_MIX_COUNT=1 LD_LIBRARY_PATH="$W/mix/build/bin" timeout 600 "$BENCH" -m "$MODEL" -ngl 0 -t "$ONE" ${PLE:+--ple "$PLE"} --repack 1 -p 512 -n 0 -ub 512 -r 1 --no-warmup -o csv 2>&1 > /dev/null < /dev/null | awk '$1 == "MIX_STEPS" {print $2}')
    log "a prompt of 512 tokens takes the step ${r:-?} times"; [ "${r:-0}" = 79 ] || bad "step MIX: the step is taken ${r:-?} times, not 79"
    for r in $(rounds 4); do for x in $(order "$r" mix mix_step mix_one mix_both); do turn MIX "$r" "$x" "$TWO" "$MODEL" ${PLE:+--ple "$PLE"} --repack 1 -p 512 -n 32 -ub 512 -r 1; done; done
    log "T-Qwen4, repacked, a prompt of 512 tokens, 32 generated ones: tokens a second"; table MIX mix mix_step mix_one mix_both
}
step_NEXT() {
    local r x
    log ""; log "== NEXT. T-Qwen4 with qwen4 and with every pull request of its queue merged (cpu-queue-rehearsal): tokens a second"
    for r in $(rounds 4); do for x in $(order "$r" base next); do turn NEXT "$r" "$x" "$TWO" "$MODEL" ${PLE:+--ple "$PLE"} --repack 1 -p 512 -n 64 -ub 512 -r 1; done; done
    log "repacked, a prompt of 512 tokens, 64 generated ones"; table NEXT base next
    LONGEST=900
    for r in $(rounds 2); do for x in $(order "$r" base next); do turn NEXTn "$r" "$x" "$ONE" "$MODEL" ${PLE:+--ple "$PLE"} --repack 0 -p 512 -n 64 -ub 512 -r 1; done; done
    log "the same with --no-repack"; table NEXTn base next
    for r in $(rounds 2); do for x in $(order "$r" base next); do turn NEXTd "$r" "$x" "$ONE" "$MODEL" ${PLE:+--ple "$PLE"} --repack 1 -p 512 -n 32 -d 4096 -ub 512 -r 1 --no-warmup; done; done
    log "repacked, behind 4096 tokens"; table NEXTd base next
    for x in "-p 512 -n 0" "-p 0 -n 32"; do
        # shellcheck disable=SC2086
        GGML_FORK_PROF=1 LD_LIBRARY_PATH="$W/nextp/build/bin" timeout 600 "$BENCH" -m "$MODEL" -ngl 0 -t "$ONE" ${PLE:+--ple "$PLE"} --repack 1 $x -ub 512 -r 1 -o csv 2> "$OUT/logs/next_${x// /_}.txt" > /dev/null < /dev/null || bad "step NEXT, profile with $x"
        log "where the time goes, $x:"; grep "FORK_PROF op" "$OUT/logs/next_${x// /_}.txt" | head -n 16 | tr -s ' ' | cut -d' ' -f3- | tee -a "$T"
    done
    LONGEST=280
}
step_IMGZ() {
    local r x p k ms f o m="$W/mmproj.gguf"
    log ""; log "== IMGZ. T-Qwen4's vision encoder with base and next, the threads free or tied to the cores"
    for x in base next; do
        { g++ -std=c++17 -O2 -I"$W/$x/ggml/include" "$HERE/encoder.cpp" -o "$W/$x/encoder" -L"$W/$x/build/bin" -Wl,-rpath,"$W/$x/build/bin" -lggml -lggml-cpu -lggml-base -pthread; } 2> "$OUT/logs/encoder_$x.txt" || { bad "step IMGZ: $(grep -m 1 error "$OUT/logs/encoder_$x.txt" | cut -c1-200)"; return; }
    done
    for r in $(rounds 3); do for p in free tied; do for k in 1 "$ONE"; do for x in $(order "$r" base next); do
        late && return
        if [ $p = tied ]; then export OMP_PLACES=cores OMP_PROC_BIND=true; fi
        o=$("$W/$x/encoder" "$k" 1024 2 5 2>&1 | tail -n 1)
        unset OMP_PLACES OMP_PROC_BIND
        log "$x, round $r, $p: $o"
    done; done; done; done
    [ -s "$m" ] || timeout 900 curl -sfL -o "$m" "https://huggingface.co/TernaryNet/T-Qwen4-35B-A3B-GGUF/resolve/abeb088ec5102aa0118b80a5aa299d856f658d2e/mmproj-T-Qwen4-35B-A3B-BF16.gguf" || { bad "no file of the encoder"; rm -f "$m"; return; }
    for r in $(rounds 2); do for p in free tied; do for x in $(order "$r" base next); do
        late && return
        if [ $p = tied ]; then export OMP_PLACES=cores OMP_PROC_BIND=true; fi
        f="$OUT/logs/imgz_${x}_${p}_$r.txt"
        LD_LIBRARY_PATH="$W/$x/build/bin" timeout 600 "$W/base/build/bin/llama-mtmd-cli" -m "$MODEL" ${PLE:+--ple "$PLE"} --mmproj "$m" --image "$W/base/tools/mtmd/test-1.jpeg" -p "What is this?" -n 1 -c 8192 -t "$ONE" -ngl 0 \
            > "$f" 2>&1 < /dev/null || bad "step IMGZ: $x, $p, round $r: $(tail -n 1 "$f" | cut -c1-200)"
        unset OMP_PLACES OMP_PROC_BIND
        ms=$(sed -n 's/.*\(image slice encoded\|batch encoding done\) in \([0-9]*\) ms.*/\2/p' "$f" | head -n 1)
        log "$x, round $r, $p, $ONE threads: the encoder ${ms:-?} ms"; [ -n "$ms" ] || bad "step IMGZ: no time in the output"
    done; done; done
    for x in prof nextp; do
        f="$OUT/logs/imgz_$x.txt"
        GGML_FORK_PROF=1 LD_LIBRARY_PATH="$W/$x/build/bin" timeout 600 "$W/base/build/bin/llama-mtmd-cli" -m "$MODEL" ${PLE:+--ple "$PLE"} --mmproj "$m" --image "$W/base/tools/mtmd/test-1.jpeg" -p "What is this?" -n 1 -c 8192 -t "$ONE" -ngl 0 \
            > "$f" 2>&1 < /dev/null || bad "step IMGZ: the profile of $x"
        log "where the time goes with $([ $x = prof ] && echo base || echo next), encoder and model together:"; grep "FORK_PROF op" "$f" | head -n 14 | tr -s ' ' | cut -d' ' -f3- | tee -a "$T"
    done
}
step_IMG() {
    local r x ms m="$W/mmproj.gguf"
    log ""; log "== IMG. a picture (tools/mtmd/test-1.jpeg) through T-Qwen4's vision encoder on the processor: milliseconds"
    [ -s "$m" ] || timeout 900 curl -sfL -o "$m" "https://huggingface.co/TernaryNet/T-Qwen4-35B-A3B-GGUF/resolve/abeb088ec5102aa0118b80a5aa299d856f658d2e/mmproj-T-Qwen4-35B-A3B-BF16.gguf" || { bad "no file of the encoder"; rm -f "$m"; return; }
    for r in $(rounds 3); do for x in $(order "$r" base next); do
        late && return
        LD_LIBRARY_PATH="$W/$x/build/bin" timeout 600 "$W/base/build/bin/llama-mtmd-cli" -m "$MODEL" ${PLE:+--ple "$PLE"} --mmproj "$m" --image "$W/base/tools/mtmd/test-1.jpeg" -p "What is this?" -n 1 -c 8192 -t "$ONE" -ngl 0 \
            > "$OUT/logs/img_${x}_$r.txt" 2>&1 < /dev/null || bad "step IMG: $x, round $r: $(tail -n 1 "$OUT/logs/img_${x}_$r.txt" | cut -c1-200)"
        ms=$(sed -n 's/.*\(image slice encoded\|batch encoding done\) in \([0-9]*\) ms.*/\2/p' "$OUT/logs/img_${x}_$r.txt" | head -n 1)
        log "$x, round $r, $ONE threads: the encoder ${ms:-?} ms"; [ -n "$ms" ] || bad "step IMG: no time in the output"
    done; done
    GGML_FORK_PROF=1 LD_LIBRARY_PATH="$W/nextp/build/bin" timeout 600 "$W/base/build/bin/llama-mtmd-cli" -m "$MODEL" ${PLE:+--ple "$PLE"} --mmproj "$m" --image "$W/base/tools/mtmd/test-1.jpeg" -p "What is this?" -n 1 -c 8192 -t "$ONE" -ngl 0 \
        > "$OUT/logs/img_prof.txt" 2>&1 < /dev/null || bad "step IMG: the profile"
    log "where the time goes, encoder (the bf16 products and what belongs to them) and model together:"; grep "FORK_PROF op" "$OUT/logs/img_prof.txt" | head -n 24 | tr -s ' ' | cut -d' ' -f3- | tee -a "$T"
}
step_KL() {
    local x l b="$W/base/build/bin/llama-perplexity" f="$OUT/logs/kl_text.txt" k="$W/kl_base.bin"
    log ""; log "== KL. T-Qwen4, the probabilities of the next token of the merged queue against those of qwen4, ${CHUNKS:-8} times 255 tokens"
    (cd "$W/base" && cat docs/t-qwen4.md && head -c 14000 src/llama-graph.cpp && head -c 9000 conversion/bert.py && cat models/ggml-vocab-bert-bge.gguf.inp && head -c 9000 tools/server/README.md) > "$f"
    # shellcheck disable=SC2086
    set -- -m "$MODEL" ${PLE:+--ple "$PLE"} -ngl 0 -t "$ONE" -c 512 -b 512 --chunks "${CHUNKS:-8}"
    LD_LIBRARY_PATH="$W/base/build/bin" timeout 900 "$b" "$@" -ub 512 -f "$f" --save-all-logits "$k" > "$OUT/logs/kl_base.txt" 2>&1 < /dev/null || { bad "step KL: base: $(tail -n 1 "$OUT/logs/kl_base.txt" | cut -c1-200)"; rm -f "$k"; return; }
    for x in base next base_ub1; do
        l=""; case $x in *_ub1) l="-ub 1" ;; esac
        # shellcheck disable=SC2086
        LD_LIBRARY_PATH="$W/${x%%_*}/build/bin" timeout 900 "$b" "$@" -ub 512 $l --kl-divergence --kl-divergence-base "$k" > "$OUT/logs/kl_$x.txt" 2>&1 < /dev/null || bad "step KL: $x: $(tail -n 1 "$OUT/logs/kl_$x.txt" | cut -c1-200)"
        log "$x: $(grep -E '^(Mean|Median|99.0%|Maximum) +KLD|^Same top|^Mean ln' "$OUT/logs/kl_$x.txt" | tr -s ' ' | paste -sd'|')"
    done
    rm -f "$k"
}
step_SMP() {
    local r x l lib th="$ONE" f="$OUT/logs/answers.txt"
    log ""; log "== SMP. llama-server's answers of 256 tokens with T-Qwen4, -ngl ${NGL:-0}, $th threads: tokens a second"
    mkdir -p "$W/topk_lib" && cp -a "$W/topk/build/bin/"libllama-common.so* "$W/topk_lib/" || { bad "step SMP: no library"; return; }
    : > "$f"
    for r in $(rounds 3); do for x in $(order "$r" base topk base_bs); do
        late && return
        lib="$W/base/build/bin"; l=""; case $x in topk) lib="$W/topk_lib:$lib" ;; *_bs) l="-bs" ;; esac
        # shellcheck disable=SC2086
        LD_LIBRARY_PATH="$lib" timeout 900 python3 -B "$HERE/answers.py" "$W/base/build/bin/llama-server" 18093 3 256 -- -m "$MODEL" ${PLE:+--ple "$PLE"} -ngl "${NGL:-0}" -t "$th" -c 4096 $l | sed "s/^/$x $r /" >> "$f"
        [ "${PIPESTATUS[0]}" = 0 ] || bad "step SMP: $x, round $r: $(tail -n 1 "$f" | cut -c1-200)"
    done; done
    python3 - "$f" <<'PY' | tee -a "$T"
import collections, statistics as st, sys
v, t = collections.defaultdict(list), collections.defaultdict(set)
for l in open(sys.argv[1]):
    q = l.split()
    if len(q) == 6: v[q[0]].append(float(q[3])); t[q[0]].add(q[5])
for x in v:
    m = st.median(v[x]); b = st.median(v['base'])
    print('  %-8s middle %8.2f = %6.3f ms a token   / base %.4f   [%s]   %s' % (x, m, 1e3/m, m/b, ' '.join('%.2f' % a for a in v[x]), 'the same text' if t[x] == t['base'] else 'another text'))
PY
}
step_FEW() {
    local r x f="$OUT/logs/few.txt"
    log ""; log "== FEW. T-Qwen4, repacked, batches of a few tokens, $ONE threads: milliseconds a batch, and against one token"
    : > "$f"
    for r in $(rounds 3); do for x in $(order "$r" base next); do
        late && return
        LD_LIBRARY_PATH="$W/$x/build/bin" timeout 600 "$BENCH" -m "$MODEL" -ngl 0 -t "$ONE" ${PLE:+--ple "$PLE"} --repack 1 -p 1,2,3,4,6,8,12,16,24,32,48,64 -n 0 -ub 512 -r 12 -o csv 2> "$OUT/logs/last_FEW.err" < /dev/null |
            python3 -c 'import csv, sys
for r in csv.DictReader(sys.stdin): print(sys.argv[1], sys.argv[2], r["n_prompt"], int(r["avg_ns"])*1e-6)' "$x" "$r" >> "$f"
        [ "${PIPESTATUS[0]}" = 0 ] || bad "step FEW: $x, round $r: $(tail -n 1 "$OUT/logs/last_FEW.err" | cut -c1-200)"
    done; done
    python3 - "$f" <<'PY' | tee -a "$T"
import collections, statistics as st, sys
v = collections.defaultdict(list)
for l in open(sys.argv[1]):
    x, r, n, t = l.split(); v[x, int(n)].append(float(t))
for x in ('base', 'next'):
    n = sorted(k for y, k in v if y == x)
    if n: print('  %-5s' % x, '  '.join('%d: %.1f (%.2f)' % (k, st.median(v[x, k]), st.median(v[x, k])/st.median(v[x, n[0]])) for k in n))
PY
}
# answers_with_drafts <step> <file, or - for ordinary questions>: four forms in turns
answers_with_drafts() {
    local r x l f="$OUT/logs/$1.txt"
    : > "$f"
    for r in $(rounds 2); do for x in $(order "$r" none mtp ngram both); do
        late && return
        case $x in
            none) l="" ;;
            mtp) l="--spec-type draft-mtp --spec-draft-n-max 1" ;;
            ngram) l="--spec-type ngram-simple --spec-draft-n-max 32 --spec-ngram-simple-size-n 8 --spec-ngram-simple-size-m 32" ;;
            both) l="--spec-type draft-mtp,ngram-simple --spec-draft-n-max 1 --spec-ngram-simple-size-n 8 --spec-ngram-simple-size-m 32" ;;
        esac
        # shellcheck disable=SC2086
        LD_LIBRARY_PATH="$W/next/build/bin" timeout 1200 python3 -B "$HERE/edit.py" "$W/base/build/bin/llama-server" 18094 "$2" 1 -- -m "$MODEL" ${PLE:+--ple "$PLE"} -ngl 0 -t "$ONE" -c 8192 $l | sed "s/^/$x $r /" | tee -a "$f"
        [ "${PIPESTATUS[0]}" = 0 ] || bad "step $1: $x, round $r: $(tail -n 1 "$f" | cut -c1-200)"
    done; done
    log "form, round, prompt, answer (tokens a second), tokens, drafted, accepted, right lines or the question:"; sed 's/^/  /' "$f" >> "$T"
}
step_COPY() {
    log ""; log "== COPY. a file with one name changed, T-Qwen4 by llama-server on the processor, $ONE threads, with every pull request of the queue: tokens a second of the answer"
    answers_with_drafts COPY "$HERE/session.py"
}
step_ORD() {
    log ""; log "== ORD. ordinary answers, T-Qwen4 by llama-server on the processor, $ONE threads, with every pull request of the queue: tokens a second of the answer"
    answers_with_drafts ORD -
}
step_LC() {
    local r x d
    log ""; log "== LC. T-Qwen4, repacked, a prompt of 512 tokens and 32 generated ones behind a long context: tokens a second"
    LONGEST=900
    for d in ${DEPTHS:-4096 16384}; do
        for r in $(rounds 2); do for x in $(order "$r" base fa all); do turn "LC$d" "$r" "$x" "$ONE" "$MODEL" ${PLE:+--ple "$PLE"} --repack 1 -p 512 -n 32 -d "$d" -ub 512 -r 1 --no-warmup; done; done
        log "behind $d tokens"; table "LC$d" base fa all
    done
    LONGEST=280
}
step_OLD() {
    local r x th
    log ""; log "== OLD. T-Qwen4, repacked, on a processor without AVX2: tokens a second"
    grep -m1 -q -w avx2 /proc/cpuinfo && log "(this processor has AVX2: base takes its kernels)"
    LONGEST=600
    for x in base old; do turn OLDs 0 "$x" "$CORES" "$MODEL" ${PLE:+--ple "$PLE"} --repack 1 -p 16 -n 4 -ub 512 -r 1 --no-warmup; done
    table OLDs base old
    for r in $(rounds 3); do turn OLD "$r" old "$TWO" "$MODEL" ${PLE:+--ple "$PLE"} --repack 1 -p 512 -n 64 -ub 512 -r 1; done
    table OLD old
    for x in "-p 512 -n 0" "-p 0 -n 32"; do
        # shellcheck disable=SC2086
        GGML_FORK_PROF=1 LD_LIBRARY_PATH="$W/oldp/build/bin" timeout 600 "$BENCH" -m "$MODEL" -ngl 0 -t "$CORES" ${PLE:+--ple "$PLE"} --repack 1 $x -ub 512 -r 1 -o csv 2> "$OUT/logs/old_${x// /_}.txt" > /dev/null < /dev/null || bad "step OLD, profile with $x"
        log "where the time goes, $x:"; grep "FORK_PROF op" "$OUT/logs/old_${x// /_}.txt" | head -n 16 | tr -s ' ' | cut -d' ' -f3- | tee -a "$T"
    done
}
step_Z() {
    local th r f l=$W/dz/build/bin
    log ""; log "== Z. T-Qwen4, repacked, a prompt of 512 tokens: where the time of GATED_DELTA_NET goes in the model"
    zrun() {  # <threads> <repetitions> <file> <environment ...>
        local t=$1 n=$2 o=$3; shift 3
        env "$@" GDN_AHEAD=0 GOMP_SPINCOUNT=300000 LD_LIBRARY_PATH="$l" timeout 280 "$BENCH" -m "$MODEL" -ngl 0 -t "$t" ${PLE:+--ple "$PLE"} --repack 1 -p 512 -n 0 -ub 512 -r "$n" -o csv 2> "$o" > /dev/null < /dev/null || bad "step Z, $t threads"
    }
    # denormal numbers as they are and taken as zero, in turn
    for r in $(rounds 3); do for f in $(order "$r" 0 1); do
        late && continue
        zrun "$ONE" 2 "$OUT/logs/ftz.$f.$r.txt" GGML_FORK_PROF=1 GDN_FTZ="$f"
        log "$ONE threads, denormal numbers $([ "$f" = 1 ] && echo "taken as zero" || echo "as they are  "): $(grep "op GATED_DELTA_NET" "$OUT/logs/ftz.$f.$r.txt" | tr -s ' ' | cut -d' ' -f3-)"
    done; done
    zrun "$ONE" 1 "$OUT/logs/denormal.txt" GDN_COUNT=1
    # a line a thread, and the time of every piece of every node, computed twice, one time straight after the other
    for th in $(echo "$TWO" | tr ',' ' '); do for f in 0 1; do
        late && continue
        zrun "$th" 1 "$OUT/logs/pieces.$th.$f.txt" GDN_TIME=1 GDN_TWICE=1 GDN_FTZ="$f"
        grep -q "^GDN_TIME" "$OUT/logs/pieces.$th.$f.txt" || bad "step Z: no clocks in this build"
    done; done
    python3 "$HERE/pieces.py" "$OUT/logs" | tee -a "$T"
}
step_F() {
    local r x k names b=$W/f1/build/bin
    log ""; log "== F. one column of float weights"
    log "test-mul-mat-float: $(timeout 600 "$b/test-mul-mat-float" 2> /dev/null | tail -n 1)"
    column_table f0 f1 fx_r4 fx_a512 fx_a512n || return
    log ""; log "T-Qwen4, repacked, a prompt of 512 tokens and 64 generated ones: tokens a second"
    names="f0 f1 fx_a512n"
    # shellcheck disable=SC2086
    for r in $(rounds 8); do for x in $(order "$r" $names); do turn F "$r" "$x" "$TWO" "$MODEL" ${PLE:+--ple "$PLE"} --repack 1 -p 512 -n 64 -ub 512 -r 1; done; done
    # shellcheck disable=SC2086
    table F $names
    [ -z "$FAKE_BENCH" ] || return 0
    g++ -std=c++17 -O2 -Wno-deprecated-declarations -I"$W/f1/include" -I"$W/f1/ggml/include" -I"$W/f1/common" -I"$W/f1/vendor" "$HERE/rollback.cpp" -o "$W/rollback_f" -L"$b" -Wl,-rpath,"$b" -lllama-common -lllama -lggml -lggml-base 2> "$OUT/logs/rollback_build.log" ||
        { bad "rollback.cpp: $(grep -m 1 error "$OUT/logs/rollback_build.log" | cut -c1-200)"; return; }
    for k in f0 f1; do
        late && continue
        log "tokens one at a time and several, $k"
        LD_LIBRARY_PATH="$W/$k/build/bin" timeout 900 "$W/rollback_f" -m "$MODEL" ${PLE:+--ple "$PLE"} -ngl 0 -t "$ONE" -tb "$ONE" -f "$HERE/text.txt" -o none 2> "$OUT/logs/rollback_$k.log" < /dev/null | tee -a "$T"
        [ "${PIPESTATUS[0]}" = 0 ] || bad "removed tokens leave a trace with $k, or: $(tail -n 1 "$OUT/logs/rollback_$k.log" | cut -c1-200)"
    done
}
step_J() {
    local r x
    [ -n "$MODEL_N" ] || { log "no MODEL_N: step J left out"; return; }
    log ""; log "== J. T-NemoChonk-Nano, repacked, a prompt of 512 tokens and 64 generated ones, GATED_DELTA_NET: tokens a second"
    for r in $(rounds 6); do for x in $(order "$r" n0 nc); do turn J "$r" "$x" "$TWO" "$MODEL_N" --repack 1 -p 512 -n 64 -ub 512 -r 1; done; done
    table J n0 nc
}
step_O() {
    local r x
    log ""; log "== O. Qwen3-4B in Q8_0, a model without GATED_DELTA_NET, 64 generated tokens: tokens a second"
    for r in $(rounds 8); do for x in $(order "$r" d0 dc); do turn O "$r" "$x" "$TWO" "$MODEL_8" --repack 0 -p 0 -n 64 -r 1; done; done
    table O d0 dc
}
step_S() {
    local b=$W/dc/build/bin
    log ""; log "== S. GATED_DELTA_NET by itself (delta.cpp)"
    g++ -std=c++17 -O2 -I"$W/dc/ggml/include" "$HERE/delta.cpp" -o "$W/delta" -L"$b" -lggml -lggml-cpu -lggml-base 2> "$OUT/logs/delta.log" || { bad "delta.cpp: $(grep -m 1 error "$OUT/logs/delta.log" | cut -c1-200)"; return; }
    log "bound to processors $CPUS_HERE"; LD_LIBRARY_PATH=$b GOMP_SPINCOUNT=300000 timeout 200 taskset -c "$CPUS_HERE" "$W/delta" "1,$ONE" 2>&1 | tee -a "$T"
    log "the same with huge pages"; LD_LIBRARY_PATH=$b GOMP_SPINCOUNT=300000 GLIBC_TUNABLES=glibc.malloc.hugetlb=1 timeout 200 taskset -c "$CPUS_HERE" "$W/delta" "1,$ONE" 2>&1 | tee -a "$T"
    [ "$CORES" = "$ONE" ] || { log "not bound"; LD_LIBRARY_PATH=$b GOMP_SPINCOUNT=300000 timeout 200 "$W/delta" "$CORES" 2>&1 | tee -a "$T"; }
}
step_T() {
    local r x a b th
    th=$( { echo "$ONE"; seq $((ONE + 4)) 4 "$CORES"; echo "$CORES"; echo "$NP"; } | awk -v n="$NP" '$1 <= n' | sort -un | paste -sd,)
    log ""; log "== T. T-Qwen4, repacked, a prompt of 512 tokens and 64 generated ones, $th threads that wait awake: tokens a second"
    for r in $(rounds 3); do for x in $(order "$r" base_spin all_spin); do turn T "$r" "$x" "$th" "$MODEL" ${PLE:+--ple "$PLE"} --repack 1 -p 512 -n 64 -ub 512 -r 1; done; done
    table T base_spin all_spin
    log "beside two busy programs"
    : > "$OUT/logs/turns_T2.txt"
    sh -c 'while :; do :; done' & a=$!; sh -c 'while :; do :; done' & b=$!
    for r in $(rounds 3); do for x in $(order "$r" base_spin all_spin); do turn T2 "$r" "$x" "$th" "$MODEL" ${PLE:+--ple "$PLE"} --repack 1 -p 512 -n 64 -ub 512 -r 1; done; done
    kill $a $b; wait $a $b 2> /dev/null
    table T2 base_spin all_spin
}
step_N() {
    local x r b n
    log ""; log "== N. the number of threads that llama-bench chooses by itself, and T-Qwen4, repacked, with it (a prompt of 512 tokens, 64 generated ones)"
    for x in base thr; do log "$x: $("$W/$x/build/bin/llama-bench" --help 2>&1 | grep -E 'threads <n>' | tr -s ' ')"; done
    for r in $(rounds 3); do for x in $(order "$r" base thr); do
        b=$W/$x/build/bin/llama-bench; [ -z "$FAKE_BENCH" ] || b=$FAKE_BENCH
        n=$("$W/$x/build/bin/llama-bench" --help 2>&1 | sed -n 's/.*threads <n>.*default: \([0-9]*\).*/\1/p')
        late || LD_LIBRARY_PATH="$W/$x/build/bin" timeout 280 "$b" -m "$MODEL" -ngl 0 -t "${n:-1}" ${PLE:+--ple "$PLE"} --repack 1 -p 512 -n 64 -ub 512 -r 1 -o csv 2> "$OUT/logs/last_N.err" < /dev/null | python3 -c 'import csv, sys
for r in csv.DictReader(sys.stdin): print("%-5s round %s, %s threads, %s: %s" % (sys.argv[1], sys.argv[2], r["n_threads"], "prompt" if int(r["n_prompt"]) else "token", r["avg_ts"]))' "$x" "$r" | tee -a "$T"
    done; done
}
step_H() {
    log ""; log "== H. T-Qwen4, repacked, a prompt of 512 tokens: the time of each operation"
    profile "prompt_large_cores_${ONE}_threads" allp "GGML_BARRIER=0 taskset -c $CPUS_HERE" -t "$ONE" -p 512 -n 0 -ub 512
    [ "$CORES" = "$ONE" ] || profile "prompt_all_cores_${CORES}_threads" allp GGML_BARRIER=0 -t "$CORES" -p 512 -n 0 -ub 512
    [ "$NP" = "$CORES" ] || profile "prompt_all_${NP}_threads" allp GGML_BARRIER=0 -t "$NP" -p 512 -n 0 -ub 512
}
step_L() {
    log ""; log "== L. T-Qwen4, repacked, 48 generated tokens, $ONE threads, requests at other distances: tokens a second"
    local names="far far_off far_both far_4k far_8k far_huge far_bound" r x
    # shellcheck disable=SC2086
    for r in $(rounds 5); do for x in $(order "$r" $names); do turn L "$r" "$x" "$ONE" "$MODEL" ${PLE:+--ple "$PLE"} --repack 1 -p 0 -n 48 -r 1; done; done
    # shellcheck disable=SC2086
    table L $names
}
step_U() {
    log ""; log "== U. T-Qwen4, repacked, a prompt of 2048 tokens taken so many at a time: tokens a second"
    local th=$CORES r x u; [ "$LARGE" -gt 0 ] && th=$LARGE,$CORES
    for r in $(rounds 4); do
        u=512,128,256,1024; [ $((r % 2)) = 1 ] && u=1024,256,128,512
        for x in $(order "$r" base next); do turn U "$r" "$x" "$th" "$MODEL" ${PLE:+--ple "$PLE"} --repack 1 -p 2048 -n 0 -b 2048 -ub $u -r 1; done
    done
    table U next_ub512 next_ub128 next_ub256 next_ub1024 base_ub512 base_ub128 base_ub256 base_ub1024
}
for s in $STEPS; do
    late && break
    : > "$OUT/logs/turns_$s.txt"
    case $s in
        K|B|C|D|P|L|U|G|H|W|X|V|T|N|Y|E|I|F|Z|R|R2|R3|OLD|OLD2|LC|NEXT|IMG|IMGZ|KL|SMP|FEW|COPY|ORD) if [ -n "$MODEL" ]; then step_$s; else log "no MODEL: step $s left out"; fi ;;
        Q|J|O) step_$s ;;
        M|S|A|MIX) step_$s ;;
        *) bad "no step $s" ;;
    esac
    log "-- step $s ended $(date -u +%T); $(uptime | sed 's/.*load/load/')"
done
finish
