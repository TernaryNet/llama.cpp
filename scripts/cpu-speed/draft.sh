#!/bin/bash
# draft.sh: answers of T-Qwen4 with its own draft head on a processor: how fast, how many drafts are accepted, in six kinds of text; the draft head with the whole output matrix, and with its first part alone where the text allows it
#   Needs: git, cmake, g++, python3. No graphics card.
#   Run:   MODEL=<T-Qwen4 ...-00001-of-00002.gguf> PLE=<...-00002-of-00002.gguf> WORK=<a directory for the tree> bash scripts/cpu-speed/draft.sh     about 50 minutes, alone on the machine; after 80 minutes it starts nothing new
#   Keeps: cpu_draft.txt (the report; its last line starts with "cpu_draft: done") and draft/ (every answer, the server's logs) in the directory where it is started
#   env: THREADS (one a core), NPREDICT (256), RUNS (below), PORT (18090), COMMIT, REPO, CMAKE_MORE, SERVER=<llama-server that is built already>, QUICK=1 (two prompts, 32 tokens)
# One program, qwen4-short-draft-head; the environment decides which head the drafts take (LLAMA_SPEC_MTP_SHORT_HEAD).
# A run is <head>:<tokens drafted at a time>[:<more>]: none, whole, short, auto (what the program chooses); "p75" drafts only while the head gives a token .75 or more, "t7" samples with a temperature of .7,
# "gap" asks for the two best tokens of every place, to see where an answer with drafts first differs from the one without
set -u
REPO=${REPO:-https://github.com/TernaryNet/llama.cpp}
COMMIT=${COMMIT:-8fdeea74959e9cd4b52fb6a19863a6d267563e1d}
MODEL=${MODEL:?the first file of T-Qwen4} PLE=${PLE:?the second file of T-Qwen4}
RUNS=${RUNS:-"none:0 whole:2 auto:2 auto:2 whole:2 whole:2 auto:2 auto:1 whole:1 whole:3 auto:3 auto:4:p75 whole:4:p75 short:2 none:0:gap whole:2:gap"}
NPREDICT=${NPREDICT:-256} PORT=${PORT:-18090} QUICK=${QUICK:-0} SERVER=${SERVER:-}
OUT=$PWD T=$PWD/cpu_draft.txt
mkdir -p "$OUT/draft"; : > "$T"
log() { echo "$*" | tee -a "$T"; }
N_BAD=0
bad() { N_BAD=$((N_BAD + 1)); log "!! $*"; }
finish() { log "cpu_draft: done $(date -u +%FT%TZ), $((SECONDS/60)) minutes, $N_BAD failed checks"; [ $N_BAD = 0 ] && exit 0; exit 1; }
pid=""
stop() { [ -n "$pid" ] && kill "$pid" 2> /dev/null && wait "$pid" 2> /dev/null; pid=""; }
trap stop EXIT
W=${WORK:?a directory for the tree}; mkdir -p "$W"; W=$(cd "$W" && pwd)
for f in "$MODEL" "$PLE"; do [ -r "$f" ] || { bad "$f is not readable"; finish; }; done
NP=${NP:-$(nproc)}
# one thread for each core that this process may use, the large ones where there are two kinds
CORES=$(CPU_CORE=${CPU_CORE:-/sys/devices/cpu_core/cpus} python3 -c 'import os, subprocess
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
print(len({core[c] for c in (mine & large or mine)}) or 1)')
[ "$CORES" -gt "$NP" ] && CORES=$NP
THREADS=${THREADS:-$CORES}
[ "$QUICK" = 1 ] && NPREDICT=32
log "== cpu_draft $(date -u +%FT%TZ): $(lscpu | sed -n 's/^Model name: *//p' | head -n 1), $THREADS threads of $NP; $NPREDICT tokens an answer; ${COMMIT:0:9}"
lscpu | grep -E 'L2|L3' | tr -s ' ' | tee -a "$T"; uptime | tee -a "$T"
if [ -z "$SERVER" ]; then
    # (a tree for each commit: WORK may hold those of earlier runs)
    D=$W/draft_${COMMIT:0:9}
    [ -d "$W/repo" ] || git init -q "$W/repo"
    [ -e "$D/CMakeLists.txt" ] || { git -C "$W/repo" fetch -q --depth 1 "$REPO" "$COMMIT" && git -C "$W/repo" worktree add -q --detach "$D" "$COMMIT"; } 2> "$OUT/draft/tree.log" || { bad "no tree: $(tail -n 1 "$OUT/draft/tree.log")"; finish; }
    # shellcheck disable=SC2086
    { cmake -S "$D" -B "$D/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF ${CMAKE_MORE:-} && cmake --build "$D/build" -j "$NP" --target llama-server; } > "$OUT/draft/build.log" 2>&1 ||
        { bad "build: $(grep -m 1 'error' "$OUT/draft/build.log" | cut -c1-200)"; finish; }
    SERVER=$D/build/bin/llama-server
    log "built $(git -C "$D" rev-parse --short=9 HEAD) $(date -u +%T)"
    [ "$(git -C "$D" rev-parse HEAD)" = "$COMMIT" ] || { bad "the tree is not that of ${COMMIT:0:9}"; finish; }
fi
cat > "$OUT/draft/ask.py" <<'PY'
import json, sys, urllib.request
port, n, out, temp, quick, gap = sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4]), sys.argv[5], sys.argv[6] == 'gap'
P = [
    ('English', 'Explain in simple words why the sky is blue and why sunsets are red.'),
    ('English', 'Summarise the causes of the French Revolution in five bullet points.'),
    ('English', 'Tell a short story about a lighthouse keeper who finds a letter in a bottle.'),
    ('code', 'Write a Python function that merges two sorted lists without using sort(), and explain its running time.'),
    ('code', 'Write a C function that counts the set bits of a 64-bit integer in two different ways.'),
    ('code', 'Write a SQL query that lists the five customers with the highest total of paid invoices in 2025, and say which index helps.'),
    ('Chinese', '请用简单的语言解释为什么天空是蓝色的，为什么日落是红色的。'),
    ('Chinese', '请用五个要点总结法国大革命的原因。'),
    ('Chinese', '写一个短篇故事：一位灯塔看守人在瓶子里发现了一封信。'),
    ('Russian', 'Объясни простыми словами, почему небо голубое, а закат красный.'),
    ('Russian', 'Назови причины Французской революции в пяти коротких пунктах.'),
    ('Russian', 'Напиши короткий рассказ о смотрителе маяка, который нашёл письмо в бутылке.'),
    ('Arabic', 'اشرح بكلمات بسيطة لماذا السماء زرقاء ولماذا يكون الغروب أحمر.'),
    ('Arabic', 'لخص أسباب الثورة الفرنسية في خمس نقاط قصيرة.'),
    ('Arabic', 'اكتب قصة قصيرة عن حارس منارة يجد رسالة في زجاجة.'),
    ('mixed', '请用中文介绍 Linus Torvalds、Linux 和 Git 的历史，并给出三条常用的 git 命令。'),
    ('mixed', '请用中文解释 HTTP 状态码 404 和 500 的区别，并写一段 JavaScript 的 fetch 代码来处理它们。'),
    ('mixed', '请用中文说明 Python 的 list 和 tuple 有什么不同，每一点都给出一行代码。'),
]
if quick == '1': P = P[2:9:6]
if quick == 'mixed': P = [p for p in P if p[0] == 'mixed']
res = []
for kind, p in P:
    body = {'messages': [{'role': 'user', 'content': p}], 'temperature': temp, 'top_k': 1 if temp == 0 else 40, 'seed': 1, 'max_tokens': n, 'stream': False, 'cache_prompt': False, 'chat_template_kwargs': {'enable_thinking': False}}
    if gap: body.update(logprobs=True, top_logprobs=2)
    r = urllib.request.Request('http://127.0.0.1:%s/v1/chat/completions' % port, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    a = json.load(urllib.request.urlopen(r, timeout=1800))
    m, t = a['choices'][0]['message'], a['timings']
    res.append({'kind': kind, 'text': (m.get('reasoning_content') or '') + '\n' + (m.get('content') or ''), 'n': t['predicted_n'], 'ms': t['predicted_ms'], 'draft': t.get('draft_n', 0), 'acc': t.get('draft_n_accepted', 0),
                'top': [[c.get('id'), [[x.get('id'), x.get('token'), x.get('logprob')] for x in c.get('top_logprobs', [])]] for c in ((a['choices'][0].get('logprobs') or {}).get('content') or [])]})
json.dump(res, open(out, 'w'), ensure_ascii=False)
PY
cat > "$OUT/draft/show.py" <<'PY'
# show.py <directory> <runs>: tokens a second, accepted drafts and equal answers by kind of text; then short over whole
import json, os, sys
d, runs = sys.argv[1], sys.argv[2:]
v = {}
for i, r in enumerate(runs):
    f = '%s/run%02d.json' % (d, i)
    if os.path.exists(f): v[i] = json.load(open(f))
if not v: sys.exit(1)
kinds = list(dict.fromkeys(x['kind'] for x in next(iter(v.values()))))
def speed(a): return sum(x['n'] for x in a)*1000.0/sum(x['ms'] for x in a)
def cell(i, k):
    a = [x for x in v[i] if k in (x['kind'], 'all')] if k != 'all' else v[i]
    n = sum(x['draft'] for x in a)
    return '%6.2f %4s' % (speed(a), '%.0f%%' % (100.0*sum(x['acc'] for x in a)/n) if n else '-')
print('%-16s' % 'run' + ''.join('%14s' % k for k in ['all'] + kinds) + '   equal answers: to run 0 | to the first run of the other head')
for i in v:
    head, rest = runs[i].split(':', 1)
    ref = next((j for j in v if runs[j].split(':', 1)[1] == rest and runs[j].split(':')[0] in ('whole', 'short') and runs[j].split(':')[0] != head), None)
    same = lambda j: '%d of %d' % (sum(x['text'] == y['text'] for x, y in zip(v[i], v[j])), len(v[i])) if j is not None else '-'
    print('%-16s' % runs[i] + ''.join('%14s' % cell(i, k) for k in ['all'] + kinds) + '   %s | %s' % (same(0) if 0 in v else '-', same(ref)))
print('\ntokens a second over the whole head of the run beside it')
for i in v:
    head, rest = runs[i].split(':', 1)
    if head not in ('auto', 'short') or rest.endswith('gap'): continue
    j = next((j for j in (i - 1, i + 1) if j in v and runs[j] == 'whole:' + rest), None)
    if j is None: j = next((j for j in reversed(list(v)) if runs[j] == 'whole:' + rest), None)
    if j is not None: print('%-16s' % runs[i] + ''.join('%14.3f' % (speed([x for x in v[i] if k in ('all', x['kind'])])/speed([x for x in v[j] if k in ('all', x['kind'])])) for k in ['all'] + kinds))
print('\nall runs of auto together over all runs of whole')
for rest in dict.fromkeys(r.split(':', 1)[1] for r in runs):
    s = [x for i in v if runs[i] == 'auto:' + rest for x in v[i]]; w = [x for i in v if runs[i] == 'whole:' + rest for x in v[i]]
    if s and w: print('%-16s' % rest + ''.join('%14.3f' % (speed([x for x in s if k in ('all', x['kind'])])/speed([x for x in w if k in ('all', x['kind'])])) for k in ['all'] + kinds))
g = [i for i in v if runs[i].endswith('gap')]
if len(g) == 2:
    print('\nwhere the answer of %s first differs from that of %s, and the distance of the two best logits there in each' % (runs[g[1]], runs[g[0]]))
    for n, (x, y) in enumerate(zip(v[g[0]], v[g[1]])):
        p, q = x['top'], y['top']
        k = next((k for k in range(min(len(p), len(q))) if p[k][0] != q[k][0]), None)
        if k is None: print('  prompt %2d %-8s the same %d tokens' % (n, x['kind'], min(len(p), len(q)))); continue
        d = [z[k][1][0][2] - z[k][1][1][2] if len(z[k][1]) > 1 else float('nan') for z in (p, q)]
        print('  prompt %2d %-8s token %3d  %.4f | %.4f   %r %r | %r %r' % (n, x['kind'], k, d[0], d[1], *(t[1] for z in (p, q) for t in z[k][1][:2])))
print('\nthe first words of each kind, run 0, and the share of letters outside ASCII')
for k in kinds:
    x = next(x for x in v[min(v)] if x['kind'] == k)['text'].strip()
    print('  %-8s %3.0f%%  %s' % (k, 100.0*sum(ord(c) > 127 for c in x)/max(1, sum(not c.isspace() for c in x)), x[:70].replace('\n', ' ')))
PY
# <file without its ending> <run> <verbosity of the server> <which prompts: 0 all, 1 two, mixed> <tokens an answer>
run_one() {
    local f=$1 r=$2 head n more spec="" temp=0 ok=0
    IFS=: read -r head n more <<< "$r"
    [ "$n" -gt 0 ] && spec="--spec-type draft-mtp --spec-draft-n-max $n"
    case "${more:-}" in p*) spec="$spec --spec-draft-p-min 0.${more#p}" ;; t*) temp=0.${more#t} ;; esac
    unset LLAMA_SPEC_MTP_SHORT_HEAD
    case $head in short) export LLAMA_SPEC_MTP_SHORT_HEAD=1 ;; whole) export LLAMA_SPEC_MTP_SHORT_HEAD=0 ;; esac
    # shellcheck disable=SC2086
    "$SERVER" -m "$MODEL" --ple "$PLE" -ngl 0 -t "$THREADS" -tb "$THREADS" -c 4096 -np 1 --jinja -lv "$3" --host 127.0.0.1 --port "$PORT" $spec > "$f.log" 2>&1 &
    pid=$!
    for _ in $(seq 1 600); do
        kill -0 "$pid" 2> /dev/null || break
        if python3 -c "import sys, urllib.request; sys.exit(urllib.request.urlopen('http://127.0.0.1:$PORT/health', timeout=5).status != 200)" 2> /dev/null; then ok=1; break; fi
        sleep 1
    done
    if [ $ok = 0 ]; then bad "run $r: the server does not answer: $(grep -i -E 'error|fail|invalid' "$f.log" | tail -n 1 | cut -c1-200)"; stop; return; fi
    UP=$(wc -l < "$f.log")
    python3 "$OUT/draft/ask.py" "$PORT" "$5" "$f.json" $temp "$4" "${more:-no}" 2> "$f.err" || bad "run $r: $(tail -n 1 "$f.err" | cut -c1-200)"
    [ "$n" = 0 ] || [ ! -s "$f.json" ] || python3 -c "import json, sys; sys.exit(sum(x['draft'] for x in json.load(open('$f.json'))) == 0)" || bad "run $r: nothing was drafted"
    stop
    echo "$r: $(date -u +%T)" >> "$OUT/draft/times.txt"
}
i=-1
for r in $RUNS; do
    i=$((i + 1))
    [ $SECONDS -lt 4800 ] || { bad "80 minutes are over: run $r and the rest are left out"; break; }
    run_one "$OUT/draft/run$(printf %02d $i)" "$r" 4 "$QUICK" "$NPREDICT"
done
log ""
# shellcheck disable=SC2086
python3 "$OUT/draft/show.py" "$OUT/draft" $RUNS | tee -a "$T"
[ "${PIPESTATUS[0]}" = 0 ] || bad "no table"
log ""; log "compute buffers of each run, those of the draft context in the middle"
for f in "$OUT"/draft/run*.log; do echo "$(basename "$f" .log) $(grep -E 'sched_reserve: .*compute buffer size' "$f" | sed 's/.*= *//' | tr '\n' ' ')"; done | paste -d' ' - <(echo "$RUNS" | tr ' ' '\n') | tee -a "$T"
# with everything in the server's log: does a change of the head in the middle of an answer allocate memory
run_one "$OUT/draft/all_log" auto:2 5 mixed 96
log "auto:2, the mixed prompts: graphs planned again after the start: $(tail -n +"${UP:-1}" "$OUT/draft/all_log.log" | grep -c 'failed to allocate graph, reserving\|reallocating buffers automatically'), buffers allocated again: $(tail -n +"${UP:-1}" "$OUT/draft/all_log.log" | grep -c 'reallocating .* buffer from size')"
finish
