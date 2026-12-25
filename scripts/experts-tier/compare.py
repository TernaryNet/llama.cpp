#!/usr/bin/env python3
"""compare.py DRIVE WORK MODEL RUN RAM:MIB [RAM:MIB ...] [--answers N] [--sets NAME[,NAME...]]

The switches of ggml/src/ggml-cpu/experts-tier.h against each other, each set of them in a run of its own.

  DRIVE        scripts/speed-tests/drive.py of the branch speed-tests, which starts the server, holds the memory that the PC is
               not to have, asks the questions and prints one line of JSON for each answer
  WORK, MODEL  as drive.py takes them: the server is started in WORK/page/MODEL
  RUN          a llama-server command of a build of this branch, without a variable of the tier
  RAM:MIB      the memory that the PC is to have, in GB, and how much of it the experts get, for example 32:21000 64:52000;
               0:0 is all the memory there is, with all experts in it
  --answers N  questions of a run (default 4); the first two fill the memory and do not count for the mean
  --sets       only these, in this order; the same one twice shows how far two equal runs differ

Results: WORK/out_page/experts_tier.jsonl, the server's logs beside it, and a table at the end. A run with 32 GB takes about five
minutes with T-DeepSeek-V4.1-Flash. Python's standard library only."""

import json
import os
import shutil
import subprocess
import sys
import time

SWITCHES = ("ORDER", "EARLY", "PROMPT", "IO", "SHARE", "QUESTION", "PACK")
SETS = {
    # everything off, as in the first form of the experiment
    "before": (0, 0, 0, 8, 0, 0, 0),
    # all parts of a missing expert are asked for at once
    "early": (0, 1, 0, 8, 0, 0, 0),
    # one order of last use instead of a fixed share of the memory for each size of expert
    "order": (1, 1, 0, 8, 0, 0, 0),
    # a long prompt computes while the rest is read
    "prompt": (1, 1, 1, 8, 0, 0, 0),
    # the same with twice as many threads that read
    "readers": (1, 1, 1, 16, 0, 0, 0),
    # "prompt", and the threads take the work piece by piece as it comes
    "share": (1, 1, 1, 8, 1, 0, 0),
    # and the experts of a question's last tokens stay for the answer
    "question": (1, 1, 1, 8, 1, 16, 0),
    # and rows are packed four at a time: everything on
    "pack": (1, 1, 1, 8, 1, 16, 1),
    # the first one again: how far do two equal runs differ?
    "again": (0, 0, 0, 8, 0, 0, 0),
}
IN_RAM = ("early", "before")


def variables(name, mib):
    values = dict(zip(SWITCHES, SETS[name]))
    if mib == 0:
        return f"GGML_EXPERTS_TIER_EARLY={values['EARLY']}"
    return " ".join([f"GGML_EXPERTS_TIER_MIB={mib}"] + [f"GGML_EXPERTS_TIER_{k}={v}" for k, v in values.items()])


def run(drive, work, model, command, ram, answers, log):
    """One run of drive.py: its lines go to the terminal as they come; returns the ones with figures."""
    rows = []
    args = [sys.executable, drive, work, model, command, "--ram", str(ram), "--answers", str(answers)]
    started = time.time()
    with subprocess.Popen(args, stdout=subprocess.PIPE, text=True) as p:
        for line in p.stdout:
            print("  " + line.rstrip(), flush=True)
            if line.startswith("{"):
                rows.append(json.loads(line))
    server_log = os.path.join(work, "out_page", f"drive_{ram}_0.log")
    # not the log of an earlier run, if the server did not start
    if os.path.exists(server_log) and os.path.getmtime(server_log) >= started - 1:
        shutil.copyfile(server_log, log)
    elif os.path.exists(log):
        os.remove(log)
    return rows


def used(log):
    """Whether the server of this log kept experts on the drive: it does not without packed weights or without a mapped file."""
    if not os.path.exists(log):
        return False
    with open(log, encoding="utf-8", errors="replace") as f:
        return "experts tier: memory taken" in f.read()


def table(title, runs):
    print(f"\n{title}")
    print(f"{'set':10s} {'answers, tokens a second':34s} {'mean':>6s} {'prompt':>7s} {'GB read':>8s}  texts")
    first = None
    for name, rows, active in runs:
        answers = [r for r in rows if "answer" in r]
        prompt = next((r for r in rows if "prompt" in r), {})
        late = [r["tps"] for r in answers if r["answer"] > 2]
        texts = [r["text"] for r in answers]
        first = first or texts
        other = [str(i + 1) for i, (a, b) in enumerate(zip(first, texts)) if a != b]
        note = f"other text in {', '.join(other)}" if other else "the same" if texts else "NO ANSWER"
        if not active:
            note += "; THE SWITCHES DID NOTHING: no expert was kept on the drive (--no-host, a mapped file?)"
        print(
            f"{name:10s} {' '.join(format(r['tps'], '.2f') for r in answers):34s} "
            f"{len(late) / sum(1 / x for x in late) if late else 0:6.2f} {prompt.get('tps', 0):7.1f} "
            f"{sum(r['read_gb'] for r in answers):8.1f}  {note}",
            flush=True,
        )


def option(name, default):
    if name not in sys.argv:
        return default
    i = sys.argv.index(name)
    value = sys.argv[i + 1]
    del sys.argv[i : i + 2]
    return value


def main():
    answers = int(option("--answers", "4"))
    wanted = option("--sets", ",".join(SETS)).split(",")
    if len(sys.argv) < 6 or any(name not in SETS for name in wanted):
        sys.exit(__doc__)
    drive, work, model, command = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), sys.argv[3], sys.argv[4]
    results = os.path.join(work, "out_page")
    os.makedirs(results, exist_ok=True)
    tables = []
    for pair in sys.argv[5:]:
        ram, mib = map(int, pair.split(":"))
        runs = []
        names = [n for n in wanted if mib or n in IN_RAM]
        for i, name in enumerate(names):
            first = variables(name, mib)
            print(f"== {ram} GB, {name}: {first}", flush=True)
            before = names[:i].count(name)
            log = os.path.join(results, f"tier_{ram}_{name}{before + 1 if before else ''}.log")
            rows = run(drive, work, model, first + " " + command, ram, answers, log)
            with open(os.path.join(results, "experts_tier.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"ram": ram, "mib": mib, "set": name, "rows": rows}) + "\n")
            runs.append((name, rows, mib == 0 or used(log)))
        tables.append((f"{ram} GB, {mib} MiB for experts" if mib else "all experts in RAM", runs))
    for title, runs in tables:
        table(title, runs)
    print("COMPARE_DONE", flush=True)


if __name__ == "__main__":
    main()
