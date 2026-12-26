#!/usr/bin/env python3
"""compare.py DRIVE WORK MODEL RUN RAM:MIB [RAM:MIB ...] [--answers N] [--sets NAME[,NAME...]]

The switches of ggml/src/ggml-cpu/experts-tier.h against each other, each set of them in a run of its own.

  DRIVE        scripts/speed-tests/drive.py of the branch speed-tests, which starts the server, holds the memory that the PC is
               not to have, asks the questions and prints one line of JSON for each answer
  WORK, MODEL  as drive.py takes them: the server is started in WORK/page/MODEL
  RUN          a llama-server command of a build of this branch, without a variable of the tier, with --no-host
  RAM:MIB      the memory that the PC is to have, in GB, and how much of it the experts get, for example 32:21000 64:52000;
               0:0 is all the memory there is, with all experts in it
  --answers N  questions of a run (default 4); the first two fill the memory and do not count for the mean
  --sets       only these, in this order; the same one twice shows how far two equal runs differ. The ones for long prompts on
               the graphics card have to be named: mapped, direct, device, guess, ram. So have question and four

Results: WORK/out_page/experts_tier.jsonl, the server's logs beside it, and a table at the end. A run with 32 GB takes about five
minutes with T-DeepSeek-V4.1-Flash. Python's standard library only."""

import json
import os
import re
import shutil
import subprocess
import sys
import time

SWITCHES = ("ORDER", "EARLY", "PROMPT", "IO", "SHARE", "QUESTION", "PACK", "DEVICE")
SETS = {
    # everything off, as in the first form of the experiment
    "before": (0, 0, 0, 8, 0, 0, 0, 0),
    # all parts of a missing expert are asked for at once
    "early": (0, 1, 0, 8, 0, 0, 0, 0),
    # one order of last use instead of a fixed share of the memory for each size of expert
    "order": (1, 1, 0, 8, 0, 0, 0, 0),
    # a long prompt computes while the rest is read
    "prompt": (1, 1, 1, 8, 0, 0, 0, 0),
    # the same with twice as many threads that read
    "readers": (1, 1, 1, 16, 0, 0, 0, 0),
    # "prompt", and the threads take the work piece by piece as it comes
    "share": (1, 1, 1, 8, 1, 0, 0, 0),
    # and rows are packed four at a time: everything on that has made something faster
    "pack": (1, 1, 1, 8, 1, 0, 1, 0),
    # the first one again: how far do two equal runs differ?
    "again": (0, 0, 0, 8, 0, 0, 0, 0),
}
DEFAULT = ",".join(SETS)
# "pack" with half as many threads that read: enough for a drive of 3 GB/s, and they take less of a small processor's time
SETS["four"] = (1, 1, 1, 4, 1, 0, 1, 0)
# "pack", and the experts of a question's last tokens stay for the answer: 2 % slower where it was measured
SETS["question"] = (1, 1, 1, 8, 1, 16, 1, 0)
# "pack", and the graphics card computes the parts of a prompt with 1500 tokens and more; their experts come from the drive
SETS["device"] = (1, 1, 1, 8, 1, 0, 1, 1500)
# the same, and the first experts of the next layer are read before they are chosen
SETS["guess"] = SETS["device"]
# the same, and the experts that the processor has in its memory are copied from there and not read
SETS["ram"] = SETS["device"]
# nothing kept on the drive by the program: the experts stay in the mapped file (--no-repack instead of --no-host), and the card
# computes every part with 32 tokens and more. "mapped" is what a release does, "direct" reads their experts around the file cache
MAPPED = {"mapped": 0, "direct": 1}
IN_RAM = ("early", "before")
READER = "experts reader: "


def variables(name, mib):
    if name in MAPPED:
        return f"LLAMA_EXPERTS_DIRECT_IO={MAPPED[name]}"
    values = dict(zip(SWITCHES, SETS[name]))
    if mib == 0:
        return f"GGML_EXPERTS_TIER_EARLY={values['EARLY']}"
    reader = {"GUESS": name in ("guess", "ram"), "RAM": name == "ram"}
    return " ".join(
        [f"GGML_EXPERTS_TIER_MIB={mib}"]
        + [f"GGML_EXPERTS_TIER_{k}={v}" for k, v in values.items()]
        + [f"LLAMA_EXPERTS_{k}={int(v)}" for k, v in reader.items()]
    )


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


def used(log, name):
    """Whether the switches of a set did something: no expert is kept on the drive without packed weights or without a mapped file."""
    if not os.path.exists(log):
        return False
    with open(log, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    for line in lines:
        if line.startswith(READER):
            print("  " + line, flush=True)
    kept = any("experts tier: memory taken" in line for line in lines)
    read = any(line.startswith(READER) and "tokens in" in line for line in lines)
    copied = sum(float(gb) for line in lines if line.startswith(READER) for gb in re.findall(r"([0-9.]+) GB from RAM", line)) > 0
    if name in MAPPED:
        return read if MAPPED[name] else not kept and not read
    return kept and (read, copied) == (name in ("device", "guess", "ram"), name == "ram")


def table(title, runs):
    print(f"\n{title}")
    print(f"{'set':10s} {'answers, tokens a second':34s} {'mean':>6s} {'GB read':>8s} {'prompt':>7s} {'GB read':>8s} {'text after it':>13s}  texts of the answers")
    first = {}
    for name, rows, active in runs:
        answers = [r for r in rows if "answer" in r]
        prompt = next((r for r in rows if "prompt" in r), {})
        late = [r["tps"] for r in answers if r["answer"] > 2]
        texts = [r["text"] for r in answers]
        # packed weights and those of a mapped file are computed with other roundings: only sets of one kind have to write the same
        wanted = first.setdefault(name in MAPPED, texts) or texts
        other = [str(i + 1) for i, (a, b) in enumerate(zip(wanted, texts)) if a != b]
        note = f"other text in {', '.join(other)}" if other else "the same" if texts else "NO ANSWER"
        if not active:
            note += "; THE SWITCHES DID NOTHING (--no-host, a mapped file, a graphics card?)"
        print(
            f"{name:10s} {' '.join(format(r['tps'], '.2f') for r in answers):34s} "
            f"{format(len(late) / sum(1 / x for x in late), '.2f') if late else '-':>6s} {sum(r['read_gb'] for r in answers):8.1f} "
            f"{prompt.get('tps', 0):7.1f} {prompt.get('read_gb', 0):8.1f} {prompt.get('text', '-'):>13s}  {note}",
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
    wanted = option("--sets", DEFAULT).split(",")
    if len(sys.argv) < 6 or any(name not in SETS and name not in MAPPED for name in wanted):
        sys.exit(__doc__)
    drive, work, model, command = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), sys.argv[3], sys.argv[4]
    results = os.path.join(work, "out_page")
    os.makedirs(results, exist_ok=True)
    tables = []
    for pair in sys.argv[5:]:
        ram, mib = map(int, pair.split(":"))
        runs = []
        names = [n for n in wanted if mib or n in IN_RAM or n in MAPPED]
        for i, name in enumerate(names):
            first = variables(name, mib)
            print(f"== {ram} GB, {name}: {first}", flush=True)
            before = names[:i].count(name)
            log = os.path.join(results, f"tier_{ram}_{name}{before + 1 if before else ''}.log")
            words = command.replace("--no-host", "--no-repack") if name in MAPPED else command
            rows = run(drive, work, model, first + " " + words, ram, answers, log)
            with open(os.path.join(results, "experts_tier.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"ram": ram, "mib": mib, "set": name, "rows": rows}) + "\n")
            runs.append((name, rows, used(log, name) or (mib == 0 and name in IN_RAM)))
        tables.append((f"{ram} GB, {mib} MiB for experts" if mib else "all experts in RAM", runs))
    for title, runs in tables:
        table(title, runs)
    print("COMPARE_DONE", flush=True)


if __name__ == "__main__":
    main()
