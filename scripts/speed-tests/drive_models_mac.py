#!/usr/bin/env python3
"""drive_models_mac.py TRIAL WORK MODEL NAME ANSWERS CHARS RUN -- one model whose experts come from the drive, on a Mac.

The questions of drive.py, 192 tokens each, then a prompt of CHARS characters, with macOS's counters from drive_mac.py of the branch
experts-tier-trial, whose clone is TRIAL. RUN is the calculator's command, started in WORK/page/MODEL. It starts with an empty file
cache if sudo needs no password. One line of JSON for the run goes to WORK/out/drive_models.jsonl. Python's standard library only."""

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    if len(sys.argv) != 8:
        sys.exit(__doc__)
    trial, work, model, name, answers, chars, run = sys.argv[1:]
    os.environ["SPEED_TESTS"] = HERE
    sys.path[:0] = [HERE, os.path.join(trial, "scripts", "experts-tier")]
    import drive  # the file beside this one
    import drive_mac  # of the other branch

    drive.usage, drive.counters, drive.page_commands.ram_mib = drive_mac.usage, dict, drive_mac.ram_mib
    subprocess.run(["sudo", "-n", "purge"], check=False)
    work = os.path.abspath(work)
    rows = drive.one(work, model, run, 0, drive.QUESTIONS[: int(answers)], 192, os.path.join(work, "out", "logs", f"drive_{name}_{model}.log"), int(chars))
    # the first two answers fill the memory; they do not count
    tps = [r["tps"] for r in rows if r.get("answer", 0) > 2]
    line = {"drive": name, "model": model, "answers_tps": round(len(tps) / sum(1 / x for x in tps), 2) if tps else None, "prompt_tps": rows[-1].get("tps") if "prompt" in rows[-1] else None}
    with open(os.path.join(work, "out", "drive_models.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({**line, "run": run, "rows": rows}) + "\n")
    print(json.dumps(line), flush=True)
    return 0 if tps else 1


if __name__ == "__main__":
    sys.exit(main())
