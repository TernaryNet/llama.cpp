#!/usr/bin/env python3
"""compare.py BIN MODEL [options]: prompts with weights in RAM and a graphics card, with and without sending weights ahead

  BIN             the folder with llama-bench and llama-results of a build of this branch
  MODEL           the GGUF file (the first one of a split model)
  --place ARGS    what lies in RAM (default "-ncmoe 99": all experts); "-ngl 20" leaves the rest of the layers there
  --prompt N      tokens of the prompt (default 4096)
  --ubatch N,...  parts of the prompt (default 512,1024,2048,4096)
  --mib N,...     memory of the card for the weights that are sent ahead (default 256,512,1024)
  --rounds N      rounds over all rows, every second one backwards (default 2), with 3 prompts of each size in a round
  --answer N      also answers of N tokens (default 32; 0: none), which should be as fast in all rows with page-locked weights
  --text          also a prompt that is a text (this repository's documents): its tokens use other experts than llama-bench's random ones
  --maps LIST     also with LLAMA_MOE_MAPS=early or twice (default: neither), for a model with two stacks of experts whose maps lie in RAM
  --card          also with everything on the card, if it fits: the time that is left if sending cost nothing
  --more ARGS     more options for both programs, for example "-t 8"

Rows: mapped    the file is mapped, as without an option; the weights are not page-locked
      locked    -lm none: the weights lie in the card's page-locked memory; the row that the others are compared with
      ahead N   the same with GGML_SCHED_AHEAD_MIB=N
      ... early, ... twice   the two rows with LLAMA_MOE_MAPS=early or twice
A second table says for each size of the parts how many of the weights in RAM are sent ahead, in how many pieces the graph is computed,
and how large the card's compute buffer is: small parts copy only the experts that they use, so their stacks are not sent ahead.
Then llama-results compares the logits of a text: NMSE 0 means the same bits. Everything goes to upload_ahead.jsonl too.
Python's standard library only."""

import glob
import json
import os
import re
import shlex
import subprocess
import sys
import time

SENT = re.compile(r"(\d+) of (\d+) weights in host memory are sent to (\S+) ahead, they use up to ([0-9.]+) MiB there instead of ([0-9.]+) MiB")
NMSE = re.compile(r"NMSE=(\S+)")
SPLITS = re.compile(r"\bsplits = (\d+)")
PART = re.compile(r"\bn_ubatch\s+= (\d+)")
BUFFER = re.compile(r"(\S+) compute buffer size =\s+([0-9.]+) MiB")
USED = re.compile(r"parts of (\d+) tokens used ([0-9.]+) % of the experts")


def option(name, default):
    if name not in sys.argv:
        return default
    i = sys.argv.index(name)
    value = sys.argv[i + 1]
    del sys.argv[i : i + 2]
    return value


def flag(name):
    if name not in sys.argv:
        return False
    sys.argv.remove(name)
    return True


def run(args, switches):
    """Runs a program, returns (exit code, stdout, stderr, seconds)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_SCHED_AHEAD", "LLAMA_MOE_MAPS", "LLAMA_BENCH_TEXT"))}
    env.update(switches)
    start = time.time()
    p = subprocess.run(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace", check=False)
    return p.returncode, p.stdout, p.stderr, time.time() - start


def complain(what, code, err):
    lines = [line for line in err.splitlines() if re.search(r"error|fail|abort|assert|not enough|cannot|not sent", line, re.IGNORECASE)]
    print(f"  {what} ended with {code}: " + " | ".join(lines[-6:] or err.splitlines()[-6:]), flush=True)


def sent(switches, err):
    """What the scheduler says about the weights that it sends ahead; a switch that did nothing is an error."""
    found = SENT.findall(err)
    if "GGML_SCHED_AHEAD_MIB" not in switches:
        return "" if not found else "WEIGHTS WERE SENT AHEAD WITHOUT THE SWITCH"
    if not found:
        reasons = [line for line in err.splitlines() if "ahead" in line]
        return "THE SWITCH DID NOTHING: " + " | ".join(reasons[-2:])
    # one line for each context: the one with the most weights
    n, of, where, used, before = max(found, key=lambda f: int(f[0]))
    return f"{n} of {of} weights to {where}, {used} instead of {before} MiB"


def by_part(err):
    """What the log says about each size of the parts, for which llama-bench makes contexts of their own."""
    found = {}
    part = None
    for line in err.splitlines():
        if m := PART.search(line):
            part = found.setdefault(int(m[1]), {"early": 0, "weights": 0, "pieces": 0, "buffers": {}})
        if part is None:
            continue
        if (m := SENT.search(line)) and int(m[1]) > part["early"]:
            part["early"], part["weights"] = int(m[1]), int(m[2])
        if m := SPLITS.search(line):
            part["pieces"] = max(part["pieces"], int(m[1]))
        if m := BUFFER.search(line):
            part["buffers"][m[1]] = max(part["buffers"].get(m[1], 0.0), float(m[2]))
    return found


def middle(values):
    values = sorted(values)
    n = len(values)
    return (values[(n - 1) // 2] + values[n // 2]) / 2 if n else 0.0


def write(row):
    with open("upload_ahead.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def splits(err):
    """In how many pieces the graph of the largest part of a prompt is computed."""
    return max((int(n) for n in SPLITS.findall(err)), default=0)


def write_text(path, size):
    """The start of this repository's documents: README.md, then docs."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    text = ""
    for name in [os.path.join(root, "README.md")] + sorted(glob.glob(os.path.join(root, "docs", "*.md"))):
        with open(name, encoding="utf-8") as f:
            text += f.read()
    with open(path, "w", encoding="utf-8") as f:
        f.write(text[:size])


def speeds(folder, model, rows, prompt, answer, ubatches, rounds, more, text):
    samples = {name: {u: [] for u in ubatches} for name, *_ in rows}
    answers = {name: [] for name, *_ in rows}
    notes = {name: set() for name, *_ in rows}
    parts = {name: {} for name, *_ in rows}
    used = {}
    if text:
        # at least 2 bytes a token
        write_text("upload_ahead_prompt.txt", 8 * prompt)
    for r in range(rounds):
        for name, place, switches in rows if r % 2 == 0 else rows[::-1]:
            args = [os.path.join(folder, "llama-bench"), "-m", model, "-ngl", "999", *place, "--repack", "0", "-b", str(max(ubatches))]
            args += ["-ub", ",".join(map(str, ubatches)), "-p", str(prompt), "-n", str(answer), "-r", "3", "-o", "jsonl", "-v", *more]
            code, out, err, seconds = run(args, {**switches, "LLAMA_BENCH_TEXT": "upload_ahead_prompt.txt"} if text else switches)
            used.update({int(n): float(share) for n, share in USED.findall(err)})
            got = [json.loads(line) for line in out.splitlines() if line.startswith("{")]
            for line in got:
                (answers[name] if line["n_gen"] else samples[name][line["n_ubatch"]]).extend(line["samples_ts"])
            if code != 0:
                complain(name, code, err)
            notes[name].add(sent(switches, err))
            parts[name].update(by_part(err))
            write({"row": name, "round": r, "text": text, "used": USED.findall(err), "exit": code, "seconds": round(seconds, 1), "sent": sent(switches, err), "splits": splits(err), "parts": by_part(err), "bench": got})
            print(f"  round {r + 1}, {name}: {seconds:.0f} s", flush=True)
    base = {u: middle(samples["locked"][u]) for u in ubatches}
    what = "a prompt of {} tokens of a text" if text else "a prompt of {} random tokens"
    print(f"\ntokens a second, {what.format(prompt)} in parts of (times \"locked\"; least and most of {3 * rounds})")
    print(f"{'':16s} " + " ".join(f"{u:>26d}" for u in ubatches) + (f"  answers of {answer}" if answer else ""))
    for name, *_ in rows:
        cells = []
        for u in ubatches:
            v = samples[name][u]
            cells.append(f"{middle(v):7.0f} ({middle(v) / base[u]:4.2f}; {min(v):.0f}-{max(v):.0f})" if v and base[u] else "-")
        said = [f"{middle(answers[name]):7.1f}"] if answer else []
        said += sorted(n for n in notes[name] if n)
        print(f"{name:16s} " + " ".join(f"{c:>26s}" for c in cells) + "  " + "  ".join(said), flush=True)
    print(f"{'experts in use':16s} " + " ".join(f"{(f'{used[u]:.1f} %' if u in used else '-'):>26s}" for u in ubatches), flush=True)
    print("\nweights sent ahead, pieces of the graph, compute buffer of the card in MiB")
    for name, *_ in rows:
        cells = []
        for u in ubatches:
            part = parts[name].get(u)
            card = max([size for device, size in part["buffers"].items() if "CPU" not in device and "Host" not in device], default=0.0) if part else 0.0
            cells.append(f"{part['early']}/{part['weights']}, {part['pieces']}, {card:.0f}" if part else "-")
        print(f"{name:16s} " + " ".join(f"{c:>26s}" for c in cells), flush=True)


def logits(folder, model, rows, more):
    # about 2,300 tokens: two parts that are sent ahead and a small one
    write_text("upload_ahead.txt", 9000)
    print("\nlogits of a text in parts of 1024 tokens against the ones of \"locked\"", flush=True)
    result = "upload_ahead_logits.gguf"
    first = next(row for row in rows if row[0] == "locked")
    for i, (name, place, switches) in enumerate([first, first] + [row for row in rows if row[0] not in ("locked", "card")]):
        args = [os.path.join(folder, "llama-results"), "-m", model, "-ngl", "999", *place, "-b", "4096", "-ub", "1024", "-c", "8192"]
        args += ["-f", "upload_ahead.txt", "-o", result, "-lv", "4", *more]
        args += ["--check"] if i > 0 else []
        code, out, err, _ = run(args, switches)
        found = NMSE.findall(out + err)
        note = sent(switches, out + err)
        write({"logits": name, "again": i == 1, "exit": code, "nmse": found, "sent": note})
        if i == 0:
            if code != 0 or not os.path.exists(result):
                complain("llama-results", code, out + err)
                return
            continue
        same = bool(found) and float(found[0]) == 0.0
        what = "the same bits" if same else f"NMSE {found[0]}" if found else "NO RESULT"
        print(f"{name + (' again' if i == 1 else ''):16s} {what}  {note}", flush=True)
        if not found:
            complain("llama-results", code, out + err)
    os.remove(result)


def main():
    place = shlex.split(option("--place", "-ncmoe 99"))
    prompt = int(option("--prompt", "4096"))
    ubatches = [int(x) for x in option("--ubatch", "512,1024,2048,4096").split(",")]
    budgets = [int(x) for x in option("--mib", "256,512,1024").split(",")]
    rounds = int(option("--rounds", "2"))
    answer = int(option("--answer", "32"))
    more = shlex.split(option("--more", ""))
    maps = [x for x in option("--maps", "").split(",") if x]
    card = flag("--card")
    text = flag("--text")
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    folder, model = sys.argv[1:]
    locked = [*place, "-lm", "none"]
    ahead = [(f"ahead {mib}", locked, {"GGML_SCHED_AHEAD_MIB": str(mib)}) for mib in budgets]
    rows = [("mapped", place, {}), ("locked", locked, {})] + ahead
    for how in maps:
        if how not in ("early", "twice"):
            sys.exit(f"--maps {how}: early or twice")
        rows += [(f"{name} {how}", where, {**switches, "LLAMA_MOE_MAPS": how}) for name, where, switches in [("locked", locked, {})] + ahead]
    if card:
        rows.append(("card", [], {}))
    speeds(folder, model, rows, prompt, answer, ubatches, rounds, more, False)
    if text:
        speeds(folder, model, rows, prompt, 0, ubatches, rounds, more, True)
    logits(folder, model, rows, more)
    print("COMPARE_DONE", flush=True)


if __name__ == "__main__":
    main()
