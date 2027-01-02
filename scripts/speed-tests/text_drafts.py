#!/usr/bin/env python3
"""text_drafts.py OUT NAME --server BIN --model FILE --ram MIB[,MIB...]: drafts taken out of the text itself, with experts from the drive.

llama.cpp can guess the next tokens from what the text already holds (--spec-type ngram-simple, ngram-mod): no second model. A guess
that is right saves a step, one that is wrong costs the experts it asked for. With experts on the drive the tokens of a step share
their reads. Each way runs the same four texts: new code, a file given back with a change, one change as an agent writes it, and prose.
Options as in experts_drive.py, and --drafter FILE. Results go to OUT/text_drafts.jsonl, one line for each text. Python's standard library only."""
import json
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import experts_drive  # noqa: E402  (the files beside this one)
import page_commands  # noqa: E402

WAYS = {
    "none": "",
    "mod": "--spec-type ngram-mod",
    "simple": "--spec-type ngram-simple --spec-draft-n-max 32 --spec-ngram-simple-size-n 8 --spec-ngram-simple-size-m 32",
}
# with the model's own drafter, for a model that has one (--drafter FILE): alone and together
DRAFTER = {"drafter": "-md {} -ngld 999 --spec-type draft-mtp --spec-draft-n-max 1", "mod and drafter": "-md {} -ngld 999 --spec-type ngram-mod,draft-mtp"}


def texts():
    with open(os.path.join(HERE, "drive.py"), encoding="utf-8") as f:
        code = "\n".join(f.read().splitlines()[:90])
    with open(os.path.join(HERE, "serve_test.py"), encoding="utf-8") as f:
        other = "\n".join(f.read().splitlines()[:110])
    return [
        ("new code", "Write a Python module inventory.py with a class Inventory that keeps articles with a name, a number of pieces and a place. "
                     "Methods: add, remove, move, find and report, each with a docstring, then a unittest class with a test for each method. Only the code.", 900),
        ("whole file", "Here is a Python file. Give it back complete, with the function `usage` renamed to `resources` everywhere and nothing else changed. Only the code.\n\n```python\n" + code + "\n```", 1500),
        ("one change", "Here is a Python file. Write one change as JSON with the keys path, old and new: old is an exact passage of at least eight lines, new is the same passage "
                       "with a comment above each statement. The path is serve_test.py.\n\n```python\n" + other + "\n```", 500),
        ("prose", "Explain to a curious twelve-year-old how a refrigerator makes things cold, in about 250 words.", 400),
    ]


def run(o, ram, way, flags, write):
    o.flags = flags
    cmd = experts_drive.command(o, ram)
    base = {"model": o.name, "experts_ram": ram, "way": way, "flags": o.flags, "build": o.tag, "effort": o.effort}
    path = os.path.join(o.out, "logs", f"drafts_{o.name}_{ram}_{way.replace(' ', '_')}.log")
    with open(path, "w", encoding="utf-8") as log:
        t0 = time.time()
        server = subprocess.Popen(cmd, stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True, env={**os.environ, "GOMP_SPINCOUNT": "300000"})
        try:
            while True:
                try:
                    if page_commands.ask("/health", timeout=5).get("status") == "ok":
                        break
                except (OSError, ValueError):
                    time.sleep(1)
                if server.poll() is not None or time.time() - t0 > 1500:
                    return write({**base, "problem": "the server did not start"})
            # the experts that are used most come into RAM first; not counted
            experts_drive.chat("Write a Python function that parses a date, with three examples.", 200, o.effort)
            for name, text, tokens in texts():
                at = os.path.getsize(path)
                t, mark = experts_drive.chat(text, tokens, o.effort)
                time.sleep(0.5)  # the server writes its lines after the answer
                with open(path, encoding="utf-8", errors="replace") as f:
                    f.seek(at)
                    read = {m[1]: float(m[5]) for m in experts_drive.READ.finditer(f.read())}
                write({**base, "text": name, "mib_per_token": read.get("answer"), "answer_n": t["predicted_n"], "answer_tps": round(t["predicted_per_second"], 2), "prompt_n": t["prompt_n"], "drafted": t.get("draft_n", 0), "kept": t.get("draft_n_accepted", 0), "mark": mark})
        except (OSError, ValueError, KeyError) as e:
            write({**base, "problem": f"{type(e).__name__}: {e}"[:160]})
        finally:
            try:
                os.killpg(server.pid, signal.SIGKILL)
            except OSError:
                pass
            server.wait()


def main():
    o = experts_drive.options(__doc__)
    ways = {**WAYS, **({k: v.format(o.drafter) for k, v in DRAFTER.items()} if o.drafter else {})}
    rows = []

    def write(row):
        rows.append(row)
        with open(os.path.join(o.out, "text_drafts.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    for ram in o.ram.split(","):
        for way, flags in ways.items():
            run(o, ram, way, flags, write)
        plain = {r["text"]: r for r in rows if r["experts_ram"] == ram and r["way"] == "none" and "text" in r}
        for way in ways:
            mine = [r for r in rows if r["experts_ram"] == ram and r["way"] == way]
            said = [f"{r['text']} {r['answer_tps']} ({r['answer_tps'] / plain[r['text']]['answer_tps']:.2f}x, {r['kept']} of {r['drafted']} kept, {r['mib_per_token']} MiB a token{'' if r['mark'] == plain[r['text']]['mark'] else ', another text'})" for r in mine if r.get("text") in plain]
            print(f"{o.name}, {ram} MiB, drafts {way}: {'; '.join(said) or mine[-1].get('problem') if mine else 'nothing'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
