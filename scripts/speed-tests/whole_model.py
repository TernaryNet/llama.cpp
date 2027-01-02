#!/usr/bin/env python3
"""whole_model.py OUT NAME --server BIN --model FILE [options] -- a model without experts on one home computer.

Every token needs all weights of such a model, so the question is what fits on the card. The server is started once for each setup:
  text      everything on the card, 32,768 tokens of context       draft     the same with the draft model (--drafter FILE)
  text 64k  the same with 65,536 tokens                            pictures  draft, and the vision encoder (--vision FILE)
  part N    N layers on the card, the others in RAM (--parts 40,26); the first one a second time as "packed", with --no-host
  draft part N   the same beside the draft model, which is whole on the card (--parts d30), also both ways
  alone     no card (--alone), and a second time with the draft model
--only leaves out the first four.
Each one answers three questions, reads a text of about 4,000 and one of about 16,000 tokens and answers after the longer one. With a
draft model the questions come a second time with the model's own sampling (--sampling), because guesses are right less often there.
Results go to OUT/whole_model.jsonl, one line for each setup: speeds, guesses kept, and the card's memory before and at its peak.
--draft-flags "..." are the flags that go with the draft model. Needs Linux. Python's standard library only."""
import argparse
import base64
import json
import os
import re
import shlex
import signal
import struct
import subprocess
import sys
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import experts_drive  # noqa: E402  (the files beside this one)
import page_commands  # noqa: E402

QUESTIONS = [
    "Write a Python class that keeps the articles of a small shop with name, price and number, with methods to add, sell and list them.",
    "Explain to a curious twelve-year-old how a refrigerator makes things cold, in about 250 words.",
    "A train leaves at 9:12 and arrives at 11:47 with a stop of 8 minutes. It drove 212 km. How fast was it on average while it moved? Show the steps.",
]
SIZES = re.compile(r"(\w+) (model|KV|compute|output|RS) buffer size =\s*([\d.]+) MiB")


def ask(text, tokens, more):
    body = {"messages": [{"role": "user", "content": text}], "max_tokens": tokens, "temperature": 0, "cache_prompt": False, "reasoning_effort": "low", **more}
    return page_commands.ask("/v1/chat/completions", body)["timings"]


def picture(size=448):
    """A red disc on white, as a data address."""
    rows = b"".join(b"\0" + b"".join(b"\xe0\x20\x20" if (x - size / 2) ** 2 + (y - size / 2) ** 2 < (size / 3) ** 2 else b"\xff\xff\xff" for x in range(size)) for y in range(size))
    part = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    png = b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)) + part(b"IDAT", zlib.compress(rows)) + part(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def look():
    """Does it see the picture, and how long does that take?"""
    t0 = time.time()
    body = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": picture()}}, {"type": "text", "text": "Which shape and which colour do you see? A few words."}]}],
            "max_tokens": 400, "temperature": 0, "cache_prompt": False, "reasoning_effort": "low"}
    r = page_commands.ask("/v1/chat/completions", body)
    said = r["choices"][0]["message"].get("content") or ""
    return {"s": round(time.time() - t0, 2), "prompt_n": r["timings"]["prompt_n"], "right": "red" in said.lower() and bool(re.search("circle|disc|disk|round|dot", said.lower())), "said": said[:80]}


def speeds(more):
    ts = [ask(q, 384, {**more, **({"seed": i + 1} if more else {})}) for i, q in enumerate(QUESTIONS)]
    n, ms = sum(t["predicted_n"] for t in ts), sum(t["predicted_ms"] for t in ts)
    return {"tps": round(1000 * n / ms, 2), "each": [round(t["predicted_per_second"], 1) for t in ts], "drafted": sum(t.get("draft_n", 0) for t in ts), "kept": sum(t.get("draft_n_accepted", 0) for t in ts)}


def one(o, setup, flags, write, ctx=None):
    ctx = ctx or o.ctx
    cmd = [o.server, "-m", o.model, *flags, "-c", str(ctx), "-np", "1", "-fit", "off", "--threads", str(o.threads), "--jinja", "--host", "127.0.0.1", "--port", page_commands.PORT]
    row = {"model": o.name, "setup": setup, "ctx": ctx, "build": o.tag, "card_before_mib": page_commands.card_mib()}
    path = os.path.join(o.out, "logs", f"whole_{o.name}_{setup.replace(' ', '_')}.log")
    card = experts_drive.Card()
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
                if server.poll() is not None or time.time() - t0 > 900:
                    raise OSError("the server did not start")
            row["start_s"] = round(time.time() - t0)
            ask("Say hello.", 16, {})
            row["answer"] = speeds({})
            if "-md" in flags and o.sampling:
                row["answer_own_sampling"] = speeds(json.loads(o.sampling))
            if "--mmproj" in flags:
                row["picture"] = look()
            for size, chars, skip in (("4k", 16000, 0), ("16k", 64000, 20000)):
                if chars / 3 < o.ctx and setup[:5] != "alone" or size == "4k":
                    t = ask(page_commands.prose(o.repo, chars, skip), 128, {})
                    row["prompt_" + size] = {"n": t["prompt_n"], "tps": round(t["prompt_per_second"], 1), "answer_tps": round(t["predicted_per_second"], 2)}
        except (OSError, ValueError, KeyError) as e:
            row["problem"] = f"{type(e).__name__}: {e}"[:160]
        finally:
            row["card_peak_mib"] = card.since(t0).get("card_mib")
            card.close()
            try:
                os.killpg(server.pid, signal.SIGKILL)
            except OSError:
                pass
            server.wait()
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    row["buffers_mib"] = [[m[0], m[1], float(m[2])] for m in SIZES.findall(text)][:16]
    if "problem" in row:
        bad = [line for line in text.splitlines() if re.search(r"out of memory|failed to|error:|unable to", line, re.I)]
        row["why"] = [re.sub(r"/\S+/", "", line)[:200] for line in bad[:3]]
    write(row)
    for _ in range(30):  # the card gives the memory back a little later
        if page_commands.card_mib() <= row["card_before_mib"] + 60:
            break
        time.sleep(1)
    return "problem" not in row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("name")
    for name in ("--server", "--model"):
        p.add_argument(name, required=True)
    for name in ("--drafter", "--vision", "--draft-flags", "--sampling", "--tag", "--repo"):
        p.add_argument(name, default="")
    p.add_argument("--parts", default="")
    p.add_argument("--ctx", type=int, default=32768)
    p.add_argument("--threads", type=int, default=len(experts_drive.run_corners.cores_to_use()))
    p.add_argument("--alone", action="store_true")
    p.add_argument("--only", action="store_true")
    o = p.parse_args()
    o.repo = o.repo or os.path.dirname(os.path.dirname(HERE))
    os.makedirs(os.path.join(o.out, "logs"), exist_ok=True)
    whole = ["-ngl", "999", "-fa", "on"]
    draft = ["-md", o.drafter, "-ngld", "999", *shlex.split(o.draft_flags)] if o.drafter else []
    setups = [("text", whole), ("text 64k", whole)]
    if draft:
        setups.append(("draft", whole + draft))
    if draft and o.vision:
        setups.append(("pictures", whole + draft + ["--mmproj", o.vision]))
    if o.only:
        setups = []
    parts = [n for n in o.parts.split(",") if n and n[0] != "d"]
    setups += [(f"part {n}", ["-ngl", n, "-fa", "on"]) for n in parts] + [(f"part {n} packed", ["-ngl", n, "-fa", "on", "--no-host"]) for n in parts[:1]]
    for n in [n[1:] for n in o.parts.split(",") if n[:1] == "d" and draft]:
        setups += [(f"draft part {n}", ["-ngl", n, "-fa", "on", *draft]), (f"draft part {n} packed", ["-ngl", n, "-fa", "on", "--no-host", *draft])]
    if o.alone:
        setups.append(("alone", ["-ngl", "0", "-dev", "none"]))
        if draft:  # (the draft model goes where the model goes)
            setups.append(("alone draft", ["-ngl", "0", "-dev", "none", "-md", o.drafter, "-ngld", "0", *shlex.split(o.draft_flags)]))

    def write(row):
        with open(os.path.join(o.out, "whole_model.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        a, own = row.get("answer", {}), row.get("answer_own_sampling", {})
        said = row.get("problem") and f"{row['problem']}; {' / '.join(row.get('why', []))}"
        kept = f", {a['kept']} of {a['drafted']} guesses kept" if a.get("drafted") else ""
        print(f"{o.name}, {row['setup']}: " + (said or f"answers {a['tps']}{kept}{', own sampling ' + str(own['tps']) if own else ''}; "
              + "; ".join(f"{k[7:]} prompt {v['tps']}, then {v['answer_tps']}" for k, v in row.items() if k.startswith("prompt_")) + (f"; picture {row['picture']['s']} s, {'seen' if row['picture']['right'] else 'NOT seen: ' + row['picture']['said']}" if "picture" in row else "")) + f"; card {row['card_before_mib']} -> {row['card_peak_mib']} MiB", flush=True)

    good = [one(o, name, flags, write, 65536 if name == "text 64k" else None) for name, flags in setups]
    return 0 if any(good) else 1


if __name__ == "__main__":
    sys.exit(main())
