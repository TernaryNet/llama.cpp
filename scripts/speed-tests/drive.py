#!/usr/bin/env python3
"""drive.py WORK MODEL RUN --ram GB[,GB...] [--early N[,N...]] [--answers N] [--mixed] -- answers with a part of the experts
on the drive.

A PC with much memory plays one with less: a second process holds the rest. RUN is a llama-server command as the calculator
shows it: with --no-repack the experts stay in the mapped model file, with GGML_EXPERTS_TIER_MIB=N in front (experts_tier.patch)
packed experts are read when they are needed. It is started in WORK/page/MODEL, where page_commands.py has put the links. For
each answer: the speed, a checksum of the text, what came from the drive, the processor's time and the counters of Linux's
memory system; at the end a prompt of about 4,000 tokens and the server's memory. --early sets GGML_EXPERTS_EARLY, the switch
of experts_early.patch; without the patch it does nothing. --mixed asks six questions of different kinds instead, 300 tokens
each. --ram 0: all the memory there is. One line of JSON for each answer.
Python's standard library only."""

import hashlib
import json
import mmap
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import page_commands  # noqa: E402  (the file beside this one)

QUESTIONS = [
    "Why is the sky blue?",
    "Write a Python function that merges two sorted lists.",
    "Explain how a refrigerator works.",
    "Tell a short story about a lighthouse keeper.",
    "What caused the fall of the Roman Empire?",
    "Plan a week of simple dinners for two people.",
    "How does TCP make sure that data arrives?",
    "Give me three ideas for a science fair project.",
    "What is the difference between a virus and a bacterium?",
    "Describe the rules of chess to a child.",
    "How do I repair a flat bicycle tyre?",
    "Write a polite letter that declines an invitation.",
    "Why do we have leap years?",
    "Compare solar and wind power for a small village.",
]
MIXED = [
    "What should I look out for when I visit Edinburgh for the first time? Please chat with me about it.",
    "Erkläre mir bitte ausführlich, wie eine Wärmepumpe funktioniert und wann sie sich für ein altes Haus lohnt.",
    "Write a Python class for a least-recently-used cache with get and put in constant time, and tests for it.",
    "Find all real solutions of x^4 - 5x^2 + 4 = 0, then the area between the curve and the x axis from -1 to 1. Show every step.",
    None,
    "I have two rainy days in Edinburgh. Which museums and cafes would you choose, and why? Please chat with me about it.",
]
COUNTERS = ("pgmajfault", "pgfault", "pgpgin", "workingset_refault_file", "pgsteal_direct", "pgsteal_kswapd", "allocstall_normal")


def hold(gb, ready):
    """Keep GB of memory in use: touch every page, then again every 20 seconds, so that it is not the oldest."""
    n = int(gb * 2**30)
    m = mmap.mmap(-1, n)
    for i in range(0, n, 4096):
        m[i] = 1 + i // 4096 % 200
    with open(ready, "w", encoding="utf-8") as f:
        f.write(f"{gb}\n")
    while True:
        time.sleep(20)
        for i in range(0, n, 4096):
            _ = m[i]


def usage(group):
    """GB read from the drive and seconds of processor time (programs, Linux) of the server's processes so far."""
    read = user = system = 0
    for q in filter(str.isdigit, os.listdir("/proc")):
        try:
            if os.getpgid(int(q)) != group:
                continue
            with open(f"/proc/{q}/io", encoding="utf-8") as f:
                read += int(f.read().split("read_bytes: ")[1].split()[0])
            with open(f"/proc/{q}/stat", encoding="utf-8") as f:
                field = f.read().rsplit(")", 1)[1].split()
            user += int(field[11])
            system += int(field[12])
        except (OSError, ValueError, IndexError):
            continue
    tick = os.sysconf("SC_CLK_TCK")
    return read / 1e9, user / tick, system / tick


def counters():
    with open("/proc/vmstat", encoding="utf-8") as f:
        return {k: int(v) for k, v in (line.split() for line in f) if k in COUNTERS}


def chat(text, tokens):
    body = {"messages": [{"role": "user", "content": text}], "max_tokens": tokens, "temperature": 0, "cache_prompt": False}
    r = page_commands.ask("/v1/chat/completions", body)
    m = r["choices"][0]["message"]
    return {**r["timings"], "text": hashlib.md5(((m.get("reasoning_content") or "") + (m.get("content") or "")).encode()).hexdigest()[:8]}


def measure(server, text, tokens):
    r0, u0, s0 = usage(server.pid)
    c0 = counters()
    t = chat(text, tokens)
    r1, u1, s1 = usage(server.pid)
    c1 = counters()
    return t, {"read_gb": round(r1 - r0, 1), "programs_s": round(u1 - u0, 1), "linux_s": round(s1 - s0, 1), **{k: c1[k] - c0[k] for k in c1}}


def one(work, model, run, early, questions, tokens, log_path, prompt=16000):
    """One server: the questions, then a long prompt of so many characters."""
    rows = []
    env = {**os.environ, "GGML_EXPERTS_EARLY": str(early)}
    with open(log_path, "w", encoding="utf-8") as log:
        t0 = time.time()
        server = subprocess.Popen(
            ["bash", "-c", run + " --host 127.0.0.1 --port " + page_commands.PORT],
            cwd=os.path.join(work, "page", model),
            stdout=log,
            stderr=log,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            env=env,
        )
        try:
            while True:
                try:
                    if page_commands.ask("/health", timeout=5).get("status") == "ok":
                        break
                except (OSError, ValueError):
                    time.sleep(1)
                if server.poll() is not None or time.time() - t0 > 900:
                    return [{"problem": "the server did not start"}]
            print(f"  ready after {time.time() - t0:.0f} s", flush=True)
            repo = os.path.dirname(os.path.dirname(HERE))
            for i, q in enumerate(questions):
                t, more = measure(server, q or page_commands.prose(repo, 12000, 40000), tokens)
                rows.append({"answer": i + 1, "tokens": t["predicted_n"], "tps": round(t["predicted_per_second"], 2), "text": t["text"], **more})
                print(json.dumps(rows[-1]), flush=True)
            t, more = measure(server, page_commands.prose(repo, prompt, 0), 16)
            rows.append({"prompt": t["prompt_n"], "tps": round(t["prompt_per_second"], 1), "text": t["text"], **more, "ram_mib": page_commands.ram_mib(server.pid)})
            print(json.dumps(rows[-1]), flush=True)
            return rows
        finally:
            try:
                os.killpg(server.pid, signal.SIGKILL)
            except OSError:
                pass
            server.wait()


def option(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--hold":
        hold(float(sys.argv[2]), sys.argv[3])
    if len(sys.argv) < 6 or "--ram" not in sys.argv:
        sys.exit(__doc__)
    work, model, run = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3]
    answers = int(option("--answers", "8"))
    results = os.path.join(work, "out_page")
    os.makedirs(results, exist_ok=True)
    ready = os.path.join(results, "held")
    with open("/proc/meminfo", encoding="utf-8") as f:
        total = int(f.read().split()[1]) / 2**20
    for gb in map(float, option("--ram", "").split(",")):
        for early in map(int, option("--early", "0").split(",")):
            if os.path.exists(ready):
                os.unlink(ready)
            held = total - 0.98 * gb
            if gb == 0:
                held = 0
            holder = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--hold", f"{max(held, 0.1):.1f}", ready])
            try:
                while not os.path.exists(ready):
                    if holder.poll() is not None:
                        sys.exit("the memory could not be held")
                    time.sleep(1)
                print(f"as a PC with {gb:.0f} GB, early {early}: {total:.0f} GB here, {held:.1f} held", flush=True)
                asked, tokens = (MIXED, 300) if "--mixed" in sys.argv else (QUESTIONS[:answers], 192)
                rows = one(work, model, run, early, asked, tokens, os.path.join(results, f"drive_{gb:.0f}_{early}.log"))
            finally:
                holder.kill()
                holder.wait()
            # the first two answers fill the memory; they do not count
            tps = [r["tps"] for r in rows if r.get("answer", 0) > 2]
            line = {"ram": gb, "early": early, "answers_tps": round(len(tps) / sum(1 / x for x in tps), 2) if tps else None, "prompt_tps": rows[-1].get("tps") if "prompt" in rows[-1] else None}
            with open(os.path.join(results, "drive.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({**line, "rows": rows}) + "\n")
            print(json.dumps(line), flush=True)
            time.sleep(5)
    print("DRIVE_TEST_DONE", flush=True)


if __name__ == "__main__":
    main()
