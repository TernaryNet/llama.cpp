#!/usr/bin/env python3
"""page_commands.py WORK COMMANDS.json PC [--only TEXT] [--tree NAME] [--out DIR] -- the calculator's own commands, started word for word on a real PC.

COMMANDS.json is a list of {pc, model, name, clone, files, run}; only the entries of PC are run. Each command gets a folder with
`build` and the model's files, as somebody would have who followed the page. For each one: does the server start, how much
memory does it take, how fast does it read and write. WORK is the folder of home_pc.sh: programs in src/BRANCH/build, models
in models/. Results go to DIR or WORK/out_page, results.jsonl, one line for each command. NAME is the folder in src/ whose program is
started, if it is not the one that the command names. Python's standard library only."""
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from serve_test import ASK  # noqa: E402  (the file beside this one)

PORT = "18082"
# the page names a release's branch; these are the folders in which home_pc.sh built it
SAME = {"qwen4": ["qwen4", "q4-kv-in-ram"], "inkling": ["inkling", "inkling-v1.2-c653d2e"]}
FOLDER = {"qwen4": "qwen4", "inkling": "inkling", "nano": "nano", "qwen38": "qwen38", "flash": "flash", "deepseek": "deepseek", "glm": "glm"}


def card_mib():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20, check=False)
        return sum(int(x) for x in r.stdout.split())
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return 0


def ram_mib(group):
    """What the server's process holds: its own memory, pinned memory, and the parts of the model file that are in RAM."""
    out = {"anon": 0, "file": 0, "shmem": 0}
    for p in filter(str.isdigit, os.listdir("/proc")):
        try:
            if os.getpgid(int(p)) != group:
                continue
            with open(f"/proc/{p}/status", encoding="utf-8") as f:
                text = f.read()
        except (OSError, ValueError):
            continue
        for key, name in (("anon", "RssAnon"), ("file", "RssFile"), ("shmem", "RssShmem")):
            m = re.search(name + r":\s*(\d+) kB", text)
            out[key] += int(m[1]) // 1024 if m else 0
    return out


def ask(path, body=None, timeout=3600):
    request = urllib.request.Request("http://127.0.0.1:" + PORT + path, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as r:
        return json.loads(r.read())


def chat(text, n):
    return ask("/v1/chat/completions", {"messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": 0, "cache_prompt": False})["timings"]


def prose(repo, size, skip):
    """Plain text to read: the documentation of llama.cpp, another part of it each time."""
    text = ""
    for d, _, names in sorted(os.walk(os.path.join(repo, "docs"))):
        for name in sorted(names):
            if name.endswith(".md"):
                with open(os.path.join(d, name), encoding="utf-8", errors="replace") as f:
                    text += f.read() + "\n"
    while len(text) < skip + size:
        text += text
    return "Summarise this text in one sentence.\n\n" + text[skip:skip + size]


def one(work, c, log_path, name=""):
    folder = os.path.join(work, "page", c["model"])
    os.makedirs(folder, exist_ok=True)
    tree = next((t for t in ([name] if name else SAME.get(c["clone"], [c["clone"]])) if os.path.exists(os.path.join(work, "src", t, "build", "CMakeCache.txt"))), None)
    if not tree:
        return {"problem": "no build of " + c["clone"]}
    build = os.path.join(work, "src", tree, "build")
    if not os.path.exists(os.path.join(build, "bin", "llama-server")):
        with open(log_path + ".build", "w", encoding="utf-8") as f:
            if subprocess.run(["cmake", "--build", build, "-j", "--target", "llama-server"], stdout=f, stderr=f, check=False).returncode:
                return {"problem": "llama-server did not build"}
    links = {"build": build, **{f: os.path.join(work, "models", FOLDER[c["model"]], f) for f in c["files"]}}
    # a file in several parts: the command names the first one
    for f in c["files"]:
        m = re.fullmatch(r"(.*-)00001(-of-(\d{5})\.gguf)", f)
        for i in range(2, int(m[3]) + 1) if m else ():
            part = f"{m[1]}{i:05d}{m[2]}"
            links[part] = os.path.join(work, "models", FOLDER[c["model"]], part)
    for name, target in links.items():
        if not os.path.exists(target):
            return {"problem": "missing " + os.path.basename(target)}
        at = os.path.join(folder, name)
        if os.path.islink(at):
            os.unlink(at)
        os.symlink(target, at)
    before = card_mib()
    most = {"card": 0}
    stop = threading.Event()

    def watch():
        while not stop.wait(0.5):
            most["card"] = max(most["card"], card_mib() - before)

    out = {"commit": subprocess.run(["git", "-C", os.path.join(work, "src", tree), "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()}
    with open(log_path, "w", encoding="utf-8") as log:
        t0 = time.time()
        server = subprocess.Popen(["bash", "-c", c["run"] + " --host 127.0.0.1 --port " + PORT], cwd=folder, stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)
        threading.Thread(target=watch, daemon=True).start()
        try:
            while True:
                if server.poll() is not None:
                    return {**out, "problem": f"the server ended with {server.returncode}"}
                if time.time() - t0 > 900:
                    return {**out, "problem": "not ready after 15 minutes"}
                try:
                    if ask("/health", timeout=5).get("status") == "ok":
                        break
                except (OSError, ValueError):
                    time.sleep(1)
            out["ready_s"] = round(time.time() - t0, 1)
            slow = chat(ASK[0], 32)["predicted_per_second"] < 6  # also warms up; not counted
            rows = [chat(t, 48 if slow else 192) for t in (ASK[1:3] if slow else ASK[1:])]
            n, ms = sum(t["predicted_n"] for t in rows), sum(t["predicted_ms"] for t in rows)
            out["answer_tps"] = round(1000 * n / ms, 2)
            drafted = sum(t.get("draft_n", 0) for t in rows)
            if drafted:
                out["kept"] = round(sum(t.get("draft_n_accepted", 0) for t in rows) / drafted, 3)
            users = int((re.search(r"-np (\d+)", c["run"]) or [0, 1])[1])
            for name, size, skip in (("prompt4k_tps", 16000, 0), ("prompt16k_tps", 64000, 20000)):
                # the long one only where it does not take minutes, and where one user's part of the context holds it
                if name == "prompt16k_tps" and (out.get("prompt4k_tps", 0) < 60 or users > 1):
                    break
                t = chat(prose(os.path.join(work, "src", tree), size, skip), 16)
                out[name] = round(t["prompt_per_second"], 1)
                out[name.replace("_tps", "_tokens")] = t["prompt_n"]
            if users > 1:
                got = [None] * users
                each = [threading.Thread(target=lambda i=i: got.__setitem__(i, chat(ASK[i % len(ASK)], 192))) for i in range(users)]
                for t in each:
                    t.start()
                for t in each:
                    t.join()
                out["users_each_tps"] = [round(t["predicted_per_second"], 2) for t in got if t]
            out["ram_mib"] = ram_mib(server.pid)
            return out
        except (OSError, ValueError, KeyError) as e:
            return {**out, "problem": f"{type(e).__name__}: {str(e)[:200]}"}
        finally:
            stop.set()
            out["card_mib"] = most["card"]
            try:
                os.killpg(server.pid, signal.SIGTERM)
                server.wait(60)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    os.killpg(server.pid, signal.SIGKILL)
                except OSError:
                    pass


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    work, listed, pc = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3]
    only, tree, out = (sys.argv[sys.argv.index(k) + 1] if k in sys.argv else "" for k in ("--only", "--tree", "--out"))
    results = os.path.abspath(out or os.path.join(work, "out_page"))
    os.makedirs(results, exist_ok=True)
    path = os.path.join(results, "results.jsonl")
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            done = {(d["pc"], d["model"], d["name"]) for d in map(json.loads, f) if not d.get("problem")}
    with open(listed, encoding="utf-8") as f:
        todo = [c for c in json.load(f) if c["pc"] == pc and only in c["model"] + " " + c["name"]]
    t0, bad = time.time(), 0
    for i, c in enumerate(todo):
        if (c["pc"], c["model"], c["name"]) in done:
            continue
        r = one(work, c, os.path.join(results, f"{c['model']}_{re.sub('[^a-z0-9]+', '_', c['name'].lower())}.log"), tree)
        bad += "problem" in r
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"pc": c["pc"], "model": c["model"], "name": c["name"], **r}) + "\n")
        print(f"[{(time.time() - t0) / 60:5.1f} min] {i + 1}/{len(todo)} {c['model']}, {c['name']}: {json.dumps(r)}", flush=True)
        time.sleep(3)
    print(f"page_commands: finished, {bad} problems", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
