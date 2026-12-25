#!/usr/bin/env python3
"""serve_test.py OUT.jsonl NAME -- llama-server ARGS...: speeds of a real chat, with or without a draft model.

Starts the server, asks six short questions one after the other, and writes one line with the server's own timings: tokens a
second for prompts and answers, and how many drafted tokens were kept. Python's standard library only."""
import json
import subprocess
import sys
import time
import urllib.request

ASK = [
    "Explain in about 200 words how a refrigerator works.",
    "Write a Python function that returns the longest common subsequence of two strings, with a short docstring.",
    "Translate into French: The library opens at nine, but the reading room stays closed until noon on Mondays.",
    "A train leaves at 14:05 and arrives at 17:50, with a stop of 25 minutes. How long does it move? Show the steps.",
    "Write a short story of about 150 words about a lighthouse keeper who finds a letter.",
    "List the steps to replace the inner tube of a bicycle wheel.",
]


def main():
    if len(sys.argv) < 5 or sys.argv[3] != "--":
        sys.exit(__doc__)
    out, name, cmd = sys.argv[1], sys.argv[2], sys.argv[4:]
    port = "18081"
    log = open(out + "." + name + ".log", "w", encoding="utf-8")
    server = subprocess.Popen(cmd + ["--host", "127.0.0.1", "--port", port], stdout=log, stderr=log)

    def ask(path, body=None, timeout=900):
        request = urllib.request.Request("http://127.0.0.1:" + port + path, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=timeout) as r:
            return json.loads(r.read())

    try:
        for _ in range(450):
            if server.poll() is not None:
                print(name + ": the server ended with", server.returncode)
                return 1
            try:
                if ask("/health", timeout=5).get("status") == "ok":
                    break
            except (OSError, ValueError):
                time.sleep(2)
        rows = []
        # the first question warms up and is not counted
        for i, text in enumerate(ASK[:1] + ASK):
            r = ask("/v1/chat/completions", {"messages": [{"role": "user", "content": text}], "max_tokens": 256, "temperature": 0})
            if i:
                rows.append(r["timings"])
        n = sum(t["predicted_n"] for t in rows)
        ms = sum(t["predicted_ms"] for t in rows)
        result = {"name": name, "answer_tps": round(1000 * n / ms, 2), "tokens": n, "each": [round(t["predicted_per_second"], 2) for t in rows], "prompt_tps": round(1000 * sum(t["prompt_n"] for t in rows) / sum(t["prompt_ms"] for t in rows), 1), "drafted": sum(t.get("draft_n", 0) for t in rows), "kept": sum(t.get("draft_n_accepted", 0) for t in rows)}
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")
        print(json.dumps(result))
        return 0
    finally:
        server.terminate()
        try:
            server.wait(60)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    sys.exit(main())
