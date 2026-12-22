#!/usr/bin/env python3
"""Greedy decoding with the draft layer equals greedy decoding without it: two llama-server runs of one GGUF, the
second with `--spec-type draft-mtp`, the same prompts (token ids) at temperature 0, one request at a time. Prints
each prompt's result, the drafted and accepted tokens (the server's timings) and the acceptance rate; ends with 0
when every prompt's tokens are equal and the draft layer drafted.

    check_mtp_greedy.py --server LLAMA_SERVER --model GGUF [--n-predict 48] [--draft-max 3] [--negative-override KV]
        [-- extra llama-server args]

--negative-override KEY=TYPE:VALUE runs the second server with that --override-kv as well, a different target: the
comparison must then fail (the negative control of the check). Standard library only.
"""

import argparse
import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def prompts() -> list[tuple[str, list[int]]]:
    out = []
    for n in (6, 13, 31, 61):
        out.append((f"p{n}", [1] + [(i * 7919 + n * 104729) % 5000 + 1000 for i in range(n - 1)]))
    return out


def post(port: int, path: str, body: dict, timeout: float = 600.0) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def run(server: str, model: str, extra: list[str], n_predict: int, log_path: str) -> list[dict]:
    port = free_port()
    cmd = [server, "-m", model, "--port", str(port), "--host", "127.0.0.1", "-np", "1", "-c", "2048", "-t", "8"] + extra
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.time() + 300
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"llama-server ended with {proc.returncode}, see {log_path}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                        if r.status == 200:
                            break
                except (urllib.error.URLError, ConnectionError, TimeoutError):
                    pass
                if time.time() > deadline:
                    raise RuntimeError(f"llama-server not ready in 300 s, see {log_path}")
                time.sleep(0.5)
            results = []
            for pid, ids in prompts():
                r = post(port, "/completion", {
                    "prompt": ids, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "cache_prompt": False,
                    "return_tokens": True, "ignore_eos": True,
                })
                t = r.get("timings", {})
                results.append({"id": pid, "tokens": r["tokens"], "draft_n": t.get("draft_n", 0),
                                "draft_n_accepted": t.get("draft_n_accepted", 0)})
            return results
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-predict", type=int, default=48)
    ap.add_argument("--draft-max", type=int, default=3)
    ap.add_argument("--negative-override", default=None)
    ap.add_argument("--log-prefix", default="mtp_greedy")
    ap.add_argument("--save", default=None, help="write both runs' prompts and tokens to this JSON file")
    ap.add_argument("extra", nargs="*")
    a = ap.parse_args()

    plain = run(a.server, a.model, a.extra, a.n_predict, a.log_prefix + "_plain.log")
    spec_args = a.extra + ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(a.draft_max)]
    if a.negative_override:
        spec_args += ["--override-kv", a.negative_override]
    spec = run(a.server, a.model, spec_args, a.n_predict, a.log_prefix + "_mtp.log")

    n_equal = n_draft = n_acc = 0
    for p, s in zip(plain, spec):
        same = p["tokens"] == s["tokens"]
        n_equal += int(same)
        n_draft += s["draft_n"]
        n_acc += s["draft_n_accepted"]
        first = next((i for i, (x, y) in enumerate(zip(p["tokens"], s["tokens"])) if x != y), None)
        print(f"{p['id']:4s} {len(p['tokens']):3d} tokens  {'equal' if same else f'DIFFER from {first}'}  "
              f"drafted {s['draft_n']:3d} accepted {s['draft_n_accepted']:3d}")
    if a.save:
        with open(a.save, "w") as f:
            json.dump({"prompts": [{"id": pid, "ids": ids} for pid, ids in prompts()], "plain": plain, "mtp": spec}, f)
    rate = n_acc / n_draft if n_draft else 0.0
    print(f"{n_equal}/{len(plain)} prompts equal with draft-mtp (n_max {a.draft_max}); drafted {n_draft}, "
          f"accepted {n_acc}, acceptance {rate:.3f}")
    return 0 if n_equal == len(plain) and n_draft > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
