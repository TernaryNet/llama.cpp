#!/usr/bin/env python3
"""experts_drive.py OUT NAME --server BIN --model FILE --ram MIB[,MIB...] [options] -- answers and prompts with experts on the drive.

A mixture-of-experts model that is larger than the RAM: `--experts-ram N` of llama-server keeps N MiB of experts in RAM and reads
the others from the model file when they are needed (docs/experts-from-drive.md). This program starts the server once for each
N, asks a few ordinary questions, then sends two long texts, and writes one line of JSON for each request: the speed, the experts
read, the MiB for each token, how long the threads waited, the clocks of the graphics card meanwhile.

  --ram LIST     MiB for the experts. `auto` leaves the choice to the server, `all` keeps them all in RAM, `mapped` is the
                 mapped file without this feature, for the comparison: its pages are dropped from the page cache before it starts
  --ple FILE     a table in a file of its own          --table         the model has its table inside (it stays in RAM)
  --threads N    threads that compute                  --ub N          tokens of a long prompt computed at once (default 2048)
  --ctx N        context (default 20480)               --answers N     questions (default 6; the first two fill the memory)
  --tokens N     length of an answer (default 192)     --prompts LIST  length of the long texts in characters (default 4000,32000)
  --alone        the processor alone, no card          --flags "..."   more for the server
  --same         compare the texts of the runs, all with --no-op-offload: otherwise the card computes long steps of the mapped
                 file and rounds them differently
  --tag TEXT     what was built, for the results

A run with a number that does not show the line "stay in the file" in the server's log, or no experts read, is marked and its
speeds are not written: then the experts were all in RAM. Needs Linux. Python's standard library only."""
import argparse
import ctypes
import hashlib
import json
import mmap
import os
import re
import shlex
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import drive  # noqa: E402  (the files beside this one)
import page_commands  # noqa: E402
import run_corners  # noqa: E402

READ = re.compile(r"(prompt|answer): experts read = (\d+) of (\d+), ([\d.]+) GiB, ([\d.]+) MiB per token, the threads waited ([\d.]+) ms")
STAY = re.compile(r"(\d+) stacks of experts, ([\d.]+) GiB, stay in the file, ([\d.]+) GiB of RAM for those used last(.*)")


def cached(path, pages=4096):
    """The share of a file that is in the page cache, from a sample of its pages."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype, libc.mmap.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.mincore.argtypes, libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p], [ctypes.c_void_p, ctypes.c_size_t]
    size = os.path.getsize(path)
    fd = os.open(path, os.O_RDONLY)
    try:
        at = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        if at in (None, ctypes.c_void_p(-1).value):
            return None
        n = (size + 4095) // 4096
        seen = ctypes.create_string_buffer(n)
        bad = libc.mincore(at, size, seen)
        libc.munmap(at, size)
        return None if bad else round(sum(seen.raw[i] & 1 for i in range(0, n, max(1, n // pages))) / len(range(0, n, max(1, n // pages))), 3)
    finally:
        os.close(fd)


class Card(threading.Thread):
    """Clocks, load and memory of the first card, five times a second."""

    def __init__(self):
        super().__init__(daemon=True)
        self.rows, self.p = [], None
        try:
            self.p = subprocess.Popen(["nvidia-smi", "-i", "0", "--query-gpu=clocks.sm,clocks.mem,utilization.gpu,memory.used,power.draw", "--format=csv,noheader,nounits", "-lms", "200"],
                                      stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            self.start()
        except OSError:
            pass

    def run(self):
        for line in self.p.stdout:
            try:
                self.rows.append((time.time(), *[float(x) for x in line.split(",")]))
            except ValueError:
                continue

    def since(self, t):
        rows = [r for r in self.rows if r[0] >= t]
        if not rows:
            return {}
        return {"sm_mhz": round(statistics.median(r[1] for r in rows)), "mem_mhz": round(statistics.median(r[2] for r in rows)), "card_busy": round(statistics.mean(r[3] for r in rows)), "card_mib": round(max(r[4] for r in rows))}

    def close(self):
        if self.p:
            self.p.kill()
            self.p.wait()


def chat(text, tokens, effort):
    body = {"messages": [{"role": "user", "content": text}], "max_tokens": tokens, "temperature": 0, "cache_prompt": False}
    if effort:
        body["reasoning_effort"] = effort
    r = page_commands.ask("/v1/chat/completions", body)
    m = r["choices"][0]["message"]
    return r["timings"], hashlib.md5(((m.get("reasoning_content") or "") + (m.get("content") or "")).encode()).hexdigest()[:8]


def command(o, ram):
    c = [o.server, "-m", o.model]
    if o.ple:
        c += ["--ple", o.ple]
    c += ["-ngl", "0", "-dev", "none"] if o.alone else ["-ngl", "999", "-fit", "off", "-fa", "on", "-ot", "ffn_.*_exps=CPU"]
    if (o.ple or o.table) and not o.alone:
        c += ["-ot", "per_layer_token_embd=CPU"]
    if ram == "mapped":
        c += ["--experts-ram", "0", "--no-repack"]
    else:
        c += ["--experts-ram", {"auto": "-1", "all": "0"}.get(ram, ram)]
        c += [] if o.alone else ["--no-host"]
    c += ["--threads", str(o.threads), "-c", str(o.ctx), "-np", "1", "-b", str(o.ub), "-ub", str(o.ub), "--cache-ram", "0", "--ctx-checkpoints", "1", "--jinja", "-lv", "4"]
    if o.same:
        c += ["--no-op-offload"]
    return c + shlex.split(o.flags) + ["--host", "127.0.0.1", "--port", page_commands.PORT]


def files_of(o):
    return run_corners.parts_of(o.model) + ([o.ple] if o.ple else [])


def one(o, ram, write):
    log_path = os.path.join(o.out, "logs", f"drive_{o.name}_{ram}{'_alone' if o.alone else ''}.log")
    base = {"same": True} if o.same else {}
    base |= {"model": o.name, "experts_ram": ram, "alone": o.alone, "ub": o.ub, "threads": o.threads, "build": o.tag}
    run_corners.forget(files_of(o))
    shares = [s for s in (cached(p) for p in files_of(o)) if s is not None]
    base["cached_before"] = max(shares) if shares else None
    try:  # a server that an earlier run left behind would answer in place of ours
        page_commands.ask("/health", timeout=5)
        return write({**base, "problem": "another server answers on port " + page_commands.PORT})
    except (OSError, ValueError):
        pass
    card, cmd = Card(), command(o, ram)
    with open(log_path, "w", encoding="utf-8") as log:
        log.write(shlex.join([os.path.basename(x) if os.path.sep in x else x for x in cmd]) + "\n")
        log.flush()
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
            seen = STAY.search(open(log_path, encoding="utf-8", errors="replace").read())
            base.update({"ready_s": round(time.time() - t0), "experts_gib": float(seen[2]) if seen else None, "ram_gib": float(seen[3]) if seen else None, "around_cache": bool(seen) and "page cache" not in seen[4]})
            if ram.isdigit() and not seen:
                return write({**base, "problem": "the experts did not stay in the file"})
            repo, effort = os.path.dirname(os.path.dirname(HERE)), o.effort
            asked = [("answer", q, o.tokens) for q in drive.QUESTIONS[: o.answers]] + [("prompt", page_commands.prose(repo, n, 50000 * i), 24) for i, n in enumerate(o.prompts)]
            for i, (kind, text, tokens) in enumerate(asked):
                at, before = os.path.getsize(log_path), drive.usage(server.pid)
                t = time.time()
                try:
                    timing, mark = chat(text, tokens, effort)
                except urllib.error.HTTPError as e:
                    if not effort or e.code not in (400, 500):
                        raise
                    effort = ""  # this model's template does not know the word
                    timing, mark = chat(text, tokens, effort)
                time.sleep(0.5)  # the server writes its lines after the answer
                after = drive.usage(server.pid)
                with open(log_path, encoding="utf-8", errors="replace") as f:
                    f.seek(at)
                    lines = {m[1]: m for m in READ.finditer(f.read())}
                row = {**base, "kind": kind, "number": i + 1, "effort": effort or "the model's default", "text": mark,
                       "prompt_n": timing["prompt_n"], "prompt_tps": round(timing["prompt_per_second"], 2), "answer_n": timing["predicted_n"], "answer_tps": round(timing["predicted_per_second"], 3),
                       "read_gb": round(after[0] - before[0], 2), "programs_s": round(after[1] - before[1], 1), "system_s": round(after[2] - before[2], 1), **card.since(t)}
                for part, m in lines.items():
                    row[part + "_experts"] = {"read": int(m[2]), "used": int(m[3]), "gib": float(m[4]), "mib_per_token": float(m[5]), "waited_ms": float(m[6])}
                if ram.isdigit() and not lines:
                    row["problem"] = "no experts were read from the file"
                write(row)
            return write({**base, "kind": "memory", "ram_mib": page_commands.ram_mib(server.pid)})
        except (OSError, ValueError, KeyError) as e:
            return write({**base, "problem": f"{type(e).__name__}: {e}"[:160]})
        finally:
            try:
                os.killpg(server.pid, signal.SIGKILL)
            except OSError:
                pass
            server.wait()
            card.close()


def options(more=None):
    ap = argparse.ArgumentParser(description=(more or __doc__).split("\n")[0], epilog="More at the top of the file.")
    ap.add_argument("out")
    ap.add_argument("name")
    for k in ("server", "model", "ram"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--ple")
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--alone", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--ub", type=int, default=2048)
    ap.add_argument("--ctx", type=int, default=20480)
    ap.add_argument("--answers", type=int, default=6)
    ap.add_argument("--tokens", type=int, default=192)
    ap.add_argument("--prompts", type=lambda s: [int(x) for x in s.split(",") if x], default=[4000, 32000])
    ap.add_argument("--flags", default="")
    ap.add_argument("--same", action="store_true")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--tag", default="")
    ap.add_argument("--drafter", default="")
    o = ap.parse_args()
    os.makedirs(os.path.join(o.out, "logs"), exist_ok=True)
    o.threads = o.threads or len(run_corners.cores_to_use())
    return o


def main():
    o = options()
    table = {}

    def write(row):
        with open(os.path.join(o.out, "experts_drive.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        table.setdefault(row["experts_ram"], []).append(row)
        if row.get("problem"):
            print(f"!! {o.name} {row['experts_ram']}: {row['problem']}", flush=True)
        return row

    for ram in o.ram.split(","):
        one(o, ram, write)
        rows = [r for r in table.get(ram, []) if not r.get("problem")]
        # the first two answers fill the memory; they do not count
        tps = [r["answer_tps"] for r in rows if r.get("kind") == "answer" and r["number"] > 2]
        mib = [r["answer_experts"]["mib_per_token"] for r in rows if r.get("kind") == "answer" and r["number"] > 2 and "answer_experts" in r]
        mhz = [r["sm_mhz"] for r in rows if r.get("kind") == "answer" and "sm_mhz" in r]
        prompts = " ".join(f"{r['prompt_n']}: {r['prompt_tps']:.0f}" for r in rows if r.get("kind") == "prompt")
        head = next((r for r in rows if "ready_s" in r), {})
        print(f"{o.name}{' alone' if o.alone else ''}, experts-ram {ram} ({head.get('ram_gib')} of {head.get('experts_gib')} GiB): answers {len(tps) / sum(1 / x for x in tps) if tps else 0:.2f}, "
              f"{statistics.mean(mib) if mib else 0:.0f} MiB a token; prompts {prompts or '-'}; card {round(statistics.median(mhz)) if mhz else '-'} MHz", flush=True)
    if o.same:
        texts = {ram: [r["text"] for r in rows if "text" in r] for ram, rows in table.items()}
        first = next(iter(texts.values()))
        for ram, t in texts.items():
            print(f"{o.name}, experts-ram {ram}: {sum(a == b for a, b in zip(first, t))} of {len(first)} texts as with {o.ram.split(',')[0]}", flush=True)
        return 0 if first and all(t == first for t in texts.values()) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
