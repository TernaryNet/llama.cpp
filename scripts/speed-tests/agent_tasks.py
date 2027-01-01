#!/usr/bin/env python3
"""agent_tasks.py OUT --server BIN --model FILE [options] -- a few everyday jobs for an agent, written down step by step.

Each job starts with a folder of files and one request. The model works in a loop: it thinks, calls a tool (list, read, write, edit,
search, run), sees the result, and goes on until it answers without a call. For each step the record holds what the server counted
(tokens read anew, tokens already known, tokens written) and how long the tools took. With that, the time of the same job can be
worked out for any computer whose speeds are known, and the whole conversation can be shown. OUT/agent/EFFORT/JOB.json holds the
record, OUT/agent/EFFORT/JOB/ the files as the model left them.

  --jobs LIST    bug, game, sales, guide, notes (default: all)     --ple FILE     a table in a file of its own
  --flags "..."  more for the server                               --effort LIST  reasoning efforts that the model knows, all jobs for each (default low)
  --steps N      most steps of a job (default 80)                  --minutes N    most minutes of a job (default 30)
  --tag TEXT     what was built, for the record                    --name TEXT    the model's name, for the record

The commands of the model run in the job's folder, with a time limit, without a sandbox: use a machine that holds nothing else.
Needs Linux, Python's standard library, and node for the game. The files of all jobs are made here, except those of `guide`: the
examples of this repository."""
import argparse
import csv
import datetime
import hashlib
import io
import json
import os
import random
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = "18083"
SYSTEM = ("You are a careful assistant that works in the user's folder with the tools given. Look before you change something, check your work with the tools, "
          "and finish with a short summary of what you did. Paths are relative to the folder.")

# ------------------------------------------------------------------------------------------------------------ the jobs
SHOP = {
    "shop/__init__.py": '"""A very small shop: prices in cents, a cart, discounts, invoices."""\n',
    "shop/money.py": '''"""Amounts are whole cents."""


def parse(text):
    """'12.5' -> 1250, '1,299.90' -> 129990"""
    whole, _, part = text.replace(",", "").partition(".")
    return int(whole) * 100 + int(part or 0)


def show(cents):
    sign = "-" if cents < 0 else ""
    return f"{sign}{abs(cents) // 100}.{abs(cents) % 100:02d}"


def percent(cents, rate):
    """rate percent of an amount, rounded half up"""
    return int(cents * rate / 100)
''',
    "shop/discounts.py": '''"""Discounts that a cart can have. Each gives the cents to take off."""
import datetime

from shop import money


class Voucher:
    def __init__(self, code, rate, last_day):
        self.code, self.rate, self.last_day = code, rate, last_day

    def valid(self, today):
        return today < self.last_day

    def off(self, subtotal, today):
        return money.percent(subtotal, self.rate) if self.valid(today) else 0


class Bulk:
    """From `count` pieces of one article on, `rate` percent off that line."""

    def __init__(self, count, rate):
        self.count, self.rate = count, rate

    def off_line(self, price, pieces):
        return money.percent(price * pieces, self.rate) if pieces > self.count else 0


def summer(year):
    return Voucher("SUMMER", 15, datetime.date(year, 8, 31))
''',
    "shop/cart.py": '''from shop import money


class Cart:
    def __init__(self, lines=[], bulk=None):
        self.lines, self.bulk, self.vouchers = lines, bulk, []

    def add(self, name, price, pieces=1):
        for line in self.lines:
            if line["name"] == name and line["price"] == price:
                line["pieces"] += pieces
                return
        self.lines.append({"name": name, "price": price, "pieces": pieces})

    def subtotal(self):
        total = 0
        for line in self.lines:
            total += line["price"] * line["pieces"]
            if self.bulk:
                total -= self.bulk.off_line(line["price"], line["pieces"])
        return total

    def total(self, today):
        """Vouchers come after bulk discounts, one after the other, each on what is left."""
        left = self.subtotal()
        for v in self.vouchers:
            left -= v.off(self.subtotal(), today)
        return left

    def text(self, today):
        rows = [f"{x['pieces']:>3} x {x['name']:<24}{money.show(x['price'] * x['pieces']):>10}" for x in self.lines]
        return "\\n".join(rows + ["-" * 40, f"{'total':<30}{money.show(self.total(today)):>10}"])
''',
    "tests/__init__.py": "",
    "tests/test_money.py": '''import unittest

from shop import money


class Money(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(money.parse("12.50"), 1250)
        self.assertEqual(money.parse("1,299.90"), 129990)

    def test_parse_one_digit(self):
        self.assertEqual(money.parse("12.5"), 1250)

    def test_show(self):
        self.assertEqual(money.show(5), "0.05")
        self.assertEqual(money.show(-1250), "-12.50")

    def test_percent_rounds_half_up(self):
        self.assertEqual(money.percent(1250, 15), 188)
        self.assertEqual(money.percent(1230, 15), 185)


if __name__ == "__main__":
    unittest.main()
''',
    "tests/test_cart.py": '''import datetime
import unittest

from shop import discounts
from shop.cart import Cart

DAY = datetime.date(2026, 8, 31)


class Carts(unittest.TestCase):
    def test_empty_cart_is_empty(self):
        Cart().add("bell", 990)
        self.assertEqual(Cart().subtotal(), 0)

    def test_same_article_is_one_line(self):
        c = Cart([])
        c.add("tube", 690)
        c.add("tube", 690, 2)
        self.assertEqual([x["pieces"] for x in c.lines], [3])

    def test_bulk_from_ten_pieces(self):
        c = Cart([], bulk=discounts.Bulk(10, 10))
        c.add("brake pad", 800, 10)
        self.assertEqual(c.subtotal(), 7200)

    def test_voucher_on_its_last_day(self):
        c = Cart([])
        c.add("helmet", 8000)
        c.vouchers.append(discounts.summer(2026))
        self.assertEqual(c.total(DAY), 6800)

    def test_two_vouchers_one_after_the_other(self):
        c = Cart([])
        c.add("frame", 100000)
        c.vouchers += [discounts.Voucher("A", 10, DAY), discounts.Voucher("B", 10, DAY)]
        self.assertEqual(c.total(datetime.date(2026, 8, 1)), 81000)


if __name__ == "__main__":
    unittest.main()
''',
    "README.md": "# shop\n\nPrices, carts and discounts for a small bicycle shop. Run the tests with `python3 -m unittest discover -s tests -t .`\n",
}

NOTES = """Pancakes: 250 g flour, 3 eggs, 500 ml milk, a pinch of salt. Rest the batter for 20 minutes. Medium heat.
Call the plumber about the kitchen tap, it drips again. Ask for a price first.
Meeting 12 March, garden club: new tools for the shed, Petra brings the list. Next time at the library.
Lisbon in May: tram 28 early in the morning, pastries in Belem, the tile museum is closed on Mondays.
Book tip from Sam: The Left Hand of Darkness. Also something about octopuses.
Tomato soup: roast 1 kg tomatoes with garlic for 40 min at 200 C, blend with stock, basil at the end.
Bike: chain replaced at 4,200 km. Brake pads front still fine. Tyre pressure 4.5 bar.
Ideas for Mia's birthday: a climbing afternoon, a telescope, or a day at the sea.
Meeting 9 April, garden club: compost delivered on the 20th, each plot gets two barrows. Rota for watering in summer.
Router: restart it if the light is orange. The new password is in the blue folder.
Lentil salad: 200 g green lentils, one shallot, parsley, mustard dressing, feta on top. Better the next day.
Packing list for hiking: rain jacket, map, 2 l of water, plasters, hat, head torch, snacks.
Dentist on 3 June at 10:30. Bring the insurance card.
Porto, two days: bridge at sunset, the bookshop opens at 9:30, take the boat up the river if the weather is good.
Bike: rear wheel has a loose spoke on the left side. True it or take it to the shop.
Film list: Paterson, Spirited Away, The Third Man, Paddington 2.
Meeting 14 May, garden club: open day on 21 June. Lemonade, seed swap, tour of the beehives. I do the posters.
Bread: 500 g flour, 350 g water, 10 g salt, 3 g yeast. Overnight in the fridge, 45 min at 230 C with the lid on for the first 30.
Heating: the pressure was at 0.8, filled it up to 1.6. Write down if it drops again.
Train to the lakes: 8:12 from platform 4, change in the valley, arrive 11:05. Last one back at 19:40.
Gift for Jonas: that coffee grinder he looked at, or tickets for the jazz evening.
Curry for eight: 2 kg potatoes and cauliflower, 4 tins of coconut milk, yellow paste, lime, rice. Start at five.
Bike: new lights ordered, the old rear light only works when it is shaken.
Library books due on 18 August: two travel guides and the one about bees.
Meeting 11 June, garden club: final plan for the open day. Tables from the school, music from Ana's nephew, rain plan is the hall.
Lake cabin: key is under the third stone. Bring bed sheets, the stove needs small wood.
Electricity meter on 1 July: 48213. On 1 January it was 46020.
Plum cake: 1 kg plums, yeast dough, sugar and cinnamon on top, 35 min at 190 C.
Words I liked: petrichor, susurrus, sonder, gloaming.
Madrid with the night train: the Prado is free from six to eight in the evening. Reserve couchettes early.
Window in the bathroom does not close well when it is humid. Sand the lower edge in summer.
Podcast about the history of maps, episode 14 is the one about invented islands.
Meeting 9 July, garden club: open day was a success, 140 visitors, 312 in the donation box. New fence next year.
Pickled onions: 3 red onions, 200 ml vinegar, 200 ml water, 2 spoons of sugar, 1 of salt. Ready after an hour.""".split("\n")


def write_all(folder, files):
    for name, text in files.items():
        path = os.path.join(folder, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)


def make_notes(folder):
    rng = random.Random(3)
    for i, text in enumerate(NOTES):
        write_all(folder, {f"note_{rng.randrange(10**7):07d}.txt": text.replace(". ", ".\n") + "\n"})


def make_sales(folder):
    rng, rows = random.Random(11), []
    goods = [("city bike", 649.0, 3), ("gravel bike", 1590.0, 2), ("kids bike 20 inch", 289.0, 2), ("helmet", 79.9, 9), ("inner tube", 6.9, 30), ("chain", 24.5, 12), ("lock", 54.0, 10), ("light set", 39.9, 11), ("service", 69.0, 16), ("rain jacket", 89.0, 5)]
    season = [0.5, 0.6, 1.0, 1.5, 1.8, 1.7, 1.3, 1.1, 1.0, 0.7, 0.6, 0.9]
    day = datetime.date(2026, 1, 2)
    number = 1000
    while day.year == 2026:
        for _ in range(rng.choices([0, 1, 2, 3, 4], [3, 4, 4, 2, 1])[0] if rng.random() < season[day.month - 1] / 1.2 else 0):
            name, price, _ = rng.choices(goods, [g[2] for g in goods])[0]
            pieces = 1 if price > 200 else rng.choice([1, 1, 1, 2, 2, 4])
            number += 1
            rows.append([str(number), day.isoformat() if rng.random() < 0.85 else day.strftime("%d.%m.%Y"), name if rng.random() < 0.9 else name.upper() + " ", str(pieces) if rng.random() < 0.98 else "", f"{price:.2f}" if rng.random() < 0.9 else f"{price:.2f}".replace(".", ","), rng.choice(["shop", "shop", "web"])])
            if name == "gravel bike" and day.month in (9, 10) and rng.random() < 0.7:
                number += 1
                rows.append([str(number), day.isoformat(), name, "-1", f"{price:.2f}", "web"])
            if rng.random() < 0.02:
                rows.append(list(rows[-1]))
        day += datetime.timedelta(days=1)
    out = io.StringIO()
    csv.writer(out, delimiter=";", lineterminator="\n").writerows([["order", "date", "article", "pieces", "price", "channel"]] + rows)
    write_all(folder, {"sales.csv": out.getvalue()})


def make_guide(folder):
    examples = os.path.join(os.path.dirname(os.path.dirname(HERE)), "examples")
    for name in ("simple", "simple-chat", "batched", "embedding", "save-load-state", "lookup", "speculative-simple", "gguf", "eval-callback"):
        if os.path.isdir(os.path.join(examples, name)):
            shutil.copytree(os.path.join(examples, name), os.path.join(folder, name))


def marks(folder):
    return sorted(hashlib.md5(open(os.path.join(d, n), "rb").read()).hexdigest() for d, _, names in os.walk(folder) for n in names if n.endswith(".txt"))


def size(folder, name):
    p = os.path.join(folder, name)
    return os.path.getsize(p) if os.path.exists(p) else 0


def code(folder, *cmd):
    return subprocess.run(cmd, cwd=folder, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120, check=False).returncode


def check_bug(folder, _):
    write_all(folder, {k: v for k, v in SHOP.items() if k.startswith("tests/")})
    return code(folder, sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", ".") == 0


def check_game(folder, _):
    path = os.path.join(folder, "game.html")
    if size(folder, "game.html") < 3000:
        return False
    script = "\n".join(re.findall(r"<script[^>]*>(.*?)</script>", open(path, encoding="utf-8").read(), re.S))
    write_all(folder, {".check.js": script})
    good = bool(script.strip()) and code(folder, "node", "--check", ".check.js") == 0
    os.unlink(os.path.join(folder, ".check.js"))
    return good


JOBS = {
    "bug": ("Fix a bug", "Some tests of this project fail. Find out why, repair the code and not the tests, and tell me in a few sentences what was wrong.", lambda d: write_all(d, SHOP), check_bug),
    "game": ("Build a small game", "Make me a breakout game in one file, game.html: a paddle, a ball, bricks in different colours, a score, three lives and three levels. It should work with the keyboard, the mouse and touch, "
             "and look nice. No libraries. Node is installed, so check that the script has no mistakes.", lambda d: None, check_game),
    "sales": ("Turn a spreadsheet into a report", "sales.csv has the orders of my bicycle shop from 2026. Some rows are messy. Clean them up, then write report.html for me: sales by month with a chart, the best articles, "
              "shop against web, and anything that I should look into. One page, no libraries, and please tell me which rows you changed or left out.", make_sales, lambda d, _: size(d, "report.html") > 1500),
    "guide": ("Explain an unknown project", "I am new to this project. Read the example programs in this folder and write GUIDE.md for me: what each one does, which functions of the library they share and what those do, in which order "
              "I should read them, and three small exercises to start with. Name files and functions exactly.", make_guide, lambda d, _: size(d, "GUIDE.md") > 2500),
    "notes": ("Tidy up a year of notes", "These are my notes of the last year, with useless file names. Sort them into folders by topic, give each file a clear name, and write index.md with one line for each note. "
              "Do not change what is in the notes.", make_notes, lambda d, before: marks(d) == before and size(d, "index.md") > 800 and not [n for n in os.listdir(d) if n.startswith("note_")]),
}


# ----------------------------------------------------------------------------------------------------------- the tools
def tool(name, what, **fields):
    return {"type": "function", "function": {"name": name, "description": what, "parameters": {"type": "object", "properties": {k: {"type": t, "description": d} for k, (t, d, _) in fields.items()}, "required": [k for k, v in fields.items() if v[2]]}}}


TOOLS = [
    tool("list_files", "List the files below a folder with their sizes.", path=("string", "folder, default the whole project", False)),
    tool("read_file", "Read a text file, with line numbers.", path=("string", "the file", True), first=("integer", "first line, default 1", False), last=("integer", "last line, default 400 lines after the first", False)),
    tool("write_file", "Write a whole file. Folders are made when they are missing.", path=("string", "the file", True), content=("string", "its text", True)),
    tool("edit_file", "Replace one piece of text in a file. The old text has to occur exactly once.", path=("string", "the file", True), old=("string", "text to replace", True), new=("string", "text to put there", True)),
    tool("search", "Find a regular expression in all files below a folder.", pattern=("string", "the expression", True), path=("string", "folder, default the whole project", False)),
    tool("run", "Run a command with bash in the project's folder and get its output. It is stopped after 60 seconds.", command=("string", "the command", True)),
]
MOST = 12000  # characters of a result


def inside(folder, path):
    p = os.path.realpath(os.path.join(folder, path or "."))
    if p != folder and not p.startswith(folder + os.sep):
        raise ValueError("this path is outside the folder")
    return p


def use(folder, name, a):
    if name == "list_files":
        top = inside(folder, a.get("path"))
        found = sorted(os.path.relpath(os.path.join(d, n), folder) for d, dirs, names in os.walk(top) for n in names if "/." not in d[len(folder):])
        return "\n".join(f"{p}  ({os.path.getsize(os.path.join(folder, p))} bytes)" for p in found[:500]) or "no files"
    if name == "read_file":
        with open(inside(folder, a["path"]), encoding="utf-8", errors="replace") as f:
            lines = f.read().split("\n")
        first = max(1, int(a.get("first") or 1))
        last = min(len(lines), int(a.get("last") or first + 399))
        return "\n".join(f"{i:>4}  {lines[i - 1]}" for i in range(first, last + 1)) + (f"\n({len(lines)} lines in all)" if last < len(lines) else "")
    if name == "write_file":
        write_all(folder, {os.path.relpath(inside(folder, a["path"]), folder): a["content"]})
        return f"wrote {a['path']}, {len(a['content'].encode())} bytes"
    if name == "edit_file":
        p = inside(folder, a["path"])
        with open(p, encoding="utf-8") as f:
            text = f.read()
        n = text.count(a["old"])
        if n != 1:
            return f"not changed: the old text occurs {n} times"
        with open(p, "w", encoding="utf-8") as f:
            f.write(text.replace(a["old"], a["new"]))
        return f"changed {a['path']}"
    if name == "search":
        found = []
        for d, _, names in os.walk(inside(folder, a.get("path"))):
            for n in sorted(names):
                with open(os.path.join(d, n), encoding="utf-8", errors="replace") as f:
                    found += [f"{os.path.relpath(os.path.join(d, n), folder)}:{i}: {line.rstrip()[:200]}" for i, line in enumerate(f, 1) if re.search(a["pattern"], line)]
        return "\n".join(found[:120]) + (f"\n({len(found)} in all)" if len(found) > 120 else "") if found else "nothing found"
    if name == "run":
        p = subprocess.Popen(["bash", "-c", a["command"]], cwd=folder, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True, env={"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": folder, "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1"})
        try:
            out, _ = p.communicate(timeout=60)
            end = f"(exit code {p.returncode})"
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            out, _ = p.communicate()
            end = "(stopped after 60 seconds)"
        return (out.decode("utf-8", "replace").rstrip() + "\n" + end).lstrip()
    return f"there is no tool {name}"


def ask(path, body=None, timeout=3600):
    request = urllib.request.Request("http://127.0.0.1:" + PORT + path, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise ValueError(f"{e.code}: {e.read().decode('utf-8', 'replace')[:300]}") from None


def job(o, name, effort):
    title, request, make, check = JOBS[name]
    folder = os.path.realpath(os.path.join(o.out, "agent", effort, name))
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    make(folder)
    before, hide = marks(folder), lambda s: s.replace(folder, "~/project")
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": request}]
    record = {"job": name, "title": title, "request": request, "model": o.name, "build": o.tag, "effort": effort, "steps": []}
    t0, answer = time.time(), None
    while answer is None and len(record["steps"]) < o.steps and time.time() - t0 < 60 * o.minutes:
        r = ask("/v1/chat/completions", {"messages": messages, "tools": TOOLS, "max_tokens": 24000, "temperature": o.temp, "top_p": o.top_p, "top_k": o.top_k, "seed": 7, "cache_prompt": True, "reasoning_effort": effort})
        m, t = r["choices"][0]["message"], r["timings"]
        step = {k: t.get(k) for k in ("cache_n", "prompt_n", "prompt_ms", "predicted_n", "predicted_ms")}
        step.update(thinking=hide(m.get("reasoning_content") or ""), text=hide(m.get("content") or ""), calls=[])
        messages.append({k: v for k, v in m.items() if k in ("role", "content", "reasoning_content", "tool_calls") and v})
        for c in m.get("tool_calls") or []:
            f, t1 = c["function"], time.time()
            try:
                args = json.loads(f["arguments"] or "{}")
                result = use(folder, f["name"], args)
            except (OSError, ValueError, KeyError, TypeError, re.error) as e:
                args, result = f["arguments"], f"error: {e}"
            result = hide(result)
            if len(result) > MOST:
                result = result[: MOST // 2] + f"\n... {len(result) - MOST} characters left out ...\n" + result[-MOST // 2:]
            step["calls"].append({"tool": f["name"], "args": args, "result": result, "seconds": round(time.time() - t1, 2)})
            messages.append({"role": "tool", "tool_call_id": c.get("id", ""), "content": result})
        record["steps"].append(step)
        if not step["calls"]:
            answer = step["text"]
    record.update(seconds=round(time.time() - t0, 1), finished=answer is not None)
    try:
        record["passed"] = bool(check(folder, before))
    except (OSError, ValueError, subprocess.TimeoutExpired) as e:
        record["passed"], record["why"] = False, str(e)[:200]
    with open(os.path.join(o.out, "agent", effort, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(record, f, indent=1, ensure_ascii=False)
    s = record["steps"]
    print(f"{effort}, {name}: {'passed' if record['passed'] else 'NOT PASSED'}{'' if answer is not None else ', not finished'}, {len(s)} steps, {sum(len(x['calls']) for x in s)} calls, read {sum(x['prompt_n'] or 0 for x in s)}, known {sum(x['cache_n'] or 0 for x in s)}, "
          f"wrote {sum(x['predicted_n'] or 0 for x in s)} tokens, tools {sum(c['seconds'] for x in s for c in x['calls']):.0f} s, {record['seconds']:.0f} s in all", flush=True)
    return record["passed"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog="More at the top of the file.")
    ap.add_argument("out")
    for k in ("server", "model"):
        ap.add_argument("--" + k)
    ap.add_argument("--ple")
    ap.add_argument("--jobs", default=",".join(JOBS))
    ap.add_argument("--flags", default="")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--tag", default="")
    ap.add_argument("--name", default="")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    o = ap.parse_args()
    o.out = os.path.abspath(o.out)
    os.makedirs(os.path.join(o.out, "agent"), exist_ok=True)
    os.makedirs(os.path.join(o.out, "logs"), exist_ok=True)
    try:
        ask("/health", timeout=5)
        print("another server answers on port", PORT)
        return 2
    except (OSError, ValueError):
        pass
    cmd = [o.server, "-m", o.model] + (["--ple", o.ple] if o.ple else []) + ["-c", "131072", "-np", "1", "--jinja"] + shlex.split(o.flags) + ["--host", "127.0.0.1", "--port", PORT]
    with open(os.path.join(o.out, "logs", f"agent_{o.name or 'model'}.log"), "w", encoding="utf-8") as log:
        server = subprocess.Popen(cmd, stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            for _ in range(900):
                try:
                    if ask("/health", timeout=5).get("status") == "ok":
                        break
                except (OSError, ValueError):
                    time.sleep(1)
                if server.poll() is not None:
                    print("the server ended with", server.returncode)
                    return 1
            good = []
            for effort, name in ((e, n) for e in o.effort.split(",") for n in o.jobs.split(",")):
                try:
                    good.append(job(o, name, effort))
                except (OSError, ValueError, KeyError) as e:
                    print(f"{effort}, {name}: !! {type(e).__name__}: {str(e)[:200]}", flush=True)
                    good.append(False)
            return 0 if all(good) else 1
        finally:
            try:
                os.killpg(server.pid, signal.SIGKILL)
            except OSError:
                pass
            server.wait()


if __name__ == "__main__":
    sys.exit(main())
