"""Reads the ways that scripts/fork-vulkan-card.sh measured: the backend's timers for each operation of a graph.

fork-vulkan-read.py <results> best <group> <stage> ...  the variables of the fastest way of these stages; the group is experts, dense
                                                        (products of a prompt), vectors (products of one column) or all
fork-vulkan-read.py <results> table                     the speed of each step without timers; then all ways: milliseconds of a graph
                                                        by group, and the registers of the shaders
"""
import collections
import pathlib
import re
import statistics
import sys

TYPES = r"(u27_1|u81_1|t3_2|p5_1)"


def read(path):
    """The way's variables, its prompt graphs and its answer graphs: each a list of {operation: (count, microseconds)}."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", path.read_text(errors="replace"))
    m = re.match(r"way: (.*)", text)
    graphs = {"prompt": [], "answer": []}
    for block in text.split("Vulkan Timings:")[1:]:
        ops = {}
        for line in block.splitlines():
            op = re.match(r"(.+?): (\d+) x ([0-9.e+]+) us = ([0-9.e+]+) us", line.strip())
            if op:
                ops[op[1]] = (int(op[2]), float(op[4]))
        if ops:
            graphs["prompt" if any(re.search(r"MUL_MAT_ID ", k) for k in ops) else "answer"].append(ops)
    return m[1] if m else "", graphs, text


def group(name):
    if re.search(r"MUL_MAT_ID " + TYPES, name):
        return "experts"
    if re.search(r"MUL_MAT " + TYPES, name):
        return "dense"
    if re.search(r"MUL_MAT(_ID)?_VEC " + TYPES, name):
        return "vectors"
    return "other"


def times(graphs):
    """Milliseconds by group, the median of the graphs. The first one also compiled the shaders."""
    rows = []
    for ops in graphs[1:] or graphs:
        ms = collections.Counter({"experts": 0.0, "dense": 0.0, "vectors": 0.0, "other": 0.0, "all": 0.0, "count": 0})
        for name, (count, us) in ops.items():
            ms[group(name)] += us / 1000
            ms["all"] += us / 1000
            ms["count"] += count
        rows.append(ms)
    return {k: statistics.median(r[k] for r in rows) for k in rows[0]} if rows else None


def table(text):
    """The rows of llama-bench's table, each a dictionary by the heads of the columns."""
    rows = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in text.splitlines() if line.startswith("|")]
    return [dict(zip(rows[0], row)) for row in rows[2:]]


def main():
    folder, what = pathlib.Path(sys.argv[1]), sys.argv[2]
    if what == "best":
        key, seen = sys.argv[3], []
        for stage in sys.argv[4:]:
            for path in folder.glob(f"way.{stage}.*.txt"):
                variables, graphs, _ = read(path)
                ms = times(graphs["answer" if key == "vectors" else "prompt"])
                # a rule left out is there for comparison only, except the parts along K, which gain nothing
                if ms and not re.search(r"FORK_OFF=(?!split( |$))", variables):
                    seen.append((ms[key], variables))
        assert seen, f"no graph of the stages {sys.argv[4:]}"
        print(min(seen)[1])
        return
    # the speed without timers: llama-bench reads random tokens, fork-model-check a text
    speed = collections.defaultdict(lambda: collections.defaultdict(list))
    for path in sorted(folder.glob("bench.*.*.*.txt")) + sorted(folder.glob("text.*.*.txt")):
        text = path.read_text(errors="replace")
        kind, way = path.name.split(".", 1)
        if kind == "bench":
            kind, way = way.split(".", 1)
            for what, value in re.findall(r"\| +(pp|tg)\d+ \| +([0-9.]+) ± [0-9.]+ \|", text):
                speed[way.rsplit(".", 2)[0]][{"pp": "prompt", "tg": "answer"}[what] if kind == "both" else kind].append(float(value))
        else:
            for what, value in re.findall(r"^speed, a (prompt|token).*?\(([0-9.]+) tokens/s\)", text, flags=re.M):
                speed[way.rsplit(".", 2)[0]][{"prompt": "text", "token": "text answer"}[what]].append(float(value))
    if speed:
        kinds = ("prompt", "answer", "text", "text answer")
        print("\ntokens per second without timers, each round")
        print(f"{'way':20s}" + "".join(f"{k:>27s}" for k in kinds))
        order = ["before", "step1.rows", "step2.unpack", "step3.tiles", "default"]
        for way in sorted(speed, key=lambda w: (order.index(w) if w in order else len(order), w)):
            print(f"{way:20s}" + "".join(f"{' / '.join(f'{v:.1f}' for v in speed[way][k]):>27s}" for k in kinds))
    # one run with several lengths of the prompt, or sizes of the batch: columns.<way>.<round>.txt, batch.<way>.<round>.txt
    for kind, head in (("columns", "test"), ("batch", "n_ubatch")):
        seen = collections.defaultdict(lambda: collections.defaultdict(list))
        for path in sorted(folder.glob(f"{kind}.*.*.txt")):
            for row in table(path.read_text(errors="replace")):
                seen[path.name.split(".")[1]][row[head]].append(float(row["t/s"].split(" ")[0]))
        if seen:
            heads = list(dict.fromkeys(w for v in seen.values() for w in v))
            print(f"\n{kind}, tokens per second of a prompt, each round\n{'way':12s}" + "".join(f"{h:>18s}" for h in heads))
            for way, values in seen.items():
                print(f"{way:12s}" + "".join(f"{' / '.join(f'{v:.0f}' for v in values[h]):>18s}" for h in heads))
    stages = collections.defaultdict(list)
    for path in sorted(folder.glob("way.*.txt")):
        _, stage, name = path.name[:-len(".txt")].split(".", 2)
        stages[stage].append((name, *read(path)))
    for stage, ways in stages.items():
        for kind in ("prompt", "answer"):
            rows = [(times(graphs[kind]), name, variables) for name, variables, graphs, _ in ways if graphs[kind]]
            rows = [r for r in rows if r[0]]
            if not rows or (stage == "answer") != (kind == "answer"):
                continue
            print(f"\n{stage}, milliseconds of a graph ({kind})")
            print(f"{'way':34s}{'all':>10s}{'experts':>10s}{'dense':>10s}{'vectors':>10s}{'other':>10s}{'dispatches':>12s}")
            for ms, name, _ in sorted(rows, key=lambda r: r[0]["all"]):
                print(f"{name:34s}" + "".join(f"{ms[k]:10.2f}" for k in ("all", "experts", "dense", "vectors", "other")) + f"{ms['count']:12.0f}")
    # the products for each way of a stage, by shape: those of the prompt, or of the answer; the median of the graphs
    for stage in ("forms", "tiles", "columns", "unpack", "split", "paths", "prompt", "answer"):
        kind = "answer" if stage == "answer" else "prompt"
        shapes = collections.defaultdict(dict)
        names = [w[0] for w in stages[stage]]
        for name, _, graphs, _ in stages[stage]:
            seen = collections.defaultdict(list)
            for ops in graphs[kind][1:] or graphs[kind]:
                sums = collections.defaultdict(lambda: [0, 0.0])
                for op, (count, us) in ops.items():
                    m = re.search(r"(MUL_MAT(?:_ID)?)" + ("_VEC " if kind == "answer" else " ") + TYPES + r" m=(\d+) n=(\d+) k=(\d+)(?: n_expert=(\d+))?", op)
                    if m:
                        total = sums[f"{m[1]} {m[2]} {m[3]}x{m[5]}" + (f" of {m[6]}" if m[6] else "")]
                        total[0] += count
                        total[1] += us
                for shape, (count, us) in sums.items():
                    seen[shape].append((us / count, count))
            for shape, values in seen.items():
                shapes[shape][name] = (max(v[1] for v in values), statistics.median(v[0] for v in values))
        if shapes:
            print(f"\n{stage}, microseconds of a product")
            width = max(12, *(len(n) + 2 for n in names))
            print(f"{'product':34s}{'count':>6s}" + "".join(f"{n:>{width}s}" for n in names))
            for shape, at in sorted(shapes.items(), key=lambda s: -max(v[0] * v[1] for v in s[1].values())):
                print(f"{shape:34s}{max(v[0] for v in at.values()):6d}" + "".join(f"{at[n][1]:{width}.1f}" if n in at else " " * width for n in names))
    # what the driver says about the shaders; those of several types have the same name
    print("\nregisters of the shaders (the driver's statistics)")
    for stage in ("forms", "tiles", "answer"):
        for name, _, _, text in stages[stage]:
            shader, found = "", collections.defaultdict(set)
            for line in text.splitlines():
                m = re.match(r"ggml_vulkan: pipeline stats for (.+):$", line)
                shader = m[1] if m else shader
                m = re.match(r"ggml_vulkan: +(?:Register Count|VGPRs): (\d+)", line)
                if m:
                    found[shader].add(int(m[1]))
            if found:
                print(f"{stage}.{name}: " + ", ".join(f"{k} {'/'.join(map(str, sorted(v)))}" for k, v in sorted(found.items())))


main()
