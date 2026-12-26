#!/usr/bin/env python3
# fork: the table of fork-metal-check.sh: billions of weights times columns a second, for each case and form (the better of the rounds)
import glob
import os
import re
import sys

folder = sys.argv[1]
table = {}
forms = []
for path in sorted(glob.glob(os.path.join(folder, "speed.*.txt"))):
    form = os.path.basename(path)[6:].rsplit(".", 2)[0]
    if form not in forms:
        forms.append(form)
    for line in open(path, errors="replace"):
        line = re.sub(r"\x1b\[[0-9;]*m", "", line)
        m = re.search(r"(MUL_MAT\w*)\((.*?)\):.* - +([\d.]+) ([TGM])FLOPS", line)
        if not m:
            continue
        args = dict(a.split("=", 1) for a in re.findall(r"\w+=(?:\[[^\]]*\]|[^,]*)", m[2]))
        key = (args["type_a"], m[1], int(args["m"]), int(args["n"]))
        rate = float(m[3]) * {"T": 1000, "G": 1, "M": 0.001}[m[4]] / 2
        table.setdefault(key, {}).setdefault(form, []).append(rate)
forms.sort(key=lambda f: (f != "own", f))
print("%-6s %-10s %6s %4s " % ("type", "product", "rows", "n") + " ".join("%*s" % (max(8, len(f)), f) for f in forms) + "   best against own")
for key, rates in table.items():
    best = {f: max(r) for f, r in rates.items()}
    others = [f for f in forms if f != "own" and f in best]
    top = max(others, key=lambda f: best[f]) if others else ""
    gain = "%s %.2f" % (top, best[top] / best["own"]) if top and "own" in best else ""
    print("%-6s %-10s %6d %4d " % key + " ".join("%*s" % (max(8, len(f)), "%.1f" % best[f] if f in best else "-") for f in forms) + "   " + gain)
