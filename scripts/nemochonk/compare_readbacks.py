#!/usr/bin/env python3
"""Two read-backs of the same ids, position by position: the mean divergence of the first from the second over the
tokens the first names (the rest as one outcome), the share of positions with the same likeliest token, and the
largest divergence. A quick check between two runs of this fork (the CPU and the card); the comparison with a
reference and its floor is made with the reference's own tool.

    compare_readbacks.py FIRST SECOND
"""

import json
import math
import sys


def apart(first, second):
    ours, theirs = dict(map(tuple, first)), dict(map(tuple, second))
    unnamed = max(1.0 - math.fsum(map(math.exp, theirs.values())), 1e-12)
    most = min(min(theirs.values()), math.log(unnamed))
    d = math.fsum(math.exp(lp) * (lp - theirs.get(t, most)) for t, lp in ours.items())
    rest = 1.0 - math.fsum(map(math.exp, ours.values()))
    if rest > 1e-12:
        other = 1.0 - math.fsum(math.exp(theirs.get(t, most)) for t in ours)
        d += rest * (math.log(rest) - math.log(max(other, 1e-12)))
    return max(d, 0.0), first[0][0] == second[0][0]


def main() -> int:
    a = json.load(open(sys.argv[1]))["prompts"]
    b = json.load(open(sys.argv[2]))["prompts"]
    if [(p["id"], p["ids"]) for p in a] != [(p["id"], p["ids"]) for p in b]:
        print(json.dumps({"error": "not of the same ids"}))
        return 2
    vals, same = [], 0
    for p, q in zip(a, b):
        for i in range(1, len(p["ids"])):
            d, s = apart(p["top"][i], q["top"][i])
            vals.append(d)
            same += s
    print(json.dumps({"positions": len(vals), "kl_mean": sum(vals) / len(vals), "kl_max": max(vals),
                      "same_top": same / len(vals)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
