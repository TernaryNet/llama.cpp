#!/usr/bin/env python3
"""Tables of the lines that bench-cpu-ops printed for several builds.

usage: table.py [--require-same] <results file> <label>...

The first label is the reference: a build's ratio is the reference's best time over the build's best time, so a
ratio above 1 is faster than the reference. The best time of a case is the least over all the rounds in the file.
With --require-same the exit status is 1 when a case's output hash differs between the builds.
"""

import collections
import sys


def parse(path):
    """Returns (times, hashes, probes, pieces, skips) read from the results file."""
    times = collections.OrderedDict()
    hashes = collections.OrderedDict()
    probes = collections.OrderedDict()
    pieces = collections.OrderedDict()
    skips = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 8 and parts[0] == "RESULT":
                label, case = parts[1], " ".join(parts[7:])
                fields = dict(p.split("=", 1) for p in parts[2:7])
                key = (case, int(fields["thr"]))
                best = times.setdefault(key, {})
                best[label] = min(best.get(label, float("inf")), float(fields["min_us"]))
                hashes.setdefault(key, {}).setdefault(label, set()).add(fields["hash"])
            elif len(parts) >= 5 and parts[0] == "PROBE":
                label, measure = parts[1], parts[2]
                fields = dict(p.split("=", 1) for p in parts[3:5])
                best = probes.setdefault(measure, {})
                value = (float(fields["ns"]), float(fields["cycles"]))
                if label not in best or value[0] < best[label][0]:
                    best[label] = value
            elif len(parts) >= 4 and parts[0] == "PART":
                # a kernel's piece alone: the last word is its time (cycles, or a multiple of the least possible)
                try:
                    value = float(parts[-1])
                except ValueError:
                    continue
                best = pieces.setdefault(" ".join(parts[2:-1]), {})
                best[parts[1]] = min(best.get(parts[1], float("inf")), value)
            elif parts and parts[0] == "SKIP":
                text = " ".join(parts[1:])
                if text not in skips:
                    skips.append(text)
    return times, hashes, probes, pieces, skips


def format_us(us):
    if us >= 100000.0:
        return "%.0f" % us
    if us >= 1000.0:
        return "%.1f" % us
    return "%.2f" % us


def main(argv):
    args = [a for a in argv[1:] if a != "--require-same"]
    require_same = len(args) != len(argv) - 1
    if len(args) < 2:
        sys.stderr.write(__doc__)
        return 2
    path, labels = args[0], args[1:]
    times, hashes, probes, pieces, skips = parse(path)
    ref = labels[0]

    if probes:
        print("### The core (best of all rounds, build %s)" % ref)
        print()
        print("| Measure | ns an instruction | cycles of the add chain | instructions a cycle |")
        print("|---|---|---|---|")
        for measure, by_label in probes.items():
            if ref not in by_label:
                continue
            ns, _ = by_label[ref]
            cycle = probes.get("add_chain", {}).get(ref, (ns, 1.0))[0]
            print("| %s | %.4f | %.3f | %.3f |" % (measure, ns, ns / cycle, cycle / ns))
        print()

    if pieces:
        print("### Kernels' pieces alone (least of all rounds; what a number counts: the head of bench/parts-*.cpp)")
        print()
        print("| Piece | " + " | ".join(labels) + " |")
        print("|---|" + "---|" * len(labels))
        for piece, by_label in pieces.items():
            print("| %s | %s |" % (piece, " | ".join("%.3f" % by_label[x] if x in by_label else "" for x in labels)))
        print()

    print("### Best times in microseconds (ratio to %s; above 1 is faster)" % ref)
    print()
    print("| Case | Threads | " + " | ".join(labels) + " |")
    print("|---|---|" + "---|" * len(labels))
    for (case, thr), by_label in times.items():
        cells = []
        for label in labels:
            if label not in by_label:
                cells.append("-")
            elif label == ref or ref not in by_label:
                cells.append(format_us(by_label[label]))
            else:
                cells.append("%s (%.3f)" % (format_us(by_label[label]), by_label[ref] / by_label[label]))
        print("| %s | %d | %s |" % (case, thr, " | ".join(cells)))
    print()

    differing = []
    unstable = []
    for key, by_label in hashes.items():
        seen = set()
        for label in labels:
            values = by_label.get(label, set())
            if len(values) > 1:
                unstable.append((key, label))
            seen |= values
        if len(seen) > 1:
            differing.append(key)
    print("### Outputs")
    print()
    if not times:
        print("No result lines.")
    elif not differing:
        print("Every case has the same output hash in every build and round (%d cases)." % len(hashes))
    else:
        print("%d of %d cases have output hashes that differ:" % (len(differing), len(hashes)))
        print()
        for case, thr in differing:
            by_label = hashes[(case, thr)]
            shown = ", ".join("%s %s" % (label, "/".join(sorted(by_label.get(label, {"-"})))) for label in labels)
            mark = " (not the same in every round of one build)" if any(k == (case, thr) for k, _ in unstable) else ""
            print("- %s, %d threads: %s%s" % (case, thr, shown, mark))
    if skips:
        print()
        print("Skipped:")
        print()
        for text in skips:
            print("- " + text)
    if not times and not probes:
        return 1
    return 1 if (require_same and differing) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
