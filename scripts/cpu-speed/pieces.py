#!/usr/bin/env python3
# pieces.py <logs>: what step Z of pc.sh has written, in a few lines: how many inputs of GATED_DELTA_NET are denormal numbers (denormal.txt), and the pieces of its nodes that take much longer than the others (pieces.*.txt)
import collections
import glob
import os
import re
import statistics
import sys

d = sys.argv[1]
v = collections.defaultdict(list)
for l in open(os.path.join(d, 'denormal.txt'), errors='replace'):
    m = re.match(r'GDN_COUNT (\S+), input (\d): (\d+) values, (\d+) denormal, (\d+) below', l)
    if m:
        v[m.group(2)].append(tuple(map(int, m.groups()[2:])))
for k, name in (('0', 'queries'), ('1', 'keys'), ('2', 'values'), ('5', 'old states')):
    a = v.get(k)
    if a:
        total = sum(x[0] for x in a)
        print('%-10s in %2d nodes: denormal %.5f %% (most in one node %.4f %%), below 1e-20 %.4f %%' %
              (name, len(a), 100*sum(x[1] for x in a)/total, max(100*x[1]/x[0] for x in a), 100*sum(x[2] for x in a)/total))
if not v:
    print('no count of denormal numbers in this build')

for f in sorted(glob.glob(os.path.join(d, 'pieces.*.txt'))):
    th, ftz = os.path.basename(f).split('.')[1:3]
    print('%s threads, denormal numbers %s' % (th, 'taken as zero' if ftz == '1' else 'as they are'))
    passes = {}
    for l in open(f, errors='replace'):
        if l.startswith('GDN_TIME'):
            print('  ' + l.strip()[:230])
        m = re.match(r'GDN_PIECES (\S+) +node +(\d+), us:processor (.*)', l)
        if not m:
            continue
        t = [float(x.split(':')[0]) for x in m.group(3).split()]
        middle = statistics.median(t)
        nodes, middles, slow = passes.setdefault(m.group(1), ([], [], []))
        nodes.append(sum(t))
        middles.append(middle)
        slow += [(int(m.group(2)), i, x/middle) for i, x in enumerate(t) if x > 1.5*middle]
    for k, (nodes, middles, slow) in passes.items():
        print('  %s: %d nodes, a piece %.0f us in the middle, all pieces of a node %.0f; %d pieces take more than 1.5 times the middle one; node.piece (times): %s' %
              (k, len(nodes), statistics.median(middles), statistics.median(nodes), len(slow), ' '.join('%d.%d (%.1f)' % x for x in slow[:40])))
