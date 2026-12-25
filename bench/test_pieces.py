# The live transcription of one second of sound: the encoder takes four frames at a time until the sound ends, and then the rest at once.
# How many are left depends on when the end is announced: here after different times. For each session: the frames of each step, whether
# the encoder's output has the bits of the first session with the same frames, and the text
import collections
import hashlib
import os
import struct
import time

import test_realtime as rt
from utils import *

DUMP = "/tmp/embeddings.bin"


def read_dump():
    data, steps, rows = open(DUMP, "rb").read(), [], []
    at = 0
    while at < len(data):
        n, d = struct.unpack_from("<2i", data, at)
        at += 8
        steps.append(n)
        rows += [data[at + 4*d*i:at + 4*d*(i + 1)] for i in range(n)]
        at += 4*d*n
    return steps, rows


def test_pieces():
    os.environ["MTMD_DEBUG_EMBEDDINGS"] = DUMP
    rt.server = ServerPreset.tinyvoxtralrt()
    rt.server.start()
    pcm = make_pcm16()
    seen = collections.OrderedDict()
    first = None
    for r in range(4):
        for wait in [0, 0.02, 0.05, 0.08, 0.11, 0.14, 0.17, 0.2, 0.25, 0.3, 0.4, 0.6]:
            open(DUMP, "wb").close()
            with rt.ws_connect("/v1/realtime") as ws:
                rt.recv(ws)
                rt.send_audio(ws, pcm)
                time.sleep(wait)
                rt.send(ws, "input_audio_buffer.commit", final=True)
                text = "".join(t for _, t in rt.get_transcripts(rt.recv_all(ws)))
            steps, rows = read_dump()
            first = first or rows
            differ = [i for i in range(min(len(rows), len(first))) if rows[i] != first[i]]
            worst = 0.0
            for i in differ:
                a, b = (struct.unpack("<%df" % (len(x) // 4), x) for x in (rows[i], first[i]))
                worst = max(worst, max(abs(p - q) for p, q in zip(a, b))/max(abs(p) for p in b))
            what = (len(rows), tuple(steps), text[-12:], hashlib.md5(text.encode()).hexdigest()[:8], len(differ), tuple(differ[:3]), "%.1e" % worst)
            seen[what] = seen.get(what, 0) + 1
    for (n, steps, text, md5, n_differ, differ, worst), k in sorted(seen.items()):
        last = steps[-1]
        print("PIECES %d frames = %d x 4 + %d: %d times, text %s %r, frames with other bits than in the first session: %d %s, by %s of the largest"
              % (n, len(steps) - 1, last, k, md5, text, n_differ, differ, worst))
    print("PIECES different texts: %d" % len(set(w[3] for w in seen)))
