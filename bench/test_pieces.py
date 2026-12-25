# The live transcription of one second of sound: the encoder takes four frames at a time until the sound ends, and then the rest at once.
# How many are left depends on when the end is announced. For each session: the frames of each step, whether the encoder's output has the
# bits of the first session, and the text
import collections
import hashlib
import os
import struct
import subprocess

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
    busy = []
    for r in range(12):
        if r == 4:
            # other programs on all processors: the messages arrive at other moments of the encoder's work
            busy = [subprocess.Popen(["sh", "-c", "while :; do :; done"]) for _ in range(6)]
        # the sound in so many pieces, sent at once: the end is announced while the encoder is still at the pieces before it, sooner or later
        for n_chunks in [1, 7, 12, 20, 33, 60, 100]:
            open(DUMP, "wb").close()
            size = len(pcm) // n_chunks // 2 * 2
            with rt.ws_connect("/v1/realtime") as ws:
                rt.recv(ws)
                for i in range(0, len(pcm), size):
                    rt.send_audio(ws, pcm[i:i + size])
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
    for b in busy:
        b.kill()
    for (n, steps, text, md5, n_differ, differ, worst), k in sorted(seen.items()):
        last = steps[-1]
        print("PIECES %d frames = %d x 4 + %d: %d times, text %s %r, frames with other bits than in the first session: %d %s, by %s of the largest"
              % (n, len(steps) - 1, last, k, md5, text, n_differ, differ, worst))
    print("PIECES different texts: %d" % len(set(w[3] for w in seen)))
