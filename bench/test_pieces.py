# the text of the live transcription by the number of pieces in which the sound arrives, several times each
import collections
import hashlib

import test_realtime as rt
from utils import *


def test_pieces():
    rt.server = ServerPreset.tinyvoxtralrt()
    rt.server.start()
    pcm = make_pcm16()
    seen = collections.Counter()
    for _ in range(8):
        for n_chunks in [1, 2, 3, 7, 20]:
            size = len(pcm) // n_chunks // 2 * 2
            with rt.ws_connect("/v1/realtime") as ws:
                rt.recv(ws)
                for i in range(0, len(pcm), size):
                    rt.send_audio(ws, pcm[i:i + size])
                rt.send(ws, "input_audio_buffer.commit", final=True)
                text = "".join(t for _, t in rt.get_transcripts(rt.recv_all(ws)))
            seen[n_chunks, text] += 1
    for (n_chunks, text), n in sorted(seen.items()):
        print("PIECES %2d: %d times %s %r" % (n_chunks, n, hashlib.md5(text.encode()).hexdigest()[:8], text[-40:]))
    print("PIECES different texts: %d" % len(set(t for _, t in seen)))
