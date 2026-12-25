#!/usr/bin/env python3
"""answers.py: how fast llama-server answers, by its own clock, with its usual way to choose a token.

  answers.py <llama-server> <port> <answers> <tokens> -- <arguments of the server>

Prints a line an answer: tokens a second of the prompt and of the answer, and a checksum of the text (the same seed each time)."""
import hashlib
import json
import subprocess
import sys
import time
import urllib.request

PROMPT = ('Write a long and detailed story about a lighthouse keeper who finds a letter in a bottle. Describe the sea, the rock, the lamp and the weather, '
          'let him read the letter aloud, and tell what he does in the days that follow.\n\n')


def main():
    server, port, n, tokens = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    url = 'http://127.0.0.1:' + port
    p = subprocess.Popen([server, '--host', '127.0.0.1', '--port', port, '-np', '1'] + sys.argv[6:], stdout=subprocess.DEVNULL, stderr=open('answers.err', 'w'))
    try:
        for _ in range(600):
            if p.poll() is not None:
                print('!! the server ended:', open('answers.err').read().strip().splitlines()[-1][:200])
                return 1
            try:
                urllib.request.urlopen(url + '/health', timeout=5)
                break
            except OSError:
                time.sleep(0.5)
        for i in range(n + 1):
            # (no ignore_eos: it is a logit bias, a sampler of its own before all others)
            body = {'prompt': PROMPT, 'n_predict': tokens if i else 16, 'seed': 7, 'cache_prompt': False}
            r = urllib.request.Request(url + '/completion', json.dumps(body).encode(), {'Content-Type': 'application/json'})
            a = json.load(urllib.request.urlopen(r, timeout=900))
            if i:  # (the first one warms the server up)
                t = a['timings']
                print('%.2f %.2f %d %s' % (t['prompt_per_second'], t['predicted_per_second'], t['predicted_n'], hashlib.md5(a['content'].encode()).hexdigest()[:8]), flush=True)
    finally:
        p.terminate()
        p.wait()
    return 0


if __name__ == '__main__':
    sys.exit(main())
