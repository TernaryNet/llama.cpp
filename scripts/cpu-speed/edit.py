#!/usr/bin/env python3
"""edit.py: an answer that is mostly a copy of the question: a file with one name changed, by llama-server's own clock.

  edit.py <llama-server> <port> <file> <answers> -- <arguments of the server: model, threads, drafts ...>

Prints a line an answer: tokens a second of the prompt and of the answer, its tokens, drafted tokens and accepted ones, how much of the answer is right (lines of the file with the name changed)."""
import json
import subprocess
import sys
import time
import urllib.request


def main():
    server, port, name, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    text = open(name, encoding='utf-8').read()
    want = text.replace('ask', 'question')
    url = 'http://127.0.0.1:' + port
    p = subprocess.Popen([server, '--host', '127.0.0.1', '--port', port, '-np', '1', '--jinja'] + sys.argv[6:], stdout=subprocess.DEVNULL, stderr=open('edit.err', 'w'))
    try:
        for _ in range(600):
            if p.poll() is not None:
                print('!! the server ended:', open('edit.err').read().strip().splitlines()[-1][:200])
                return 1
            try:
                urllib.request.urlopen(url + '/health', timeout=5)
                break
            except OSError:
                time.sleep(0.5)
        for i in range(n + 1):
            say = 'Say hello.' if i == 0 else ('Here is a Python file:\n\n```python\n' + text + '```\n\nReplace the word "ask" by "question" wherever it stands, also inside of names. '
                                               'Change nothing else. Answer with the whole new file in one code block and nothing else.')
            body = {'messages': [{'role': 'user', 'content': say}], 'temperature': 0, 'top_k': 1, 'max_tokens': 16 if i == 0 else 4096, 'cache_prompt': False,
                    'chat_template_kwargs': {'enable_thinking': False}}
            r = urllib.request.Request(url + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
            a = json.load(urllib.request.urlopen(r, timeout=1800))
            if i:  # (the first one warms the server up)
                t = a['timings']
                got = (a['choices'][0]['message'].get('content') or '').splitlines()
                lines = [x for x in want.splitlines() if x.strip()]
                right = sum(x in got for x in lines)
                print('%.2f %.2f %d %d %d %d/%d' % (t['prompt_per_second'], t['predicted_per_second'], t['predicted_n'], t.get('draft_n', 0), t.get('draft_n_accepted', 0), right, len(lines)), flush=True)
    finally:
        p.terminate()
        p.wait()
    return 0


if __name__ == '__main__':
    sys.exit(main())
