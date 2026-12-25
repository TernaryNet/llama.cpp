#!/usr/bin/env python3
"""session.py: the same talks with llama-server and two builds of the CPU library, to the last bit.

  session.py <llama-server> <port> <out.json> <directory for saved states> -- <arguments of the server: model, threads, drafts ...>

Greedy answers with the two best tokens of every place. Four talks:
  plain     three prompts, each in a fresh slot
  goes on   a prompt, then a second one behind the answer: the memory of the first is used again
  saved     the same, but the state is written to a file after the first answer, another talk takes the slot, and the state is read back
  edited    the second prompt again with another text: the memory goes back behind the first answer
Compare the files of two builds with: session.py --compare a.json b.json
"""
import json
import subprocess
import sys
import time
import urllib.request

FIRST = 'Explain in simple words why the sky is blue and why sunsets are red.'
SECOND = 'Now say the same in three short bullet points for a child.'
THIRD = 'Now write it as a short poem of four lines instead.'
OTHERS = ['请用简单的语言解释为什么天空是蓝色的，为什么日落是红色的。', 'Write a C function that counts the set bits of a 64-bit integer in two different ways.',
          'Tell a short story about a lighthouse keeper who finds a letter in a bottle.']


def compare(a, b):
    a, b = json.load(open(a)), json.load(open(b))
    bad = 0
    for x, y in zip(a['answers'], b['answers']):
        same = x['top'] == y['top'] and x['text'] == y['text']
        first = next((i for i, (p, q) in enumerate(zip(x['top'], y['top'])) if p != q), None)
        print('%-28s %4d tokens, %4d of %4d drafts taken, %5d from the memory: %s' % (
            x['name'], x['n'], x['acc'], x['draft'], x['cached'], 'the same bits' if same else 'NOT the same, first at token %s' % first))
        bad += not same
    if len(a['answers']) != len(b['answers']):
        print('!! %d and %d answers' % (len(a['answers']), len(b['answers'])))
        bad += 1
    print('session: %d answers, %d not the same' % (len(a['answers']), bad))
    return 1 if bad else 0


def main():
    if sys.argv[1] == '--compare':
        return compare(sys.argv[2], sys.argv[3])
    server, port, out, states = sys.argv[1:5]
    url = 'http://127.0.0.1:' + port
    log = open(out + '.log', 'w')
    p = subprocess.Popen([server, '--host', '127.0.0.1', '--port', port, '-np', '1', '--jinja', '--slot-save-path', states] + sys.argv[6:], stdout=log, stderr=subprocess.STDOUT)
    answers = []

    def post(path, body):
        r = urllib.request.Request(url + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
        return json.load(urllib.request.urlopen(r, timeout=900))

    def ask(name, messages, n=96, keep=True):
        a = post('/v1/chat/completions', {'messages': messages, 'temperature': 0, 'top_k': 1, 'max_tokens': n, 'cache_prompt': keep, 'logprobs': True, 'top_logprobs': 2,
                                          'chat_template_kwargs': {'enable_thinking': False}})
        c, t = a['choices'][0], a['timings']
        text = c['message'].get('content') or ''
        answers.append({'name': name, 'text': text, 'n': t['predicted_n'], 'draft': t.get('draft_n', 0), 'acc': t.get('draft_n_accepted', 0), 'cached': t.get('cache_n', -1),
                        'top': [[x['id'], x['logprob'], [[y['id'], y['logprob']] for y in x['top_logprobs']]] for x in c['logprobs']['content']]})
        return text

    try:
        for _ in range(600):
            if p.poll() is not None:
                print('!! the server has ended, see ' + out + '.log')
                return 1
            try:
                if urllib.request.urlopen(url + '/health', timeout=5).status == 200:
                    break
            except OSError:
                time.sleep(1)
        user = lambda s: {'role': 'user', 'content': s}
        said = lambda s: {'role': 'assistant', 'content': s}
        for i, s in enumerate(OTHERS):
            ask('plain %d' % (i + 1), [user(s)], keep=False)
        first = ask('goes on, first', [user(FIRST)], keep=False)
        talk = [user(FIRST), said(first)]
        ask('goes on, second', talk + [user(SECOND)])
        first = ask('saved, first', [user(FIRST)], keep=False)
        n = post('/slots/0?action=save', {'filename': 'state.bin'})['n_saved']
        ask('saved, another talk', [user(OTHERS[1])])
        m = post('/slots/0?action=restore', {'filename': 'state.bin'})['n_restored']
        ask('saved, second', [user(FIRST), said(first), user(SECOND)])
        ask('edited, third', [user(FIRST), said(first), user(THIRD)])
        ask('edited, second again', [user(FIRST), said(first), user(SECOND)])
    finally:
        p.terminate()
        p.wait()
    json.dump({'answers': answers, 'saved': n, 'restored': m}, open(out, 'w'), ensure_ascii=False)
    a = {x['name']: x for x in answers}
    print('%d answers, %d tokens saved and %d read back; the second answer after the state was read back is that without it: %s' % (
        len(answers), n, m, a['saved, second']['top'] == a['goes on, second']['top']))
    return 0


sys.exit(main())
