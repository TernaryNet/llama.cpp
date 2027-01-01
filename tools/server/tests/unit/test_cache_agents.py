import pytest
from utils import *

server = ServerPreset.tinyllama2()

# agents with one system prompt that take turns on fewer slots than there are agents
SYSTEM = [260 + (i * 7) % 240 for i in range(160)]


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.n_ctx = 1024
    server.n_slots = 1
    server.n_predict = 8
    server.temperature = 0.0


def turn(history, **kwargs):
    res = server.make_request("POST", "/completion", data={"prompt": history, "return_tokens": True, "ignore_eos": True, "cache_prompt": True, **kwargs})
    assert res.status_code == 200
    return res.body["timings"]["cache_n"], res.body["tokens"]


def test_agents_keep_their_conversations():
    server.cache_ram = 100
    server.start()

    agents = [SYSTEM + [300 + (i * k) % 200 for i in range(100)] for k in (3, 11, 13)]
    seen = [0, 0, 0]
    answers = []
    for n_round in range(3):
        for i in range(3):
            n_cached, tokens = turn(agents[i])
            answers.append((agents[i], tokens))
            # all of the request before and its answer, but for the last token, which was not processed
            assert n_cached >= seen[i] - 1
            seen[i] = len(agents[i] + tokens)
            agents[i] = agents[i] + tokens + [270 + n_round * 10 + i] * 20

    for prompt, tokens in answers:
        assert turn(prompt, cache_prompt=False) == (0, tokens)


def test_answer_without_its_thinking():
    server.cache_ram = 100
    server.start()

    # the agent leaves out most of each answer: its next request goes on in the slot, from the end of the last one
    history = SYSTEM + [300 + (i * 3) % 200 for i in range(100)]
    seen = 0
    for _ in range(3):
        n_cached, tokens = turn(history)
        assert n_cached >= seen
        seen = len(history)
        history = history + tokens[:2] + [290] * 20
