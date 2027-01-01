import http.client
import json
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import pytest
from utils import *

server = ServerPreset.tinyllama2()

# 4 slots share a 256 cell pool: every request fits on its own, but together they do not
N_CTX = 256
N_SLOTS = 4


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.n_slots = N_SLOTS
    server.n_ctx = N_CTX
    server.kv_unified = True
    server.server_metrics = True
    server.temperature = 0.0
    yield


def run_completions(n_predict_vals):
    # the prompts of one request start together, separate requests may arrive too late to fill the pool
    def run(n_predict):
        n_prompts = n_predict_vals.count(n_predict)
        res = server.make_request("POST", "/completion", {"prompt": ["A"] * n_prompts, "n_predict": n_predict})
        bodies = res.body if isinstance(res.body, list) else [res.body] * n_prompts
        results = []
        for body in bodies:
            result = ServerResponse()
            result.headers = res.headers
            result.status_code = res.status_code
            result.body = body
            results.append(result)
        return results

    # the shortest ones run before the others start: if they came late, they would still need their cells when the others are long
    with ThreadPoolExecutor() as executor:
        futures = {}
        for n_predict in sorted(set(n_predict_vals)):
            futures[n_predict] = executor.submit(run, n_predict)
            while not futures[n_predict].done() and get_metrics("requests_processing")["requests_processing"] == 0:
                time.sleep(0.001)
        results = {n_predict: future.result() for n_predict, future in futures.items()}
    return [results[n_predict].pop() for n_predict in n_predict_vals]


def get_metrics(*names):
    res = server.make_request("GET", "/metrics")
    assert res.status_code == 200
    values = {}
    for line in res.body.splitlines():
        for name in names:
            if line.startswith(f"llamacpp:{name} "):
                values[name] = float(line.split(" ", 1)[1])
    return values


def get_preempt_metrics():
    return get_metrics("kv_preemptions_total", "kv_preempted_tokens_total")


def stream_completion(n_predict):
    chunks = list(server.make_stream_request("POST", "/completion", data={
        "prompt": "A",
        "n_predict": n_predict,
        "stream": True,
    }))
    return chunks


# negative control: without preemption the pool is aborted as a whole
def test_kv_preempt_off_fails():
    server.no_kv_unified_preempt = True
    server.start()
    results = run_completions([70, 70, 70, 70])
    assert any(res.status_code != 200 for res in results)
    assert get_preempt_metrics() == {"kv_preemptions_total": 0, "kv_preempted_tokens_total": 0}


@pytest.mark.parametrize(
    "n_predict_vals,expect_preempt",
    [
        ([70, 70, 70, 70], True),
        ([90, 90, 40, 90], True),
        ([90, 90, 90, 90], True),
        ([80, 40, 80, 80], False),  # the short request ends in time, the pool is enough
    ],
)
@pytest.mark.parametrize("preempt_ram", [None, 64])
def test_kv_preempt_completes_all(n_predict_vals, expect_preempt, preempt_ram):
    server.kv_unified_preempt_ram = preempt_ram
    server.start()
    results = run_completions(n_predict_vals)
    for res, n_predict in zip(results, n_predict_vals):
        assert res.status_code == 200
        assert res.body["timings"]["predicted_n"] == n_predict
        assert len(res.body["content"]) > 0
    metrics = get_preempt_metrics()
    assert (metrics["kv_preemptions_total"] > 0) == expect_preempt
    # the tokens of a paused request are computed again, unless there is host memory for its state
    assert (metrics["kv_preempted_tokens_total"] > 0) == (expect_preempt and preempt_ram is None)


# an answer goes on as if it had not been paused
@pytest.mark.parametrize("preempt_ram", [None, 64])
def test_kv_preempt_same_answer(preempt_ram):
    server.n_ctx = 4 * N_CTX
    server.start()
    data = {"n_predict": 90, "temperature": 1.0, "seed": 42, "return_tokens": True}
    prompts = [f"{word} day" for word in ("One", "Two", "Three", "Four")]
    expected = [server.make_request("POST", "/completion", {"prompt": prompt, **data}).body["tokens"] for prompt in prompts]
    assert get_preempt_metrics()["kv_preemptions_total"] == 0
    server.stop()

    server.n_ctx = N_CTX
    server.kv_unified_preempt_ram = preempt_ram
    server.start()
    # the prompts of one request start together, separate requests may arrive too late to fill the pool
    res = server.make_request("POST", "/completion", {"prompt": prompts, **data})
    assert res.status_code == 200
    assert get_preempt_metrics()["kv_preemptions_total"] > 0
    assert [body["tokens"] for body in sorted(res.body, key=lambda body: body["index"])] == expected


def test_kv_preempt_streams_without_errors():
    server.start()
    n_predict_vals = [90, 90, 90, 90]
    results = parallel_function_calls([(stream_completion, (n,)) for n in n_predict_vals])
    for chunks, n_predict in zip(results, n_predict_vals):
        assert chunks is not None
        assert all("error" not in chunk for chunk in chunks)
        assert chunks[-1]["stop"]
        assert chunks[-1]["timings"]["predicted_n"] == n_predict
        assert len("".join(c["content"] for c in chunks)) > 0


def test_kv_preempt_no_pressure_is_unchanged():
    server.start()
    results = run_completions([20, 20, 20, 20])
    for res in results:
        assert res.status_code == 200
        assert res.body["timings"]["predicted_n"] == 20
    assert get_preempt_metrics() == {"kv_preemptions_total": 0, "kv_preempted_tokens_total": 0}


# a group of completions shares its prompt and cannot be paused: a pausable request waits for it instead of failing
def test_kv_preempt_waits_for_group():
    server.start()
    for _ in range(8):
        tasks = [
            (server.make_request, ("POST", "/completion", {"prompt": "A", "n_predict": 125, "n_cmpl": 2})),
            (server.make_request, ("POST", "/completion", {"prompt": "A", "n_predict": 90})),
        ]
        group, single = parallel_function_calls(tasks)
        assert group.status_code == 200
        assert single.status_code == 200
        assert single.body["timings"]["predicted_n"] == 90


MODEL_DRAFT_FILE_URL = "https://huggingface.co/ggml-org-dev/tiny-llamas/resolve/main/stories15M-q4_0.gguf"


@pytest.mark.parametrize("spec_type", ["draft-simple", "ngram-mod"])
@pytest.mark.parametrize("n_predict_vals", [[70, 70, 70, 70], [90, 90, 90, 90]])
def test_kv_preempt_with_speculative_decoding(spec_type, n_predict_vals):
    global server
    server = ServerPreset.stories15m_moe()
    server.n_slots = N_SLOTS
    server.n_ctx = N_CTX
    server.kv_unified = True
    server.server_metrics = True
    server.fa = "off"
    server.temperature = 0.0
    server.spec_type = spec_type
    server.spec_draft_n_min = 4
    server.spec_draft_n_max = 8
    if spec_type == "draft-simple":
        server.model_draft = download_file(MODEL_DRAFT_FILE_URL)
    server.start()
    results = run_completions(n_predict_vals)
    for res, n_predict in zip(results, n_predict_vals):
        assert res.status_code == 200
        assert res.body["timings"]["predicted_n"] == n_predict


# short requests keep coming, a bigger request that arrives while a request is paused must not wait for them to stop
def test_kv_preempt_does_not_starve_a_request():
    server.start()
    t_end = time.time() + 8
    n_done = [0] * 3  # short requests completed by each client
    n_overtaken = []

    def short(k):
        while time.time() < t_end:
            res = server.make_request("POST", "/completion", {"prompt": f"{k} " + "the cat sat on a mat " * 5, "n_predict": 60})
            assert res.status_code == 200
            n_done[k] += 1

    threads = [threading.Thread(target=short, args=(k,)) for k in range(3)]
    for t in threads:
        t.start()
    time.sleep(0.5)
    while time.time() < t_end - 1:
        n_start = sum(n_done)
        res = server.make_request("POST", "/completion", {"prompt": "big " + "a dog ran to the park and " * 12, "n_predict": 40})
        assert res.status_code == 200
        n_overtaken.append(sum(n_done) - n_start)
    for t in threads:
        t.join()
    assert get_preempt_metrics()["kv_preemptions_total"] > 0
    assert n_overtaken
    # count the requests that end first instead of the seconds, which depend on the load of the machine
    assert max(n_overtaken) <= 2 * N_SLOTS


# the tokens that are recomputed after a pause are not prompt tokens: they must not show in the timings and the metrics
def test_kv_preempt_timings():
    server.start()
    # the prompts of one request start together, separate requests may arrive too late to fill the pool
    res = server.make_request("POST", "/completion", {
        "prompt": [f"{i} Once upon a time, there was a" for i in range(4)], "n_predict": 110, "cache_prompt": False,
    })
    assert res.status_code == 200
    assert len(res.body) == 4
    assert get_preempt_metrics()["kv_preemptions_total"] > 0
    for body in res.body:
        assert body["timings"]["prompt_n"] == body["tokens_evaluated"]
        assert body["timings"]["predicted_n"] == 110
        assert body["timings"]["predicted_per_second"] > 0
    n_prompt = sum(body["tokens_evaluated"] for body in res.body)
    for line in server.make_request("GET", "/metrics").body.splitlines():
        if line.startswith("llamacpp:prompt_tokens_total "):
            assert float(line.split(" ", 1)[1]) == n_prompt


# a request whose cached prompt waits for cells is cancelled: the cached prompt is there for the next one
def test_kv_preempt_cancelled_wait_keeps_cached_prompt():
    server.n_slots = 2
    server.n_ctx = 16384
    server.override_kv = "llama.context_length=int:16384" # a slot gets no more than the training context
    server.cache_ram = 100
    server.kv_unified_preempt_ram = 64
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    server.start()

    def wait_for_log(text):
        t_end = time.time() + 30
        while time.time() < t_end:
            with open(server.log_path, encoding="utf-8", errors="replace") as f:
                if text in f.read():
                    return
            time.sleep(0.01)
        raise AssertionError(f"not in the log: {text}")

    prompt = [100 + i % 300 for i in range(6000)]
    data = {"prompt": prompt, "n_predict": 1}
    assert server.make_request("POST", "/completion", data).body["timings"]["prompt_n"] == len(prompt)

    def post(data):
        conn = http.client.HTTPConnection(server.server_host, server.server_port, timeout=30)
        conn.request("POST", "/completion", json.dumps(data), {"Content-Type": "application/json"})
        return conn

    # holds the cells that the first prompt needs
    conn_other = post({"prompt": [400 - i % 300 for i in range(10500)], "n_predict": 5000, "ignore_eos": True, "stream": True})
    res_other = conn_other.getresponse()
    assert res_other.readline().startswith(b"data")

    conn = post(data)
    wait_for_log("waits for room")
    conn.close()
    wait_for_log("go to the prompt cache")
    res_other.close()
    conn_other.close()

    res = server.make_request("POST", "/completion", data)
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] == len(prompt) - 1
