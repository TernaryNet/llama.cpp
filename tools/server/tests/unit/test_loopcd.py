import sys
import tempfile
import numpy as np
import pytest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from utils import *

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "gguf-py"))
import gguf  # noqa: E402

server = ServerPreset.tinyllama2()

PROMPT = [260 + (i * 7) % 240 for i in range(150)]


def write_looped_model(path):
    """A small glm-loop model with random weights: 1 layer, a loop of 2 that runs twice, 2 layers after it."""
    rng = np.random.default_rng(1)
    n_layer, n_embd, n_head, q_lora, kv_lora, rope, nope, n_vocab, idx_head, idx_len = 5, 64, 4, 32, 512, 64, 64, 512, 16, 128
    n_ff, n_ff_exp, n_expert = 64, 32, 4
    has_indexer = [True, True, False, True, False]
    w = gguf.GGUFWriter(path, "glm-loop")
    w.add_context_length(1048576)
    w.add_embedding_length(n_embd)
    w.add_block_count(n_layer)
    w.add_feed_forward_length(n_ff)
    w.add_head_count(n_head)
    w.add_head_count_kv(1)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_rope_freq_base(8e6)
    w.add_rope_dimension_count(rope)
    w.add_rope_dimension_sections([8, 12, 12, 0])
    w.add_leading_dense_block_count(1)
    w.add_vocab_size(n_vocab)
    w.add_q_lora_rank(q_lora)
    w.add_kv_lora_rank(kv_lora)
    w.add_key_length(kv_lora + rope)
    w.add_value_length(kv_lora)
    w.add_key_length_mla(nope + rope)
    w.add_value_length_mla(64)
    w.add_expert_feed_forward_length(n_ff_exp)
    w.add_expert_count(n_expert)
    w.add_expert_used_count(2)
    w.add_expert_shared_count(1)
    w.add_expert_weights_scale(2.5)
    w.add_expert_weights_norm(True)
    w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
    w.add_indexer_head_count(idx_head)
    w.add_indexer_key_length(idx_len)
    w.add_indexer_top_k(64)
    w.add_indexer_types(has_indexer)
    w.add_loop_start(1)
    w.add_loop_end(3)
    w.add_loop_count(2)
    w.add_sliding_window(32)
    tokens = ["<unk>", "<s>", "</s>"] + [f"<0x{i:02X}>" for i in range(256)] + [f"w{i}" for i in range(n_vocab - 259)]
    w.add_tokenizer_model("llama")
    w.add_tokenizer_pre("default")
    w.add_token_list(tokens)
    w.add_token_scores([-float(i) for i in range(n_vocab)])
    w.add_token_types([2, 3, 3] + [6] * 256 + [1] * (n_vocab - 259))
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)

    def t(name, *shape, scale=None, ones=False):
        x = 1 + 0.1 * rng.standard_normal(shape) if ones else rng.standard_normal(shape) * (scale or shape[-1] ** -0.5)
        small = len(shape) == 1 or "gate_inp" in name or "loop_gate" in name
        w.add_tensor(name, x.astype(np.float32 if small else np.float16))

    t("token_embd.weight", n_vocab, n_embd, scale=1.0)
    t("output_norm.weight", n_embd, ones=True)
    t("output.weight", n_vocab, n_embd, scale=0.3)
    for i in range(2):
        t(f"loop_gate_{i}.weight", 1, n_embd)
        t(f"loop_gate_{i}.bias", 1, scale=0.1)
    for i in range(n_layer):
        b = f"blk.{i}."
        for name, size in (("attn_norm", n_embd), ("attn_q_a_norm", q_lora), ("attn_kv_a_norm", kv_lora), ("ffn_norm", n_embd)):
            t(b + name + ".weight", size, ones=True)
        t(b + "attn_q_a.weight", q_lora, n_embd)
        t(b + "attn_q_b.weight", n_head * (nope + rope), q_lora, scale=0.2)
        t(b + "attn_kv_a_mqa.weight", kv_lora + rope, n_embd)
        t(b + "attn_k_b.weight", n_head, kv_lora, nope)
        t(b + "attn_v_b.weight", n_head, 64, kv_lora)
        t(b + "attn_output.weight", n_embd, n_head * 64)
        if has_indexer[i]:
            t(b + "indexer.k_norm.weight", idx_len, ones=True)
            t(b + "indexer.k_norm.bias", idx_len, scale=0.1)
            t(b + "indexer.proj.weight", idx_head, n_embd)
            t(b + "indexer.attn_k.weight", idx_len, n_embd)
            t(b + "indexer.attn_q_b.weight", idx_head * idx_len, q_lora)
        if i == 0:
            t(b + "ffn_gate.weight", n_ff, n_embd)
            t(b + "ffn_down.weight", n_embd, n_ff)
            t(b + "ffn_up.weight", n_ff, n_embd)
            continue
        t(b + "ffn_gate_inp.weight", n_expert, n_embd)
        t(b + "exp_probs_b.bias", n_expert, scale=0.1)
        t(b + "ffn_gate_exps.weight", n_expert, n_ff_exp, n_embd)
        t(b + "ffn_down_exps.weight", n_expert, n_embd, n_ff_exp)
        t(b + "ffn_up_exps.weight", n_expert, n_ff_exp, n_embd)
        t(b + "ffn_gate_shexp.weight", n_ff_exp, n_embd)
        t(b + "ffn_down_shexp.weight", n_embd, n_ff_exp)
        t(b + "ffn_up_shexp.weight", n_ff_exp, n_embd)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


@pytest.fixture(scope="module")
def looped_model(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("loopcd") / "looped.gguf")
    write_looped_model(path)
    return path


def looped_server(path, loopcd=None):
    res = ServerPreset.tinyllama2()
    res.model_hf_repo = None
    res.model_hf_file = None
    res.model_file = path
    res.model_alias = "looped"
    res.n_slots = 4
    res.n_ctx = 2048
    res.kv_unified = True
    res.server_slots = True
    res.loopcd = loopcd
    return res


def complete(srv, slot=0, **extra):
    res = srv.make_request("POST", "/completion", {
        "prompt": PROMPT[slot:], "n_predict": 24, "temperature": 0.0, "ignore_eos": True, "return_tokens": True, "id_slot": slot, "cache_prompt": False, **extra})
    assert res.status_code == 200, res.body
    return res.body


def chat(srv, **extra):
    res = srv.make_request("POST", "/v1/chat/completions", {
        "messages": [{"role": "user", "content": "What is a loop?"}], "max_tokens": 24, "temperature": 0.0, "ignore_eos": True, **extra})
    assert res.status_code == 200, res.body
    return res.body["choices"][0]["message"]["content"]


def test_loopcd_server_and_request(looped_model):
    global server
    server = looped_server(looped_model)
    server.start()
    plain = [complete(server, slot=i) for i in range(4)]
    assert "loopcd" not in plain[0]["generation_settings"]
    assert "loopcd" not in server.make_request("GET", "/props").body
    # a server without it: no silent answer without it
    res = server.make_request("POST", "/completion", {"prompt": PROMPT, "n_predict": 1, "loopcd": 0.3})
    assert res.status_code == 400
    assert "--loopcd" in res.body["error"]["message"]
    complete(server, loopcd=0)
    plain_chat = chat(server)
    server.stop()

    server = looped_server(looped_model, loopcd=0.3)
    server.start()
    props = server.make_request("GET", "/props").body["loopcd"]
    assert props["w"] == pytest.approx(0.3) and props["n_layers"] == 2
    on = [complete(server, slot=i) for i in range(4)]
    assert on[0]["generation_settings"]["loopcd"] == pytest.approx(0.3)
    assert [x["tokens"] for x in on] != [x["tokens"] for x in plain]
    assert complete(server, loopcd=0.3)["tokens"] == on[0]["tokens"]
    # weight 0: the words of the server without LoopCD
    assert [complete(server, slot=i, loopcd=0)["tokens"] for i in range(4)] == [x["tokens"] for x in plain]
    # side by side, each request with its own weight
    with ThreadPoolExecutor(4) as pool:
        mixed = list(pool.map(lambda i: complete(server, slot=i, **({"loopcd": 0} if i % 2 else {}))["tokens"], range(4)))
    assert mixed == [(plain if i % 2 else on)[i]["tokens"] for i in range(4)]
    assert server.make_request("POST", "/completion", {"prompt": PROMPT, "n_predict": 1, "loopcd": -1}).status_code == 400
    # the chat endpoint takes the field, too
    assert chat(server, loopcd=0) == plain_chat
    assert chat(server) == chat(server, loopcd=0.3) != plain_chat


def test_loopcd_saved_slot(looped_model):
    global server
    with tempfile.TemporaryDirectory() as folder:
        server = looped_server(looped_model, loopcd=0.3)
        server.slot_save_path = folder
        server.start()
        first = complete(server)
        assert server.make_request("POST", "/slots/0?action=save", {"filename": "a.bin"}).status_code == 200
        assert server.make_request("POST", "/slots/0?action=erase").status_code == 200
        assert server.make_request("POST", "/slots/0?action=restore", {"filename": "a.bin"}).status_code == 200
        again = complete(server, cache_prompt=True)
        assert again["tokens"] == first["tokens"]
        assert again["timings"]["cache_n"] > 0
        server.stop()
        # the second cache is part of the slot: without LoopCD it does not fit
        server = looped_server(looped_model)
        server.slot_save_path = folder
        server.start()
        assert server.make_request("POST", "/slots/0?action=restore", {"filename": "a.bin"}).status_code == 400
        complete(server)


def test_loopcd_prompt_cache_on_disk(looped_model):
    """Prompts that were stored with LoopCD are read again without it, and the other way round."""
    global server
    with tempfile.TemporaryDirectory() as folder:
        words = {}
        for turn, loopcd in enumerate((0.3, None, 0.3)):
            server = looped_server(looped_model, loopcd=loopcd)
            server.cache_disk = folder
            server.cache_disk_min_tokens = 1
            server.start()
            tokens = complete(server, cache_prompt=True)["tokens"]
            complete(server, slot=1, cache_prompt=True)
            assert words.setdefault(loopcd, tokens) == tokens
            server.stop()
        assert words[None] != words[0.3]


def test_loopcd_is_refused_by_other_models(tmp_path):
    global server
    server = ServerPreset.tinyllama2()
    server.loopcd = 0.3
    server.log_path = str(tmp_path / "server.log")
    with pytest.raises(RuntimeError):
        server.start()
    # the log is closed by stop() only, and Windows lets nobody remove an open file
    server.stop()
    with open(server.log_path, encoding="utf-8", errors="replace") as f:
        assert "LoopCD needs a model with a loop" in f.read()
