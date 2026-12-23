"""Cache, sampling and streaming."""
from __future__ import annotations

import pytest
import torch

from p09_gpt.bpe import BPETokenizer
from p09_gpt.generate import generate, stream_text, stream_tokens
from p09_gpt.kvcache import KVCache, cache_bytes
from p09_gpt.sampling import Sampler, SamplingConfig, next_token_probs

SUPPORT_PROMPTS = ["Customer: I want to cancel my order\nAgent:", "Customer: where is my refund?\nAgent:",
                   "Customer: HELP\nAgent:"]
GPT2_PROMPTS = ["The caller asked about her appointment, and the receptionist said", "My number is 555-0142 and",
                "Voilà 🙂"]


def test_greedy_identical_tiny(tiny_model):
    prompt = torch.randint(0, 300, (10,)).tolist()
    assert generate(tiny_model, prompt, 38) == generate(tiny_model, prompt, 38, use_cache=False)


@pytest.mark.parametrize("prompt", SUPPORT_PROMPTS)
def test_greedy_identical_own_model(trained, prompt):
    model, tokenizer, _ = trained
    ids = tokenizer.encode(prompt)
    assert generate(model, ids, 100) == generate(model, ids, 100, use_cache=False)


@pytest.mark.parametrize("prompt", GPT2_PROMPTS)
def test_greedy_identical_gpt2(gpt2_model, gpt2_tokenizer, prompt):
    ids = gpt2_tokenizer.encode(prompt)
    assert generate(gpt2_model, ids, 32) == generate(gpt2_model, ids, 32, use_cache=False)


def test_reused_prefix_gives_the_same_tokens(tiny_model):
    system, user = list(range(20)), [7, 8, 9]
    cache = tiny_model.new_cache()
    with torch.inference_mode():
        tiny_model(torch.tensor([system]), cache)
    for _ in range(2):                          # two turns on one kept prefix
        cache.truncate(len(system))
        assert generate(tiny_model, user, 10, cache=cache) == generate(tiny_model, system + user, 10)


def test_cache_bytes_match_the_formula():
    cache = KVCache(12, 1, 12, 1024, 64)
    assert cache.allocated_bytes() == cache_bytes(12, 12, 64, 1024) == 75_497_472
    cache.advance(100)
    assert cache.used_bytes() == 100 * 73_728


def test_cache_refuses_to_overflow(tiny_model):
    with pytest.raises(ValueError, match="cache holds"):
        tiny_model(torch.zeros(1, 9, dtype=torch.long), tiny_model.new_cache(8))


def test_cache_position_fault_changes_the_output(tiny_model):
    prompt = list(range(10))
    healthy = tiny_model(torch.tensor([prompt + [5, 6]]))[0, -1]
    cache = tiny_model.new_cache()
    tiny_model(torch.tensor([prompt]), cache)
    tiny_model(torch.tensor([[5]]), cache, start=10)
    broken = tiny_model(torch.tensor([[6]]), cache, start=10)[0, -1]      # should have been 11
    assert not torch.allclose(healthy, broken, atol=1e-4)


def test_stale_cache_fault_leaks_the_last_caller(gpt2_model, gpt2_tokenizer):
    from p09_gpt.commands_model import STALE_CALLER

    question = gpt2_tokenizer.encode("Customer: What is my booking code?\nAgent: Your booking code is")
    cache = gpt2_model.new_cache()
    with torch.inference_mode():
        gpt2_model(torch.tensor([gpt2_tokenizer.encode(STALE_CALLER)]), cache)
    leaked = gpt2_tokenizer.decode(generate(gpt2_model, question, 12, cache=cache))
    clean = gpt2_tokenizer.decode(generate(gpt2_model, question, 12))
    assert "ZEBRA" in leaked and "ZEBRA" not in clean


HAND_LOGITS = torch.log(torch.tensor([0.5, 0.25, 0.15, 0.1]))


@pytest.mark.parametrize("cfg, expected", [
    (SamplingConfig(1.0), [0.5, 0.25, 0.15, 0.1]),
    (SamplingConfig(0.0), [1, 0, 0, 0]),
    (SamplingConfig(1.0, top_k=2), [2 / 3, 1 / 3, 0, 0]),
    (SamplingConfig(1.0, top_p=0.7), [2 / 3, 1 / 3, 0, 0]),
    (SamplingConfig(1.0, top_p=0.01), [1, 0, 0, 0]),
    (SamplingConfig(0.5), [0.7246, 0.1812, 0.0652, 0.0290]),       # squares, then normalized
])
def test_sampling_by_hand(cfg, expected):
    assert next_token_probs(HAND_LOGITS, cfg).tolist() == pytest.approx(expected, abs=1e-3)


def test_same_seed_same_reply():
    picks = [[Sampler(SamplingConfig(1.0, seed=s)).pick(HAND_LOGITS) for _ in range(1)] for s in (3, 3)]
    assert picks[0] == picks[1]
    one, two = (Sampler(SamplingConfig(1.0, seed=3)) for _ in range(2))
    assert [one.pick(HAND_LOGITS) for _ in range(50)] == [two.pick(HAND_LOGITS) for _ in range(50)]


def test_stream_never_shows_half_a_character():
    tokenizer = BPETokenizer([])                                  # single bytes: every emoji is split
    text = "ok 🙂 café"
    shown = list(stream_text(tokenizer, tokenizer.encode(text)))
    assert "".join(shown) == text and not any("\ufffd" in s for s in shown)
    broken = "".join(stream_text(tokenizer, tokenizer.encode(text), inject="split-utf8"))
    assert "\ufffd" in broken


def test_stop_token_ends_the_stream(tiny_model):
    prompt = [1, 2, 3]
    first = generate(tiny_model, prompt, 1)[0]
    assert list(stream_tokens(tiny_model, prompt, 20, stop_id=first)) == [first]
