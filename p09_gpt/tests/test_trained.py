"""The trained support model: better than a lookup table, and recognizably in its domain."""
from __future__ import annotations

import regex

from p09_gpt.generate import generate
from p09_gpt.sampling import SamplingConfig
from p09_gpt.train import score, score_bigram

QUESTIONS = ["I want to cancel my order", "when will I get my refund?", "how do I change my shipping address?",
             "I forgot my password", "can I talk to a person?"]
MIN_KNOWN_WORDS = 0.90
SUPPORT_WORDS = {"assist", "help", "order", "account", "customer", "refund", "support", "team", "address",
                 "password", "contact", "information"}


def test_beats_bigram(trained, splits):
    model, tokenizer, _ = trained
    ours = score(model, tokenizer, splits["val"])
    baseline = score_bigram(tokenizer, splits["val"], model.cfg.context)
    assert ours["tokens"] == baseline["tokens"]
    assert ours["bits_per_byte"] < baseline["bits_per_byte"]


def test_samples_in_domain(trained, splits):
    model, tokenizer, _ = trained
    known = set(regex.findall(r"\p{L}+", " ".join(splits["train"]).lower()))
    words = []
    for seed, question in enumerate(QUESTIONS):
        ids = generate(model, tokenizer.encode(f"Customer: {question}\nAgent:"), 80,
                       sampling=SamplingConfig(0.5, top_p=0.9, seed=seed), stop_id=tokenizer.eot_id)
        reply = regex.findall(r"\p{L}+", tokenizer.decode(ids).lower())
        assert SUPPORT_WORDS & set(reply), f"no support vocabulary in the reply to {question!r}"
        words += reply
    assert sum(w in known for w in words) / len(words) >= MIN_KNOWN_WORDS


def test_split_shares_no_answer(splits):
    answers = {name: {d.split("\nAgent: ", 1)[1] for d in docs} for name, docs in splits.items()}
    assert not answers["train"] & answers["val"]
