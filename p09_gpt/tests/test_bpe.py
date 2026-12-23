"""The two tokenizer acceptance tests, plus the trainer checked by hand."""
from __future__ import annotations

import random

import pytest

from p09_gpt import END_OF_TEXT, corpus
from p09_gpt.bpe import BPETokenizer, merge_pair

RANDOM_STRINGS = 10_000
# Latin, accents, Greek, Cyrillic, Arabic, Devanagari, Thai, kana, CJK, Hangul, emoji, joiners, spaces.
RANGES = [(32, 126), (0xA0, 0x24F), (0x370, 0x3FF), (0x400, 0x4FF), (0x600, 0x6FF), (0x900, 0x97F),
          (0xE00, 0xE7F), (0x3040, 0x30FF), (0x4E00, 0x9FFF), (0xAC00, 0xD7A3), (0x1F300, 0x1FAFF),
          (0x200B, 0x200F), (9, 13)]


@pytest.fixture(scope="module")
def random_strings() -> list[str]:
    rng = random.Random(0)
    return ["".join(chr(rng.randint(*rng.choice(RANGES))) for _ in range(rng.randint(0, 40)))
            for _ in range(RANDOM_STRINGS)]


@pytest.fixture(scope="module")
def small_tokenizer() -> BPETokenizer:
    return BPETokenizer.train(["the caller called about the call", "cancel the order, order 555-0142"] * 5, 300)


def test_roundtrip_10k_random_unicode(small_tokenizer, random_strings):
    assert all(small_tokenizer.decode(small_tokenizer.encode(s)) == s for s in random_strings)


def test_gpt2_merges_roundtrip(gpt2_tokenizer, random_strings):
    assert all(gpt2_tokenizer.decode(gpt2_tokenizer.encode(s)) == s for s in random_strings)


def test_matches_tiktoken(gpt2_tokenizer, random_strings, splits):
    from p09_gpt.gpt2_vocab import tiktoken_gpt2

    reference = tiktoken_gpt2()
    texts = random_strings + splits["val"] + corpus.librispeech_transcripts()
    wrong = [t for t in texts if gpt2_tokenizer.encode(t) != reference.encode_ordinary(t)]
    assert not wrong
    assert gpt2_tokenizer.vocab_size == 50_257


def test_first_merge_is_the_most_frequent_pair():
    tokenizer = BPETokenizer.train(["aab aab aab ab"], 259)      # 'ab' occurs 4 times, more than any other pair
    assert tokenizer.token_bytes[256] == b"ab"


def test_fast_trainer_matches_recounting_every_round():
    """The incremental counts must give the same merges as the slow, obvious algorithm."""
    from collections import Counter

    from p09_gpt.bpe import count_chunks

    texts = ["she sells sea shells by the sea shore", "the shells she sells are sea shells"]
    words = {tuple(c.encode()): n for c, n in count_chunks(texts).items()}
    expected = []
    for step in range(20):
        counts: Counter = Counter()
        for word, n in words.items():
            for pair in zip(word, word[1:]):
                counts[pair] += n
        best = min(counts, key=lambda p: (-counts[p], p))
        expected.append(best)
        words = {tuple(merge_pair(list(w), best, 256 + step)): n for w, n in words.items()}
    assert BPETokenizer.train(texts, 257 + 20).merges == expected


def test_typed_special_token_is_plain_text(small_tokenizer):
    """A caller who says or types the marker must not be able to end the document."""
    assert small_tokenizer.eot_id not in small_tokenizer.encode(END_OF_TEXT)
    assert small_tokenizer.encode(END_OF_TEXT, allow_special=True) == [small_tokenizer.eot_id]


def test_save_and_load(small_tokenizer, tmp_path):
    small_tokenizer.save(tmp_path / "t.json")
    text = "order 555-0142 🙂"
    assert BPETokenizer.load(tmp_path / "t.json").encode(text) == small_tokenizer.encode(text)
