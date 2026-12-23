"""A bigram language model: predict the next token from the current one only.

What it is: counts of which token follows which, smoothed so unseen pairs
still get some probability (Witten-Bell: a token with many different
followers gives more weight to the overall token frequencies).

Why it exists: a loss means little on its own. If the GPT can't beat a lookup
table, attention has learned nothing. P5 builds n-gram models in full.
"""
from __future__ import annotations

import numpy as np


class Bigram:
    def __init__(self, train_ids: np.ndarray, vocab_size: int):
        self.vocab_size = vocab_size
        codes, self.pair_counts = np.unique(self._codes(train_ids), return_counts=True)
        self.pair_codes = codes
        self.context_counts = np.bincount(train_ids[:-1], minlength=vocab_size)
        self.follower_types = np.bincount(codes // vocab_size, minlength=vocab_size)
        unigram = np.bincount(train_ids, minlength=vocab_size) + 1.0    # add one: nothing is impossible
        self.unigram = unigram / unigram.sum()

    def _codes(self, ids: np.ndarray) -> np.ndarray:
        return ids[:-1].astype(np.int64) * self.vocab_size + ids[1:]

    def nll_nats(self, ids: np.ndarray) -> np.ndarray:
        """Surprise at each token of ids[1:], given the token before it."""
        codes = self._codes(ids)
        at = np.minimum(np.searchsorted(self.pair_codes, codes), len(self.pair_codes) - 1)
        seen = np.where(self.pair_codes[at] == codes, self.pair_counts[at], 0)
        current, following = ids[:-1], ids[1:]
        types = np.maximum(self.follower_types[current], 1)
        total = self.context_counts[current] + types
        return -np.log((seen + types * self.unigram[following]) / total)
