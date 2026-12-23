"""Byte-level BPE: train merges, encode text to ids, decode ids back to text.

What it is: byte pair encoding from scratch. Text becomes UTF-8 bytes, and the
most frequent adjacent pair is merged into a new token, again and again. The
256 single bytes are always in the vocabulary, so nothing is ever "unknown".

Why it exists in a voice agent: the model never sees letters or digits, only
these ids. Phone numbers, ALL-CAPS transcripts and spelled names break in ways
that make sense only once you see the tokens.

Tour stops: S1 pre-splitting, S2 training, S3 encoding, S4 decoding.
"""
from __future__ import annotations

import heapq
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import regex

from p09_gpt import END_OF_TEXT

BYTE_COUNT = 256
# [S1] GPT-2's pre-split: contractions, words, numbers, punctuation, whitespace.
# Merges never cross these chunks, so "order now" can't become one token.
SPLIT_PATTERN = regex.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

Pair = tuple[int, int]


def merge_pair(ids: list[int], pair: Pair, new_id: int) -> list[int]:
    """Replace every occurrence of `pair` in `ids` with `new_id`, left to right."""
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def count_chunks(texts: Iterable[str]) -> Counter:
    """How often each pre-split chunk occurs. Training needs only these counts, not the raw text."""
    chunks: Counter = Counter()
    for text in texts:
        chunks.update(SPLIT_PATTERN.findall(text))
    return chunks


class MergeTrainer:
    """Keeps pair counts up to date while merging, instead of recounting every round."""

    def __init__(self, chunks: Counter):
        self.words = [list(chunk.encode("utf-8")) for chunk in chunks]
        self.freqs = list(chunks.values())
        self.counts: Counter = Counter()
        self.where: dict[Pair, set[int]] = defaultdict(set)
        for index, word in enumerate(self.words):
            for pair in zip(word, word[1:]):
                self.counts[pair] += self.freqs[index]
                self.where[pair].add(index)
        self.heap = [(-count, pair) for pair, count in self.counts.items()]
        heapq.heapify(self.heap)

    def most_frequent(self) -> tuple[Pair, int] | None:
        """Pop until an entry matches the current count. Ties go to the smaller pair of ids."""
        while self.heap:
            negative_count, pair = heapq.heappop(self.heap)
            if self.counts.get(pair, 0) == -negative_count and negative_count < 0:
                return pair, -negative_count
        return None

    def apply(self, pair: Pair, new_id: int) -> None:
        """[S2] Merge `pair` in the words that contain it and fix only the counts that changed."""
        changed: set[Pair] = set()
        for index in self.where.pop(pair):
            old, freq = self.words[index], self.freqs[index]
            new = merge_pair(old, pair, new_id)
            for p in zip(old, old[1:]):
                self.counts[p] -= freq
                changed.add(p)
            for p in zip(new, new[1:]):
                self.counts[p] += freq
                self.where[p].add(index)
                changed.add(p)
            self.words[index] = new
        for p in changed:
            if self.counts[p] > 0:
                heapq.heappush(self.heap, (-self.counts[p], p))


class BPETokenizer:
    """Merges plus a byte table. `byte_order[i]` is the byte that has id i."""

    def __init__(self, merges: list[Pair], byte_order: list[int] | None = None):
        self.merges = merges
        self.byte_order = byte_order or list(range(BYTE_COUNT))
        self.byte_to_id = [0] * BYTE_COUNT
        for token_id, byte in enumerate(self.byte_order):
            self.byte_to_id[byte] = token_id
        self.ranks = {pair: BYTE_COUNT + i for i, pair in enumerate(merges)}
        self.token_bytes = [bytes([b]) for b in self.byte_order]
        for left, right in merges:
            self.token_bytes.append(self.token_bytes[left] + self.token_bytes[right])
        self.eot_id = len(self.token_bytes)      # the special token takes the last id
        self.token_bytes.append(b"")
        self.vocab_size = len(self.token_bytes)
        self._cache: dict[str, list[int]] = {}

    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int, trace: int = 0) -> "BPETokenizer":
        """Learn `vocab_size - 257` merges (256 bytes and one special token are free)."""
        trainer = MergeTrainer(count_chunks(texts))
        merges: list[Pair] = []
        names = [bytes([b]) for b in range(BYTE_COUNT)]
        while len(merges) < vocab_size - BYTE_COUNT - 1:
            best = trainer.most_frequent()
            if best is None:
                break
            pair, count = best
            names.append(names[pair[0]] + names[pair[1]])
            if len(merges) < trace:
                print(f"  merge {len(merges) + 1:>3}: {names[pair[0]]!r:>10} + {names[pair[1]]!r:<10}"
                      f" -> {names[-1]!r:<12} seen {count:,} times")
            trainer.apply(pair, BYTE_COUNT + len(merges))
            merges.append(pair)
        return cls(merges)

    def _encode_chunk(self, chunk: str) -> list[int]:
        """[S3] Apply merges in the order they were learned: lowest rank first."""
        ids = [self.byte_to_id[b] for b in chunk.encode("utf-8")]
        while len(ids) > 1:
            pair = min(zip(ids, ids[1:]), key=lambda p: self.ranks.get(p, float("inf")))
            if pair not in self.ranks:
                break
            ids = merge_pair(ids, pair, self.ranks[pair])
        return ids

    def encode(self, text: str, allow_special: bool = False) -> list[int]:
        """Text to ids. A caller who types '<|endoftext|>' gets plain characters unless allow_special."""
        if allow_special and END_OF_TEXT in text:
            head, tail = text.split(END_OF_TEXT, 1)
            return self.encode(head) + [self.eot_id] + self.encode(tail, allow_special=True)
        ids: list[int] = []
        for chunk in SPLIT_PATTERN.findall(text):
            cached = self._cache.get(chunk)
            if cached is None:
                cached = self._cache[chunk] = self._encode_chunk(chunk)
            ids.extend(cached)
        return ids

    def decode_bytes(self, ids: Iterable[int]) -> bytes:
        return b"".join(self.token_bytes[i] for i in ids)

    def decode(self, ids: Iterable[int]) -> str:
        """[S4] Join the bytes first, then read them as UTF-8. One token may hold half a character."""
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"merges": self.merges, "byte_order": self.byte_order}))

    @classmethod
    def load(cls, path: Path) -> "BPETokenizer":
        raw = json.loads(path.read_text())
        return cls([tuple(p) for p in raw["merges"]], raw["byte_order"])
