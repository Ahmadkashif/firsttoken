"""Streaming generation: prefill the prompt, then decode one token at a time.

What it is: a Python generator that yields token ids as they are made, with
the KV cache on or off, and a detokenizer that never prints half a character.

Why it exists in a voice agent: text-to-speech starts on the first words, so
tokens must leave the model as they are made, not when the reply is finished.

Tour stops: S14 prefill and decode, S15 safe streaming text.
"""
from __future__ import annotations

import codecs
from typing import Iterable, Iterator

import torch

from p09_gpt.bpe import BPETokenizer
from p09_gpt.kvcache import KVCache
from p09_gpt.model import GPT
from p09_gpt.sampling import GREEDY, Sampler, SamplingConfig


@torch.inference_mode()
def stream_tokens(model: GPT, prompt: list[int], max_new: int, sampling: SamplingConfig = GREEDY,
                  use_cache: bool = True, cache: KVCache | None = None, stop_id: int | None = None,
                  last_only: bool = True, inject: str = "none") -> Iterator[int]:
    """Yield new token ids one by one.

    Pass a `cache` that already holds a prefix and `prompt` must be only the
    tokens after it. That is prefix reuse.
    """
    device = model.tok_emb.weight.device
    sampler = Sampler(sampling, device)
    if not use_cache:
        yield from _stream_without_cache(model, prompt, max_new, sampler, stop_id, last_only)
        return
    if cache is None:
        cache = model.new_cache(min(model.cfg.context, len(prompt) + max_new))
    # [S14] Prefill: the whole prompt in one pass. This is nearly all of TTFT.
    logits = model(torch.tensor([prompt], device=device), cache, last_only=last_only)
    frozen_position = cache.length
    for made in range(1, max_new + 1):
        token = sampler.pick(logits[0, -1])
        yield token
        if token == stop_id or made == max_new or cache.length >= model.cfg.context:
            return
        # Decode: one token in, one token out. The cache supplies the past.
        start = frozen_position if inject == "cache-pos" else None
        logits = model(torch.tensor([[token]], device=device), cache, last_only=True, start=start)


def _stream_without_cache(model: GPT, prompt: list[int], max_new: int, sampler: Sampler,
                          stop_id: int | None, last_only: bool) -> Iterator[int]:
    """The slow way: run the prompt and every token so far again, for each new token."""
    ids = list(prompt)
    for _ in range(max_new):
        logits = model(torch.tensor([ids], device=model.tok_emb.weight.device), last_only=last_only)
        token = sampler.pick(logits[0, -1])
        yield token
        ids.append(token)
        if token == stop_id or len(ids) > model.cfg.context:
            return


def stream_text(tokenizer: BPETokenizer, tokens: Iterable[int], inject: str = "none") -> Iterator[str]:
    """[S15] Token ids to printable text. Bytes of an unfinished character wait for the next token."""
    if inject == "split-utf8":
        for token in tokens:
            yield tokenizer.decode([token])        # the fault: each token decoded on its own
        return
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    for token in tokens:
        yield decoder.decode(tokenizer.token_bytes[token])
    yield decoder.decode(b"", final=True)


def generate(model: GPT, prompt: list[int], max_new: int, **options) -> list[int]:
    return list(stream_tokens(model, prompt, max_new, **options))
