"""Latency: time to first token, time between tokens, and what the cache costs.

What it is: a timer for ANY token stream (`measure_stream`), plus the sweeps
this build reports: TTFT and tokens per second against prompt length with the
cache on and off, prefix reuse, and memory bandwidth.

Why it exists in a voice agent: TTFT is the silence a caller hears from the
language model. `measure_stream` takes any function that returns an iterable
of tokens or text pieces, so later builds can import it for their own models:

    from p09_gpt.bench import measure_stream
    timing = measure_stream(lambda: client.stream("Hello"))
    timing.ttft_ms, timing.tokens_per_s

Tour stops: S20 the timer, S21 the sweep, S22 prefix reuse, S23 bandwidth.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from statistics import median
from typing import Any, Callable, Iterable

import torch

from p09_gpt import OUTPUT_DIR
from p09_gpt.console import load_average
from p09_gpt.generate import stream_tokens
from p09_gpt.kvcache import cache_bytes
from p09_gpt.model import GPT

BUSY_LOAD = 4.0              # above this, another job is probably sharing our cores


@dataclass
class StreamTiming:
    """When each item arrived, in seconds after the request was made."""

    arrivals_s: list[float] = field(default_factory=list)
    items: list[Any] = field(default_factory=list)

    @property
    def ttft_ms(self) -> float:
        return self.arrivals_s[0] * 1000

    @property
    def gaps_ms(self) -> list[float]:
        """Inter-token latency: the wait before each token after the first."""
        return [(b - a) * 1000 for a, b in zip(self.arrivals_s, self.arrivals_s[1:])]

    @property
    def tokens_per_s(self) -> float:
        """Decode speed only. The first token is left out, because TTFT already counts it."""
        return (len(self.arrivals_s) - 1) / (self.arrivals_s[-1] - self.arrivals_s[0])


def measure_stream(start: Callable[[], Iterable[Any]], sync: Callable[[], None] | None = None) -> StreamTiming:
    """[S20] Start the clock, start the stream, note when each item arrives.

    `sync` waits for a GPU to finish (torch.cuda.synchronize). Without it a GPU
    run would time the request, not the work.
    """
    timing = StreamTiming()
    began = time.perf_counter()
    for item in start():
        if sync is not None:
            sync()
        timing.arrivals_s.append(time.perf_counter() - began)
        timing.items.append(item)
    if not timing.items:
        raise ValueError("the stream produced nothing, so there is no first token to time")
    return timing


def sync_for(model: GPT) -> Callable[[], None] | None:
    return torch.cuda.synchronize if model.tok_emb.weight.device.type == "cuda" else None


def sweep(model: GPT, prompt_ids: list[int], lengths: list[int], new_tokens: int, repeats: int,
          modes: list[bool], last_only: bool = True) -> list[dict]:
    """[S21] Cache on and off are alternated, so a busy moment hits both rather than one."""
    runs: dict[tuple[int, bool], list[StreamTiming]] = {(n, m): [] for n in lengths for m in modes}
    loads: dict[int, list[float]] = {n: [] for n in lengths}
    measure_stream(lambda: stream_tokens(model, prompt_ids[:16], 2))      # warm up, not counted
    for _ in range(repeats):
        for n in lengths:
            for use_cache in modes:
                runs[n, use_cache].append(measure_stream(
                    lambda: stream_tokens(model, prompt_ids[:n], new_tokens, use_cache=use_cache,
                                          last_only=last_only), sync_for(model)))
            loads[n].append(load_average())
    return [summarize(n, mode, timings, max(loads[n])) for (n, mode), timings in runs.items()]


def summarize(prompt_tokens: int, use_cache: bool, timings: list[StreamTiming], load: float) -> dict:
    ttfts = [t.ttft_ms for t in timings]
    gaps = [g for t in timings for g in t.gaps_ms]
    return {"prompt_tokens": prompt_tokens, "cache": use_cache,
            "ttft_ms_median": median(ttfts), "ttft_ms_best": min(ttfts),
            "gap_ms_median": median(gaps), "gap_ms_best": min(gaps),
            "tokens_per_s_median": median(t.tokens_per_s for t in timings),
            "tokens_per_s_best": max(t.tokens_per_s for t in timings),
            "total_ms_median": median(t.arrivals_s[-1] * 1000 for t in timings),
            "load_max": load, "tokens": timings[0].items, "arrivals_s": timings[0].arrivals_s}


def speedups(rows: list[dict]) -> dict[int, float]:
    """Uncached gap divided by cached gap at each prompt length."""
    gap = {(r["prompt_tokens"], r["cache"]): r["gap_ms_median"] for r in rows}
    return {n: gap[n, False] / gap[n, True] for n, cached in gap if cached and (n, False) in gap}


def prefix_reuse(model: GPT, system: list[int], user: list[int], repeats: int, new_tokens: int = 8) -> dict:
    """[S22] The system prompt never changes between turns, so prefill it once and keep its cache."""
    full, reused, first_full, first_reused = [], [], None, None
    cache = model.new_cache(len(system) + len(user) + new_tokens)
    with torch.inference_mode():
        model(torch.tensor([system], device=model.tok_emb.weight.device), cache, last_only=True)
    for _ in range(repeats):
        cold = measure_stream(lambda: stream_tokens(model, system + user, new_tokens), sync_for(model))
        cache.truncate(len(system))            # drop the last turn, keep the system prompt
        warm = measure_stream(lambda: stream_tokens(model, user, new_tokens, cache=cache), sync_for(model))
        full.append(cold.ttft_ms)
        reused.append(warm.ttft_ms)
        first_full, first_reused = cold.items, warm.items
    return {"system_tokens": len(system), "user_tokens": len(user), "repeats": repeats,
            "ttft_full_ms_median": median(full), "ttft_full_ms_best": min(full),
            "ttft_reused_ms_median": median(reused), "ttft_reused_ms_best": min(reused),
            "same_tokens": first_full == first_reused, "load": load_average(),
            "kept_cache_bytes": cache_bytes(model.cfg.layers, model.cfg.heads, model.cfg.head_dim, len(system))}


def read_bandwidth_gb_s(megabytes: int = 512, repeats: int = 7) -> float:
    """[S23] Best speed at which this CPU can read a large array from memory (sum of floats)."""
    block = torch.ones(megabytes * 1_000_000 // 4)
    times = []
    for _ in range(repeats):
        began = time.perf_counter()
        block.sum()
        times.append(time.perf_counter() - began)
    return megabytes / 1000 / min(times)


def save_report(name: str, report: dict) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / f"{name}.json").write_text(json.dumps(report, indent=1))
