"""Choosing the next token: greedy, temperature, top-k and top-p.

What it is: the step that turns 50,257 scores into one token id.

Why it exists in a voice agent: spoken replies should be steady. Low
temperature and a tight top-p keep the agent on script; high values make it
wander, and nobody can skim a spoken answer to find the useful part.

Tour stop: S13.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class SamplingConfig:
    temperature: float = 0.8     # 0 means greedy
    top_k: int = 0               # 0 means off
    top_p: float = 1.0           # 1 means off
    seed: int = 0


GREEDY = SamplingConfig(temperature=0.0)


def next_token_probs(logits: torch.Tensor, cfg: SamplingConfig) -> torch.Tensor:
    """[S13] Scores (vocab,) to probabilities after temperature, then top-k, then top-p."""
    if cfg.temperature <= 0:
        return torch.zeros_like(logits).index_fill_(0, logits.argmax(), 1.0)
    logits = logits / cfg.temperature
    if 0 < cfg.top_k < logits.numel():
        kth_best = logits.topk(cfg.top_k).values[-1]
        logits = logits.masked_fill(logits < kth_best, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    if cfg.top_p < 1.0:
        ordered, order = probs.sort(descending=True)
        # Keep a token if the ones ahead of it have not reached top_p yet. The best one always stays.
        ahead = ordered.cumsum(0) - ordered
        probs = probs.index_fill(0, order[ahead >= cfg.top_p], 0.0)
        probs = probs / probs.sum()
    return probs


class Sampler:
    """Holds the random generator, so the same seed gives the same reply."""

    def __init__(self, cfg: SamplingConfig, device=None):
        self.cfg = cfg
        self.generator = torch.Generator(device=device or "cpu").manual_seed(cfg.seed)

    def pick(self, logits: torch.Tensor) -> int:
        if self.cfg.temperature <= 0:
            return int(logits.argmax())
        return int(torch.multinomial(next_token_probs(logits, self.cfg), 1, generator=self.generator))
