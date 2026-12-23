"""The KV cache: remember each token's keys and values so they are computed once.

What it is: two preallocated tensors per model, shaped (layers, batch, heads,
tokens, head_dim), and a length counter. New keys and values are written at
the end; attention reads everything up to the length.

Why it exists in a voice agent: without it, every new token reprocesses the
whole conversation. With it, only the first token pays for the prompt. Keep
the cache of a system prompt and the next turn skips that part as well.

Tour stops: S10 update, S11 memory formula, S12 prefix reuse.
"""
from __future__ import annotations

import torch


def cache_bytes(layers: int, heads: int, head_dim: int, tokens: int, bytes_per_number: int = 4,
                batch: int = 1) -> int:
    """[S11] 2 (keys and values) x layers x heads x head_dim x tokens x bytes."""
    return 2 * layers * batch * heads * head_dim * tokens * bytes_per_number


class KVCache:
    def __init__(self, layers: int, batch: int, heads: int, max_tokens: int, head_dim: int,
                 dtype=torch.float32, device=None):
        shape = (layers, batch, heads, max_tokens, head_dim)
        self.keys = torch.zeros(shape, dtype=dtype, device=device)
        self.values = torch.zeros(shape, dtype=dtype, device=device)
        self.max_tokens = max_tokens
        self.length = 0

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """[S10] Write the new tokens after the old ones; return views of everything so far."""
        end = self.length + k.size(2)
        if end > self.max_tokens:
            raise ValueError(f"cache holds {self.max_tokens} tokens, needs {end}")
        self.keys[layer][:, :, self.length:end] = k
        self.values[layer][:, :, self.length:end] = v
        return self.keys[layer][:, :, :end], self.values[layer][:, :, :end]

    def advance(self, tokens: int) -> None:
        """Called once per forward pass, after every layer has written."""
        self.length += tokens

    def truncate(self, tokens: int) -> None:
        """[S12] Forget everything after `tokens`. Keep a system prompt, drop the last call."""
        if tokens > self.length:
            raise ValueError(f"cannot keep {tokens} of {self.length} tokens")
        self.length = tokens

    def allocated_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.keys, self.values))

    def used_bytes(self) -> int:
        return self.allocated_bytes() // self.max_tokens * self.length
