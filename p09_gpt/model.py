"""The GPT: embeddings, masked attention, MLP blocks and a tied output layer.

What it is: a decoder-only transformer in plain PyTorch. One class runs both
our small support model and GPT-2 124M; only the config differs.

Why it exists in a voice agent: every reply an agent speaks comes out of a
stack like this, one token at a time. Shapes are written as (B, T, C): batch,
time (tokens) and channels (the width of each token's vector).

Tour stops: S5 attention, S6 causal mask, S7 block and residual stream,
S8 weight tying, S9 last-position logits.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from p09_gpt.kvcache import KVCache

INIT_STD = 0.02


@dataclass
class GPTConfig:
    vocab_size: int = 2048
    context: int = 256           # longest sequence, in tokens
    layers: int = 4
    heads: int = 4
    d_model: int = 256           # width of the residual stream
    attn: str = "sdpa"           # "manual" writes the formula out; "sdpa" calls PyTorch's fast version
    causal: bool = True          # False is the --inject no-mask fault
    scale: bool = True           # False is the --inject no-scale fault

    @property
    def head_dim(self) -> int:
        return self.d_model // self.heads


PRESETS = {
    "cpu": GPTConfig(),
    # Written for a GPU and not trained in this repo.
    "full": GPTConfig(layers=6, heads=6, d_model=384),
    "gpt2": GPTConfig(vocab_size=50257, context=1024, layers=12, heads=12, d_model=768),
}


def causal_mask(new: int, total: int, device=None) -> torch.Tensor:
    """[S6] True where a new token may look: itself and everything before it. Shape (new, total)."""
    return torch.ones(new, total, dtype=torch.bool, device=device).tril(diagonal=total - new)


def attention_weights(q: torch.Tensor, k: torch.Tensor, mask: torch.Tensor | None, scale: bool) -> torch.Tensor:
    """[S5] softmax(Q Kᵀ / √d_k): how much each new token reads from each earlier one."""
    scores = q @ k.transpose(-2, -1)
    if scale:
        scores = scores / math.sqrt(q.size(-1))
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    return torch.softmax(scores, dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: GPTConfig, layer: int):
        super().__init__()
        self.cfg, self.layer = cfg, layer
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.last_weights: torch.Tensor | None = None     # kept only on the manual path, for plots

    def forward(self, x: torch.Tensor, cache: KVCache | None) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = (t.view(B, T, self.cfg.heads, -1).transpose(1, 2) for t in self.qkv(x).split(C, dim=2))
        if cache is not None:
            k, v = cache.update(self.layer, k, v)         # old keys and values + the new ones
        y = self._attend(q, k, v)
        return self.proj(y.transpose(1, 2).reshape(B, T, C))

    def _attend(self, q, k, v) -> torch.Tensor:
        new, total = q.size(2), k.size(2)
        # A single new token may look at everything so far, so it needs no mask.
        needs_mask = self.cfg.causal and new > 1
        if self.cfg.attn == "sdpa" and self.cfg.scale:
            if needs_mask and new == total:
                return F.scaled_dot_product_attention(q, k, v, is_causal=True)
            mask = causal_mask(new, total, q.device) if needs_mask else None
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        mask = causal_mask(new, total, q.device) if needs_mask else None
        weights = attention_weights(q, k, mask, self.cfg.scale)
        self.last_weights = weights.detach()
        return weights @ v


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.up = nn.Linear(cfg.d_model, 4 * cfg.d_model)
        self.proj = nn.Linear(4 * cfg.d_model, cfg.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(F.gelu(self.up(x), approximate="tanh"))   # GPT-2 used the tanh form


class Block(nn.Module):
    """[S7] Pre-LN: normalize, transform, then ADD the result to the residual stream."""

    def __init__(self, cfg: GPTConfig, layer: int):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(cfg.d_model), Attention(cfg, layer)
        self.ln2, self.mlp = nn.LayerNorm(cfg.d_model), MLP(cfg)

    def forward(self, x: torch.Tensor, cache: KVCache | None) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), cache)     # tokens exchange information
        return x + self.mlp(self.ln2(x))          # each token thinks on its own


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.context, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg, i) for i in range(cfg.layers))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):      # 2 additions per layer, so shrink each one
                nn.init.normal_(p, std=INIT_STD / math.sqrt(2 * cfg.layers))
        self.lm_head.weight = self.tok_emb.weight  # [S8] one matrix for reading and writing tokens

    @staticmethod
    def _init(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=INIT_STD)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, ids: torch.Tensor, cache: KVCache | None = None, last_only: bool = False,
                start: int | None = None) -> torch.Tensor:
        """ids (B, T) to logits (B, T, vocab), or (B, 1, vocab) with last_only.

        `start` is the position of the first new token. It defaults to the
        cache length; only the cache-pos fault passes something else.
        """
        T = ids.size(1)
        if start is None:
            start = cache.length if cache is not None else 0
        if start + T > self.cfg.context:
            raise ValueError(f"{start + T} tokens do not fit in a context of {self.cfg.context}")
        positions = torch.arange(start, start + T, device=ids.device)
        x = self.tok_emb(ids) + self.pos_emb(positions)
        for block in self.blocks:
            x = block(x, cache)
        if cache is not None:
            cache.advance(T)
        if last_only:
            x = x[:, -1:]                          # [S9] only the last position picks the next token
        return self.lm_head(self.ln_f(x))

    def new_cache(self, max_tokens: int | None = None, batch: int = 1) -> KVCache:
        weight = self.tok_emb.weight
        return KVCache(self.cfg.layers, batch, self.cfg.heads, max_tokens or self.cfg.context,
                       self.cfg.head_dim, weight.dtype, weight.device)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())   # the tied matrix counts once


def language_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Average surprise, in nats, at each true next token."""
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
