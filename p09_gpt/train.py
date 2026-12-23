"""Train the small GPT on support text, and score it in bits per byte.

What it is: random windows of tokens, cross-entropy on the next token, AdamW
with warmup and a cosine schedule, gradient clipping, CSV logs, checkpoints.

Why it exists in a voice agent: the training objective explains the behaviour.
A model rewarded only for the next token will happily invent an order number.
P6 builds the training discipline in full; this is plain PyTorch.

Tour stops: S17 objective, S18 schedule and clipping, S19 bits per byte.
"""
from __future__ import annotations

import csv
import dataclasses
import math
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from p09_gpt import CHECKPOINT_DIR, OUTPUT_DIR, corpus
from p09_gpt.baseline import Bigram
from p09_gpt.bpe import BPETokenizer
from p09_gpt.console import kv, load_average, short_path
from p09_gpt.faults import faulty_config
from p09_gpt.model import GPT, GPTConfig, language_loss

EVAL_BYTES = 200_000         # every model is scored on the same text, whatever its tokenizer
QUICK_EVAL_BYTES = 40_000    # a smaller slice for the curve during training
EVAL_BATCH = 16


@dataclass
class TrainConfig:
    steps: int = 1000
    batch: int = 16
    lr: float = 1e-3
    warmup: int = 50
    clip: float = 1.0
    weight_decay: float = 0.1
    eval_every: int = 100
    max_minutes: float = 20.0
    seed: int = 0
    amp: bool = False
    compile: bool = False
    device: str = "cpu"
    inject: str = "none"
    name: str = "support"


def learning_rate(step: int, cfg: TrainConfig) -> float:
    """[S18] Climb for `warmup` steps, then follow a cosine down to a tenth of the peak."""
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    progress = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
    return cfg.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def sample_batch(ids: torch.Tensor, batch: int, context: int, rng: torch.Generator):
    """[S17] Random windows. The target is the same window moved one token to the left."""
    starts = torch.randint(0, len(ids) - context - 1, (batch,), generator=rng)
    windows = torch.stack([ids[s:s + context + 1] for s in starts.tolist()])
    return windows[:, :-1], windows[:, 1:]


def make_optimizer(model: GPT, cfg: TrainConfig) -> torch.optim.AdamW:
    """Weight decay pulls matrices toward zero. Biases and LayerNorm gains are left alone."""
    params = list(model.parameters())
    groups = [{"params": [p for p in params if p.dim() >= 2], "weight_decay": cfg.weight_decay},
              {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, 0.95))


@torch.inference_mode()
def total_nll_nats(model: GPT, ids: np.ndarray, copy_target: bool = False) -> tuple[float, int]:
    """Summed surprise over back-to-back windows, and how many tokens were predicted."""
    context, device = model.cfg.context, model.tok_emb.weight.device
    count = (len(ids) - 1) // context
    x = torch.from_numpy(ids[:count * context].copy()).view(count, context)
    y = x if copy_target else torch.from_numpy(ids[1:count * context + 1].copy()).view(count, context)
    total = 0.0
    for i in range(0, count, EVAL_BATCH):
        xb, yb = x[i:i + EVAL_BATCH].to(device), y[i:i + EVAL_BATCH].to(device)
        total += language_loss(model(xb), yb).item() * yb.numel()
    return total, count * context


def byte_length(tokenizer: BPETokenizer, ids: np.ndarray) -> int:
    return len(tokenizer.decode_bytes(ids.tolist()))


def score(model: GPT, tokenizer: BPETokenizer, docs: list[str], limit_bytes: int = EVAL_BYTES) -> dict:
    """[S19] Loss per token depends on the tokenizer; bits per byte of text does not."""
    ids = corpus.encode_docs(tokenizer, corpus.take_bytes(docs, limit_bytes))
    model.eval()
    nats, tokens = total_nll_nats(model, ids)
    model.train()
    text_bytes = byte_length(tokenizer, ids[1:tokens + 1])
    return {"loss": nats / tokens, "perplexity": math.exp(nats / tokens),
            "bits_per_byte": nats / math.log(2) / text_bytes, "tokens": tokens, "bytes": text_bytes}


def score_bigram(tokenizer: BPETokenizer, docs: list[str], context: int, limit_bytes: int = EVAL_BYTES) -> dict:
    """The baseline on exactly the tokens `score` uses. It is fitted on the whole training split."""
    ids = corpus.encode_docs(tokenizer, corpus.take_bytes(docs, limit_bytes))
    tokens = (len(ids) - 1) // context * context
    bigram = Bigram(corpus.encoded_train(tokenizer.vocab_size), tokenizer.vocab_size)
    nats = float(bigram.nll_nats(ids[:tokens + 1]).sum())
    return {"loss": nats / tokens, "perplexity": math.exp(nats / tokens),
            "bits_per_byte": nats / math.log(2) / byte_length(tokenizer, ids[1:tokens + 1]), "tokens": tokens}


def checkpoint_path(name: str) -> Path:
    return CHECKPOINT_DIR / f"{name}.pt"


def save_checkpoint(model: GPT, cfg: TrainConfig, record: dict) -> Path:
    path = checkpoint_path(cfg.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": dataclasses.asdict(model.cfg), "train": dataclasses.asdict(cfg),
                "record": record, "state": model.state_dict()}, path)
    return path


def load_checkpoint(name: str = "support", attn: str = "sdpa") -> tuple[GPT, BPETokenizer, dict]:
    path = checkpoint_path(name)
    if not path.exists():
        raise SystemExit(f"No checkpoint {short_path(path)}. Run: ./vl -m p09_gpt train --name {name}")
    raw = torch.load(path, weights_only=True)
    model = GPT(GPTConfig(**{**raw["model"], "attn": attn}))
    model.load_state_dict(raw["state"])
    return model.eval(), corpus.get_tokenizer(model.cfg.vocab_size), raw["record"]


def train(model_cfg: GPTConfig, cfg: TrainConfig, ids: np.ndarray | None = None) -> dict:
    """The loop. Returns the final record that is also stored in the checkpoint."""
    torch.manual_seed(cfg.seed)
    tokenizer = corpus.get_tokenizer(model_cfg.vocab_size)
    data = torch.from_numpy(corpus.encoded_train(model_cfg.vocab_size) if ids is None else ids)
    val_docs = corpus.load_splits()["val"]
    model = GPT(faulty_config(model_cfg, cfg.inject)).to(cfg.device)
    step_model = torch.compile(model) if cfg.compile else model
    optimizer = make_optimizer(model, cfg)
    rng = torch.Generator().manual_seed(cfg.seed)
    kv("parameters", f"{model.parameter_count() / 1e6:.2f}", "million")
    kv("tokens per step", cfg.batch * model_cfg.context)
    kv("training tokens available", f"{len(data):,}")
    kv("fault", cfg.inject)
    kv("load average at start", load_average())
    rows, seconds, stopped_early, last_loss = [], [], False, float("nan")
    began = time.perf_counter()
    for step in range(cfg.steps):
        tick = time.perf_counter()
        last_loss, norm = train_step(step_model, optimizer, data, model_cfg.context, step, cfg, rng)
        seconds.append(time.perf_counter() - tick)
        done = step + 1
        if done % cfg.eval_every == 0 or done == cfg.steps or done == 1:
            val = score(model, tokenizer, val_docs, QUICK_EVAL_BYTES)
            minutes = (time.perf_counter() - began) / 60
            rows.append([done, last_loss, val["loss"], val["bits_per_byte"], norm, minutes, load_average()])
            print(f"step {done:>5}  train {last_loss:.3f}  val {val['loss']:.3f}  "
                  f"bits/byte {val['bits_per_byte']:.3f}  grad norm {norm:.2f}  "
                  f"{minutes:5.1f} min  load {load_average():.1f}", flush=True)
        if (time.perf_counter() - began) / 60 > cfg.max_minutes:
            stopped_early = done < cfg.steps
            break
    write_curve(cfg.name, rows)
    speed = cfg.batch * model_cfg.context / float(np.median(seconds))
    record = {"steps_done": len(seconds), "stopped_early": stopped_early, "tokens_per_s": speed,
              "minutes": (time.perf_counter() - began) / 60, "train_loss": last_loss,
              **{f"val_{k}": v for k, v in score(model, tokenizer, val_docs).items()}}
    kv("median training speed", f"{speed:,.0f}", "tokens/s")
    kv("stopped early by --max-minutes", stopped_early)
    kv("saved", short_path(save_checkpoint(model, cfg, record)))
    return record


def train_step(model, optimizer, data, context, step, cfg: TrainConfig, rng) -> tuple[float, float]:
    for group in optimizer.param_groups:
        group["lr"] = learning_rate(step, cfg)
    x, y = sample_batch(data, cfg.batch, context, rng)
    if cfg.inject == "no-shift":
        y = x
    x, y = x.to(cfg.device), y.to(cfg.device)
    amp = torch.autocast(cfg.device, dtype=torch.bfloat16) if cfg.amp else nullcontext()
    with amp:
        loss = language_loss(model(x), y)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
    optimizer.step()
    return loss.item(), float(norm)


def write_curve(name: str, rows: list[list]) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    with open(OUTPUT_DIR / f"curve_{name}.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["step", "train_loss", "val_loss", "val_bits_per_byte", "grad_norm", "minutes", "load"])
        writer.writerows([[round(v, 5) for v in row] for row in rows])
