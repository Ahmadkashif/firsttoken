"""Every fault you can inject, in one table.

What it is: the names behind `--inject`, what each one breaks and the symptom
to look for. The training faults change the model config or the targets; the
generation faults change how the cache or the text stream is handled.

Why it exists: these bugs raise no error. You learn them by their symptoms.
"""
from __future__ import annotations

import dataclasses

from p09_gpt.model import GPTConfig

TRAIN_FAULTS = {
    "none": "healthy run",
    "no-mask": "tokens can see the future: after a few hundred steps loss looks far too good, text is broken",
    "no-scale": "attention scores are not divided by sqrt(d_k)",
    "no-shift": "the target is the input itself: loss collapses, the model only copies",
}
GENERATE_FAULTS = {
    "none": "healthy run",
    "cache-pos": "positions stop advancing after the prompt: cached text drifts from uncached",
    "stale-cache": "the last caller's cache is not cleared: their words leak into this reply",
    "split-utf8": "each token is decoded alone: characters longer than one byte break",
}


def faulty_config(cfg: GPTConfig, fault: str) -> GPTConfig:
    if fault == "no-mask":
        return dataclasses.replace(cfg, causal=False)
    if fault == "no-scale":
        return dataclasses.replace(cfg, scale=False)
    return cfg
