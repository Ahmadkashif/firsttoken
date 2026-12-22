"""P9 GPT From Scratch (Firsttoken): a tokenizer, a transformer and a KV cache you can time.

What it is: a byte-level BPE tokenizer, a GPT written in plain PyTorch, a small
training run on support text, GPT-2 124M loaded into the same class, and a
benchmark for time to first token (TTFT) and tokens per second.

Why it exists in a voice agent: after the caller stops talking, the agent is
silent until the language model produces its first token. This package shows
where that time goes and what the KV cache does about it.

Run it with `./vl -m p09_gpt <subcommand>`; `demo` is the guided tour.
"""
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent
DATA_DIR = PROJECT_DIR / "data"                 # shared, never committed
OUTPUT_DIR = PACKAGE_DIR / "outputs"            # committed logs, tables and plots
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"    # ignored by git

END_OF_TEXT = "<|endoftext|>"
DEFAULT_SEED = 0
