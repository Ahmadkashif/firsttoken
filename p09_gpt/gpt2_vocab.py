"""Load GPT-2's published merges into our own tokenizer class.

What it is: a reader for OpenAI's `merges.txt`. That file spells bytes with
printable stand-in characters (a space is written "Ġ"), so the stand-in table
is rebuilt here first.

Why it exists: identical ids to `tiktoken` prove the from-scratch encoder is
right, and GPT-2's weights are useless without GPT-2's exact ids.
"""
from __future__ import annotations

import os
from functools import lru_cache

from p09_gpt import DATA_DIR
from p09_gpt.bpe import BPETokenizer

GPT2_REPO = "openai-community/gpt2"
GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
TIKTOKEN_DIR = DATA_DIR / "gpt2_tiktoken"


def printable_byte_table() -> dict[str, int]:
    """GPT-2's stand-in characters, in id order: printable bytes first, then the other 68."""
    printable = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    others = [b for b in range(256) if b not in printable]
    table = {chr(b): b for b in printable}
    table.update({chr(256 + i): b for i, b in enumerate(others)})
    return table


def gpt2_file(name: str) -> str:
    """Path to one file of the pinned GPT-2 repo, from the Hugging Face cache only."""
    from huggingface_hub import hf_hub_download

    return hf_hub_download(GPT2_REPO, name, revision=GPT2_REVISION, local_files_only=True)


@lru_cache(maxsize=1)
def load_gpt2_tokenizer() -> BPETokenizer:
    table = printable_byte_table()
    byte_order = list(table.values())
    ids = {bytes([b]): i for i, b in enumerate(byte_order)}
    merges = []
    with open(gpt2_file("merges.txt"), encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#version") or not line.strip():
                continue
            left, right = (bytes(table[c] for c in part) for part in line.split())
            merges.append((ids[left], ids[right]))
            ids[left + right] = len(ids)
    return BPETokenizer(merges, byte_order)


def tiktoken_gpt2():
    """The reference encoder. Its files stay in ./data instead of /tmp."""
    os.environ["TIKTOKEN_CACHE_DIR"] = str(TIKTOKEN_DIR)
    import tiktoken

    return tiktoken.get_encoding("gpt2")
