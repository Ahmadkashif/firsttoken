"""The training text: Bitext support conversations, cleaned, split and encoded.

What it is: downloads the Bitext customer-support set (26,872 synthetic
question and answer pairs, CDLA-Sharing-1.0), removes exact duplicates, holds
out 5% for validation and turns each split into one long array of token ids.

Why it exists in a voice agent: support dialogue is what an agent's language
model reads and writes. Rows that share an identical answer stay on one side
of the split. Near-duplicates still cross it, because the set is templated, so
validation scores here are kinder than real calls would be.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np

from p09_gpt import CHECKPOINT_DIR, DATA_DIR
from p09_gpt.bpe import BPETokenizer

BITEXT_REPO = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
BITEXT_REVISION = "430d1a89bd93bd1fa23c16f29dd53e73f0087443"
BITEXT_FILE = "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
BITEXT_DIR = DATA_DIR / "bitext"
LIBRISPEECH_DIR = DATA_DIR / "LibriSpeech" / "dev-clean"
VALIDATION_PERCENT = 5


def dialogue(instruction: str, response: str) -> str:
    return f"Customer: {instruction.strip()}\nAgent: {response.strip()}"


def is_validation(response: str) -> bool:
    """A fixed hash of the answer picks the side, so the split never depends on row order."""
    digest = hashlib.sha256(response.strip().encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 100 < VALIDATION_PERCENT


@lru_cache(maxsize=1)
def load_splits() -> dict[str, list[str]]:
    import pandas as pd

    path = BITEXT_DIR / BITEXT_FILE
    if not path.exists():
        raise SystemExit("Bitext is missing. Run: ./vl -m p09_gpt fetch --what bitext")
    rows = pd.read_csv(path)[["instruction", "response"]].dropna().drop_duplicates()
    splits: dict[str, list[str]] = {"train": [], "val": []}
    for instruction, response in rows.itertuples(index=False):
        splits["val" if is_validation(response) else "train"].append(dialogue(instruction, response))
    # The file is sorted by topic, so shuffle: any prefix must look like the whole.
    for name, docs in splits.items():
        order = np.random.default_rng(0).permutation(len(docs))
        splits[name] = [docs[i] for i in order]
    return splits


def librispeech_transcripts() -> list[str]:
    """Real ASR-style text: upper case, no punctuation. Used only as an out-of-domain check."""
    lines = []
    for path in sorted(LIBRISPEECH_DIR.rglob("*.trans.txt")):
        lines += [line.split(" ", 1)[1] for line in path.read_text().splitlines()]
    return lines


def take_bytes(docs: list[str], limit_bytes: int) -> list[str]:
    """The first documents whose total UTF-8 size reaches `limit_bytes`."""
    total, chosen = 0, []
    for doc in docs:
        if total >= limit_bytes:
            break
        chosen.append(doc)
        total += len(doc.encode("utf-8"))
    return chosen


def encode_docs(tokenizer: BPETokenizer, docs: list[str]) -> np.ndarray:
    """One flat id array, with the end-of-text token after each document."""
    ids: list[int] = []
    for doc in docs:
        ids.extend(tokenizer.encode(doc))
        ids.append(tokenizer.eot_id)
    return np.array(ids, dtype=np.int64)


def tokenizer_path(vocab_size: int) -> Path:
    return CHECKPOINT_DIR / f"tokenizer_{vocab_size}.json"


def get_tokenizer(vocab_size: int) -> BPETokenizer:
    """Load the trained tokenizer, or train it on the training split first."""
    path = tokenizer_path(vocab_size)
    if not path.exists():
        BPETokenizer.train(load_splits()["train"], vocab_size).save(path)
    return BPETokenizer.load(path)


def encoded_train(vocab_size: int) -> np.ndarray:
    path = CHECKPOINT_DIR / f"train_ids_{vocab_size}.npy"
    if not path.exists():
        np.save(path, encode_docs(get_tokenizer(vocab_size), load_splits()["train"]))
    return np.load(path)


def fetch(what: list[str]) -> None:
    """Download only the files this build reads, at pinned revisions."""
    import os

    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from huggingface_hub import hf_hub_download

    from p09_gpt.gpt2_vocab import GPT2_REPO, GPT2_REVISION, tiktoken_gpt2

    if "bitext" in what:
        path = hf_hub_download(BITEXT_REPO, BITEXT_FILE, repo_type="dataset", revision=BITEXT_REVISION,
                               local_dir=BITEXT_DIR)
        print(f"bitext   {Path(path).stat().st_size / 1e6:8.1f} MB  CDLA-Sharing-1.0  data/bitext")
    if "gpt2" in what:
        for name in ("config.json", "merges.txt", "model.safetensors"):
            path = hf_hub_download(GPT2_REPO, name, revision=GPT2_REVISION)
            print(f"{name:<18} {Path(path).stat().st_size / 1e6:8.1f} MB  MIT  Hugging Face cache")
        tiktoken_gpt2()
        print("tiktoken's GPT-2 files  data/gpt2_tiktoken (reference only)")
