"""Shared fixtures. Tests that need a download or a checkpoint skip and name the command that makes it."""
from __future__ import annotations

import pytest
import torch

from p09_gpt import corpus
from p09_gpt.model import GPT, GPTConfig
from p09_gpt.train import checkpoint_path

TINY = dict(vocab_size=300, context=48, layers=2, heads=4, d_model=32)


@pytest.fixture
def tiny_model() -> GPT:
    torch.manual_seed(0)
    return GPT(GPTConfig(**TINY)).eval()


def need_gpt2() -> None:
    from huggingface_hub.errors import LocalEntryNotFoundError

    from p09_gpt.gpt2_vocab import gpt2_file
    try:
        gpt2_file("model.safetensors")
    except LocalEntryNotFoundError:
        pytest.skip("GPT-2 is not downloaded: ./vl -m p09_gpt fetch --what gpt2")


@pytest.fixture(scope="session")
def gpt2_tokenizer():
    need_gpt2()
    from p09_gpt.gpt2_vocab import load_gpt2_tokenizer

    return load_gpt2_tokenizer()


@pytest.fixture(scope="session")
def gpt2_model():
    need_gpt2()
    from p09_gpt.gpt2_weights import load_gpt2

    return load_gpt2()


@pytest.fixture(scope="session")
def splits():
    if not (corpus.BITEXT_DIR / corpus.BITEXT_FILE).exists():
        pytest.skip("Bitext is not downloaded: ./vl -m p09_gpt fetch --what bitext")
    return corpus.load_splits()


@pytest.fixture(scope="session")
def trained(splits):
    if not checkpoint_path("support").exists():
        pytest.skip("no trained model: ./vl -m p09_gpt train")
    from p09_gpt.train import load_checkpoint

    return load_checkpoint("support")
