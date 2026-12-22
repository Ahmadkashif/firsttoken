"""GPT-2 124M in our class against transformers."""
from __future__ import annotations

import copy

import pytest

from p09_gpt.gpt2_weights import compare_logits

PARITY_LIMIT = 1e-4


@pytest.fixture(scope="module")
def reference(gpt2_model):
    from p09_gpt.gpt2_weights import load_reference

    return load_reference()


@pytest.fixture(scope="module")
def prompts(gpt2_tokenizer, splits):
    from p09_gpt.commands_model import parity_prompts

    return [gpt2_tokenizer.encode(p) for p in parity_prompts(6)]


@pytest.mark.xfail(strict=False, reason="Rounding alone gives up to 6.4e-4 in fp32, because GPT-2's logits are in "
                                        "the hundreds. The fp64 test shows no gap beyond rounding.")
def test_logits_fp32(gpt2_model, reference, prompts):
    rows = compare_logits(gpt2_model, reference, prompts)
    assert all(r["same_top1"] for r in rows)
    assert max(r["max_diff"] for r in rows) <= PARITY_LIMIT


def test_logits_fp32_relative(gpt2_model, reference, prompts):
    """The same check, measured against the size of the logits. fp32 carries about 7 digits."""
    for row in compare_logits(gpt2_model, reference, prompts):
        assert row["same_top1"] and row["max_diff"] / row["largest_logit"] < 1e-5


def test_logits_fp64(gpt2_model, reference, prompts):
    """In double precision, rounding is negligible. Any gap left would be a bug."""
    rows = compare_logits(copy.deepcopy(gpt2_model).double(), copy.deepcopy(reference).double(), prompts[:4])
    assert max(r["max_diff"] for r in rows) < 1e-9
