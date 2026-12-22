"""The transformer: attention, mask, tying, faults and learning."""
from __future__ import annotations

import dataclasses

import pytest
import torch

from p09_gpt.faults import faulty_config
from p09_gpt.model import GPT, PRESETS, GPTConfig, attention_weights, causal_mask, language_loss
from p09_gpt.tests.conftest import TINY


def test_manual_attention_equals_sdpa(tiny_model):
    manual = GPT(dataclasses.replace(tiny_model.cfg, attn="manual")).eval()
    manual.load_state_dict(tiny_model.state_dict())
    ids = torch.randint(0, 300, (2, 40))
    assert torch.allclose(manual(ids), tiny_model(ids), atol=1e-5)


def test_future_tokens_never_change_earlier_logits(tiny_model):
    ids = torch.randint(0, 300, (1, 20))
    changed = ids.clone()
    changed[0, 12] = (changed[0, 12] + 1) % 300
    before, after = tiny_model(ids), tiny_model(changed)
    assert torch.allclose(before[0, :12], after[0, :12], atol=1e-6)
    assert not torch.allclose(before[0, 12:], after[0, 12:], atol=1e-3)


def test_no_mask_fault_lets_the_future_in(tiny_model):
    leaky = GPT(faulty_config(tiny_model.cfg, "no-mask")).eval()
    leaky.load_state_dict(tiny_model.state_dict())
    ids = torch.randint(0, 300, (1, 20))
    changed = ids.clone()
    changed[0, 12] = (changed[0, 12] + 1) % 300
    assert not torch.allclose(leaky(ids)[0, :12], leaky(changed)[0, :12], atol=1e-5)


def test_scaling_keeps_attention_soft():
    """Without 1/sqrt(d_k), scores have variance d_k and softmax picks almost one winner."""
    torch.manual_seed(0)
    q, k = torch.randn(200, 64), torch.randn(200, 64)
    assert (q @ k.T).var().item() == pytest.approx(64, rel=0.1)
    soft = attention_weights(q, k, None, scale=True).max(-1).values.mean()
    hard = attention_weights(q, k, None, scale=False).max(-1).values.mean()
    assert hard > 5 * soft


def test_mask_shape_with_a_cache():
    assert causal_mask(2, 5).tolist() == [[True, True, True, True, False], [True] * 5]


def test_output_layer_is_the_embedding_matrix(tiny_model):
    assert tiny_model.lm_head.weight is tiny_model.tok_emb.weight


def test_parameter_counts():
    assert GPT(PRESETS["gpt2"]).parameter_count() == 124_439_808
    assert 3.5e6 < GPT(PRESETS["cpu"]).parameter_count() < 4e6
    assert 10e6 < GPT(PRESETS["full"]).parameter_count() < 30e6


def test_too_long_a_prompt_is_refused(tiny_model):
    with pytest.raises(ValueError, match="do not fit"):
        tiny_model(torch.zeros(1, TINY["context"] + 1, dtype=torch.long))


def test_one_batch_can_be_memorized():
    torch.manual_seed(0)
    model = GPT(GPTConfig(**TINY))
    ids = torch.randint(0, 300, (2, 33))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(200):
        loss = language_loss(model(ids[:, :-1]), ids[:, 1:])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.1
