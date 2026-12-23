"""Load OpenAI's GPT-2 124M weights into our model and compare with `transformers`.

What it is: a name map from the published tensors to ours, plus the parity
check. GPT-2 stored its linear layers transposed, so those are flipped back.

Why it exists: a from-scratch model can be subtly wrong and still produce
plausible text. Matching a reference number for number rules that out.

Tour stop: S16.
"""
from __future__ import annotations

import dataclasses

import torch

from p09_gpt.gpt2_vocab import GPT2_REPO, GPT2_REVISION, gpt2_file
from p09_gpt.model import GPT, PRESETS

BLOCK_NAMES = {"ln_1": "ln1", "ln_2": "ln2", "attn.c_attn": "attn.qkv", "attn.c_proj": "attn.proj",
               "mlp.c_fc": "mlp.up", "mlp.c_proj": "mlp.proj"}
TRANSPOSED = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")


def our_name(theirs: str) -> str | None:
    """Map one published tensor name to ours. None means a stored mask, which we don't need."""
    top = {"wte.weight": "tok_emb.weight", "wpe.weight": "pos_emb.weight",
           "ln_f.weight": "ln_f.weight", "ln_f.bias": "ln_f.bias"}
    if theirs in top:
        return top[theirs]
    _, layer, rest = theirs.split(".", 2)
    module, _, kind = rest.rpartition(".")
    if module not in BLOCK_NAMES:
        return None
    return f"blocks.{layer}.{BLOCK_NAMES[module]}.{kind}"


def load_gpt2(attn: str = "sdpa", device: str = "cpu") -> GPT:
    """[S16] Copy every published tensor into our GPT; fail if any of ours is left unfilled."""
    from safetensors.torch import load_file

    state = {}
    for name, tensor in load_file(gpt2_file("model.safetensors")).items():
        ours = our_name(name.removeprefix("transformer."))
        if ours is not None:
            state[ours] = tensor.T.contiguous() if name.endswith(TRANSPOSED) else tensor
    state["lm_head.weight"] = state["tok_emb.weight"]
    model = GPT(dataclasses.replace(PRESETS["gpt2"], attn=attn))
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def load_reference():
    from transformers import GPT2LMHeadModel

    return GPT2LMHeadModel.from_pretrained(GPT2_REPO, revision=GPT2_REVISION, local_files_only=True).eval()


@torch.inference_mode()
def compare_logits(ours: GPT, reference, prompts: list[list[int]]) -> list[dict]:
    """Largest and average absolute difference per prompt, beside the size of the logits themselves."""
    rows = []
    for ids in prompts:
        batch = torch.tensor([ids])
        a, b = ours(batch), reference(batch).logits
        diff = (a - b).abs()
        rows.append({"tokens": len(ids), "max_diff": diff.max().item(), "mean_diff": diff.mean().item(),
                     "largest_logit": b.abs().max().item(),
                     "same_top1": bool((a.argmax(-1) == b.argmax(-1)).all())})
    return rows
