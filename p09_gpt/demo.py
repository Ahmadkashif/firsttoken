"""Live demo: where the first token's time goes, in eight steps.

    ./vl -m p09_gpt demo                       pause after each step, play the timing audio
    ./vl -m p09_gpt demo --no-pause --no-play  print everything in one go

Why it exists in a voice agent: the caller hears silence until the model's
first token. This demo builds up to that number and then cuts it.
"""
from __future__ import annotations

import sys
import time

import torch

from p09_gpt import OUTPUT_DIR, bench, corpus, sonify
from p09_gpt.commands_model import load_model, support_text
from p09_gpt.commands_text import pieces
from p09_gpt.console import heading, kv, load_average, print_table, short_path
from p09_gpt.generate import stream_text, stream_tokens
from p09_gpt.kvcache import cache_bytes
from p09_gpt.sampling import SamplingConfig, next_token_probs

DEMO_DIR = OUTPUT_DIR / "demo"
TOTAL_STEPS = 8
SUPPORT = SamplingConfig(temperature=0.5, top_p=0.9)
CACHE_PROMPT_TOKENS = 400      # long enough to hear the difference


class Stepper:
    """Prints a banner per step, plays files, waits for Enter."""

    def __init__(self, pause: bool, play: bool):
        self.pause = pause and sys.stdin.isatty()
        self.play_audio = play and sonify.can_play()
        self.number = 0

    def start(self, title: str, what: str) -> None:
        self.number += 1
        print("\n" + "=" * 78 + f"\n STEP {self.number} of {TOTAL_STEPS}  {title}\n" + "=" * 78 + f"\n{what}\n")

    def listen(self, label: str, name: str, arrivals_s: list[float]) -> None:
        path = sonify.write_wav(DEMO_DIR / name, sonify.timing_track(arrivals_s))
        print(f"  audio: {short_path(path)}   ({label})")
        if self.play_audio:
            sonify.play(path)

    def wait(self) -> None:
        if self.pause:
            input("\n  press Enter for the next step ")


def say(model, tokenizer, prompt: str, max_new: int, sampling=SUPPORT, **options) -> bench.StreamTiming:
    """Print a reply as it is made, and time it."""
    timing, ids = bench.StreamTiming(), tokenizer.encode(prompt)
    began = time.perf_counter()

    def timed():
        for token in stream_tokens(model, ids, max_new, sampling, stop_id=tokenizer.eot_id, **options):
            timing.arrivals_s.append(time.perf_counter() - began)
            timing.items.append(token)
            yield token

    print("  > ", end="")
    for piece in stream_text(tokenizer, timed()):
        print(piece.replace("\n", "\n    "), end="", flush=True)
    print()
    return timing


def step_tokens(step: Stepper, own, gpt2) -> None:
    step.start("Text becomes tokens", "The model never sees letters. It sees ids for chunks of bytes.\n"
               "The phone number is fictional. Watch what happens to it, and to the emoji.")
    for text in ("I want to cancel my order", "call me on 555-0142", "I WANT TO CANCEL MY ORDER", "thanks 🙂"):
        print_table([repr(text), "tokens"], [("ours   " + pieces(own, own.encode(text)), len(own.encode(text))),
                                             ("GPT-2  " + pieces(gpt2, gpt2.encode(text)), len(gpt2.encode(text)))])
        print()
    step.wait()


def step_own_model(step: Stepper, model, tokenizer, args) -> None:
    step.start("Our own small model answers",
               f"{model.parameter_count() / 1e6:.1f} million parameters, trained on this CPU on synthetic support text.\n"
               "It learned the style. It knows no facts and can't look anything up.")
    for text in (args.prompt, args.prompt.upper()):
        print(f"  Customer: {text}")
        say(model, tokenizer, f"Customer: {text}\nAgent:", args.max_new * 2)
    step.wait()


def step_gpt2(step: Stepper, model, tokenizer) -> None:
    from p09_gpt.gpt2_weights import compare_logits, load_reference

    step.start("The same class runs GPT-2 124M", "OpenAI's published weights, loaded into our code and compared with transformers.")
    prompts = ["The caller said her number is 555-0142.", "Hello, my name is"]
    rows = compare_logits(model, load_reference(), [tokenizer.encode(p) for p in prompts])
    kv("parameters", f"{model.parameter_count():,}")
    kv("largest logit difference vs transformers", f"{max(r['max_diff'] for r in rows):.1e}")
    kv("same top token at every position", all(r["same_top1"] for r in rows))
    step.wait()


def step_cache(step: Stepper, model, tokenizer, args) -> tuple:
    step.start("The KV cache, off and then on", f"The same {CACHE_PROMPT_TOKENS}-token prompt and the same greedy reply, at real speed.")
    prompt = tokenizer.decode(tokenizer.encode(support_text())[:CACHE_PROMPT_TOKENS])
    greedy = SamplingConfig(temperature=0)
    stream_warmup(model)
    results = []
    for label, use_cache in (("cache OFF", False), ("cache ON", True)):
        print(f"  {label}")
        results.append(say(model, tokenizer, prompt, args.max_new, greedy, use_cache=use_cache))
    off, on = results
    print()
    print_table(["", "TTFT ms", "ms per token", "tokens/s"],
                [(n, t.ttft_ms, sum(t.gaps_ms) / len(t.gaps_ms), t.tokens_per_s)
                 for n, t in (("cache off", off), ("cache on", on))])
    kv("tokens identical", off.items == on.items)
    kv("load average", load_average())
    step.wait()
    return off, on


def stream_warmup(model) -> None:
    list(stream_tokens(model, [0] * 16, 2))


def step_listen(step: Stepper, off, on) -> None:
    step.start("Hear the wait", "This is a sound picture of the timings above, not speech. The beep marks the end\n"
               "of the caller's turn. Then one tick plays per token, at its measured time.")
    step.listen("cache off", "ticks_cache_off.wav", off.arrivals_s)
    step.listen("cache on", "ticks_cache_on.wav", on.arrivals_s)
    step.wait()


def step_ttft(step: Stepper, model, tokenizer) -> dict:
    step.start("TTFT grows with the prompt, unless you reuse it",
               "The cache does not help the first token, because the prompt must be read once.\n"
               "But a system prompt is the same every turn, so keep its cache.")
    ids = tokenizer.encode(support_text())
    rows = bench.sweep(model, ids, [32, 256, 900], 4, 3, [True])
    reuse = bench.prefix_reuse(model, ids[:876], ids[876:900], 3)
    table = [(f"{r['prompt_tokens']} tokens", r["ttft_ms_median"]) for r in rows]
    print_table(["prompt", "TTFT ms (median of 3)"], table + [("900 tokens, 876 already cached", reuse["ttft_reused_ms_median"])])
    kv("same reply with the reused prefix", reuse["same_tokens"])
    kv("load average", load_average())
    step.wait()
    return {"long": rows[-1]["ttft_ms_median"], "reused": reuse["ttft_reused_ms_median"]}


@torch.inference_mode()
def step_sampling(step: Stepper, model, tokenizer) -> None:
    prompt = "Thank you for calling. How can I"
    step.start("Choosing the next token", f"GPT-2's most likely next tokens after: {prompt!r}")
    logits = model(torch.tensor([tokenizer.encode(prompt)]), last_only=True)[0, -1]
    settings = [("T=0.3", SamplingConfig(0.3)), ("T=1", SamplingConfig(1.0)), ("T=1, top-p 0.8", SamplingConfig(1.0, 0, 0.8))]
    columns = [next_token_probs(logits, cfg) for _, cfg in settings]
    print_table(["token", *(n for n, _ in settings)],
                [(repr(tokenizer.decode([i])), *(f"{100 * c[i].item():.1f}%" for c in columns))
                 for i in logits.topk(6).indices.tolist()])
    step.wait()


def step_summary(step: Stepper, model, on, ttft: dict) -> None:
    step.start("The numbers from this run", "Measured just now, on a shared CPU. Your run will differ a little.")
    cfg = model.cfg
    kv("TTFT, 900-token prompt", ttft["long"], "ms")
    kv("TTFT, same prompt with the prefix cached", ttft["reused"], "ms")
    kv("decode speed with the cache", on.tokens_per_s, "tokens/s")
    kv("KV cache for 900 tokens", cache_bytes(cfg.layers, cfg.heads, cfg.head_dim, 900) / 2**20, "MiB")


def run_demo(args) -> int:
    step = Stepper(not args.no_pause, not args.no_play)
    heading("P9 GPT From Scratch: where the first token's time goes")
    own_model, own_tokenizer = load_model("own")
    gpt2, gpt2_tokenizer = load_model("gpt2")
    step_tokens(step, own_tokenizer, gpt2_tokenizer)
    step_own_model(step, own_model, own_tokenizer, args)
    step_gpt2(step, gpt2, gpt2_tokenizer)
    off, on = step_cache(step, gpt2, gpt2_tokenizer, args)
    step_listen(step, off, on)
    ttft = step_ttft(step, gpt2, gpt2_tokenizer)
    step_sampling(step, gpt2, gpt2_tokenizer)
    step_summary(step, gpt2, on, ttft)
    return 0
