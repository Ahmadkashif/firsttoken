"""Subcommands about GPT-2 parity, generation, sampling, latency and memory.

What it is: thin functions over `generate.py`, `bench.py` and `kvcache.py`.
Why it exists: these are the experiments behind every latency number in the
deck. Each timing prints the load average, because the machine is shared.
"""
from __future__ import annotations

import json
import os
import time
from statistics import median

import torch

from p09_gpt import OUTPUT_DIR, bench, corpus, plots
from p09_gpt.commands_text import pick_tokenizer
from p09_gpt.console import OtherWork, heading, kv, load_average, print_table, short_path
from p09_gpt.generate import stream_text, stream_tokens
from p09_gpt.kvcache import cache_bytes
from p09_gpt.sampling import SamplingConfig, next_token_probs

MIB = 1024 * 1024
BUSY_CORES = 3.0           # above this, other programs are disturbing the timings
STALE_CALLER = "Customer: My name is Dana Example and my booking code is ZEBRA-7.\nAgent: Thank you Dana, I found ZEBRA-7.\n"


def load_model(name: str, attn: str = "sdpa", device: str = "cpu"):
    if name == "gpt2":
        from p09_gpt.gpt2_weights import load_gpt2

        return load_gpt2(attn, device), pick_tokenizer("gpt2")
    from p09_gpt.train import load_checkpoint

    model, tokenizer, _ = load_checkpoint("support" if name == "own" else name, attn)
    return model.to(device), tokenizer


def support_text() -> str:
    """One long stretch of held-out support text, used as prompt filler for timing."""
    return "\n".join(corpus.load_splits()["val"][:40])


def parity_prompts(count: int) -> list[str]:
    fixed = ["Hello, my name is", "The caller said her number is 555-0142.",
             "ORDER STATUS PLEASE", "Voilà, a naïve café 🙂"]
    return (fixed + corpus.load_splits()["val"])[:count]


def run_parity(args) -> None:
    from p09_gpt.gpt2_weights import compare_logits, load_gpt2, load_reference

    model, reference, tokenizer = load_gpt2(args.attn), load_reference(), pick_tokenizer("gpt2")
    if args.dtype == "fp64":
        model, reference = model.double(), reference.double()
    heading(f"Our GPT vs transformers, GPT-2 124M weights, {args.dtype}, {args.attn} attention")
    rows = compare_logits(model, reference, [tokenizer.encode(p) for p in parity_prompts(args.prompts)])
    print_table(["tokens", "largest difference", "mean difference", "largest logit", "same top token"],
                [(r["tokens"], f"{r['max_diff']:.2e}", f"{r['mean_diff']:.2e}", r["largest_logit"], r["same_top1"])
                 for r in rows])
    worst = max(r["max_diff"] for r in rows)
    kv("worst difference", f"{worst:.2e}", "(target: about 1e-4)")
    kv("parameters", f"{model.parameter_count():,}")
    bench.save_report(f"parity_{args.dtype}", {"attn": args.attn, "worst": worst, "rows": rows})


def sampling_from(args) -> SamplingConfig:
    return SamplingConfig(0.0 if args.greedy else args.temperature, args.top_k, args.top_p, args.seed)


def run_generate(args) -> None:
    model, tokenizer = load_model(args.model, args.attn)
    prompt = args.prompt if args.model == "gpt2" or args.raw else f"Customer: {args.prompt}\nAgent:"
    ids, cache = tokenizer.encode(prompt), None
    heading(f"{args.model}, cache {'off' if args.no_cache else 'on'}, fault: {args.inject}")
    if args.inject == "stale-cache":
        cache = model.new_cache()
        with torch.inference_mode():
            model(torch.tensor([tokenizer.encode(STALE_CALLER)]), cache, last_only=True)
        print(f"  the cache still holds the last caller's {cache.length} tokens")
    print(prompt, end="", flush=True)
    timing, text_parts = bench.StreamTiming(), []
    began = time.perf_counter()

    def timed_tokens():
        """Pass tokens through to the text stream, noting when each one arrived."""
        for token in stream_tokens(model, ids, args.max_new, sampling_from(args), not args.no_cache, cache,
                                   tokenizer.eot_id, inject=args.inject):
            timing.arrivals_s.append(time.perf_counter() - began)
            timing.items.append(token)
            yield token

    for piece in stream_text(tokenizer, timed_tokens(), args.inject):
        print(piece, end="", flush=True)
        text_parts.append(piece)
    print("\n")
    kv("prompt tokens / new tokens", f"{len(ids)} / {len(timing.items)}")
    kv("TTFT", timing.ttft_ms, f"ms  (load {load_average():.1f})")
    if len(timing.items) > 1:
        kv("decode speed", timing.tokens_per_s, "tokens/s")
    broken = "".join(text_parts).count("\ufffd")
    if broken:
        kv("broken characters shown", broken)


@torch.inference_mode()
def run_sampling(args) -> None:
    model, tokenizer = load_model(args.model)
    logits = model(torch.tensor([tokenizer.encode(args.prompt)]), last_only=True)[0, -1]
    top = logits.topk(12)
    settings = [("T=1", SamplingConfig(1.0)), ("T=0.3", SamplingConfig(0.3)), ("T=1.5", SamplingConfig(1.5)),
                ("yours", SamplingConfig(args.temperature, args.top_k, args.top_p))]
    probs = [(name, next_token_probs(logits, cfg)) for name, cfg in settings]
    heading(f"Next token after {args.prompt!r}")
    print(f"yours: temperature {args.temperature}, top-k {args.top_k or 'off'}, top-p {args.top_p}")
    print_table(["token", "logit", *(n for n, _ in probs)],
                [(repr(tokenizer.decode([i])), v, *(f"{100 * p[i].item():.1f}%" for _, p in probs))
                 for v, i in zip(top.values.tolist(), top.indices.tolist())])
    kv("tokens still possible, T=1 / yours", f"{int((probs[0][1] > 0).sum()):,} / {int((probs[3][1] > 0).sum()):,}")
    wide = logits.topk(200)
    (OUTPUT_DIR / "sampling_logits.json").write_text(json.dumps(
        {"prompt": args.prompt, "tokens": [tokenizer.decode([i]) for i in wide.indices.tolist()],
         "logits": [round(v, 3) for v in wide.values.tolist()]}))


def wait_policy() -> str:
    """Passive threads sleep between jobs and wake more slowly, so compare only runs with the same value."""
    return os.environ.get("OMP_WAIT_POLICY", "not set")


def report_other_work(other: OtherWork) -> float:
    """The load average includes our own threads, so say separately how busy everyone else was."""
    cores = other.cores()
    kv("OMP_WAIT_POLICY", wait_policy())
    kv("cores busy with other programs", cores, "of 16" + ("  (busy: expect noisy timings)" if cores > BUSY_CORES else ""))
    return round(cores, 2)


def run_bench(args) -> None:
    torch.set_num_threads(args.threads)
    model, tokenizer = load_model(args.model, device=args.device)
    ids = tokenizer.encode(support_text())
    lengths = [n for n in args.prompt_tokens if n + args.new_tokens <= model.cfg.context]
    modes = {"on": [True], "off": [False], "both": [True, False]}[args.cache]
    heading(f"TTFT and tokens/s: {args.model}, {args.device}, {args.threads} threads, "
            f"{args.new_tokens} new tokens, {args.repeats} repeats")
    kv("load average at start", load_average())
    other = OtherWork()
    rows = bench.sweep(model, ids, lengths, args.new_tokens, args.repeats, modes, not args.all_logits)
    print_table(["prompt", "cache", "TTFT ms", "best", "ms/token", "best", "tokens/s", "best", "load"],
                [(r["prompt_tokens"], "on" if r["cache"] else "off", f"{r['ttft_ms_median']:.1f}",
                  f"{r['ttft_ms_best']:.1f}", f"{r['gap_ms_median']:.1f}", f"{r['gap_ms_best']:.1f}",
                  f"{r['tokens_per_s_median']:.1f}", f"{r['tokens_per_s_best']:.1f}", f"{r['load_max']:.1f}")
                 for r in rows])
    gains = bench.speedups(rows)
    if gains:
        kv("cache speedup per token", ", ".join(f"{n}: {g:.1f}x" for n, g in gains.items()))
        identical = all(a["tokens"] == b["tokens"] for a in rows for b in rows
                        if a["prompt_tokens"] == b["prompt_tokens"])
        kv("cached and uncached tokens identical", identical)
    busy = report_other_work(other)
    print("Medians on a shared machine. 'best' is the fastest single run.")
    name = f"bench_{args.model}" + ("_all_logits" if args.all_logits else "") + \
           (f"_t{args.threads}" if args.threads != 8 else "") + ("_cuda" if args.device == "cuda" else "")
    bench.save_report(name, {"model": args.model, "device": args.device, "threads": args.threads,
                             "new_tokens": args.new_tokens, "repeats": args.repeats, "other_cores": busy, "omp_wait_policy": wait_policy(),
                             "rows": rows, "speedup": gains})
    kv("saved", short_path(plots.plot_latency(rows, name, args.model)))


def run_prefix(args) -> None:
    model, tokenizer = load_model(args.model)
    ids = tokenizer.encode(support_text())
    system, user = ids[:args.system_tokens], ids[args.system_tokens:args.system_tokens + args.user_tokens]
    heading(f"Prefix reuse: {len(system)} system tokens kept, {len(user)} new tokens per turn")
    other = OtherWork()
    r = bench.prefix_reuse(model, system, user, args.repeats)
    print_table(["turn", "tokens to prefill", "TTFT ms (median)", "best"],
                [("nothing cached", len(system) + len(user), r["ttft_full_ms_median"], r["ttft_full_ms_best"]),
                 ("system prompt cached", len(user), r["ttft_reused_ms_median"], r["ttft_reused_ms_best"])])
    kv("TTFT cut", r["ttft_full_ms_median"] / r["ttft_reused_ms_median"], "x")
    kv("same reply either way", r["same_tokens"])
    kv("memory the kept prefix uses", r["kept_cache_bytes"] / MIB, "MiB")
    kv("load average", r["load"])
    r.update(other_cores=report_other_work(other), omp_wait_policy=wait_policy())
    bench.save_report("prefix", r)


def run_memory(args) -> None:
    from p09_gpt.kvcache import KVCache

    shape = (args.layers, args.heads, args.head_dim)
    heading(f"KV cache: {args.layers} layers, {args.heads} heads of {args.head_dim}, {args.bytes} bytes per number")
    per_token = cache_bytes(*shape, 1, args.bytes)
    kv("formula: 2 x layers x heads x head_dim x bytes", f"{per_token:,}", "bytes per token")
    dtype = {2: torch.float16, 4: torch.float32}[args.bytes]
    rows = []
    for tokens in args.tokens:
        cache = KVCache(args.layers, 1, args.heads, tokens, args.head_dim, dtype)
        rows.append((tokens, f"{cache_bytes(*shape, tokens, args.bytes):,}", f"{cache.allocated_bytes():,}",
                     cache.allocated_bytes() / MIB))
    print_table(["tokens", "computed bytes", "measured bytes", "MiB"], rows)


def run_breakdown(args) -> None:
    """Where TTFT goes, and why decode is slow: bandwidth against bytes read per token."""
    model, tokenizer = load_model("gpt2")
    text = tokenizer.decode(tokenizer.encode(support_text())[:args.prompt_tokens])
    parts = {"tokenize": [], "prefill": [], "pick a token": [], "to text": []}
    heading(f"Where the first token's time goes: GPT-2 124M, {args.prompt_tokens} prompt tokens")
    kv("load average at start", load_average())
    other = OtherWork()
    with torch.inference_mode():
        for _ in range(args.repeats):
            tokenizer._cache.clear()           # a new caller's words are not cached yet
            marks = [time.perf_counter()]
            ids = tokenizer.encode(text)
            marks.append(time.perf_counter())
            logits = model(torch.tensor([ids]), model.new_cache(len(ids) + 1), last_only=True)
            marks.append(time.perf_counter())
            token = int(logits[0, -1].argmax())
            marks.append(time.perf_counter())
            tokenizer.decode([token])
            marks.append(time.perf_counter())
            for name, a, b in zip(parts, marks, marks[1:]):
                parts[name].append((b - a) * 1000)
    total = sum(median(v) for v in parts.values())
    print_table(["part", "ms (median)", "share"],
                [(n, f"{median(v):.3f}", f"{100 * median(v) / total:.1f}%") for n, v in parts.items()])
    heading("Why decode is bound by memory")
    size_gb = 4 * model.parameter_count() / 1e9
    bandwidth = bench.read_bandwidth_gb_s()
    timing = bench.measure_stream(lambda: stream_tokens(model, ids[:64], 32))
    kv("weights read for every token", size_gb, "GB")
    kv("best measured read bandwidth", bandwidth, "GB/s")
    kv("estimate: weights / bandwidth", 1000 * size_gb / bandwidth, "ms per token")
    kv("measured decode step, median", median(timing.gaps_ms), "ms per token")
    kv("load average", load_average())
    busy = report_other_work(other)
    bench.save_report("breakdown", {"other_cores": busy, "omp_wait_policy": wait_policy(),
                                    "prompt_tokens": args.prompt_tokens, "weights_gb": size_gb,
                                    "bandwidth_gb_s": bandwidth, "decode_ms": median(timing.gaps_ms),
                                    "parts_ms": {n: median(v) for n, v in parts.items()}, "load": load_average()})


def run_profile(args) -> None:
    from torch.profiler import ProfilerActivity, profile

    model, tokenizer = load_model(args.model)
    ids = tokenizer.encode(support_text())[:256]
    steps = 1 if args.phase == "prefill" else 16
    with torch.inference_mode():
        cache = model.new_cache()
        if args.phase == "decode":
            model(torch.tensor([ids]), cache, last_only=True)
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            for step in range(steps):
                model(torch.tensor([ids if args.phase == "prefill" else [ids[step]]]), cache, last_only=True)
    heading(f"Profile: {args.model}, {args.phase}, {steps} forward pass(es), load {load_average():.1f}")
    events = sorted(prof.key_averages(), key=lambda e: e.self_cpu_time_total, reverse=True)
    total = sum(e.self_cpu_time_total for e in events)
    print_table(["operation", "calls", "self ms", "share"],
                [(e.key.removeprefix("aten::"), e.count, e.self_cpu_time_total / 1000,
                  f"{100 * e.self_cpu_time_total / total:.1f}%") for e in events[:args.rows]])

