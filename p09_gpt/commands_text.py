"""Subcommands about tokens, shapes, training and quality.

What it is: thin functions that call the library modules and print the result.
Why it exists: the library files stay free of printing, and every experiment
in the deck is one command with flags.
"""
from __future__ import annotations

import dataclasses
import json
import math

import torch

from p09_gpt import OUTPUT_DIR, corpus, plots
from p09_gpt.bpe import BPETokenizer
from p09_gpt.console import heading, kv, load_average, print_table, short_path
from p09_gpt.model import GPT, PRESETS, GPTConfig, attention_weights, causal_mask

COMPARE_TEXTS = ["order", " order", " Order", " ORDER", " 555-0142", " 5550142", " five five five",
                 " K-O-W-A-L-S-K-I", " Kowalski", "🙂"]


def pick_tokenizer(name: str, vocab: int = 2048) -> BPETokenizer:
    if name == "gpt2":
        from p09_gpt.gpt2_vocab import load_gpt2_tokenizer

        return load_gpt2_tokenizer()
    return corpus.get_tokenizer(vocab)


def pieces(tokenizer: BPETokenizer, ids: list[int]) -> str:
    """Tokens separated by bars. A half character shows as its raw bytes."""
    shown = []
    for i in ids:
        raw = tokenizer.token_bytes[i]
        try:
            shown.append(raw.decode("utf-8").replace("\n", "\\n"))
        except UnicodeDecodeError:
            shown.append("<" + raw.hex(" ") + ">")
    return "|".join(shown)


def run_fetch(args) -> None:
    corpus.fetch(args.what)


def run_bpe_train(args) -> None:
    import time

    docs = corpus.load_splits()["train"]
    size = sum(len(d.encode("utf-8")) for d in docs)
    heading(f"Train a BPE tokenizer with {args.vocab} tokens")
    kv("training text", size / 1e6, "MB (all of the training split)")
    began = time.perf_counter()
    tokenizer = BPETokenizer.train(docs, args.vocab, trace=args.trace)
    kv("merges learned", len(tokenizer.merges))
    kv("training time", time.perf_counter() - began, f"s  (load {load_average():.1f})")
    tokenizer.save(corpus.tokenizer_path(args.vocab))
    ids = corpus.encode_docs(tokenizer, corpus.take_bytes(corpus.load_splits()["val"], 200_000))
    kv("bytes per token on validation text", len(tokenizer.decode_bytes(ids.tolist())) / len(ids))
    longest = sorted(tokenizer.token_bytes, key=len, reverse=True)[:8]
    kv("longest tokens", ", ".join(repr(t.decode("utf-8", "replace")) for t in longest))
    kv("saved", short_path(corpus.tokenizer_path(args.vocab)))


def run_tokenize(args) -> None:
    own, gpt2 = pick_tokenizer("own", args.vocab), pick_tokenizer("gpt2")
    if args.compare:
        heading("The same idea, written differently: how many tokens?")
        print_table(["text", "ours", "count", "GPT-2", "count"],
                    [(repr(t), pieces(own, own.encode(t)), len(own.encode(t)),
                      pieces(gpt2, gpt2.encode(t)), len(gpt2.encode(t))) for t in COMPARE_TEXTS])
        return
    tokenizer = gpt2 if args.tokenizer == "gpt2" else own
    ids = tokenizer.encode(args.text)
    heading(f"{args.tokenizer} tokenizer, {tokenizer.vocab_size:,} tokens")
    kv("text", repr(args.text))
    kv("characters / bytes / tokens", f"{len(args.text)} / {len(args.text.encode())} / {len(ids)}")
    kv("pieces", pieces(tokenizer, ids))
    kv("ids", ids)
    if args.show_bytes:
        print_table(["id", "bytes"], [(i, tokenizer.token_bytes[i].hex(" ")) for i in ids])
    kv("decodes back exactly", tokenizer.decode(ids) == args.text)


def config_from(args) -> GPTConfig:
    base = PRESETS[args.preset]
    chosen = {"vocab_size": args.vocab, "context": args.context, "layers": args.layers,
              "heads": args.heads, "d_model": args.d_model}
    return dataclasses.replace(base, **{k: v for k, v in chosen.items() if v is not None})


def run_shapes(args) -> None:
    cfg = config_from(args)
    model = GPT(cfg)
    B, T, C, H = 1, 8, cfg.d_model, cfg.heads
    heading(f"{args.preset}: {cfg.layers} layers, {H} heads, width {C}, context {cfg.context}, vocab {cfg.vocab_size}")
    print_table(["step", "shape (batch, time, ...)"], [
        ("token ids", (B, T)), ("token + position embeddings", (B, T, C)),
        ("Q, K, V, each split into heads", (B, H, T, cfg.head_dim)), ("attention scores", (B, H, T, T)),
        ("heads joined again", (B, T, C)), ("MLP, inside", (B, T, 4 * C)), ("logits", (B, T, cfg.vocab_size))])
    parts = {"token embeddings (also the output layer)": model.tok_emb, "position embeddings": model.pos_emb,
             "attention, all layers": [b.attn for b in model.blocks], "MLP, all layers": [b.mlp for b in model.blocks]}
    total = model.parameter_count()
    rows = []
    for label, part in parts.items():
        count = sum(p.numel() for m in (part if isinstance(part, list) else [part]) for p in m.parameters())
        rows.append((label, f"{count:,}", f"{100 * count / total:.1f}%"))
    rows.append(("total, with LayerNorms", f"{total:,}", "100.0%"))
    print()
    print_table(["part", "parameters", "share"], rows)
    kv("extra parameters if the output layer were not tied", f"{model.tok_emb.weight.numel():,}")


@torch.inference_mode()
def run_attention(args) -> None:
    from p09_gpt.gpt2_weights import load_gpt2

    model, tokenizer = load_gpt2(attn="manual"), pick_tokenizer("gpt2")
    ids = tokenizer.encode(args.text)
    seen = {}
    layer = model.blocks[args.layer].attn
    layer.qkv.register_forward_hook(lambda _m, _i, out: seen.update(qkv=out))
    model(torch.tensor([ids]))
    q, k, _ = (t.view(1, len(ids), 12, -1).transpose(1, 2)[0, args.head] for t in seen["qkv"].split(768, dim=2))
    raw = q @ k.T
    mask = None if args.no_mask else causal_mask(len(ids), len(ids))
    weights = attention_weights(q, k, mask, scale=not args.no_scale)
    tokens = [tokenizer.decode([i]) for i in ids]
    heading(f"GPT-2 layer {args.layer}, head {args.head}: each row reads from the columns")
    print_table(["token", *tokens], [(t, *row) for t, row in zip(tokens, weights.tolist())])
    kv("variance of raw Q.K scores", float(raw.var()))
    kv("variance after dividing by sqrt(64) = 8", float((raw / 8).var()))
    kv("average largest weight per row", float(weights.max(-1).values.mean()))
    name = "attention" + ("_noscale" if args.no_scale else "") + ("_nomask" if args.no_mask else "")
    (OUTPUT_DIR / f"{name}.json").write_text(json.dumps(
        {"tokens": tokens, "scores": [[round(v, 3) for v in row] for row in raw.tolist()]}))
    kv("saved", short_path(plots.plot_attention(weights, tokens, name, f"layer {args.layer}, head {args.head}")))


def run_overfit(args) -> None:
    """If a model can't memorize one batch, the training loop is broken. Check this first."""
    from p09_gpt.train import TrainConfig, language_loss, make_optimizer, sample_batch

    torch.manual_seed(args.seed)
    cfg = dataclasses.replace(PRESETS["cpu"], context=64)
    model = GPT(cfg)
    data = torch.from_numpy(corpus.encoded_train(cfg.vocab_size))
    x, y = sample_batch(data, 4, cfg.context, torch.Generator().manual_seed(args.seed))
    optimizer = make_optimizer(model, TrainConfig())
    heading("Overfit one batch of 4 x 64 tokens")
    kv("loss of a blind guess, ln(2048)", math.log(cfg.vocab_size))
    for step in range(args.steps + 1):
        loss = language_loss(model(x), y)
        if step % max(1, args.steps // 8) == 0:
            print(f"step {step:>4}  loss {loss.item():.4f}")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def run_train(args) -> None:
    from p09_gpt.train import TrainConfig, train

    fields = {f.name for f in dataclasses.fields(TrainConfig)}
    cfg = TrainConfig(**{k: v for k, v in vars(args).items() if k in fields})
    model_cfg = config_from(args)
    heading(f"Train '{cfg.name}': {model_cfg.layers} layers, width {model_cfg.d_model}, vocab {model_cfg.vocab_size}")
    print_scores(train(model_cfg, cfg))


def print_scores(record: dict) -> None:
    print_table(["steps", "val loss", "perplexity", "bits/byte", "minutes", "tokens/s"],
                [(record["steps_done"], f"{record['val_loss']:.3f}", record["val_perplexity"],
                  f"{record['val_bits_per_byte']:.3f}", record["minutes"], f"{record['tokens_per_s']:.0f}")])


def run_eval(args) -> None:
    from p09_gpt.train import load_checkpoint, score, score_bigram

    model, tokenizer, _ = load_checkpoint(args.checkpoint)
    docs = corpus.load_splits()["val"] if args.on == "val" else corpus.librispeech_transcripts()
    heading(f"'{args.checkpoint}' on {args.on}: the same tokens for both models")
    ours, base = score(model, tokenizer, docs), score_bigram(tokenizer, docs, model.cfg.context)
    print_table(["model", "loss (nats/token)", "perplexity", "bits per byte"],
                [(n, f"{r['loss']:.3f}", r["perplexity"], f"{r['bits_per_byte']:.3f}")
                 for n, r in (("bigram table", base), ("our GPT", ours))])
    kv("tokens scored", f"{ours['tokens']:,}")
    kv("bytes per token", ours["bytes"] / ours["tokens"])
    (OUTPUT_DIR / f"eval_{args.checkpoint}_{args.on}.json").write_text(json.dumps({"gpt": ours, "bigram": base}, indent=1))


ABLATION_VOCABS = (512, 2048, 8192)


def run_ablate(args) -> None:
    """Every tokenizer gets the same bytes of text, not the same number of steps."""
    from p09_gpt.train import TrainConfig, load_checkpoint, score_bigram, train

    if args.report:
        rows = []
        for vocab in ABLATION_VOCABS:
            model, tokenizer, r = load_checkpoint(f"ablate-{vocab}")
            base = score_bigram(tokenizer, corpus.load_splits()["val"], model.cfg.context)
            rows.append((vocab, f"{r['val_bytes'] / r['val_tokens']:.2f}", r["steps_done"], f"{r['val_loss']:.3f}",
                         f"{r['val_bits_per_byte']:.3f}", f"{base['bits_per_byte']:.3f}",
                         f"{model.parameter_count() / 1e6:.2f}", f"{r['minutes']:.1f}"))
        heading("Tokenizer size: the same bytes of training text for each")
        print_table(["vocab", "bytes/token", "steps", "loss/token", "bits/byte", "bigram bits/byte",
                     "params (M)", "minutes"], rows)
        kv("saved", short_path(plots.plot_curves({f"vocab {v}": f"ablate-{v}" for v in ABLATION_VOCABS},
                                                 "ablation", "Tokenizer size")))
        return
    docs = corpus.take_bytes(corpus.load_splits()["train"], int(args.train_mb * 1e6))
    ids = corpus.encode_docs(corpus.get_tokenizer(args.vocab), docs)
    cfg = dataclasses.replace(PRESETS["cpu"], vocab_size=args.vocab)
    tcfg = TrainConfig(name=f"ablate-{args.vocab}", seed=args.seed, eval_every=50)
    tcfg.steps = len(ids) // (tcfg.batch * cfg.context)      # one pass over the same text
    tcfg.warmup = max(5, tcfg.steps // 20)
    heading(f"Ablation: vocab {args.vocab}, {args.train_mb} MB of text, {tcfg.steps} steps")
    print_scores(train(cfg, tcfg, ids))
