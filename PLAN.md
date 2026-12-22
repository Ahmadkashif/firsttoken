# Plan: P9 GPT From Scratch (Firsttoken)

Status: waiting for approval. No build code is written and nothing is downloaded or installed.

Numbers marked "probe" come from a throwaway timing script on this machine on 22 Dec 2026. It used the `transformers` GPT-2 class with random weights, through `./vl`. Everything else marked "estimate" is arithmetic, not a measurement. None of these numbers go in the deck.

## a. Scope

Built from scratch in plain PyTorch and Python:

1. A byte-level BPE tokenizer: trainer, encoder, decoder, special tokens, and a loader for GPT-2's merges.
2. A decoder-only transformer: token and learned position embeddings, multi-head attention with a causal mask, pre-LN blocks, GELU MLP, tied weights. Attention is written out by hand, with `F.scaled_dot_product_attention` as a switchable fast path and a test that both agree.
3. A trainer: AdamW, warmup and cosine schedule, gradient clipping, validation loss, perplexity and bits per byte, CSV logs, checkpoints.
4. A small support-bot language model trained on the Bitext text, against a bigram baseline, plus a tokenizer-size ablation at 512, 2k and 8k.
5. GPT-2 124M weights loaded into the same model class, with a logits parity check against `transformers`.
6. A streaming generator: KV cache, greedy, temperature, top-k, top-p, and UTF-8-safe token streaming.
7. A latency benchmark: TTFT, inter-token latency and tokens per second against prompt length, with the cache on and off, and measured against computed cache memory.
8. A write-up in the deck and README, with sample generations and failure analysis.

One small addition beyond the spec, because this build is about TTFT: **prefix reuse**. A voice agent sends the same system prompt every turn, so the benchmark also measures TTFT when the prompt's first part is already in the cache.

Not built: RoPE, grouped-query attention, speculative decoding, quantization, the nanochat run, W&B (CSV logs instead), and the other stretch goals.

P6's trainer and P8's attention are not built yet. This build uses plain PyTorch, and the deck says which project builds each from-scratch version.

## b. Files and modules

All in `p09_gpt/`.

| File | What it holds |
|---|---|
| `__init__.py` | Package docstring, shared constants, paths |
| `__main__.py` | The argparse CLI and `all`, which saves each run's stdout to `outputs/` |
| `console.py` | Headings, tables, labelled numbers |
| `bpe.py` | BPE trainer, encoder, decoder, special tokens, save and load |
| `gpt2_vocab.py` | Reads GPT-2's merges and its byte-to-character table into `bpe.py` |
| `corpus.py` | Downloads and cleans Bitext, removes duplicates, splits, encodes, caches token arrays |
| `model.py` | `GPTConfig`, attention, MLP, block, GPT |
| `kvcache.py` | Preallocated cache, memory formula, prefix copy |
| `baseline.py` | Smoothed bigram model over the same tokens |
| `train.py` | Training loop, schedule, evaluation, checkpoints |
| `gpt2_weights.py` | Loads the GPT-2 124M safetensors file into `model.py` |
| `sampling.py` | Temperature, top-k, top-p, greedy |
| `generate.py` | Prefill, decode, streaming detokenizer, timestamps |
| `bench.py` | TTFT, tokens per second, prefix reuse, memory, memory bandwidth, profiler |
| `faults.py` | Every `--inject` fault, in one place |
| `sonify.py` | Turns measured token times into a WAV and plays it through `aplay` |
| `plots.py` | Matplotlib figures |
| `demo.py` | The live demo |
| `tests/` | See section f |

Checkpoints go in `checkpoints/`, which git already ignores.

## c. CLI

Run as `./vl -m p09_gpt <subcommand>`. Every subcommand that uses randomness takes `--seed` (default 0).

| Subcommand | Flags |
|---|---|
| `demo` | `--no-pause`, `--no-play`, `--prompt TEXT`, `--max-new 24` |
| `fetch` | `--what bitext gpt2` (downloads, checks sizes, prints licences) |
| `bpe-train` | `--vocab 2048`, `--trace N` (print the first N merges) |
| `tokenize` | `TEXT`, `--tokenizer own\|gpt2`, `--show-bytes`, `--compare` (digits, casing, spelling) |
| `shapes` | `--d-model`, `--heads`, `--layers`, `--context` (parameter count and tensor shapes per step) |
| `attention` | `TEXT`, `--layer`, `--head`, `--no-scale`, `--no-mask` (prints and plots the weights) |
| `overfit` | `--steps 200` (one small batch; loss should go near zero) |
| `train` | `--preset cpu\|full`, `--vocab`, `--d-model`, `--heads`, `--layers`, `--context`, `--batch`, `--steps`, `--lr`, `--warmup`, `--clip`, `--weight-decay`, `--amp`, `--compile`, `--device`, `--max-minutes 20`, `--inject none\|no-mask\|no-scale\|no-shift` |
| `eval` | `--checkpoint`, `--on val\|librispeech` (loss, perplexity, bits per byte, bigram baseline) |
| `ablate` | `--vocab 512\|2048\|8192` (one size per command), `--train-mb`, `--report` (joins the three results) |
| `parity` | `--prompts N`, `--dtype fp32\|fp64` |
| `generate` | `PROMPT`, `--model own\|gpt2`, `--max-new`, `--temperature`, `--top-k`, `--top-p`, `--greedy`, `--no-cache`, `--attn manual\|sdpa`, `--inject none\|cache-pos\|stale-cache\|split-utf8` |
| `sampling` | `PROMPT`, `--temperature`, `--top-k`, `--top-p` (how the next-token table changes) |
| `bench` | `--model own\|gpt2`, `--prompt-tokens 16 64 128 256 512 900`, `--new-tokens 16`, `--repeats 3`, `--cache on\|off\|both`, `--all-logits`, `--threads`, `--device` |
| `prefix` | `--system-tokens 512`, `--user-tokens 24`, `--repeats 5` |
| `memory` | `--layers`, `--heads`, `--head-dim`, `--tokens`, `--bytes` (computed, then measured) |
| `profile` | `--phase prefill\|decode` (`torch.profiler` table) |
| `all` | `--only NAME ...` (light runs only; it never starts training) |

Faults and what each one shows:

- `no-mask`: the model sees the future. Loss looks great and generation is bad.
- `no-scale`: attention without the 1/√d_k factor.
- `no-shift`: targets not shifted by one. Loss collapses because the model copies its input.
- `cache-pos`: position does not advance with the cache, so cached and uncached output differ.
- `stale-cache`: the cache is not cleared between callers, so one caller's text affects the next.
- `split-utf8`: tokens are decoded one at a time, so an emoji comes out as broken characters.

`--all-logits` is a knob rather than a fault. It computes logits for every prompt position when only the last is needed.

## d. Data and downloads

`./data` has no usable running text for this. `data/librispeech_lm` holds only 3-gram ARPA files, and `data/text` holds a pronunciation dictionary and a name list.

| Item | Where | Size | Licence |
|---|---|---|---|
| Bitext customer-support pairs, 26,872 rows | `data/bitext/` | 19.2 MB | CDLA-Sharing-1.0 |
| GPT-2 124M: `model.safetensors`, `config.json`, `merges.txt`, `vocab.json` | Hugging Face cache | 548 MB + 1.5 MB | MIT |
| tiktoken's GPT-2 files (`TIKTOKEN_CACHE_DIR` is set so they don't land in `/tmp`) | `data/gpt2_tiktoken/` | about 1.5 MB | from OpenAI's public bucket; reference only |
| LibriSpeech dev-clean transcripts | already in `data/LibriSpeech/` | 0 | CC BY 4.0 |

Total new: about 571 MB. The weights file is 548 MB, slightly over the 500 MB in the assignment. Only the safetensors file is fetched, not the other formats in that repo.

Choices:

- **Bitext is the training corpus.** It is conversational support text, and it previews P10.
- **LibriSpeech dev-clean transcripts are the out-of-domain check.** They are real ASR-style text, uppercase with no punctuation, and need no download.
- **Tiny Shakespeare is skipped.** `overfit` does the warm-up job on our own corpus.
- **The LibriSpeech LM text is skipped.** It is 1.5 GB compressed (public domain) and this model could read only a sliver of it.

Bitext is synthetic and heavily templated. Rows are deduplicated and exact-duplicate groups stay on one side of the split. Near-duplicates will still cross it, so the validation number will look better than real calls would. The deck says so.

No dataset file is committed. Sample outputs from the trained model are committed as text, with a Bitext line in `NOTICE.md`.

## e. Packages to install

None. torch 2.15.0+cpu, transformers 5.22.2, tiktoken 0.14.0, regex 2026.11.9, safetensors 0.8.0, numpy, pandas, matplotlib and pytest are already installed. `requirements-extra.txt` stays empty apart from its comment.

## f. Tests

| Spec criterion | Test | Could be xfail? |
|---|---|---|
| [V] BPE round-trips 10k random strings with emoji and non-Latin text | `test_bpe.py::test_roundtrip_10k_random_unicode` | No |
| [V] Identical to tiktoken with GPT-2 merges | `test_bpe.py::test_matches_tiktoken` on held-out Bitext rows, LibriSpeech transcripts and the random strings | No |
| [E] GPT-2 logits match `transformers` within about 1e-4, fp32 | `test_parity.py::test_logits_fp32`, max absolute difference | Possibly. GPT-2 logits are large, so fp32 rounding alone may come close to 1e-4. An fp64 test separates rounding from a real bug |
| [E] Validation loss beats a bigram baseline | `test_trained.py::test_beats_bigram`, same tokenizer, same validation tokens | Unlikely |
| [E] Samples are recognizably in-domain | `test_trained.py::test_samples_in_domain`: at least 90% of generated words appear in the training text. The deck also shows the raw samples | Unlikely |
| [V] Cached and uncached greedy outputs are token-identical | `test_cache.py::test_greedy_identical`, own model and GPT-2, several prompts | No |
| [V] Cache speedup grows with sequence length | `test_bench.py::test_speedup_grows`, reads the saved benchmark JSON | No, given a quiet machine |
| TTFT and tokens/s reported on CPU | `test_bench.py::test_report_complete` | No |
| TTFT and tokens/s reported on GPU | `test_bench.py::test_gpu_report` | **Yes, xfail.** There is no GPU here |

Extra tests: hand-written attention equals SDPA; changing a future token never changes an earlier logit; tied weights are one tensor; cache bytes equal the formula; top-k and top-p on a small hand-checked table; the stream never emits a broken character; a reused prefix gives the same tokens as a full prefill; one batch overfits; each fault visibly breaks what it claims to; CLI smoke tests.

Tests that need the weights or a checkpoint skip with a message naming the command that creates them. The finish report will list any skips. Target for the whole suite: under 3 minutes.

## g. The demo, minute by minute

`./vl -m p09_gpt demo`. About 5 minutes with pauses. It needs the GPT-2 weights and the trained checkpoint, and says so if they are missing.

| Minute | What the user sees and hears |
|---|---|
| 0:00 | A support sentence splits into tokens, with ids and bytes. A phone number and an emoji split badly, and it shows why |
| 0:45 | Our small model answers a support question, streaming. Then the same prompt in ALL CAPS, where it struggles |
| 1:30 | GPT-2 124M runs inside the same model class, with the measured parity gap against `transformers` |
| 2:00 | The same prompt with the cache off, then on. Tokens appear at their real speed. TTFT and tokens per second print side by side, with a check that the tokens are identical |
| 3:00 | **Hear it.** A beep marks the end of the caller's turn, then one tick plays per token at the measured times, cache off and then on |
| 3:30 | TTFT at a short, medium and long prompt, then the long prompt again with its system prompt already cached |
| 4:15 | One next-token table at three temperature and top-p settings |
| 4:45 | Closing table: TTFT, tokens per second and cache memory from this run |

The model writes text, so there is no speech audio. The ticks are a sound picture of measured timings, and the demo and deck both say so.

## h. Deck outline

`study-track/tours/p09.html`, built on `deck.css` and `deck.js`. About 22 slides. "W" marks a live canvas widget.

| # | Slide | Real numbers shown |
|---|---|---|
| 1 | Title: where the first token's time goes | Tests passing, TTFT, tokens/s |
| 2 | Watch it run | Demo results per step |
| 3 | Where P9 sits, with no customer, and what P10 and later take from it | None |
| 4 | Text becomes bytes, then tokens | Bytes per token, own and GPT-2 |
| 5 | W: BPE merge stepper | The first real merges from our trainer |
| 6 | Tokenizer bugs: digits, casing, spelling | Real token splits |
| 7 | Embeddings and (B, T, C) shapes | Parameter count by part |
| 8 | W: attention with a mask toggle and √d_k slider | Real weights from one GPT-2 head |
| 9 | Why divide by √d_k, on paper | Measured score variance |
| 10 | The block: residual stream, pre-LN, MLP, tied weights | Parameters saved by tying |
| 11 | Training: objective, schedule, clipping | Loss curve and run time |
| 12 | Did it learn? | Validation loss, bits per byte, bigram baseline |
| 13 | Tokenizer-size ablation | Bits per byte at 512, 2k, 8k |
| 14 | Samples and failures | Raw samples, LibriSpeech bits per byte |
| 15 | GPT-2 parity | Largest logit difference |
| 16 | W: KV cache, step by step, with a memory calculator | Computed and measured bytes |
| 17 | W: TTFT and tokens/s against prompt length | Full benchmark, cache on and off, with audio |
| 18 | Where TTFT goes, and prefix reuse | Tokenize, prefill, sample; TTFT with and without reuse |
| 19 | Why decode is bound by memory bandwidth | Measured bandwidth, computed floor, measured step |
| 20 | W: temperature, top-k, top-p | Real GPT-2 next-token logits |
| 21 | Break it | One measured result per fault |
| 22 | Own it: code map, numbers to know, defend it, quiz, your day (up to four slides) | From the slides above |

The deck states the model size limit, the missing GPU numbers, and what was downloaded.

## i. Compute

Probe results, `transformers` GPT-2 class with random weights. Load is the 1-minute load average.

| Probe | Result |
|---|---|
| Train step, 3.7M parameters, batch 32 × 256, load about 2 | 4,906 tokens/s |
| Same model, batch 16 × 256, load about 17 | 711 median, 1,567 best |
| 8.1M parameters, batch 32 × 256, load rising | 2,203 tokens/s |
| 11.5M parameters, batch 32 × 256, load rising | 843 tokens/s |
| GPT-2 124M prefill, 256 / 512 / 900 tokens, load about 15 | 197 / 415 / 821 ms |
| GPT-2 124M cached decode step, load about 15 | about 60 to 67 ms typical, over 600 ms at worst |

**Model size.** The `cpu` preset is 4 layers, width 256, 4 heads, context 256, vocab 2,048: about 3.7M parameters. That is below the spec's 10 to 30M. At the probed speeds an 11.5M model would see too little text in 20 minutes. The `full` preset (6 layers, width 384, 6 heads, about 11.5M) ships as a flag for a GPU and is not trained here.

| Command | Expected on a quiet machine (estimates) |
|---|---|
| `bpe-train`, per size | under 1.5 min |
| Main `train`: 1,000 steps of 16 × 256, 4.1M tokens | 14 min of steps plus evaluation, about 16 min |
| `ablate`: three separate runs of about 3 MB of text each | 3 to 6 min each |
| `train --inject ...`: three short runs of 150 steps | about 2 min each |
| `parity` | under 1 min |
| `bench --model gpt2`, cache on and off | about 2 min |
| `demo --no-pause` | under 2 min |
| Test suite | under 3 min |

The ablation gives each tokenizer the same bytes of text, not the same steps, and compares bits per byte. A 256-token context covers more text with a bigger vocab, and the deck says so.

Expected cache memory for GPT-2 124M, from the formula: 2 × 12 × 12 × 64 × 4 bytes = 73,728 bytes per token, or 72 MiB at 1,024 tokens. The build measures it.

What does not fit, and what happens instead:

- **T4 benchmark.** `bench.py` supports `--device cuda` with proper sync, so it can run on Colab later. The deck marks GPU numbers "not measured here" and cites a published figure only if I find one for this model.
- **Mixed precision.** This CPU has AVX2 and no native bfloat16, so `--amp` will probably be slower here. The flag ships and the deck reports the measured effect.
- **A 10 to 30M model.** See above.

## j. Risks and open questions

Risks:

1. **Shared cores spoil latency numbers.** In the probe, one prefill took about 1,600 ms under load where a similar one took 65 ms on a quieter machine. Cores 8 to 15 are the hyperthread siblings of 0 to 7, so moving there would not help. The benchmark records the load average, reports median and best, alternates cache on and off, and warns when the machine is busy. It still needs a quiet window.
2. **Training could pass 20 minutes under load.** `--max-minutes` stops it and saves. A run that stops early is reported as stopped early.
3. **fp32 parity may land just over 1e-4.** See section f.
4. **Bitext is templated**, so samples will look better than the model is.

Questions for the orchestrator:

1. Can I have two quiet windows, with no other worker running heavy jobs? One of about 20 minutes for the main training run, and one of about 10 minutes for the benchmark.
2. Is a 3.7M model acceptable, given the spec's 10 to 30M?
3. The brief calls this "the LLM inside P10, P16 and P18". Neither our small model nor base GPT-2 can follow instructions or call tools. I plan for the deck to say that those builds take the ideas and the TTFT method, and run a stronger model. Is that right?
4. Is prefix reuse approved as the one addition to the spec?

## k. Build order

1. **M1, skeleton and corpus.** CLI, console, `fetch`, cleaning and split.
2. **M2, tokenizer.** Trainer, encoder, GPT-2 merges, both BPE acceptance tests.
3. **M3, model and training.** `model.py`, `overfit`, bigram baseline. Main training run in quiet window 1, then the ablation and fault runs.
4. **M4, GPT-2 weights.** Loader and parity tests.
5. **M5, generation.** Cache, sampling, streaming, identity tests, prefix reuse, generation faults.
6. **M6, latency.** Benchmark, memory, bandwidth and profile in quiet window 2, then plots.
7. **M7, demo and outputs.** Demo, sound, `all`, saved stdout.
8. **M8, deck and README.** Deck, assets, README, `NOTICE.md`, full test run, push and PR.
