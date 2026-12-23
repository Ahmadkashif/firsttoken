# Firsttoken

A GPT built from scratch in PyTorch, to find out where the time to first token goes.

P9 of a 20-build voice AI portfolio: **GPT From Scratch**. Written with Claude Code; `CLAUDE.md` holds the rules the agent follows.

**Customer:** none. This is a fundamentals build. Later agents in the series run a stronger model and take the ideas from here: the KV cache, prefix reuse and the way to measure time to first token (TTFT).

## What is in it

- A byte-level BPE tokenizer: trainer, encoder and decoder. With GPT-2's merges, its ids match `tiktoken` on every test string.
- A decoder-only transformer that runs both a small model trained here and GPT-2 124M.
- A streaming generator with a KV cache, temperature, top-k and top-p.
- A TTFT and tokens-per-second benchmark, with the cache on and off.

## Results

Measured on an i7-10700K, 8 threads, shared with other jobs. Latencies are medians of a few repeats.

| What | Result |
|---|---|
| GPT-2 124M, TTFT at 900 prompt tokens | 543 ms |
| Time per later token at 900 tokens, cache on / off | 53 / 532 ms (10x) |
| TTFT for 536 tokens, nothing cached / 512 cached | 341 / 62 ms (5.5x) |
| Our 3.7M-parameter model, held-out support chats | 0.42 bits per byte (bigram table: 0.87) |
| The same model on LibriSpeech transcripts | 9.32 bits per byte. It knows support chat and little else |
| Largest logit difference vs `transformers` | 6.4e-4 in fp32 (target 1e-4, missed), 1.6e-12 in fp64 |

The fp32 miss is rounding on logits as large as 339. The fp64 result shows the math agrees. That test is marked as an expected failure.
The held-out chats are synthetic and share templates with the training chats, which flatters the 0.42.

## Run it

From this folder:

```
./vl -m p09_gpt fetch        # Bitext text (19 MB) and GPT-2 weights (548 MB)
./vl -m p09_gpt train        # about 10 minutes on 8 CPU cores
./vl -m p09_gpt demo
./vl -m pytest p09_gpt -q
```

`./vl` runs the shared environment of the study-track workspace on 8 of the 16 cores at low priority. Outside that workspace, use any Python 3.12 environment with torch (CPU), transformers, tiktoken, regex, safetensors, numpy, pandas, matplotlib and pytest, and make a `data/` folder.

`./vl -m p09_gpt --help` lists every subcommand. Every experiment is a flag.

## Time your own model

The timer works on any function that returns a stream of tokens or text pieces:

```python
from p09_gpt.bench import measure_stream

timing = measure_stream(lambda: client.stream("Hello"))
print(timing.ttft_ms, timing.tokens_per_s)
```

## Limits

- The model trained here has 3.7 million parameters and learned from synthetic support text. It has the style of a support agent and no facts.
- There is no GPU on this machine. `bench --device cuda` is written and has not been run.
- The `full` preset (11.5 million parameters) is written and has not been trained here.
- Timings come from a shared CPU. Each one is saved with the load average beside it.

## Read more

- `PLAN.md`: the plan this was built from.
- `docs/BRIEF.md` and `docs/SPEC.md`: the brief and the full spec.
- Deck: `../../study-track/tours/p09.html`

## Licence

Code and docs: MIT (see `LICENSE`). Third-party data and anything derived from it keep their own licences, listed in `NOTICE.md`.

## Contributing

Commits and pull requests follow `~/Desktop/code/GITHUB-WORKFLOW.md`. Read it before any git or GitHub command.
