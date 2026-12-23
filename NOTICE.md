# Third-party material

The code and docs in this repo are MIT-licensed (see `LICENSE`).

No dataset and no model weights are committed. These are downloaded at build time:

| Item | Source | Licence |
|---|---|---|
| Bitext customer-support training set | `bitext/Bitext-customer-support-llm-chatbot-training-dataset` on Hugging Face | CDLA-Sharing-1.0 |
| GPT-2 124M weights and merges | `openai-community/gpt2` on Hugging Face | MIT |
| LibriSpeech dev-clean transcripts | openslr.org/12 | CC BY 4.0 |

These committed files come from that material:

- `p09_gpt/outputs/sample_*.txt`, `train_*.txt` and `demo*.txt` hold text written by a small model trained on the Bitext set. Some phrases repeat its templates, including placeholders such as `{{Order Number}}`.
- `p09_gpt/outputs/bpe_train.txt` lists tokens and pair counts learned from the Bitext set.
- `p09_gpt/outputs/gen_*.txt`, `break_*.txt`, `sampling*` and `attention*` hold GPT-2 output.
- `p09_gpt/outputs/bench_*.json` holds GPT-2 token ids continued from Bitext text.

## Telemetry in onnxruntime

The shared environment has onnxruntime 1.31.1, which includes a client for Microsoft's telemetry collector and keeps a device ID and an event queue in `~/.cache/Microsoft/DeveloperTools/.onnxruntime/`. `./vl` sets `ORT_DISABLE_TELEMETRY=1`, so any run here that loads onnxruntime, directly or through another library, leaves it off. In a test with a fresh cache folder, that setting stopped it writing either file. Runs made before 24 December 2026 did not have it set.
