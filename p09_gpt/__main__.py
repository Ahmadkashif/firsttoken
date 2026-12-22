"""Command line: `./vl -m p09_gpt <subcommand> [flags]`.

What it is: one subcommand per experiment. You change behaviour only through
flags, never by editing code. `<subcommand> --help` lists them.

    text      fetch, bpe-train, tokenize
    model     shapes, attention, overfit, train, eval, ablate, parity
    output    generate, sampling
    latency   bench, prefix, memory, breakdown, profile
    guided    demo, all
"""
from __future__ import annotations

import argparse
import contextlib
import sys

from p09_gpt import DEFAULT_SEED, OUTPUT_DIR
from p09_gpt import commands_model as m
from p09_gpt import commands_text as t
from p09_gpt.demo import run_demo
from p09_gpt.faults import GENERATE_FAULTS, TRAIN_FAULTS
from p09_gpt.model import PRESETS

ASK = "I want to cancel my order"
EMOJI = "Reply with a smile. Thanks a lot 🙂🙂 Bye 🙂🙂 Thanks 🙂🙂 Bye"
STORY = "The caller asked about her appointment, and the receptionist said"

# Light runs the deck shows. `all` saves each printout to outputs/<name>.txt. It never trains.
ALL_RUNS = [
    ("bpe_train", ["bpe-train", "--vocab", "2048", "--trace", "12"]),
    ("tokenize", ["tokenize", "Call me on 555-0142 🙂", "--show-bytes"]),
    ("tokenize_compare", ["tokenize", "--compare"]),
    ("shapes", ["shapes"]),
    ("shapes_gpt2", ["shapes", "--preset", "gpt2"]),
    ("shapes_full", ["shapes", "--preset", "full"]),
    ("attention_nomask", ["attention", "The caller lost her card so she", "--no-mask"]),
    ("attention_noscale", ["attention", "The caller lost her card so she", "--no-scale"]),
    ("attention", ["attention", "The caller lost her card so she"]),
    ("overfit", ["overfit"]),
    ("eval_val", ["eval"]),
    ("eval_librispeech", ["eval", "--on", "librispeech"]),
    ("ablate_report", ["ablate", "--report"]),
    ("parity_fp32", ["parity"]),
    ("parity_fp64", ["parity", "--dtype", "fp64"]),
    ("sample_cancel", ["generate", ASK]),
    ("sample_refund", ["generate", "when will I get my refund?", "--seed", "1"]),
    ("sample_caps", ["generate", ASK.upper()]),
    ("sample_offtopic", ["generate", "what is the capital of France?"]),
    ("sample_hot", ["generate", ASK, "--temperature", "1.8"]),
    ("sample_no_mask", ["generate", ASK, "--model", "fault-no-mask"]),
    ("sample_no_mask_long", ["generate", ASK, "--model", "fault-no-mask-long"]),
    ("sample_no_scale", ["generate", ASK, "--model", "fault-no-scale"]),
    ("sample_no_shift", ["generate", ASK, "--model", "fault-no-shift"]),
    ("sample_short", ["generate", ASK, "--model", "short"]),
    ("gen_healthy", ["generate", STORY, "--model", "gpt2", "--greedy", "--max-new", "30"]),
    ("gen_nocache", ["generate", STORY, "--model", "gpt2", "--greedy", "--max-new", "30", "--no-cache"]),
    ("break_cache_pos", ["generate", STORY, "--model", "gpt2", "--greedy", "--max-new", "30", "--inject", "cache-pos"]),
    ("gen_code_clean", ["generate", "Customer: What is my booking code?\nAgent: Your booking code is",
                        "--model", "gpt2", "--greedy", "--max-new", "12"]),
    ("break_stale_cache", ["generate", "Customer: What is my booking code?\nAgent: Your booking code is",
                           "--model", "gpt2", "--greedy", "--max-new", "12", "--inject", "stale-cache"]),
    ("gen_emoji", ["generate", EMOJI, "--model", "gpt2", "--greedy", "--max-new", "16"]),
    ("break_split_utf8", ["generate", EMOJI, "--model", "gpt2", "--greedy", "--max-new", "16", "--inject", "split-utf8"]),
    ("sampling", ["sampling", "Thank you for calling. How can I"]),
    ("memory", ["memory"]),
]


def add_shape_flags(p: argparse.ArgumentParser, vocab: bool = True) -> None:
    p.add_argument("--preset", choices=PRESETS, default="cpu",
                   help="cpu = trained here; full = written for a GPU, not trained here")
    p.add_argument("--vocab", type=int, default=None)
    p.add_argument("--d-model", type=int, default=None, help="width of the residual stream")
    p.add_argument("--heads", type=int, default=None)
    p.add_argument("--layers", type=int, default=None)
    p.add_argument("--context", type=int, default=None, help="longest sequence in tokens")


def add_sampling_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--temperature", type=float, default=0.5, help="0 is greedy")
    p.add_argument("--top-k", type=int, default=0, help="0 is off")
    p.add_argument("--top-p", type=float, default=0.9, help="1 is off")


def build_text_commands(sub) -> None:
    p = sub.add_parser("fetch", help="download the Bitext text and the GPT-2 weights")
    p.add_argument("--what", nargs="+", choices=["bitext", "gpt2"], default=["bitext", "gpt2"])
    p = sub.add_parser("bpe-train", help="learn merges from the training text")
    p.add_argument("--vocab", type=int, default=2048)
    p.add_argument("--trace", type=int, default=0, help="print the first N merges")
    p = sub.add_parser("tokenize", help="show how text splits")
    p.add_argument("text", nargs="?", default="Call me on 555-0142")
    p.add_argument("--tokenizer", choices=["own", "gpt2"], default="own")
    p.add_argument("--vocab", type=int, default=2048)
    p.add_argument("--show-bytes", action="store_true")
    p.add_argument("--compare", action="store_true", help="digits, casing and spelling, ours beside GPT-2's")


def build_model_commands(sub) -> None:
    add_shape_flags(sub.add_parser("shapes", help="tensor shapes and parameter counts"))
    p = sub.add_parser("attention", help="print and plot one GPT-2 attention head")
    p.add_argument("text", nargs="?", default="The caller lost her card so she")
    p.add_argument("--layer", type=int, default=2)
    p.add_argument("--head", type=int, default=9)
    p.add_argument("--no-scale", action="store_true")
    p.add_argument("--no-mask", action="store_true")
    sub.add_parser("overfit", help="memorize one batch").add_argument("--steps", type=int, default=200)
    p = sub.add_parser("train", help="train the support model")
    add_shape_flags(p)
    p.add_argument("--name", default="support", help="checkpoint name")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=50, help="steps")
    p.add_argument("--clip", type=float, default=1.0, help="largest gradient norm")
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--max-minutes", type=float, default=20.0)
    p.add_argument("--amp", action="store_true", help="bfloat16 mixed precision")
    p.add_argument("--compile", action="store_true", help="torch.compile")
    p.add_argument("--device", default="cpu")
    p.add_argument("--inject", choices=TRAIN_FAULTS, default="none")
    p = sub.add_parser("eval", help="loss, perplexity and bits per byte, against a bigram table")
    p.add_argument("--checkpoint", default="support")
    p.add_argument("--on", choices=["val", "librispeech"], default="val")
    p = sub.add_parser("ablate", help="tokenizer size, one size per run")
    p.add_argument("--vocab", type=int, choices=t.ABLATION_VOCABS, default=2048)
    p.add_argument("--train-mb", type=float, default=3.0)
    p.add_argument("--report", action="store_true", help="join the finished runs")
    p = sub.add_parser("parity", help="our logits against transformers")
    p.add_argument("--prompts", type=int, default=8)
    p.add_argument("--dtype", choices=["fp32", "fp64"], default="fp32")
    p.add_argument("--attn", choices=["sdpa", "manual"], default="sdpa")


def build_output_commands(sub) -> None:
    p = sub.add_parser("generate", help="stream a reply")
    p.add_argument("prompt")
    p.add_argument("--model", default="own", help="own, gpt2 or a checkpoint name")
    p.add_argument("--raw", action="store_true", help="don't wrap the prompt as 'Customer: ... Agent:'")
    p.add_argument("--max-new", type=int, default=60)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--attn", choices=["sdpa", "manual"], default="sdpa")
    p.add_argument("--inject", choices=GENERATE_FAULTS, default="none")
    add_sampling_flags(p)
    p = sub.add_parser("sampling", help="how the settings reshape the next-token odds")
    p.add_argument("prompt", nargs="?", default="Thank you for calling. How can I")
    p.add_argument("--model", default="gpt2")
    add_sampling_flags(p)


def build_latency_commands(sub) -> None:
    p = sub.add_parser("bench", help="TTFT and tokens/s against prompt length")
    p.add_argument("--model", default="gpt2")
    p.add_argument("--prompt-tokens", type=int, nargs="+", default=[16, 64, 128, 256, 512, 900])
    p.add_argument("--new-tokens", type=int, default=16)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--cache", choices=["on", "off", "both"], default="both")
    p.add_argument("--all-logits", action="store_true", help="score every prompt position, not just the last")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--device", default="cpu")
    p = sub.add_parser("prefix", help="TTFT when the system prompt is already cached")
    p.add_argument("--model", default="gpt2")
    p.add_argument("--system-tokens", type=int, default=512)
    p.add_argument("--user-tokens", type=int, default=24)
    p.add_argument("--repeats", type=int, default=5)
    p = sub.add_parser("memory", help="KV cache size, computed and measured")
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--heads", type=int, default=12)
    p.add_argument("--head-dim", type=int, default=64)
    p.add_argument("--tokens", type=int, nargs="+", default=[1, 128, 512, 1024])
    p.add_argument("--bytes", type=int, choices=[2, 4], default=4, help="per number")
    p = sub.add_parser("breakdown", help="the parts of TTFT, and memory bandwidth against decode speed")
    p.add_argument("--prompt-tokens", type=int, default=512)
    p.add_argument("--repeats", type=int, default=5)
    p = sub.add_parser("profile", help="which operations take the time")
    p.add_argument("--model", default="gpt2")
    p.add_argument("--phase", choices=["prefill", "decode"], default="decode")
    p.add_argument("--rows", type=int, default=8)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="./vl -m p09_gpt", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for build in (build_text_commands, build_model_commands, build_output_commands, build_latency_commands):
        build(sub)
    p = sub.add_parser("demo", help="LIVE DEMO: where the first token's time goes")
    p.add_argument("--no-pause", action="store_true")
    p.add_argument("--no-play", action="store_true")
    p.add_argument("--prompt", default=ASK)
    p.add_argument("--max-new", type=int, default=24)
    p = sub.add_parser("all", help="re-run every light command and save its printout")
    p.add_argument("--only", nargs="*", default=None, help="only names that start with these")
    for command in sub.choices.values():
        command.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser


class Tee:
    """Write to the terminal and to a file at the same time."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def run_and_save(name: str, argv: list[str]) -> None:
    import shlex

    with open(OUTPUT_DIR / f"{name}.txt", "w") as log, contextlib.redirect_stdout(Tee(sys.stdout, log)):
        print("$ ./vl -m p09_gpt " + shlex.join(argv))
        main(argv)


def run_all(args) -> None:
    for name, argv in ALL_RUNS:
        if not args.only or any(name.startswith(prefix) for prefix in args.only):
            run_and_save(name, argv)


HANDLERS = {
    "fetch": t.run_fetch, "bpe-train": t.run_bpe_train, "tokenize": t.run_tokenize, "shapes": t.run_shapes,
    "attention": t.run_attention, "overfit": t.run_overfit, "train": t.run_train, "eval": t.run_eval,
    "ablate": t.run_ablate, "parity": m.run_parity, "generate": m.run_generate, "sampling": m.run_sampling,
    "bench": m.run_bench, "prefix": m.run_prefix, "memory": m.run_memory, "breakdown": m.run_breakdown,
    "profile": m.run_profile, "demo": run_demo, "all": run_all,
}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return HANDLERS[args.command](args) or 0


if __name__ == "__main__":
    sys.exit(main())
