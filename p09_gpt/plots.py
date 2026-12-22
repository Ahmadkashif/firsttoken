"""Plot helpers: one quiet style, and the four figures the deck shows.

Why it exists: the shape of a latency curve says more than its table.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files, never open a window
import matplotlib.pyplot as plt  # noqa: E402

from p09_gpt import OUTPUT_DIR  # noqa: E402

BLUE, ORANGE, GREEN, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"


def new_figure(cols: int = 1, width: float = 9.0, height: float = 3.6):
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e5e7eb", "grid.linewidth": 0.6,
                         "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False})
    fig, axes = plt.subplots(1, cols, figsize=(width, height), squeeze=False)
    return fig, axes[0]


def save(fig, name: str) -> Path:
    OUTPUT_DIR.mkdir(exist_ok=True)
    path = OUTPUT_DIR / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_latency(rows: list[dict], name: str, model_name: str) -> Path:
    fig, (left, right) = new_figure(2)
    for cached, color, label in ((True, BLUE, "cache on"), (False, ORANGE, "cache off")):
        picked = [r for r in rows if r["cache"] == cached]
        x = [r["prompt_tokens"] for r in picked]
        if x:
            left.plot(x, [r["ttft_ms_median"] for r in picked], "o-", color=color, label=label, markersize=4)
            right.plot(x, [r["gap_ms_median"] for r in picked], "o-", color=color, label=label, markersize=4)
    left.set_title(f"{model_name}: time to first token", loc="left")
    right.set_title(f"{model_name}: time between tokens", loc="left")
    for ax in (left, right):
        ax.set_xlabel("prompt length (tokens)")
        ax.set_ylabel("ms (median)")
        ax.set_ylim(bottom=0)
        ax.legend()
    return save(fig, name)


def plot_curves(curves: dict[str, str], name: str, title: str) -> Path:
    """`curves` maps a label to a run name whose outputs/curve_<run>.csv exists."""
    fig, (left, right) = new_figure(2)
    for (label, run), color in zip(curves.items(), (BLUE, ORANGE, GREEN, PURPLE)):
        with open(OUTPUT_DIR / f"curve_{run}.csv") as handle:
            rows = list(csv.DictReader(handle))
        steps = [int(r["step"]) for r in rows]
        left.plot(steps, [float(r["val_loss"]) for r in rows], "o-", color=color, label=label, markersize=3)
        right.plot(steps, [float(r["val_bits_per_byte"]) for r in rows], "o-", color=color, label=label, markersize=3)
    left.set_title(f"{title}: validation loss", loc="left")
    left.set_ylabel("nats per token")
    right.set_title("bits per byte", loc="left")
    right.set_ylabel("bits per byte")
    for ax in (left, right):
        ax.set_xlabel("step")
        ax.legend()
    return save(fig, name)


def plot_attention(weights, tokens: list[str], name: str, title: str) -> Path:
    size = max(4.0, 0.42 * len(tokens) + 1.5)
    fig, (ax,) = new_figure(1, size, size)
    ax.imshow(weights, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(tokens)), tokens, rotation=60, ha="right")
    ax.set_yticks(range(len(tokens)), tokens)
    ax.set_xlabel("reads from")
    ax.set_ylabel("this token")
    ax.grid(False)
    ax.set_title(title, loc="left")
    return save(fig, name)
