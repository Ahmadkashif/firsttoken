"""Printing helpers: headings, aligned tables and labelled numbers.

Why it exists: the deck copies this output word for word, so every subcommand
prints the same way, with a unit on every number.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence


def heading(text: str) -> None:
    print(f"\n== {text} ==")


def kv(label: str, value: object, unit: str = "") -> None:
    print(f"{label:<46} {cell(value)} {unit}".rstrip())


def cell(value: object) -> str:
    return f"{value:.2f}" if isinstance(value, float) else str(value)


def print_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    table = [[str(h) for h in headers]] + [[cell(v) for v in row] for row in rows]
    widths = [max(len(row[i]) for row in table) for i in range(len(headers))]
    for index, row in enumerate(table):
        parts = [c.rjust(w) if index and is_number(c) else c.ljust(w) for c, w in zip(row, widths)]
        print("  ".join(parts).rstrip())
        if index == 0:
            print("  ".join("-" * w for w in widths))


def is_number(text: str) -> bool:
    try:
        float(text.rstrip("x%"))
        return True
    except ValueError:
        return text == "-"


def short_path(path: str | Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(Path.cwd()))
    except ValueError:
        return str(path)


def load_average() -> float:
    """1-minute load average. The machine is shared, so every timing prints this beside it."""
    return os.getloadavg()[0]
