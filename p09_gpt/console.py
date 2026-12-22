"""Printing helpers: headings, aligned tables and labelled numbers.

Why it exists: the deck copies this output word for word, so every subcommand
prints the same way, with a unit on every number.
"""
from __future__ import annotations

import os
import time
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
    """1-minute load average. It counts our own threads too, so also see OtherWork."""
    return os.getloadavg()[0]


class OtherWork:
    """How many cores OTHER programs kept busy while we ran. High values mean noisy timings."""

    def __init__(self):
        self.began, self.others = time.perf_counter(), self._others_cpu_s()

    @staticmethod
    def _others_cpu_s() -> float:
        with open("/proc/stat") as handle:
            user, nice, system, _idle, _iowait, irq, softirq = map(int, handle.readline().split()[1:8])
        ours = os.times()
        return (user + nice + system + irq + softirq) / os.sysconf("SC_CLK_TCK") - ours.user - ours.system

    def cores(self) -> float:
        return max(0.0, (self._others_cpu_s() - self.others) / (time.perf_counter() - self.began))
