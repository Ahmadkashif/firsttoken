"""Turn measured token times into sound: a beep, the wait, then a tick per token.

What it is: a WAV writer that puts one tick at each measured arrival time, and
a wrapper around `aplay`. The model writes text, so this is not speech. It is
a sound picture of the timing.

Why it exists in a voice agent: 800 ms is a small number on a page and a long
silence on a call.
"""
from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

RATE_HZ = 16_000
BEEP_HZ, BEEP_MS = 660, 150       # marks the end of the caller's turn
TICK_HZ, TICK_MS = 1_800, 25
TAIL_MS = 300


def tone(freq_hz: float, ms: float) -> np.ndarray:
    t = np.arange(int(RATE_HZ * ms / 1000)) / RATE_HZ
    fade = np.minimum(1, np.minimum(t, t[::-1]) / 0.004)      # 4 ms fades avoid clicks
    return 0.4 * np.sin(2 * np.pi * freq_hz * t) * fade


def timing_track(arrivals_s: list[float]) -> np.ndarray:
    """The clock starts when the beep ends."""
    beep, tick = tone(BEEP_HZ, BEEP_MS), tone(TICK_HZ, TICK_MS)
    length = len(beep) + int(arrivals_s[-1] * RATE_HZ) + len(tick) + RATE_HZ * TAIL_MS // 1000
    track = np.zeros(length)
    track[:len(beep)] = beep
    for arrival in arrivals_s:
        at = len(beep) + int(arrival * RATE_HZ)
        track[at:at + len(tick)] += tick
    return np.clip(track, -1, 1)


def write_wav(path: Path, samples: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE_HZ)
        out.writeframes((samples * 32767).astype("<i2").tobytes())
    return path


def can_play() -> bool:
    return shutil.which("aplay") is not None


def play(path: Path) -> None:
    subprocess.run(["aplay", "-q", str(path)], check=False)
