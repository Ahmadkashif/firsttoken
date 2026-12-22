"""The timer, and the saved benchmark report."""
from __future__ import annotations

import json
import time

import pytest
import torch

from p09_gpt import OUTPUT_DIR
from p09_gpt.bench import StreamTiming, measure_stream, prefix_reuse, speedups, sweep


def test_timer_works_on_any_stream():
    """Not tied to our model: text pieces from any client will do."""
    def fake_client():
        for piece in ("Hello", " there"):
            time.sleep(0.02)
            yield piece

    timing = measure_stream(fake_client)
    assert timing.items == ["Hello", " there"]
    assert timing.ttft_ms >= 20 and timing.gaps_ms[0] >= 20


def test_timing_arithmetic():
    timing = StreamTiming([0.5, 0.6, 0.7], [1, 2, 3])
    assert timing.ttft_ms == 500
    assert timing.tokens_per_s == pytest.approx(10)


def test_empty_stream_is_an_error():
    with pytest.raises(ValueError, match="no first token"):
        measure_stream(lambda: [])


def test_sweep_runs_on_a_tiny_model(tiny_model):
    rows = sweep(tiny_model, list(range(30)), [16, 24], 4, 1, [True, False])
    assert len(rows) == 4 and set(speedups(rows)) == {16, 24}
    assert prefix_reuse(tiny_model, list(range(20)), [1, 2], 2, 4)["same_tokens"]


@pytest.fixture(scope="module")
def report() -> dict:
    path = OUTPUT_DIR / "bench_gpt2.json"
    if not path.exists():
        pytest.skip("no saved benchmark: ./vl -m p09_gpt bench")
    return json.loads(path.read_text())


def test_report_complete(report):
    assert report["device"] == "cpu"
    for row in report["rows"]:
        assert row["ttft_ms_median"] > 0 and row["tokens_per_s_median"] > 0 and row["load_max"] >= 0


def test_speedup_grows(report):
    """Uncached work grows with length, cached work barely does."""
    gains = {int(n): g for n, g in report["speedup"].items()}
    lengths = sorted(gains)
    assert gains[lengths[-1]] > gains[lengths[len(lengths) // 2]] > gains[lengths[0]]
    assert gains[lengths[-1]] > 3


def test_saved_tokens_match_with_and_without_cache(report):
    by_key = {(r["prompt_tokens"], r["cache"]): r["tokens"] for r in report["rows"]}
    assert all(by_key[n, True] == by_key[n, False] for n, cached in by_key if cached)


@pytest.mark.xfail(not torch.cuda.is_available(), strict=True,
                   reason="The spec asks for T4 numbers. This machine has no GPU; run bench --device cuda on one.")
def test_gpu_report():
    assert (OUTPUT_DIR / "bench_gpt2_cuda.json").exists()
