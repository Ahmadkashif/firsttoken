"""Every subcommand parses, and the light ones run."""
from __future__ import annotations

import pytest

from p09_gpt import sonify
from p09_gpt.__main__ import ALL_RUNS, build_parser, main


@pytest.mark.parametrize("name, argv", ALL_RUNS, ids=[n for n, _ in ALL_RUNS])
def test_every_listed_run_parses(name, argv):
    assert build_parser().parse_args(argv).command == argv[0]


def test_memory_command(capsys):
    main(["memory"])
    assert "73,728" in capsys.readouterr().out


def test_shapes_command(capsys):
    main(["shapes", "--d-model", "64", "--heads", "2", "--layers", "1"])
    assert "(1, 2, 8, 32)" in capsys.readouterr().out


def test_ticks_land_at_the_measured_times():
    track = sonify.timing_track([0.5, 1.0])
    beep_end = sonify.RATE_HZ * sonify.BEEP_MS // 1000
    wait = track[beep_end:beep_end + sonify.RATE_HZ // 2]
    assert abs(wait).max() == 0                       # silence until the first token
    assert abs(track[beep_end + sonify.RATE_HZ // 2:][:400]).max() > 0.3
