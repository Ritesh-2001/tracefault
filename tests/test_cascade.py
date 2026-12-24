import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from simulate_cascade import paired, replay, summarize


def row(i, small, large, stable, length=10, first_changed=None):
    changed = not stable if first_changed is None else first_changed
    return {
        "id": f"t{i}",
        "domain": "x",
        "group": f"g{i}",
        "length": length,
        "small": small,
        "large": large,
        "stable": stable,
        "first_changed": changed,
        "base": 60,
        "checks": [60, 120],
        "large_seconds": 600,
    }


ROWS = [
    row(0, True, False, True, length=40),
    row(1, False, True, False, length=10),
    row(2, False, True, True, length=30),
    row(3, True, True, False, length=20, first_changed=False),
]


def test_gate_accepts_stable_answers_and_escalates_the_rest():
    correct, _, _ = replay(ROWS)
    assert correct["stability_gate"].tolist() == [1, 1, 0, 1]
    assert correct["either_right"].tolist() == [1, 1, 1, 1]


def test_controls_accept_as_many_answers_as_the_gate():
    correct, _, stable = replay(ROWS)
    assert stable.sum() == 2
    # The two shortest traces are 1 and 3.
    assert correct["length_gate"].tolist() == [0, 0, 1, 1]
    assert correct["random_gate"].tolist() == [0.5, 0.5, 0.5, 1]


def test_time_skips_the_second_check_only_after_a_change():
    _, seconds, _ = replay(ROWS)
    assert seconds["stability_gate"].tolist() == [240, 720, 240, 840]
    assert seconds["stability_gate_all_checks"].tolist() == [240, 840, 240, 840]
    assert seconds["large_only"].sum() == 2400


def test_summary_counts_and_paired_difference():
    result = summarize(ROWS)
    assert result["accepted"] == 2
    assert result["on_accepted"] == {"small": 1, "large": 1}
    assert result["on_escalated"] == {"small": 1, "large": 2}
    assert result["gate_minus"]["large_only"][0] == 0
    assert paired([1, 1, 1, 1], ROWS) == [100, 100, 100]
