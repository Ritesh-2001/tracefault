import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from tracefault import Trace, audit
from tracefault.cli import app
from tracefault.judges.base import windows
from tracefault.scoring import invalid_log_odds

example = Path(__file__).parents[1] / "examples/retry.json"


def test_retry():
    trace = Trace.model_validate_json(example.read_bytes())
    first, second = audit(trace).evidence
    assert first.flags == ["nonzero_status", "empty_output"]
    assert second.flags == ["repeated_call"]


def test_order():
    data = json.loads(example.read_text())
    data["steps"].reverse()
    with pytest.raises(ValidationError):
        Trace.model_validate(data)


def test_windows():
    data = json.loads(example.read_text())
    data["steps"].append(dict(data["steps"][0], number=5))
    assert [(t, [s.number for s in w]) for t, w in windows(Trace.model_validate(data))] == [
        (1, [1, 2]),
        (2, [1, 2, 5]),
        (5, [2, 5]),
    ]


def test_odds():
    assert invalid_log_odds(-1000, -998) == 2
    assert invalid_log_odds(4, 4) == 0
    with pytest.raises(ValueError):
        invalid_log_odds(float("nan"), 1)


def test_cli():
    runner = CliRunner()
    args = ["audit", str(example)]
    assert json.loads(runner.invoke(app, args).stdout)["trajectory_id"] == "synthetic-retry"
    assert "| 2 | repeated_call |" in runner.invoke(app, args + ["--format", "markdown"]).stdout
    assert runner.invoke(app, ["audit", "missing.json"]).exit_code == 2
