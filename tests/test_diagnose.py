import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tracefault import cli
from tracefault.schemas import JudgeError, Selection, Trajectory
from tracefault.stability.checks import diagnose

EXAMPLES = Path(__file__).parents[1] / "examples"
REFUND = EXAMPLES / "wrong_refund.json"


class FakeJudge:
    def __init__(self, base=6, format=6, reword=6):
        self.replies = {"base": base, "format": format, "reword": reword}

    def select(self, trajectory, variant="base"):
        reply = self.replies[variant]
        if isinstance(reply, str):
            return JudgeError(code=reply)
        return Selection(number=reply, confidence=0.95)


@pytest.fixture
def trajectory():
    return Trajectory.model_validate_json(REFUND.read_bytes())


def test_stability_counts_changes_and_missing_checks(trajectory):
    assert diagnose(FakeJudge(), trajectory).stability == "unchanged in 2 of 2 completed checks"
    result = diagnose(FakeJudge(format=8, reword="truncated_output"), trajectory)
    assert result.stability == "unchanged in 0 of 1 completed checks, 1 missing"
    assert [(c.number, c.unchanged, c.error) for c in result.checks] == [
        (8, False, None),
        (None, None, "truncated_output"),
    ]


def test_unmeasured_without_checks_or_answer(trajectory):
    assert diagnose(FakeJudge(), trajectory, checks=False).stability == "unmeasured"
    failed = diagnose(FakeJudge(base="hardware_limit"), trajectory)
    assert failed.number is None and failed.checks == [] and failed.stability == "unmeasured"


def test_signals_come_from_the_chosen_step(trajectory):
    assert diagnose(FakeJudge(base=4), trajectory).signals == ["repeated_call"]
    assert diagnose(FakeJudge(base=3), trajectory).signals == ["error_output"]


def run(monkeypatch, judge, *args):
    monkeypatch.setattr(cli, "local_judge", lambda model, limit: judge)
    return CliRunner().invoke(cli.app, ["diagnose", *map(str, args), "--model", "unused"])


def test_command_reports_without_trace_text(monkeypatch):
    result = run(monkeypatch, FakeJudge(reword=8), REFUND)
    assert result.exit_code == 0 and "**Suspected step 6**" in result.stdout
    assert (
        "unchanged in 1 of 2" in result.stdout and "| reword | 8 | changed |" in result.stdout
    )
    assert "18% to 30%" in result.stdout and "lamp" not in result.stdout
    data = json.loads(run(monkeypatch, FakeJudge(), REFUND, "--format", "json").stdout)
    assert (data["number"], data["unchanged"], data["completed"]) == (6, 2, 2)


def test_command_accepts_simple_traces_and_reports_failures(monkeypatch):
    simple = run(monkeypatch, FakeJudge(1, 1, 1), EXAMPLES / "retry.json")
    assert simple.exit_code == 0 and "**Suspected step 1**" in simple.stdout
    failed = run(monkeypatch, FakeJudge(base="invalid_json"), REFUND)
    assert failed.exit_code == 1 and "No usable answer: `invalid_json`" in failed.stdout
    assert run(monkeypatch, FakeJudge(), "missing.json").exit_code == 2


def test_missing_model_folder_is_a_usage_error(tmp_path):
    args = ["diagnose", str(REFUND), "--model", str(tmp_path)]
    assert CliRunner().invoke(cli.app, args).exit_code == 2


def test_markdown_escapes_identifiers(monkeypatch, tmp_path):
    data = json.loads(REFUND.read_text()) | {"trajectory_id": "a`|\n# b"}
    path = tmp_path / "t.json"
    path.write_text(json.dumps(data))
    assert "# Diagnosis of `a'/ # b`" in run(monkeypatch, FakeJudge(), path).stdout
