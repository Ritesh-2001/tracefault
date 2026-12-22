from pathlib import Path

import pytest

from tracefault.judges.batch import Runner, plan, plan_steps
from tracefault.judges.cache import ResultCache, cache_key
from tracefault.judges.guard import Breach
from tracefault.loaders.agentrx import join, read_records
from tracefault.schemas import Category, JudgeError, LabelLogits, Selection

FIXTURES = Path(__file__).parent / "fixtures"
IDENTITY = {"id": "fake", "revision": "1"}


class FakeJudge:
    def __init__(self):
        self.calls = []

    def select(self, trajectory, variant="base"):
        self.calls.append((trajectory.trajectory_id, variant))
        if trajectory.trajectory_id == "final-answer":
            return JudgeError(code="invalid_json")
        return Selection(number=7)

    def score(self, trajectory, window, target, variant="base", swap_labels=False):
        self.calls.append((target, variant, swap_labels))
        return LabelLogits(valid=0, invalid=target)

    def classify(self, trajectory, window, target):
        assert target in {s.number for s in window}
        self.calls.append(("category", target))
        return Category(name="System Failure")

    def confidence(self, trajectory, window, target):
        self.calls.append(("verbal_confidence", target))
        return Selection(number=target, confidence=0.5)


@pytest.fixture
def trajectories():
    return join(
        read_records(FIXTURES / "agentrx_trajectories.jsonl"),
        read_records(FIXTURES / "agentrx_annotations.jsonl"),
        "demo",
    ).trajectories


def test_resume_runs_only_missing_calls(tmp_path, trajectories):
    calls = list(plan(trajectories, "local_step", "base", IDENTITY))
    assert len(calls) == 10
    judge = FakeJudge()
    Runner(judge, ResultCache(tmp_path / "c.jsonl"), IDENTITY, 2).run(calls[:4])
    with (tmp_path / "c.jsonl").open("a") as handle:
        handle.write('{"event": "result", "key"')  # Simulate a crash mid-write.
    cache = ResultCache(tmp_path / "c.jsonl")
    counts = Runner(judge, cache, IDENTITY, 2).run(calls)
    assert counts == {"cached": 4, "ran": 6, "errors": 0} and len(judge.calls) == 10
    assert len(ResultCache(tmp_path / "c.jsonl").results) == 10


def test_variants_have_distinct_keys_and_settings(trajectories):
    variants = ("base", "rerun_1", "rerun_2", "format", "reword", "swap_labels")
    calls = [c for v in variants for c in plan(trajectories, "local_step", v, IDENTITY)]
    assert len({c.key for c in calls}) == len(calls) == 60
    assert {c.variant: c.prompt_variant for c in calls}["rerun_1"] == "base"
    other = next(plan(trajectories, "local_step", "base", IDENTITY | {"revision": "2"}))
    assert other.key != calls[0].key
    with pytest.raises(ValueError):
        next(plan(trajectories, "full_trace", "swap_labels", IDENTITY))


def test_swap_reaches_the_judge(tmp_path, trajectories):
    judge = FakeJudge()
    calls = plan(trajectories[1:], "local_step", "swap_labels", IDENTITY)
    Runner(judge, ResultCache(tmp_path / "c"), IDENTITY, 2).run(calls)
    assert judge.calls == [(n, "base", True) for n in (1, 2, 3)]


def test_errors_are_stored_and_not_retried(tmp_path, trajectories):
    judge, cache = FakeJudge(), ResultCache(tmp_path / "c")
    calls = list(plan(trajectories, "full_trace", "base", IDENTITY))
    assert Runner(judge, cache, IDENTITY, 2).run(calls)["errors"] == 1
    assert Runner(judge, cache, IDENTITY, 2).run(calls)["cached"] == 2
    row = cache.results[calls[1].key]
    assert not row["ok"] and row["result"]["kind"] == "output"
    assert "late fee" not in (tmp_path / "c").read_text()


def test_two_safety_stops_become_a_resource_failure(tmp_path, trajectories):
    call = next(plan(trajectories, "full_trace", "base", IDENTITY))
    judge = FakeJudge()
    for _ in range(2):
        runner = Runner(judge, ResultCache(tmp_path / "c"), IDENTITY, 2)
        runner.stop("idle")  # Nothing was running, so nothing is recorded.
        runner.current = call.key
        runner.stop("swap")
    cache = ResultCache(tmp_path / "c")
    Runner(judge, cache, IDENTITY, 2).run([call])
    result = cache.results[call.key]["result"]
    assert (result["code"], result["kind"]) == ("resource_abort", "resource")
    assert judge.calls == []


def test_breach_needs_consecutive_checks():
    breach = Breach(1000, 100, 3)
    assert [breach.update(s) for s in (1200, 1200, 1000, 1200, 1200, 1200)] == [False] * 5 + [
        True
    ]


def test_cache_key_ignores_argument_order():
    assert cache_key(a=1, b=2) == cache_key(b=2, a=1) != cache_key(a=1, b=3)


def test_passes_visit_each_chosen_step_once(tmp_path, trajectories):
    first, second = trajectories
    a, b = first.candidates[:2]
    targets = {first.trajectory_id: [b, a, b], second.trajectory_id: []}
    judge, cache = FakeJudge(), ResultCache(tmp_path / "c")
    for kind in ("category", "verbal_confidence"):
        calls = list(plan_steps(trajectories, kind, targets, IDENTITY))
        assert [c.target for c in calls] == [a, b]
        Runner(judge, cache, IDENTITY, 2).run(calls)
    assert judge.calls == [(k, n) for k in ("category", "verbal_confidence") for n in (a, b)]
    assert len(cache.results) == 4
    with pytest.raises(ValueError, match="not a candidate"):
        list(plan_steps(trajectories, "category", {first.trajectory_id: [999]}, IDENTITY))
    with pytest.raises(ValueError, match="Unknown pass"):
        list(plan_steps(trajectories, "local_step", targets, IDENTITY))
