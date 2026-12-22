import json
import random

import pytest

pytest.importorskip("scipy")

from tracefault.judges.batch import Runner, plan
from tracefault.judges.cache import ResultCache
from tracefault.schemas import Gold, JudgeError, LabelLogits, Trajectory, Turn
from tracefault.scoring.arms import (
    average_orders,
    entropy_bits,
    learned_arms,
    perturbed_choices,
    rank_local,
    window_odds,
)
from tracefault.scoring.ranking import Settings

IDENTITY = {"id": "fake"}


class NoisyJudge:
    """Scores the step that says "slip" higher, shifted by a letter bias."""

    def __init__(self, fail=None):
        self.fail, self.rng = fail, random.Random(0)

    def score(self, trajectory, window, target, variant="base", swap_labels=False):
        if (trajectory.trajectory_id, target) == self.fail:
            return JudgeError(code="hardware_limit")
        step = next(s for s in window if s.number == target)
        value = 3.0 * ("slip" in step.content) + self.rng.gauss(0, 0.5)
        return LabelLogits(valid=0, invalid=value + (-5 if swap_labels else 5))


@pytest.fixture
def study():
    rng = random.Random(1)
    trajectories, gold, cohort = [], {}, {}
    for i in range(30):
        n, bad = rng.randrange(4, 9), None
        bad = rng.randrange(n)
        steps = [
            Turn(number=j + 2, role="agent", content=f"{'slip' if j == bad else 'ok'} {i} {j}")
            for j in range(n)
        ]
        name = f"t{i}"
        trajectories.append(Trajectory(domain="x", trajectory_id=name, steps=steps))
        gold[name] = Gold(domain="x", trajectory_id=name, number=bad + 2, category="c")
        cohort[name] = {"group": f"g{i // 2}", "fold": i // 2 % 5}
    return trajectories, gold, cohort


def collect(tmp_path, trajectories, judge, variant="base"):
    cache = ResultCache(tmp_path / f"{variant}.jsonl")
    calls = list(plan(trajectories, "local_step", variant, IDENTITY))
    Runner(judge, cache, IDENTITY, 2).run(calls)
    return window_odds(calls, cache)


def accuracy(rows, gold):
    return sum(r["number"] == gold[r["trajectory_id"]].number for r in rows) / len(rows)


def test_cache_to_predictions(tmp_path, study):
    trajectories, gold, cohort = study
    odds, failures = collect(tmp_path, trajectories, NoisyJudge())
    assert not failures and accuracy(rank_local(odds), gold) > 0.9
    plain = learned_arms(trajectories, gold, cohort, None, Settings())
    joint = learned_arms(trajectories, gold, cohort, odds, Settings())
    assert {len(v) for v in (*plain.values(), *joint.values())} == {30}
    assert accuracy(joint["C2"], gold) > accuracy(plain["A"], gold)
    # C3 is the confidence attached to C2's own choice, so it cannot pick another step.
    assert all({"number", "probability", "confidence"} <= set(r) for r in joint["C2"])


def test_predictions_do_not_depend_on_trace_order(tmp_path, study):
    trajectories, gold, cohort = study
    odds, _ = collect(tmp_path, trajectories, NoisyJudge())
    one = learned_arms(trajectories, gold, cohort, odds, Settings())["C2"]
    two = learned_arms(trajectories[::-1], gold, cohort, odds, Settings())["C2"]
    pick = {r["trajectory_id"]: r["number"] for r in one}
    assert pick == {r["trajectory_id"]: r["number"] for r in two}


def test_failed_window_fails_the_trace(tmp_path, study):
    trajectories, gold, cohort = study
    odds, failures = collect(tmp_path, trajectories, NoisyJudge(fail=("t3", 2)))
    assert failures == {"t3": "hardware_limit"} and "t3" not in odds
    rows = learned_arms(trajectories, gold, cohort, odds, Settings())["C2"]
    assert len(rows) == 29 and "t3" not in {r["trajectory_id"] for r in rows}


def test_missing_results_are_never_guessed(tmp_path, study):
    calls = plan(study[0], "local_step", "base", IDENTITY)
    with pytest.raises(LookupError):
        window_odds(calls, ResultCache(tmp_path / "empty"))


def test_averaging_orders_cancels_letter_bias(tmp_path, study):
    base, _ = collect(tmp_path, study[0], NoisyJudge())
    swapped, _ = collect(tmp_path, study[0], NoisyJudge(), "swap_labels")
    values = [v for steps in average_orders(base, swapped).values() for v in steps.values()]
    assert min(v for steps in base.values() for v in steps.values()) > 2
    assert min(values) < 0 < max(values)


def test_entropy():
    assert entropy_bits(0) == 1 and entropy_bits(5000) == entropy_bits(-5000) == 0
    assert entropy_bits(2) == pytest.approx(entropy_bits(-2)) == pytest.approx(0.527, abs=1e-3)


def test_rows_are_plain_json(tmp_path, study):
    odds, _ = collect(tmp_path, study[0], NoisyJudge())
    json.dumps([rank_local(odds), learned_arms(*study, odds, Settings())])


def test_perturbations_reuse_the_base_rankers(tmp_path, study):
    trajectories, gold, cohort = study
    base, _ = collect(tmp_path, trajectories, NoisyJudge())
    flat = {k: dict.fromkeys(v, 0.0) for k, v in base.items()}
    changed = perturbed_choices(
        trajectories, gold, cohort, base, {"rerun_1": base, "format": flat}, Settings()
    )
    pick = {k: {r["trajectory_id"]: r["number"] for r in v} for k, v in changed.items()}
    joint = learned_arms(trajectories, gold, cohort, base, Settings())["C2"]
    assert pick["rerun_1"] == {r["trajectory_id"]: r["number"] for r in joint}
    assert pick["format"] != pick["rerun_1"]
