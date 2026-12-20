import tomllib
from dataclasses import replace
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from tracefault.calibration.sigmoid import Sigmoid, fit_sigmoid
from tracefault.scoring import ranking
from tracefault.scoring.ranking import (
    Example,
    Settings,
    choose,
    cross_fit,
    fit,
    softmax,
)


def examples(n=40, signal=2.0, seed=0):
    """Invented traces where the first feature marks the gold step and the second is noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        length = int(rng.integers(5, 15))
        gold = int(rng.integers(length))
        x = rng.normal(size=(length, 2))
        x[gold, 0] += signal
        numbers = tuple(range(2, length + 2))
        rows.append(Example(f"t{i}", f"g{i // 2}", (i // 2) % 5, numbers, x, gold))
    return rows


def test_settings_match_the_frozen_protocol():
    path = Path(__file__).parents[1] / "experiments/configs/study.toml"
    study = tomllib.loads(path.read_text())
    s = Settings()
    assert list(s.l2_grid) == study["ranking"]["l2_grid"]
    assert s.position_bins == study["ranking"]["position_bins"]
    assert s.position_smoothing == study["ranking"]["position_smoothing"]
    assert s.calibration_penalty == study["calibration"]["penalty"]


def test_ties_take_the_earliest_step():
    assert choose(np.array([1.0, 3.0, 3.0])) == (1, True)
    assert choose(np.array([1.0, 3.0, 2.0])) == (1, False)
    with pytest.raises(ValueError):
        choose(np.array([1.0, np.nan]))


def test_softmax_handles_extreme_scores():
    assert softmax(np.array([-1e4, 1e4])).tolist() == [0, 1]
    assert softmax(np.array([5.0, 5.0])).tolist() == [0.5, 0.5]


def test_fit_matches_numerical_optimum():
    data = examples(20)
    settings = Settings(use_prior=False)
    model = fit(data, 0.1, settings)

    def objective(w):
        total = 0
        for e in data:
            p = softmax((e.features - model.mean) / model.scale @ w)
            total -= np.log(p[e.gold])
        return total / len(data) + 0.05 * w @ w

    best = objective(model.weights)
    for step in np.vstack([np.eye(2), -np.eye(2)]) * 0.01:
        assert objective(model.weights + step) > best


def test_useful_feature_is_learned():
    data = examples(60, signal=4.0)
    result = cross_fit(data, Settings())
    correct = [result[e.trajectory_id].number == e.numbers[e.gold] for e in data]
    assert len(result) == 60 and np.mean(correct) > 0.7


def test_constant_feature_and_constant_offset_do_not_matter():
    data = examples(20)
    plain = cross_fit(data, Settings())
    widened = [
        replace(e, features=np.column_stack([e.features + 7, np.ones(len(e.numbers))]))
        for e in data
    ]
    shifted = cross_fit(widened, Settings())
    for key, value in plain.items():
        assert shifted[key].number == value.number
        assert shifted[key].probability == pytest.approx(value.probability, abs=1e-4)


def test_held_out_labels_never_affect_their_own_prediction():
    data = examples(30)
    before = cross_fit(data, Settings())
    changed = [
        replace(e, gold=(e.gold + 1) % len(e.numbers)) if e.fold == 2 else e for e in data
    ]
    after = cross_fit(changed, Settings())
    for e in data:
        if e.fold == 2:
            assert before[e.trajectory_id] == after[e.trajectory_id]
    assert any(before[e.trajectory_id] != after[e.trajectory_id] for e in data if e.fold != 2)


def test_held_out_features_never_affect_other_predictions_in_the_fold():
    data = examples(30)
    target, other = [e for e in data if e.fold == 2][:2]
    changed = [replace(e, features=e.features * 100) if e is other else e for e in data]
    key = target.trajectory_id
    assert cross_fit(data, Settings())[key] == cross_fit(changed, Settings())[key]


def test_training_rows_use_a_prior_without_their_own_group(monkeypatch):
    data = examples(10)
    seen = []
    original = ranking.position_prior
    monkeypatch.setattr(
        ranking,
        "position_prior",
        lambda rows, s: seen.append({e.group for e in rows}) or original(rows, s),
    )
    fit(data, 1.0, Settings())
    assert seen[0] == {e.group for e in data}
    for e, groups in zip(data, seen[1:], strict=True):
        assert groups == seen[0] - {e.group}


def test_groups_cannot_span_folds():
    data = examples(10)
    data[0] = replace(data[0], fold=4)
    with pytest.raises(ValueError, match="spans folds"):
        cross_fit(data, Settings())


def test_calibration_changes_confidence_only():
    data = examples(40)
    loose = cross_fit(data, Settings(calibration_penalty=0.1))
    tight = cross_fit(data, Settings(calibration_penalty=1000))
    strip = {k: replace(v, confidence=None) for k, v in loose.items()}
    assert strip == {k: replace(v, confidence=None) for k, v in tight.items()}
    assert any(loose[k].confidence != tight[k].confidence for k in loose)


def test_sigmoid():
    assert fit_sigmoid([(0.9, True), (0.8, True)], 1.0) is None
    assert Sigmoid(1.0, 0.0)(0.3) == pytest.approx(0.3)
    assert 0 < Sigmoid(1.0, 0.0)(0.0) < Sigmoid(1.0, 0.0)(1.0) < 1
    overconfident = [(0.95, i % 2 == 0) for i in range(200)]
    assert fit_sigmoid(overconfident, 1.0)(0.95) == pytest.approx(0.5, abs=0.05)
