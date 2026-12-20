import json
import tomllib
from collections import Counter
from pathlib import Path

import pytest

from tracefault.judges import mlx, prompts
from tracefault.loaders import agentrx
from tracefault.protocol import LOCK, current, verify
from tracefault.schemas import JudgeError
from tracefault.scoring.splits import assign_folds

ROOT = Path(__file__).parents[1]
STUDY = tomllib.loads((ROOT / "experiments/configs/study.toml").read_text())
COHORT = json.loads((ROOT / "experiments/configs/cohort.json").read_text())["trajectories"]


def test_protocol_matches_lock():
    verify(ROOT)


def test_changed_prompt_breaks_the_lock(monkeypatch):
    monkeypatch.setattr(prompts, "SYSTEM", "Changed")
    with pytest.raises(RuntimeError, match="prompts"):
        verify(ROOT)


def test_lock_covers_every_prompt():
    locked = json.loads((ROOT / LOCK).read_text())
    assert set(locked["prompts"]) == set(current(ROOT)["prompts"])
    assert len(locked["prompts"]) == 8 and set(locked["models"]) == {"4B", "9B", "27B"}


def test_code_agrees_with_the_frozen_settings():
    assert mlx.MAX_OUTPUT == STUDY["inference"]["max_output_tokens"]
    assert mlx.PREFILL == STUDY["inference"]["prefill_step"]
    assert agentrx.SIMILAR_TASKS == STUDY["data"]["similar_task_jaccard"]
    for code in STUDY["limits"]["resource_codes"]:
        assert JudgeError(code=code).kind == "resource"


def test_frozen_folds_keep_groups_whole_and_balanced():
    folds = {}
    for row in COHORT:
        assert folds.setdefault(row["group"], row["fold"]) == row["fold"]
    for domain in STUDY["data"]["domains"]:
        sizes = Counter(r["fold"] for r in COHORT if r["domain"] == domain)
        assert len(sizes) == STUDY["outer_folds"]
        assert max(sizes.values()) - min(sizes.values()) <= 1
    assert len(COHORT) == 73
    assert not {"gold", "number", "category", "task"} & set(COHORT[0])


def test_folds_are_deterministic_and_reject_mixed_groups():
    groups = {str(i): f"g{i // 2}" for i in range(20)}
    domains = dict.fromkeys(groups, "x")
    first = assign_folds(groups, domains, 5, 42)
    assert first == assign_folds(dict(reversed(groups.items())), domains, 5, 42)
    assert Counter(first.values()) == dict.fromkeys(range(5), 4)
    with pytest.raises(ValueError):
        assign_folds(groups, domains | {"0": "y"}, 5, 42)
