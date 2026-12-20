import json
import tomllib
from pathlib import Path

import pytest

from tracefault.features.steps import NAMES, step_features
from tracefault.loaders.agentrx import join, read_records
from tracefault.schemas import ToolCall, Trajectory, Turn

ROOT = Path(__file__).parents[1]
FIXTURES = ROOT / "tests/fixtures"


def trajectory(*steps):
    return Trajectory(
        domain="x",
        trajectory_id="t",
        steps=[Turn(number=i * 2, **s) for i, s in enumerate(steps, start=1)],
    )


def call(**arguments):
    return ToolCall(name="search", arguments=arguments)


def test_names_match_the_frozen_list():
    study = tomllib.loads((ROOT / "experiments/configs/study.toml").read_text())
    assert [*NAMES, "position_prior"] == study["ranking"]["features"]
    rows = step_features(trajectory({"role": "user", "content": "hi"}))
    assert list(rows) == [2] and tuple(rows[2]) == NAMES


def test_call_signals():
    rows = step_features(
        trajectory(
            {"role": "assistant", "tool_calls": [call(q="red car", n=1)]},
            {"role": "tool", "content": "Error: no result"},
            {"role": "assistant", "tool_calls": [call(n=1, q="red car")]},
            {"role": "assistant", "tool_calls": [call(q="blue car", n=1)]},
            {"role": "assistant", "tool_calls": [ToolCall(name="search", arguments="{bad")]},
            {"role": "tool", "content": " ", "status": 1},
        )
    )
    assert rows[2]["repeated_call"] == 0 and rows[2]["call_similarity"] == 0
    assert rows[4]["error_output"] == 1 and rows[4]["call_missing"] == 1
    assert rows[6]["repeated_call"] == 1 and rows[6]["call_similarity"] == 1
    assert rows[8]["repeated_call"] == 0 and 0.5 < rows[8]["call_similarity"] < 1
    assert rows[10]["malformed_arguments"] == 1
    assert rows[12]["empty_output"] == rows[12]["output_missing"] == 1
    assert rows[12]["nonzero_status"] == 1 and rows[12]["stagnation"] == 0


def test_text_signals():
    rows = step_features(
        trajectory(
            {"role": "WebSurfer", "content": "alpha beta"},
            {"role": "human", "content": "alpha beta"},
            {"role": "WebSurfer", "content": "alpha beta gamma delta"},
        )
    )
    assert rows[2]["stagnation"] == 0
    assert rows[4]["text_similarity"] == 0 and rows[4]["stagnation"] == 1
    assert rows[6]["text_similarity"] == rows[6]["stagnation"] == 0.5
    assert rows[4]["is_user"] == 1 and rows[6]["is_tool"] == 0


def test_later_steps_never_change_earlier_features():
    steps = [{"role": "agent", "content": f"word{i % 3} text"} for i in range(6)]
    full = step_features(trajectory(*steps))
    for n in range(1, 6):
        part = step_features(trajectory(*steps[:n]))
        assert part == {k: full[k] for k in part}


def test_system_prompt_is_not_scored():
    steps = [{"role": "user", "content": "a"}, {"role": "system", "content": "b"}]
    assert list(step_features(trajectory(*steps))) == [2]


@pytest.mark.parametrize("secret", ["hidden", "label"])
def test_features_ignore_labels_and_hidden_instructions(secret):
    traces = read_records(FIXTURES / "agentrx_trajectories.jsonl")
    labels = read_records(FIXTURES / "agentrx_annotations.jsonl")
    before = [step_features(t) for t in join(traces, labels, "demo").trajectories]
    if secret == "hidden":
        traces[0]["info"]["task"]["instruction"] = "Something else entirely"
    else:
        labels[0]["failures"][1].update(step_number=2, failure_category="Inconclusive")
    after = [step_features(t) for t in join(traces, labels, "demo").trajectories]
    assert json.dumps(before) == json.dumps(after)
