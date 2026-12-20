"""Opt-in checks against one cached model. Run with TRACEFAULT_METAL=4B."""

import os
import tomllib
from pathlib import Path

import pytest

SIZE = os.environ.get("TRACEFAULT_METAL")
pytestmark = [
    pytest.mark.metal,
    pytest.mark.skipif(not SIZE, reason="Set TRACEFAULT_METAL to a model size"),
]
ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def runtime():
    os.environ["HF_HUB_OFFLINE"] = "1"
    from huggingface_hub import snapshot_download

    from tracefault.judges.mlx import MLXRuntime

    study = tomllib.loads((ROOT / "experiments/configs/study.toml").read_text())
    spec = study["models"][SIZE]
    path = snapshot_download(
        spec["id"],
        revision=spec["revision"],
        local_files_only=True,
        allow_patterns=study["inference"]["allow_patterns"],
    )
    return MLXRuntime(Path(path))


def test_every_control_token_is_escaped(runtime):
    from tracefault.judges.prompts import quote

    for text in runtime.tokenizer.get_added_vocab():
        assert runtime.control_ids.intersection(runtime.encode(text))
        assert not runtime.control_ids.intersection(runtime.encode(quote(text))), text


def test_logits_match_native_head(runtime):
    mx = runtime.mx
    ids = runtime.encode(runtime.render([{"role": "user", "content": "Reply A or B. " * 800}]))
    assert len(ids) > 2048  # Covers more than one prefill chunk.
    tokens = [runtime.encode(c)[0] for c in "AB"]
    ours, _ = runtime.logits(ids, tokens)
    native = runtime.model(mx.array([ids]))[0, -1, mx.array(tokens)].astype(mx.float32)
    assert ours == pytest.approx(native.tolist(), abs=0.5)


def test_judge_runs_on_fixtures(runtime):
    from tracefault.judges.base import windows
    from tracefault.judges.mlx import LocalJudge
    from tracefault.loaders.agentrx import join, read_records

    fixtures = Path(__file__).parent / "fixtures"
    data = join(
        read_records(fixtures / "agentrx_trajectories.jsonl"),
        read_records(fixtures / "agentrx_annotations.jsonl"),
        "demo",
    )
    judge = LocalJudge(runtime)
    for trajectory in data.trajectories:
        # Checks the contract, not whether the answer is right.
        assert judge.select(trajectory).number in {s.number for s in trajectory.steps}
        for target, window in windows(trajectory):
            for swap in (False, True):
                judge.score(trajectory, window, target, swap_labels=swap)
