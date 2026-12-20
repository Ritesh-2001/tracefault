import copy
import json
from pathlib import Path

import pytest

from tracefault.judges import prompts
from tracefault.judges.base import windows
from tracefault.loaders.agentrx import join, read_records, task_groups
from tracefault.loaders.manifest import build
from tracefault.schemas import Trajectory, Turn

FIXTURES = Path(__file__).parent / "fixtures"
TRACES = FIXTURES / "agentrx_trajectories.jsonl"
LABELS = FIXTURES / "agentrx_annotations.jsonl"


@pytest.fixture
def records():
    return read_records(TRACES), read_records(LABELS)


def reasons(traces, labels):
    return [r.reason for r in join(traces, labels, "demo").rejections]


def all_prompts(trajectory):
    rendered = [prompts.full_trace(trajectory)]
    for target, window in windows(trajectory):
        rendered += [
            prompts.local_step(trajectory, window, target, v, s)
            for v in ("base", "format", "reword")
            for s in (False, True)
        ]
        rendered.append(prompts.category(trajectory, window, target))
        rendered.append(prompts.verbal_confidence(trajectory, window, target))
    return json.dumps(rendered)


def test_join_uses_root_failure_not_first_failure(records):
    data = join(*records, "demo")
    assert not data.rejections
    fee, answer = data.gold
    # Step 3 failed and was retried successfully. The unrecovered error is step 7.
    assert (fee.number, fee.category) == (7, "Instruction/Plan Adherence Failure")
    # The final answer is the last step, and integer and string failure IDs match.
    assert answer.number == len(data.trajectories[1].steps) == 3


def test_observations_are_preserved(records):
    fee, answer = join(*records, "demo").trajectories
    assert fee.task == "Please refund my late fee."
    assert fee.constraints == "Only refund fees under $20."
    assert fee.steps[0].number == 2
    assert answer.task.startswith("How many moons")
    assert fee.steps[1].tool_calls[0].arguments == '{"account": 7'
    assert fee.steps[3].tool_calls[0].arguments == {"account": 7}
    assert answer.steps[1].role == "WebSurfer" and not answer.steps[1].tool_calls


def test_labels_never_reach_judge_inputs(records):
    traces, labels = records
    before = join(traces, labels, "demo")
    changed = copy.deepcopy(labels)
    for label in changed:
        label["failures"][-1]["failure_category"] = "Inconclusive"
        label["failures"][-1]["step_number"] = 2
        label["failure_summary"] = "Changed"
    after = join(traces, changed, "demo")
    assert [g.number for g in after.gold] == [2, 2]
    for old, new in zip(before.trajectories, after.trajectories, strict=True):
        assert old.input_hash() == new.input_hash()
        assert all_prompts(old) == all_prompts(new)
        assert "SECRET" not in all_prompts(old) + old.model_dump_json()


def test_labels_stored_inside_the_trace_record_are_ignored(records):
    traces, labels = records
    traces[0].update(labels[0])
    traces[0]["traj"][2]["step_reason"] = "SECRET_REASON"
    assert "SECRET" not in join(traces, labels, "demo").trajectories[0].model_dump_json()


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda r: r.update(root_cause_failure_id="1"), "conflicting_root_cause"),
        (lambda r: r.update(root_cause=None, root_cause_failure_id=None), "missing_root_cause"),
        (lambda r: r["failures"].pop(), "unknown_root_failure"),
        (lambda r: r["failures"][0].update(failure_id="2"), "ambiguous_root_failure"),
        (lambda r: r["failures"][1].update(step_number=99), "root_step_not_eligible"),
        (lambda r: r["failures"][1].update(step_number=7.5), "malformed_step_number"),
        (lambda r: r["failures"][1].update(step_number=True), "malformed_step_number"),
        (lambda r: r["failures"][1].pop("failure_category"), "missing_category"),
        (lambda r: r.update(failures=None), "malformed_failures"),
        (lambda r: r["failures"][1].update(step_number=1), "root_step_not_eligible"),
        (lambda r: r["failures"][1].update(failure_category="New"), "unknown_category"),
    ],
)
def test_bad_annotations_are_rejected(records, change, reason):
    traces, labels = records
    change(labels[0])
    data = join(traces, labels, "demo")
    assert [r.reason for r in data.rejections] == [reason]
    assert [t.trajectory_id for t in data.trajectories] == ["final-answer"]


def test_unmatched_and_duplicate_records(records):
    traces, labels = records
    assert reasons(traces, labels[:1]) == ["missing_annotation"]
    assert reasons(traces[:1], labels) == ["missing_trajectory"]
    assert reasons(traces + traces[:1], labels) == ["duplicate_trajectory"] * 2
    assert reasons(traces, labels + labels[:1]) == ["duplicate_annotation"]
    assert reasons(traces, labels + [{"failures": []}]) == ["missing_id"]


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda r: r.pop("trajectory_id"), "missing_id"),
        (lambda r: r.update(traj=[]), "missing_events"),
        (lambda r: r.update(traj=["text"]), "malformed_event"),
        (lambda r: r["traj"][2].update(tool_calls=[{"id": "c"}]), "malformed_tool_call"),
        (lambda r: r["traj"][0].update(index=0), "incomplete_step_numbers"),
        (lambda r: [e.update(index=1) for e in r["traj"]], "unordered_steps"),
    ],
)
def test_bad_trajectories_are_rejected(records, change, reason):
    traces, labels = records
    change(traces[0])
    assert reason in reasons(traces, labels)


def test_gaps_keep_original_numbers(records):
    traces, labels = records
    for i, event in enumerate(traces[0]["traj"]):
        event["index"] = i * 10
    labels[0]["failures"][1]["step_number"] = 60
    data = join(traces, labels, "demo")
    trajectory = data.trajectories[0]
    assert data.gold[0].number == 60
    assert trajectory.position(60) == 6
    assert trajectory.steps[trajectory.position(60) - 1].number == 60
    with pytest.raises(KeyError):
        trajectory.position(7)


def released(records):
    """Rewrite the flat retail fixture into the shape used by the released files."""
    traces, labels = records
    steps = []
    for i, event in enumerate(traces[0].pop("traj"), start=1):
        parts = [event.get("content") or ""]
        if event.get("tool_calls"):
            parts.append(json.dumps(event["tool_calls"], indent=2, sort_keys=True))
        content = "\n\n".join(p for p in parts if p)
        sub = {"sub_index": 1, "role": event["role"], "content": content}
        steps.append({"index": i, "substeps": [sub]})
    traces[0].update(trajectory_id="demo_late-fee", steps=steps)
    return traces[:1], labels[:1]


def test_released_shape_keeps_text_calls_and_ids(records):
    flat = join(*copy.deepcopy(records), "demo").trajectories[0]
    data = join(*released(records), "demo")
    trajectory = data.trajectories[0]
    assert not data.rejections
    assert trajectory.trajectory_id == data.gold[0].trajectory_id == "demo_late-fee"
    assert data.gold[0].number == 7
    assert [s.content for s in trajectory.steps] == [s.content for s in flat.steps]
    assert [s.tool_calls for s in trajectory.steps] == [s.tool_calls for s in flat.steps]


def test_text_before_embedded_calls_is_kept(records):
    traces, labels = released(records)
    sub = traces[0]["steps"][4]["substeps"][0]
    sub["content"] = "Trying again.\n\n" + sub["content"]
    step = join(traces, labels, "demo").trajectories[0].steps[3]
    assert step.content == "Trying again." and step.tool_calls[0].name == "get_fee"


@pytest.mark.parametrize("text", ["[\n  1, 2\n]", "list:\n\n[\n  oops", "[\n]"])
def test_other_arrays_stay_text(records, text):
    traces, labels = released(records)
    traces[0]["steps"][4]["substeps"][0]["content"] = text
    step = join(traces, labels, "demo").trajectories[0].steps[3]
    assert (step.content, step.tool_calls) == (text, [])


@pytest.mark.parametrize(
    ("step", "reason"),
    [
        ({"substeps": []}, "unsupported_substeps"),
        ({"substeps": [{"content": "a"}, {"content": "b"}]}, "unsupported_substeps"),
        ({"substeps": [{"role": "tool"}]}, "missing_content"),
        ({"role": "tool"}, "missing_content"),
    ],
)
def test_steps_that_would_lose_text_are_rejected(records, step, reason):
    traces, labels = released(records)
    traces[0]["steps"][3] = {"index": 4, **step}
    assert reasons(traces, labels) == [reason]


def test_repeated_tasks_share_a_group(records):
    traces, labels = records
    for record, source in ((traces, 0), (labels, 0)):
        record.append(copy.deepcopy(record[source]) | {"trajectory_id": "second-try"})
    traces[-1]["info"]["task"]["instruction"] = "  refund the late fee on ACCOUNT 7. "
    groups = join(traces, labels, "demo").groups
    assert groups["late-fee"] == groups["second-try"] != groups["final-answer"]


def test_similar_tasks_are_linked_through_a_third():
    tasks = {"a": "one two three four", "b": "three four five six", "c": "five six seven eight"}
    tasks |= {"d": "nothing shared here", "e": "", "f": ""}
    steps = [Turn(number=1, role="user")]
    groups = task_groups(
        [Trajectory(domain="x", trajectory_id=k, task=v, steps=steps) for k, v in tasks.items()]
    )
    assert groups["a"] != groups["b"]
    assert len({groups[k] for k in "def"}) == 3
    tasks["b"] = "two three four five six seven"
    groups = task_groups(
        [Trajectory(domain="x", trajectory_id=k, task=v, steps=steps) for k, v in tasks.items()]
    )
    assert groups["a"] == groups["b"] == groups["c"] == "x/a"


def test_hidden_instruction_is_kept_for_grouping_only(records):
    data = join(*records, "demo")
    secret = "Refund the late fee on account 7."
    assert data.hidden_instructions == {"late-fee": secret}
    assert secret not in all_prompts(data.trajectories[0])
    assert secret not in data.trajectories[0].model_dump_json()


def test_system_prompts_are_never_candidates(records):
    traces, labels = records
    traces[0]["traj"][3]["role"] = "system"
    trajectory = join(traces, labels, "demo").trajectories[0]
    assert trajectory.candidates == [2, 3, 5, 6, 7, 8]
    assert [target for target, _ in windows(trajectory)] == trajectory.candidates


def test_unlabelled_traces_are_kept_apart(records):
    traces, labels = records
    data = join(traces, labels[:1], "demo")
    assert [t.trajectory_id for t in data.unlabelled] == ["final-answer"]
    assert [t.trajectory_id for t in data.trajectories] == ["late-fee"]


def test_manifest_holds_no_trace_text():
    manifest = build(TRACES, LABELS, "demo", "fixture")
    assert (manifest["usable"], manifest["groups"], manifest["rejected"]) == (2, 2, {})
    assert [e["steps"] for e in manifest["entries"]] == [7, 3]
    text = json.dumps(manifest)
    assert "SECRET" not in text and "late fee" not in text and "Adherence" not in text
