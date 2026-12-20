"""Join AgentRx trajectories and annotations without leaking labels.

Checked against dataset revision 88e871f, where each step holds one substep. Flat event lists, as
read by the MIT-licensed AgentRx normalizer, also load.
"""

import json
import re
from collections import Counter
from collections.abc import Iterable
from itertools import combinations
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from tracefault.categories import canonical
from tracefault.schemas import Gold, ToolCall, Trajectory, Turn

EVENT_KEYS = ("traj", "events", "messages", "trajectory", "steps")
ID_KEYS = ("trajectory_id", "task_id")
STEP_KEYS = ("step_number", "index")
SIMILAR_TASKS = 0.35  # Jaccard overlap of task words, chosen from task text alone.


class Reject(ValueError):
    """A record that cannot be used, with a stable reason code."""


class Rejection(BaseModel):
    domain: str
    trajectory_id: str | None
    source: str
    reason: str


class Dataset(BaseModel):
    trajectories: list[Trajectory]
    gold: list[Gold]
    groups: dict[str, str]
    rejections: list[Rejection]
    unlabelled: list[Trajectory] = []
    hidden_instructions: dict[str, str] = {}
    """Simulated-user instructions the agent never saw. For grouping, never for judges."""


def read_records(path: Path) -> list[dict[str, Any]]:
    """Read a JSON array or JSON Lines file."""
    text = path.read_text(encoding="utf-8-sig")
    if text.lstrip().startswith("["):
        records = json.loads(text)
    else:
        records = [json.loads(line) for line in text.split("\n") if line.strip()]
    if not all(isinstance(r, dict) for r in records):
        raise ValueError("Expected JSON objects")
    return records


def record_id(record: dict[str, Any]) -> str | None:
    for key in ID_KEYS:
        value = record.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return None


def join_key(record: dict[str, Any], domain: str) -> str | None:
    """Retail traces are named tau_retail_2 where their annotations say 2."""
    identifier = record_id(record)
    return None if identifier is None else identifier.removeprefix(f"{domain}_")


def as_text(value: Any) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def as_int(value: Any) -> int | None:
    """Accept integers and digit strings. Booleans and floats are not step numbers."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().isdecimal():
        return int(value)
    return None


def parse_call(raw: Any) -> ToolCall:
    call = raw.get("function", raw) if isinstance(raw, dict) else None
    if not isinstance(call, dict) or not isinstance(call.get("name"), str):
        raise Reject("malformed_tool_call")
    arguments = call.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            pass  # A malformed call is evidence. Keep exactly what the agent wrote.
    return ToolCall(name=call["name"], arguments=arguments)


def unwrap(event: Any) -> dict[str, Any]:
    """Return the single message inside a step, refusing shapes that would lose text."""
    if not isinstance(event, dict):
        raise Reject("malformed_event")
    if "substeps" in event:
        substeps = event["substeps"]
        if not isinstance(substeps, list) or len(substeps) != 1:
            raise Reject("unsupported_substeps")
        event = substeps[0]
        if not isinstance(event, dict):
            raise Reject("malformed_event")
    if not any(key in event for key in ("content", "message", "tool_calls")):
        raise Reject("missing_content")
    return event


def split_calls(content: str) -> tuple[str, list[Any]]:
    """Recover calls that AgentRx appended to assistant text as an indented JSON array."""
    start = 0 if content.startswith("[\n") else content.rfind("\n\n[\n")
    if start < 0:
        return content, []
    try:
        calls = json.loads(content[start:])
    except json.JSONDecodeError:
        return content, []
    if not calls or not all(
        isinstance(c, dict) and isinstance(c.get("function"), dict) for c in calls
    ):
        return content, []
    return content[:start], calls


def parse_turn(event: dict[str, Any], number: int) -> Turn:
    """Copy observable fields only. Unknown event fields are ignored, never forwarded."""
    content = event.get("content")
    if content is None:
        content = event.get("message")
    calls = event.get("tool_calls") or []
    if not isinstance(calls, list):
        raise Reject("malformed_tool_call")
    role = str(event.get("role") or event.get("source") or "unknown")
    text = as_text(content)
    if role == "assistant" and not calls:
        text, calls = split_calls(text)
    name = event.get("name")
    return Turn(
        number=number,
        role=role,
        name=name if isinstance(name, str) else None,
        content=text,
        tool_calls=[parse_call(c) for c in calls],
    )


def step_numbers(events: list[Any]) -> list[int]:
    """Use explicit step numbers when every event has one, else AgentRx's one-based order."""
    for key in STEP_KEYS:
        present = [isinstance(e, dict) and key in e for e in events]
        if not any(present):
            continue
        numbers = [as_int(e[key]) if ok else None for e, ok in zip(events, present)]
        if any(n is None for n in numbers):
            raise Reject("incomplete_step_numbers")
        return numbers
    return list(range(1, len(events) + 1))


def first_request(steps: list[Turn]) -> str:
    """The first user message is the only task statement the agent itself received."""
    for step in steps:
        if step.role.lower() in ("human", "user"):
            return step.content.strip()
    return ""


def hidden_instruction(record: dict[str, Any], trajectory: Trajectory) -> str | None:
    """Return the dataset's instruction when it differs from what the agent was told."""
    info = record.get("info")
    nested = info.get("task") if isinstance(info, dict) else None
    for value in (
        record.get("instruction"),
        record.get("task"),
        nested.get("instruction") if isinstance(nested, dict) else None,
    ):
        if isinstance(value, str) and value.strip():
            return None if value.strip() == trajectory.task else value.strip()
    return None


def parse_trajectory(record: dict[str, Any], domain: str) -> Trajectory:
    identifier = record_id(record)
    if identifier is None:
        raise Reject("missing_id")
    events = next((record[k] for k in EVENT_KEYS if isinstance(record.get(k), list)), None)
    if not events:
        raise Reject("missing_events")
    numbers = step_numbers(events)
    events = [unwrap(e) for e in events]
    if numbers != sorted(set(numbers)):
        raise Reject("unordered_steps")
    steps = [parse_turn(e, n) for e, n in zip(events, numbers)]
    constraints = None
    if steps[0].role.lower() == "system":
        constraints = steps.pop(0).content
    return Trajectory(
        domain=domain,
        trajectory_id=identifier,
        task=first_request(steps),
        constraints=constraints,
        steps=steps,
    )


def parse_gold(record: dict[str, Any], trajectory: Trajectory) -> Gold:
    """Join the designated root failure to exactly one labeled step."""
    root = record.get("root_cause")
    claims = {
        str(v)
        for v in (
            root.get("failure_id") if isinstance(root, dict) else None,
            record.get("root_cause_failure_id"),
        )
        if v is not None and str(v).strip()
    }
    if not claims:
        raise Reject("missing_root_cause")
    if len(claims) > 1:
        raise Reject("conflicting_root_cause")
    failures = record.get("failures")
    if not isinstance(failures, list) or not all(isinstance(f, dict) for f in failures):
        raise Reject("malformed_failures")
    matches = [f for f in failures if str(f.get("failure_id")) in claims]
    if len(matches) != 1:
        raise Reject("ambiguous_root_failure" if matches else "unknown_root_failure")
    number = as_int(matches[0].get("step_number"))
    if number is None:
        raise Reject("malformed_step_number")
    if number not in trajectory.candidates:
        raise Reject("root_step_not_eligible")
    category = matches[0].get("failure_category")
    if not isinstance(category, str) or not category.strip():
        raise Reject("missing_category")
    name = canonical(category)
    if name is None:
        raise Reject("unknown_category")
    return Gold(
        domain=trajectory.domain,
        trajectory_id=trajectory.trajectory_id,
        number=number,
        category=name,
    )


def task_groups(
    trajectories: list[Trajectory], hidden: dict[str, str] | None = None
) -> dict[str, str]:
    """Link tasks in one domain with similar wording, directly or through a third task.

    Each group is named after its first trajectory. Merging unrelated tasks costs little, while
    splitting related ones would leak between training and test folds. Hidden instructions are
    used here because they describe the source task better than the first message.
    """
    texts = [(hidden or {}).get(t.trajectory_id, t.task) for t in trajectories]
    words = [set(re.findall(r"\w+", text.lower())) for text in texts]
    parent = list(range(len(trajectories)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for i, j in combinations(range(len(words)), 2):
        union = words[i] | words[j]
        if union and len(words[i] & words[j]) / len(union) >= SIMILAR_TASKS:
            first, second = sorted((root(i), root(j)))
            parent[second] = first
    return {
        t.trajectory_id: f"{t.domain}/{trajectories[root(i)].trajectory_id}"
        for i, t in enumerate(trajectories)
    }


def join(
    trajectories: Iterable[dict[str, Any]],
    annotations: Iterable[dict[str, Any]],
    domain: str,
) -> Dataset:
    """Keep records with one trajectory and one usable label. Report every other record."""
    traces, labels = list(trajectories), list(annotations)
    trace_ids = Counter(join_key(r, domain) for r in traces)
    label_ids = Counter(join_key(r, domain) for r in labels)
    by_id = {join_key(r, domain): r for r in labels}
    result = Dataset(trajectories=[], gold=[], groups={}, rejections=[])

    def reject(identifier, source, reason):
        result.rejections.append(
            Rejection(domain=domain, trajectory_id=identifier, source=source, reason=reason)
        )

    for record in traces:
        identifier, key = record_id(record), join_key(record, domain)
        source = "trajectory"
        try:
            if key is not None and trace_ids[key] > 1:
                raise Reject("duplicate_trajectory")
            trajectory = parse_trajectory(record, domain)
            if label_ids[key] == 0:
                result.unlabelled.append(trajectory)
            source = "annotation"
            if label_ids[key] != 1:
                raise Reject("duplicate_annotation" if label_ids[key] else "missing_annotation")
            gold = parse_gold(by_id[key], trajectory)
        except Reject as exc:
            reject(identifier, source, str(exc))
        except ValidationError:
            reject(identifier, source, "invalid_schema")
        else:
            result.trajectories.append(trajectory)
            result.gold.append(gold)
            if hidden := hidden_instruction(record, trajectory):
                result.hidden_instructions[identifier] = hidden
    for record in labels:
        identifier = record_id(record)
        if identifier is None:
            reject(None, "annotation", "missing_id")
        elif join_key(record, domain) not in trace_ids:
            reject(identifier, "annotation", "missing_trajectory")
    result.groups = task_groups(result.trajectories, result.hidden_instructions)
    return result
