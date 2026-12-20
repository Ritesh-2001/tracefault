"""Join AgentRx trajectories and annotations without leaking labels.

Field names for annotations follow the published dataset card. Trajectory shapes follow the
MIT-licensed AgentRx normalizer. Both are provisional until checked against the gated files.
"""

import hashlib
import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from tracefault.schemas import Gold, ToolCall, Trajectory, Turn

EVENT_KEYS = ("traj", "events", "messages", "trajectory", "steps")
ID_KEYS = ("trajectory_id", "task_id")
STEP_KEYS = ("step_number", "index")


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


def parse_turn(event: Any, number: int) -> Turn:
    """Copy observable fields only. Unknown event fields are ignored, never forwarded."""
    if not isinstance(event, dict):
        raise Reject("malformed_event")
    content = event.get("content")
    if content is None:
        content = event.get("message")
    calls = event.get("tool_calls") or []
    if not isinstance(calls, list):
        raise Reject("malformed_tool_call")
    name = event.get("name")
    return Turn(
        number=number,
        role=str(event.get("role") or event.get("source") or "unknown"),
        name=name if isinstance(name, str) else None,
        content=as_text(content),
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


def find_task(record: dict[str, Any], events: list[Any]) -> str:
    """Read the request from known paths only, since metadata can hold reference answers."""
    info = record.get("info")
    nested = info.get("task") if isinstance(info, dict) else None
    for value in (
        record.get("instruction"),
        record.get("task"),
        nested.get("instruction") if isinstance(nested, dict) else None,
    ):
        if isinstance(value, str) and value.strip():
            return value.strip()
    for event in events:
        role = str(event.get("role") or event.get("source") or "").lower()
        if role in ("human", "user"):
            return as_text(event.get("content") or event.get("message")).strip()
    return ""


def parse_trajectory(record: dict[str, Any], domain: str) -> Trajectory:
    identifier = record_id(record)
    if identifier is None:
        raise Reject("missing_id")
    events = next((record[k] for k in EVENT_KEYS if isinstance(record.get(k), list)), None)
    if not events:
        raise Reject("missing_events")
    numbers = step_numbers(events)
    if numbers != sorted(set(numbers)):
        raise Reject("unordered_steps")
    steps = [parse_turn(e, n) for e, n in zip(events, numbers)]
    return Trajectory(
        domain=domain, trajectory_id=identifier, task=find_task(record, events), steps=steps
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
    if number not in {s.number for s in trajectory.steps}:
        raise Reject("root_step_not_in_trace")
    category = matches[0].get("failure_category")
    if not isinstance(category, str) or not category.strip():
        raise Reject("missing_category")
    return Gold(
        domain=trajectory.domain,
        trajectory_id=trajectory.trajectory_id,
        number=number,
        category=category.strip(),
    )


def task_group(trajectory: Trajectory) -> str:
    """Give identical task text one group, so repeated attempts share a fold."""
    task = " ".join(trajectory.task.lower().split())
    basis = task or f"id:{trajectory.trajectory_id}"
    return hashlib.sha256(f"{trajectory.domain}\0{basis}".encode()).hexdigest()[:16]


def join(
    trajectories: Iterable[dict[str, Any]],
    annotations: Iterable[dict[str, Any]],
    domain: str,
) -> Dataset:
    """Keep records with one trajectory and one usable label. Report every other record."""
    traces, labels = list(trajectories), list(annotations)
    trace_ids = Counter(record_id(r) for r in traces)
    label_ids = Counter(record_id(r) for r in labels)
    by_id = {record_id(r): r for r in labels}
    result = Dataset(trajectories=[], gold=[], groups={}, rejections=[])

    def reject(identifier, source, reason):
        result.rejections.append(
            Rejection(domain=domain, trajectory_id=identifier, source=source, reason=reason)
        )

    for record in traces:
        identifier = record_id(record)
        source = "trajectory"
        try:
            if identifier is not None and trace_ids[identifier] > 1:
                raise Reject("duplicate_trajectory")
            trajectory = parse_trajectory(record, domain)
            source = "annotation"
            if label_ids[identifier] != 1:
                raise Reject(
                    "duplicate_annotation" if label_ids[identifier] else "missing_annotation"
                )
            gold = parse_gold(by_id[identifier], trajectory)
        except Reject as exc:
            reject(identifier, source, str(exc))
        except ValidationError:
            reject(identifier, source, "invalid_schema")
        else:
            result.trajectories.append(trajectory)
            result.gold.append(gold)
            result.groups[identifier] = task_group(trajectory)
    for record in labels:
        identifier = record_id(record)
        if identifier is None:
            reject(None, "annotation", "missing_id")
        elif identifier not in trace_ids:
            reject(identifier, "annotation", "missing_trajectory")
    return result
