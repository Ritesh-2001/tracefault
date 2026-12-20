"""Per-step features for ranking. Each uses the step itself and earlier steps only."""

import json
import re

from tracefault.schemas import ToolCall, Trajectory

ERROR = re.compile(r"\s*(?:error|traceback|exception)\b", re.IGNORECASE)
USER_ROLES = {"human", "user"}
TOOL_ROLES = {"tool", "computerterminal"}

NAMES = (
    "repeated_call",
    "malformed_arguments",
    "empty_output",
    "error_output",
    "nonzero_status",
    "call_similarity",
    "call_missing",
    "text_similarity",
    "stagnation",
    "output_missing",
    "is_user",
    "is_tool",
)


def tokens(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"\w+", text.lower()))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    return len(a & b) / len(a | b) if a or b else 0.0


def canonical_call(call: ToolCall) -> str:
    return json.dumps([call.name, call.arguments], sort_keys=True, ensure_ascii=False)


def step_features(trajectory: Trajectory) -> dict[int, dict[str, float]]:
    """Return features by original step number, for candidate steps only."""
    candidates = set(trajectory.candidates)
    exact: set[str] = set()
    calls: list[frozenset[str]] = []
    texts: dict[str, list[frozenset[str]]] = {}
    seen: set[str] = set()
    rows = {}
    for step in trajectory.steps:
        role = step.role.lower()
        blank = not step.content.strip()
        text = tokens(step.content)
        own = [canonical_call(c) for c in step.tool_calls]
        own_tokens = [tokens(c) for c in own]
        if step.number in candidates:
            rows[step.number] = {
                "repeated_call": float(any(c in exact for c in own)),
                "malformed_arguments": float(
                    any(isinstance(c.arguments, str) for c in step.tool_calls)
                ),
                "empty_output": float(role in TOOL_ROLES and blank),
                "error_output": float(bool(ERROR.match(step.content))),
                "nonzero_status": float(step.status not in (None, 0)),
                "call_similarity": max(
                    (jaccard(a, b) for a in own_tokens for b in calls), default=0.0
                ),
                "call_missing": float(not own),
                "text_similarity": max(
                    (jaccard(text, b) for b in texts.get(role, []) if text), default=0.0
                ),
                # Share of this step's distinct words that already appeared in the run.
                "stagnation": len(text & seen) / len(text) if text else 0.0,
                "output_missing": float(blank),
                "is_user": float(role in USER_ROLES),
                "is_tool": float(role in TOOL_ROLES),
            }
        exact.update(own)
        calls += own_tokens
        if text:
            texts.setdefault(role, []).append(text)
            seen |= text
    return rows
