"""Plan and run cached judge calls for one model."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

from tracefault.schemas import JudgeError, Trajectory

from . import prompts
from .base import windows
from .cache import ResultCache, cache_key

VARIANTS = ("base", "rerun_1", "rerun_2", "format", "reword", "swap_labels")


@dataclass(frozen=True)
class Call:
    key: str
    kind: str
    variant: str
    trajectory: Trajectory
    target: int | None = None
    window: tuple = ()

    @property
    def prompt_variant(self) -> prompts.Variant:
        return self.variant if self.variant in ("format", "reword") else "base"


def plan(
    trajectories: Iterable[Trajectory],
    kind: str,
    variant: str,
    identity: dict[str, Any],
) -> Iterator[Call]:
    """List every call. Reruns have their own keys, so they never reuse a base result."""
    if kind not in ("full_trace", "local_step") or variant not in VARIANTS:
        raise ValueError("Unknown judgment or variant")
    if variant == "swap_labels" and kind != "local_step":
        raise ValueError("Only binary judgments have labels to swap")
    wording = variant if variant in ("format", "reword") else "base"
    for trajectory in trajectories:
        steps = windows(trajectory) if kind == "local_step" else [(None, ())]
        for target, window in steps:
            key = cache_key(
                identity=identity,
                input_hash=trajectory.input_hash(),
                kind=kind,
                variant=variant,
                prompt=prompts.prompt_hash(kind, wording),
                target=target,
                window=[s.number for s in window],
            )
            yield Call(key, kind, variant, trajectory, target, window)


class Runner:
    """Run missing calls in order. The current key lets a safety stop name its trace."""

    def __init__(self, judge, cache: ResultCache, identity: dict[str, Any], attempts: int):
        self.judge, self.cache, self.identity = judge, cache, identity
        self.attempts = attempts
        self.current: str | None = None

    def stop(self, reason: str) -> None:
        if self.current and self.current not in self.cache.results:
            self.cache.abort(self.current, reason)

    def infer(self, call: Call):
        if self.cache.aborts.get(call.key, 0) >= self.attempts:
            return JudgeError(code="resource_abort", detail=f"{self.attempts} safety stops")
        if call.kind == "full_trace":
            return self.judge.select(call.trajectory, call.prompt_variant)
        return self.judge.score(
            call.trajectory,
            call.window,
            call.target,
            call.prompt_variant,
            call.variant == "swap_labels",
        )

    def run(self, calls: Iterable[Call]) -> dict[str, int]:
        counts = {"cached": 0, "ran": 0, "errors": 0}
        for call in calls:
            if call.key in self.cache.results:
                counts["cached"] += 1
                continue
            self.current = call.key
            result = self.infer(call)
            self.cache.put(
                call.key,
                domain=call.trajectory.domain,
                trajectory_id=call.trajectory.trajectory_id,
                kind=call.kind,
                variant=call.variant,
                target=call.target,
                identity=self.identity,
                ok=not isinstance(result, JudgeError),
                result=result.model_dump(),
            )
            self.current = None
            counts["ran"] += 1
            counts["errors"] += isinstance(result, JudgeError)
        return counts
