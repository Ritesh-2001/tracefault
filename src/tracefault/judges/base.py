from collections.abc import Iterator
from typing import Protocol

from tracefault.schemas import (
    Category,
    JudgeError,
    LabelLogits,
    Selection,
    Step,
    Trace,
    Trajectory,
    Turn,
)

from .prompts import Variant


class FullTraceJudge(Protocol):
    """Arms B and D."""

    def select(
        self, trajectory: Trajectory, variant: Variant = "base"
    ) -> Selection | JudgeError:
        """Choose one critical step by its original number."""
        ...


class StepJudge(Protocol):
    """Arms C1 to C3."""

    def score(
        self,
        trajectory: Trajectory,
        window: tuple[Turn, ...],
        target: int,
        variant: Variant = "base",
        swap_labels: bool = False,
    ) -> LabelLogits | JudgeError:
        """Return the valid and invalid logits for the original target step number."""
        ...


class CategoryJudge(Protocol):
    """Separate pass that names the failure at an already selected step."""

    def classify(
        self, trajectory: Trajectory, window: tuple[Turn, ...], target: int
    ) -> Category | JudgeError: ...


def windows(
    trace: Trace | Trajectory,
) -> Iterator[tuple[int, tuple[Step, ...] | tuple[Turn, ...]]]:
    """Preserve original numbers, clipping windows at the trace boundaries."""
    candidates = trace.candidates if isinstance(trace, Trajectory) else None
    for i, step in enumerate(trace.steps):
        if candidates is not None and step.number not in candidates:
            continue
        yield step.number, tuple(trace.steps[max(0, i - 1) : i + 2])
