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


class FullTraceJudge(Protocol):
    """Arms B and D."""

    def select(self, trajectory: Trajectory) -> Selection | JudgeError:
        """Choose one critical step by its original number."""
        ...


class StepJudge(Protocol):
    """Arms C1 to C3."""

    def score(
        self,
        trajectory: Trajectory,
        window: tuple[Turn, ...],
        target: int,
        swap_labels: bool = False,
    ) -> LabelLogits | JudgeError:
        """Return the valid and invalid logits for the original target step number."""
        ...


class CategoryJudge(Protocol):
    """Separate pass that names the failure at an already selected step."""

    def classify(
        self, trajectory: Trajectory, number: int, categories: tuple[str, ...]
    ) -> Category | JudgeError: ...


def windows(
    trace: Trace | Trajectory,
) -> Iterator[tuple[int, tuple[Step, ...] | tuple[Turn, ...]]]:
    """Preserve original numbers, clipping windows at the trace boundaries."""
    for i, step in enumerate(trace.steps):
        yield step.number, tuple(trace.steps[max(0, i - 1) : i + 2])
