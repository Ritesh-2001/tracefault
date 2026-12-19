from typing import Protocol

from tracefault.schemas import Step, Trace


class Judge(Protocol):
    def logits(self, window: tuple[Step, ...], target: int) -> tuple[float, float]:
        """Return (valid, invalid) logits for the original target step number."""
        ...


def windows(trace: Trace):
    """Preserve original numbers, clipping windows at the trace boundaries."""
    for i, step in enumerate(trace.steps):
        yield step.number, tuple(trace.steps[max(0, i - 1) : i + 2])
