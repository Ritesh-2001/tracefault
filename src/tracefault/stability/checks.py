"""Ask a judge for one step, then see whether small prompt changes move its answer."""

from pydantic import BaseModel

from tracefault.features.steps import step_features
from tracefault.judges.base import FullTraceJudge
from tracefault.schemas import JudgeError, Trajectory

CHECKS = ("format", "reword")
SIGNALS = ("repeated_call", "malformed_arguments", "empty_output", "error_output")
CAUTION = (
    "Treat this as a lead to inspect, not a diagnosis. On 73 benchmark traces, full-trace judges "
    "found the exact step 18% to 30% of the time while stating about 95% confidence or more."
)


class Check(BaseModel):
    """One changed prompt. No number means the judge gave no usable answer."""

    variant: str
    number: int | None = None
    unchanged: bool | None = None
    error: str | None = None


class Diagnosis(BaseModel):
    trajectory_id: str
    number: int | None = None
    position: int | None = None
    steps: int
    role: str | None = None
    stated_confidence: float | None = None
    signals: list[str] = []
    error: str | None = None
    checks: list[Check] = []
    unchanged: int = 0
    completed: int = 0
    caution: str = CAUTION

    @property
    def stability(self) -> str:
        if not self.completed:
            return "unmeasured"
        text = f"unchanged in {self.unchanged} of {self.completed} completed checks"
        missing = len(CHECKS) - self.completed
        return text + (f", {missing} missing" if missing else "")


def diagnose(judge: FullTraceJudge, trajectory: Trajectory, checks: bool = True) -> Diagnosis:
    """Reruns are left out because greedy decoding never changed an answer in the benchmark."""
    base = judge.select(trajectory)
    result = Diagnosis(trajectory_id=trajectory.trajectory_id, steps=len(trajectory.steps))
    if isinstance(base, JudgeError):
        result.error = base.code
        return result
    step = next(s for s in trajectory.steps if s.number == base.number)
    features = step_features(trajectory)[base.number]
    result.number, result.role = base.number, step.role
    result.position = trajectory.position(base.number)
    result.stated_confidence = base.confidence
    result.signals = [name for name in SIGNALS if features[name]]
    for variant in CHECKS if checks else ():
        reply = judge.select(trajectory, variant)
        if isinstance(reply, JudgeError):
            result.checks.append(Check(variant=variant, error=reply.code))
            continue
        same = reply.number == base.number
        result.checks.append(Check(variant=variant, number=reply.number, unchanged=same))
        result.completed += 1
        result.unchanged += same
    return result
