"""Turn judge replies into auditable predictions."""

from uuid import uuid4

from pydantic import JsonValue

from tracefault.schemas import JudgeError, Prediction, Trajectory

from . import prompts
from .base import FullTraceJudge


def predict_full_trace(
    judge: FullTraceJudge,
    trajectory: Trajectory,
    spec: dict[str, JsonValue],
    run_id: str | None = None,
    variant: prompts.Variant = "base",
) -> Prediction:
    """Record the verdict or the failure. An out-of-trace step counts as an error."""
    result = judge.select(trajectory, variant)
    if not isinstance(result, JudgeError) and result.number not in set(trajectory.candidates):
        result = JudgeError(code="unknown_step", usage=result.usage)
    record = Prediction(
        run_id=run_id or uuid4().hex,
        domain=trajectory.domain,
        trajectory_id=trajectory.trajectory_id,
        input_hash=trajectory.input_hash(),
        prompt_hash=prompts.prompt_hash("full_trace", variant),
        judge=spec,
        usage=result.usage,
    )
    if isinstance(result, JudgeError):
        record.error = result
    else:
        record.number = result.number
        record.position = trajectory.position(result.number)
        record.confidence = result.confidence
    return record
