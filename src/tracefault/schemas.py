import hashlib
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    PositiveInt,
    computed_field,
    model_validator,
)


class Step(BaseModel):
    model_config = ConfigDict(extra="forbid")
    number: PositiveInt
    tool: str = Field(min_length=1)
    arguments: dict[str, JsonValue]
    output: str
    status: int | None = None


class Trace(BaseModel):
    model_config = ConfigDict(extra="forbid")
    trajectory_id: str = Field(min_length=1)
    steps: list[Step] = Field(min_length=1)

    @model_validator(mode="after")
    def check_order(self):
        numbers = [s.number for s in self.steps]
        if numbers != sorted(set(numbers)):
            raise ValueError("Step numbers must be unique and increasing")
        return self

    def observed(self) -> "Trajectory":
        """View the simple tool-call format as a general trajectory."""
        turns = [
            Turn(
                number=s.number,
                role="tool",
                content=s.output,
                tool_calls=[ToolCall(name=s.tool, arguments=s.arguments)],
                status=s.status,
            )
            for s in self.steps
        ]
        return Trajectory(domain="local", trajectory_id=self.trajectory_id, steps=turns)


class ToolCall(BaseModel):
    """A call as logged. Arguments that are not valid JSON stay as the raw string."""

    model_config = ConfigDict(extra="forbid")
    name: str
    arguments: JsonValue = None


class Turn(BaseModel):
    """One observed step, which may be a message, a tool call or a tool result."""

    model_config = ConfigDict(extra="forbid")
    number: int = Field(ge=0)
    role: str = Field(min_length=1)
    name: str | None = None
    content: str = ""
    tool_calls: list[ToolCall] = []
    status: int | None = None


class Trajectory(BaseModel):
    """Everything a judge may see. Annotations have no field here by design."""

    model_config = ConfigDict(extra="forbid")
    domain: str = Field(min_length=1)
    trajectory_id: str = Field(min_length=1)
    task: str = ""
    constraints: str | None = None
    steps: list[Turn] = Field(min_length=1)

    @model_validator(mode="after")
    def check_order(self):
        numbers = [s.number for s in self.steps]
        if numbers != sorted(set(numbers)):
            raise ValueError("Step numbers must be unique and increasing")
        return self

    @property
    def key(self) -> tuple[str, str]:
        return self.domain, self.trajectory_id

    @property
    def candidates(self) -> list[int]:
        """Original numbers a judge may select. System prompts are never candidates."""
        return [s.number for s in self.steps if s.role.lower() != "system"]

    def position(self, number: int) -> int:
        """Map an original step number to its one-based ordered position."""
        for index, step in enumerate(self.steps, start=1):
            if step.number == number:
                return index
        raise KeyError(number)

    def input_hash(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


class Gold(BaseModel):
    """Root-cause annotation, kept apart from the trajectory and never shown to a judge."""

    model_config = ConfigDict(extra="forbid")
    domain: str
    trajectory_id: str
    number: int
    category: str = Field(min_length=1)

    @property
    def key(self) -> tuple[str, str]:
        return self.domain, self.trajectory_id


class Evidence(BaseModel):
    step: int
    flags: list[str]


class Report(BaseModel):
    trajectory_id: str
    evidence: list[Evidence]


class Usage(BaseModel):
    prompt_tokens: int
    output_tokens: int = 0
    seconds: float = 0
    peak_memory_bytes: int | None = None


class JudgeError(BaseModel):
    """An expected judge failure, recorded rather than repaired or dropped."""

    code: Literal[
        "context_exceeded",
        "hardware_limit",
        "resource_abort",
        "control_token",
        "invalid_json",
        "unknown_step",
        "unknown_category",
        "bad_confidence",
        "truncated_output",
    ]
    detail: str = ""
    usage: Usage | None = None

    @computed_field
    @property
    def kind(self) -> Literal["resource", "input", "output"]:
        """Separate what the machine could not run from what the model got wrong."""
        if self.code in ("context_exceeded", "hardware_limit", "resource_abort"):
            return "resource"
        return "input" if self.code == "control_token" else "output"


class Selection(BaseModel):
    """One critical step by original number, with optional verbal confidence in [0, 1]."""

    number: int
    confidence: float | None = None
    usage: Usage | None = None


class LabelLogits(BaseModel):
    valid: float
    invalid: float
    usage: Usage | None = None


class Category(BaseModel):
    name: str
    usage: Usage | None = None


class Prediction(BaseModel):
    """Auditable record of one full-trace verdict. Holds no trace text."""

    run_id: str
    domain: str
    trajectory_id: str
    input_hash: str
    prompt_hash: str
    judge: dict[str, JsonValue]
    number: int | None = None
    position: int | None = None
    confidence: float | None = None
    error: JudgeError | None = None
    usage: Usage | None = None
    stability: Literal["unmeasured"] = "unmeasured"
