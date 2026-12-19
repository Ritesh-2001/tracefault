from pydantic import BaseModel, ConfigDict, Field, JsonValue, PositiveInt, model_validator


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


class Evidence(BaseModel):
    step: int
    flags: list[str]


class Report(BaseModel):
    trajectory_id: str
    evidence: list[Evidence]
