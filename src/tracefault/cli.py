import json
import os
from enum import Enum
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError

from . import Trace, audit
from .reporting.markdown import diagnosis_markdown, markdown
from .schemas import Trajectory

app = typer.Typer(no_args_is_help=True, add_completion=False)


class Format(str, Enum):
    json = "json"
    markdown = "markdown"


@app.callback()
def main():
    """Inspect agent traces offline."""


@app.command("audit")
def inspect_trace(path: Path, format: Format = Format.json):
    """Check one normalized JSON trajectory for structural signals."""
    try:
        report = audit(Trace.model_validate_json(path.read_bytes()))
    except (OSError, ValidationError, ValueError) as exc:
        raise typer.BadParameter("Expected a readable, valid TraceFault JSON trace") from exc
    typer.echo(
        markdown(report) if format == Format.markdown else report.model_dump_json(indent=2)
    )


def read_trajectory(path: Path) -> Trajectory:
    """Accept a general trajectory, or the simple tool-call format that audit reads."""
    try:
        data = json.loads(path.read_bytes())
        if isinstance(data, dict) and "domain" in data:
            return Trajectory.model_validate(data)
        return Trace.model_validate(data).observed()
    except (OSError, ValidationError, ValueError) as exc:
        raise typer.BadParameter("Expected a readable, valid TraceFault JSON trace") from exc


def local_judge(model: Path, max_prompt_tokens: int):
    """Load a judge from a local folder. Kept apart so tests can replace it."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    from .judges.mlx import LocalJudge, MLXRuntime

    return LocalJudge(MLXRuntime(model), max_prompt_tokens)


@app.command("diagnose")
def diagnose_trace(
    path: Path,
    model: Annotated[Path, typer.Option(help="Local MLX model folder. Never downloads.")],
    format: Format = Format.markdown,
    checks: Annotated[bool, typer.Option(help="Also test two changed prompts.")] = True,
    max_prompt_tokens: Annotated[int, typer.Option(min=1)] = 40000,
):
    """Ask a local model which step broke a failed run, and whether its answer holds up."""
    from .stability.checks import diagnose

    trajectory = read_trajectory(path)
    try:
        judge = local_judge(model, max_prompt_tokens)
    except FileNotFoundError as exc:
        raise typer.BadParameter(str(exc), param_hint="--model") from exc
    except ImportError as exc:
        raise typer.BadParameter("Install the mlx extra on Apple Silicon first") from exc
    result = diagnose(judge, trajectory, checks)
    typer.echo(
        diagnosis_markdown(result)
        if format == Format.markdown
        else result.model_dump_json(indent=2)
    )
    if result.error:
        raise typer.Exit(1)
