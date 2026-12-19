from enum import Enum
from pathlib import Path

import typer
from pydantic import ValidationError

from . import Trace, audit
from .reporting.markdown import markdown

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
