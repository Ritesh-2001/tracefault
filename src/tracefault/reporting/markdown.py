from tracefault.schemas import Report
from tracefault.stability.checks import Diagnosis


def markdown(report: Report) -> str:
    lines = ["# Structural audit", "", "| Step | Signals |", "| ---: | --- |"]
    for row in report.evidence:
        lines.append(f"| {row.step} | {', '.join(row.flags) or '—'} |")
    return "\n".join(lines)


def diagnosis_markdown(result: Diagnosis) -> str:
    # Identifiers and roles come from the trace, so keep them on one line and out of table syntax.
    def safe(text: str) -> str:
        return " ".join(text.replace("|", "/").replace("`", "'").split())

    lines = [f"# Diagnosis of `{safe(result.trajectory_id)}`", ""]
    if result.number is None:
        return "\n".join([*lines, f"No usable answer: `{result.error}`. Stability unmeasured."])
    stated = result.stated_confidence
    where = f"{result.position} of {result.steps} in order"
    lines += [
        f"**Suspected step {result.number}** ({safe(result.role or '')}), {where}",
        "",
        f"- Stability: {result.stability}",
        f"- Stated confidence: {'none' if stated is None else f'{stated:.0%}'}, not calibrated",
        f"- Structural signals at this step: {', '.join(result.signals) or 'none'}",
    ]
    if result.checks:
        lines += ["", "| Check | Step | Result |", "| --- | ---: | --- |"]
        for c in result.checks:
            outcome = c.error or ("unchanged" if c.unchanged else "changed")
            lines.append(
                f"| {c.variant} | {'-' if c.number is None else c.number} | {outcome} |"
            )
    return "\n".join([*lines, "", f"> {result.caution}"])
