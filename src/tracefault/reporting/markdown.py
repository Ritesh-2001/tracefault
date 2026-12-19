from tracefault.schemas import Report


def markdown(report: Report) -> str:
    lines = ["# Structural audit", "", "| Step | Signals |", "| ---: | --- |"]
    for row in report.evidence:
        lines.append(f"| {row.step} | {', '.join(row.flags) or '—'} |")
    return "\n".join(lines)
