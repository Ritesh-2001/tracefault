import json

from tracefault.schemas import Evidence, Report, Trace


def audit(trace: Trace) -> Report:
    """Collect observable signals without assigning blame."""
    seen = set()
    rows = []
    for step in trace.steps:
        key = (step.tool, json.dumps(step.arguments, sort_keys=True, allow_nan=False))
        flags = []
        if key in seen:
            flags.append("repeated_call")
        seen.add(key)
        if step.status not in (None, 0):
            flags.append("nonzero_status")
        if not step.output.strip():
            flags.append("empty_output")
        rows.append(Evidence(step=step.number, flags=flags))
    return Report(trajectory_id=trace.trajectory_id, evidence=rows)
