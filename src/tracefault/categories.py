"""Frozen category names. Both AgentRx domains use one taxonomy with different spellings."""

NATIVE = {
    "Instruction/Plan Adherence Failure": "Skips a required step or adds an unnecessary action",
    "Invention of New Information": "States facts that nothing in the run supports",
    "Invalid Invocation": "Calls a tool with malformed, missing or wrongly typed arguments",
    "Misinterpretation of Tool Output": "Draws a wrong conclusion from a tool result",
    "Intent-Plan Misalignment": "Pursues a different goal from the one requested",
    "Underspecified User Intent": "The user left out information needed to proceed",
    "Intent Not Supported": "The available tools cannot do what was asked",
    "Guardrails Triggered": "Access, safety or anti-automation rules blocked the action",
    "System Failure": "Infrastructure failed, such as a timeout or unreachable endpoint",
    "Inconclusive": "The evidence does not support any other category",
}

ALIASES = {"instruction adherence failure": "Instruction/Plan Adherence Failure"}

# The study's broader labels. Loops and final-answer errors have no native AgentRx category, so
# no native label maps to them. Native categories missing here are reported as unmapped.
COARSE = {
    "Instruction/Plan Adherence Failure": "planning/query drift",
    "Intent-Plan Misalignment": "planning/query drift",
    "Invalid Invocation": "tool/retrieval error",
    "Misinterpretation of Tool Output": "tool/retrieval error",
    "System Failure": "tool/retrieval error",
}


def _key(name: str) -> str:
    return " ".join(name.lower().replace("-", " ").split())


_LOOKUP = {_key(n): n for n in NATIVE} | {_key(a): n for a, n in ALIASES.items()}


def canonical(name: str) -> str | None:
    return _LOOKUP.get(_key(name))


def coarse(name: str) -> str:
    return COARSE.get(name, "unmapped")
