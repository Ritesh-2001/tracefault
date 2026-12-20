"""Hashes that detect any change to the frozen protocol."""

import hashlib
import json
from pathlib import Path
from typing import Any

from tracefault.categories import ALIASES, COARSE, NATIVE
from tracefault.judges import prompts

LOCK = "experiments/configs/protocol.lock.json"
FILES = ("experiments/configs/study.toml", "experiments/configs/cohort.json")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def current(root: Path) -> dict[str, Any]:
    """Compute the parts that can be checked without a dataset or model."""
    return {
        "files": {name: digest((root / name).read_bytes()) for name in FILES},
        "prompts": {
            f"{kind}/{variant}": prompts.prompt_hash(kind, variant)
            for kind, questions in prompts.QUESTIONS.items()
            for variant in ("base", "format", "reword")
            if variant == "base" or "reword" in questions
        },
        "categories": digest(json.dumps([NATIVE, ALIASES, COARSE]).encode()),
    }


def verify(root: Path) -> None:
    """Refuse to continue when the protocol differs from its lock."""
    locked = json.loads((root / LOCK).read_text())
    now = current(root)
    changed = [key for key in now if now[key] != locked.get(key)]
    if changed:
        raise RuntimeError(f"Frozen protocol changed: {', '.join(changed)}")
