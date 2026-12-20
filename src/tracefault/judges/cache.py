"""Append-only local result store. Holds scores and short replies, never trace text."""

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from pydantic import JsonValue


def cache_key(**parts: JsonValue) -> str:
    """Hash every input that can change a result."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


class ResultCache:
    """One JSON object per line, flushed to disk so an interrupted run can resume."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.results: dict[str, dict[str, Any]] = {}
        self.aborts: dict[str, int] = {}
        if not self.path.exists():
            return
        data = self.path.read_bytes()
        complete = data[: data.rfind(b"\n") + 1]
        for line in complete.splitlines():
            self._index(json.loads(line))
        if complete != data:  # A crash can leave a partial last line.
            with self.path.open("r+b") as handle:
                handle.truncate(len(complete))

    def _index(self, row: dict[str, Any]) -> None:
        if row["event"] == "abort":
            self.aborts[row["key"]] = self.aborts.get(row["key"], 0) + 1
        elif row["key"] in self.results:
            raise ValueError(f"Duplicate result for {row['key']}")
        else:
            self.results[row["key"]] = row

    def _append(self, row: dict[str, Any]) -> None:
        self._index(row)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as handle:
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def put(self, key: str, **fields: Any) -> None:
        self._append({"event": "result", "key": key, **fields})

    def abort(self, key: str, reason: str) -> None:
        """Record a safety stop. It counts as an attempt, unlike a manual interruption."""
        self._append({"event": "abort", "key": key, "reason": reason})
