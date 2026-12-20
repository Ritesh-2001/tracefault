"""Stop inference before it harms the machine."""

import os
import re
import subprocess
import threading
import time
from collections.abc import Callable


def swap_mb() -> float:
    """System-wide swap in use on macOS."""
    text = subprocess.run(
        ["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, check=True
    ).stdout
    return float(re.search(r"used = ([\d.]+)M", text)[1])


class Breach:
    """Report a reason once growth stays above the limit for several checks in a row."""

    def __init__(self, baseline: float, max_growth: float, checks: int):
        self.limit, self.checks, self.high = baseline + max_growth, checks, 0

    def update(self, swap: float) -> bool:
        self.high = self.high + 1 if swap > self.limit else 0
        return self.high >= self.checks


def watch(
    breach: Breach,
    seconds: float,
    on_stop: Callable[[str], None],
    memory_gb: Callable[[], float] | None = None,
    max_memory_gb: float = float("inf"),
) -> None:
    """Start a background check that records the reason and exits with code 3."""

    def loop():
        while True:
            time.sleep(seconds)
            reason = None
            if breach.update(swap_mb()):
                reason = "sustained swap growth"
            elif memory_gb and memory_gb() > max_memory_gb:
                reason = "memory limit"
            if reason:
                try:
                    on_stop(reason)
                finally:
                    print(f"stop: {reason} during inference", flush=True)
                    os._exit(3)

    threading.Thread(target=loop, daemon=True).start()
