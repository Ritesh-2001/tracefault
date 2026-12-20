"""Native MLX judges. MLX loads lazily, from an explicit local directory only."""

import json
import math
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any, Protocol

from tracefault.schemas import (
    Category,
    JudgeError,
    LabelLogits,
    Selection,
    Trajectory,
    Turn,
    Usage,
)

from . import prompts
from .prompts import Variant

PREFILL = 2048
MAX_OUTPUT = 64


class Runtime(Protocol):
    """The small surface that needs Metal. Tests inject a fake."""

    control_ids: frozenset[int]
    context: int

    def render(self, messages: list[dict[str, str]]) -> str: ...
    def encode(self, text: str) -> list[int]: ...
    def logits(self, ids: list[int], tokens: list[int]) -> tuple[list[float], Usage]: ...
    def generate(self, ids: list[int], max_tokens: int) -> tuple[str, bool, Usage]: ...


class MLXRuntime:
    def __init__(self, path: Path):
        path = Path(path)
        if not (path / "config.json").is_file():
            raise FileNotFoundError("Expected a local model directory with config.json")
        import mlx.core as mx
        from mlx_lm import load

        if not mx.metal.is_available():
            raise RuntimeError("Metal unavailable")
        self.mx = mx
        self.model, self.tokenizer = load(str(path))
        self.control_ids = frozenset(self.tokenizer.get_added_vocab().values())
        self.text_model = self.model.language_model
        self.context = self.text_model.args.max_position_embeddings

    def info(self) -> dict[str, str]:
        return {name: version(name) for name in ("mlx", "mlx-lm", "transformers")}

    def render(self, messages):
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def logits(self, ids, tokens):
        """Next-token logits, applying the output head in float32.

        The native head returns bfloat16, whose spacing is 0.125 for values from 16 to 32. That
        would create artificial ties between steps.
        """
        from mlx_lm.models.cache import make_prompt_cache

        mx, lm = self.mx, self.text_model
        mx.reset_peak_memory()
        start = time.perf_counter()
        cache = make_prompt_cache(self.model)
        for i in range(0, len(ids), PREFILL):
            hidden = lm.model(mx.array([ids[i : i + PREFILL]]), cache)[:, -1:]
            mx.eval(hidden, [c.state for c in cache])
            mx.clear_cache()
        tied = lm.args.tie_word_embeddings
        head = lm.model.embed_tokens.as_linear if tied else lm.lm_head
        values = head(hidden.astype(mx.float32))[0, -1, mx.array(tokens)].tolist()
        return values, Usage(
            prompt_tokens=len(ids),
            seconds=time.perf_counter() - start,
            peak_memory_bytes=mx.get_peak_memory(),
        )

    def generate(self, ids, max_tokens):
        """Greedy decoding. The flag reports whether the model stopped on its own."""
        from mlx_lm import stream_generate

        mx = self.mx
        mx.reset_peak_memory()
        start = time.perf_counter()
        text, last = "", None
        for last in stream_generate(
            self.model, self.tokenizer, ids, max_tokens=max_tokens, prefill_step_size=PREFILL
        ):
            text += last.text
        return (
            text,
            last.finish_reason == "stop",
            Usage(
                prompt_tokens=len(ids),
                output_tokens=last.generation_tokens,
                seconds=time.perf_counter() - start,
                peak_memory_bytes=mx.get_peak_memory(),
            ),
        )


def parse_object(text: str) -> dict[str, Any] | None:
    """Accept exactly one JSON object. Never repair a bad reply."""
    try:
        reply: Any = json.loads(text)
    except ValueError:
        return None
    return reply if isinstance(reply, dict) else None


def percent(raw: Any) -> float | None:
    usable = type(raw) in (int, float) and math.isfinite(raw) and 0 <= raw <= 100
    return raw / 100 if usable else None


def parse_selection(text: str, allowed: set[int]) -> Selection | JudgeError:
    reply = parse_object(text)
    if reply is None:
        return JudgeError(code="invalid_json")
    number = reply.get("step")
    if type(number) is not int or number not in allowed:
        return JudgeError(code="unknown_step")
    return Selection(number=number, confidence=percent(reply.get("confidence")))


class LocalJudge:
    """Full-trace selection and per-step scoring over one loaded model."""

    def __init__(self, runtime: Runtime, max_prompt_tokens: int | None = None):
        self.runtime = runtime
        self.hardware_limit = max_prompt_tokens

    def prepare(self, messages, reserve: int) -> tuple[str, list[int]] | JudgeError:
        for message in messages:
            if self.runtime.control_ids.intersection(self.runtime.encode(message["content"])):
                return JudgeError(code="control_token")
        prompt = self.runtime.render(messages)
        ids = self.runtime.encode(prompt)
        for code, size, limit in (
            ("context_exceeded", len(ids) + reserve, self.runtime.context),
            ("hardware_limit", len(ids), self.hardware_limit),
        ):
            if limit is not None and size > limit:
                return JudgeError(
                    code=code, detail=f"{size} > {limit}", usage=Usage(prompt_tokens=len(ids))
                )
        return prompt, ids

    def ask(self, messages) -> tuple[str, Usage] | JudgeError:
        prepared = self.prepare(messages, MAX_OUTPUT)
        if isinstance(prepared, JudgeError):
            return prepared
        text, stopped, usage = self.runtime.generate(prepared[1], MAX_OUTPUT)
        return (text, usage) if stopped else JudgeError(code="truncated_output", usage=usage)

    def select(
        self, trajectory: Trajectory, variant: Variant = "base"
    ) -> Selection | JudgeError:
        reply = self.ask(prompts.full_trace(trajectory, variant))
        if isinstance(reply, JudgeError):
            return reply
        result = parse_selection(reply[0], set(trajectory.candidates))
        return result.model_copy(update={"usage": reply[1]})

    def classify(
        self, trajectory: Trajectory, window: tuple[Turn, ...], target: int
    ) -> Category | JudgeError:
        reply = self.ask(prompts.category(trajectory, window, target))
        if isinstance(reply, JudgeError):
            return reply
        text, usage = reply
        parsed = parse_object(text)
        if parsed is None:
            return JudgeError(code="invalid_json", usage=usage)
        number = parsed.get("category")
        if type(number) is not int or not 1 <= number <= len(prompts.CATEGORIES):
            return JudgeError(code="unknown_category", usage=usage)
        return Category(name=prompts.CATEGORIES[number - 1], usage=usage)

    def confidence(
        self, trajectory: Trajectory, window: tuple[Turn, ...], target: int
    ) -> Selection | JudgeError:
        """Ask for verbal confidence in a step that was already selected."""
        reply = self.ask(prompts.verbal_confidence(trajectory, window, target))
        if isinstance(reply, JudgeError):
            return reply
        text, usage = reply
        parsed = parse_object(text)
        if parsed is None:
            return JudgeError(code="invalid_json", usage=usage)
        value = percent(parsed.get("confidence"))
        if value is None:
            return JudgeError(code="bad_confidence", usage=usage)
        return Selection(number=target, confidence=value, usage=usage)

    def label_ids(self, prompt: str, ids: list[int]) -> list[int]:
        """Check that A and B each add one distinct token to this exact prompt."""
        labels = []
        for letter in ("A", "B"):
            extended = self.runtime.encode(prompt + letter)
            if len(extended) != len(ids) + 1 or extended[:-1] != ids:
                raise RuntimeError(f"{letter} is not a single continuation token")
            labels.append(extended[-1])
        if labels[0] == labels[1]:
            raise RuntimeError("Labels share a token")
        return labels

    def score(
        self,
        trajectory: Trajectory,
        window: tuple[Turn, ...],
        target: int,
        variant: Variant = "base",
        swap_labels: bool = False,
    ) -> LabelLogits | JudgeError:
        messages = prompts.local_step(trajectory, window, target, variant, swap_labels)
        prepared = self.prepare(messages, 1)
        if isinstance(prepared, JudgeError):
            return prepared
        prompt, ids = prepared
        (a, b), usage = self.runtime.logits(ids, self.label_ids(prompt, ids))
        if not (math.isfinite(a) and math.isfinite(b)):
            raise RuntimeError("Nonfinite label logits")
        valid, invalid = (b, a) if swap_labels else (a, b)
        return LabelLogits(valid=valid, invalid=invalid, usage=usage)
