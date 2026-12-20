"""Test cached MLX text inference in a fresh process per model. Never fetch files."""

import argparse
import os
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = tomllib.loads((ROOT / "experiments/configs/study.toml").read_text())


def check(size: str) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("HF_HOME", str(Path.home() / "local-data/huggingface"))
    import mlx.core as mx
    from huggingface_hub import snapshot_download
    from mlx_lm import generate, load

    spec = STUDY["models"][size]
    path = Path(
        snapshot_download(
            spec["id"],
            revision=spec["revision"],
            local_files_only=True,
            allow_patterns=STUDY["inference"]["allow_patterns"],
        )
    )
    if not mx.metal.is_available():
        raise RuntimeError("Metal unavailable")
    mx.set_default_device(mx.gpu)
    print(f"{size} {path.name} {mx.default_device()}", flush=True)
    model, tokenizer = load(str(path))
    messages = [
        {"role": "user", "content": "Which is larger? A: 8 or B: 2. Reply only A or B."}
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=STUDY["inference"]["enable_thinking"],
    )
    if "</think>" not in prompt:
        raise RuntimeError("Expected the Qwen3.5 non-thinking prefix")

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    ids = encode(prompt)
    labels = []
    for letter in ("A", "B"):
        extended = encode(prompt + letter)
        if extended[:-1] != ids:
            raise RuntimeError(f"{letter} is not a single continuation token")
        labels.append(extended[-1])
    if labels[0] == labels[1]:
        raise RuntimeError("Labels have identical token IDs")

    logits = model(mx.array([ids]))[0, -1, mx.array(labels)].astype(mx.float32)
    if not mx.all(mx.isfinite(logits)).item():
        raise RuntimeError("Nonfinite label logits")
    answer = generate(model, tokenizer, prompt=ids, max_tokens=8, verbose=False).strip()
    print(f"{size} A/B logits={logits.tolist()} reply={answer!r}", flush=True)
    if answer not in ("A", "B"):
        raise RuntimeError("Expected a single A/B response")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", nargs="?", choices=list(STUDY["models"]))
    args = parser.parse_args()
    if args.size:
        check(args.size)
    else:
        for size in STUDY["models"]:
            subprocess.run([sys.executable, __file__, size], check=True)
