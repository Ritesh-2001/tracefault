"""Explicitly download pinned weights, then run the offline Metal check per size."""

import argparse
import os
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = tomllib.loads((ROOT / "experiments/configs/study.toml").read_text())
MODELS = STUDY["models"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=list(MODELS), help="Default: all three in sequence")
    parser.add_argument("--download", action="store_true", help="Fetch weights and check MLX")
    args = parser.parse_args()
    os.environ.setdefault("HF_HOME", str(Path.home() / "local-data/huggingface"))
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "180")
    print("HF_HOME", os.environ["HF_HOME"], flush=True)
    if not args.download:
        print("Preview only. Add --download to start.")
    for size in [args.size] if args.size else MODELS:
        spec = MODELS[size]
        print(spec["id"], spec["revision"], flush=True)
        if not args.download:
            continue
        from huggingface_hub import snapshot_download

        snapshot_download(
            spec["id"],
            revision=spec["revision"],
            allow_patterns=STUDY["inference"]["allow_patterns"],
            max_workers=1,
        )
        subprocess.run([sys.executable, str(ROOT / "scripts/check_mlx.py"), size], check=True)


if __name__ == "__main__":
    main()
