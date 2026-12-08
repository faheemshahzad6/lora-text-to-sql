"""Stage 5: fuse the LoRA adapter into the base weights so the tuned model serves on its own.

Usage:
  uv run python scripts/export.py --adapter adapters/n2000 --out models/qwen3-1.7b-text2sql
Then serve it with mlx-lm's OpenAI-compatible server:
  uv run mlx_lm.server --model models/qwen3-1.7b-text2sql --port 8080
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from text2sql.models import SMALL

ROOT = Path(__file__).resolve().parent.parent


def folder_mb(path: Path) -> float:
    return round(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6, 1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", default=str(ROOT / "adapters" / "full"))
    p.add_argument("--out", default=str(ROOT / "models" / "qwen3-1.7b-text2sql"))
    p.add_argument("--results", default=str(ROOT / "results" / "export.json"))
    args = p.parse_args()

    # The base model is downloaded (or found in the cache) at the pinned revision first.
    from huggingface_hub import snapshot_download

    base = snapshot_download(SMALL.repo, revision=SMALL.revision)
    cmd = [
        sys.executable, "-m", "mlx_lm", "fuse",
        "--model", base,
        "--adapter-path", args.adapter,
        "--save-path", args.out,
    ]
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True)
    summary = {
        "base_model": SMALL.repo,
        "revision": SMALL.revision,
        "adapter": str(Path(args.adapter).resolve().relative_to(ROOT)),
        "fused_model": str(Path(args.out).resolve().relative_to(ROOT)),
        "fused_model_mb": folder_mb(Path(args.out)),
        "adapter_mb": round((Path(args.adapter) / "adapters.safetensors").stat().st_size / 1e6, 2),
        "fuse_seconds": round(time.perf_counter() - t0, 1),
    }
    Path(args.results).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
