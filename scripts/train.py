"""Stage 3: train a LoRA adapter on the small model with mlx-lm's trainer.

Usage:
  uv run python scripts/train.py --train-size 8000 --name full
Writes adapters/<name>/ (adapter weights and config) and results/train_<name>.json.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
import types
from pathlib import Path

import mlx.core as mx
import numpy as np
import yaml
from mlx.utils import tree_flatten
from mlx_lm.lora import CONFIG_DEFAULTS, train_model
from mlx_lm.tuner.callbacks import TrainingCallback
from mlx_lm.tuner.datasets import load_dataset
from mlx_lm.utils import load

from text2sql.guard import start_memory_guard
from text2sql.models import SMALL

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "configs" / "lora.yaml"


class Recorder(TrainingCallback):
    def __init__(self) -> None:
        self.train: list[dict] = []
        self.valid: list[dict] = []

    def on_train_loss_report(self, info: dict) -> None:
        self.train.append({k: float(v) for k, v in info.items()})

    def on_val_loss_report(self, info: dict) -> None:
        self.valid.append({k: float(v) for k, v in info.items()})


def subset_data(src: Path, dst: Path, n: int) -> int:
    """Copy the first n training records (already shuffled with a fixed seed) and all valid ones."""
    dst.mkdir(parents=True, exist_ok=True)
    lines = (src / "train.jsonl").read_text().splitlines()[:n]
    (dst / "train.jsonl").write_text("\n".join(lines) + "\n")
    shutil.copy(src / "valid.jsonl", dst / "valid.jsonl")
    return len(lines)


def relative_paths(config_file: Path) -> None:
    """mlx-lm stores absolute paths in the adapter config; keep them relative to the repo."""
    cfg = json.loads(config_file.read_text())
    for key in ("adapter_path", "data"):
        path = Path(cfg.get(key, ""))
        if path.is_absolute() and path.is_relative_to(ROOT):
            cfg[key] = str(path.relative_to(ROOT))
    config_file.write_text(json.dumps(cfg, indent=4) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train-size", type=int, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--epochs", type=float, default=None, help="Overrides the config's epochs.")
    p.add_argument("--data", default=str(ROOT / "data" / "mlx"))
    p.add_argument("--results", default=str(ROOT / "results"))
    p.add_argument("--adapters", default=str(ROOT / "adapters"))
    args = p.parse_args()
    start_memory_guard()

    cfg = yaml.safe_load(CONFIG.read_text())
    epochs = args.epochs if args.epochs is not None else cfg.pop("epochs")
    cfg.pop("epochs", None)

    work = Path(args.adapters) / args.name
    n = subset_data(Path(args.data), work / "data", args.train_size)
    iters = max(1, math.ceil(epochs * n / cfg["batch_size"]))

    settings = dict(CONFIG_DEFAULTS)
    settings.update(cfg)
    settings.update(
        model=SMALL.repo,
        train=True,
        data=str(work / "data"),
        adapter_path=str(work),
        iters=iters,
        steps_per_eval=max(iters // 4, 1),
        save_every=iters,
    )
    ns = types.SimpleNamespace(**settings)

    mx.random.seed(ns.seed)
    np.random.seed(ns.seed)
    model, tokenizer = load(SMALL.repo, revision=SMALL.revision)
    train_set, valid_set, _ = load_dataset(ns, tokenizer)
    recorder = Recorder()
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    train_model(ns, model, train_set, valid_set, training_callback=recorder)
    train_s = time.perf_counter() - t0

    adapter_file = work / "adapters.safetensors"
    trainable = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    summary = {
        "name": args.name,
        "base_model": SMALL.repo,
        "revision": SMALL.revision,
        "train_examples": n,
        "valid_examples": len(valid_set),
        "epochs": epochs,
        "iterations": iters,
        "config": cfg,
        "trainable_parameters": int(trainable),
        "train_seconds": round(train_s, 1),
        "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 2),
        "adapter_file_mb": round(adapter_file.stat().st_size / 1e6, 2),
        "final_train_loss": recorder.train[-1]["train_loss"] if recorder.train else None,
        "valid_loss": [
            {"iteration": int(v["iteration"]), "loss": round(v["val_loss"], 4)}
            for v in recorder.valid
        ],
        "train_loss": [
            {"iteration": int(t["iteration"]), "loss": round(t["train_loss"], 4)}
            for t in recorder.train
        ],
    }
    shutil.rmtree(work / "data")
    relative_paths(work / "adapter_config.json")
    # The trainer also writes a numbered checkpoint identical to the final adapter.
    for extra in work.glob("0*_adapters.safetensors"):
        extra.unlink()
    out = Path(args.results)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"train_{args.name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "train_loss"}, indent=2))


if __name__ == "__main__":
    main()
