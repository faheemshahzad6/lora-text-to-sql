"""Stage 1: download the dataset, keep examples that run on SQLite, write fixed-seed splits.

Writes data/{train,valid,test}.jsonl (full examples), data/mlx/{train,valid}.jsonl (prompt and
completion pairs for mlx-lm) and results/data.json (counts and filter reasons).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from datasets import load_dataset

from text2sql.data import (
    DATASET_ID,
    DATASET_REVISION,
    check_row,
    dedupe_key,
    sample_splits,
    to_training_record,
    unique_by_question,
)

ROOT = Path(__file__).resolve().parent.parent


def filter_split(rows, limit: int | None) -> tuple[list, Counter]:
    kept, reasons = [], Counter()
    for i, row in enumerate(rows):
        if limit is not None and i >= limit:
            break
        ex, reason = check_row(row)
        reasons[reason] += 1
        if ex is not None:
            kept.append(ex)
    return kept, reasons


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n-train", type=int, default=8000)
    p.add_argument("--n-valid", type=int, default=300)
    p.add_argument("--n-test", type=int, default=600)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--scan-limit", type=int, default=None, help="Rows to scan per source split.")
    p.add_argument("--out", default=str(ROOT / "data"))
    p.add_argument("--results", default=str(ROOT / "results" / "data.json"))
    args = p.parse_args()

    t0 = time.perf_counter()
    ds = load_dataset(DATASET_ID, revision=DATASET_REVISION)
    train_pool, train_reasons = filter_split(ds["train"], args.scan_limit)
    test_pool, test_reasons = filter_split(ds["test"], args.scan_limit)
    splits = sample_splits(
        train_pool, test_pool, args.n_train, args.n_valid, args.n_test, args.seed
    )

    out = Path(args.out)
    for name, examples in splits.items():
        write_jsonl(out / f"{name}.jsonl", [e.to_dict() for e in examples])
    for name in ("train", "valid"):
        write_jsonl(out / "mlx" / f"{name}.jsonl", [to_training_record(e) for e in splits[name]])

    train_questions = {dedupe_key(e) for e in train_pool}
    test_unique = unique_by_question(test_pool)
    overlap = sum(dedupe_key(e) in train_questions for e in test_unique)
    summary = {
        "dataset": DATASET_ID,
        "revision": DATASET_REVISION,
        "seed": args.seed,
        "source_rows": {"train": len(ds["train"]), "test": len(ds["test"])},
        "scan_limit": args.scan_limit,
        "filter_reasons": {"train": dict(train_reasons), "test": dict(test_reasons)},
        "usable": {"train_pool": len(train_pool), "test_pool": len(test_pool)},
        "test_pool_after_dedupe": len(test_unique) - overlap,
        "test_dropped_question_in_train": overlap,
        "splits": {k: len(v) for k, v in splits.items()},
        "test_ordered_share": sum(e.ordered for e in splits["test"]) / len(splits["test"]),
        "test_complexity": dict(Counter(e.complexity for e in splits["test"])),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    Path(args.results).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
