"""Stages 2 and 4: generate SQL for every test example and score it by execution.

Usage:
  uv run python scripts/evaluate.py --model small --name base
  uv run python scripts/evaluate.py --model small --adapter adapters/full --name lora
  uv run python scripts/evaluate.py --model large --name large-reference
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import batch_generate, load, stream_generate

from text2sql.guard import start_memory_guard
from text2sql.metrics import score_prediction, wilson_interval
from text2sql.models import MODELS
from text2sql.prompt import chat_prompt, extract_sql

ROOT = Path(__file__).resolve().parent.parent
MAX_NEW_TOKENS = 256
SPEED_SAMPLES = 20


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def measure_speed(model, tokenizer, prompts: list[list[int]]) -> dict:
    """Single-request decoding speed, the number a person waiting on one answer feels."""
    gen_tps, prompt_tps = [], []
    for tokens in prompts:
        responses = stream_generate(model, tokenizer, tokens, max_tokens=MAX_NEW_TOKENS)
        last = None
        for response in responses:
            last = response
        if last is not None and last.generation_tokens > 1:
            gen_tps.append(last.generation_tps)
            prompt_tps.append(last.prompt_tps)
    return {
        "requests": len(gen_tps),
        "generation_tokens_per_s": round(sum(gen_tps) / len(gen_tps), 1),
        "prompt_tokens_per_s": round(sum(prompt_tps) / len(prompt_tps), 1),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=sorted(MODELS), required=True)
    p.add_argument("--adapter", default=None, help="Folder with adapters.safetensors.")
    p.add_argument("--name", required=True, help="Result name, e.g. base or lora.")
    p.add_argument("--data", default=str(ROOT / "data" / "test.jsonl"))
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--results", default=str(ROOT / "results"))
    args = p.parse_args()
    start_memory_guard()

    spec = MODELS[args.model]
    examples = read_jsonl(Path(args.data))[: args.limit]

    t_load = time.perf_counter()
    model, tokenizer = load(spec.repo, revision=spec.revision, adapter_path=args.adapter)
    load_s = time.perf_counter() - t_load
    mx.reset_peak_memory()

    texts = [chat_prompt(tokenizer, e["context"], e["question"]) for e in examples]
    prompts = [tokenizer.encode(t, add_special_tokens=False) for t in texts]
    t_gen = time.perf_counter()
    replies = batch_generate(
        model,
        tokenizer,
        prompts,
        max_tokens=MAX_NEW_TOKENS,
        completion_batch_size=args.batch_size,
        prefill_batch_size=min(8, args.batch_size),
    ).texts
    gen_s = time.perf_counter() - t_gen
    batch_peak_gb = mx.get_peak_memory() / 1e9

    mx.reset_peak_memory()
    speed = measure_speed(model, tokenizer, prompts[:SPEED_SAMPLES])
    speed["peak_memory_gb"] = round(mx.get_peak_memory() / 1e9, 2)

    records, n_valid, n_correct = [], 0, 0
    by_complexity: dict[str, list[int]] = {}
    for ex, reply in zip(examples, replies, strict=True):
        sql = extract_sql(reply)
        s = score_prediction(ex["context"], ex["sql"], sql, ex["ordered"])
        n_valid += s.valid
        n_correct += s.correct
        by_complexity.setdefault(ex["complexity"], [0, 0])
        by_complexity[ex["complexity"]][0] += s.correct
        by_complexity[ex["complexity"]][1] += 1
        records.append(
            {"id": ex["id"], "reply": reply, "predicted_sql": sql, "valid": s.valid,
             "correct": s.correct, "error": s.error}
        )

    n = len(examples)
    lo, hi = wilson_interval(n_correct, n)
    summary = {
        "name": args.name,
        "model": spec.repo,
        "revision": spec.revision,
        "params": spec.params,
        "precision": spec.precision,
        "adapter": args.adapter,
        "test_examples": n,
        "execution_accuracy": round(n_correct / n, 4),
        "execution_accuracy_ci95": [round(lo, 4), round(hi, 4)],
        "valid_sql": round(n_valid / n, 4),
        "correct": n_correct,
        "by_complexity": {
            k: {"correct": c, "total": t, "accuracy": round(c / t, 4)}
            for k, (c, t) in sorted(by_complexity.items())
        },
        "decoding": "greedy",
        "max_new_tokens": MAX_NEW_TOKENS,
        "load_seconds": round(load_s, 1),
        "batch_generation_seconds": round(gen_s, 1),
        "batch_peak_memory_gb": round(batch_peak_gb, 2),
        "single_request": speed,
    }
    out = Path(args.results)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    (out / f"eval_{args.name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (out / "predictions" / f"{args.name}.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
