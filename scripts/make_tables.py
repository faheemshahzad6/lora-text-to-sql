"""Stage 6: write the README tables from results/*.json, so the README cannot drift from the runs.

Replaces the text between the results markers in README.md. Run with --check to fail when the
README is out of date instead of rewriting it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from text2sql.metrics import mcnemar_exact

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

MAIN_TRAIN = "train_n2000.json"
MAIN_ROWS = [
    ("eval_base.json", "Qwen3-1.7B, no training"),
    ("eval_lora-n2000.json", "Qwen3-1.7B with our LoRA adapter"),
    ("eval_large-reference.json", "Qwen3-8B (4-bit), no training"),
]
CURVE = [("train_n500.json", "eval_lora-n500.json"), ("train_n2000.json", "eval_lora-n2000.json")]


def load(name: str) -> dict | None:
    path = RESULTS / name
    return json.loads(path.read_text()) if path.exists() else None


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def main_table() -> str:
    rows = []
    for eval_name, label in MAIN_ROWS:
        e = load(eval_name)
        if e is None:
            continue
        lo, hi = e["execution_accuracy_ci95"]
        s = e["single_request"]
        rows.append([
            label,
            f"**{pct(e['execution_accuracy'])}** ({pct(lo)} to {pct(hi)})",
            pct(e["valid_sql"]),
            f"{s['generation_tokens_per_s']:.0f} tokens/s",
            f"{s['peak_memory_gb']:.1f} GB",
        ])
    n = load("eval_base.json")["test_examples"]
    head = ["Model", f"Execution accuracy on {n} test questions (95% interval)", "Valid SQL",
            "Speed, one request", "Peak memory, one request"]
    return table(head, rows)


def training_table() -> str:
    t = load(MAIN_TRAIN)
    x = load("export.json")
    best_val = min(v["loss"] for v in t["valid_loss"])
    rows = [
        ["Training examples", f"{t['train_examples']:,}"],
        ["Validation examples", f"{t['valid_examples']:,}"],
        ["Epochs and optimiser steps", f"{t['epochs']:g} epoch{'s' if t['epochs'] != 1 else ''}, "
         f"{t['iterations']:,} steps of {t['config']['batch_size']} examples"],
        ["Trainable parameters", f"{t['trainable_parameters'] / 1e6:.1f} million "
         f"(LoRA rank {t['config']['lora_parameters']['rank']} on the attention projections of "
         "every layer)"],
        ["Training time, including validation checks", f"{t['train_seconds'] / 60:.1f} minutes"],
        ["Peak memory during training", f"{t['peak_memory_gb']:.1f} GB"],
        ["Validation loss, before and after", f"{t['valid_loss'][0]['loss']:.3f} to "
         f"{t['valid_loss'][-1]['loss']:.3f} (lowest {best_val:.3f})"],
        ["Adapter file", f"{t['adapter_file_mb']:.1f} MB"],
    ]
    if x:
        rows.append(["Fused model for serving", f"{x['fused_model_mb'] / 1000:.2f} GB"])
    return table(["Training run", "Measured"], rows)


def curve_table() -> str | None:
    rows = []
    for train_name, eval_name in CURVE:
        t, e = load(train_name), load(eval_name)
        if t is None or e is None:
            continue
        rows.append([f"{t['train_examples']:,}", f"{t['iterations']:,}",
                     f"{t['train_seconds'] / 60:.1f} min", pct(e["execution_accuracy"]),
                     pct(e["valid_sql"])])
    if not rows:
        return None
    base = load("eval_base.json")
    rows.insert(0, ["0 (no training)", "0", "0 min", pct(base["execution_accuracy"]),
                    pct(base["valid_sql"])])
    return table(["Training examples", "Steps", "Training time", "Execution accuracy",
                  "Valid SQL"], rows)


def correct_ids(eval_name: str) -> dict[int, bool]:
    name = eval_name.removeprefix("eval_").removesuffix(".json")
    lines = (RESULTS / "predictions" / f"{name}.jsonl").read_text().splitlines()
    return {r["id"]: r["correct"] for r in map(json.loads, lines)}


def paired_table() -> str:
    """Same questions, so compare the models question by question, not only by totals."""
    rows = []
    for (a_name, a_label), (b_name, b_label) in [(MAIN_ROWS[0], MAIN_ROWS[1]),
                                                 (MAIN_ROWS[0], MAIN_ROWS[2]),
                                                 (MAIN_ROWS[1], MAIN_ROWS[2])]:
        a, b = correct_ids(a_name), correct_ids(b_name)
        only_b = sum(b[i] and not a[i] for i in a)
        only_a = sum(a[i] and not b[i] for i in a)
        rows.append([f"{a_label} against {b_label}", str(only_a), str(only_b),
                     f"{mcnemar_exact(only_a, only_b):.4f}"])
    head = ["Pair (first against second)", "Right only for the first", "Right only for the second",
            "Exact McNemar p-value"]
    return table(head, rows)


def complexity_table() -> str:
    evals = [(label, load(name)) for name, label in MAIN_ROWS]
    evals = [(label, e) for label, e in evals if e]
    first = evals[0][1]["by_complexity"]
    kinds = sorted(first, key=lambda k: -first[k]["total"])
    rows = []
    for k in kinds:
        total = evals[0][1]["by_complexity"][k]["total"]
        rows.append([k, str(total)] + [pct(e["by_complexity"][k]["accuracy"]) for _, e in evals])
    head = ["Kind of query (dataset label)", "Questions"] + [label for label, _ in evals]
    return table(head, rows)


def render() -> str:
    n = load(MAIN_ROWS[0][0])["test_examples"]
    parts = [main_table(), "", "The same models compared question by question. A small p-value "
             f"means the difference is unlikely to be chance on these {n} questions.", "",
             paired_table(),
             "", training_table()]
    curve = curve_table()
    if curve:
        parts += ["", "Learning curve: the same recipe trained for one epoch on the first 500 and "
                  "2,000 training examples, scored on the same test questions.", "", curve]
    parts += ["", "Accuracy by kind of query. Small groups move a lot with one or two questions, "
              "so read them as a direction, not a precise number.", "", complexity_table()]
    return "\n".join(parts)


def headline() -> str:
    base, lora, large = (load(name) for name, _ in MAIN_ROWS)
    t = load(MAIN_TRAIN)
    return (
        f"On {base['test_examples']} held-out test questions, the untrained model answers "
        f"{pct(base['execution_accuracy'])} correctly and the model with our adapter answers "
        f"{pct(lora['execution_accuracy'])}, level with the untrained Qwen3-8B in 4-bit at "
        f"{pct(large['execution_accuracy'])}. The adapter trained in "
        f"{t['train_seconds'] / 60:.0f} minutes on {t['train_examples']:,} examples and is a "
        f"{t['adapter_file_mb']:.1f} MB file."
    )


def fill(text: str, name: str, body: str) -> str:
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    before, rest = text.split(start, 1)
    _, after = rest.split(end, 1)
    return f"{before}{start}\n{body}\n{end}{after}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    readme = ROOT / "README.md"
    text = readme.read_text()
    new = fill(fill(text, "results", render()), "headline", headline())
    if args.check:
        if new != text:
            sys.exit("README tables are out of date; run scripts/make_tables.py")
        return
    readme.write_text(new)
    print(render())


if __name__ == "__main__":
    main()
