# LoRA fine-tuning for text to SQL

Built and measured by [Coreferent](https://www.coreferent.com): how much LoRA fine-tuning lifts a small model's text-to-SQL accuracy, scored by running every query. Write-up: [coreferent.com/work/lora-text-to-sql](https://www.coreferent.com/work/lora-text-to-sql). Every result we have measured: [coreferent.com/results](https://www.coreferent.com/results).

This repository fine-tunes a small open-weight language model, Qwen3-1.7B, with LoRA for one
narrow task: given a database schema with some rows and a question in English, write the SQLite
query that answers it. The check is execution accuracy: each predicted query is run against a
real SQLite database built from the schema, and it only counts as right when it returns the same
rows as the reference query.
<!-- headline:start -->
On 600 held-out test questions, the untrained model answers 65.8% correctly and the model with our adapter answers 71.2%, level with the untrained Qwen3-8B in 4-bit at 71.8%. The adapter trained in 40 minutes on 2,000 examples and is a 12.9 MB file.
<!-- headline:end -->
Everything ran on one Apple M3 Max laptop with MLX, and every
number below is read from the files in `results/`.

## Results

<!-- results:start -->
| Model | Execution accuracy on 600 test questions (95% interval) | Valid SQL | Speed, one request | Peak memory, one request |
|---|---|---|---|---|
| Qwen3-1.7B, no training | **65.8%** (62.0% to 69.5%) | 94.0% | 13 tokens/s | 3.8 GB |
| Qwen3-1.7B with our LoRA adapter | **71.2%** (67.4% to 74.7%) | 97.8% | 13 tokens/s | 4.0 GB |
| Qwen3-8B (4-bit), no training | **71.8%** (68.1% to 75.3%) | 99.0% | 26 tokens/s | 5.2 GB |

The same models compared question by question. A small p-value means the difference is unlikely to be chance on these 600 questions.

| Pair (first against second) | Right only for the first | Right only for the second | Exact McNemar p-value |
|---|---|---|---|
| Qwen3-1.7B, no training against Qwen3-1.7B with our LoRA adapter | 29 | 61 | 0.0010 |
| Qwen3-1.7B, no training against Qwen3-8B (4-bit), no training | 32 | 68 | 0.0004 |
| Qwen3-1.7B with our LoRA adapter against Qwen3-8B (4-bit), no training | 54 | 58 | 0.7770 |

| Training run | Measured |
|---|---|
| Training examples | 2,000 |
| Validation examples | 300 |
| Epochs and optimiser steps | 1 epoch, 250 steps of 8 examples |
| Trainable parameters | 3.2 million (LoRA rank 8 on the attention projections of every layer) |
| Training time, including validation checks | 39.6 minutes |
| Peak memory during training | 19.4 GB |
| Validation loss, before and after | 2.462 to 0.167 (lowest 0.163) |
| Adapter file | 12.9 MB |
| Fused model for serving | 3.45 GB |

Learning curve: the same recipe trained for one epoch on the first 500 and 2,000 training examples, scored on the same test questions.

| Training examples | Steps | Training time | Execution accuracy | Valid SQL |
|---|---|---|---|---|
| 0 (no training) | 0 | 0 min | 65.8% | 94.0% |
| 500 | 63 | 14.3 min | 68.7% | 96.5% |
| 2,000 | 250 | 39.6 min | 71.2% | 97.8% |

Accuracy by kind of query. Small groups move a lot with one or two questions, so read them as a direction, not a precise number.

| Kind of query (dataset label) | Questions | Qwen3-1.7B, no training | Qwen3-1.7B with our LoRA adapter | Qwen3-8B (4-bit), no training |
|---|---|---|---|---|
| basic SQL | 314 | 82.5% | 84.1% | 86.0% |
| aggregation | 150 | 50.0% | 56.7% | 57.3% |
| single join | 72 | 48.6% | 69.4% | 62.5% |
| subqueries | 25 | 48.0% | 48.0% | 64.0% |
| window functions | 17 | 29.4% | 35.3% | 23.5% |
| multiple_joins | 13 | 46.2% | 53.8% | 53.8% |
| set operations | 9 | 33.3% | 33.3% | 33.3% |
<!-- results:end -->

The interval after each accuracy is a 95% Wilson interval for the share of correct answers on
the test questions, so two models whose intervals overlap a lot are not clearly different on
this test set. "Valid SQL" is the share of replies that SQLite could run at all, right or
wrong. Speed is decoding speed for one request at a time with greedy decoding, averaged over
20 test questions, measured while three other jobs were sharing the same GPU. In this run the
8B model in 4-bit decoded faster than the 1.7B model in 16-bit; we did not quantise the tuned
model, and shared-GPU speeds move a lot, so this README makes no speed claim for the small
model. Peak memory for one request is what MLX reported while generating.

## Run it yourself

You need a Mac with Apple silicon and about 20 GB of free memory for training, plus
[uv](https://docs.astral.sh/uv/). The models and the dataset download from Hugging Face without
a token. The times below are what each stage took on an M3 Max with 128 GB while other jobs
shared the GPU; on an idle machine they are shorter.

```bash
uv sync

# 1. Download the dataset, keep only examples that run on SQLite, write the splits (about 15 seconds)
uv run python scripts/prepare_data.py

# 2. Score the untrained models on the 600 test questions (about 10 minutes for the small model and 16 minutes for the 8B model)
uv run python scripts/evaluate.py --model small --name base
uv run python scripts/evaluate.py --model large --name large-reference

# 3. Train the LoRA adapter on 2,000 examples for one epoch (about 40 minutes)
uv run python scripts/train.py --train-size 2000 --name n2000

# 4. Score the tuned model (about 9 minutes)
uv run python scripts/evaluate.py --model small --adapter adapters/n2000 --name lora-n2000

# Optional: the learning-curve point with 500 examples
uv run python scripts/train.py --train-size 500 --name n500
uv run python scripts/evaluate.py --model small --adapter adapters/n500 --name lora-n500

# 5. Fuse the adapter into the base weights, then serve it and send one real request
uv run python scripts/export.py --adapter adapters/n2000 --out models/qwen3-1.7b-text2sql
uv run python scripts/serve_check.py --model models/qwen3-1.7b-text2sql

# 6. Rewrite the tables in this README from results/*.json
uv run python scripts/make_tables.py

# Tests and lint
uv run pytest
uv run ruff check
```

The trained adapter from our run is committed in `adapters/n2000/` (12.9 MB), so you can
skip step 3 and score it directly with step 4.

To serve the tuned model yourself after step 5:

```bash
uv run mlx_lm.server --model models/qwen3-1.7b-text2sql --port 8080 \
  --chat-template-args '{"enable_thinking": false}'
```

and send it a question in the same shape the model was trained on:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "messages": [{"role": "user", "content": "You write SQLite queries. Given a database (its tables and sample rows) and a question, reply with one SQL query that answers the question and nothing else.\n\nDatabase:\nCREATE TABLE orders (id INT, region TEXT, amount REAL);\nINSERT INTO orders VALUES (1, '"'"'north'"'"', 120.0), (2, '"'"'south'"'"', 80.5), (3, '"'"'north'"'"', 42.0);\n\nQuestion: What is the total order amount in the north region?"}],
  "max_tokens": 256, "temperature": 0
}'
```

`scripts/serve_check.py` does the same thing with the first test question and saves the reply in
`results/serve_example.json`. In our run the served model gave the same reply as the evaluation run
for that question (a query that runs but groups by vessel instead of by route, so it counts as
wrong), which confirms the fused model behaves like the adapter. For the small example above it
replied `SELECT SUM(amount) FROM orders WHERE region = 'north';`.

## How it works

**The data.** We start from Gretel's `synthetic_text_to_sql`, which has 100,000 training and
5,851 test rows. Each row has a question, a reference query and a `sql_context` that holds the
`CREATE TABLE` statements and `INSERT` rows. The dataset was not written for SQLite, so many
reference queries use MySQL or PostgreSQL functions. We build a fresh in-memory SQLite database
for every row and keep a row only when its reference is a read query that runs and returns a
result that is not empty and not all nulls. That left 53,730 of the 100,000 training rows and
3,185 of the 5,851 test rows (the counts and the reason for each dropped row are in
`results/data.json`). An empty or all-null reference would let a wrong query score by accident,
which is why those rows go too.

**The splits.** The test questions come from the dataset's own test file, not from the training
file, and any test question whose text also appears in the training pool is removed (one was).
With a fixed seed of 42 we draw 8,000 training, 300 validation and 600 test examples. The runs
in this README train on the first 500 and the first 2,000 of the 8,000 shuffled training
examples, for one epoch each. Training never sees the test file. The validation examples are only used to report the loss
during training; we did not tune any setting on them.

**One prompt for every model.** All three models get the same instruction, the full schema with
its rows, and the question, in the model's own chat format with Qwen3's thinking mode switched
off. Decoding is greedy, so a run gives the same answers every time. We take the first SQL
statement out of the reply, ignoring code fences and any explanation, and score that.

**The check.** A prediction is right when it returns the same rows as the reference on the
same database. Numbers are compared after rounding to 4 decimal places, and an integer equals
the same float. Row order only matters when the reference query ends with `ORDER BY`;
otherwise the rows are compared as a multiset. Column order and the number of columns must
match. A query that runs longer than 5 seconds is stopped and counts as invalid. This is
stricter than asking whether the text looks right, and it does not reward a query that is
written differently but means the same thing any less.

**The training.** LoRA leaves the 1.7 billion base weights frozen and trains two small matrices
of rank 8 beside the query, key, value and output projections of every attention layer: 3.2
million trainable parameters, about 0.19% of the model. The loss is computed on the SQL answer
only, not on the prompt. We used mlx-lm's own trainer (`mlx_lm.lora`'s `train_model`) with Adam,
a learning rate of 1e-5, batches of 8 and mlx-lm's default LoRA scale of 20. We kept the
adapter to the attention projections so the file stays small enough to commit; a short trial
run that adapted every linear layer at rank 16 made a 70 MB file, and we did not compare the
two settings on accuracy.

**Why Qwen3-1.7B.** It is Apache-2.0, small enough to train in about 20 GB, and has a direct
8-billion-parameter sibling in the same family, so the reference row compares size and training
and not two different model families. We first tried the newer Qwen3.5-2B. Its linear-attention
layers run through a step-by-step fallback in mlx-lm 0.32 during training, which used about 100
GB of memory for a batch of 8, so we went back to Qwen3-1.7B.

## What this does not show

- One model, one training seed, one set of settings. We did not search over learning rates,
  ranks or epochs, and we did not repeat runs to measure how much the result moves between
  seeds.
- Small data. The adapter saw 2,000 examples for one epoch. We did not train on the full
  8,000-example split because the shared GPU made it too slow for our time budget, so we do not
  know how much more data would add.
- Synthetic, public data. The questions and databases are machine-generated and small (a few
  tables, a handful of rows each). Real company databases have more tables, messier names and
  questions that need business knowledge, and this test does not measure that.
- SQLite only, and a filtered test set. We dropped every example whose reference does not run on
  SQLite, so the test set leans towards the kinds of query SQLite supports. The base model's
  score is on that filtered set, not on the dataset as published.
- Execution accuracy can be fooled when a wrong query happens to return the same rows on a small
  database. We removed empty and all-null reference results to reduce this, but it can still
  happen.
- The larger model is a 4-bit quantised build and was not trained. A tuned 8B model would very
  likely beat both rows; the comparison shows what a small tuned model reaches, not a ceiling.
- Laptop scale. Speed and memory figures come from one Apple M3 Max shared with other jobs and
  are not a serving benchmark. Training peaked at 19.4 GB with batches of 8, above the 16 GB we
  aimed for; a batch of 4 or gradient checkpointing would lower it, and we did not test either.
- That the tuned small model is cheaper to run than the 8B model. It matches the 8B model's
  accuracy here (the question-by-question test finds no clear difference), but we did not
  measure a fair speed or cost comparison, which would need the tuned model quantised too.

## Built on

- [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), the model we fine-tune, Apache-2.0.
- [mlx-community/Qwen3-8B-4bit](https://huggingface.co/mlx-community/Qwen3-8B-4bit), a 4-bit MLX
  build of [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), the reference model,
  Apache-2.0.
- [gretelai/synthetic_text_to_sql](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql),
  the questions, databases and reference queries, Apache-2.0.
- [MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm),
  for training, generation, fusing and serving, MIT.
- [Hugging Face datasets](https://github.com/huggingface/datasets),
  [transformers](https://github.com/huggingface/transformers) and
  [huggingface_hub](https://github.com/huggingface/huggingface_hub), Apache-2.0.
- [NumPy](https://github.com/numpy/numpy), BSD-3-Clause, and
  [PyYAML](https://github.com/yaml/pyyaml), MIT.
- [SQLite](https://www.sqlite.org/) through Python's `sqlite3` module, public domain.
- [pytest](https://github.com/pytest-dev/pytest) and [Ruff](https://github.com/astral-sh/ruff),
  MIT, and [uv](https://github.com/astral-sh/uv), MIT or Apache-2.0.

`NOTICE.md` has the same list with the notes each licence asks for.

## Licence

The code in this repository is under the MIT licence; see `LICENSE`. The adapter weights in
`adapters/` are derived from Qwen3-1.7B and are shared under its Apache-2.0 licence.

Built by Coreferent, https://www.coreferent.com. Questions: hello@coreferent.com
