"""Filter the public dataset to examples that run on SQLite and split them with a fixed seed."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass

from text2sql.prompt import build_prompt
from text2sql.sqlexec import ends_with_order_by, execute, is_informative, schema_only

DATASET_ID = "gretelai/synthetic_text_to_sql"
DATASET_REVISION = "740ab236e64503fba51be1101df7a1be83bf455d"


@dataclass
class Example:
    id: int
    domain: str
    complexity: str
    question: str
    context: str
    sql: str
    ordered: bool

    def to_dict(self) -> dict:
        return asdict(self)


def check_row(row: dict) -> tuple[Example | None, str]:
    """Keep a read query whose reference runs on SQLite and returns an informative result."""
    sql = row["sql"].strip()
    head = sql.lstrip("(").split(None, 1)[0].upper() if sql else ""
    if head not in ("SELECT", "WITH"):
        return None, "not a read query"
    if not schema_only(row["sql_context"]):
        return None, "no schema"
    result = execute(row["sql_context"], sql)
    if not result.ok:
        return None, "context error" if result.error.startswith("context:") else "query error"
    if not is_informative(result.rows):
        return None, "empty result"
    return (
        Example(
            id=int(row["id"]),
            domain=row["domain"],
            complexity=row["sql_complexity"],
            question=row["sql_prompt"].strip(),
            context=row["sql_context"],
            sql=sql,
            ordered=ends_with_order_by(sql),
        ),
        "kept",
    )


def dedupe_key(ex: Example) -> str:
    return " ".join(ex.question.lower().split())


def unique_by_question(examples: list[Example]) -> list[Example]:
    seen: set[str] = set()
    out = []
    for ex in examples:
        key = dedupe_key(ex)
        if key not in seen:
            seen.add(key)
            out.append(ex)
    return out


def sample_splits(
    train_pool: list[Example],
    test_pool: list[Example],
    n_train: int,
    n_valid: int,
    n_test: int,
    seed: int,
) -> dict[str, list[Example]]:
    """Test comes from the dataset's own test file, minus any question also in the train pool."""
    train_pool = unique_by_question(train_pool)
    train_questions = {dedupe_key(e) for e in train_pool}
    clean_test = [e for e in unique_by_question(test_pool) if dedupe_key(e) not in train_questions]
    rng = random.Random(seed)
    pool = list(train_pool)
    rng.shuffle(pool)
    rng.shuffle(clean_test)
    if len(pool) < n_train + n_valid or len(clean_test) < n_test:
        raise ValueError("not enough examples for the requested split sizes")
    return {
        "train": pool[:n_train],
        "valid": pool[n_train : n_train + n_valid],
        "test": clean_test[:n_test],
    }


def to_training_record(ex: Example) -> dict:
    """The prompt and completion pair that mlx-lm's completions format expects."""
    return {"prompt": build_prompt(ex.context, ex.question), "completion": ex.sql}
