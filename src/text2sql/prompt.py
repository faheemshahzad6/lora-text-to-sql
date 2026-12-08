"""The one prompt every model sees, and how a SQL query is read back out of a reply."""

from __future__ import annotations

import re

from text2sql.sqlexec import split_statements

INSTRUCTION = (
    "You write SQLite queries. Given a database (its tables and sample rows) and a question, "
    "reply with one SQL query that answers the question and nothing else."
)


def build_prompt(context: str, question: str) -> str:
    return f"{INSTRUCTION}\n\nDatabase:\n{context.strip()}\n\nQuestion: {question}"


def chat_prompt(tokenizer, context: str, question: str) -> str:
    """The prompt text in the model's chat format, with thinking switched off for Qwen3."""
    messages = [{"role": "user", "content": build_prompt(context, question)}]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


_THINK = re.compile(r"<think>.*?(</think>|$)", re.DOTALL)
_FENCE = re.compile(r"```(?:sql|sqlite)?\s*(.*?)(```|$)", re.DOTALL | re.IGNORECASE)
_START = re.compile(r"\b(SELECT|WITH)\b", re.IGNORECASE)


def extract_sql(reply: str) -> str:
    """The first SQL statement in a model reply, without fences, reasoning or trailing text."""
    text = _THINK.sub("", reply).strip()
    fence = _FENCE.search(text)
    if fence:
        text = fence.group(1).strip()
    start = _START.search(text)
    if start:
        text = text[start.start():]
    if ";" not in text and "\n\n" in text:
        # No terminator: a blank line usually separates the query from an explanation.
        text = text.split("\n\n", 1)[0]
    statements = split_statements(text)
    return statements[0] if statements else ""
