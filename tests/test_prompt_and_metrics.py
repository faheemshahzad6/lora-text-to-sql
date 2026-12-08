import pytest

from text2sql.metrics import mcnemar_exact, score_prediction, wilson_interval
from text2sql.prompt import build_prompt, extract_sql

CONTEXT = "CREATE TABLE t (a INT, b TEXT); INSERT INTO t VALUES (1, 'x'), (2, 'y');"


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("SELECT a FROM t;", "SELECT a FROM t;"),
        ("```sql\nSELECT a\nFROM t;\n```", "SELECT a\nFROM t;"),
        ("<think>\nhmm\n</think>\n\nSELECT b FROM t;", "SELECT b FROM t;"),
        ("Here is the query: SELECT a FROM t; It returns a.", "SELECT a FROM t;"),
        ("SELECT a FROM t\n\nThis query lists a.", "SELECT a FROM t"),
        ("SELECT ';' FROM t; SELECT 2;", "SELECT ';' FROM t;"),
        ("", ""),
    ],
)
def test_extract_sql(reply, expected):
    assert extract_sql(reply) == expected


def test_build_prompt_contains_database_and_question():
    prompt = build_prompt(CONTEXT, "How many rows?")
    assert "CREATE TABLE t" in prompt and prompt.endswith("Question: How many rows?")


def test_score_prediction():
    ref = "SELECT COUNT(*) FROM t;"
    assert score_prediction(CONTEXT, ref, "SELECT COUNT(a) FROM t;", False).correct
    wrong = score_prediction(CONTEXT, ref, "SELECT 3;", False)
    assert wrong.valid and not wrong.correct
    broken = score_prediction(CONTEXT, ref, "SELEC 1", False)
    assert not broken.valid and not broken.correct
    assert not score_prediction(CONTEXT, ref, "", False).valid


def test_wilson_interval_brackets_the_rate():
    lo, hi = wilson_interval(300, 600)
    assert lo < 0.5 < hi
    assert hi - lo == pytest.approx(0.08, abs=0.005)
    assert wilson_interval(0, 0) == (0.0, 0.0)


def test_mcnemar_exact():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    # 10 against 0 discordant pairs: 2 * 0.5**10
    assert mcnemar_exact(10, 0) == pytest.approx(2 / 1024)
    assert mcnemar_exact(3, 9) == mcnemar_exact(9, 3)
