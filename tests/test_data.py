from text2sql.data import check_row, sample_splits

CONTEXT = "CREATE TABLE t (a INT); INSERT INTO t VALUES (1), (2);"


def row(i, question, sql, context=CONTEXT):
    return {
        "id": i,
        "domain": "d",
        "sql_complexity": "basic SQL",
        "sql_prompt": question,
        "sql_context": context,
        "sql": sql,
    }


def test_check_row_filters():
    assert check_row(row(1, "q", "SELECT a FROM t;"))[1] == "kept"
    assert check_row(row(2, "q", "DELETE FROM t;"))[1] == "not a read query"
    assert check_row(row(3, "q", "SELECT DATE_SUB(NOW(), 1);"))[1] == "query error"
    assert check_row(row(4, "q", "SELECT a FROM t WHERE a > 5;"))[1] == "empty result"
    rows_only = "INSERT INTO t VALUES (1);"
    assert check_row(row(5, "q", "SELECT 1;", context=rows_only))[1] == "no schema"
    broken = "CREATE TABLE t (a INT); INSERT INTO missing VALUES (1);"
    assert check_row(row(6, "q", "SELECT 1;", context=broken))[1] == "context error"


def test_sample_splits_is_seeded_disjoint_and_drops_leaked_questions():
    def make(prefix, n):
        return [check_row(row(i, f"{prefix} {i}", "SELECT a FROM t;"))[0] for i in range(n)]

    train_pool = make("train", 50)
    test_pool = make("test", 30) + [check_row(row(999, "TRAIN  3", "SELECT a FROM t;"))[0]]
    a = sample_splits(train_pool, test_pool, 20, 5, 10, seed=7)
    b = sample_splits(train_pool, test_pool, 20, 5, 10, seed=7)
    assert [e.id for e in a["train"]] == [e.id for e in b["train"]]
    assert {e.id for e in a["train"]}.isdisjoint({e.id for e in a["valid"]})
    assert 999 not in {e.id for e in a["test"]}
    assert len(a["test"]) == 10
