from text2sql.sqlexec import (
    ends_with_order_by,
    execute,
    is_informative,
    results_match,
    schema_only,
    split_statements,
)

CONTEXT = (
    "CREATE TABLE beds (state VARCHAR(50), beds INT); "
    "INSERT INTO beds VALUES ('California', 100), ('Texas; Austin', 85), ('Ohio', 70);"
)


def test_split_statements_keeps_semicolons_inside_strings():
    parts = split_statements(CONTEXT)
    assert len(parts) == 2
    assert "'Texas; Austin'" in parts[1]


def test_schema_only_drops_rows():
    assert schema_only(CONTEXT) == "CREATE TABLE beds (state VARCHAR(50), beds INT);"


def test_execute_returns_rows_and_errors():
    ok = execute(CONTEXT, "SELECT SUM(beds) FROM beds;")
    assert ok.ok and ok.rows == [(255,)]
    bad = execute(CONTEXT, "SELECT nope FROM beds;")
    assert not bad.ok and "nope" in bad.error


def test_execute_stops_runaway_queries():
    endless = (
        "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT max(x) FROM c;"
    )
    result = execute(CONTEXT, endless, timeout_s=0.2)
    assert not result.ok


def test_results_match_ignores_row_order_unless_ordered():
    a = [("Ohio", 70), ("Texas", 85)]
    b = [("Texas", 85), ("Ohio", 70)]
    assert results_match(a, b, ordered=False)
    assert not results_match(a, b, ordered=True)


def test_results_match_treats_int_and_float_alike_and_counts_duplicates():
    assert results_match([(3,)], [(3.0,)], ordered=False)
    assert results_match([(0.333333333,)], [(1 / 3,)], ordered=False)
    assert not results_match([(1,), (1,)], [(1,)], ordered=False)


def test_results_match_is_strict_on_columns():
    assert not results_match([("Ohio", 70)], [(70, "Ohio")], ordered=False)
    assert not results_match([("Ohio", 70)], [("Ohio",)], ordered=False)


def test_ends_with_order_by_only_counts_the_outer_query():
    assert ends_with_order_by("SELECT a FROM t ORDER BY a DESC LIMIT 3;")
    assert not ends_with_order_by("SELECT a, RANK() OVER (ORDER BY b) FROM t;")
    assert not ends_with_order_by("SELECT 'order by' FROM t;")
    assert not ends_with_order_by("SELECT a FROM (SELECT a FROM t ORDER BY a);")


def test_is_informative():
    assert not is_informative([])
    assert not is_informative([(None,)])
    assert is_informative([(0,)])
