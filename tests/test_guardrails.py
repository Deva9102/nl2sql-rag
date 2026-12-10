import pytest

from nl2sql.guardrails import UnsafeSQLError, normalize_generated_sql, validate_sql


@pytest.mark.parametrize("sql", [
    "SELECT name FROM customers",
    "SELECT count(*) FROM orders WHERE total < 10;",
    "SELECT a FROM t1 UNION SELECT a FROM t2",
    "SELECT a FROM t1 INTERSECT SELECT a FROM t2",
    "WITH big AS (SELECT * FROM orders WHERE total > 50) SELECT count(*) FROM big",
    "SELECT T1.name FROM customers AS T1 JOIN orders AS T2 ON T1.customer_id = T2.customer_id",
])
def test_allows_read_only_queries(sql):
    assert validate_sql(sql) == sql.rstrip(";")


@pytest.mark.parametrize("sql", [
    "DROP TABLE customers",
    "DELETE FROM orders",
    "UPDATE customers SET name = 'x'",
    "INSERT INTO customers VALUES (9, 'x', 'y')",
    "SELECT 1; DROP TABLE customers",
    "PRAGMA table_info(customers)",
    "ATTACH DATABASE 'other.db' AS other",
    "SELECT name FROM customers WHERE city = 'Bos",  # unclosed quote: sqlglot raises TokenError
    "",
])
def test_blocks_everything_else(sql):
    with pytest.raises(UnsafeSQLError):
        validate_sql(sql)


def test_normalize_rejoins_split_operators():
    assert normalize_generated_sql("SELECT  a FROM t WHERE b < = 3 AND c ! = 2 AND d < > 1 ;") == \
        "SELECT a FROM t WHERE b <= 3 AND c != 2 AND d <> 1"
