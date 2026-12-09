import json
import sqlite3

from nl2sql.data import gold_tables
from nl2sql.executor import QueryExecutor
from nl2sql.schema import introspect_database, load_spider_schemas


def test_introspection_reads_keys_and_types(shop_db):
    executor = QueryExecutor(shop_db)
    schema = introspect_database(executor.engine, "shop")
    orders = schema.tables[schema.table_id("orders")]
    assert [c.name for c in orders.columns] == ["order_id", "customer_id", "total"]
    assert orders.columns[0].primary_key
    assert orders.columns[1].references == ("customers", "customer_id")
    assert orders.columns[2].type == "number"
    assert schema.neighbours(schema.table_id("orders")) == {schema.table_id("customers")}
    assert "[FK -> customers.customer_id]" in orders.to_prompt()


def test_executor_returns_rows_and_limits_them(shop_db):
    result = QueryExecutor(shop_db, row_limit=2).execute("SELECT name FROM customers ORDER BY name")
    assert result.ok
    assert result.columns == ["name"]
    assert result.rows == [("Ava",), ("Liam",)]
    assert result.truncated


def test_executor_is_read_only(shop_db):
    result = QueryExecutor(shop_db).execute("DELETE FROM customers")
    assert not result.ok
    path = shop_db.replace("sqlite:///", "")
    assert sqlite3.connect(path).execute("SELECT count(*) FROM customers").fetchone()[0] == 3


def test_executor_stops_slow_queries(shop_db):
    slow = ("WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) "
            "SELECT count(*) FROM n")
    result = QueryExecutor(shop_db, timeout_s=0.2).execute(slow)
    assert not result.ok
    assert "stopped" in result.error


def test_executor_reports_database_errors(shop_db):
    result = QueryExecutor(shop_db).execute("SELECT nope FROM customers")
    assert not result.ok and result.error.startswith("Database error")


def test_load_spider_schemas(tmp_path):
    tables = [{
        "db_id": "pets",
        "table_names_original": ["Student", "Has_Pet"],
        "column_names_original": [[-1, "*"], [0, "StuID"], [0, "Age"], [1, "StuID"], [1, "PetID"]],
        "column_types": ["text", "number", "number", "number", "number"],
        "primary_keys": [1],
        "foreign_keys": [[3, 1]],
    }]
    path = tmp_path / "tables.json"
    path.write_text(json.dumps(tables))
    schema = load_spider_schemas(str(path))["pets"]
    assert schema.render() == ("Table: Student (StuID (number) [PK], Age (number))\n"
                               "Table: Has_Pet (StuID (number) [FK -> Student.StuID], PetID (number))")
    assert gold_tables("SELECT count(*) FROM student AS T1 JOIN has_pet AS T2 ON T1.stuid = T2.stuid",
                       schema) == {0, 1}
