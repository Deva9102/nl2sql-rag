"""The actions an agent can take on a database, written as plain Python.

Both the Strands agent (agent.py) and the MCP server (mcp_server/server.py) expose these same
functions, so the tool behavior is defined and tested in one place.
"""
from __future__ import annotations

import json

from .guardrails import DIALECTS, UnsafeSQLError, normalize_generated_sql, validate_sql
from .pipeline import NL2SQLPipeline

MAX_ROWS_TO_AGENT = 20  # the agent sees a sample; the API caller still gets row counts


class NL2SQLToolkit:
    def __init__(self, pipeline: NL2SQLPipeline):
        self.pipeline = pipeline
        self.history: list[dict] = []  # every SQL run in this conversation, for transparency and evaluation

    def _check_database(self, database: str):
        if database not in self.pipeline.schemas:
            names = ", ".join(sorted(self.pipeline.schemas)) or "none"
            raise ValueError(f"No database named '{database}'. Connected databases: {names}.")

    def list_databases(self) -> str:
        """Connected databases with their table names."""
        return json.dumps([
            {"database": name, "tables": [t.name for t in schema.tables]}
            for name, schema in sorted(self.pipeline.schemas.items())
        ])

    def get_schema(self, database: str) -> str:
        """Every table in a database with columns, types and keys."""
        self._check_database(database)
        return self.pipeline.schemas[database].render()

    def draft_sql(self, database: str, question: str) -> str:
        """Ask the fine-tuned T5 model (with schema retrieval) to write SQL. Does not run it."""
        self._check_database(database)
        result = self.pipeline.ask(question, database, execute=False)
        return json.dumps({
            "sql": result["sql"],
            "tables_used": result["tables"],
            "passed_guardrails": result["valid"],
            "error": result["error"],
        })

    def run_sql(self, database: str, sql: str) -> str:
        """Run a read-only SQL query and return columns, a sample of rows and the row count."""
        self._check_database(database)
        sql = normalize_generated_sql(sql)
        executor = self.pipeline.executors.get(database)
        record = {"database": database, "sql": sql, "ok": False, "error": None, "rows": [], "row_count": 0}
        try:
            validate_sql(sql, DIALECTS.get(executor.dialect) if executor else "sqlite")
        except UnsafeSQLError as e:
            record["error"] = f"Blocked by guardrails: {e}"
            self.history.append(record)
            return json.dumps({"error": record["error"]})
        if executor is None:
            record["error"] = f"Database '{database}' has no connection to run queries on."
            self.history.append(record)
            return json.dumps({"error": record["error"]})

        result = executor.execute(sql)
        record.update(ok=result.ok, error=result.error, rows=result.rows,
                      row_count=len(result.rows), columns=result.columns)
        self.history.append(record)
        if not result.ok:
            return json.dumps({"error": result.error})
        return json.dumps({
            "columns": result.columns,
            "rows": [list(r) for r in result.rows[:MAX_ROWS_TO_AGENT]],
            "row_count": len(result.rows),
            "more_rows_not_shown": len(result.rows) > MAX_ROWS_TO_AGENT or result.truncated,
        }, default=str)

    def last_successful(self) -> dict | None:
        for record in reversed(self.history):
            if record["ok"]:
                return record
        return None
