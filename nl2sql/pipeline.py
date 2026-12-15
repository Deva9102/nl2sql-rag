"""The end-to-end pipeline, composed as a LangChain runnable chain.

question -> retrieve tables (FAISS) -> build prompt -> generate SQL (T5)
         -> guardrails (single read-only SELECT) -> execute (read-only, timeout, row limit)

With num_candidates > 1 the pipeline uses execution-guided decoding: T5 returns its top
beam search candidates and the first one that passes the guardrails and runs without an
error is kept. If none runs, the top candidate is returned with its error.

Every step works on a list of requests so evaluation can batch generation on the GPU,
and a single API call is just a batch of one.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any

from langchain_core.runnables import RunnableLambda

from .executor import QueryExecutor
from .guardrails import DIALECTS, UnsafeSQLError, normalize_generated_sql, validate_sql
from .prompt import build_input
from .schema import Schema, introspect_database

log = logging.getLogger("nl2sql.pipeline")


class UnknownDatabaseError(KeyError):
    pass


class NL2SQLPipeline:
    def __init__(
        self,
        generator,
        retriever=None,
        use_retrieval: bool = True,
        row_limit: int | None = 200,
        timeout_s: float = 5.0,
        num_candidates: int = 1,
    ):
        if use_retrieval and retriever is None:
            raise ValueError("use_retrieval=True needs a SchemaRetriever.")
        self.generator = generator
        self.retriever = retriever
        self.use_retrieval = use_retrieval
        self.row_limit = row_limit
        self.timeout_s = timeout_s
        self.num_candidates = max(1, num_candidates)
        self.schemas: dict[str, Schema] = {}
        self.executors: dict[str, QueryExecutor] = {}

        self.chain = (
            RunnableLambda(self._retrieve, name="retrieve_tables")
            | RunnableLambda(self._build_prompts, name="build_prompt")
            | RunnableLambda(self._generate, name="generate_sql")
            | RunnableLambda(self._guard_and_execute, name="guard_and_execute")
        )

    # ---- databases -------------------------------------------------------------------

    def register_database(self, name: str, url: str) -> Schema:
        """Connect to a database, read its schema and index it for retrieval."""
        executor = QueryExecutor(url, timeout_s=self.timeout_s, row_limit=self.row_limit)
        schema = introspect_database(executor.engine, name)
        self.register_schema(schema, executor)
        return schema

    def register_schema(self, schema: Schema, executor: QueryExecutor | None = None) -> None:
        if self.retriever is not None:
            self.retriever.add_schema(schema)
        self.schemas[schema.db_id] = schema
        if executor is not None:
            self.executors[schema.db_id] = executor

    # ---- public API ------------------------------------------------------------------

    def ask(self, question: str, database: str, execute: bool = True) -> dict[str, Any]:
        return self.ask_batch([{"question": question, "database": database, "execute": execute}])[0]

    def ask_batch(self, requests: list[dict]) -> list[dict[str, Any]]:
        for r in requests:
            if r["database"] not in self.schemas:
                raise UnknownDatabaseError(r["database"])
        items = [{"execute": True, **r, "timings_ms": {}} for r in requests]
        start = time.perf_counter()
        items = self.chain.invoke(items)
        for item in items:
            if item.get("execute_ms") is not None:
                item["timings_ms"]["execute"] = item["execute_ms"]
        total = (time.perf_counter() - start) * 1000
        for item in items:
            item["timings_ms"]["total"] = round(total / len(items), 1)
            log.info(json.dumps({
                "event": "nl2sql_query",
                "database": item["database"],
                "table_ids": item["table_ids"],
                "valid": item["valid"],
                "executed": item["executed"],
                "error": item["error"],
                "timings_ms": item["timings_ms"],
            }))
        return [self._public(item) for item in items]

    # ---- chain steps -----------------------------------------------------------------

    def _timed(self, items, stage, start):
        per_item = (time.perf_counter() - start) * 1000 / max(len(items), 1)
        for item in items:
            item["timings_ms"][stage] = round(per_item, 1)

    def _retrieve(self, items):
        start = time.perf_counter()
        if self.use_retrieval:
            ids = self.retriever.retrieve_batch(
                [i["question"] for i in items], [i["database"] for i in items]
            )
        else:
            ids = [list(range(len(self.schemas[i["database"]]))) for i in items]
        for item, table_ids in zip(items, ids):
            item["table_ids"] = table_ids
        self._timed(items, "retrieve", start)
        return items

    def _build_prompts(self, items):
        for item in items:
            item["prompt"] = build_input(item["question"], self.schemas[item["database"]], item["table_ids"])
        return items

    def _generate(self, items):
        start = time.perf_counter()
        prompts = [i["prompt"] for i in items]
        if self.num_candidates > 1:
            candidates = self.generator.generate_candidates(prompts, self.num_candidates)
        else:
            candidates = [[sql] for sql in self.generator.generate(prompts)]
        for item, cands in zip(items, candidates):
            item["candidates"] = [normalize_generated_sql(c) for c in cands] or [""]
            item["sql"] = item["candidates"][0]
        self._timed(items, "generate", start)
        return items

    def _guard_and_execute(self, items):
        for item in items:
            executor = self.executors.get(item["database"])
            dialect = DIALECTS.get(executor.dialect) if executor else "sqlite"
            run = item["execute"] and executor is not None
            first = None
            for index, sql in enumerate(item["candidates"]):
                outcome = self._check(sql, dialect, executor if run else None)
                outcome["candidate_index"] = index
                if first is None:
                    first = outcome
                if (outcome["executed"] if run else outcome["valid"]):
                    break  # the first candidate that works wins
            else:
                outcome = first  # nothing worked: report the top candidate and its error
            item.update(outcome)
        return items

    @staticmethod
    def _check(sql, dialect, executor):
        """Run one candidate through the guardrails and, if given an executor, the database."""
        outcome = dict(sql=sql, valid=False, executed=False, error=None, columns=[], rows=[],
                       truncated=False, execute_ms=None)
        try:
            validate_sql(sql, dialect)
            outcome["valid"] = True
        except UnsafeSQLError as e:
            outcome["error"] = f"Blocked by guardrails: {e}"
            return outcome
        if executor is not None:
            result = executor.execute(sql)
            outcome.update(executed=result.ok, error=result.error, columns=result.columns,
                           rows=result.rows, truncated=result.truncated, execute_ms=result.elapsed_ms)
        return outcome

    def _public(self, item) -> dict[str, Any]:
        schema = self.schemas[item["database"]]
        return {
            "question": item["question"],
            "database": item["database"],
            "tables": [schema.tables[i].name for i in item["table_ids"]],
            "table_ids": item["table_ids"],
            "sql": item["sql"],
            "valid": item["valid"],
            "executed": item["executed"],
            "error": item["error"],
            "columns": item["columns"],
            "rows": item["rows"],
            "truncated": item["truncated"],
            "candidate_index": item["candidate_index"],
            "timings_ms": item["timings_ms"],
        }
