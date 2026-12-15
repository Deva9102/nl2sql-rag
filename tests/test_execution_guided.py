"""Execution-guided decoding: keep the first beam candidate that actually runs."""
from nl2sql.pipeline import NL2SQLPipeline
from nl2sql.retriever import SchemaRetriever

from .conftest import FakeGenerator

QUESTION = "How many customers live in Boston?"
KEY = f"translate to SQL: {QUESTION}"
BROKEN = "SELECT count(*) FROM customers WHERE town = 'Boston'"  # no such column
UNSAFE = "DELETE FROM customers"
GOOD = "SELECT count(*) FROM customers WHERE city = 'Boston'"


def _pipeline(shop_db, embedder, candidates, n):
    pipeline = NL2SQLPipeline(FakeGenerator({KEY: candidates}), SchemaRetriever(embedder, top_k=2),
                              use_retrieval=True, num_candidates=n)
    pipeline.register_database("shop", shop_db)
    return pipeline


def test_skips_candidates_that_fail_or_are_blocked(shop_db, embedder):
    result = _pipeline(shop_db, embedder, [BROKEN, UNSAFE, GOOD], n=3).ask(QUESTION, "shop")
    assert result["executed"] and result["rows"] == [(2,)]
    assert result["sql"] == GOOD and result["candidate_index"] == 2


def test_keeps_top_candidate_when_it_runs(shop_db, embedder):
    result = _pipeline(shop_db, embedder, [GOOD, BROKEN], n=2).ask(QUESTION, "shop")
    assert result["candidate_index"] == 0 and result["sql"] == GOOD


def test_reports_top_candidate_error_when_nothing_runs(shop_db, embedder):
    result = _pipeline(shop_db, embedder, [BROKEN, UNSAFE], n=2).ask(QUESTION, "shop")
    assert not result["executed"] and result["sql"] == BROKEN
    assert "no such column" in result["error"] and result["candidate_index"] == 0


def test_off_by_default(shop_db, embedder):
    pipeline = NL2SQLPipeline(FakeGenerator({KEY: BROKEN}), SchemaRetriever(embedder, top_k=2))
    pipeline.register_database("shop", shop_db)
    result = pipeline.ask(QUESTION, "shop")
    assert not result["executed"] and result["candidate_index"] == 0
