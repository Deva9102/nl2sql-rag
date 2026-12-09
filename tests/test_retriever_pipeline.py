from nl2sql.metrics import normalize_sql, results_match
from nl2sql.pipeline import NL2SQLPipeline
from nl2sql.retriever import SchemaRetriever

from .conftest import FakeGenerator


def _pipeline(shop_db, embedder, answers, top_k=2):
    retriever = SchemaRetriever(embedder, top_k=top_k)
    pipeline = NL2SQLPipeline(FakeGenerator(answers), retriever, use_retrieval=True)
    pipeline.register_database("shop", shop_db)
    return pipeline


def test_retrieval_finds_relevant_tables_and_their_join_partners(shop_db, embedder):
    pipeline = _pipeline(shop_db, embedder, {})
    schema = pipeline.schemas["shop"]
    ids = pipeline.retriever.retrieve("What is the total of each order?", "shop")
    names = {schema.tables[i].name for i in ids}
    assert "orders" in names
    assert "customers" in names  # pulled in through the foreign key


def test_small_schemas_are_kept_whole(shop_db, embedder):
    pipeline = _pipeline(shop_db, embedder, {}, top_k=10)
    assert pipeline.retriever.retrieve("anything", "shop") == list(range(5))


def test_pipeline_end_to_end(shop_db, embedder):
    question = "How many customers live in Boston?"
    pipeline = _pipeline(shop_db, embedder, {
        f"translate to SQL: {question}": "SELECT count(*) FROM customers WHERE city = 'Boston'",
    })
    result = pipeline.ask(question, "shop")
    assert result["valid"] and result["executed"]
    assert result["rows"] == [(2,)]
    assert "customers" in result["tables"]
    assert {"retrieve", "generate", "execute", "total"} <= set(result["timings_ms"])
    prompt = pipeline.generator.prompts[0]
    assert prompt.startswith(f"translate to SQL: {question}\nTable: ")


def test_pipeline_blocks_unsafe_sql(shop_db, embedder):
    question = "Remove every customer"
    pipeline = _pipeline(shop_db, embedder, {f"translate to SQL: {question}": "DELETE FROM customers"})
    result = pipeline.ask(question, "shop")
    assert not result["valid"] and not result["executed"]
    assert result["error"].startswith("Blocked by guardrails")


def test_execution_match_ignores_order_unless_sorted():
    assert results_match([(1,), (2,)], [(2,), (1,)], ordered=False)
    assert not results_match([(1,), (2,)], [(2,), (1,)], ordered=True)
    assert not results_match([(1,)], [(1,), (1,)], ordered=False)


def test_normalize_sql():
    assert normalize_sql("SELECT  a,b FROM t WHERE x>=1;") == normalize_sql("select a , b from t where x >= 1")
