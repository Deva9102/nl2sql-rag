import io
import json

from nl2sql.aws import BedrockEmbedder, SageMakerGenerator
from nl2sql.judge import judge_answer
from nl2sql.pipeline import NL2SQLPipeline
from nl2sql.retriever import SchemaRetriever
from nl2sql.tools import NL2SQLToolkit

from .conftest import FakeGenerator


def _toolkit(shop_db, embedder, answers=None):
    pipeline = NL2SQLPipeline(FakeGenerator(answers or {}), SchemaRetriever(embedder, top_k=2))
    pipeline.register_database("shop", shop_db)
    return NL2SQLToolkit(pipeline)


def test_tools_draft_run_and_record_history(shop_db, embedder):
    q = "How many customers live in Boston?"
    tk = _toolkit(shop_db, embedder, {f"translate to SQL: {q}": "SELECT count(*) FROM customers WHERE city = 'Boston'"})
    assert "customers" in json.loads(tk.list_databases())[0]["tables"]
    assert "Table: orders" in tk.get_schema("shop")

    draft = json.loads(tk.draft_sql("shop", q))
    assert draft["passed_guardrails"] and "customers" in draft["tables_used"]

    result = json.loads(tk.run_sql("shop", draft["sql"]))
    assert result["rows"] == [[2]] and result["row_count"] == 1
    assert tk.last_successful()["sql"] == draft["sql"]


def test_run_sql_blocks_writes_and_reports_errors(shop_db, embedder):
    tk = _toolkit(shop_db, embedder)
    assert "Blocked by guardrails" in json.loads(tk.run_sql("shop", "DROP TABLE customers"))["error"]
    assert "Database error" in json.loads(tk.run_sql("shop", "SELECT nope FROM customers"))["error"]
    assert tk.last_successful() is None
    assert len(tk.history) == 2


def test_unknown_database_names_the_connected_ones(shop_db, embedder):
    tk = _toolkit(shop_db, embedder)
    try:
        tk.get_schema("sales")
    except ValueError as e:
        assert "shop" in str(e)
    else:
        raise AssertionError("expected ValueError")


class FakeSageMakerRuntime:
    def __init__(self):
        self.calls = []

    def invoke_endpoint(self, EndpointName, Body, **_):
        body = json.loads(Body)
        self.calls.append(body)
        return {"Body": io.BytesIO(json.dumps({"sql": ["SELECT a FROM t WHERE b < = 1"] * len(body["inputs"])}).encode())}


def test_sagemaker_generator_batches_and_cleans_output():
    client = FakeSageMakerRuntime()
    gen = SageMakerGenerator("nl2sql-t5", batch_size=2, client=client)
    out = gen.generate(["p1", "p2", "p3"])
    assert out == ["SELECT a FROM t WHERE b <= 1"] * 3
    assert [len(c["inputs"]) for c in client.calls] == [2, 1]


class FakeBedrockRuntime:
    def invoke_model(self, body, **_):
        text = json.loads(body)["inputText"]
        vector = [float(len(text)), 1.0, 0.0]
        return {"body": io.BytesIO(json.dumps({"embedding": vector}).encode())}

    def converse(self, **_):
        reply = 'Here you go: {"correct": true, "reason": "Both say 2 customers."}'
        return {"output": {"message": {"content": [{"text": reply}]}}}


def test_bedrock_embedder_returns_unit_vectors():
    vectors = BedrockEmbedder(client=FakeBedrockRuntime()).encode(["ab", "abcd"])
    assert vectors.shape == (2, 3)
    assert abs(float((vectors[0] ** 2).sum()) - 1) < 1e-5


def test_judge_parses_json_from_reply():
    verdict = judge_answer("How many?", [(2,)], "There are 2.", model_id="m", client=FakeBedrockRuntime())
    assert verdict == {"correct": True, "reason": "Both say 2 customers."}
