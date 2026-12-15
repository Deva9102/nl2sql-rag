"""Evaluate a trained model on Spider's dev set (20 databases never seen in training).

    python -m nl2sql.evaluate --spider-dir /path/to/spider --model-dir models/t5-rag/best \
        --output reports/t5-rag
    python -m nl2sql.evaluate --spider-dir /path/to/spider --model-dir models/t5-baseline/best \
        --output reports/t5-baseline --no-retrieval

Metrics:
  execution accuracy  the predicted query returns the same rows as the reference query
                      (order only matters when the reference uses ORDER BY)
  exact match         normalized SQL strings are identical (strict; undercounts correct SQL)
  valid SQL rate      the predicted query passed the guardrails and ran without an error
  table recall        every table the reference query uses was in the prompt (retrieval only)
"""
from __future__ import annotations

import argparse
import json
import os
from statistics import mean

from tqdm.auto import tqdm

from .data import gold_tables, load_spider_split, sqlite_path
from .executor import QueryExecutor
from .metrics import has_order_by, is_join_query, normalize_sql, percentile, results_match
from .model import SQLGenerator
from .pipeline import NL2SQLPipeline
from .retriever import SchemaRetriever, load_embedder
from .schema import load_spider_schemas


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spider-dir", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--output", required=True, help="Folder for metrics.json and predictions.jsonl")
    p.add_argument("--split", default="dev.json")
    p.add_argument("--no-retrieval", action="store_true")
    p.add_argument("--embed-model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--num-beams", type=int, default=5)
    p.add_argument("--candidates", type=int, default=1,
                   help="Execution-guided decoding: try the top N beam candidates and keep the first "
                        "that runs without an error (1 = off)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--timeout", type=float, default=10.0)
    p.add_argument("--limit", type=int, default=None, help="Evaluate only the first N examples")
    return p.parse_args()


def rate(values):
    return round(sum(values) / len(values), 4) if values else None


def main():
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)
    use_retrieval = not args.no_retrieval

    schemas = load_spider_schemas(os.path.join(args.spider_dir, "tables.json"))
    examples = load_spider_split(args.spider_dir, [args.split], schemas)
    if args.limit:
        examples = examples[: args.limit]
    print(f"Evaluating {len(examples)} examples from {args.split} | retrieval: {use_retrieval}"
          f" | candidates: {args.candidates}")

    generator = SQLGenerator(args.model_dir, num_beams=args.num_beams, batch_size=args.batch_size)
    retriever = None
    if use_retrieval:
        retriever = SchemaRetriever(load_embedder(args.embed_model, str(generator.device)), top_k=args.top_k)
    pipeline = NL2SQLPipeline(generator, retriever, use_retrieval, row_limit=None, timeout_s=args.timeout,
                              num_candidates=args.candidates)
    for db_id in sorted({e["db_id"] for e in examples}):
        url = f"sqlite:///{sqlite_path(args.spider_dir, db_id)}"
        pipeline.register_schema(schemas[db_id], QueryExecutor(url, timeout_s=args.timeout, row_limit=None))

    records = []
    for start in tqdm(range(0, len(examples), args.batch_size), desc="evaluating"):
        batch = examples[start : start + args.batch_size]
        requests = [{"question": e["question"], "database": e["db_id"]} for e in batch]
        try:
            outputs = pipeline.ask_batch(requests)
        except Exception as e:  # never lose a whole run to one bad batch; retry one at a time
            print(f"Batch at {start} failed ({e}); retrying examples one by one")
            outputs = []
            for r in requests:
                try:
                    outputs.extend(pipeline.ask_batch([r]))
                except Exception as err:
                    outputs.append({"sql": "", "tables": [], "table_ids": [], "executed": False, "rows": [],
                                    "error": f"Pipeline error: {err}", "candidate_index": 0,
                                    "timings_ms": {}})
        for ex, out in zip(batch, outputs):
            gold = pipeline.executors[ex["db_id"]].execute(ex["query"])
            schema = schemas[ex["db_id"]]
            needed = gold_tables(ex["query"], schema)
            records.append({
                "db_id": ex["db_id"],
                "question": ex["question"],
                "gold_sql": ex["query"],
                "pred_sql": out["sql"],
                "tables_in_prompt": out["tables"],
                "tables_in_db": len(schema),
                "join": is_join_query(ex["query"]),
                "gold_ok": gold.ok,
                "valid": out["executed"],
                "exact_match": normalize_sql(out["sql"]) == normalize_sql(ex["query"]),
                "execution_match": bool(
                    gold.ok and out["executed"]
                    and results_match(out["rows"], gold.rows, ordered=has_order_by(ex["query"]))
                ),
                "table_recall": needed <= set(out["table_ids"]),
                "error": out["error"],
                "candidate_index": out.get("candidate_index", 0),
                "latency_ms": out["timings_ms"].get("total", 0.0),
            })

    scored = [r for r in records if r["gold_ok"]]  # a few reference queries fail on their own DB
    simple = [r for r in scored if not r["join"]]
    joins = [r for r in scored if r["join"]]
    latencies = [r["latency_ms"] for r in records]
    metrics = {
        "model_dir": args.model_dir,
        "split": args.split,
        "use_retrieval": use_retrieval,
        "top_k": args.top_k if use_retrieval else None,
        "candidates": args.candidates,
        "examples": len(records),
        "scored_examples": len(scored),
        "execution_accuracy": rate([r["execution_match"] for r in scored]),
        "exact_match": rate([r["exact_match"] for r in scored]),
        "valid_sql_rate": rate([r["valid"] for r in scored]),
        "execution_accuracy_simple": rate([r["execution_match"] for r in simple]),
        "execution_accuracy_join": rate([r["execution_match"] for r in joins]),
        "simple_count": len(simple),
        "join_count": len(joins),
        "table_recall": rate([r["table_recall"] for r in scored]) if use_retrieval else None,
        "avg_tables_in_prompt": round(mean(len(r["tables_in_prompt"]) for r in records), 2),
        "avg_tables_in_db": round(mean(r["tables_in_db"] for r in records), 2),
        "used_lower_candidate": rate([r["candidate_index"] > 0 for r in scored]),
        "latency_ms_mean": round(mean(latencies), 1),
        "latency_ms_p95": percentile(latencies, 95),
    }

    with open(os.path.join(args.output, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(args.output, "predictions.jsonl"), "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
