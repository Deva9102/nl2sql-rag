"""Evaluate the agent against the T5 model alone, on a sample of Spider's dev set.

    python scripts/evaluate_agent.py --spider-dir spider --sample 100 --output reports/agent

For each question it records:
  t5_execution_match     T5's first draft returns the right rows (no agent)
  agent_execution_match  the last SQL the agent ran successfully returns the right rows
  judge_correct          a Bedrock LLM judge says the agent's written answer matches the right rows
  attempts               how many queries the agent ran (above 1 means it corrected itself)
It also reports how often the judge agrees with execution match, as a check on the judge itself.

Uses the settings in nl2sql/config.py: NL2SQL_GENERATOR=sagemaker to use the deployed endpoint.
"""
import argparse
import json
import os
import random
import sys
import time
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nl2sql.agent import ask_agent  # noqa: E402
from nl2sql.config import get_settings  # noqa: E402
from nl2sql.data import load_spider_split, sqlite_path  # noqa: E402
from nl2sql.executor import QueryExecutor  # noqa: E402
from nl2sql.factory import build_pipeline  # noqa: E402
from nl2sql.judge import judge_answer  # noqa: E402
from nl2sql.metrics import has_order_by, results_match  # noqa: E402
from nl2sql.schema import load_spider_schemas  # noqa: E402


def rate(values):
    return round(sum(values) / len(values), 4) if values else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spider-dir", required=True)
    p.add_argument("--output", default="reports/agent")
    p.add_argument("--sample", type=int, default=100)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    os.makedirs(args.output, exist_ok=True)

    settings = get_settings()
    schemas = load_spider_schemas(os.path.join(args.spider_dir, "tables.json"))
    examples = load_spider_split(args.spider_dir, ["dev.json"], schemas)
    examples = random.Random(args.seed).sample(examples, min(args.sample, len(examples)))

    pipeline = build_pipeline(settings, connect=False)
    for db_id in sorted({e["db_id"] for e in examples}):
        url = f"sqlite:///{sqlite_path(args.spider_dir, db_id)}"
        pipeline.register_schema(schemas[db_id], QueryExecutor(url, timeout_s=10, row_limit=None))

    records = []
    for i, ex in enumerate(examples, 1):
        executor = pipeline.executors[ex["db_id"]]
        gold = executor.execute(ex["query"])
        if not gold.ok:
            continue
        ordered = has_order_by(ex["query"])

        draft = pipeline.ask(ex["question"], ex["db_id"])
        t5_match = draft["executed"] and results_match(draft["rows"], gold.rows, ordered)

        start = time.perf_counter()
        try:
            out = ask_agent(pipeline, settings, ex["question"], database=ex["db_id"])
            error = None
        except Exception as e:  # keep going; one throttled call shouldn't end the run
            out, error = {"answer": "", "final_sql": None, "attempts": []}, str(e)
        seconds = time.perf_counter() - start

        agent_match = False
        if out["final_sql"]:
            final = executor.execute(out["final_sql"])
            agent_match = final.ok and results_match(final.rows, gold.rows, ordered)
        verdict = judge_answer(ex["question"], gold.rows, out["answer"], settings.bedrock_model_id,
                               settings.aws_region) if out["answer"] else {"correct": False, "reason": error}

        records.append({
            "db_id": ex["db_id"], "question": ex["question"], "gold_sql": ex["query"],
            "t5_sql": draft["sql"], "agent_sql": out["final_sql"], "answer": out["answer"],
            "t5_execution_match": bool(t5_match), "agent_execution_match": bool(agent_match),
            "judge_correct": verdict["correct"], "judge_reason": verdict["reason"],
            "attempts": len(out["attempts"]), "seconds": round(seconds, 1), "error": error,
        })
        print(f"[{i}/{len(examples)}] t5={t5_match} agent={agent_match} judge={verdict['correct']} "
              f"attempts={len(out['attempts'])}", flush=True)

    fixed = [r for r in records if r["agent_execution_match"] and not r["t5_execution_match"]]
    metrics = {
        "examples": len(records),
        "t5_execution_accuracy": rate([r["t5_execution_match"] for r in records]),
        "agent_execution_accuracy": rate([r["agent_execution_match"] for r in records]),
        "judge_accuracy": rate([r["judge_correct"] for r in records]),
        "judge_agreement_with_execution": rate(
            [r["judge_correct"] == r["agent_execution_match"] for r in records]),
        "questions_fixed_by_agent": len(fixed),
        "self_correction_rate": rate([r["attempts"] > 1 for r in records]),
        "avg_attempts": round(mean(r["attempts"] for r in records), 2) if records else None,
        "avg_seconds": round(mean(r["seconds"] for r in records), 1) if records else None,
        "bedrock_model": settings.bedrock_model_id,
        "generator": settings.generator,
    }
    with open(os.path.join(args.output, "agent_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(args.output, "agent_predictions.jsonl"), "w") as f:
        for r in records:
            f.write(json.dumps(r, default=str) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
