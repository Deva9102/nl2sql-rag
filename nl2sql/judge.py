"""LLM-as-a-judge: a Bedrock model grades whether the agent's plain-English answer is right.

Execution accuracy checks the SQL. The judge checks the answer a person actually reads: it compares
the agent's reply to the rows the reference query returns, so a correct query with a wrong summary
still fails.
"""
from __future__ import annotations

import json
import re

from .aws import bedrock_converse

JUDGE_SYSTEM = "You grade answers from a data assistant. Reply with JSON only."

JUDGE_PROMPT = """Question: {question}

Correct result (rows returned by the reference SQL query, may be truncated):
{gold_rows}

Assistant's answer:
{answer}

Does the assistant's answer state the same facts as the correct result? Ignore wording, formatting,
rounding to 2 decimals and the order of items unless the question asks for an order.
Reply as JSON: {{"correct": true or false, "reason": "<one sentence>"}}"""


def judge_answer(question: str, gold_rows, answer: str, model_id: str, region: str | None = None,
                 client=None, max_rows: int = 30) -> dict:
    rows = json.dumps([list(r) for r in gold_rows[:max_rows]], default=str)
    if len(gold_rows) > max_rows:
        rows += f"\n... {len(gold_rows) - max_rows} more rows"
    reply = bedrock_converse(
        JUDGE_PROMPT.format(question=question, gold_rows=rows, answer=answer),
        model_id=model_id, region=region, system=JUDGE_SYSTEM, max_tokens=200, client=client,
    )
    match = re.search(r"\{.*\}", reply, re.DOTALL)
    try:
        verdict = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        verdict = {}
    return {"correct": bool(verdict.get("correct", False)), "reason": verdict.get("reason", reply.strip()[:200])}
