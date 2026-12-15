"""Paired significance test between two evaluation runs on the same questions.

    python scripts/significance.py reports/t5-baseline reports/t5-rag

Uses McNemar's exact test: only questions where the two runs disagree count. A p-value
below 0.05 means the difference is unlikely to be chance.
"""
import json
import os
import sys
from math import comb


def load(path):
    with open(os.path.join(path, "predictions.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    return {(r["db_id"], r["question"], r["gold_sql"]): r for r in rows if r.get("gold_ok", True)}


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact p-value for b vs c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main(argv):
    if len(argv) != 2:
        sys.exit(__doc__)
    a, b = load(argv[0]), load(argv[1])
    keys = a.keys() & b.keys()
    only_b = sum(b[k]["execution_match"] and not a[k]["execution_match"] for k in keys)
    only_a = sum(a[k]["execution_match"] and not b[k]["execution_match"] for k in keys)
    name_a, name_b = (os.path.basename(p.rstrip("/")) for p in argv)
    p = mcnemar_exact(only_a, only_b)
    print(f"{len(keys)} shared questions")
    print(f"right only with {name_b}: {only_b} | right only with {name_a}: {only_a}")
    print(f"net difference: {only_b - only_a:+d} questions ({(only_b - only_a) / len(keys) * 100:+.2f} points)")
    print(f"McNemar exact p-value: {p:.4f} -> "
          + ("significant at 0.05" if p < 0.05 else "not significant at 0.05 (could be chance)"))


if __name__ == "__main__":
    main(sys.argv[1:])
