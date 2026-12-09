"""Print a markdown table comparing evaluation runs.

    python scripts/compare_runs.py baseline=reports/t5-baseline rag=reports/t5-rag
"""
import json
import os
import sys

COLUMNS = [
    ("Execution accuracy", "execution_accuracy"),
    ("Simple queries", "execution_accuracy_simple"),
    ("JOIN queries", "execution_accuracy_join"),
    ("Exact match", "exact_match"),
    ("Valid SQL", "valid_sql_rate"),
    ("Table recall", "table_recall"),
    ("Tables in prompt", "avg_tables_in_prompt"),
]


def fmt(key, value):
    if value is None:
        return "–"
    if key == "avg_tables_in_prompt":
        return f"{value:.1f}"
    return f"{value * 100:.2f}%"


def main(argv):
    if not argv:
        sys.exit(__doc__)
    runs = []
    for arg in argv:
        label, _, path = arg.partition("=")
        if not path:
            label, path = os.path.basename(arg.rstrip("/")), arg
        with open(os.path.join(path, "metrics.json")) as f:
            runs.append((label, json.load(f)))

    print("| Run | " + " | ".join(name for name, _ in COLUMNS) + " |")
    print("|---|" + "---|" * len(COLUMNS))
    for label, m in runs:
        print(f"| {label} | " + " | ".join(fmt(k, m.get(k)) for _, k in COLUMNS) + " |")

    if len(runs) >= 2:
        base, best = runs[0][1], runs[-1][1]
        gain = (best["execution_accuracy"] - base["execution_accuracy"]) * 100
        print(f"\n{runs[-1][0]} vs {runs[0][0]}: {gain:+.2f} percentage points execution accuracy "
              f"on {best['scored_examples']} {best['split']} examples.")


if __name__ == "__main__":
    main(sys.argv[1:])
