#!/usr/bin/env bash
# Assemble a self-contained folder for the AgentCore starter toolkit to build and deploy.
#   bash scripts/prepare_agentcore.sh && cd build/agentcore
#   agentcore configure -e app.py -r us-east-1
#   agentcore launch --env NL2SQL_SAGEMAKER_ENDPOINT=nl2sql-t5 --env NL2SQL_MEMORY_ID=<memory-id>
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/build/agentcore"
rm -rf "$OUT" && mkdir -p "$OUT"
cp "$ROOT/agentcore/app.py" "$ROOT/agentcore/requirements.txt" "$OUT/"
cp -r "$ROOT/nl2sql" "$OUT/"
find "$OUT" -name "__pycache__" -type d -prune -exec rm -rf {} +
# torch-only modules are not needed in the agent container
rm -f "$OUT/nl2sql/train.py" "$OUT/nl2sql/evaluate.py"
echo "Ready: $OUT"
