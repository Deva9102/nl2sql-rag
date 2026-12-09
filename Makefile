SPIDER ?= spider
MODEL  ?= t5-base
# AWS: make sm-train BUCKET=nl2sql-yourname ROLE=arn:aws:iam::123456789012:role/NL2SQLSageMakerRole
BUCKET ?=
ROLE   ?=
MODEL_DATA ?=

.PHONY: install test demo-db train-baseline train-rag eval-baseline eval-rag compare api ui docker \
	sm-train sm-train-baseline sm-deploy sm-test sm-delete agentcore-build mcp eval-agent

install:
	pip install -r requirements.txt pytest

test:
	pytest -q

demo-db:
	python scripts/make_demo_db.py data/retail.sqlite

train-baseline:
	python -m nl2sql.train --spider-dir $(SPIDER) --model $(MODEL) --output-dir models/t5-baseline --no-retrieval

train-rag:
	python -m nl2sql.train --spider-dir $(SPIDER) --model $(MODEL) --output-dir models/t5-rag

eval-baseline:
	python -m nl2sql.evaluate --spider-dir $(SPIDER) --model-dir models/t5-baseline/best --output reports/t5-baseline --no-retrieval

eval-rag:
	python -m nl2sql.evaluate --spider-dir $(SPIDER) --model-dir models/t5-rag/best --output reports/t5-rag

compare:
	python scripts/compare_runs.py baseline=reports/t5-baseline rag=reports/t5-rag

api:
	NL2SQL_DATABASES='{"retail": "sqlite:///data/retail.sqlite"}' uvicorn api.main:app --reload --port 8000

ui:
	streamlit run app/streamlit_app.py

docker:
	docker compose up --build

# ---- AWS ----------------------------------------------------------------------------
sm-train:
	python scripts/sagemaker_train.py --bucket $(BUCKET) --role-arn $(ROLE)

sm-train-baseline:
	python scripts/sagemaker_train.py --bucket $(BUCKET) --role-arn $(ROLE) --baseline

sm-deploy:
	python scripts/sagemaker_deploy.py --model-data $(MODEL_DATA) --role-arn $(ROLE) --serverless

sm-test:
	python scripts/sagemaker_deploy.py --test

sm-delete:
	python scripts/sagemaker_deploy.py --delete

agentcore-build:
	bash scripts/prepare_agentcore.sh

mcp:
	python -m mcp_server.server

eval-agent:
	NL2SQL_GENERATOR=sagemaker python scripts/evaluate_agent.py --spider-dir $(SPIDER) --sample 100 --output reports/agent
