# NL2SQL: a retrieval-augmented T5 model and a SQL agent on AWS

Ask a relational database a question in plain English and get back the answer, the SQL behind it and the rows. The project has two layers:

- **A fine-tuned text-to-SQL model.** T5 trained on Spider on SageMaker, with a retrieval layer (embeddings + FAISS) that shows it only the tables that matter. It drafts SQL fast and cheaply from a SageMaker endpoint.
- **A data-analyst agent.** A Bedrock LLM built with Strands Agents uses that model as a tool: it drafts SQL, runs it, reads errors or odd results, fixes the query and answers in words. It runs on Amazon Bedrock AgentCore Runtime with AgentCore Memory for follow-up questions, and the same tools are exposed over MCP.

Guardrails make sure only read-only queries ever run, and both layers are evaluated: execution accuracy for SQL, and an LLM-as-a-judge on Bedrock for the agent's written answers.

## Architecture on AWS

```mermaid
flowchart LR
    U[User] --> UI[Streamlit / API]
    UI --> AG[Agent on AgentCore Runtime<br/>Strands + Bedrock LLM]
    AG <--> MEM[(AgentCore Memory)]
    AG --> T[Tools: list_databases, get_schema,<br/>draft_sql, run_sql]
    T --> R[Retrieve tables<br/>Titan embeddings + FAISS]
    R --> SM[T5 on SageMaker endpoint]
    T --> G[Guardrails: read-only SELECT]
    G --> DB[(Database)]
    S3[(S3: data, models, reports)] --> TJ[SageMaker training job]
    TJ --> S3
    S3 --> SM
```

| AWS service | What it does here |
|---|---|
| Amazon S3 | Holds the Spider dataset, trained models and evaluation reports |
| SageMaker training jobs | Fine-tune and evaluate T5 on a GPU (`ml.g5.xlarge`), logs in CloudWatch |
| SageMaker endpoints | Serve T5 (serverless or real-time) |
| Amazon Bedrock | The agent's LLM, Titan embeddings for retrieval, the LLM judge |
| Bedrock AgentCore Runtime | Hosts the agent as a managed, session-isolated service |
| Bedrock AgentCore Memory | Keeps conversation context across turns |
| IAM | Least-privilege roles for training, the endpoint and the agent (`aws/iam/`) |
| CloudWatch | Training logs, endpoint metrics, agent traces |

## How the text-to-SQL model works

```mermaid
flowchart LR
    Q[Question] --> R[Retrieve tables<br/>Sentence-Transformers + FAISS]
    S[(Database schema)] --> R
    R --> P[Build prompt<br/>question + retrieved tables]
    P --> G[Generate SQL<br/>fine-tuned T5]
    G --> V[Guardrails<br/>single read-only SELECT]
    V --> E[Execute<br/>read-only, timeout, row limit]
    E --> A[SQL + results]
```

1. **Schema indexing.** Each table (name plus column names) is embedded with `all-MiniLM-L6-v2` and stored in a FAISS inner-product index, one index per database. Live databases are introspected through SQLAlchemy, including primary and foreign keys.
2. **Retrieval.** The question is embedded and the top-k tables are retrieved. Tables joined by a foreign key to the top results are added so the model can still write JOINs. Small schemas are passed whole.
3. **Generation.** T5 reads `translate to SQL: <question>` followed by the retrieved tables, with types and `[PK]` / `[FK -> table.column]` markers, and generates SQL with beam search.
4. **Guardrails.** `sqlglot` parses the output; anything other than a single SELECT (or UNION, INTERSECT, EXCEPT) is blocked before it reaches the database.
5. **Execution.** SQLite files open read-only and long queries are interrupted. PostgreSQL queries run in a READ ONLY transaction with a statement timeout. Results are capped at a row limit.

## Results

Measured on Spider's dev set: 1,034 questions over 20 databases that never appear in training. Fill this table in from `make compare` after training.

| Run | Execution accuracy | Simple queries | JOIN queries | Exact match | Valid SQL | Table recall |
|---|---|---|---|---|---|---|
| T5-base, full schema | – | – | – | – | – | – |
| T5-base + retrieval | – | – | – | – | – | – |

Agent results on a 100-question sample of the same dev set, from `make eval-agent`:

| | T5 alone | Agent (T5 + Bedrock LLM) |
|---|---|---|
| Execution accuracy | – | – |
| LLM judge: answer correct | n/a | – |
| Questions the agent fixed after T5 got them wrong | n/a | – |
| Judge agreement with execution match | n/a | – |

*Execution accuracy* counts a prediction as correct when it returns the same rows as the reference query (row order only matters when the reference uses ORDER BY). *Table recall* is the share of questions where every table the answer needs made it into the prompt.

## Quickstart

```bash
pip install -r requirements.txt pytest
make test            # unit tests, no model needed
make demo-db         # builds data/retail.sqlite, a small store database
```

### Train and evaluate (GPU)

Download [Spider](https://yale-lily.github.io/spider) and unzip it to `spider/`. The easiest route is `notebooks/train_and_evaluate.ipynb` on Colab. Locally:

```bash
make train-baseline train-rag     # two models: full schema vs retrieval
make eval-baseline eval-rag       # writes reports/*/metrics.json and predictions.jsonl
make compare                      # markdown table of the two runs
```

Training uses AdamW with linear warmup and decay, gradient accumulation (effective batch size 32), gradient checkpointing, gradient clipping and mixed precision (bfloat16 where the GPU supports it, otherwise float16 with loss scaling). The best checkpoint by validation loss is kept. Pass `--model google/flan-t5-large` (or any seq2seq checkpoint) to try a bigger model.

### Serve it

```bash
make api    # FastAPI on :8000, with data/retail.sqlite connected
make ui     # Streamlit on :8501
```

```bash
curl -X POST localhost:8000/query -H 'Content-Type: application/json' \
  -d '{"database": "retail", "question": "How many customers live in Boston?"}'
```

The response holds the SQL, the tables retrieved, the rows, any error, and per-stage timings (retrieve, generate, execute).

Or run both with Docker:

```bash
docker compose up --build
```

## Run it on AWS

One-time setup, in this order:

1. **Request quotas** in Service Quotas: "ml.g5.xlarge for training job usage" for SageMaker. New accounts often start at zero.
2. **Turn on Bedrock model access** in the Bedrock console for the agent model (Claude Sonnet or Amazon Nova) and Titan Text Embeddings V2.
3. **Create the S3 bucket and IAM roles.** `aws/iam/` has a trust policy and a permissions policy for the SageMaker role (replace `BUCKET_NAME`) and the extra permissions the agent needs (Bedrock, the endpoint, AgentCore Memory).
4. **Upload Spider:** `aws s3 sync spider/ s3://<bucket>/spider/`

Then:

```bash
# 1. Train + evaluate on SageMaker (prints the model and report locations when done)
make sm-train BUCKET=<bucket> ROLE=<sagemaker-role-arn>
make sm-train-baseline BUCKET=<bucket> ROLE=<sagemaker-role-arn>   # for the before/after comparison

# 2. Serve T5 from a serverless SageMaker endpoint and smoke-test it
make sm-deploy MODEL_DATA=s3://<bucket>/training-output/<job>/output/model.tar.gz ROLE=<sagemaker-role-arn>

# 3. Try the agent locally against AWS (Bedrock LLM + SageMaker endpoint)
export NL2SQL_GENERATOR=sagemaker NL2SQL_EMBEDDER=bedrock
make api   # then POST /agent, or open the Streamlit app and pick "Agent"

# 4. Deploy the agent to AgentCore Runtime
pip install bedrock-agentcore-starter-toolkit
make agentcore-build && cd build/agentcore
agentcore configure -e app.py -r us-east-1
agentcore launch      # pass NL2SQL_SAGEMAKER_ENDPOINT and NL2SQL_MEMORY_ID as environment variables

# 5. Evaluate the agent with execution match + LLM-as-a-judge
make eval-agent

# 6. Stop paying for the endpoint when you're done
make sm-delete
```

For AgentCore Memory, create a memory resource (console, CLI or `MemoryClient.create_memory`) and set its ID as `NL2SQL_MEMORY_ID`. Attach `aws/iam/agent-permissions.json` to the AgentCore execution role so the agent can call Bedrock, the endpoint and Memory. The AgentCore CLI changes often; check `agentcore --help` for the current flags.

### The agent

`nl2sql/agent.py` builds a Strands agent on a Bedrock model with four tools, defined once in `nl2sql/tools.py`:

| Tool | Does |
|---|---|
| `list_databases` | Lists connected databases and their tables |
| `get_schema` | Shows every table, column, type and key |
| `draft_sql` | Asks the fine-tuned T5 model (with retrieval) for a first draft |
| `run_sql` | Runs a query through the guardrails and returns a sample of rows |

The agent drafts with T5, runs the query, and if it errors, returns nothing or looks wrong, reads the schema and repairs the SQL itself, up to three attempts. It reports only numbers that came back from `run_sql`. Every attempt is returned to the caller, so you can see how it got its answer.

### MCP

`mcp_server/server.py` exposes the same four tools as an MCP server: `make mcp` for stdio (Claude Desktop, Claude Code or any MCP client), or `python -m mcp_server.server --http` for streamable HTTP, the transport AgentCore Runtime uses to host MCP servers.

## Connect your own database

Set `NL2SQL_DATABASES` to a JSON object of names and SQLAlchemy URLs. The schema is read and indexed at startup, with no retraining.

```bash
export NL2SQL_DATABASES='{"sales": "postgresql+psycopg2://reader:pw@db.internal/sales"}'
```

Use a database user with read-only rights; the guardrails are a second line of defense, not the first. Install the driver for your database (`psycopg2-binary` for PostgreSQL).

| Variable | Default | What it does |
|---|---|---|
| `NL2SQL_MODEL_DIR` | `models/t5-rag/best` | Trained model to load |
| `NL2SQL_DATABASES` | `{}` | Databases to connect at startup |
| `NL2SQL_TOP_K` | `4` | Tables retrieved per question |
| `NL2SQL_ROW_LIMIT` | `200` | Maximum rows returned |
| `NL2SQL_QUERY_TIMEOUT` | `5` | Seconds before a query is stopped |
| `NL2SQL_API_KEY` | unset | When set, requests need an `X-API-Key` header |
| `NL2SQL_ALLOW_REGISTER` | `false` | Allow `POST /databases` to add connections at runtime |

## API

| Method | Path | Does |
|---|---|---|
| GET | `/health` | Status, model and connected databases |
| GET | `/databases` | Connected databases and table counts |
| GET | `/databases/{name}/schema` | Tables, columns and keys |
| POST | `/databases` | Connect a database (off unless `NL2SQL_ALLOW_REGISTER=true`) |
| POST | `/query` | `{database, question, execute}` → SQL, tables, rows, timings |
| POST | `/agent` | `{question, database, session_id}` → written answer, final SQL, every attempt |

Every request is logged as one JSON line with a request ID and latency; every query also logs the tables retrieved, whether it passed the guardrails and per-stage timings.

## Project layout

```
nl2sql/
  schema.py      Spider tables.json loader and live database introspection
  retriever.py   Sentence-Transformer embeddings + FAISS table retrieval
  prompt.py      Prompt format the model is trained on
  model.py       T5 loading, SQL token fix, batched generation
  guardrails.py  Read-only SQL validation with sqlglot
  executor.py    Read-only execution with timeouts and row limits
  pipeline.py    LangChain chain: retrieve → prompt → generate → guard → execute
  aws.py         SageMaker endpoint client, Bedrock Titan embedder, Bedrock Converse
  tools.py       Agent tools: list_databases, get_schema, draft_sql, run_sql
  agent.py       Strands agent on Bedrock, AgentCore Memory session manager
  judge.py       LLM-as-a-judge on Bedrock
  factory.py     Builds the pipeline from settings (local or AWS)
  data.py        Spider dataset and collation for training
  train.py       Fine-tuning script
  evaluate.py    Execution accuracy, exact match, table recall, latency
sagemaker/       Training entry script and endpoint handler
agentcore/       AgentCore Runtime entrypoint
mcp_server/      MCP server for the agent tools
aws/iam/         IAM policies
api/main.py      FastAPI service (/query for T5, /agent for the agent)
app/             Streamlit demo
scripts/         SageMaker train/deploy, agent evaluation, demo database, run comparison
notebooks/       Colab training and evaluation
tests/           Unit tests (CI runs them on every push)
```

## Design notes

- **Why retrieval.** T5 reads at most 512 tokens. Several Spider databases, and most real ones, have schemas longer than that, so a full-schema prompt silently cuts tables off. Retrieval keeps the prompt to the tables that matter.
- **Training with retrieval.** Training prompts contain the retrieved tables plus the tables the reference query uses, so the model never learns to write SQL against a table it can't see. Evaluation prompts contain only what retrieval returns, as in production.
- **T5 and SQL symbols.** T5's vocabulary has no token for `<`, `{` or `}`, so out of the box it can't write `price < 10`. They are added to the tokenizer before fine-tuning.
- **Honest evaluation.** The dev set's databases never appear in training, failed queries never count as matches, and row order is ignored unless the query sorts.

## Limitations

- The model is trained on Spider's SQLite-flavored SQL. Other databases work for standard SQL, but dialect-specific functions may fail.
- The T5 endpoint answers each question on its own; follow-up questions need the agent with AgentCore Memory.
- The agent costs more per question than T5 alone (several Bedrock calls), so the API offers both.
- Spider's databases are small and clean. Messy production schemas with cryptic column names will need better table and column descriptions to retrieve well.
