"""HTTP API for the NL2SQL pipeline.

    uvicorn api.main:app --port 8000

Databases to connect at startup come from NL2SQL_DATABASES, a JSON object of
{"name": "sqlalchemy-url"}; without it the demo retail database is used.
Set NL2SQL_API_KEY to require an X-API-Key header.

POST /query  the fine-tuned T5 pipeline: one question, one SQL query
POST /agent  the Bedrock agent: plans, runs queries, fixes its own errors, answers in words
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from nl2sql import __version__
from nl2sql.config import get_settings
from nl2sql.factory import build_pipeline
from nl2sql.pipeline import NL2SQLPipeline, UnknownDatabaseError

settings = get_settings()
logging.basicConfig(level=settings.log_level, format="%(message)s")
log = logging.getLogger("nl2sql.api")
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["pipeline"] = build_pipeline(settings)  # local T5 or SageMaker endpoint, per settings
    yield
    state.clear()


app = FastAPI(title="NL2SQL API", version=__version__, lifespan=lifespan)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["x-request-id"] = request_id
    log.info(json.dumps({
        "event": "request",
        "request_id": request_id,
        "method": request.method,
        "path": request.url.path,
        "status": response.status_code,
        "latency_ms": round((time.perf_counter() - start) * 1000, 1),
    }))
    return response


def require_api_key(x_api_key: str | None = Header(default=None)):
    if settings.api_key and x_api_key != settings.api_key:
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key header.")


def get_pipeline() -> NL2SQLPipeline:
    pipeline = state.get("pipeline")
    if pipeline is None:
        raise HTTPException(status_code=503, detail="The model is still loading. Try again in a moment.")
    return pipeline


class QueryRequest(BaseModel):
    database: str
    question: str = Field(min_length=3, max_length=500)
    execute: bool = True


class AgentRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    database: str | None = None
    session_id: str | None = Field(default=None, description="Reuse to keep conversation memory")


class RegisterRequest(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9_\-]{1,64}$")
    url: str


@app.get("/health")
def health():
    pipeline = state.get("pipeline")
    return {
        "status": "ok" if pipeline else "loading",
        "version": __version__,
        "generator": settings.generator,
        "model": settings.sagemaker_endpoint if settings.generator == "sagemaker" else settings.model_dir,
        "databases": sorted(pipeline.schemas) if pipeline else [],
    }


@app.get("/databases", dependencies=[Depends(require_api_key)])
def list_databases(pipeline: NL2SQLPipeline = Depends(get_pipeline)):
    return [{"name": name, "tables": len(s)} for name, s in sorted(pipeline.schemas.items())]


@app.get("/databases/{name}/schema", dependencies=[Depends(require_api_key)])
def get_schema(name: str, pipeline: NL2SQLPipeline = Depends(get_pipeline)):
    if name not in pipeline.schemas:
        raise HTTPException(status_code=404, detail=f"No database named '{name}'.")
    return pipeline.schemas[name].to_dict()


@app.post("/databases", status_code=201, dependencies=[Depends(require_api_key)])
def register_database(body: RegisterRequest, pipeline: NL2SQLPipeline = Depends(get_pipeline)):
    if not settings.allow_register:
        raise HTTPException(status_code=403,
                            detail="Adding databases over the API is off. Set NL2SQL_ALLOW_REGISTER=true to allow it.")
    try:
        schema = pipeline.register_database(body.name, body.url)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Couldn't connect to '{body.name}': {e}") from e
    return {"name": body.name, "tables": [t.name for t in schema.tables]}


@app.post("/query", dependencies=[Depends(require_api_key)])
def query(body: QueryRequest, pipeline: NL2SQLPipeline = Depends(get_pipeline)):
    try:
        result = pipeline.ask(body.question, body.database, execute=body.execute)
    except UnknownDatabaseError:
        raise HTTPException(status_code=404, detail=f"No database named '{body.database}'. "
                                                    "GET /databases lists the connected ones.")
    result.pop("table_ids", None)
    return result


@app.post("/agent", dependencies=[Depends(require_api_key)])
def agent(body: AgentRequest, pipeline: NL2SQLPipeline = Depends(get_pipeline)):
    if body.database and body.database not in pipeline.schemas:
        raise HTTPException(status_code=404, detail=f"No database named '{body.database}'.")
    from nl2sql.agent import ask_agent  # needs strands-agents and Bedrock access

    try:
        return ask_agent(pipeline, settings, body.question, database=body.database, session_id=body.session_id)
    except Exception as e:
        log.error(json.dumps({"event": "agent_failed", "error": str(e)}))
        raise HTTPException(status_code=502, detail=f"The agent couldn't finish: {e}") from e
