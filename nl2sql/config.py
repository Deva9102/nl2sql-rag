"""Runtime settings, read from environment variables so the same code runs locally and on AWS."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    # Where SQL generation runs: "local" loads the T5 model in-process,
    # "sagemaker" calls the model deployed on a SageMaker endpoint.
    generator: str = field(default_factory=lambda: _env("NL2SQL_GENERATOR", "local"))
    model_dir: str = field(default_factory=lambda: _env("NL2SQL_MODEL_DIR", "models/t5-rag/best"))
    sagemaker_endpoint: str = field(default_factory=lambda: _env("NL2SQL_SAGEMAKER_ENDPOINT", "nl2sql-t5"))

    # Where table embeddings come from: "local" Sentence-Transformers or "bedrock" Titan embeddings.
    embedder: str = field(default_factory=lambda: _env("NL2SQL_EMBEDDER", "local"))
    embed_model: str = field(
        default_factory=lambda: _env("NL2SQL_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )
    bedrock_embed_model: str = field(
        default_factory=lambda: _env("NL2SQL_BEDROCK_EMBED_MODEL", "amazon.titan-embed-text-v2:0")
    )

    # The LLM that drives the agent and judges answers.
    bedrock_model_id: str = field(
        default_factory=lambda: _env("NL2SQL_BEDROCK_MODEL_ID", "us.anthropic.claude-sonnet-4-20250514-v1:0")
    )
    aws_region: str = field(
        default_factory=lambda: os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "us-east-1"
    )
    memory_id: str | None = field(default_factory=lambda: os.getenv("NL2SQL_MEMORY_ID") or None)

    top_k: int = field(default_factory=lambda: int(_env("NL2SQL_TOP_K", "4")))
    num_beams: int = field(default_factory=lambda: int(_env("NL2SQL_NUM_BEAMS", "5")))
    max_input_len: int = field(default_factory=lambda: int(_env("NL2SQL_MAX_INPUT_LEN", "512")))
    max_output_len: int = field(default_factory=lambda: int(_env("NL2SQL_MAX_OUTPUT_LEN", "128")))
    row_limit: int = field(default_factory=lambda: int(_env("NL2SQL_ROW_LIMIT", "200")))
    query_timeout_s: float = field(default_factory=lambda: float(_env("NL2SQL_QUERY_TIMEOUT", "5")))
    api_key: str | None = field(default_factory=lambda: os.getenv("NL2SQL_API_KEY") or None)
    allow_register: bool = field(default_factory=lambda: _env_bool("NL2SQL_ALLOW_REGISTER", False))
    log_level: str = field(default_factory=lambda: _env("NL2SQL_LOG_LEVEL", "INFO"))
    # JSON object of {"name": "sqlalchemy-url"}. Empty means: build and connect the demo retail database.
    databases: dict[str, str] = field(
        default_factory=lambda: json.loads(os.getenv("NL2SQL_DATABASES", "{}") or "{}")
    )


def get_settings() -> Settings:
    return Settings()
