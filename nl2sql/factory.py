"""Builds the pipeline from settings, so the API, the agent and the MCP server share one setup.

    NL2SQL_GENERATOR=local      T5 runs in this process (needs torch)
    NL2SQL_GENERATOR=sagemaker  T5 runs on the SageMaker endpoint NL2SQL_SAGEMAKER_ENDPOINT
    NL2SQL_EMBEDDER=local       Sentence-Transformers embeddings (needs torch)
    NL2SQL_EMBEDDER=bedrock     Amazon Titan embeddings on Bedrock
"""
from __future__ import annotations

import json
import logging
import os
import tempfile

from .config import Settings
from .pipeline import NL2SQLPipeline
from .retriever import SchemaRetriever

log = logging.getLogger("nl2sql.factory")


def build_generator(settings: Settings):
    if settings.generator == "sagemaker":
        from .aws import SageMakerGenerator

        return SageMakerGenerator(settings.sagemaker_endpoint, region=settings.aws_region,
                                  num_beams=settings.num_beams, max_output_len=settings.max_output_len)
    if settings.generator == "local":
        from .model import SQLGenerator

        return SQLGenerator(settings.model_dir, max_input_len=settings.max_input_len,
                            max_output_len=settings.max_output_len, num_beams=settings.num_beams)
    raise ValueError(f"NL2SQL_GENERATOR must be 'local' or 'sagemaker', not '{settings.generator}'.")


def build_embedder(settings: Settings):
    if settings.embedder == "bedrock":
        from .aws import BedrockEmbedder

        return BedrockEmbedder(settings.bedrock_embed_model, region=settings.aws_region)
    if settings.embedder == "local":
        from .retriever import load_embedder

        return load_embedder(settings.embed_model)
    raise ValueError(f"NL2SQL_EMBEDDER must be 'local' or 'bedrock', not '{settings.embedder}'.")


def demo_databases() -> dict[str, str]:
    """Build the retail demo database if no databases are configured."""
    from .demo_db import create_demo_db

    path = os.path.join(tempfile.gettempdir(), "nl2sql-demo", "retail.sqlite")
    if not os.path.exists(path):
        create_demo_db(path)
    return {"retail": f"sqlite:///{path}"}


def build_pipeline(settings: Settings, connect: bool = True) -> NL2SQLPipeline:
    retriever = SchemaRetriever(build_embedder(settings), top_k=settings.top_k)
    pipeline = NL2SQLPipeline(
        build_generator(settings), retriever, use_retrieval=True,
        row_limit=settings.row_limit, timeout_s=settings.query_timeout_s,
    )
    if connect:
        for name, url in (settings.databases or demo_databases()).items():
            try:
                schema = pipeline.register_database(name, url)
                log.info(json.dumps({"event": "database_registered", "database": name, "tables": len(schema)}))
            except Exception as e:  # one bad connection string shouldn't stop the service
                log.error(json.dumps({"event": "database_failed", "database": name, "error": str(e)}))
    return pipeline
