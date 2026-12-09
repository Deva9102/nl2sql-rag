"""AWS-backed building blocks that slot into the same pipeline as the local ones.

SageMakerGenerator  same interface as model.SQLGenerator, but the T5 model runs on a SageMaker endpoint
BedrockEmbedder     same interface as a SentenceTransformer, but embeddings come from Amazon Titan on Bedrock
bedrock_converse    one-shot call to a Bedrock chat model (used by the LLM judge)
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from typing import Sequence

import boto3
import numpy as np

from .guardrails import normalize_generated_sql


class SageMakerGenerator:
    """Sends prompts to the fine-tuned T5 model hosted on a SageMaker real-time or serverless endpoint."""

    def __init__(
        self,
        endpoint_name: str,
        region: str | None = None,
        num_beams: int = 5,
        max_output_len: int = 128,
        batch_size: int = 8,
        client=None,
    ):
        self.endpoint_name = endpoint_name
        self.model_name = f"sagemaker:{endpoint_name}"
        self.num_beams = num_beams
        self.max_output_len = max_output_len
        self.batch_size = batch_size
        self.client = client or boto3.client("sagemaker-runtime", region_name=region)

    def generate(self, prompts: Sequence[str]) -> list[str]:
        outputs: list[str] = []
        for start in range(0, len(prompts), self.batch_size):
            body = {
                "inputs": list(prompts[start : start + self.batch_size]),
                "parameters": {"num_beams": self.num_beams, "max_length": self.max_output_len},
            }
            response = self.client.invoke_endpoint(
                EndpointName=self.endpoint_name,
                ContentType="application/json",
                Accept="application/json",
                Body=json.dumps(body),
            )
            result = json.loads(response["Body"].read())
            outputs.extend(normalize_generated_sql(s) for s in result["sql"])
        return outputs


class BedrockEmbedder:
    """Amazon Titan Text Embeddings V2, exposed with SentenceTransformer's encode() signature."""

    def __init__(self, model_id: str = "amazon.titan-embed-text-v2:0", region: str | None = None,
                 dimensions: int = 512, max_workers: int = 8, client=None):
        self.model_id = model_id
        self.dimensions = dimensions
        self.max_workers = max_workers
        self.client = client or boto3.client("bedrock-runtime", region_name=region)

    def _embed(self, text: str) -> list[float]:
        response = self.client.invoke_model(
            modelId=self.model_id,
            contentType="application/json",
            accept="application/json",
            body=json.dumps({"inputText": text, "dimensions": self.dimensions, "normalize": True}),
        )
        return json.loads(response["body"].read())["embedding"]

    def encode(self, texts, normalize_embeddings: bool = True, **_) -> np.ndarray:
        texts = list(texts)
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            vectors = np.asarray(list(pool.map(self._embed, texts)), dtype="float32")
        if normalize_embeddings and len(vectors):
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / np.where(norms == 0, 1, norms)
        return vectors


def bedrock_converse(prompt: str, model_id: str, region: str | None = None, system: str | None = None,
                     max_tokens: int = 512, client=None) -> str:
    """Single-turn call through the Bedrock Converse API; returns the reply text."""
    client = client or boto3.client("bedrock-runtime", region_name=region)
    kwargs = {
        "modelId": model_id,
        "messages": [{"role": "user", "content": [{"text": prompt}]}],
        "inferenceConfig": {"maxTokens": max_tokens, "temperature": 0},
    }
    if system:
        kwargs["system"] = [{"text": system}]
    response = client.converse(**kwargs)
    return "".join(block.get("text", "") for block in response["output"]["message"]["content"])
