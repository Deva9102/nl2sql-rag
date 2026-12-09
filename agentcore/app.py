"""Amazon Bedrock AgentCore Runtime entrypoint for the NL2SQL agent.

Request payload: {"prompt": "...", "database": "retail" (optional), "user_id": "..." (optional)}
AgentCore gives each conversation its own session ID; with NL2SQL_MEMORY_ID set, AgentCore Memory
stores the conversation so follow-up questions keep their context.

The heavy pieces run elsewhere: SQL drafting on the SageMaker endpoint, embeddings and the LLM on
Bedrock. This container only holds the tools, guardrails and database connections.
"""
import logging
import os

from bedrock_agentcore import BedrockAgentCoreApp

from nl2sql.agent import ask_agent
from nl2sql.config import get_settings
from nl2sql.factory import build_pipeline

os.environ.setdefault("NL2SQL_GENERATOR", "sagemaker")
os.environ.setdefault("NL2SQL_EMBEDDER", "bedrock")
logging.basicConfig(level=logging.INFO, format="%(message)s")

settings = get_settings()
pipeline = build_pipeline(settings)  # connects databases and builds the retrieval index once per container
app = BedrockAgentCoreApp()


@app.entrypoint
def invoke(payload, context=None):
    question = (payload.get("prompt") or "").strip()
    if not question:
        return {"error": "Send a question in the 'prompt' field."}
    session_id = getattr(context, "session_id", None) or payload.get("session_id")
    return ask_agent(
        pipeline, settings, question,
        database=payload.get("database"),
        session_id=session_id,
        actor_id=payload.get("user_id", "default-user"),
    )


if __name__ == "__main__":
    app.run()
