"""A data-analyst agent: a Bedrock LLM that plans, calls the NL2SQL tools and fixes its own mistakes.

The fine-tuned T5 model drafts SQL quickly and cheaply. The LLM decides what to ask it, runs the
query, reads errors or suspicious results, repairs the SQL when needed, and answers in plain English.
"""
from __future__ import annotations

from strands import Agent, tool
from strands.models import BedrockModel

from .config import Settings
from .tools import NL2SQLToolkit

SYSTEM_PROMPT = """You are a careful data analyst who answers questions by querying SQL databases.

How to work:
1. If you don't know which database to use, call list_databases.
2. Call draft_sql with the database and the user's question. A fine-tuned text-to-SQL model writes a first draft.
3. Call run_sql with that SQL.
4. If run_sql returns an error, no rows when rows are expected, or results that don't fit the question,
   call get_schema, fix the SQL yourself and run it again. Stop after 3 attempts and explain what went wrong.
5. For questions with several parts, query each part separately, then combine the answers.

Rules:
- Only report numbers and names that appear in run_sql results. Never guess.
- Queries are read-only. Never try to change data.
- Answer in a few plain sentences, then show the final SQL in a ```sql block.
"""


def build_agent(toolkit: NL2SQLToolkit, settings: Settings, session_manager=None) -> Agent:
    """Wire the toolkit's functions into a Strands agent backed by a Bedrock model."""

    @tool
    def list_databases() -> str:
        """List the connected databases and their table names."""
        return toolkit.list_databases()

    @tool
    def get_schema(database: str) -> str:
        """Show every table in a database with its columns, column types, primary keys and foreign keys.

        Args:
            database: Name of the database.
        """
        return toolkit.get_schema(database)

    @tool
    def draft_sql(database: str, question: str) -> str:
        """Have the fine-tuned text-to-SQL model write a SQL query for a question. Does not run it.

        Args:
            database: Name of the database.
            question: The question in plain English.
        """
        return toolkit.draft_sql(database, question)

    @tool
    def run_sql(database: str, sql: str) -> str:
        """Run a read-only SQL SELECT query and return the columns, up to 20 rows and the row count.

        Args:
            database: Name of the database.
            sql: A single SELECT query.
        """
        return toolkit.run_sql(database, sql)

    model = BedrockModel(model_id=settings.bedrock_model_id, region_name=settings.aws_region, temperature=0)
    return Agent(
        model=model,
        system_prompt=SYSTEM_PROMPT,
        tools=[list_databases, get_schema, draft_sql, run_sql],
        session_manager=session_manager,
        callback_handler=None,  # no streaming to stdout; callers read the final result
    )


def memory_session_manager(settings: Settings, session_id: str, actor_id: str):
    """AgentCore Memory keeps the conversation, so follow-ups like "now just for Boston" work."""
    if not settings.memory_id:
        return None
    from bedrock_agentcore.memory.integrations.strands.config import AgentCoreMemoryConfig
    from bedrock_agentcore.memory.integrations.strands.session_manager import AgentCoreMemorySessionManager

    config = AgentCoreMemoryConfig(memory_id=settings.memory_id, session_id=session_id, actor_id=actor_id)
    return AgentCoreMemorySessionManager(config, region_name=settings.aws_region)


def ask_agent(pipeline, settings: Settings, question: str, database: str | None = None,
              session_id: str | None = None, actor_id: str = "default-user") -> dict:
    toolkit = NL2SQLToolkit(pipeline)
    session_manager = memory_session_manager(settings, session_id, actor_id) if session_id else None
    agent = build_agent(toolkit, settings, session_manager)
    prompt = question if not database else f"Database: {database}\nQuestion: {question}"
    result = agent(prompt)
    final = toolkit.last_successful()
    return {
        "answer": str(result).strip(),
        "final_sql": final["sql"] if final else None,
        "attempts": [{"sql": r["sql"], "ok": r["ok"], "error": r["error"], "row_count": r["row_count"]}
                     for r in toolkit.history],
    }
