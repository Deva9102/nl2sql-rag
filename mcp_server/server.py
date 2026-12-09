"""MCP server exposing the NL2SQL tools to any MCP client (Claude Desktop, Claude Code, Strands, ...).

    python -m mcp_server.server                       # stdio, for local MCP clients
    python -m mcp_server.server --http                # streamable HTTP on :8000/mcp
                                                      # (the protocol AgentCore Runtime hosts MCP servers with)
"""
import argparse
import logging

from mcp.server.fastmcp import FastMCP

from nl2sql.config import get_settings
from nl2sql.factory import build_pipeline
from nl2sql.tools import NL2SQLToolkit

logging.basicConfig(level=logging.WARNING)
mcp = FastMCP("nl2sql", host="0.0.0.0", stateless_http=True)
toolkit = NL2SQLToolkit(build_pipeline(get_settings()))


@mcp.tool()
def list_databases() -> str:
    """List the connected databases and their table names."""
    return toolkit.list_databases()


@mcp.tool()
def get_schema(database: str) -> str:
    """Show every table in a database with columns, types, primary keys and foreign keys."""
    return toolkit.get_schema(database)


@mcp.tool()
def draft_sql(database: str, question: str) -> str:
    """Write a SQL query for a plain-English question with the fine-tuned text-to-SQL model. Does not run it."""
    return toolkit.draft_sql(database, question)


@mcp.tool()
def run_sql(database: str, sql: str) -> str:
    """Run a read-only SELECT query and return columns, up to 20 rows and the row count."""
    return toolkit.run_sql(database, sql)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--http", action="store_true", help="Serve streamable HTTP instead of stdio")
    mcp.run(transport="streamable-http" if parser.parse_args().http else "stdio")
