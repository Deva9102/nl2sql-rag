"""The text the model reads: the question followed by the schema tables it may use."""
from __future__ import annotations

from typing import Iterable

from .schema import Schema

PREFIX = "translate to SQL: "


def build_input(question: str, schema: Schema, table_ids: Iterable[int] | None = None) -> str:
    return f"{PREFIX}{question.strip()}\n{schema.render(table_ids)}"
