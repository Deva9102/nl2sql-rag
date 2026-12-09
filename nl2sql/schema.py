"""Database schemas: load them from Spider's tables.json or introspect a live database."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Iterable


@dataclass
class Column:
    name: str
    type: str = "text"
    primary_key: bool = False
    references: tuple[str, str] | None = None  # (table, column) this column points to


@dataclass
class Table:
    name: str
    columns: list[Column] = field(default_factory=list)

    def to_prompt(self) -> str:
        """Compact form the model reads: names, types and key markers."""
        parts = []
        for col in self.columns:
            text = f"{col.name} ({col.type})"
            if col.primary_key:
                text += " [PK]"
            if col.references:
                text += f" [FK -> {col.references[0]}.{col.references[1]}]"
            parts.append(text)
        return f"Table: {self.name} ({', '.join(parts)})"

    def to_search_text(self) -> str:
        """Readable form for the embedding model: underscores become spaces."""
        cols = ", ".join(c.name.replace("_", " ") for c in self.columns)
        return f"{self.name.replace('_', ' ')}: {cols}"


class Schema:
    def __init__(self, db_id: str, tables: Iterable[Table]):
        self.db_id = db_id
        self.tables = list(tables)
        self._by_name = {t.name.lower(): i for i, t in enumerate(self.tables)}
        self._links: dict[int, set[int]] = {i: set() for i in range(len(self.tables))}
        for i, table in enumerate(self.tables):
            for col in table.columns:
                if not col.references:
                    continue
                j = self._by_name.get(col.references[0].lower())
                if j is not None and j != i:
                    self._links[i].add(j)
                    self._links[j].add(i)

    def __len__(self) -> int:
        return len(self.tables)

    def table_id(self, name: str) -> int | None:
        return self._by_name.get(name.lower())

    def neighbours(self, table_id: int) -> set[int]:
        """Tables joined to this one by a foreign key, in either direction."""
        return set(self._links.get(table_id, ()))

    def render(self, table_ids: Iterable[int] | None = None) -> str:
        ids = range(len(self.tables)) if table_ids is None else table_ids
        return "\n".join(self.tables[i].to_prompt() for i in ids)

    def to_dict(self) -> dict:
        return {
            "database": self.db_id,
            "tables": [
                {
                    "name": t.name,
                    "columns": [
                        {
                            "name": c.name,
                            "type": c.type,
                            "primary_key": c.primary_key,
                            "references": ".".join(c.references) if c.references else None,
                        }
                        for c in t.columns
                    ],
                }
                for t in self.tables
            ],
        }


def load_spider_schemas(tables_json_path: str) -> dict[str, Schema]:
    """Parse Spider's tables.json into Schema objects keyed by db_id."""
    with open(tables_json_path, encoding="utf-8") as f:
        databases = json.load(f)

    schemas = {}
    for db in databases:
        names = db["table_names_original"]
        columns = db["column_names_original"]
        types = db["column_types"]

        primary = set()
        for pk in db["primary_keys"]:  # newer releases list composite keys as nested lists
            primary.update(pk if isinstance(pk, list) else [pk])

        # In Spider, a foreign key pair [a, b] means column a references column b.
        references = {}
        for src, dst in db["foreign_keys"]:
            references.setdefault(src, (names[columns[dst][0]], columns[dst][1]))

        tables = [Table(name) for name in names]
        for idx, (table_idx, col_name) in enumerate(columns):
            if table_idx < 0:  # the "*" pseudo-column
                continue
            tables[table_idx].columns.append(
                Column(col_name, types[idx], idx in primary, references.get(idx))
            )
        schemas[db["db_id"]] = Schema(db["db_id"], tables)
    return schemas


def simplify_type(sql_type) -> str:
    """Map a database column type onto the coarse types the model saw in Spider."""
    try:
        name = str(sql_type).lower()
    except Exception:  # some dialect types can't be rendered
        return "others"
    if any(k in name for k in ("int", "real", "float", "double", "numeric", "decimal", "number", "money")):
        return "number"
    if any(k in name for k in ("date", "time")):
        return "time"
    if "bool" in name:
        return "boolean"
    if any(k in name for k in ("char", "text", "clob", "string", "uuid", "json")):
        return "text"
    return "others"


def introspect_database(engine, db_id: str) -> Schema:
    """Read tables, columns and keys from a live database through SQLAlchemy."""
    from sqlalchemy import inspect

    inspector = inspect(engine)
    tables = []
    for table_name in inspector.get_table_names():
        pk = set(inspector.get_pk_constraint(table_name).get("constrained_columns") or [])
        refs = {}
        for fk in inspector.get_foreign_keys(table_name):
            for col, ref_col in zip(fk["constrained_columns"], fk["referred_columns"]):
                refs[col] = (fk["referred_table"], ref_col)
        columns = [
            Column(c["name"], simplify_type(c["type"]), c["name"] in pk, refs.get(c["name"]))
            for c in inspector.get_columns(table_name)
        ]
        tables.append(Table(table_name, columns))
    return Schema(db_id, tables)
