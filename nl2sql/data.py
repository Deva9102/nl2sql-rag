"""Spider data loading and the training dataset."""
from __future__ import annotations

import json
import os
import re
from typing import Iterable

from .prompt import build_input
from .schema import Schema

_TABLE_REF = re.compile(r"\b(?:from|join)\s+([A-Za-z_][\w]*)", re.IGNORECASE)


def sqlite_path(spider_dir: str, db_id: str) -> str:
    return os.path.join(spider_dir, "database", db_id, f"{db_id}.sqlite")


def load_spider_split(spider_dir: str, files: Iterable[str], schemas: dict[str, Schema]) -> list[dict]:
    """Load question/SQL pairs, keeping only those whose database is present on disk."""
    examples, dropped = [], 0
    for name in files:
        path = os.path.join(spider_dir, name)
        if not os.path.exists(path):
            print(f"Skipping {name}: not found in {spider_dir}")
            continue
        with open(path, encoding="utf-8") as f:
            for ex in json.load(f):
                db_id = ex["db_id"]
                if db_id in schemas and os.path.exists(sqlite_path(spider_dir, db_id)):
                    examples.append({"question": ex["question"], "query": ex["query"], "db_id": db_id})
                else:
                    dropped += 1
    if dropped:
        print(f"Dropped {dropped} examples whose database folder is missing. "
              "Upload the full Spider 'database' folder to use them.")
    return examples


def gold_tables(sql: str, schema: Schema) -> set[int]:
    """Tables a reference query reads from (FROM and JOIN clauses, including subqueries)."""
    ids = set()
    for name in _TABLE_REF.findall(sql):
        table_id = schema.table_id(name)
        if table_id is not None:
            ids.add(table_id)
    return ids


try:
    from torch.utils.data import Dataset
except ImportError:  # lets the rest of the package import without torch installed
    Dataset = object


class Seq2SQLDataset(Dataset):
    """Yields (prompt, target SQL) pairs.

    With retrieval on, training prompts contain the retrieved tables plus the tables the
    reference query uses, so the model never learns to write SQL over tables it cannot
    see. Validation and test prompts contain only what retrieval returns.
    """

    def __init__(self, examples, schemas, use_retrieval: bool, add_gold_tables: bool):
        self.examples = examples
        self.schemas = schemas
        self.use_retrieval = use_retrieval
        self.add_gold_tables = add_gold_tables

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        schema = self.schemas[ex["db_id"]]
        table_ids = None
        if self.use_retrieval:
            ids = set(ex["tables"])
            if self.add_gold_tables:
                ids |= gold_tables(ex["query"], schema)
            table_ids = sorted(ids)
        return build_input(ex["question"], schema, table_ids), ex["query"]


def make_collate(tokenizer, max_input_len: int, max_output_len: int):
    def collate(batch):
        prompts, targets = zip(*batch)
        enc = tokenizer(list(prompts), max_length=max_input_len, truncation=True,
                        padding=True, return_tensors="pt")
        labels = tokenizer(list(targets), max_length=max_output_len, truncation=True,
                           padding=True, return_tensors="pt").input_ids
        labels[labels == tokenizer.pad_token_id] = -100  # ignore padding in the loss
        enc["labels"] = labels
        return enc

    return collate
