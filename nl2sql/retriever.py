"""Schema retrieval: embed each table with Sentence-Transformers and search a FAISS index."""
from __future__ import annotations

from typing import Sequence

import faiss
import numpy as np

from .schema import Schema


def load_embedder(model_name: str, device: str | None = None):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device=device)


class SchemaRetriever:
    """Finds the tables most relevant to a question, with one FAISS index per database.

    The top-k tables by cosine similarity are kept, then tables linked by a foreign key
    to the highest-ranked ones are added so join paths stay connected.
    """

    def __init__(self, embedder, top_k: int = 4, expand_from: int = 2, max_tables: int = 8):
        self.embedder = embedder
        self.top_k = top_k
        self.expand_from = expand_from
        self.max_tables = max_tables
        self._indexes: dict[str, tuple[Schema, faiss.Index]] = {}

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self.embedder.encode(
            list(texts), normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        return np.ascontiguousarray(np.asarray(vectors, dtype="float32"))

    def add_schema(self, schema: Schema) -> None:
        if not schema.tables:
            raise ValueError(f"Database '{schema.db_id}' has no tables to index.")
        vectors = self._encode([t.to_search_text() for t in schema.tables])
        index = faiss.IndexFlatIP(vectors.shape[1])  # inner product on unit vectors = cosine
        index.add(vectors)
        self._indexes[schema.db_id] = (schema, index)

    def has(self, db_id: str) -> bool:
        return db_id in self._indexes

    def retrieve(self, question: str, db_id: str, k: int | None = None) -> list[int]:
        return self.retrieve_batch([question], [db_id], k)[0]

    def retrieve_batch(
        self, questions: Sequence[str], db_ids: Sequence[str], k: int | None = None
    ) -> list[list[int]]:
        k = k or self.top_k
        vectors = self._encode(questions)
        results = []
        for vector, db_id in zip(vectors, db_ids):
            schema, index = self._indexes[db_id]
            if len(schema) <= k:
                results.append(list(range(len(schema))))
                continue
            _, ids = index.search(vector[None, :], k)
            ranked = [int(i) for i in ids[0] if i >= 0]
            picked = list(ranked)
            for table_id in ranked[: self.expand_from]:
                for neighbour in sorted(schema.neighbours(table_id)):
                    if neighbour not in picked:
                        picked.append(neighbour)
            results.append(sorted(picked[: max(self.max_tables, k)]))
        return results
