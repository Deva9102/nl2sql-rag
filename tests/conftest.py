"""Test fixtures. No model downloads: the embedder and generator are small fakes."""
import hashlib
import re
import sqlite3

import numpy as np
import pytest


class FakeEmbedder:
    """Bag-of-words hashing embedder: texts that share words get similar vectors."""

    dim = 256

    def encode(self, texts, normalize_embeddings=True, **_):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, text in enumerate(texts):
            for word in re.findall(r"[a-z]+", text.lower()):
                word = word[:-1] if word.endswith("s") else word  # crude singular form
                out[i, int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        if normalize_embeddings:
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            out = out / np.where(norms == 0, 1, norms)
        return out


class FakeGenerator:
    """Returns canned SQL so the pipeline can be tested without a model."""

    def __init__(self, answers):
        self.answers = answers
        self.prompts = []

    def generate(self, prompts):
        self.prompts.extend(prompts)
        return [self.answers.get(p.splitlines()[0], "SELECT 1") for p in prompts]

    def generate_candidates(self, prompts, n):
        """An answer may be a list of candidates, best first."""
        self.prompts.extend(prompts)
        out = []
        for p in prompts:
            answer = self.answers.get(p.splitlines()[0], "SELECT 1")
            out.append((answer if isinstance(answer, list) else [answer])[:n])
        return out


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def shop_db(tmp_path):
    path = tmp_path / "shop.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, name TEXT, city TEXT);
        CREATE TABLE orders (order_id INTEGER PRIMARY KEY,
                             customer_id INTEGER REFERENCES customers(customer_id), total REAL);
        CREATE TABLE suppliers (supplier_id INTEGER PRIMARY KEY, company TEXT, country TEXT);
        CREATE TABLE warehouses (warehouse_id INTEGER PRIMARY KEY, location TEXT, capacity INTEGER);
        CREATE TABLE employees (employee_id INTEGER PRIMARY KEY, full_name TEXT, salary REAL);
        INSERT INTO customers VALUES (1, 'Ava', 'Boston'), (2, 'Liam', 'Austin'), (3, 'Maya', 'Boston');
        INSERT INTO orders VALUES (10, 1, 50.0), (11, 1, 20.0), (12, 2, 75.5);
    """)
    conn.commit()
    conn.close()
    return f"sqlite:///{path}"
