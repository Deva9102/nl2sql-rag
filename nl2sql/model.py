"""T5 loading and SQL generation."""
from __future__ import annotations

import threading
from typing import Sequence

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from .guardrails import normalize_generated_sql

# T5's SentencePiece vocabulary has no token for some characters SQL needs ("<", "{", "}").
# Without them the model can never write "price < 10". Multi-character operators are added
# as whole tokens so they decode without a stray space.
SQL_TOKENS = ["<", "<=", "<>", "{", "}"]


def add_sql_tokens(tokenizer, model) -> list[str]:
    """Add any SQL characters the tokenizer cannot represent, and resize the embeddings."""
    unk = tokenizer.unk_token_id
    missing = [t for t in SQL_TOKENS if unk in tokenizer(t, add_special_tokens=False).input_ids]
    if missing:
        tokenizer.add_tokens(missing)
        model.resize_token_embeddings(len(tokenizer))
    return missing


class SQLGenerator:
    """Wraps a fine-tuned seq2seq model: prompts in, SQL strings out."""

    def __init__(
        self,
        model_dir: str,
        device: str | None = None,
        max_input_len: int = 512,
        max_output_len: int = 128,
        num_beams: int = 5,
        batch_size: int = 16,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).to(self.device).eval()
        self.model.config.use_cache = True  # training turns this off for gradient checkpointing
        self.model_name = model_dir
        self.max_input_len = max_input_len
        self.max_output_len = max_output_len
        self.num_beams = num_beams
        self.batch_size = batch_size
        self._lock = threading.Lock()  # one generate() at a time when served from threads

    @torch.no_grad()
    def generate(self, prompts: Sequence[str]) -> list[str]:
        return [c[0] for c in self.generate_candidates(prompts, 1)]

    @torch.no_grad()
    def generate_candidates(self, prompts: Sequence[str], n: int) -> list[list[str]]:
        """Return the top-n beam search candidates for each prompt, best first."""
        n = max(1, min(n, self.num_beams))
        outputs: list[list[str]] = []
        with self._lock:
            for start in range(0, len(prompts), self.batch_size):
                chunk = list(prompts[start : start + self.batch_size])
                enc = self.tokenizer(
                    chunk,
                    max_length=self.max_input_len,
                    truncation=True,
                    padding=True,
                    return_tensors="pt",
                ).to(self.device)
                generated = self.model.generate(
                    **enc,
                    max_length=self.max_output_len,
                    num_beams=self.num_beams,
                    num_return_sequences=n,
                    early_stopping=True,
                )
                decoded = [normalize_generated_sql(s)
                           for s in self.tokenizer.batch_decode(generated, skip_special_tokens=True)]
                outputs.extend(decoded[i : i + n] for i in range(0, len(decoded), n))
        return outputs
