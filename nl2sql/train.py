"""Fine-tune T5 for text-to-SQL on Spider, with or without schema retrieval.

    # retrieval-augmented model
    python -m nl2sql.train --spider-dir /path/to/spider --output-dir models/t5-rag
    # full-schema baseline (no retrieval), for the ablation
    python -m nl2sql.train --spider-dir /path/to/spider --output-dir models/t5-baseline --no-retrieval
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
from torch import autocast

try:
    from torch.amp import GradScaler
except ImportError:  # torch < 2.3
    from torch.cuda.amp import GradScaler
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup

from .data import Seq2SQLDataset, gold_tables, load_spider_split, make_collate
from .model import add_sql_tokens
from .retriever import SchemaRetriever, load_embedder
from .schema import load_spider_schemas


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spider-dir", required=True, help="Folder with tables.json, train_spider.json and database/")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--model", default="t5-base", help="Any Hugging Face seq2seq checkpoint")
    p.add_argument("--embed-model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--no-retrieval", action="store_true", help="Give the model the full schema (baseline)")
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--no-others", action="store_true", help="Skip train_others.json")
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--max-input-len", type=int, default=512)
    p.add_argument("--max-output-len", type=int, default=128)
    p.add_argument("--no-amp", action="store_true", help="Disable mixed precision")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-resume", action="store_true", help="Start over even if a checkpoint exists")
    return p.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def validation_loss(model, loader, device, use_amp, amp_dtype) -> float:
    model.eval()
    total = 0.0
    for batch in tqdm(loader, desc="validation", leave=False):
        batch = {k: v.to(device) for k, v in batch.items()}
        with autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            total += model(**batch).loss.item()
    model.train()
    return total / max(len(loader), 1)


def plot_losses(history, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [h["epoch"] for h in history]
    plt.figure(figsize=(8, 4.5))
    plt.plot(epochs, [h["train_loss"] for h in history], marker="o", label="Training loss")
    plt.plot(epochs, [h["val_loss"] for h in history], marker="o", label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_retrieval = not args.no_retrieval
    print(f"Device: {device} | retrieval: {use_retrieval} | model: {args.model}")

    # ---- data -----------------------------------------------------------------------
    schemas = load_spider_schemas(os.path.join(args.spider_dir, "tables.json"))
    files = ["train_spider.json"] + ([] if args.no_others else ["train_others.json"])
    examples = load_spider_split(args.spider_dir, files, schemas)
    random.Random(args.seed).shuffle(examples)
    n_val = int(len(examples) * args.val_fraction)
    val_examples, train_examples = examples[:n_val], examples[n_val:]
    print(f"Training examples: {len(train_examples)} | validation examples: {len(val_examples)}")

    # ---- retrieval ------------------------------------------------------------------
    val_recall = None
    if use_retrieval:
        retriever = SchemaRetriever(load_embedder(args.embed_model, str(device)), top_k=args.top_k)
        for db_id in sorted({e["db_id"] for e in examples}):
            retriever.add_schema(schemas[db_id])
        for split in (train_examples, val_examples):
            ids = retriever.retrieve_batch([e["question"] for e in split], [e["db_id"] for e in split])
            for ex, table_ids in zip(split, ids):
                ex["tables"] = table_ids
        hits = [gold_tables(e["query"], schemas[e["db_id"]]) <= set(e["tables"]) for e in val_examples]
        val_recall = sum(hits) / max(len(hits), 1)
        print(f"Validation table recall@{args.top_k}: {val_recall:.3f} "
              "(share of questions where every table the answer needs was retrieved)")

    # ---- model ----------------------------------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model)
    added = add_sql_tokens(tokenizer, model)
    if added:
        print(f"Added SQL tokens missing from the vocabulary: {added}")
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.to(device)

    collate = make_collate(tokenizer, args.max_input_len, args.max_output_len)
    train_ds = Seq2SQLDataset(train_examples, schemas, use_retrieval, add_gold_tables=True)
    val_ds = Seq2SQLDataset(val_examples, schemas, use_retrieval, add_gold_tables=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, collate_fn=collate)

    # The scheduler steps once per optimizer update, not once per batch.
    updates_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_updates = updates_per_epoch * args.epochs
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup_ratio * total_updates), total_updates)

    use_amp = device.type == "cuda" and not args.no_amp
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = GradScaler(enabled=use_amp and amp_dtype == torch.float16)
    if use_amp:
        print(f"Mixed precision: {str(amp_dtype).replace('torch.', '')}")

    # ---- training -------------------------------------------------------------------
    best_dir = os.path.join(args.output_dir, "best")
    ckpt_path = os.path.join(args.output_dir, "last_checkpoint.pt")
    best_val, history, start_epoch = float("inf"), [], 1
    if os.path.exists(ckpt_path) and not args.no_resume:
        # Pick up where a disconnected run stopped, at the end of its last finished epoch.
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        best_val, history, start_epoch = ckpt["best_val"], ckpt["history"], ckpt["epoch"] + 1
        random.setstate(ckpt["py_rng"])
        torch.set_rng_state(ckpt["torch_rng"].cpu())
        print(f"Resuming from the end of epoch {ckpt['epoch']} (best validation loss so far {best_val:.4f})")
        del ckpt
    started = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = 0.0
        bar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}")
        for step, batch in enumerate(bar, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise RuntimeError("Loss became NaN or inf. T5 can overflow in float16; "
                                   "rerun with --no-amp or on a GPU with bfloat16 support (A100, L4).")
            running += loss.item()
            scaler.scale(loss / args.grad_accum).backward()
            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            bar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

        train_loss = running / len(train_loader)
        val_loss = validation_loss(model, val_loader, device, use_amp, amp_dtype)
        improved = val_loss < best_val
        history.append({"epoch": epoch, "train_loss": round(train_loss, 4), "val_loss": round(val_loss, 4)})
        print(f"epoch {epoch}: train loss {train_loss:.4f} | validation loss {val_loss:.4f}"
              + (" | saved as best" if improved else ""))
        if improved:
            best_val = val_loss
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
        with open(os.path.join(args.output_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=2)
        if epoch < args.epochs:
            tmp = ckpt_path + ".tmp"
            torch.save({
                "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                "best_val": best_val, "history": history,
                "py_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
            }, tmp)
            os.replace(tmp, ckpt_path)  # never leave a half-written checkpoint behind
            print(f"Checkpoint saved; rerun the same command to resume from epoch {epoch + 1}.")

    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)  # training finished; the large checkpoint is no longer needed
    plot_losses(history, os.path.join(args.output_dir, "loss_curve.png"))
    run = {
        **vars(args),
        "use_retrieval": use_retrieval,
        "train_examples": len(train_examples),
        "val_examples": len(val_examples),
        "val_table_recall": val_recall,
        "best_val_loss": round(best_val, 4),
        "added_tokens": added,
        "minutes": round((time.time() - started) / 60, 1),
    }
    with open(os.path.join(args.output_dir, "run_config.json"), "w") as f:
        json.dump(run, f, indent=2)
    print(f"Done. Best model saved to {best_dir}")


if __name__ == "__main__":
    main()