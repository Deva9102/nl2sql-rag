"""SageMaker endpoint handler for the Hugging Face inference container.

Request:  {"inputs": ["translate to SQL: ...", ...], "parameters": {"num_beams": 5, "max_length": 128}}
Response: {"sql": ["SELECT ...", ...]}

Retrieval and prompt building happen in the caller, so the endpoint only does generation.
"""
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def model_fn(model_dir, context=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).to(device).eval()
    model.config.use_cache = True
    return {"model": model, "tokenizer": tokenizer, "device": device}


def predict_fn(data, bundle, context=None):
    prompts = data.get("inputs", [])
    if isinstance(prompts, str):
        prompts = [prompts]
    params = data.get("parameters", {})
    tokenizer, model = bundle["tokenizer"], bundle["model"]
    enc = tokenizer(prompts, max_length=512, truncation=True, padding=True,
                    return_tensors="pt").to(bundle["device"])
    with torch.no_grad():
        out = model.generate(**enc, max_length=int(params.get("max_length", 128)),
                             num_beams=int(params.get("num_beams", 5)), early_stopping=True)
    return {"sql": tokenizer.batch_decode(out, skip_special_tokens=True)}
