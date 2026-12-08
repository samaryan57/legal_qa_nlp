import json
import os
from pathlib import Path

# Folders can be redirected (e.g. to Google Drive on Colab) with environment variables.
DATA_DIR = Path(os.environ.get("CNLI_DATA", "data"))
RESULTS_DIR = Path(os.environ.get("CNLI_RESULTS", "results"))
BUILD_DIR = Path(os.environ.get("CNLI_BUILD", "build"))

LABELS = ["Entailment", "Contradiction", "NotMentioned"]

# Short names accepted by --model. Any other string is treated as a Hugging Face model id.
MODEL_PRESETS = {
    "qwen": "Qwen/Qwen2.5-7B-Instruct",           # ungated, 32k context
    "llama": "meta-llama/Llama-3.1-8B-Instruct",   # gated: accept the license on Hugging Face first
    "drafter": "Qwen/Qwen2.5-14B-Instruct",        # larger model for drafting D^c edits and verifying (use --load-4bit)
}


def resolve_model(name: str) -> str:
    return MODEL_PRESETS.get(name, name)


def model_tag(model_id: str) -> str:
    return model_id.replace("/", "__")


def opposite(label: str) -> str:
    """Entailment <-> Contradiction (the flipped label a^c)."""
    return "Contradiction" if label == "Entailment" else "Entailment"


def make_pair_id(doc_id, hypothesis_id) -> str:
    return f"{doc_id}|{hypothesis_id}"


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
