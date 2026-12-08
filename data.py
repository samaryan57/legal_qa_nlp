import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import requests

from common import DATA_DIR

URL = "https://stanfordnlp.github.io/contract-nli/resources/contract-nli.zip"


def download(data_dir: Path = DATA_DIR) -> None:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    if list(data_dir.rglob("train.json")):
        print(f"Dataset already present in {data_dir}/")
        return
    print(f"Downloading {URL} ...")
    r = requests.get(URL, timeout=300)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        z.extractall(data_dir)
    print(f"Extracted to {data_dir}/")


def load_split(split: str, data_dir: Path = DATA_DIR) -> dict:
    matches = sorted(Path(data_dir).rglob(f"{split}.json"))
    if not matches:
        raise FileNotFoundError(f"{split}.json not found under {data_dir}/. Run: python download_data.py")
    with open(matches[0], encoding="utf-8") as f:
        return json.load(f)


def hypotheses(d: dict) -> dict:
    """{hypothesis_id: hypothesis text}"""
    return {hid: v["hypothesis"] for hid, v in d["labels"].items()}


def gold_pairs(doc: dict):
    """Yield one dict per (document, hypothesis) pair with gold label and gold evidence text."""
    ann_set = doc["annotation_sets"][0]
    for hid, ann in ann_set["annotations"].items():
        spans = [doc["spans"][i] for i in ann["spans"]]
        yield {
            "hypothesis_id": hid,
            "label": ann["choice"],
            "span_texts": [doc["text"][s:e] for s, e in spans],
        }


def stats(d: dict) -> dict:
    pairs = [p for doc in d["documents"] for p in gold_pairs(doc)]
    lens = [len(doc["text"].split()) for doc in d["documents"]]
    return {
        "documents": len(d["documents"]),
        "hypotheses": len(d["labels"]),
        "pairs": len(pairs),
        "label_counts": dict(Counter(p["label"] for p in pairs)),
        "words_per_doc_mean": sum(lens) / len(lens),
        "words_per_doc_max": max(lens),
        "evidence_spans_per_EC_pair_mean": (
            sum(len(p["span_texts"]) for p in pairs if p["label"] != "NotMentioned")
            / max(1, sum(1 for p in pairs if p["label"] != "NotMentioned"))
        ),
    }


def docs_by_id(d: dict) -> dict:
    return {doc["id"]: doc for doc in d["documents"]}


def span_indices(doc: dict, hypothesis_id: str) -> list:
    """Indices into doc['spans'] that are annotated as evidence for this hypothesis."""
    return list(doc["annotation_sets"][0]["annotations"][hypothesis_id]["spans"])
