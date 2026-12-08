"""Optional: run condition D while the human review is still going.

Condition D (the original document) does not depend on the review, so it can be run on every sampled pair right away.
This writes build/pairs_D.jsonl from build/sample.jsonl; then run
    python run_conditions.py --model qwen --load-4bit --pairs build/pairs_D.jsonl --conds D
Records go to the same results file as the full run, which later skips these (pair, D) combinations.
"""
import argparse

from common import BUILD_DIR, opposite, read_jsonl, write_jsonl
from data import docs_by_id, load_split


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--sample", default=str(BUILD_DIR / "sample.jsonl"))
    ap.add_argument("--out", default=str(BUILD_DIR / "pairs_D.jsonl"))
    args = ap.parse_args(argv)
    docs = docs_by_id(load_split(args.split))
    out = []
    for p in read_jsonl(args.sample):
        doc = docs[p["doc_id"]]
        out.append({"pair_id": p["pair_id"], "doc_id": p["doc_id"], "hypothesis_id": p["hypothesis_id"],
                    "hypothesis": p["hypothesis"], "a": p["gold_label"], "a_c": opposite(p["gold_label"]),
                    "direction": p["direction"], "pilot": p["pilot"],
                    "gold_spans_D": [doc["text"][s:e] for s, e in (tuple(doc["spans"][i]) for i in p["span_idx"])],
                    "dc_valid": False, "dr_valid": False})
    write_jsonl(args.out, out)
    print(f"Wrote {len(out)} pairs to {args.out}")


if __name__ == "__main__":
    main()
