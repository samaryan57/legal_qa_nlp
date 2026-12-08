"""Step 2: build D^r (all annotated spans of the pair deleted). No model needed."""
import argparse

from common import BUILD_DIR, read_jsonl, write_jsonl
from data import docs_by_id, load_split
from edits import apply_edits, merge_intervals, norm

PLACEHOLDERS = {"none": "", "omitted": " [Text omitted.] "}


def build_one(pair, doc, placeholder):
    text = doc["text"]
    regions = merge_intervals(text, [tuple(doc["spans"][i]) for i in pair["span_idx"]])
    ph = PLACEHOLDERS[placeholder]
    dr = apply_edits(text, regions, [ph] * len(regions))
    removed = [text[s:e] for s, e in regions]
    dn = norm(dr)
    residual = any(len(norm(r)) >= 25 and norm(r) in dn for r in removed)  # an identical passage still occurs elsewhere
    return {"pair_id": pair["pair_id"], "placeholder": placeholder, "regions": [list(r) for r in regions],
            "removed_texts": removed, "deleted_chars": sum(e - s for s, e in regions),
            "residual_gold_text": residual, "dr_text": dr}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--sample", default=str(BUILD_DIR / "sample.jsonl"))
    ap.add_argument("--placeholder", choices=list(PLACEHOLDERS), default="none")
    ap.add_argument("--out", default=str(BUILD_DIR / "dr.jsonl"))
    args = ap.parse_args(argv)
    sample = read_jsonl(args.sample)
    docs = docs_by_id(load_split(args.split))
    rows = [build_one(p, docs[p["doc_id"]], args.placeholder) for p in sample]
    write_jsonl(args.out, rows)
    print(f"Wrote {len(rows)} D^r documents to {args.out}; "
          f"{sum(r['residual_gold_text'] for r in rows)} flagged (identical text still present elsewhere)")


if __name__ == "__main__":
    main()
