"""For every response flagged as having a non-verbatim quote, show which sentence segments fail and how they differ from the closest text in the document."""
import argparse
import difflib
import json
import re

from common import RESULTS_DIR, model_tag, resolve_model
from data import load_split
from scoring import is_verbatim


def ws(s):
    return " ".join(s.split())


def segments(q):
    return [s.strip() for s in re.split(r"\n+|(?<=[.;])\s+(?=[A-Z0-9(])", q) if s.strip()]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--split", default="dev")
    args = ap.parse_args()

    tag = model_tag(resolve_model(args.model))
    docs = {d["id"]: d for d in load_split(args.split)["documents"]}
    recs = [json.loads(l) for l in open(RESULTS_DIR / f"doc_run_{tag}.jsonl")]

    for r in recs:
        if not r.get("fabricated"):
            continue
        text = ws(docs[r["doc_id"]]["text"])
        print("=" * 90)
        print(f"{r['hypothesis_id']}  gold={r['gold_label']}  pred={r['label']}")
        for q in r["evidence"]:
            if is_verbatim(q, docs[r["doc_id"]]["text"]):
                continue
            segs = segments(q)
            bad = [s for s in segs if not is_verbatim(s, docs[r["doc_id"]]["text"])]
            print(f"\n  NON-VERBATIM QUOTE (starts: {q[:90]!r})")
            print(f"  {len(segs) - len(bad)}/{len(segs)} sentence segments are verbatim on their own")
            for s in bad:
                s = ws(s)
                m = difflib.SequenceMatcher(None, text, s, autojunk=False).find_longest_match(0, len(text), 0, len(s))
                start = max(0, m.a - m.b)
                window = text[start:start + len(s) + 40]
                print(f"\n    MODEL SEGMENT: {s[:300]}")
                print(f"    CLOSEST DOC  : {window[:300]}")
                a_t, b_t = window.split(), s.split()
                diff = [d for d in difflib.ndiff(a_t, b_t) if d[0] in "+-"]
                print(f"    WORD DIFF    : {' '.join(diff)[:300]}")
