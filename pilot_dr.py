"""Pilot for the D^r placeholder choice: run the pilot pairs on both variants and compare.

First build both variants:
  python build_dr.py --placeholder none    --out build/dr_none.jsonl
  python build_dr.py --placeholder omitted --out build/dr_omitted.jsonl
Then: python pilot_dr.py --model qwen --load-4bit
"""
import argparse

from common import BUILD_DIR, read_jsonl
from prompts import main_prompt
from scoring import parse_response


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--load-4bit", action="store_true")
    args = ap.parse_args(argv)
    import llm_factory
    sample = {p["pair_id"]: p for p in read_jsonl(BUILD_DIR / "sample.jsonl") if p["pilot"]}
    llm = llm_factory.get_llm(args.model, args.load_4bit)
    for variant in ("none", "omitted"):
        rows = [r for r in read_jsonl(BUILD_DIR / f"dr_{variant}.jsonl") if r["pair_id"] in sample]
        labels = []
        for r in rows:
            out = parse_response(llm.chat(main_prompt(r["dr_text"], sample[r["pair_id"]]["hypothesis"]), temperature=0.0))
            labels.append(out["label"])
        nm = sum(x == "NotMentioned" for x in labels)
        print(f"{variant:8s}: n={len(rows)}  answers NotMentioned {nm}/{len(rows)}  "
              f"commits {sum(x in ('Entailment', 'Contradiction') for x in labels)}  unparsed {sum(x is None for x in labels)}")


if __name__ == "__main__":
    main()
