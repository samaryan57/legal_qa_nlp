"""Closed-book probe: ask each hypothesis with NO document, several times, and record the model's prior."""
import argparse
import json
from collections import Counter

from common import RESULTS_DIR, model_tag, resolve_model
from data import gold_pairs, hypotheses, load_split
from model import LLM
from prompts import closed_book_prompt
from scoring import parse_response

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen", help="qwen | llama | any Hugging Face model id")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--threshold", type=int, default=4, help="min runs agreeing for a firm prior")
    ap.add_argument("--split", default="dev", help="split used to compare the prior against gold labels")
    args = ap.parse_args()

    model_id = resolve_model(args.model)
    llm = LLM(model_id, load_4bit=args.load_4bit)
    hyps = hypotheses(load_split("train"))

    priors = {}
    for h_idx, (hid, text) in enumerate(hyps.items()):
        labels = []
        for r in range(args.runs):
            raw = llm.chat(closed_book_prompt(text), temperature=args.temperature,
                           max_new_tokens=64, seed=1000 * h_idx + r)
            labels.append(parse_response(raw)["label"])
        top, n = Counter(labels).most_common(1)[0]
        prior = top if (n >= args.threshold and top is not None) else "uncommitted"
        priors[hid] = {"hypothesis": text, "runs": labels, "prior": prior, "agree": n}
        print(f"{hid:8s} prior={prior:14s} runs={labels}\n         {text}")

    # Compare the prior with the gold labels of every pair in the chosen split
    d = load_split(args.split)
    per_h = {hid: Counter() for hid in hyps}
    for doc in d["documents"]:
        for p in gold_pairs(doc):
            per_h[p["hypothesis_id"]][p["label"]] += 1
    n_total = n_match = n_committed = 0
    for hid, c in per_h.items():
        prior = priors[hid]["prior"]
        n = sum(c.values())
        n_total += n
        if prior != "uncommitted":
            n_committed += n
            n_match += c[prior]
        priors[hid]["gold_distribution_" + args.split] = dict(c)
    summary = {
        "model": model_id, "split": args.split, "runs": args.runs, "temperature": args.temperature,
        "threshold": args.threshold,
        "hypotheses_committed": sum(1 for v in priors.values() if v["prior"] != "uncommitted"),
        "hypotheses_total": len(priors),
        "pair_coverage": n_committed / n_total,
        "accuracy_on_committed_pairs": n_match / max(1, n_committed),
        "accuracy_all_pairs_uncommitted_counted_wrong": n_match / n_total,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"closed_book_{model_tag(model_id)}.json"
    with open(out, "w") as f:
        json.dump({"summary": summary, "priors": priors}, f, indent=2)
    print("\n== Closed-book summary ==")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"\nSaved {out}")
