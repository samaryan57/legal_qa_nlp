"""Step 7: run a model on every kept pair under D, D^c and D^r (fixed prompt, greedy decoding) and score each response.

Resumable: records are appended as they are produced, and finished (pair, condition) combinations are skipped on the next
run. Use --max-calls to stop after N new model calls (handy for Colab sessions).
"""
import argparse
import json

from common import BUILD_DIR, RESULTS_DIR, append_jsonl, model_tag, read_jsonl, resolve_model
from data import docs_by_id, load_split
from prompts import main_prompt
from scoring import parse_response, score_pair

CONDS = ["D", "Dc", "Dr"]


def condition_input(pair, doc, cond):
    """(document text, gold label, gold evidence strings) for a condition, or None if the pair is not valid there."""
    if cond == "D":
        return doc["text"], pair["a"], pair["gold_spans_D"]
    if cond == "Dc":
        return (pair["dc_text"], pair["a_c"], pair["dc_rewrites"]) if pair["dc_valid"] else None
    return (pair["dr_text"], "NotMentioned", []) if pair["dr_valid"] else None


def run(llm, pairs, docs, conds, priors, out_path, tau=0.5, overlap="precision", max_tokens=28000, max_calls=None, model_name=""):
    done = {(r["pair_id"], r["cond"]) for r in read_jsonl(out_path)}
    calls = 0
    for p in pairs:
        doc = docs[p["doc_id"]]
        for cond in conds:
            if (p["pair_id"], cond) in done:
                continue
            inp = condition_input(p, doc, cond)
            if inp is None:
                continue
            if max_calls is not None and calls >= max_calls:
                return calls
            text, gold_label, gold_spans = inp
            prompt = main_prompt(text, p["hypothesis"])
            n_tok = llm.n_tokens(prompt)
            rec = {"pair_id": p["pair_id"], "cond": cond, "model": model_name, "hypothesis_id": p["hypothesis_id"],
                   "a": p["a"], "a_c": p["a_c"], "direction": p["direction"], "gold_label": gold_label,
                   "gold_spans": gold_spans, "prior": priors.get(p["hypothesis_id"]), "n_input_tokens": n_tok}
            if n_tok > max_tokens:
                rec["skipped_too_long"] = True
            else:
                try:
                    raw = llm.chat(prompt, temperature=0.0, max_new_tokens=512)
                except RuntimeError as e:
                    if type(e).__name__ != "GPUOutOfMemory":
                        raise
                    rec["skipped_too_long"] = True
                    rec["oom"] = True
                    raw = None
                if raw is not None:
                    parsed = parse_response(raw)
                    rec.update({"raw": raw, **parsed, **score_pair(parsed, gold_label, gold_spans, text, tau, overlap)})
                    calls += 1
            append_jsonl(out_path, rec)
            if calls and calls % 20 == 0:
                print(f"  {calls} new calls (last: {p['pair_id']} {cond})")
    return calls


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--split", default="test")
    ap.add_argument("--pairs", default=str(BUILD_DIR / "final_pairs.jsonl"))
    ap.add_argument("--conds", nargs="+", default=CONDS, choices=CONDS)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--overlap", choices=["f1", "precision"], default="precision")
    ap.add_argument("--max-input-tokens", type=int, default=28000)
    ap.add_argument("--max-calls", type=int, default=None)
    ap.add_argument("--pilot-only", action="store_true")
    args = ap.parse_args(argv)

    import llm_factory
    model_id = resolve_model(args.model)
    tag = model_tag(model_id)
    pairs = read_jsonl(args.pairs)
    if args.pilot_only:
        pairs = [p for p in pairs if p["pilot"]]
    cb = RESULTS_DIR / f"closed_book_{tag}.json"
    priors = {h: v["prior"] for h, v in json.load(open(cb))["priors"].items()} if cb.exists() else {}
    if not priors:
        print(f"[warn] {cb} not found: run closed_book.py first, otherwise the prior-based analysis is empty")
    docs = docs_by_id(load_split(args.split))
    out = RESULTS_DIR / f"cond_{tag}.jsonl"
    llm = llm_factory.get_llm(args.model, args.load_4bit)
    n = run(llm, pairs, docs, args.conds, priors, out, args.tau, args.overlap, args.max_input_tokens, args.max_calls, model_id)
    recs = read_jsonl(out)
    print(f"{n} new calls; {len(recs)} records in {out}")
    for c in CONDS:
        k = [r for r in recs if r["cond"] == c and not r.get("skipped_too_long")]
        if k:
            print(f"  {c}: n={len(k)}  accuracy={sum(r['correct'] for r in k) / len(k):.3f}  faithful={sum(r['faithful'] for r in k) / len(k):.3f}")


if __name__ == "__main__":
    main()
