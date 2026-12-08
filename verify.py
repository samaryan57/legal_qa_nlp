"""Step 4: independent model check of D^c / D^r. Flags pairs for the human reviewers; it never discards anything.

D^r is expected to be answered NotMentioned; D^c is expected to be answered with the flipped label a^c.
Use a model that is not under test (default: the 14B drafter, 4-bit).
"""
import argparse

from common import BUILD_DIR, append_jsonl, read_jsonl
from prompts import main_prompt
from scoring import parse_response


def verify_rows(llm, sample, cond_rows, cond, max_tokens=7000):
    by_id = {p["pair_id"]: p for p in sample}
    for r in cond_rows:
        p = by_id[r["pair_id"]]
        if cond == "dr":
            text, expected = r["dr_text"], "NotMentioned"
        else:
            if r["status"] != "ok":
                yield {"pair_id": r["pair_id"], "verifier_label": None, "verifier_ok": False, "verifier_evidence": []}
                continue
            text, expected = r["dc_text"], r["a_c"]
        prompt = main_prompt(text, p["hypothesis"])
        if llm.n_tokens(prompt) > max_tokens:
            yield {"pair_id": r["pair_id"], "verifier_label": None, "verifier_ok": False, "verifier_evidence": [],
                   "verifier_error": "too_long"}
            continue
        try:
            parsed = parse_response(llm.chat(prompt, temperature=0.0, max_new_tokens=512))
        except RuntimeError as e:
            if type(e).__name__ != "GPUOutOfMemory":
                raise
            yield {"pair_id": r["pair_id"], "verifier_label": None, "verifier_ok": False, "verifier_evidence": [],
                   "verifier_error": "oom"}
            continue
        yield {"pair_id": r["pair_id"], "verifier_label": parsed["label"], "verifier_ok": parsed["label"] == expected,
               "verifier_evidence": parsed["evidence"]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", choices=["dr", "dc"], required=True)
    ap.add_argument("--model", default="drafter")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--max-input-tokens", type=int, default=7000,
                    help="longer documents are not verified; their pairs go to the human reviewers as flagged")
    ap.add_argument("--sample", default=str(BUILD_DIR / "sample.jsonl"))
    args = ap.parse_args(argv)

    import llm_factory
    src = BUILD_DIR / ("dr.jsonl" if args.cond == "dr" else "dc_drafts.jsonl")
    out = BUILD_DIR / f"verify_{args.cond}.jsonl"
    sample = read_jsonl(args.sample)
    done = {r["pair_id"] for r in read_jsonl(out)}
    todo = [r for r in read_jsonl(src) if r["pair_id"] not in done]
    print(f"{len(done)} done, {len(todo)} to go")
    if todo:
        llm = llm_factory.get_llm(args.model, args.load_4bit)
        for i, v in enumerate(verify_rows(llm, sample, todo, args.cond, args.max_input_tokens), 1):
            append_jsonl(out, v)
            if i % 10 == 0:
                print(f"  verified {i}/{len(todo)}")
    rows = read_jsonl(out)
    print(f"not verified (too long or out of memory): {sum(bool(r.get('verifier_error')) for r in rows)}")
    print(f"verifier agrees with the expected label on {sum(r['verifier_ok'] for r in rows)}/{len(rows)} pairs")


if __name__ == "__main__":
    main()
