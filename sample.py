"""Step 1: draw the evaluation sample of Entailment/Contradiction pairs from a split.

Stratified by hypothesis and gold label; hypotheses on which a model holds a committed closed-book prior (Entailment or
Contradiction) are oversampled so that the genuine-conflict subset is large enough. Also marks the 20-pair agreement
subset (checked by both reviewers), a 20-pair pilot subset, and assigns the remaining pairs to the reviewers.
"""
import argparse
import random
from collections import Counter, defaultdict

from common import BUILD_DIR, RESULTS_DIR, make_pair_id, model_tag, read_jsonl, resolve_model, write_jsonl
from data import gold_pairs, hypotheses, load_split, span_indices


def committed_hypotheses(models):
    committed = set()
    found = 0
    for m in models:
        path = RESULTS_DIR / f"closed_book_{model_tag(resolve_model(m))}.json"
        if not path.exists():
            print(f"[warn] {path} not found: run closed_book.py for '{m}' first")
            continue
        import json
        found += 1
        priors = json.load(open(path))["priors"]
        committed |= {h for h, v in priors.items() if v["prior"] in ("Entailment", "Contradiction")}
    return committed, found


def allocate(avail, n, base_frac, priority):
    """Per-hypothesis quotas: a base share for every hypothesis, the rest spread over the priority hypotheses."""
    hyps = sorted(avail)
    base = max(1, round(n * base_frac / len(hyps)))
    quota = {h: min(avail[h], base) for h in hyps}
    order = [h for h in hyps if h in priority] + [h for h in hyps if h not in priority]
    remaining = n - sum(quota.values())
    while remaining > 0:
        progressed = False
        for h in order:
            if remaining > 0 and quota[h] < avail[h]:
                quota[h] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break
    return quota


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=180)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--models", nargs="+", default=["qwen", "llama"], help="models whose closed-book priors guide oversampling")
    ap.add_argument("--reviewers", nargs=2, default=["aryan", "biraj"])
    ap.add_argument("--n-agree", type=int, default=20)
    ap.add_argument("--n-pilot", type=int, default=20)
    ap.add_argument("--c-share", type=float, default=0.3, help="target share of gold-Contradiction pairs within a hypothesis")
    ap.add_argument("--base-frac", type=float, default=0.4, help="share of n spread evenly over all hypotheses")
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    d = load_split(args.split)
    hyps = hypotheses(d)
    pool = defaultdict(lambda: {"Entailment": [], "Contradiction": []})
    for doc in d["documents"]:
        for p in gold_pairs(doc):
            if p["label"] in ("Entailment", "Contradiction"):
                pool[p["hypothesis_id"]][p["label"]].append(
                    {"doc_id": doc["id"], "file_name": doc["file_name"], "hypothesis_id": p["hypothesis_id"],
                     "gold_label": p["label"], "span_idx": span_indices(doc, p["hypothesis_id"])})

    committed, found = committed_hypotheses(args.models)
    priority = committed if committed else set(pool)
    avail = {h: len(v["Entailment"]) + len(v["Contradiction"]) for h, v in pool.items()}
    quota = allocate(avail, min(args.n, sum(avail.values())), args.base_frac, priority)

    chosen = []
    for h, q in quota.items():
        E, C = pool[h]["Entailment"], pool[h]["Contradiction"]
        nC = min(len(C), round(args.c_share * q))
        nE = q - nC
        if nE > len(E):
            nE = len(E)
            nC = min(len(C), q - nE)
        chosen += rng.sample(E, nE) + rng.sample(C, nC)
    rng.shuffle(chosen)

    for i, r in enumerate(chosen):
        r["pair_id"] = make_pair_id(r["doc_id"], r["hypothesis_id"])
        r["hypothesis"] = hyps[r["hypothesis_id"]]
        r["direction"] = "E2C" if r["gold_label"] == "Entailment" else "C2E"
        r["owner"] = args.reviewers[i % 2]
        r["agreement"] = False
        r["pilot"] = False
    # agreement subset: both reviewers; include Contradiction-gold pairs (about a quarter) when available
    Cs = [r for r in chosen if r["gold_label"] == "Contradiction"]
    Es = [r for r in chosen if r["gold_label"] == "Entailment"]
    k_c = min(len(Cs), round(args.n_agree * 0.25))
    for r in rng.sample(Cs, k_c) + rng.sample(Es, min(len(Es), args.n_agree - k_c)):
        r["agreement"], r["owner"] = True, "both"
    for r in rng.sample(chosen, min(len(chosen), args.n_pilot)):
        r["pilot"] = True

    out = BUILD_DIR / "sample.jsonl"
    write_jsonl(out, chosen)
    print(f"Wrote {len(chosen)} pairs to {out} (closed-book priors found for {found} model(s))")
    print(f"{'hypothesis':8s} {'committed':>9s} {'quota':>5s} {'E':>4s} {'C':>4s}")
    cnt = Counter((r["hypothesis_id"], r["gold_label"]) for r in chosen)
    for h in sorted(quota, key=lambda x: int(x.split('-')[1])):
        print(f"{h:8s} {str(h in committed):>9s} {quota[h]:5d} {cnt[(h, 'Entailment')]:4d} {cnt[(h, 'Contradiction')]:4d}")
    print("owners:", dict(Counter(r["owner"] for r in chosen)), "| E2C:", sum(r["direction"] == "E2C" for r in chosen),
          "C2E:", sum(r["direction"] == "C2E" for r in chosen))


if __name__ == "__main__":
    main()
