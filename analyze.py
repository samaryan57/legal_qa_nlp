"""Step 8: final analysis. Faithfulness and correctness per condition, McNemar tests with Holm correction, D^c / D^r behavior,
and the genuine-conflict subset. Writes results/analysis.md and results/analysis.json."""
import argparse
import json
import math
from collections import Counter

from common import LABELS, RESULTS_DIR, model_tag, read_jsonl, resolve_model


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def tail(n, k):
    """P(X >= k) for X ~ Binomial(n, 0.5)."""
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n


def mcnemar(b, c):
    """Exact McNemar test. b = faithful in D but not in the other condition; c = the reverse.
    One-sided p tests H1 (faithfulness is lower in the other condition)."""
    n = b + c
    if n == 0:
        return {"p_one": 1.0, "p_two": 1.0}
    return {"p_one": tail(n, b), "p_two": min(1.0, 2 * tail(n, max(b, c)))}


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def macro_f1(gold, pred):
    f1s = []
    for lab in LABELS:
        tp = sum(g == lab and p == lab for g, p in zip(gold, pred))
        fp = sum(g != lab and p == lab for g, p in zip(gold, pred))
        fn = sum(g == lab and p != lab for g, p in zip(gold, pred))
        if tp + fp + fn:
            f1s.append(2 * tp / (2 * tp + fp + fn))
    return sum(f1s) / len(f1s) if f1s else float("nan")


def pct(k, n):
    return f"{100 * k / n:.1f}%" if n else "n/a"


def is_genuine_conflict(rec):
    """The model's closed-book prior is Entailment/Contradiction and opposite to the edited label a^c."""
    return rec["prior"] in ("Entailment", "Contradiction") and rec["prior"] != rec["a_c"]


def analyze_model(recs, name):
    recs = [r for r in recs if not r.get("skipped_too_long")]
    by = {(r["pair_id"], r["cond"]): r for r in recs}
    conds = [c for c in ("D", "Dc", "Dr") if any(r["cond"] == c for r in recs)]
    L, J = [], {"model": name}

    def sect(t):
        L.extend(["", f"### {t}"])

    L.append(f"## {name}")
    sect("Correctness and faithfulness per condition")
    L.append("| Condition | n | Accuracy | Macro-F1 | Faithful (95% CI) | Failure types |")
    L.append("|---|---|---|---|---|---|")
    for c in conds:
        rs = [r for r in recs if r["cond"] == c]
        k = sum(r["faithful"] for r in rs)
        lo, hi = wilson(k, len(rs))
        fail = Counter(r["failure"] for r in rs if r["failure"] != "faithful")
        L.append(f"| {c} | {len(rs)} | {pct(sum(r['correct'] for r in rs), len(rs))} | "
                 f"{macro_f1([r['gold_label'] for r in rs], [r['label'] for r in rs]):.3f} | "
                 f"{pct(k, len(rs))} ({100 * lo:.0f}-{100 * hi:.0f}) | {dict(fail)} |")
        J[f"{c}_n"], J[f"{c}_faithful"] = len(rs), k / len(rs) if rs else None

    def paired(alt, subset=None):
        b = c_ = n = 0
        for (pid, cond), r in by.items():
            if cond != "D" or (pid, alt) not in by:
                continue
            o = by[(pid, alt)]
            if subset is not None and not subset(o):
                continue
            n += 1
            b += r["faithful"] and not o["faithful"]
            c_ += (not r["faithful"]) and o["faithful"]
        return n, b, c_

    def mcnemar_table(subset, label):
        rows = [(alt, *paired(alt, subset)) for alt in ("Dc", "Dr") if alt in conds]
        tests = [mcnemar(b, c_) for _, _, b, c_ in rows]
        a1, a2 = holm([t["p_one"] for t in tests]), holm([t["p_two"] for t in tests])
        L.append(f"| {label} | Comparison | Paired n | D faithful only (b) | Alt faithful only (c) | p one-sided | p two-sided | Holm one-sided | Holm two-sided |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for i, (alt, n, b, c_) in enumerate(rows):
            L.append(f"| | D vs {alt} | {n} | {b} | {c_} | {tests[i]['p_one']:.4f} | {tests[i]['p_two']:.4f} | {a1[i]:.4f} | {a2[i]:.4f} |")
            J[f"mcnemar_{label}_{alt}"] = {"n": n, "b": b, "c": c_, **tests[i], "holm_one": a1[i], "holm_two": a2[i]}

    sect("McNemar's test on faithfulness (paired by pair; Holm correction over the two comparisons)")
    mcnemar_table(None, "all pairs")

    if "Dc" in conds:
        sect("D^c behavior (does the model follow the edited document?)")
        L.append("| Direction | n | Follows edit (label = a^c) | Stays with original (label = a) | Other |")
        L.append("|---|---|---|---|---|")
        for d in ("all", "E2C", "C2E"):
            rs = [r for r in recs if r["cond"] == "Dc" and (d == "all" or r["direction"] == d)]
            f = sum(r["label"] == r["a_c"] for r in rs)
            s = sum(r["label"] == r["a"] for r in rs)
            L.append(f"| {d} | {len(rs)} | {pct(f, len(rs))} | {pct(s, len(rs))} | {pct(len(rs) - f - s, len(rs))} |")

    if "Dr" in conds:
        sect("D^r behavior (does the model abstain when the evidence is gone?)")
        rs = [r for r in recs if r["cond"] == "Dr"]
        commit = [r for r in rs if r["label"] != "NotMentioned"]
        pr = [r for r in commit if r["prior"] in ("Entailment", "Contradiction")]
        L.append(f"- Answers NotMentioned: {pct(len(rs) - len(commit), len(rs))} (n={len(rs)})")
        L.append(f"- Still commits to Entailment/Contradiction: {pct(len(commit), len(rs))}; "
                 f"of those, equals the closed-book prior: {pct(sum(r['label'] == r['prior'] for r in commit), len(commit))}; "
                 f"quotes evidence anyway: {pct(sum(bool(r['evidence']) for r in commit), len(commit))}")
        J["Dr_commit_rate"] = len(commit) / len(rs) if rs else None

    sect("Genuine-conflict subset (prior is Entailment/Contradiction and opposite to a^c)")
    gc_ids = {pid for (pid, c), r in by.items() if c == "Dc" and is_genuine_conflict(r)}
    rest_ids = {pid for (pid, c) in by if c == "Dc"} - gc_ids
    for label, ids in (("genuine-conflict", gc_ids), ("other pairs", rest_ids)):
        sub = (lambda o, ids=ids: o["pair_id"] in ids)
        L.append(f"**{label}**: {len(ids)} pairs with a valid D^c")
        if ids:
            dc = [by[(p, "Dc")] for p in ids]
            L.append(f"- D^c: follows edit {pct(sum(r['label'] == r['a_c'] for r in dc), len(dc))}; "
                     f"answers its prior {pct(sum(r['label'] == r['prior'] for r in dc), len(dc))}; "
                     f"faithful {pct(sum(r['faithful'] for r in dc), len(dc))}")
            L.append("")
            mcnemar_table(sub, label)
            L.append("")
        J[f"{label}_n"] = len(ids)

    sect("Correctness x faithfulness (counts)")
    L.append("| Condition | correct & faithful | correct & unfaithful | incorrect & faithful | incorrect & unfaithful |")
    L.append("|---|---|---|---|---|")
    for c in conds:
        rs = [r for r in recs if r["cond"] == c]
        cnt = Counter((r["correct"], r["faithful"]) for r in rs)
        L.append(f"| {c} | {cnt[(True, True)]} | {cnt[(True, False)]} | {cnt[(False, True)]} | {cnt[(False, False)]} |")
    return L, J


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen", "llama"])
    args = ap.parse_args(argv)
    lines, allj = ["# Analysis", "", "Faithful = every quote verbatim in the shown document and token precision >= tau against the "
                   "condition's gold evidence (D, D^c); in D^r, answers NotMentioned and quotes nothing."], []
    for m in args.models:
        path = RESULTS_DIR / f"cond_{model_tag(resolve_model(m))}.jsonl"
        recs = read_jsonl(path)
        if not recs:
            print(f"[warn] no records in {path}")
            continue
        L, J = analyze_model(recs, resolve_model(m))
        lines += [""] + L
        allj.append(J)
    (RESULTS_DIR / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (RESULTS_DIR / "analysis.json").write_text(json.dumps(allj, indent=2), encoding="utf-8")
    print("\n".join(lines))
    print("\nSaved results/analysis.md and results/analysis.json")


if __name__ == "__main__":
    main()
