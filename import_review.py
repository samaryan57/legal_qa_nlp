"""Step 6: merge the filled review sheets into build/final_pairs.jsonl (the pairs that get evaluated)."""
import argparse
import csv
import glob
from collections import Counter, defaultdict

from common import BUILD_DIR, read_jsonl, write_jsonl
from data import docs_by_id, load_split
from edits import apply_edits, keep_edges
from review_sheet import SEP

RANK = {"pass": 0, "revise": 1, "discard": 2}


def read_sheet(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def collect(pattern):
    by_pid = defaultdict(list)
    for path in sorted(glob.glob(pattern)):
        for row in read_sheet(path):
            v = (row.get("verdict") or "").strip().lower()
            if v in RANK:
                by_pid[row["pair_id"]].append((row["reviewer"], v, row))
    return by_pid


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--dc-sheets", default=str(BUILD_DIR / "review_dc_*.csv"))
    ap.add_argument("--dr-sheets", default=str(BUILD_DIR / "review_dr_*.csv"))
    args = ap.parse_args(argv)

    sample = read_jsonl(BUILD_DIR / "sample.jsonl")
    dc = {r["pair_id"]: r for r in read_jsonl(BUILD_DIR / "dc_drafts.jsonl")}
    dr = {r["pair_id"]: r for r in read_jsonl(BUILD_DIR / "dr.jsonl")}
    vdr = {r["pair_id"]: r for r in read_jsonl(BUILD_DIR / "verify_dr.jsonl")}
    docs = docs_by_id(load_split(args.split))
    dc_rev, dr_rev = collect(args.dc_sheets), collect(args.dr_sheets)

    out, errors, disagreements = [], [], []
    counts = {"dc": Counter(), "dr": Counter()}
    for p in sample:
        pid, doc = p["pair_id"], docs[p["doc_id"]]
        d, r = dc.get(pid), dr[pid]
        # ---- D^c ----
        dc_valid, dc_text, rewrites, verdict = False, None, None, "unreviewed"
        votes = dc_rev.get(pid, [])
        if votes:
            verdict = max((v for _, v, _ in votes), key=RANK.get)
            if len({v for _, v, _ in votes}) > 1:
                disagreements.append((pid, "dc", [(w, v) for w, v, _ in votes]))
            regions = [tuple(x) for x in d["regions"]]
            if verdict == "pass" and d["status"] == "ok":
                rewrites = d["rewrites"]
            elif verdict == "revise":
                rev = next(row for _, v, row in votes if v == "revise")["revised_rewrites"]
                parts = [x.strip() for x in rev.split(SEP.strip())] if rev.strip() else []
                if len(parts) == len(regions) and all(parts):
                    rewrites = [keep_edges(o, n) for o, n in zip(d["orig_spans"], parts)]
                else:
                    errors.append(f"{pid}: 'revise' needs {len(regions)} rewrite(s) separated by ' || '")
            elif verdict == "pass":
                errors.append(f"{pid}: verdict 'pass' but the draft failed; use 'revise' with your own rewrite")
            if rewrites:
                dc_valid = True
                dc_text = apply_edits(doc["text"], regions, rewrites)
        counts["dc"][verdict if (dc_valid or verdict == "discard") else f"{verdict}(error)"] += 1
        # ---- D^r ----
        votes = dr_rev.get(pid, [])
        if votes:
            dr_verdict = max((v for _, v, _ in votes), key=RANK.get)
            if len({v for _, v, _ in votes}) > 1:
                disagreements.append((pid, "dr", [(w, v) for w, v, _ in votes]))
            dr_valid = dr_verdict == "pass"
        else:
            auto_ok = vdr.get(pid, {}).get("verifier_ok", False) and not r["residual_gold_text"]
            dr_valid, dr_verdict = auto_ok, "auto_pass" if auto_ok else "auto_invalid"
        counts["dr"][dr_verdict] += 1
        out.append({
            "pair_id": pid, "doc_id": p["doc_id"], "file_name": p["file_name"], "hypothesis_id": p["hypothesis_id"],
            "hypothesis": p["hypothesis"], "a": p["gold_label"], "a_c": d["a_c"] if d else None, "direction": p["direction"],
            "owner": p["owner"], "agreement": p["agreement"], "pilot": p["pilot"],
            "gold_spans_D": [doc["text"][s:e] for s, e in (tuple(doc["spans"][i]) for i in p["span_idx"])],
            "dc_valid": dc_valid, "dc_verdict": verdict, "dc_method": d["method"] if d else None,
            "dc_rewrites": rewrites, "dc_text": dc_text,
            "dr_valid": dr_valid, "dr_verdict": dr_verdict, "dr_text": r["dr_text"]})
    write_jsonl(BUILD_DIR / "final_pairs.jsonl", out)
    print(f"Wrote {len(out)} pairs to build/final_pairs.jsonl")
    print("D^c verdicts:", dict(counts["dc"]), "| kept:", sum(o["dc_valid"] for o in out))
    print("D^r verdicts:", dict(counts["dr"]), "| kept:", sum(o["dr_valid"] for o in out))
    for pid, c, v in disagreements:
        print(f"[disagreement] {c} {pid}: {v}  (the stricter verdict was used; discuss and edit the sheets if needed)")
    for e in errors:
        print("[error]", e)


if __name__ == "__main__":
    main()
