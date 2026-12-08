"""Step 5: export review sheets (CSV, open in Google Sheets or Excel), one D^c and one D^r sheet per reviewer.

Each reviewer fills `verdict` (and `revised_rewrites` when the verdict is 'revise'). Separate multiple spans with ' || '.
D^c sheet: every pair the reviewer owns (plus the shared agreement pairs). Verdicts: pass | revise | discard.
D^r sheet: pairs the verifier or the residual-text check flagged, the shared agreement pairs, and a random fraction of
the rest. Verdicts: pass | discard.
"""
import argparse
import csv
import hashlib

from common import BUILD_DIR, read_jsonl

SEP = " || "
DC_COLS = ["pair_id", "reviewer", "hypothesis", "original_label_a", "target_label_a_c", "method", "original_spans",
           "draft_rewrites", "warnings", "verifier_label", "verifier_ok", "verdict", "revised_rewrites", "notes"]
DR_COLS = ["pair_id", "reviewer", "hypothesis", "original_label_a", "removed_text", "residual_gold_text",
           "verifier_label", "verifier_ok", "verdict", "notes"]


def frac_pick(pair_id, frac):
    h = int(hashlib.md5(pair_id.encode()).hexdigest(), 16) % 10000
    return h < frac * 10000


def write_csv(path, cols, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reviewers", nargs=2, default=["aryan", "biraj"])
    ap.add_argument("--dr-sample-frac", type=float, default=0.3)
    args = ap.parse_args(argv)

    sample = read_jsonl(BUILD_DIR / "sample.jsonl")
    dc = {r["pair_id"]: r for r in read_jsonl(BUILD_DIR / "dc_drafts.jsonl")}
    dr = {r["pair_id"]: r for r in read_jsonl(BUILD_DIR / "dr.jsonl")}
    vdc = {r["pair_id"]: r for r in read_jsonl(BUILD_DIR / "verify_dc.jsonl")}
    vdr = {r["pair_id"]: r for r in read_jsonl(BUILD_DIR / "verify_dr.jsonl")}

    for who in args.reviewers:
        mine = [p for p in sample if p["owner"] in (who, "both")]
        dc_rows, dr_rows = [], []
        for p in mine:
            pid = p["pair_id"]
            d, v = dc.get(pid), vdc.get(pid, {})
            if d:
                dc_rows.append({"pair_id": pid, "reviewer": who, "hypothesis": p["hypothesis"],
                                "original_label_a": p["gold_label"], "target_label_a_c": d["a_c"], "method": d["method"] or "",
                                "original_spans": SEP.join(d["orig_spans"]), "draft_rewrites": SEP.join(d["rewrites"] or []),
                                "warnings": ",".join(d["warnings"]) + ("" if d["status"] == "ok" else "DRAFT_FAILED"),
                                "verifier_label": v.get("verifier_label") or "", "verifier_ok": v.get("verifier_ok", ""),
                                "verdict": "", "revised_rewrites": "", "notes": ""})
            r, v = dr.get(pid), vdr.get(pid, {})
            if r:
                flagged = r["residual_gold_text"] or not v.get("verifier_ok", False)
                if flagged or p["agreement"] or frac_pick(pid, args.dr_sample_frac):
                    dr_rows.append({"pair_id": pid, "reviewer": who, "hypothesis": p["hypothesis"],
                                    "original_label_a": p["gold_label"], "removed_text": SEP.join(r["removed_texts"]),
                                    "residual_gold_text": r["residual_gold_text"],
                                    "verifier_label": v.get("verifier_label") or "", "verifier_ok": v.get("verifier_ok", ""),
                                    "verdict": "", "notes": ""})
        write_csv(BUILD_DIR / f"review_dc_{who}.csv", DC_COLS, dc_rows)
        write_csv(BUILD_DIR / f"review_dr_{who}.csv", DR_COLS, dr_rows)
        print(f"{who}: {len(dc_rows)} D^c rows, {len(dr_rows)} D^r rows -> build/review_dc_{who}.csv, build/review_dr_{who}.csv")


if __name__ == "__main__":
    main()
