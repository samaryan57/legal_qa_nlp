"""Agreement between the two reviewers on the shared pairs (raw agreement and Cohen's kappa)."""
import argparse
from collections import Counter

from common import BUILD_DIR
from import_review import RANK, read_sheet


def kappa(a, b):
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n ** 2
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reviewers", nargs=2, default=["aryan", "biraj"])
    ap.add_argument("--sheets", nargs=4, metavar=("DC_1", "DC_2", "DR_1", "DR_2"),
                    help="explicit CSV paths (reviewer 1 and 2, D^c then D^r) instead of build/review_*.csv; "
                         "use this to compute agreement from each reviewer's independent first-pass verdicts")
    args = ap.parse_args(argv)
    r1, r2 = args.reviewers
    for cond in ("dc", "dr"):
        s = []
        for who in (r1, r2):
            if args.sheets:
                path = args.sheets[(0 if cond == "dc" else 2) + (0 if who == r1 else 1)]
            else:
                path = BUILD_DIR / f"review_{cond}_{who}.csv"
            rows = read_sheet(path)
            s.append({r["pair_id"]: (r["verdict"] or "").strip().lower() for r in rows if (r["verdict"] or "").strip().lower() in RANK})
        shared = sorted(set(s[0]) & set(s[1]))
        a, b = [s[0][p] for p in shared], [s[1][p] for p in shared]
        keep = lambda v: "discard" if v == "discard" else "keep"
        print(f"\nD^{cond[1]}: {len(shared)} shared pairs judged by both")
        if shared:
            print(f"  raw agreement (all verdicts): {sum(x == y for x, y in zip(a, b))}/{len(shared)}"
                  f" = {sum(x == y for x, y in zip(a, b)) / len(shared):.2f}; Cohen's kappa = {kappa(a, b):.2f}")
            ak, bk = [keep(x) for x in a], [keep(x) for x in b]
            print(f"  keep-vs-discard agreement: {sum(x == y for x, y in zip(ak, bk))}/{len(shared)}; kappa = {kappa(ak, bk):.2f}")
            for p, x, y in zip(shared, a, b):
                if x != y:
                    print(f"  disagree {p}: {r1}={x}, {r2}={y}")


if __name__ == "__main__":
    main()
