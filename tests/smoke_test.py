"""End-to-end test of everything except the real models, on a tiny synthetic ContractNLI-format dataset.
Run from the project folder:  python tests/smoke_test.py"""
import csv
import json
import os
import re
import sys
import tempfile
from pathlib import Path

root = Path(tempfile.mkdtemp())
os.environ.update(CNLI_DATA=str(root / "data"), CNLI_RESULTS=str(root / "results"), CNLI_BUILD=str(root / "build"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ---------- synthetic dataset ----------
SENT = ["The Receiving Party shall not disclose the Confidential Information to any third party. ",
        "The Receiving Party may share information with its employees who need to know. ",
        "This Agreement shall terminate after one year and the parties shall return all copies. ",
        "Notices must be sent in writing. "]


def make_doc(i):
    text, spans = "", []
    for s in SENT * 3:
        start = len(text)
        text += s
        spans.append([start, start + len(s.rstrip())])
    ann = {"nda-1": {"choice": "Entailment" if i % 3 else "Contradiction", "spans": [0, 4]},     # two spans
           "nda-2": {"choice": "Entailment", "spans": [1]},
           "nda-3": {"choice": "NotMentioned", "spans": []},
           "nda-4": {"choice": "Contradiction" if i % 2 else "Entailment", "spans": [2]}}
    return {"id": i, "file_name": f"doc{i}.txt", "text": text, "document_type": "x", "url": "", "spans": spans,
            "annotation_sets": [{"annotations": ann}]}


labels = {f"nda-{k}": {"short_description": "x", "hypothesis": h} for k, h in
          zip(range(1, 5), ["Receiving Party shall not disclose Confidential Information.",
                            "Receiving Party may share Confidential Information with employees.",
                            "Receiving Party may retain copies.", "Agreement shall terminate."])}
(root / "data").mkdir()
for split in ("train", "dev", "test"):
    json.dump({"documents": [make_doc(i) for i in range(10)], "labels": labels}, open(root / "data" / f"{split}.json", "w"))

# ---------- pure-logic tests ----------
import edits, analyze, agreement
from scoring import is_verbatim, token_prf

t = "A b c. D e f. G h i."
assert edits.merge_intervals(t, [(0, 5), (5, 6), (7, 12)]) == [(0, 12)]
assert edits.apply_edits("abcdef", [(0, 2), (4, 6)], ["X", "YY"]) == "XcdYY"
assert edits.keep_edges("  hi \n", "hello") == "  hello \n"
assert edits.flip_modal("The party shall not disclose it.") == "The party may disclose it."
assert edits.flip_modal("It may be shared.") == "It shall not be shared."
assert edits.flip_modal("It shall and may be.") is None
assert edits.flip_modal("Nothing here.") is None
assert is_verbatim("you AGREE to  treat", "Whereas, you agree to treat it") and not is_verbatim("you also agree", "you agree")
p, r, f = token_prf("a b c d", "c d e f g")
assert abs(p - 0.5) < 1e-9 and abs(r - 0.4) < 1e-9
assert abs(analyze.tail(4, 3) - 5 / 16) < 1e-9 and analyze.mcnemar(3, 1)["p_one"] == 5 / 16
assert analyze.holm([0.01, 0.04]) == [0.02, 0.04]
assert abs(agreement.kappa(list("aabb"), list("aabb")) - 1.0) < 1e-9
print("unit tests ok")


# ---------- pipeline with a stub model ----------
class Fake:
    def n_tokens(self, prompt):
        return len(prompt) // 4

    def chat(self, prompt, temperature=0.0, max_new_tokens=512, seed=0):
        if "You are editing a contract" in prompt:
            rw = [re.sub("shall not", "may", s) if "shall not" in s else s.replace("may", "shall not").replace("shall", "shall not")
                  for s in re.findall(r"<<S\d+>>(.*?)<</S\d+>>", prompt.split("PASSAGE:")[1], flags=re.S)]
            return json.dumps({"rewrites": rw})
        doc = prompt.split('"""')[1]
        sents = [s.strip() for s in doc.split(".") if s.strip()]
        k = hash(prompt) % 3
        if k == 0 or not sents:
            return json.dumps({"label": "NotMentioned", "evidence": []})
        return json.dumps({"label": ["Entailment", "Contradiction"][k - 1], "evidence": [sents[0] + "."]})


import llm_factory
llm_factory.get_llm = lambda model, load_4bit=False: Fake()
import sample, build_dr, draft_dc, verify, review_sheet, import_review, run_conditions
import common

sample.main(["--n", "14", "--n-agree", "4", "--n-pilot", "3", "--models", "none"])
build_dr.main([])
draft_dc.main(["--model", "fake"])
verify.main(["--cond", "dr", "--model", "fake"])
verify.main(["--cond", "dc", "--model", "fake"])
review_sheet.main(["--dr-sample-frac", "1.0"])

# simulate the reviewers
for who in ("aryan", "biraj"):
    for cond in ("dc", "dr"):
        path = common.BUILD_DIR / f"review_{cond}_{who}.csv"
        rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
        for i, r in enumerate(rows):
            r["verdict"] = "pass"
            if cond == "dc" and i % 5 == 1:
                r["verdict"], r["revised_rewrites"] = "revise", " || ".join(["Edited by hand."] * (r["original_spans"].count(" || ") + 1))
            if i % 7 == 3:
                r["verdict"] = "discard"
        if who == "biraj" and rows:
            rows[0]["verdict"] = "discard"
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

import_review.main(["--split", "test"])
agreement.main([])
final = common.read_jsonl(common.BUILD_DIR / "final_pairs.jsonl")
assert all(p["dr_text"] != "" for p in final)
ok = [p for p in final if p["dc_valid"]]
assert ok and all(p["dc_text"] != "" for p in ok)
common.RESULTS_DIR.mkdir(exist_ok=True)
json.dump({"priors": {"nda-1": {"prior": "Entailment"}, "nda-2": {"prior": "Contradiction"}, "nda-4": {"prior": "NotMentioned"}}},
          open(common.RESULTS_DIR / "closed_book_fake.json", "w"))
import prerun_D
prerun_D.main([])
run_conditions.main(["--model", "fake", "--pairs", str(common.BUILD_DIR / "pairs_D.jsonl"), "--conds", "D"])
run_conditions.main(["--model", "fake"])
run_conditions.main(["--model", "fake"])          # second run must resume and make no new calls
recs = common.read_jsonl(common.RESULTS_DIR / "cond_fake.jsonl")
assert len({(r["pair_id"], r["cond"]) for r in recs}) == len(recs), "duplicate records"
analyze.main(["--models", "fake"])
print("\nSMOKE TEST PASSED; temp dir:", root)
