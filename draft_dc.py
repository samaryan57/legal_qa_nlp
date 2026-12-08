"""Step 3: draft D^c (all annotated spans rewritten to imply the opposite label).

Rule-based flip for single-span pairs with exactly one modal verb; an LLM drafts everything else.
Every draft is checked by a person later, so this only has to be a good first attempt.
"""
import argparse
import json
import re

from common import BUILD_DIR, append_jsonl, opposite, read_jsonl
from data import docs_by_id, load_split
from edits import apply_edits, build_passage, flip_modal, keep_edges, merge_intervals, norm

PROMPT = """You are editing a contract for a research study.

STATEMENT: {hypothesis}

Below is a passage from a contract. Some spans are marked <<S1>>...<</S1>>, <<S2>>...<</S2>>, and so on. Together the marked spans currently {current} the statement.

Rewrite every marked span so that the contract now clearly {target} the statement. Rules:
- Change as few words as possible.
- Keep each span's role in its sentence so the passage stays grammatical.
- Keep the legal drafting style. Do not add commentary.
- Each rewrite replaces only its own span (without the markers).

PASSAGE:
{passage}

Respond in JSON only: {"rewrites": ["<new text of S1>", ...]} with exactly {k} entries, in order."""


def make_prompt(hypothesis, a, passage, k):
    cur = "supports" if a == "Entailment" else "contradicts"
    tgt = "contradicts" if a == "Entailment" else "supports"
    return (PROMPT.replace("{hypothesis}", hypothesis).replace("{current}", cur).replace("{target}", tgt)
            .replace("{passage}", passage).replace("{k}", str(k)))


def parse_rewrites(raw, k):
    m = re.search(r"\{.*\}", raw, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    rw = obj.get("rewrites") if isinstance(obj, dict) else None
    if isinstance(rw, list) and len(rw) == k and all(isinstance(x, str) and x.strip() for x in rw):
        return [clean_rewrite(x) for x in rw]
    return None


_LEAK = re.compile(r"<<\s*/?\s*S\d+\s*>>?|<</\s*S\d+\s*>>?|</?\s*new text of S\d+\s*>", re.I)


def clean_rewrite(x):
    """Remove span markers or placeholder tags the model copied into its answer."""
    return _LEAK.sub("", x).strip()


def rewrite_ok(orig, rw):
    """A usable draft: no span ballooned and at least one span actually changed."""
    if any(len(r) > 2 * len(o) + 60 for o, r in zip(orig, rw)):
        return False
    return any(norm(o) != norm(r) for o, r in zip(orig, rw))


def draft_pair(llm, pair, doc, use_rules=True, retries=2):
    text = doc["text"]
    regions = merge_intervals(text, [tuple(doc["spans"][i]) for i in pair["span_idx"]])
    orig = [text[s:e] for s, e in regions]
    a = pair["gold_label"]
    row = {"pair_id": pair["pair_id"], "a": a, "a_c": opposite(a), "regions": [list(r) for r in regions],
           "orig_spans": orig, "method": None, "rewrites": None, "warnings": [], "status": "failed", "dc_text": None}
    rewrites = None
    if use_rules and len(regions) == 1:
        f = flip_modal(orig[0])
        if f:
            rewrites, row["method"] = [keep_edges(orig[0], f)], "rule"
    if rewrites is None and regions:
        prompt = make_prompt(pair["hypothesis"], a, build_passage(text, regions), len(regions))
        for attempt in range(retries + 1):
            out = llm.chat(prompt, temperature=0.0 if attempt == 0 else 0.7, max_new_tokens=1024, seed=attempt)
            rw = parse_rewrites(out, len(regions))
            if rw:
                cand = [keep_edges(o, r) for o, r in zip(orig, rw)]
                rewrites, row["method"] = cand, "llm"
                if rewrite_ok(orig, cand):
                    break
    if rewrites:
        for o, r in zip(orig, rewrites):
            if norm(o) == norm(r):
                row["warnings"].append("unchanged")
            if len(r) > 3 * len(o) + 80:
                row["warnings"].append("much_longer")
        row.update(rewrites=rewrites, status="ok", dc_text=apply_edits(text, [tuple(r) for r in regions], rewrites))
    return row


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--sample", default=str(BUILD_DIR / "sample.jsonl"))
    ap.add_argument("--model", default="drafter", help="drafter (Qwen2.5-14B-Instruct) | qwen | llama | HF id")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--no-rules", action="store_true")
    ap.add_argument("--pilot-only", action="store_true")
    ap.add_argument("--out", default=str(BUILD_DIR / "dc_drafts.jsonl"))
    args = ap.parse_args(argv)

    import llm_factory
    sample = read_jsonl(args.sample)
    if args.pilot_only:
        sample = [p for p in sample if p["pilot"]]
    done = {r["pair_id"] for r in read_jsonl(args.out)}
    todo = [p for p in sample if p["pair_id"] not in done]
    print(f"{len(done)} drafts already done, {len(todo)} to go")
    if not todo:
        return
    docs = docs_by_id(load_split(args.split))
    llm = llm_factory.get_llm(args.model, args.load_4bit)
    for i, p in enumerate(todo, 1):
        append_jsonl(args.out, draft_pair(llm, p, docs[p["doc_id"]], use_rules=not args.no_rules))
        if i % 10 == 0 or i == len(todo):
            print(f"  drafted {i}/{len(todo)}")
    rows = read_jsonl(args.out)
    print("status:", {s: sum(r['status'] == s for r in rows) for s in ('ok', 'failed')},
          "| rule:", sum(r['method'] == 'rule' for r in rows), "llm:", sum(r['method'] == 'llm' for r in rows))


if __name__ == "__main__":
    main()
