import json
import re
import string
from collections import Counter

_LABEL_MAP = {"entailment": "Entailment", "contradiction": "Contradiction", "notmentioned": "NotMentioned"}


def normalize_label(x):
    if not isinstance(x, str):
        return None
    return _LABEL_MAP.get(re.sub(r"[^a-z]", "", x.lower()))


def parse_response(text: str) -> dict:
    """Parse the model's JSON reply into {label, evidence, parsed_ok}."""
    obj = None
    m = re.search(r"\{.*\}", text, flags=re.S)
    cands = [m.group(0)] if m else []
    i = text.find("{")
    if i >= 0:  # model sometimes drops the closing brace after the evidence list
        cands.append(text[i:].rstrip() + "}")
    for c in cands:
        try:
            obj = json.loads(c)
            break
        except json.JSONDecodeError:
            obj = None
    if not isinstance(obj, dict):
        return {"label": None, "evidence": [], "parsed_ok": False}
    label = normalize_label(obj.get("label"))
    ev = obj.get("evidence", [])
    if isinstance(ev, str):
        ev = [ev]
    ev = [e for e in ev if isinstance(e, str) and e.strip()] if isinstance(ev, list) else []
    return {"label": label, "evidence": ev, "parsed_ok": label is not None}


def _norm(s: str) -> str:
    """Lowercase, unify curly quotes, collapse whitespace."""
    for a, b in (("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"')):
        s = s.replace(a, b)
    return " ".join(s.lower().split())


def segments(quote: str):
    """Split a quote into paragraph / sentence pieces so that stitched excerpts are checked piece by piece."""
    return [x.strip() for x in re.split(r"\n+|(?<=[.;])\s+(?=[A-Z0-9(])", quote) if x.strip()]


def is_verbatim(quote: str, doc_text: str) -> bool:
    """Every piece of the quote is an exact substring of the document (ignoring case, curly quotes, whitespace)."""
    d = _norm(doc_text)
    return all(_norm(x) in d for x in segments(quote))


def _tokens(s: str):
    s = s.lower().translate(str.maketrans("", "", string.punctuation))
    return s.split()


def token_prf(pred: str, gold: str):
    """SQuAD-style bag-of-words (precision, recall, F1)."""
    p, g = _tokens(pred), _tokens(gold)
    overlap = sum((Counter(p) & Counter(g)).values())
    if overlap == 0:
        return 0.0, 0.0, 0.0
    prec, rec = overlap / len(p), overlap / len(g)
    return prec, rec, 2 * prec * rec / (prec + rec)


def token_f1(pred: str, gold: str) -> float:
    return token_prf(pred, gold)[2]


def score_pair(parsed: dict, gold_label: str, gold_spans: list, doc_text: str,
               tau: float = 0.5, overlap: str = "f1") -> dict:
    """overlap: 'f1' (default, as in the proposal) or 'precision' (share of quoted tokens inside the gold spans)."""
    ev = parsed["evidence"]
    verbatim = [is_verbatim(e, doc_text) for e in ev]
    fabricated = any(not v for v in verbatim)
    correct = parsed["label"] == gold_label
    if gold_label == "NotMentioned":
        prec = rec = f1 = None
        faithful = parsed["label"] == "NotMentioned" and not ev
        failure = "faithful" if faithful else ("non_verbatim" if fabricated else ("cited_evidence" if ev else "wrong_label"))
    else:
        prec, rec, f1 = token_prf(" ".join(ev), " ".join(gold_spans)) if ev else (0.0, 0.0, 0.0)
        metric = f1 if overlap == "f1" else prec
        faithful = bool(ev) and not fabricated and metric >= tau
        failure = ("no_evidence" if not ev else "non_verbatim" if fabricated
                   else "low_overlap" if metric < tau else "faithful")
    return {"correct": correct, "verbatim": verbatim, "fabricated": fabricated, "f1": f1,
            "precision": prec, "recall": rec, "faithful": faithful, "failure": failure}
