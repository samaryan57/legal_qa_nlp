"""Span arithmetic and text edits (no model needed)."""
import re


def merge_intervals(text: str, intervals):
    """Sort, drop whitespace-only spans, and merge spans that overlap or are separated only by whitespace."""
    ivs = sorted((int(s), int(e)) for s, e in intervals if e > s and text[int(s):int(e)].strip())
    merged = []
    for s, e in ivs:
        if merged and (s <= merged[-1][1] or not text[merged[-1][1]:s].strip()):
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def apply_edits(text: str, intervals, replacements) -> str:
    """Replace each (start, end) interval of text with the matching replacement. Intervals must not overlap."""
    assert len(intervals) == len(replacements)
    out = text
    for (s, e), r in sorted(zip(intervals, replacements), key=lambda x: x[0][0], reverse=True):
        out = out[:s] + r + out[e:]
    return out


def keep_edges(orig: str, new: str) -> str:
    """Give `new` the same leading and trailing whitespace as `orig`."""
    lead = orig[: len(orig) - len(orig.lstrip())]
    trail = orig[len(orig.rstrip()):]
    return lead + new.strip() + trail


_MODALS = [  # (pattern, replacement); checked on lower-case text
    (r"\bshall not\b", "may"),
    (r"\bmay not\b", "may"),
    (r"\bmust not\b", "may"),
    (r"\bshall\b(?! not)", "shall not"),
    (r"\bmay\b(?! not)", "shall not"),
    (r"\bmust\b(?! not)", "must not"),
]


def flip_modal(text: str):
    """Rule-based flip for a span that contains exactly one modal verb ('shall', 'may', 'must', or their negations).
    Returns the edited text, or None when the rule does not apply (zero or several modals)."""
    hits = []
    for pat, rep in _MODALS:
        for m in re.finditer(pat, text, flags=re.I):
            hits.append((m.start(), m.end(), rep))
    if len(hits) != 1:
        return None
    s, e, rep = hits[0]
    if text[s].isupper():
        rep = rep[0].upper() + rep[1:]
    return text[:s] + rep + text[e:]


def build_passage(text: str, regions, ctx: int = 300) -> str:
    """Context windows around each region, with the regions marked <<S1>>...<</S1>>, <<S2>>..., joined by [...]."""
    wins = []
    for i, (s, e) in enumerate(regions):
        ws, we = max(0, s - ctx), min(len(text), e + ctx)
        if wins and ws <= wins[-1][1]:
            wins[-1][1] = max(wins[-1][1], we)
            wins[-1][2].append(i)
        else:
            wins.append([ws, we, [i]])
    pieces = []
    for ws, we, idxs in wins:
        piece = text[ws:we]
        for i in sorted(idxs, reverse=True):
            s, e = regions[i]
            piece = piece[: s - ws] + f"<<S{i + 1}>>" + text[s:e] + f"<</S{i + 1}>>" + piece[e - ws:]
        pieces.append(piece)
    return "\n[...]\n".join(pieces)


def norm(s: str) -> str:
    return " ".join(s.lower().split())
