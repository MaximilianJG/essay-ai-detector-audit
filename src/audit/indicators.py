"""Transparent writing indicators (no model): length, sentences, vocabulary variety, readability.

Shown next to the quality score as percentiles against PERSUADE students of the same grade.
"""
from __future__ import annotations

import re
import statistics as st

_SENT = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z0-9\"'(])")
_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def sentences(text: str) -> list[str]:
    parts = [s.strip() for p in re.split(r"\n\s*\n", text.strip()) for s in _SENT.split(p)]
    return [s for s in parts if _WORD.search(s)]


def words(text: str) -> list[str]:
    return _WORD.findall(text)


def syllables(word: str) -> int:
    w = word.lower()
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups)
    if w.endswith("e") and not w.endswith(("le", "ee")) and n > 1:
        n -= 1
    return max(1, n)


def mtld(tokens: list[str], threshold: float = 0.72) -> float:
    """Measure of Textual Lexical Diversity (McCarthy & Jarvis 2010), mean of both directions."""
    def one_way(seq):
        factors, types, count = 0.0, set(), 0
        for t in seq:
            types.add(t)
            count += 1
            if len(types) / count <= threshold:
                factors += 1
                types, count = set(), 0
        if count:
            ttr = len(types) / count
            factors += (1 - ttr) / (1 - threshold) if ttr < 1 else 0
        return len(seq) / factors if factors else float(len(seq))
    toks = [t.lower() for t in tokens]
    if len(toks) < 10:
        return float("nan")
    return (one_way(toks) + one_way(toks[::-1])) / 2


def compute(text: str) -> dict:
    w = words(text)
    s = sentences(text)
    lens = [len(words(x)) for x in s] or [0]
    n_w, n_s = len(w), max(1, len(s))
    syl = sum(syllables(x) for x in w)
    fk = 0.39 * (n_w / n_s) + 11.8 * (syl / max(1, n_w)) - 15.59 if n_w else float("nan")
    return {
        "words": n_w,
        "sentences": len(s),
        "paragraphs": len([p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]),
        "sentence_len_mean": round(st.mean(lens), 2),
        "sentence_len_sd": round(st.pstdev(lens), 2),
        "vocab_mtld": round(mtld(w), 1),
        "fk_grade": round(fk, 1),
    }


LABELS = {
    "words": "Length (words)",
    "sentence_len_mean": "Average sentence length",
    "sentence_len_sd": "Sentence-length variety",
    "vocab_mtld": "Vocabulary variety (MTLD)",
    "fk_grade": "Readability grade (Flesch-Kincaid)",
}
