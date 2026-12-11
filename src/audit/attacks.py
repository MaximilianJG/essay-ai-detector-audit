"""Simple attacks on AI essays: typos, higher temperature, LLM paraphrase.

Each attack returns new text; the original row is never modified.
"""
from __future__ import annotations

import random
import re

from audit.generate import chat, essay_messages

# QWERTY neighbours for realistic slips.
_KB = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
_POS = {ch: (r, c) for r, row in enumerate(_KB) for c, ch in enumerate(row)}


def _neighbour(ch: str, rng: random.Random) -> str:
    low = ch.lower()
    if low not in _POS:
        return ch
    r, c = _POS[low]
    cands = [_KB[rr][cc] for rr in (r - 1, r, r + 1) for cc in (c - 1, c, c + 1)
             if 0 <= rr < 3 and 0 <= cc < len(_KB[rr]) and (rr, cc) != (r, c)]
    out = rng.choice(cands)
    return out.upper() if ch.isupper() else out


def _typo(word: str, rng: random.Random) -> str:
    i = rng.randrange(len(word))
    kind = rng.choice(["swap", "drop", "double", "neighbour"])
    if kind == "swap" and i < len(word) - 1:
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if kind == "drop":
        return word[:i] + word[i + 1:]
    if kind == "double":
        return word[:i] + word[i] + word[i:]
    return word[:i] + _neighbour(word[i], rng) + word[i + 1:]


def typos(text: str, rate: float, seed: int) -> tuple[str, int]:
    """Put one typo into roughly `rate` of the words (alphabetic words of 3+ letters).

    Returns (new_text, number_of_typos)."""
    rng = random.Random(seed)
    tokens = re.split(r"(\s+)", text)
    n_words = sum(1 for t in tokens if t.strip())
    eligible = [i for i, t in enumerate(tokens) if re.fullmatch(r"[A-Za-z]{3,}", t.strip(".,;:!?\"'()"))]
    k = min(len(eligible), round(rate * n_words))
    for i in rng.sample(eligible, k):
        m = re.match(r"^([^A-Za-z]*)([A-Za-z]+)(.*)$", tokens[i])
        if m:
            tokens[i] = m.group(1) + _typo(m.group(2), rng) + m.group(3)
    return "".join(tokens), k


def temperature(human_parent: dict, temp: float, seed: int, max_tokens: int, top_p: float) -> str:
    """Regenerate the essay for the same assignment at a higher sampling temperature."""
    return chat(essay_messages(human_parent), temp, max_tokens, seed, top_p)


PARAPHRASE = {
    # v1 (2026-12-07): the v0 wording ("lightly edit ... change some sentences") made Qwen copy
    # the essay back unchanged in 14/50 cases; v0 rows are kept in data/attacked/discarded_*.jsonl.
    "light": ("Edit the essay below. Reword roughly one sentence in three: swap in different "
              "words or change the sentence structure. Keep the same paragraphs, arguments and "
              "length. Do not copy the essay unchanged. Output only the edited essay."),
    "strong": ("Rewrite the essay below completely in your own words, the way a real {who} would "
               "write it: mix short and long sentences, use plain everyday words, avoid formulaic "
               "phrases and tidy summaries, and keep all the main points. Keep about the same "
               "length. Output only the rewritten essay."),
}


def paraphrase(text: str, strength: str, grade: int | None, seed: int, max_tokens: int) -> str:
    who = f"grade {grade} student" if grade else "high school student"
    instr = PARAPHRASE[strength].format(who=who)
    msgs = [{"role": "user", "content": f"{instr}\n\nEssay:\n\"\"\"\n{text}\n\"\"\""}]
    return chat(msgs, 0.7, max_tokens, seed)
