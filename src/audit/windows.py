"""Section-level scoring: overlapping ~120-word windows, like a detector's per-segment view.

Each window keeps character offsets into the original text so the app can highlight it.
Verdict bands (document score d, window threshold tw, document threshold t):
  AI     d > t
  Mixed  d <= t but at least MIN_FLAGGED windows score > tw
  Human  otherwise
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from audit import detector

SIZE, STRIDE, MIN_FLAGGED = 120, 60, 2


def split(text: str, size: int = SIZE, stride: int = STRIDE) -> list[tuple[int, int]]:
    """Character spans of overlapping word windows. Short texts give one window."""
    spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    if not spans:
        return []
    if len(spans) <= size:
        return [(spans[0][0], spans[-1][1])]
    starts = list(range(0, len(spans) - size + 1, stride))
    if starts[-1] + size < len(spans):
        starts.append(len(spans) - size)
    return [(spans[s][0], spans[s + size - 1][1]) for s in starts]


def score_windows(text: str, model_dir: Path | None = None) -> dict:
    sp = split(text)
    p = detector.score([text[a:b] for a, b in sp], model_dir) if sp else np.array([])
    return {"spans": sp, "p": p}


def verdict(doc_p: float, win_p, t: float, t_win: float) -> str:
    if doc_p > t:
        return "AI"
    if int((np.asarray(win_p) > t_win).sum()) >= MIN_FLAGGED:
        return "Mixed"
    return "Human"
