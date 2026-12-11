"""Unit tests for the pure-Python pieces (no models needed). Run: .venv/bin/python -m pytest -q"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from audit import attacks, indicators, windows  # noqa: E402
from audit.detector import threshold_at_fpr  # noqa: E402
from audit.stats import wilson  # noqa: E402


def test_wilson_known_values():
    rate, lo, hi = wilson(5, 5)
    assert rate == 1.0 and hi == 1.0 and math.isclose(lo, 0.5655, abs_tol=1e-3)
    rate, lo, hi = wilson(0, 5)
    assert rate == 0.0 and lo == 0.0 and math.isclose(hi, 0.4345, abs_tol=1e-3)
    assert all(math.isnan(x) for x in wilson(0, 0))


def test_threshold_keeps_fpr_at_most_target():
    rng = np.random.default_rng(0)
    p = rng.random(1000)
    t = threshold_at_fpr(p, 0.01)
    assert (p > t).mean() <= 0.01


def test_typo_rate_and_determinism():
    text = " ".join(["argument"] * 400)
    out, k = attacks.typos(text, 0.02, seed=7)
    assert k == 8 and out != text
    assert attacks.typos(text, 0.02, seed=7) == (out, k)
    assert len(out.split()) == 400  # typos never add or remove words


def test_windows_cover_text_and_overlap():
    text = " ".join(f"w{i}" for i in range(300))
    sp = windows.split(text)
    assert sp[0][0] == 0 and sp[-1][1] == len(text)
    assert len(sp) == 4  # starts at 0, 60, 120, 180 (180 + 120 = 300)
    assert windows.split("short text") == [(0, 10)]


def test_verdict_bands():
    assert windows.verdict(0.9, [0.1, 0.1], t=0.8, t_win=0.8) == "AI"
    assert windows.verdict(0.5, [0.9, 0.95, 0.1], t=0.8, t_win=0.8) == "Mixed"
    assert windows.verdict(0.5, [0.9, 0.1], t=0.8, t_win=0.8) == "Human"


def test_indicators_simple_text():
    ind = indicators.compute("The cat sat. The dog ran fast!\n\nA bird flew away today.")
    assert ind["words"] == 12 and ind["sentences"] == 3 and ind["paragraphs"] == 2
    assert math.isclose(ind["sentence_len_mean"], 4.0, abs_tol=0.01)
