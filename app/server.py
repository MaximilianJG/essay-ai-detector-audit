"""Local web page: paste an essay -> AI-vs-human verdict + writing-quality score.

Runs on this Mac only (http://127.0.0.1:8017). Nothing is sent anywhere; Pangram is NOT called.
Start:  .venv/bin/python scripts/13_serve_app.py
"""
from __future__ import annotations

import json
import random
import re
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from audit import detector, indicators, quality, windows  # noqa: E402
from audit.common import DATA, RESULTS, load_config, read_jsonl  # noqa: E402

app = FastAPI(title="Essay AI detector + quality score (local)")
_STOP = set("the of and to a in is that it for on as with be this are was not have by".split())


@lru_cache(maxsize=1)
def det_info() -> dict:
    """Prefer the robust full detector, fall back to whatever exists."""
    preferred = load_config().get("app", {}).get("detector")
    names = ([f"detector_{preferred}"] if preferred else []) + \
        ["detector_v3_full", "detector_v2_full", "detector_v1_full", "detector_v1_pilot"]
    for name in names:
        p = RESULTS / "tables" / f"{name}.json"
        if p.exists():
            info = json.load(open(p))
            info["name"] = name.replace("detector_", "")
            return info
    raise RuntimeError("no trained detector found: run scripts/03_train_detector.py")


@lru_cache(maxsize=1)
def indicator_ref() -> dict:
    p = RESULTS / "tables" / "indicator_reference.json"
    return json.load(open(p)) if p.exists() else {}


@lru_cache(maxsize=1)
def quality_info() -> dict:
    p = RESULTS / "tables" / "quality_v1.json"
    return json.load(open(p)) if p.exists() else {}


def percentile(key: str, value: float, grade: str | None) -> float | None:
    ref = indicator_ref()
    table = ref.get(grade or "all") or ref.get("all")
    if not table or value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    qs = table[key]
    return float(np.interp(value, qs, range(1, 100), left=0, right=100))


@lru_cache(maxsize=1)
def limits() -> dict:
    """False-positive rates of the active detector on out-of-domain human sets (from step 7)."""
    import pandas as pd
    info = det_info()
    p = RESULTS / "tables" / f"distilbert_{info['name']}.csv"
    if not p.exists():
        return {}
    tab = pd.read_csv(p).set_index("attack")
    return {k: {"flagged": int(tab.loc[k, "flagged"]), "n": int(tab.loc[k, "n"])}
            for k in ("toefl_human", "college_human", "human") if k in tab.index}


def warnings_for(text: str, n_words: int) -> list[str]:
    w = []
    if n_words < 150:
        lim = limits().get("toefl_human")
        extra = (f" (in our tests, {lim['flagged']} of {lim['n']} short TOEFL essays by real people were flagged)"
                 if lim else "")
        w.append(f"Only {n_words} words. The detector was trained on 200–500-word essays; "
                 f"short texts are unreliable{extra}.")
    if n_words > 1000:
        w.append(f"{n_words} words. Only the first ~400 words count for the overall AI score.")
    letters = re.findall(r"[A-Za-z]", text)
    if len(letters) < 0.8 * len(re.findall(r"\w", text)) or \
            sum(t.lower() in _STOP for t in text.split()) < 0.05 * max(1, n_words):
        w.append("This does not look like English prose. Results are meaningless for other languages.")
    if len(indicators.sentences(text)) < 4:
        w.append("Very few sentences: this does not look like an essay.")
    return w


def highlight_segments(text: str, spans, p, t_win: float) -> list[dict]:
    """Per-word score = mean of the windows covering the word; group consecutive words."""
    words = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    if not words:
        return []
    acc, cnt = np.zeros(len(words)), np.zeros(len(words))
    starts = np.array([a for a, _ in words])
    for (a, b), pi in zip(spans, p):
        idx = np.where((starts >= a) & (starts < b))[0]
        acc[idx] += pi
        cnt[idx] += 1
    score = np.divide(acc, cnt, out=np.zeros_like(acc), where=cnt > 0)
    segs, cur = [], None
    for (a, b), s in zip(words, score):
        flag = bool(s > t_win)
        if cur and cur["flagged"] == flag:
            cur["end"], cur["scores"] = b, cur["scores"] + [s]
        else:
            if cur:
                segs.append(cur)
            cur = {"start": a, "end": b, "flagged": flag, "scores": [s]}
    segs.append(cur)
    return [{"start": s["start"], "end": s["end"], "flagged": s["flagged"],
             "score": float(np.mean(s["scores"]))} for s in segs]


FEEDBACK_PROMPT = """You are an experienced US middle/high school writing teacher. Read the student's
argumentative essay below. Judge it with a standard holistic essay rubric: a clear position,
strong critical thinking, relevant evidence and examples, logical organization, varied sentences,
precise vocabulary, and correct grammar and mechanics.

Reply in exactly this format, plain text, no scores or grades:
Strengths:
- <one specific strength, quoting a few words from the essay>
- <another specific strength>
To improve:
- <one specific, actionable suggestion>
- <another specific, actionable suggestion>

Essay:
\"\"\"
{essay}
\"\"\""""


def feedback(text: str) -> str:
    from audit.generate import chat
    cfg = load_config()["unseen_generator"]
    out = chat([{"role": "user", "content": FEEDBACK_PROMPT.format(essay=text[:6000])}],
               temperature=0.3, max_tokens=300, seed=1, model_id=cfg["model"]).strip()
    if not out.lower().startswith("strengths"):
        out = "Strengths:\n" + out
    return out


class Req(BaseModel):
    text: str
    grade: str | None = None
    want_feedback: bool = False


@app.post("/api/analyze")
def analyze(r: Req):
    text = r.text.strip()
    info = det_info()
    mdir = ROOT / info["model_dir"]
    n_words = len(text.split())
    if n_words == 0:
        return JSONResponse({"error": "empty text"}, status_code=400)
    p_doc = float(detector.score([text], mdir)[0])
    win = windows.score_windows(text, mdir)
    t, t_win = info["threshold"], info.get("window_threshold", info["threshold"])
    ind = indicators.compute(text)
    warns = warnings_for(text, n_words)
    min_w = load_config()["detector"].get("abstain_min_words", 150)
    abstain = (f"Too short to judge reliably ({n_words} words; minimum {min_w})." if n_words < min_w else
               "This does not look like an English essay." if any("English" in w or "essay" in w for w in warns)
               else None)
    grade = r.grade if r.grade in indicator_ref() else None
    q = quality_info()
    out = {
        "detector": {"name": info["name"], "threshold": t, "window_threshold": t_win,
                     "val_auroc": info.get("val_auroc")},
        "verdict": windows.verdict(p_doc, win["p"], t, t_win) if not abstain else "Can't judge",
        "abstain_reason": abstain,
        "p_ai": p_doc,
        "n_windows": len(win["spans"]),
        "n_windows_flagged": int((np.asarray(win["p"]) > t_win).sum()),
        "segments": highlight_segments(text, win["spans"], win["p"], t_win),
        "indicators": [{"key": k, "label": lab, "value": ind[k],
                        "percentile": percentile(k, ind[k], grade)} for k, lab in indicators.LABELS.items()],
        "warnings": warns,
        "quality": None, "feedback": None,
        "grade_reference": f"grade {grade} students" if grade else "students of all grades",
    }
    if (ROOT / "models" / "quality_v1").exists():
        s = float(quality.predict([text], ROOT / "models" / "quality_v1")[0])
        out["quality"] = {"score": round(s, 1), "qwk": q.get("test_cal_qwk", q.get("test_qwk")),
                          "mae": q.get("test_cal_mae", q.get("test_mae")),
                          "baseline_qwk": q.get("baseline_length_qwk")}
    if r.want_feedback:
        out["feedback"] = feedback(text)
    return out


@lru_cache(maxsize=3)
def test_rows(kind: str) -> list[dict]:
    src = {"human": DATA / "processed" / "human_persuade.jsonl", "ai": DATA / "ai" / "clean.jsonl",
           "llama": DATA / "ai" / "unseen_llama.jsonl"}[kind]
    return [x for x in read_jsonl(src) if x.get("split") == "test"]


@app.get("/api/info")
def api_info():
    return {"detector": det_info()["name"], "limits": limits(), "quality": quality_info()}


@app.get("/api/example")
def example(kind: str = "human"):
    """A random TEST-prompt essay (never trained on): kind = human | ai | llama."""
    x = random.choice(test_rows(kind))
    return {"text": x["text"], "source": kind, "prompt": x["prompt_id"],
            "grade": str(x.get("grade_level")) if x.get("grade_level") else None}


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "index.html")
