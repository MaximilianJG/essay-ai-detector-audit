"""Step 17: does section highlighting find a spliced-in AI paragraph?

For N test-prompt student essays that have a paired Qwen essay: insert one AI paragraph (the paired
essay's 2nd paragraph) after the student's 1st paragraph. Measure the verdict distribution
(AI / Mixed / Human) and, word by word, how much of the AI paragraph vs. the student's own text is
highlighted. Control: the same student essays unchanged.
Usage: python scripts/17_mixed_check.py [--variant v1] [--n 50]
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from app.server import highlight_segments  # noqa: E402
from audit import detector, windows  # noqa: E402
from audit.common import DATA, RESULTS, load_config, read_jsonl  # noqa: E402
from audit.stats import wilson  # noqa: E402


def paragraphs(t: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", t) if p.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="v1")
    ap.add_argument("--n", type=int, default=50)
    a = ap.parse_args()
    cfg = load_config()
    info = json.load(open(RESULTS / "tables" / f"detector_{a.variant}_full.json"))
    mdir, t, tw = ROOT / info["model_dir"], info["threshold"], info["window_threshold"]
    humans = {h["id"]: h for h in read_jsonl(DATA / "processed" / "human_persuade.jsonl")}
    ai = [r for r in read_jsonl(DATA / "ai" / "clean.jsonl") if r["split"] == "test"]
    pairs = [(humans[r["parent_id"]], r) for r in ai
             if len(paragraphs(humans[r["parent_id"]]["text"])) >= 3 and len(paragraphs(r["text"])) >= 3]
    random.Random(f"{cfg['seed']}-mixed").shuffle(pairs)
    pairs = pairs[: a.n]

    rows = []
    for h, r in pairs:
        hp, ap_ = paragraphs(h["text"]), paragraphs(r["text"])
        for kind in ("control", "mixed"):
            parts = hp if kind == "control" else [hp[0], ap_[1]] + hp[1:]
            text = "\n\n".join(parts)
            ai_start = len(hp[0]) + 2 if kind == "mixed" else None
            ai_end = ai_start + len(ap_[1]) if kind == "mixed" else None
            doc = float(detector.score([text], mdir)[0])
            w = windows.score_windows(text, mdir)
            v = windows.verdict(doc, w["p"], t, tw)
            segs = highlight_segments(text, w["spans"], w["p"], tw)
            words = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
            flagged = np.zeros(len(words), bool)
            for s in segs:
                if s["flagged"]:
                    flagged |= np.array([s["start"] <= x0 < s["end"] for x0, _ in words])
            in_ai = np.array([kind == "mixed" and ai_start <= x0 < ai_end for x0, _ in words])
            rows.append({"kind": kind, "id": h["id"], "verdict": v, "doc_p": doc,
                         "ai_words_highlighted": float(flagged[in_ai].mean()) if in_ai.any() else np.nan,
                         "human_words_highlighted": float(flagged[~in_ai].mean())})
    df = pd.DataFrame(rows)
    summary = {}
    for kind, sub in df.groupby("kind"):
        counts = sub.verdict.value_counts().to_dict()
        summary[kind] = {"n": len(sub), "verdicts": counts,
                         "flagged_any (AI or Mixed)": wilson(int(sub.verdict.ne("Human").sum()), len(sub)),
                         "ai_words_highlighted_mean": float(sub.ai_words_highlighted.mean()),
                         "human_words_highlighted_mean": float(sub.human_words_highlighted.mean())}
    json.dump(summary, open(RESULTS / "tables" / f"mixed_check_{a.variant}.json", "w"), indent=2, default=str)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
