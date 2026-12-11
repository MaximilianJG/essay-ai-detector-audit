"""Step 20: held-out student essays from a NEW source: ASAP-AES sets 1-2 (test only, never trained on).

- Seeded sample (configs/experiment.yaml -> asap), 200-500 words.
- Anonymisation placeholders (@CAPS1, @PERSON2, ...) replaced by a fixed mapping (below).
- False-positive rate (all essays are human) for each detector at its own val 1%-FPR threshold, Wilson CI.
- Quality score vs. the official human score (Spearman; set 1's 2-12 scale halved for MAE).
- Picks one demo essay (median quality, judged Human by the newest detector) -> data/human/asap/demo_essay.txt
  (git-ignored). Results files hold ids and scores only, never essay text (no redistribution).
Usage: python scripts/20_asap_eval.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from audit import detector, quality  # noqa: E402
from audit.common import RESULTS, load_config  # noqa: E402
from audit.stats import wilson  # noqa: E402

FILL = {
    "CAPS": ["Smith", "Johnson", "Taylor", "Brown", "Miller", "Davis", "Wilson", "Moore", "Clark", "Lewis"],
    "PERSON": ["Emma", "Liam", "Olivia", "Noah", "Ava", "Ethan", "Mia", "Lucas", "Sophia", "Mason"],
    "LOCATION": ["Springfield", "Riverside", "Fairview", "Greenville", "Madison", "Franklin", "Clinton", "Salem"],
    "ORGANIZATION": ["the city council", "the school board", "the library", "the newspaper", "the company"],
    "MONTH": ["January", "March", "May", "July", "September", "November"],
    "NUM": ["3", "5", "12", "20", "100", "7"],
    "PERCENT": ["40%", "25%", "60%", "10%"],
    "DATE": ["Monday", "last year", "this summer", "Friday"],
    "MONEY": ["$20", "$100", "$5"],
    "TIME": ["noon", "8 o'clock", "the evening"],
    "DR": ["Dr. Lee", "Dr. Patel"],
    "CITY": ["Springfield", "Madison"],
    "STATE": ["Ohio", "Oregon"],
    "EMAIL": ["student@example.com"],
}


def unmask(text: str) -> str:
    def rep(m):
        kind, idx = m.group(1), int(m.group(2) or 1)
        words = FILL.get(kind, ["something"])
        return words[(idx - 1) % len(words)]
    return re.sub(r"@([A-Z]+)(\d*)", rep, text)


def main() -> None:
    from scipy.stats import spearmanr
    cfg = load_config()
    c = cfg["asap"]
    df = pd.read_csv(ROOT / c["file"], sep="\t", encoding="latin-1", usecols=["essay_id", "essay_set", "essay", "domain1_score"])
    df = df[df.essay_set.isin(c["sets"])].copy()
    df["words"] = df.essay.str.split().str.len()
    df = df[(df.words >= c["min_words"]) & (df.words <= c["max_words"])]
    df = pd.concat([g.sample(n=min(c["n_per_set"], len(g)), random_state=cfg["seed"]) for _, g in df.groupby("essay_set")])
    df["text"] = df.essay.map(unmask)
    df["score_1_6"] = np.where(df.essay_set == 1, df.domain1_score / 2.0, df.domain1_score)
    texts = df.text.tolist()

    rows, summary = [], {"n_per_set": df.groupby("essay_set").size().to_dict(),
                         "placeholder_share": float(df.essay.str.contains("@").mean())}
    for v in ("v1", "v2", "v3"):
        ip = RESULTS / "tables" / f"detector_{v}_full.json"
        if not ip.exists():
            continue
        info = json.load(open(ip))
        p = detector.score(texts, ROOT / info["model_dir"])
        df[f"p_{v}"] = p
        for s, g in [("all", df)] + list(df.groupby("essay_set")):
            k = int((g[f"p_{v}"] > info["threshold"]).sum())
            r, lo, hi = wilson(k, len(g))
            rows.append({"detector": f"DistilBERT {v}", "essay_set": s, "n": len(g), "flagged": k,
                         "fpr": r, "ci_low": lo, "ci_high": hi, "median_p_ai": float(g[f"p_{v}"].median())})
    q = quality.predict(texts, ROOT / "models" / "quality_v1")
    df["q_pred"] = q
    qual = {}
    for s, g in [("all", df)] + list(df.groupby("essay_set")):
        rho = spearmanr(g.q_pred, g.domain1_score).correlation
        qual[str(s)] = {"spearman": float(rho), "mae_1_6": float(np.abs(g.q_pred - g.score_1_6).mean()),
                        "mean_pred": float(g.q_pred.mean()), "mean_teacher_1_6": float(g.score_1_6.mean())}
    summary["quality"] = qual
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "tables" / "asap_fpr.csv", index=False)
    # ids and OUR predictions only; the official ASAP scores are dataset content and are not redistributed
    keep = ["essay_id", "essay_set", "words", "q_pred"] + [x for x in df.columns if x.startswith("p_v")]
    df[keep].to_csv(RESULTS / "scores_asap.csv", index=False)

    newest = [v for v in ("v3", "v2", "v1") if f"p_{v}" in df][0]
    info = json.load(open(RESULTS / "tables" / f"detector_{newest}_full.json"))
    cand = df[(df[f"p_{newest}"] <= info["threshold"]) & (df.essay_set == 2) & (~df.essay.str.contains("@"))]
    if len(cand):
        demo = cand.iloc[(cand.q_pred - cand.q_pred.median()).abs().argsort().iloc[0]]
        (ROOT / "data" / "human" / "asap" / "demo_essay.txt").write_text(demo.text)
        summary["demo"] = {"essay_id": int(demo.essay_id), "essay_set": int(demo.essay_set), "words": int(demo.words),
                           "teacher": float(demo.domain1_score), "q_pred": float(demo.q_pred),
                           f"p_{newest}": float(demo[f"p_{newest}"])}
    json.dump(summary, open(RESULTS / "tables" / "asap_summary.json", "w"), indent=2)
    pd.set_option("display.width", 200)
    print(out.round(3).to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
