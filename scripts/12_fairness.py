"""Step 12: who gets wrongly flagged? False-positive rates on real human writing, by group.

DistilBERT (v1, v2 if present): PERSUADE test-prompt students by English-learner status, teacher
score band and prompt; TOEFL essays by non-native writers; college admission essays.
Pangram: the same kinds of groups from the pooled pilot + main batch (results/tables/pangram_all.csv).
Groups with fewer than MIN_N essays are reported but marked.
Usage: python scripts/12_fairness.py [--stage full]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from audit.common import RESULTS, read_jsonl  # noqa: E402
from audit.stats import wilson  # noqa: E402

MIN_N = 30


def band(s):
    if s is None or pd.isna(s):
        return "unknown"
    return "1–2 (weak)" if s <= 2 else ("3 (middle)" if s == 3 else "4–6 (strong)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pilot", "full"], default="full")
    a = ap.parse_args()
    rows = []
    for v in ("v1", "v2", "v3"):
        p = RESULTS / f"scores_distilbert_{v}_{a.stage}.jsonl"
        if not p.exists():
            continue
        df = pd.DataFrame(read_jsonl(p))
        hum = df[df.label == 0]
        pers = hum[hum.source == "persuade"].copy()
        pers["ell"] = pers.ell_status.map({"Yes": "English learner", "No": "not English learner"}).fillna("ELL unknown")
        pers["band"] = pers.score.map(band)
        groups = [("all PERSUADE test students", pers)]
        groups += [(f"PERSUADE: {g}", s) for g, s in pers.groupby("ell")]
        groups += [(f"PERSUADE: teacher score {g}", s) for g, s in pers.groupby("band")]
        groups += [(f"PERSUADE: prompt '{g}'", s) for g, s in pers.groupby("prompt_id")]
        groups += [("TOEFL, non-native writers (short)", hum[hum.source == "toefl_human"]),
                   ("college admission essays", hum[hum.source == "college_human"])]
        for name, sub in groups:
            if len(sub) == 0:
                continue
            k = int(sub.flagged.sum())
            r, lo, hi = wilson(k, len(sub))
            rows.append({"detector": f"DistilBERT {v}", "group": name, "n": len(sub), "flagged": k,
                         "fpr": r, "ci_low": lo, "ci_high": hi, "small_n": len(sub) < MIN_N,
                         "mean_words": sub.words.mean()})
    pg = RESULTS / "tables" / "pangram_all.csv"
    if pg.exists():
        t = pd.read_csv(pg)
        for r in t.itertuples():
            if any(k in r.cell for k in ("human", "PERSUADE")):
                rows.append({"detector": "Pangram", "group": r.cell, "n": r.n, "flagged": r.flagged_not_human,
                             "fpr": r.rate, "ci_low": r.ci_low, "ci_high": r.ci_high,
                             "small_n": r.n < MIN_N, "mean_words": None})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "tables" / f"fairness_{a.stage}.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
