"""Step 18: does a per-population threshold fix the false alarms? (honest split)

For each detector and each external population with both human and AI essays (TOEFL: human vs.
GPT-4-polished; college: human vs. GPT-3), split essays 50/50 with a fixed seed. On half A, set the
threshold at each FPR in detector.population_threshold_fprs (on half A's humans). Report false-positive
and detection rates on half B ONLY, next to the default threshold (1% FPR on PERSUADE val humans).
Also reports AUROC per population (ranking quality, threshold-free).
Usage: python scripts/18_population_thresholds.py [--stage full]
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from audit.common import RESULTS, load_config, read_jsonl  # noqa: E402
from audit.detector import auroc, threshold_at_fpr  # noqa: E402
from audit.stats import wilson  # noqa: E402

POPS = {"TOEFL": ("toefl_human", "toefl_gpt4"), "college essays": ("college_human", "college_gpt3")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pilot", "full"], default="full")
    a = ap.parse_args()
    cfg = load_config()
    fprs = cfg["detector"]["population_threshold_fprs"]
    rows = []
    for v in ("v1", "v2", "v3"):
        sp = RESULTS / f"scores_distilbert_{v}_{a.stage}.jsonl"
        if not sp.exists():
            continue
        info = json.load(open(RESULTS / "tables" / f"detector_{v}_{a.stage}.json"))
        df = pd.DataFrame(read_jsonl(sp))
        for pop, (hs, ais) in POPS.items():
            sub = df[df.source.isin([hs, ais])].sort_values("id").reset_index(drop=True)
            if sub.empty or sub.label.nunique() < 2:
                continue
            idx = list(range(len(sub)))
            random.Random(f"{cfg['seed']}-popsplit-{pop}").shuffle(idx)
            half_a, half_b = sub.loc[idx[: len(idx) // 2]], sub.loc[idx[len(idx) // 2:]]
            hb, ab = half_b[half_b.label == 0], half_b[half_b.label == 1]
            base = {"detector": f"DistilBERT {v}", "population": pop,
                    "auroc_all": auroc(sub.label.values, sub.p_ai.values),
                    "n_half_b_human": len(hb), "n_half_b_ai": len(ab)}
            ths = [("default (1% FPR on PERSUADE val)", info["threshold"])]
            ths += [(f"population, {int(f * 100)}% FPR on half A", threshold_at_fpr(
                half_a[half_a.label == 0].p_ai.values, f)) for f in fprs]
            for name, t in ths:
                k_fp, k_tp = int((hb.p_ai > t).sum()), int((ab.p_ai > t).sum())
                fpr, fl, fh = wilson(k_fp, len(hb))
                tpr, tl, th = wilson(k_tp, len(ab))
                rows.append({**base, "threshold_rule": name, "threshold": float(t),
                             "fpr_half_b": fpr, "fpr_ci": f"[{fl:.2f}, {fh:.2f}]",
                             "tpr_half_b": tpr, "tpr_ci": f"[{tl:.2f}, {th:.2f}]"})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "tables" / f"population_thresholds_{a.stage}.csv", index=False)
    pd.set_option("display.width", 220)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
