"""Step 10: train the writing-quality scorer and build indicator reference percentiles.

Quality model: DistilBERT regression on PERSUADE holistic scores (1-6), all essay lengths,
same prompt split as the detector (train / val / test prompts). Reports QWK + MAE against
teachers on unseen test prompts, next to a length-only baseline.
Indicator reference: percentiles of each indicator per grade (train-prompt essays) for the app.
Usage: python scripts/10_train_quality.py [--smoke]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from audit import indicators, quality  # noqa: E402
from audit.common import RESULTS, ROOT, load_config  # noqa: E402


def load_persuade(cfg: dict) -> pd.DataFrame:
    d = cfg["data"]
    df = pd.read_csv(ROOT / d["persuade_csv"], low_memory=False,
                     usecols=["essay_id_comp", "full_text", "prompt_name", "holistic_essay_score",
                              "grade_level", "ell_status"])
    df = df.drop_duplicates("essay_id_comp").dropna(subset=["holistic_essay_score"])
    df["words"] = df.full_text.str.split().str.len()
    df = df[df.words >= 50]
    df["split"] = np.where(df.prompt_name.isin(d["test_prompts"]), "test",
                           np.where(df.prompt_name.isin(d["val_prompts"]), "val", "train"))
    return df.rename(columns={"full_text": "text", "holistic_essay_score": "score"})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    df = load_persuade(cfg)
    parts = {s: df[df.split == s] for s in ("train", "val", "test")}
    if a.smoke:
        parts = {s: p.sample(min(len(p), 120), random_state=0) for s, p in parts.items()}
    print({s: len(p) for s, p in parts.items()}, "| score dist (test):",
          parts["test"].score.value_counts().sort_index().to_dict())

    # Length-only baseline (linear regression on log word count), fit on train prompts.
    x = np.log(parts["train"].words.values)
    coef = np.polyfit(x, parts["train"].score.values, 1)
    base_pred = np.clip(np.polyval(coef, np.log(parts["test"].words.values)), 1, 6)

    out = ROOT / "models" / ("quality_smoke" if a.smoke else "quality_v1")
    rows = lambda p: p[["text", "score"]].to_dict("records")  # noqa: E731
    quality.train(rows(parts["train"]), rows(parts["val"]), out, seed=cfg["seed"],
                  epochs=1 if a.smoke else 2)
    pred = quality.predict(parts["test"].text.tolist(), out)
    y = parts["test"].score.values
    res = {
        "model_dir": str(out.relative_to(ROOT)),
        "n_train": len(parts["train"]), "n_val": len(parts["val"]), "n_test": len(parts["test"]),
        "test_qwk": quality.qwk(y, pred), "test_mae": float(np.abs(y - pred).mean()),
        "test_pearson": float(np.corrcoef(y, pred)[0, 1]),
        "baseline_length_qwk": quality.qwk(y, base_pred),
        "baseline_length_mae": float(np.abs(y - base_pred).mean()),
        "corr_pred_with_log_words": float(np.corrcoef(np.log(parts["test"].words), pred)[0, 1]),
        "mean_pred_by_teacher_score": {int(k): float(v) for k, v in
                                        pd.Series(pred).groupby(y).mean().items()},
    }
    if not a.smoke:
        (RESULTS / "tables").mkdir(parents=True, exist_ok=True)
        json.dump(res, open(RESULTS / "tables" / "quality_v1.json", "w"), indent=2)
        pd.DataFrame({"essay_id": parts["test"].essay_id_comp.values, "prompt": parts["test"].prompt_name.values,
                      "teacher": y, "predicted": pred}).to_csv(RESULTS / "scores_quality_test.csv", index=False)

        # Indicator reference percentiles per grade (train-prompt essays only).
        ref_rows = []
        for r in parts["train"].itertuples():
            ind = indicators.compute(r.text)
            ind["grade"] = "all" if pd.isna(r.grade_level) else str(int(r.grade_level))
            ref_rows.append(ind)
        ref = pd.DataFrame(ref_rows)
        qs = list(range(1, 100))
        table = {}
        for g, sub in list(ref.groupby("grade")) + [("all", ref)]:
            if len(sub) < 100:
                continue
            table[g] = {k: np.nanpercentile(sub[k].astype(float), qs).round(3).tolist()
                        for k in indicators.LABELS}
            table[g]["n"] = len(sub)
        json.dump(table, open(RESULTS / "tables" / "indicator_reference.json", "w"))
        print("indicator reference grades:", {g: v["n"] for g, v in table.items()})
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
