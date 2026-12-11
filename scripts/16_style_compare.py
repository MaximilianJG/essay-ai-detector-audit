"""Step 16: how do AI essays differ in style from student essays? (CPU only, no models)

Transparent indicators (src/audit/indicators.py) on test-prompt essays: all students, strong students
(teacher score >= 4), clean Qwen essays, unseen Llama essays. Reports means with 95% CIs and Cohen's d
of each AI model vs. all students (positive d = AI higher).
Usage: python scripts/16_style_compare.py [--stage full]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from audit import indicators  # noqa: E402
from audit.common import DATA, RESULTS, load_config, read_jsonl  # noqa: E402


def cohens_d(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / sp) if sp else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pilot", "full"], default="full")
    a = ap.parse_args()
    n = load_config()["sizes"][a.stage]["test_ai"]
    humans = [h for h in read_jsonl(DATA / "processed" / "human_persuade.jsonl") if h["split"] == "test"]
    groups = {
        "students (all)": humans,
        "students (teacher score ≥ 4)": [h for h in humans if (h.get("score") or 0) >= 4],
        "Qwen3.5-4B": [r for r in read_jsonl(DATA / "ai" / "clean.jsonl") if r["split"] == "test"][:n],
        "Llama 3.2 3B (unseen)": read_jsonl(DATA / "ai" / "unseen_llama.jsonl")[:n],
    }
    vals = {g: pd.DataFrame([indicators.compute(r["text"]) for r in rows]) for g, rows in groups.items() if rows}
    out = []
    for key, label in indicators.LABELS.items():
        row = {"indicator": label}
        for g, df in vals.items():
            x = df[key].dropna().astype(float)
            h = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
            row[f"{g}: mean"] = round(x.mean(), 2)
            row[f"{g}: ci"] = f"±{h:.2f}"
        for g in ("Qwen3.5-4B", "Llama 3.2 3B (unseen)"):
            if g in vals:
                row[f"d {g} vs students"] = round(cohens_d(vals[g][key].dropna(), vals["students (all)"][key].dropna()), 2)
        out.append(row)
    tab = pd.DataFrame(out)
    tab.to_csv(RESULTS / "tables" / f"style_compare_{a.stage}.csv", index=False)
    print({g: len(df) for g, df in vals.items()})
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(tab.to_string(index=False))


if __name__ == "__main__":
    main()
