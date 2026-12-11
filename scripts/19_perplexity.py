"""Step 19 (optional): zero-shot "surprise" features + a combined detector, fitted on VAL only.

Features per text: mean and spread of per-token negative log-likelihood under local Qwen3.5-4B
(first 512 tokens), plus the DistilBERT logit of a chosen detector. A logistic regression is fitted on
validation-prompt essays only (val humans + val Qwen essays); its threshold is set at 1% FPR on val
humans. Reported on test-prompt students, Qwen, unseen Llama, and the out-of-scope sets.
Usage: python scripts/19_perplexity.py [--detector v3] [--val-humans 500]
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tqdm import tqdm  # noqa: E402

from audit import detector, external  # noqa: E402
from audit.common import DATA, RESULTS, load_config, read_jsonl  # noqa: E402
from audit.detector import auroc, threshold_at_fpr  # noqa: E402
from audit.stats import wilson  # noqa: E402


def nll_stats(texts: list[str], max_tokens: int = 512) -> np.ndarray:
    import mlx.core as mx

    from audit.generate import get_model
    model, tok = get_model()
    out = []
    for t in tqdm(texts, desc="qwen log-probs"):
        ids = tok.encode(t)[:max_tokens]
        x = mx.array(ids)[None]
        logits = model(x)[0, :-1, :].astype(mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        tgt = mx.array(ids[1:])
        nll = -mx.take_along_axis(lp, tgt[:, None], axis=-1)[:, 0]
        v = np.array(nll)
        out.append([float(v.mean()), float(v.std())])
    return np.array(out)


def main() -> None:
    from sklearn.linear_model import LogisticRegression
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", default="v3")
    ap.add_argument("--val-humans", type=int, default=500)
    ap.add_argument("--test-humans", type=int, default=0, help="seeded sample of test students (0 = all)")
    a = ap.parse_args()
    cfg = load_config()
    info = json.load(open(RESULTS / "tables" / f"detector_{a.detector}_full.json"))
    mdir = ROOT / info["model_dir"]
    humans = read_jsonl(DATA / "processed" / "human_persuade.jsonl")
    clean = read_jsonl(DATA / "ai" / "clean.jsonl")
    val_h = sorted([h for h in humans if h["split"] == "val"], key=lambda h: h["id"])
    random.Random(f"{cfg['seed']}-ppl").shuffle(val_h)
    val = val_h[: a.val_humans] + [r for r in clean if r["split"] == "val"][: cfg["sizes"]["full"]["val_ai"]]
    test_h = sorted([h for h in humans if h["split"] == "test"], key=lambda h: h["id"])
    if a.test_humans:
        random.Random(f"{cfg['seed']}-ppl-test").shuffle(test_h)
        test_h = test_h[: a.test_humans]
    test = (test_h +
            [r for r in clean if r["split"] == "test"][: cfg["sizes"]["full"]["test_ai"]] +
            read_jsonl(DATA / "ai" / "unseen_llama.jsonl") + external.load())

    def feats(rows):
        p = np.clip(detector.score([r["text"] for r in rows], mdir), 1e-6, 1 - 1e-6)
        z = nll_stats([r["text"] for r in rows])
        return np.column_stack([np.log(p / (1 - p)), z]), z
    Xv, zv = feats(val)
    yv = np.array([r["label"] for r in val])
    Xt, zt = feats(test)
    yt = np.array([r["label"] for r in test])
    out = {}
    for name, cols in [("surprise only (mean, sd NLL)", [1, 2]), (f"DistilBERT {a.detector} only", [0]),
                       (f"combined ({a.detector} + surprise)", [0, 1, 2])]:
        clf = LogisticRegression(max_iter=1000).fit(Xv[:, cols], yv)
        sv, st = clf.decision_function(Xv[:, cols]), clf.decision_function(Xt[:, cols])
        t = threshold_at_fpr(sv[yv == 0], 0.01)
        res = {}
        for src in ["persuade", "qwen", "llama"] + list(external.descriptions()):
            m = np.array([r["source"] == src for r in test])
            if not m.any():
                continue
            k, n = int((st[m] > t).sum()), int(m.sum())
            rate, lo, hi = wilson(k, n)
            res[src] = {"n": n, "flagged": k, "rate": rate, "ci": [lo, hi]}
        in_scope = np.array([r["source"] in ("persuade", "qwen", "llama") for r in test])
        res["auroc_in_scope"] = auroc(yt[in_scope], st[in_scope])
        out[name] = res
    json.dump(out, open(RESULTS / "tables" / f"perplexity_{a.detector}.json", "w"), indent=2)
    pd.DataFrame({"source": [r["source"] for r in test], "label": yt, "mean_nll": zt[:, 0],
                  "sd_nll": zt[:, 1]}).groupby(["source", "label"]).mean().round(3).to_csv(
        RESULTS / "tables" / "perplexity_by_source.csv")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
