"""Step 7: score every evaluation set with a DistilBERT detector; tabulate rates (Wilson 95% CI).

Sets: PERSUADE test-prompt humans (false positives; keeps grade / ELL / score for fairness),
clean Qwen test essays, clean Qwen restricted to attacked parents (fair baseline), each attack x
dose, unseen-model Llama essays, and external sets (TOEFL human, TOEFL GPT-4-polished, college
essays). Usage: python scripts/07_score.py --stage pilot|full [--variant v1|v2|v3]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from audit import detector, external  # noqa: E402
from audit.common import DATA, RESULTS, ROOT, load_config, read_jsonl, write_jsonl  # noqa: E402
from audit.stats import wilson  # noqa: E402

KEEP = ["id", "parent_id", "label", "attack", "dose", "prompt_id", "words", "source",
        "grade_level", "ell_status", "score"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pilot", "full"], default="pilot")
    ap.add_argument("--variant", choices=["v1", "v2", "v3"], default="v1")
    a = ap.parse_args()
    cfg = load_config()
    sizes = cfg["sizes"][a.stage]
    info = json.load(open(RESULTS / "tables" / f"detector_{a.variant}_{a.stage}.json"))
    t = info["threshold"]
    mdir = ROOT / info["model_dir"]

    humans = [h for h in read_jsonl(DATA / "processed" / "human_persuade.jsonl") if h["split"] == "test"]
    clean = [r for r in read_jsonl(DATA / "ai" / "clean.jsonl") if r["split"] == "test"][: sizes["test_ai"]]
    attacked_parents = {r["id"] for r in clean[: sizes["attack_n"]]}
    atk = [r for r in read_jsonl(DATA / "attacked" / "attacks.jsonl") if r["parent_id"] in attacked_parents]
    llama = read_jsonl(DATA / "ai" / "unseen_llama.jsonl")[: sizes["test_ai"]]
    ext = external.load()

    rows = humans + clean + atk + llama + ext
    p = detector.score([r["text"] for r in rows], mdir)
    scored = [{**{k: r.get(k) for k in KEEP}, "p_ai": float(pi), "flagged": bool(pi > t)}
              for r, pi in zip(rows, p)]
    write_jsonl(RESULTS / f"scores_distilbert_{a.variant}_{a.stage}.jsonl", scored)
    df = pd.DataFrame(scored)

    def cond(name, sub, attack="none", dose=0):
        k, n = int(sub.flagged.sum()), len(sub)
        rate, lo, hi = wilson(k, n)
        return {"condition": name, "attack": attack, "dose": str(dose), "n": n, "flagged": k,
                "rate": rate, "ci_low": lo, "ci_high": hi, "mean_p_ai": sub.p_ai.mean(),
                "mean_words": sub.words.mean()}

    pers = df[df.source == "persuade"]
    qwen = df[df.source == "qwen"]
    out = [cond("human (false positives)", pers, "human"),
           cond("clean AI (all test)", qwen),
           cond("clean AI (attacked parents)", qwen[qwen.id.isin(attacked_parents)])]
    for (an, dose), sub in df[df.source == "attack"].groupby(["attack", "dose"], sort=False):
        out.append(cond(f"{an} {dose}", sub, an, dose))
    if len(llama):
        out.append(cond("unseen model: Llama 3.2 3B", df[df.source == "llama"], "unseen_llama"))
    for src, desc in external.descriptions().items():
        out.append(cond(desc, df[df.source == src], src))
    tab = pd.DataFrame(out)
    y = pd.concat([pers, qwen])
    auc = detector.auroc(y.label.values, y.p_ai.values)
    tab.to_csv(RESULTS / "tables" / f"distilbert_{a.variant}_{a.stage}.csv", index=False)
    pd.set_option("display.width", 180)
    print(f"{a.variant}/{a.stage}: threshold {t:.4f} (1% FPR on val humans) | "
          f"test AUROC clean Qwen vs PERSUADE humans: {auc:.4f}")
    print(tab.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
