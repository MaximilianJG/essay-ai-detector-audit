"""Step 11: writing quality of students vs. AI, and the quality cost of each attack.

Predicted teacher score (step 10 model) for: PERSUADE test-prompt students, clean Qwen test essays,
unseen Llama essays, and every attacked essay. For attacks also: change vs. its own parent essay
and meaning similarity to the parent (MiniLM cosine).
Caveat: the scorer was trained on student essays only, so AI essays are out of its training data.
Usage: python scripts/11_quality_analysis.py [--stage full]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from audit import quality  # noqa: E402
from audit.common import DATA, RESULTS, ROOT, load_config, read_jsonl, write_jsonl  # noqa: E402


def mean_ci(x) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    m, h = x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")
    return float(m), float(m - h), float(m + h)


def word_overlap(a: str, b: str) -> float:
    """Share of the original's word sequence kept in order (difflib ratio on lowercase words)."""
    import difflib
    return difflib.SequenceMatcher(None, a.lower().split(), b.lower().split(), autojunk=False).ratio()


def minilm_similarity(a: list[str], b: list[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    ea = m.encode(a, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    eb = m.encode(b, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    return (ea * eb).sum(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pilot", "full"], default="full")
    a = ap.parse_args()
    sizes = load_config()["sizes"][a.stage]
    humans = [h for h in read_jsonl(DATA / "processed" / "human_persuade.jsonl") if h["split"] == "test"]
    clean = [r for r in read_jsonl(DATA / "ai" / "clean.jsonl") if r["split"] == "test"][: sizes["test_ai"]]
    parents = {r["id"]: r for r in clean[: sizes["attack_n"]]}
    atk = [r for r in read_jsonl(DATA / "attacked" / "attacks.jsonl") if r["parent_id"] in parents]
    llama = read_jsonl(DATA / "ai" / "unseen_llama.jsonl")[: sizes["test_ai"]]
    rows = humans + clean + llama + atk

    q = quality.predict([r["text"] for r in rows], ROOT / "models" / "quality_v1")
    qid = {r["id"]: float(v) for r, v in zip(rows, q)}
    sim = minilm_similarity([parents[r["parent_id"]]["text"] for r in atk], [r["text"] for r in atk])
    sid = {r["id"]: float(s) for r, s in zip(atk, sim)}
    oid = {r["id"]: word_overlap(parents[r["parent_id"]]["text"], r["text"]) for r in atk}

    out = [{"id": r["id"], "source": r["source"], "attack": r["attack"], "dose": str(r["dose"]),
            "parent_id": r.get("parent_id"), "teacher_score": r.get("score"), "words": r["words"],
            "q_pred": qid[r["id"]], "sim_to_parent": sid.get(r["id"]), "word_overlap": oid.get(r["id"]),
            "q_parent": qid.get(r["parent_id"]) if r["source"] == "attack" else None} for r in rows]
    write_jsonl(RESULTS / f"scores_quality_all_{a.stage}.jsonl", out)
    df = pd.DataFrame(out)

    tab = []
    def add(name, sub, attack="none", dose="0"):
        m, lo, hi = mean_ci(sub.q_pred)
        d = (sub.q_pred - sub.q_parent).dropna() if "q_parent" in sub else pd.Series(dtype=float)
        dm, dlo, dhi = mean_ci(d) if len(d) > 1 else (np.nan, np.nan, np.nan)
        tab.append({"condition": name, "attack": attack, "dose": dose, "n": len(sub),
                    "quality_mean": m, "ci_low": lo, "ci_high": hi,
                    "delta_vs_parent": dm, "delta_ci_low": dlo, "delta_ci_high": dhi,
                    "sim_to_parent": sub.sim_to_parent.mean() if sub.sim_to_parent.notna().any() else np.nan,
                    "word_overlap": sub.word_overlap.median() if sub.word_overlap.notna().any() else np.nan,
                    "mean_words": sub.words.mean()})
    add("students (PERSUADE test prompts)", df[df.source == "persuade"], "human")
    add("clean AI (Qwen, all test)", df[df.source == "qwen"])
    add("clean AI (Qwen, attacked parents)", df[df.id.isin(parents)])
    add("unseen model (Llama 3.2 3B)", df[df.source == "llama"], "unseen_llama")
    for (an, dose), sub in df[df.source == "attack"].groupby(["attack", "dose"], sort=False):
        add(f"{an} {dose}", sub, an, dose)
    tab = pd.DataFrame(tab)
    tab.to_csv(RESULTS / "tables" / f"quality_by_condition_{a.stage}.csv", index=False)
    hum = df[df.source == "persuade"]
    print(f"students: predicted vs teacher r = {np.corrcoef(hum.q_pred, hum.teacher_score)[0, 1]:.3f}; "
          f"teacher mean {hum.teacher_score.mean():.2f}")
    pd.set_option("display.width", 200)
    print(tab.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
