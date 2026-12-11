"""Step 1: select PERSUADE 2.0 essays (200-500 words) and split them by prompt.

Human texts are copied verbatim; nothing is edited. Output: data/processed/human_persuade.jsonl (data/human/ stays untouched)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from audit.common import DATA, ROOT, load_config, word_count, write_jsonl  # noqa: E402


def main() -> None:
    cfg = load_config()
    d = cfg["data"]
    cols = ["essay_id_comp", "full_text", "prompt_name", "assignment", "task",
            "source_text", "grade_level", "holistic_essay_score", "ell_status"]
    df = pd.read_csv(ROOT / d["persuade_csv"], usecols=cols, low_memory=False)
    df = df.drop_duplicates("essay_id_comp").reset_index(drop=True)
    df["words"] = df.full_text.map(word_count)
    df = df[(df.words >= d["min_words"]) & (df.words <= d["max_words"])]

    def split_of(p: str) -> str:
        if p in d["test_prompts"]:
            return "test"
        if p in d["val_prompts"]:
            return "val"
        return "train"

    rows = []
    for r in df.itertuples():
        rows.append({
            "id": f"h_{r.essay_id_comp}",
            "parent_id": None,
            "source": "persuade",
            "split": split_of(r.prompt_name),
            "prompt_id": r.prompt_name,
            "assignment": r.assignment,
            "task": r.task,
            "source_text": r.source_text if isinstance(r.source_text, str) else None,
            "grade_level": None if pd.isna(r.grade_level) else int(r.grade_level),
            "score": None if pd.isna(r.holistic_essay_score) else int(r.holistic_essay_score),
            "ell_status": r.ell_status if isinstance(r.ell_status, str) else None,
            "label": 0,
            "attack": "none",
            "dose": 0,
            "seed": None,
            "generator": "human",
            "words": int(r.words),
            "text": r.full_text,
        })
    out = DATA / "processed" / "human_persuade.jsonl"
    write_jsonl(out, rows)
    s = pd.DataFrame(rows).groupby("split").size()
    print(f"wrote {len(rows)} essays -> {out}\n{s.to_string()}")


if __name__ == "__main__":
    main()
