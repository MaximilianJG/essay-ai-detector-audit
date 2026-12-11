"""External sets from Liang et al. 2023 (HF dataset WxWx/ChatGPT-Detector-Bias). Texts copied verbatim.

SETS        test-only (never trained on): TOEFL human / GPT-4-polished, college essays human / GPT-3
TRAIN_SETS  CS224N abstracts (human + GPT-3), used ONLY to diversify detector v3's training data
"""
from __future__ import annotations

import json

from audit.common import DATA, word_count

SETS = {
    "TOEFL_real_91": ("toefl_human", 0, "TOEFL essays, non-native writers (human)"),
    "TOEFL_gpt4polished_91": ("toefl_gpt4", 1, "TOEFL essays polished by GPT-4 (AI-assisted)"),
    "CollegeEssay_real_70": ("college_human", 0, "College admission essays (human)"),
    "CollegeEssay_gpt3_31": ("college_gpt3", 1, "College admission essays by GPT-3 (AI)"),
    "CollegeEssay_gpt3PromptEng_31": ("college_gpt3", 1, "College admission essays by GPT-3 (AI)"),
}
TRAIN_SETS = {
    "CS224N_real_145": ("cs224n_human", 0, "CS224N abstracts (human)"),
    "CS224N_gpt3_145": ("cs224n_ai", 1, "CS224N abstracts (GPT-3)"),
    "CS224N_gpt3PromptEng_145": ("cs224n_ai", 1, "CS224N abstracts (GPT-3, prompt-engineered)"),
}


def _load(sets: dict) -> list[dict]:
    rows = []
    for k, x in enumerate(json.load(open(DATA / "human" / "toefl" / "all_data.json"))):
        if x["domain"] not in sets:
            continue
        source, label, _ = sets[x["domain"]]
        rows.append({"id": f"x_{source}_{k}", "parent_id": None, "source": source, "split": "external",
                     "prompt_id": x["domain"], "label": label, "attack": "none", "dose": 0,
                     "generator": x["model"], "words": word_count(x["text"]), "text": x["text"]})
    return rows


def load() -> list[dict]:
    """Test-only external sets."""
    return _load(SETS)


def load_train() -> list[dict]:
    """Extra training data for detector v3 (never used for evaluation)."""
    return _load(TRAIN_SETS)


def descriptions() -> dict:
    """source -> description, unique, in SETS order."""
    out = {}
    for src, _, desc in SETS.values():
        out.setdefault(src, desc)
    return out
