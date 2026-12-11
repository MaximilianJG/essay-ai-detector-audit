"""Step 2: one AI essay per sampled human essay (same assignment, grade, length).

Resumable: appends to the output file and skips parents already done. The pilot sample is a
prefix of the full sample (same seed, same order), so `--stage full` just continues.

--model qwen   (default) main generator -> data/ai/clean.jsonl (train/val/test)
--model llama  unseen generator, test split only -> data/ai/unseen_llama.jsonl. Uses the SAME
               test parents as Qwen, so the two models can be compared essay by essay.
Usage: python scripts/02_generate_ai.py --stage pilot|full [--model qwen|llama] [--smoke]
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tqdm import tqdm  # noqa: E402

from audit.common import DATA, append_jsonl, load_config, read_jsonl, word_count  # noqa: E402
from audit.generate import chat, essay_messages  # noqa: E402


def sample_parents(humans: list[dict], split: str, n: int, seed: int) -> list[dict]:
    pool = sorted((h for h in humans if h["split"] == split), key=lambda h: h["id"])
    random.Random(f"{seed}-{split}").shuffle(pool)
    return pool[:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pilot", "full"], default="pilot")
    ap.add_argument("--model", choices=["qwen", "llama"], default="qwen")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    sizes = cfg["sizes"][a.stage]
    if a.model == "qwen":
        g, out, prefix, splits = cfg["generator"], DATA / "ai" / "clean.jsonl", "a_", \
            [("test", "test_ai"), ("val", "val_ai"), ("train", "train_ai")]
    else:
        g, out, prefix, splits = cfg["unseen_generator"], DATA / "ai" / "unseen_llama.jsonl", "l_", \
            [("test", "test_ai")]
    humans = read_jsonl(DATA / "processed" / "human_persuade.jsonl")
    done = {r["parent_id"] for r in read_jsonl(out)}

    todo = []
    for split, key in splits:
        n = 2 if a.smoke else g.get("n", sizes[key])
        todo += sample_parents(humans, split, n, cfg["seed"])
    todo = [h for h in todo if h["id"] not in done]
    print(f"{len(todo)} essays to generate with {g['model']} ({len(done)} already done)")

    for h in tqdm(todo):
        seed = cfg["seed"] * 100000 + int(h["id"].encode().hex()[-6:], 16) % 100000
        text = chat(essay_messages(h), g["temperature"], g["max_tokens"], seed, g["top_p"],
                    model_id=g["model"])
        append_jsonl(out, {
            "id": prefix + h["id"][2:], "parent_id": h["id"], "source": a.model,
            "split": h["split"], "prompt_id": h["prompt_id"], "label": 1,
            "attack": "none", "dose": 0, "seed": seed,
            "generator": f"{g['model']} T={g['temperature']} top_p={g['top_p']}",
            "words": word_count(text), "text": text,
        })


if __name__ == "__main__":
    main()
