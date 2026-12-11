"""Step 4: apply each attack at two doses to the first N AI essays of a split.

--split test  (default) -> data/attacked/attacks.jsonl, N = sizes.<stage>.attack_n (evaluation)
--split train           -> data/attacked/attacks_train.jsonl, N = sizes.<stage>.train_attack_n
                           (training data for the robust detector v2; paraphrase is held out)
Rows carry parent_id = clean AI essay id. Resumable.
Usage: python scripts/04_attacks.py --stage pilot|full [--split test|train]
                                    [--only typos,temperature,paraphrase] [--smoke]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tqdm import tqdm  # noqa: E402

from audit import attacks  # noqa: E402
from audit.common import DATA, append_jsonl, load_config, read_jsonl, text_hash, word_count  # noqa: E402



def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pilot", "full"], default="pilot")
    ap.add_argument("--split", choices=["test", "train"], default="test")
    ap.add_argument("--only", help="comma list of attacks (default: all)")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    g = cfg["generator"]
    key = "attack_n" if a.split == "test" else "train_attack_n"
    n = 2 if a.smoke else cfg["sizes"][a.stage][key]
    out = DATA / "attacked" / ("attacks.jsonl" if a.split == "test" else "attacks_train.jsonl")
    only = set(a.only.split(",")) if a.only else set(cfg["attacks"])
    humans = {h["id"]: h for h in read_jsonl(DATA / "processed" / "human_persuade.jsonl")}
    parents = [r for r in read_jsonl(DATA / "ai" / "clean.jsonl") if r["split"] == a.split][:n]
    if len(parents) < n:
        sys.exit(f"only {len(parents)} {a.split} AI essays exist, need {n}: run step 2 first")
    done = {(r["parent_id"], r["attack"], str(r["dose"])) for r in read_jsonl(out)}

    # On the train split, LLM attacks (temperature, paraphrase) use fewer parents than typos
    # (sizes.<stage>.train_attack_n_llm) to fit the compute budget.
    n_llm = cfg["sizes"][a.stage].get("train_attack_n_llm", n) if a.split == "train" and not a.smoke else n
    jobs = [(p, atk, dose) for atk, doses in cfg["attacks"].items() if atk in only
            for dose in doses for p in (parents if atk == "typos" else parents[:n_llm])
            if (p["id"], atk, str(dose)) not in done]
    # cheap attacks first
    jobs.sort(key=lambda j: j[1] != "typos")
    print(f"{len(jobs)} attack jobs")

    for p, atk, dose in tqdm(jobs):
        seed = int(text_hash(f"{p['seed']}|{atk}|{dose}")[:8], 16)  # deterministic per job
        h = humans[p["parent_id"]]
        extra = {}
        if atk == "typos":
            text, k = attacks.typos(p["text"], float(dose), seed)
            extra["n_typos"] = k
            gen = "typos(keyboard swap/drop/double/neighbour)"
        elif atk == "temperature":
            text = attacks.temperature(h, float(dose), seed, g["max_tokens"], g["top_p"])
            gen = f"{g['model']} T={dose} top_p={g['top_p']}"
        else:
            text = attacks.paraphrase(p["text"], dose, h.get("grade_level"), seed, g["max_tokens"])
            gen = f"{g['model']} paraphrase:{dose} T=0.7"
        append_jsonl(out, {
            "id": f"{p['id']}__{atk}_{dose}", "parent_id": p["id"], "source": "attack",
            "split": a.split, "prompt_id": p["prompt_id"], "label": 1,
            "attack": atk, "dose": dose, "seed": seed, "generator": gen,
            "words": word_count(text), "text": text, **extra,
        })


if __name__ == "__main__":
    main()
