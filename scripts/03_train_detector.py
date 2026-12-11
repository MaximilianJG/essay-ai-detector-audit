"""Step 3: fine-tune the DistilBERT detector; threshold at 1% FPR on val-prompt human essays.

--variant v1  clean AI train essays + their paired human parents (balanced, same prompts).
--variant v2  v1 data + typo- and temperature-attacked train essays (data/attacked/attacks_train.jsonl),
              balanced with the same number of extra (unpaired) train-prompt human essays.
              Paraphrase is HELD OUT of v2 training to test generalization to an unseen attack.
Also calibrates a window threshold (1% FPR on ~120-word windows of val humans) for highlighting.
Usage: python scripts/03_train_detector.py --stage pilot|full [--variant v1|v2]
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from audit import detector, windows  # noqa: E402
from audit.common import DATA, RESULTS, ROOT, load_config, read_jsonl  # noqa: E402


def add_v3_data(train: list[dict], cfg: dict) -> list[dict]:
    """v3: more varied human writing, formal AI text, and short windows (recipe in config detector.v3)."""
    import importlib.util

    from audit import external
    c = cfg["detector"]["v3"]
    rng = random.Random(f"{cfg['seed']}-v3")
    spec = importlib.util.spec_from_file_location("tq", ROOT / "scripts" / "10_train_quality.py")
    tq = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tq)
    df = tq.load_persuade(cfg)
    short = df[(df.split == "train") & (df.words <= c["short_persuade_max_words"])]
    extra = [{"id": f"hs_{r.essay_id_comp}", "label": 0, "source": "persuade_short", "text": r.text}
             for r in short.itertuples()]
    if c.get("cs224n"):
        extra += external.load_train()
    train = train + extra
    long_ai = [r for r in train if r["label"] == 1 and len(r["text"].split()) > c["window_words"] * 1.5]
    long_h = [r for r in train if r["label"] == 0 and len(r["text"].split()) > c["window_words"] * 1.5]

    def window(r):
        w = r["text"].split()
        s0 = rng.randrange(0, len(w) - c["window_words"] + 1)
        return {"id": r["id"] + "__win", "label": r["label"], "source": "window",
                "text": " ".join(w[s0:s0 + c["window_words"]])}
    ai_win = [window(r) for r in long_ai if rng.random() < c["window_share_ai"]]
    n_ai = sum(r["label"] for r in train) + len(ai_win)
    n_h = len(train) - sum(r["label"] for r in train)
    need = max(0, n_ai - n_h)
    rng.shuffle(long_h)
    h_win = [window(r) for r in long_h[:need]]
    print(f"v3 data: +{len(short)} short PERSUADE (<= {c['short_persuade_max_words']} words), "
          f"+{sum(1 for r in extra if r.get('source') == 'cs224n_human')} CS224N human, "
          f"+{sum(1 for r in extra if r.get('source') == 'cs224n_ai')} CS224N GPT-3, "
          f"+{len(ai_win)} AI windows, +{len(h_win)} human windows (balance)")
    return train + ai_win + h_win


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pilot", "full"], default="pilot")
    ap.add_argument("--variant", choices=["v1", "v2", "v3"], default="v1")
    a = ap.parse_args()
    cfg = load_config()
    sizes = cfg["sizes"][a.stage]
    humans = {h["id"]: h for h in read_jsonl(DATA / "processed" / "human_persuade.jsonl")}
    ai = read_jsonl(DATA / "ai" / "clean.jsonl")
    ai_by_split = {s: [r for r in ai if r["split"] == s] for s in ("train", "val", "test")}

    train_ai = ai_by_split["train"][: sizes["train_ai"]]
    train = train_ai + [humans[r["parent_id"]] for r in train_ai]
    if a.variant in ("v2", "v3"):
        held_out = cfg["detector"].get("v2_held_out", ["paraphrase"])
        extra_ai = [r for r in read_jsonl(DATA / "attacked" / "attacks_train.jsonl")
                    if r["attack"] not in held_out]
        used = {h["id"] for h in train if h["label"] == 0}
        pool = sorted((h for h in humans.values() if h["split"] == "train" and h["id"] not in used),
                      key=lambda h: h["id"])
        random.Random(f"{cfg['seed']}-v2-humans").shuffle(pool)
        train += extra_ai + pool[: len(extra_ai)]
        print(f"v2 data: +{len(extra_ai)} attacked AI ({sorted({r['attack'] for r in extra_ai})}), "
              f"+{len(extra_ai)} extra humans; held out: {held_out}")
    if a.variant == "v3":
        train = add_v3_data(train, cfg)
    val_h = [h for h in humans.values() if h["split"] == "val"]
    val = ai_by_split["val"][: sizes["val_ai"]] + val_h
    n_ai = sum(r["label"] for r in train)
    print(f"train: {n_ai} AI + {len(train) - n_ai} human | val: {len(val) - len(val_h)} AI + {len(val_h)} human")

    name = f"distilbert_{a.variant}_{a.stage}"
    out = ROOT / "models" / name
    detector.train(train, val, out, seed=cfg["seed"])

    p_val = detector.score([r["text"] for r in val], out)
    y_val = np.array([r["label"] for r in val])
    t = detector.threshold_at_fpr(p_val[y_val == 0], cfg["detector"]["target_fpr"])
    # window threshold: same FPR target, on windows of val human essays
    wp = np.concatenate([windows.score_windows(h["text"], out)["p"] for h in val_h])
    t_win = detector.threshold_at_fpr(wp, cfg["detector"]["target_fpr"])
    info = {"stage": a.stage, "variant": a.variant, "model_dir": f"models/{name}",
            "threshold": t, "window_threshold": t_win, "n_val_windows": int(len(wp)),
            "val_auroc": detector.auroc(y_val, p_val),
            "val_fpr": float((p_val[y_val == 0] > t).mean()),
            "val_tpr": float((p_val[y_val == 1] > t).mean()),
            "n_train": len(train), "n_train_ai": int(n_ai),
            "n_val_human": int((y_val == 0).sum()), "n_val_ai": int((y_val == 1).sum())}
    (RESULTS / "tables").mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "tables" / f"detector_{a.variant}_{a.stage}.json", "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
