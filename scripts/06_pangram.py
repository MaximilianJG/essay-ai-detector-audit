"""Step 6: score a FIXED, seeded sample with Pangram (pilot or main batch).

Pilot design (paired): the same K attacked parents appear in every AI cell, so cells differ only
by the attack. Cells: human test essays, clean AI, and each attack x dose.
The sample is drawn from the config seed only; Pangram scores never feed back into anything.
Main design: cells and sizes in configs/experiment.yaml -> pangram.main_cells.
Usage: python scripts/06_pangram.py --phase pilot|main [--dry-run] [--confirm]
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from audit import pangram  # noqa: E402
from audit.common import DATA, RESULTS, load_config, read_jsonl, write_jsonl  # noqa: E402
from audit.stats import wilson  # noqa: E402


def cell_of(r: dict) -> str:
    """Analysis cell for a scored row (pilot and main use the same names)."""
    src = r.get("source")
    if src == "persuade":
        return {"Yes": "PERSUADE human, English learner", "No": "PERSUADE human, not English learner"}.get(
            r.get("ell_status"), "PERSUADE human, ELL unknown")
    if src == "attack":
        return f"{r['attack']} {r['dose']}"
    return {"qwen": "clean AI (Qwen)", "llama": "unseen model (Llama 3.2 3B)", "toefl_human": "TOEFL human (non-native)",
            "toefl_gpt4": "TOEFL GPT-4-polished", "college_human": "college essays (human)"}.get(src, str(src))


def sample_main(cfg: dict) -> list[dict]:
    """Main batch: cells and sizes from configs/experiment.yaml (pangram.main_cells), seeded."""
    from audit import external
    mc = cfg["pangram"]["main_cells"]
    rng = random.Random(f"{cfg['seed']}-pangram-main")
    pilot_ids = {r["id"] for r in sample(cfg, "pilot")}
    n_att = cfg["sizes"]["full"]["attack_n"]
    clean = [r for r in read_jsonl(DATA / "ai" / "clean.jsonl") if r["split"] == "test"][:n_att]
    attacks = read_jsonl(DATA / "attacked" / "attacks.jsonl")
    humans = sorted((h for h in read_jsonl(DATA / "processed" / "human_persuade.jsonl")
                     if h["split"] == "test" and h["id"] not in pilot_ids), key=lambda h: h["id"])
    ext = external.load()
    llama = read_jsonl(DATA / "ai" / "unseen_llama.jsonl")[:n_att]

    # The random draws below are the committed design (main_cells). A later cost cut keeps only the
    # first k items of each committed draw (main_cells_final), so nothing is re-drawn after results.
    keep = cfg["pangram"].get("main_cells_final", {})
    cut = lambda cell, xs: xs[: keep.get(cell, len(xs))]  # noqa: E731
    parents = rng.sample([c for c in clean if c["id"] not in pilot_ids], mc["attack_parents"])
    pid = {p["id"] for p in parents}
    atk = [a for a in attacks if a["parent_id"] in pid]
    if len(atk) != mc["attack_parents"] * 6:
        sys.exit(f"expected {mc['attack_parents'] * 6} attack rows, found {len(atk)}: run step 4 (full) first")
    rows = parents + atk
    rows += cut("llama", rng.sample(llama, mc["llama"]))
    for src in ("toefl_human", "toefl_gpt4", "college_human"):
        rows += cut(src, rng.sample([x for x in ext if x["source"] == src], mc[src]))
    rows += cut("persuade_ell", rng.sample([h for h in humans if h.get("ell_status") == "Yes"], mc["persuade_ell"]))
    rows += cut("persuade_not_ell", rng.sample([h for h in humans if h.get("ell_status") == "No"], mc["persuade_not_ell"]))
    return rows


def sample(cfg: dict, phase: str) -> list[dict]:
    if phase == "main":
        return sample_main(cfg)
    pc = cfg["pangram"]
    k = pc["pilot_per_cell"]
    rng = random.Random(f"{cfg['seed']}-pangram-{phase}")
    n_att = cfg["sizes"][pc["sample_from_stage"]]["attack_n"]
    clean = [r for r in read_jsonl(DATA / "ai" / "clean.jsonl") if r["split"] == "test"][:n_att]
    humans = sorted((h for h in read_jsonl(DATA / "processed" / "human_persuade.jsonl")
                     if h["split"] == "test"), key=lambda h: h["id"])
    attacks = read_jsonl(DATA / "attacked" / "attacks.jsonl")
    parents = rng.sample(clean, k)
    pid = {p["id"] for p in parents}
    rows = rng.sample(humans, k) + parents
    rows += [a for a in attacks if a["parent_id"] in pid]
    return rows


def tabulate(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    df = df.copy()
    df["flagged"] = df.prediction_short.fillna("").str.lower().ne("human")
    tab = []
    for key, sub in df.groupby(keys, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        rate, lo, hi = wilson(int(sub.flagged.sum()), len(sub))
        tab.append({**dict(zip(keys, key)), "n": len(sub), "flagged_not_human": int(sub.flagged.sum()),
                    "rate": rate, "ci_low": lo, "ci_high": hi, "mean_fraction_ai": sub.fraction_ai.mean(),
                    "versions": ",".join(sorted(set(map(str, sub.version))))})
    return pd.DataFrame(tab)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["pilot", "main"], default="pilot")
    ap.add_argument("--dry-run", action="store_true", help="show the sample and cost, call nothing")
    ap.add_argument("--confirm", action="store_true", help="required to spend checks")
    ap.add_argument("--from-cache", action="store_true",
                    help="tabulate only texts already cached (spends nothing; for a partially finished batch)")
    a = ap.parse_args()
    cfg = load_config()
    rows = sample(cfg, a.phase)
    if a.from_cache:
        n_all = len(rows)
        rows = [r for r in rows if pangram.cached(r["text"]) is not None]
        print(f"--from-cache: {len(rows)} of {n_all} sample texts are cached; tabulating those only")
        a.confirm = True
    new = [r for r in rows if pangram.cached(r["text"]) is None]
    print(f"{len(rows)} texts in {a.phase} sample, {len(new)} not cached -> {len(new)} billable "
          f"checks (+{cfg['pangram'].get('determinism_repeats', 0) if a.phase == 'pilot' else 0} repeat). "
          f"Spent so far: {pangram.spent()} / cap {pangram.budget_cap()}")
    print(pd.DataFrame(rows).groupby(["attack", "dose"], dropna=False).size().to_string())
    if a.dry_run or not a.confirm:
        print("dry run: nothing sent (use --confirm to spend)")
        return

    out = []
    for r in rows:
        res = pangram.detect(r["text"], r["id"])
        out.append({"id": r["id"], "parent_id": r.get("parent_id"), "label": r["label"],
                    "attack": r["attack"], "dose": str(r["dose"]), "words": r["words"],
                    "source": r.get("source"), "ell_status": r.get("ell_status"),
                    "score": r.get("score"), "cell": cell_of(r),
                    "stage": res.get("stage"), "version": res.get("version"),
                    "prediction_short": res.get("prediction_short"), "headline": res.get("headline"),
                    "fraction_ai": res.get("fraction_ai"),
                    "fraction_ai_assisted": res.get("fraction_ai_assisted"),
                    "fraction_human": res.get("fraction_human")})
        print(f"{r['id'][:40]:40s} {r['attack']:11s} {str(r['dose']):7s} -> "
              f"{res.get('prediction_short')} (ai {res.get('fraction_ai')})")
    log = pangram.CACHE / "repeats.jsonl"
    done_repeats = sum(1 for _ in open(log)) if log.exists() else 0
    if a.phase == "pilot" and not a.from_cache:  # re-runs never re-bill: only missing repeats are sent
        for _ in range(cfg["pangram"].get("determinism_repeats", 0) - done_repeats):
            r = rows[len(rows) // 2]
            first = pangram.cached(r["text"])["response"]
            again = pangram.detect(r["text"], r["id"], force_repeat=True)
            print(f"determinism check on {r['id']}: fraction_ai {first.get('fraction_ai')} vs "
                  f"{again.get('fraction_ai')}, version {first.get('version')} vs {again.get('version')}")
    write_jsonl(RESULTS / f"scores_pangram_{a.phase}.jsonl", out)

    df = pd.DataFrame(out)
    df.loc[df.label == 0, "attack"] = "human"  # human essays also carry attack == "none"
    tab = tabulate(df, ["attack", "dose"])
    tab.to_csv(RESULTS / "tables" / f"pangram_{a.phase}.csv", index=False)
    print(tab.round(3).to_string(index=False))
    if a.phase == "main":  # pilot + main pooled by analysis cell
        pilot = pd.DataFrame(read_jsonl(RESULTS / "scores_pangram_pilot.jsonl"))
        if "cell" not in pilot:
            meta = {r["id"]: r for r in sample(cfg, "pilot")}
            pilot["source"] = pilot.id.map(lambda i: meta[i].get("source"))
            pilot["ell_status"] = pilot.id.map(lambda i: meta[i].get("ell_status"))
            pilot["cell"] = pilot.id.map(lambda i: cell_of(meta[i]))
        both = pd.concat([pilot, df], ignore_index=True).drop_duplicates("id")
        allt = tabulate(both, ["cell"])
        allt.to_csv(RESULTS / "tables" / "pangram_all.csv", index=False)
        print("\npilot + main by cell:\n" + allt.round(3).to_string(index=False))
    print(f"spent so far: {pangram.spent()} / cap {pangram.budget_cap()}")


if __name__ == "__main__":
    main()
