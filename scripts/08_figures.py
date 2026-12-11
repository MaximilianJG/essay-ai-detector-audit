"""Step 8: figures (PNG + SVG in results/figures/).

detection_<stage>       flagged-as-AI rate per attack condition, one panel per detector (Wilson 95% CI)
generalization_<stage>  AI caught (unseen model, GPT-4) and humans wrongly flagged (students, ELL,
                        TOEFL, college) per detector
headline_<stage>        detection rate vs. predicted writing quality per attack, one panel per detector
Colour = attack family (fixed order: typos, temperature, paraphrase); baselines grey.
Usage: python scripts/08_figures.py --stage pilot|full
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from audit.common import RESULTS  # noqa: E402
from audit.stats import wilson  # noqa: E402

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {"typos": "#257de0", "temperature": "#f47230", "paraphrase": "#00b894",
         "none": "#8a8a8a", "human": "#8a8a8a"}
ORDER = [("human", "0", "Human essays (false positives)"),
         ("none", "0", "Clean AI essays"),
         ("typos", "0.005", "Typos 0.5% of words"),
         ("typos", "0.02", "Typos 2% of words"),
         ("temperature", "1.0", "Temperature 1.0"),
         ("temperature", "1.3", "Temperature 1.3"),
         ("paraphrase", "light", "Paraphrase, light"),
         ("paraphrase", "strong", "Paraphrase, strong")]
PANGRAM_CELL = {"clean AI (Qwen)": ("none", "0"), "typos 0.005": ("typos", "0.005"), "typos 0.02": ("typos", "0.02"),
                "temperature 1.0": ("temperature", "1.0"), "temperature 1.3": ("temperature", "1.3"),
                "paraphrase light": ("paraphrase", "light"), "paraphrase strong": ("paraphrase", "strong")}


def norm(tab: pd.DataFrame) -> pd.DataFrame:
    tab = tab.copy()
    tab["dose"] = tab["dose"].astype(str).str.replace(r"\.0$", "", regex=True)
    m = tab.attack == "temperature"
    tab.loc[m, "dose"] = tab.loc[m, "dose"].map(lambda d: f"{float(d):.1f}")
    return tab


def style(ax, title, xlabel):
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_title(title, loc="left", fontsize=13, color=TEXT, pad=10, fontweight="bold")
    ax.set_xlabel(xlabel, color=TEXT2, fontsize=11)
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT2, length=0, labelsize=11)


def dot(ax, i, r, c):
    ax.plot([r.ci_low * 100, r.ci_high * 100], [i, i], color=c, lw=2, solid_capstyle="round", clip_on=False)
    ax.plot(r.rate * 100, i, "o", ms=9, color=c, mec="white", mew=1.5, zorder=3, clip_on=False)
    ax.text(107, i, f"{r.rate * 100:.0f}%  (n={int(r.n)})", va="center", fontsize=11, color=TEXT2)


def distilbert_table(variant: str, stage: str) -> pd.DataFrame | None:
    p = RESULTS / "tables" / f"distilbert_{variant}_{stage}.csv"
    if not p.exists():
        return None
    t = pd.read_csv(p)
    return norm(t[t.condition != "clean AI (all test)"])


def pangram_table(stage: str) -> pd.DataFrame | None:
    p = RESULTS / "tables" / ("pangram_all.csv" if stage == "full" else "pangram_pilot.csv")
    if not p.exists():
        return None
    t = pd.read_csv(p)
    if "cell" not in t.columns:
        return norm(t)
    # pooled table: map cells to attack/dose; "human" = PERSUADE students only (in-domain)
    hum = t[t.cell.str.startswith("PERSUADE human")]
    k, n = int(hum.flagged_not_human.sum()), int(hum.n.sum())
    rate, lo, hi = wilson(k, n)
    rows = [{"attack": "human", "dose": "0", "n": n, "rate": rate, "ci_low": lo, "ci_high": hi}]
    for r in t.itertuples():
        if r.cell in PANGRAM_CELL:
            a, d = PANGRAM_CELL[r.cell]
            rows.append({"attack": a, "dose": d, "n": r.n, "rate": r.rate, "ci_low": r.ci_low, "ci_high": r.ci_high})
    return pd.DataFrame(rows)


def detection_figure(stage: str) -> None:
    panels = [(f"DistilBERT {v} (ours{', robust' if v == 'v2' else ''})", distilbert_table(v, stage))
              for v in ("v1", "v2")]
    panels.append(("Pangram (commercial)", pangram_table(stage)))
    panels = [(t, d) for t, d in panels if d is not None]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels) + 2.0, 4.6), sharey=True,
                             gridspec_kw={"wspace": 0.62})
    axes = [axes] if len(panels) == 1 else list(axes)
    for ax, (title, tab) in zip(axes, panels):
        for i, (atk, dose, _) in enumerate(ORDER):
            hit = tab[(tab.attack == atk) & (tab.dose == dose)]
            if len(hit):
                dot(ax, i, hit.iloc[0], COLOR[atk])
        ax.set_ylim(len(ORDER) - 0.5, -0.5)
        style(ax, title, "Flagged as AI (%), Wilson 95% CI")
    axes[0].set_yticks(range(len(ORDER)), [o[2] for o in ORDER])
    save(fig, f"detection_{stage}")


def generalization_figure(stage: str) -> None:
    fair = RESULTS / "tables" / f"fairness_{stage}.csv"
    rows_ai = [("unseen_llama", "AI: unseen model (Llama 3.2 3B)", "unseen model (Llama 3.2 3B)"),
               ("toefl_gpt4", "AI-assisted: GPT-4-polished TOEFL", "TOEFL GPT-4-polished"),
               ("college_gpt3", "AI: GPT-3 college essays", "college essays (GPT-3)")]
    rows_h = [("PERSUADE: not English learner", "Human: students, not English learners", "PERSUADE human, not English learner"),
              ("PERSUADE: English learner", "Human: students, English learners", "PERSUADE human, English learner"),
              ("TOEFL, non-native writers (short)", "Human: TOEFL, non-native (short)", "TOEFL human (non-native)"),
              ("college admission essays", "Human: college admission essays", "college essays (human)")]
    labels = [r[1] for r in rows_ai] + [r[1] for r in rows_h]
    panels = []
    for v in ("v1", "v3"):
        d = RESULTS / "tables" / f"distilbert_{v}_{stage}.csv"
        if d.exists() and fair.exists():
            dt, ft = pd.read_csv(d), pd.read_csv(fair)
            ft = ft[ft.detector == f"DistilBERT {v}"].rename(columns={"fpr": "rate"})
            vals = [dt[dt.attack == k].iloc[0] if (dt.attack == k).any() else None for k, _, _ in rows_ai]
            vals += [ft[ft.group == g].iloc[0] if (ft.group == g).any() else None for g, _, _ in rows_h]
            panels.append((f"DistilBERT {v} (ours{', diverse' if v == 'v3' else ''})", vals))
    pg = RESULTS / "tables" / "pangram_all.csv"
    if pg.exists():
        t = pd.read_csv(pg).set_index("cell")
        panels.append(("Pangram (commercial)", [t.loc[c] if c in t.index else None for _, _, c in rows_ai + rows_h]))
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels) + 2.6, 4.3), sharey=True,
                             gridspec_kw={"wspace": 0.62})
    axes = [axes] if len(panels) == 1 else list(axes)
    for ax, (title, vals) in zip(axes, panels):
        for i, r in enumerate(vals):
            if r is not None:
                dot(ax, i, r, "#6a4ce2" if i < len(rows_ai) else "#8a8a8a")
        ax.axhline(len(rows_ai) - 0.5, color=GRID, lw=1)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        style(ax, title, "Flagged as AI (%), Wilson 95% CI")
    axes[0].set_yticks(range(len(labels)), labels)
    save(fig, f"generalization_{stage}")


def headline_figure(stage: str) -> None:
    qp = RESULTS / "tables" / f"quality_by_condition_{stage}.csv"
    if not qp.exists():
        return
    q = norm(pd.read_csv(qp))
    panels = [(f"DistilBERT {v} (ours)", distilbert_table(v, stage)) for v in ("v1", "v2")]
    panels.append(("Pangram (commercial)", pangram_table(stage)))
    panels = [(t, d) for t, d in panels if d is not None]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 4.4), sharey=True)
    axes = [axes] if len(panels) == 1 else list(axes)
    for ax, (title, det) in zip(axes, panels):
        for atk, dose, _ in ORDER[1:]:
            d = det[(det.attack == atk) & (det.dose == dose)]
            qq = q[q.condition == "clean AI (Qwen, attacked parents)"] if atk == "none" else \
                q[(q.attack == atk) & (q.dose == dose)]
            if not len(d) or not len(qq):
                continue
            d, qq = d.iloc[0], qq.iloc[0]
            c = COLOR[atk]
            mk = "s" if dose in ("0.02", "1.3", "strong") else "o"
            ax.plot([qq.ci_low, qq.ci_high], [d.rate * 100] * 2, color=c, lw=1.5)
            ax.plot([qq.quality_mean] * 2, [d.ci_low * 100, d.ci_high * 100], color=c, lw=1.5)
            ax.plot(qq.quality_mean, d.rate * 100, mk, ms=9, color=c, mec="white", mew=1.5, zorder=3)
            if atk == "paraphrase" and dose == "strong" and ax is axes[0]:
                ax.annotate("strong paraphrase:\n−0.67 quality,\nstill caught", (qq.quality_mean, d.rate * 100),
                            xytext=(qq.quality_mean - 0.05, 80), fontsize=10, color=TEXT2, ha="center",
                            arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))
        st = q[q.attack == "human"]
        if len(st):
            ax.axvline(st.iloc[0].quality_mean, color=TEXT2, lw=1, ls=(0, (3, 3)))
            ax.text(st.iloc[0].quality_mean, 71, " students' mean", color=TEXT2, fontsize=10)
        ax.set_title(title, loc="left", fontsize=13, color=TEXT, pad=10, fontweight="bold")
        ax.set_xlabel("Predicted teacher score (1–6), 95% CI", color=TEXT2, fontsize=11)
        ax.set_ylim(70, 101.5)
        ax.grid(color=GRID, lw=1)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=TEXT2, length=0, labelsize=11)
    axes[0].set_ylabel("Flagged as AI (%), axis starts at 70", color=TEXT2, fontsize=11)
    handles = [plt.Line2D([], [], marker="o", ls="", color=COLOR[k], ms=8, label=k)
               for k in ("none", "typos", "temperature", "paraphrase")]
    handles[0].set_label("clean AI")
    handles += [plt.Line2D([], [], marker="o", ls="", color=TEXT2, ms=8, label="weaker dose"),
                plt.Line2D([], [], marker="s", ls="", color=TEXT2, ms=8, label="stronger dose")]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.06))
    save(fig, f"headline_{stage}")


def save(fig, name: str) -> None:
    out = RESULTS / "figures" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{out}.png", dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(f"{out}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out}.png / .svg")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pilot", "full"], default="pilot")
    a = ap.parse_args()
    detection_figure(a.stage)
    generalization_figure(a.stage)
    headline_figure(a.stage)


if __name__ == "__main__":
    main()
