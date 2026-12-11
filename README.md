# Can a laptop fool an AI-text detector? (detector audit + essay check tool)

CPSC 1710 (Yale, Fall 2026) final project. We pair real student essays (PERSUADE 2.0) with AI
essays written by small local models, apply cheap attacks (typos, higher sampling temperature,
LLM paraphrase), and measure how often two detectors still flag them: a DistilBERT classifier we
fine-tune ourselves (plain v1 and attack-robust v2) and the commercial Pangram API. We test
generalization to an unseen AI model and false positives on real people (English learners,
non-native writers, college essays). A local web page combines our detector with a **writing-quality
score** trained on teacher grades.

*Private course project. Not deployed; the web page runs on localhost only.*
Full write-up: `report/report.pdf` (source `report/report.md`).

## Setup (macOS, Apple Silicon)

```bash
brew install uv
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt   # exact versions we used (or: -r pyproject.toml)
.venv/bin/python -m pytest -q tests        # 6 unit tests, no models needed
```

Data and models (stored inside this folder; `models/` and the raw CSV are git-ignored):
- **PERSUADE 2.0** essays (CC BY 4.0, Crossley et al. 2024): download the training CSV from the link in
  <https://github.com/scrosseye/persuade_corpus_2.0> to `data/human/persuade_download/persuade_train.download`.
- **Liang et al. 2023** test sets: `WxWx/ChatGPT-Detector-Bias` → `data/human/toefl/all_data.json` (included).
- Models download automatically to `models/hf/` on first use: `mlx-community/Qwen3.5-4B-4bit` (generator),
  `mlx-community/Llama-3.2-3B-Instruct-4bit` (unseen generator + feedback note),
  `distilbert/distilbert-base-uncased`, `sentence-transformers/all-MiniLM-L6-v2`.
- Pangram (step 6 only): put `PANGRAM_API_KEY=...` in `.env` (git-ignored, never commit it).
- ASAP-AES (step 20 only): download from <https://www.kaggle.com/c/asap-aes> (Kaggle account) to
  `data/human/asap/original/training_set_rel3.tsv`. Not redistributed here (Kaggle terms).

## Run

All settings (sizes, seeds, prompt split, attack doses, Pangram sample design) live in
`configs/experiment.yaml`. `--stage pilot` is the small run; `--stage full` extends it.

```bash
.venv/bin/python scripts/01_prepare_human.py                         # select + split human essays
.venv/bin/python scripts/02_generate_ai.py --stage full               # Qwen essays (resumable)
.venv/bin/python scripts/02_generate_ai.py --stage full --model llama # unseen-model essays
.venv/bin/python scripts/04_attacks.py --stage full                   # attacks on test essays
.venv/bin/python scripts/04_attacks.py --stage full --split train --only typos,temperature
.venv/bin/python scripts/03_train_detector.py --stage full --variant v1
.venv/bin/python scripts/03_train_detector.py --stage full --variant v2   # robust, paraphrase held out
.venv/bin/python scripts/03_train_detector.py --stage full --variant v3   # diverse human writing + windows
.venv/bin/python scripts/10_train_quality.py                          # quality scorer + indicator percentiles
.venv/bin/python scripts/06_pangram.py --phase main --dry-run         # shows cost; --confirm spends
.venv/bin/python scripts/07_score.py --stage full --variant v1        # (and --variant v2)
.venv/bin/python scripts/11_quality_analysis.py --stage full
.venv/bin/python scripts/12_fairness.py --stage full
.venv/bin/python scripts/16_style_compare.py                          # AI vs. student style indicators
.venv/bin/python scripts/17_mixed_check.py --variant v3               # spliced AI paragraph: highlighting check
.venv/bin/python scripts/18_population_thresholds.py                  # per-population thresholds (split halves)
.venv/bin/python scripts/20_asap_eval.py                              # held-out ASAP-AES essays (download yourself)
.venv/bin/python scripts/19_perplexity.py --detector v2               # optional: Qwen "surprise" + combined detector
.venv/bin/python scripts/08_figures.py --stage full                   # results/figures/
.venv/bin/python scripts/13_serve_app.py                              # web page: http://127.0.0.1:8017
.venv/bin/python scripts/14_build_report.py                           # report/report.pdf
.venv/bin/python scripts/15_package.py                                # report/submission_code.zip
```

Pangram results are cached by SHA-256 of the text in `data/pangram_cache/` (raw responses kept), and
the client refuses to exceed the budget cap in the config, so re-running step 6 costs nothing.

## Data sources and licences

| Data | Licence | In this repo |
|---|---|---|
| PERSUADE 2.0 student essays (Crossley et al., 2024) | CC BY 4.0 | only inside Pangram responses and generated pairs; the full CSV is downloaded by step 1 |
| TOEFL / college / CS224N sets (Liang et al., 2023; HF `WxWx/ChatGPT-Detector-Bias`) | MIT | `data/human/toefl/all_data.json` |
| ASAP-AES essays (Hewlett Foundation, Kaggle 2012) | Kaggle terms, no redistribution | **not included**; only essay ids and our predictions |
| AI essays (Qwen3.5-4B, Llama 3.2 3B) and attacked variants | generated by us | `data/ai/`, `data/attacked/` |
| Pangram API responses (version 4.1) | vendor output | `data/pangram_cache/` |

## Layout

| Path | What |
|---|---|
| `src/audit/` | library: generation, attacks, detector, windows, quality, indicators, Pangram client, stats |
| `scripts/` | numbered pipeline steps |
| `app/` | local web page (FastAPI + one HTML file) |
| `data/ai/`, `data/attacked/` | generated / attacked texts; every row has `parent_id`, `attack`, `dose`, `seed`, `generator` |
| `data/pangram_cache/` | raw Pangram responses, one file per text hash |
| `results/` | score files, tables, figures |
| `slides/` | presentation: `CPSC1710_final_presentation.pptx` (built by `build_pptx.js`, needs `pptxgenjs`) |
| `report/` | Showcase Report source and PDF |
| `agent/notes/` | decision record on the scope change (why no humanizer was built) |
