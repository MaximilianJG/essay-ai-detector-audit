# How easy is it to build Pangram? A home-made AI-text detector for student essays

*CPSC 1710 (Yale, Fall 2026) final project, Showcase Report · Maximilian Glasmacher, Paul Rollinger, Michail Khrapak · December 2026*

> **Summary.** We started with a question: what makes human writing human (typos, unpredictable word
> choices, uneven sentences)? Our plan was to build a "humanizer" that adds these traits to AI text. That was
> not possible: the AI assistants we asked declined under their usage guidelines. So we turned the question
> around and asked how easy it is to build a detector like Pangram.
>
> On one laptop, with free tools, we generated AI essays, trained a DistilBERT detector on real US student
> essays, and attacked it and Pangram with the same human traits as simple tricks (typos, more randomness,
> rewording). Neither was fooled, and our detector wrongly flagged only 1.2% of real students, but it did not
> work for other kinds of essays, so external validity is not given. We also built a local tool that adds a
> writing-quality score.

## 1. Introduction: what makes human writing human?

Schools and employers increasingly act on AI-detector scores. Two questions matter for anyone who
relies on them: **how easy are they to fool**, and **how often do they wrongly accuse real people?**
Vendors publish strong numbers (Pangram reports ~98% detection of "humanized" text and a very low
false-positive rate; vendor claim), but independent checks with cheap, local tools are rare.

Our starting point was a simpler question: **what makes human language human?** Several traits are commonly
named. *Imperfection:* people make typos and keyboard slips. *Predictability:* people choose words a language
model would not expect, while AI text is unsurprising to a language model (the idea behind perplexity-based
detection). *Rhythm:* people mix short and long sentences. *Vocabulary and level:* students write at their
grade, not at a college level. If detectors rely on such traits, adding them to AI text should make it pass as
human.

**The original plan: a humanizer.** Our proposal's end goal was a "humanness dial": a tool that adds these
traits to AI text step by step (typos, style rewriting, back-translation, detector-guided rewriting), followed
by a test of whether it fools Pangram.

## 2. From humanizer to detector

**The humanizer was not possible.** When we asked AI assistants to research and build it, they declined under
their usage guidelines (decision record: `agent/notes/2026-12-07_scope_change_humanizer_declined.md`).

So we turned the question around: **how easy is it to build Pangram?** Instead of adding human traits to AI
text, we built a detector that looks for them, and used the traits themselves as simple tricks against it and
against Pangram: typos (imperfection), more random sampling (less predictability), and rewording (style).

We ask:
1. Do these cheap tricks, which anyone can run on a laptop, lower detection, and what do they cost in writing quality?
2. Does a detector trained on one AI model generalize to a model it has never seen?
3. Who gets wrongly flagged: students, English learners, non-native writers, adult writers?
4. Can a detector also say something useful about **writing quality**?
5. Looking back at our starting question: which traits actually separate AI essays from student essays (§4.6, §4.8)?

**Scope of the tool.** Everything we build is specialized on one niche: **US grade 6–12 argumentative
essays of at least 150 words in English**, the population our data comes from. Outside it, the tool answers
"Can't judge" (shorter than 150 words, not English, or not essay-like). We do not abstain on "adult-sounding"
text: the AI essays themselves read at a grade-14 level (§4.6), so such a rule would abstain on most AI essays.
College admission essays and TOEFL essays are therefore reported as **out-of-scope stress tests**.

## 3. How we built it

Everything except Pangram is free and open source and runs on one laptop (Apple M5 Pro, 24 GB). The work had
three steps: pick the models, build the training data, and build test data the models never saw.

### 3.1 Models and tools

| Model / tool | Role | Cost |
|---|---|---|
| Qwen3.5-4B (4-bit, MLX) | writes the AI essays: for each sampled student essay, one essay on the same assignment, for the same grade and target length | free, local |
| DistilBERT (`distilbert-base-uncased`) | fine-tuned twice: as our detector and as an essay grader (teacher score 1–6) | free, local |
| Llama 3.2 3B Instruct | second AI writer, for testing only, to check whether the detector catches a model it never saw | free, local |
| Pangram (API, version 4.1) | commercial detector, for comparison only; its scores never fed back into anything we built | paid, 148 checks, about $20 |

### 3.2 Training and test data

**Training data** (what the models learned from): real essays by US students in grades 6–12 (PERSUADE 2.0),
Qwen essays on the same assignments, and, for the robust detector, Qwen essays with tricks (typos, more
randomness). **Test data** (never seen in training): students writing on new topics plus a second, independent
student corpus (ASAP-AES); Qwen and Llama essays on the new topics; disguised AI essays (typos, randomness,
rewording); and writing from outside school (essays by non-native writers, college admission essays).

| Set | What | Size | Use |
|---|---|---|---|
| PERSUADE 2.0 (Crossley et al., 2024; CC BY 4.0) | US argumentative essays, grades 6–12, 15 prompts, teacher holistic score 1–6, English-learner status | 9,981 essays of 200–500 words (detector); 15,594 essays of any length (quality model) | human side; quality labels |
| Qwen3.5-4B (4-bit, MLX, local) | one AI essay per sampled student essay: same assignment, grade, and target length | 1,022 (672 train, 150 validation, 200 test) | AI side (train / val / test) |
| Llama 3.2 3B Instruct (local) | same, test prompts only, **never used for training** | 200 | unseen-model test |
| ASAP-AES sets 1–2 (Kaggle 2012; not redistributed) | grade 8 and 10 student essays, official scores | 600 sampled | held-out human test |
| Liang et al. 2023 (`WxWx/ChatGPT-Detector-Bias`) | TOEFL essays by non-native writers (91), the same polished by GPT-4 (91), college admission essays by humans (70) and GPT-3 (62); CS224N abstracts (145 human, 290 GPT-3) | 749 | TOEFL/college: out-of-scope tests only; CS224N: v3 training only |

**Split by prompt.** 11 prompts train the detector, 2 set its threshold (*Community service*, *The
Face on Mars*), and 2 are held out for testing (*Phones and driving*, *Exploring Venus*). The detector
never sees a test topic, so it cannot win by recognizing topics.

### 3.3 The tricks

Each trick is applied alone, at two strengths, to the 200 test-prompt Qwen essays, and each mimics one human
trait from §1: typos in 0.5% / 2% of words (keyboard slips; imperfection); more randomness, regenerating at
sampling temperature 1.0 / 1.3 (less predictable word choices); and rewording with an LLM paraphrase, "light"
(reword about one sentence in three) and "strong" (rewrite like a real student). Word overlap with the original
essay: light 0.56, strong 0.37. These are simple, widely known transformations used as test conditions, not a
humanizer.

### 3.4 Detectors

- *DistilBERT v1*: `distilbert-base-uncased` fine-tuned for 2 epochs on 1,344 essays (Qwen
  essays + their paired student essays).
- *DistilBERT v2 ("robust")*: v1 data plus typo- and temperature-attacked training essays and the same
  number of extra student essays. **Paraphrase is held out** to test whether robustness transfers to an
  attack the detector has never seen.
- *DistilBERT v3 ("diverse")*: v2 data plus 874 short student essays (under 200 words, training prompts only),
  the 145 human and 290 GPT-3 CS224N abstracts, and one random 120-word window per long essay (balanced:
  3,430 AI / 3,430 human). TOEFL and college essays are never trained on.
- All thresholds are set so that **1% of validation student essays** are flagged; the test false-positive
  rate is then measured, not tuned.
- *Section highlighting*: the detector scores overlapping 120-word windows (stride 60) with its own 1%
  threshold; a document is **Mixed** if its overall score is below threshold but ≥2 windows are flagged.
- *Pangram* (commercial API, reported version 4.1): 148 checks in total (about $20), each text cached by
  content hash so nothing is paid twice. The sample was fixed in `configs/experiment.yaml` and committed
  before spending. Pangram scores never fed back into anything we built.

### 3.5 Essay grader and statistics

**Writing quality.** A second DistilBERT regresses the teacher's holistic score (1–6) from the essay
text (head + tail truncation to 512 tokens), trained on 12,378 essays from the 11 training
prompts and tested on the 2 unseen test prompts. Alongside it we show five transparent indicators
(length, mean and spread of sentence length, vocabulary variety (MTLD), Flesch–Kincaid grade) as
percentiles among real students. Attack quality cost = predicted score of the attacked essay minus that
of its own original; meaning preservation = MiniLM embedding cosine.

**Statistics.** Rates carry Wilson 95% confidence intervals; quality means carry normal 95% CIs.

## 4. Results

### 4.1 Cheap tricks barely move either detector

![Detection by attack](../results/figures/detection_full.png)

**Overall accuracy in scope.** On 1,565 test essays none of the detectors had seen (1,165 students on the two
unseen prompts and 400 AI essays from Qwen and Llama 3.2), accuracy is 97.8% (v1), **98.4% (v2)** and
98.0% (v3); AUROC 0.998–0.999.

Rates flagged as AI on the two unseen test prompts (200 attacked essays per condition for DistilBERT,
15 per condition for Pangram; 95% CIs in `results/tables/`):

| Condition | DistilBERT v1 | DistilBERT v2 (robust) | Pangram |
|---|---|---|---|
| Real students (false alarms) | 2.3% (27/1,165) | **1.2%** (14/1,165) | 0/5 |
| Clean AI essays | 99.0% | 99.5% | 15/15 |
| Typos 0.5% / 2% | 98.5% / 95.5% | 99.5% / 99.5% | 15/15 / 15/15 |
| Temperature 1.0 / 1.3 | 99.0% / 98.0% | 99.0% / 98.5% | 15/15 / 15/15 |
| Paraphrase light / strong | 100% / 98.0% | 100% / 98.5% *(held out)* | 15/15 / 15/15 |

No cheap attack lowers detection below 95% for our detectors, and Pangram flagged all 105 attacked and clean
AI essays it saw with `fraction_ai = 1.0` (a repeated call returned the identical result; API version 4.1).
Training on typo- and temperature-attacked essays (v2) closes the small typo gap and **halves the false-alarm
rate on real students** (2.3% → 1.2%), and it does not hurt detection of paraphrases, an attack v2 never saw.

### 4.2 Unseen models: detection generalizes, but only within the niche

All detectors were trained on Qwen essays only. On AI text from models they never saw, detection stays high:

| Unseen AI writing | v1 | v2 | v3 | Pangram |
|---|---|---|---|---|
| Llama 3.2 3B essays (n = 200) | 97.5% | 95.0% | **100%** | 6/6 |
| GPT-4-polished TOEFL essays (n = 91) | 100% | 100% | 100% | – |
| GPT-3 college essays (n = 62) | 100% | 100% | 100% | – |

The GPT-4 and GPT-3 sets are out of scope (short TOEFL answers; college essays), so their 100% says little on
its own: the detector did not work on the matching human essays either (§4.4), so external validity is not
given for these populations.

On real students from a new source (ASAP-AES, §4.3), false alarms stay at 0.2–0.3%: the detector generalizes to
new *students* and new *AI models* within the niche, but not to new *kinds of human writers*.

### 4.3 New students from a new source: ASAP-AES

To check that the low in-niche false-alarm rate is not an artefact of PERSUADE, we scored a held-out
sample from a different corpus, **ASAP-AES** (Hewlett Foundation, Kaggle 2012; available at
https://www.kaggle.com/c/asap-aes, not redistributed in our repository): 300 essays each from set 1 (grade 8,
letter on the effects of computers) and set 2 (grade 10, library censorship), 200–500 words, sample fixed in the
config before scoring. 88% contain anonymisation placeholders (`@CAPS1`, `@PERSON2`, …), which we replaced
with ordinary words by a fixed mapping (`scripts/20_asap_eval.py`).

| ASAP (all human) | v1 | v2 | v3 |
|---|---|---|---|
| Wrongly flagged as AI | 1/600 (0.2%) | 2/600 (0.3%) | 1/600 (0.2%) |

The quality score transfers too: Spearman correlation with the official human score is **0.66** (set 1)
and **0.58** (set 2); mean absolute error on the 1–6 scale 0.81 and 0.55.

### 4.4 Who gets wrongly flagged?

**Inside the niche (PERSUADE test students), false alarms are low but not evenly spread** (v1 / v2):
strong writers (teacher score 4–6) 4.0% / 2.0% vs. weak writers (score 1–2) 1.7% / 1.0%; the source-based
prompt *Exploring Venus* 3.9% / 1.9% vs. *Phones and driving* 0.2% / 0.2%. English learners were flagged
*less* often than other students (0.6% / 0% of 169 vs. 5.0% / 2.6% of 503), so within the niche we find no
bias against English learners; the pattern fits a "polished = AI" shortcut instead.

**Outside the niche the detector does not work** (stress tests outside the tool's scope; default 1% threshold
from PERSUADE validation essays). On other kinds of essays (short TOEFL essays by non-native writers, college
admission essays) it wrongly flags many human writers, so its results do not carry over beyond US grade 6–12
argumentative essays: external validity is not given.

**Fixes we tried did not work.** We tried setting a separate threshold for each outside population and training
a third detector on more varied human writing (v3: short student essays, human CS224N abstracts, GPT-3
abstracts, and 120-word windows). Neither made the detector work on these essays. This is not a calibration
problem but a domain problem: the model never learned what adult or non-native human writing looks like, and
adding a few hundred such texts is not enough to teach a small model. Full table:
`results/tables/population_thresholds_full.csv`.

### 4.5 Writing quality

**Is the quality score valid?** On 1,629 essays from the two unseen test prompts, the scorer agrees
with teachers at **QWK 0.72** (mean absolute error 0.55 points on the 1–6 scale; Pearson r = 0.80). A
regression on essay length alone reaches QWK 0.69, so the model adds only a little beyond length, and
its predictions correlate 0.85 with log word count. Raw predictions are squeezed toward the middle
(teacher-6 essays average 4.3); a linear rescale fitted on the validation prompts raises test agreement
to **QWK 0.74** (MAE 0.59) and spreads the scores back out (teacher-6 essays average 5.1). The tool uses
the rescaled score. Larger models trained for essay scoring would likely do better, so ours is a modest but
honest baseline.

**AI vs. students, and the quality cost of attacks.** Predicted teacher score (1–6, rescaled), test prompts,
mean with 95% CI; change = attacked essay minus its own original (paired); meaning = MiniLM cosine to the original:

| Essays | n | Predicted score | Change vs. original | Meaning kept | Word overlap |
|---|---|---|---|---|---|
| Students (teachers' mean 3.08) | 1,165 | 3.47 [3.41, 3.52] | | | |
| Qwen3.5-4B, clean | 200 | **4.82** [4.67, 4.96] | | | |
| Llama 3.2 3B, clean (unseen) | 200 | 4.37 [4.26, 4.49] | | | |
| Typos 0.5% / 2% | 200 | 4.80 / 4.78 | −0.02 / −0.04 | 0.99 / 0.98 | 0.99 / 0.98 |
| Temperature 1.0 / 1.3 (new essay) | 200 | 4.80 / 4.75 | −0.01 / −0.07 | 0.83 / 0.81 | 0.13 / 0.12 |
| Paraphrase light | 200 | 4.91 | +0.09 [+0.05, +0.13] | 0.93 | 0.56 |
| Paraphrase strong ("like a real student") | 200 | 4.15 | **−0.67** [−0.75, −0.60] | 0.88 | 0.37 |

By our scorer, both small models write **better than the average student** on the same assignment
(Qwen by about 1.3 points), consistent with their longer, more varied, more "college-level" prose (§4.6).
This should be read with care: the scorer never saw AI essays in training and leans on length.
Typos and temperature cost almost nothing in quality, and they also do not help evade detection. The only
attack that makes the text sound more like a student, the strong paraphrase, **costs two-thirds of a grade
point**, the largest quality cost we measured. In 3 of 400 cases the paraphraser returned the essay unchanged
(kept as is).

![Detection vs. quality](../results/figures/headline_full.png)

### 4.6 What makes human writing human? AI vs. student essays

Back to our starting question. Transparent style indicators on the test prompts (means; 95% CIs and Cohen's *d*
in `results/tables/style_compare_full.csv`):

| Indicator | Students (n=1,165) | Strong students, score ≥ 4 (n=399) | Qwen3.5-4B (n=200) | Llama 3.2 3B (n=200) |
|---|---|---|---|---|
| Length (words) | 340 | 409 | 390 | 342 |
| Average sentence length (words) | 22.5 | 19.7 | 22.3 | 23.3 |
| Sentence-length variety (SD) | **9.8** | 8.4 | **6.5** | **5.7** |
| Vocabulary variety (MTLD) | 74.9 | 75.4 | **119.0** | 72.5 |
| Readability grade (Flesch–Kincaid) | 10.8 | 9.8 | **13.9** | **14.4** |

Both models write **more uniform sentences** than students (*d* = −0.54 and −0.65) and at a **college
reading level** (grade ≈ 14 vs. ≈ 11), even though they were told the student's grade. Qwen additionally
uses far more varied vocabulary than any student group (*d* = 2.3), while Llama does not. These are
descriptive differences, not an explanation of what the detectors use internally.

### 4.7 The tool

![The local web page](../results/figures/app_screenshot.png)

**Section highlighting works, partly.** We inserted one paragraph from the paired AI essay into 50 real test
essays. v1 flagged 62% of these essays (AI or Mixed) and highlighted on average 52% of the inserted paragraph's
words vs. 9% of the student's own words; v3 flagged 74% and highlighted 60% vs. 10%. The unchanged essays were
flagged 4% (v1) and 6% (v3) of the time. Highlighting points to the right place but misses a quarter to a third
of short AI insertions.

**Abstaining.** Below 150 words, or for non-English or non-essay input, the tool answers "Can't judge". All 91
TOEFL essays (62–148 words) fall in that zone, so in the tool they would receive no verdict at all.

The page runs only on the user's computer and uses detector v2 (lowest in-scope false-alarm rate). It shows the
verdict band, the AI probability against the threshold, the sections that look AI-written, the predicted teacher
score with its measured accuracy, the indicator percentiles, an optional teacher-style feedback note from a local
LLM (no number, since it is unvalidated), and warnings when the input is outside what the models were trained
on. Its footer quotes our own measured false-alarm rates on out-of-domain human writing.

### 4.8 Predictability: how surprised is a language model? (perplexity)

As an extra check we measured how *surprising* each text is to the local Qwen model (mean and spread of the
per-token negative log-likelihood over the first 512 tokens). AI text is usually unsurprising to a language model;
human text less so. A logistic regression was fitted on validation essays only (300 students + 150 Qwen essays;
threshold at 1% false alarms on those students) and applied to 300 sampled test students, the 200 Qwen and 200
Llama test essays, and the out-of-scope sets (`scripts/19_perplexity.py`, `results/tables/perplexity_v2.json`).

| Flagged as AI (school essays) | Surprise only | DistilBERT v2 (refit) | Combined |
|---|---|---|---|
| Students, test prompts (n = 300) | 1.7% | 0.7% | 1.7% |
| Qwen / Llama essays (n = 200 each) | 100% / 100% | 99% / 91% | 100% / 100% |

**Within school essays, predictability works as well as our detector.** Outside school essays, neither signal
works, and they fail in opposite ways: our detector wrongly flags human writing, while the surprise score misses
text from the larger GPT models, so it recognizes small, local models, not AI in general. Combining both signals
does not help, because the combination is fitted on school essays only and learns to trust DistilBERT.
("DistilBERT v2 (refit)" uses a threshold refitted on the 300 validation students, so it differs slightly from
§4.1–4.4.)

## 5. Discussion

**Cheap evasion does not work against these detectors.** Neither our small DistilBERT nor Pangram was
moved by typos, more random sampling, or LLM paraphrasing. For Pangram this matches its published claim
of robustness to humanizers, independently checked here (on a small sample) for attacks that anyone can
run for free on a laptop. The one attack that makes AI text *sound* like a student (strong paraphrase)
is also the one that costs the most quality, so even if it had worked it would not have been free.

**So what makes human writing human? Not the traits we expected.** Typos and extra randomness did nothing
against either detector, so surface imperfection and raw unpredictability are not what separates AI essays from
student essays. What differs measurably is style: students write less uniform sentences and at their grade
level, and Qwen uses far more varied vocabulary (§4.6). Low surprise to a language model marks small local
models, but not larger ones (§4.8). The one trick that made AI text sound like a student, rewriting it like one,
cost two-thirds of a grade point.

**The real failure mode is false accusation, and it lives outside the training distribution.** Within its niche
our detector is excellent: 1.2% false alarms on new prompts (v2) and 0.3% on an independent corpus of student
essays. Outside it, the detector did not work for other kinds of essays (short essays by non-native writers,
college admission essays), so external validity is not given. Inside the niche we even see the reverse of the
usual worry: English learners were flagged *less* than other students, and strong writers *more*. The common
thread is a shortcut: "fluent, polished, adult-sounding = AI". A detector that is near-perfect on the population
it was trained and calibrated on can still be badly wrong on writers who look different: adults, non-native
speakers, very short texts. Any institution using a detector should calibrate it on *its own* population and
never treat a score as proof.

**How easy is it to build Pangram? Easy in-domain, hard beyond it.** Our detector needed one afternoon and a
laptop to reach near-perfect accuracy on student essays versus one AI model. What a commercial product has to
add is not in-domain accuracy but breadth across kinds of writing, which our detector lacks. Our attempt to buy
that breadth cheaply (v3: a few hundred extra human and AI texts of other kinds) did not work either.

**Writing quality is a useful second signal, but a weak one.** Our scorer predicts teachers' grades only
modestly better than length alone (QWK 0.74 vs. 0.69). Still, it exposes something a yes/no detector
hides: by teacher standards, a 4B-parameter model writes *above* the average student on these prompts,
mostly through longer, more uniform, more "college-level" prose.

**Future work.** (1) Calibrate thresholds per population and report the trade-off curve; (2) train the detector
on more diverse human writing (adult, non-native) and test whether the shortcut disappears, or combine it with
a surprise (perplexity) score using a threshold calibrated per population (§4.8); (3) evaluate the quality scorer
with a stronger model (e.g. DeBERTa-v3) and human ratings of AI essays.

## 6. Limitations

- One genre (argumentative student essays); detectors trained on one small local generator and tested on three
  others (Llama 3.2, GPT-3, GPT-4); one commercial detector version.
- The TOEFL essays are short (median ~100 words) and the college essays long; both are out of domain for our
  detector, so their false-positive rates are stress tests, not like-for-like fairness numbers.
- Pangram cells are small (5–20 essays; 15 per attack condition), so their intervals are wide; Pangram saw only
  5 in-niche student essays.
- The quality scorer was trained on student essays only; AI essays are outside its training data, and essay
  length explains much of the teacher score (length-only baseline QWK 0.69).

## 7. Reproducibility

Code, configuration, generated data, Pangram responses, and result tables are in the attached zip and on GitHub:
**https://github.com/MaximilianJG/essay-ai-detector-audit** (`README.md` has every command). Hardware: Apple M5
Pro, 24 GB; everything except Pangram runs locally.

```bash
brew install uv
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements-lock.txt
.venv/bin/python -m pytest -q tests
.venv/bin/python scripts/13_serve_app.py      # the tool, http://127.0.0.1:8017
```

Re-running the analysis from the committed data and cached Pangram responses costs no Pangram checks.
We tested this on a clean copy of the submission (fresh environment from `requirements-lock.txt`): the unit tests
pass, step 1 reproduces the same essay split, all analysis tables are byte-identical, and retraining detector v1 from
scratch gives the same validation AUROC (0.9996) and identical flagged counts in all 14 test conditions (the threshold
differs only in the third decimal from GPU floating-point noise). Essay generation needs an Apple-silicon Mac (MLX).
Approximate compute on the M5 Pro: generation of ~2,800 essays and attacks ≈ 4 GPU-hours (4–6 s per essay); each
detector ≈ 3–15 minutes; quality model ≈ 25 minutes; Pangram 148 checks.

## 8. Use of AI in this project

The code, the analysis scripts, and drafts of this report were written with an AI coding assistant
(Claude) under our direction; every number was produced by the committed scripts. The Debrief is
written without AI, as required.

## References

- Crossley, S. A., et al. (2024). A large-scale corpus for assessing written argumentation: PERSUADE 2.0. *Assessing Writing*, 61.
- Liang, W., et al. (2023). GPT detectors are biased against non-native English writers. *Patterns*, 4(7).
- Pangram Labs. API documentation, https://pangram.readthedocs.io (accessed 7 Dec 2026); technical reports (vendor claims).
- Krishna, K., et al. (2023). Paraphrasing evades detectors of AI-generated text, but retrieval is an effective defense. *NeurIPS*.
- McCarthy, P. M., & Jarvis, S. (2010). MTLD, vocd-D, and HD-D. *Behavior Research Methods*, 42(2).
- Sanh, V., et al. (2019). DistilBERT, a distilled version of BERT. arXiv:1910.01108.
