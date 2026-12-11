# Provenance log

Every file in this project is listed here with who wrote it and what it was derived from.
Newest entries at the bottom.

## Conventions

| Folder | Who writes | Rule |
|---|---|---|
| `raw/` | **Human only** (or agent saving *verbatim* copies of what the human pasted/said) | Never edited, rewritten, or "cleaned up" by the agent. Append-only. |
| `raw/interview/` | Human answers, saved verbatim | One file per interview round. |
| `agent/` | **Agent only** | Curated, augmented, or synthetic material. Each file starts with a frontmatter block: `author`, `type`, `derived_from`, `created`. |
| `agent/notes/` | Agent | Working notes, interview digests. |
| `agent/research/` | Agent | Deep-research output, with sources cited per claim. |
| `agent/proposal/` | Agent | Prototype / proposal drafts. |
| `agent/reviews/` | Agent | **Copies** of agent files with review comments inline (`[REVIEW: …]`). The original is never overwritten by a review. |
| root: `CLAUDE.md`, `handover.md` | Agent-drafted, co-owned with the human | Must sit at the root so new sessions find them. `CLAUDE.md` = stable rules; `handover.md` = current state. |

**Types used in the `type` column:**
- `raw`: original human material
- `raw-verbatim-copy`: agent saved human-provided text word for word
- `curated`: agent reorganised/summarised human material
- `augmented`: agent added its own knowledge or research to human material
- `synthetic`: agent-generated content with no direct human source (e.g. generated test data)
- `review`: annotated copy of another file

## Log

| Date | File | Author | Type | Derived from | Notes |
|---|---|---|---|---|---|
| 2026-11-02 | `raw/2026-11-02_project_pitch.md` | human (pasted in chat), saved by agent | raw-verbatim-copy | chat message, session 1 | Project pitch "3. Detector vs. humanizer" |
| 2026-11-02 | `raw/2026-11-02_working_instructions.md` | human (pasted in chat), saved by agent | raw-verbatim-copy | chat message, session 1 | How you want us to work (interview → research → proposal → CLAUDE.md, provenance) |
| 2026-11-02 | `agent/project_brainstorming.md` | agent (claude-opus-5-5) | curated + augmented | `raw/2026-11-02_project_pitch.md` + model background knowledge | Prior-work claims marked **[verify]**, not yet researched |
| 2026-11-02 | `PROVENANCE.md` | agent (claude-opus-5-5) | n/a | `raw/2026-11-02_working_instructions.md` | This file |
| 2026-11-02 | `raw/interview/2026-11-02_round1.md` | human (pasted in chat), saved by agent | raw-verbatim-copy | chat message, session 1 | Interview round 1 answers |
| 2026-11-02 | `agent/notes/interview_notes.md` | agent (claude-opus-5-5) | curated | `raw/interview/2026-11-02_round1.md` + Mac hardware check | Interpretations flagged inline |
| 2026-11-02 | `agent/project_brainstorming.md` (§7 added) | agent (claude-opus-5-5) | augmented | `raw/interview/2026-11-02_round1.md` | Plan updated after round 1 |
| 2026-11-02 | `.gitignore` | agent (claude-opus-5-5) | n/a | n/a | Keeps `.env` (API keys), model weights, caches out of git |
| 2026-11-02 | `raw/interview/2026-11-02_round2.md` | human (typed in chat), saved by agent | raw-verbatim-copy | chat message, session 1 | Interview round 2 answers |
| 2026-11-02 | `agent/notes/interview_notes.md` (round 2 added) | agent (claude-opus-5-5) | curated | `raw/interview/2026-11-02_round2.md` | |
| 2026-11-02 | `agent/project_brainstorming.md` (§8 added) | agent (claude-opus-5-5) | augmented | `raw/interview/2026-11-02_round2.md` | Includes draft Pangram budget allocation |
| 2026-11-02 | `agent/research/deep_research_2026-11-02.md` | agent (claude-opus-5-5) | augmented (web research) | brainstorming §3/§7–8 + ~20 web searches/fetches | Each claim tagged primary / abstract / secondary / vendor / agent-knowledge |
| 2026-11-02 | `agent/project_brainstorming.md` (§9 added) | agent (claude-opus-5-5) | augmented | `agent/research/deep_research_2026-11-02.md` | Plan updated after research |
| 2026-11-02 | `raw/2026-11-02_seven_setup_steps.md` | human (pasted in chat), saved by agent | raw-verbatim-copy | chat message, session 1 | The 7-step workflow this project follows |
| 2026-11-02 | `agent/proposal/proposal_v1.md` | agent (claude-opus-5-5) | synthetic (design proposal) | raw pitch + interviews + brainstorming + research | Defaults D1–D6 chosen by agent, pending your confirmation |
| 2026-11-02 | `CLAUDE.md` | agent (claude-opus-5-5), co-owned | curated | `raw/2026-11-02_working_instructions.md`, `raw/2026-11-02_seven_setup_steps.md`, interviews, proposal v1 | Draft; not yet discussed |
| 2026-11-02 | `handover.md` | agent (claude-opus-5-5) | curated | whole session 1 | End-of-session-1 state + open decisions |
| 2026-11-17 | `raw/2026-11-17_course_proposal_assignment.md` | human (pasted in chat), saved by agent | raw-verbatim-copy | chat message, session 2 | CPSC 1710 final-project proposal form (due Thu 19 Nov) |
| 2026-11-17 | `agent/proposal/course_proposal_draft_v1.md` | agent (claude-opus-5-5) | synthetic (draft answers) | assignment form + `proposal_v1.md` + research + interviews | Q1.2, Q3.1, Q3.2, Q4 left as prompts for the user's own words; `[FILL]`/`[CONFIRM]` mark open items |
| 2026-11-17 | `CLAUDE.md` (deadline line) | agent (claude-opus-5-5) | curated | `raw/2026-11-17_course_proposal_assignment.md` | Deadline corrected: talks Dec 8/10, report + code Dec 11 |
| 2026-11-17 | `handover.md` | agent (claude-opus-5-5) | curated | session 2 | Session 2 state |
| 2026-11-19 | `agent/proposal/course_proposal_draft_v1.md` (Q1.2 written) | agent (claude-opus-5-5) | synthetic, (interpretation) of user words | `raw/2026-11-02_project_pitch.md`, `raw/interview/2026-11-02_round2.md`, research (Liang et al., Pangram 4 report) | User asked the agent to write Q1.2; one optional slot left for a personal anecdote |
| 2026-11-19 | `agent/proposal/course_proposal_draft_v1.md` (Q1.2 v2) | agent (claude-opus-5-5) | synthetic, (interpretation) | user request "a more global and also ethical justification" + research | Global framing + ethics section; anecdote slot removed |
| 2026-11-19 | `agent/proposal/course_proposal_draft_v1.md` (Q1.2 v3) | agent (claude-opus-5-5) | synthetic | user request "let's not connect it with students" | Removed student framing from Q1.2 |
| 2026-11-19 | `agent/proposal/course_proposal_draft_v1.md` (Q1.2 v4) | agent (claude-opus-5-5) | synthetic | user request "shorter" | Q1.2 cut to ~250 words |
| 2026-11-19 | `agent/proposal/course_proposal_draft_v1.md` (Q1.2 v5) | agent (claude-opus-5-5) | synthetic, (interpretation) | user request for a positive, creative "improve the world / is it hackable" framing | Q1.2 reframed: curiosity about human writing + ethical-hacker spirit |
| 2026-12-07 | `raw/2026-12-07_final_presentation_report_assignment.md` | course staff (Google Doc linked from Canvas), saved by agent | raw-verbatim-copy | Canvas assignments 621440 + 621441, doc 19aJPuLF5oe1… | CPSC 1710 final presentation (due Mon 7 Dec) + Showcase Report and Debrief (due Fri 11 Dec) instructions |
| 2026-12-07 | `raw/2026-12-07_final_phase_answers.md` | human (chat answers), saved by agent | raw-verbatim-copy | chat, session 3 | Status at final phase: nothing built, build first, Pangram key available, presenting Tue Dec 8, solo |
| 2026-12-07 | `agent/proposal/final_build_plan_2026-12-07.md` | agent (claude-opus-5-5) | synthetic (plan approved by user) | Canvas instructions, raw/2026-12-07_final_phase_answers.md, course proposal | Build plan Mon 7 – Fri 11 Dec: floor scope, schedule, what the user must do |
| 2026-12-07 | `src/audit/*.py`, `scripts/0*.py`, `pyproject.toml`, `configs/experiment.yaml` | agent (claude-opus-5-5) | synthetic (code) | final build plan | Pipeline code: data prep, Qwen generation, attacks, DistilBERT, Pangram client (cache + budget cap), scoring, figures, deck builder |
| 2026-12-07 | `data/processed/human_persuade.jsonl` (git-ignored) | PERSUADE 2.0 authors (CC BY 4.0), selected by script | raw-verbatim-copy (filtered) | data/human/persuade_download/ | 9,981 human essays, 200–500 words, split by prompt; texts unchanged |
| 2026-12-07 | `data/ai/clean.jsonl`, `data/attacked/attacks.jsonl` | Qwen3.5-4B via scripts 02/04; typos by script | synthetic (generated data) | data/processed/human_persuade.jsonl | Paired AI essays and attacked variants; rows carry parent_id, attack, dose, seed, generator |
| 2026-12-07 | `README.md`, `TIMESHEET.md`, `slides/deck_src.html` | agent (claude-opus-5-5); timesheet hours by user | synthetic / template | build plan, git log, Canvas submission times | Setup + run guide; timesheet template with date anchors (hours blank); presentation source |
| 2026-12-07 | `CLAUDE.md` (Environment section) | agent (claude-opus-5-5) | curated | this session | Python 3.12 venv, model location, run commands, deliverables |
| 2026-12-07 | `data/pangram_cache/*.json`, `results/scores_pangram_pilot.jsonl`, `results/tables/pangram_pilot.csv` | Pangram API v4.1 responses (raw), via scripts/06 | primary (vendor API output) | pilot sample from configs/experiment.yaml | 41 billed checks: 40 pilot texts + 1 determinism repeat |
| 2026-12-07 | `results/tables/detector_v1_pilot.json`, `results/tables/distilbert_pilot.csv`, `results/scores_distilbert_pilot.jsonl`, `results/figures/detection_pilot.*` | scripts 03/07/08 | synthetic (computed results) | pilot data | DistilBERT v1 pilot metrics, detection rates with Wilson CIs, pilot figure |
| 2026-12-07 | `data/attacked/discarded_paraphrase_light_v0.jsonl` | Qwen3.5-4B via scripts/04 (v0 prompt) | synthetic (discarded) | data/ai/clean.jsonl | Light-paraphrase v0 outputs set aside: near-copies of parents (14/50 identical) |
| 2026-12-07 | `slides/deck_src.html`, `slides/index.html` | agent (claude-opus-5-5) | synthetic | pilot results, proposal Q1.2 wording | 9-slide presentation for Tue 8 Dec; index.html is the self-contained upload |
| 2026-12-07 | `handover.md` (session 3 section) | agent (claude-opus-5-5) | curated | this session | State after pilot, next steps |
| 2026-12-07 | `agent/notes/2026-12-07_scope_change_humanizer_declined.md` | agent (claude-opus-5-5) | curated (decision record) | chat, session 3 | Why the humanizer ceiling was not built: the AI assistant declined; consequences for claims; where to report it |
| 2026-12-07 | `src/audit/{quality,indicators,windows,external}.py`, `scripts/10_train_quality.py`, updated scripts 02/03/04/07 | agent (claude-opus-5-5) | synthetic (code) | plan v2 (detector + quality tool) | Quality scorer (PERSUADE holistic scores), indicators, section windows, external test sets, v2 robust training, unseen-model generation |
| 2026-12-07 | `data/human/toefl/all_data.json` | Liang et al. 2023 (HF WxWx/ChatGPT-Detector-Bias) | raw-verbatim-copy | huggingface.co | TOEFL human / GPT-4-polished and college-essay sets; test only |
| 2026-12-07 | `data/human/asap/` (git-ignored, not in zip) | Hewlett Foundation ASAP-AES (Kaggle 2012), downloaded by the user | raw-verbatim-copy | kaggle.com/c/asap-aes | Held-out student essays (sets 1-2) for testing only; no redistribution |
| 2026-12-07 | detector v3 recipe, ASAP evaluation (config + scripts 18-20) | agent (claude-opus-5-5), at the user's request via side session | synthetic (code/config) | user requests 19:40-20:15 | Fairness/generalization extensions; each choice recorded in config before results |
| 2026-12-07 | `results/` (full: scores, tables, figures incl. app_screenshot.png) | scripts 03-20 | synthetic (computed results) | data/, models/ | Final v1/v2/v3 + Pangram + ASAP + fairness + thresholds + quality + style results |
| 2026-12-07 | `report/report.md`, `report/report.pdf`, `slides/deck_src.html`, `slides/index.html` | agent (claude-opus-5-5) | synthetic (AI-drafted; allowed for Showcase Report) | results/ | Showcase Report and talk deck; Debrief is NOT here (user writes it without AI) |
| 2026-12-07 | `slides/CPSC1710_final_presentation.pptx`, `slides/build_pptx.js` | agent (claude-opus-5-5) generated; then edited by the user in PowerPoint | synthetic + human edits | results/, raw/2026-12-07_deck_feedback_pptx.md | 6-slide editable talk deck; user's edits (title, team names, wording) are authoritative |
| 2026-12-07 | `raw/2026-12-07_deck_structure_request.md`, `raw/2026-12-07_deck_feedback_pptx.md` | human (chat), saved by agent | raw-verbatim-copy | chat | User's instructions for the deck |
| 2026-12-11 | `raw/2026-12-11_projectreport_final_user_edit.pdf` | human (team edit of the report), saved by agent | raw-verbatim-copy | ~/Downloads/projectreport_final.pdf | Team's revised report: new title, humanizer-to-detector framing, restructured methods, out-of-niche numbers removed |
| 2026-12-11 | `report/report.md`, `report/report.pdf` | team text (from the PDF above) + agent | curated | raw/2026-12-11_projectreport_final_user_edit.pdf | Report now follows the team's version; agent kept the later GitHub link, lock-file install and reproducibility test |
