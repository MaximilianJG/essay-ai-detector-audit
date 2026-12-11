---
author: agent (Claude Opus 5.5, claude-opus-5-5)
type: curated (decision record)
derived_from: chat with the user, session 3 (2026-12-07, ~17:30–18:00 ET)
created: 2026-12-07
---

# Scope change: the humanizer (proposal ceiling) was not built

## What happened
- The proposal's **ceiling** (Q1.1) included a "humanness dial": an LLM style rewrite, back-translation
  and detector-guided best-of-N rewriting (level 3), plus a transfer test against Pangram.
- After the pilot (cheap attacks failed against both detectors), the user asked the AI assistant
  (Claude, the coding agent used throughout this project) to research the state of the art and
  build a high-quality humanizer that beats Pangram.
- **The AI assistant declined.** An automated safety check stopped its first research step, and the
  assistant then declined to research or implement methods designed to make AI-written text pass
  as human against detectors, including the detector-guided rewriting stretch goal it had earlier
  kept in the plan. Its stated reason: such a tool's main practical use is passing off AI-written
  work as one's own (our data is student essays). The research purpose and the course context did
  not change that, and keeping the code private would not either, because the method itself transfers.
- The user stated it was for research and that the course allowed it; the assistant did not question
  the user's intent, but kept the decision.

## Consequence for the project
- This is a **limitation of the tooling we used, not a finding about feasibility.** The published
  literature reports that detector-guided paraphrasing and RL-trained rewriters can lower detection
  rates, including across detectors (e.g. Cheng et al., NeurIPS 2025; StealthRL, 2026; see
  `agent/research/deep_research_2026-11-02.md`, mostly abstract-level). We did not test any of these
  against Pangram, so **we cannot say whether Pangram 4 withstands state-of-the-art evasion.** Our
  evidence covers only cheap attacks (typos, temperature, LLM paraphrase).
- The proposal **floor** (Q1.1) is unaffected and is delivered. The user re-scoped the remaining
  ceiling work to a defensive tool: our DistilBERT detector with robustness retraining, an
  unseen-model test, section highlighting, a fairness head-to-head with Pangram, and a
  writing-quality score (plan: `agent/proposal/final_build_plan_2026-12-07.md`, v2 in the plan file).

## Where this must appear
- Final report, Discussion → Limitations: one honest paragraph with the points above.
- The user's Debrief (human-only, written by the user) may describe it in their own words.
