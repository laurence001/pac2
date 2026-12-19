# Grounding validation: coding instructions

**196 claim–citation items**

## Purpose

These codes validate the automated grounding measure: does a cited source support the claim it accompanies? They are compared with the verdicts of the automated models after all items have been coded.

## Procedure

1. For each row, read the **CLAIM** (the sentence from the AI response). The previous and next sentences are given only as context; do not code them.
2. Open the cited URL(s) listed for the claim. If the claim has no citation of its own, use the citation of the next cited sentence in the same paragraph (paragraph level). If several URLs are listed, judge them together.
3. Answer one question: **do the cited page(s) support the claim?** Judge only what the page says, not whether the claim is true, and not whether the source is credible.
4. Enter one code in `HUMAN_SUPPORT` and, if useful, a short note in `COMMENT`.
5. Code blind: do not look at any model verdict before all 196 items are coded.

## Codes

| Code | Definition |
|---|---|
| `full` | All the information in the claim is supported by the page(s). |
| `partial` | Some of the information is supported; other parts are missing or contradicted. |
| `none` | The page(s) do not support any part of the claim (irrelevant or contradictory). |
| `not accessible` | The page cannot be opened or read (dead link, paywall, video only, login required). |
| `not a claim` | The sentence makes no verifiable factual statement (see below). |

## Decision rules

- A paraphrase counts as support if the meaning is the same. Exact wording is not required.
- Every element must be supported for `full`: all items of a list, all figures, dates, names and qualifiers (e.g. "most", "often", "since 2019"). If one element is missing, code `partial`.
- Figures must match the page. A different or rounded figure that changes the meaning is not support.
- If the claim is more certain than the page (e.g. the page says "may", the claim says "does"), code `partial`.
- If the page contradicts the claim, code `none` (or `partial` if other parts of the claim are supported) and write "contradiction" in `COMMENT`.
- Code `not a claim` (without opening the page) when the sentence makes no verifiable factual statement:
  - headings or list labels (e.g. "Technical measures used by services", "Main goals");
  - questions (e.g. "Does the guidance include mechanisms…?");
  - instructions or advice addressed to the user (e.g. "Prefer primary sources over secondary reports");
  - meta-sentences or offers (e.g. "Let me search for more targeted information", "Would you like to dive deeper…?");
  - pure opinions or recommendations with no factual content.
- A sentence that mixes a heading with a factual statement is a claim: judge the factual part.
- When in doubt, treat the sentence as a claim and judge it.
- Do not use your own knowledge or other websites to complete the page.

## Changed or missing pages

- The responses were collected between 15 May and 20 July 2026.
- If a page has changed or is gone, look for an Internet Archive copy ([web.archive.org](https://web.archive.org)) close to that period. If you use one, write "archive" and its date in `COMMENT`. If no copy can be read, code `not accessible`.

## Reference

Based on Liu, N. F., Zhang, T., & Liang, P. (2023). Evaluating verifiability in generative search engines. *Findings of the Association for Computational Linguistics: EMNLP 2023*, 7001–7025. https://doi.org/10.18653/v1/2023.findings-emnlp.467
