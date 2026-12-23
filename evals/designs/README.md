# Page search or design records?

This set decides whether mechbase moves from page search (`app/rag/retrieval.py`) to design
records (`app/designs/search.py`). Both answer the same questions about the same 10 binders. The
page eval in `evals/queries.json` is separate and unchanged.

## Held-out questions are never used for tuning

- `dev.json` (25 questions) is for tuning. Look at its questions, facts, and misses freely.
- `held_out.json` (51 questions) decides. Do not read its questions or per-question results while
  changing prompts, schemas, thresholds, ranking, or filters in either system.
- A record system gets one held-out run. If it changes after that, the next decision needs at
  least 30 new held-out questions.

`run` uses `dev` unless told otherwise.

## What is scored

Each response is written out as text, without ids, scores, hashes, or URLs, and cut at 1,000,
2,000, and 6,000 tokens. Neither system is scored on rank or result count.

| Measure | Meaning |
| --- | --- |
| Score | Share of the needed facts that arrived, averaged over the three budgets. For an unanswerable question, 1 if the system abstained, else 0. |
| Citation | For each fact that arrived, the share of the cited pages that show it. A record's specs and lessons cite their own page. Its prose cites every page of the record. |
| Wrong context | Share of results from a team or season the question did not name. |
| Robots covered | For questions about several robots, the share whose facts arrived. |

Everything except the score is measured at 6,000 tokens.

A fact counts only in a result from its own binder that covers a page showing it. There are three
kinds: `text` facts are matched by literal values after units and fractions are normalized, `page`
facts need the right design returned (used for questions about how something looks), and `meaning`
facts are prose that a model judges. `python -m app.designs.eval agreement` compares that judge
with the hand labels in `judge_labels.jsonl`.

A system abstains when it returns nothing or gives an `abstention_reason`.

## Decision rule

Fixed before any record result existed, but revised once after the page baseline. The first version
scored 6,000 tokens only. Pages found every answerable held-out fact there, so records could have
gained at most 0.08 and the test could hardly have favored them. The margin and conditions did not
change. The rule uses the held-out questions, without filters, and
`python -m app.designs.eval compare <pages run> <records run>` applies it.

Take the score difference (records minus pages) on each question, average it, and get a 95%
interval from 10,000 paired bootstrap samples, resampling within each question type.

**Move to records** when the average gain is at least 0.05, the interval is above 0, and all of
these hold:

- the score on answerable questions is not lower, so records cannot win by abstaining
- the score on unanswerable questions is not lower
- records are still ahead without the questions that involve 254-2023, whose pages are images with
  no text layer, because adding text to those pages would be a much cheaper fix
- citation is at least 0.90
- wrong context is at most 0.05 higher

**Stay with pages** when the gain could not reach 0.05 (the top of the interval is below it), or
when the gain is there but a condition fails.

**Undecided** otherwise. Pages stay, because they already work, and the next step is more held-out
questions rather than another run on these.

0.05 is the smallest gain worth a migration: about two or three more held-out questions fully
answered. With 51 questions the interval will be roughly 0.1 wide on each side, so a real but
small gain will probably come out undecided.

## Limits

- The author of the questions and labels is Claude, reading the rendered pages. No FRC mentor has
  checked them. Claude also describes pages for the index, and may write the records.
- 10 binders, 6 teams, and 4 seasons. Four binders are from team 254.
- Development questions lean towards 2023 and held-out ones towards 2025. Both splits use the same
  robots, so held-out measures new questions, not new binders.
- Only text is scored. Both systems also return image links that a caller with vision could open,
  which matters most for 254-2023.
- Outcome questions ("who won") expect abstention because binders cannot answer them. If records
  later carry season results, relabel those questions first.
