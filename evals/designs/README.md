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

## Page search baseline

Run before any record result existed, on the 10 pilot binders.

| Question type | Held-out questions | Development | Held-out | Held-out with filters |
| --- | --- | --- | --- | --- |
| Mechanism lookup | 7 | 1.00 | 1.00 | 1.00 |
| Visual description | 6 | 1.00 | 0.94 | 0.94 |
| Specific spec | 7 | 1.00 | 1.00 | 1.00 |
| "Best" with a season | 6 | 0.56 | 0.86 | 0.86 |
| Comparison | 6 | 0.69 | 0.93 | 0.93 |
| Iteration or failure | 5 | 0.78 | 0.91 | 0.91 |
| CAD-agent task | 6 | 0.96 | 1.00 | 1.00 |
| Unanswerable | 8 | 0.75 | 0.50 | 0.88 |
| **All** | **51** | **0.86** | **0.88** | **0.94** |

- Held-out score by budget: 0.82 at 1,000 tokens, 0.90 at 2,000, and 0.92 at 6,000.
- Page search is weak at saying no. It returned results for 4 of the 8 unanswerable held-out
  questions, including "which 2025 teams won championship with an L4 coral elevator".
- 0.24 of held-out results come from a team or season the question did not name.
- "With filters" passes the teams and seasons a question names. It fixes 3 of those 4 failures and
  all wrong context, without records. It does not decide, but if records win without filters and
  not with them, better filter use is the cheaper change.

The index stored team 2056's binders with the year 2056. In the copy used here, the year, game,
text embedding, and BM25 vector of those 87 pages were corrected, plus one search term that said
"2022 Rapid React" for the 2024 robot. Their descriptions were still written by a model that was
told the season was 2056, and a few keep small mistakes, such as "over the bumper intake" as a
search term on the 2024 under-bumper intake.

## Result

The one held-out run for design records, scored with the rule above, is `runs/records-held-out.json`.
**Verdict: undecided, so pages stay.** One condition also failed.

| Held-out, 51 questions | Pages | Records | Pages with filters |
| --- | --- | --- | --- |
| Score | 0.881 | 0.896 | 0.94 |
| Answerable questions | 0.952 | 0.900 | |
| Unanswerable questions | 0.50 | 0.875 | 0.88 |
| Wrong context | 0.244 | 0.003 | 0 |
| Citation | 1.00 | 0.93 | |
| Median latency | 261 ms | 572 ms | |

The difference is 0.015, with a 95% interval of -0.062 to 0.088. Records gained only by declining
questions the binders cannot answer, and were worse on the ones they can. Their development score
of 0.94 did not carry over. Page search that is given the team and season a question names gets the
same benefit without writing records, so that is the cheaper change.

These held-out questions are now used up for design records.

Page search that reads the team and season from the question itself (#15) then had its own single
run, `runs/grounded-held-out.json`: 0.940, against 0.881 for plain page search, with a 95% interval
of 0.020 to 0.118 for the difference. Three questions improved and none got worse. Answerable
questions stayed at 0.952, unanswerable ones went from 0.50 to 0.875, and wrong context went from
0.244 to 0. The whole gain is in declining, and it rests on 3 of 8 unanswerable questions.

## Running it

```bash
python -m app.designs.eval check       # labels agree with the PDFs in DATA_DIR
python -m app.designs.eval agreement   # model judge against the hand labels

python -m app.designs.eval run --system records --name records-held-out --split held_out \
  && python -m app.designs.eval compare pages-held-out records-held-out
```

Runs land in `runs/` with every fact, citation, and delivered page. The responses themselves stay
in `RAG_STATE_DIR` because they contain binder text. A run costs a few cents.

The judge agrees with 36 of 38 hand labels (Cohen's kappa 0.89). Both disagreements are facts it
wrongly rejected. It decides 18 of the 161 facts. The rest are matched without a model.

## Limits

- The author of the questions and labels is Claude, reading the rendered pages. No FRC mentor has
  checked them. Claude also describes pages for the index, and may write the records.
- 10 binders, 6 teams, and 4 seasons. Four binders are from team 254.
- The hand labels for the judge are by the same author, and most use the binders' own wording.
- Development questions lean towards 2023 and held-out ones towards 2025. Both splits use the same
  robots, so held-out measures new questions, not new binders.
- Only text is scored. Both systems also return image links that a caller with vision could open,
  which matters most for 254-2023.
- Outcome questions ("who won") expect abstention because binders cannot answer them. If records
  later carry season results, relabel those questions first.
