# FRC Mechanism RAG

Search API and MCP server for FRC technical binders. Each binder page is one search result. Every
page is indexed by its PDF text, a description written by Claude from the page image, and the
page image itself.

## How it works

**Ingestion** (`python -m app.rag.ingest`) runs over every PDF in `DATA_DIR`:

1. Render each page to PNG and pull out its text layer and embedded figures. Output goes to
   `ARTIFACT_DIR/<source_id>/<content hash>/`, so a changed binder never overwrites files that an
   older index points at.
2. Describe each page with Claude (`DESCRIBE_MODEL`). The description holds a title, page kind,
   mechanism tags, a summary, components (motors, gear ratios, materials), game pieces, and extra
   search terms. Binder pages are mostly CAD renders and photos, so this captures what the text
   layer misses.
3. Build one search document per page: a header with team, season, and game name, then the
   description, then the PDF text. Embed it with `voyage-4`, index it with BM25, and embed the
   page image alone with `voyage-multimodal-3.5`.
4. Write all pages to a new Qdrant collection `<COLLECTION_ALIAS>_<timestamp>`, check the point
   count, and move the alias to it in one call. The previous collection stays so in-flight reads
   finish. Older collections and their artifacts are deleted.

Page descriptions and embeddings are cached in `RAG_STATE_DIR` by content hash, so a rebuild only
pays for pages that changed.

**Search** runs dense, BM25, and image retrieval in one Qdrant query, fuses the three lists with
reciprocal rank fusion, and reranks the top `RERANK_CANDIDATES` pages with `rerank-2.5`. A page
whose rerank score is below `SEARCH_MIN_SCORE` is dropped, and a search with no page left
abstains. Team, year, source, and mechanism filters are exact.

A search that names two to eight teams, seasons, or source ids is a comparison. Each one gets its
own share of the candidates, and the best page of each comes first, so a robot with many good pages
cannot hide the others. When some have relevant pages and another does not, its closest page is kept
with `score_band` `weak`, and `evidence_limits` says so.

## Prepare descriptions with Claude Code

Run this locally with a signed-in Claude Code CLI and the binder PDFs in `DATA_DIR`.
Check the CLI's account and overage settings first. A custom launcher controls its own billing.

```bash
export PAGE_DESCRIPTIONS_PATH="$PWD/rag_state/page-descriptions.json"
python -m app.rag.offline
```

Use `--claude /path/to/launcher` to select a configured CLI. The command sends page images
and text to Opus 5.6 with tools disabled. It saves batches of four and skips completed pages
on reruns. Each entry records the model and the structured description.

Keep `PAGE_DESCRIPTIONS_PATH` set during ingestion. For Docker, set it in `.env` to
`/app/rag-state/page-descriptions.json` for the mounted file above. Ingestion checks the
rendered image, text, team, season, page number, page count and prompt version against each
saved input key. Missing or invalid entries stop ingestion before embedding or publishing.
With this file, ingestion makes no Anthropic calls. Voyage still handles uncached embeddings.

## What a search response tells you

There is no built-in chat. Callers bring their own model, so each response carries what that model
needs to answer honestly. REST and MCP return the same fields, except that MCP lists credit once per
binder in `credits`, by `source_id`.

| Field | Meaning |
| --- | --- |
| `unanswered` | Set when the question seems to ask how robots performed. Binders do not record that |
| `abstention_reason` | Why there are no results, and which teams or seasons are indexed instead |
| `evidence_limits` | What these pages cannot show, including how few binders the search covered |
| `applied_filters` | Filters in use. `origins` says if each came from the `caller` or the `question` |
| `coverage` | Binders, robots, teams, and seasons behind the filters, how many robots have season results, and requested teams or seasons with no binder |
| `season_results` | One [season result](#season-results) per robot, and a note for each season without them |
| `results[].text` | The page's own text. MCP cuts it at 2,000 characters |
| `results[].components_in_image` | Parts and ratios that a model read from the image of a page with almost no text. Check the image before quoting a number |
| `results[].credit` | Team name, binder title, release page, original PDF, and CAD links from the [catalog](#binder-catalog). `note` is set when the original source is unknown |

- **Filters from the question.** Teams and seasons that the query clearly names become filters:
  "254's 2023 intake" searches one binder. Counts, parts, and open ranges do not: "1 Kraken", "775
  motor", "2024 aluminum", "since 2022". `team_numbers` and `years` replace what the question says,
  and `"filters_from_question": false` turns the reading off. An empty list counts as not set.
- **Not indexed.** If no binder matches, the search returns nothing. If only some of the named teams
  or seasons are missing, it searches the rest and lists the missing ones in `coverage`.
- **Questions about results.** The query embedding is compared with example questions about winning
  and about designs (`app/rag/grounding.py`), so there is no word list and no extra request. It can
  miss, so `evidence_limits` states the same limit on every search.

## Quick start

```bash
cp .env.example .env
# set VOYAGE_API_KEY and ANTHROPIC_API_KEY
docker compose up -d qdrant
docker compose run --rm -v ./data:/app/data ingest python -m app.catalog.fetch
docker compose run --rm ingest
docker compose up api
```

```bash
curl -X POST http://localhost:8000/search \
  -H 'Authorization: Bearer <mechbase-api-key>' \
  -H 'Content-Type: application/json' \
  -d '{"query":"multi ball shooter","top_k":10}'
```

All endpoints except `/health` need a Mechbase API key with the `search:read` permission. Set
`CONVEX_HTTP_URL` and `CONVEX_RECORDING_SECRET` so the service can validate keys and record
usage through Convex.

| Endpoint | Purpose |
| --- | --- |
| `POST /search` | `query`, `top_k`, and optional `team_numbers`, `years`, `source_ids`, `mechanism_types`, `sort`, `filters_from_question` |
| `GET /sources` | Indexed binders, filterable by `team`, `year`, `source_id` |
| `GET /similar?result_id=` | Pages similar to a result by text, shape, or both |
| `GET /pages/{source_pdf}/{page}` | One page with its summary, text, and image URLs |
| `GET /pages/{source_pdf}/{page}/text` | Page text only |
| `GET /images/...` | Page renders and figures |

## Binder catalog

`catalog/binders.json` lists every published binder with its team, season, release post, PDF URL,
sha256, and the CAD links the team shared. PDFs are never committed.

```bash
python -m app.catalog.fetch
```

This downloads the binders `DATA_DIR` is missing, one at a time, and keeps a file only if its sha256
matches. It never replaces a file that is already there, and exits 1 if a download fails or a file
is different. Binders whose PDF is no longer public are listed so you can copy them in. Google Docs
and Slides are exported when downloaded, so those entries stop matching if the team edits the
document or Google changes its PDF renderer. Google also returns slightly different files for some
decks, such as `3476-2026`, so run the command again before treating one as changed. Read the new
export before updating its sha256.

Ingestion takes team, season, and source URL from the catalog. A PDF with no entry, or one whose
sha256 differs from its entry, is still indexed, with team and season read from its filename and no
source URL. Credit in responses is looked up when a page is read and also requires the sha256 to
match, so a corrected entry needs a restart but no new index.

To add a binder, append an entry whose `source_id` is `<team>-<season>`, or `<team>-<part>-<season>`
when a team published several that season. Record only what the team made public, and set
`published_at` to the page where the team shared it.

## Hosted MCP

The API also serves a stateless Streamable HTTP MCP server at `/mcp`. It accepts Clerk OAuth access
tokens only. It has nine read-only tools:

- `search(...)` searches mechanisms with optional team, year, source, mechanism, sort, and
  result-count controls. Results include page ids, summaries, mechanism tags, score bands, credit,
  and [what the search can support](#what-a-search-response-tells-you).
- `inspect_candidates(ids, include_assets)` returns labeled page previews, up to four extracted
  figures per page, stable asset ids, and page text so the model can check visual relevance before
  anything is displayed.
- `fetch(id, adjacent_pages)` returns full page text, summary, source metadata, and citation URLs,
  optionally with one neighboring page on each side.
- `find_similar(id, ...)` finds related pages by text and shape, with exact team, year, and source
  filters, and says which kind of similarity matched.
- `render_search_results(selections)` displays only model-selected pages or figures in an inline
  image rail on MCP hosts that support MCP Apps. Other clients receive structured output.
- `list_sources(...)` lists indexed binders with exact filters and source-name search.
- `browse_source(...)` walks one binder by page range or section, with a cursor for long scans.
- `get_game_context(year, topics)` returns reviewed season facts for 2018-2026 games, each cited
  to the official FIRST manual.
- `get_team_context(team_number, year, mechanism_query, top_k)` resolves a team's indexed binders
  and local season results, and can run a team-filtered search. It links public FIRST Events and
  The Blue Alliance pages for what the local data lacks, such as match results.
  `performance_checked` is true when every season in scope has a local result.

Every non-empty mechanism search goes `search` -> `inspect_candidates` -> `render_search_results`.
Inspection images are model-only inputs, and the render tool is the only path for displaying
images, so irrelevant results never appear just because they ranked highly.

Result ids look like `<source_id>:<content hash>:p<page>`. When a binder is re-indexed with new
content, its old ids stop resolving, and `fetch`, `render_search_results`, and browse cursors
reject them instead of returning a different page.

Configure the resource server with:

```dotenv
MCP_PUBLIC_BASE_URL=https://api.example.com
MCP_OAUTH_SCOPES=openid
MCP_REQUIRE_TOKEN_AUDIENCE=false
MCP_ALLOWED_ORIGINS=https://chatgpt.com,https://claude.ai
CLERK_OAUTH_ISSUER_URL=https://clerk.example.com
CLERK_SECRET_KEY=sk_live_...
```

In the same Clerk instance, enable Dynamic client registration and set its default scope to
`openid`. Some MCP clients, including ChatGPT and Claude, omit scopes when they register. The
protected-resource discovery document is served at `/.well-known/oauth-protected-resource/mcp`.

Clerk verifies any token its instance issued, including ones meant for another service. The server
refuses a token whose `aud` names other resources but not `MCP_PUBLIC_BASE_URL/mcp`. Clerk leaves
`aud` out unless **Include Audience** is on in its OAuth application settings, and such tokens are
still accepted so that existing sign-ins keep working. To close that too, turn the setting on, have
clients sign in again, check that Claude and ChatGPT still connect, then set
`MCP_REQUIRE_TOKEN_AUDIENCE=true`.

Inspect a running endpoint with `npx @modelcontextprotocol/inspector`: select Streamable HTTP,
enter the `/mcp` URL, and complete the Clerk login flow. In ChatGPT developer mode, refresh the
connection after changing tool names, descriptions, schemas, or UI resources, then start a new
chat.

Each signed-in user gets `RATE_LIMIT_MAX_REQUESTS` new searches per `RATE_LIMIT_WINDOW_SECONDS` and
`MCP_DAILY_SEARCHES` per day. Repeating a recent search is free. Counts live in the process, so run
one worker.

## Hosting

`deploy/` holds the systemd units, the Caddy site, and `update.sh`, which moves the server to a
branch and goes back if the new version does not come up. Merging to `main` runs it through GitHub
Actions with an SSH key that can run nothing else. A deploy does not rebuild the index. After adding
binders, run on the server:

```bash
python -m app.catalog.fetch
python -m app.rag.ingest
```

## Season results

`season_result(team, season)` in `app/results/lookup.py` says how a team's robot did: win-loss
record, EPA, and awards where the source has them. It reads the committed `catalog/results.json`,
so a lookup costs nothing and calls no other service. A result describes the whole robot and its
drive team. It does not show that one mechanism caused it.

| Seasons | Source | Fields |
| --- | --- | --- |
| 2010-2020, 2022, 2023 | [Statbotics](https://www.statbotics.io) [CSV export](https://github.com/avgupta456/statbotics-csvs) (MIT) | Record, EPA, EPA percentile |
| 2021 | None. There was no in-person season | None |
| 2024-2026 | [The Blue Alliance](https://www.thebluealliance.com) API | Record, team awards |

- **Record** counts official qualification and playoff matches, not offseason events. It is null
  for 2015, when most matches had no winner.
- **`epa_percentile`** is `1 - rank / teams`, where rank 1 is the highest EPA among all teams that
  season. 0.99 is the top 1%, and 0 is last place.
- **EPA** comes from the export published on 2024-03-01. The Statbotics site may show other values
  if it has recalculated them since.
- **2020** stopped in March, so it only covers teams that had already played.
- `season_coverage(season)` returns the source and these caveats, or why a season is empty.

Rebuild the file with `python -m app.results.snapshot`. Set `TBA_API_KEY`, a free read key from a
Blue Alliance account, to add finished seasons from 2024 on. Without it those seasons stay empty,
with the reason recorded. `catalog/results-spot-checks.json` lists records read from The Blue
Alliance's team pages, and the tests compare the snapshot with them.

## Evaluating retrieval

`evals/queries.json` holds 138 queries: 36 written by hand, 92 generated by Claude from sampled
binder pages in five styles (keyword, question, visual description, component, team-scoped), and
10 off-domain queries that must abstain.

```bash
python -m app.rag.eval run --name my-change
```

This ranks every query against the live index, has Claude grade each pooled page 0-2 from the
rendered PDF page, and writes `evals/runs/my-change.json` with per-query hits, grades, nDCG@10,
recall, hit@1, MRR, abstention rates, latency, and a threshold sweep for `SEARCH_MIN_SCORE`.
Grades are cached in `evals/judgments.jsonl` and shared by every run, so only pages no system has
surfaced before cost a judge call. Rankings made elsewhere can be scored with
`python -m app.rag.eval score --rankings file.json`.

That measures which pages are found. `evals/agent.json` measures what reaches the caller's model: 18
comparisons and 14 specs, with 58 values that are printed in the binders. A value counts only if it
is inside the first N characters of the MCP `search` JSON. It needs the full index, and no model
grades it.

```bash
python -m app.mcp.eval --out evals/runs/my-change.json
```

| Run | First 3,500 characters | First 7,000 | First 21,000 |
| --- | --- | --- | --- |
| `agent-first-500-chars`: the first 500 characters of each page, metadata first | 21.9% | 83.3% | 89.1% |
| `agent-comparison-sides`: page text, credit once per binder, each robot first | 64.1% | 98.4% | 98.4% |

## Tests

```bash
pip install -e '.[dev]'
pytest -q
```

`tests/test_e2e.py` builds a real index from three generated binders and drives the REST API and the
MCP tools end to end. It needs `VOYAGE_API_KEY` and Anthropic credentials and skips without them.
Model outputs are cached under `.pytest_cache/`, so reruns cost almost nothing.

`tests/test_results.py` checks the season results snapshot and the command that writes it. It needs
no keys or network.
