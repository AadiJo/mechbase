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

## Quick start

```bash
cp .env.example .env
# set VOYAGE_API_KEY and ANTHROPIC_API_KEY
docker compose up -d qdrant
docker compose run --rm ingest
docker compose up api
```

Optionally add `data/sources.json` as a filename-to-URL map so results keep each binder's original
URL.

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
| `POST /search` | `query`, `top_k`, and optional `team_numbers`, `years`, `source_ids`, `mechanism_types`, `sort` |
| `GET /sources` | Indexed binders, filterable by `team`, `year`, `source_id` |
| `GET /similar?result_id=` | Pages similar to a result by text, shape, or both |
| `GET /pages/{source_pdf}/{page}` | One page with its summary, text, and image URLs |
| `GET /pages/{source_pdf}/{page}/text` | Page text only |
| `GET /images/...` | Page renders and figures |

## Design records

A design record is one mechanism on one robot, gathered from every binder page that covers it: how
it works, specs, components, lessons, prototypes, and figures. Records have their own index beside
the page index. The API and MCP tools do not use it yet.

```bash
pip install -e '.[ocr]'
python -m app.designs.ingest --data-dir data                        # every binder
python -m app.designs.ingest --data-dir data --source-id 254-2023   # an index of only this one
```

**Ingestion** reuses the page descriptions, then:

1. Claude (`DESIGN_MODEL`) reads all page descriptions of a binder at once and lists its mechanisms
   with their pages. One page can feed several records.
2. For each mechanism, Claude reads the page images and writes the record. Each spec and lesson
   comes with a page number and an exact quote.
3. Code checks every quote and drops what it cannot confirm. The quote must be in the page's PDF
   text (`verified_by: "text_layer"`). If the text is only in the image, a local OCR model that
   never sees the quote must read the same thing, with every number identical (`"ocr"`). The value
   and unit must be in the quote. Sentences, components, and materials with a number that is not on
   the record's pages are dropped too.
4. Records go to a new `<DESIGN_COLLECTION_ALIAS>_<timestamp>` collection and the alias moves to it.
   Each figure has its own vector on the record's point, so a match on one figure returns the
   record.

`RAG_STATE_DIR/records/<source_id>.json` holds each binder's records and everything that was
dropped, with the reason.

**Search** (`app/designs/search.py`) turns clear teams and seasons in the query into filters, fuses
dense, BM25, and figure retrieval, and reranks with `DESIGN_RERANK_MODEL`. A robot's second record
of a mechanism comes after every other robot's best one. Mechanism words in the query only affect
ranking; pass `mechanisms` for an exact filter. Search abstains with a reason when the query names a
team or season that is not indexed, when no matching robot has any mechanism the query names, or
when nothing scores above `DESIGN_SEARCH_MIN_SCORE`.

**Responses** (`app/designs/respond.py`) are what callers receive, as text within a character budget
(about three characters per token):

1. Each design, best first, with a summary and the specs, lessons, prototypes, and figures most
   relevant to the question. Specs and lessons always come with their page and quote.
2. Up to three binder pages that answer something the returned records do not quote, from the same
   teams and seasons, marked as pages and placed by relevance. There are none when search abstains.
3. The rest of each design.

A smaller budget returns the start of what a larger one returns.

```python
from app.designs.respond import DesignResponder
from app.designs.search import DesignSearchRequest
from app.rag.config import get_settings

responder = DesignResponder(get_settings())  # needs both the design and the page index
response = responder.respond(DesignSearchRequest(query="254 elevator 2023"), max_characters=6000)
print(response.text())
responder.get(response.items[0].id)  # the full record
```

## Hosted MCP

The API also serves a stateless Streamable HTTP MCP server at `/mcp`. It accepts Clerk OAuth access
tokens only. It has nine read-only tools:

- `search(...)` searches mechanisms with optional team, year, source, mechanism, sort, and
  result-count controls. Results include page ids, summaries, mechanism tags, score bands,
  coverage, and an abstention reason when no page is relevant enough.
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
- `get_team_context(team_number, year, mechanism_query, top_k)` resolves a team's indexed binders,
  can run a team-filtered search, and returns public FIRST Events and The Blue Alliance pages for
  live performance research. It reports `performance_checked: false`.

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
MCP_ALLOWED_ORIGINS=https://chatgpt.com,https://claude.ai
CLERK_OAUTH_ISSUER_URL=https://clerk.example.com
CLERK_SECRET_KEY=sk_live_...
```

In the same Clerk instance, enable Dynamic client registration and set its default scope to
`openid`. Some MCP clients, including ChatGPT and Claude, omit scopes when they register. The
protected-resource discovery document is served at `/.well-known/oauth-protected-resource/mcp`.

Inspect a running endpoint with `npx @modelcontextprotocol/inspector`: select Streamable HTTP,
enter the `/mcp` URL, and complete the Clerk login flow. In ChatGPT developer mode, refresh the
connection after changing tool names, descriptions, schemas, or UI resources, then start a new
chat.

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

### Page search against design records

`evals/designs/` holds a second, independent set: 76 questions with facts read off the pages of 10
binders. It scores what a caller receives within a token budget, so systems that return different
units can be compared. [Its README](evals/designs/README.md) has the decision rule, the page
baseline, and the held-out policy.

```bash
python -m app.designs.eval run --system pages --name my-change
```

## Tests

```bash
pip install -e '.[dev]'
pytest -q
```

`tests/test_e2e.py` builds real page and design indexes from generated binders and drives the REST
API, the MCP tools, and design search end to end. It needs `VOYAGE_API_KEY` and Anthropic credentials and skips without them.
Model outputs are cached under `.pytest_cache/`, so reruns cost almost nothing.
