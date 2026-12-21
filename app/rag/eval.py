"""Retrieval eval: pooled LLM relevance judgments plus ranking metrics.

Usage:
    python -m app.rag.eval run --name hybrid-rerank       # rank with the live index, judge, score
    python -m app.rag.eval score --rankings old.json      # judge and score rankings made elsewhere

Every run writes evals/runs/<name>.json with per-query hits, grades, and metrics so two runs can be
compared page by page. Relevance comes from Claude looking at the rendered PDF page, never from
any index, so judgments are shared fairly by every system. New (query, page) pairs that a system
surfaces are judged on demand and appended to evals/judgments.jsonl.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import anthropic
import pymupdf
from pydantic import BaseModel, Field

EVAL_DIR = Path(__file__).resolve().parents[2] / "evals"
QUERIES_FILE = EVAL_DIR / "queries.json"
JUDGMENTS_FILE = EVAL_DIR / "judgments.jsonl"
RUNS_DIR = EVAL_DIR / "runs"
JUDGE_MODEL = "claude-opus-5-5"
JUDGE_BATCH = 6
POOL_DEPTH = 20


class EvalQuery(BaseModel):
    id: str
    query: str
    kind: Literal["positive", "negative"]
    origin: str
    style: str
    seeds: list[dict] = Field(default_factory=list)


class Hit(BaseModel):
    source_id: str
    page: int
    score: float
    # The score a system compares with its abstention threshold.
    abstain_score: float


class QueryRanking(BaseModel):
    hits: list[Hit]
    latency_ms: float


class Rankings(BaseModel):
    """Unthresholded top-N pages per query, plus the threshold the system would apply."""

    system: str
    threshold: float
    results: dict[str, QueryRanking]


class PageGrade(BaseModel):
    candidate: int
    grade: Literal[0, 1, 2]


class GradeBatch(BaseModel):
    grades: list[PageGrade]


JUDGE_PROMPT = """You grade search results for an FRC (FIRST Robotics Competition) technical \
binder search engine. A student typed this query:

<query>{query}</query>

Below are {count} candidate binder pages, each labeled "Candidate N" with its team, season, and \
page text, followed by the page image. Grade every candidate:

2 = the page directly shows or explains what the query asks for.
1 = partially useful: a closely related mechanism, a brief mention, or useful supporting context.
0 = not useful for this query.

If the query names a team number or season, a page from a different team or season gets 0. \
Judge the page itself, not the rest of the binder."""


def load_queries() -> list[EvalQuery]:
    return [EvalQuery.model_validate(item) for item in json.loads(QUERIES_FILE.read_text())]


class Judge:
    """Grades (query, page) pairs once and caches them in evals/judgments.jsonl."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.client = anthropic.Anthropic()
        self.lock = threading.Lock()
        self.grades: dict[tuple[str, str, int], int] = {}
        if JUDGMENTS_FILE.exists():
            for line in JUDGMENTS_FILE.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.grades[(row["query"], row["source_id"], row["page"])] = row["grade"]

    def grade(self, query: str, source_id: str, page: int) -> int | None:
        return self.grades.get((query, source_id, page))

    def judge_missing(self, pairs: list[tuple[str, str, int]]) -> None:
        missing = sorted({pair for pair in pairs if pair not in self.grades})
        by_query: dict[str, list[tuple[str, int]]] = {}
        for query, source_id, page in missing:
            by_query.setdefault(query, []).append((source_id, page))
        batches = [
            (query, pages[start : start + JUDGE_BATCH])
            for query, pages in by_query.items()
            for start in range(0, len(pages), JUDGE_BATCH)
        ]
        if not batches:
            return
        print(f"judging {len(missing)} pages in {len(batches)} calls", file=sys.stderr)
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda batch: self._judge_batch(*batch), batches))

    def _judge_batch(self, query: str, pages: list[tuple[str, int]]) -> None:
        content: list[dict] = [
            {"type": "text", "text": JUDGE_PROMPT.format(query=query, count=len(pages))}
        ]
        for number, (source_id, page) in enumerate(pages, start=1):
            image, text = self._render(source_id, page)
            team, year = source_id.split("-")[0], source_id.split("-")[-1]
            content.append(
                {
                    "type": "text",
                    "text": (
                        f"Candidate {number}: team {team}, season {year}, page {page}.\n"
                        f"Page text:\n{text[:1500] or '[none]'}"
                    ),
                }
            )
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": base64.b64encode(image).decode(),
                    },
                }
            )
        response = self.client.messages.parse(
            model=JUDGE_MODEL,
            max_tokens=8000,
            messages=[{"role": "user", "content": content}],
            output_format=GradeBatch,
        )
        parsed = response.parsed_output
        if parsed is None:
            raise RuntimeError(f"Judge returned no grades for {query!r}.")
        grades = {item.candidate: item.grade for item in parsed.grades}
        rows = []
        for number, (source_id, page) in enumerate(pages, start=1):
            if number not in grades:
                raise RuntimeError(f"Judge skipped candidate {number} for {query!r}.")
            rows.append(
                {"query": query, "source_id": source_id, "page": page, "grade": grades[number]}
            )
        with self.lock, JUDGMENTS_FILE.open("a") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
                self.grades[(query, row["source_id"], row["page"])] = row["grade"]

    def _render(self, source_id: str, page: int) -> tuple[bytes, str]:
        with pymupdf.open(self.data_dir / f"{source_id}.pdf") as pdf:
            pdf_page = pdf[page - 1]
            pixmap = pdf_page.get_pixmap(dpi=90)
            return pixmap.tobytes("jpeg", jpg_quality=80), pdf_page.get_text().strip()


def dcg(gains: list[int]) -> float:
    return sum((2**gain - 1) / math.log2(rank + 2) for rank, gain in enumerate(gains))


def score_rankings(rankings: Rankings, queries: list[EvalQuery], judge: Judge) -> dict:
    """Judge every pooled page, then compute per-query and aggregate metrics."""
    by_id = {query.id: query for query in queries}
    judge.judge_missing(
        [
            (by_id[query_id].query, hit.source_id, hit.page)
            for query_id, ranking in rankings.results.items()
            if by_id[query_id].kind == "positive"
            for hit in ranking.hits[:POOL_DEPTH]
        ]
    )
    known_relevant: dict[str, dict[tuple[str, int], int]] = {}
    for (query_text, source_id, page), grade in judge.grades.items():
        if grade > 0:
            known_relevant.setdefault(query_text, {})[(source_id, page)] = grade

    per_query = []
    for query in queries:
        ranking = rankings.results.get(query.id)
        if ranking is None:
            continue
        hits = ranking.hits[:POOL_DEPTH]
        returned = [hit for hit in hits if hit.abstain_score >= rankings.threshold]
        grades = [judge.grade(query.query, hit.source_id, hit.page) or 0 for hit in hits]
        row = {
            "id": query.id,
            "query": query.query,
            "kind": query.kind,
            "style": query.style,
            "latency_ms": round(ranking.latency_ms, 1),
            "abstained": not returned,
            "hits": [
                {**hit.model_dump(), "grade": grade}
                for hit, grade in zip(hits, grades, strict=True)
            ],
        }
        if query.kind == "positive":
            relevant = known_relevant.get(query.query, {})
            ideal = dcg(sorted(relevant.values(), reverse=True)[:10])
            first_perfect = next((rank for rank, grade in enumerate(grades) if grade == 2), None)
            row.update(
                ndcg_10=dcg(grades[:10]) / ideal if ideal else 0.0,
                recall_10=_recall(hits[:10], relevant),
                recall_20=_recall(hits[:20], relevant),
                hit_1=bool(grades and grades[0] == 2),
                hit_5=2 in grades[:5],
                mrr=1 / (first_perfect + 1) if first_perfect is not None else 0.0,
                known_relevant=len(relevant),
            )
        per_query.append(row)

    positives = [row for row in per_query if row["kind"] == "positive"]
    negatives = [row for row in per_query if row["kind"] == "negative"]
    latencies = [row["latency_ms"] for row in per_query]
    summary = {
        "system": rankings.system,
        "threshold": rankings.threshold,
        "positives": len(positives),
        "negatives": len(negatives),
        **{
            metric: round(statistics.mean(row[metric] for row in positives), 4)
            for metric in ("ndcg_10", "recall_10", "recall_20", "hit_1", "hit_5", "mrr")
        },
        "false_abstain_rate": round(statistics.mean(row["abstained"] for row in positives), 4),
        "negative_abstain_rate": round(statistics.mean(row["abstained"] for row in negatives), 4)
        if negatives
        else None,
        "latency_p50_ms": round(statistics.median(latencies), 1),
        "latency_p95_ms": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 1),
        "by_style": {
            style: round(
                statistics.mean(row["ndcg_10"] for row in positives if row["style"] == style), 4
            )
            for style in sorted({row["style"] for row in positives})
        },
        "threshold_sweep": _threshold_sweep(per_query),
    }
    return {"summary": summary, "queries": per_query}


def _recall(hits: list[Hit], relevant: dict[tuple[str, int], int]) -> float:
    if not relevant:
        return 0.0
    return len({(hit.source_id, hit.page) for hit in hits} & set(relevant)) / len(relevant)


def _threshold_sweep(per_query: list[dict]) -> list[dict]:
    """How each abstention threshold trades negative rejection against positive coverage."""
    scores = sorted({hit["abstain_score"] for row in per_query for hit in row["hits"][:1]})
    if not scores:
        return []
    low, high = scores[0], scores[-1]
    sweep = []
    for step in range(11):
        threshold = low + (high - low) * step / 10
        positives = [row for row in per_query if row["kind"] == "positive"]
        negatives = [row for row in per_query if row["kind"] == "negative"]
        kept_relevant = [
            any(hit["grade"] > 0 and hit["abstain_score"] >= threshold for hit in row["hits"][:10])
            for row in positives
        ]
        rejected = [
            all(hit["abstain_score"] < threshold for hit in row["hits"]) for row in negatives
        ]
        sweep.append(
            {
                "threshold": round(threshold, 4),
                "positives_with_relevant_kept": round(statistics.mean(kept_relevant), 4),
                "negatives_abstained": round(statistics.mean(rejected), 4) if rejected else None,
            }
        )
    return sweep


def rank_with_index(queries: list[EvalQuery], name: str) -> Rankings:
    """Rank every query with the live index, unthresholded, so abstention can be swept."""
    from app.rag.config import get_settings
    from app.rag.models import SearchRequest
    from app.rag.retrieval import Retriever

    settings = get_settings()
    retriever = Retriever(settings)
    results = {}
    for query in queries:
        started = time.perf_counter()
        scored = retriever.rank(SearchRequest(query=query.query, top_k=POOL_DEPTH))
        latency = (time.perf_counter() - started) * 1000
        results[query.id] = QueryRanking(
            hits=[
                Hit(
                    source_id=item.page.source_id,
                    page=item.page.page,
                    score=item.score,
                    abstain_score=item.score,
                )
                for item in scored
            ],
            latency_ms=latency,
        )
    return Rankings(system=name, threshold=settings.search_min_score, results=results)


def write_run(name: str, report: dict) -> Path:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = RUNS_DIR / f"{name}.json"
    path.write_text(json.dumps(report, indent=1) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Rank with the live index, then judge and score.")
    run.add_argument("--name", required=True)
    score = sub.add_parser("score", help="Judge and score a rankings JSON file.")
    score.add_argument("--rankings", required=True, type=Path)
    for command in (run, score):
        command.add_argument("--data-dir", type=Path, default=None)
    args = parser.parse_args()

    from app.rag.config import get_settings

    data_dir = args.data_dir or get_settings().data_dir
    queries = load_queries()
    if args.command == "run":
        rankings = rank_with_index(queries, args.name)
    else:
        rankings = Rankings.model_validate_json(args.rankings.read_text())
    report = score_rankings(rankings, queries, Judge(data_dir))
    path = write_run(rankings.system, report)
    print(
        json.dumps({k: v for k, v in report["summary"].items() if k != "threshold_sweep"}, indent=1)
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
