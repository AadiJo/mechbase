"""Score what an agent receives from the MCP `search` tool, not only which pages were found.

    python -m app.mcp.eval                       # evals/agent.json
    python -m app.mcp.eval --out runs/new.json   # keep the per-question results

Each question lists values printed in the binders. A value counts when a result from its binder
carries it inside the first N characters of the tool's JSON, which is what a model reads. Needs the
full index and VOYAGE_API_KEY. No model grades anything, so runs are repeatable.
"""

import argparse
import re
import statistics
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel, TypeAdapter

from app.mcp.results import SearchOutput, search_output
from app.rag.config import get_settings
from app.rag.models import SearchRequest
from app.rag.retrieval import Retriever

QUESTIONS = Path(__file__).resolve().parents[2] / "evals" / "agent.json"
# About 1,000, 2,000 and 6,000 tokens of this JSON.
BUDGETS = (3500, 7000, 21000)


class Fact(BaseModel):
    source_id: str
    page: int
    # One literal from every group must appear.
    match: list[list[str]]


class Question(BaseModel):
    id: str
    type: str
    question: str
    facts: list[Fact]


class Score(BaseModel):
    id: str
    type: str
    # Share of the facts delivered within each budget.
    found: dict[int, float]
    # 1 when every binder the question needs is among the first results, one result per binder.
    sides_first: float
    characters: int


def fold(text: str) -> str:
    """Fold the ways binders write one measurement, so `2.25: 1` equals `2.25:1`."""
    text = unicodedata.normalize("NFKC", text).lower().replace("×", "x")
    text = re.sub(r"[\"'“”‘’″′]", "", text)
    text = re.sub(r"(?<=\d)\s*:\s*(?=\d)", ":", text)
    text = re.sub(r"(?<=\d)\s*x\s*(?=\d)", "x", text)
    return re.sub(r"\s+", " ", text)


def contains(text: str, literal: str) -> bool:
    """Whole values only: `5:1` is not in `15:1` or `5:12`."""
    pattern = rf"(?<![\d.:]){re.escape(fold(literal))}(?![\d:]|\.\d)"
    return re.search(pattern, fold(text)) is not None


def item_text(item: BaseModel) -> str:
    """Every string the item carries, except ids and links."""

    def strings(value: object) -> list[str]:
        if isinstance(value, str):
            return [] if value.startswith("http") else [value]
        if isinstance(value, dict):
            return [text for part in value.values() for text in strings(part)]
        if isinstance(value, list):
            return [text for part in value for text in strings(part)]
        return []

    skipped = {"id", "url", "source_id", "source_version", "source_pdf", "credit"}
    return "\n".join(strings(item.model_dump(mode="json", exclude=skipped)))


def score(question: Question, output: SearchOutput) -> Score:
    payload = output.model_dump_json()
    used = payload.index('"results":[')
    delivered = []
    for item in output.results:
        used += len(item.model_dump_json()) + 1
        delivered.append((used, item.source_id, item_text(item)))

    def has(fact: Fact, budget: int) -> bool:
        return any(
            end <= budget
            and source_id == fact.source_id
            and all(any(contains(text, literal) for literal in group) for group in fact.match)
            for end, source_id, text in delivered
        )

    needed = {fact.source_id for fact in question.facts}
    first = {source_id for _, source_id, _ in delivered[: len(needed)]}
    return Score(
        id=question.id,
        type=question.type,
        found={
            budget: statistics.mean(has(fact, budget) for fact in question.facts)
            for budget in BUDGETS
        },
        sides_first=float(needed <= first),
        characters=len(payload),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    settings = get_settings()
    retriever = Retriever(settings)
    retriever.binders()
    questions = TypeAdapter(list[Question]).validate_json(args.questions.read_bytes())

    def run(question: Question) -> Score:
        request = SearchRequest(query=question.question, top_k=settings.mcp_search_top_k)
        output = search_output(retriever.search(request), str(settings.mcp_public_base_url))
        return score(question, output)

    with ThreadPoolExecutor(4) as pool:
        scores = list(pool.map(run, questions))
    by_type: dict[str, list[Score]] = defaultdict(list)
    for item in scores:
        by_type[item.type].append(item)
        by_type["all"].append(item)
    header = "".join(f"{f'{budget} ch':>10}" for budget in BUDGETS)
    print(f"{'':12}{'n':>4}{header}{'sides 1st':>11}{'mean size':>11}")
    for name, items in by_type.items():
        found = "".join(
            f"{statistics.mean(item.found[budget] for item in items):10.1%}" for budget in BUDGETS
        )
        sides = statistics.mean(item.sides_first for item in items)
        size = statistics.mean(item.characters for item in items)
        print(f"{name:12}{len(items):4}{found}{sides:11.1%}{size:11.0f}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(TypeAdapter(list[Score]).dump_json(scores, indent=2) + b"\n")


if __name__ == "__main__":
    main()
