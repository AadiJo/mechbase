"""Check that a quote is on its page, in code. The model that wrote the quote is never asked.

There are two checks, and `Evidence.verified_by` records which one passed:

- `text_layer`: the quote's tokens appear in the PDF's own text, in order and unbroken. Only
  whitespace, case, punctuation, and unicode spellings (`½`, `″`, `×`) may differ.
- `ocr`: for text that exists only in the page image. A local OCR model, which never sees the
  quote, reads the page. The quote must match one block of what it read: every number exactly and
  in order, letters closely, because OCR drops the odd character. Two independent readers agreeing
  on a wrong digit is unlikely. When they disagree the quote is dropped.
"""

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import cached_property
from pathlib import Path

from pydantic import BaseModel

from app.designs.models import Verification
from app.rag.cache import DiskCache, cache_key, file_digest

OCR_VERSION = "rapidocr-3"
# Lines the OCR model itself is unsure of are noise from CAD textures more often than text.
OCR_MIN_CONFIDENCE = 0.8
OCR_MIN_SIMILARITY = 0.85
OCR_THREADS = 4

# A number keeps its decimals, fraction, or ratio. "15:1" and "1 1/2" are one token each, so "5:1"
# and "1/2" cannot match inside them.
TOKEN = re.compile(r"\d+[ -]\d+/\d+|\d+(?:[.:/]\d+)*|[^\W\d_]+|[\"'~<>≤≥±°%]")
NUMBER = re.compile(r"\d")
SYMBOLS = str.maketrans(
    {
        "″": '"',
        "”": '"',
        "“": '"',
        "‟": '"',
        "′": "'",
        "’": "'",
        "‘": "'",
        "⁄": "/",
        "∕": "/",
        "∼": "~",
        "≈": "~",
        "˜": "~",
        "º": "°",
        "˚": "°",
        "∶": ":",
        "：": ":",
        "×": " x ",
        "\u00ad": "",
        "\u200b": "",
    }
)
VULGAR_FRACTION = re.compile(r"[¼-¾⅐-⅞]")
UNIT_NAMES = {
    '"': "in",
    "inch": "in",
    "inches": "in",
    "'": "ft",
    "foot": "ft",
    "feet": "ft",
    "second": "s",
    "seconds": "s",
    "sec": "s",
    "secs": "s",
    "degree": "°",
    "degrees": "°",
    "deg": "°",
    "pound": "lb",
    "pounds": "lb",
    "lbs": "lb",
    "amp": "a",
    "amps": "a",
    "percent": "%",
    "teeth": "t",
    "tooth": "t",
}
NUMBER_WORDS = {
    word: str(value)
    for value, word in enumerate(
        [
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
        ],
        start=1,
    )
} | {"single": "1", "dual": "2", "double": "2", "triple": "3", "quad": "4"}


class OcrLine(BaseModel):
    text: str
    score: float
    left: float
    right: float
    top: float
    bottom: float


class OcrReading(BaseModel):
    lines: list[OcrLine]


def tokenize(text: str) -> list[str]:
    """Tokens that survive the harmless differences between a page and a quote of it."""
    text = VULGAR_FRACTION.sub(lambda match: f" {match.group()}", text)
    text = unicodedata.normalize("NFKC", text.translate(SYMBOLS)).translate(SYMBOLS).casefold()
    text = text.replace("''", '"')
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)  # 8,000
    text = re.sub(r"(?<=\d)\s*([:/])\s*(?=\d)", r"\1", text)  # 5 : 1
    text = re.sub(r"(?<![\d.])\.(?=\d)", "0.", text)  # .09
    return [
        token.replace("-", " ") if NUMBER.match(token) else token for token in TOKEN.findall(text)
    ]


def numbers(text: str) -> list[str]:
    return [token for token in tokenize(text) if NUMBER.match(token)]


def value_in_quote(value: str, unit: str | None, quote: str) -> bool:
    """Whether the quote itself states the value and unit, so neither came from elsewhere."""
    stated = set()
    for token in tokenize(quote):
        stated |= {token, UNIT_NAMES.get(token, token), NUMBER_WORDS.get(token, token)}
    wanted = [UNIT_NAMES.get(token, token) for token in tokenize(f"{value} {unit or ''}")]
    return bool(tokenize(value)) and all(token in stated for token in wanted)


@dataclass(frozen=True)
class PageEvidence:
    """Everything code can read on one page."""

    text: str
    ocr: OcrReading

    @cached_property
    def _text_tokens(self) -> list[str]:
        return tokenize(self.text)

    @cached_property
    def _ocr_blocks(self) -> list[list[str]]:
        return [_ocr_tokens(block) for block in _blocks(self.ocr.lines)]

    @cached_property
    def numbers(self) -> set[str]:
        """Every number the page states, for checking prose, which rephrases more than a quote may:
        "10:125T" supports "a 125T gear", and "two motors" supports "2 motors"."""
        found: set[str] = set()
        for tokens in [self._text_tokens, *self._ocr_blocks]:
            for token in tokens:
                if NUMBER.match(token):
                    found |= {token, *token.split(":")}
                elif token in NUMBER_WORDS:
                    found.add(NUMBER_WORDS[token])
        return found

    def verify(self, quote: str) -> Verification | None:
        wanted = tokenize(quote)
        if not wanted:
            return None
        if _contains(self._text_tokens, wanted):
            return "text_layer"
        wanted = _ocr_tokens(quote)
        if wanted and any(_contains_closely(block, wanted) for block in self._ocr_blocks):
            return "ocr"
        return None


class PageReader:
    """Reads page images with OCR. Cached by image content, so a rebuild reads nothing twice."""

    def __init__(self, state_dir: Path) -> None:
        self.cache = DiskCache(state_dir, "ocr")
        self._engine = None

    def read(self, image: Path) -> OcrReading:
        key = cache_key(OCR_VERSION, file_digest(image))
        cached = self.cache.get_model(key, OcrReading)
        if cached is not None:
            return cached
        if self._engine is None:
            # Imported here so that serving search does not need the OCR packages.
            from rapidocr import RapidOCR

            self._engine = RapidOCR(
                params={
                    "Global.log_level": "error",
                    "EngineConfig.onnxruntime.intra_op_num_threads": OCR_THREADS,
                }
            )
        output = self._engine(str(image))
        lines = []
        if output.boxes is not None:
            for box, text, score in zip(output.boxes, output.txts, output.scores, strict=True):
                xs, ys = [float(point[0]) for point in box], [float(point[1]) for point in box]
                lines.append(
                    OcrLine(
                        text=text,
                        score=float(score),
                        left=min(xs),
                        right=max(xs),
                        top=min(ys),
                        bottom=max(ys),
                    )
                )
        reading = OcrReading(lines=lines)
        self.cache.put(key, reading)
        return reading


def _ocr_tokens(text: str) -> list[str]:
    """OCR often loses inch and foot marks, so they are not compared. Numbers always are."""
    return [token for token in tokenize(text) if token not in {'"', "'"}]


def _blocks(lines: list[OcrLine]) -> list[str]:
    """Join OCR lines that sit directly under each other, so a wrapped sentence reads as one
    text and a neighbouring column or label stays out of it."""
    blocks: list[list[OcrLine]] = []
    for line in sorted(lines, key=lambda item: (item.top, item.left)):
        if line.score < OCR_MIN_CONFIDENCE:
            continue
        height = line.bottom - line.top
        for block in blocks:
            last = block[-1]
            overlap = min(last.right, line.right) - max(last.left, line.left)
            if overlap > 0 and -0.5 * height < line.top - last.bottom < height:
                block.append(line)
                break
        else:
            blocks.append([line])
    return [" ".join(line.text for line in block) for block in blocks]


def _contains(tokens: list[str], wanted: list[str]) -> bool:
    size = len(wanted)
    return any(tokens[start : start + size] == wanted for start in range(len(tokens) - size + 1))


def _contains_closely(tokens: list[str], wanted: list[str]) -> bool:
    wanted_numbers = [token for token in wanted if NUMBER.match(token)]
    wanted_text = "".join(wanted)
    for size in range(max(1, len(wanted) - 2), len(wanted) + 3):
        for start in range(len(tokens) - size + 1):
            window = tokens[start : start + size]
            if [token for token in window if NUMBER.match(token)] != wanted_numbers:
                continue
            matcher = SequenceMatcher(None, "".join(window), wanted_text, autojunk=False)
            if (
                matcher.quick_ratio() >= OCR_MIN_SIMILARITY
                and matcher.ratio() >= OCR_MIN_SIMILARITY
            ):
                return True
    return False
