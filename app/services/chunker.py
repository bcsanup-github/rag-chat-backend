import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum

from app.services.parser import Page

DEFAULT_CHUNK_SIZE = 800
DEFAULT_OVERLAP = 100

class ChunkingStrategy(StrEnum):
    FIXED_OVERLAP = "fixed_overlap"
    PARAGRAPH_RECURSIVE = "paragraph_recursive"

@dataclass(frozen=True)
class Chunk:
    text: str
    chunk_index: int
    page_number: int

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")

# Coarsest to finest. If a piece is still too big, try the next one.
_SPLITTERS: tuple[Callable[[str], list[str]], ...] = (
    lambda t: t.split("\n\n"),
    lambda t: t.split("\n"),
    lambda t: _SENTENCE_SPLIT.split(t),
)


def chunk_pages(
    pages: Sequence[Page],
    strategy: ChunkingStrategy,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    chunks: list[Chunk] = []
    for page in pages:  # per page, so every chunk has one true page_number
        text = page.text.replace("\r\n", "\n")
        if strategy is ChunkingStrategy.FIXED_OVERLAP:
            pieces = _fixed_overlap(text, chunk_size, overlap)
        else:
            pieces = _pack(_recursive_split(text, chunk_size), chunk_size)
        for piece in pieces:
            chunks.append(Chunk(piece, chunk_index=len(chunks), page_number=page.page_number))
    return chunks


def _fixed_overlap(text: str, size: int, overlap: int) -> list[str]:
    step = size - overlap
    out: list[str] = []
    for start in range(0, len(text), step):
        piece = text[start : start + size].strip()
        if piece:
            out.append(piece)
        if start + size >= len(text):
            break  # avoids a tail chunk fully contained in the previous one
    return out


def _recursive_split(text: str, size: int, level: int = 0) -> list[str]:
    """Pieces each <= size, split at the coarsest separator that works."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]
    if level >= len(_SPLITTERS):  # no separator left: hard cut
        return [text[i : i + size].strip() for i in range(0, len(text), size)]
    pieces: list[str] = []
    for part in _SPLITTERS[level](text):
        pieces.extend(_recursive_split(part, size, level + 1))
    return pieces


def _pack(pieces: list[str], size: int) -> list[str]:
    """Greedily merge adjacent small pieces up to size."""
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current}\n{piece}" if current else piece
        if len(candidate) <= size:
            current = candidate
        else:
            chunks.append(current)  # current is non-empty here: piece alone always fits
            current = piece
    if current:
        chunks.append(current)
    return chunks