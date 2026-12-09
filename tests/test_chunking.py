import pytest

from app.services.chunker import ChunkingStrategy, chunk_pages
from app.services.parser import (
    EmptyDocumentError,
    Page,
    UnsupportedFileTypeError,
    parse_document,
)


def test_fixed_overlap_repeats_boundary() -> None:
    chunks = chunk_pages([Page(1, "abcdefghij" * 200)], ChunkingStrategy.FIXED_OVERLAP, 800, 100)
    assert len(chunks) == 3
    assert chunks[0].text[-100:] == chunks[1].text[:100]


def test_strategies_split_differently() -> None:
    text = "\n\n".join(["a" * 300, "b" * 300, "c" * 300])
    page = [Page(1, text)]
    fixed = chunk_pages(page, ChunkingStrategy.FIXED_OVERLAP, 700, 100)
    recursive = chunk_pages(page, ChunkingStrategy.PARAGRAPH_RECURSIVE, 700, 100)
    assert [c.text for c in fixed] != [c.text for c in recursive]
    assert recursive[-1].text == "c" * 300  


def test_recursive_never_exceeds_size() -> None:
    chunks = chunk_pages([Page(1, "x" * 2500)], ChunkingStrategy.PARAGRAPH_RECURSIVE, 800, 100)
    assert all(len(c.text) <= 800 for c in chunks)


def test_crlf_paragraphs_are_split() -> None:
    text = "a" * 300 + "\r\n\r\n" + "b" * 300
    chunks = chunk_pages([Page(1, text)], ChunkingStrategy.PARAGRAPH_RECURSIVE, 400, 50)
    assert [c.text for c in chunks] == ["a" * 300, "b" * 300]


def test_page_numbers_and_global_index() -> None:
    pages = [Page(2, "first page text"), Page(5, "later page text")]
    chunks = chunk_pages(pages, ChunkingStrategy.PARAGRAPH_RECURSIVE)
    assert [(c.chunk_index, c.page_number) for c in chunks] == [(0, 2), (1, 5)]


def test_overlap_must_be_smaller_than_size() -> None:
    with pytest.raises(ValueError):
        chunk_pages([Page(1, "text")], ChunkingStrategy.FIXED_OVERLAP, 100, 100)


def test_parser_rejects_bad_input() -> None:
    with pytest.raises(UnsupportedFileTypeError):
        parse_document("notes.docx", b"hello")
    with pytest.raises(EmptyDocumentError):
        parse_document("empty.txt", b"   \n  ")
    assert parse_document("ok.txt", b"hello")[0].page_number == 1