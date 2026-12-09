import uuid

import pytest

from app.config import EMBEDDING_DIM
from app.services.chunker import Chunk
from app.services.embeddings import _normalize, embed_texts
from app.services.vector_store import (
    delete_document,
    ensure_collection,
    search,
    upsert_chunks,
)


def test_normalize_gives_unit_length() -> None:
    assert _normalize([3.0, 4.0]) == pytest.approx([0.6, 0.8])


def test_empty_text_and_wrong_dim_are_rejected() -> None:
    with pytest.raises(ValueError):
        embed_texts(["   "])
    with pytest.raises(ValueError):
        search([0.1] * 3072, top_k=5)


def test_live_roundtrip() -> None:
    """Needs Qdrant running and a valid GEMINI_API_KEY."""
    ensure_collection()
    doc_id = str(uuid.uuid4())
    chunks = [
        Chunk("Qdrant stores vectors and their payloads.", 0, 1),
        Chunk("Bananas are a yellow tropical fruit.", 1, 2),
    ]
    vectors = embed_texts([c.text for c in chunks])
    assert all(len(v) == EMBEDDING_DIM for v in vectors)
    try:
        upsert_chunks(doc_id, chunks, vectors)
        query = embed_texts(["What does Qdrant store?"], task_type="RETRIEVAL_QUERY")[0]
        mine = [h for h in search(query, top_k=5) if h.document_id == doc_id]
        assert mine and mine[0].chunk_index == 0 and mine[0].page_number == 1
    finally:
        delete_document(doc_id)