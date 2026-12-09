import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Final

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from app.config import EMBEDDING_DIM, get_settings
from app.services.chunker import Chunk

_UPSERT_BATCH: Final[int] = 100
_ID_NAMESPACE: Final[uuid.UUID] = uuid.UUID("6f1c2a54-0d7e-4a3b-9a55-3b1f6c2e8d10")


class VectorStoreError(Exception):
    pass


@dataclass(frozen=True)
class Hit:
    text: str
    document_id: str
    chunk_index: int
    page_number: int
    score: float


@lru_cache
def _client() -> QdrantClient:
    return QdrantClient(url=get_settings().qdrant_url, timeout=10)


def ensure_collection() -> None:
    client = _client()
    name = get_settings().qdrant_collection
    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )
        client.create_payload_index(
            collection_name=name,
            field_name="document_id",
            field_schema=PayloadSchemaType.KEYWORD,
        )
        return
    vectors = client.get_collection(name).config.params.vectors
    size = vectors.size if isinstance(vectors, VectorParams) else None
    if size != EMBEDDING_DIM:
        raise VectorStoreError(
            f"Collection '{name}' has vector size {size}, expected {EMBEDDING_DIM}. "
            "Delete it or change QDRANT_COLLECTION."
        )


def upsert_chunks(
    document_id: str, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]
) -> None:
    if len(chunks) != len(vectors):
        raise ValueError("chunks and vectors must have the same length")
    points = [
        PointStruct(
            id=str(uuid.uuid5(_ID_NAMESPACE, f"{document_id}:{c.chunk_index}")),
            vector=list(v),
            payload={
                "text": c.text,
                "document_id": document_id,
                "chunk_index": c.chunk_index,
                "page_number": c.page_number,
            },
        )
        for c, v in zip(chunks, vectors, strict=True)
    ]
    name = get_settings().qdrant_collection
    for i in range(0, len(points), _UPSERT_BATCH):
        _client().upsert(collection_name=name, points=points[i : i + _UPSERT_BATCH], wait=True)


def search(vector: Sequence[float], top_k: int) -> list[Hit]:
    if len(vector) != EMBEDDING_DIM:
        raise ValueError(f"Query vector has {len(vector)} dims, expected {EMBEDDING_DIM}.")
    result = _client().query_points(
        collection_name=get_settings().qdrant_collection,
        query=list(vector),
        limit=top_k,
        with_payload=True,
    )
    hits: list[Hit] = []
    for p in result.points:
        payload = p.payload or {}
        hits.append(
            Hit(
                text=str(payload["text"]),
                document_id=str(payload["document_id"]),
                chunk_index=int(payload["chunk_index"]),
                page_number=int(payload["page_number"]),
                score=p.score,
            )
        )
    return hits


def delete_document(document_id: str) -> None:
    """Used to roll back a half-finished ingest."""
    _client().delete(
        collection_name=get_settings().qdrant_collection,
        points_selector=FilterSelector(
            filter=Filter(
                must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]
            )
        ),
        wait=True,
    )