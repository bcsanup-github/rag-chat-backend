import math
import time
from functools import lru_cache
from typing import Final, Literal

from google import genai
from google.genai import errors, types

from app.config import EMBEDDING_DIM, EMBEDDING_MODEL, get_settings

TaskType = Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]

_BATCH_SIZE: Final[int] = 100
_MAX_ATTEMPTS: Final[int] = 4


class EmbeddingError(Exception):
    """Provider failed after retries. The router maps this to 502."""


@lru_cache
def _client() -> genai.Client:
    return genai.Client(api_key=get_settings().gemini_api_key.get_secret_value())


def _normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        raise EmbeddingError("Provider returned a zero vector.")
    return [x / norm for x in vec]


def _embed_batch(batch: list[str], task_type: TaskType) -> list[list[float]]:
    config = types.EmbedContentConfig(
        output_dimensionality=EMBEDDING_DIM, task_type=task_type
    )
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        try:
            response = _client().models.embed_content(
                model=EMBEDDING_MODEL, contents=batch, config=config
            )
        except errors.APIError as exc:
            retryable = exc.code == 429 or exc.code >= 500
            if retryable and attempt < _MAX_ATTEMPTS:
                time.sleep(2**attempt)  # 2s, 4s, 8s
                continue
            raise EmbeddingError(f"Embedding request failed (HTTP {exc.code}).") from exc

        embeddings = response.embeddings or []
        if len(embeddings) != len(batch):
            raise EmbeddingError("Provider returned the wrong number of embeddings.")
        vectors: list[list[float]] = []
        for emb in embeddings:
            values = list(emb.values or [])
            if len(values) != EMBEDDING_DIM:
                raise EmbeddingError(f"Expected {EMBEDDING_DIM} dims, got {len(values)}.")
            vectors.append(_normalize(values))
        return vectors
    raise EmbeddingError("Embedding retries exhausted.")


def embed_texts(
    texts: list[str], task_type: TaskType = "RETRIEVAL_DOCUMENT"
) -> list[list[float]]:
    """The ONLY embedding entry point. Always EMBEDDING_DIM (768) dims, unit length."""
    if any(not t.strip() for t in texts):
        raise ValueError("Cannot embed empty text.")
    vectors: list[list[float]] = []
    for i in range(0, len(texts), _BATCH_SIZE):
        vectors.extend(_embed_batch(texts[i : i + _BATCH_SIZE], task_type))
    return vectors