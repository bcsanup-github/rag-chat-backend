import logging
from pathlib import PurePath
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.db import Document, get_db, new_id
from app.services import vector_store
from app.services.chunker import ChunkingStrategy, chunk_pages
from app.services.embeddings import EmbeddingError, embed_texts
from app.services.parser import (
    EmptyDocumentError,
    ParseError,
    UnsupportedFileTypeError,
    parse_document,
)

logger = logging.getLogger(__name__)
router = APIRouter(tags=["ingest"])

MAX_UPLOAD_BYTES = 10 * 1024 * 1024


class IngestResponse(BaseModel):
    document_id: str
    filename: str
    chunking_strategy: ChunkingStrategy
    chunk_count: int


@router.post("/ingest", response_model=IngestResponse, status_code=201)
def ingest(
    file: Annotated[UploadFile, File()],
    db: Annotated[Session, Depends(get_db)],
    chunking_strategy: Annotated[ChunkingStrategy, Form()] = ChunkingStrategy.PARAGRAPH_RECURSIVE,
) -> IngestResponse:
    filename = PurePath(file.filename or "").name
    if not filename:
        raise HTTPException(status_code=400, detail="Missing filename.")

    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 10 MB limit.")

    try:
        pages = parse_document(filename, data)
    except UnsupportedFileTypeError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except (EmptyDocumentError, ParseError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    chunks = chunk_pages(pages, chunking_strategy)
    if not chunks:
        raise HTTPException(status_code=422, detail="Document produced no chunks.")

    document_id = new_id()
    try:
        vector_store.ensure_collection()
        vectors = embed_texts([c.text for c in chunks], task_type="RETRIEVAL_DOCUMENT")
        vector_store.upsert_chunks(document_id, chunks, vectors)
        db.add(
            Document(
                id=document_id,
                filename=filename,
                chunking_strategy=chunking_strategy.value,
                chunk_count=len(chunks),
            )
        )
        db.commit()
    except EmbeddingError as exc:
        _rollback(db, document_id)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Ingest failed for %s", filename)
        _rollback(db, document_id)
        raise HTTPException(status_code=502, detail="Storage backend failed.") from exc

    return IngestResponse(
        document_id=document_id,
        filename=filename,
        chunking_strategy=chunking_strategy,
        chunk_count=len(chunks),
    )


def _rollback(db: Session, document_id: str) -> None:
    db.rollback()
    try:
        vector_store.delete_document(document_id)
    except Exception:
        logger.exception("Rollback of vectors failed for %s", document_id)