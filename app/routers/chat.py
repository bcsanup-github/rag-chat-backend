import logging
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.db import get_db
from app.services import booking, memory, rag
from app.services.embeddings import EmbeddingError
from app.services.llm import LLMError

logger = logging.getLogger(__name__)
router = APIRouter(tags=["chat"])


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    message: str = Field(min_length=1, max_length=2000)


class SourceOut(BaseModel):
    ref: int
    document_id: str
    page_number: int
    chunk_index: int
    score: float


class ChatResponse(BaseModel):
    reply: str
    intent: Literal["rag", "booking"]
    sources: list[SourceOut] = []
    booking_id: str | None = None


@router.post("/chat", response_model=ChatResponse)
def chat(
    req: ChatRequest, db: Annotated[Session, Depends(get_db)]
) -> ChatResponse:
    message = req.message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="Message is empty.")

    history = memory.load_history(req.session_id)
    try:
        extraction = booking.extract_booking(message, history)
        if extraction.wants_booking:
            outcome = booking.handle_booking(db, extraction)
            response = ChatResponse(
                reply=outcome.reply, intent="booking", booking_id=outcome.booking_id
            )
        else:
            result = rag.answer_question(message, history)
            response = ChatResponse(
                reply=result.answer,
                intent="rag",
                sources=[SourceOut(**vars(s)) for s in result.sources],
            )
    except (LLMError, EmbeddingError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Chat failed")
        raise HTTPException(status_code=502, detail="Backend service failed.") from exc

    # Only the user's text and the final reply go to Redis, 
    memory.append_turn(req.session_id, message, response.reply)
    return response