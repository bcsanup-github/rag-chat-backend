from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.db import init_db
from app.routers import chat, health, ingest


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    init_db()
    yield


app = FastAPI(title="Palm Mind RAG Backend", lifespan=lifespan)
app.include_router(health.router)
app.include_router(ingest.router)
app.include_router(chat.router)