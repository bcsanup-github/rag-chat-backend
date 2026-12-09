from functools import lru_cache
from typing import Final

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


EMBEDDING_DIM: Final[int] = 768
EMBEDDING_MODEL: Final[str] = "gemini-embedding-001"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    llm_base_url: str
    llm_api_key: SecretStr
    llm_model: str
    gemini_api_key: SecretStr

    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "documents"
    redis_url: str = "redis://localhost:6379/0"
    database_url: str = "sqlite:///./app.db"

    top_k: int = 5
    chat_history_turns: int = 6
    session_ttl_seconds: int = 3600


@lru_cache
def get_settings() -> Settings:
    return Settings()