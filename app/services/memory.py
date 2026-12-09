import json
import logging
from functools import lru_cache
from typing import Literal, TypedDict

import redis

from app.config import get_settings

logger = logging.getLogger(__name__)


class Message(TypedDict):
    role: Literal["user", "assistant"]
    content: str


@lru_cache
def _client() -> redis.Redis:
    return redis.Redis.from_url(
        get_settings().redis_url,
        decode_responses=True,
        socket_timeout=2,
        socket_connect_timeout=2,
    )


def _key(session_id: str) -> str:
    return f"chat:{session_id}"


def load_history(session_id: str) -> list[Message]:
    try:
        raw = _client().lrange(_key(session_id), 0, -1)
    except redis.RedisError:
        logger.warning("Redis unavailable; continuing without history")
        return []
    history: list[Message] = []
    for item in raw:
        obj = json.loads(item)
        if obj.get("role") in ("user", "assistant") and isinstance(obj.get("content"), str):
            history.append({"role": obj["role"], "content": obj["content"]})
    return history


def append_turn(session_id: str, user_message: str, assistant_message: str) -> None:
    settings = get_settings()
    key = _key(session_id)
    try:
        pipe = _client().pipeline()
        pipe.rpush(
            key,
            json.dumps({"role": "user", "content": user_message}),
            json.dumps({"role": "assistant", "content": assistant_message}),
        )
        pipe.ltrim(key, -2 * settings.chat_history_turns, -1)  # keep last N turns
        pipe.expire(key, settings.session_ttl_seconds)  # sliding TTL
        pipe.execute()
    except redis.RedisError:
        logger.warning("Redis unavailable; turn not saved")