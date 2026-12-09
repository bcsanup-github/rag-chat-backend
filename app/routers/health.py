import redis
from fastapi import APIRouter, Response
from qdrant_client import QdrantClient

from app.config import get_settings

router = APIRouter(tags=["health"])
_settings = get_settings()


def _redis_up() -> bool:
    try:
        client = redis.Redis.from_url(_settings.redis_url, socket_connect_timeout=1)
        return bool(client.ping())
    except redis.RedisError:
        return False


def _qdrant_up() -> bool:
    try:
        QdrantClient(url=_settings.qdrant_url, timeout=2).get_collections()
        return True
    except Exception:  # any failure means "down"
        return False


@router.get("/health")
def health(response: Response) -> dict[str, str]:
    checks = {
        "redis": "up" if _redis_up() else "down",
        "qdrant": "up" if _qdrant_up() else "down",
    }
    healthy = all(v == "up" for v in checks.values())
    if not healthy:
        response.status_code = 503
    return {"status": "ok" if healthy else "degraded", **checks}