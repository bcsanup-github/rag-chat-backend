import uuid

from app.services import memory


def test_window_is_trimmed_and_ordered() -> None:
    sid = f"test-{uuid.uuid4()}"
    try:
        for i in range(10):
            memory.append_turn(sid, f"q{i}", f"a{i}")
        history = memory.load_history(sid)
        assert len(history) == 12  
        assert history[0] == {"role": "user", "content": "q4"}
        assert history[-1] == {"role": "assistant", "content": "a9"}
        assert 0 < memory._client().ttl(memory._key(sid)) <= 3600
    finally:
        memory._client().delete(memory._key(sid))