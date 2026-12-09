from functools import lru_cache

from openai import OpenAI, OpenAIError
from openai.types.chat import ChatCompletionMessageParam

from app.config import get_settings


class LLMError(Exception):
    """Provider failed. The router maps this to 502."""


@lru_cache
def _client() -> OpenAI:
    s = get_settings()
    return OpenAI(
        base_url=s.llm_base_url,
        api_key=s.llm_api_key.get_secret_value(),
        timeout=30,
        max_retries=2,
    )


def complete(
    messages: list[ChatCompletionMessageParam],
    *,
    json_mode: bool = False,
    temperature: float = 0.0,
) -> str:
    try:
        if json_mode:
            resp = _client().chat.completions.create(
                model=get_settings().llm_model,
                messages=messages,
                temperature=temperature,
                response_format={"type": "json_object"},
            )
        else:
            resp = _client().chat.completions.create(
                model=get_settings().llm_model,
                messages=messages,
                temperature=temperature,
            )
    except OpenAIError as exc:
        raise LLMError("LLM request failed.") from exc
    return (resp.choices[0].message.content or "").strip()