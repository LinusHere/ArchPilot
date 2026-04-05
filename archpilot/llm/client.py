from __future__ import annotations

from langchain_openai import ChatOpenAI

from archpilot.config import Settings, get_settings


def create_chat_model(
    settings: Settings | None = None,
    *,
    streaming: bool = False,
    max_tokens: int | None = None,
    temperature: float | None = None,
) -> ChatOpenAI:
    """创建兼容 OpenAI 协议的 Chat 模型。

    注意：当前 LLM 为推理模型，max_tokens 需要留足空间，
    否则 reasoning 内容会占满预算导致正文为空。
    """
    settings = settings or get_settings()
    return ChatOpenAI(
        model=settings.dashscope_llm_model,
        api_key=settings.dashscope_api_key,
        base_url=settings.dashscope_base_url,
        temperature=settings.llm_temperature if temperature is None else temperature,
        max_tokens=settings.llm_max_tokens if max_tokens is None else max_tokens,
        timeout=settings.llm_timeout,
        max_retries=2,
        streaming=streaming,
    )
