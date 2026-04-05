from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from archpilot.config import Settings, get_settings
from archpilot.llm.client import create_chat_model
from archpilot.models import AnswerResult, Citation, RetrievalResult
from archpilot.qa.prompts import SYSTEM_PROMPT, build_context, build_user_prompt
from archpilot.retrieval.retriever import Retriever
from archpilot.storage.session import SessionStore


@dataclass
class PreparedAnswer:
    retrieval: RetrievalResult
    messages: list[BaseMessage]
    citations: list[Citation]


class QAService:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.retriever = Retriever(self.settings)
        self.sessions = SessionStore(self.settings)

    def prepare(self, question: str, session_id: str | None = None) -> PreparedAnswer:
        retrieval = self.retriever.retrieve(question)
        _, citations = build_context(retrieval.chunks)

        messages: list[BaseMessage] = [SystemMessage(content=SYSTEM_PROMPT)]
        if session_id:
            for turn in self.sessions.history(session_id):
                if turn.get("role") == "user":
                    messages.append(HumanMessage(content=turn.get("content", "")))
                elif turn.get("role") == "assistant":
                    messages.append(AIMessage(content=turn.get("content", "")))
        messages.append(HumanMessage(content=build_user_prompt(question, retrieval.chunks)))

        return PreparedAnswer(retrieval=retrieval, messages=messages, citations=citations)

    def answer(self, question: str, session_id: str | None = None) -> AnswerResult:
        prepared = self.prepare(question, session_id)
        llm = create_chat_model(self.settings)
        response = llm.invoke(prepared.messages)
        text = str(response.content or "").strip()
        if session_id:
            self.sessions.append(session_id, "user", question)
            self.sessions.append(session_id, "assistant", text)
        return AnswerResult(
            text=text,
            citations=prepared.citations,
            contexts=prepared.retrieval.chunks,
        )

    def stream(self, prepared: PreparedAnswer, session_id: str | None = None) -> Iterator[str]:
        llm = create_chat_model(self.settings, streaming=True)
        parts: list[str] = []
        try:
            for chunk in llm.stream(prepared.messages):
                content = chunk.content
                if isinstance(content, list):
                    content = "".join(str(item) for item in content)
                if content:
                    parts.append(str(content))
                    yield str(content)
        finally:
            if session_id and parts:
                self.sessions.append(session_id, "user", _last_user_text(prepared.messages))
                self.sessions.append(session_id, "assistant", "".join(parts))


def _last_user_text(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            content = str(message.content)
            marker = "【用户问题】"
            if marker in content:
                return content.split(marker, 1)[1].split("请依据参考资料回答", 1)[0].strip()
            return content
    return ""


def chunk_to_payload(chunk) -> dict:
    return {
        "chunk_id": chunk.chunk_id,
        "doc_title": chunk.doc_title,
        "page": chunk.page,
        "section": chunk.section,
        "uri": chunk.uri,
        "text": chunk.text,
        "score": round(chunk.score, 6),
        "dense_score": round(chunk.dense_score, 4),
        "keyword_score": round(chunk.keyword_score, 4),
    }
