from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class PageText:
    """文档的一页（或一个逻辑段落单元）。"""

    page: int
    text: str


@dataclass(slots=True)
class SourceDoc:
    doc_id: str
    title: str
    source_type: str
    uri: str
    sha256: str
    pages: list[PageText] = field(default_factory=list)


@dataclass(slots=True)
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    source_type: str
    uri: str
    page: int
    section: str
    order: int
    text: str
    embed_text: str


@dataclass(slots=True)
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    uri: str
    page: int
    section: str
    text: str
    score: float = 0.0
    dense_score: float = 0.0
    keyword_score: float = 0.0

    @classmethod
    def from_payload(cls, payload: dict) -> "RetrievedChunk":
        return cls(
            chunk_id=str(payload.get("chunk_id", "")),
            doc_id=str(payload.get("doc_id", "")),
            doc_title=str(payload.get("doc_title", "")),
            uri=str(payload.get("uri", "")),
            page=int(payload.get("page", 0) or 0),
            section=str(payload.get("section", "") or ""),
            text=str(payload.get("text", "")),
        )


@dataclass(slots=True)
class Citation:
    index: int
    doc_title: str
    page: int
    section: str
    uri: str
    snippet: str = ""

    def label(self) -> str:
        parts = [f"《{self.doc_title}》"]
        if self.page:
            parts.append(f"第 {self.page} 页")
        if self.section:
            parts.append(self.section)
        if not self.page and not self.section and self.snippet:
            parts.append(f"“{self.snippet}…”")
        return " · ".join(parts)


@dataclass(slots=True)
class RetrievalResult:
    chunks: list[RetrievedChunk]
    max_dense_score: float
    gated: bool


@dataclass(slots=True)
class AnswerResult:
    text: str
    citations: list[Citation]
    contexts: list[RetrievedChunk]
