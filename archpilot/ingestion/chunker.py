from __future__ import annotations

import re
import uuid

from langchain_text_splitters import RecursiveCharacterTextSplitter

from archpilot.models import Chunk, PageText

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
NAMESPACE = uuid.UUID("6f1b6f1e-3c2a-4b7d-9a4e-2f6c8d0e1a2b")

SEPARATORS = ["\n\n", "\n", "。", "；", "！", "？", "，", " ", ""]


def _split_sections(text: str) -> list[tuple[str, str]]:
    """按 Markdown 标题切分，返回 (标题路径, 正文)。"""
    sections: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []
    buffer: list[str] = []

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if body:
            sections.append((" / ".join(title for _, title in stack), body))
        buffer.clear()

    for line in text.splitlines():
        match = HEADING_RE.match(line.strip())
        if match:
            flush()
            level = len(match.group(1))
            heading = re.sub(r"\*\*|__|`", "", match.group(2)).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
        else:
            buffer.append(line)
    flush()
    return sections


def split_document(
    *,
    doc_id: str,
    doc_title: str,
    source_type: str,
    uri: str,
    pages: list[PageText],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=SEPARATORS,
        keep_separator=True,
        length_function=len,
    )

    chunks: list[Chunk] = []
    order = 0
    for page in pages:
        for section, body in _split_sections(page.text):
            for piece in splitter.split_text(body):
                piece = piece.strip()
                if len(piece) < 25:
                    continue
                header = f"{doc_title}\n{section}\n" if section else f"{doc_title}\n"
                chunk_id = str(uuid.uuid5(NAMESPACE, f"{doc_id}#p{page.page}#{order}"))
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        doc_title=doc_title,
                        source_type=source_type,
                        uri=uri,
                        page=page.page,
                        section=section,
                        order=order,
                        text=piece,
                        embed_text=header + piece,
                    )
                )
                order += 1
    return chunks
