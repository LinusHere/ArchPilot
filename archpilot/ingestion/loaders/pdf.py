from __future__ import annotations

import hashlib
from pathlib import Path

import pymupdf
import pymupdf4llm

from archpilot.models import PageText


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _clean_markdown(text: str) -> str:
    # pymupdf4llm 会用 <u> 标注原有下划线，对检索无意义。
    return text.replace("<u>", "").replace("</u>", "").strip()


def load_pdf(path: Path, *, use_ocr: bool = False) -> tuple[str, list[PageText], str]:
    """解析 PDF，返回 (标题, 分页文本, 内容哈希)。"""
    path = path.resolve()
    pages = pymupdf4llm.to_markdown(
        str(path),
        page_chunks=True,
        use_ocr=use_ocr,
    )
    with pymupdf.open(str(path)) as doc:
        title = (doc.metadata or {}).get("title") or ""

    page_texts: list[PageText] = []
    for item in pages:
        text = _clean_markdown(item.get("text", ""))
        if not text:
            continue
        page_number = int(item.get("metadata", {}).get("page_number", len(page_texts) + 1))
        page_texts.append(PageText(page=page_number, text=text))

    return (title.strip() or path.stem), page_texts, sha256_file(path)
