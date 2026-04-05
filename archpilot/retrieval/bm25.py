from __future__ import annotations

import json
import re
import threading
from pathlib import Path

from rank_bm25 import BM25Okapi

from archpilot.config import Settings, get_settings

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """中英文混合分词：英文按词，中文同时保留单字和二元组。"""
    tokens: list[str] = []
    for match in TOKEN_RE.finditer(text.lower()):
        token = match.group(0)
        if token.isascii():
            tokens.append(token)
        else:
            tokens.extend(token)
            tokens.extend(token[i : i + 2] for i in range(len(token) - 1))
    return tokens


class BM25Index:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self._lock = threading.Lock()
        self._mtime: float | None = None
        self._records: list[dict] = []
        self._bm25: BM25Okapi | None = None

    def _load_if_needed(self) -> None:
        path: Path = self.settings.corpus_path
        mtime = path.stat().st_mtime if path.exists() else None
        if mtime == self._mtime and self._bm25 is not None:
            return
        with self._lock:
            if mtime == self._mtime and self._bm25 is not None:
                return
            records: list[dict] = []
            if path.exists():
                with path.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            records.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue
            self._records = records
            self._bm25 = (
                BM25Okapi([tokenize(record.get("text", "")) for record in records])
                if records
                else None
            )
            self._mtime = mtime

    def search(self, query: str, limit: int) -> list[tuple[dict, float]]:
        self._load_if_needed()
        if not self._bm25 or not self._records:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:limit]
        best = float(scores[ranked[0]]) if ranked else 0.0
        if best <= 0:
            return []
        return [
            (self._records[i], float(scores[i]) / best)
            for i in ranked
            if scores[i] > 0
        ]
