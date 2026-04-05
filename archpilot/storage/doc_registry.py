from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path

from archpilot.config import Settings, get_settings


class DocRegistry:
    """记录已入库文档及其内容哈希，用于增量跳过。"""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.path: Path = self.settings.registry_path
        self._lock = threading.Lock()
        self._data: dict[str, dict] | None = None

    def _load(self) -> dict[str, dict]:
        if self._data is not None:
            return self._data
        if self.path.exists():
            try:
                payload = json.loads(self.path.read_text(encoding="utf-8"))
                self._data = payload.get("documents", {})
            except (json.JSONDecodeError, OSError):
                self._data = {}
        else:
            self._data = {}
        return self._data

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({"documents": self._load()}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp.replace(self.path)

    def get(self, doc_id: str) -> dict | None:
        return self._load().get(doc_id)

    def is_fresh(self, doc_id: str, sha256: str) -> bool:
        record = self.get(doc_id)
        return bool(record and record.get("sha256") == sha256)

    def update(
        self,
        *,
        doc_id: str,
        title: str,
        source_type: str,
        uri: str,
        sha256: str,
        chunk_count: int,
    ) -> None:
        with self._lock:
            self._load()[doc_id] = {
                "doc_id": doc_id,
                "title": title,
                "source_type": source_type,
                "uri": uri,
                "sha256": sha256,
                "chunk_count": chunk_count,
                "ingested_at": datetime.now().isoformat(timespec="seconds"),
            }
            self._save()

    def remove(self, doc_id: str) -> None:
        with self._lock:
            self._load().pop(doc_id, None)
            self._save()

    def all(self) -> list[dict]:
        return sorted(self._load().values(), key=lambda item: item.get("ingested_at", ""))
