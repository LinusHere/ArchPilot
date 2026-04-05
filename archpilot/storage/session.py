from __future__ import annotations

import json
import threading
from collections import deque
from datetime import datetime
from pathlib import Path

from archpilot.config import Settings, get_settings


class SessionStore:
    """极简会话存储：内存 + JSON 落盘，按 session_id 保存最近若干轮。"""

    def __init__(self, settings: Settings | None = None, max_turns: int = 6):
        self.settings = settings or get_settings()
        self.path: Path = self.settings.sessions_path
        self.max_turns = max_turns
        self._lock = threading.Lock()
        self._sessions: dict[str, deque] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return
        for session_id, messages in raw.items():
            self._sessions[session_id] = deque(messages, maxlen=self.max_turns * 2)

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {key: list(value) for key, value in self._sessions.items()}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def history(self, session_id: str) -> list[dict]:
        with self._lock:
            return list(self._sessions.get(session_id, []))

    def append(self, session_id: str, role: str, content: str) -> None:
        with self._lock:
            messages = self._sessions.setdefault(session_id, deque(maxlen=self.max_turns * 2))
            messages.append(
                {
                    "role": role,
                    "content": content,
                    "ts": datetime.now().isoformat(timespec="seconds"),
                }
            )
            self._save()

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
            self._save()
