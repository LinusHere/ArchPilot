from __future__ import annotations

import os
import threading

from archpilot.config import Settings, get_settings

_model = None
_lock = threading.Lock()


def _get_model(settings: Settings):
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                # 模型已在本地缓存，优先离线加载，避免启动时访问 HuggingFace。
                os.environ.setdefault("HF_HUB_OFFLINE", "1")
                from sentence_transformers import SentenceTransformer

                _model = SentenceTransformer(
                    settings.embedding_model,
                    device=settings.embedding_device,
                )
    return _model


class LocalEmbedder:
    """基于本地 sentence-transformers 模型的向量化器（CPU）。"""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()

    @property
    def dim(self) -> int:
        return self.settings.embedding_dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = _get_model(self.settings)
        vectors = model.encode(
            texts,
            batch_size=self.settings.embedding_batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return [vector.tolist() for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
