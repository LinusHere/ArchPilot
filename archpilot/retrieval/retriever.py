from __future__ import annotations

from archpilot.config import Settings, get_settings
from archpilot.llm.embedder import LocalEmbedder
from archpilot.models import RetrievalResult
from archpilot.retrieval.bm25 import BM25Index
from archpilot.retrieval.fusion import rrf_fuse
from archpilot.retrieval.vector_store import VectorStore


class Retriever:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.store = VectorStore(self.settings)
        self.bm25 = BM25Index(self.settings)
        self.embedder = LocalEmbedder(self.settings)

    def retrieve(self, question: str, top_k: int | None = None) -> RetrievalResult:
        top_k = top_k or self.settings.retrieve_top_k
        dense: list[tuple[dict, float]] = []
        try:
            vector = self.embedder.embed_query(question)
            dense = self.store.search(vector, self.settings.dense_candidate_k)
        except Exception:
            dense = []
        keyword = self.bm25.search(question, self.settings.keyword_candidate_k)

        max_dense = max((score for _, score in dense), default=0.0)
        if max_dense < self.settings.min_dense_score:
            return RetrievalResult(chunks=[], max_dense_score=max_dense, gated=True)

        chunks = rrf_fuse(
            dense,
            keyword,
            k=self.settings.rrf_k,
            top_k=top_k,
        )
        return RetrievalResult(chunks=chunks, max_dense_score=max_dense, gated=False)
