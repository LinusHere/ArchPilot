from __future__ import annotations

from archpilot.models import RetrievedChunk


def rrf_fuse(
    dense: list[tuple[dict, float]],
    keyword: list[tuple[dict, float]],
    *,
    k: int = 60,
    top_k: int = 6,
) -> list[RetrievedChunk]:
    """Reciprocal Rank Fusion 融合向量检索与关键词检索结果。"""
    merged: dict[str, RetrievedChunk] = {}

    for rank, (payload, score) in enumerate(dense, start=1):
        chunk = RetrievedChunk.from_payload(payload)
        chunk.dense_score = score
        chunk.score += 1.0 / (k + rank)
        merged[chunk.chunk_id] = chunk

    for rank, (record, score) in enumerate(keyword, start=1):
        chunk_id = str(record.get("chunk_id", ""))
        if not chunk_id:
            continue
        chunk = merged.get(chunk_id)
        if chunk is None:
            chunk = RetrievedChunk.from_payload(record)
            chunk.score = 0.0
            merged[chunk_id] = chunk
        chunk.keyword_score = score
        chunk.score += 1.0 / (k + rank)

    return sorted(merged.values(), key=lambda item: item.score, reverse=True)[:top_k]
