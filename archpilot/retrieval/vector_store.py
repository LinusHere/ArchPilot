from __future__ import annotations

from qdrant_client import QdrantClient, models

from archpilot.config import Settings, get_settings
from archpilot.models import Chunk


class VectorStore:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.collection = self.settings.collection_name
        self.client = QdrantClient(
            url=self.settings.vector_db_url,
            api_key=self.settings.vector_db_api_key,
            timeout=15,
        )

    def ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            return
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=models.VectorParams(
                size=self.settings.embedding_dim,
                distance=models.Distance.COSINE,
            ),
        )
        for field in ("doc_id", "source_type"):
            try:
                self.client.create_payload_index(
                    collection_name=self.collection,
                    field_name=field,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )
            except Exception:
                # 索引已存在或服务端不支持时忽略，不影响检索。
                pass

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]], batch_size: int = 128) -> None:
        self.ensure_collection()
        for start in range(0, len(chunks), batch_size):
            points = []
            for chunk, vector in zip(
                chunks[start : start + batch_size],
                vectors[start : start + batch_size],
            ):
                points.append(
                    models.PointStruct(
                        id=chunk.chunk_id,
                        vector=vector,
                        payload={
                            "chunk_id": chunk.chunk_id,
                            "doc_id": chunk.doc_id,
                            "doc_title": chunk.doc_title,
                            "source_type": chunk.source_type,
                            "uri": chunk.uri,
                            "page": chunk.page,
                            "section": chunk.section,
                            "order": chunk.order,
                            "text": chunk.text,
                        },
                    )
                )
            self.client.upsert(collection_name=self.collection, points=points, wait=True)

    def delete_doc(self, doc_id: str) -> None:
        if not self.client.collection_exists(self.collection):
            return
        self.client.delete(
            collection_name=self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="doc_id",
                            match=models.MatchValue(value=doc_id),
                        )
                    ]
                )
            ),
            wait=True,
        )

    def search(self, vector: list[float], limit: int) -> list[tuple[dict, float]]:
        if not self.client.collection_exists(self.collection):
            return []
        response = self.client.query_points(
            collection_name=self.collection,
            query=vector,
            limit=limit,
            with_payload=True,
        )
        return [(point.payload or {}, float(point.score)) for point in response.points]

    def count(self) -> int:
        if not self.client.collection_exists(self.collection):
            return 0
        return int(self.client.count(self.collection, exact=True).count)

    def health(self) -> bool:
        try:
            self.client.get_collections()
            return True
        except Exception:
            return False
