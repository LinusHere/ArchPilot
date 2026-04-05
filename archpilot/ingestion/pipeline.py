from __future__ import annotations

import hashlib
import json
from pathlib import Path

from archpilot.config import Settings, get_settings
from archpilot.ingestion.chunker import split_document
from archpilot.ingestion.loaders.feishu import load_feishu_doc, read_feishu_urls
from archpilot.ingestion.loaders.pdf import load_pdf
from archpilot.llm.embedder import LocalEmbedder
from archpilot.models import PageText
from archpilot.retrieval.vector_store import VectorStore
from archpilot.storage.doc_registry import DocRegistry

SUPPORTED_SUFFIXES = {".pdf", ".md", ".markdown", ".txt"}


class IngestionPipeline:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.store = VectorStore(self.settings)
        self.embedder = LocalEmbedder(self.settings)
        self.registry = DocRegistry(self.settings)

    # ---------- 对外入口 ----------

    def run(
        self,
        inputs: list[str] | None = None,
        *,
        include_feishu: bool = True,
        force: bool = False,
    ) -> list[dict]:
        results: list[dict] = []
        for item in self._collect(inputs, include_feishu):
            try:
                results.append(self._ingest(item, force=force))
            except Exception as exc:  # 单篇失败不影响其它文档
                print(f"[FAIL] {item['uri']}: {exc}", flush=True)
                results.append({"uri": item["uri"], "status": "error", "error": str(exc)})
        succeeded = sum(1 for item in results if item.get("status") in {"ingested", "skipped"})
        print(
            f"入库完成：{succeeded}/{len(results)} 成功，集合 {self.settings.collection_name} "
            f"当前共 {self.store.count()} 个片段",
            flush=True,
        )
        return results

    # ---------- 来源收集 ----------

    def _collect(self, inputs: list[str] | None, include_feishu: bool) -> list[dict]:
        items: list[dict] = []
        if inputs:
            for raw in inputs:
                path = Path(raw).expanduser()
                if not path.is_absolute():
                    path = (Path.cwd() / path).resolve()
                if path.is_dir():
                    for file in sorted(path.rglob("*")):
                        if file.is_file() and file.suffix.lower() in SUPPORTED_SUFFIXES:
                            items.append(self._local_item(file))
                elif path.is_file():
                    items.append(self._local_item(path))
                else:
                    raise FileNotFoundError(f"路径不存在：{raw}")
        else:
            for file in sorted(self.settings.docs_dir.rglob("*")):
                if file.is_file() and file.suffix.lower() in SUPPORTED_SUFFIXES:
                    items.append(self._local_item(file))

        if include_feishu:
            for url in read_feishu_urls(self.settings.feishu_doc_list):
                items.append({"source_type": "feishu", "uri": url})
        return items

    @staticmethod
    def _local_item(path: Path) -> dict:
        return {
            "source_type": path.suffix.lower().lstrip("."),
            "uri": str(path.resolve()),
            "path": path,
        }

    # ---------- 单篇入库 ----------

    def _ingest(self, item: dict, *, force: bool) -> dict:
        uri = item["uri"]
        source_type = item["source_type"]
        doc_id = hashlib.sha1(uri.encode("utf-8")).hexdigest()[:16]

        if source_type == "feishu":
            title, pages, sha256 = load_feishu_doc(
                uri,
                self.settings.feishu_app_id,
                self.settings.feishu_app_secret,
            )
            source_type = "feishu"
        elif source_type == "pdf":
            path = Path(item["path"])
            title, pages, sha256 = load_pdf(path, use_ocr=self.settings.pdf_use_ocr)
            source_type = "pdf"
        else:
            path = Path(item["path"])
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            text = path.read_text(encoding="utf-8", errors="ignore").strip()
            title, pages, sha256 = path.stem, [PageText(page=1, text=text)], digest
            source_type = source_type

        if not force and self.registry.is_fresh(doc_id, sha256):
            print(f"[SKIP] 《{title}》内容未变化", flush=True)
            return {"uri": uri, "title": title, "doc_id": doc_id, "status": "skipped", "chunks": 0}

        chunks = split_document(
            doc_id=doc_id,
            doc_title=title,
            source_type=source_type,
            uri=uri,
            pages=pages,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        if not chunks:
            raise ValueError("解析后没有可用文本")

        print(f"[RUN ] 《{title}》解析出 {len(chunks)} 个片段，开始向量化…", flush=True)
        vectors = self.embedder.embed_documents([chunk.embed_text for chunk in chunks])

        self.store.delete_doc(doc_id)
        self.store.upsert(chunks, vectors)
        self._write_corpus(doc_id, chunks)
        self.registry.update(
            doc_id=doc_id,
            title=title,
            source_type=source_type,
            uri=uri,
            sha256=sha256,
            chunk_count=len(chunks),
        )
        print(f"[DONE] 《{title}》入库 {len(chunks)} 个片段", flush=True)
        return {
            "uri": uri,
            "title": title,
            "doc_id": doc_id,
            "status": "ingested",
            "chunks": len(chunks),
        }

    def _write_corpus(self, doc_id: str, chunks) -> None:
        self.settings.corpus_path.parent.mkdir(parents=True, exist_ok=True)
        records: list[dict] = []
        if self.settings.corpus_path.exists():
            with self.settings.corpus_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if record.get("doc_id") != doc_id:
                        records.append(record)
        for chunk in chunks:
            records.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "doc_title": chunk.doc_title,
                    "source_type": chunk.source_type,
                    "uri": chunk.uri,
                    "page": chunk.page,
                    "section": chunk.section,
                    "order": chunk.order,
                    "text": chunk.text,
                }
            )
        tmp = self.settings.corpus_path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            for record in records:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        tmp.replace(self.settings.corpus_path)
