from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """项目配置，默认从项目根目录的 .env 读取。"""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # LLM
    dashscope_api_key: str = ""
    dashscope_base_url: str = ""
    dashscope_llm_model: str = "deepseek-v4.1-flash"
    dashscope_grade_model: str = "deepseek-v4.1-flash"
    llm_temperature: float = 0.2
    llm_max_tokens: int = 2048
    llm_timeout: int = 120

    # Embedding
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    embedding_device: str = "cpu"
    embedding_dim: int = 512
    embedding_batch_size: int = 16

    # Vector DB
    vector_db_type: str = "Qdrant"
    vector_db_url: str = "http://127.0.0.1:6333"
    vector_db_api_key: str | None = None
    collection_name: str = "archpilot_docs"

    # 数据路径
    data_dir: Path = BASE_DIR / "data"
    docs_dir: Path = BASE_DIR / "data" / "documents"
    feishu_doc_list: Path = BASE_DIR / "data" / "feishu_online_doc.md"
    index_dir: Path = BASE_DIR / "data" / "index"
    registry_path: Path = BASE_DIR / "data" / "registry" / "docs.json"
    corpus_path: Path = BASE_DIR / "data" / "index" / "corpus.jsonl"
    sessions_path: Path = BASE_DIR / "data" / "sessions.json"

    # 切分与检索
    chunk_size: int = 800
    chunk_overlap: int = 120
    retrieve_top_k: int = 6
    dense_candidate_k: int = 20
    keyword_candidate_k: int = 20
    rrf_k: int = 60
    min_dense_score: float = 0.30
    pdf_use_ocr: bool = False

    # 飞书
    feishu_app_id: str = ""
    feishu_app_secret: str = ""
    feishu_bot_name: str = "架构助手"

    @property
    def qdrant_url(self) -> str:
        return self.vector_db_url

    def ensure_dirs(self) -> None:
        for path in (
            self.data_dir,
            self.docs_dir,
            self.index_dir,
            self.registry_path.parent,
        ):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
