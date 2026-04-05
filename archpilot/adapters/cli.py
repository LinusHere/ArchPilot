from __future__ import annotations

import typer
import uvicorn
from rich.console import Console
from rich.markdown import Markdown

from archpilot.config import get_settings

app = typer.Typer(add_completion=False, help="ArchPilot 架构助手")
console = Console()


@app.command()
def ingest(
    paths: list[str] = typer.Argument(None, help="文件或目录；不传则入库 data/documents"),
    force: bool = typer.Option(False, "--force", help="忽略内容哈希，强制重建"),
    no_feishu: bool = typer.Option(False, "--no-feishu", help="跳过飞书云文档"),
) -> None:
    """解析文档并写入向量库。"""
    from archpilot.ingestion.pipeline import IngestionPipeline

    results = IngestionPipeline().run(paths or None, include_feishu=not no_feishu, force=force)
    failed = [item for item in results if item.get("status") == "error"]
    if failed:
        raise typer.Exit(code=1)


@app.command()
def ask(
    question: str = typer.Argument(..., help="你的架构问题"),
    top_k: int = typer.Option(0, "--top-k", help="检索片段数，0 表示使用配置值"),
) -> None:
    """命令行单轮问答。"""
    from archpilot.qa.chain import QAService

    service = QAService()
    if top_k:
        service.settings.retrieve_top_k = top_k
    result = service.answer(question)
    console.print(Markdown(result.text))
    if result.citations:
        console.print("\n[bold]参考来源[/bold]")
        for citation in result.citations:
            console.print(f"  [{citation.index}] {citation.label()}", style="cyan")


@app.command()
def status() -> None:
    """查看知识库与配置状态。"""
    from archpilot.storage.doc_registry import DocRegistry
    from archpilot.retrieval.vector_store import VectorStore

    settings = get_settings()
    store = VectorStore(settings)
    documents = DocRegistry(settings).all()
    console.print(f"Qdrant: {settings.vector_db_url}  可达={store.health()}")
    console.print(f"集合: {settings.collection_name}  片段数: {store.count()}")
    console.print(f"LLM: {settings.dashscope_llm_model}  Embedding: {settings.embedding_model} ({settings.embedding_device})")
    console.print(f"文档: {len(documents)} 篇")
    for doc in documents:
        console.print(
            f"  - 《{doc['title']}》 {doc['source_type']} · {doc['chunk_count']} 片段 · {doc['ingested_at']}"
        )


@app.command()
def web(
    host: str = typer.Option("127.0.0.1", help="监听地址"),
    port: int = typer.Option(8000, help="监听端口"),
) -> None:
    """启动 Web 聊天界面。"""
    uvicorn.run("archpilot.web.app:app", host=host, port=port, log_level="info")


@app.command()
def feishu() -> None:
    """启动飞书长连接机器人。"""
    from archpilot.adapters.feishu_bot import run_bot

    run_bot()


def main() -> None:
    app()


if __name__ == "__main__":
    main()
