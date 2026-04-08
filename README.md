# ArchPilot

基于预置架构方案文档的问答助手：把 PDF、飞书云文档等资料切分、向量化后存入 Qdrant，用户提问时通过「向量检索 + 关键词检索」混合召回，再由 LLM 依据召回内容作答，并标注出处。

同一套问答内核提供三种使用入口：**命令行**、**Web 聊天界面**、**飞书群机器人**。

---

## 功能特性

- **多源知识入库**：本地 PDF（保留标题层级与表格）、飞书 Wiki / 云文档链接
- **增量更新**：按内容 SHA-256 判断，文档未变化时自动跳过，不重复写入
- **混合检索**：Qdrant 向量召回 + BM25 关键词召回（中文 bigram），RRF 融合排序
- **本地向量模型**：`BAAI/bge-small-zh-v1.5`，CPU 推理，无需联网、无 embedding 费用
- **可信回答**：回答附带文档名、页码、章节等引用；检索相关度过低时明确回答「资料未覆盖」，不强行编造
- **多轮对话**：按会话保存上下文，支持清空重开
- **流式输出**：Web 端 SSE 逐字返回，先展示参考来源再生成答案
- **飞书机器人**：长连接模式，无需公网地址；支持 `/状态`、`/新会话`、`/帮助` 指令


---

## 技术栈

| 模块 | 选型 |
|---|---|
| 语言 / 依赖管理 | Python 3.11+，`pyproject.toml`（pip 或 uv 均可） |
| LLM 编排 | LangChain + OpenAI 兼容接口（DashScope） |
| 向量模型 | sentence-transformers，`BAAI/bge-small-zh-v1.5`（512 维，CPU） |
| 向量数据库 | Qdrant|
| 关键词检索 | rank-bm25 |
| PDF 解析 | PyMuPDF / pymupdf4llm |
| Web 服务 | FastAPI + Uvicorn，HTML/JS 单页界面 |
| 飞书 SDK | lark-oapi（WebSocket 长连接） |
| 命令行 | Typer + Rich |

---

## 快速开始

### 1. 环境准备

需要 Python 3.11+，以及可访问的 Qdrant 实例（本地或虚拟机均可）。

```bash
python -m venv .venv
.\.venv\Scripts\activate          # Windows PowerShell
pip install -e .                  # 或：uv sync
```

首次运行会加载本地向量模型。若模型已缓存在 `~/.cache/huggingface/hub`，可设置 `HF_HUB_OFFLINE=1` 避免联网探测。

### 2. 配置

```bash
copy .env.example .env
```

编辑 `.env`，至少填写以下三项：

```ini
DASHSCOPE_API_KEY=sk-xxx
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
VECTOR_DB_URL=http://127.0.0.1:6333
```

需要飞书机器人时再补充 `FEISHU_APP_ID` / `FEISHU_APP_SECRET`。

### 3. 入库

```bash
python -m archpilot ingest
```

默认处理 `data/documents/` 下的所有 PDF，以及 `data/feishu_online_doc.md` 中列出的云文档链接。

### 4. 确认状态

```bash
python -m archpilot status
```

输出 Qdrant 连通性、集合片段数、模型信息与已入库文档清单。

### 5. 开始使用

```bash
python -m archpilot ask "容器化改造有哪几种方式？"
python -m archpilot web --port 8000     # 浏览器打开 http://127.0.0.1:8000
python -m archpilot feishu              # 启动飞书机器人（需常驻）
```

---

## 飞书机器人配置

1. 在[飞书开放平台](https://open.feishu.cn/)创建企业自建应用，开启**机器人**能力
2. 事件订阅方式选择**长连接**，订阅事件 `im.message.receive_v1`
3. 开通权限：
   - `im:message`
   - `im:message:send_as_bot`
   - `wiki:wiki:readonly`（读取知识库节点）
   - `docx:document:readonly`（读取云文档正文）
4. 将应用添加为相关知识库的成员（知识库设置 → 成员），否则读不到 wiki 内容
5. 在 `.env` 中填入 `FEISHU_APP_ID`、`FEISHU_APP_SECRET`，执行 `python -m archpilot feishu`

群聊中需 **@机器人** 才会响应，私聊直接提问即可。支持指令：`/状态`、`/新会话`、`/帮助`。
