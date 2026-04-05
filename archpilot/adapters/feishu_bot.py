from __future__ import annotations

import json
import logging
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

from archpilot.config import Settings, get_settings
from archpilot.qa.chain import QAService

if TYPE_CHECKING:
    import lark_oapi as lark
    from lark_oapi.api.im.v1 import P2ImMessageReceiveV1

logger = logging.getLogger("archpilot.feishu")

HELP_TEXT = (
    "我是 ArchPilot（架构助手），可以基于预置的架构方案文档回答问题并标注出处。\n"
    "用法：\n"
    "· 直接提问：单体应用怎么做容器化改造？\n"
    "· /状态：查看知识库状态\n"
    "· /新会话：清空当前对话上下文\n"
    "· /帮助：显示本说明"
)


class FeishuBot:
    def __init__(self, settings: Settings | None = None):
        # lark-oapi 首次导入耗时较长，延后到真正启动机器人时再加载。
        import lark_oapi as lark

        self.settings = settings or get_settings()
        if not self.settings.feishu_app_id or not self.settings.feishu_app_secret:
            raise RuntimeError("缺少 FEISHU_APP_ID / FEISHU_APP_SECRET，请在 .env 中配置")
        self.service = QAService(self.settings)
        self.client = (
            lark.Client.builder()
            .app_id(self.settings.feishu_app_id)
            .app_secret(self.settings.feishu_app_secret)
            .log_level(lark.LogLevel.INFO)
            .build()
        )
        self.executor = ThreadPoolExecutor(max_workers=4)
        self._seen: OrderedDict[str, bool] = OrderedDict()
        self._lock = threading.Lock()

    # ---------- 事件入口 ----------

    def on_message(self, data: P2ImMessageReceiveV1) -> None:
        try:
            event = data.event
            message = event.message
            sender = event.sender
            if not message or not sender:
                return
            if getattr(sender, "sender_type", "") == "app":
                return
            message_id = message.message_id or ""
            if not self._mark_seen(message_id):
                return

            chat_type = message.chat_type or ""
            mentions = message.mentions or []
            logger.info(
                "事件到达 id=%s chat=%s chat_type=%s msg_type=%s mentions=%d",
                message_id,
                message.chat_id,
                chat_type,
                message.message_type,
                len(mentions),
            )
            if chat_type != "p2p" and not mentions:
                logger.info("忽略：群消息未@机器人 id=%s", message_id)
                return

            text = self._extract_text(message.content, message.message_type)
            for mention in mentions:
                if mention.key:
                    text = text.replace(mention.key, "")
            text = text.strip()
            if not text:
                logger.info("忽略：空文本或不支持的消息类型 id=%s", message_id)
                return

            logger.info("收到飞书消息 chat=%s type=%s text=%s", message.chat_id, chat_type, text[:80])
            self.executor.submit(self._handle, message.chat_id, message_id, text)
        except Exception:
            logger.exception("处理飞书事件失败")

    def _mark_seen(self, message_id: str) -> bool:
        if not message_id:
            return True
        with self._lock:
            if message_id in self._seen:
                return False
            self._seen[message_id] = True
            while len(self._seen) > 512:
                self._seen.popitem(last=False)
        return True

    @staticmethod
    def _extract_text(content: str | None, message_type: str | None) -> str:
        if not content:
            return ""
        try:
            payload = json.loads(content)
        except json.JSONDecodeError:
            return content
        if message_type == "text":
            return str(payload.get("text", ""))
        if message_type == "post":
            return FeishuBot._flatten_post(payload)
        return ""

    @staticmethod
    def _flatten_post(payload: dict) -> str:
        lines: list[str] = []

        def walk(block) -> None:
            if isinstance(block, list):
                for item in block:
                    walk(item)
            elif isinstance(block, dict):
                if block.get("tag") == "text" and block.get("text"):
                    lines.append(str(block["text"]))
                elif block.get("tag") == "a" and block.get("text"):
                    lines.append(f"{block['text']} {block.get('href', '')}".strip())
                for value in block.values():
                    if isinstance(value, (list, dict)):
                        walk(value)

        walk(payload.get("content") or payload)
        return "\n".join(line for line in lines if line.strip())

    # ---------- 实际处理 ----------

    def _handle(self, chat_id: str, message_id: str, text: str) -> None:
        session_id = f"feishu:{chat_id}"
        try:
            if text in {"/帮助", "帮助", "/help", "help"}:
                self._reply(chat_id, HELP_TEXT)
                return
            if text in {"/状态", "状态"}:
                self._reply(chat_id, self._status_text())
                return
            if text in {"/新会话", "新会话", "/clear"}:
                self.service.sessions.clear(session_id)
                self._reply(chat_id, "会话已清空，可以开始新的问题。")
                return

            result = self.service.answer(text, session_id=session_id)
            reply = result.text or "抱歉，这次没有生成有效回答，请换个问法再试。"
            if result.citations:
                sources = "\n".join(
                    f"[{citation.index}] {citation.label()}" for citation in result.citations
                )
                reply += f"\n\n参考来源：\n{sources}"
            for part in self._split(reply):
                self._reply(chat_id, part)
        except Exception as exc:
            logger.exception("生成回答失败")
            self._reply(chat_id, f"抱歉，处理问题时出错：{exc}")

    def _status_text(self) -> str:
        settings = self.settings
        try:
            points = self.service.retriever.store.count()
        except Exception:
            points = -1
        return (
            f"知识库：{settings.collection_name}\n"
            f"片段数：{points}\n"
            f"LLM：{settings.dashscope_llm_model}\n"
            f"向量模型：{settings.embedding_model}（{settings.embedding_device}）"
        )

    @staticmethod
    def _split(text: str, limit: int = 1500) -> list[str]:
        if len(text) <= limit:
            return [text]
        parts: list[str] = []
        buffer = ""
        for line in text.splitlines(keepends=True):
            if len(buffer) + len(line) > limit and buffer:
                parts.append(buffer)
                buffer = ""
            while len(line) > limit:
                parts.append(line[:limit])
                line = line[limit:]
            buffer += line
        if buffer:
            parts.append(buffer)
        return parts

    def _reply(self, chat_id: str, text: str) -> None:
        from lark_oapi.api.im.v1 import CreateMessageRequest, CreateMessageRequestBody

        body = (
            CreateMessageRequestBody.builder()
            .receive_id(chat_id)
            .msg_type("text")
            .content(json.dumps({"text": text}, ensure_ascii=False))
            .build()
        )
        request = (
            CreateMessageRequest.builder()
            .receive_id_type("chat_id")
            .request_body(body)
            .build()
        )
        response = self.client.im.v1.message.create(request)
        if not response.success():
            logger.error(
                "发送飞书消息失败 code=%s msg=%s", response.code, response.msg
            )


def run_bot() -> None:
    import lark_oapi as lark

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    settings = get_settings()
    bot = FeishuBot(settings)

    dispatcher = (
        lark.EventDispatcherHandler.builder("", "")
        .register_p2_im_message_receive_v1(bot.on_message)
        .build()
    )
    ws_client = lark.ws.Client(
        settings.feishu_app_id,
        settings.feishu_app_secret,
        event_handler=dispatcher,
        log_level=lark.LogLevel.INFO,
    )
    logger.info("飞书机器人已启动（长连接模式），等待消息…")
    ws_client.start()
