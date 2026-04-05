from __future__ import annotations

import hashlib
from urllib.parse import parse_qs, urlparse

import httpx

from archpilot.models import PageText

FEISHU_API = "https://open.feishu.cn/open-apis"


class FeishuDocError(RuntimeError):
    pass


def _extract_path_token(url: str) -> tuple[str, str]:
    parsed = urlparse(url.strip())
    segments = [segment for segment in parsed.path.split("/") if segment]
    for index, segment in enumerate(segments):
        if segment in {"wiki", "docx", "docs", "doc"} and index + 1 < len(segments):
            return segment, segments[index + 1]
    raise FeishuDocError(f"无法从链接中识别文档类型或 token：{url}")


class FeishuDocClient:
    """通过飞书开放平台读取云文档正文（docx / wiki / 旧版 doc）。"""

    def __init__(self, app_id: str, app_secret: str, timeout: float = 30.0):
        if not app_id or not app_secret:
            raise FeishuDocError("缺少 FEISHU_APP_ID / FEISHU_APP_SECRET，无法读取飞书云文档")
        self.app_id = app_id
        self.app_secret = app_secret
        self._token: str | None = None
        self._http = httpx.Client(timeout=timeout)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "FeishuDocClient":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    @property
    def token(self) -> str:
        if self._token is None:
            response = self._http.post(
                f"{FEISHU_API}/auth/v3/tenant_access_token/internal",
                json={"app_id": self.app_id, "app_secret": self.app_secret},
            )
            payload = response.json()
            if payload.get("code") != 0:
                raise FeishuDocError(
                    f"获取 tenant_access_token 失败：{payload.get('msg')} (code={payload.get('code')})"
                )
            self._token = payload["tenant_access_token"]
        return self._token

    def _get(self, path: str, params: dict | None = None) -> dict:
        response = self._http.get(
            f"{FEISHU_API}{path}",
            headers={"Authorization": f"Bearer {self.token}"},
            params=params or {},
        )
        payload = response.json()
        if payload.get("code") != 0:
            raise FeishuDocError(
                f"读取飞书文档失败：{payload.get('msg')} (code={payload.get('code')}, path={path})"
            )
        return payload.get("data") or {}

    def resolve(self, url: str) -> tuple[str, str, str]:
        """解析链接，返回 (obj_type, obj_token, 标题)。"""
        kind, token = _extract_path_token(url)
        if kind == "wiki":
            node = self._get("/wiki/v2/spaces/get_node", {"token": token, "obj_type": "wiki"}).get("node") or {}
            return "docx", str(node.get("obj_token", "")), str(node.get("title", ""))
        if kind == "docx":
            data = self._get(f"/docx/v1/documents/{token}")
            title = str((data.get("document") or {}).get("title", ""))
            return "docx", token, title
        return "doc", token, ""

    def fetch(self, url: str) -> tuple[str, list[PageText], str]:
        obj_type, obj_token, title = self.resolve(url)
        if not obj_token:
            raise FeishuDocError(f"未能解析文档 token：{url}")

        if obj_type == "docx":
            content = str(self._get(f"/docx/v1/documents/{obj_token}/raw_content").get("content", ""))
        else:
            content = str(self._get(f"/doc/v2/{obj_token}/raw_content").get("content", ""))

        content = content.strip()
        if not content:
            raise FeishuDocError(f"文档正文为空（可能是表格/多维表格等暂不支持的类型）：{url}")

        if not title:
            title = urlparse(url).path.rstrip("/").split("/")[-1]
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        return title, [PageText(page=0, text=content)], digest


def load_feishu_doc(
    url: str,
    app_id: str,
    app_secret: str,
) -> tuple[str, list[PageText], str]:
    with FeishuDocClient(app_id, app_secret) as client:
        return client.fetch(url)


def read_feishu_urls(path) -> list[str]:
    if not path.exists():
        return []
    urls: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        for token in line.split():
            if token.startswith("http://") or token.startswith("https://"):
                urls.append(token)
    return urls


__all__ = ["FeishuDocClient", "FeishuDocError", "load_feishu_doc", "read_feishu_urls"]
