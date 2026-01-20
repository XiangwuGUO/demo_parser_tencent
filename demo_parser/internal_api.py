"""
公司内部 LLM API 调用封装（基于 demo_parser/openai.py 的签名方式）

注意：
- 不要在 import 时发起请求
- 不要在代码里硬编码密钥
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import hmac
import uuid
from dataclasses import dataclass
from typing import Any, Optional

import requests


DEFAULT_API_VERSION = "v2.03"
DEFAULT_PATH = "/api/v1/data_eval"


def build_hmac_auth_headers(
    *,
    api_version: str,
    user: str,
    apikey: str,
    source: str = "demo_parser",
) -> dict[str, str]:
    """
    生成内部 API 需要的签名 headers。
    逻辑来源于原 demo_parser/openai.py 的 get_simple_auth。
    """
    date_time = datetime.datetime.utcnow().strftime("%a, %d %b %Y %H:%M:%S GMT")
    auth_prefix = (
        f'hmac id="{user}", algorithm="hmac-sha1", headers="date source", signature="'
    )
    sign_str = f"date: {date_time}\nsource: {source}"
    sign = hmac.new(apikey.encode(), sign_str.encode(), hashlib.sha1).digest()
    signature = base64.b64encode(sign).decode()
    authorization = auth_prefix + signature + '"'

    return {
        "Apiversion": api_version,
        "Authorization": authorization,
        "Date": date_time,
        "Source": source,
    }


@dataclass
class InternalAPIClient:
    """
    内部 API 客户端（requests 封装）。

    host 示例：
    - http://trpc-gpt-eval.production.polaris:8080
    - https://your-gateway.example.com
    """

    host: str
    user: str
    apikey: str
    timeout: int = 3600
    api_version: str = DEFAULT_API_VERSION
    path: str = DEFAULT_PATH
    source: str = "demo_parser"

    def post_data_eval(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = build_hmac_auth_headers(
            api_version=self.api_version,
            user=self.user,
            apikey=self.apikey,
            source=self.source,
        )
        url = self.host.rstrip("/") + self.path
        resp = requests.post(url=url, headers=headers, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()


def build_internal_chat_payload(
    *,
    model_marker: str,
    system_prompt: str,
    user_prompt: str,
    images_base64: list[str],
    request_id: Optional[str] = None,
    timeout: int = 6000,
) -> dict[str, Any]:
    """
    构造内部接口 payload。

    兼容 openai.py 的 content 结构（text 使用 value 字段）。
    图片按 OpenAI 的 image_url 结构传递（如内部不支持，可在上层降级为文本拼接）。
    """
    if request_id is None:
        request_id = str(uuid.uuid4())

    user_content: list[dict[str, Any]] = [{"type": "text", "value": user_prompt}]
    for img_b64 in images_base64:
        # 内部网关使用 value 传递 data URL（与 text 的 value 字段一致）
        user_content.append(
            {
                "type": "image_url",
                "value": f"data:image/png;base64,{img_b64}",
            }
        )

    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append(
            {
                "role": "system",
                "content": [{"type": "text", "value": system_prompt}],
            }
        )
    messages.append({"role": "user", "content": user_content})

    return {
        "request_id": request_id,
        "model_marker": model_marker,
        "messages": messages,
        "params": {},
        "timeout": timeout,
    }

