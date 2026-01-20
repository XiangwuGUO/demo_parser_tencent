"""
Vision API 调用模块

仅使用公司内部 LLM 接口进行 Vision API 调用。
"""

import json
import time
import logging
from abc import ABC, abstractmethod
from typing import Any

from .internal_api import InternalAPIClient, build_internal_chat_payload

from .config import APIConfig, APIProvider
from .models import LLMCaptionResponse

logger = logging.getLogger(__name__)


class VisionAPIError(Exception):
    """Vision API 调用错误"""
    pass


class VisionAPIClient(ABC):
    """Vision API 客户端基类"""

    def __init__(self, config: APIConfig):
        self.config = config

    @abstractmethod
    def call(
        self,
        system_prompt: str,
        user_prompt: str,
        images_base64: list[str],
    ) -> dict:
        """
        调用 Vision API

        Args:
            system_prompt: 系统提示
            user_prompt: 用户提示
            images_base64: base64 编码的图片列表

        Returns:
            解析后的 JSON 响应
        """
        ...

    def call_with_retry(
        self,
        system_prompt: str,
        user_prompt: str,
        images_base64: list[str],
    ) -> dict:
        """带重试的 API 调用"""
        last_error = None

        for attempt in range(self.config.max_retries):
            try:
                return self.call(system_prompt, user_prompt, images_base64)
            except Exception as e:
                last_error = e
                logger.warning(
                    f"API 调用失败 (尝试 {attempt + 1}/{self.config.max_retries}): {e}"
                )
                if attempt < self.config.max_retries - 1:
                    sleep_time = self.config.retry_delay * (2 ** attempt)
                    logger.info(f"等待 {sleep_time} 秒后重试...")
                    time.sleep(sleep_time)

        raise VisionAPIError(f"API 调用失败，已重试 {self.config.max_retries} 次: {last_error}")

    def parse_response(self, content: str) -> dict:
        """解析 API 响应内容为 JSON"""
        # 尝试直接解析
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            pass

        # 尝试提取 JSON 块
        import re
        json_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", content)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass

        # 尝试找到第一个 { 和最后一个 }
        start = content.find("{")
        end = content.rfind("}") + 1
        if start != -1 and end > start:
            try:
                return json.loads(content[start:end])
            except json.JSONDecodeError:
                pass

        raise VisionAPIError(f"无法解析响应为 JSON: {content[:200]}...")


class InternalVisionClient(VisionAPIClient):
    """公司内部 API 客户端（通过 HMAC 签名网关调用 gpt-5.2 等模型）"""

    def __init__(self, config: APIConfig):
        super().__init__(config)
        if not config.api_base:
            raise ValueError("内部 API 需要配置 api_base (host)，例如 http://host:8080")
        if not config.api_user:
            raise ValueError("内部 API 需要配置 api_user (如 APP_ID) 或设置环境变量 INTERNAL_API_USER")
        if not config.api_key:
            raise ValueError("内部 API 需要配置 api_key (如 APP_KEY) 或设置环境变量 INTERNAL_API_KEY")

        # 复用 config.timeout，但内部接口通常更慢，默认内部 client timeout 更大
        self.client = InternalAPIClient(
            host=config.api_base,
            user=config.api_user,
            apikey=config.api_key,
            timeout=max(int(config.timeout), 60),
        )

    def call(
        self,
        system_prompt: str,
        user_prompt: str,
        images_base64: list[str],
    ) -> dict:
        payload = build_internal_chat_payload(
            model_marker=self.config.model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            images_base64=images_base64,
        )

        data = self.client.post_data_eval(payload)

        # 网关错误码优先处理
        if isinstance(data, dict) and "code" in data:
            try:
                code = int(data.get("code"))
            except Exception:
                code = None
            if code not in (0, None):
                msg = data.get("msg") or data.get("message") or data
                raise VisionAPIError(f"内部 API 返回错误 code={code}: {msg}")
            # code == 0 时尝试先解包 data/result/output 等字段
            def _extract_content(obj: Any) -> str | None:
                if not isinstance(obj, dict):
                    return None
                try:
                    choices = obj.get("choices")
                    if isinstance(choices, list) and choices:
                        message = choices[0].get("message") or {}
                        if isinstance(message, dict):
                            content = message.get("content")
                            if isinstance(content, str):
                                return content
                        content = choices[0].get("content")
                        if isinstance(content, str):
                            return content
                except Exception:
                    pass
                for key in ("content", "text"):
                    val = obj.get(key)
                    if isinstance(val, str):
                        return val
                # 内部网关常见返回：answer 为 [{type:"text", value:"..."}]
                answer = obj.get("answer")
                if isinstance(answer, list) and answer:
                    first = answer[0]
                    if isinstance(first, dict):
                        val = first.get("value")
                        if isinstance(val, str):
                            return val
                return None

            for key in ("data", "result", "output", "message"):
                if key in data:
                    candidate = data[key]
                    if isinstance(candidate, dict) and ("observation" in candidate or "planner_layer" in candidate):
                        return candidate
                    content = _extract_content(candidate)
                    if content:
                        return self.parse_response(content)
            content = _extract_content(data)
            if content:
                return self.parse_response(content)

        # 兼容几种可能的返回格式：
        # 1) 直接返回结构化 dict（含 observation/planner_layer/...）
        if isinstance(data, dict) and ("observation" in data or "planner_layer" in data):
            return data

        # 2) OpenAI 兼容：choices[0].message.content 是 JSON 字符串
        try:
            content = data["choices"][0]["message"]["content"]
            return self.parse_response(content)
        except Exception:
            pass

        # 3) 常见网关包装：data/result/output/msg/message 字段
        for key in ("data", "result", "output", "msg", "message"):
            try:
                candidate = data[key]
                if isinstance(candidate, dict) and ("observation" in candidate or "planner_layer" in candidate):
                    return candidate
                if isinstance(candidate, str):
                    return self.parse_response(candidate)
            except Exception:
                continue

        # 兜底：尝试把整个响应当字符串解析
        return self.parse_response(json.dumps(data, ensure_ascii=False))


def create_vision_client(config: APIConfig) -> VisionAPIClient:
    """
    创建 Vision API 客户端

    Args:
        config: API 配置

    Returns:
        VisionAPIClient 实例
    """
    client_map = {
        APIProvider.INTERNAL: InternalVisionClient,
    }

    client_class = client_map.get(config.provider)
    if client_class is None:
        raise ValueError(f"不支持的 API 提供商: {config.provider}")

    return client_class(config)


class VisionAPI:
    """Vision API 高级封装"""

    def __init__(self, config: APIConfig):
        self.config = config
        self.client = create_vision_client(config)

    def generate_caption(
        self,
        system_prompt: str,
        user_prompt: str,
        action_image_base64: str,
        postaction_image_base64: str,
    ) -> LLMCaptionResponse:
        """
        生成单步标注

        Args:
            system_prompt: 系统提示
            user_prompt: 用户提示
            action_image_base64: 动作截图 base64
            postaction_image_base64: 后动作截图 base64

        Returns:
            LLMCaptionResponse 实例
        """
        images = [action_image_base64, postaction_image_base64]
        response_dict = self.client.call_with_retry(system_prompt, user_prompt, images)
        return LLMCaptionResponse.from_dict(response_dict)
