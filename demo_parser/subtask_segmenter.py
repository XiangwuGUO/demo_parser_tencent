"""
子任务分割模块

将扁平的步骤序列划分为层次化的子任务结构。
使用 LLM 进行纯文本语义分割。
"""

import json
import logging
import re
from typing import Optional

from .config import Config
from .models import (
    StepCaption,
    Subtask,
    SegmentationMeta,
    TrajectoryOutput,
    TrajectoryOutputV2,
)
from .segmentation_prompts import (
    SEGMENTATION_SYSTEM_PROMPT,
    build_segmentation_prompt,
)
from .internal_api import InternalAPIClient, build_internal_chat_payload

logger = logging.getLogger(__name__)


class SubtaskSegmenter:
    """子任务分割器（使用 LLM 进行纯文本语义分割）"""

    def __init__(self, config: Config):
        """
        初始化分割器

        Args:
            config: 配置
        """
        self.config = config
        self.seg_config = config.segmentation
        self._client: Optional[InternalAPIClient] = None

    @property
    def client(self) -> InternalAPIClient:
        """延迟初始化 API 客户端"""
        if self._client is None:
            self._client = InternalAPIClient(
                host=self.config.api.api_base,
                user=self.config.api.api_user,
                apikey=self.config.api.api_key,
                timeout=max(int(self.config.api.timeout), 60),
            )
        return self._client

    def segment(self, trajectory: TrajectoryOutput) -> TrajectoryOutputV2:
        """
        对轨迹进行子任务分割

        Args:
            trajectory: 原始轨迹输出

        Returns:
            TrajectoryOutputV2: 包含子任务分割的增强版轨迹
        """
        logger.info(f"开始子任务分割，共 {len(trajectory.traj)} 个步骤")

        # 1. 提取每个 step 的关键文本信息
        step_summaries = self._extract_step_summaries(trajectory.traj)

        # 2. 构建纯文本 prompt
        user_prompt = build_segmentation_prompt(
            trajectory.task_meta.instruction,
            step_summaries
        )

        # 3. 调用 LLM 进行分割
        response = self._call_llm(SEGMENTATION_SYSTEM_PROMPT, user_prompt)

        # 4. 解析分割结果
        subtasks = self._parse_response(response, trajectory.traj)

        logger.info(f"分割完成，共 {len(subtasks)} 个子任务")

        # 5. 构建增强版输出
        model = self.seg_config.llm_model or self.config.api.model
        segmentation_meta = SegmentationMeta(
            method="llm",
            model=model,
            total_subtasks=len(subtasks),
            total_steps=len(trajectory.traj),
        )

        return TrajectoryOutputV2(
            task_meta=trajectory.task_meta,
            subtasks=subtasks,
            traj=trajectory.traj,
            segmentation_meta=segmentation_meta,
        )

    def segment_from_file(self, trajectory_path: str) -> TrajectoryOutputV2:
        """
        从文件加载轨迹并进行分割

        Args:
            trajectory_path: 轨迹文件路径

        Returns:
            TrajectoryOutputV2: 分割后的轨迹
        """
        from pathlib import Path

        path = Path(trajectory_path)
        if not path.exists():
            raise FileNotFoundError(f"轨迹文件不存在: {trajectory_path}")

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        trajectory = TrajectoryOutput(**data)
        return self.segment(trajectory)

    def _extract_step_summaries(self, steps: list[StepCaption]) -> list[dict]:
        """提取每个 step 的 observation 和 action_description"""
        summaries = []
        for step in steps:
            summaries.append({
                "step_id": step.step_id,
                "observation": step.value.observation,
                "action_description": step.value.executor_layer.action_description
            })
        return summaries

    def _call_llm(self, system_prompt: str, user_prompt: str) -> dict:
        """调用 LLM API（纯文本，无图片）"""
        model = self.seg_config.llm_model or self.config.api.model

        payload = build_internal_chat_payload(
            model_marker=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            images_base64=[],  # 纯文本，无图片
        )

        data = self.client.post_data_eval(payload)
        return self._extract_content(data)

    def _extract_content(self, data: dict) -> dict:
        """从 API 响应中提取内容"""
        # 处理错误码
        if isinstance(data, dict) and "code" in data:
            code = data.get("code")
            if code not in (0, None, "0"):
                msg = data.get("msg") or data.get("message") or str(data)
                raise RuntimeError(f"API 返回错误 code={code}: {msg}")

        # 尝试各种可能的返回格式
        for key in ("data", "result", "output", "message"):
            if key in data:
                candidate = data[key]
                if isinstance(candidate, dict) and "subtasks" in candidate:
                    return candidate
                content = self._get_text_content(candidate)
                if content:
                    return self._parse_json(content)

        # OpenAI 兼容格式
        try:
            content = data["choices"][0]["message"]["content"]
            return self._parse_json(content)
        except (KeyError, IndexError, TypeError):
            pass

        # 内部网关 answer 格式
        answer = data.get("answer")
        if isinstance(answer, list) and answer:
            first = answer[0]
            if isinstance(first, dict):
                val = first.get("value")
                if isinstance(val, str):
                    return self._parse_json(val)

        # 直接返回的字典
        if isinstance(data, dict) and "subtasks" in data:
            return data

        raise RuntimeError(f"无法解析 API 响应: {str(data)[:500]}")

    def _get_text_content(self, obj) -> Optional[str]:
        """从对象中提取文本内容"""
        if isinstance(obj, str):
            return obj
        if isinstance(obj, dict):
            for key in ("content", "text", "value"):
                val = obj.get(key)
                if isinstance(val, str):
                    return val
            # OpenAI choices 格式
            choices = obj.get("choices")
            if isinstance(choices, list) and choices:
                message = choices[0].get("message", {})
                if isinstance(message, dict):
                    content = message.get("content")
                    if isinstance(content, str):
                        return content
        return None

    def _parse_json(self, content: str) -> dict:
        """解析 JSON 内容"""
        # 直接解析
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            pass

        # 提取 JSON 块
        json_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", content)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass

        # 找第一个 { 和最后一个 }
        start = content.find("{")
        end = content.rfind("}") + 1
        if start != -1 and end > start:
            try:
                return json.loads(content[start:end])
            except json.JSONDecodeError:
                pass

        raise RuntimeError(f"无法解析 JSON: {content[:200]}...")

    def _parse_response(self, response: dict, steps: list[StepCaption]) -> list[Subtask]:
        """解析 LLM 响应为 Subtask 列表"""
        subtasks_data = response.get("subtasks", [])
        subtasks = []

        # 建立 step_id 到 step 的映射
        step_map = {step.step_id: step for step in steps}

        for st_data in subtasks_data:
            step_ids = st_data.get("step_ids", [])

            # 获取对应的步骤
            subtask_steps = [step_map[sid] for sid in step_ids if sid in step_map]

            # 计算 step_range
            if step_ids:
                step_range = (min(step_ids), max(step_ids))
            else:
                step_range = (0, 0)

            subtask = Subtask(
                subtask_id=st_data.get("subtask_id", 0),
                sub_instruction=st_data.get("sub_instruction", ""),
                subtask_complete_flag=st_data.get("subtask_complete_flag", ""),
                intent_summary=st_data.get("intent_summary", ""),
                step_range=step_range,
                confidence=st_data.get("confidence", 1.0),
                steps=subtask_steps,
            )
            subtasks.append(subtask)

        return subtasks
