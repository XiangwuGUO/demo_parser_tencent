"""
主处理模块

协调各个模块完成轨迹标注生成。
"""

import json
import logging
from pathlib import Path
from typing import Callable, Iterator, Union

from .config import Config, DEFAULT_CONFIG
from .data_loader import RecordingLoader, load_recording
from .prompt_builder import PromptBuilder, get_prompt_builder
from .vision_api import VisionAPI
from .schema_converter import SchemaConverter, create_task_meta, create_trajectory_output
from .models import (
    ActionEvent,
    StepCaption,
    TrajectoryOutput,
    TrajectoryOutputV2,
)

logger = logging.getLogger(__name__)


class TrajectoryProcessor:
    """轨迹处理器"""

    def __init__(
        self,
        config: Config | None = None,
        prompt_builder: PromptBuilder | None = None,
        enable_segmentation: bool = True,
    ):
        """
        初始化处理器

        Args:
            config: 配置对象，为 None 则使用默认配置
            prompt_builder: Prompt 构建器，为 None 则使用默认构建器
            enable_segmentation: 是否启用子任务分割，默认启用
        """
        self.config = config or DEFAULT_CONFIG
        self.prompt_builder = prompt_builder or get_prompt_builder("default")
        self.vision_api = VisionAPI(self.config.api)
        self.enable_segmentation = enable_segmentation
        self._segmenter = None

    @property
    def segmenter(self):
        """延迟初始化子任务分割器"""
        if self._segmenter is None:
            from .subtask_segmenter import SubtaskSegmenter
            self._segmenter = SubtaskSegmenter(self.config)
        return self._segmenter

    def process_recording(
        self,
        recording_path: str | Path,
        instruction: str,
        app_context: str = "",
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> Union[TrajectoryOutput, TrajectoryOutputV2]:
        """
        处理单个录制

        Args:
            recording_path: 录制文件夹路径
            instruction: 任务指令
            app_context: 应用上下文（可选）
            progress_callback: 进度回调函数 (current, total, message)

        Returns:
            TrajectoryOutputV2（启用分割时）或 TrajectoryOutput 实例
        """
        recording_path = Path(recording_path)
        logger.info(f"开始处理录制: {recording_path}")

        # 加载数据
        loader = load_recording(recording_path)
        metadata = loader.load_metadata()
        actions = loader.load_actions()

        # 验证数据
        issues = loader.validate()
        if issues:
            logger.warning(f"数据验证发现问题: {issues}")

        # 创建转换器
        converter = SchemaConverter(metadata)

        # 创建任务元数据
        task_meta = create_task_meta(
            instruction=instruction,
            recording_path=recording_path,
            metadata=metadata,
            app_context=app_context,
        )

        # 处理每个动作
        steps: list[StepCaption] = []
        total_steps = len(actions)

        for i, action in enumerate(actions):
            step_id = action.id

            if progress_callback:
                progress_callback(i + 1, total_steps, f"处理步骤 {step_id}")

            logger.info(f"处理步骤 {step_id}/{total_steps - 1}: {action.action}")

            # 检查图片是否存在
            if not loader.has_images(action):
                logger.warning(f"步骤 {step_id} 缺少图片，跳过")
                step = converter.create_fallback_step(action, step_id, "缺少图片")
                steps.append(step)
                continue

            # 加载图片
            action_img, postaction_img = loader.get_action_images_base64(action)
            if not action_img or not postaction_img:
                logger.warning(f"步骤 {step_id} 图片加载失败")
                step = converter.create_fallback_step(action, step_id, "图片加载失败")
                steps.append(step)
                continue

            # 构建 prompt
            system_prompt = self.prompt_builder.build_system_prompt()
            user_prompt = self.prompt_builder.build_user_prompt(
                instruction=instruction,
                action=action,
                metadata=metadata,
                step_id=step_id,
                total_steps=total_steps,
                previous_steps=steps[-self.config.processing.context_window:] if steps else None,
            )

            # 调用 API
            try:
                llm_response = self.vision_api.generate_caption(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    action_image_base64=action_img,
                    postaction_image_base64=postaction_img,
                )

                # 转换为 StepCaption
                step = converter.convert_step(action, llm_response, step_id)
                steps.append(step)

                logger.info(f"步骤 {step_id} 处理完成")

            except Exception as e:
                logger.error(f"步骤 {step_id} 处理失败: {e}")
                step = converter.create_fallback_step(action, step_id, str(e))
                steps.append(step)

        # 创建输出
        output = create_trajectory_output(task_meta, steps)

        logger.info(f"录制处理完成，共 {len(steps)} 个步骤")

        # 子任务分割
        if self.enable_segmentation:
            logger.info("开始子任务分割...")
            output = self.segmenter.segment(output)
            logger.info(f"子任务分割完成，共 {len(output.subtasks)} 个子任务")

        return output

    def process_and_save(
        self,
        recording_path: str | Path,
        instruction: str,
        output_path: str | Path | None = None,
        app_context: str = "",
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> Path:
        """
        处理录制并保存结果

        Args:
            recording_path: 录制文件夹路径
            instruction: 任务指令
            output_path: 输出路径，为 None 则保存到录制目录
            app_context: 应用上下文
            progress_callback: 进度回调函数

        Returns:
            输出文件路径
        """
        recording_path = Path(recording_path)

        # 处理
        output = self.process_recording(
            recording_path=recording_path,
            instruction=instruction,
            app_context=app_context,
            progress_callback=progress_callback,
        )

        # 确定输出路径
        if output_path is None:
            output_path = recording_path / self.config.output.output_filename
        else:
            output_path = Path(output_path)

        # 保存
        output.save(str(output_path))
        logger.info(f"结果已保存到: {output_path}")

        return output_path

    def iter_process_steps(
        self,
        recording_path: str | Path,
        instruction: str,
        app_context: str = "",
    ) -> Iterator[tuple[int, StepCaption | Exception]]:
        """
        迭代处理每个步骤（流式处理，适合大量数据）

        Args:
            recording_path: 录制文件夹路径
            instruction: 任务指令
            app_context: 应用上下文

        Yields:
            (step_id, StepCaption 或 Exception)
        """
        recording_path = Path(recording_path)
        loader = load_recording(recording_path)
        metadata = loader.load_metadata()
        actions = loader.load_actions()
        converter = SchemaConverter(metadata)

        processed_steps: list[StepCaption] = []

        for action in actions:
            step_id = action.id

            if not loader.has_images(action):
                yield step_id, converter.create_fallback_step(action, step_id, "缺少图片")
                continue

            action_img, postaction_img = loader.get_action_images_base64(action)
            if not action_img or not postaction_img:
                yield step_id, converter.create_fallback_step(action, step_id, "图片加载失败")
                continue

            system_prompt = self.prompt_builder.build_system_prompt()
            user_prompt = self.prompt_builder.build_user_prompt(
                instruction=instruction,
                action=action,
                metadata=metadata,
                step_id=step_id,
                total_steps=len(actions),
                previous_steps=processed_steps[-self.config.processing.context_window:] if processed_steps else None,
            )

            try:
                llm_response = self.vision_api.generate_caption(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    action_image_base64=action_img,
                    postaction_image_base64=postaction_img,
                )
                step = converter.convert_step(action, llm_response, step_id)
                processed_steps.append(step)
                yield step_id, step

            except Exception as e:
                yield step_id, e


def process_recording(
    recording_path: str | Path,
    instruction: str,
    config: Config | None = None,
    output_path: str | Path | None = None,
    app_context: str = "",
) -> TrajectoryOutput:
    """
    便捷函数：处理单个录制

    Args:
        recording_path: 录制文件夹路径
        instruction: 任务指令
        config: 配置对象
        output_path: 输出路径
        app_context: 应用上下文

    Returns:
        TrajectoryOutput 实例
    """
    processor = TrajectoryProcessor(config=config)

    if output_path:
        processor.process_and_save(
            recording_path=recording_path,
            instruction=instruction,
            output_path=output_path,
            app_context=app_context,
        )

    return processor.process_recording(
        recording_path=recording_path,
        instruction=instruction,
        app_context=app_context,
    )
