"""
配置管理模块

支持从环境变量、配置文件、代码参数多种方式加载配置。
"""

import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional
import json
import yaml


class APIProvider(str, Enum):
    """支持的 API 提供商"""
    INTERNAL = "internal"


@dataclass
class APIConfig:
    """API 配置"""
    provider: APIProvider = APIProvider.INTERNAL
    model: str = "api_azure_openai_gpt-5.2-chat-latest"
    api_key: Optional[str] = None
    api_user: Optional[str] = None  # 内部 API 可能需要（如 APP_ID）
    api_base: Optional[str] = None
    api_version: Optional[str] = None  # Azure 需要
    max_tokens: int = 2000
    temperature: float = 0.3
    timeout: int = 60
    max_retries: int = 3
    retry_delay: float = 2.0

    def __post_init__(self):
        # 从环境变量读取 API key
        if self.api_key is None:
            env_key_map = {
                APIProvider.INTERNAL: "INTERNAL_API_KEY",
            }
            env_key = env_key_map.get(self.provider, "INTERNAL_API_KEY")
            self.api_key = os.getenv(env_key)

        # 内部 API 需要 user（如 APP_ID）
        if self.api_user is None and self.provider == APIProvider.INTERNAL:
            self.api_user = os.getenv("INTERNAL_API_USER") or os.getenv("LLM_API_USER")

        # 内部 API 需要 host
        if self.api_base is None and self.provider == APIProvider.INTERNAL:
            self.api_base = os.getenv("INTERNAL_API_BASE") or os.getenv("LLM_API_BASE")


@dataclass
class ProcessingConfig:
    """处理配置"""
    batch_size: int = 1  # 并行处理数量
    context_window: int = 3  # 提供给模型的历史步骤数
    include_raw_response: bool = False  # 是否在输出中包含原始响应
    save_intermediate: bool = False  # 是否保存中间结果
    skip_existing: bool = True  # 跳过已处理的步骤


@dataclass
class OutputConfig:
    """输出配置"""
    format: str = "json"  # json / jsonl
    indent: int = 2
    ensure_ascii: bool = False
    output_filename: str = "trajectory_captioned.json"


@dataclass
class SegmentationConfig:
    """子任务分割配置"""
    # LLM 配置
    llm_model: Optional[str] = None  # 默认使用主配置的 model

    # 输出配置
    output_filename: str = "trajectory_with_subtasks.json"


@dataclass
class Config:
    """主配置类"""
    api: APIConfig = field(default_factory=APIConfig)
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)

    @classmethod
    def from_dict(cls, data: dict) -> "Config":
        """从字典创建配置"""
        api_data = data.get("api", {})
        if "provider" in api_data and isinstance(api_data["provider"], str):
            api_data["provider"] = APIProvider(api_data["provider"])

        return cls(
            api=APIConfig(**api_data) if api_data else APIConfig(),
            processing=ProcessingConfig(**data.get("processing", {})),
            output=OutputConfig(**data.get("output", {})),
            segmentation=SegmentationConfig(**data.get("segmentation", {})),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> "Config":
        """从配置文件加载"""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"配置文件不存在: {path}")

        with open(path, "r", encoding="utf-8") as f:
            if path.suffix in (".yaml", ".yml"):
                data = yaml.safe_load(f)
            elif path.suffix == ".json":
                data = json.load(f)
            else:
                raise ValueError(f"不支持的配置文件格式: {path.suffix}")

        return cls.from_dict(data)

    @classmethod
    def from_env(cls) -> "Config":
        """从环境变量创建配置"""
        api_config = APIConfig(
            provider=APIProvider.INTERNAL,
            model=os.getenv("LLM_MODEL", "api_azure_openai_gpt-5.2-chat-latest"),
            api_base=os.getenv("INTERNAL_API_BASE") or os.getenv("LLM_API_BASE"),
            max_tokens=int(os.getenv("LLM_MAX_TOKENS", "2000")),
            temperature=float(os.getenv("LLM_TEMPERATURE", "0.3")),
        )
        return cls(api=api_config)

    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "api": {
                "provider": self.api.provider.value,
                "model": self.api.model,
                "api_user": self.api.api_user,
                "api_base": self.api.api_base,
                "api_version": self.api.api_version,
                "max_tokens": self.api.max_tokens,
                "temperature": self.api.temperature,
                "timeout": self.api.timeout,
                "max_retries": self.api.max_retries,
                "retry_delay": self.api.retry_delay,
            },
            "processing": {
                "batch_size": self.processing.batch_size,
                "context_window": self.processing.context_window,
                "include_raw_response": self.processing.include_raw_response,
                "save_intermediate": self.processing.save_intermediate,
                "skip_existing": self.processing.skip_existing,
            },
            "output": {
                "format": self.output.format,
                "indent": self.output.indent,
                "ensure_ascii": self.output.ensure_ascii,
                "output_filename": self.output.output_filename,
            },
            "segmentation": {
                "llm_model": self.segmentation.llm_model,
                "output_filename": self.segmentation.output_filename,
            },
        }

    def save(self, path: str | Path) -> None:
        """保存配置到文件"""
        path = Path(path)
        with open(path, "w", encoding="utf-8") as f:
            if path.suffix in (".yaml", ".yml"):
                yaml.dump(self.to_dict(), f, allow_unicode=True, default_flow_style=False)
            else:
                json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)


# 默认配置实例
DEFAULT_CONFIG = Config()
