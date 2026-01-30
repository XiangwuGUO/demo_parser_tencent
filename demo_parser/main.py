"""
CLI 入口模块

提供命令行接口来处理录制数据。
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import Config, APIProvider
from .processor import TrajectoryProcessor
from .prompt_builder import get_prompt_builder
from .data_loader import load_recording
from .subtask_segmenter import SubtaskSegmenter
from .models import TrajectoryOutput


def setup_logging(verbose: bool = False) -> None:
    """配置日志"""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def print_progress(current: int, total: int, message: str) -> None:
    """打印进度"""
    percentage = (current / total) * 100
    bar_length = 30
    filled = int(bar_length * current / total)
    bar = "█" * filled + "░" * (bar_length - filled)
    print(f"\r[{bar}] {percentage:5.1f}% ({current}/{total}) {message}", end="", flush=True)
    if current == total:
        print()


def cmd_process(args: argparse.Namespace) -> int:
    """处理单个录制"""
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)

    # 创建配置：优先加载配置文件（--config 指定，其次当前目录 config.yaml）
    config_path = Path(args.config) if getattr(args, "config", None) else None
    if config_path and config_path.exists():
        config = Config.from_file(config_path)
        logger.info(f"已加载配置文件: {config_path}")
    elif Path("config.yaml").exists():
        config = Config.from_file("config.yaml")
        logger.info("已加载配置文件: config.yaml")
    else:
        config = Config()

    # CLI 参数覆盖配置文件
    config.api.provider = APIProvider(args.provider)
    config.api.model = args.model
    if args.api_key:
        config.api.api_key = args.api_key
    if getattr(args, "api_user", None):
        config.api.api_user = args.api_user
    if args.api_base:
        config.api.api_base = args.api_base

    # 检查 API key
    if not config.api.api_key:
        logger.error("未设置 API key，请在 config.yaml(api.api_key) / --api-key / INTERNAL_API_KEY 中设置")
        return 1
    if not config.api.api_user:
        logger.error("未设置 API user，请在 config.yaml(api.api_user) / --api-user / INTERNAL_API_USER 中设置")
        return 1
    if not config.api.api_base:
        logger.error("未设置 API base，请在 config.yaml(api.api_base) / --api-base / INTERNAL_API_BASE 中设置")
        return 1

    # 创建处理器
    prompt_builder = get_prompt_builder(args.prompt_style)
    processor = TrajectoryProcessor(config=config, prompt_builder=prompt_builder)

    # 处理
    try:
        output_path = processor.process_and_save(
            recording_path=args.recording_path,
            instruction=args.instruction,
            output_path=args.output,
            app_context=args.app_context or "",
            progress_callback=print_progress if not args.quiet else None,
        )
        print(f"\n✅ 处理完成！输出文件: {output_path}")
        return 0

    except FileNotFoundError as e:
        logger.error(f"文件不存在: {e}")
        return 1
    except Exception as e:
        logger.exception(f"处理失败: {e}")
        return 1


def cmd_segment(args: argparse.Namespace) -> int:
    """对已处理的轨迹进行子任务分割"""
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)

    # 创建配置
    config_path = Path(args.config) if getattr(args, "config", None) else None
    if config_path and config_path.exists():
        config = Config.from_file(config_path)
        logger.info(f"已加载配置文件: {config_path}")
    elif Path("config.yaml").exists():
        config = Config.from_file("config.yaml")
        logger.info("已加载配置文件: config.yaml")
    else:
        config = Config()

    # CLI 参数覆盖配置
    if args.api_key:
        config.api.api_key = args.api_key
    if getattr(args, "api_user", None):
        config.api.api_user = args.api_user
    if args.api_base:
        config.api.api_base = args.api_base

    # 检查 API 配置
    if not config.api.api_key:
        logger.error("需要 API key")
        return 1
    if not config.api.api_user:
        logger.error("需要 API user")
        return 1
    if not config.api.api_base:
        logger.error("需要 API base")
        return 1

    # 加载轨迹文件
    recording_path = Path(args.recording_path)
    trajectory_path = recording_path / "trajectory_captioned.json"
    if not trajectory_path.exists():
        logger.error(f"轨迹文件不存在: {trajectory_path}")
        return 1

    try:
        # 执行分割
        segmenter = SubtaskSegmenter(config=config)
        enhanced = segmenter.segment_from_file(str(trajectory_path))

        # 保存结果
        output_path = args.output or recording_path / config.segmentation.output_filename
        enhanced.save(str(output_path))

        print(f"\n分割完成！")
        print(f"  输出文件: {output_path}")
        print(f"  子任务数: {len(enhanced.subtasks)}")
        print(f"  步骤总数: {len(enhanced.traj)}")

        # 显示子任务摘要
        print("\n子任务摘要:")
        for subtask in enhanced.subtasks:
            print(f"  [{subtask.subtask_id}] {subtask.sub_instruction}")
            print(f"      步骤: {subtask.step_range[0]}-{subtask.step_range[1]}")

        return 0

    except Exception as e:
        logger.exception(f"分割失败: {e}")
        return 1


def cmd_validate(args: argparse.Namespace) -> int:
    """验证录制数据"""
    setup_logging(args.verbose)

    loader = load_recording(args.recording_path)

    print(f"验证录制: {args.recording_path}")
    print("-" * 50)

    # 获取信息
    info = loader.get_recording_info()
    for key, value in info.items():
        print(f"  {key}: {value}")

    print("-" * 50)

    # 验证
    issues = loader.validate()
    if issues:
        print(f"⚠️  发现 {len(issues)} 个问题:")
        for issue in issues[:20]:  # 最多显示20个
            print(f"  - {issue}")
        if len(issues) > 20:
            print(f"  ... 还有 {len(issues) - 20} 个问题")
        return 1
    else:
        print("✅ 验证通过，数据完整")
        return 0


def cmd_info(args: argparse.Namespace) -> int:
    """显示录制信息"""
    loader = load_recording(args.recording_path)
    info = loader.get_recording_info()

    if args.json:
        print(json.dumps(info, indent=2, ensure_ascii=False))
    else:
        print(f"录制信息: {args.recording_path}")
        print("-" * 50)
        for key, value in info.items():
            print(f"  {key}: {value}")

    return 0


def cmd_init_config(args: argparse.Namespace) -> int:
    """初始化配置文件"""
    config = Config()
    output_path = Path(args.output)

    config.save(output_path)
    print(f"✅ 配置文件已创建: {output_path}")
    print("请编辑配置文件设置 API key 等参数")
    return 0


def main() -> int:
    """主入口"""
    parser = argparse.ArgumentParser(
        prog="demo_parser",
        description="Trajectory Caption Generator - 使用 Vision LLM 为 GUI 操作轨迹生成结构化标注",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="详细输出")

    subparsers = parser.add_subparsers(dest="command", help="子命令")

    # process 命令
    process_parser = subparsers.add_parser("process", help="处理录制数据")
    process_parser.add_argument("recording_path", help="录制文件夹路径")
    process_parser.add_argument("-i", "--instruction", required=True, help="任务指令")
    process_parser.add_argument("-o", "--output", help="输出文件路径")
    process_parser.add_argument("--app-context", help="应用上下文")
    process_parser.add_argument(
        "--config",
        default=None,
        help="配置文件路径（默认：优先使用 --config，其次自动读取当前目录的 config.yaml）",
    )
    process_parser.add_argument(
        "--provider",
        default="internal",
        choices=["internal"],
        help="API 提供商 (固定为 internal)",
    )
    process_parser.add_argument(
        "--model",
        default="api_azure_openai_gpt-5.2-chat-latest",
        help="模型名称 (默认: api_azure_openai_gpt-5.2-chat-latest)",
    )
    process_parser.add_argument("--api-key", help="API key")
    process_parser.add_argument("--api-user", help="内部 API user / APP_ID")
    process_parser.add_argument("--api-base", help="API base URL")
    process_parser.add_argument(
        "--prompt-style",
        default="default",
        choices=["default", "chinese", "minimal"],
        help="Prompt 风格 (默认: default)",
    )
    process_parser.add_argument("-q", "--quiet", action="store_true", help="安静模式，不显示进度")
    process_parser.set_defaults(func=cmd_process)

    # segment 命令
    segment_parser = subparsers.add_parser("segment", help="对已处理的轨迹进行子任务分割")
    segment_parser.add_argument("recording_path", help="录制文件夹路径")
    segment_parser.add_argument("-o", "--output", help="输出文件路径")
    segment_parser.add_argument("--config", help="配置文件路径")
    segment_parser.add_argument("--api-key", help="API key")
    segment_parser.add_argument("--api-user", help="API user")
    segment_parser.add_argument("--api-base", help="API base URL")
    segment_parser.set_defaults(func=cmd_segment)

    # validate 命令
    validate_parser = subparsers.add_parser("validate", help="验证录制数据完整性")
    validate_parser.add_argument("recording_path", help="录制文件夹路径")
    validate_parser.set_defaults(func=cmd_validate)

    # info 命令
    info_parser = subparsers.add_parser("info", help="显示录制信息")
    info_parser.add_argument("recording_path", help="录制文件夹路径")
    info_parser.add_argument("--json", action="store_true", help="JSON 格式输出")
    info_parser.set_defaults(func=cmd_info)

    # init-config 命令
    init_config_parser = subparsers.add_parser("init-config", help="初始化配置文件")
    init_config_parser.add_argument(
        "-o", "--output",
        default="config.yaml",
        help="配置文件输出路径 (默认: config.yaml)",
    )
    init_config_parser.set_defaults(func=cmd_init_config)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return 0

    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
