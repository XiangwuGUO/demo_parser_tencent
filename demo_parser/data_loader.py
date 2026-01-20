"""
数据加载模块

负责加载录制数据、元数据和图片。
"""

import json
import base64
import io
import logging
from pathlib import Path
from typing import Iterator, Optional

from .models import ActionEvent, RecordingMetadata

logger = logging.getLogger(__name__)


def draw_crosshair_on_image(
    image_bytes: bytes,
    x: float,
    y: float,
    color: tuple[int, int, int] = (255, 0, 0),
    line_width: int = 1,
) -> bytes:
    """
    在图片上绘制十字准线

    Args:
        image_bytes: 原始图片字节数据
        x: 点击 x 坐标（像素）
        y: 点击 y 坐标（像素）
        color: 线条颜色 RGB (默认红色)
        line_width: 线条宽度 (默认 1 像素)

    Returns:
        绘制后的图片字节数据
    """
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        logger.warning("PIL 未安装，无法绘制十字线。请安装: pip install Pillow")
        return image_bytes

    # 加载图片
    img = Image.open(io.BytesIO(image_bytes))
    draw = ImageDraw.Draw(img)

    width, height = img.size
    x_int, y_int = int(x), int(y)

    # 绘制垂直线（从顶部到底部）
    draw.line([(x_int, 0), (x_int, height)], fill=color, width=line_width)

    # 绘制水平线（从左到右）
    draw.line([(0, y_int), (width, y_int)], fill=color, width=line_width)

    # 保存为字节
    output = io.BytesIO()
    img.save(output, format="PNG")
    
    return output.getvalue()


class RecordingLoader:
    """录制数据加载器"""

    def __init__(self, recording_path: str | Path):
        """
        初始化加载器

        Args:
            recording_path: 录制文件夹路径
        """
        self.recording_path = Path(recording_path)
        if not self.recording_path.exists():
            raise FileNotFoundError(f"录制路径不存在: {self.recording_path}")

        self._metadata: RecordingMetadata | None = None
        self._actions: list[ActionEvent] | None = None
        self._coordinates_map: dict[int, dict] | None = None

    @property
    def images_dir(self) -> Path:
        """图片目录"""
        return self.recording_path / "images"

    @property
    def events_file(self) -> Path:
        """事件文件路径 (vis)"""
        return self.recording_path / "reduced_events_vis.jsonl"

    @property
    def events_complete_file(self) -> Path:
        """完整事件文件路径 (包含坐标)"""
        return self.recording_path / "reduced_events_complete.jsonl"

    @property
    def metadata_file(self) -> Path:
        """元数据文件路径"""
        return self.recording_path / "metadata.json"

    def _load_coordinates_map(self) -> dict[int, dict]:
        """从 reduced_events_complete.jsonl 加载坐标映射"""
        if self._coordinates_map is not None:
            return self._coordinates_map

        self._coordinates_map = {}

        if not self.events_complete_file.exists():
            logger.warning(f"完整事件文件不存在，无法获取坐标: {self.events_complete_file}")
            return self._coordinates_map

        with open(self.events_complete_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    action_id = data.get("id")
                    if action_id is not None:
                        self._coordinates_map[action_id] = {
                            "coordinate": data.get("coordinate"),
                            "coordinates": data.get("coordinates"),
                        }

        return self._coordinates_map

    def load_metadata(self) -> RecordingMetadata:
        """加载元数据"""
        if self._metadata is not None:
            return self._metadata

        if not self.metadata_file.exists():
            self._metadata = RecordingMetadata()
            return self._metadata

        with open(self.metadata_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        self._metadata = RecordingMetadata(**data)
        return self._metadata

    def load_actions(self) -> list[ActionEvent]:
        """加载所有动作事件（合并坐标信息）"""
        if self._actions is not None:
            return self._actions

        if not self.events_file.exists():
            raise FileNotFoundError(f"事件文件不存在: {self.events_file}")

        # 加载坐标映射
        coords_map = self._load_coordinates_map()

        actions = []
        with open(self.events_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    action_id = data.get("id")

                    # 合并坐标信息
                    if action_id is not None and action_id in coords_map:
                        coord_data = coords_map[action_id]
                        if coord_data.get("coordinate"):
                            data["coordinate"] = coord_data["coordinate"]
                        if coord_data.get("coordinates"):
                            data["coordinates"] = coord_data["coordinates"]

                    actions.append(ActionEvent(**data))

        self._actions = actions
        return self._actions

    def iter_actions(self) -> Iterator[ActionEvent]:
        """迭代加载动作事件（内存友好）"""
        if not self.events_file.exists():
            raise FileNotFoundError(f"事件文件不存在: {self.events_file}")

        with open(self.events_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    yield ActionEvent(**data)

    def get_action_image_path(self, action_id: int, action_type: str) -> Path:
        """获取动作截图路径"""
        filename = f"action_{action_id:03d}_{action_type}.png"
        return self.images_dir / filename

    def get_postaction_image_path(self, action_id: int, action_type: str) -> Path:
        """获取后动作截图路径"""
        filename = f"postaction_{action_id:03d}_{action_type}.png"
        return self.images_dir / filename

    def load_image_as_base64(self, image_path: Path) -> str | None:
        """加载图片并转换为 base64"""
        if not image_path.exists():
            return None

        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    def load_image_bytes(self, image_path: Path) -> bytes | None:
        """加载图片字节数据"""
        if not image_path.exists():
            return None

        with open(image_path, "rb") as f:
            return f.read()

    def get_action_images_base64(
        self,
        action: ActionEvent,
        draw_crosshair: bool = True,
        crosshair_color: tuple[int, int, int] = (255, 0, 0),
        crosshair_width: int = 1,
    ) -> tuple[str | None, str | None]:
        """
        获取动作的两张截图（base64 格式）

        Args:
            action: 动作事件
            draw_crosshair: 是否在 action 图片上绘制十字准线
            crosshair_color: 十字线颜色 RGB (默认红色)
            crosshair_width: 十字线宽度 (默认 1 像素)

        Returns:
            (action_image_base64, postaction_image_base64)
        """
        action_path = self.get_action_image_path(action.id, action.action)
        postaction_path = self.get_postaction_image_path(action.id, action.action)

        # 加载 action 图片
        action_img_bytes = self.load_image_bytes(action_path)
        
        # if action_img_bytes is None:
        #     action_img = None
        # else:
        #     # 如果有坐标且需要绘制十字线
        #     coord = action.get_click_coordinate()
        #     if draw_crosshair and coord is not None:
        #         x, y = coord
        #         action_img_bytes = draw_crosshair_on_image(
        #             action_img_bytes,
        #             x,
        #             y,
        #             color=crosshair_color,
        #             line_width=crosshair_width,
        #         )
        #         # 同时保存带十字线的输入图到 images 目录
        #         try:
        #             input_name = f"action_{action.id:03d}_{action.action}_input.png"
        #             input_path = self.images_dir / input_name
        #             input_path.write_bytes(action_img_bytes)
        #         except Exception as e:
        #             logger.warning(f"保存输入图失败: {e}")

        action_img = base64.b64encode(action_img_bytes).decode("utf-8")

        # 加载 postaction 图片（不绘制十字线）
        postaction_img = self.load_image_as_base64(postaction_path)

        return action_img, postaction_img

    def has_images(self, action: ActionEvent) -> bool:
        """检查动作是否有对应的图片"""
        action_path = self.get_action_image_path(action.id, action.action)
        postaction_path = self.get_postaction_image_path(action.id, action.action)
        return action_path.exists() and postaction_path.exists()

    def get_recording_info(self) -> dict:
        """获取录制信息摘要"""
        metadata = self.load_metadata()
        actions = self.load_actions()

        return {
            "recording_path": str(self.recording_path),
            "total_actions": len(actions),
            "screen_resolution": f"{metadata.screen_width}x{metadata.screen_height}",
            "system": metadata.system,
            "start_time": metadata.start_time,
            "stop_time": metadata.stop_time,
            "has_images": self.images_dir.exists(),
            "image_count": len(list(self.images_dir.glob("*.png"))) if self.images_dir.exists() else 0,
        }

    def validate(self) -> list[str]:
        """
        验证录制数据完整性

        Returns:
            问题列表，为空表示没有问题
        """
        issues = []

        # 检查事件文件
        if not self.events_file.exists():
            issues.append(f"缺少事件文件: {self.events_file}")
            return issues

        # 检查图片目录
        if not self.images_dir.exists():
            issues.append(f"缺少图片目录: {self.images_dir}")
            return issues

        # 检查每个动作的图片
        actions = self.load_actions()
        for action in actions:
            if not self.has_images(action):
                action_path = self.get_action_image_path(action.id, action.action)
                postaction_path = self.get_postaction_image_path(action.id, action.action)
                if not action_path.exists():
                    issues.append(f"缺少图片: {action_path.name}")
                if not postaction_path.exists():
                    issues.append(f"缺少图片: {postaction_path.name}")

        return issues


def load_recording(recording_path: str | Path) -> RecordingLoader:
    """
    便捷函数：创建录制加载器

    Args:
        recording_path: 录制文件夹路径

    Returns:
        RecordingLoader 实例
    """
    return RecordingLoader(recording_path)
