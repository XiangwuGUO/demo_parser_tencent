#!/usr/bin/env python3
"""
生成录制数据的可视化图片
为每个 recording 创建一个文件夹，包含每个 action 的标注图片
用法: python generate_visualization.py [recording_path]
"""

import json
import sys
import cv2
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np


def draw_action_info(image, action, output_path, screen_width, screen_height):
    """在图片上绘制 action 信息"""
    # 转换为 PIL Image
    if isinstance(image, np.ndarray):
        image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    
    # 尝试使用系统字体，如果失败则使用默认字体
    try:
        # macOS 系统字体
        font_large = ImageFont.truetype("/System/Library/Fonts/PingFang.ttc", 36)
        font_medium = ImageFont.truetype("/System/Library/Fonts/PingFang.ttc", 28)
        font_small = ImageFont.truetype("/System/Library/Fonts/PingFang.ttc", 22)
    except:
        try:
            # 备用字体
            font_large = ImageFont.truetype("/Library/Fonts/Arial.ttf", 36)
            font_medium = ImageFont.truetype("/Library/Fonts/Arial.ttf", 28)
            font_small = ImageFont.truetype("/Library/Fonts/Arial.ttf", 22)
        except:
            # 使用默认字体
            font_large = ImageFont.load_default()
            font_medium = ImageFont.load_default()
            font_small = ImageFont.load_default()
    
    original_width, original_height = image.size
    
    # 创建新的画布，在下方添加信息区域
    info_height = 160
    new_height = original_height + info_height
    new_image = Image.new('RGB', (original_width, new_height), color=(30, 30, 40))
    
    # 粘贴原始图片到顶部
    new_image.paste(image, (0, 0))
    
    draw = ImageDraw.Draw(new_image)
    
    # 在下方信息区域绘制信息
    y_offset = original_height + 15
    
    # 第一行：Action ID 和类型
    action_id = action.get('id', 'N/A')
    action_type = action.get('action', 'unknown').upper()
    text1 = f"Action #{action_id}: {action_type}"
    draw.text((20, y_offset), text1, fill=(255, 220, 100), font=font_large)
    y_offset += 45
    
    # 第二行：描述
    description = action.get('description', 'N/A')
    draw.text((20, y_offset), f"📝 {description}", fill=(255, 255, 255), font=font_medium)
    
    # 第三行（右侧）：时间
    start_time = action.get('start_time', 0)
    end_time = action.get('end_time', 0)
    duration = end_time - start_time
    time_text = f"⏱️  {duration:.2f}s"
    
    # 计算文本宽度，右对齐
    time_bbox = draw.textbbox((0, 0), time_text, font=font_medium)
    time_width = time_bbox[2] - time_bbox[0]
    draw.text((original_width - time_width - 20, y_offset), time_text, fill=(150, 200, 255), font=font_medium)
    
    y_offset += 40
    
    # 第四行：目标元素
    target = action.get('target', {})
    # 注意：有些 recording 里 target 不带 mark，但 title/value 仍然有意义（例如 macOS 菜单栏 View）
    if isinstance(target, dict):
        target_title = (
            target.get("title")
            or target.get("value")
            or target.get("description")
            or target.get("role_description")
        )
        if target_title:
            target_text = f"🎯 {target_title}"
            draw.text((20, y_offset), target_text, fill=(100, 255, 150), font=font_small)
        else:
            draw.text((20, y_offset), "🎯 (no target)", fill=(100, 255, 150), font=font_small)
    else:
        draw.text((20, y_offset), "🎯 (no target)", fill=(100, 255, 150), font=font_small)
    
    # 如果有坐标，也在信息区域右侧显示
    if 'coordinate' in action:
        coord = action['coordinate']
        original_x = int(coord['x'])
        original_y = int(coord['y'])
        # 同时显示映射到视频帧后的坐标，方便快速排查“看错 action / 看错坐标系”
        scale_x = original_width / screen_width
        scale_y = original_height / screen_height
        mapped_x = int(coord['x'] * scale_x)
        mapped_y = int(coord['y'] * scale_y)
        coord_text = f"📍 Screen({original_x},{original_y})  →  Video({mapped_x},{mapped_y})"
        coord_bbox = draw.textbbox((0, 0), coord_text, font=font_small)
        coord_width = coord_bbox[2] - coord_bbox[0]
        draw.text((original_width - coord_width - 20, y_offset), coord_text, fill=(255, 200, 100), font=font_small)
    
    # 如果是点击动作，在原始图片上绘制点击位置标记
    if 'coordinate' in action:
        coord = action['coordinate']
        # 坐标转换：从屏幕坐标转换为视频坐标
        scale_x = original_width / screen_width
        scale_y = original_height / screen_height
        x = int(coord['x'] * scale_x)
        y = int(coord['y'] * scale_y)
        
        # 确保坐标在原始图片范围内
        if 0 <= x < original_width and 0 <= y < original_height:
            # 创建一个 RGBA 图层用于绘制半透明圆圈
            overlay = Image.new('RGBA', new_image.size, (255, 255, 255, 0))
            overlay_draw = ImageDraw.Draw(overlay)
            
            # 同心圆参数
            outer_radius = 30
            inner_radius = 30
            center_dot_radius = 1
            
            # 1. 绘制外圈填充（半透明浅红色）
            overlay_draw.ellipse(
                [(x - outer_radius, y - outer_radius),
                 (x + outer_radius, y + outer_radius)],
                fill=(255, 100, 100, 80),  # 浅红色，透明度约 30%
                outline=None
            )
            
            # 2. 绘制外圈边框（红色实线）
            overlay_draw.ellipse(
                [(x - outer_radius, y - outer_radius),
                 (x + outer_radius, y + outer_radius)],
                fill=None,
                outline=(255, 50, 50, 255),  # 鲜红色，不透明
                width=3
            )
            
            # 3. 绘制内圈边框（红色实线）
            overlay_draw.ellipse(
                [(x - inner_radius, y - inner_radius),
                 (x + inner_radius, y + inner_radius)],
                fill=None,
                outline=(255, 50, 50, 255),  # 鲜红色，不透明
                width=2
            )
            
            # 4. 绘制中心点（实心红色）
            overlay_draw.ellipse(
                [(x - center_dot_radius, y - center_dot_radius),
                 (x + center_dot_radius, y + center_dot_radius)],
                fill=(255, 50, 50, 255),  # 鲜红色，不透明
                outline=None
            )
            
            # 将 overlay 合成到原图上
            new_image = Image.alpha_composite(new_image.convert('RGBA'), overlay)
            new_image = new_image.convert('RGB')
    
    # 保存图片
    new_image = new_image.convert('RGB')
    new_image.save(output_path, quality=95)
    
    return output_path


def generate_html_viewer(recording_name, total_actions):
    """生成 HTML 图片查看器"""
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Recording Visualization - {recording_name}</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            background: #1a1a1a;
            color: #ffffff;
            overflow: hidden;
        }}
        
        .container {{
            display: flex;
            height: 100vh;
        }}
        
        /* 左侧缩略图列表 */
        .sidebar {{
            width: 280px;
            background: #2a2a2a;
            border-right: 1px solid #3a3a3a;
            overflow-y: auto;
            padding: 20px;
        }}
        
        .sidebar h2 {{
            font-size: 16px;
            margin-bottom: 15px;
            color: #888;
            text-transform: uppercase;
        }}
        
        .thumbnail {{
            margin-bottom: 15px;
            cursor: pointer;
            border-radius: 8px;
            overflow: hidden;
            border: 2px solid transparent;
            transition: all 0.2s;
        }}
        
        .thumbnail:hover {{
            border-color: #555;
            transform: scale(1.02);
        }}
        
        .thumbnail.active {{
            border-color: #0088ff;
        }}
        
        .thumbnail img {{
            width: 100%;
            display: block;
        }}
        
        .thumbnail-label {{
            padding: 8px;
            background: #333;
            font-size: 12px;
            color: #aaa;
        }}
        
        /* 主显示区域 */
        .main {{
            flex: 1;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            padding: 20px;
            position: relative;
        }}
        
        .main img {{
            max-width: 100%;
            max-height: calc(100vh - 120px);
            object-fit: contain;
            border-radius: 8px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.5);
        }}
        
        .controls {{
            position: absolute;
            bottom: 20px;
            display: flex;
            gap: 10px;
            background: rgba(0,0,0,0.8);
            padding: 15px;
            border-radius: 10px;
        }}
        
        .btn {{
            padding: 10px 20px;
            background: #0088ff;
            border: none;
            border-radius: 5px;
            color: white;
            cursor: pointer;
            font-size: 14px;
            transition: background 0.2s;
        }}
        
        .btn:hover {{
            background: #0066cc;
        }}
        
        .btn:disabled {{
            background: #555;
            cursor: not-allowed;
        }}
        
        .counter {{
            padding: 10px 20px;
            background: rgba(255,255,255,0.1);
            border-radius: 5px;
            font-size: 14px;
            display: flex;
            align-items: center;
        }}
        
        /* 全屏模式 */
        .fullscreen {{
            position: fixed;
            top: 0;
            left: 0;
            width: 100vw;
            height: 100vh;
            background: #000;
            z-index: 1000;
            display: flex;
            align-items: center;
            justify-content: center;
        }}
        
        .fullscreen img {{
            max-width: 95vw;
            max-height: 95vh;
        }}
    </style>
</head>
<body>
    <div class="container">
        <!-- 左侧缩略图 -->
        <div class="sidebar">
            <h2>Actions ({total_actions})</h2>
            <div id="thumbnails"></div>
        </div>
        
        <!-- 主显示区 -->
        <div class="main">
            <img id="mainImage" src="" alt="Action visualization">
            
            <div class="controls">
                <button class="btn" id="prevBtn" onclick="navigate(-1)">← 上一个</button>
                <div class="counter">
                    <span id="counter">0 / 0</span>
                </div>
                <button class="btn" id="nextBtn" onclick="navigate(1)">下一个 →</button>
                <button class="btn" onclick="toggleFullscreen()">🖼️ 全屏</button>
            </div>
        </div>
    </div>
    
    <script>
        let currentIndex = 0;
        let images = [];
        
        // 加载图片列表
        function loadImages() {{
            for (let i = 0; i < {total_actions}; i++) {{
                const filename = `action_${{String(i).padStart(3, '0')}}_click.png`;
                images.push(filename);
                
                // 创建缩略图
                const thumb = document.createElement('div');
                thumb.className = 'thumbnail';
                thumb.onclick = () => showImage(i);
                thumb.innerHTML = `
                    <img src="${{filename}}" alt="Action ${{i}}">
                    <div class="thumbnail-label">Action #${{i}}</div>
                `;
                document.getElementById('thumbnails').appendChild(thumb);
            }}
            
            if (images.length > 0) {{
                showImage(0);
            }}
        }}
        
        // 显示指定索引的图片
        function showImage(index) {{
            if (index < 0 || index >= images.length) return;
            
            currentIndex = index;
            document.getElementById('mainImage').src = images[index];
            document.getElementById('counter').textContent = `${{index + 1}} / ${{images.length}}`;
            
            // 更新按钮状态
            document.getElementById('prevBtn').disabled = index === 0;
            document.getElementById('nextBtn').disabled = index === images.length - 1;
            
            // 更新缩略图高亮
            document.querySelectorAll('.thumbnail').forEach((t, i) => {{
                t.classList.toggle('active', i === index);
            }});
        }}
        
        // 导航
        function navigate(direction) {{
            showImage(currentIndex + direction);
        }}
        
        // 键盘快捷键
        document.addEventListener('keydown', (e) => {{
            if (e.key === 'ArrowLeft') navigate(-1);
            if (e.key === 'ArrowRight') navigate(1);
            if (e.key === 'f') toggleFullscreen();
            if (e.key === 'Escape') exitFullscreen();
        }});
        
        // 全屏模式
        function toggleFullscreen() {{
            const img = document.getElementById('mainImage');
            if (!document.fullscreenElement) {{
                document.body.requestFullscreen();
            }} else {{
                document.exitFullscreen();
            }}
        }}
        
        function exitFullscreen() {{
            if (document.fullscreenElement) {{
                document.exitFullscreen();
            }}
        }}
        
        // 初始化
        loadImages();
    </script>
</body>
</html>
"""


def generate_visualization_for_recording(recording_path, output_base_dir="visualize"):
    """为一个录制生成可视化图片"""
    recording_path = Path(recording_path)
    
    if not recording_path.exists():
        print(f"❌ 录制路径不存在: {recording_path}")
        return
    
    recording_name = recording_path.name
    print(f"\n{'='*80}")
    print(f"🎨 开始生成可视化: {recording_name}")
    print(f"{'='*80}\n")
    
    # 创建输出目录
    output_dir = Path(output_base_dir) / recording_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 读取动作数据
    complete_file = recording_path / "reduced_events_complete.jsonl"
    if not complete_file.exists():
        print(f"❌ 找不到完整数据文件: {complete_file}")
        return
    
    actions = []
    with open(complete_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                actions.append(json.loads(line))
    
    print(f"📊 共 {len(actions)} 个动作需要可视化\n")
    
    # 找到视频文件
    video_file = None
    for ext in ['.mp4', '.mkv', '.avi']:
        video_files = list(recording_path.glob(f"*{ext}"))
        if video_files:
            video_file = video_files[0]
            break
    
    if not video_file:
        print("❌ 找不到视频文件")
        return
    
    # 读取元数据获取视频开始时间和屏幕分辨率
    metadata_file = recording_path / "metadata.json"
    metadata = {}
    screen_width = 1920  # 默认值
    screen_height = 1080  # 默认值
    
    if metadata_file.exists():
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
            screen_width = metadata.get('screen_width', 1920)
            screen_height = metadata.get('screen_height', 1080)
    
    # 获取真实的视频开始时间
    obs_timings = metadata.get("obs_record_state_timings", {})
    recording_started_times = (
        obs_timings.get("RecordingStarted", []) + 
        obs_timings.get("RecordStateChanged", [])
    )
    
    if recording_started_times:
        video_start_time = min(recording_started_times)
    else:
        video_start_time = metadata.get("video_start_timestamp", 0)
    
    print(f"📹 视频文件: {video_file.name}")
    print(f"⏱️  视频开始时间: {video_start_time}\n")
    
    # 打开视频
    cap = cv2.VideoCapture(str(video_file))
    if not cap.isOpened():
        print("❌ 无法打开视频文件")
        return
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"🎬 视频 FPS: {fps}")
    print(f"📺 屏幕分辨率: {screen_width} x {screen_height}")
    print(f"🎥 视频分辨率: {video_width} x {video_height}")
    
    # 计算缩放比例
    scale_x = video_width / screen_width
    scale_y = video_height / screen_height
    print(f"📐 坐标缩放比例: X={scale_x:.3f}, Y={scale_y:.3f}")
    print("\n开始生成图片...\n")
    
    # 为每个 action 生成图片
    success_count = 0
    for i, action in enumerate(actions, 1):
        action_id = action.get('id', i-1)
        action_type = action.get('action', 'unknown')
        
        # 计算该 action 在视频中的时间点（取中间时刻）
        start_time = action.get('start_time', 0)
        end_time = action.get('end_time')
        if end_time is None or end_time == "":
            end_time = start_time
        mid_time = (start_time + end_time) / 2
        
        # 转换为视频帧位置
        video_time = end_time - video_start_time
        frame_number = int(video_time * fps)
        
        # 定位到该帧
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = cap.read()
        
        if not ret:
            print(f"   ⚠️  Action {action_id}: 无法读取视频帧")
            continue
        
        # 生成输出文件名
        output_filename = f"action_{action_id:03d}_{action_type}.png"
        output_path = output_dir / output_filename
        
        # 绘制标注信息
        try:
            draw_action_info(frame, action, output_path, screen_width, screen_height)
            success_count += 1
            print(f"   ✅ [{i}/{len(actions)}] {output_filename}")
        except Exception as e:
            print(f"   ❌ [{i}/{len(actions)}] {output_filename}: {e}")
    
    cap.release()
    
    # 生成索引文件
    index_file = output_dir / "index.json"
    index_data = {
        "recording_name": recording_name,
        "recording_path": str(recording_path),
        "total_actions": len(actions),
        "generated_images": success_count,
        "actions": [
            {
                "id": action.get('id'),
                "action": action.get('action'),
                "description": action.get('description'),
                "image": f"action_{action.get('id', i):03d}_{action.get('action', 'unknown')}.png",
                "coordinate": action.get('coordinate'),
                "target": action.get('target')
            }
            for i, action in enumerate(actions)
        ]
    }
    
    with open(index_file, 'w', encoding='utf-8') as f:
        json.dump(index_data, f, indent=2, ensure_ascii=False)
    
    # 生成 HTML 查看器
    html_file = output_dir / "viewer.html"
    html_content = generate_html_viewer(recording_name, len(actions))
    with open(html_file, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"\n{'='*80}")
    print(f"✅ 完成！共生成 {success_count}/{len(actions)} 张图片")
    print(f"📁 输出目录: {output_dir}")
    print(f"📄 索引文件: {index_file}")
    print(f"🌐 HTML 查看器: {html_file}")
    print(f"{'='*80}")
    print(f"\n💡 打开查看器：")
    print(f"   open {html_file}")
    print()
    
    return output_dir


def generate_all_recordings(recordings_dir=None, output_base_dir="visualize"):
    """为所有录制生成可视化"""
    if recordings_dir is None:
        recordings_dir = Path.home() / "Documents" / "AgentNetRecordings"
    else:
        recordings_dir = Path(recordings_dir)
    
    if not recordings_dir.exists():
        print(f"❌ 录制目录不存在: {recordings_dir}")
        return
    
    recordings = sorted(
        [r for r in recordings_dir.iterdir() if r.is_dir()],
        key=lambda x: x.stat().st_mtime,
        reverse=True
    )
    
    if not recordings:
        print("❌ 没有找到任何录制")
        return
    
    print(f"\n{'='*80}")
    print(f"🎨 批量生成可视化")
    print(f"📁 录制目录: {recordings_dir}")
    print(f"📁 输出目录: {output_base_dir}")
    print(f"📊 共 {len(recordings)} 个录制")
    print(f"{'='*80}")
    
    for i, recording in enumerate(recordings, 1):
        print(f"\n[{i}/{len(recordings)}] 处理: {recording.name}")
        try:
            generate_visualization_for_recording(recording, output_base_dir)
        except Exception as e:
            print(f"❌ 处理失败: {e}\n")
            continue
    
    print(f"\n{'='*80}")
    print(f"✅ 全部完成！")
    print(f"📁 查看结果: open {output_base_dir}")
    print(f"{'='*80}\n")


def main():
    if len(sys.argv) < 2:
        # 自动处理所有录制
        print("💡 未指定录制路径，将处理所有录制...")
        generate_all_recordings()
    elif sys.argv[1] == "--all":
        # 明确指定处理所有录制
        recordings_dir = sys.argv[2] if len(sys.argv) > 2 else None
        generate_all_recordings(recordings_dir)
    else:
        # 处理单个录制
        recording_path = sys.argv[1]
        output_dir = sys.argv[2] if len(sys.argv) > 2 else "visualize"
        generate_visualization_for_recording(recording_path, output_dir)


if __name__ == "__main__":
    main()
