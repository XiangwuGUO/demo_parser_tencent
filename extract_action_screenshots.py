#!/usr/bin/env python3
"""
从录制数据中提取每个 action 的截图
- action_XXX_type.png: 使用 end_time 作为时间点
- postaction_XXX_type.png: 动作完成后的时间点（min(中间点, +2.5s, 视频末尾)）
用法: python extract_action_screenshots.py <recording_path>
"""

import json
import cv2
import os
from pathlib import Path


def extract_action_screenshots(recording_path):
    """
    为一个 recording 提取所有 action 的截图
    
    参数:
        recording_path: recording 文件夹的路径
    
    返回:
        生成的截图数量
    """
    recording_path = Path(recording_path)
    
    if not recording_path.exists():
        print(f"❌ 录制路径不存在: {recording_path}")
        return 0
    
    print(f"\n{'='*80}")
    print(f"📸 开始提取截图: {recording_path.name}")
    print(f"{'='*80}\n")
    
    # 创建输出目录
    output_dir = recording_path / "images"
    output_dir.mkdir(exist_ok=True)
    print(f"📁 输出目录: {output_dir}\n")
    
    # 读取动作数据
    complete_file = recording_path / "reduced_events_complete.jsonl"
    if not complete_file.exists():
        print(f"❌ 找不到完整数据文件: {complete_file}")
        return 0
    
    actions = []
    with open(complete_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                actions.append(json.loads(line))
    
    print(f"📊 共 {len(actions)} 个动作需要提取截图\n")
    
    # 找到视频文件
    video_file = None
    for ext in ['.mp4', '.mkv', '.avi']:
        video_files = list(recording_path.glob(f"*{ext}"))
        if video_files:
            video_file = video_files[0]
            break
    
    if not video_file:
        print("❌ 找不到视频文件")
        return 0
    
    # 读取元数据获取视频开始时间
    metadata_file = recording_path / "metadata.json"
    metadata = {}
    
    if metadata_file.exists():
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
    
    # 获取真实的视频开始时间
    obs_timings = metadata.get("obs_record_state_timings", {})
    recording_started_times = (
        obs_timings.get("OBS_WEBSOCKET_OUTPUT_STARTED", []) +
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
        return 0
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"🎬 视频 FPS: {fps}")
    print(f"🎥 视频分辨率: {video_width} x {video_height}")
    print(f"📼 总帧数: {total_frames}")
    print("\n开始提取截图...\n")
    
    # 计算视频结束时间
    video_end_time = video_start_time + (total_frames / fps)
    
    # 为每个 action 提取截图
    success_count = 0
    postaction_count = 0
    for i, action in enumerate(actions, 1):
        action_id = action.get('id', i-1)
        action_type = action.get('action', 'unknown')
        
        # 使用 end_time 作为时间点；为空时回退到 start_time
        end_time = action.get('end_time')
        if end_time is None or end_time == "":
            end_time = action.get('start_time', 0)
        
        # 转换为视频帧位置
        video_time = end_time - video_start_time
        frame_number = int(video_time * fps)
        
        # 确保帧号在有效范围内
        if frame_number < 0:
            frame_number = 0
        elif frame_number >= total_frames:
            frame_number = total_frames - 1
        
        # 定位到该帧
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = cap.read()
        
        if not ret:
            print(f"   ⚠️  [{i}/{len(actions)}] Action {action_id}: 无法读取视频帧")
            continue
        
        # 生成输出文件名
        output_filename = f"action_{action_id:03d}_{action_type}.png"
        output_path = output_dir / output_filename
        
        # 保存截图
        try:
            cv2.imwrite(str(output_path), frame)
            success_count += 1
            print(f"   ✅ [{i}/{len(actions)}] {output_filename}")
        except Exception as e:
            print(f"   ❌ [{i}/{len(actions)}] {output_filename}: {e}")
        
        # 生成后动作截图
        # 计算后动作时间点：min(中间点, 当前时间+2.5s, 视频结束时间)
        postaction_time = end_time + 2.5
        
        # 如果有下一个动作，计算中间点
        if i < len(actions):
            next_action = actions[i]
            next_start_time = next_action.get('start_time', next_action.get('end_time', 0))
            mid_point = (end_time + next_start_time) / 2
            postaction_time = min(postaction_time, mid_point)
        
        # 不超过视频结束时间
        postaction_time = min(postaction_time, video_end_time)
        
        # 转换为视频帧位置
        postaction_video_time = postaction_time - video_start_time
        postaction_frame_number = int(postaction_video_time * fps)
        
        # 确保帧号在有效范围内
        if postaction_frame_number < 0:
            postaction_frame_number = 0
        elif postaction_frame_number >= total_frames:
            postaction_frame_number = total_frames - 1
        
        # 定位到该帧
        cap.set(cv2.CAP_PROP_POS_FRAMES, postaction_frame_number)
        ret, postaction_frame = cap.read()
        
        if ret:
            postaction_filename = f"postaction_{action_id:03d}_{action_type}.png"
            postaction_path = output_dir / postaction_filename
            try:
                cv2.imwrite(str(postaction_path), postaction_frame)
                postaction_count += 1
                print(f"   ✅ [{i}/{len(actions)}] {postaction_filename}")
            except Exception as e:
                print(f"   ❌ [{i}/{len(actions)}] {postaction_filename}: {e}")
        else:
            print(f"   ⚠️  [{i}/{len(actions)}] Postaction {action_id}: 无法读取视频帧")
    
    cap.release()
    
    print(f"\n{'='*80}")
    print(f"✅ 完成！共提取 {success_count}/{len(actions)} 张动作截图")
    print(f"✅ 完成！共提取 {postaction_count}/{len(actions)} 张后动作截图")
    print(f"📁 输出目录: {output_dir}")
    print(f"{'='*80}\n")
    
    return success_count


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("用法: python extract_action_screenshots.py <recording_path>")
        print("\n示例:")
        print("  python extract_action_screenshots.py ~/Documents/AgentNetRecordings/13d1fdda-2672-4a06-805e-7f535f0057fd")
        sys.exit(1)
    
    recording_path = sys.argv[1]
    extract_action_screenshots(recording_path)
