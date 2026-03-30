#!/usr/bin/env python3
"""
MP4转WAV + Whisper语音识别批量处理脚本
"""

import os
import subprocess
import whisper
from pathlib import Path

# 配置
MODEL_NAME = "base"  # whisper模型
INPUT_DIR = Path("/usr/local/work/data1/ai/learn")
OUTPUT_AUDIO_DIR = INPUT_DIR / "wav_audio"
OUTPUT_TEXT_DIR = INPUT_DIR / "text_output"

def extract_audio(video_path: Path, audio_path: Path):
    """使用ffmpeg从视频提取音频"""
    cmd = [
        "ffmpeg",
        "-i", str(video_path),
        "-vn",                    # 不要视频
        "-acodec", "pcm_s16le",   # WAV格式
        "-ar", "16000",           # 16kHz采样率（Whisper推荐）
        "-ac", "1",               # 单声道
        "-y",                     # 覆盖已存在文件
        str(audio_path)
    ]
    subprocess.run(cmd, capture_output=True, check=True)
    print(f"  [完成] 音频提取: {audio_path.name}")

def transcribe_audio(audio_path: Path, text_path: Path, model):
    """使用Whisper进行语音识别"""
    result = model.transcribe(
        str(audio_path),
        language="zh",
        verbose=False
    )
    with open(text_path, "w", encoding="utf-8") as f:
        f.write(result["text"])
    print(f"  [完成] 语音识别: {text_path.name}")

def main():
    # 创建输出目录
    OUTPUT_AUDIO_DIR.mkdir(exist_ok=True)
    OUTPUT_TEXT_DIR.mkdir(exist_ok=True)

    # 加载Whisper模型
    print("加载 Whisper 模型...")
    model = whisper.load_model(MODEL_NAME)
    print(f"模型加载完成: {MODEL_NAME}\n")

    # 获取所有MP4文件
    mp4_files = sorted(INPUT_DIR.glob("*.mp4"))
    print(f"找到 {len(mp4_files)} 个视频文件\n")

    # 批量处理
    for i, video_path in enumerate(mp4_files, 1):
        print(f"[{i}/{len(mp4_files)}] 处理: {video_path.name}")

        # 生成输出路径
        audio_path = OUTPUT_AUDIO_DIR / f"{video_path.stem}.wav"
        text_path = OUTPUT_TEXT_DIR / f"{video_path.stem}.txt"

        # 提取音频
        extract_audio(video_path, audio_path)

        # 语音识别
        transcribe_audio(audio_path, text_path, model)

        print()

    print(f"全部处理完成！")
    print(f"  WAV音频: {OUTPUT_AUDIO_DIR}")
    print(f"  文字稿:  {OUTPUT_TEXT_DIR}")

if __name__ == "__main__":
    main()
