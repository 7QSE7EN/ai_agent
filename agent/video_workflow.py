"""视频工作流管理 - 参数预设模板、生成历史记录"""

import json
import time
from pathlib import Path
from typing import Optional


# ===== 视频参数预设模板 =====

VIDEO_PRESETS = {
    "custom": {
        "name": "自定义 (Custom)",
        "description": "手动调整所有参数",
        "img2vid": {"fps": 8, "num_frames": 25, "decode_chunk_size": 8},
        "txt2vid": {"fps": 8, "num_frames": 16, "steps": 50, "guidance_scale": 9.0},
        "multi": {"fps": 8, "frames_per_transition": 10},
    },
    "quick": {
        "name": "快速预览 (Quick Preview)",
        "description": "快速出结果，画质较低，适合测试",
        "img2vid": {"fps": 6, "num_frames": 14, "decode_chunk_size": 8},
        "txt2vid": {"fps": 6, "num_frames": 8, "steps": 25, "guidance_scale": 7.0},
        "multi": {"fps": 6, "frames_per_transition": 5},
    },
    "cinematic": {
        "name": "电影感 (Cinematic)",
        "description": "高帧率、高画质，适合正式输出",
        "img2vid": {"fps": 12, "num_frames": 25, "decode_chunk_size": 8},
        "txt2vid": {"fps": 10, "num_frames": 24, "steps": 60, "guidance_scale": 9.5},
        "multi": {"fps": 10, "frames_per_transition": 15},
    },
    "smooth": {
        "name": "流畅运动 (Smooth Motion)",
        "description": "帧数多、过渡平滑",
        "img2vid": {"fps": 8, "num_frames": 25, "decode_chunk_size": 8},
        "txt2vid": {"fps": 8, "num_frames": 32, "steps": 50, "guidance_scale": 9.0},
        "multi": {"fps": 8, "frames_per_transition": 20},
    },
    "animation": {
        "name": "动画风 (Animation)",
        "description": "适合动画/卡通风格",
        "img2vid": {"fps": 6, "num_frames": 16, "decode_chunk_size": 8},
        "txt2vid": {"fps": 6, "num_frames": 16, "steps": 40, "guidance_scale": 7.5},
        "multi": {"fps": 6, "frames_per_transition": 8},
    },
    "timelapse": {
        "name": "延时摄影 (Timelapse)",
        "description": "适合快节奏变化场景",
        "img2vid": {"fps": 15, "num_frames": 25, "decode_chunk_size": 8},
        "txt2vid": {"fps": 15, "num_frames": 16, "steps": 50, "guidance_scale": 8.0},
        "multi": {"fps": 15, "frames_per_transition": 6},
    },
}

PRESET_KEYS = list(VIDEO_PRESETS.keys())


def get_preset_choices() -> list[tuple[str, str]]:
    """返回预设选择列表 (显示名, key)"""
    return [(v["name"], k) for k, v in VIDEO_PRESETS.items()]


def apply_img2vid_preset(preset_key: str) -> dict:
    """应用图生视频预设"""
    preset = VIDEO_PRESETS.get(preset_key, VIDEO_PRESETS["custom"])
    return dict(preset["img2vid"])


def apply_txt2vid_preset(preset_key: str) -> dict:
    """应用文生视频预设"""
    preset = VIDEO_PRESETS.get(preset_key, VIDEO_PRESETS["custom"])
    return dict(preset["txt2vid"])


def apply_multi_preset(preset_key: str) -> dict:
    """应用多图合成预设"""
    preset = VIDEO_PRESETS.get(preset_key, VIDEO_PRESETS["custom"])
    return dict(preset["multi"])


# ===== 视频生成历史管理 =====

class VideoHistoryManager:
    """管理视频生成历史记录"""

    def __init__(self, history_path: str = "output/videos/history.json"):
        self.history_path = Path(history_path)
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_file()

    def _ensure_file(self):
        if not self.history_path.exists():
            with open(self.history_path, "w", encoding="utf-8") as f:
                json.dump({"records": []}, f, ensure_ascii=False, indent=2)

    def _load(self) -> dict:
        with open(self.history_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save(self, data: dict):
        with open(self.history_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def add_record(self, mode: str, prompt: str, params: dict, output_path: str) -> dict:
        """添加一条生成记录"""
        data = self._load()
        record = {
            "id": str(int(time.time() * 1000)),
            "mode": mode,
            "prompt": prompt[:200],
            "params": {k: str(v) if not isinstance(v, (int, float, bool)) else v for k, v in params.items()},
            "output_path": output_path,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        data["records"].insert(0, record)
        data["records"] = data["records"][:50]  # 最多保留 50 条
        self._save(data)
        return record

    def get_records(self, limit: int = 30) -> list[dict]:
        """获取最近的生成记录"""
        data = self._load()
        return data["records"][:limit]

    def get_record(self, record_id: str) -> Optional[dict]:
        """根据 ID 获取记录"""
        data = self._load()
        for r in data["records"]:
            if r["id"] == record_id:
                return r
        return None

    def delete_record(self, record_id: str) -> bool:
        """删除一条记录"""
        data = self._load()
        old_len = len(data["records"])
        data["records"] = [r for r in data["records"] if r["id"] != record_id]
        if len(data["records"]) != old_len:
            self._save(data)
            return True
        return False

    def clear_history(self):
        """清空所有记录"""
        self._save({"records": []})
