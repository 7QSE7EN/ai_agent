"""AI 智能体 - 程序入口"""

import json
import sys
import os

# 确保项目根目录在 Python 路径中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ui.gradio_app import launch_app


def main():
    settings_path = os.path.join(os.path.dirname(__file__), "config", "settings.json")
    try:
        with open(settings_path, "r", encoding="utf-8") as f:
            settings = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        settings = {}

    app_config = settings.get("app", {})
    port = app_config.get("port", 7860)
    share = app_config.get("share", False)

    print(f"启动 AI 智能体应用...")
    print(f"访问地址: http://127.0.0.1:{port}")
    print("按 Ctrl+C 停止")

    launch_app(
        server_port=port,
        share=share,
    )


if __name__ == "__main__":
    main()
