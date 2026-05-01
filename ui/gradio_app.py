"""Gradio 主应用 - 组装所有功能 Tab"""

import json
import os

import gradio as gr

from agent.config_manager import ModelConfigManager
from ui.components.model_config_tab import build_model_config_tab
from ui.components.prompt_tab import build_prompt_tab
from ui.components.image_tab import build_image_tab
from ui.components.video_tab import build_video_tab


def load_settings(path: str = "config/settings.json") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def create_app() -> gr.Blocks:
    """创建 Gradio 应用"""
    settings = load_settings()
    config_manager = ModelConfigManager("config/models.json")

    app_config = settings.get("app", {})
    title = app_config.get("title", "AI 智能体")

    with gr.Blocks(title=title) as app:
        gr.Markdown(
            f"""# {title}
欢迎使用 AI 智能体平台。你可以配置自己的 AI 模型，生成优化提示词，以及生成图片和视频。

**功能导航**: 模型配置 | 提示词生成 | 图片生成 | 视频生成
"""
        )

        with gr.Tabs():
            build_model_config_tab(config_manager)
            build_prompt_tab(config_manager)
            build_image_tab(config_manager)
            build_video_tab(config_manager)

    return app


def launch_app(
    server_name: str = "127.0.0.1",
    server_port: int = 7860,
    share: bool = False,
):
    """启动 Gradio 应用"""
    app = create_app()
    app.queue(max_size=10)  # 启用队列以避免阻塞
    app.launch(
        server_name=server_name,
        server_port=server_port,
        share=share,
        inbrowser=True,
        theme=gr.themes.Soft(),
    )
