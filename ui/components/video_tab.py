"""Tab 4: 视频生成界面 - 视频工作流优化版"""

import os
import gradio as gr
from agent.video_generator import VideoGenerator
from agent.video_workflow import (
    get_preset_choices,
    apply_img2vid_preset,
    apply_txt2vid_preset,
    apply_multi_preset,
    VideoHistoryManager,
    PRESET_KEYS,
)
from agent.llm_manager import LLMManager
from agent.prompt_generator import PromptGenerator
from agent.config_manager import ModelConfigManager

_video_gen: VideoGenerator | None = None
_history_mgr = VideoHistoryManager("output/videos/history.json")


def get_video_gen() -> VideoGenerator:
    global _video_gen
    if _video_gen is None:
        _video_gen = VideoGenerator(output_dir="output/videos")
    return _video_gen


def build_video_tab(config_manager: ModelConfigManager) -> gr.Tab:
    """构建视频生成 Tab"""

    llm_manager = LLMManager()
    prompt_gen = PromptGenerator()

    def get_model_choices():
        models = config_manager.get_all()
        return [(f"{m['name']} ({m['provider']})", m["id"]) for m in models]

    # ---- 预设相关 ----

    def on_preset_change(preset_key: str):
        """预设切换：更新各子 Tab 的参数滑块"""
        if preset_key not in PRESET_KEYS:
            preset_key = "custom"

        img2vid = apply_img2vid_preset(preset_key)
        txt2vid = apply_txt2vid_preset(preset_key)
        multi = apply_multi_preset(preset_key)

        return (
            img2vid["fps"],
            img2vid["num_frames"],
            txt2vid["fps"],
            txt2vid["num_frames"],
            txt2vid["steps"],
            txt2vid["guidance_scale"],
            multi["fps"],
            multi["frames_per_transition"],
        )

    # ---- 提示词优化 ----

    def optimize_prompt(description: str, model_selection: str):
        """使用 LLM 优化提示词"""
        if not description.strip():
            return description, "请输入描述内容"
        if not model_selection:
            return description, "请先在「模型配置」中添加并选择一个模型"

        choices = get_model_choices()
        name_to_id = {name: mid for name, mid in choices}
        model_id = name_to_id.get(model_selection)
        if not model_id:
            return description, "未找到模型配置"

        model_config = config_manager.get_by_id(model_id)
        if not model_config:
            return description, "模型配置不存在"

        try:
            response = prompt_gen.generate(description, llm_manager, model_config)
            parts = response.split("\n\n", 1)
            en_prompt = parts[0].strip() if parts else response
            return en_prompt, "提示词已优化"
        except Exception as e:
            return description, f"优化失败: {str(e)}"

    # ---- 图生视频 ----

    def img2vid(image, fps, num_frames, seed):
        if image is None:
            return None, "请先上传一张图片"
        try:
            gen = get_video_gen()
            video_path = gen.image_to_video(
                image_path=image,
                fps=int(fps),
                num_frames=int(num_frames),
                seed=int(seed),
            )
            # 记录历史
            _history_mgr.add_record("img2vid", f"[图片] {os.path.basename(image)}", {
                "fps": fps, "num_frames": num_frames, "seed": seed,
            }, video_path)
            return video_path, f"视频已生成: {video_path}"
        except Exception as e:
            return None, f"生成失败: {str(e)}"

    def batch_img2vid(image, fps, num_frames, seeds_text):
        """批量图生视频"""
        if image is None:
            return None, "请先上传一张图片"
        if not seeds_text.strip():
            return None, "请输入种子值（逗号分隔）"

        try:
            seeds = [int(s.strip()) for s in seeds_text.split(",") if s.strip()]
        except ValueError:
            return None, "种子格式错误，请输入逗号分隔的数字"

        if not seeds:
            return None, "未解析到有效的种子值"

        gen = get_video_gen()
        last_video = None
        status_parts = []
        total = len(seeds)

        for i, seed in enumerate(seeds):
            try:
                status_parts.append(f"[{i+1}/{total}] 种子 {seed} 生成中...")
                video_path = gen.image_to_video(
                    image_path=image,
                    fps=int(fps),
                    num_frames=int(num_frames),
                    seed=int(seed),
                )
                _history_mgr.add_record("img2vid", f"[批量-图片] {os.path.basename(image)}", {
                    "fps": fps, "num_frames": num_frames, "seed": seed,
                }, video_path)
                last_video = video_path
                status_parts[-1] = f"[{i+1}/{total}] 种子 {seed}: 完成"
            except Exception as e:
                status_parts[-1] = f"[{i+1}/{total}] 种子 {seed}: 失败 - {str(e)}"

        return last_video, "\n".join(status_parts)

    # ---- 文生视频 ----

    def txt2vid(prompt, num_frames, steps, guidance_scale, seed, fps):
        if not prompt.strip():
            return None, "请输入文本描述"
        try:
            gen = get_video_gen()
            video_path = gen.text_to_video(
                prompt=prompt,
                num_frames=int(num_frames),
                steps=int(steps),
                guidance_scale=float(guidance_scale),
                seed=int(seed),
                fps=int(fps),
            )
            _history_mgr.add_record("txt2vid", prompt, {
                "fps": fps, "num_frames": num_frames, "steps": steps,
                "guidance_scale": guidance_scale, "seed": seed,
            }, video_path)
            return video_path, f"视频已生成: {video_path}"
        except Exception as e:
            return None, f"生成失败: {str(e)}"

    def batch_txt2vid(prompt, num_frames, steps, guidance_scale, seeds_text, fps):
        """批量文生视频"""
        if not prompt.strip():
            return None, "请输入文本描述"
        if not seeds_text.strip():
            return None, "请输入种子值（逗号分隔）"

        try:
            seeds = [int(s.strip()) for s in seeds_text.split(",") if s.strip()]
        except ValueError:
            return None, "种子格式错误"

        if not seeds:
            return None, "未解析到有效的种子值"

        gen = get_video_gen()
        last_video = None
        status_parts = []
        total = len(seeds)

        for i, seed in enumerate(seeds):
            try:
                status_parts.append(f"[{i+1}/{total}] 种子 {seed} 生成中...")
                video_path = gen.text_to_video(
                    prompt=prompt,
                    num_frames=int(num_frames),
                    steps=int(steps),
                    guidance_scale=float(guidance_scale),
                    seed=int(seed),
                    fps=int(fps),
                )
                _history_mgr.add_record("txt2vid", f"[批量] {prompt[:80]}", {
                    "fps": fps, "num_frames": num_frames, "steps": steps,
                    "guidance_scale": guidance_scale, "seed": seed,
                }, video_path)
                last_video = video_path
                status_parts[-1] = f"[{i+1}/{total}] 种子 {seed}: 完成"
            except Exception as e:
                status_parts[-1] = f"[{i+1}/{total}] 种子 {seed}: 失败 - {str(e)}"

        return last_video, "\n".join(status_parts)

    # ---- 多图合成 ----

    def multi_img2vid(images, fps, frames_per_transition):
        if not images or len(images) < 2:
            return None, "请至少上传 2 张图片"
        try:
            gen = get_video_gen()
            video_path = gen.images_to_video(
                image_paths=list(images),
                fps=int(fps),
                frames_per_transition=int(frames_per_transition),
            )
            _history_mgr.add_record("multi", f"[{len(images)}张图片合成]", {
                "fps": fps, "frames_per_transition": frames_per_transition,
            }, video_path)
            return video_path, f"视频已生成: {video_path}"
        except Exception as e:
            return None, f"生成失败: {str(e)}"

    # ---- 历史管理 ----

    def refresh_history():
        """刷新历史列表"""
        records = _history_mgr.get_records(limit=30)
        if not records:
            choices = []
        else:
            choices = []
            for r in records:
                mode_tag = {"img2vid": "图", "txt2vid": "文", "multi": "多"}.get(r["mode"], r["mode"])
                label = f"[{mode_tag}] {r['timestamp']} - {r['prompt'][:50]}"
                choices.append((label, r["id"]))
        return gr.Dropdown(choices=choices, value=None)

    def show_history_detail(record_id: str):
        """显示历史详情"""
        if not record_id:
            return "", "请选择一条记录"

        record = _history_mgr.get_record(record_id)
        if not record:
            return "", "记录不存在"

        mode_names = {"img2vid": "图生视频", "txt2vid": "文生视频", "multi": "多图合成"}
        mode_text = mode_names.get(record["mode"], record["mode"])

        detail = f"""**生成方式**: {mode_text}
**时间**: {record['timestamp']}
**提示词**: {record['prompt']}
**参数**: {record['params']}
**输出路径**: `{record['output_path']}`

> 视频文件: {record['output_path']}
"""
        video_path = record["output_path"]
        if os.path.exists(video_path):
            return detail, video_path
        else:
            return detail + "\n> ⚠️ 视频文件已不存在", None

    def delete_history_record(record_id: str):
        """删除历史记录"""
        if not record_id:
            return refresh_history(), "请先选择一条记录"
        _history_mgr.delete_record(record_id)
        return refresh_history(), "记录已删除"

    # ================================================================
    # UI 布局
    # ================================================================

    with gr.Tab("视频生成") as tab:
        gr.Markdown("## 视频生成工作流\n支持图生视频、文生视频和多图合成视频。使用预设模板快速调整参数，支持 AI 优化提示词和批量生成。")

        # ---- 全局预设选择 ----
        with gr.Row():
            preset_dropdown = gr.Dropdown(
                label="参数预设模板",
                choices=[name for name, _ in get_preset_choices()],
                value="custom",
                interactive=True,
                info="选择预设自动填充参数，然后可手动微调",
                scale=2,
            )
            preset_desc = gr.Markdown(
                value=f"*{dict(get_preset_choices()).get('custom', '自定义')}*",
                scale=3,
            )

        # ---- 子 Tab ----
        with gr.Tabs():
            # ================== 子 Tab 1: 图生视频 ==================
            with gr.Tab("图生视频"):
                gr.Markdown("上传一张图片，AI 将生成一段短视频。使用 Stable Video Diffusion 模型。")

                with gr.Row():
                    with gr.Column(scale=1):
                        input_image = gr.Image(label="上传图片", type="filepath")

                        img2vid_fps = gr.Slider(label="帧率 (FPS)", minimum=4, maximum=30, value=8, step=1)
                        img2vid_frames = gr.Slider(label="生成帧数", minimum=14, maximum=25, value=25, step=1)
                        seed_input = gr.Number(label="随机种子", value=42, precision=0)

                        # 批量生成
                        gr.Markdown("##### 批量生成")
                        batch_seeds_img = gr.Textbox(
                            label="批量种子（逗号分隔）",
                            placeholder="例如: 42, 100, 200, 300",
                            info="输入多个种子值，依次生成视频",
                        )

                        with gr.Row():
                            generate_img2vid_btn = gr.Button("生成视频", variant="primary")
                            batch_img2vid_btn = gr.Button("批量生成", variant="secondary", size="sm")

                    with gr.Column(scale=2):
                        output_video = gr.Video(label="生成的视频", height=400)
                        status_msg = gr.Markdown("")

                generate_img2vid_btn.click(
                    fn=img2vid,
                    inputs=[input_image, img2vid_fps, img2vid_frames, seed_input],
                    outputs=[output_video, status_msg],
                )
                batch_img2vid_btn.click(
                    fn=batch_img2vid,
                    inputs=[input_image, img2vid_fps, img2vid_frames, batch_seeds_img],
                    outputs=[output_video, status_msg],
                )

            # ================== 子 Tab 2: 文生视频 ==================
            with gr.Tab("文生视频"):
                gr.Markdown("输入文本描述，AI 将生成对应的视频。使用 ModelScope Text-to-Video 模型。")

                with gr.Row():
                    with gr.Column(scale=1):
                        with gr.Row():
                            model_dropdown = gr.Dropdown(
                                label="LLM 模型（用于优化提示词，可选）",
                                choices=[name for name, _ in get_model_choices()],
                                interactive=True,
                                scale=3,
                            )
                            optimize_btn = gr.Button("AI 优化", variant="secondary", size="sm", scale=1)

                        txt_prompt = gr.Textbox(
                            label="视频描述",
                            placeholder="例如: A beautiful sunset over the ocean with waves gently crashing on the shore",
                            lines=3,
                        )
                        with gr.Row():
                            txt_num_frames = gr.Slider(label="生成帧数", minimum=8, maximum=32, value=16, step=1)
                            txt_fps = gr.Slider(label="帧率 (FPS)", minimum=4, maximum=24, value=8, step=1)
                        with gr.Row():
                            txt_steps = gr.Slider(label="推理步数", minimum=10, maximum=100, value=50, step=1)
                            txt_guidance = gr.Slider(label="引导强度", minimum=1.0, maximum=20.0, value=9.0, step=0.5)
                        txt_seed = gr.Number(label="随机种子", value=42, precision=0)

                        # 批量生成
                        gr.Markdown("##### 批量生成")
                        batch_seeds_txt = gr.Textbox(
                            label="批量种子（逗号分隔）",
                            placeholder="例如: 42, 100, 200",
                            info="输入多个种子值，依次生成视频",
                        )

                        with gr.Row():
                            generate_txt2vid_btn = gr.Button("生成视频", variant="primary")
                            batch_txt2vid_btn = gr.Button("批量生成", variant="secondary", size="sm")

                    with gr.Column(scale=2):
                        txt_output_video = gr.Video(label="生成的视频", height=400)
                        txt_status_msg = gr.Markdown("")

                optimize_btn.click(
                    fn=optimize_prompt,
                    inputs=[txt_prompt, model_dropdown],
                    outputs=[txt_prompt, txt_status_msg],
                )
                generate_txt2vid_btn.click(
                    fn=txt2vid,
                    inputs=[txt_prompt, txt_num_frames, txt_steps, txt_guidance, txt_seed, txt_fps],
                    outputs=[txt_output_video, txt_status_msg],
                )
                batch_txt2vid_btn.click(
                    fn=batch_txt2vid,
                    inputs=[txt_prompt, txt_num_frames, txt_steps, txt_guidance, batch_seeds_txt, txt_fps],
                    outputs=[txt_output_video, txt_status_msg],
                )

            # ================== 子 Tab 3: 多图生视频 ==================
            with gr.Tab("多图生视频"):
                gr.Markdown("上传多张图片，AI 将在图片之间添加过渡效果并合成为视频。无需 GPU 上的 AI 模型，仅使用图像处理。")

                with gr.Row():
                    with gr.Column(scale=1):
                        multi_images = gr.Files(label="上传多张图片", file_types=["image"])
                        multi_fps = gr.Slider(label="帧率 (FPS)", minimum=4, maximum=30, value=8, step=1)
                        transition_frames = gr.Slider(label="过渡帧数", minimum=5, maximum=60, value=10, step=1)
                        generate_multi_btn = gr.Button("合成视频", variant="primary")

                    with gr.Column(scale=2):
                        multi_output_video = gr.Video(label="合成的视频", height=400)
                        multi_status_msg = gr.Markdown("")

                generate_multi_btn.click(
                    fn=multi_img2vid,
                    inputs=[multi_images, multi_fps, transition_frames],
                    outputs=[multi_output_video, multi_status_msg],
                )

            # ================== 子 Tab 4: 生成历史 ==================
            with gr.Tab("生成历史"):
                gr.Markdown("查看和管理视频生成历史记录。")

                with gr.Row():
                    with gr.Column(scale=1):
                        history_dropdown = gr.Dropdown(
                            label="历史记录",
                            choices=[],
                            interactive=True,
                            info="选择一条记录查看详情",
                        )
                        with gr.Row():
                            refresh_btn = gr.Button("刷新列表", variant="secondary", size="sm")
                            delete_history_btn = gr.Button("删除选中", variant="stop", size="sm")
                        clear_history_btn = gr.Button("清空全部历史", variant="stop", size="sm")

                    with gr.Column(scale=2):
                        history_detail = gr.Markdown("选择一条记录查看详情")
                        history_video = gr.Video(label="历史视频", height=400)
                        history_status = gr.Markdown("")

                refresh_btn.click(
                    fn=refresh_history,
                    outputs=[history_dropdown],
                )
                history_dropdown.change(
                    fn=show_history_detail,
                    inputs=[history_dropdown],
                    outputs=[history_detail, history_video],
                )
                delete_history_btn.click(
                    fn=delete_history_record,
                    inputs=[history_dropdown],
                    outputs=[history_dropdown, history_status],
                )
                clear_history_btn.click(
                    fn=lambda: (gr.Dropdown(choices=[], value=None), "历史已清空"),
                    outputs=[history_dropdown, history_status],
                ).then(
                    fn=lambda: _history_mgr.clear_history(),
                )

        # ---- 预设事件绑定 ----
        def update_preset_desc(preset_key: str):
            from agent.video_workflow import VIDEO_PRESETS
            preset = VIDEO_PRESETS.get(preset_key, VIDEO_PRESETS["custom"])
            return f"*{preset['description']}*"

        preset_dropdown.change(
            fn=on_preset_change,
            inputs=[preset_dropdown],
            outputs=[img2vid_fps, img2vid_frames, txt_fps, txt_num_frames,
                     txt_steps, txt_guidance, multi_fps, transition_frames],
        ).then(
            fn=update_preset_desc,
            inputs=[preset_dropdown],
            outputs=[preset_desc],
        )

        # ---- Tab 切换时刷新模型下拉 ----
        tab.select(
            fn=lambda: gr.update(choices=[name for name, _ in get_model_choices()]),
            outputs=[model_dropdown],
        )

    return tab
