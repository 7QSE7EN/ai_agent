"""Tab 3: 图片生成界面"""

import gradio as gr
from agent.image_generator import ImageGenerator, ApiImageGenerator
from agent.llm_manager import LLMManager
from agent.prompt_generator import PromptGenerator
from agent.config_manager import ModelConfigManager

# 全局生成器实例（延迟加载）
_image_gen: ImageGenerator | None = None
_api_gen: ApiImageGenerator | None = None


def get_image_gen() -> ImageGenerator:
    global _image_gen
    if _image_gen is None:
        _image_gen = ImageGenerator(output_dir="output/images")
    return _image_gen


def get_api_gen() -> ApiImageGenerator:
    global _api_gen
    if _api_gen is None:
        _api_gen = ApiImageGenerator(output_dir="output/images")
    return _api_gen


def build_image_tab(config_manager: ModelConfigManager) -> gr.Tab:
    """构建图片生成 Tab"""

    llm_manager = LLMManager()
    prompt_gen = PromptGenerator()

    def get_model_choices():
        models = config_manager.get_all()
        return [(f"{m['name']} ({m['provider']})", m["id"]) for m in models]

    def on_tool_change(tool: str):
        """切换生成工具时显示/隐藏对应控件"""
        is_local = tool == "本地模型 (Stable Diffusion)"
        is_api = tool == "API 接口 (国内)"
        return (
            gr.update(visible=is_local),   # sd_params
            gr.update(visible=is_api),      # api_params
        )

    def optimize_prompt(description: str, model_selection: str):
        """使用 LLM 优化提示词"""
        if not description.strip():
            return description, "请输入描述内容"

        if not model_selection:
            return description, "请先选择 LLM 模型"

        items = get_model_choices()
        name_to_id = {name: mid for name, mid in items}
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

    def generate_image_local(prompt, negative_prompt, steps, guidance_scale, seed, width, height):
        """本地模型生成图片"""
        if not prompt.strip():
            return None, "请输入提示词"

        try:
            gen = get_image_gen()
            image, filepath = gen.generate(
                prompt=prompt,
                negative_prompt=negative_prompt,
                steps=steps,
                guidance_scale=guidance_scale,
                seed=seed,
                width=width,
                height=height,
            )
            return image, f"图片已生成并保存到: {filepath}"
        except Exception as e:
            return None, f"生成失败: {str(e)}"

    def generate_image_api(prompt, api_base_url, api_key, model_id, size):
        """API 生成图片"""
        if not prompt.strip():
            return None, "请输入提示词"
        if not api_key:
            return None, "请输入 API Key"
        if not api_base_url:
            return None, "请输入 API 地址"
        if not model_id:
            return None, "请输入模型名称"

        try:
            gen = get_api_gen()
            image, filepath = gen.generate(
                prompt=prompt,
                api_base_url=api_base_url,
                api_key=api_key,
                model_id=model_id,
                size=size,
            )
            return image, f"图片已生成并保存到: {filepath}"
        except Exception as e:
            return None, f"API 调用失败: {str(e)}"

    def generate_image(tool, prompt, neg_prompt, steps, guidance, seed, width, height,
                       api_base_url, api_key, api_model_id, size):
        """统一生成入口"""
        if tool == "本地模型 (Stable Diffusion)":
            return generate_image_local(prompt, neg_prompt, steps, guidance, seed, width, height)
        else:
            return generate_image_api(prompt, api_base_url, api_key, api_model_id, size)

    def refine_and_regenerate(
        prompt, feedback, negative_prompt, steps, guidance_scale, seed, width, height, model_selection
    ):
        """根据用户反馈修改提示词并重新生成（仅本地模型）"""
        if not feedback.strip():
            return None, prompt, "请输入修改意见"

        if model_selection:
            items = get_model_choices()
            name_to_id = {name: mid for name, mid in items}
            model_id = name_to_id.get(model_selection)
            if model_id:
                model_config = config_manager.get_by_id(model_id)
                if model_config:
                    from agent.conversation import Conversation
                    conv = Conversation()
                    conv.set_system_prompt("""你是提示词优化专家。用户会给出一个当前的提示词和修改意见，请根据修改意见调整提示词。
只输出调整后的英文提示词，不要输出解释或其他内容。""")
                    conv.add("user", f"当前提示词: {prompt}\n\n修改意见: {feedback}\n\n请输出修改后的提示词:")
                    try:
                        response = llm_manager.chat(conv.get_messages(), model_config)
                        prompt = response.strip()
                    except Exception:
                        pass

        try:
            gen = get_image_gen()
            new_seed = seed + 1 if seed >= 0 else 42
            image, filepath = gen.generate(
                prompt=prompt,
                negative_prompt=negative_prompt,
                steps=steps,
                guidance_scale=guidance_scale,
                seed=new_seed,
                width=width,
                height=height,
            )
            return image, prompt, f"已根据反馈重新生成，保存到: {filepath}"
        except Exception as e:
            return None, prompt, f"生成失败: {str(e)}"

    with gr.Tab("图片生成") as tab:
        gr.Markdown("## 图片生成\n选择生成工具：本地模型（需下载 Stable Diffusion）或 API 接口（国内 API，无需外网）。")

        with gr.Row():
            # 左侧控制面板
            with gr.Column(scale=2):
                tool_radio = gr.Radio(
                    label="生成工具",
                    choices=["本地模型 (Stable Diffusion)", "API 接口 (国内)"],
                    value="本地模型 (Stable Diffusion)",
                    info="本地模型需要下载 Stable Diffusion（需外网），API 接口通过国内 API 调用生成",
                )

                with gr.Row():
                    model_dropdown = gr.Dropdown(
                        label="LLM 模型（用于优化提示词，可选）",
                        choices=[name for name, _ in get_model_choices()],
                        interactive=True,
                    )
                    optimize_btn = gr.Button("用 AI 优化提示词", variant="secondary", size="sm")

                prompt_input = gr.Textbox(
                    label="提示词 (Prompt)",
                    placeholder="输入英文提示词或中文描述...",
                    lines=3,
                    info="支持中文描述（搭配上方 LLM 模型自动优化）或直接输入英文提示词",
                )

                # 本地模型参数
                sd_params = gr.Group(visible=True)
                with sd_params:
                    with gr.Row():
                        with gr.Column():
                            steps_slider = gr.Slider(label="推理步数", minimum=10, maximum=50, value=30, step=1)
                            guidance_slider = gr.Slider(label="引导强度 (CFG)", minimum=1.0, maximum=15.0, value=7.5, step=0.5)
                        with gr.Column():
                            seed_input = gr.Number(label="随机种子 (-1 为随机)", value=42, precision=0)
                            neg_prompt_input = gr.Textbox(
                                label="负向提示词",
                                value="blurry, bad quality, distorted, deformed, ugly, low resolution",
                                lines=2,
                            )

                # API 参数
                api_params = gr.Group(visible=False)
                with api_params:
                    api_base_input = gr.Textbox(
                        label="API 地址",
                        value="https://api.siliconflow.cn/v1",
                        placeholder="例如: https://api.siliconflow.cn/v1",
                        info="国内 API 地址，如 SiliconFlow、智谱、百度文心等",
                    )
                    api_key_input = gr.Textbox(
                        label="API Key",
                        type="password",
                        placeholder="sk-...",
                        info="API 访问密钥",
                    )
                    with gr.Row():
                        api_model_input = gr.Textbox(
                            label="模型名称",
                            value="black-forest-labs/FLUX.1-dev",
                            placeholder="例如: black-forest-labs/FLUX.1-dev",
                            scale=2,
                        )
                        api_size_dropdown = gr.Dropdown(
                            label="图片尺寸",
                            choices=ApiImageGenerator.SIZES,
                            value="1024x1024",
                            scale=1,
                        )

                with gr.Row():
                    width_slider = gr.Slider(label="宽度", minimum=256, maximum=1280, value=1024, step=64, visible=False)
                    height_slider = gr.Slider(label="高度", minimum=256, maximum=1280, value=1024, step=64, visible=False)

                generate_btn = gr.Button("生成图片", variant="primary")

                # 迭代修改区域（仅本地模型可用）
                gr.Markdown("---\n### 修改优化\n不满意？输入修改意见进行重新生成。")
                with gr.Row():
                    feedback_input = gr.Textbox(
                        label="修改意见",
                        placeholder="例如: 让天空变得更暗，增加更多烟雾效果",
                        scale=4,
                    )
                    refine_btn = gr.Button("根据意见重新生成", variant="secondary", scale=2)

            # 右侧输出
            with gr.Column(scale=3):
                output_image = gr.Image(label="生成的图片", type="pil", height=500)
                status_msg = gr.Markdown("")

        # 事件绑定
        tool_radio.change(
            fn=on_tool_change,
            inputs=[tool_radio],
            outputs=[sd_params, api_params],
        )

        optimize_btn.click(
            fn=optimize_prompt,
            inputs=[prompt_input, model_dropdown],
            outputs=[prompt_input, status_msg],
        )

        generate_btn.click(
            fn=generate_image,
            inputs=[tool_radio, prompt_input, neg_prompt_input, steps_slider,
                    guidance_slider, seed_input, width_slider, height_slider,
                    api_base_input, api_key_input, api_model_input, api_size_dropdown],
            outputs=[output_image, status_msg],
        )

        refine_btn.click(
            fn=refine_and_regenerate,
            inputs=[prompt_input, feedback_input, neg_prompt_input, steps_slider,
                    guidance_slider, seed_input, width_slider, height_slider, model_dropdown],
            outputs=[output_image, prompt_input, status_msg],
        )

        tab.select(fn=lambda: gr.Dropdown(choices=[name for name, _ in get_model_choices()]), outputs=[model_dropdown])

    return tab