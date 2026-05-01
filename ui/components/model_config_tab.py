"""Tab 1: 模型配置界面 - 管理 LLM 模型配置"""

import gradio as gr
from agent.config_manager import ModelConfigManager
from agent.llm_manager import LLMManager


def build_model_config_tab(config_manager: ModelConfigManager) -> gr.Tab:
    """构建模型配置 Tab"""

    llm_manager = LLMManager()

    def get_model_list() -> list:
        """获取模型名称列表用于下拉框"""
        models = config_manager.get_all()
        return [(f"{m['name']} ({m['provider']})", m["id"]) for m in models]

    def refresh_dropdown():
        items = get_model_list()
        choices = [name for name, _ in items]
        return gr.Dropdown(choices=choices, value=None)

    def on_select(selected_name: str):
        if not selected_name:
            return "", "", "", "", "", 0.7, 2048, None
        items = get_model_list()
        name_to_id = {name: mid for name, mid in items}
        model_id = name_to_id.get(selected_name)
        if not model_id:
            return "", "", "", "", "", 0.7, 2048, None
        model = config_manager.get_by_id(model_id)
        if not model:
            return "", "", "", "", "", 0.7, 2048, None
        return (
            model.get("name", ""),
            model.get("provider", "openai"),
            model.get("api_key", ""),
            model.get("api_base_url", ""),
            model.get("model_id", ""),
            model.get("temperature", 0.7),
            model.get("max_tokens", 2048),
            model.get("id"),
        )

    def on_add():
        """新增模型 - 清空表单"""
        return "", "openai", "", "", "", 0.7, 2048, None, "请填写表单后点击「保存」"

    def on_save(name, provider, api_key, api_base_url, model_id, temperature, max_tokens, editing_id):
        if not name or not model_id:
            return refresh_dropdown(), editing_id, "错误: 模型名称和模型标识符不能为空"

        config = {
            "name": name,
            "provider": provider,
            "api_key": api_key,
            "api_base_url": api_base_url,
            "model_id": model_id,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        valid, msg = config_manager.validate(config)
        if not valid:
            return refresh_dropdown(), editing_id, f"验证失败: {msg}"

        if editing_id:
            config_manager.update(editing_id, config)
            status = f"模型「{name}」已更新"
        else:
            new_config = config_manager.add(config)
            editing_id = new_config["id"]
            status = f"模型「{name}」已添加"

        return refresh_dropdown(), editing_id, status

    def on_delete(editing_id):
        if not editing_id:
            return refresh_dropdown(), None, "请先选择一个模型"
        model = config_manager.get_by_id(editing_id)
        name = model["name"] if model else editing_id
        config_manager.delete(editing_id)
        return refresh_dropdown(), None, f"模型「{name}」已删除"

    def on_test(name, provider, api_key, api_base_url, model_id, temperature, max_tokens):
        if not api_key and provider != "ollama":
            return "错误: 需要填写 API Key"
        if not model_id:
            return "错误: 需要填写模型标识符"

        config = {
            "name": name or "test",
            "provider": provider,
            "api_key": api_key,
            "api_base_url": api_base_url,
            "model_id": model_id,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        ok, msg = llm_manager.test_connection(config)
        return f"{'成功' if ok else '失败'}: {msg}"

    with gr.Tab("模型配置") as tab:
        gr.Markdown("## 模型配置管理\n在此添加和配置你的 LLM 模型，支持 OpenAI、Anthropic、Google Gemini、Ollama 本地模型和自定义 OpenAI 兼容 API。")

        # 状态存储当前编辑的模型 ID
        editing_id = gr.State(value=None)

        with gr.Row():
            # 左侧：模型列表 + 操作按钮
            with gr.Column(scale=1):
                model_dropdown = gr.Dropdown(
                    label="已配置的模型",
                    choices=[],
                    interactive=True,
                    info="选择模型进行编辑或测试",
                )
                with gr.Row():
                    add_btn = gr.Button("新增模型", variant="secondary", size="sm")
                    delete_btn = gr.Button("删除选中", variant="stop", size="sm")

            # 右侧：配置表单
            with gr.Column(scale=2):
                name_input = gr.Textbox(label="配置名称", placeholder="例如: 我的 GPT-4o", info="显示给用户的自定义名称")
                with gr.Row():
                    provider_dropdown = gr.Dropdown(
                        label="提供商",
                        choices=config_manager.get_providers(),
                        value="openai",
                        info="模型提供商/API 类型",
                    )
                    model_id_input = gr.Textbox(label="模型标识符", placeholder="例如: gpt-4o, claude-opus-4-6", info="API 中使用的 model ID")

                api_key_input = gr.Textbox(label="API Key", type="password", placeholder="sk-... 或 claude-...", info="API 访问密钥（Ollama 本地模型可不填）")
                api_base_input = gr.Textbox(label="API Base URL（可选）", placeholder="默认使用官方地址，自定义/Ollama 需要填写", info="例如: https://api.openai.com/v1 或 http://localhost:11434")

                with gr.Row():
                    temperature_slider = gr.Slider(label="Temperature", minimum=0.0, maximum=2.0, value=0.7, step=0.05)
                    max_tokens_slider = gr.Slider(label="Max Tokens", minimum=64, maximum=65536, value=2048, step=64)

        with gr.Row():
            save_btn = gr.Button("保存配置", variant="primary")
            test_btn = gr.Button("测试连接", variant="secondary")

        status_msg = gr.Markdown("")

        # 事件绑定
        tab.select(fn=refresh_dropdown, outputs=[model_dropdown])

        model_dropdown.change(
            fn=on_select,
            inputs=[model_dropdown],
            outputs=[name_input, provider_dropdown, api_key_input, api_base_input, model_id_input, temperature_slider, max_tokens_slider, editing_id],
        )

        add_btn.click(
            fn=on_add,
            outputs=[name_input, provider_dropdown, api_key_input, api_base_input, model_id_input, temperature_slider, max_tokens_slider, editing_id, status_msg],
        )

        save_btn.click(
            fn=on_save,
            inputs=[name_input, provider_dropdown, api_key_input, api_base_input, model_id_input, temperature_slider, max_tokens_slider, editing_id],
            outputs=[model_dropdown, editing_id, status_msg],
        )

        delete_btn.click(
            fn=on_delete,
            inputs=[editing_id],
            outputs=[model_dropdown, editing_id, status_msg],
        )

        test_btn.click(
            fn=on_test,
            inputs=[name_input, provider_dropdown, api_key_input, api_base_input, model_id_input, temperature_slider, max_tokens_slider],
            outputs=[status_msg],
        )

    return tab
