"""Tab 2: 提示词生成界面"""

import gradio as gr
from agent.conversation import Conversation
from agent.prompt_generator import PromptGenerator
from agent.llm_manager import LLMManager
from agent.config_manager import ModelConfigManager


def build_prompt_tab(config_manager: ModelConfigManager) -> gr.Tab:
    """构建提示词生成 Tab"""

    prompt_gen = PromptGenerator()
    llm_manager = LLMManager()

    def get_model_choices():
        models = config_manager.get_all()
        return [(f"{m['name']} ({m['provider']})", m["id"]) for m in models]

    def send_message(message: str, history: list, model_selection: str):
        """处理用户消息，调用 LLM 生成优化提示词"""
        if not message.strip():
            return history, ""

        if not model_selection:
            history.append({"role": "user", "content": message})
            history.append({"role": "assistant", "content": "请先在「模型配置」中添加并选择一个模型。"})
            return history, ""

        # 查找模型配置
        items = get_model_choices()
        name_to_id = {name: mid for name, mid in items}
        model_id = name_to_id.get(model_selection)
        if not model_id:
            history.append({"role": "user", "content": message})
            history.append({"role": "assistant", "content": "未找到选中的模型配置。"})
            return history, ""

        model_config = config_manager.get_by_id(model_id)
        if not model_config:
            history.append({"role": "user", "content": message})
            history.append({"role": "assistant", "content": "模型配置不存在，请重新配置。"})
            return history, ""

        # 构建对话上下文
        conv = Conversation()
        for msg in history:
            conv.add(msg["role"], msg["content"])

        # 生成优化提示词
        response = prompt_gen.generate(message, llm_manager, model_config, conv)

        # 更新 UI 显示的 history（使用 Conversation 中的最新消息）
        new_history = []
        for msg in conv.get_messages():
            if msg["role"] != "system":
                new_history.append({"role": msg["role"], "content": msg["content"]})

        return new_history, ""

    def clear_conversation():
        return [], ""

    with gr.Tab("提示词生成") as tab:
        gr.Markdown("## 提示词生成器\n描述你想要的画面或场景，AI 将为你生成适合图片/视频生成的详细提示词。")

        with gr.Row():
            with gr.Column(scale=3):
                model_dropdown = gr.Dropdown(
                    label="选择 LLM 模型",
                    choices=[name for name, _ in get_model_choices()],
                    interactive=True,
                    info="用于优化提示词的 AI 模型",
                )

                chatbot = gr.Chatbot(
                    label="对话",
                    height=450,
                    buttons=["copy"],
                )

                with gr.Row():
                    msg_input = gr.Textbox(
                        label="描述你想要的内容",
                        placeholder="例如: 一个赛博朋克风格的未来城市，霓虹灯闪烁，雨夜",
                        scale=5,
                    )
                    send_btn = gr.Button("发送", variant="primary", scale=1)

                clear_btn = gr.Button("重新开始", variant="secondary", size="sm")

        send_btn.click(
            fn=send_message,
            inputs=[msg_input, chatbot, model_dropdown],
            outputs=[chatbot, msg_input],
        )

        msg_input.submit(
            fn=send_message,
            inputs=[msg_input, chatbot, model_dropdown],
            outputs=[chatbot, msg_input],
        )

        clear_btn.click(
            fn=clear_conversation,
            outputs=[chatbot, msg_input],
        )

        # 刷新模型列表
        tab.select(fn=lambda: gr.Dropdown(choices=[name for name, _ in get_model_choices()]), outputs=[model_dropdown])

    return tab
