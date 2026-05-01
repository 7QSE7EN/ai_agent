"""提示词生成器 - 使用 LLM 将简短描述扩展为详细的生成提示词"""

import logging

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """你是一位专业的 AI 绘画和视频提示词优化专家。用户会描述他们想要生成的内容，你需要将其扩展为详细、专业的提示词。

## 优化规则:
1. **保留原意**: 不要改变用户描述的核心内容和主题
2. **丰富细节**: 补充构图、光线、色彩、风格、视角、氛围等细节
3. **使用专业描述**: 使用摄影和艺术领域的专业词汇
4. **添加质量词**: 适当添加提升质量的关键词（如 high quality, detailed, sharp focus 等）
5. **控制长度**: 提示词控制在 50-150 个英文单词

## 输出格式:
- 如果用户使用中文描述，请输出英文提示词 + 中文翻译
- 英文提示词在前，中文翻译在后，中间用空行分隔
- 英文提示词用逗号分隔关键词
- 中文翻译用自然语言描述

## 示例:
用户: 赛博朋克风格的城市夜景
输出:
cyberpunk city at night, neon lights, rain-slicked streets, towering skyscrapers, holographic advertisements, foggy atmosphere, blue and purple color palette, cinematic lighting, ultra detailed, 8k resolution, blade runner aesthetic

赛博朋克城市夜景，霓虹灯光，雨水打湿的街道，高耸的摩天大楼，全息广告，雾气弥漫，蓝紫色调，电影级照明，超精细，8K分辨率，《银翼杀手》美学风格
"""


class PromptGenerator:
    """使用 LLM 生成优化的提示词"""

    def generate(
        self,
        description: str,
        llm_manager,
        model_config: dict,
        conversation=None,
    ) -> str:
        """
        根据用户描述生成优化后的提示词

        Args:
            description: 用户的中文描述
            llm_manager: LLMManager 实例
            model_config: 选用的模型配置
            conversation: Conversation 实例（可选），用于维护对话上下文

        Returns:
            优化后的提示词文本
        """
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        if conversation:
            # 使用已有的对话上下文
            history = conversation.get_messages()
            if not any(m.get("role") == "system" for m in history):
                conversation.set_system_prompt(SYSTEM_PROMPT)
                history = conversation.get_messages()
            # 添加新消息
            conversation.add("user", description)
            messages = conversation.get_messages()
        else:
            messages.append({"role": "user", "content": description})

        try:
            response = llm_manager.chat(messages, model_config)
            if conversation:
                conversation.add("assistant", response)
            return response
        except Exception as e:
            error_msg = f"提示词生成失败: {str(e)}"
            logger.error(error_msg)
            return error_msg
