"""对话管理 - 维护多轮对话上下文"""

from typing import Optional


class Conversation:
    """管理单个 Tab 的多轮对话历史"""

    def __init__(self, max_history: int = 20):
        self.messages: list[dict] = []
        self.max_history = max_history

    def add(self, role: str, content: str):
        """添加一条消息"""
        self.messages.append({"role": role, "content": content})
        # 保留最近的消息，但保留 system prompt
        if len(self.messages) > self.max_history:
            # 找到第一个非 system 消息的索引
            first_non_system = 0
            for i, m in enumerate(self.messages):
                if m["role"] != "system":
                    first_non_system = i
                    break
            # 删除最早的非 system 消息对（user + assistant）
            removed = 0
            new_messages = []
            for m in self.messages:
                if m["role"] == "system":
                    new_messages.append(m)
                elif removed < (len(self.messages) - self.max_history):
                    removed += 1
                else:
                    new_messages.append(m)
            self.messages = new_messages

    def set_system_prompt(self, content: str):
        """设置或更新系统提示词"""
        self.messages = [m for m in self.messages if m["role"] != "system"]
        self.messages.insert(0, {"role": "system", "content": content})

    def get_messages(self) -> list[dict]:
        """获取所有消息（用于发送给 LLM）"""
        return self.messages.copy()

    def get_chat_history(self) -> list[dict]:
        """获取聊天历史（不含 system prompt）"""
        return [m for m in self.messages if m["role"] != "system"]

    def clear(self):
        """清空对话历史"""
        system_messages = [m for m in self.messages if m["role"] == "system"]
        self.messages = system_messages

    def last_user_message(self) -> Optional[str]:
        """获取最后一条用户消息"""
        for m in reversed(self.messages):
            if m["role"] == "user":
                return m["content"]
        return None
