"""统一 LLM 接口 - 适配器模式支持多提供商"""

import json
import logging
from typing import Optional, Generator

logger = logging.getLogger(__name__)


class LLMManager:
    """统一 LLM 调用接口，支持 OpenAI / Anthropic / Google / Ollama / Custom"""

    def chat(self, messages: list[dict], model_config: dict) -> str:
        """发送聊天请求并返回文本响应"""
        provider = model_config.get("provider", "openai")
        model_id = model_config.get("model_id", "")

        print(f"\n{'='*60}")
        print(f"[LLM 请求] 提供商: {provider} | 模型: {model_id}")
        print(f"[LLM 请求] 消息数: {len(messages)}")
        for i, msg in enumerate(messages):
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            preview = content[:200] + "..." if len(content) > 200 else content
            print(f"  [{i}]{role}: {preview}")
        print(f"{'='*60}\n")

        if provider == "openai":
            response = self._chat_openai(messages, model_config)
        elif provider == "anthropic":
            response = self._chat_anthropic(messages, model_config)
        elif provider == "google":
            response = self._chat_google(messages, model_config)
        elif provider == "ollama":
            response = self._chat_ollama(messages, model_config)
        elif provider == "custom":
            response = self._chat_custom(messages, model_config)
        else:
            raise ValueError(f"不支持的提供商: {provider}")

        print(f"\n{'='*60}")
        print(f"[LLM 响应] 提供商: {provider} | 模型: {model_id}")
        preview = response[:500] + "..." if len(response) > 500 else response
        print(f"{preview}")
        print(f"{'='*60}\n")

        return response

    def test_connection(self, model_config: dict) -> tuple[bool, str]:
        """测试模型连接是否可用"""
        try:
            test_messages = [{"role": "user", "content": "你好，请用'连接成功'回复我。"}]
            response = self.chat(test_messages, model_config)
            return True, f"连接成功: {response[:100]}"
        except Exception as e:
            return False, f"连接失败: {str(e)}"

    def _get_params(self, config: dict) -> dict:
        return {
            "temperature": config.get("temperature", 0.7),
            "max_tokens": config.get("max_tokens", 2048),
        }

    def _chat_openai(self, messages: list[dict], config: dict) -> str:
        import openai
        client = openai.OpenAI(
            api_key=config.get("api_key", ""),
            base_url=config.get("api_base_url") or None,
        )
        params = self._get_params(config)
        response = client.chat.completions.create(
            model=config["model_id"],
            messages=messages,
            temperature=params["temperature"],
            max_tokens=params["max_tokens"],
        )
        return response.choices[0].message.content or ""

    def _chat_anthropic(self, messages: list[dict], config: dict) -> str:
        import anthropic
        # 提取 system prompt
        system_msg = ""
        chat_messages = []
        for m in messages:
            if m["role"] == "system":
                system_msg = m["content"]
            else:
                chat_messages.append(m)

        client = anthropic.Anthropic(api_key=config.get("api_key", ""))
        params = self._get_params(config)
        kwargs = {
            "model": config["model_id"],
            "messages": chat_messages,
            "max_tokens": params["max_tokens"],
        }
        if system_msg:
            kwargs["system"] = system_msg
        response = client.messages.create(**kwargs)
        return response.content[0].text

    def _chat_google(self, messages: list[dict], config: dict) -> str:
        import google.generativeai as genai
        genai.configure(api_key=config.get("api_key", ""))

        model = genai.GenerativeModel(config["model_id"])
        params = self._get_params(config)

        # 转换消息格式
        contents = []
        for m in messages:
            role = "user" if m["role"] in ("user", "system") else "model"
            contents.append({"role": role, "parts": [m["content"]]})

        generation_config = {
            "temperature": params["temperature"],
            "max_output_tokens": params["max_tokens"],
        }
        response = model.generate_content(
            contents,
            generation_config=genai.types.GenerationConfig(**generation_config),
        )
        return response.text or ""

    def _chat_ollama(self, messages: list[dict], config: dict) -> str:
        import json
        import urllib.request

        base_url = config.get("api_base_url", "http://localhost:11434")
        url = f"{base_url}/api/chat"
        params = self._get_params(config)

        payload = json.dumps({
            "model": config["model_id"],
            "messages": messages,
            "options": {
                "temperature": params["temperature"],
                "num_predict": params["max_tokens"],
            },
            "stream": False,
        }).encode("utf-8")

        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            return result.get("message", {}).get("content", "")

    def _chat_custom(self, messages: list[dict], config: dict) -> str:
        # OpenAI 兼容协议的自定义 API
        import openai
        client = openai.OpenAI(
            api_key=config.get("api_key", ""),
            base_url=config.get("api_base_url"),
        )
        params = self._get_params(config)
        response = client.chat.completions.create(
            model=config["model_id"],
            messages=messages,
            temperature=params["temperature"],
            max_tokens=params["max_tokens"],
        )
        return response.choices[0].message.content or ""
