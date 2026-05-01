"""模型配置管理器 - 管理用户自定义的 LLM 模型配置"""

import json
import uuid
import os
from typing import Optional


class ModelConfigManager:
    """管理 models.json 中的模型配置，支持增删改查"""

    def __init__(self, config_path: str = "config/models.json"):
        self.config_path = config_path
        self._ensure_config_exists()

    def _ensure_config_exists(self):
        if not os.path.exists(self.config_path):
            os.makedirs(os.path.dirname(self.config_path), exist_ok=True)
            with open(self.config_path, "w", encoding="utf-8") as f:
                json.dump({"models": []}, f, ensure_ascii=False, indent=2)

    def _load(self) -> dict:
        with open(self.config_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save(self, data: dict):
        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def get_all(self) -> list[dict]:
        """获取所有模型配置"""
        return self._load().get("models", [])

    def get_by_id(self, model_id: str) -> Optional[dict]:
        """根据 ID 获取模型配置"""
        for m in self.get_all():
            if m.get("id") == model_id:
                return m
        return None

    def add(self, config: dict) -> dict:
        """添加模型配置，返回带 ID 的配置"""
        data = self._load()
        config["id"] = uuid.uuid4().hex[:8]
        data.setdefault("models", []).append(config)
        self._save(data)
        return config

    def update(self, model_id: str, config: dict) -> bool:
        """更新模型配置"""
        data = self._load()
        for i, m in enumerate(data.get("models", [])):
            if m.get("id") == model_id:
                config["id"] = model_id
                data["models"][i] = config
                self._save(data)
                return True
        return False

    def delete(self, model_id: str) -> bool:
        """删除模型配置"""
        data = self._load()
        models = data.get("models", [])
        new_models = [m for m in models if m.get("id") != model_id]
        if len(new_models) != len(models):
            data["models"] = new_models
            self._save(data)
            return True
        return False

    def get_providers(self) -> list[str]:
        """返回所有支持的提供商"""
        return ["openai", "anthropic", "google", "ollama", "custom"]

    def validate(self, config: dict) -> tuple[bool, str]:
        """验证模型配置的有效性"""
        required = ["name", "provider", "model_id"]
        for field in required:
            if not config.get(field):
                return False, f"缺少必填字段: {field}"

        if config["provider"] not in self.get_providers():
            return False, f"不支持的提供商: {config['provider']}"

        if config["provider"] != "ollama" and not config.get("api_key"):
            return False, "需要填写 API Key（Ollama 本地模型除外）"

        return True, "ok"
