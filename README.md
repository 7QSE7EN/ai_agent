# AI 智能体 - AI Agent

基于 Python + Gradio 的 AI 智能体应用，提供自定义多源大模型配置、提示词生成、图片生成和视频生成 4 大功能。

## 功能

1. **模型配置管理** - 支持配置 OpenAI、Anthropic (Claude)、Google (Gemini)、Ollama 本地模型、自定义 OpenAI 兼容 API
2. **提示词生成** - 通过 LLM 将简短描述扩展为详细的图片/视频提示词，支持多轮对话优化
3. **图片生成** - 基于 Stable Diffusion XL 自研图片生成，支持迭代优化（根据反馈修改提示词并重新生成）
4. **视频生成** - 支持图生视频 (SVD)、文生视频 (ModelScope T2V)、多图合成视频（含过渡效果）

## 系统要求

- Python 3.10+
- NVIDIA GPU (CUDA 12+), 建议 8GB+ 显存（无 GPU 可 CPU 运行，速度较慢）
- FFmpeg (用于视频合成)

## 安装

```bash
pip install -r requirements.txt
```

## 启动

```bash
python main.py
```

浏览器访问 `http://127.0.0.1:7860`

## 项目结构

```
├── main.py                          # 程序入口，加载配置并启动 Gradio 应用
├── requirements.txt                 # Python 依赖清单
├── config/
│   ├── settings.json                # 应用全局配置（端口、默认参数等）
│   └── models.json                  # 用户自定义模型配置列表
├── agent/
│   ├── __init__.py
│   ├── config_manager.py            # 模型配置管理器（增删改查 + 验证）
│   ├── llm_manager.py               # 统一 LLM 接口（适配器模式，支持5大提供商）
│   ├── conversation.py              # 对话上下文管理器（多轮对话历史维护）
│   ├── prompt_generator.py          # 提示词生成器（LLM 扩展简短描述为详细提示词）
│   ├── image_generator.py           # 图片生成器（SDXL Pipeline，延迟加载）
│   └── video_generator.py           # 视频生成器（SVD img2vid / ModelScope txt2vid / 多图合成）
├── ui/
│   ├── __init__.py
│   ├── gradio_app.py                # Gradio 主应用（组装所有 Tab）
│   └── components/
│       ├── __init__.py
│       ├── model_config_tab.py      # Tab 1: 模型配置界面
│       ├── prompt_tab.py            # Tab 2: 提示词生成界面（ChatBot 对话）
│       ├── image_tab.py             # Tab 3: 图片生成界面（含迭代优化）
│       └── video_tab.py             # Tab 4: 视频生成界面（3 个子 Tab）
└── output/
    ├── images/                      # 生成的图片输出目录
    └── videos/                      # 生成的视频输出目录
```

## 模块说明

### 模型配置管理 (`agent/config_manager.py`)

支持 5 种提供商类型，配置存储在 `config/models.json`:
- `openai` - OpenAI API (GPT-4o, GPT-4, GPT-3.5 等)
- `anthropic` - Anthropic API (Claude)
- `google` - Google Gemini API
- `ollama` - Ollama 本地模型（无需 API Key）
- `custom` - 自定义 OpenAI 兼容 API

配置验证规则：
- 必填字段: name, provider, model_id
- OpenAI/Anthropic/Google/Custom 需要填写 API Key
- Ollama 本地模型不需要 API Key

### 统一 LLM 接口 (`agent/llm_manager.py`)

适配器模式设计，统一 `chat(messages, model_config) -> str` 调用接口:
- `_chat_openai` - OpenAI SDK 调用
- `_chat_anthropic` - Anthropic SDK 调用（支持 system prompt 提取）
- `_chat_google` - Google GenerativeAI SDK 调用（含消息格式转换）
- `_chat_ollama` - HTTP API 直接调用（urllib）
- `_chat_custom` - OpenAI 兼容协议 API 调用

提供 `test_connection()` 方法用于连接测试。

### 提示词生成 (`agent/prompt_generator.py`)

通过专业 system prompt 引导 LLM 将简短描述扩展为详细提示词:
- 保留原意，丰富构图/光线/色彩/风格/视角/氛围等细节
- 输出英文关键词 + 中文翻译
- 支持 Conversation 多轮对话上下文

### 图片生成 (`agent/image_generator.py`)

基于 diffusers Stable Diffusion XL Pipeline:
- 首次生成时延迟加载模型（后续复用）
- 支持负向提示词、CFG 引导强度、随机种子等参数
- 自动启用 attention slicing 和 model CPU offload 优化显存
- 图片输出到 `output/images/` 目录
- `unload()` 方法释放显存

### 视频生成 (`agent/video_generator.py`)

三种视频生成方式:
1. **图生视频** - Stable Video Diffusion img2vid-xt，单张图片生成 14-25 帧短视频
2. **文生视频** - ModelScope Text-to-Video，根据文本描述生成 8-32 帧视频
3. **多图合成** - 纯图像处理（crossfade 交叉淡入淡出 + 静态帧停留），无需 GPU 模型

## 配置

`config/settings.json`:
```json
{
  "app": {
    "title": "AI 智能体",
    "port": 7860,
    "share": false
  },
  "image_defaults": {
    "steps": 30,
    "guidance_scale": 7.5,
    "width": 1024,
    "height": 1024,
    "seed": 42
  },
  "video_defaults": {
    "fps": 8,
    "num_frames": 25
  }
}
```

## 技术栈

- UI: [Gradio](https://gradio.app/) 4+
- LLM: OpenAI / Anthropic / Google / Ollama SDK
- 图片: [diffusers](https://github.com/huggingface/diffusers) + Stable Diffusion XL
- 视频: diffusers + Stable Video Diffusion / ModelScope T2V
- 深度学习: PyTorch + CUDA
- 图像处理: Pillow + OpenCV + imageio