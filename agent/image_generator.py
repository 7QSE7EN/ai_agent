"""图片生成器 - 支持本地模型 (Stable Diffusion) 和 API 接口调用"""

import io
import time
import logging
from pathlib import Path

import torch
from PIL import Image

logger = logging.getLogger(__name__)


class ImageGenerator:
    """基于 Stable Diffusion 的图片生成器（本地模型）"""

    def __init__(
        self,
        model_id: str = "stabilityai/stable-diffusion-xl-base-1.0",
        device: str = "cuda",
        output_dir: str = "output/images",
    ):
        self.model_id = model_id
        self.device = device if torch.cuda.is_available() else "cpu"
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.pipe = None

    def _load_pipeline(self):
        """延迟加载 Pipeline（首次调用时加载，后续复用）"""
        if self.pipe is not None:
            return

        from diffusers import StableDiffusionXLPipeline

        logger.info(f"正在加载模型 {self.model_id}...")

        pipe = StableDiffusionXLPipeline.from_pretrained(
            self.model_id,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            variant="fp16" if self.device == "cuda" else None,
            use_safetensors=True,
        )

        if self.device == "cuda":
            pipe.enable_attention_slicing()
            try:
                pipe.enable_model_cpu_offload()
            except Exception:
                pipe.to(self.device)
        else:
            pipe.to(self.device)

        self.pipe = pipe
        logger.info("模型加载完成")

    def generate(
        self,
        prompt: str,
        negative_prompt: str = "blurry, bad quality, distorted, deformed, ugly",
        steps: int = 30,
        guidance_scale: float = 7.5,
        seed: int = 42,
        width: int = 1024,
        height: int = 1024,
    ) -> tuple[Image.Image, str]:
        """
        生成图片

        Returns:
            (PIL Image, 保存的文件路径)
        """
        self._load_pipeline()

        generator = None
        if seed >= 0:
            generator = torch.Generator(device=self.device).manual_seed(seed)

        logger.info(f"开始生成图片: {prompt[:80]}...")

        result = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            generator=generator,
            width=width,
            height=height,
        )

        image = result.images[0]

        # 保存图片
        timestamp = int(time.time())
        filename = f"img_{timestamp}_{seed}.png"
        filepath = self.output_dir / filename
        image.save(filepath)

        logger.info(f"图片已保存: {filepath}")
        return image, str(filepath)

    def unload(self):
        """卸载模型释放显存"""
        if self.pipe is not None:
            del self.pipe
            self.pipe = None
            if self.device == "cuda":
                torch.cuda.empty_cache()
            logger.info("模型已卸载")


class ApiImageGenerator:
    """API 图片生成器 - 通过 OpenAI 兼容 API（如 SiliconFlow）生成图片，无需本地模型"""

    # 常见国内 API 尺寸支持
    SIZES = ["256x256", "512x512", "1024x1024", "1024x1792", "1792x1024"]

    def __init__(self, output_dir: str = "output/images"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate(
        self,
        prompt: str,
        api_base_url: str,
        api_key: str,
        model_id: str,
        size: str = "1024x1024",
    ) -> tuple[Image.Image, str]:
        """
        通过 API 生成图片

        Args:
            prompt: 提示词
            api_base_url: API 地址 (如 https://api.siliconflow.cn/v1)
            api_key: API Key
            model_id: 模型标识符 (如 black-forest-labs/FLUX.1-dev)
            size: 图片尺寸 (如 1024x1024)

        Returns:
            (PIL Image, 保存的文件路径)
        """
        import openai
        import requests as req

        logger.info(f"API 生成图片: model={model_id}, size={size}, prompt={prompt[:60]}...")

        client = openai.OpenAI(api_key=api_key, base_url=api_base_url)

        response = client.images.generate(
            model=model_id,
            prompt=prompt,
            n=1,
            size=size,
            response_format="b64_json",
        )

        # 解析返回数据
        data = response.data[0]
        if data.b64_json:
            import base64
            img_data = base64.b64decode(data.b64_json)
            img = Image.open(io.BytesIO(img_data))
        elif data.url:
            resp = req.get(data.url, timeout=60)
            resp.raise_for_status()
            img = Image.open(io.BytesIO(resp.content))
        else:
            raise RuntimeError("API 返回数据中没有图片数据")

        # 保存图片
        timestamp = int(time.time())
        safe_model = model_id.replace("/", "_").replace(" ", "_")[:30]
        filename = f"api_{safe_model}_{timestamp}.png"
        filepath = self.output_dir / filename
        img.save(filepath)

        logger.info(f"API 图片已保存: {filepath}")
        return img, str(filepath)