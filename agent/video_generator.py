"""视频生成器（自研）- 基于 diffusers + SVD / ModelScope T2V"""

import os
import time
import logging
from pathlib import Path

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)


class VideoGenerator:
    """视频生成器，支持图生视频、文生视频、多图生视频"""

    def __init__(
        self,
        output_dir: str = "output/videos",
        device: str = "cuda",
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = device if torch.cuda.is_available() else "cpu"
        self.img2vid_pipe = None
        self.txt2vid_pipe = None

    def _load_img2vid_pipeline(self):
        """加载图生视频 Pipeline (SVD)"""
        if self.img2vid_pipe is not None:
            return

        from diffusers import StableVideoDiffusionPipeline

        logger.info("正在加载 Stable Video Diffusion 模型...")

        pipe = StableVideoDiffusionPipeline.from_pretrained(
            "stabilityai/stable-video-diffusion-img2vid-xt",
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            variant="fp16" if self.device == "cuda" else None,
        )

        if self.device == "cuda":
            pipe.enable_attention_slicing()
            try:
                pipe.enable_model_cpu_offload()
            except Exception:
                pipe.to(self.device)

        self.img2vid_pipe = pipe
        logger.info("SVD 模型加载完成")

    def _load_txt2vid_pipeline(self):
        """加载文生视频 Pipeline (ModelScope T2V)"""
        if self.txt2vid_pipe is not None:
            return

        from diffusers import DiffusionPipeline

        logger.info("正在加载 ModelScope Text-to-Video 模型...")

        pipe = DiffusionPipeline.from_pretrained(
            "ali-vilab/text-to-video-ms-1.7b",
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            variant="fp16" if self.device == "cuda" else None,
        )

        if self.device == "cuda":
            pipe.enable_attention_slicing()
            try:
                pipe.enable_model_cpu_offload()
            except Exception:
                pipe.to(self.device)

        self.txt2vid_pipe = pipe
        logger.info("ModelScope T2V 模型加载完成")

    def _frames_to_video(self, frames: list, fps: int = 8) -> str:
        """将帧列表保存为 mp4 视频文件"""
        import imageio

        timestamp = int(time.time())
        filename = f"video_{timestamp}.mp4"
        filepath = self.output_dir / filename

        writer = imageio.get_writer(filepath, fps=fps, format="mp4")
        for frame in frames:
            if isinstance(frame, Image.Image):
                frame = np.array(frame)
            writer.append_data(frame)
        writer.close()

        logger.info(f"视频已保存: {filepath}")
        return str(filepath)

    def image_to_video(
        self,
        image_path: str,
        fps: int = 8,
        num_frames: int = 25,
        decode_chunk_size: int = 8,
        seed: int = 42,
    ) -> str:
        """
        图生视频：将单张图片转换为短视频

        Args:
            image_path: 输入图片路径
            fps: 输出视频帧率
            num_frames: 生成帧数（14-25，SVD 限制）
            decode_chunk_size: 每次解码的帧数
            seed: 随机种子

        Returns:
            视频文件路径
        """
        self._load_img2vid_pipeline()

        image = Image.open(image_path).convert("RGB")

        generator = torch.Generator(device=self.device).manual_seed(seed)

        logger.info("开始图生视频...")

        result = self.img2vid_pipe(
            image,
            decode_chunk_size=decode_chunk_size,
            generator=generator,
            num_frames=num_frames,
        )

        frames = result.frames[0]
        # 转换帧为 PIL Image
        pil_frames = []
        for frame in frames:
            frame_uint8 = (frame * 255).astype(np.uint8)
            pil_frames.append(Image.fromarray(frame_uint8))

        return self._frames_to_video(pil_frames, fps=fps)

    def text_to_video(
        self,
        prompt: str,
        num_frames: int = 16,
        steps: int = 50,
        guidance_scale: float = 9.0,
        seed: int = 42,
        fps: int = 8,
    ) -> str:
        """
        文生视频：根据文本描述生成视频

        Args:
            prompt: 文本描述
            num_frames: 生成帧数
            steps: 推理步数
            guidance_scale: 引导强度
            seed: 随机种子
            fps: 输出视频帧率

        Returns:
            视频文件路径
        """
        self._load_txt2vid_pipeline()

        generator = torch.Generator(device=self.device).manual_seed(seed)

        logger.info(f"开始文生视频: {prompt[:80]}...")

        result = self.txt2vid_pipe(
            prompt,
            num_frames=num_frames,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            generator=generator,
        )

        frames = result.frames[0]
        pil_frames = []
        for frame in frames:
            frame_uint8 = (frame * 255).astype(np.uint8)
            pil_frames.append(Image.fromarray(frame_uint8))

        return self._frames_to_video(pil_frames, fps=fps)

    def images_to_video(
        self,
        image_paths: list[str],
        fps: int = 8,
        frames_per_transition: int = 10,
    ) -> str:
        """
        多图生视频：对多张图片进行帧间插值合成视频

        使用简单的交叉淡入淡出 (crossfade) 实现图片过渡

        Args:
            image_paths: 输入图片路径列表（至少 2 张）
            fps: 输出视频帧率
            frames_per_transition: 每两张图片之间的过渡帧数

        Returns:
            视频文件路径
        """
        if len(image_paths) < 2:
            raise ValueError("至少需要 2 张图片")

        import cv2

        images = []
        target_size = None

        # 加载所有图片并统一尺寸
        for path in image_paths:
            img = cv2.imread(path)
            if img is None:
                continue
            if target_size is None:
                target_size = (img.shape[1], img.shape[0])
            img = cv2.resize(img, target_size)
            images.append(img)

        if len(images) < 2:
            raise ValueError("有效图片不足 2 张")

        frames = []
        for i in range(len(images) - 1):
            img_a = images[i]
            img_b = images[i + 1]

            # 添加过渡帧
            for t in range(frames_per_transition):
                alpha = t / frames_per_transition
                blended = cv2.addWeighted(img_a, 1 - alpha, img_b, alpha, 0)
                frames.append(cv2.cvtColor(blended, cv2.COLOR_BGR2RGB))

            # 保留当前图片的静态帧
            for _ in range(fps):  # 每张图停留 1 秒
                frames.append(cv2.cvtColor(img_a, cv2.COLOR_BGR2RGB))

        # 最后一张图的静态帧
        for _ in range(fps):
            frames.append(cv2.cvtColor(images[-1], cv2.COLOR_BGR2RGB))

        return self._frames_to_video(frames, fps=fps)

    def unload(self):
        """卸载所有模型释放显存"""
        for attr in ("img2vid_pipe", "txt2vid_pipe"):
            pipe = getattr(self, attr, None)
            if pipe is not None:
                del pipe
                setattr(self, attr, None)
        if self.device == "cuda":
            torch.cuda.empty_cache()
        logger.info("视频模型已卸载")
