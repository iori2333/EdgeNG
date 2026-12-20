"""Qwen4-VL image preprocessor producing 2x2 spatial-merge BF16 patches."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
from pathlib import Path

import httpx
import numpy as np
from PIL import Image

from edgeng_serve.ir import CanonicalImage


def smart_resize(
    height: int,
    width: int,
    *,
    factor: int = 32,
    min_pixels: int = 65536,
    max_pixels: int = 1638400,
) -> tuple[int, int]:
    """Resize (H, W) to multiples of `factor` while staying within pixel bounds."""
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid image dimensions: {height}x{width}")
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = max(factor, math.ceil(height * beta / factor) * factor)
        w_bar = max(factor, math.ceil(width * beta / factor) * factor)
    return int(h_bar), int(w_bar)


def float32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even IEEE-754 float32 -> bfloat16 (uint16)."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return np.ascontiguousarray(((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16))


class Qwen4ImageProcessor:
    """Matches Qwen4 preprocessor_config.json & Qwen4VisionEncoder patch layout."""

    def __init__(self, model_dir: str, max_patches: int = 6400) -> None:
        self.patch_size = 16
        self.temporal_patch_size = 2
        self.merge_size = 2
        self.image_mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        self.image_std = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        self.min_pixels = 65536
        self.max_pixels = max_patches * self.patch_size * self.patch_size

        pp_path = Path(model_dir) / "preprocessor_config.json"
        if pp_path.is_file():
            cfg = json.loads(pp_path.read_text(encoding="utf-8"))
            self.patch_size = int(cfg.get("patch_size", self.patch_size))
            self.temporal_patch_size = int(
                cfg.get("temporal_patch_size", self.temporal_patch_size)
            )
            self.merge_size = int(cfg.get("merge_size", self.merge_size))
            if "image_mean" in cfg:
                self.image_mean = np.array(cfg["image_mean"], dtype=np.float32)
            if "image_std" in cfg:
                self.image_std = np.array(cfg["image_std"], dtype=np.float32)
            size_cfg = cfg.get("size") or {}
            if "shortest_edge" in size_cfg:
                self.min_pixels = int(size_cfg["shortest_edge"])
            if "longest_edge" in size_cfg:
                self.max_pixels = min(
                    int(size_cfg["longest_edge"]),
                    max_patches * self.patch_size * self.patch_size,
                )

    def _load_pil(self, img: CanonicalImage) -> tuple[Image.Image, bytes]:
        if img.source_type == "base64":
            raw_b64 = img.data if isinstance(img.data, str) else img.data.decode("ascii")
            if "," in raw_b64 and raw_b64.startswith("data:"):
                raw_b64 = raw_b64.split(",", 1)[1]
            raw = base64.b64decode(raw_b64)
        elif img.source_type == "bytes":
            raw = img.data if isinstance(img.data, bytes) else img.data.encode("latin1")
        elif img.source_type == "url":
            url = str(img.data)
            if url.startswith("file://"):
                raw = Path(url[7:]).read_bytes()
            else:
                resp = httpx.get(url, timeout=15.0, follow_redirects=True)
                resp.raise_for_status()
                raw = resp.content
        else:
            raise ValueError(f"Unsupported image source_type: {img.source_type!r}")
        pil = Image.open(io.BytesIO(raw)).convert("RGB")
        return pil, raw

    def preprocess(
        self, img: CanonicalImage
    ) -> tuple[np.ndarray, tuple[int, int, int], int, int]:
        """Returns `(pixels_bf16_u16, grid_thw, num_llm_tokens, image_hash)`."""
        pil, raw_bytes = self._load_pil(img)
        w, h = pil.size
        factor = self.patch_size * self.merge_size  # 32
        new_h, new_w = smart_resize(
            h,
            w,
            factor=factor,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        )
        if (new_w, new_h) != (w, h):
            pil = pil.resize((new_w, new_h), Image.Resampling.BICUBIC)

        arr = np.asarray(pil, dtype=np.float32) / 255.0  # (H, W, 3)
        arr = (arr - self.image_mean[None, None, :]) / self.image_std[None, None, :]

        # CHW -> duplicate temporal frame -> (T=2, C=3, H, W)
        chw = arr.transpose(2, 0, 1)
        tchw = np.repeat(chw[None, :, :, :], self.temporal_patch_size, axis=0)

        h_p = new_h // self.patch_size
        w_p = new_w // self.patch_size
        m = self.merge_size
        p = self.patch_size
        t_p = self.temporal_patch_size
        grid_t = 1

        # Exact Qwen2VL/Qwen4 patch ordering:
        # (grid_t, h_blk, w_blk, sub_h, sub_w, C, temp, p_h, p_w)
        patches = tchw.reshape(grid_t, t_p, 3, h_p // m, m, p, w_p // m, m, p)
        patches = patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
        flat = patches.reshape(grid_t * h_p * w_p, 3 * t_p * p * p)
        pixels_bf16 = float32_to_bf16_u16(flat)

        digest = hashlib.blake2b(raw_bytes, digest_size=8).digest()
        image_hash = int.from_bytes(digest, "little") or 1
        num_llm_tokens = grid_t * (h_p // m) * (w_p // m)
        return pixels_bf16, (grid_t, h_p, w_p), num_llm_tokens, image_hash
