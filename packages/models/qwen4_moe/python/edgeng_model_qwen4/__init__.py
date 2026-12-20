"""Qwen4 model codec plugin registration for EdgeNG serving."""

from edgeng_model_qwen4.codec import Qwen4ModelCodec
from edgeng_serve.codec_base import register_codec

register_codec("qwen4_moe", Qwen4ModelCodec)

__all__ = ["Qwen4ModelCodec"]
