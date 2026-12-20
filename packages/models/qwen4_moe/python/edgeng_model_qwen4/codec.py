"""Qwen4ModelCodec implementing edgeng_serve.codec_base.BaseModelCodec."""

from __future__ import annotations

from edgeng_model_qwen4.chat_encoder import Qwen4ChatEncoder
from edgeng_model_qwen4.image_processor import Qwen4ImageProcessor
from edgeng_model_qwen4.stream_parser import Qwen4StreamParser
from edgeng_model_qwen4.tokenizer import Qwen4Tokenizer
from edgeng_serve.codec_base import BaseModelCodec, BaseStreamParser
from edgeng_serve.ir import CanonicalRequest, CanonicalTool, EncodedPrompt


class Qwen4ModelCodec(BaseModelCodec):
    """Complete Qwen4-MoE codec plugin (tiktoken + 27L ViT preprocessing + XML tools)."""

    def __init__(self, model_dir: str) -> None:
        self._model_dir = model_dir
        self._tokenizer = Qwen4Tokenizer(model_dir)
        self._image_processor = Qwen4ImageProcessor(model_dir)
        self._encoder = Qwen4ChatEncoder(self._tokenizer, self._image_processor)

    @property
    def model_type(self) -> str:
        return "qwen4_moe"

    @property
    def tokenizer(self) -> Qwen4Tokenizer:
        return self._tokenizer

    @property
    def image_processor(self) -> Qwen4ImageProcessor:
        return self._image_processor

    def encode_request(self, req: CanonicalRequest) -> EncodedPrompt:
        return self._encoder.encode(req)

    def create_stream_parser(
        self,
        tools: list[CanonicalTool],
        *,
        initial_in_thinking: bool = False,
    ) -> BaseStreamParser:
        return Qwen4StreamParser(
            self._tokenizer,
            tools,
            initial_in_thinking=initial_in_thinking,
        )
