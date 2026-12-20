"""Model- and protocol-agnostic Canonical IR for EdgeNG serving."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Union

import numpy as np


@dataclass
class CanonicalImage:
    """Raw image payload normalized from Anthropic or OpenAI APIs."""

    source_type: Literal["base64", "url", "bytes"]
    data: str | bytes
    media_type: str = "image/png"


@dataclass
class CanonicalContentPart:
    """Single multimodal content item inside a message."""

    type: Literal["text", "image"]
    text: str = ""
    image: CanonicalImage | None = None


@dataclass
class CanonicalToolCall:
    """Assistant function call record."""

    id: str
    name: str
    arguments: dict[str, Any] | str


@dataclass
class CanonicalTool:
    """Normalized function tool declaration."""

    name: str
    description: str = ""
    parameters: dict[str, Any] = field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )


@dataclass
class CanonicalMessage:
    """Normalized chat message."""

    role: Literal["system", "user", "assistant", "tool"]
    content: list[CanonicalContentPart] = field(default_factory=list)
    reasoning_content: str | None = None
    tool_calls: list[CanonicalToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


@dataclass
class CanonicalRequest:
    """Protocol-independent generation request."""

    model: str
    messages: list[CanonicalMessage]
    tools: list[CanonicalTool] = field(default_factory=list)
    tool_choice: str | dict[str, Any] | None = None
    stream: bool = False
    temperature: float = 0.0
    top_p: float | None = None
    top_k: int | None = None
    max_tokens: int = 2048
    enable_thinking: bool | None = None
    reasoning_effort: Literal["xhigh", "high", "medium", "low", "off"] | None = None
    thinking_budget: int = 0
    preserve_thinking: bool = True
    stop_sequences: list[str] = field(default_factory=list)
    mtp_k: int = -1
    seed: int = 0


@dataclass
class PreprocessedImage:
    """Vision-ready BF16 patch tensor with prompt alignment metadata."""

    image_hash: int
    grid_thw: tuple[int, int, int]
    token_offset: int
    num_tokens: int
    pixels_bf16: np.ndarray  # contiguous uint16 array of shape (N_patches, patch_dim)


@dataclass
class EncodedPrompt:
    """Tokenized prompt and preprocessed multimodal inputs ready for C++ engine."""

    token_ids: list[int]
    images: list[PreprocessedImage] = field(default_factory=list)
    stop_token_ids: list[int] = field(default_factory=list)
    initial_in_thinking: bool = False

    @property
    def prompt_tokens(self) -> int:
        return len(self.token_ids)


@dataclass
class PrefillUsageDelta:
    prompt_tokens: int
    cached_tokens: int = 0


@dataclass
class ThinkingDelta:
    text: str


@dataclass
class TextDelta:
    text: str


@dataclass
class ToolCallStart:
    index: int
    call_id: str
    name: str


@dataclass
class ToolArgsDelta:
    index: int
    json_delta: str


@dataclass
class ToolCallEnd:
    index: int


@dataclass
class FinishDelta:
    reason: Literal["stop", "length", "tool_use", "stop_sequence", "aborted", "error"]
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    stop_sequence: str | None = None
    error_message: str = ""


CanonicalDelta = Union[
    PrefillUsageDelta,
    ThinkingDelta,
    TextDelta,
    ToolCallStart,
    ToolArgsDelta,
    ToolCallEnd,
    FinishDelta,
]
