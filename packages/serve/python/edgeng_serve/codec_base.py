"""Model codec SPI and dynamic plugin discovery for packages/serve.

packages/serve NEVER imports model-specific modules directly; model codecs live
under packages/models/<model>/python/edgeng_model_<model>/ and register
themselves via `register_codec`.
"""

from __future__ import annotations

import importlib
import json
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable

from edgeng_serve.ir import (
    CanonicalDelta,
    CanonicalRequest,
    CanonicalTool,
    EncodedPrompt,
)


class BaseStreamParser(ABC):
    """Stateful incremental token-ID parser emitting CanonicalDeltas."""

    @abstractmethod
    def feed(self, token_ids: list[int]) -> list[CanonicalDelta]:
        """Consume newly generated token IDs and emit ready deltas."""

    @abstractmethod
    def finish(self) -> list[CanonicalDelta]:
        """Flush any buffered trailing text/tool state at end of generation."""

    @property
    @abstractmethod
    def has_tool_calls(self) -> bool:
        """Whether at least one tool call was emitted during this response."""


class BaseModelCodec(ABC):
    """Model-specific prompt encoder, tokenizer, vision preprocessor, and parser."""

    @property
    @abstractmethod
    def model_type(self) -> str:
        """Model family identifier matching C++ IServingBackend registration."""

    @abstractmethod
    def encode_request(self, req: CanonicalRequest) -> EncodedPrompt:
        """Encode CanonicalRequest into token IDs and preprocessed images."""

    @abstractmethod
    def create_stream_parser(
        self,
        tools: list[CanonicalTool],
        *,
        initial_in_thinking: bool = False,
    ) -> BaseStreamParser:
        """Create a fresh incremental stream parser for one generation."""

    def count_tokens(self, req: CanonicalRequest) -> int:
        """Compute exact input token count including vision placeholder tokens."""
        return self.encode_request(req).prompt_tokens


CodecFactory = Callable[[str], BaseModelCodec]
_CODEC_REGISTRY: dict[str, CodecFactory] = {}


def register_codec(model_type: str, factory: CodecFactory) -> None:
    """Register a model codec plugin for `model_type`."""
    _CODEC_REGISTRY[model_type] = factory


def detect_model_type(model_dir: str) -> str:
    """Infer EdgeNG `model_type` from a model directory's `config.json`."""
    cfg_path = Path(model_dir) / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"config.json not found in {model_dir}")
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw = str(data.get("model_type", "")).lower()
    if raw:
        return raw
    archs = data.get("architectures") or []
    if archs:
        return str(archs[0]).lower()
    raise ValueError(f"Cannot infer model_type from {cfg_path}")


def _add_repo_model_python_paths() -> None:
    """Add workspace `packages/models/*/python` paths when running from source."""
    here = Path(__file__).resolve()
    # Expected layout: <repo>/packages/serve/python/edgeng_serve/codec_base.py
    if len(here.parents) >= 5:
        repo_root = here.parents[4]
        models_dir = repo_root / "packages" / "models"
        if models_dir.is_dir():
            for py_dir in sorted(models_dir.glob("*/python")):
                p_str = str(py_dir)
                if p_str not in sys.path:
                    sys.path.insert(0, p_str)


def load_codec(model_type: str, model_dir: str) -> BaseModelCodec:
    """Load and initialize the codec plugin registered for `model_type`."""
    if model_type not in _CODEC_REGISTRY:
        _add_repo_model_python_paths()
        # Try conventional plugin module names: edgeng_model_<model_type> and
        # shortened prefix (e.g. family_variant -> edgeng_model_family).
        candidates = [f"edgeng_model_{model_type}"]
        if "_" in model_type:
            candidates.append(f"edgeng_model_{model_type.split('_', 1)[0]}")
        for mod_name in candidates:
            try:
                importlib.import_module(mod_name)
                if model_type in _CODEC_REGISTRY:
                    break
            except ImportError:
                continue

    if model_type not in _CODEC_REGISTRY:
        raise ValueError(
            f"No EdgeNG model codec registered for model_type={model_type!r}. "
            f"Available: {sorted(_CODEC_REGISTRY)}"
        )
    return _CODEC_REGISTRY[model_type](model_dir)
