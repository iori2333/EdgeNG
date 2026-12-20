"""Zero-PyTorch Qwen4 BPE tokenizer backed by Rust tiktoken + tiktoken.model."""

from __future__ import annotations

import codecs
import json
from pathlib import Path

import tiktoken
from tiktoken.load import load_tiktoken_bpe

# Qwen4 protocol control token IDs (verified from tokenizer_config.json)
ENDOFTEXT_ID = 248044
IM_START_ID = 248045
IM_END_ID = 248046
VISION_START_ID = 248053
VISION_END_ID = 248054
IMAGE_PAD_ID = 248056
VIDEO_PAD_ID = 248057
TOOL_CALL_OPEN_ID = 248058
TOOL_CALL_CLOSE_ID = 248059
THINK_OPEN_ID = 248068
THINK_CLOSE_ID = 248069

QWEN4_PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


class IncrementalUtf8Decoder:
    """Byte-safe incremental UTF-8 decoder that never corrupts split multibyte chars."""

    def __init__(self) -> None:
        self._dec = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def decode(self, data: bytes, final: bool = False) -> str:
        if not data and not final:
            return ""
        return self._dec.decode(data, final=final)

    def flush(self) -> str:
        out = self._dec.decode(b"", final=True)
        self._dec.reset()
        return out

    def reset(self) -> None:
        self._dec.reset()


class Qwen4Tokenizer:
    """Fast, bit-exact Qwen4 tokenizer using tiktoken.Encoding."""

    NUM_RESERVED_SPECIAL_TOKENS = 276

    def __init__(self, model_dir: str) -> None:
        mdir = Path(model_dir)
        vocab_path = mdir / "tiktoken.model"
        if not vocab_path.is_file():
            raise FileNotFoundError(f"Missing tiktoken.model in {model_dir}")

        known_specials: dict[int, str] = {}
        tc_path = mdir / "tokenizer_config.json"
        if tc_path.is_file():
            tc = json.loads(tc_path.read_text(encoding="utf-8"))
            for k, v in (tc.get("added_tokens_decoder") or {}).items():
                content = v.get("content") if isinstance(v, dict) else str(v)
                known_specials[int(k)] = str(content)

        mergeable_ranks = load_tiktoken_bpe(str(vocab_path))
        first_special = len(mergeable_ranks)
        final_vocab_size = first_special + self.NUM_RESERVED_SPECIAL_TOKENS

        self.special_tokens: dict[str, int] = {
            known_specials.get(tid, f"<|reserved_token_{tid}|>"): tid
            for tid in range(first_special, final_vocab_size)
        }
        self.id_to_special: dict[int, str] = {v: k for k, v in self.special_tokens.items()}

        self.encoding = tiktoken.Encoding(
            name=vocab_path.name,
            pat_str=QWEN4_PAT_STR,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        self.vocab_size = self.encoding.n_vocab
        self.eos_token_id = self.special_tokens.get("<|im_end|>", IM_END_ID)
        self.pad_token_id = self.special_tokens.get("<|endoftext|>", ENDOFTEXT_ID)

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        """Encode text segment; `allow_special=False` prevents control-token injection."""
        if not text:
            return []
        if allow_special:
            return self.encoding.encode(text, allowed_special="all")
        return self.encoding.encode(text, disallowed_special=())

    def decode_single_token_bytes(self, token_id: int) -> bytes:
        return self.encoding.decode_single_token_bytes(token_id)

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = False) -> str:
        if skip_special_tokens:
            token_ids = [t for t in token_ids if t not in self.id_to_special]
        if not token_ids:
            return ""
        return self.encoding.decode(token_ids, errors="replace")
