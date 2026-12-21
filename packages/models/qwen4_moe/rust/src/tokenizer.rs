//! Zero-PyTorch Qwen4 BPE tokenizer backed by `tiktoken-rs` + `tiktoken.model`.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use anyhow::{bail, Context, Result};
use base64::engine::general_purpose::STANDARD as BASE64_STD;
use base64::Engine;
use rustc_hash::FxHashMap;
use serde_json::Value;
use tiktoken_rs::{CoreBPE, Rank};

// Qwen4 protocol control token IDs (verified from tokenizer_config.json).
pub const ENDOFTEXT_ID: i32 = 248044;
pub const IM_START_ID: i32 = 248045;
pub const IM_END_ID: i32 = 248046;
pub const VISION_START_ID: i32 = 248053;
pub const VISION_END_ID: i32 = 248054;
pub const IMAGE_PAD_ID: i32 = 248056;
pub const VIDEO_PAD_ID: i32 = 248057;
pub const TOOL_CALL_OPEN_ID: i32 = 248058;
pub const TOOL_CALL_CLOSE_ID: i32 = 248059;
pub const THINK_OPEN_ID: i32 = 248068;
pub const THINK_CLOSE_ID: i32 = 248069;

const NUM_RESERVED_SPECIAL_TOKENS: usize = 276;

pub const QWEN4_PAT_STR: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

/// Byte-safe incremental UTF-8 decoder that never corrupts split multibyte chars.
#[derive(Debug, Default)]
pub struct IncrementalUtf8Decoder {
    pending: Vec<u8>,
}

impl IncrementalUtf8Decoder {
    pub fn new() -> Self {
        Self {
            pending: Vec::new(),
        }
    }

    pub fn decode(&mut self, data: &[u8], final_chunk: bool) -> String {
        if !data.is_empty() {
            self.pending.extend_from_slice(data);
        }
        if self.pending.is_empty() {
            return String::new();
        }
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        let valid_str =
                            unsafe { std::str::from_utf8_unchecked(&self.pending[..valid_up_to]) };
                        out.push_str(valid_str);
                        self.pending.drain(..valid_up_to);
                    }
                    match err.error_len() {
                        Some(invalid_len) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..invalid_len);
                        }
                        None => {
                            // Incomplete trailing UTF-8 sequence.
                            if final_chunk {
                                out.push('\u{FFFD}');
                                self.pending.clear();
                            }
                            break;
                        }
                    }
                }
            }
        }
        out
    }

    pub fn flush(&mut self) -> String {
        self.decode(&[], true)
    }

    pub fn reset(&mut self) {
        self.pending.clear();
    }
}

/// Fast, bit-exact Qwen4 tokenizer using `tiktoken-rs::CoreBPE`.
pub struct Qwen4Tokenizer {
    bpe: CoreBPE,
    id_to_bytes: Vec<Vec<u8>>,
    special_ids: HashSet<i32>,
    pub vocab_size: usize,
    pub eos_token_id: i32,
    pub pad_token_id: i32,
}

impl Qwen4Tokenizer {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let vocab_path = model_dir.join("tiktoken.model");
        if !vocab_path.is_file() {
            bail!("Missing tiktoken.model in {}", model_dir.display());
        }

        let mut known_specials: HashMap<usize, String> = HashMap::new();
        let tc_path = model_dir.join("tokenizer_config.json");
        if tc_path.is_file() {
            let text = std::fs::read_to_string(&tc_path)
                .with_context(|| format!("Failed to read {}", tc_path.display()))?;
            let tc: Value = serde_json::from_str(&text)
                .with_context(|| format!("Invalid JSON in {}", tc_path.display()))?;
            if let Some(dec) = tc.get("added_tokens_decoder").and_then(Value::as_object) {
                for (k, v) in dec {
                    if let Ok(tid) = k.parse::<usize>() {
                        let content = if let Some(obj) = v.as_object() {
                            obj.get("content")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string()
                        } else {
                            v.as_str().unwrap_or("").to_string()
                        };
                        known_specials.insert(tid, content);
                    }
                }
            }
        }

        let raw_vocab = std::fs::read_to_string(&vocab_path)
            .with_context(|| format!("Failed to read {}", vocab_path.display()))?;
        let mut mergeable_ranks: FxHashMap<Vec<u8>, Rank> = FxHashMap::default();
        let mut max_rank: usize = 0;
        for line in raw_vocab.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut parts = trimmed.split_whitespace();
            let Some(b64_tok) = parts.next() else {
                continue;
            };
            let Some(rank_str) = parts.next() else {
                bail!("Malformed tiktoken.model line: {trimmed:?}");
            };
            let bytes = BASE64_STD
                .decode(b64_tok)
                .with_context(|| format!("Invalid base64 token in tiktoken.model: {b64_tok:?}"))?;
            let rank: Rank = rank_str
                .parse()
                .with_context(|| format!("Invalid rank in tiktoken.model: {rank_str:?}"))?;
            if (rank as usize) > max_rank {
                max_rank = rank as usize;
            }
            mergeable_ranks.insert(bytes, rank);
        }

        let first_special = mergeable_ranks.len();
        let final_vocab_size = first_special + NUM_RESERVED_SPECIAL_TOKENS;

        let mut special_tokens: FxHashMap<String, Rank> = FxHashMap::default();
        let mut special_ids: HashSet<i32> = HashSet::with_capacity(NUM_RESERVED_SPECIAL_TOKENS);
        let mut id_to_bytes: Vec<Vec<u8>> = vec![Vec::new(); final_vocab_size.max(max_rank + 1)];

        for (bytes, &rank) in &mergeable_ranks {
            let idx = rank as usize;
            if idx < id_to_bytes.len() {
                id_to_bytes[idx] = bytes.clone();
            }
        }

        for tid in first_special..final_vocab_size {
            let token_str = known_specials
                .get(&tid)
                .cloned()
                .unwrap_or_else(|| format!("<|reserved_token_{tid}|>"));
            id_to_bytes[tid] = token_str.as_bytes().to_vec();
            special_tokens.insert(token_str, tid as Rank);
            special_ids.insert(tid as i32);
        }

        let eos_token_id = special_tokens
            .get("<|im_end|>")
            .map(|&r| r as i32)
            .unwrap_or(IM_END_ID);
        let pad_token_id = special_tokens
            .get("<|endoftext|>")
            .map(|&r| r as i32)
            .unwrap_or(ENDOFTEXT_ID);

        let bpe = CoreBPE::new(mergeable_ranks, special_tokens, QWEN4_PAT_STR)
            .context("Failed to construct Qwen4 CoreBPE")?;

        Ok(Self {
            bpe,
            id_to_bytes,
            special_ids,
            vocab_size: final_vocab_size,
            eos_token_id,
            pad_token_id,
        })
    }

    /// Encode text segment; `allow_special=false` prevents control-token injection.
    pub fn tokenize_segment(&self, text: &str, allow_special: bool) -> Vec<i32> {
        if text.is_empty() {
            return Vec::new();
        }
        let ranks = if allow_special {
            self.bpe.encode_with_special_tokens(text)
        } else {
            self.bpe.encode_ordinary(text)
        };
        ranks.into_iter().map(|r| r as i32).collect()
    }

    pub fn decode_single_token_bytes(&self, token_id: i32) -> &[u8] {
        if token_id < 0 {
            return &[];
        }
        self.id_to_bytes
            .get(token_id as usize)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub fn decode(&self, token_ids: &[i32], skip_special_tokens: bool) -> String {
        let mut raw = Vec::with_capacity(token_ids.len() * 2);
        for &tid in token_ids {
            if skip_special_tokens && self.special_ids.contains(&tid) {
                continue;
            }
            raw.extend_from_slice(self.decode_single_token_bytes(tid));
        }
        String::from_utf8_lossy(&raw).into_owned()
    }
}
