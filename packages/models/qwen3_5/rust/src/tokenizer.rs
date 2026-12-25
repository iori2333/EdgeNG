//! Zero-PyTorch Qwen-family BPE tokenizer backed by `tiktoken-rs`.
//!
//! Automatically loads either:
//!   1. `tiktoken.model` (+ `tokenizer_config.json`), e.g. Qwen4-MoE, OR
//!   2. Hugging Face `tokenizer.json` / `vocab.json` + `merges.txt`, e.g. Qwen3.5.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use anyhow::{bail, Context, Result};
use base64::engine::general_purpose::STANDARD as BASE64_STD;
use base64::Engine;
use rustc_hash::FxHashMap;
use serde_json::Value;
use tiktoken_rs::{CoreBPE, Rank};

// Shared Qwen3.5 / Qwen4 protocol control token IDs.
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

pub const QWEN_PAT_STR: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

/// Builds the GPT-2 ByteLevel unicode-char -> byte inverse lookup table.
fn gpt2_unicode_to_byte() -> HashMap<char, u8> {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut map = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        if let Some(ch) = char::from_u32(c) {
            map.insert(ch, b);
        }
    }
    map
}

fn decode_gpt2_token_bytes(tok: &str, u2b: &HashMap<char, u8>) -> Vec<u8> {
    let mut out = Vec::with_capacity(tok.len());
    for ch in tok.chars() {
        if let Some(&b) = u2b.get(&ch) {
            out.push(b);
        } else {
            let mut buf = [0u8; 4];
            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        }
    }
    out
}

fn load_added_tokens_from_config(model_dir: &Path) -> Result<HashMap<usize, String>> {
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
                    if !content.is_empty() {
                        known_specials.insert(tid, content);
                    }
                }
            }
        }
    }
    Ok(known_specials)
}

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

/// Fast, bit-exact Qwen-family tokenizer using `tiktoken-rs::CoreBPE`.
pub struct QwenTokenizer {
    bpe: CoreBPE,
    id_to_bytes: Vec<Vec<u8>>,
    special_ids: HashSet<i32>,
    pub vocab_size: usize,
    pub eos_token_id: i32,
    pub pad_token_id: i32,
}

impl QwenTokenizer {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let tiktoken_path = model_dir.join("tiktoken.model");
        if tiktoken_path.is_file() {
            return Self::load_from_tiktoken(model_dir, &tiktoken_path);
        }
        let tokenizer_json = model_dir.join("tokenizer.json");
        if tokenizer_json.is_file() {
            return Self::load_from_tokenizer_json(model_dir, &tokenizer_json);
        }
        let vocab_json = model_dir.join("vocab.json");
        if vocab_json.is_file() {
            return Self::load_from_vocab_merges(model_dir, &vocab_json);
        }
        bail!(
            "No supported tokenizer file (tiktoken.model, tokenizer.json, or vocab.json) found in {}",
            model_dir.display()
        );
    }

    fn load_from_tiktoken(model_dir: &Path, vocab_path: &Path) -> Result<Self> {
        let known_specials = load_added_tokens_from_config(model_dir)?;
        let raw_vocab = std::fs::read_to_string(vocab_path)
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

        Self::finish_build(mergeable_ranks, special_tokens, special_ids, id_to_bytes, final_vocab_size, QWEN_PAT_STR)
    }

    fn load_from_tokenizer_json(model_dir: &Path, path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read {}", path.display()))?;
        let root: Value = serde_json::from_str(&text)
            .with_context(|| format!("Invalid JSON in {}", path.display()))?;
        let model = root
            .get("model")
            .and_then(Value::as_object)
            .context("Missing 'model' object in tokenizer.json")?;
        let vocab_obj = model
            .get("vocab")
            .and_then(Value::as_object)
            .context("Missing 'model.vocab' in tokenizer.json")?;

        let u2b = gpt2_unicode_to_byte();

        // Collect all tokens reachable via BPE merges (+ 256 single-byte tokens)
        // so CoreBPE strictly matches HF BPE merge rules.
        let mut allowed_merged: Option<HashSet<String>> = None;
        if let Some(merges) = model.get("merges").and_then(Value::as_array) {
            let mut set = HashSet::with_capacity(merges.len() + 256);
            for m in merges {
                if let Some(s) = m.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        let mut ab = String::with_capacity(a.len() + b.len());
                        ab.push_str(a);
                        ab.push_str(b);
                        set.insert(ab);
                    }
                } else if let Some(pair) = m.as_array() {
                    if pair.len() == 2 {
                        if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                            let mut ab = String::with_capacity(a.len() + b.len());
                            ab.push_str(a);
                            ab.push_str(b);
                            set.insert(ab);
                        }
                    }
                }
            }
            if !set.is_empty() {
                allowed_merged = Some(set);
            }
        }

        let mut known_specials = load_added_tokens_from_config(model_dir)?;
        if let Some(added) = root.get("added_tokens").and_then(Value::as_array) {
            for item in added {
                if let (Some(id), Some(content)) = (
                    item.get("id").and_then(Value::as_u64),
                    item.get("content").and_then(Value::as_str),
                ) {
                    if !content.is_empty() {
                        known_specials.insert(id as usize, content.to_string());
                    }
                }
            }
        }

        let mut max_id = vocab_obj.len();
        for &tid in known_specials.keys() {
            max_id = max_id.max(tid + 1);
        }
        let first_special = vocab_obj.len();
        let final_vocab_size = max_id.max(first_special + NUM_RESERVED_SPECIAL_TOKENS);
        let mut id_to_bytes: Vec<Vec<u8>> = vec![Vec::new(); final_vocab_size];
        let mut mergeable_ranks: FxHashMap<Vec<u8>, Rank> =
            FxHashMap::with_capacity_and_hasher(vocab_obj.len(), Default::default());

        for (tok_str, rank_val) in vocab_obj {
            let Some(rank_u64) = rank_val.as_u64() else {
                continue;
            };
            let idx = rank_u64 as usize;
            let bytes = decode_gpt2_token_bytes(tok_str, &u2b);
            if idx < id_to_bytes.len() {
                id_to_bytes[idx] = bytes.clone();
            }
            let include_in_bpe = bytes.len() == 1
                || allowed_merged
                    .as_ref()
                    .map_or(true, |set| set.contains(tok_str));
            if include_in_bpe {
                mergeable_ranks.insert(bytes, rank_u64 as Rank);
            }
        }

        let mut special_tokens: FxHashMap<String, Rank> = FxHashMap::default();
        let mut special_ids: HashSet<i32> = HashSet::with_capacity(known_specials.len());
        for (&tid, content) in &known_specials {
            if tid < id_to_bytes.len() {
                id_to_bytes[tid] = content.as_bytes().to_vec();
            }
            special_tokens.insert(content.clone(), tid as Rank);
            special_ids.insert(tid as i32);
        }

        // Extract pre-tokenizer regex if present; default to QWEN_PAT_STR.
        let pat_str = root
            .get("pre_tokenizer")
            .and_then(|pt| pt.get("pretokenizers"))
            .and_then(Value::as_array)
            .and_then(|arr| {
                arr.iter().find_map(|p| {
                    p.get("pattern")
                        .and_then(|pat| pat.get("Regex"))
                        .and_then(Value::as_str)
                })
            })
            .unwrap_or(QWEN_PAT_STR);

        Self::finish_build(
            mergeable_ranks,
            special_tokens,
            special_ids,
            id_to_bytes,
            final_vocab_size,
            pat_str,
        )
    }

    fn load_from_vocab_merges(model_dir: &Path, vocab_path: &Path) -> Result<Self> {
        let vocab_text = std::fs::read_to_string(vocab_path)
            .with_context(|| format!("Failed to read {}", vocab_path.display()))?;
        let vocab_obj: serde_json::Map<String, Value> = serde_json::from_str(&vocab_text)
            .with_context(|| format!("Invalid JSON in {}", vocab_path.display()))?;
        let u2b = gpt2_unicode_to_byte();
        let known_specials = load_added_tokens_from_config(model_dir)?;

        let mut allowed_merged: Option<HashSet<String>> = None;
        let merges_path = model_dir.join("merges.txt");
        if merges_path.is_file() {
            let merges_text = std::fs::read_to_string(&merges_path)?;
            let mut set = HashSet::new();
            for line in merges_text.lines() {
                if line.starts_with('#') || line.is_empty() {
                    continue;
                }
                if let Some((a, b)) = line.split_once(' ') {
                    let mut ab = String::with_capacity(a.len() + b.len());
                    ab.push_str(a);
                    ab.push_str(b);
                    set.insert(ab);
                }
            }
            if !set.is_empty() {
                allowed_merged = Some(set);
            }
        }

        let mut max_id = vocab_obj.len();
        for &tid in known_specials.keys() {
            max_id = max_id.max(tid + 1);
        }
        let final_vocab_size = max_id.max(vocab_obj.len() + NUM_RESERVED_SPECIAL_TOKENS);
        let mut id_to_bytes: Vec<Vec<u8>> = vec![Vec::new(); final_vocab_size];
        let mut mergeable_ranks: FxHashMap<Vec<u8>, Rank> =
            FxHashMap::with_capacity_and_hasher(vocab_obj.len(), Default::default());

        for (tok_str, rank_val) in &vocab_obj {
            let Some(rank_u64) = rank_val.as_u64() else {
                continue;
            };
            let idx = rank_u64 as usize;
            let bytes = decode_gpt2_token_bytes(tok_str, &u2b);
            if idx < id_to_bytes.len() {
                id_to_bytes[idx] = bytes.clone();
            }
            let include_in_bpe = bytes.len() == 1
                || allowed_merged
                    .as_ref()
                    .map_or(true, |set| set.contains(tok_str));
            if include_in_bpe {
                mergeable_ranks.insert(bytes, rank_u64 as Rank);
            }
        }

        let mut special_tokens: FxHashMap<String, Rank> = FxHashMap::default();
        let mut special_ids: HashSet<i32> = HashSet::with_capacity(known_specials.len());
        for (&tid, content) in &known_specials {
            if tid < id_to_bytes.len() {
                id_to_bytes[tid] = content.as_bytes().to_vec();
            }
            special_tokens.insert(content.clone(), tid as Rank);
            special_ids.insert(tid as i32);
        }

        Self::finish_build(
            mergeable_ranks,
            special_tokens,
            special_ids,
            id_to_bytes,
            final_vocab_size,
            QWEN_PAT_STR,
        )
    }

    fn finish_build(
        mergeable_ranks: FxHashMap<Vec<u8>, Rank>,
        special_tokens: FxHashMap<String, Rank>,
        special_ids: HashSet<i32>,
        id_to_bytes: Vec<Vec<u8>>,
        vocab_size: usize,
        pat_str: &str,
    ) -> Result<Self> {
        let eos_token_id = special_tokens
            .get("<|im_end|>")
            .map(|&r| r as i32)
            .unwrap_or(IM_END_ID);
        let pad_token_id = special_tokens
            .get("<|endoftext|>")
            .map(|&r| r as i32)
            .unwrap_or(ENDOFTEXT_ID);

        let bpe = CoreBPE::new(mergeable_ranks, special_tokens, pat_str)
            .context("Failed to construct Qwen CoreBPE")?;

        Ok(Self {
            bpe,
            id_to_bytes,
            special_ids,
            vocab_size,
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
