//! Qwen4-VL image preprocessor producing 2x2 spatial-merge BF16 patches.

use std::path::Path;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use base64::engine::general_purpose::STANDARD as BASE64_STD;
use base64::Engine;
use blake2::digest::consts::U8;
use blake2::{Blake2b, Digest};
use edgeng_serve::ir::{CanonicalImage, ImageSource};
use image::imageops::FilterType;
use serde_json::Value;

type Blake2b64 = Blake2b<U8>;

/// Resize `(height, width)` to multiples of `factor` while staying within pixel bounds.
pub fn smart_resize(
    height: u32,
    width: u32,
    factor: u32,
    min_pixels: u64,
    max_pixels: u64,
) -> Result<(u32, u32)> {
    if height == 0 || width == 0 {
        bail!("Invalid image dimensions: {height}x{width}");
    }
    let f = factor as f64;
    let h_f = height as f64;
    let w_f = width as f64;

    // Match Python's round-half-to-even (`round(h / factor) * factor`).
    let mut h_bar = factor.max((h_f / f).round_ties_even() as u32 * factor);
    let mut w_bar = factor.max((w_f / f).round_ties_even() as u32 * factor);

    let area = (h_bar as u64) * (w_bar as u64);
    if area > max_pixels {
        let beta = ((h_f * w_f) / (max_pixels as f64)).sqrt();
        h_bar = factor.max(((h_f / beta / f).floor() as u32) * factor);
        w_bar = factor.max(((w_f / beta / f).floor() as u32) * factor);
    } else if area < min_pixels {
        let beta = ((min_pixels as f64) / (h_f * w_f)).sqrt();
        h_bar = factor.max(((h_f * beta / f).ceil() as u32) * factor);
        w_bar = factor.max(((w_f * beta / f).ceil() as u32) * factor);
    }
    Ok((h_bar, w_bar))
}

/// Round-to-nearest-even IEEE-754 `f32` -> `bfloat16` (`u16`).
#[inline]
pub fn float32_to_bf16_u16(val: f32) -> u16 {
    let u32_bits = val.to_bits();
    let rounding_bias = 0x7FFF_u32 + ((u32_bits >> 16) & 1);
    (u32_bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Matches Qwen4 `preprocessor_config.json` & `Qwen4VisionEncoder` patch layout.
pub struct Qwen4ImageProcessor {
    pub patch_size: u32,
    pub temporal_patch_size: u32,
    pub merge_size: u32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub min_pixels: u64,
    pub max_pixels: u64,
}

impl Qwen4ImageProcessor {
    pub fn load(model_dir: &Path, max_patches: u64) -> Result<Self> {
        let mut patch_size = 16u32;
        let mut temporal_patch_size = 2u32;
        let mut merge_size = 2u32;
        let mut image_mean = [0.5f32, 0.5, 0.5];
        let mut image_std = [0.5f32, 0.5, 0.5];
        let mut min_pixels = 65_536u64;
        let mut max_pixels = max_patches * (patch_size as u64) * (patch_size as u64);

        let pp_path = model_dir.join("preprocessor_config.json");
        if pp_path.is_file() {
            let text = std::fs::read_to_string(&pp_path)
                .with_context(|| format!("Failed to read {}", pp_path.display()))?;
            let cfg: Value = serde_json::from_str(&text)
                .with_context(|| format!("Invalid JSON in {}", pp_path.display()))?;
            if let Some(v) = cfg.get("patch_size").and_then(Value::as_u64) {
                patch_size = v as u32;
            }
            if let Some(v) = cfg.get("temporal_patch_size").and_then(Value::as_u64) {
                temporal_patch_size = v as u32;
            }
            if let Some(v) = cfg.get("merge_size").and_then(Value::as_u64) {
                merge_size = v as u32;
            }
            if let Some(arr) = cfg.get("image_mean").and_then(Value::as_array) {
                if arr.len() >= 3 {
                    for i in 0..3 {
                        if let Some(x) = arr[i].as_f64() {
                            image_mean[i] = x as f32;
                        }
                    }
                }
            }
            if let Some(arr) = cfg.get("image_std").and_then(Value::as_array) {
                if arr.len() >= 3 {
                    for i in 0..3 {
                        if let Some(x) = arr[i].as_f64() {
                            image_std[i] = x as f32;
                        }
                    }
                }
            }
            max_pixels = max_patches * (patch_size as u64) * (patch_size as u64);
            if let Some(size_cfg) = cfg.get("size").and_then(Value::as_object) {
                if let Some(v) = size_cfg.get("shortest_edge").and_then(Value::as_u64) {
                    min_pixels = v;
                }
                if let Some(v) = size_cfg.get("longest_edge").and_then(Value::as_u64) {
                    max_pixels = v.min(max_patches * (patch_size as u64) * (patch_size as u64));
                }
            }
        }

        Ok(Self {
            patch_size,
            temporal_patch_size,
            merge_size,
            image_mean,
            image_std,
            min_pixels,
            max_pixels,
        })
    }

    fn load_raw_bytes(&self, img: &CanonicalImage) -> Result<Vec<u8>> {
        match &img.source {
            ImageSource::Base64(raw_b64) => {
                let s = if raw_b64.starts_with("data:") {
                    raw_b64.split_once(',').map(|(_, b)| b).unwrap_or(raw_b64)
                } else {
                    raw_b64.as_str()
                };
                // Ignore ASCII whitespace in base64 inputs (like Python's base64.b64decode).
                let cleaned: String = s.chars().filter(|c| !c.is_ascii_whitespace()).collect();
                BASE64_STD
                    .decode(&cleaned)
                    .context("Failed to decode base64 image payload")
            }
            ImageSource::Bytes(bytes) => Ok(bytes.clone()),
            ImageSource::Url(url) => {
                if let Some(path) = url.strip_prefix("file://") {
                    std::fs::read(path)
                        .with_context(|| format!("Failed to read image file {path}"))
                } else {
                    // Run reqwest::blocking on a standalone OS thread so its internal
                    // Tokio runtime is never created or dropped inside an outer async runtime.
                    let url_owned = url.clone();
                    let handle = std::thread::spawn(move || -> Result<Vec<u8>> {
                        let client = reqwest::blocking::Client::builder()
                            .timeout(Duration::from_secs(15))
                            .build()
                            .context("Failed to create HTTP client for image fetching")?;
                        let resp = client
                            .get(&url_owned)
                            .send()
                            .with_context(|| format!("Failed to fetch image URL {url_owned}"))?
                            .error_for_status()
                            .with_context(|| format!("HTTP error fetching image URL {url_owned}"))?;
                        Ok(resp.bytes()?.to_vec())
                    });
                    handle
                        .join()
                        .map_err(|_| anyhow::anyhow!("Image fetch thread panicked"))?
                }
            }
        }
    }

    /// Preprocess `CanonicalImage` into `(pixels_bf16, grid_thw, num_llm_tokens, image_hash)`.
    pub fn preprocess(&self, img: &CanonicalImage) -> Result<(Vec<u16>, [i32; 3], i32, u64)> {
        let raw_bytes = self.load_raw_bytes(img)?;
        let dyn_img = image::load_from_memory(&raw_bytes).context("Failed to decode image")?;
        let rgb = dyn_img.to_rgb8();
        let (w, h) = rgb.dimensions();

        let factor = self.patch_size * self.merge_size;
        let (new_h, new_w) = smart_resize(h, w, factor, self.min_pixels, self.max_pixels)?;
        let resized = if (new_w, new_h) != (w, h) {
            image::imageops::resize(&rgb, new_w, new_h, FilterType::CatmullRom)
        } else {
            rgb
        };
        let raw_rgb = resized.as_raw();

        let p = self.patch_size as usize;
        let m = self.merge_size as usize;
        let t_p = self.temporal_patch_size as usize;
        let h_p = (new_h as usize) / p;
        let w_p = (new_w as usize) / p;
        let h_blks = h_p / m;
        let w_blks = w_p / m;
        let width_px = new_w as usize;

        // Precompute normalized f32 values in CHW layout (C=3, H, W).
        let plane = (new_h as usize) * width_px;
        let mut chw = vec![0.0f32; 3 * plane];
        for y in 0..(new_h as usize) {
            let row_off = y * width_px;
            for x in 0..width_px {
                let px = (row_off + x) * 3;
                let idx = row_off + x;
                for c in 0..3 {
                    let norm = (raw_rgb[px + c] as f32 / 255.0 - self.image_mean[c])
                        / self.image_std[c];
                    chw[c * plane + idx] = norm;
                }
            }
        }

        // Exact Qwen2VL/Qwen4 patch ordering:
        // (grid_t=1, h_blk, w_blk, sub_h, sub_w, C, temp, p_h, p_w)
        let patch_dim = 3 * t_p * p * p;
        let mut pixels_bf16 = Vec::with_capacity(h_p * w_p * patch_dim);
        for hb in 0..h_blks {
            for wb in 0..w_blks {
                for sh in 0..m {
                    let y0 = (hb * m + sh) * p;
                    for sw in 0..m {
                        let x0 = (wb * m + sw) * p;
                        for c in 0..3 {
                            let c_off = c * plane;
                            // Temporal frame is duplicated `t_p` times.
                            for _t in 0..t_p {
                                for py in 0..p {
                                    let row_start = c_off + (y0 + py) * width_px + x0;
                                    for px in 0..p {
                                        pixels_bf16.push(float32_to_bf16_u16(chw[row_start + px]));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let digest = Blake2b64::digest(&raw_bytes);
        let mut hash_bytes = [0u8; 8];
        hash_bytes.copy_from_slice(&digest[..8]);
        let mut image_hash = u64::from_le_bytes(hash_bytes);
        if image_hash == 0 {
            image_hash = 1;
        }

        let num_llm_tokens = (h_blks * w_blks) as i32;
        Ok((pixels_bf16, [1, h_p as i32, w_p as i32], num_llm_tokens, image_hash))
    }
}
