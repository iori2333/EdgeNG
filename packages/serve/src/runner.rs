//! Shared `CanonicalRequest` -> `CanonicalDelta` async stream driver.

use std::pin::Pin;
use std::sync::Arc;

use async_stream::stream;
use futures_core::Stream;
use futures_util::StreamExt;

use crate::codec::ModelCodec;
use crate::engine::{AsyncEngine, EngineFinishReason, EngineSamplingConfig};
use crate::ir::{CanonicalDelta, CanonicalRequest, EncodedPrompt, FinishKind};

pub type CanonicalDeltaStream = Pin<Box<dyn Stream<Item = CanonicalDelta> + Send>>;

struct StopSeqFilter {
    stop_seqs: Vec<String>,
    max_stop_bytes: usize,
    hold: String,
}

impl StopSeqFilter {
    fn new(stop_sequences: &[String]) -> Self {
        let stop_seqs: Vec<String> = stop_sequences
            .iter()
            .filter(|s| !s.is_empty())
            .cloned()
            .collect();
        let max_stop_bytes = stop_seqs.iter().map(|s| s.len()).max().unwrap_or(0);
        Self {
            stop_seqs,
            max_stop_bytes,
            hold: String::new(),
        }
    }

    fn enabled(&self) -> bool {
        !self.stop_seqs.is_empty()
    }

    fn filter(&mut self, chunk: &str) -> (String, Option<String>) {
        if self.stop_seqs.is_empty() {
            return (chunk.to_string(), None);
        }
        let mut buf = std::mem::take(&mut self.hold);
        buf.push_str(chunk);

        let mut earliest_idx: Option<usize> = None;
        let mut earliest_seq: Option<&str> = None;
        for seq in &self.stop_seqs {
            if let Some(idx) = buf.find(seq.as_str()) {
                if earliest_idx.map_or(true, |cur| idx < cur) {
                    earliest_idx = Some(idx);
                    earliest_seq = Some(seq.as_str());
                }
            }
        }
        if let (Some(idx), Some(seq)) = (earliest_idx, earliest_seq) {
            return (buf[..idx].to_string(), Some(seq.to_string()));
        }

        let keep = self.max_stop_bytes.saturating_sub(1);
        if buf.len() > keep {
            let mut split = buf.len() - keep;
            while split > 0 && !buf.is_char_boundary(split) {
                split -= 1;
            }
            let emit = buf[..split].to_string();
            self.hold = buf[split..].to_string();
            (emit, None)
        } else {
            self.hold = buf;
            (String::new(), None)
        }
    }

    fn take_hold(&mut self) -> String {
        std::mem::take(&mut self.hold)
    }
}

/// Encode request, drive the async C++ engine, parse tokens incrementally,
/// enforce `stop_sequences`, and automatically cancel the GPU slot when the
/// returned stream is dropped (client disconnect or request cancellation).
pub fn run_canonical_stream(
    engine: Arc<dyn AsyncEngine>,
    codec: Arc<dyn ModelCodec>,
    req: CanonicalRequest,
    pre_encoded: Option<EncodedPrompt>,
) -> CanonicalDeltaStream {
    Box::pin(stream! {
        let encoded = match pre_encoded {
            Some(enc) => enc,
            None => {
                let c = Arc::clone(&codec);
                let r = req.clone();
                match tokio::task::spawn_blocking(move || c.encode_request(&r)).await {
                    Ok(Ok(enc)) => enc,
                    Ok(Err(err)) => {
                        yield CanonicalDelta::Finish {
                            reason: FinishKind::Error,
                            prompt_tokens: 0,
                            cached_tokens: 0,
                            completion_tokens: 0,
                            stop_sequence: None,
                            error_message: err.to_string(),
                        };
                        return;
                    }
                    Err(join_err) => {
                        yield CanonicalDelta::Finish {
                            reason: FinishKind::Error,
                            prompt_tokens: 0,
                            cached_tokens: 0,
                            completion_tokens: 0,
                            stop_sequence: None,
                            error_message: format!("Encoding task panicked: {join_err}"),
                        };
                        return;
                    }
                }
            }
        };

        let mut parser = codec.create_stream_parser(&req.tools, encoded.initial_in_thinking);
        let (eff_top_p, eff_top_k) = codec.resolve_sampling_params(&req);
        let sampling = EngineSamplingConfig {
            temperature: req.temperature,
            top_p: eff_top_p,
            top_k: eff_top_k,
            max_tokens: req.max_tokens,
            thinking_budget: req.thinking_budget,
            mtp_k: req.mtp_k,
            seed: req.seed,
            stop_token_ids: encoded.stop_token_ids.clone(),
        };

        let mut stop_filter = StopSeqFilter::new(&req.stop_sequences);
        let mut matched_stop: Option<String> = None;
        let mut prompt_tokens = encoded.prompt_tokens();
        let mut cached_tokens = 0usize;
        let mut completion_tokens = 0usize;
        let mut raw_finish = EngineFinishReason::Stop;
        let mut error_message = String::new();
        let mut sent_prefill_usage = false;

        {
            // Dropping `eng_stream` (when breaking early on stop_sequence OR when
            // the client disconnects and drops this outer stream) immediately fires
            // `NativeEventStream::drop` -> `CppEngine::cancel(req_id)`.
            let mut eng_stream = engine.stream_generate(encoded, sampling);

            while let Some(ev) = eng_stream.next().await {
                if ev.prompt_tokens > 0 {
                    prompt_tokens = ev.prompt_tokens;
                }
                if ev.cached_tokens > 0 {
                    cached_tokens = ev.cached_tokens;
                }
                completion_tokens = ev.completion_tokens;

                if !sent_prefill_usage {
                    sent_prefill_usage = true;
                    yield CanonicalDelta::PrefillUsage {
                        prompt_tokens,
                        cached_tokens,
                    };
                }

                if !ev.token_ids.is_empty() {
                    for delta in parser.feed(&ev.token_ids) {
                        match delta {
                            CanonicalDelta::Text(txt) if stop_filter.enabled() => {
                                let (out_txt, hit) = stop_filter.filter(&txt);
                                if !out_txt.is_empty() {
                                    yield CanonicalDelta::Text(out_txt);
                                }
                                if let Some(seq) = hit {
                                    matched_stop = Some(seq);
                                    break;
                                }
                            }
                            other => {
                                let held = stop_filter.take_hold();
                                if !held.is_empty() {
                                    yield CanonicalDelta::Text(held);
                                }
                                yield other;
                            }
                        }
                    }
                    if matched_stop.is_some() {
                        break;
                    }
                }

                if ev.finish_reason != EngineFinishReason::None {
                    raw_finish = ev.finish_reason;
                    error_message = ev.error_message;
                    break;
                }
            }
        }

        if raw_finish == EngineFinishReason::Aborted && matched_stop.is_none() {
            yield CanonicalDelta::Finish {
                reason: FinishKind::Aborted,
                prompt_tokens,
                cached_tokens,
                completion_tokens,
                stop_sequence: None,
                error_message: String::new(),
            };
            return;
        }

        if matched_stop.is_none() {
            for delta in parser.finish() {
                match delta {
                    CanonicalDelta::Text(txt) if stop_filter.enabled() => {
                        let (out_txt, hit) = stop_filter.filter(&txt);
                        if !out_txt.is_empty() {
                            yield CanonicalDelta::Text(out_txt);
                        }
                        if let Some(seq) = hit {
                            matched_stop = Some(seq);
                            break;
                        }
                    }
                    other => {
                        let held = stop_filter.take_hold();
                        if !held.is_empty() {
                            yield CanonicalDelta::Text(held);
                        }
                        yield other;
                    }
                }
            }
            if matched_stop.is_none() {
                let held = stop_filter.take_hold();
                if !held.is_empty() {
                    yield CanonicalDelta::Text(held);
                }
            }
        }

        let final_reason = if matched_stop.is_some() {
            FinishKind::StopSequence
        } else {
            match raw_finish {
                EngineFinishReason::Error => FinishKind::Error,
                EngineFinishReason::Aborted => FinishKind::Aborted,
                EngineFinishReason::Length => FinishKind::Length,
                _ if parser.has_tool_calls() => FinishKind::ToolUse,
                _ => FinishKind::Stop,
            }
        };

        yield CanonicalDelta::Finish {
            reason: final_reason,
            prompt_tokens,
            cached_tokens,
            completion_tokens,
            stop_sequence: matched_stop,
            error_message,
        };
    })
}
