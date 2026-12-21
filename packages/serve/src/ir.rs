//! Model- and protocol-agnostic Canonical IR for EdgeNG serving.

use serde_json::Value;

/// Raw image payload normalized from Anthropic or OpenAI APIs.
#[derive(Debug, Clone)]
pub enum ImageSource {
    Base64(String),
    Url(String),
    Bytes(Vec<u8>),
}

#[derive(Debug, Clone)]
pub struct CanonicalImage {
    pub source: ImageSource,
    pub media_type: String,
}

/// Single multimodal content item inside a message.
#[derive(Debug, Clone)]
pub enum CanonicalContentPart {
    Text(String),
    Image(CanonicalImage),
}

/// Assistant function call record.
#[derive(Debug, Clone)]
pub struct CanonicalToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

/// Normalized function tool declaration.
#[derive(Debug, Clone)]
pub struct CanonicalTool {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

impl Role {
    pub fn from_str_lossy(s: &str) -> Self {
        match s {
            "system" | "developer" => Role::System,
            "assistant" => Role::Assistant,
            "tool" => Role::Tool,
            _ => Role::User,
        }
    }
}

/// Normalized chat message.
#[derive(Debug, Clone)]
pub struct CanonicalMessage {
    pub role: Role,
    pub content: Vec<CanonicalContentPart>,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<CanonicalToolCall>,
    pub tool_call_id: Option<String>,
    pub name: Option<String>,
}

impl CanonicalMessage {
    pub fn text(role: Role, text: impl Into<String>) -> Self {
        Self {
            role,
            content: vec![CanonicalContentPart::Text(text.into())],
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    XHigh,
    High,
    Medium,
    Low,
    Off,
}

impl ReasoningEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            ReasoningEffort::XHigh => "xhigh",
            ReasoningEffort::High => "high",
            ReasoningEffort::Medium => "medium",
            ReasoningEffort::Low => "low",
            ReasoningEffort::Off => "off",
        }
    }
}

/// Protocol-independent generation request.
#[derive(Debug, Clone)]
pub struct CanonicalRequest {
    pub model: String,
    pub messages: Vec<CanonicalMessage>,
    pub tools: Vec<CanonicalTool>,
    pub tool_choice: Option<Value>,
    pub stream: bool,
    pub temperature: f32,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub max_tokens: i32,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub thinking_budget: i32,
    pub preserve_thinking: bool,
    pub stop_sequences: Vec<String>,
    pub mtp_k: i32,
    pub seed: u64,
}

impl CanonicalRequest {
    pub fn new(model: impl Into<String>, messages: Vec<CanonicalMessage>) -> Self {
        Self {
            model: model.into(),
            messages,
            tools: Vec::new(),
            tool_choice: None,
            stream: false,
            temperature: 0.0,
            top_p: None,
            top_k: None,
            max_tokens: 2048,
            enable_thinking: None,
            reasoning_effort: None,
            thinking_budget: 0,
            preserve_thinking: true,
            stop_sequences: Vec::new(),
            mtp_k: -1,
            seed: 0,
        }
    }
}

/// Vision-ready BF16 patch tensor with prompt alignment metadata.
#[derive(Debug, Clone)]
pub struct PreprocessedImage {
    pub image_hash: u64,
    pub grid_thw: [i32; 3],
    pub token_offset: i32,
    pub num_tokens: i32,
    pub pixels_bf16: Vec<u16>,
}

/// Tokenized prompt and preprocessed multimodal inputs ready for C++ engine.
#[derive(Debug, Clone)]
pub struct EncodedPrompt {
    pub token_ids: Vec<i32>,
    pub images: Vec<PreprocessedImage>,
    pub stop_token_ids: Vec<i32>,
    pub initial_in_thinking: bool,
}

impl EncodedPrompt {
    pub fn prompt_tokens(&self) -> usize {
        self.token_ids.len()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishKind {
    Stop,
    Length,
    ToolUse,
    StopSequence,
    Aborted,
    Error,
}

#[derive(Debug, Clone)]
pub enum CanonicalDelta {
    PrefillUsage {
        prompt_tokens: usize,
        cached_tokens: usize,
    },
    Thinking(String),
    Text(String),
    ToolCallStart {
        index: usize,
        call_id: String,
        name: String,
    },
    ToolArgsDelta {
        index: usize,
        json_delta: String,
    },
    ToolCallEnd {
        index: usize,
    },
    Finish {
        reason: FinishKind,
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
        stop_sequence: Option<String>,
        error_message: String,
    },
}
