# Qwen3.5 Codec 插件：Tokenizer、模板编码、流式解析与多模态预处理

本文档说明 `packages/models/qwen3_5/rust/`（crate `edgeng-model-qwen3_5`）的设计与实现（遵循 `edgeng_serve::codec::{ModelCodecPlugin, ModelCodec, StreamParser}`）。同时，该 crate 的纯 Rust 公共模块（`tokenizer`、`stream_parser`、`image_processor`）作为 Qwen 家族唯一维护源，供 `edgeng-model-qwen4` 以 `default-features = false` 单向复用。

---

## 1. 控制 Token 表与统一 BPE Tokenizer（`tokenizer.rs`）

依据 `RadixArk/Qwen3.8-27B-NVFP4` 的 `tokenizer.json` 与 `tokenizer_config.json`，Qwen3.5 与 Qwen4 共享完全一致的 248,044 基础词表与结构化控制 token ID：

```text
248044: <|endoftext|>     (EOS / PAD)
248045: <|im_start|>      (Role 起始)
248046: <|im_end|>        (Turn 结束，主要停止 token)
248053: <|vision_start|>  (视觉区块起始)
248054: <|vision_end|>    (视觉区块结束)
248056: <|image_pad|>     (视觉 token 占位符)
248057: <|video_pad|>     (视频 token 占位符)
248058: <tool_call>       (Tool call 起始)
248059: </tool_call>      (Tool call 结束)
248066: <tool_response>   (Tool result 起始)
248067: </tool_response>  (Tool result 结束)
248068: <think>           (Thinking block 起始)
248069: </think>          (Thinking block 结束)
```

### 双格式零 Python BPE 加载器（`QwenTokenizer`）
- **格式自适应**：`Qwen3.8-27B-NVFP4` 提供标准 Hugging Face `tokenizer.json`（及 `vocab.json` + `merges.txt`，无 `tiktoken.model`），而 `Qwen4-35B-A3B-NVFP4` 根目录提供 `tiktoken.model`。统一加载器按以下顺序自动构建 `CoreBPE`（保持 `tiktoken-rs` 级分词性能、防 special token 注入与 `IncrementalUtf8Decoder` 多字节安全解码）：
  1. 若目录存在 `tiktoken.model`：直接加载 base64 rank 表（兼容 `qwen4_moe`）；
  2. 否则从 `tokenizer.json`（优先）或 `vocab.json` + `merges.txt` 解析 GPT-2 字节映射词表与 `added_tokens`，构建等价 `CoreBPE` 与 `id_to_bytes` 表。
- **Special Token 注入防护**：仅模板框架使用 `allow_special = true`，用户输入、代码片段和工具返回一律以 `allow_special = false` 编码为普通 token。

---

## 2. Qwen3.5 分段模板编码器（`chat_encoder.rs`）

严格对齐 `RadixArk/Qwen3.8-27B-NVFP4` 中的 `chat_template.jinja`：

1. **Reasoning Effort 与系统指令注入**：
   - 支持 `enable_thinking = true`（默认）与 `enable_thinking = false`（`ReasoningEffort::Off` 或 Anthropic `thinking.type == "disabled"`）；
   - 开启思考时将 `CanonicalRequest.reasoning_effort` 映射为模板 3 档：`xhigh`（默认，对应 `XHigh` / `max` 或未指定）、`medium`（对应 `High` / `Medium`）、`low`（对应 `Low`）：
     - `xhigh`：在 `system` 块首部注入模板定义的 `Reasoning effort is set to xhigh...` 指令；
     - `low`：在 `system` 块首部注入 `Reasoning effort is set to low...` 指令；
     - `medium`：不注入额外 effort 系统指令；
   - 生成前缀（`add_generation_prompt`）：
     - 开启思考：输出 `<|im_start|>assistant\n<think>\n`（初始 `StreamParser` 处于 `IN_THINKING` 状态）；
     - 关闭思考：输出 `<|im_start|>assistant\n<think>\n\n</think>\n\n`（初始 `StreamParser` 处于 `IN_TEXT` 状态）。
2. **Tools 与 System 块合并**：
   - 当请求包含 `tools` 时，按模板将 `reasoning_instructions`、`# Tools ... <tools>...</tools>` 与 `<IMPORTANT>` XML 工具调用说明置于单个 `<|im_start|>system` 块中，若有用户 `system` 消息则以 `\n\n` 追加在末尾。
   - 保持工具 JSON 与参数键确定性排序 + 长分段 256 项 BPE LRU 缓存，最大化 C++ Prefix Cache 命中率。
3. **多轮历史与 `preserve_thinking`**：
   - 默认按模板规则保留当前工具循环内（`index > last_query_index`）及历史 assistant 消息的 `<think>\n...\n</think>\n\n` 区块；连续 `tool` 消息合并进同一个 `<|im_start|>user` 轮次并用 `<tool_response>\n...\n</tool_response>` 包裹。

---

## 3. 输出流式解析与多模态预处理（`stream_parser.rs` & `image_processor.rs`）

- **`QwenStreamParser`（`stream_parser.rs`）**：与 Qwen4 完全一致的 token-ID 状态机（`[INIT] / [IN_THINKING] / [IN_TEXT] / [IN_TOOL_CALL]`），将 `<tool_call><function=NAME><parameter=KEY>...</parameter></function></tool_call>` 按入参 JSON Schema 类型增量转义输出为标准 JSON `ToolArgsDelta`，支持单轮并行多 tool call。
- **`QwenImageProcessor`（`image_processor.rs`）**：严格匹配 `preprocessor_config.json`（`Qwen2VLImageProcessorFast`，`patch_size=16, temporal_patch_size=2, merge_size=2, mean=std=0.5, shortest_edge=65536, longest_edge=16777216`），产出 2×2 spatial-merge 排布的 BF16 `pixel_values`、`grid_thw` 与 64-bit Blake2b `image_hash`，并与 3D MRoPE（`mrope_section = [11, 11, 10]`）协同。

---

## 4. Cargo Feature 隔离与 `qwen4_moe` 复用方式

```toml
# packages/models/qwen3_5/rust/Cargo.toml
[features]
default = []            # 默认仅作纯 Rust 库被其他 Qwen 家族 crate 引用，不触发 CMake/CUDA 编译
native = []             # 由根 Cargo.toml 的 `model-qwen3-5` 开启，编译并静态注册 C++ qwen3_5 后端
sm86 = []
sm89 = []
sm120 = []
comm-pcie-dual = []
```

- `edgeng-model-qwen4` 依赖 `edgeng-model-qwen3_5 = { path = "../../qwen3_5/rust", default-features = false }`，直接 `pub use` / `use` 其 `tokenizer`、`stream_parser`、`image_processor` 模块；
- 仅构建 `--features model-qwen4-moe` 时，`qwen3_5/rust/build.rs` 检测到未开启 `CARGO_FEATURE_NATIVE` 即直接返回，零 C++ 重编、零 `qwen3_5` 符号注入。
