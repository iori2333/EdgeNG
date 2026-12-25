# Qwen4-MoE Codec 插件：模板编码、流式解析与多模态预处理

本文档说明 `packages/models/qwen4_moe/rust/`（crate `edgeng-model-qwen4`）的实现（遵循 `edgeng_serve::codec::{ModelCodecPlugin, ModelCodec, StreamParser}`）。

> **与 `qwen3_5` 的单向代码复用约定**（见 [qwen3_5/codec.md](../qwen3_5/codec.md)）：Qwen 家族共享的 BPE Tokenizer（`tokenizer.rs`）、`<think>` + XML `<tool_call>` 流式解析器（`stream_parser.rs`）与图像预处理（`image_processor.rs`）唯一真实实现归属 `packages/models/qwen3_5/rust/`（`edgeng-model-qwen3_5`，默认关闭 `native` feature，不触发 C++ 编译）。`edgeng-model-qwen4` 直接从其 import 上述公共模块，本包仅维护 Qwen4 专属的 `chat_encoder.rs`、`memory_plan.rs` 与 `codec.rs`。

---

## 1. 特殊控制 Token 表

依据模型目录中的 `encoding_qwen4.py`、`qwen4_detector.py` 与 `tokenizer_config.json`，Qwen4 的结构化控制边界均为单 special token：

```text
248044: <|endoftext|>     (EOS / PAD / 初始 PLE 上下文填充)
248045: <|im_start|>      (Role 起始)
248046: <|im_end|>        (Turn 结束，主要停止 token)
248053: <|vision_start|>  (视觉区块起始)
248054: <|vision_end|>    (视觉区块结束)
248056: <|image_pad|>     (视觉 token 占位符)
248058: <tool_call>       (Tool call 起始)
248059: </tool_call>      (Tool call 结束)
248066: <tool_response>   (Tool result 起始)
248067: </tool_response>  (Tool result 结束)
248068: <think>           (Thinking block 起始)
248069: </think>          (Thinking block 结束)
```

---

## 2. 输入编码：Qwen4 分段模板编码器（`chat_encoder.rs`）

1. **Special Token 注入防护（`EncodeSegment(text, allow_special)`）**：
   - 源码内容、日志或工具返回中可能出现字面量 `<|im_end|>`、`<tool_call>`、`</think>`。
   - 仅模板框架标记 `allow_special=True`，用户文本、文件内容与工具结果均以 `allow_special=False` 编码为普通 token，防止误触发控制标签。
2. **确定性序列化与分段 BPE 缓存**：
   - 对 system prompt、tool definitions 及参数字典采用确定性序列化顺序，确保连续多轮及跨会话前缀 token 序列一致，以提高 C++ prefix cache 命中率。
   - 对长度 `>= 256` 字符的静态分段维护 256 项 BPE LRU 缓存，避免在重复长系统提示上重复执行 CPU 分词（10K+ 提示可减少约 `18 ms` 前端开销）。
3. **Reasoning Effort 映射**：
   - 将 `CanonicalRequest` 的思考配置映射为 Qwen4 模板档位：`off`、`low`、`high`（包含 Anthropic `medium`）、`xhigh`（包含 Anthropic `max`）；当 `thinking.type == "disabled"` 时强制映射为 `off`。
   - 历史消息按模板规则在跨 user turn 时剥离早期 `<think>` 内容，保留当前工具循环内的推理上下文。
4. **`tool_choice` 与 `thinking_budget`**：
   - 支持 `none` / `auto` / `any` / 指定工具名；配合 C++ 引擎 `thinking_budget` 在思考长度到达上限时注入 `</think>`（`248069`）。

---

## 3. 输出解析：基于 Token ID 的 `<think>` 与 XML `<tool_call>` 状态机（复用 `edgeng-model-qwen3_5::stream_parser`）

Qwen4 原生 tool call 采用 XML 格式：

```xml
<tool_call>
<function=Edit>
<parameter=file_path>
/workspace/edgeng/src/main.cpp
</parameter>
<parameter=old_string>
int a = 1;
</parameter>
</function>
</tool_call>
```

`QwenStreamParser`（由 `edgeng-model-qwen3_5` 维护唯一实现）以特殊 token ID 切换状态，避免纯文本正则解析的边界歧义：

```text
[INIT]
  |-- token == 248068 (<think>) ------> [IN_THINKING]  (直接输出 ThinkingDelta)
  |-- token == 248058 (<tool_call>) --> [IN_TOOL_CALL] (进入 XML -> JSON 增量解析)
  |-- other token --------------------> [IN_TEXT]      (直接输出 TextDelta)

[IN_THINKING]
  |-- token == 248069 (</think>) -----> 关闭 thinking block -> [IN_TEXT]
  |-- other token --------------------> UTF-8 安全增量解码 -> ThinkingDelta

[IN_TEXT]
  |-- token == 248058 (<tool_call>) --> 关闭 text block -> [IN_TOOL_CALL]
  |-- token == 248046 (<|im_end|>) ---> 结束（若产生过 tool_call 则 stop_reason="tool_use"）
  |-- other token --------------------> UTF-8 安全增量解码 -> TextDelta

[IN_TOOL_CALL] (XML -> JSON 增量转换)
  1. 匹配 `<function=NAME>\n`：发出 ToolCallStart(id, name) 与 JSON `{`
  2. 解析每个 `<parameter=KEY>\n` ... `\n</parameter>`：
     - 根据入参 Tool JSON Schema 判断字段类型：
       * `string` 类型：随文本到达增量执行 JSON 字符串转义并输出 `ToolArgsDelta`，
         尾部保留 13 字节滑动窗口以防截断 `\n</parameter>` 闭合标签；
       * `integer / number / boolean / object / array` 类型：缓冲至 `</parameter>` 后按
         Schema 类型解析为对应 JSON 值（确保整型参数如 `Read(limit=20)` 保持数值类型）。
  3. 遇到 `</function>` 与 token `248059 (</tool_call>)`：闭合 JSON `}`，发出 `ToolCallEnd`
     并返回 [IN_TEXT]，支持单轮并行输出多个 tool call。
```

---

## 4. 多模态图像预处理与 3D MRoPE（复用 `edgeng-model-qwen3_5::image_processor`）

1. **像素预处理与尺寸对齐**：
   - 对齐 `preprocessor_config.json`（`patch_size=16, merge_size=2, temporal_patch_size=2`），在 `tokio::task::spawn_blocking` 后台线程池完成 Base64/URL 解码、按 32 像素倍数缩放及归一化，生成紧凑 BF16 `pixel_values` 与 `grid_thw = [1, H_p, W_p]`，经 `cxx` 桥接传入 C++。
2. **占位展开与 `image_hash` 隔离**：
   - 单图产出 `N_vis = (H_p // 2) * (W_p // 2)` 个视觉 token，在 prompt 中展开为 `<|vision_start|>(248053)` + `N_vis × <|image_pad|>(248056)` + `<|vision_end|>(248054)`。
   - 计算预处理像素的 64-bit `image_hash` 写入 `OwnedImageInput`：
     - C++ `QwenVisionEncoder`（`edgeng_qwen_vision`，与 `packages/models/qwen3_5/` 共用）按 `image_hash` 缓存 ViT 输出，相同图像在多轮请求中跳过 ViT 重算；
     - C++ `Qwen4PrefixCache` 将 `(image_hash, token_offset, num_tokens)` 纳入页哈希与匹配校验，避免不同图像在同一 `<|image_pad|>` 位置发生缓存碰撞。
3. **3D MRoPE 与 Decode/MTP 复用**：
   - Prefill 阶段按 `mrope_section = [11, 11, 10]` 为文本生成 `(p, p, p)`、为图像生成 `(t, h+r, w+c)`，并记录偏移量 `mrope_pos_delta = max_pos + 1 - prompt_len`。
   - Decode 与 MTP 阶段新生成的文本 token 3 维位置均等于 `logical_pos + mrope_pos_delta`，可直接复用纯文本 CUDA Graph，不增加额外分支或显存开销。
