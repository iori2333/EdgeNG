# Python Serving Frontend、`nanobind` 绑定与 Agentic Harness 协议设计

本文档定义 EdgeNG 的 Layer 1（Serving 前端）与 C++20 引擎核心之间的 **`nanobind` 零拷贝异步桥接**、**三大标准 API（Anthropic Messages / OpenAI Chat / OpenAI Responses）统一适配架构**，以及面向 **Claude Code** 等 Coding Agent Harness 的 Qwen4 原生模板、`<think>` 推理流与 XML `<tool_call>` 流式解析器。

---

## 1. `nanobind` 零开销异步桥接设计（`_edgeng_ext`）

### 1.1 为什么选 `nanobind` + `eventfd`
- 相比 `pybind11`，`nanobind` 编译快、ABI 极轻量、对 Python 3.14+ 支持极佳，且支持 `nb::call_guard<nb::gil_scoped_release>()` 与 `nb::ndarray` 零拷贝传递。
- **核心问题**：C++ 推理引擎每一步（~2~4 ms）可能产出 1~6 个（MTP 接受的）Token。如果 Python 侧开 `while True: sleep(1ms)` 轮询，既浪费 CPU 又增加尾延迟；如果从 C++ 后台线程直接回调 Python 函数，会频繁抢占 GIL 阻塞 C++ Master 调度器。
- **EdgeNG 解法：`Lock-Free RingBuffer + Linux eventfd + asyncio.add_reader`**
  ```text
  C++ Master Thread                          Python AsyncIO Event Loop (FastAPI/Uvicorn)
  -----------------                          -------------------------------------------
  1. GPU Verify 完成, 产出 accepted tokens
  2. 写入 SPSC/MPSC Lock-Free EventRing
  3. write(event_fd, 1)  [单次轻量 syscall] --->  4. epoll 零轮询即时唤醒 reader callback
     (永不获取 GIL!)                               5. ext.drain_events() 一次性批量取出事件
                                                   6. 按 req_id 分发给对应 asyncio.Queue -> SSE
  ```
  - **收益**：C++ 调度线程 **100% 永不接触 GIL**，Python 侧 **零轮询 CPU 占用**，端到端通知延迟 `<10 μs`。

### 1.2 `nanobind` 导出接口设计
```cpp
// packages/serve/csrc/nanobind_module.cpp (仅链接 libedgeng_core.so，零模型/算子反向依赖)
NB_MODULE(_edgeng_ext, m) {
    nb::class_<SamplingParams>(m, "SamplingParams")
        .def_rw("temperature", &SamplingParams::temperature)
        .def_rw("top_p", &SamplingParams::top_p)
        .def_rw("top_k", &SamplingParams::top_k)
        .def_rw("max_tokens", &SamplingParams::max_tokens)
        .def_rw("thinking_budget", &SamplingParams::thinking_budget) // >0 时在引擎侧硬控 </think>
        .def_rw("stop_token_ids", &SamplingParams::stop_token_ids)
        .def_rw("seed", &SamplingParams::seed);

    nb::class_<TokenEvent>(m, "TokenEvent")
        .def_ro("req_id", &TokenEvent::req_id)
        .def_ro("token_ids", &TokenEvent::token_ids)       // 单次 MTP Verify 可能一次返回 1..K+1 个 token
        .def_ro("finish_reason", &TokenEvent::finish_reason) // NONE | STOP_TOKEN | LENGTH | ABORTED
        .def_ro("prompt_tokens", &TokenEvent::prompt_tokens)
        .def_ro("cached_tokens", &TokenEvent::cached_tokens) // Radix Prefix Cache 命中数
        .def_ro("completion_tokens", &TokenEvent::completion_tokens);

    nb::class_<ImageInput>(m, "ImageInput")
        .def(nb::init<>())
        .def_rw("image_hash", &ImageInput::image_hash)     // 64-bit XXH3，用于多模态 Radix Cache 与 ViT 缓存
        .def_rw("grid_thw", &ImageInput::grid_thw)         // [1, H_patches, W_patches]
        .def_rw("token_offset", &ImageInput::token_offset) // 在 prompt_ids 中 <|image_pad|> 起始偏移
        .def_rw("num_tokens", &ImageInput::num_tokens)     // (H_patches/2) * (W_patches/2)
        // 通过 nb::ndarray<nb::numpy, const uint16_t, nb::c_contig> 零拷贝接收预处理后的 BF16 pixel_values
        .def("set_pixels_bf16", &ImageInput::set_pixels_bf16);

    nb::class_<InferenceEngine>(m, "Engine")
        .def(nb::init<const EngineConfig&>(), nb::call_guard<nb::gil_scoped_release>())
        .def("event_fd", &InferenceEngine::event_fd)       // 交给 asyncio loop.add_reader
        .def("submit", &InferenceEngine::submit,           // prompt_ids + optional vector<ImageInput> + SamplingParams -> req_id
             nb::call_guard<nb::gil_scoped_release>())
        .def("cancel", &InferenceEngine::cancel,           // 客户端断开 SSE 时立刻抢占释放 GPU 计算
             nb::call_guard<nb::gil_scoped_release>())
        .def("drain_events", &InferenceEngine::drain_events) // 批量弹出所有待处理 TokenEvent
        .def("metrics", &InferenceEngine::metrics);        // 暴露 KV 利用率、MTP 接受率、tok/s
}
```

---

## 2. 统一内部协议 IR 与三大 API 适配器

为了同时高质量维护 **Anthropic Messages**、**OpenAI Chat Completions**、**OpenAI Responses** 三套接口而不写三份重复逻辑，Serving 层采用 **“协议入站归一 -> 共享编码/执行/流式解析管线 -> 协议出站映射”** 的漏斗架构：

```text
  POST /v1/messages               (Anthropic / Claude Code)  --+
  POST /v1/messages/count_tokens  (Claude Code 上下文计费)   --+--> [Inbound Adapter]
  POST /v1/chat/completions       (OpenAI Chat)              --+           |
  POST /v1/responses              (OpenAI Responses / Codex) --+           v
                                                                  CanonicalRequest
                                                                (messages, tools,
                                                                 thinking_cfg,
                                                                 cache_hints, params)
                                                                           |
                                                             [Qwen4 Segmented Encoder]
                                                                           | prompt_ids
                                                                [nanobind -> C++ Engine]
                                                                           | TokenEvent (batch ids)
                                                             [Qwen4 Streaming Parser]
                                                                           |
                                                                  CanonicalDelta Stream
                                                             (ThinkingDelta | TextDelta |
                                                              ToolCallStart | ToolArgsDelta |
                                                              ToolCallEnd | FinishUsage)
                                                                           |
  Anthropic SSE / JSON  <--------------------------------------------------+
  OpenAI Chat SSE / JSON <-------------------------------------------------+
  OpenAI Responses SSE / JSON <--------------------------------------------+
```

### 2.1 三大 API 关键特性对齐矩阵

| 能力维度 | Anthropic `/v1/messages`（Claude Code P0） | OpenAI `/v1/chat/completions` | OpenAI `/v1/responses` |
| :--- | :--- | :--- | :--- |
| **System 指令** | `system` 支持 `str` 或 `[{type:"text", text, cache_control}]` | `role: "system"` / `"developer"` | 顶层 `instructions` 字段 |
| **Thinking / Reasoning** | 入参 `thinking: {type:"enabled", budget_tokens}`；出参 `content_block (type="thinking")` + `thinking_delta` + `signature`（占位透传） | 入参 `reasoning_effort` / `enable_thinking`；出参 `delta.reasoning_content` | 入参 `reasoning: {effort, summary}`；出参 `response.reasoning_summary_text.delta` |
| **Tool Definitions** | `tools: [{name, description, input_schema}]` + `tool_choice: auto/any/tool/none` | `tools: [{type:"function", function:{name, description, parameters}}]` | `tools: [{type:"function", name, description, parameters}]` |
| **Tool Call 输出** | `content_block (type="tool_use", id="toolu_...", name)` + 流式 `input_json_delta`；`stop_reason = "tool_use"` | `delta.tool_calls[{index, id:"call_...", function:{name, arguments}}]`；`finish_reason = "tool_calls"` | `response.output_item.added (function_call)` + `response.function_call_arguments.delta` + `.done` |
| **Tool Result 回传** | `role:"user"` 内含 `{type:"tool_result", tool_use_id, content, is_error}` | `role:"tool"` + `tool_call_id` + `content` | `input` 列表中 `{type:"function_call_output", call_id, output}` |
| **图像多模态输入** | `content` 含 `{type:"image", source:{type:"base64"\|"url", media_type, data\|url}}`（Claude Code 贴报错/UI 截图必用！） | `{type:"image_url", image_url:{url:"data:...;base64,..."\|"http://...", detail}}` | `{type:"input_image", image_url:"..."}` |
| **Prefix Cache 指标** | `usage.cache_read_input_tokens` / `cache_creation_input_tokens` | `usage.prompt_tokens_details.cached_tokens` | `usage.input_tokens_details.cached_tokens` |
| **辅助端点** | `POST /v1/messages/count_tokens`（Claude Code 自动压缩上下文必调！） | `GET /v1/models` | `previous_response_id` 轻量内存会话链（可选 LRU 缓存） |

---

## 3. 模型插件化 Codec 与 Qwen4 原生模板 / 流式解析器

为了保持 `packages/serve`（L1 共享层）对具体模型完全解耦，`edgeng-serve` 只定义抽象接口 `BaseChatEncoder` / `BaseStreamParser` 并通过 Python `entry_points (edgeng.codecs)` 按 `model_type` 自动发现并加载具体模型包内的 Codec 实现。  
P0 实现位于 **`packages/models/qwen4_moe/python/edgeng_model_qwen4/`**，通过核查模型目录 `/data/models/huggingface/hub/models--nvidia--Qwen4-35B-A3B-NVFP4` 中的 `encoding_qwen4.py`、`qwen4_detector.py` 和 `tokenizer_config.json`，Qwen4 的协议格式具有极高的工程友好度：

### 3.1 特殊控制 Token 表（实测值）
```text
248044: <|endoftext|>     (EOS / PAD)
248045: <|im_start|>      (Role 开启)
248046: <|im_end|>        (Turn 结束 — 主要生成停止符)
248058: <tool_call>       (Tool Call 开启 — 单 Token!)
248059: </tool_call>      (Tool Call 结束 — 单 Token!)
248066: <tool_response>   (Tool Result 开启)
248067: </tool_response>  (Tool Result 结束)
248068: <think>           (Reasoning 开启 — 单 Token!)
248069: </think>          (Reasoning 结束 — 单 Token!)
```

### 3.2 输入侧：Segmented Chat Encoder（防注入 + 极致前缀缓存）
直接对齐官方 `encoding_qwen4.py` 的 **`EncodeSegment(text, allow_special)`** 机制：
1. **防控制符注入**：代码文件或工具输出中经常包含字面量 `<|im_end|>`、`<tool_call>`、`</think>`。只有模板框架本身标记 `allow_special=True`，用户消息/文件内容/工具输出一律 `allow_special=False`，杜绝 Coding Agent 读到源码里的特殊标签时出现错乱。
2. **Prefix Cache 确定性序列化（Claude Code 极速提速关键）**：
   - Claude Code 每轮交互都会发送相同的长 System Prompt + 几十个 Tool JSON Schema + 递增的历史对话。
   - Encoder 对 Tool Definitions 与参数字典采用**确定性序列化（不乱序、不插入易变时间戳）**，保证连续多轮交互的 Token 前缀 100% 字节一致，使 C++ 侧 Radix Prefix Cache 命中率高达 **95%+**（大幅削减 TTFT）。
3. **Thinking Budget 引擎级硬控**：
   - 当请求指定 `thinking.budget_tokens = B`（Anthropic API 常见）时，C++ 侧在 `<think>` 块内累计生成达 `B` 个 Token 时，在采样核里通过 Logits Mask 强制注入 `</think>`（248069）换行收尾，**避免模型无限思考耗光 `max_tokens` 导致无法发出 Tool Call**。

### 3.3 输出侧：Token-ID 边界 + Qwen4 XML 增量转 JSON 状态机

Qwen4 的原生工具调用输出格式（源自 `qwen4_detector.py`）为 **XML 格式**：
```xml
<tool_call>
<function=Edit>
<parameter=file_path>
/home/iori/workspace/edgeng/src/main.cpp
</parameter>
<parameter=old_string>
int a = 1;
</parameter>
</function>
</tool_call>
```

相比脆弱的纯字符串正则匹配，EdgeNG 的流式解析器利用 **`<think>` / `</think>` / `<tool_call>` / `</tool_call>` 全为单 Special Token** 的特性，实现 **零延迟、零误判的确定性 FSM**：

```text
[INIT]
  |-- token == 248068 (<think>) ------> [IN_THINKING]  (直接发射 ThinkingDelta，零缓冲延迟！)
  |-- token == 248058 (<tool_call>) --> [IN_TOOL_CALL] (进入 XML 增量解析器)
  |-- other token --------------------> [IN_TEXT]      (直接发射 TextDelta，零缓冲延迟！)

[IN_THINKING]
  |-- token == 248069 (</think>) -----> 关闭 thinking block -> [IN_TEXT]
  |-- other token --------------------> 增量 UTF-8 解码 -> ThinkingDelta

[IN_TEXT]
  |-- token == 248058 (<tool_call>) --> 关闭 text block -> [IN_TOOL_CALL]
  |-- token == 248046 (<|im_end|>) ---> Finish (stop_reason = tool_use 若曾有 tool call，否则 end_turn)
  |-- other token --------------------> 增量 UTF-8 解码 -> TextDelta

[IN_TOOL_CALL] (XML -> JSON 实时流式转译)
  1. 解析 `<function=NAME>\n`: 立刻发射 ToolCallStart(id, name)，输出 JSON `{`
  2. 循环解析 `<parameter=KEY>\n` ... `\n</parameter>`:
     - 根据入参 Tool 的 JSON Schema (`_schema_type`) 判断字段类型：
       * 若为 `string`（如代码内容、shell 命令）：**无需等参数结束！边收到文本增量边做 JSON 字符串转义，实时发射 `ToolArgsDelta`（`input_json_delta`）**！仅尾部保留 `len("\n</parameter>")` 13 字节滑动窗口防截断标签。
       * 若为 `integer / number / boolean / object / array`：缓冲该参数值至 `</parameter>`，用 `json.loads` 规范化校验后发射合法 JSON 值。
  3. 收到 `</function>` + token `248059 (</tool_call>)`：补全 JSON `}`，发射 `ToolCallEnd` -> 回到 [IN_TEXT]（支持单轮多并行 Tool Calls！）。
```

> **对 Claude Code 的体验红利**：当模型调用 `Write` / `Edit` 工具写几百行代码时，由于 `string` 参数支持 **实时流式 JSON 转义输出**，Claude Code 终端不会卡死等整段写完，而是能丝滑实时显示工具调用进度；同时若用户按 `Ctrl+C` 中断，FastAPI 监听 `request.is_disconnected()` 立刻调 `engine.cancel(req_id)`，下一拍（<3 ms）即释放双卡 GPU 算力！

### 3.4 多模态图像预处理与 `3D MRoPE` 协同（`image_processor.py`）
1. **统一解码与安全边界**：Python 侧在独立 `ThreadPoolExecutor` 中完成 Base64/URL 解码（Pillow / OpenCV），避免阻塞 AsyncIO 事件循环；强制校验单图最大像素预算（对齐 `preprocessor_config.json`: `patch_size=16, merge_size=2, temporal_patch_size=2`，智能缩放至 `32` 像素倍数，默认上限可配置如 `max_pixels = 1280*1280` 对应最多 `1600` visual tokens，防止恶意超大图撑爆 Prefill Scratchpad）。
2. **精确占位展开与防哈希碰撞**：
   - 每张图经预处理得到 `grid_thw = (1, H_p, W_p)`，产出 `N_vis = (H_p // 2) * (W_p // 2)` 个视觉 Token，在 Prompt 中展开为 `<|vision_start|>(248053)` + `N_vis × <|image_pad|>(248056)` + `<|vision_end|>(248054)`。
   - 同时计算归一化图像像素的 **64-bit XXH3 `image_hash`**，随 `ImageInput` 经 `nanobind` 零拷贝传给 C++，确保不同图片在 Radix Prefix Tree 中绝不碰撞、相同截图在多轮对话中 100% 命中缓存！

---

## 4. Claude Code 接入专项 Checklist

为保证接上 Claude Code (`ANTHROPIC_BASE_URL=http://127.0.0.1:8000`) 即刻丝滑运行，设计阶段锁定以下 6 项硬性保障：
1. **严格 Anthropic SSE 事件序**：`message_start` -> `ping` -> `content_block_start(index=0, thinking)` -> `content_block_delta` -> `content_block_stop` -> `content_block_start(index=1, text/tool_use)` -> ... -> `message_delta(stop_reason, usage)` -> `message_stop`（严格维护单调递增 `index`）。
2. **`/v1/messages/count_tokens` 原生支持**：直接调用同一个 `Qwen4ChatEncoder` 精确计 Token，让 Claude Code 的上下文进度条与自动 Compact 准确无误。
3. **`stop_reason` 语义精确**：只要本轮响应包含至少一个 `<tool_call>`，`stop_reason` 必须为 `"tool_use"`（即使后面跟着 `<|im_end|>`）；正常结束为 `"end_turn"`；撞上限为 `"max_tokens"`。
4. **回传 `thinking` 块处理**：Claude Code 多轮对话回传历史 assistant 消息里的 `thinking` block（带 `signature`）时，Encoder 按 Qwen4 规范正确决定是否保留/剥离历史 `<think>`（通常仅保留当前轮 tool 循环内思考，跨 user turn 剥离旧思考以省上下文并匹配训练分布）。
5. **UTF-8 多字节跨 Token 安全解码**：BPE 单 Token 可能切在中文/Emoji 字节中间，维护增量 Byte-Buffer 仅在凑齐合法 UTF-8 字符时吐出 Delta（绝不吐 `U+FFFD` 乱码）。
6. **`tool_choice` 约束支持**：支持 `none`（屏蔽 `<tool_call>` token 248058）、`any` / 指定 `{type:"tool", name:"X"}`（在思考结束后强制引导输出 `<tool_call>\n<function=X>\n` 前缀）。
