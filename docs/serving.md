# Rust Serving 前端、`cxx` 绑定与分组 CLI

本文档说明 `packages/serve/` 的 Rust (`axum` + `tokio`) 服务前端、`cxx` + Linux `eventfd` 异步桥接、三大 HTTP/SSE API 适配层、`ModelCodecPlugin` / `ModelCodec` 插件 SPI、Hugging Face Hub 模型解析与自动下载、分组子命令 CLI（`edgeng serve | inspect | bench`）以及面向 coding agent harness（如 Claude Code）的协议细节。

> 模型专有的特殊 token、chat template、tool call 解析与图像预处理见对应模型文档（例如 [qwen3_5/codec.md](qwen3_5/codec.md)、[qwen4_moe/codec.md](qwen4_moe/codec.md)）。

---

## 1. `cxx` + `eventfd` 异步桥接（`edgeng-core-ffi` & `engine.rs`）

### 1.1 事件通知机制
为避免前端轮询开销并让 C++ GPU 推理线程以最低延迟唤醒 HTTP/SSE 响应流，前后端通过事件队列 + Linux `eventfd` + Tokio `AsyncFd` 解耦：

```text
C++ AsyncServingEngine Thread               Rust Tokio Runtime (Axum / Hyper)
-----------------------------               ---------------------------------
1. GPU prefill/decode step 完成，产出 token_ids
2. 写入 ev_queue_ 并更新 prompt/cached 计数
3. write(event_fd, 1)                       ---> 4. epoll (AsyncFd<OwnedFd>) 唤醒 dispatcher
                                                 5. clear_ready() -> ffi.drain_events() 批量取出
                                                 6. 按 req_id 投递至对应 mpsc::UnboundedSender -> SSE
```

- **FD 安全**：Rust 通过 `fcntl(raw_fd, F_DUPFD_CLOEXEC, 0)` 复制独立 `OwnedFd` 交给 `AsyncFd`，与 C++ `~AsyncServingEngine()` 共享同一内核 `eventfd` 计数器且无双重 `close` 风险。
- **EPOLLET 零丢事件顺序**：每次唤醒先执行 `readiness.clear_ready()`，再调用 `ffi.drain_events()`，确保任何并发晚到的 `write(event_fd, 1)` 都会触发下一次 epoll 边沿通知。
- **Submit 无竞态**：在持有 `senders` 互斥锁期间依次调用 `ffi.submit()` 与 `map.insert(req_id, tx)`，消除首事件先于注册到达的窗口。

### 1.2 `cxx` 绑定对象与单二进制静态链接（`packages/serve/ffi/`）
`edgeng-core-ffi`（`build.rs` + `csrc/bridge.{h,cpp}` + `src/lib.rs`）通过 CMake + Ninja 仅静态构建并链接 `libedgeng_core.a`，不依赖具体模型或 CUDA 架构包；各模型 crate（`edgeng-model-qwen4`、`edgeng-model-qwen3_5`）保持纯 Rust（无 `build.rs`），由顶层 `build.rs` 按选定的 SM 架构 feature 一次性调用 CMake 静态构建包含全部已支持模型的 `libedgeng_models.a`（`static:+whole-archive`）、`libedgeng_kernels.a` 与 `libedgeng_comm_*.a` 并链接至单一 `edgeng` 二进制（零重复编译、零 `libedgeng_*.so` 运行时依赖，同时保留 `--plugin-so` 供外部动态插件扩展）：
- **`FfiEngineConfig`**：完整映射 `ServingEngineConfig`（`model_type`、`model_dir`、`device_ids`、`max_seq_len`、`max_batch_size`、`max_mtp_k`、`max_vram_bytes`、`max_vram_bytes_per_gpu`、`gpu_memory_utilization`、`host_kv_cache_bytes`、`use_cuda_graph`、`enable_mtp`、`enable_vision`、`enable_prefix_cache`、`enable_warmup`、`parallel_plan_json`、`parallel_overrides`、`model_options`）。
- **`FfiSamplingParams`**：`temperature`、`top_p`、`top_k`、`max_tokens`、`thinking_budget`、`mtp_k`、`seed`、`stop_token_ids`。
- **`FfiImageInput`**：`image_hash`（64-bit 哈希，用于 prefix cache 隔离）、`grid_thw`、`token_offset`、`num_tokens` 及 BF16 `pixels_bf16`。
- **`FfiTokenEvent` & `FfiServingMetrics`**：携带 `token_ids`、`finish_reason`、`prompt_tokens`、`cached_tokens`、`completion_tokens`；监控指标含 `avg_decode_tps`、`mtp_accept_rate`、`prefix_cache_hits` 以及内存规划结果 `effective_max_seq_len`、`kv_pool_gpu_*`、`kv_pool_host_*`、`parallel_plan_summary`。
- **`CppEngine`（`EngineHandle`）**：导出 `start(cfg, plugin_so_path)`、`stop()`、`event_fd()`、`submit()`、`cancel()`、`cancel_all()`、`drain_events()`、`metrics()`，以及 `list_backends()` 与 `validate_parallel_plan()`；其中 `cancel_all()` 为无锁原子操作以支持 `SIGINT`/`SIGTERM` 即时中止。

---

## 2. 统一内部 IR 与三协议适配器

`packages/serve/src/` 将入站请求归一化为 `CanonicalRequest`，经 `tokio::task::spawn_blocking` 调用模型插件编码并在流式解析中产出 `CanonicalDelta`，再映射到目标协议的 SSE 或 JSON 响应：

```text
  POST /v1/messages               (Anthropic Messages)   --+
  POST /v1/messages/count_tokens  (输入 token 计数)       --+--> [Inbound Adapter]
  POST /v1/chat/completions       (OpenAI Chat)          --+           |
  POST /v1/responses              (OpenAI Responses)     --+           v
                                                               CanonicalRequest
                                                                       |
                                                          [ModelCodec::encode_request]
                                                                       | EncodedPrompt
                                                            [NativeAsyncEngine (C++)]
                                                                       | EngineEvent
                                                         [StreamParser::feed / finish]
                                                                       | CanonicalDelta
  Anthropic SSE / JSON  <----------------------------------------------+
  OpenAI Chat SSE / JSON <---------------------------------------------+
  OpenAI Responses SSE / JSON <----------------------------------------+
```

### 协议特性对照

| 能力 | Anthropic `/v1/messages` | OpenAI `/v1/chat/completions` | OpenAI `/v1/responses` |
| :--- | :--- | :--- | :--- |
| **System 指令** | `system`（字符串或文本块数组） | `role: "system"` / `"developer"` | 顶层 `instructions` |
| **Reasoning / Effort** | `thinking: {type:"enabled"\|"adaptive"\|"disabled", budget_tokens}` + `output_config.effort`（`disabled` 优先）；输出 `thinking` block + `thinking_delta` + `signature_delta` | `reasoning_effort` / `enable_thinking`；输出 `delta.reasoning_content` | `reasoning: {effort, summary}`；输出 `response.reasoning_summary_text.delta` |
| **Tool Definitions** | `tools: [{name, description, input_schema}]` + `tool_choice` | `tools: [{type:"function", function:{...}}]` | `tools: [{type:"function", name, description, parameters}]` |
| **Tool Call 输出** | `content_block(tool_use)` + 流式 `input_json_delta`；`stop_reason="tool_use"` | `delta.tool_calls[...]`；`finish_reason="tool_calls"` | `response.output_item.added(function_call)` + `function_call_arguments.delta/.done` |
| **图像输入** | `{type:"image", source:{type:"base64"\|"url", ...}}` | `{type:"image_url", image_url:{url}}` | `{type:"input_image", image_url}` |
| **Prefix Cache 统计** | `input_tokens`（未命中增量）+ `cache_read_input_tokens`（在 `message_start` 与 `message_delta` 均上报） | `usage.prompt_tokens_details.cached_tokens` | `usage.input_tokens_details.cached_tokens` |
| **辅助端点** | `POST /v1/messages/count_tokens` | `GET /v1/models`、`GET /health`、`GET /metrics` | `previous_response_id` 256 项线程安全 LRU 会话链 |

---

## 3. `ModelCodecPlugin` / `ModelCodec` 插件 SPI

`packages/serve/src/codec.rs` 定义模型插件 SPI，保持 `packages/serve` 对具体模型零依赖；模型插件实现于 `packages/models/<model>/rust/` 并通过 `register_codec_plugin()` 在顶层装配二进制 `bin/edgeng.rs` 按 Cargo feature 注册：

| Trait 方法 | 作用 | 是否需要加载 tokenizer/权重 |
| :--- | :--- | :--- |
| `ModelCodecPlugin::register_cli_args(cmd, heading)` | 向动态参数组 `Model Options (<model_type>)` 注册模型专属 CLI 选项 | 否 |
| `ModelCodecPlugin::extract_model_options(matches)` | 将模型专属 CLI 参数提取为 C++ `model_options` 字典 | 否 |
| `ModelCodecPlugin::resolve_model_options(opts, mode, hf_opts)` | 解析模型专属路径或 Hugging Face 仓库（如 `--draft-model-dir`） | 否 |
| `ModelCodecPlugin::estimate_memory_plan(req)` | 供 `edgeng inspect` 在不加载权重的前提下计算显存/主机 KV Pool 与 `max_seq_len` 预估 | 否 |
| `ModelCodecPlugin::load_codec(model_dir)` | 加载运行时 `ModelCodec`（tokenizer、采样默认值、图像预处理器） | 是 |
| `ModelCodec::encode_request(req) -> EncodedPrompt` | 将规范化请求编码为 token ID、预处理图像与停止 token | 是 |
| `ModelCodec::create_stream_parser(tools, initial_in_thinking)` | 创建增量流式解析器 `StreamParser` | 是 |

---

## 4. Hugging Face Hub 模型解析与分组 CLI（`edgeng`）

### 4.1 本地路径与 Hugging Face Repo 自动解析（`packages/serve/src/hf.rs`）
`--model-dir`（别名 `--model`）以及模型插件的路径参数（如 `--draft-model-dir`）统一支持本地目录或 Hugging Face 仓库字符串：
- **本地路径**：已存在的路径，或以 `/`、`./`、`../`、`~` 开头、以 `/` 结尾的路径直接从本地加载，不触发网络请求。
- **Hugging Face 仓库 ID**：支持 `org/repo`、`org/repo@revision`、`hf://org/repo[@revision]`，并配合 `--hf-revision`、`--hf-token` 及标准环境变量（`HF_HUB_CACHE` / `HF_HOME` / `HF_ENDPOINT` / `HF_TOKEN` / `HF_HUB_OFFLINE`）。
- **标准缓存兼容与按需下载**：
  - 完全复用标准 `huggingface_hub` 缓存布局（`models--<org>--<repo>/{blobs,refs,snapshots/<sha>}` 相对符号链接），支持 ETag 去重与 HTTP `Range` 断点续传；
  - `edgeng inspect` 仅以 `ConfigOnly` 模式拉取轻量配置 JSON（不下载数十 GiB 权重）；
  - `edgeng serve` 以 `FullWeights` 模式补全全部 safetensors 权重与 tokenizer 文件（若本地缓存已完整则直接零网络复用）。

### 4.2 子命令与两阶段插件解析
- **`edgeng serve`**：启动 HTTP/SSE 推理服务（也兼容首参以 `-` 开头的隐式 `edgeng --model-dir ...` 写法）。
- **`edgeng inspect`**：通过 `nvidia-smi` 与 `/proc/meminfo` 探测硬件，调用插件 `estimate_memory_plan()` 输出显存/主机 KV Pool 预估与推导的 `effective_max_seq_len`（支持 `--json`；配置不可行时以退出码 `2` 退出）。
- **`edgeng bench`**：内置纯 Rust 低并发端到端与 Prefix Cache 基准（`packages/serve/src/bench.rs`）。

`edgeng serve` 与 `edgeng inspect` 按 5 个逻辑组组织参数，并在解析前预扫描 `--model-dir` / `--model` / `--model-type` 动态挂载对应模型插件参数：
1. **`Model & Plugin`**：`--model-dir`（别名 `--model`）、`--model-name`、`--model-type`、`--hf-revision`、`--hf-token`、`--plugin-so`、可重复 `--model-opt KEY=VAL`。
2. **`Server`**（仅 `serve`）：`--host`、`--port`。
3. **`Device & Memory Budget`**：`--devices`、`--parallel-plan`、`--parallel`、`--max-vram <SIZE[,SIZE...]>`、`--gpu-memory-utilization`、`--host-kv-cache-size <SIZE|auto|0>`、`--max-seq-len <TOKENS|auto>`。
4. **`Runtime & Scheduling`**：`--max-batch-size`、`--mtp-k`、`--no-mtp`、`--no-vision`、`--no-prefix-cache`、`--no-cuda-graph`、`--no-warmup`（仅 `serve`）。
5. **`Model Options (<model_type>)`**：检测到目标模型插件时动态附加；未指定模型时核心 CLI 不暴露任何模型专有选项。

```bash
# 查看通用共享选项
edgeng serve --help

# 查看包含目标模型插件选项的完整帮助（支持本地路径或 HF Repo ID）
edgeng serve --model RadixArk/Qwen4-35B-A3B-NVFP4 --help

# 不加载权重，快速检查显存预算与自动推导的 max_seq_len
edgeng inspect --model RadixArk/Qwen4-35B-A3B-NVFP4 --max-vram 18G --host-kv-cache-size 8G

# 启动服务：支持自动下载/复用 HF 缓存或直接加载本地目录
edgeng serve --model RadixArk/Qwen4-35B-A3B-NVFP4 --max-vram 18G --host-kv-cache-size 8G --max-batch-size 4
```

---

## 5. Coding Agent Harness 协议行为

面向 Claude Code 等客户端的适配约定：
1. **Anthropic SSE 事件序**：依次发送 `message_start`（携带精确 `input_tokens` 与 `cache_read_input_tokens`）、`ping`、`content_block_start`、`content_block_delta`、`content_block_stop`、`message_delta(stop_reason, usage)`、`message_stop`，并保持 block `index` 单调递增；`thinking` 块关闭前发送 SHA-256 32-hex `signature_delta`。
2. **可空字段与优先级处理**：兼容 `temperature: null`、`max_tokens: null`；当请求同时包含 `thinking: {type:"disabled"}` 与 `output_config: {effort:"high"}` 时，以 `disabled` 优先。
3. **`stop_reason` 映射**：响应包含 tool call 时返回 `"tool_use"`；正常停止返回 `"end_turn"`；达到长度上限返回 `"max_tokens"`；命中自定义停止串返回 `"stop_sequence"`。
4. **客户端断连取消与 `SIGINT`/`SIGTERM` 优雅退出**：
   - Axum/Hyper 在客户端断开连接时（无论流式 SSE 或非流式等待 prefill）会立即 drop 对应的 Stream/Future，触发 `NativeEventStream::drop` 直接调用 C++ `cancel(req_id)` 抢占 GPU 槽位，无需轮询；
   - `edgeng serve` 捕获首个 `SIGINT`/`SIGTERM` 时立刻调用无锁 `engine.cancel_all()` 唤醒挂起请求并触发优雅关闭（带 3s 兜底超时），在途推理负载下 `<1 s` 完成退出与资源回收。
5. **跨 token UTF-8 缓冲**：维护未闭合字节缓冲，仅在凑齐完整 UTF-8 字符时输出增量，避免多字节字符截断产生 `U+FFFD`。
