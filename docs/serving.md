# Python Serving 前端、`nanobind` 绑定与分组 CLI

本文档说明 `packages/serve/` 的 `nanobind` + `eventfd` 异步桥接、三大 HTTP/SSE API 适配层、`BaseModelCodec` 插件 SPI、分组子命令 CLI（`edgeng serve | inspect | bench`）以及面向 coding agent harness（如 Claude Code）的协议细节。

> 模型专有的特殊 token、chat template、tool call 解析与图像预处理见对应模型文档（例如 [docs/qwen4_moe/codec.md](file:///home/iori/workspace/edgeng/docs/qwen4_moe/codec.md)）。

---

## 1. `nanobind` + `eventfd` 异步桥接（`_edgeng_ext`）

### 1.1 事件通知机制
为避免 Python 侧轮询开销以及 C++ 引擎线程争用 GIL，前后端通过事件环形缓冲 + Linux `eventfd` + `asyncio.add_reader` 解耦：

```text
C++ AsyncServingEngine Thread               Python AsyncIO Event Loop (FastAPI / Uvicorn)
-----------------------------               ---------------------------------------------
1. GPU prefill/decode step 完成，产出 token_ids
2. 写入事件队列并更新 prompt/cached 计数
3. write(event_fd, 1)                       ---> 4. epoll 唤醒 reader callback
   (不获取 Python GIL)                           5. ext.drain_events() 批量取出 TokenEvent
                                                 6. 按 req_id 投递至对应 asyncio.Queue -> SSE
```

### 1.2 绑定对象（`packages/serve/csrc/nanobind_module.cpp`）
`_edgeng_ext` 仅链接 `libedgeng_core.so`，不依赖具体模型或 CUDA 架构包：
- **`ServingEngineConfig`**：`model_type`、`model_dir`、`device_ids`、`max_seq_len`（`0=auto`）、`max_batch_size`、`max_mtp_k`、`max_vram_bytes`、`max_vram_bytes_per_gpu`、`gpu_memory_utilization`、`host_kv_cache_bytes`（`-1=auto, 0=off, >0=explicit`）、`use_cuda_graph`、`enable_mtp`、`enable_vision`、`enable_prefix_cache`、`enable_warmup`、`model_options`（字符串键值表）。
- **`SamplingParams`**：`temperature`、`top_p`、`top_k`、`max_tokens`、`thinking_budget`、`mtp_k`、`seed`、`stop_token_ids`。
- **`OwnedImageInput`**：`image_hash`（64-bit 哈希，用于 prefix cache 隔离）、`grid_thw`、`token_offset`、`num_tokens`，以及经 `nb::ndarray` 零拷贝传入的 BF16 `pixels_bf16`。
- **`TokenEvent` & `ServingMetrics`**：携带 `token_ids`、`finish_reason`、`prompt_tokens`、`cached_tokens`、`completion_tokens`；监控指标含 `avg_decode_tps`、`mtp_accept_rate`、`prefix_cache_hits` 以及内存规划结果 `effective_max_seq_len`、`kv_pool_gpu_*`、`kv_pool_host_*`。
- **`AsyncServingEngine`**：导出 `start(cfg, plugin_so_path)`、`stop()`、`event_fd()`、`submit()`、`cancel()`、`cancel_all()`、`drain_events()`、`metrics()`；阻塞接口均使用 `nb::call_guard<nb::gil_scoped_release>()` 释放 GIL，其中 `cancel_all()` 为无锁原子操作以支持 `SIGINT`/`SIGTERM` 信号处理函数安全调用。

---

## 2. 统一内部 IR 与三协议适配器

`packages/serve/python/edgeng_serve/` 将入站请求归一化为 `CanonicalRequest`，经模型插件编码和流式解析产出 `CanonicalDelta`，再映射到目标协议的 SSE 或 JSON 响应：

```text
  POST /v1/messages               (Anthropic Messages)   --+
  POST /v1/messages/count_tokens  (输入 token 计数)       --+--> [Inbound Adapter]
  POST /v1/chat/completions       (OpenAI Chat)          --+           |
  POST /v1/responses              (OpenAI Responses)     --+           v
                                                               CanonicalRequest
                                                                       |
                                                        [BaseModelCodec.encode_request]
                                                                       | EncodedPrompt
                                                            [NativeAsyncEngine (C++)]
                                                                       | EngineEvent
                                                        [BaseStreamParser.feed/finish]
                                                                       | CanonicalDelta
  Anthropic SSE / JSON  <----------------------------------------------+
  OpenAI Chat SSE / JSON <---------------------------------------------+
  OpenAI Responses SSE / JSON <----------------------------------------+
```

### 协议特性对照

| 能力 | Anthropic `/v1/messages` | OpenAI `/v1/chat/completions` | OpenAI `/v1/responses` |
| :--- | :--- | :--- | :--- |
| **System 指令** | `system`（字符串或文本块数组） | `role: "system"` / `"developer"` | 顶层 `instructions` |
| **Reasoning / Effort** | `thinking: {type:"enabled"\|"adaptive"\|"disabled", budget_tokens}` + `output_config.effort`（`disabled` 优先）；输出 `thinking` block + `thinking_delta` | `reasoning_effort` / `enable_thinking`；输出 `delta.reasoning_content` | `reasoning: {effort, summary}`；输出 `response.reasoning_summary_text.delta` |
| **Tool Definitions** | `tools: [{name, description, input_schema}]` + `tool_choice` | `tools: [{type:"function", function:{...}}]` | `tools: [{type:"function", name, description, parameters}]` |
| **Tool Call 输出** | `content_block(tool_use)` + 流式 `input_json_delta`；`stop_reason="tool_use"` | `delta.tool_calls[...]`；`finish_reason="tool_calls"` | `response.output_item.added(function_call)` + `function_call_arguments.delta/.done` |
| **图像输入** | `{type:"image", source:{type:"base64"\|"url", ...}}` | `{type:"image_url", image_url:{url}}` | `{type:"input_image", image_url}` |
| **Prefix Cache 统计** | `input_tokens`（未命中增量）+ `cache_read_input_tokens`（在 `message_start` 与 `message_delta` 均上报） | `usage.prompt_tokens_details.cached_tokens` | `usage.input_tokens_details.cached_tokens` |
| **辅助端点** | `POST /v1/messages/count_tokens` | `GET /v1/models`、`GET /health`、`GET /metrics` | `previous_response_id` 内存会话链 |

---

## 3. `BaseModelCodec` 插件 SPI 与 CLI 钩子

`packages/serve/python/edgeng_serve/codec_base.py` 定义模型插件接口，通过 `detect_model_type(model_dir)` 读取 `config.json` 并经 `ensure_codec_registered()` 按命名约定动态导入 `packages/models/<model>/python/edgeng_model_<family>`：

| 方法 | 作用 | 是否需要初始化 tokenizer/权重 |
| :--- | :--- | :--- |
| `encode_request(CanonicalRequest) -> EncodedPrompt` | 将规范化请求编码为 token ID、预处理图像与前缀边界 | 是 |
| `create_stream_parser(tools, initial_in_thinking) -> BaseStreamParser` | 创建增量流式解析器，产出 `PrefillUsageDelta / ThinkingDelta / TextDelta / ToolCall*` | 是 |
| `count_tokens(CanonicalRequest) -> int` | 计算包含视觉占位 token 在内的输入 token 数 | 是 |
| `@classmethod register_cli_args(group)` | 向动态参数组 `Model Options (<model_type>)` 注册模型专属 CLI 选项 | 否 |
| `@classmethod extract_model_options(args) -> dict[str, str]` | 将模型专属 CLI 参数提取为 C++ `model_options` 字典 | 否 |
| `@classmethod estimate_memory_plan(...) -> dict \| None` | 供 `edgeng inspect` 在不加载权重的前提下计算显存/主机 KV Pool 与 `max_seq_len` 预估 | 否 |

---

## 4. 分组子命令 CLI（`edgeng`）

`packages/serve/pyproject.toml` 注册控制台入口 `edgeng = edgeng_serve.cli:main`，并保留对无子命令写法 `python -m edgeng_serve.cli --model-dir ...` 的向后兼容（自动路由至 `serve`）：

### 4.1 子命令
- **`edgeng serve`**：启动 HTTP/SSE 推理服务。
- **`edgeng inspect`**：通过 `nvidia-smi` 与 `/proc/meminfo` 探测硬件，调用插件 `estimate_memory_plan()` 输出显存/主机 KV Pool 预估与推导的 `effective_max_seq_len`（支持 `--json`；配置不可行时以退出码 `2` 退出）。
- **`edgeng bench`**：转发参数至 `packages/serve/benchmarks/bench_e2e_low_concurrency.py`。

### 4.2 参数分组与两阶段插件解析
`edgeng serve` 与 `edgeng inspect` 按以下 5 个逻辑组组织参数；解析前先预扫描 `--model-dir` / `--model-type` 加载对应 `BaseModelCodec` 类，使 `--help` 也能按需展示模型插件参数：
1. **`Model & Plugin`**：`--model-dir`、`--model-name`、`--model-type`、`--plugin-so`、可重复 `--model-opt KEY=VAL`。
2. **`Server`**（仅 `serve`）：`--host`、`--port`。
3. **`Device & Memory Budget`**：`--devices`、`--max-vram <SIZE[,SIZE...]>`（如 `18G`、`17.5GiB`、`18G,18G`）、`--gpu-memory-utilization`（默认 `0.90`）、`--host-kv-cache-size <SIZE|auto|0>`（默认 `auto`）、`--max-seq-len <TOKENS|auto>`（默认 `auto`，支持 `128k` 简写）。
4. **`Runtime & Scheduling`**：`--max-batch-size`、`--mtp-k`、`--no-mtp`、`--no-vision`、`--no-prefix-cache`、`--no-cuda-graph`、`--no-warmup`（仅 `serve`，默认开启启动预热）。
5. **`Model Options (<model_type>)`**：检测到目标模型插件时动态附加；未指定模型时核心 CLI 不暴露任何模型专有选项。

```bash
# 查看通用共享选项
edgeng serve --help

# 查看包含目标模型插件选项的完整帮助
edgeng serve --model-dir /path/to/model --help

# 不加载权重，快速检查显存预算与自动推导的 max_seq_len
edgeng inspect --model-dir /path/to/model --max-vram 18G --host-kv-cache-size 8G

# 启动服务：每卡上限 18 GiB，主机侧 pinned KV Pool 8 GiB，自动推导 max_seq_len
edgeng serve --model-dir /path/to/model --max-vram 18G --host-kv-cache-size 8G --max-batch-size 4
```

---

## 5. Coding Agent Harness 协议行为

面向 Claude Code 等客户端的适配约定：
1. **Anthropic SSE 事件序**：依次发送 `message_start`（携带精确 `input_tokens` 与 `cache_read_input_tokens`）、`ping`、`content_block_start`、`content_block_delta`、`content_block_stop`、`message_delta(stop_reason, usage)`、`message_stop`，并保持 block `index` 单调递增。
2. **可空字段与优先级处理**：兼容 `temperature: null`、`max_tokens: null`；当请求同时包含 `thinking: {type:"disabled"}` 与 `output_config: {effort:"high"}` 时，以 `disabled` 优先。
3. **`stop_reason` 映射**：响应包含 tool call 时返回 `"tool_use"`；正常停止返回 `"end_turn"`；达到长度上限返回 `"max_tokens"`。
4. **客户端断连取消与 `SIGINT` 优雅退出**：
   - `run_canonical_stream()` 通过非阻塞 `request.is_disconnected()` 轮询同时覆盖 `stream=false` 与 `stream=true`（含长 prefill 等待阶段）；流式响应使用 `ClosingStreamingResponse` 配合 `anyio.CancelScope(shield=True)` 在断连时确定性关闭嵌套异步生成器并立即调用 C++ `cancel(req_id)`；
   - `edgeng serve` 通过自定义 `uvicorn.Server.handle_exit()` 在首次 `SIGINT`/`SIGTERM` 时立即调用无锁 `engine.cancel_all()` 中止在途 GPU 任务并唤醒挂起协程，确保在途推理负载下约 `1 s` 内完成退出与资源回收。
5. **跨 token UTF-8 缓冲**：维护未闭合字节缓冲，仅在凑齐完整 UTF-8 字符时输出增量，避免多字节字符截断产生 `U+FFFD`。
